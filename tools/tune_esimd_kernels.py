"""Plan and run offline ESIMD benchmarks with an injected measurement backend.

Preview the full plan or one family without loading a backend or writing files.

    python -B tools/tune_esimd_kernels.py
    python -B tools/tune_esimd_kernels.py --dry-run --family gemv_f16

For a measured run, call run_tuning(["gemv_f16"], path, measure_fn=measure)
or supply --measure-fn module:function on the CLI. The callback owns warmup,
device synchronization and timing. It takes (variant, shape, warmup, iters)
and returns exactly iters individual latencies in microseconds. Run GPU
backends under gpu_lock.py. For a backend importable from the repository root,
use python -B -m tools.tune_esimd_kernels with the same options. Output defaults
to the external tuning_policy_lab.json. Writing inside the repository requires
--allow-repo-write on the CLI or allow_repo_write=True in Python.

GEMV buckets use [rows, n, k] with rows in 1..4. All four r choices compete
at each shape. LayerNorm uses [rows, cols]. The layernorm group measures all
four stems but compares only equivalent operations. FP16 weight-only, FP16
weight plus bias and BF16 each have a separate policy family. Both BF16 work
group sizes compete in the same bucket. These names and integer dimensions
form the lookup keys used by tune_policy.select_policy_entry.

Use at least 10 timed iterations per candidate. A zero sample is allowed,
but a zero median cannot define a CV or a valid policy duration. The default
CV limit is 0.25. select_best_variant(results, max_cv=0) admits only constant
samples. If every candidate exceeds the limit, the fastest one is returned
with noisy_measurement=True. Each ranking applies its own limit.

Only completed runs reach the atomic merge. A new measurement replaces the
entire matching bucket even if it is slower. Other buckets are preserved.
The runner checks for duplicate JSON fields before replacement and validates
the saved policy again after reading it from disk.

Run the full CPU-only runner suite from the repository root with

    python -B -m unittest discover -s tests/runtime_reliability -p test_tune_esimd_kernels.py -v

Append -k test_boundary_ to run just the boundary and overlapping merge tests.
"""

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from importlib import import_module
import json
import math
from pathlib import Path
import statistics

if __name__ == "__main__" and not __package__:
    import tune_policy
else:
    from tools import tune_policy


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = Path(r"G:\xluda-esimd\tuning_policy_lab.json")


@dataclass(frozen=True)
class CandidateVariant:
    stem: str
    family: str
    params: dict
    supported_dtypes: tuple[str, ...] = ("float16",)

    def to_dict(self) -> dict:
        return {**asdict(self), "supported_dtypes": list(self.supported_dtypes)}


DEFAULT_VARIANT_FAMILIES = {
    "gemv_f16": tuple(
        CandidateVariant(f"gemv_f16_r{r}", "gemv_f16", {"r": r})
        for r in range(1, 5)
    ),
    "gemv_bf16": tuple(
        CandidateVariant(f"gemv_bf16_r{r}", "gemv_bf16", {"r": r}, ("bfloat16",))
        for r in range(1, 5)
    ),
    "layernorm": (
        CandidateVariant("layernorm_f16_w", "layernorm_f16_w", {"bias": False}),
        CandidateVariant("layernorm_f16_wb", "layernorm_f16_wb", {"bias": True}),
        CandidateVariant("layernorm_bf16_wg64", "layernorm_bf16", {"wg": 64}, ("bfloat16",)),
        CandidateVariant("layernorm_bf16_wg128", "layernorm_bf16", {"wg": 128}, ("bfloat16",)),
    ),
}

_GEMV_BUCKETS = tuple(
    {"rows": rows, "n": n, "k": 4096}
    for rows in range(1, 5)
    for n in (2048, 4096, 11008)
)
DEFAULT_SHAPE_BUCKETS = {
    "gemv_f16": _GEMV_BUCKETS,
    "gemv_bf16": _GEMV_BUCKETS,
    "layernorm": (
        {"rows": 1, "cols": 1024},
        {"rows": 1, "cols": 4096},
        {"rows": 32, "cols": 4096},
        {"rows": 32, "cols": 8192},
    ),
}


def default_shape_buckets(family: str) -> list[dict]:
    if family not in DEFAULT_SHAPE_BUCKETS:
        raise ValueError(f"unknown family {family!r}")
    return [bucket.copy() for bucket in DEFAULT_SHAPE_BUCKETS[family]]


def _check_counts(warmup, iters):
    if type(warmup) is not int or warmup < 0:
        raise ValueError("warmup must be a nonnegative integer")
    if type(iters) is not int or iters < 10:
        raise ValueError("iters must be an integer >= 10")


def _nonnegative(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def bench_variant(
    measure_fn, variant, shape, *, warmup: int = 20, iters: int = 50, clock_reader=None
) -> dict:
    """Summarize unmodified samples using the median and sample standard deviation."""
    _check_counts(warmup, iters)
    if variant.family.startswith("gemv") and isinstance(shape, dict) and "rows" in shape:
        rows = shape["rows"]
        if type(rows) is not int or rows not in range(1, 5):
            raise ValueError("GEMV rows must be an integer in 1..4")

    samples = measure_fn(variant, shape, warmup, iters)
    if not isinstance(samples, list) or len(samples) != iters:
        raise ValueError("measure_fn must return a list of exactly iters samples")
    if not all(_nonnegative(sample) for sample in samples):
        raise ValueError("samples must be finite nonnegative numbers")
    median_us = statistics.median(samples)
    if not math.isfinite(median_us) or median_us <= 0:
        raise ValueError("median latency must be finite and positive")
    cv = statistics.stdev(samples) / median_us
    if not math.isfinite(cv):
        raise ValueError("nonfinite coefficient of variation")
    return {
        "kernel_family": variant.family,
        "shape_bucket": shape,
        "chosen_stem": variant.stem,
        "params": variant.params.copy(),
        "measured_us": median_us,
        "sample_count": iters,
        "cv": cv,
        "clock_mhz": clock_reader() if clock_reader is not None else None,
        "warmup": warmup,
        "iters": iters,
    }


def select_best_variant(variant_results: list[dict], *, max_cv: float = 0.25) -> dict:
    """Rank eligible candidates. If none qualify, flag the unfiltered winner."""
    if not variant_results:
        raise ValueError("expected at least one candidate")
    if not _nonnegative(max_cv):
        raise ValueError("max_cv must be finite and nonnegative")
    first = variant_results[0]
    for result in variant_results:
        if any(result.get(key) != first.get(key) for key in ("kernel_family", "shape_bucket")):
            raise ValueError("candidates must belong to the same bucket")
        if not _nonnegative(result.get("measured_us")) or result["measured_us"] == 0:
            raise ValueError("measured_us must be finite and positive")
        if not _nonnegative(result.get("cv")):
            raise ValueError("cv must be finite and nonnegative")

    eligible = [r for r in variant_results if r["cv"] <= max_cv]
    ranked = sorted(eligible or variant_results, key=lambda r: (r["measured_us"], r["chosen_stem"]))
    best = ranked[0].copy()
    if eligible:
        # A prior winner may have been selected under a stricter CV limit.
        best.pop("noisy_measurement", None)
    else:
        best["noisy_measurement"] = True
    best["speedup_vs_slowest_x"] = ranked[-1]["measured_us"] / best["measured_us"]
    best["runner_up_stem"] = ranked[1]["chosen_stem"] if len(ranked) > 1 else None
    return best


def _policy_shape(bucket):
    """Use fixed axis order even if a caller reorders the dictionary fields."""
    if isinstance(bucket, (list, tuple)):
        return list(bucket)
    if not isinstance(bucket, dict):
        raise ValueError("shape_bucket must be a mapping or dimension sequence")
    axes = ("rows", "m", "n", "k", "cols")
    names = [axis for axis in axes if axis in bucket]
    names.extend(sorted(bucket.keys() - axes))
    return [bucket[name] for name in names]


def build_policy_entries(
    results: list[dict], *, driver_version: str, compiler_version: str, torch_version: str = ""
) -> list[dict]:
    """Translate one winner per bucket into validated tune_policy entries."""
    entries = []
    measured_at = datetime.now(timezone.utc).isoformat()
    for winner in results:
        entry = {
            "family": winner["kernel_family"],
            "shape": _policy_shape(winner["shape_bucket"]),
            "chosen_stem": winner["chosen_stem"],
            "measured_us": winner["measured_us"],
            "metric_kind": "median_us",
            "gpu_driver": driver_version,
            "compiler": compiler_version,
            "measured_at": measured_at,
            "torch_version": torch_version,
        }
        for field in (
            "params", "sample_count", "cv", "clock_mhz", "warmup", "iters",
            "noisy_measurement", "speedup_vs_slowest_x", "runner_up_stem",
        ):
            if field in winner:
                entry[field] = winner[field]
        errors = tune_policy.validate_entry(entry)
        if errors:
            raise ValueError("\n".join(errors))
        entries.append(entry)
    return entries


def _check_output(out_path, allow_repo_write):
    path = Path(out_path).resolve()
    if not allow_repo_write and path.is_relative_to(REPO_ROOT):
        raise ValueError("writing inside the repository requires --allow-repo-write")
    return path


def merge_and_save_policy(
    out_path, new_entries, *, tuner_name="tools/tune_esimd_kernels.py", allow_repo_write=False
) -> dict:
    """Replace measured buckets atomically and return the validated on-disk policy."""
    path = _check_output(out_path, allow_repo_write)
    try:
        # Use the same duplicate-field checks and BOM handling as the policy CLI.
        existing = tune_policy._read_json(path)
    except FileNotFoundError:
        existing = None
    else:
        if existing is None:
            raise ValueError("existing policy must be an object, got null")
    policy = tune_policy.merge_policies(existing, new_entries, metadata={"tuner": tuner_name})
    # JSON can turn distinct Python keys (e.g. 1 and "1") into duplicate
    # field names. Apply the policy reader's check before the atomic replace.
    json.loads(
        json.dumps(policy, ensure_ascii=False, allow_nan=False),
        object_pairs_hook=tune_policy._unique_object,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    tune_policy.save_policy(policy, path)
    saved = tune_policy._read_json(path)
    errors = tune_policy.validate_policy(saved)
    if errors:
        raise ValueError("\n".join(errors))
    return saved


def _plan(families):
    if isinstance(families, str):
        families = [families]
    for family in dict.fromkeys(families):
        buckets = default_shape_buckets(family)
        groups = {}
        for variant in DEFAULT_VARIANT_FAMILIES[family]:
            groups.setdefault(variant.family, []).append(variant)
        for shape in buckets:
            for variants in groups.values():
                yield shape, variants


def run_tuning(
    families, out_path, *, measure_fn, clock_reader=None, driver_version="unknown",
    compiler_version="unknown", warmup=20, iters=50, allow_repo_write=False,
) -> dict:
    """Measure the entire plan before updating any bucket on disk."""
    _check_output(out_path, allow_repo_write)
    _check_counts(warmup, iters)
    plan = list(_plan(families))
    if not plan:
        raise ValueError("expected at least one family")
    winners = []
    for shape, variants in plan:
        results = [
            bench_variant(
                measure_fn, variant, shape, warmup=warmup, iters=iters, clock_reader=clock_reader
            )
            for variant in variants
        ]
        winners.append(select_best_variant(results))
    entries = build_policy_entries(
        winners, driver_version=driver_version, compiler_version=compiler_version
    )
    saved = merge_and_save_policy(out_path, entries, allow_repo_write=allow_repo_write)
    return {
        "buckets_tuned": len(entries),
        "out_path": str(out_path),
        "policy_valid": not tune_policy.validate_policy(saved),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Preview or measure offline ESIMD kernel variants.", allow_abbrev=False
    )
    parser.add_argument(
        "--family", action="append", choices=DEFAULT_VARIANT_FAMILIES, help="repeat to select groups"
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="policy path (%(default)s)")
    parser.add_argument(
        "--allow-repo-write", action="store_true", help="permit an output inside the repository"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="preview only (default without a backend)"
    )
    parser.add_argument("--measure-fn", metavar="MODULE:FUNCTION", help="explicit timing backend")
    args = parser.parse_args(argv)
    families = args.family or DEFAULT_VARIANT_FAMILIES
    if args.dry_run or not args.measure_fn:
        report = {
            "dry_run": True,
            "out_path": str(args.out),
            "plan": [
                {"shape_bucket": shape, "variants": [v.to_dict() for v in variants]}
                for shape, variants in _plan(families)
            ],
        }
    else:
        module, _, name = args.measure_fn.partition(":")
        if not module or not name:
            parser.error("--measure-fn expects MODULE:FUNCTION")
        try:
            _check_output(args.out, args.allow_repo_write)
            measure_fn = getattr(import_module(module), name)
            if not callable(measure_fn):
                parser.error("--measure-fn must identify a callable")
            report = run_tuning(
                families, args.out, measure_fn=measure_fn, allow_repo_write=args.allow_repo_write
            )
        except (ImportError, AttributeError, OSError, ValueError) as exc:
            parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
