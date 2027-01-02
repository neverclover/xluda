"""Evaluate the frozen v1 prebuilt_binary_compatibility metric on CPU.

This module only consumes records. The caller collects complete directory
manifests, checks the launch environment, verifies real GPU execution and
records task_ok for the entire registered task including numerical checks.
No package, file, live environment or device is inspected here.

For each run, use validate_directory_manifest(before, after)["ok"] as
manifest_ok and check_zero_config_env(env, allowed_keys)["ok"] as env_check_ok.
Group the records by sample and call evaluate_scorecard(results, doctor_meta).
For example, evaluate_scorecard({}) returns six NOT_RUN samples and score 0.0.

Use relative file paths with forward slashes. Dots within names are valid.
Empty components (including trailing slashes), standalone "." or "..", drive
prefixes and other colons are invalid. A change in the type of size is also
reported as a modification even when the numeric values compare equal.
The environment allowlist matches whole names case-insensitively. Empty
values count toward the prefix total but do not require an allowance.

A passing cold run requires cold, exit_ok, task_ok, env_check_ok and manifest_ok
to be True, used_xpu_substitution to be False (default for every sample), and
nonblank strings for clean_snapshot_id and gpu_proof. One or more HTTP 200
statuses alone are insufficient. The caller verifies GPU execution and
describes it in gpu_proof, for example with the device and nonzero layer
offload count for llama.cpp. A missing proof can be recorded as None.
Three distinct passing cold snapshot IDs (trimmed) earn the full sample weight,
even if other cold runs failed. Hot runs never earn points or erase failures.
Otherwise the result is FAIL, or NOT_RUN for an empty list. The score always
divides awarded points by 100, including when samples are missing.

Doctor statistics are separate from scoring. Count each sample once per
category across cold and hot runs. Any likely_works is an acceptance, any
partial_or_risky is a warning (possibly overlapping), and only unanimous
unlikely_blocked predictions on a passing sample count as a false block.
Pass doctor_meta=None or a dict such as {"blender_cycles": {"truncated": True}}.
Each known sample's metadata must be a dict. The optional truncated flag
defaults to False and must be a bool. Invalid types and unknown sample names
raise ValueError.

Run the CPU tests from the repository root with
    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p "test_prebuilt_binary_scorecard.py" -v
"""

import re


SAMPLE_WEIGHTS: dict[str, int] = {
    "llama_cpp_cuda_zip": 25,
    "onnxruntime_gpu": 20,
    "torch_cu124_wheel": 20,
    "blender_cycles": 15,
    "cupy_rawkernel": 10,
    "numba_cuda_jit": 10,
}

EXPECTED_ARTIFACTS: dict[str, str] = {
    "llama_cpp_cuda_zip": "llama-b13791-bin-win-cuda-12.4-x64.zip",
    "onnxruntime_gpu": "onnxruntime-gpu==1.26.0",
    "torch_cu124_wheel": "torch==2.5.1+cu124",
    "blender_cycles": "Blender-5.1.0-win-x64",
    "cupy_rawkernel": "cupy-cuda12x==13.4.1",
    "numba_cuda_jit": "numba==0.68.1+numba-cuda==0.30.4",
}

_PREDICTIONS = ("likely_works", "partial_or_risky", "unlikely_blocked")
_HTTP_STATUS = r"(?:HTTP(?:/\d+(?:\.\d+)?)?\s+)?200(?:\s+OK)?"
_HTTP_ONLY = re.compile(rf"{_HTTP_STATUS}(?:\s+{_HTTP_STATUS})*", re.I)


def _manifest_paths(manifest: dict, side: str, reasons: list[str]) -> set[str]:
    if not isinstance(manifest, dict):
        raise ValueError(f"{side} must be a dict")

    paths = set()
    for path, entry in manifest.items():
        if not isinstance(path, str):
            reasons.append(f"{side} has a non-string path")
            continue
        paths.add(path)
        if (
            not path.strip()
            or "\\" in path
            or ":" in path
            or "\x00" in path
            or any(part in ("", ".", "..") for part in path.split("/"))
        ):
            reasons.append(f"{side} invalid path {path!r}")
        if not isinstance(entry, dict):
            reasons.append(f"{side} invalid entry for {path!r}")
            continue
        size = entry.get("size")
        digest = entry.get("sha256")
        if type(size) is not int or size < 0:
            reasons.append(f"{side} invalid size for {path!r}")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            reasons.append(f"{side} invalid sha256 for {path!r}")
    return paths


def _entry_changed(before: object, after: object) -> bool:
    # Dict equality alone treats False, 0 and 0.0 as interchangeable sizes.
    if isinstance(before, dict) and isinstance(after, dict):
        if type(before.get("size")) is not type(after.get("size")):
            return True
    return before != after


def validate_directory_manifest(before: dict[str, dict], after: dict[str, dict]) -> dict:
    """Report invalid entries on either side and all changes to exact paths."""
    reasons = []
    old = _manifest_paths(before, "before", reasons)
    new = _manifest_paths(after, "after", reasons)
    added = sorted(new - old)
    removed = sorted(old - new)
    modified = sorted(path for path in old & new if _entry_changed(before[path], after[path]))
    return {
        "ok": not (added or removed or modified or reasons),
        "added": added,
        "removed": removed,
        "modified": modified,
        "invalid_reasons": sorted(reasons),
    }


def check_zero_config_env(env: dict[str, str], allowed_keys: tuple[str, ...] = ()) -> dict:
    """Count all prefixed names. Only nonempty values require an exact allowance."""
    if not isinstance(env, dict):
        raise ValueError("env must be a dict")
    if not isinstance(allowed_keys, tuple) or not all(isinstance(k, str) for k in allowed_keys):
        raise ValueError("allowed_keys must be a tuple of strings")
    allowed = {key.casefold() for key in allowed_keys}
    count = 0
    unexpected = []
    present = []
    for name, value in env.items():
        if not isinstance(name, str) or not isinstance(value, str):
            raise ValueError("environment names and values must be strings")
        folded = name.casefold()
        if folded.startswith("cuda_a770_"):
            count += 1
            if folded in allowed:
                present.append(name)
            elif value:
                unexpected.append(name)
    return {
        "ok": not unexpected,
        "cuda_a770_key_count": count,
        "unexpected_keys": sorted(unexpected),
        "allowed_present": sorted(present),
    }


def _check_sample_key(sample_key: str) -> None:
    if not isinstance(sample_key, str) or sample_key not in SAMPLE_WEIGHTS:
        raise ValueError(f"unknown sample key {sample_key!r}")


def _check_run(run: dict) -> None:
    if not isinstance(run, dict):
        raise ValueError("each run must be a dict")
    for field in ("cold", "exit_ok", "task_ok", "env_check_ok", "manifest_ok"):
        if type(run.get(field)) is not bool:
            raise ValueError(f"{field} must be a bool")
    if type(run.get("used_xpu_substitution", False)) is not bool:
        raise ValueError("used_xpu_substitution must be a bool")
    if not isinstance(run.get("clean_snapshot_id"), str):
        raise ValueError("clean_snapshot_id must be a string")
    if run.get("gpu_proof") is not None and not isinstance(run["gpu_proof"], str):
        raise ValueError("gpu_proof must be a string or None")
    if run.get("predicted_doctor") not in _PREDICTIONS:
        raise ValueError("invalid predicted_doctor")


def evaluate_sample(sample_key: str, runs: list[dict]) -> dict:
    """Count every cold outcome, deduplicating only the passing snapshot IDs."""
    _check_sample_key(sample_key)
    if not isinstance(runs, list):
        raise ValueError("runs must be a list")

    snapshots = set()
    passing = failed = hot = 0
    for run in runs:
        _check_run(run)
        if not run["cold"]:
            hot += 1
            continue
        snapshot = run["clean_snapshot_id"].strip()
        proof = (run.get("gpu_proof") or "").strip()
        if (
            snapshot
            and run["exit_ok"]
            and run["task_ok"]
            and proof
            and not _HTTP_ONLY.fullmatch(proof)
            and not run.get("used_xpu_substitution", False)
            and run["env_check_ok"]
            and run["manifest_ok"]
        ):
            passing += 1
            snapshots.add(snapshot)
        else:
            failed += 1

    passed = len(snapshots) >= 3
    points = SAMPLE_WEIGHTS[sample_key]
    awarded = points if passed else 0
    return {
        "sample": sample_key,
        "status": "PASS" if passed else ("FAIL" if runs else "NOT_RUN"),
        "points": points,
        "awarded_points": awarded,
        "passing_cold_count": passing,
        "failed_cold_count": failed,
        "hot_run_count": hot,
        "distinct_passing_snapshots": len(snapshots),
        "weighted_score": awarded / 100.0,
    }


def _doctor_stats(samples: list[dict], results: dict, doctor_meta: dict | None) -> dict:
    truncated = 0
    if doctor_meta is not None:
        if not isinstance(doctor_meta, dict):
            raise ValueError("doctor_meta must be a dict or None")
        for key, meta in doctor_meta.items():
            _check_sample_key(key)
            if not isinstance(meta, dict) or type(meta.get("truncated", False)) is not bool:
                raise ValueError("each doctor entry must be a dict with an optional bool truncated")
            if meta.get("truncated", False):
                truncated += 1

    false_accepts = []
    correct_accepts = false_blocks = warnings = 0
    for sample in samples:
        key = sample["sample"]
        predictions = {run["predicted_doctor"] for run in results.get(key, [])}
        passed = sample["status"] == "PASS"
        if "likely_works" in predictions:
            if passed:
                correct_accepts += 1
            else:
                false_accepts.append(key)
        if passed and predictions == {"unlikely_blocked"}:
            false_blocks += 1
        if "partial_or_risky" in predictions:
            warnings += 1
    return {
        "false_accept_count": len(false_accepts),
        "false_accept_sample_keys": false_accepts,
        "correct_accept_sample_count": correct_accepts,
        "false_block_sample_count": false_blocks,
        "partial_or_risky_sample_count": warnings,
        "truncated_sample_count": truncated,
    }


def evaluate_scorecard(results: dict[str, list[dict]], doctor_meta: dict | None = None) -> dict:
    """Score all six samples in published order with the fixed 100-point denominator."""
    if not isinstance(results, dict):
        raise ValueError("results must be a dict")
    for key in results:
        _check_sample_key(key)
    samples = [evaluate_sample(key, results.get(key, [])) for key in SAMPLE_WEIGHTS]
    awarded = sum(sample["awarded_points"] for sample in samples)
    return {
        "score": awarded / 100.0,
        "points_awarded": awarded,
        "points_max": 100,
        "pass_count": sum(sample["status"] == "PASS" for sample in samples),
        "sample_count": len(samples),
        "samples": samples,
        "denominator_lock_ok": True,
        "doctor": _doctor_stats(samples, results, doctor_meta),
    }
