"""Validate and merge offline autotuning results without loading the GPU runtime.

Only caller-supplied measurements enter the policy. Each (family, shape) bucket
has one entry. A merge replaces whole measured buckets and keeps every other
entry, including extra fields and field order. Entries are sorted by their
string keys. Metadata updates are shallow and no timestamps are added.

Run from the repository root with Python 3.13, for example

    python -B tools/tune_policy.py validate --policy policy.json --spec-file python/cuda_a770/shims/esimd_l0.py
    python -B tools/tune_policy.py merge --existing policy.json --measured measured.json --out policy.json --meta source=offline

The measured file must contain a JSON array of entries. If --existing is
omitted or names a missing file, merge starts with an empty policy. Repeat
--meta for string overrides. Metadata defaults to {} and the last value for
each key wins. Both commands accept a spec file or repeated --allowed-stem
options to check kernel names. Duplicate JSON fields are rejected on input.
Use the same path for --existing and --out to update a policy atomically.

Each entry records family, shape, chosen_stem, measured_us, metric_kind,
gpu_driver, compiler and measured_at (ISO 8601). The driver and compiler
strings may be empty. Lists and tuples of nonnegative integers identify the
same buckets. An empty shape has the key "family:". Lookups require an exact
match unless the caller opts into nearest=True.

Run the full CPU-only test suite for this tool from the repository root with

    python -B -m unittest -v tests.runtime_reliability.test_tune_policy

The tests parse the real kernel specs, exercise the CLI in temporary
directories and check exact and nearest lookups across a 200-bucket grid.
"""

import argparse
import ast
from datetime import datetime
import json
import math
import os
from pathlib import Path
import tempfile


POLICY_SCHEMA_VERSION = 1


def _valid_shape(shape: object) -> bool:
    return isinstance(shape, (list, tuple)) and all(
        type(dim) is int and dim >= 0 for dim in shape
    )


def make_bucket_key(family: str, shape: tuple[int, ...] | list[int]) -> str:
    """Join nonnegative dimensions with 'x'. An empty shape gives 'family:'."""
    if not _valid_shape(shape):
        raise ValueError("shape: expected a list or tuple of nonnegative integers")
    return family + ":" + "x".join(map(str, shape))


def _nonempty(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def validate_entry(entry: dict, allowed_stems: set[str] | None = None) -> list[str]:
    """Return all field errors for a measurement, including missing fields."""
    if not isinstance(entry, dict):
        return ["entry: expected an object"]

    errors = []
    for field in ("family", "chosen_stem", "metric_kind"):
        if not _nonempty(entry.get(field)):
            errors.append(f"{field}: expected a nonempty string")
    stem = entry.get("chosen_stem")
    if allowed_stems and _nonempty(stem) and stem not in allowed_stems:
        errors.append(f"chosen_stem: unknown kernel {stem!r}")
    if not _valid_shape(entry.get("shape")):
        errors.append("shape: expected a list or tuple of nonnegative integers")

    duration = entry.get("measured_us")
    if (
        type(duration) not in (int, float)
        or duration <= 0
        or (isinstance(duration, float) and not math.isfinite(duration))
    ):
        errors.append("measured_us: expected a positive finite number")
    for field in ("gpu_driver", "compiler"):
        if not isinstance(entry.get(field), str):
            errors.append(f"{field}: expected a string")
    try:
        datetime.fromisoformat(entry.get("measured_at"))
    except (TypeError, ValueError):
        errors.append("measured_at: expected an ISO 8601 timestamp")
    return errors


def _validate_entries(entries: list, allowed_stems: set[str] | None, name: str) -> list[str]:
    if not isinstance(entries, list):
        return [f"{name}: expected a list"]

    errors = []
    seen = {}
    for index, entry in enumerate(entries):
        prefix = f"{name}[{index}]"
        errors.extend(f"{prefix}.{error}" for error in validate_entry(entry, allowed_stems))
        if not isinstance(entry, dict):
            continue
        family, shape = entry.get("family"), entry.get("shape")
        if _nonempty(family) and _valid_shape(shape):
            bucket = (family, tuple(shape))
            if bucket in seen:
                errors.append(f"{prefix}: duplicate bucket first defined at {seen[bucket]}")
            else:
                seen[bucket] = prefix
    return errors


def validate_policy(policy: dict, allowed_stems: set[str] | None = None) -> list[str]:
    """Check the policy envelope and report indexed entry and duplicate errors."""
    if not isinstance(policy, dict):
        return ["policy: expected an object"]
    errors = []
    version = policy.get("schema_version")
    if type(version) is not int or version != POLICY_SCHEMA_VERSION:
        errors.append(f"schema_version: expected {POLICY_SCHEMA_VERSION}")
    if not isinstance(policy.get("metadata", {}), dict):
        errors.append("metadata: expected an object")
    errors.extend(_validate_entries(policy.get("entries"), allowed_stems, "entries"))
    return errors


def load_allowed_stems_from_specs(spec_file: Path) -> set[str]:
    """Read literal string keys from the module-level _KERNEL_SPECS without executing it."""
    tree = ast.parse(spec_file.read_bytes(), filename=str(spec_file))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        else:
            continue
        if not isinstance(node.value, ast.Dict):
            continue
        if any(isinstance(t, ast.Name) and t.id == "_KERNEL_SPECS" for t in targets):
            return {
                key.value
                for key in node.value.keys
                if isinstance(key, ast.Constant) and isinstance(key.value, str)
            }
    raise ValueError(f"{spec_file}: expected a literal _KERNEL_SPECS dictionary")


def _require_valid(errors: list[str]) -> None:
    if errors:
        raise ValueError("\n".join(errors))


def merge_policies(
    existing: dict | None,
    measured_entries: list[dict],
    *,
    metadata: dict | None = None,
    allowed_stems: set[str] | None = None,
) -> dict:
    """Validate both inputs before replacing only the newly measured buckets."""
    _require_valid(_validate_entries(measured_entries, allowed_stems, "measured_entries"))
    if existing is not None:
        _require_valid(validate_policy(existing, allowed_stems))
    if metadata is not None and not isinstance(metadata, dict):
        raise ValueError("metadata: expected an object")

    base = existing or {}
    buckets = {}
    for entries in (base.get("entries", []), measured_entries):
        for entry in entries:
            buckets[entry["family"], tuple(entry["shape"])] = entry
    ordered = sorted(buckets, key=lambda bucket: make_bucket_key(*bucket))
    return {
        "schema_version": POLICY_SCHEMA_VERSION,
        "metadata": {**base.get("metadata", {}), **(metadata or {})},
        "entries": [buckets[bucket] for bucket in ordered],
    }


def save_policy(
    policy: dict, out_path: Path, allowed_stems: set[str] | None = None
) -> None:
    """Validate, serialize as UTF-8 with a trailing LF, then replace atomically."""
    _require_valid(validate_policy(policy, allowed_stems))
    payload = json.dumps(
        policy, ensure_ascii=False, indent=2, sort_keys=False, allow_nan=False
    ) + "\n"
    # A sibling file guarantees the rename stays on one filesystem. Windows
    # requires the temporary handle to be closed before replacement.
    temp = tempfile.NamedTemporaryFile(dir=out_path.parent, delete=False)
    try:
        with temp:
            temp.write(payload.encode("utf-8"))
        os.replace(temp.name, out_path)
    except BaseException:
        Path(temp.name).unlink(missing_ok=True)
        raise


def select_policy_entry(
    policy: dict,
    family: str,
    shape: tuple[int, ...] | list[int],
    nearest: bool = False,
) -> dict | None:
    """Return an exact match or None by default.

    Invalid query shapes return None in either mode. With nearest=True,
    fall back to minimum Manhattan distance among entries
    of the same family and rank. Ties use the first entry in policy order.
    """
    if not _valid_shape(shape):
        return None
    target = tuple(shape)
    best = None
    best_distance = math.inf
    for entry in policy["entries"]:
        if entry["family"] != family:
            continue
        candidate = tuple(entry["shape"])
        if candidate == target:
            return entry
        if nearest and len(candidate) == len(target):
            distance = sum(abs(a - b) for a, b in zip(target, candidate))
            if distance < best_distance:
                best, best_distance = entry, distance
    return best


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    """Reject duplicate fields before the decoder can silently discard buckets."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field {key!r}")
        result[key] = value
    return result


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique_object)


def _merge_files(args: argparse.Namespace, allowed_stems: set[str] | None) -> list[str]:
    metadata = {}
    for item in args.meta:
        key, separator, value = item.partition("=")
        if not separator or not key.strip():
            raise ValueError("--meta: expected key=value")
        metadata[key] = value

    existing = None
    if args.existing is not None:
        try:
            existing = _read_json(args.existing)
        except FileNotFoundError:
            pass
        else:
            if existing is None:
                raise ValueError("existing: expected a policy object, got null")
    merged = merge_policies(
        existing, _read_json(args.measured), metadata=metadata, allowed_stems=allowed_stems
    )
    save_policy(merged, args.out, allowed_stems)
    return validate_policy(_read_json(args.out), allowed_stems)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate or merge offline tuning policies.")
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate", help="check a policy and report JSON errors")
    validate.add_argument("--policy", type=Path, required=True)
    merge = commands.add_parser("merge", help="update only the supplied measurement buckets")
    merge.add_argument("--existing", type=Path, help="optional prior policy, may be absent")
    merge.add_argument("--measured", type=Path, required=True, help="JSON array of entries")
    merge.add_argument("--out", type=Path, required=True)
    merge.add_argument("--meta", action="append", default=[], metavar="KEY=VALUE")
    for command in (validate, merge):
        stems = command.add_mutually_exclusive_group()
        stems.add_argument("--spec-file", type=Path, help="read _KERNEL_SPECS from source")
        stems.add_argument("--allowed-stem", action="append", help="repeat for each kernel")
    args = parser.parse_args(argv)

    try:
        if args.spec_file is not None:
            allowed = load_allowed_stems_from_specs(args.spec_file)
            if not allowed:
                raise ValueError("_KERNEL_SPECS contains no literal string keys")
        else:
            allowed = set(args.allowed_stem) if args.allowed_stem else None
        if args.command == "validate":
            errors = validate_policy(_read_json(args.policy), allowed)
        else:
            errors = _merge_files(args, allowed)
    except (OSError, ValueError, SyntaxError) as exc:
        errors = str(exc).splitlines()
    print(json.dumps({"ok": not errors, "errors": errors}))
    return 2 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
