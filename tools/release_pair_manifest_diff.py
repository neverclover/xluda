"""Helpers for deterministic comparison of two release manifests.

The manifest producer writes a top-level mapping with a ``files`` mapping whose
records contain ``sha256`` and ``bytes``.  ``created_utc`` is intentionally
removed by :func:`canonical_payload_manifest`.  File records are reduced to
those two fields, so unknown fields inside a record do not affect comparison.
Unknown top-level fields remain part of the comparison.  Consequently a
different commit label makes a pair non-reproducible even when the payload
files are byte-identical.  ``is_reproducible_pair`` exposes that separate
payload result through ``payload_files_identical``.

``diff_manifests`` classifies paths with the first matching path rule.  Its
``by_category`` mapping contains only categories with at least one path.  The
staging-leak checker reports short ``UNSAFE_PATH:`` or ``LEAK_PATTERN:``
markers and never includes file contents.

Typical use is to pass two decoded JSON dictionaries to
``is_reproducible_pair`` for the complete metadata decision, or to
``diff_manifests`` for sorted file-level changes and path attribution.  The
module is pure standard-library code and performs no file or GPU I/O.  Its
unittest suite can be run with
``python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p "test_release_pair_manifest_diff.py" -v``.
"""

from __future__ import annotations

import copy
from itertools import combinations
from typing import Any


MANIFEST_IGNORE_KEYS = ("created_utc",)


def _invalid_manifest() -> ValueError:
    return ValueError("invalid release manifest")


def canonical_payload_manifest(manifest: dict) -> dict:
    """Return a validated, normalized manifest view for reproducibility checks.

    ``created_utc`` is omitted.  Each file record is reduced to lower-case
    ``sha256`` and integer ``bytes``.  Extra fields in a file record are
    deliberately ignored, while extra top-level fields are retained.
    """

    if not isinstance(manifest, dict):
        raise _invalid_manifest()
    try:
        result = copy.deepcopy(manifest)
    except Exception as exc:
        raise _invalid_manifest() from exc

    for key in MANIFEST_IGNORE_KEYS:
        result.pop(key, None)

    files = manifest.get("files")
    if not isinstance(files, dict):
        raise _invalid_manifest()

    normalized_files: dict[str, dict[str, Any]] = {}
    for path, record in files.items():
        if not isinstance(path, str) or not isinstance(record, dict):
            raise _invalid_manifest()
        sha256 = record.get("sha256")
        byte_count = record.get("bytes")
        if not isinstance(sha256, str) or len(sha256) != 64:
            raise _invalid_manifest()
        if not all(char in "0123456789abcdefABCDEF" for char in sha256):
            raise _invalid_manifest()
        if isinstance(byte_count, bool) or not isinstance(byte_count, int) or byte_count < 0:
            raise _invalid_manifest()
        normalized_files[path] = {"sha256": sha256.lower(), "bytes": int(byte_count)}
    result["files"] = normalized_files
    return result


normalize_manifest_for_repro = canonical_payload_manifest


def _file_change_counts(base_files: dict, target_files: dict) -> tuple[int, int, int]:
    base_paths = set(base_files)
    target_paths = set(target_files)
    added = target_paths - base_paths
    removed = base_paths - target_paths
    changed = {path for path in base_paths & target_paths if base_files[path] != target_files[path]}
    return len(added), len(removed), len(changed)


def is_reproducible_pair(m1: dict, m2: dict) -> dict:
    """Compare manifests and distinguish whole-manifest from payload equality.

    ``reproducible`` requires every normalized top-level value and every file
    record to match.  ``payload_files_identical`` only concerns the normalized
    ``files`` mapping, which lets callers recognize a commit-label difference
    without treating the complete release metadata as reproducible.
    """

    left = canonical_payload_manifest(m1)
    right = canonical_payload_manifest(m2)
    left_files = left["files"]
    right_files = right["files"]
    payload_files_identical = left_files == right_files

    reasons: list[str] = []
    for key in sorted(set(left) | set(right), key=str):
        if key == "files":
            continue
        if key not in left or key not in right or left[key] != right[key]:
            reasons.append(f"top_key_differs:{key}")
    if not payload_files_identical:
        reasons.append("files_differs")

    added_count, removed_count, changed_count = _file_change_counts(left_files, right_files)
    return {
        "reproducible": not reasons,
        "reasons": sorted(reasons),
        "payload_files_identical": payload_files_identical,
        "file_added_count": added_count,
        "file_removed_count": removed_count,
        "file_changed_count": changed_count,
    }


def _validated_path_rules(path_rules: list[dict] | tuple[dict, ...]) -> list[dict[str, Any]]:
    if not isinstance(path_rules, (list, tuple)):
        raise ValueError("invalid path rules")
    validated: list[dict[str, Any]] = []
    categories: set[str] = set()
    for rule in path_rules:
        if not isinstance(rule, dict):
            raise ValueError("invalid path rule")
        category = rule.get("category")
        if not isinstance(category, str) or not category:
            raise ValueError("invalid path rule category")
        if category in categories:
            raise ValueError("duplicate path rule category")
        categories.add(category)
        selected: dict[str, Any] = {"category": category}
        for key in ("prefix", "suffix", "exact"):
            value = rule.get(key)
            if value is not None and not isinstance(value, str):
                raise ValueError("invalid path rule matcher")
            selected[key] = value
        validated.append(selected)
    return validated


def _path_matches_rule(path: str, rule: dict[str, Any]) -> bool:
    exact = rule["exact"]
    prefix = rule["prefix"]
    suffix = rule["suffix"]
    return (
        (exact is None or path == exact)
        and (prefix is None or path.startswith(prefix))
        and (suffix is None or path.endswith(suffix))
    )


def diff_manifests(
    base: dict,
    target: dict,
    *,
    path_rules: list[dict] | tuple[dict, ...] = (),
) -> dict:
    """Return sorted file changes, counts, and first-match path categories."""

    left = canonical_payload_manifest(base)
    right = canonical_payload_manifest(target)
    rules = _validated_path_rules(path_rules)
    base_files = left["files"]
    target_files = right["files"]
    base_paths = set(base_files)
    target_paths = set(target_files)
    added = sorted(target_paths - base_paths)
    removed = sorted(base_paths - target_paths)
    changed = sorted(
        path for path in base_paths & target_paths if base_files[path] != target_files[path]
    )
    sha_changed_count = sum(
        base_files[path]["sha256"] != target_files[path]["sha256"] for path in changed
    )
    bytes_changed_count = sum(
        base_files[path]["bytes"] != target_files[path]["bytes"] for path in changed
    )

    by_category: dict[str, dict[str, list[str]]] = {}
    unclassified_count = 0

    def classify(path: str, change_kind: str) -> None:
        nonlocal unclassified_count
        category = "unclassified"
        matched = False
        for rule in rules:
            if _path_matches_rule(path, rule):
                category = rule["category"]
                matched = True
                break
        if not matched:
            unclassified_count += 1
        bucket = by_category.setdefault(category, {"added": [], "removed": [], "changed": []})
        bucket[change_kind].append(path)

    for path in added:
        classify(path, "added")
    for path in removed:
        classify(path, "removed")
    for path in changed:
        classify(path, "changed")

    return {
        "added": added,
        "removed": removed,
        "changed": changed,
        "sha_changed_count": sha_changed_count,
        "bytes_changed_count": bytes_changed_count,
        "by_category": by_category,
        "unclassified_count": unclassified_count,
        "summary": {
            "added": len(added),
            "removed": len(removed),
            "changed": len(changed),
            "total_files_base": len(base_files),
            "total_files_target": len(target_files),
        },
    }


def validate_manifest_file_uniqueness_case_insensitive(manifest: dict) -> list[str]:
    """Return all pairs of file paths colliding after lower-case normalization."""

    normalized = canonical_payload_manifest(manifest)
    groups: dict[str, list[str]] = {}
    for path in normalized["files"]:
        groups.setdefault(path.lower(), []).append(path)
    conflicts: list[str] = []
    for paths in groups.values():
        for first, second in combinations(sorted(paths), 2):
            conflicts.append(f'"{first}" != "{second}"')
    return sorted(conflicts)


def check_zip_staging_leaks(manifest: dict) -> list[str]:
    """Return compact markers for unsafe paths and common staging artifacts."""

    normalized = canonical_payload_manifest(manifest)
    findings: list[str] = []
    for path in normalized["files"]:
        segments = path.split("/")
        unsafe = (
            path.startswith("/")
            or "\\" in path
            or ":" in path
            or ".." in segments
        )
        if unsafe:
            findings.append(f"UNSAFE_PATH:{path}")

        lower_path = path.lower()
        filename = lower_path.rsplit("/", 1)[-1]
        leak = (
            any(segment.lower() == "__pycache__" for segment in segments)
            or lower_path.endswith((".pyc", ".pyo", ".a770bin"))
            or (filename.startswith("test_") and filename.endswith((".exe", ".dll")))
            or filename == ".env"
            or filename.startswith(".env.")
        )
        if leak:
            findings.append(f"LEAK_PATTERN:{path}")
    return sorted(findings)
