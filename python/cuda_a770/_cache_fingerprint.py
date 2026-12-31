"""Fingerprint .a770bin artifacts and plan cache eviction (ROADMAP Phase 0, P0.8).

Use build_fingerprint when writing a cache entry and fingerprint_digest for
its identity. Before loading a binary with zeModuleCreate, compare its saved
fingerprint with the current one. Pinning only protects a file from eviction.
It never makes an incompatible binary safe to load.

Public API
    build_fingerprint(*, driver_version, igc_version, ptx_target_sm,
                      cache_format=2, oneapi_sdk="", extra=None) -> dict
        Preserve nonblank version strings and normalize 86, "86" and "sm_86"
        to the same positive integer. Copy JSON-serializable extra metadata
        deeply. Omitted extra becomes an empty dict.
    fingerprint_digest(fp) -> str
        SHA-256 of sorted, compact, ASCII-escaped JSON, as lowercase hex.
        The digest includes oneapi_sdk and extra.
    is_cache_entry_compatible(entry_fp, current_fp, *, allow_missing=False)
        -> tuple[bool, str]
        Missing fields give missing_fingerprint or, with explicit opt-in,
        legacy_allowed. Otherwise the first mismatch wins in this order
        (driver_version_mismatch, igc_version_mismatch, cache_format_mismatch,
        target_sm_mismatch). A match on these four fields gives exact_match.
        Additional metadata affects the digest only.
    plan_cache_eviction(entries, *, current_fp, max_total_bytes, max_entries=256,
                        high_water_ratio=0.85, now=None) -> dict
        Plan incompatible removals first, then capacity removals. Each phase
        sorts by ascending (last_access, key), so equal timestamps are resolved
        by lexicographic key order regardless of input order.
        Crossing the byte high-water mark or exceeding max_entries triggers
        the capacity check. Stop as soon as both hard limits (max_total_bytes
        and max_entries) hold. Pinned entries count towards both limits.
        evict_reasons maps each selected key to "incompatible" or "capacity".
        projected_bytes and projected_count describe the remaining files.
        Report any remaining excess as unreclaimable_bytes and
        unreclaimable_count. Only the caller may remove files in evict_keys.

These functions do no I/O and never modify their inputs. Invalid versions,
SM targets and extra metadata raise ValueError. Malformed records, limits
or current fingerprints raise TypeError or ValueError. A missing entry
fingerprint is treated as legacy metadata, including during eviction.

Example with two equally recent binaries and space for one

    >>> fp = build_fingerprint(driver_version="32.1", igc_version="2.5", ptx_target_sm="sm_86")
    >>> is_cache_entry_compatible(fp, fp)
    (True, 'exact_match')
    >>> entries = [dict(key=k, size_bytes=64, last_access=10, fp=fp) for k in ("z", "a")]
    >>> plan_cache_eviction(entries, current_fp=fp, max_total_bytes=64)["evict_keys"]
    ['a']

Run the example and the full CPU-only suite from the repository root with
    python -B -m doctest python/cuda_a770/_cache_fingerprint.py
    python -B -m unittest discover -s tests/runtime_reliability -p "test_cache_fingerprint.py" -v
"""

from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
import json
from math import isfinite
from operator import attrgetter


CACHE_FORMAT_VERSION = 2
_REQUIRED_FIELDS = ("driver_version", "igc_version", "cache_format", "ptx_target_sm")
_LRU_ORDER = attrgetter("last_access", "key")


def _normalize_sm(value: int | str) -> int:
    if isinstance(value, str):
        digits = value.removeprefix("sm_")
        if digits.isascii() and digits.isdecimal():
            value = int(digits)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError('ptx_target_sm must be a positive SM number such as 86, "86" or "sm_86"')
    return value


def _check_versions(driver_version: str, igc_version: str, cache_format: int) -> None:
    for name, value in (("driver_version", driver_version), ("igc_version", igc_version)):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a nonblank string")
    if type(cache_format) is not int:
        raise TypeError("cache_format must be an integer")


def build_fingerprint(
    *,
    driver_version: str,
    igc_version: str,
    ptx_target_sm: int | str,
    cache_format: int = CACHE_FORMAT_VERSION,
    oneapi_sdk: str = "",
    extra: dict | None = None,
) -> dict:
    """Build a snapshot of the compiler, driver and target metadata."""
    _check_versions(driver_version, igc_version, cache_format)
    sm = _normalize_sm(ptx_target_sm)
    if not isinstance(oneapi_sdk, str):
        raise TypeError("oneapi_sdk must be a string")
    if extra is not None:
        if not isinstance(extra, dict):
            raise ValueError("extra must be a JSON-serializable dict")
        try:
            json.dumps(extra, sort_keys=True)
        except (TypeError, ValueError, RecursionError) as exc:
            raise ValueError("extra must be a JSON-serializable dict") from exc
    return {
        "driver_version": driver_version,
        "igc_version": igc_version,
        "ptx_target_sm": sm,
        "cache_format": cache_format,
        "oneapi_sdk": oneapi_sdk,
        "extra": {} if extra is None else deepcopy(extra),
    }


def fingerprint_digest(fp: dict) -> str:
    """Hash every field of a fingerprint using a deterministic JSON encoding."""
    if not isinstance(fp, dict):
        raise TypeError("fp must be a dict")
    payload = json.dumps(fp, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return sha256(payload.encode("utf-8")).hexdigest()


def _current_binding(current_fp: dict) -> dict:
    """Validate and normalize the current fingerprint once per comparison or plan."""
    if not isinstance(current_fp, dict):
        raise TypeError("current_fp must be a dict")
    for name in _REQUIRED_FIELDS:
        if name not in current_fp:
            raise ValueError(f"current_fp is missing {name}")
    _check_versions(
        current_fp["driver_version"], current_fp["igc_version"], current_fp["cache_format"]
    )
    return {**current_fp, "ptx_target_sm": _normalize_sm(current_fp["ptx_target_sm"])}


def is_cache_entry_compatible(
    entry_fp: dict | None, current_fp: dict, *, allow_missing: bool = False
) -> tuple[bool, str]:
    """Check missing metadata, driver, IGC, format, then target SM, in order."""
    if not isinstance(allow_missing, bool):
        raise TypeError("allow_missing must be a bool")
    return _compare_entry(entry_fp, _current_binding(current_fp), allow_missing=allow_missing)


def _compare_entry(
    entry_fp: dict | None, current_fp: dict, *, allow_missing: bool = False
) -> tuple[bool, str]:
    if entry_fp is not None and not isinstance(entry_fp, dict):
        raise TypeError("entry_fp must be a dict or None")
    if entry_fp is None or any(name not in entry_fp for name in _REQUIRED_FIELDS):
        if allow_missing:
            return True, "legacy_allowed"
        return False, "missing_fingerprint"
    if entry_fp["driver_version"] != current_fp["driver_version"]:
        return False, "driver_version_mismatch"
    if entry_fp["igc_version"] != current_fp["igc_version"]:
        return False, "igc_version_mismatch"
    # JSON booleans and floats can compare equal to Python integers.
    version = entry_fp["cache_format"]
    if type(version) is not int or version != current_fp["cache_format"]:
        return False, "cache_format_mismatch"
    if _normalize_sm(entry_fp["ptx_target_sm"]) != current_fp["ptx_target_sm"]:
        return False, "target_sm_mismatch"
    return True, "exact_match"


def _nonnegative_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be nonnegative")
    return value


def _finite_number(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    if isinstance(value, float) and not isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


@dataclass(slots=True)
class _Entry:
    key: str
    size_bytes: int
    last_access: float
    pinned: bool
    compatible: bool


def _index_entries(entries: list[dict], current_fp: dict) -> dict[str, _Entry]:
    """Combine observations of each file before making any deletion decisions."""
    indexed = {}
    for i, row in enumerate(entries):
        if not isinstance(row, dict):
            raise TypeError(f"entries[{i}] must be a dict")
        key = row.get("key")
        if not isinstance(key, str) or not key:
            raise ValueError(f"entries[{i}].key must be a nonempty string")
        size = _nonnegative_int(row.get("size_bytes"), f"entries[{i}].size_bytes")
        access = _finite_number(row.get("last_access"), f"entries[{i}].last_access")
        pinned = row.get("pinned", False)
        if not isinstance(pinned, bool):
            raise TypeError(f"entries[{i}].pinned must be a bool")
        compatible, _ = _compare_entry(row.get("fp"), current_fp)
        if key in indexed:
            previous = indexed[key]
            size = max(size, previous.size_bytes)
            access = max(access, previous.last_access)
            pinned = pinned or previous.pinned
            compatible = compatible and previous.compatible
        indexed[key] = _Entry(key, size, access, pinned, compatible)
    return indexed


def plan_cache_eviction(
    entries: list[dict],
    *,
    current_fp: dict,
    max_total_bytes: int,
    max_entries: int = 256,
    high_water_ratio: float = 0.85,
    now: float | None = None,
) -> dict:
    """Return a deletion plan without accessing the filesystem or clock.

    Each key represents one file. For duplicate observations keep the largest
    size and latest access, honor any pin, and require all fingerprints to
    match. Eviction ties use ascending key order. kept_keys and
    retained_incompatible_keys follow first input order. now, if supplied,
    is echoed only as metadata.

    Both limits are nonnegative integers. The high-water ratio in [0, 1]
    controls when to check capacity. Exceeding it alone never forces eviction
    while projected bytes and count are within the two hard limits.
    """
    if not isinstance(entries, list):
        raise TypeError("entries must be a list")
    _nonnegative_int(max_total_bytes, "max_total_bytes")
    _nonnegative_int(max_entries, "max_entries")
    if not 0 <= _finite_number(high_water_ratio, "high_water_ratio") <= 1:
        raise ValueError("high_water_ratio must be between 0 and 1")
    if now is not None:
        _finite_number(now, "now")

    indexed = _index_entries(entries, _current_binding(current_fp))
    incompatible = []
    retained_incompatible = []
    candidates = []
    projected_bytes = 0
    for entry in indexed.values():
        if entry.pinned:
            if not entry.compatible:
                retained_incompatible.append(entry.key)
        elif entry.compatible:
            candidates.append(entry)
        else:
            incompatible.append(entry)
            continue
        projected_bytes += entry.size_bytes

    # A single insertion-ordered mapping defines both reason and deletion order.
    incompatible.sort(key=_LRU_ORDER)
    reasons = {entry.key: "incompatible" for entry in incompatible}
    projected_count = len(indexed) - len(reasons)
    if projected_bytes > max_total_bytes * high_water_ratio or projected_count > max_entries:
        candidates.sort(key=_LRU_ORDER)
        for entry in candidates:
            if projected_bytes <= max_total_bytes and projected_count <= max_entries:
                break
            reasons[entry.key] = "capacity"
            projected_bytes -= entry.size_bytes
            projected_count -= 1

    plan = {
        "evict_keys": list(reasons),
        "evict_reasons": reasons,
        "kept_keys": [key for key in indexed if key not in reasons],
        "retained_incompatible_keys": retained_incompatible,
        "unreclaimable_bytes": max(0, projected_bytes - max_total_bytes),
        "unreclaimable_count": max(0, projected_count - max_entries),
        "projected_bytes": projected_bytes,
        "projected_count": projected_count,
    }
    if now is not None:
        plan["now"] = now
    return plan
