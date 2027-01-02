"""CPU-only oracle for VMM byte ranges and cuMemSetAccess.

Every mapping describes [start, start + size). Each operation returns a dict
whose "mappings" list is independent of its input, sorted and disjoint. Touching
segments coalesce only when both handle and access match. map_range starts at
READWRITE (3) by default, or NONE (0) with static_readwrite=False.

unmap_range requires one input segment to contain the entire request. In
contrast, set_access can span any number of adjacent segments, including parts
of the first and last. Even a one-byte gap is invalid. Access changes default
to byte alignment. Pass page_alignment=4096 to require 4 KiB boundaries.

validate_access_desc can check every entry against one expected device.
A supplied device ID can be both invalid and a mismatch with a valid target.
set_access validates the whole list and then selects the requested device
from it, so other devices may have different flags. Conflicting permissions
for the selected device are ambiguous and rejected. Invalid requests raise
ValueError before the support check. A valid request returns error 801 unless
supported=True explicitly enables simulated changes for an expected_device.

Run the following example in a Python session at the repository root.

    >>> from tools.vmem_access_window_model import map_range, unmap_range, set_access, PROT_READ
    >>> state = map_range([], 0, 8192, 4096, "chunk")["mappings"]
    >>> descs = [{"device": 0, "flags": PROT_READ}]
    >>> set_access(state, 0, 4096, descs)["error_code"]
    801
    >>> result = set_access(state, 0, 4096, descs, expected_device=0, supported=True)
    >>> [m["access"] for m in result["mappings"]]
    [1, 3]
    >>> unmap_range(result["mappings"], 0, 4096)["mappings"]
    [{'start': 4096, 'size': 4096, 'handle': 'chunk', 'access': 3}]

Run the CPU tests from the repository root. The fixed seed 20270102 reproduces
1,000 operations on 32 pages of 4 KiB each. Every step checks coverage against
a set of page numbers, verifies each page's handle and permissions, and checks
that adjacent compatible segments have merged.

    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p "test_vmem_access_window_model.py" -v
"""

from copy import deepcopy
from operator import itemgetter


PROT_NONE = 0
PROT_READ = 1
PROT_READWRITE = 3

ERROR_SUCCESS = 0
ERROR_INVALID_VALUE = 1
ERROR_INVALID_DEVICE = 200
ERROR_NOT_SUPPORTED = 801


def _integer(value: object, minimum: int = 0) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


def _valid_flags(value: object) -> bool:
    return _integer(value) and value in (PROT_NONE, PROT_READ, PROT_READWRITE)


def validate_access_desc(
    descs: list[dict], expected_device: int | None = None
) -> list[str]:
    """Return all descriptor errors. An empty result means every entry is valid."""
    if not isinstance(descs, list):
        return ["descs type must be list"]
    if not descs:
        return ["descs empty"]

    errors = []
    check_device = _integer(expected_device)
    if expected_device is not None and not check_device:
        errors.append("invalid expected_device")
    for index, desc in enumerate(descs):
        label = f"descs[{index}]"
        if not isinstance(desc, dict):
            errors.append(f"{label} type must be dict")
            continue
        if desc.keys() != {"device", "flags"}:
            errors.append(f"{label} requires exactly device and flags")
        device = desc.get("device")
        valid_device = _integer(device)
        if not valid_device:
            errors.append(f"{label} invalid device")
        if check_device and "device" in desc and (not valid_device or device != expected_device):
            errors.append(f"{label} device_mismatch")
        if not _valid_flags(desc.get("flags")):
            errors.append(f"{label} invalid flags")
    return errors


def _range_end(base: int, size: int, alignment: int = 1) -> int:
    if not _integer(base) or not _integer(size, 1):
        raise ValueError("base must be a nonnegative integer and size a positive integer")
    if not _integer(alignment, 1):
        raise ValueError("alignment must be a positive integer")
    if base % alignment or size % alignment:
        raise ValueError("misaligned base or size")
    return base + size


def _ordered(mappings: list[dict]) -> list[dict]:
    """Validate the input without merging boundaries needed by unmap_range."""
    if not isinstance(mappings, list):
        raise ValueError("mappings must be a list")
    for m in mappings:
        if not isinstance(m, dict) or m.keys() != {"start", "size", "handle", "access"}:
            raise ValueError("invalid mapping fields")
        _range_end(m["start"], m["size"])
        if not isinstance(m["handle"], str) or not m["handle"]:
            raise ValueError("handle must be a nonempty string")
        if not _valid_flags(m["access"]):
            raise ValueError("invalid mapping access")

    ordered = sorted(mappings, key=itemgetter("start"))
    end = 0
    for m in ordered:
        if m["start"] < end:
            raise ValueError("overlapping mappings")
        end = m["start"] + m["size"]
    return ordered


def _normalize(ordered: list[dict]) -> list[dict]:
    """Copy disjoint segments in address order and merge compatible neighbors."""
    result = []
    for m in ordered:
        if result:
            last = result[-1]
            if (
                last["start"] + last["size"] == m["start"]
                and last["handle"] == m["handle"]
                and last["access"] == m["access"]
            ):
                last["size"] += m["size"]
                continue
        result.append(deepcopy(m))
    return result


def map_range(
    mappings: list[dict], base: int, size: int, granularity: int,
    chunk_handle: str, static_readwrite: bool = True,
) -> dict:
    """Insert an aligned mapping, rejecting any overlap with existing bytes."""
    _range_end(base, size, granularity)
    if not isinstance(static_readwrite, bool):
        raise ValueError("static_readwrite must be bool")
    if not isinstance(mappings, list):
        raise ValueError("mappings must be a list")
    new = {
        "start": base, "size": size, "handle": chunk_handle,
        "access": PROT_READWRITE if static_readwrite else PROT_NONE,
    }
    return {"mappings": _normalize(_ordered([*mappings, new]))}


def _replace(
    ordered: list[dict], base: int, end: int, flags: int | None
) -> list[dict]:
    """Replace only intersecting bytes. None removes them, while zero protects them."""
    parts = []
    for m in ordered:
        start = m["start"]
        stop = start + m["size"]
        left, right = max(start, base), min(stop, end)
        if left >= right:
            parts.append(m)
            continue
        if start < left:
            parts.append({**m, "size": left - start})
        if flags is not None:
            parts.append({**m, "start": left, "size": right - left, "access": flags})
        if right < stop:
            parts.append({**m, "start": right, "size": stop - right})
    return _normalize(parts)


def unmap_range(mappings: list[dict], base: int, size: int) -> dict:
    """Remove bytes from one segment, preserving both surviving sides if present."""
    end = _range_end(base, size)
    ordered = _ordered(mappings)
    if not any(m["start"] <= base and end <= m["start"] + m["size"] for m in ordered):
        raise ValueError("unmap requires coverage by a single mapping")
    return {"mappings": _replace(ordered, base, end, None)}


def _require_coverage(ordered: list[dict], base: int, end: int) -> None:
    cursor = base
    for m in ordered:
        if m["start"] > cursor:
            break
        cursor = max(cursor, m["start"] + m["size"])
        if cursor >= end:
            return
    raise ValueError("access range contains unmapped bytes")


def set_access(
    mappings: list[dict], base: int, size: int, descs: list[dict], *,
    expected_device: int | None = None, supported: bool = False, page_alignment: int = 1,
) -> dict:
    """Validate the whole request before reporting 801 or applying any changes."""
    errors = validate_access_desc(descs)
    if errors:
        raise ValueError(", ".join(errors))
    if not isinstance(supported, bool):
        raise ValueError("supported must be bool")
    flags = None
    if expected_device is not None or supported:
        if not _integer(expected_device):
            raise ValueError("expected_device must be a nonnegative integer")
        matches = {d["flags"] for d in descs if d["device"] == expected_device}
        if not matches:
            raise ValueError("device_mismatch")
        if len(matches) > 1:
            raise ValueError("conflicting flags for expected_device")
        flags = matches.pop()

    end = _range_end(base, size, page_alignment)
    ordered = _ordered(mappings)
    _require_coverage(ordered, base, end)
    if not supported:
        return {
            "ok": False,
            "error_code": ERROR_NOT_SUPPORTED,
            "mappings": _normalize(ordered),
            "effective_flags": None,
            "reason": "protection_change_not_implemented",
        }
    return {
        "ok": True,
        "error_code": ERROR_SUCCESS,
        "mappings": _replace(ordered, base, end, flags),
        "effective_flags": flags,
        "reason": "ok",
    }
