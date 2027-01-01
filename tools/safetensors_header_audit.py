"""Validate a safetensors header and audit its byte layout before loading weights.

The first eight bytes encode the unsigned little-endian length N of a UTF-8
JSON object, including any trailing space padding. Check N against a 64 MiB
default limit before reading or decoding it. Duplicate keys at any depth and
invalid tensor or metadata fields raise SafetensorsFormatError. The first
unknown dtype is available in the exception's unknown_dtypes list.

Offsets count bytes from 8 + N. Each half-open interval [begin, end) must
have exactly the size implied by shape and dtype. A scalar has one element,
a zero dimension makes the tensor empty, and packed I4 takes (numel + 1) // 2
bytes, with the last half-byte unused for an odd element count.

Scan nonempty intervals in (begin, end, name) order. At each begin, retain
every earlier interval whose end is strictly greater than begin. Report one
pair per retained interval in scan order, including all nested overlaps.
Touching intervals do not overlap. Empty intervals contribute only to max_end.
Interior gaps use the greatest end seen so far and are informational.
alignment_gaps_bytes sums those gaps, excluding the trailing difference
trailing_bytes = data_region_size - max_end.
A report is ok iff there are no overlaps, no truncation, and either trailing
bytes are allowed or the data region ends exactly at max_end. trailing_bytes
is signed, while unaccounted_trailing_bytes counts only strict-mode excess.

For a prefix, complete_file=False assumes a data region of max_end bytes.
inspect_safetensors_file reads just the prefix by default and checks the
actual file size separately, detecting truncation without reading weights.
For N header bytes, T tensors and K overlapping pairs, bounded integer
arithmetic gives O(N + T log T + K) time and O(N + T + K) space. Each
active interval check either removes it once or emits a pair. K can reach
T * (T - 1) // 2 when all tensors overlap. Full reads also cost the payload
size in time and space. Payload contents are never interpreted.

Usage
    python tools/safetensors_header_audit.py model.safetensors --json
    python tools/safetensors_header_audit.py audit model.safetensors --full

Run the CPU tests from the repository root. Add -k BoundaryTests to run
only the boundary and stress cases.
    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p test_safetensors_header_audit.py -v

Exit codes are 0 for a clean layout, 2 for layout failures and 3 for format
or file errors. Errors are printed as JSON. --full reads the entire file.
"""

import argparse
import json
import math
import os
import struct


MAX_HEADER_BYTES = 64 * 1024 * 1024
DTYPE_BYTES = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E5M2": 1, "F8_E4M3": 1,
    "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
    "I32": 4, "U32": 4, "F32": 4,
    "I64": 8, "U64": 8, "F64": 8,
}


class SafetensorsFormatError(ValueError):
    """Malformed header or inconsistent tensor description."""

    def __init__(self, message, *, unknown_dtype=None):
        super().__init__(message)
        self.unknown_dtypes = [] if unknown_dtype is None else [unknown_dtype]


def _header_length(prefix, limit):
    if len(prefix) < 8:
        raise SafetensorsFormatError("missing or incomplete 8-byte length")
    n = struct.unpack_from("<Q", prefix, 0)[0]
    if n == 0 or n > limit:
        raise SafetensorsFormatError(f"invalid header length {n} (limit {limit})")
    return n


def _no_dup_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate json key {key!r}")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f"invalid JSON constant {value}")


def _decode_header(raw):
    try:
        header = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_no_dup_pairs,
            parse_constant=_reject_constant,
        )
    except (ValueError, RecursionError) as exc:
        # UnicodeDecodeError and JSONDecodeError both derive from ValueError.
        raise SafetensorsFormatError(str(exc)) from exc
    if not isinstance(header, dict):
        raise SafetensorsFormatError("header must be a JSON object")
    return header


def _nonnegative_ints(values):
    return isinstance(values, list) and all(type(x) is int and x >= 0 for x in values)


def _tensor(name, entry):
    if not isinstance(entry, dict):
        raise SafetensorsFormatError(f"{name!r} must be a tensor object")
    dtype = entry.get("dtype")
    if not isinstance(dtype, str):
        raise SafetensorsFormatError(f"{name!r} requires a string dtype")
    if dtype != "I4" and dtype not in DTYPE_BYTES:
        raise SafetensorsFormatError(
            f"{name!r} has unknown dtype {dtype!r}", unknown_dtype=dtype
        )
    shape = entry.get("shape")
    if not _nonnegative_ints(shape):
        raise SafetensorsFormatError(f"{name!r} has invalid shape")
    offsets = entry.get("data_offsets")
    if not _nonnegative_ints(offsets) or len(offsets) != 2 or offsets[0] > offsets[1]:
        raise SafetensorsFormatError(f"{name!r} has invalid data_offsets")
    begin, end = offsets
    span = end - begin

    if 0 in shape:
        numel = 0
    else:
        # Even I4 cannot fit more than 2 * span elements. Bound the product
        # before multiplying a long list of large, attacker-supplied dimensions.
        min_exponent = sum(dim.bit_length() - 1 for dim in shape)
        if min_exponent >= (2 * span).bit_length():
            raise SafetensorsFormatError(f"{name!r} shape exceeds byte span")
        numel = math.prod(shape)
    expected = (numel + 1) // 2 if dtype == "I4" else numel * DTYPE_BYTES[dtype]
    if span != expected:
        raise SafetensorsFormatError(f"{name!r} byte span disagrees with shape and dtype")
    return {
        "dtype": dtype,
        "shape": shape,
        "numel": numel,
        "expected_bytes": expected,
        "begin": begin,
        "end": end,
    }


def _layout(tensors):
    intervals = sorted(
        (t["begin"], t["end"], name)
        for name, t in tensors.items()
        if t["begin"] < t["end"]
    )
    overlaps = []
    gaps = []
    covered_end = 0
    active = []
    for i, (begin, end, name) in enumerate(intervals):
        if i and begin > covered_end:
            gaps.append({
                "begin": covered_end,
                "end": begin,
                "gap_bytes": begin - covered_end,
            })
        active = [prior for prior in active if prior[0] > begin]
        for prev_end, prev_name in active:
            overlaps.append({
                "a": prev_name,
                "b": name,
                "overlap_bytes": min(prev_end, end) - begin,
            })
        active.append((end, name))
        covered_end = max(covered_end, end)
    return {
        "max_end": max((t["end"] for t in tensors.values()), default=0),
        "overlaps": overlaps,
        "gaps": gaps,
        "alignment_gaps_bytes": sum(gap["gap_bytes"] for gap in gaps),
    }


def _apply_size(report, data_region_size, strict_trailing):
    trailing = data_region_size - report["max_end"]
    report.update(
        data_region_size=data_region_size,
        trailing_bytes=trailing,
        truncated_data=trailing < 0,
        unaccounted_trailing_bytes=max(0, trailing) if strict_trailing else 0,
        ok=not report["overlaps"] and trailing >= 0 and (not strict_trailing or trailing == 0),
    )


def parse_safetensors_header(
    data: bytes | bytearray | memoryview,
    *,
    max_header_bytes: int = MAX_HEADER_BYTES,
    complete_file: bool = True,
    strict_trailing: bool = True,
) -> dict:
    """Parse a file or prefix and return tensor descriptions and layout findings."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise SafetensorsFormatError("data must be bytes, bytearray or memoryview")
    try:
        view = memoryview(data)
        if view.ndim != 1 or view.itemsize != 1:
            view = view.cast("B")
    except (TypeError, ValueError) as exc:
        raise SafetensorsFormatError("cannot view data as bytes") from exc
    n = _header_length(view[:8].tobytes(), max_header_bytes)
    data_start = 8 + n
    if data_start > len(view):
        raise SafetensorsFormatError("truncated JSON header")
    header = _decode_header(view[8:data_start].tobytes())
    metadata = header.get("__metadata__", {})
    if not isinstance(metadata, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in metadata.items()
    ):
        raise SafetensorsFormatError("__metadata__ must map strings to strings")
    tensors = {
        name: _tensor(name, header[name])
        for name in sorted(header)
        if name != "__metadata__"
    }
    report = {
        "n_header": n,
        "tensor_count": len(tensors),
        "tensors": tensors,
        "has_metadata": "__metadata__" in header,
        "metadata": metadata,
        **_layout(tensors),
    }
    size = len(view) - data_start if complete_file else report["max_end"]
    _apply_size(report, size, strict_trailing)
    return report


def inspect_safetensors_file(
    path,
    *,
    read_header_only: bool = True,
    max_header_bytes: int = MAX_HEADER_BYTES,
    strict_trailing: bool = True,
) -> dict:
    """Audit a file, using its size for coverage even when only reading the header."""
    # Unbuffered reads prevent read-ahead into the weights on small headers.
    with open(path, "rb", buffering=0) as stream:
        prefix = stream.read(8)
        n = _header_length(prefix, max_header_bytes)
        if read_header_only:
            size = os.path.getsize(path) - (8 + n)
            if size < 0:
                raise SafetensorsFormatError("truncated JSON header")
            data = prefix + stream.read(n)
        else:
            stream.seek(0)
            data = stream.read()

    report = parse_safetensors_header(
        data,
        max_header_bytes=max_header_bytes,
        complete_file=not read_header_only,
        strict_trailing=strict_trailing,
    )
    if read_header_only:
        _apply_size(report, size, strict_trailing)
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        usage="%(prog)s [-h] [--full] [--json] [audit] PATH",
        description="Audit a safetensors header and layout.",
    )
    parser.add_argument("paths", nargs="+", metavar="PATH", help="file path, optionally after audit")
    parser.add_argument("--full", action="store_true", help="read the entire file")
    parser.add_argument("--json", action="store_true", help="print the complete JSON report")
    args = parser.parse_args(None if argv is None else [os.fspath(arg) for arg in argv])
    if len(args.paths) != 1 and not (len(args.paths) == 2 and args.paths[0] == "audit"):
        parser.error("expected [audit] PATH")
    try:
        report = inspect_safetensors_file(args.paths[-1], read_header_only=not args.full)
        if args.json:
            # A derived numel can exceed Python's integer-to-string digit limit.
            output = json.dumps(report, sort_keys=True)
        else:
            status = "OK" if report["ok"] else "FAIL"
            output = (
                f"{status} tensors={report['tensor_count']} overlaps={len(report['overlaps'])} "
                f"alignment_gaps_bytes={report['alignment_gaps_bytes']} "
                f"trailing_bytes={report['trailing_bytes']}"
            )
    except (ValueError, OSError) as exc:
        error = {"ok": False, "error": str(exc)}
        if isinstance(exc, SafetensorsFormatError) and exc.unknown_dtypes:
            error["unknown_dtypes"] = exc.unknown_dtypes
        print(json.dumps(error))
        return 3

    print(output)
    return 0 if report["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
