"""Read XLUDA PTX .a770bin entries and audit a cache without loading GPU code.

Source of truth: src/ptx/ocloc_compiler.cpp, CacheFileHeader, load_cache_entry
and save_cache_entry. The Windows target writes little-endian object bytes.
Offsets below are in bytes from the beginning of each respective struct.

    #pragma pack(push, 1)
    struct CacheFileHeader {              // sizeof = 32
        uint32_t magic;                   //  0  kCacheMagic = 0x31435450 ("PTC1")
        uint32_t version;                 //  4  kCacheVersion = 1
        uint32_t is_spirv;                //  8
        uint32_t kernel_count;            // 12
        uint64_t binary_size;             // 16
        uint64_t ocl_len;                 // 24
    };
    #pragma pack(pop)

include/cuda_a770/a770_ptx_abi.h uses natural alignment (4 here), no pack
pragma, and defines A770_MAX_KERNEL_PARAMS as 64.

    typedef struct a770_kernel_meta_s {   // sizeof = 860
        char name[256];                   //   0
        uint32_t num_params;              // 256
        uint32_t req_sub_group_size;      // 260
        uint32_t uses_dynamic_smem;       // 264
        uint32_t static_smem_bytes;       // 268
        uint32_t uses_fp64;               // 272
        uint32_t uses_warp_ops;           // 276
        uint32_t uses_mma;                // 280
        uint32_t arg_sizes[64];           // 284
        uint32_t arg_offsets[64];         // 540
        uint8_t  arg_is_ptr[64];          // 796
    } a770_kernel_meta_t;

The loader requires kernel_count <= 65536 and raw.size() == need, where

    size_t meta_bytes = static_cast<size_t>(hdr.kernel_count) * sizeof(a770_kernel_meta_t);
    size_t need = sizeof(hdr) + meta_bytes + static_cast<size_t>(hdr.binary_size) + static_cast<size_t>(hdr.ocl_len);

The records, binary and OCL bytes are contiguous, with no inter-section
padding or extra terminator. Python integer arithmetic prevents wraparound.
load_cache_entry accepts zero kernels. In that case the binary starts at
offset 32 and the exact length is 32 + binary_size + ocl_len.
The tests independently check both layouts against ctypes sizes and offsets.

parse_a770bin preserves C++ field names and integer values. Each meta dict
includes all 64 slots per array, a UTF-8 display name up to the first NUL,
and name_hex for the full inline char array. binary_offset and ocl_offset
are absolute. binary_bytes and ocl_bytes count available bytes within the
declared ranges. sha256 covers the entire input. No payload slices are kept.
With strict_size=False, ok means decoding succeeded. Check size_matches for
an exact length. Invalid headers and incomplete meta arrays always raise.

The directory audit applies the same structural checks, in sorted relative
path component order. It skips links and does not validate GPU instructions.
all_scanned_valid describes the scanned files. ok additionally requires an
existing directory and a complete scan. problem_paths holds at most 20
relative paths. A read error adds an io_error count. A traversal error sets
truncated and scan_error. Both limits must be nonnegative integers.
An empty directory passes with zero files. A missing one fails with
exists=False. Files larger than max_bytes_per_file count as oversized
without being opened. Each scanned file contributes exactly one status.

Parsing costs O(file bytes) time including hashing and O(kernel_count) extra
space. Auditing reads one bounded file at a time and avoids building decoded
records. It sorts each visited directory of d entries in O(d log d) time,
retaining pending entries along the active path. It looks ahead one file
to detect truncation.

CLI (JSON, exit 0 for a complete clean audit, 1 otherwise):
    python -B tools/ptx_cache_index.py CACHE_DIR
    python -B tools/ptx_cache_index.py CACHE_DIR --max-files 50 --max-bytes-per-file 16777215

The second command matches the read-only test sample (up to 50 files,
each read limited to less than 16 MiB). If more entries remain, truncated
is true and the CLI exits 1 even when all 50 scanned files are valid.

Run the CPU-only tests from the repository root:
    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p "test_ptx_cache_index.py" -v

The suite checks individual fields with distinct prime sentinels and prints
the status counts for the optional local cache at G:/cuda-a770-testbed/cache.
"""

import argparse
import hashlib
import json
import operator
import os
from pathlib import Path
import struct


_MAGIC = 0x31435450
_VERSION = 1
_MAX_KERNELS = 65536
_MAX_PARAMS = 64
_MAX_FILES = 200
_MAX_BYTES = 64 * 1024 * 1024


def _layout(fields):
    """Derive byte offsets and the unpacker from one explicit, unpadded layout."""
    fmt = "<"
    offsets = {}
    for name, code in fields:
        offsets[name] = struct.calcsize(fmt)
        fmt += code
    return struct.Struct(fmt), offsets


_HEADER, _HEADER_OFFSETS = _layout([
    ("magic", "I"),
    ("version", "I"),
    ("is_spirv", "I"),
    ("kernel_count", "I"),
    ("binary_size", "Q"),
    ("ocl_len", "Q"),
])
_META_SCALARS = (
    "num_params", "req_sub_group_size", "uses_dynamic_smem", "static_smem_bytes",
    "uses_fp64", "uses_warp_ops", "uses_mma",
)
_META_ARRAYS = (("arg_sizes", "I"), ("arg_offsets", "I"), ("arg_is_ptr", "B"))
_META, _META_OFFSETS = _layout([
    ("name", "256s"),
    *((name, "I") for name in _META_SCALARS),
    *((name, f"{_MAX_PARAMS}{code}") for name, code in _META_ARRAYS),
])


def cache_layout_info() -> dict:
    """Return the ABI constants, struct.Struct unpackers and byte offsets."""
    return {
        "magic": _MAGIC,
        "version": _VERSION,
        "header_struct_size": _HEADER.size,
        "meta_struct_size": _META.size,
        "field_names": list(_HEADER_OFFSETS),
        "header_struct": _HEADER,
        "meta_struct": _META,
        "header_offsets": _HEADER_OFFSETS.copy(),
        "meta_offsets": _META_OFFSETS.copy(),
    }


class CacheFormatError(ValueError):
    status = "other_format_error"


class TruncatedHeaderError(CacheFormatError):
    status = "truncated_header"


class BadMagicError(CacheFormatError):
    status = "bad_magic"


class BadVersionError(CacheFormatError):
    status = "bad_version"


class KernelCountError(CacheFormatError):
    """The header declares more kernels than the C++ loader accepts."""


class SizeMismatchError(CacheFormatError):
    status = "size_mismatch"


def _parse_header(data: bytes, *, strict_size: bool) -> dict:
    """Check every loader invariant before trusting any variable-length data."""
    actual = len(data)
    if actual < _HEADER.size:
        raise TruncatedHeaderError(f"truncated header: {actual} bytes")
    hdr = dict(zip(_HEADER_OFFSETS, _HEADER.unpack_from(data), strict=True))
    if hdr["magic"] != _MAGIC:
        raise BadMagicError("bad magic")
    if hdr["version"] != _VERSION:
        raise BadVersionError(f"unsupported version {hdr['version']}")
    if hdr["kernel_count"] > _MAX_KERNELS:
        raise KernelCountError(f"kernel_count exceeds {_MAX_KERNELS}")

    meta_bytes = hdr["kernel_count"] * _META.size
    binary_offset = _HEADER.size + meta_bytes
    if binary_offset > actual:
        raise SizeMismatchError("truncated kernel metadata")
    expected = _HEADER.size + meta_bytes + hdr["binary_size"] + hdr["ocl_len"]
    if strict_size and expected != actual:
        raise SizeMismatchError(f"size mismatch: expected {expected} bytes, got {actual}")

    ocl_offset = binary_offset + hdr["binary_size"]
    return {
        **hdr,
        "ok": True,
        "header_bytes": _HEADER.size,
        "meta_bytes": meta_bytes,
        "expected_total_bytes": expected,
        "actual_bytes": actual,
        "size_matches": expected == actual,
        "binary_offset": binary_offset,
        "binary_bytes": min(hdr["binary_size"], actual - binary_offset),
        "ocl_offset": ocl_offset,
        "ocl_bytes": min(hdr["ocl_len"], max(0, actual - ocl_offset)),
    }


def _parse_meta(data: bytes, offset: int) -> dict:
    fields = _META.unpack_from(data, offset)
    raw_name = fields[0]
    record = {
        "name": raw_name.partition(b"\0")[0].decode("utf-8", errors="replace"),
        "name_hex": raw_name.hex(),
    }
    index = 1
    for name in _META_SCALARS:
        record[name] = fields[index]
        index += 1
    for name, _ in _META_ARRAYS:
        record[name] = fields[index:index + _MAX_PARAMS]
        index += _MAX_PARAMS
    return record


def parse_a770bin(data: bytes, *, strict_size: bool = True) -> dict:
    """Decode one cache entry or raise CacheFormatError for invalid input."""
    result = _parse_header(data, strict_size=strict_size)
    result["meta"] = [
        _parse_meta(data, offset)
        for offset in range(_HEADER.size, result["binary_offset"], _META.size)
    ]
    result["sha256"] = hashlib.sha256(data).hexdigest()
    return result


def _cache_files(directory: Path):
    # Depth-first order on sorted components lets us stop before later subtrees.
    with os.scandir(directory) as entries:
        ordered = sorted(entries, key=lambda entry: entry.name)
    for entry in ordered:
        if entry.is_dir(follow_symlinks=False):
            if os.name != "nt" or not os.path.isjunction(entry.path):
                yield from _cache_files(Path(entry.path))
        elif Path(entry.name).match("*.a770bin") and entry.is_file(follow_symlinks=False):
            yield Path(entry.path)


def _file_status(path: Path, limit: int) -> str:
    try:
        size = path.stat().st_size
        if size > limit:
            return "oversized"
        with path.open("rb") as stream:
            # Bound the read even if the cache writer replaces the file.
            data = stream.read(size)
            if len(data) != size or stream.read(1):
                return "io_error"
        header = _parse_header(data, strict_size=False)
        return "valid" if header["size_matches"] else "size_mismatch"
    except CacheFormatError as exc:
        return exc.status
    except OSError:
        return "io_error"


def audit_cache_directory(
    cache_dir, *, max_files: int = _MAX_FILES, max_bytes_per_file: int = _MAX_BYTES
) -> dict:
    """Audit up to max_files regular cache entries, with a per-file read limit."""
    max_files = operator.index(max_files)
    max_bytes_per_file = operator.index(max_bytes_per_file)
    if max_files < 0 or max_bytes_per_file < 0:
        raise ValueError("audit limits must be nonnegative")
    root = Path(cache_dir)
    counts = dict.fromkeys((
        "valid", "bad_magic", "bad_version", "size_mismatch", "truncated_header",
        "oversized", "other_format_error",
    ), 0)
    problems = []
    report = {
        "exists": False,
        "ok": False,
        "all_scanned_valid": False,
        "files_scanned": 0,
        "truncated": False,
        "counts_by_status": counts,
        "problem_paths": problems,
    }
    try:
        report["exists"] = root.is_dir()
        if not report["exists"]:
            return report
        for path in _cache_files(root):
            if report["files_scanned"] == max_files:
                report["truncated"] = True
                break
            status = _file_status(path, max_bytes_per_file)
            counts[status] = counts.get(status, 0) + 1
            report["files_scanned"] += 1
            if status != "valid" and len(problems) < 20:
                problems.append(path.relative_to(root).as_posix())
    except OSError as exc:
        report["truncated"] = True
        report["scan_error"] = str(exc)

    report["all_scanned_valid"] = counts["valid"] == report["files_scanned"]
    report["ok"] = report["all_scanned_valid"] and not report["truncated"]
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Audit an XLUDA PTX cache directory.")
    parser.add_argument("cache_dir", type=Path)
    parser.add_argument("--max-files", type=int, default=_MAX_FILES)
    parser.add_argument("--max-bytes-per-file", type=int, default=_MAX_BYTES)
    args = parser.parse_args(argv)
    if args.max_files < 0 or args.max_bytes_per_file < 0:
        parser.error("audit limits must be nonnegative")
    report = audit_cache_directory(
        args.cache_dir, max_files=args.max_files, max_bytes_per_file=args.max_bytes_per_file
    )
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
