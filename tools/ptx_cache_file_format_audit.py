"""Audit the PTX .a770bin layout and model publication entirely in memory.

src/ptx/ocloc_compiler.cpp writes a packed little-endian CacheFileHeader.
Four uint32_t fields and two uint64_t fields occupy 32 bytes. Offset 24
starts ocl_len, the last eight bytes. The body contains fixed-width opaque
kernel records, binary bytes and OpenCL source bytes, without padding.
Supply the record width for the ABI under test, even with zero kernels.
Encode source text before packing. The ocl_len field counts bytes and the
reader preserves the original encoding and line endings. Use integer 0 or
1 for is_spirv. Boolean flags are rejected.

The C++ writer currently emits v1. The default reader policy models an
upgrade to v2 with the same layout. A well-formed v1 remains inspectable.
Run this example in Python from the repository root.

    from tools.ptx_cache_file_format_audit import (
        build_cache_file, parse_and_validate_cache_file,
    )
    source = "/* 示例 */ __kernel void noop(void) {}".encode("utf-8")
    raw = build_cache_file(version=1, is_spirv=0, kernel_metas=[b"ab"],
                           binary=b"bin", ocl_source=source, meta_record_size=2)
    result = parse_and_validate_cache_file(raw, meta_record_size=2)
    # result["ok"] is True and result["cache_hit_eligible"] is False.
    assert result["ocl_source"] == source

simulate_atomic_cache_store updates a caller-owned dict. Retrying a save
with the same PID overwrites any interrupted temporary file. A successful
rename consumes it. Pass basenames and a set of live integer PIDs to
plan_orphan_tmp_cleanup. It accepts decimal suffixes of any length, with
zero written as 0 and no leading zeros. Neither operation consults the
filesystem or the OS process table.

Run only this module's CPU tests from the repository root.

    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p "test_ptx_cache_file_format_audit.py" -v
"""

from decimal import Decimal
import os
import re
import struct


CACHE_MAGIC = 0x31435450
HEADER_FORMAT = "<IIIIQQ"
_HEADER = struct.Struct(HEADER_FORMAT)
HEADER_SIZE = _HEADER.size
_FIELDS = ("magic", "version", "is_spirv", "kernel_count", "binary_size", "ocl_len")
_MAX_KERNELS = 65536  # load_cache_entry checks this before allocating records.
_TMP_PATTERN = re.compile(r"[0-9a-f]{64}\.a770bin\.tmp(0|[1-9][0-9]*)")


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_record_size(meta_record_size: int) -> None:
    if not _is_int(meta_record_size) or meta_record_size < 0:
        raise ValueError("meta_record_size must be a nonnegative integer")


def build_cache_file(
    *,
    version: int,
    is_spirv: int,
    kernel_metas: list[bytes],
    binary: bytes,
    ocl_source: bytes,
    meta_record_size: int,
    magic: int = CACHE_MAGIC,
) -> bytes:
    """Serialize one entry in save_cache_entry order, preserving all raw bytes."""
    _check_record_size(meta_record_size)
    if not _is_int(version) or not 1 <= version <= 0xFFFFFFFF:
        raise ValueError("version must be a positive uint32")
    if not _is_int(is_spirv) or is_spirv not in (0, 1):
        raise ValueError("is_spirv must be integer 0 or 1")
    if not _is_int(magic) or not 0 <= magic <= 0xFFFFFFFF:
        raise ValueError("magic must be a uint32")
    if not isinstance(binary, bytes) or not isinstance(ocl_source, bytes):
        raise ValueError("binary and ocl_source must be bytes")
    for index, meta in enumerate(kernel_metas):
        if not isinstance(meta, bytes) or len(meta) != meta_record_size:
            raise ValueError(f"kernel_metas[{index}] must be bytes of length {meta_record_size}")

    header = _HEADER.pack(magic, version, is_spirv, len(kernel_metas), len(binary), len(ocl_source))
    return b"".join((header, *kernel_metas, binary, ocl_source))


def parse_and_validate_cache_file(
    raw: bytes,
    *,
    supported_version: int = 2,
    meta_record_size: int,
    expected_magic: int = CACHE_MAGIC,
) -> dict:
    """Return diagnostics and any complete header. Only valid entries expose a body.

    An invalid record width raises ValueError even if the input is malformed.
    A positive version mismatch alone keeps ok true and prevents a cache hit.
    """
    _check_record_size(meta_record_size)
    errors = []
    result = {
        "ok": False,
        "errors": errors,
        "header": None,
        "kernel_metas": [],
        "binary": None,
        "ocl_source": None,
        "cache_hit_eligible": False,
    }
    if not isinstance(raw, bytes):
        errors.append("raw must be bytes")
        return result
    if len(raw) < HEADER_SIZE:
        errors.append(f"truncated header: expected {HEADER_SIZE} bytes, got {len(raw)}")
        return result

    fields = _HEADER.unpack_from(raw)
    result["header"] = dict(zip(_FIELDS, fields))
    magic, version, is_spirv, count, binary_size, ocl_len = fields
    if magic != expected_magic:
        errors.append(f"bad magic: expected {expected_magic:#010x}, got {magic:#010x}")
    if version == 0:
        errors.append("version must be at least 1")
    if is_spirv not in (0, 1):
        errors.append(f"invalid is_spirv: {is_spirv}")
    if count > _MAX_KERNELS:
        errors.append(f"kernel_count {count} exceeds {_MAX_KERNELS}")

    # Python integers preserve the full sum even for two maximal uint64 lengths.
    binary_start = HEADER_SIZE + count * meta_record_size
    ocl_start = binary_start + binary_size
    expected = ocl_start + ocl_len
    if len(raw) != expected:
        reason = "truncated file" if len(raw) < expected else "trailing data"
        try:
            size_text = str(expected)
        except ValueError:
            # A caller-supplied width can exceed Python's decimal digit limit.
            size_text = hex(expected)
        errors.append(f"{reason}: expected {size_text} bytes, got {len(raw)}")
    if errors:
        return result

    # Iterating by count also handles a simulated record width of zero.
    offset = HEADER_SIZE
    for _ in range(count):
        result["kernel_metas"].append(raw[offset:offset + meta_record_size])
        offset += meta_record_size
    result.update(
        ok=True,
        binary=raw[binary_start:ocl_start],
        ocl_source=raw[ocl_start:],
        cache_hit_eligible=(version == supported_version),
    )
    return result


def _pid_text(pid: int) -> str:
    """Keep simulated PID suffixes in decimal even above Python's int digit limit."""
    try:
        return str(pid)
    except ValueError:
        # Decimal constructs the full integer exactly, independent of context precision.
        return format(Decimal(pid), "f")


def simulate_atomic_cache_store(
    fs: dict,
    cache_dir: str,
    filename: str,
    payload: bytes,
    pid: int,
    fail_stage: str | None = None,
) -> dict:
    """Model one save using os.path.join(cache_dir, basename) as each fs key.

    Return exactly published (bool), tmp_name (basename) and
    final_unchanged_or_new (bool, including an originally absent final).
    None publishes the complete payload and consumes the temporary file.
    before_write_tmp leaves fs untouched. after_write_tmp_before_rename
    models interruption after closing the file. during_rename models a
    failed MoveFileExA with MOVEFILE_REPLACE_EXISTING. Both latter failures
    leave the complete temporary file and preserve the old destination.
    """
    if fail_stage not in (None, "before_write_tmp", "after_write_tmp_before_rename", "during_rename"):
        raise ValueError("unknown fail_stage")
    if not _is_int(pid) or pid < 0:
        raise ValueError("pid must be a nonnegative integer")
    if not isinstance(payload, bytes):
        raise ValueError("payload must be bytes")

    tmp_name = f"{filename}.tmp{_pid_text(pid)}"
    tmp_path = os.path.join(cache_dir, tmp_name)
    final_path = os.path.join(cache_dir, filename)
    old = fs.get(final_path)
    if fail_stage != "before_write_tmp":
        fs[tmp_path] = payload
    if fail_stage is None:
        fs[final_path] = fs.pop(tmp_path)

    return {
        "published": fail_stage is None,
        "tmp_name": tmp_name,
        "final_unchanged_or_new": fs.get(final_path) in (old, payload),
    }


def plan_orphan_tmp_cleanup(filenames: list[str], live_pids: set[int]) -> list[str]:
    """Return sorted orphan basenames with a lowercase digest and canonical ASCII PID."""
    # Compare decimal text directly so even a very long suffix needs no int conversion.
    live = {_pid_text(pid) for pid in live_pids}
    orphans = []
    for name in filenames:
        match = _TMP_PATTERN.fullmatch(name)
        if match and match[1] not in live:
            orphans.append(name)
    return sorted(orphans)
