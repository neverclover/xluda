"""Independent Windows ABI fixtures for the XLUDA PTX cache reader."""

from contextlib import redirect_stdout
import ctypes
import hashlib
import importlib.util
import io
from itertools import islice
import json
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch


spec = importlib.util.spec_from_file_location(
    "_xluda_ptx_cache_index_under_test",
    Path(__file__).resolve().parents[2] / "tools/ptx_cache_index.py",
)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


class CacheFileHeader(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("magic", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("is_spirv", ctypes.c_uint32),
        ("kernel_count", ctypes.c_uint32),
        ("binary_size", ctypes.c_uint64),
        ("ocl_len", ctypes.c_uint64),
    ]


class KernelMeta(ctypes.Structure):
    _fields_ = [
        ("name", ctypes.c_char * 256),
        ("num_params", ctypes.c_uint32),
        ("req_sub_group_size", ctypes.c_uint32),
        ("uses_dynamic_smem", ctypes.c_uint32),
        ("static_smem_bytes", ctypes.c_uint32),
        ("uses_fp64", ctypes.c_uint32),
        ("uses_warp_ops", ctypes.c_uint32),
        ("uses_mma", ctypes.c_uint32),
        ("arg_sizes", ctypes.c_uint32 * 64),
        ("arg_offsets", ctypes.c_uint32 * 64),
        ("arg_is_ptr", ctypes.c_uint8 * 64),
    ]


MAGIC = 0x31435450
HEADER = struct.Struct("<IIIIQQ")
META = struct.Struct("<256s7I64I64I64B")
BINARY = bytes([3, 2, 35, 7, 0, 255, 8])
OCL = b"kernel void k(){}"
SIZES = (8, 4) + (0,) * 62
OFFSETS = (0, 8) + (0,) * 62
POINTERS = (1,) + (0,) * 63
VALID = (
    HEADER.pack(MAGIC, 1, 1, 2, len(BINARY), len(OCL))
    + META.pack(b"vadd", 2, 16, 1, 512, 1, 0, 1, *SIZES, *OFFSETS, *POINTERS)
    + META.pack(b"k", 0, 32, 0, 0, 0, 1, 0, *([0] * 192))
    + BINARY + OCL
)


def changed_header(field, value):
    data = bytearray(VALID)
    fmt = "<Q" if field in ("binary_size", "ocl_len") else "<I"
    struct.pack_into(fmt, data, getattr(CacheFileHeader, field).offset, value)
    return bytes(data)


class LayoutTests(unittest.TestCase):
    def test_abi_sizes_and_offsets(self):
        info = mod.cache_layout_info()
        self.assertEqual(info["magic"], MAGIC)
        self.assertEqual(info["version"], 1)
        self.assertEqual(info["field_names"], [name for name, _ in CacheFileHeader._fields_])
        self.assertEqual(ctypes.alignment(CacheFileHeader), 1)
        self.assertEqual(ctypes.alignment(KernelMeta), 4)
        for kind, mirror, size, offsets in (
            ("header", CacheFileHeader, 32, [0, 4, 8, 12, 16, 24]),
            ("meta", KernelMeta, 860, [0, 256, 260, 264, 268, 272, 276, 280, 284, 540, 796]),
        ):
            unpacker = info[kind + "_struct"]
            self.assertIsInstance(unpacker, struct.Struct)
            self.assertEqual(unpacker.size, size)
            self.assertEqual(ctypes.sizeof(mirror), info[kind + "_struct_size"])
            self.assertEqual(struct.calcsize(unpacker.format), ctypes.sizeof(mirror))
            for (name, _), expected in zip(mirror._fields_, offsets, strict=True):
                with self.subTest(field=name):
                    offset = getattr(mirror, name).offset
                    self.assertEqual(offset, expected)
                    self.assertEqual(info[kind + "_offsets"][name], offset)

    def test_header_sentinels_at_ctypes_offsets(self):
        values = {
            "magic": MAGIC, "version": 1, "is_spirv": (1 << 31) + 11, "kernel_count": 2,
            "binary_size": (1 << 40) + 23, "ocl_len": (1 << 63) + 45,
        }
        data = bytearray(32 + 2 * 860)
        for name, ctype in CacheFileHeader._fields_:
            fmt = "<Q" if ctypes.sizeof(ctype) == 8 else "<I"
            struct.pack_into(fmt, data, getattr(CacheFileHeader, name).offset, values[name])
        parsed = mod.parse_a770bin(bytes(data), strict_size=False)
        for name, value in values.items():
            self.assertEqual(parsed[name], value)
        self.assertFalse(parsed["size_matches"])
        self.assertEqual(parsed["expected_total_bytes"], 1752 + (1 << 40) + 23 + (1 << 63) + 45)
        self.assertEqual(parsed["binary_bytes"], 0)
        self.assertEqual(parsed["ocl_bytes"], 0)

    def test_meta_sentinels_at_ctypes_offsets(self):
        data = bytearray(VALID)
        base = 32 + 860
        name = b"kernel\0tail" + bytes([255]) * 245
        struct.pack_into("<256s", data, base + KernelMeta.name.offset, name)
        scalars = {
            "num_params": 64, "req_sub_group_size": 32, "uses_dynamic_smem": 3,
            "static_smem_bytes": (1 << 31) + 7, "uses_fp64": 5, "uses_warp_ops": 6,
            "uses_mma": 7,
        }
        for field, value in scalars.items():
            struct.pack_into("<I", data, base + getattr(KernelMeta, field).offset, value)
        sizes = tuple(range(1, 65))
        offsets = tuple((1 << 31) + i for i in range(64))
        flags = tuple(range(192, 256))
        struct.pack_into("<64I", data, base + KernelMeta.arg_sizes.offset, *sizes)
        struct.pack_into("<64I", data, base + KernelMeta.arg_offsets.offset, *offsets)
        struct.pack_into("<64B", data, base + KernelMeta.arg_is_ptr.offset, *flags)
        record = mod.parse_a770bin(bytes(data))["meta"][1]
        self.assertEqual(record["name"], "kernel")
        self.assertEqual(bytes.fromhex(record["name_hex"]), name)
        for field, value in scalars.items():
            self.assertEqual(record[field], value)
        self.assertEqual(record["arg_sizes"], sizes)
        self.assertEqual(record["arg_offsets"], offsets)
        self.assertEqual(record["arg_is_ptr"], flags)

    def test_distinct_prime_sentinels_across_records(self):
        # Give every field its own prime, including both identity fields before
        # restoring the required magic and version for the successful parse.
        header = {
            "magic": 101, "version": 103, "is_spirv": 107,
            "kernel_count": 2, "binary_size": 7, "ocl_len": 17,
        }
        data = bytearray(32 + 2 * 860) + BINARY + OCL
        for field, ctype in CacheFileHeader._fields_:
            fmt = "<Q" if ctype is ctypes.c_uint64 else "<I"
            struct.pack_into(fmt, data, getattr(CacheFileHeader, field).offset, header[field])
        layout = mod.cache_layout_info()
        raw = layout["header_struct"].unpack_from(data)
        self.assertEqual(dict(zip(layout["field_names"], raw, strict=True)), header)
        with self.assertRaises(mod.BadMagicError):
            mod.parse_a770bin(bytes(data))
        struct.pack_into("<I", data, CacheFileHeader.magic.offset, MAGIC)
        with self.assertRaisesRegex(mod.BadVersionError, "unsupported version 103"):
            mod.parse_a770bin(bytes(data))
        struct.pack_into("<I", data, CacheFileHeader.version.offset, 1)

        primes = (
            (67, 3, 5, 11, 13, 19, 23, 29, 31, 37, 41),
            (71, 43, 47, 53, 59, 61, 73, 79, 83, 89, 97),
        )
        expected = []
        for index, values in enumerate(primes):
            record = {}
            for (field, ctype), prime in zip(KernelMeta._fields_, values, strict=True):
                offset = 32 + index * 860 + getattr(KernelMeta, field).offset
                if field == "name":
                    raw_name = bytes([prime]) * 256
                    struct.pack_into("<256s", data, offset, raw_name)
                    record["name"] = raw_name.decode("ascii")
                    record["name_hex"] = raw_name.hex()
                elif issubclass(ctype, ctypes.Array):
                    record[field] = (prime,) * 64
                    fmt = "<64B" if field == "arg_is_ptr" else "<64I"
                    struct.pack_into(fmt, data, offset, *record[field])
                else:
                    struct.pack_into("<I", data, offset, prime)
                    record[field] = prime
            expected.append(record)

        parsed = mod.parse_a770bin(bytes(data))
        for field, value in dict(header, magic=MAGIC, version=1).items():
            self.assertEqual(parsed[field], value, field)
        self.assertEqual(parsed["meta"], expected)
        self.assertEqual(parsed["expected_total_bytes"], 1776)


class ParserTests(unittest.TestCase):
    def test_two_kernels_and_unaligned_ocl(self):
        result = mod.parse_a770bin(VALID, strict_size=True)
        self.assertTrue(result["ok"])
        self.assertEqual(result["magic"], MAGIC)
        self.assertEqual(result["version"], 1)
        self.assertEqual(result["is_spirv"], 1)
        self.assertEqual(result["kernel_count"], 2)
        self.assertEqual(result["header_bytes"], 32)
        self.assertEqual(result["meta_bytes"], 1720)
        self.assertEqual(result["binary_size"], 7)
        self.assertEqual(result["binary_bytes"], 7)
        self.assertEqual(result["binary_offset"], 1752)
        self.assertEqual(result["ocl_len"], 17)
        self.assertEqual(result["ocl_bytes"], 17)
        self.assertEqual(result["ocl_offset"], 1759)
        self.assertEqual(result["expected_total_bytes"], 1776)
        self.assertEqual(result["actual_bytes"], 1776)
        self.assertTrue(result["size_matches"])
        self.assertEqual(VALID[result["binary_offset"]:result["ocl_offset"]], BINARY)
        self.assertEqual(VALID[result["ocl_offset"]:result["expected_total_bytes"]], OCL)
        self.assertNotIn("binary", result)
        self.assertNotIn("ocl", result)
        self.assertEqual(result["sha256"], hashlib.sha256(VALID).hexdigest())
        self.assertEqual(len(result["meta"]), 2)
        first, second = result["meta"]
        self.assertEqual(first, {
            "name": "vadd", "name_hex": b"vadd".ljust(256, b"\0").hex(),
            "num_params": 2, "req_sub_group_size": 16, "uses_dynamic_smem": 1,
            "static_smem_bytes": 512, "uses_fp64": 1, "uses_warp_ops": 0, "uses_mma": 1,
            "arg_sizes": SIZES, "arg_offsets": OFFSETS, "arg_is_ptr": POINTERS,
        })
        self.assertEqual(second["name"], "k")
        self.assertEqual(second["num_params"], 0)
        self.assertEqual(second["req_sub_group_size"], 32)
        self.assertEqual(second["uses_warp_ops"], 1)
        self.assertEqual(second["arg_is_ptr"], (0,) * 64)

    def test_empty_entry(self):
        result = mod.parse_a770bin(HEADER.pack(MAGIC, 1, 0, 0, 0, 0))
        self.assertEqual(result["meta"], [])
        self.assertEqual(result["meta_bytes"], 0)
        self.assertEqual(result["binary_offset"], 32)
        self.assertEqual(result["ocl_offset"], 32)
        self.assertEqual(result["expected_total_bytes"], 32)
        self.assertTrue(result["size_matches"])

    def test_inline_name_stops_at_field_boundary(self):
        data = bytearray(VALID)
        raw_name = bytes([255]) + b"x" * 255
        struct.pack_into("<256s", data, 32, raw_name)
        record = mod.parse_a770bin(bytes(data))["meta"][0]
        self.assertEqual(record["name"], "\ufffd" + "x" * 255)
        self.assertEqual(bytes.fromhex(record["name_hex"]), raw_name)
        self.assertEqual(record["num_params"], 2)

    def test_identity_and_short_headers_always_fail(self):
        for strict in (True, False):
            with self.assertRaisesRegex(mod.BadMagicError, "^bad magic$"):
                mod.parse_a770bin(changed_header("magic", MAGIC ^ 1), strict_size=strict)
            with self.assertRaisesRegex(mod.BadVersionError, "^unsupported version 2$"):
                mod.parse_a770bin(changed_header("version", 2), strict_size=strict)
            for length in (0, 16, 31):
                with self.assertRaises(mod.TruncatedHeaderError):
                    mod.parse_a770bin(VALID[:length], strict_size=strict)

    def test_kernel_limit_and_partial_record(self):
        for strict in (True, False):
            for count in (65537, (1 << 32) - 1):
                with self.assertRaisesRegex(mod.KernelCountError, "kernel_count"):
                    mod.parse_a770bin(changed_header("kernel_count", count), strict_size=strict)
            # Exactly 65536 passes the count check and reaches the metadata bound.
            for data in (changed_header("kernel_count", 65536), VALID[:1751]):
                with self.assertRaisesRegex(mod.SizeMismatchError, "truncated kernel metadata"):
                    mod.parse_a770bin(data, strict_size=strict)

    def test_strict_and_relaxed_payload_lengths(self):
        for data, expected, binary_bytes, ocl_bytes in (
            (changed_header("binary_size", 8), 1777, 8, 16),
            (changed_header("ocl_len", 18), 1777, 7, 17),
            (VALID + b"!", 1776, 7, 17),
            (VALID[:-1], 1776, 7, 16),
            (VALID[:1755], 1776, 3, 0),
        ):
            with self.subTest(expected=expected, actual=len(data), binary=binary_bytes):
                with self.assertRaises(mod.SizeMismatchError):
                    mod.parse_a770bin(data, strict_size=True)
                result = mod.parse_a770bin(data, strict_size=False)
                self.assertFalse(result["size_matches"])
                self.assertEqual(result["expected_total_bytes"], expected)
                self.assertEqual(result["actual_bytes"], len(data))
                self.assertEqual(result["binary_bytes"], binary_bytes)
                self.assertEqual(result["ocl_bytes"], ocl_bytes)
                self.assertEqual(len(result["meta"]), 2)

    def test_uint64_lengths_cannot_wrap_into_a_valid_file(self):
        data = HEADER.pack(MAGIC, 1, 0, 0, (1 << 64) - 1, 1)
        with self.assertRaises(mod.SizeMismatchError):
            mod.parse_a770bin(data)
        result = mod.parse_a770bin(data, strict_size=False)
        self.assertEqual(result["expected_total_bytes"], (1 << 64) + 32)
        self.assertFalse(result["size_matches"])

    def test_zero_kernels_with_nonempty_payloads(self):
        # load_cache_entry rejects only counts above 65536. At zero it skips
        # the metadata copy and reads the binary directly after the header.
        data = HEADER.pack(MAGIC, 1, 0, 0, 7, 17) + BINARY + OCL
        parsed = mod.parse_a770bin(data)
        self.assertEqual(parsed["kernel_count"], 0)
        self.assertEqual(parsed["meta"], [])
        self.assertEqual(parsed["meta_bytes"], 0)
        self.assertEqual(parsed["binary_offset"], 32)
        self.assertEqual(parsed["ocl_offset"], 39)
        self.assertEqual(parsed["expected_total_bytes"], 56)
        self.assertTrue(parsed["size_matches"])
        self.assertEqual(data[parsed["binary_offset"]:parsed["ocl_offset"]], BINARY)
        self.assertEqual(data[parsed["ocl_offset"]:], OCL)
        with self.assertRaises(mod.SizeMismatchError):
            mod.parse_a770bin(data[:-1])
        short = mod.parse_a770bin(data[:-1], strict_size=False)
        self.assertFalse(short["size_matches"])
        self.assertEqual(short["binary_bytes"], 7)
        self.assertEqual(short["ocl_bytes"], 16)


class AuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        parent = None
        if sys.platform == "win32":
            parent = Path(r"G:\xluda-esimd\tmp\W32C16_PTX_CACHE_HDR")
            parent.mkdir(parents=True, exist_ok=True)
        cls.root = Path(tempfile.mkdtemp(dir=parent))
        cls.addClassCleanup(shutil.rmtree, cls.root, ignore_errors=True)
        cls.clean = cls.root / "all_valid"
        cls.clean.mkdir()
        files = {
            "all_valid/valid1.a770bin": VALID,
            "badmagic.a770bin": changed_header("magic", MAGIC ^ 1),
            "count.a770bin": changed_header("kernel_count", 65537),
            "oversize.a770bin": VALID + b"!",
            "size.a770bin": changed_header("ocl_len", 18),
            "trunc.a770bin": VALID[:16],
            "wrongver.a770bin": changed_header("version", 2),
            "ignore.txt": b"unrelated",
        }
        for name, data in files.items():
            (cls.root / name).write_bytes(data)

    def test_recursive_statuses_and_problem_order(self):
        report = mod.audit_cache_directory(self.root, max_bytes_per_file=len(VALID))
        self.assertTrue(report["exists"])
        self.assertFalse(report["ok"])
        self.assertFalse(report["all_scanned_valid"])
        self.assertFalse(report["truncated"])
        self.assertEqual(report["files_scanned"], 7)
        self.assertEqual(report["counts_by_status"], {
            "valid": 1, "bad_magic": 1, "bad_version": 1, "size_mismatch": 1,
            "truncated_header": 1, "oversized": 1, "other_format_error": 1,
        })
        self.assertEqual(report["problem_paths"], [
            "badmagic.a770bin", "count.a770bin", "oversize.a770bin",
            "size.a770bin", "trunc.a770bin", "wrongver.a770bin",
        ])

    def test_clean_directory_and_exact_limit(self):
        result = mod.audit_cache_directory(self.clean, max_files=1)
        self.assertTrue(result["ok"])
        self.assertTrue(result["all_scanned_valid"])
        self.assertFalse(result["truncated"])
        self.assertEqual(result["files_scanned"], 1)
        self.assertEqual(result["counts_by_status"]["valid"], 1)
        self.assertEqual(result["problem_paths"], [])

    def test_sorted_limit_and_clean_prefix(self):
        result = mod.audit_cache_directory(self.root, max_files=2)
        self.assertEqual(result["files_scanned"], 2)
        self.assertTrue(result["truncated"])
        self.assertFalse(result["ok"])
        self.assertEqual(result["counts_by_status"]["valid"], 1)
        self.assertEqual(result["counts_by_status"]["bad_magic"], 1)
        self.assertEqual(result["problem_paths"], ["badmagic.a770bin"])
        prefix = mod.audit_cache_directory(self.root, max_files=1)
        self.assertTrue(prefix["all_scanned_valid"])
        self.assertTrue(prefix["truncated"])
        self.assertFalse(prefix["ok"])

    def test_missing_directory_and_limits(self):
        report = mod.audit_cache_directory(self.root / "missing")
        self.assertFalse(report["exists"])
        self.assertFalse(report["ok"])
        self.assertEqual(report["files_scanned"], 0)
        self.assertEqual(sum(report["counts_by_status"].values()), 0)
        empty = mod.audit_cache_directory(self.root, max_files=0)
        self.assertTrue(empty["truncated"])
        self.assertFalse(empty["ok"])
        self.assertEqual(empty["files_scanned"], 0)
        with self.assertRaises(ValueError):
            mod.audit_cache_directory(self.root, max_files=-1)
        with self.assertRaises(ValueError):
            mod.audit_cache_directory(self.root, max_bytes_per_file=-1)
        with self.assertRaises(TypeError):
            mod.audit_cache_directory(self.root, max_files=1.5)
        with self.assertRaises(TypeError):
            mod.audit_cache_directory(self.root, max_bytes_per_file=3.5)

    def test_oversized_file_is_never_opened(self):
        with patch.object(Path, "open", side_effect=AssertionError("unexpected read")) as opened:
            report = mod.audit_cache_directory(self.clean, max_bytes_per_file=len(VALID) - 1)
        opened.assert_not_called()
        self.assertEqual(report["counts_by_status"]["oversized"], 1)
        self.assertEqual(report["problem_paths"], ["valid1.a770bin"])
        self.assertFalse(report["ok"])

    def test_read_error_is_reported(self):
        with patch.object(Path, "open", side_effect=PermissionError):
            report = mod.audit_cache_directory(self.clean)
        self.assertEqual(report["counts_by_status"]["io_error"], 1)
        self.assertEqual(report["files_scanned"], 1)
        self.assertFalse(report["ok"])

    def test_directory_error_marks_scan_incomplete(self):
        with patch.object(mod.os, "scandir", side_effect=PermissionError("unreadable")):
            report = mod.audit_cache_directory(self.clean)
        self.assertTrue(report["exists"])
        self.assertFalse(report["ok"])
        self.assertTrue(report["truncated"])
        self.assertEqual(report["scan_error"], "unreadable")
        self.assertEqual(report["files_scanned"], 0)

    def test_problem_examples_are_bounded(self):
        paths = [self.root / f"broken_{i:02}.a770bin" for i in range(23)]
        with (
            patch.object(mod, "_cache_files", return_value=iter(paths)),
            patch.object(mod, "_file_status", return_value="io_error"),
        ):
            report = mod.audit_cache_directory(self.root)
        self.assertEqual(report["files_scanned"], 23)
        self.assertEqual(report["counts_by_status"]["io_error"], 23)
        self.assertEqual(report["problem_paths"], [p.name for p in paths[:20]])

    def test_cli_json_exit_codes(self):
        for path, expected_code in ((self.clean, 0), (self.root, 1)):
            out = io.StringIO()
            with redirect_stdout(out):
                code = mod.main([str(path), "--max-files", "2", "--max-bytes-per-file", "1776"])
            self.assertEqual(code, expected_code)
            self.assertEqual(json.loads(out.getvalue()), mod.audit_cache_directory(
                path, max_files=2, max_bytes_per_file=1776
            ))

    def test_tiny_byte_limit_precedes_all_content_checks(self):
        # The valid entry and even the 16-byte truncated header exceed one byte.
        with (
            patch.object(Path, "open", side_effect=AssertionError("unexpected read")) as opened,
            patch("builtins.open", side_effect=AssertionError("unexpected read")) as direct,
        ):
            report = mod.audit_cache_directory(self.root, max_bytes_per_file=1)
        opened.assert_not_called()
        direct.assert_not_called()
        self.assertEqual(report["files_scanned"], 7)
        self.assertEqual(report["counts_by_status"]["oversized"], 7)
        self.assertEqual(sum(report["counts_by_status"].values()), 7)
        self.assertIn("all_valid/valid1.a770bin", report["problem_paths"])
        self.assertFalse(report["ok"])
        self.assertFalse(report["truncated"])

    def test_missing_and_empty_directories(self):
        with tempfile.TemporaryDirectory(dir=self.root) as empty:
            missing = mod.audit_cache_directory(Path(empty) / "absent")
            self.assertFalse(missing["exists"])
            self.assertFalse(missing["ok"])
            self.assertEqual(missing["files_scanned"], 0)
            self.assertFalse(missing["truncated"])
            for limit in (0, 200):
                report = mod.audit_cache_directory(empty, max_files=limit)
                self.assertTrue(report["exists"])
                self.assertTrue(report["ok"])
                self.assertTrue(report["all_scanned_valid"])
                self.assertFalse(report["truncated"])
                self.assertEqual(report["files_scanned"], 0)
                self.assertEqual(report["counts_by_status"], missing["counts_by_status"])
                self.assertEqual(sum(report["counts_by_status"].values()), 0)
                self.assertEqual(report["problem_paths"], [])


class RealCacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cache = Path(r"G:\cuda-a770-testbed\cache")
        cls.cache = cache
        cls.samples = []
        if cache.is_dir():
            for path in islice(cache.rglob("*.a770bin"), 30):
                if path.is_symlink() or not path.is_file():
                    continue
                size = path.stat().st_size
                if size >= 16 * 1024 * 1024:
                    continue
                with path.open("rb") as stream:
                    cls.samples.append(stream.read(size))
                if len(cls.samples) == 10:
                    break

    def test_current_version_and_totals(self):
        self.assertLessEqual(len(self.samples), 10)
        valid = 0
        for data in self.samples:
            result = mod.parse_a770bin(data, strict_size=False)
            self.assertEqual(result["magic"], MAGIC)
            self.assertEqual(result["version"], 1)
            self.assertEqual(result["version"], mod.cache_layout_info()["version"])
            self.assertEqual(result["actual_bytes"], len(data))
            self.assertEqual(len(result["meta"]), result["kernel_count"])
            self.assertEqual(result["expected_total_bytes"], (
                32 + 860 * result["kernel_count"] + result["binary_size"] + result["ocl_len"]
            ))
            valid += result["size_matches"]
        if self.samples:
            self.assertGreaterEqual(valid, 1)
            self.assertEqual(valid, len(self.samples))

    def test_real_cache_audit_distribution(self):
        report = mod.audit_cache_directory(
            self.cache, max_files=50, max_bytes_per_file=16 * 1024 * 1024 - 1
        )
        counts = report["counts_by_status"]
        scanned = report["files_scanned"]
        print(f"Real PTX cache files_scanned={scanned} truncated={report['truncated']} "
              f"counts_by_status={json.dumps(counts, sort_keys=True)}")
        self.assertNotIn("scan_error", report)
        self.assertEqual(sum(counts.values()), scanned)
        self.assertLessEqual(scanned, 50)
        self.assertGreaterEqual(scanned, len(self.samples))
        if report["truncated"]:
            self.assertEqual(scanned, 50)
        self.assertEqual(
            report["ok"], report["exists"] and counts["valid"] == scanned and not report["truncated"]
        )


if __name__ == "__main__":
    unittest.main()
