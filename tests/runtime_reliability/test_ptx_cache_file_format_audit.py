"""CPU-only fixtures for the C++ PTX cache format and publication protocol."""

import os
from pathlib import Path
import re
import struct
import unittest

from tools import ptx_cache_file_format_audit as audit


CPP = Path(__file__).resolve().parents[2] / "src/ptx/ocloc_compiler.cpp"

# Hand-encoded independently of the module. The body begins at 32, 36 and 39.
HEADER = bytes.fromhex(
    "50 54 43 31  02 00 00 00  01 00 00 00  02 00 00 00 "
    "03 00 00 00  00 00 00 00  04 00 00 00  00 00 00 00"
)
ENTRY = HEADER + b"\x00Mn\xfe" + b"\x03\x00\xff" + b"a\x00bc"
FIELDS = {
    "magic": 0x31435450,
    "version": 2,
    "is_spirv": 1,
    "kernel_count": 2,
    "binary_size": 3,
    "ocl_len": 4,
}


def build(**overrides):
    args = dict(version=2, is_spirv=1, kernel_metas=[b"\x00M", b"n\xfe"],
                binary=b"\x03\x00\xff", ocl_source=b"a\x00bc", meta_record_size=2)
    args.update(overrides)
    return audit.build_cache_file(**args)


class LayoutTests(unittest.TestCase):
    def test_magic_matches_cpp_source(self):
        source = CPP.read_text(encoding="utf-8")
        match = re.search(r"\bkCacheMagic\s*=\s*(0x[0-9a-fA-F]+)u\s*;", source)
        self.assertIsNotNone(match)
        cpp_magic = int(match[1], 16)
        self.assertEqual(cpp_magic, 0x31435450)
        self.assertEqual(audit.CACHE_MAGIC, cpp_magic)

    def test_header_size_and_last_field_offset(self):
        self.assertEqual(audit.HEADER_FORMAT, "<IIIIQQ")
        self.assertEqual(struct.calcsize("<IIIIQ"), 24)  # ocl_len starts here.
        self.assertEqual(struct.calcsize(audit.HEADER_FORMAT), 32)
        self.assertEqual(audit.HEADER_SIZE, 32)

    def test_writer_matches_manual_bytes(self):
        self.assertEqual(build(), ENTRY)
        self.assertEqual(len(ENTRY), 43)

    def test_reader_matches_manual_fields_and_bytes(self):
        self.assertEqual(audit.parse_and_validate_cache_file(ENTRY, meta_record_size=2), {
            "ok": True,
            "errors": [],
            "header": FIELDS,
            "kernel_metas": [b"\x00M", b"n\xfe"],
            "binary": b"\x03\x00\xff",
            "ocl_source": b"a\x00bc",
            "cache_hit_eligible": True,
        })

    def test_v1_misses_after_upgrade_but_hits_under_v1_policy(self):
        raw = build(version=1)
        self.assertEqual(raw, ENTRY[:4] + b"\x01" + ENTRY[5:])
        upgraded = audit.parse_and_validate_cache_file(raw, supported_version=2, meta_record_size=2)
        self.assertTrue(upgraded["ok"])
        self.assertEqual(upgraded["errors"], [])
        self.assertFalse(upgraded["cache_hit_eligible"])
        self.assertEqual(upgraded["header"], dict(FIELDS, version=1))
        self.assertEqual(upgraded["binary"], b"\x03\x00\xff")
        original = audit.parse_and_validate_cache_file(raw, supported_version=1, meta_record_size=2)
        self.assertEqual(original, dict(upgraded, cache_hit_eligible=True))

    def test_empty_sections_and_non_spirv(self):
        raw = build(is_spirv=0, kernel_metas=[], binary=b"", ocl_source=b"")
        self.assertEqual(raw, HEADER[:8] + bytes(24))
        result = audit.parse_and_validate_cache_file(raw, meta_record_size=2)
        self.assertTrue(result["cache_hit_eligible"])
        self.assertEqual(result["kernel_metas"], [])
        self.assertEqual(result["binary"], b"")
        self.assertEqual(result["ocl_source"], b"")

    def test_zero_record_width_preserves_count(self):
        raw = build(meta_record_size=0, kernel_metas=[b"", b""])
        self.assertEqual(raw, HEADER + ENTRY[36:])
        result = audit.parse_and_validate_cache_file(raw, meta_record_size=0)
        self.assertTrue(result["ok"])
        self.assertEqual(result["kernel_metas"], [b"", b""])
        self.assertEqual(result["binary"], b"\x03\x00\xff")

    def test_invalid_record_width_is_a_parameter_error(self):
        for size in (-1, True, False, 2.0, "2", None):
            with self.subTest(size=size):
                with self.assertRaisesRegex(ValueError, "meta_record_size"):
                    build(meta_record_size=size, kernel_metas=[])
                with self.assertRaisesRegex(ValueError, "meta_record_size"):
                    audit.parse_and_validate_cache_file(b"", meta_record_size=size)

    def test_each_meta_requires_bytes_of_the_requested_width(self):
        for meta in (b"x", b"xyz", "ab", bytearray(b"ab"), None):
            with self.subTest(meta=meta), self.assertRaisesRegex(ValueError, r"kernel_metas\[1\]"):
                build(kernel_metas=[b"ok", meta])

    def test_writer_checks_integer_flag(self):
        for flag in (False, True, 0.0, 1.0, "1", -1, 2):
            with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, "is_spirv"):
                build(is_spirv=flag)

    def test_writer_checks_version_range(self):
        for version in (0, -1, 1 << 32, True, 1.0):
            with self.subTest(version=version), self.assertRaisesRegex(ValueError, "version"):
                build(version=version)

    def test_writer_checks_magic_and_payload_types(self):
        for kwargs in (dict(magic=-1), dict(magic=1 << 32), dict(binary="x"),
                       dict(ocl_source=bytearray(b"x"))):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                build(**kwargs)

    def test_opencl_source_round_trip_preserves_utf8_bytes(self):
        sources = (
            "__kernel void noop(void) {}\n",
            "// 写入常数 π\r\n__kernel void fill(__global float *x) { x[0] = 3.14f; }\r\n",
            "__kernel void inc(__global int *x) { x[0]++; } /* café */",
        )
        for source in sources:
            with self.subTest(source=source):
                encoded = source.encode("utf-8")
                raw = build(is_spirv=0, ocl_source=encoded)
                self.assertEqual(raw[24:32], len(encoded).to_bytes(8, "little"))
                self.assertEqual(raw[39:], encoded)
                parsed = audit.parse_and_validate_cache_file(raw, meta_record_size=2)
                self.assertTrue(parsed["ok"])
                self.assertEqual(parsed["header"]["ocl_len"], len(encoded))
                self.assertEqual(parsed["ocl_source"], encoded)
                rebuilt = build(is_spirv=parsed["header"]["is_spirv"],
                                kernel_metas=parsed["kernel_metas"], binary=parsed["binary"],
                                ocl_source=parsed["ocl_source"])
                self.assertEqual(rebuilt, raw)

    def test_spirv_boolean_rejected_but_both_integer_flags_round_trip(self):
        with self.assertRaisesRegex(ValueError, "is_spirv"):
            build(is_spirv=True)
        for flag in (0, 1):
            with self.subTest(flag=flag):
                raw = build(is_spirv=flag)
                self.assertEqual(raw[8:12], flag.to_bytes(4, "little"))
                parsed = audit.parse_and_validate_cache_file(raw, meta_record_size=2)
                self.assertTrue(parsed["cache_hit_eligible"])
                self.assertIs(type(parsed["header"]["is_spirv"]), int)
                self.assertEqual(parsed["header"]["is_spirv"], flag)


class ValidationTests(unittest.TestCase):
    def assertRejected(self, raw, error, header=None, width=2):
        result = audit.parse_and_validate_cache_file(raw, meta_record_size=width)
        self.assertEqual(result, {
            "ok": False,
            "errors": [error],
            "header": header,
            "kernel_metas": [],
            "binary": None,
            "ocl_source": None,
            "cache_hit_eligible": False,
        })

    def test_non_bytes_are_data_errors(self):
        for raw in (None, "text", 12, bytearray(ENTRY), memoryview(ENTRY)):
            with self.subTest(kind=type(raw)):
                self.assertRejected(raw, "raw must be bytes")

    def test_short_header_never_unpacks(self):
        for size in (0, 24, 31):
            with self.subTest(size=size):
                self.assertRejected(ENTRY[:size], f"truncated header: expected 32 bytes, got {size}")

    def test_magic_mismatch_and_explicit_override(self):
        raw = build(magic=42)
        self.assertRejected(raw, "bad magic: expected 0x31435450, got 0x0000002a",
                            dict(FIELDS, magic=42))
        result = audit.parse_and_validate_cache_file(raw, meta_record_size=2, expected_magic=42)
        self.assertTrue(result["cache_hit_eligible"])
        self.assertEqual(result["header"]["magic"], 42)

    def test_zero_version_is_corruption(self):
        self.assertRejected(ENTRY[:4] + bytes(4) + ENTRY[8:], "version must be at least 1",
                            dict(FIELDS, version=0))

    def test_invalid_spirv_flag(self):
        self.assertRejected(ENTRY[:8] + b"\x02" + ENTRY[9:], "invalid is_spirv: 2",
                            dict(FIELDS, is_spirv=2))

    def test_inflated_kernel_count_requires_more_bytes(self):
        self.assertRejected(ENTRY[:12] + b"\x05" + ENTRY[13:],
                            "truncated file: expected 49 bytes, got 43",
                            dict(FIELDS, kernel_count=5))

    def test_kernel_limit_applies_even_without_record_bytes(self):
        raw = HEADER[:12] + b"\x01\x00\x01\x00" + HEADER[16:] + ENTRY[36:]
        self.assertRejected(raw, "kernel_count 65537 exceeds 65536",
                            dict(FIELDS, kernel_count=65537), width=0)
        at_limit = raw[:12] + b"\x00" + raw[13:]
        result = audit.parse_and_validate_cache_file(at_limit, meta_record_size=0)
        self.assertTrue(result["ok"])
        self.assertEqual(len(result["kernel_metas"]), 65536)

    def test_maximal_uint64_lengths_do_not_wrap(self):
        raw = HEADER[:16] + b"\xff" * 16 + ENTRY[32:]
        self.assertRejected(raw, "truncated file: expected 36893488147419103266 bytes, got 43",
                            dict(FIELDS, binary_size=2**64 - 1, ocl_len=2**64 - 1))

    def test_large_nonnegative_width_preserves_exact_length_error(self):
        width = 10**5000
        result = audit.parse_and_validate_cache_file(ENTRY, meta_record_size=width)
        self.assertFalse(result["ok"])
        self.assertFalse(result["cache_hit_eligible"])
        error, = result["errors"]
        match = re.fullmatch(r"truncated file: expected (\d+|0x[0-9a-f]+) bytes, got 43", error)
        self.assertIsNotNone(match)
        self.assertEqual(int(match[1], 0), 2 * width + 39)

    def test_truncated_last_byte(self):
        self.assertRejected(ENTRY[:-1], "truncated file: expected 43 bytes, got 42", FIELDS)

    def test_appended_zero_byte(self):
        self.assertRejected(ENTRY + b"\x00", "trailing data: expected 43 bytes, got 44", FIELDS)


NAME = "af09" * 16 + ".a770bin"
FINAL = os.path.join("cache", NAME)
TMP = FINAL + ".tmp27"
OTHER = FINAL + ".tmp28"


class PublicationTests(unittest.TestCase):
    def check_store(self, stage, published, expected_fs):
        fs = {FINAL: b"old", OTHER: b"pending"}
        result = audit.simulate_atomic_cache_store(fs, "cache", NAME, ENTRY, 27, stage)
        self.assertEqual(result, {
            "published": published,
            "tmp_name": NAME + ".tmp27",
            "final_unchanged_or_new": True,
        })
        self.assertEqual(fs, expected_fs)

    def test_success_replaces_old_and_consumes_tmp(self):
        self.check_store(None, True, {FINAL: ENTRY, OTHER: b"pending"})

    def test_before_write_does_not_create_tmp(self):
        self.check_store("before_write_tmp", False, {FINAL: b"old", OTHER: b"pending"})

    def test_interruption_leaves_complete_tmp(self):
        self.check_store("after_write_tmp_before_rename", False,
                         {FINAL: b"old", TMP: ENTRY, OTHER: b"pending"})

    def test_failed_replace_keeps_old_and_tmp(self):
        self.check_store("during_rename", False, {FINAL: b"old", TMP: ENTRY, OTHER: b"pending"})

    def test_failed_first_publish_then_retry_same_pid(self):
        fs = {}
        failed = audit.simulate_atomic_cache_store(fs, "cache", NAME, ENTRY, 27, "during_rename")
        self.assertFalse(failed["published"])
        self.assertTrue(failed["final_unchanged_or_new"])
        self.assertEqual(fs, {TMP: ENTRY})
        retry = audit.simulate_atomic_cache_store(fs, "cache", NAME, b"short", 27)
        self.assertTrue(retry["published"])
        self.assertEqual(fs, {FINAL: b"short"})

    def test_unknown_stage_fails_before_mutation(self):
        fs = {FINAL: b"old"}
        with self.assertRaisesRegex(ValueError, "fail_stage"):
            audit.simulate_atomic_cache_store(fs, "cache", NAME, ENTRY, 27, "unknown")
        self.assertEqual(fs, {FINAL: b"old"})

    def test_same_pid_retry_replaces_interrupted_tmp_and_existing_final(self):
        old = build(version=1)
        interrupted = build(binary=b"stale payload with extra bytes")
        new = build(binary=b"new")
        fs = {FINAL: old, OTHER: b"pending"}
        first = audit.simulate_atomic_cache_store(
            fs, "cache", NAME, interrupted, 27, "after_write_tmp_before_rename"
        )
        self.assertFalse(first["published"])
        self.assertEqual(first["tmp_name"], NAME + ".tmp27")
        self.assertEqual(fs, {FINAL: old, TMP: interrupted, OTHER: b"pending"})

        retry = audit.simulate_atomic_cache_store(fs, "cache", NAME, new, 27)
        self.assertTrue(retry["published"])
        self.assertTrue(retry["final_unchanged_or_new"])
        self.assertEqual(retry["tmp_name"], first["tmp_name"])
        self.assertEqual(fs, {FINAL: new, OTHER: b"pending"})

    def test_store_preserves_all_digits_of_a_large_simulated_pid(self):
        fs = {}
        pid = 10**5000 + 7
        expected = NAME + ".tmp1" + "0" * 4999 + "7"
        result = audit.simulate_atomic_cache_store(fs, "cache", NAME, ENTRY, pid, "during_rename")
        self.assertEqual(result["tmp_name"], expected)
        self.assertEqual(fs, {os.path.join("cache", expected): ENTRY})


class CleanupTests(unittest.TestCase):
    def test_only_orphans_in_lexical_order(self):
        tmp = NAME + ".tmp"
        names = [tmp + "2", tmp + "27", tmp + "10", tmp + "0", tmp + "28", NAME]
        self.assertEqual(audit.plan_orphan_tmp_cleanup(names, {27, 28}),
                         [tmp + "0", tmp + "10", tmp + "2"])
        self.assertEqual(audit.plan_orphan_tmp_cleanup([tmp + "0"], {0}), [])

    def test_rejects_noncanonical_pid_suffixes(self):
        suffixes = ["", "00", "007", "+7", "-7", " 7", "7 ", "7\n", "７", "7.bak", "7.tmp8"]
        names = [NAME + ".tmp" + suffix for suffix in suffixes]
        self.assertEqual(audit.plan_orphan_tmp_cleanup(names, set()), [])

    def test_rejects_paths_bad_digests_and_other_extensions(self):
        tmp = NAME + ".tmp9"
        names = [NAME, "cache/" + tmp, "cache\\" + tmp, tmp[1:], "f" + tmp,
                 "A" + tmp[1:], "g" + tmp[1:], tmp.replace(".tmp", ".TMP"),
                 tmp.replace(".a770bin", ".bin"), tmp.replace(".", "_")]
        self.assertEqual(audit.plan_orphan_tmp_cleanup(names, set()), [])

    def test_zero_large_and_leading_zero_pid_suffixes(self):
        tmp = NAME + ".tmp"
        large = tmp + "1" + "0" * 40
        names = [tmp + "0012", tmp + "12", large, tmp + "0"]
        self.assertEqual(audit.plan_orphan_tmp_cleanup(names, set()),
                         [tmp + "0", large, tmp + "12"])
        self.assertEqual(audit.plan_orphan_tmp_cleanup(names, {0, 10**40}), [tmp + "12"])

    def test_cleanup_distinguishes_adjacent_pids_above_decimal_digit_limit(self):
        prefix = NAME + ".tmp1" + "0" * 4999
        live = prefix + "7"
        orphan = prefix + "8"
        names = [orphan, live]
        self.assertEqual(audit.plan_orphan_tmp_cleanup(names, set()), [live, orphan])
        self.assertEqual(audit.plan_orphan_tmp_cleanup(names, {10**5000 + 7}), [orphan])


if __name__ == "__main__":
    unittest.main()
