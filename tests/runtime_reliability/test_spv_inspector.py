"""CPU-only, in-memory checks for the SPIR-V inspector."""

import hashlib
import importlib.util
import io
import json
import struct
import sys
import unittest
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from time import perf_counter
from unittest.mock import patch


spec = importlib.util.spec_from_file_location(
    "_runtime_reliability_spv_inspector",
    Path(__file__).resolve().parents[2] / "tools/spv_inspector.py",
)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


def instr(opcode, *operands):
    wc = len(operands) + 1
    return [(wc << 16) | opcode] + list(operands)


def str_words(s):
    data = s.encode("utf-8") + bytes([0])
    data += bytes(-len(data) % 4)
    return list(struct.unpack(f"<{len(data) // 4}I", data))


HEADER = [0x07230203, 0x00010600, 0x00120034, 1024, 0]


class SpvInspectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.words = (
            HEADER
            + instr(17, 6)
            + instr(17, 11)
            + instr(17, 6)
            + instr(17, 10)
            + instr(17, 17)
            + instr(17, 65432)
            + instr(17, 65432)
            + instr(10, *str_words("SPV_ext"))
            + instr(10, *str_words("ABCD"))
            + instr(10, *str_words(""))
            + instr(14, 2, 2)
            + instr(15, 6, 45, *str_words("abc"), 17, 256, 769)
            + instr(15, 5, 46, *str_words("abcd"), 258, 511, 512)
            + instr(65535, 0, 0xFFFFFFFF, 42)
        )
        cls.data = struct.pack(f"<{len(cls.words)}I", *cls.words)

    def test_verified_capability_and_opcode_numbers(self):
        self.assertEqual(mod.SPIRV_MAGIC, 0x07230203)
        self.assertEqual(mod.OP_EXTENSION, 10)
        self.assertEqual(mod.OP_MEMORY_MODEL, 14)
        self.assertEqual(mod.OP_ENTRY_POINT, 15)
        self.assertEqual(mod.OP_CAPABILITY, 17)
        self.assertEqual(mod.CAPABILITY_NAMES[0], "Matrix")
        self.assertEqual(mod.CAPABILITY_NAMES[1], "Shader")
        self.assertEqual(mod.CAPABILITY_NAMES[2], "Geometry")
        self.assertEqual(mod.CAPABILITY_NAMES[3], "Tessellation")
        self.assertEqual(mod.CAPABILITY_NAMES[4], "Addresses")
        self.assertEqual(mod.CAPABILITY_NAMES[6], "Kernel")
        self.assertEqual(mod.CAPABILITY_NAMES[10], "Float64")
        self.assertEqual(mod.CAPABILITY_NAMES[11], "Int64")
        self.assertEqual(mod.CAPABILITY_NAMES[17], "Pipes")
        self.assertEqual(mod.CAPABILITY_NAMES[39], "Int8")

    def test_full_module_summary(self):
        report = mod.parse_spirv_words(self.words)
        self.assertEqual(report["magic"], 0x07230203)
        self.assertEqual(report["version_raw"], 0x00010600)
        self.assertEqual(report["version_str"], "1.6")
        self.assertEqual(report["generator"], 0x00120034)
        self.assertEqual(report["bound"], 1024)
        self.assertEqual(report["schema"], 0)
        self.assertEqual(report["instruction_count"], 14)
        self.assertEqual(
            report["opcode_counts"], {"17": 7, "10": 3, "14": 1, "15": 2, "65535": 1}
        )
        self.assertEqual(
            report["capabilities"], ["Kernel", "Int64", "Float64", "Pipes", "cap_65432"]
        )
        self.assertEqual(report["extensions"], ["SPV_ext", "ABCD", ""])
        self.assertEqual(report["memory_model"], [2, 2])

    def test_declaration_order_and_unsigned_capability(self):
        words = (
            HEADER
            + instr(17, 0xFFFFFFFF)
            + instr(17, 0)
            + instr(10, *str_words("abc核"))
            + instr(10, *str_words("abc核"))
            + instr(14, 1, 2)
        )
        report = mod.parse_spirv_words(tuple(words))
        self.assertEqual(report["capabilities"], ["cap_4294967295", "Matrix"])
        self.assertEqual(report["extensions"], ["abc核", "abc核"])
        self.assertEqual(report["memory_model"], [1, 2])

    def test_entry_points_preserve_all_interface_ids(self):
        entries = mod.parse_spirv_words(self.words)["entry_points"]
        self.assertEqual(len(entries), 2)
        self.assertEqual(entries[0]["execution_model"], 6)
        self.assertEqual(entries[0]["function_id"], 45)
        self.assertEqual(entries[0]["name"], "abc")
        self.assertEqual(entries[0]["interface_ids"], [17, 256, 769])
        self.assertEqual(entries[1]["execution_model"], 5)
        self.assertEqual(entries[1]["function_id"], 46)
        self.assertEqual(entries[1]["name"], "abcd")
        self.assertEqual(entries[1]["interface_ids"], [258, 511, 512])

    def test_short_and_multibyte_names(self):
        words = (
            HEADER
            + instr(15, 6, 10, *str_words("a"), 256, 8)
            + instr(15, 6, 11, *str_words("核a"), 3)
            + instr(15, 6, 12, *str_words("main"))
        )
        entries = mod.parse_spirv_words(tuple(words))["entry_points"]
        self.assertEqual(entries[0]["name"], "a")
        self.assertEqual(entries[0]["interface_ids"], [256, 8])
        self.assertEqual(entries[1]["name"], "核a")
        self.assertEqual(entries[1]["interface_ids"], [3])
        self.assertEqual(entries[2]["name"], "main")
        self.assertEqual(entries[2]["interface_ids"], [])

    def test_literal_string_consumes_terminator_word(self):
        self.assertEqual(str_words("a"), [0x61])
        self.assertEqual(str_words("abcd"), [0x64636261, 0])
        self.assertEqual(mod._decode_spv_string([0, 9], 0), ("", 1))
        self.assertEqual(mod._decode_spv_string([6, 1, 0x61, 9], 2), ("a", 1))
        self.assertEqual(mod._decode_spv_string([0x00636261, 7], 0), ("abc", 1))
        self.assertEqual(mod._decode_spv_string([6, 1, 0x64636261, 0, 9], 2), ("abcd", 2))
        self.assertEqual(
            mod._decode_spv_string(str_words("abcdefgh") + [8], 0), ("abcdefgh", 3)
        )

    def test_version_fields_and_header_only(self):
        report = mod.parse_spirv_words([0x07230203, 0x00010000, 0, 1, 0])
        self.assertEqual(report["version_str"], "1.0")
        self.assertEqual(report["bound"], 1)
        self.assertEqual(report["instruction_count"], 0)
        self.assertEqual(report["opcode_counts"], {})
        self.assertEqual(report["capabilities"], [])
        self.assertEqual(report["extensions"], [])
        self.assertEqual(report["entry_points"], [])
        self.assertIsNone(report["memory_model"])
        other = mod.parse_spirv_words([0x07230203, 0xAB020CFF, 0, 1, 0])
        self.assertEqual(other["version_str"], "2.12")

    def test_instruction_offsets_and_unhandled_opcodes(self):
        words = (
            HEADER
            + instr(0)
            + instr(5, 9, *str_words("foo"))
            + instr(54, 3, 9, 0, 7)
            + instr(65535, 0xFFFFFFFF)
            + instr(56)
        )
        it = mod.iter_instructions(words)
        self.assertEqual(next(it), (5, 0, 1, []))
        self.assertEqual(next(it), (6, 5, 3, [9, 0x006F6F66]))
        self.assertEqual(next(it), (9, 54, 5, [3, 9, 0, 7]))
        self.assertEqual(next(it), (14, 65535, 2, [0xFFFFFFFF]))
        self.assertEqual(next(it), (16, 56, 1, []))
        with self.assertRaises(StopIteration):
            next(it)
        report = mod.parse_spirv_words(words)
        self.assertEqual(report["instruction_count"], 5)
        self.assertEqual(report["opcode_counts"]["65535"], 1)

    def test_maximum_instruction_count_field_and_opcode(self):
        words = HEADER + [0xFFFFFFFF] + [0] * 65534 + instr(0)
        it = mod.iter_instructions(words)
        offset, opcode, wc, operands = next(it)
        self.assertEqual((offset, opcode, wc), (5, 65535, 65535))
        self.assertEqual(len(operands), 65534)
        self.assertEqual(next(it), (65540, 0, 1, []))
        with self.assertRaises(StopIteration):
            next(it)

    def test_little_endian_conversion(self):
        self.assertEqual(self.data[:4], bytes([3, 2, 35, 7]))
        self.assertEqual(mod.words_from_bytes(self.data), self.words)
        self.assertEqual(mod.words_from_bytes(bytes([4, 3, 2, 1])), [0x01020304])
        self.assertEqual(mod.words_from_bytes(struct.pack("<I", 0xFFFFFFFF)), [0xFFFFFFFF])

    def test_reject_empty_unaligned_and_byte_swapped_data(self):
        with self.assertRaisesRegex(mod.SpvFormatError, "empty"):
            mod.words_from_bytes(b"")
        with self.assertRaisesRegex(mod.SpvFormatError, "multiple of 4"):
            mod.words_from_bytes(self.data[:-1])
        with self.assertRaisesRegex(mod.SpvFormatError, "big-endian"):
            mod.words_from_bytes(struct.pack(">5I", *HEADER))

    def test_reject_invalid_headers(self):
        with self.assertRaisesRegex(mod.SpvFormatError, "header"):
            mod.parse_spirv_words([])
        with self.assertRaisesRegex(mod.SpvFormatError, "header"):
            list(mod.iter_instructions(HEADER[:4]))
        with self.assertRaisesRegex(mod.SpvFormatError, "magic"):
            mod.parse_spirv_words([0] + HEADER[1:])
        with self.assertRaisesRegex(mod.SpvFormatError, "bound"):
            mod.parse_spirv_words(HEADER[:3] + [0, 0])

    def test_reject_non_uint32_words_before_decoding(self):
        with self.assertRaisesRegex(mod.SpvFormatError, "word 1"):
            mod.parse_spirv_words([HEADER[0], 1 << 32] + HEADER[2:])
        with self.assertRaisesRegex(mod.SpvFormatError, "word 5"):
            list(mod.iter_instructions(HEADER + [-1]))
        with self.assertRaisesRegex(mod.SpvFormatError, "word 6"):
            mod.parse_spirv_words(HEADER + instr(10, -1))

    def test_zero_count_and_truncated_last_instruction(self):
        with self.assertRaisesRegex(mod.SpvFormatError, "^zero word count$"):
            mod.parse_spirv_words(HEADER + [17])
        it = mod.iter_instructions(HEADER + instr(17, 6) + [(3 << 16) | 14, 2])
        self.assertEqual(next(it), (5, 17, 2, [6]))
        with self.assertRaisesRegex(mod.SpvFormatError, "^truncated instruction$"):
            next(it)
        with self.assertRaisesRegex(mod.SpvFormatError, "^truncated instruction$"):
            mod.parse_spirv_words(self.words[:-1])

    def test_reject_malformed_declarations(self):
        for bad in (
            instr(17),
            instr(17, 6, 11),
            instr(14, 2),
            instr(14, 1, 2, 3),
            instr(15, 6, 42),
            instr(10),
            instr(10, 0, 8),
        ):
            with self.subTest(instruction=bad), self.assertRaises(mod.SpvFormatError):
                mod.parse_spirv_words(HEADER + bad)
        with self.assertRaisesRegex(mod.SpvFormatError, "duplicate OpMemoryModel"):
            mod.parse_spirv_words(HEADER + instr(14, 1, 2) + instr(14, 2, 2))

    def test_reject_bad_strings_without_reading_next_instruction(self):
        with self.assertRaisesRegex(mod.SpvFormatError, "unterminated"):
            mod.parse_spirv_words(HEADER + instr(15, 6, 22, 0x64636261) + instr(0))
        with self.assertRaisesRegex(mod.SpvFormatError, "unterminated"):
            mod.parse_spirv_words(HEADER + instr(10, 0x64636261))
        with self.assertRaisesRegex(mod.SpvFormatError, "padding"):
            mod.parse_spirv_words(HEADER + instr(10, 0x00620061))
        with self.assertRaisesRegex(mod.SpvFormatError, "UTF-8"):
            mod.parse_spirv_words(HEADER + instr(10, 0xFF))

    def test_file_digest_size_and_bounded_read(self):
        stream = io.BytesIO(self.data)
        with patch.object(Path, "open", return_value=stream) as opened:
            with patch.object(stream, "read", wraps=stream.read) as read:
                report = mod.inspect_spv_file("module.spv")
        opened.assert_called_once_with("rb")
        read.assert_called_once_with(64 * 1024 * 1024 + 1)
        self.assertEqual(report["size_bytes"], 196)
        self.assertEqual(report["sha256"], hashlib.sha256(self.data).hexdigest())
        self.assertEqual(report["instruction_count"], 14)

    def test_size_limit_inclusive_with_small_in_memory_boundary(self):
        self.assertEqual(mod.MAX_FILE_BYTES, 64 * 1024 * 1024)
        with patch.object(mod, "MAX_FILE_BYTES", len(self.data)):
            with patch.object(Path, "open", return_value=io.BytesIO(self.data)):
                report = mod.inspect_spv_file("exact.spv")
                self.assertEqual(report["size_bytes"], len(self.data))
            with patch.object(Path, "open", return_value=io.BytesIO(self.data + bytes(1))):
                with self.assertRaisesRegex(mod.SpvFormatError, "exceeds"):
                    mod.inspect_spv_file("large.spv")

    def test_cli_json_and_error_reporting(self):
        out, err = io.StringIO(), io.StringIO()
        with patch.object(Path, "open", return_value=io.BytesIO(self.data)):
            with redirect_stdout(out), redirect_stderr(err):
                self.assertEqual(mod.main(["input.spv"]), 0)
        self.assertEqual(err.getvalue(), "")
        summary = json.loads(out.getvalue())
        self.assertEqual(summary["opcode_counts"]["17"], 7)
        self.assertEqual(summary["entry_points"][1]["interface_ids"], [258, 511, 512])
        out, err = io.StringIO(), io.StringIO()
        with patch.object(Path, "open", return_value=io.BytesIO(bytes(3))):
            with redirect_stdout(out), redirect_stderr(err):
                self.assertEqual(mod.main(["bad.spv"]), 1)
        self.assertEqual(out.getvalue(), "")
        self.assertIn("bad.spv", err.getvalue())
        self.assertIn("multiple of 4", err.getvalue())

    def test_utf8_name_word_counts_at_each_nul_position(self):
        # Byte lengths and occupied words include a case where NUL needs a new word.
        for name, byte_count, word_count in (
            ("核", 3, 1),
            ("内核", 6, 2),
            ("内核α", 8, 3),
            ("矩阵乘", 9, 3),
            ("计算核心", 12, 4),
        ):
            with self.subTest(name=name):
                encoded = name.encode("utf-8")
                self.assertEqual(len(encoded), byte_count)
                packed = str_words(name)
                self.assertEqual(
                    struct.pack(f"<{word_count}I", *packed),
                    encoded + bytes(4 * word_count - byte_count),
                )
                operands = [6, 42, *packed, 256, 513]
                text, consumed = mod._decode_spv_string(operands, 2)
                self.assertEqual(text, name)
                self.assertEqual(consumed, word_count)
                report = mod.parse_spirv_words(HEADER + instr(15, *operands))
                entry = report["entry_points"][0]
                self.assertEqual(entry["name"], name)
                self.assertEqual(entry["interface_ids"], [256, 513])

    def test_consecutive_entry_points_with_variable_interfaces(self):
        cases = [
            (6, 21, "abc", []),
            (5, 22, "long", [256, 47, 255, 512, 8]),
            (6, 23, "x", [1023]),
            (5, 24, "abcdefgh", [17, 15]),
            (6, 25, "z", []),
        ]
        words = HEADER.copy()
        for model, func, name, ids in cases:
            words.extend(instr(15, model, func, *str_words(name), *ids))
        boundaries = [(i, wc) for i, _, wc, _ in mod.iter_instructions(words)]
        self.assertEqual(boundaries, [(5, 4), (9, 10), (19, 5), (24, 8), (32, 4)])
        report = mod.parse_spirv_words(words)
        self.assertEqual(report["opcode_counts"], {"15": 5})
        self.assertEqual(
            [
                (e["execution_model"], e["function_id"], e["name"], e["interface_ids"])
                for e in report["entry_points"]
            ],
            cases,
        )

    def test_interleaved_nops_and_long_instructions(self):
        # Operand words that look like instruction headers must stay in the payload.
        payload = [0, 0x00010000, 0x00020011, 0xFFFFFFFF] * 256
        extension = "x" * 1024
        words = (
            HEADER
            + instr(0)
            + instr(65534, *payload)
            + instr(0)
            + instr(17, 6)
            + instr(0)
            + instr(10, *str_words(extension))
            + instr(0)
        )
        rows = list(mod.iter_instructions(words))
        self.assertEqual(
            [(i, op, wc) for i, op, wc, _ in rows],
            [
                (5, 0, 1),
                (6, 65534, 1025),
                (1031, 0, 1),
                (1032, 17, 2),
                (1034, 0, 1),
                (1035, 10, 258),
                (1293, 0, 1),
            ],
        )
        self.assertEqual(rows[1][3], payload)
        self.assertEqual([row[3] for row in rows[::2]], [[], [], [], []])
        report = mod.parse_spirv_words(words)
        self.assertEqual(report["opcode_counts"], {"0": 4, "65534": 1, "17": 1, "10": 1})
        self.assertEqual(report["capabilities"], ["Kernel"])
        self.assertEqual(report["extensions"], [extension])

    def test_parse_100000_small_instructions(self):
        block = instr(0) + instr(65535, 42) + instr(0) + instr(65534, 7, 9)
        words = HEADER + block * 25_000
        start = perf_counter()
        report = mod.parse_spirv_words(words)
        elapsed = perf_counter() - start
        counts = report["opcode_counts"]
        self.assertEqual(report["instruction_count"], 100_000)
        self.assertEqual(counts, {"0": 50_000, "65535": 25_000, "65534": 25_000})
        self.assertEqual(sum(counts.values()), report["instruction_count"])
        self.assertLess(elapsed, 1.5)

    def test_single_byte_mutation_of_final_word_count(self):
        # The final instruction occupies four words. Flip only the low bit of wc.
        data = bytearray(self.data)
        last = len(self.words) - 4
        data[4 * last + 2] ^= 1
        mutated = mod.words_from_bytes(bytes(data))
        self.assertEqual(mutated[:last], self.words[:last])
        self.assertEqual(mutated[last:], [0x0005FFFF, 0, 0xFFFFFFFF, 42])
        expected = list(mod.iter_instructions(self.words))
        self.assertEqual(expected[-1], (last, 65535, 4, [0, 0xFFFFFFFF, 42]))
        it = mod.iter_instructions(mutated)
        prefix = [next(it) for _ in range(13)]
        self.assertEqual(prefix, expected[:-1])
        self.assertEqual(
            Counter(str(op) for _, op, _, _ in prefix),
            {"17": 7, "10": 3, "14": 1, "15": 2},
        )
        with self.assertRaisesRegex(mod.SpvFormatError, "^truncated instruction$"):
            next(it)
        with self.assertRaisesRegex(mod.SpvFormatError, "^truncated instruction$"):
            mod.parse_spirv_words(mutated)
        recovered = mod.parse_spirv_words(self.words)
        self.assertEqual(recovered["instruction_count"], 14)
        self.assertEqual(
            recovered["opcode_counts"], {"17": 7, "10": 3, "14": 1, "15": 2, "65535": 1}
        )


if __name__ == "__main__":
    unittest.main()
