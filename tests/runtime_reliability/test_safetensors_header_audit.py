"""CPU-only checks for the safetensors header and file audit."""

from contextlib import contextmanager, redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import unittest
from unittest import mock


spec = importlib.util.spec_from_file_location(
    "_runtime_reliability_safetensors_header_audit",
    Path(__file__).resolve().parents[2] / "tools/safetensors_header_audit.py",
)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


def _prefix(header):
    return struct.pack("<Q", len(header)) + header


def make_st(tensors_meta, payload_bytes=b"", pad_header=0):
    header = json.dumps(tensors_meta, separators=(",", ":"), ensure_ascii=False)
    return _prefix(header.encode("utf-8") + b" " * pad_header) + payload_bytes


def tensor(dtype, shape, begin, end):
    return {"dtype": dtype, "shape": shape, "data_offsets": [begin, end]}


class HeaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mixed = make_st({
            "w": tensor("F32", [2, 3], 0, 24),
            "__metadata__": {"format": "pt", "author": "xluda"},
            "scalar": tensor("BF16", [], 24, 26),
            "packed": tensor("I4", [5], 26, 29),
        }, bytes(range(29)), pad_header=7)

    def test_mixed_tensors_and_padded_header(self):
        result = mod.parse_safetensors_header(self.mixed)
        self.assertEqual(result["n_header"], len(self.mixed) - 8 - 29)
        self.assertEqual(result["tensor_count"], 3)
        self.assertTrue(result["has_metadata"])
        self.assertEqual(result["metadata"], {"format": "pt", "author": "xluda"})
        tensors = result["tensors"]
        self.assertEqual(list(tensors), ["packed", "scalar", "w"])
        self.assertEqual(tensors["w"], {
            "dtype": "F32", "shape": [2, 3], "numel": 6,
            "expected_bytes": 24, "begin": 0, "end": 24,
        })
        self.assertEqual(tensors["scalar"]["shape"], [])
        self.assertEqual(tensors["scalar"]["numel"], 1)
        self.assertEqual(tensors["scalar"]["expected_bytes"], 2)
        self.assertEqual(tensors["packed"]["numel"], 5)
        self.assertEqual(tensors["packed"]["expected_bytes"], 3)
        self.assertEqual(result["max_end"], 29)
        self.assertEqual(result["data_region_size"], 29)
        self.assertEqual(result["trailing_bytes"], 0)
        self.assertEqual(result["alignment_gaps_bytes"], 0)
        self.assertEqual(result["overlaps"], [])
        self.assertFalse(result["truncated_data"])
        self.assertTrue(result["ok"])

    def test_byte_widths_and_i4_rounding(self):
        for width, dtypes in (
            (1, ["BOOL", "U8", "I8", "F8_E5M2", "F8_E4M3"]),
            (2, ["F16", "BF16", "I16", "U16"]),
            (4, ["F32", "I32", "U32"]),
            (8, ["F64", "I64", "U64"]),
        ):
            for dtype in dtypes:
                with self.subTest(dtype=dtype):
                    size = 3 * width
                    data = make_st({"t": tensor(dtype, [3], 0, size)}, bytes(size))
                    report = mod.parse_safetensors_header(data)
                    self.assertEqual(report["tensors"]["t"]["expected_bytes"], size)
                    self.assertTrue(report["ok"])
        for count, size in ((0, 0), (1, 1), (2, 1), (5, 3), (6, 3)):
            with self.subTest(i4_count=count):
                data = make_st({"t": tensor("I4", [count], 0, size)}, bytes(size))
                report = mod.parse_safetensors_header(data)
                self.assertEqual(report["tensors"]["t"]["expected_bytes"], size)
                self.assertTrue(report["ok"])

    def test_trailing_policy(self):
        padded = self.mixed + bytes(16)
        strict = mod.parse_safetensors_header(padded)
        relaxed = mod.parse_safetensors_header(padded, strict_trailing=False)
        self.assertEqual(strict["trailing_bytes"], 16)
        self.assertEqual(strict["unaccounted_trailing_bytes"], 16)
        self.assertFalse(strict["truncated_data"])
        self.assertFalse(strict["ok"])
        self.assertEqual(relaxed["trailing_bytes"], 16)
        self.assertEqual(relaxed["unaccounted_trailing_bytes"], 0)
        self.assertTrue(relaxed["ok"])

    def test_empty_header_and_bytes_like_inputs(self):
        data = make_st({})
        empty = mod.parse_safetensors_header(data, max_header_bytes=2)
        self.assertEqual(empty["n_header"], 2)
        self.assertEqual(empty["tensor_count"], 0)
        self.assertFalse(empty["has_metadata"])
        self.assertEqual(empty["metadata"], {})
        self.assertEqual(empty["max_end"], 0)
        self.assertTrue(empty["ok"])
        self.assertEqual(mod.parse_safetensors_header(bytearray(data)), empty)
        self.assertEqual(mod.parse_safetensors_header(memoryview(data).cast("H")), empty)
        spread = bytearray(2 * len(data))
        spread[::2] = data
        self.assertEqual(mod.parse_safetensors_header(memoryview(spread)[::2]), empty)
        meta = make_st({"__metadata__": {"说明": "模型"}, "权重": tensor("U8", [], 0, 1)}, b"x")
        report = mod.parse_safetensors_header(memoryview(meta))
        self.assertEqual(report["metadata"]["说明"], "模型")
        self.assertEqual(report["tensors"]["权重"]["numel"], 1)
        self.assertEqual(report["n_header"], len(meta) - 9)

    def test_overlap_and_interior_empty_tensor(self):
        fields = {
            "B": tensor("U8", [6], 5, 11),
            "empty": tensor("F32", [0, 4], 6, 6),
            "A": tensor("F16", [4], 0, 8),
        }
        report = mod.parse_safetensors_header(make_st(fields, bytes(11)))
        self.assertEqual(report["overlaps"], [{"a": "A", "b": "B", "overlap_bytes": 3}])
        self.assertEqual(report["trailing_bytes"], 0)
        self.assertFalse(report["ok"])
        fields["B"] = tensor("U8", [6], 8, 14)
        report = mod.parse_safetensors_header(make_st(fields, bytes(14)))
        self.assertEqual(report["overlaps"], [])
        self.assertEqual(report["tensors"]["empty"]["numel"], 0)
        self.assertEqual(report["tensors"]["empty"]["expected_bytes"], 0)
        self.assertEqual(report["alignment_gaps_bytes"], 0)
        self.assertTrue(report["ok"])

    def test_nested_overlap_and_alignment_gaps(self):
        fields = {
            "outer": tensor("U8", [12], 0, 12),
            "inner": tensor("U8", [2], 2, 4),
            "empty": tensor("BOOL", [0], 13, 13),
            "last": tensor("I32", [], 16, 20),
        }
        nested = mod.parse_safetensors_header(make_st(fields, bytes(20)))
        self.assertEqual(nested["overlaps"], [
            {"a": "outer", "b": "inner", "overlap_bytes": 2},
        ])
        self.assertEqual(nested["gaps"], [{"begin": 12, "end": 16, "gap_bytes": 4}])
        self.assertEqual(nested["alignment_gaps_bytes"], 4)
        self.assertFalse(nested["ok"])
        del fields["inner"]
        fields["tail"] = tensor("U8", [], 22, 23)
        aligned = mod.parse_safetensors_header(make_st(fields, bytes(23)))
        self.assertEqual(aligned["alignment_gaps_bytes"], 6)
        self.assertEqual(len(aligned["gaps"]), 2)
        self.assertTrue(aligned["ok"])

    def test_prefix_assumption_and_truncated_payload(self):
        data = make_st({"t": tensor("F32", [4], 0, 16)}, bytes(8))
        prefix = mod.parse_safetensors_header(data[:-8], complete_file=False)
        self.assertEqual(prefix["data_region_size"], 16)
        self.assertEqual(prefix["trailing_bytes"], 0)
        self.assertTrue(prefix["ok"])
        for strict in (False, True):
            with self.subTest(strict=strict):
                report = mod.parse_safetensors_header(data, strict_trailing=strict)
                self.assertEqual(report["data_region_size"], 8)
                self.assertEqual(report["trailing_bytes"], -8)
                self.assertEqual(report["unaccounted_trailing_bytes"], 0)
                self.assertTrue(report["truncated_data"])
                self.assertFalse(report["ok"])
        zero = mod.parse_safetensors_header(make_st({"zero": tensor("I4", [0], 4, 4)}))
        self.assertEqual(zero["max_end"], 4)
        self.assertEqual(zero["overlaps"], [])
        self.assertTrue(zero["truncated_data"])

    def test_invalid_framing_and_json(self):
        with self.assertRaises(mod.SafetensorsFormatError):
            mod.parse_safetensors_header("not bytes")
        with self.assertRaises(mod.SafetensorsFormatError):
            mod.parse_safetensors_header(bytes(7))
        with self.assertRaises(mod.SafetensorsFormatError):
            mod.parse_safetensors_header(bytes(8))
        with self.assertRaisesRegex(mod.SafetensorsFormatError, "invalid header length"):
            mod.parse_safetensors_header(struct.pack("<Q", 10**12))
        with self.assertRaises(mod.SafetensorsFormatError):
            mod.parse_safetensors_header(make_st({}), max_header_bytes=1)
        with self.assertRaises(mod.SafetensorsFormatError):
            mod.parse_safetensors_header(make_st({})[:-1], complete_file=False)
        with self.assertRaises(mod.SafetensorsFormatError) as caught:
            mod.parse_safetensors_header(_prefix(bytes([255])))
        self.assertIsInstance(caught.exception.__cause__, UnicodeDecodeError)
        with self.assertRaises(mod.SafetensorsFormatError):
            mod.parse_safetensors_header(_prefix(b'{"w":}'))
        with self.assertRaises(mod.SafetensorsFormatError):
            mod.parse_safetensors_header(_prefix(b'{"w":NaN}'))
        for value in ([], "hello", 14, None):
            with self.subTest(top_level=value):
                with self.assertRaises(mod.SafetensorsFormatError):
                    mod.parse_safetensors_header(make_st(value))

    def test_duplicate_keys_at_any_depth(self):
        duplicate_tensor = (
            b'{"a":{"dtype":"U8","shape":[2],"data_offsets":[0,2]},'
            b'"w":{"dtype":"U8","shape":[2],"data_offsets":[2,4]},'
            b'"w":{"dtype":"U8","shape":[2],"data_offsets":[1,3]}}'
        )
        with self.assertRaisesRegex(mod.SafetensorsFormatError, "duplicate json key 'w'"):
            mod.parse_safetensors_header(_prefix(duplicate_tensor) + bytes(4))
        with self.assertRaisesRegex(mod.SafetensorsFormatError, "duplicate json key 'shape'"):
            mod.parse_safetensors_header(_prefix(
                b'{"t":{"dtype":"U8","shape":[1],"shape":[0],"data_offsets":[0,0]}}'
            ))
        with self.assertRaisesRegex(mod.SafetensorsFormatError, "duplicate json key 'a'"):
            mod.parse_safetensors_header(_prefix(b'{"__metadata__":{"a":"1","a":"2"}}'))

    def test_invalid_tensor_fields_and_metadata(self):
        valid = tensor("U8", [1], 0, 1)
        for field, invalid_values in (
            ("dtype", [False, None, ["U8"]]),
            ("shape", [[-1], [True], [1.0], "1", None, [0, -1]]),
            ("data_offsets", [[0, 1, 2], [0], [-1, 0], [2, 1], [False, 1], [0, True],
                              [0.0, 1], "01", None]),
        ):
            with self.subTest(missing=field):
                entry = valid.copy()
                del entry[field]
                with self.assertRaises(mod.SafetensorsFormatError):
                    mod.parse_safetensors_header(make_st({"t": entry}))
            for value in invalid_values:
                with self.subTest(field=field, value=value):
                    with self.assertRaises(mod.SafetensorsFormatError):
                        mod.parse_safetensors_header(make_st({"t": {**valid, field: value}}))
        with self.assertRaises(mod.SafetensorsFormatError):
            mod.parse_safetensors_header(make_st({"t": []}))
        with self.assertRaises(mod.SafetensorsFormatError) as caught:
            mod.parse_safetensors_header(make_st({"t": tensor("INT99", [0], 0, 0)}))
        self.assertEqual(caught.exception.unknown_dtypes, ["INT99"])
        with self.assertRaises(mod.SafetensorsFormatError):
            mod.parse_safetensors_header(make_st({"__metadata__": {"format": 1}}))
        with self.assertRaises(mod.SafetensorsFormatError):
            mod.parse_safetensors_header(make_st({"__metadata__": []}))

    def test_inconsistent_byte_spans(self):
        with self.assertRaises(mod.SafetensorsFormatError):
            mod.parse_safetensors_header(make_st({"w": tensor("F32", [2, 3], 0, 23)}))
        with self.assertRaises(mod.SafetensorsFormatError):
            mod.parse_safetensors_header(make_st({"w": tensor("I4", [5], 0, 2)}))
        with self.assertRaises(mod.SafetensorsFormatError):
            mod.parse_safetensors_header(make_st({"w": tensor("F16", [0, 4], 0, 1)}))
        with self.assertRaises(mod.SafetensorsFormatError):
            mod.parse_safetensors_header(make_st({"w": tensor("BOOL", [], 0, 0)}))
        large = [10**12] * 100
        with self.assertRaises(mod.SafetensorsFormatError):
            mod.parse_safetensors_header(make_st({"w": tensor("U8", large, 0, 1)}))
        zero = make_st({"w": tensor("U8", large + [0], 0, 0)})
        self.assertEqual(mod.parse_safetensors_header(zero)["tensors"]["w"]["numel"], 0)


class BoundaryTests(unittest.TestCase):
    def test_interior_gaps_are_independent_of_trailing_bytes(self):
        data = make_st({
            "last": tensor("U8", [3], 19, 22),
            "first": tensor("U8", [5], 0, 5),
            "middle": tensor("U8", [4], 8, 12),
        }, bytes(22))
        expected = [
            {"begin": 5, "end": 8, "gap_bytes": 3},
            {"begin": 12, "end": 19, "gap_bytes": 7},
        ]
        for tail, strict, ok in ((0, True, True), (6, True, False), (6, False, True)):
            with self.subTest(tail=tail, strict=strict):
                report = mod.parse_safetensors_header(data + bytes(tail), strict_trailing=strict)
                self.assertEqual(report["gaps"], expected)
                self.assertEqual(report["alignment_gaps_bytes"], 10)
                self.assertEqual(report["max_end"], 22)
                self.assertEqual(report["data_region_size"], 22 + tail)
                self.assertEqual(report["trailing_bytes"], tail)
                self.assertIs(report["ok"], ok)

    def test_all_nested_and_crossing_overlap_pairs(self):
        for b_end in (4, 6):
            with self.subTest(b_end=b_end):
                data = make_st({
                    "C": tensor("U8", [3], 5, 8),
                    "B": tensor("U8", [b_end - 2], 2, b_end),
                    "A": tensor("U8", [10], 0, 10),
                }, bytes(10))
                expected = [
                    {"a": "A", "b": "B", "overlap_bytes": b_end - 2},
                    {"a": "A", "b": "C", "overlap_bytes": 3},
                ]
                if b_end == 6:
                    expected.append({"a": "B", "b": "C", "overlap_bytes": 1})
                report = mod.parse_safetensors_header(data)
                self.assertEqual(report["overlaps"], expected)
                self.assertEqual(report["alignment_gaps_bytes"], 0)
                self.assertFalse(report["ok"])

        # The first declaration sorts last by name and spans all the inner tensors.
        fields = {"z": tensor("U8", [128], 0, 128)}
        for start in reversed(range(1, 128)):
            fields[f"t{start}"] = tensor("U8", [], start, start + 1)
        report = mod.parse_safetensors_header(make_st(fields, bytes(128)))
        self.assertEqual(report["overlaps"], [
            {"a": "z", "b": f"t{i}", "overlap_bytes": 1} for i in range(1, 128)
        ])
        self.assertEqual(report["gaps"], [])
        self.assertFalse(report["ok"])

    def test_scalar_and_zero_length_vector(self):
        data = make_st({
            "scalar": tensor("F64", [], 0, 8),
            "empty": tensor("F64", [0], 0, 0),
        }, bytes(8))
        report = mod.parse_safetensors_header(data)
        scalar = report["tensors"]["scalar"]
        empty = report["tensors"]["empty"]
        self.assertEqual(scalar["numel"], 1)
        self.assertEqual(scalar["expected_bytes"], 8)
        self.assertEqual(empty["numel"], 0)
        self.assertEqual(empty["expected_bytes"], 0)
        self.assertEqual(report["overlaps"], [])
        self.assertTrue(report["ok"])

    def test_crlf_and_utf8_metadata_round_trip(self):
        metadata = {"作者": "小林", "说明": "第一行\r\n第二行"}
        document = json.dumps({"__metadata__": metadata}, ensure_ascii=False, indent=2)
        raw = document.replace("\n", "\r\n").encode("utf-8")
        report = mod.parse_safetensors_header(_prefix(raw))
        self.assertEqual(report["n_header"], len(raw))
        self.assertEqual(report["metadata"], metadata)
        self.assertTrue(report["ok"])
        rebuilt = make_st({"__metadata__": report["metadata"]})
        self.assertEqual(mod.parse_safetensors_header(rebuilt)["metadata"], metadata)

    def test_large_header_limit_precedes_json_decoding(self):
        size = 1024 * 1024
        data = make_st({}, pad_header=size - 2)
        self.assertEqual(len(data), size + 8)
        with mock.patch.object(mod.json, "loads") as decode:
            with self.assertRaisesRegex(mod.SafetensorsFormatError, "invalid header length"):
                mod.parse_safetensors_header(data, max_header_bytes=256)
            decode.assert_not_called()
        report = mod.parse_safetensors_header(data, max_header_bytes=size)
        self.assertEqual(report["n_header"], size)
        self.assertTrue(report["ok"])


@contextmanager
def track_reads(path):
    with (
        path.open("rb", buffering=0) as stream,
        mock.patch.object(stream, "read", wraps=stream.read) as read,
        mock.patch.object(mod, "open", return_value=stream, create=True),
    ):
        yield read


class FileAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = None
        if sys.platform == "win32":
            root = Path(r"G:\xluda-esimd\tmp\W32C18_SAFETENSORS")
            root.mkdir(parents=True, exist_ok=True)
        cls.directory = Path(tempfile.mkdtemp(dir=root))
        cls.addClassCleanup(shutil.rmtree, cls.directory, ignore_errors=True)
        cls.good = cls.directory / "good.safetensors"
        cls.short = cls.directory / "short.safetensors"
        cls.incomplete_header = cls.directory / "incomplete_header.safetensors"
        cls.padded = cls.directory / "padded.safetensors"
        cls.invalid = cls.directory / "invalid.safetensors"
        cls.missing = cls.directory / "missing.safetensors"
        data = make_st({"w": tensor("F32", [4], 0, 16)}, bytes(16), pad_header=5)
        cls.header_size = len(data) - 8 - 16
        cls.good.write_bytes(data)
        cls.short.write_bytes(data[:-8])
        cls.incomplete_header.write_bytes(data[:8 + cls.header_size - 1])
        cls.padded.write_bytes(data + bytes(16))
        cls.invalid.write_bytes(make_st({"w": tensor("INT99", [1], 0, 1)}))

    def test_header_only_reads_exactly_prefix_and_detects_truncation(self):
        with track_reads(self.short) as read:
            report = mod.inspect_safetensors_file(self.short, read_header_only=True)
            self.assertEqual(read.call_args_list, [mock.call(8), mock.call(self.header_size)])
        self.assertEqual(report["data_region_size"], 8)
        self.assertEqual(report["max_end"], 16)
        self.assertEqual(report["trailing_bytes"], -8)
        self.assertTrue(report["truncated_data"])
        self.assertFalse(report["ok"])
        self.assertEqual(report, mod.inspect_safetensors_file(self.short, read_header_only=False))

    def test_header_only_matches_full_inspection(self):
        for path in (self.good, self.padded, self.short):
            with self.subTest(path=path):
                self.assertEqual(
                    mod.inspect_safetensors_file(path),
                    mod.inspect_safetensors_file(path, read_header_only=False),
                )
        padded = mod.inspect_safetensors_file(self.padded)
        self.assertEqual(padded["unaccounted_trailing_bytes"], 16)
        self.assertFalse(padded["ok"])
        self.assertTrue(mod.inspect_safetensors_file(self.padded, strict_trailing=False)["ok"])
        with self.assertRaises(FileNotFoundError):
            mod.inspect_safetensors_file(self.missing)

    def test_file_header_limit_checked_before_body_read(self):
        for header_only in (True, False):
            with self.subTest(header_only=header_only), track_reads(self.good) as read:
                with self.assertRaises(mod.SafetensorsFormatError):
                    mod.inspect_safetensors_file(
                        self.good, read_header_only=header_only, max_header_bytes=2
                    )
                self.assertEqual(read.call_args_list, [mock.call(8)])

    def test_missing_header_padding_is_a_format_error(self):
        for header_only in (True, False):
            with self.subTest(header_only=header_only):
                with self.assertRaisesRegex(mod.SafetensorsFormatError, "truncated JSON header"):
                    mod.inspect_safetensors_file(self.incomplete_header, read_header_only=header_only)

    def run_cli_json(self, *args):
        output = io.StringIO()
        with redirect_stdout(output):
            code = mod.main([*args, "--json"])
        return code, json.loads(output.getvalue())

    def test_cli_exit_codes_and_reports(self):
        code, report = self.run_cli_json("audit", self.good)
        self.assertEqual(code, 0)
        self.assertTrue(report["ok"])
        self.assertEqual(report["data_region_size"], 16)
        code, report = self.run_cli_json(str(self.short), "--full")
        self.assertEqual(code, 2)
        self.assertFalse(report["ok"])
        self.assertTrue(report["truncated_data"])
        self.assertEqual(report["trailing_bytes"], -8)
        code, report = self.run_cli_json(str(self.invalid))
        self.assertEqual(code, 3)
        self.assertFalse(report["ok"])
        self.assertIn("unknown dtype", report["error"])
        self.assertEqual(report["unknown_dtypes"], ["INT99"])
        code, report = self.run_cli_json(str(self.missing))
        self.assertEqual(code, 3)
        self.assertFalse(report["ok"])
        self.assertIn("error", report)

    def test_cli_text(self):
        output = io.StringIO()
        with redirect_stdout(output):
            code = mod.main([str(self.padded)])
        self.assertEqual(code, 2)
        self.assertIn("FAIL tensors=1", output.getvalue())
        self.assertIn("trailing_bytes=16", output.getvalue())


if __name__ == "__main__":
    unittest.main()
