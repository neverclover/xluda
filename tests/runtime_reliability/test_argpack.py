"""CPU-only ABI checks for the ESIMD struct argument packer."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
import importlib.util
import math
from pathlib import Path
import struct
import sys
from threading import Barrier, get_ident
from time import perf_counter
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "python/cuda_a770/_argpack.py"
spec = importlib.util.spec_from_file_location("_cuda_a770_argpack_cpu_tests", TARGET)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


class ArgPackTests(unittest.TestCase):
    def test_alignment_and_zero_padding(self):
        layout = mod.build_layout([
            {"name": "a", "type": "u32"},
            {"name": "b", "type": "u64"},
            {"name": "c", "type": "f32"},
        ])
        self.assertEqual(mod.field_offsets(layout), {"a": 0, "b": 8, "c": 16})
        self.assertEqual(layout.size, 24)
        self.assertEqual(layout.align, 8)
        self.assertIsInstance(layout.fields, tuple)
        self.assertEqual(layout.fields[1], mod.FieldLayout("b", "u64", 8, 8, 8, 1, 8, "Q", None))
        with self.assertRaises(FrozenInstanceError):
            layout.size = 20
        with self.assertRaises(FrozenInstanceError):
            layout.fields[1].offset = 4

        values = {"a": 0x12345678, "b": 0xFEDCBA9876543210, "c": 1.5}
        buf = mod.pack_struct(layout, values)
        self.assertIsInstance(buf, bytes)
        self.assertEqual(len(buf), 24)
        self.assertEqual(buf[4:8], b"\x00" * 4)
        self.assertEqual(buf[20:24], b"\x00" * 4)
        self.assertEqual(buf, struct.pack("<I4xQf4x", *values.values()))
        self.assertEqual(mod.unpack_struct(layout, buf), values)

    def test_wide_field_after_byte(self):
        fields = [{"name": "x", "type": "u8"}, {"name": "y", "type": "u64"}]
        layout = mod.build_layout(iter(fields))
        self.assertEqual(mod.field_offsets(layout), {"x": 0, "y": 8})
        self.assertEqual(layout.size, 16)
        self.assertEqual(layout.align, 8)
        self.assertEqual(mod.pack_struct(layout, (1, 2)), struct.pack("<B7xQ", 1, 2))

    def test_compact_scalar_array(self):
        fields = [
            {"name": "tag", "type": "u8"},
            {"name": "arr", "type": "u16", "count": 3},
        ]
        layout = mod.build_layout(fields)
        arr = layout.fields[1]
        self.assertEqual(arr.offset, 2)
        self.assertEqual(arr.align, 2)
        self.assertEqual(arr.elem_size, 2)
        self.assertEqual(arr.size, 6)
        self.assertEqual(arr.count, 3)
        self.assertIsNone(arr.struct_char)
        self.assertIsNone(arr.nested)
        self.assertEqual(layout.size, 8)
        self.assertEqual(layout.align, 2)
        buf = mod.pack_struct(layout, {"tag": 7, "arr": [1, 2, 3]})
        self.assertEqual(buf, b"\x07\x00\x01\x00\x02\x00\x03\x00")
        self.assertEqual(struct.unpack_from("<3H", buf, 2), (1, 2, 3))
        self.assertEqual(mod.unpack_struct(layout, buf)["arr"], [1, 2, 3])
        self.assertEqual(buf, mod.pack_struct(layout, (7, (1, 2, 3))))
        extended = mod.build_layout(fields + [{"name": "z", "type": "u32"}])
        self.assertEqual(mod.field_offsets(extended), {"tag": 0, "arr": 2, "z": 8})
        self.assertEqual(extended.size, 12)

    def test_nested_offsets_and_descriptor_equivalence(self):
        inner = [{"name": "x", "type": "u32"}, {"name": "y", "type": "u64"}]

        def outer(descriptor):
            return mod.build_layout([
                {"name": "tag", "type": "u8"},
                {"name": "inner", "type": descriptor},
                {"name": "z", "type": "u32"},
            ])

        layout = outer({"struct": inner})
        alternate = outer(("struct", inner))
        self.assertEqual(layout, alternate)
        self.assertEqual(mod.field_offsets(layout), {"tag": 0, "inner": 8, "z": 24})
        self.assertEqual(layout.size, 32)
        self.assertEqual(layout.align, 8)
        field = layout.fields[1]
        self.assertIsNone(field.struct_char)
        self.assertEqual(field.nested.size, 16)
        self.assertEqual(field.nested.align, 8)
        self.assertEqual(mod.field_offsets(field.nested), {"x": 0, "y": 8})
        x, y = 0x11223344, 0xFEDCBA9876543210
        values = {"tag": 3, "inner": {"x": x, "y": y}, "z": 42}
        buf = mod.pack_struct(layout, values)
        self.assertEqual(struct.unpack_from("<I", buf, 8)[0], x)
        self.assertEqual(struct.unpack_from("<Q", buf, 16)[0], y)
        self.assertEqual(buf[1:8], bytes(7))
        self.assertEqual(buf[12:16], bytes(4))
        self.assertEqual(buf[28:], bytes(4))
        self.assertEqual(buf, mod.pack_struct(alternate, [3, (x, y), 42]))
        self.assertEqual(mod.unpack_struct(alternate, buf), values)

    def test_struct_array_stride_includes_tail_padding(self):
        inner = [{"name": "addr", "type": "ptr"}, {"name": "flag", "type": "u8"}]
        layout = mod.build_layout([
            {"name": "n", "type": "u32"},
            {"name": "items", "type": ("struct", inner), "count": 2},
            {"name": "end", "type": "u8"},
        ])
        items = layout.fields[1]
        self.assertEqual(mod.field_offsets(layout), {"n": 0, "items": 8, "end": 40})
        self.assertEqual(items.elem_size, 16)
        self.assertEqual(items.size, 32)
        self.assertEqual(items.align, 8)
        self.assertIsNone(items.struct_char)
        self.assertEqual(layout.size, 48)
        buf = mod.pack_struct(layout, (2, [{"addr": 11, "flag": 1}, [22, 2]], 3))
        self.assertEqual(buf, struct.pack("<I4xQB7xQB7xB7x", 2, 11, 1, 22, 2, 3))
        self.assertEqual(mod.unpack_struct(layout, buf), {
            "n": 2, "items": [{"addr": 11, "flag": 1}, {"addr": 22, "flag": 2}], "end": 3,
        })
        with self.assertRaises(ValueError):
            mod.pack_struct(layout, (2, [(11, 1), {"addr": 22}], 3))

    def test_mapping_and_positional_values(self):
        layout = mod.build_layout([
            {"name": "n", "type": "i32"},
            {"name": "addr", "type": "ptr"},
        ])
        buf = mod.pack_struct(layout, {"addr": 0x123456789ABC, "n": -7})
        self.assertEqual(buf, mod.pack_struct(layout, [-7, 0x123456789ABC]))
        self.assertEqual(buf, mod.pack_struct(layout, (-7, 0x123456789ABC)))
        for bad in ({"n": 1}, {"n": 1, "addr": 2, "extra": 3},
                    {"n": 1, "other": 2}, [1], (1, 2, 3)):
            with self.subTest(values=bad), self.assertRaises(ValueError):
                mod.pack_struct(layout, bad)
        for bad in ("12", b"12", 12, None):
            with self.subTest(values=bad), self.assertRaises(TypeError):
                mod.pack_struct(layout, bad)

    def test_scalar_and_array_input_shapes(self):
        scalar = mod.build_layout([{"name": "a", "type": "u8", "count": 1}])
        self.assertEqual(mod.pack_struct(scalar, {"a": 9}), b"\x09")
        self.assertEqual(scalar.fields[0].struct_char, "B")
        with self.assertRaises(TypeError):
            mod.pack_struct(scalar, {"a": [9]})
        array = mod.build_layout([{"name": "a", "type": "u8", "count": 2}])
        for bad in (1, "ab", b"ab", range(2)):
            with self.subTest(value=bad), self.assertRaises(TypeError):
                mod.pack_struct(array, {"a": bad})
        for bad in ([1], (1, 2, 3), [1, 256]):
            with self.subTest(value=bad), self.assertRaises(ValueError):
                mod.pack_struct(array, {"a": bad})
        with self.assertRaises(TypeError):
            mod.pack_struct(array, {"a": [1, True]})

    def test_integer_boundaries_and_formats(self):
        cases = [
            ("u8", "B", 0, 255),
            ("i8", "b", -128, 127),
            ("u16", "H", 0, 65535),
            ("i16", "h", -32768, 32767),
            ("u32", "I", 0, 2**32 - 1),
            ("i32", "i", -(2**31), 2**31 - 1),
            ("u64", "Q", 0, 2**64 - 1),
            ("i64", "q", -(2**63), 2**63 - 1),
            ("ptr", "Q", 0, 2**64 - 1),
        ]
        for kind, char, low, high in cases:
            layout = mod.build_layout([{"name": "x", "type": kind}])
            with self.subTest(kind=kind):
                self.assertEqual(layout.fields[0].struct_char, char)
                self.assertEqual(layout.align, struct.calcsize("<" + char))
                for value in (low, high):
                    buf = mod.pack_struct(layout, [value])
                    self.assertEqual(buf, struct.pack("<" + char, value))
                    self.assertEqual(mod.unpack_struct(layout, buf), {"x": value})
            for bad in (low - 1, high + 1):
                with self.subTest(kind=kind, value=bad), self.assertRaises(ValueError):
                    mod.pack_struct(layout, [bad])
            for bad in (1.5, True, False, "1"):
                with self.subTest(kind=kind, value=bad), self.assertRaises(TypeError):
                    mod.pack_struct(layout, [bad])

    def test_float_precision_types_and_overflow(self):
        layout = mod.build_layout([
            {"name": "x", "type": "f32"},
            {"name": "y", "type": "f64"},
        ])
        expected = struct.pack("<f4xd", 0.1, -7)
        self.assertEqual(mod.pack_struct(layout, [0.1, -7]), expected)
        values = mod.unpack_struct(layout, expected)
        self.assertEqual(values["x"], struct.unpack_from("<f", expected, 0)[0])
        self.assertEqual(values["y"], -7.0)
        self.assertIsInstance(values["y"], float)
        for bad in ([True, 0], [0, False], ["1.0", 0], [0, None]):
            with self.subTest(values=bad), self.assertRaises(TypeError):
                mod.pack_struct(layout, bad)
        for bad in ([1e39, 0], [-1e39, 0], [0, 10**400]):
            with self.subTest(values=bad), self.assertRaises(ValueError):
                mod.pack_struct(layout, bad)
        with self.assertRaises(ValueError):
            mod.pack_struct(layout, [1e39, 0], allow_nonfinite=True)

    def test_nonfinite_opt_in(self):
        for kind in ("f32", "f64"):
            layout = mod.build_layout([{"name": "x", "type": kind}])
            for value in (float("nan"), float("inf"), -float("inf")):
                with self.subTest(kind=kind, value=value):
                    with self.assertRaises(ValueError):
                        mod.pack_struct(layout, [value])
                    buf = mod.pack_struct(layout, [value], allow_nonfinite=True)
                    result = mod.unpack_struct(layout, buf)["x"]
                    if math.isnan(value):
                        self.assertTrue(math.isnan(result))
                    else:
                        self.assertEqual(result, value)

    def test_nested_nonfinite_opt_in(self):
        inner = [{"name": "weights", "type": "f32", "count": 2}]
        layout = mod.build_layout([{"name": "inner", "type": {"struct": inner}}])
        values = {"inner": {"weights": [1.0, math.inf]}}
        with self.assertRaises(ValueError):
            mod.pack_struct(layout, values)
        with self.assertRaises(TypeError):
            mod.pack_struct(layout, values, allow_nonfinite="false")
        buf = mod.pack_struct(layout, values, allow_nonfinite=True)
        self.assertEqual(buf, struct.pack("<ff", 1.0, math.inf))
        self.assertEqual(mod.unpack_struct(layout, buf), values)

    def test_unpack_buffer_types_and_exact_length(self):
        layout = mod.build_layout([{"name": "n", "type": "u32"}])
        buf = b"\x01\x02\x03\x04"
        strided = memoryview(b"\x01-\x02-\x03-\x04-")[::2]
        for data in (buf, bytearray(buf), memoryview(buf), strided):
            with self.subTest(data=data):
                self.assertEqual(mod.unpack_struct(layout, data), {"n": 0x04030201})
        for bad in (buf[:-1], buf + b"\x00", memoryview(bytes(8)).cast("H")):
            with self.subTest(data=bad), self.assertRaises(ValueError):
                mod.unpack_struct(layout, bad)
        with self.assertRaises(TypeError):
            mod.unpack_struct(layout, "1234")

    def test_invalid_field_definitions(self):
        valid = {"name": "x", "type": "u8"}
        for bad in ([], [valid, valid], [{}], [None], [{"type": "i32"}],
                    [{"name": "x"}], [{"name": "x", "type": "unknown"}]):
            with self.subTest(fields=bad), self.assertRaises(ValueError):
                mod.build_layout(bad)
        for name in ("", "1first", "bad-name", "x y", 3, None):
            with self.subTest(name=name), self.assertRaises(ValueError):
                mod.build_layout([{"name": name, "type": "u8"}])
        for count in (0, -1, True, False, 1.0, "3", None):
            with self.subTest(count=count), self.assertRaises(ValueError):
                mod.build_layout([dict(valid, count=count)])

    def test_raw_fields_are_not_a_compiled_layout(self):
        fields = [{"name": "n", "type": "u8"}]
        with self.assertRaisesRegex(TypeError, "StructLayout"):
            mod.field_offsets(fields)
        with self.assertRaisesRegex(TypeError, "StructLayout"):
            mod.pack_struct(fields, [1])
        with self.assertRaisesRegex(TypeError, "StructLayout"):
            mod.unpack_struct(fields, b"\x01")

    def test_invalid_nested_definitions(self):
        x = {"name": "x", "type": "i16"}
        for bad in ({"struct": []}, {"struct": [x, x]}, {"struct": None},
                    {"struct": [x], "extra": 1}, ("struct",), ("union", [x]),
                    ("struct", [x], 1), ["struct", [x]], {}):
            with self.subTest(descriptor=bad), self.assertRaises(ValueError):
                mod.build_layout([{"name": "child", "type": bad}])
        recursive = []
        recursive.append({"name": "self", "type": ("struct", recursive)})
        with self.assertRaises(ValueError):
            mod.build_layout(recursive)

    def test_large_layout_uses_exact_integer_offsets(self):
        count = 2**53 + 1
        layout = mod.build_layout([
            {"name": "bytes", "type": "u8", "count": count},
            {"name": "ptr", "type": "ptr"},
        ])
        self.assertEqual(layout.fields[1].offset, 2**53 + 8)
        self.assertEqual(layout.size, 2**53 + 16)


class ArgPackBoundaryTests(unittest.TestCase):
    def test_explicit_little_endian_and_natural_alignment(self):
        fields = [
            {"name": "a", "type": "u8"},
            {"name": "b", "type": "i64"},
            {"name": "c", "type": "i8"},
            {"name": "d", "type": "u16"},
            {"name": "e", "type": "f32"},
            {"name": "f", "type": "i16"},
            {"name": "g", "type": "f64"},
            {"name": "h", "type": "u32"},
            {"name": "i", "type": "i32"},
            {"name": "pair", "type": {"struct": [
                {"name": "addr", "type": "ptr"}, {"name": "n", "type": "u64"},
            ]}},
            {"name": "tail", "type": "u8", "count": 3},
        ]
        values = {
            "a": 1, "b": -2**40, "c": -3, "d": 0x1234, "e": 1.25,
            "f": -321, "g": -2.125, "h": 0x12345678, "i": -123456,
            "pair": {"addr": 0x0102030405060708, "n": 2**63 + 1}, "tail": [4, 5, 6],
        }
        # Native and explicit little-endian scalars can produce identical bytes.
        # Observe the actual formats without replacing the standard library codec.
        with patch.object(mod, "struct", wraps=struct) as codec:
            layout = mod.build_layout(fields)
            buf = mod.pack_struct(layout, values)
            decoded = mod.unpack_struct(layout, buf)
        self.assertTrue(codec.pack_into.called)
        self.assertTrue(codec.unpack_from.called)
        for call in codec.mock_calls:
            self.assertTrue(call.args[0].startswith("<"), call)
        self.assertEqual(mod.field_offsets(layout), {
            "a": 0, "b": 8, "c": 16, "d": 18, "e": 20, "f": 24,
            "g": 32, "h": 40, "i": 44, "pair": 48, "tail": 64,
        })
        self.assertEqual(layout.align, 8)
        self.assertEqual(layout.size, 72)
        self.assertEqual(buf, struct.pack(
            "<B7xqbxHfh6xdIiQQ3B5x", 1, -2**40, -3, 0x1234, 1.25, -321,
            -2.125, 0x12345678, -123456, 0x0102030405060708, 2**63 + 1, 4, 5, 6,
        ))
        self.assertEqual(decoded, values)

    def test_three_nested_levels_with_struct_arrays(self):
        sample = [{"name": "value", "type": "f32"}, {"name": "lane", "type": "u8"}]
        group = [
            {"name": "key", "type": "u16"},
            {"name": "samples", "type": ("struct", sample), "count": 2},
            {"name": "bias", "type": "i16"},
        ]
        packet = [
            {"name": "addr", "type": "ptr"},
            {"name": "groups", "type": {"struct": group}, "count": 2},
            {"name": "mode", "type": "u8"},
        ]
        layout = mod.build_layout([
            {"name": "count", "type": "u32"},
            {"name": "packet", "type": ("struct", packet)},
            {"name": "done", "type": "i32"},
        ])
        self.assertEqual(mod.field_offsets(layout), {"count": 0, "packet": 8, "done": 72})
        self.assertEqual(layout.size, 80)
        packet_layout = layout.fields[1].nested
        self.assertEqual(packet_layout.size, 64)
        groups = packet_layout.fields[1]
        self.assertEqual((groups.offset, groups.elem_size), (8, 24))
        samples = groups.nested.fields[1]
        self.assertEqual((samples.offset, samples.elem_size), (4, 8))

        values = {
            "count": 2,
            "packet": {
                "addr": 0xABCDEF0123456789,
                "groups": [
                    {"key": 10, "samples": [{"value": 1.5, "lane": 1},
                                            {"value": -2.0, "lane": 2}], "bias": -9},
                    {"key": 20, "samples": [{"value": 3.25, "lane": 3},
                                            {"value": -4.5, "lane": 4}], "bias": 17},
                ],
                "mode": 7,
            },
            "done": -1,
        }
        expected = struct.pack(
            "<I4xQ" + "H2xfB3xfB3xh2x" * 2 + "B7xi4x",
            2, 0xABCDEF0123456789, 10, 1.5, 1, -2.0, 2, -9, 20, 3.25, 3, -4.5, 4, 17, 7, -1,
        )
        buf = mod.pack_struct(layout, values)
        self.assertEqual(buf, expected)
        self.assertEqual(struct.unpack_from("<fB", buf, 52), (-4.5, 4))
        self.assertEqual(mod.unpack_struct(layout, buf), values)

    def test_count_seven_array_alignment_and_zero_tail(self):
        layout = mod.build_layout([
            {"name": "id", "type": "u32"},
            {"name": "dims", "type": "u16", "count": 7},
            {"name": "addr", "type": "ptr"},
            {"name": "tag", "type": "u8"},
        ])
        self.assertEqual(mod.field_offsets(layout), {"id": 0, "dims": 4, "addr": 24, "tag": 32})
        self.assertEqual(layout.fields[1].size, 14)
        self.assertEqual(layout.align, 8)
        self.assertEqual(layout.size, 40)
        dims = [1, 2, 3, 4, 5, 6, 0xFFFF]
        values = {"id": 9, "dims": dims, "addr": 0x8877665544332211, "tag": 255}
        buf = mod.pack_struct(layout, values)
        self.assertEqual(buf[4:18], struct.pack("<7H", *dims))
        self.assertEqual(buf[18:24], bytes(6))
        self.assertEqual(buf[24:33], struct.pack("<QB", values["addr"], 255))
        self.assertEqual(buf[33:], bytes(7))
        self.assertEqual(mod.unpack_struct(layout, buf), values)

    def test_100_field_alignment_and_performance(self):
        # Each five-field group occupies exactly 32 bytes, including two gaps.
        pattern = [("u8", 1), ("ptr", 1), ("u16", 3), ("f32", 1), ("i32", 1)]
        fields = [
            {"name": f"f{i}", "type": kind, "count": count}
            for i, (kind, count) in enumerate(pattern * 20)
        ]
        values = {
            f"f{i}": [i, i + 1, i + 2] if field["count"] == 3 else i
            for i, field in enumerate(fields)
        }
        start = perf_counter()
        layout = mod.build_layout(fields)
        buf = mod.pack_struct(layout, values)
        decoded = mod.unpack_struct(layout, buf)
        elapsed = perf_counter() - start
        self.assertLess(elapsed, 0.2)
        self.assertEqual(len(layout.fields), 100)
        self.assertEqual((layout.size, layout.align), (640, 8))
        self.assertEqual(len(buf), 640)
        self.assertEqual(decoded, values)
        for i, field in enumerate(layout.fields):
            self.assertEqual(field.offset % field.align, 0, field.name)
            self.assertEqual(field.offset, (i // 5) * 32 + (0, 8, 16, 24, 28)[i % 5])

    def test_16_threads_share_one_layout(self):
        inner = [
            {"name": "addr", "type": "ptr"},
            {"name": "dims", "type": "u16", "count": 3},
        ]
        layout = mod.build_layout([
            {"name": "tag", "type": "u32"},
            {"name": "arg", "type": ("struct", inner)},
            {"name": "scale", "type": "f32"},
        ])
        cases = []
        for i in range(16):
            addr = 0xABCDEF0000000000 + i
            dims = [i, i + 1, i + 2]
            values = {"tag": i, "arg": {"addr": addr, "dims": dims}, "scale": i + 0.5}
            expected = struct.pack("<I4xQ3H2xf4x", i, addr, *dims, i + 0.5)
            cases.append((values, expected))

        # Keep all 16 workers alive before sharing the layout. Rotate the inputs
        # so that one worker accidentally using another's buffer is observable.
        ready = Barrier(16, timeout=30)

        def exercise(slot):
            ready.wait()
            for step in range(64):
                values, expected = cases[(slot + step) % len(cases)]
                buf = mod.pack_struct(layout, values)
                self.assertEqual(buf, expected)
                self.assertEqual(mod.unpack_struct(layout, buf), values)
            return get_ident()

        with ThreadPoolExecutor(max_workers=16) as pool:
            thread_ids = list(pool.map(exercise, range(16)))
        self.assertEqual(len(set(thread_ids)), 16)


if __name__ == "__main__":
    unittest.main()
