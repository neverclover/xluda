"""CPU-only checks for the PTX mma.sync fragment maps."""

import importlib.util
import sys
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "tools/mma_fragment_map.py"
spec = importlib.util.spec_from_file_location("_runtime_reliability_mma_fragment_map", TARGET)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


F16_K16 = "f16_m16n8k16"
F16_K8 = "f16_m16n8k8"
S8_K16 = "s8_m16n8k16"
KINDS = (F16_K16, F16_K8, S8_K16)


def expected_owner(kind, matrix, row, col):
    """Derive ownership from packed matrix rows/columns without the forward maps."""
    if matrix == "C":
        return 4 * (row % 8) + col // 2, 2 * (row // 8) + col % 2

    # Each group distributes consecutive packed words across four threads.
    # A interleaves the top and bottom eight rows in the register sequence.
    width = 4 if kind == S8_K16 else 2
    group, k = (row % 8, col) if matrix == "A" else (col, row)
    word, offset = divmod(k, width)
    block, thread = divmod(word, 4)
    register = 2 * block + row // 8 if matrix == "A" else block
    return 4 * group + thread, width * register + offset


class TestMmaFragmentMap(unittest.TestCase):
    def test_supported_kinds_and_dimensions(self):
        self.assertEqual(mod.SUPPORTED_KINDS, KINDS)
        self.assertEqual(mod.matrix_dims(F16_K16), (16, 8, 16))
        self.assertEqual(mod.matrix_dims(F16_K8), (16, 8, 8))
        self.assertEqual(mod.matrix_dims(S8_K16), (16, 8, 16))

    def test_fragment_counts_per_lane(self):
        self.assertEqual(mod.fragment_counts_per_lane(F16_K16), {
            "a_elems": 8, "b_elems": 4, "c_elems": 4,
            "a_b32_regs": 4, "b_b32_regs": 2, "c_b32_regs": 4,
        })
        self.assertEqual(mod.fragment_counts_per_lane(F16_K8), {
            "a_elems": 4, "b_elems": 2, "c_elems": 4,
            "a_b32_regs": 2, "b_b32_regs": 1, "c_b32_regs": 4,
        })
        self.assertEqual(mod.fragment_counts_per_lane(S8_K16), {
            "a_elems": 8, "b_elems": 4, "c_elems": 4,
            "a_b32_regs": 2, "b_b32_regs": 1, "c_b32_regs": 4,
        })
        for kind in KINDS:
            with self.subTest(kind=kind):
                m, n, k = mod.matrix_dims(kind)
                counts = mod.fragment_counts_per_lane(kind)
                self.assertEqual(counts["a_elems"] * 32, m * k)
                self.assertEqual(counts["b_elems"] * 32, k * n)
                self.assertEqual(counts["c_elems"] * 32, m * n)

    def test_bijection_reports(self):
        for kind, coords, total in (
            (F16_K16, {"A": 256, "B": 128, "C": 128}, 512),
            (F16_K8, {"A": 128, "B": 64, "C": 128}, 320),
            (S8_K16, {"A": 256, "B": 128, "C": 128}, 512),
        ):
            with self.subTest(kind=kind):
                report = mod.verify_layout_bijection(kind)
                self.assertIs(report["ok"], True)
                self.assertEqual(report["kind"], kind)
                self.assertEqual(report["checked_coords"], coords)
                self.assertEqual(report["total_lane_elements"], total)

    def test_f16_k16_register_order(self):
        self.assertEqual(
            [mod.a_element_coord(F16_K16, 0, i) for i in range(8)],
            [(0, 0), (0, 1), (8, 0), (8, 1), (0, 8), (0, 9), (8, 8), (8, 9)],
        )
        self.assertEqual(
            [mod.b_element_coord(F16_K16, 5, i) for i in range(4)],
            [(2, 1), (3, 1), (10, 1), (11, 1)],
        )

    def test_f16_k8_register_order(self):
        self.assertEqual(
            [mod.a_element_coord(F16_K8, 0, i) for i in range(4)],
            [(0, 0), (0, 1), (8, 0), (8, 1)],
        )
        self.assertEqual(
            [mod.b_element_coord(F16_K8, 0, i) for i in range(2)],
            [(0, 0), (1, 0)],
        )

    def test_s8_k16_byte_order(self):
        self.assertEqual(
            [mod.a_element_coord(S8_K16, 7, i) for i in range(8)],
            [(1, 12), (1, 13), (1, 14), (1, 15), (9, 12), (9, 13), (9, 14), (9, 15)],
        )
        self.assertEqual(
            [mod.b_element_coord(S8_K16, 7, i) for i in range(4)],
            [(12, 1), (13, 1), (14, 1), (15, 1)],
        )

    def test_accumulator_order_for_all_kinds(self):
        for kind in KINDS:
            with self.subTest(kind=kind):
                self.assertEqual(
                    [mod.c_element_coord(kind, 13, i) for i in range(4)],
                    [(3, 2), (3, 3), (11, 2), (11, 3)],
                )

    def test_inverse_for_every_coordinate(self):
        for kind in KINDS:
            m, n, k = mod.matrix_dims(kind)
            counts = mod.fragment_counts_per_lane(kind)
            for matrix, rows, cols, forward, count in (
                ("A", m, k, mod.a_element_coord, counts["a_elems"]),
                ("B", k, n, mod.b_element_coord, counts["b_elems"]),
                ("C", m, n, mod.c_element_coord, counts["c_elems"]),
            ):
                with self.subTest(kind=kind, matrix=matrix):
                    owners = {}
                    for lane in range(32):
                        for idx in range(count):
                            coord = forward(kind, lane, idx)
                            self.assertNotIn(coord, owners)
                            owners[coord] = (lane, idx)
                    self.assertEqual(len(owners), rows * cols)
                    for r in range(rows):
                        for c in range(cols):
                            owner = mod.lane_for_coord(kind, matrix, r, c)
                            expected = expected_owner(kind, matrix, r, c)
                            self.assertEqual(owner, expected, (r, c))
                            self.assertEqual(owner, owners[r, c], (r, c))
                            self.assertEqual(forward(kind, *owner), (r, c))

    def test_k_block_boundary_owners(self):
        # k=8 starts a new pair in lane 0 for f16 and byte 0 in lane 2 for s8.
        self.assertEqual(mod.lane_for_coord(F16_K16, "A", 0, 8), (0, 4))
        self.assertEqual(mod.lane_for_coord(F16_K16, "B", 8, 0), (0, 2))
        self.assertEqual(mod.lane_for_coord(S8_K16, "A", 0, 8), (2, 0))
        self.assertEqual(mod.lane_for_coord(S8_K16, "B", 8, 0), (2, 0))
        self.assertEqual(mod.lane_for_coord(F16_K8, "A", 15, 7), (31, 3))
        self.assertEqual(mod.lane_for_coord(F16_K8, "B", 7, 7), (31, 1))

    def test_shared_k_axis(self):
        for kind in KINDS:
            with self.subTest(kind=kind):
                _, _, k = mod.matrix_dims(kind)
                counts = mod.fragment_counts_per_lane(kind)
                a_cols = {
                    mod.a_element_coord(kind, lane, i)[1]
                    for lane in range(32) for i in range(counts["a_elems"])
                }
                b_rows = {
                    mod.b_element_coord(kind, lane, i)[0]
                    for lane in range(32) for i in range(counts["b_elems"])
                }
                self.assertEqual(max(a_cols), k - 1)
                self.assertEqual(max(b_rows), k - 1)
                self.assertEqual(a_cols, b_rows)
                self.assertEqual(a_cols, set(range(k)))

    def test_invalid_lanes_and_element_indices(self):
        for kind in KINDS:
            counts = mod.fragment_counts_per_lane(kind)
            for forward, limit in (
                (mod.a_element_coord, counts["a_elems"]),
                (mod.b_element_coord, counts["b_elems"]),
                (mod.c_element_coord, counts["c_elems"]),
            ):
                with self.subTest(kind=kind, forward=forward.__name__):
                    for lane in (-1, 32, True, False, 1.0, "1", None):
                        self.assertRaises(IndexError, forward, kind, lane, 0)
                    for idx in (-1, limit, True, False, 0.0, "0", None):
                        self.assertRaises(IndexError, forward, kind, 0, idx)

    def test_invalid_coordinates(self):
        for kind in KINDS:
            m, n, k = mod.matrix_dims(kind)
            for matrix, rows, cols in (("A", m, k), ("B", k, n), ("C", m, n)):
                with self.subTest(kind=kind, matrix=matrix):
                    for row in (-1, rows, True, False, 1.0, "1", None):
                        self.assertRaises(IndexError, mod.lane_for_coord, kind, matrix, row, 0)
                    for col in (-1, cols, True, False, 1.0, "1", None):
                        self.assertRaises(IndexError, mod.lane_for_coord, kind, matrix, 0, col)

    def test_invalid_matrix(self):
        for name in ("a", "D", "", None, []):
            with self.subTest(matrix=name):
                self.assertRaises(ValueError, mod.lane_for_coord, F16_K16, name, 0, 0)

    def test_unknown_kind(self):
        for kind in ("f16_m16n8k32", "", None, []):
            with self.subTest(kind=kind):
                self.assertRaises(ValueError, mod.matrix_dims, kind)
                self.assertRaises(ValueError, mod.fragment_counts_per_lane, kind)
                self.assertRaises(ValueError, mod.a_element_coord, kind, 0, 0)
                self.assertRaises(ValueError, mod.b_element_coord, kind, 0, 0)
                self.assertRaises(ValueError, mod.c_element_coord, kind, 0, 0)
                self.assertRaises(ValueError, mod.lane_for_coord, kind, "A", 0, 0)
                self.assertRaises(ValueError, mod.verify_layout_bijection, kind)

    def test_verifier_rejects_incorrect_lane_count(self):
        counts = mod.fragment_counts_per_lane(F16_K8)
        counts["b_elems"] -= 1
        with patch.object(mod, "fragment_counts_per_lane", return_value=counts):
            with self.assertRaisesRegex(RuntimeError, "lane elements"):
                mod.verify_layout_bijection(F16_K8)

    def test_verifier_rejects_duplicate_and_out_of_range_coordinates(self):
        original = mod.a_element_coord

        def check_replacement(replacement, error):
            def broken(kind, lane, idx):
                if (lane, idx) == (0, 0):
                    return replacement
                return original(kind, lane, idx)

            with patch.object(mod, "a_element_coord", broken):
                with self.assertRaisesRegex(RuntimeError, error):
                    mod.verify_layout_bijection(F16_K16)

        check_replacement((0, 1), "unique coordinates")
        check_replacement((0, 16), "missing")

    def test_verifier_detects_swapped_owners_despite_complete_coverage(self):
        original = mod.b_element_coord

        def swapped(kind, lane, idx):
            return original(kind, lane, idx ^ 1)

        with patch.object(mod, "b_element_coord", swapped):
            self.assertRaises(RuntimeError, mod.verify_layout_bijection, S8_K16)


class TestMmaFragmentPacking(unittest.TestCase):
    def test_little_endian_matrix_round_trip(self):
        for kind in KINDS:
            m, n, k = mod.matrix_dims(kind)
            counts = mod.fragment_counts_per_lane(kind)
            input_bytes = 1 if kind == S8_K16 else 2
            for operand, rows, cols, size, forward in (
                ("A", m, k, input_bytes, mod.a_element_coord),
                ("B", k, n, input_bytes, mod.b_element_coord),
                ("C", m, n, 4, mod.c_element_coord),
            ):
                with self.subTest(kind=kind, operand=operand):
                    # Raw bits preserve signed and floating-point payloads. The
                    # low byte identifies the cell, and upper bytes expose swaps.
                    tag = {1: 0, 2: 0xA500, 4: 0xC3B2A100}[size]
                    source = [
                        (tag | pos).to_bytes(size, "little") for pos in range(rows * cols)
                    ]
                    nregs = counts[f"{operand.lower()}_b32_regs"]
                    words = [[0] * nregs for _ in range(32)]
                    for pos, raw in enumerate(source):
                        r, c = divmod(pos, cols)
                        lane, idx = mod.lane_for_coord(kind, operand, r, c)
                        reg, slot = mod.register_index(kind, operand, idx)
                        words[lane][reg] |= int.from_bytes(raw, "little") << (8 * size * slot)

                    # Decode consecutive bytes independently of register_index.
                    restored = [None] * len(source)
                    for lane, registers in enumerate(words):
                        packed = b"".join(word.to_bytes(4, "little") for word in registers)
                        for idx, start in enumerate(range(0, len(packed), size)):
                            r, c = forward(kind, lane, idx)
                            restored[r * cols + c] = packed[start:start + size]
                    self.assertEqual(restored, source)

    def test_register_index(self):
        for kind, a_count, b_count, packed in (
            (F16_K16, 8, 4, 2),
            (F16_K8, 4, 2, 2),
            (S8_K16, 8, 4, 4),
        ):
            for operand, count, width in (
                ("A", a_count, packed), ("B", b_count, packed), ("C", 4, 1),
            ):
                with self.subTest(kind=kind, operand=operand):
                    for idx in range(count):
                        self.assertEqual(
                            mod.register_index(kind, operand, idx),
                            (idx // width, idx % width),
                        )
                    for invalid in (-1, count, True, False, 0.0, "0", None):
                        self.assertRaises(IndexError, mod.register_index, kind, operand, invalid)
        for operand in ("a", "D", "", None, []):
            self.assertRaises(ValueError, mod.register_index, F16_K16, operand, 0)
        self.assertRaises(ValueError, mod.register_index, "unknown", "A", 0)

    def test_lane_for_coord_outside_every_edge(self):
        for kind in KINDS:
            m, n, k = mod.matrix_dims(kind)
            for matrix, rows, cols in (("A", m, k), ("B", k, n), ("C", m, n)):
                with self.subTest(kind=kind, matrix=matrix):
                    # Include all four exterior corners as well as each edge.
                    for r in (-1, rows):
                        for c in range(-1, cols + 1):
                            self.assertRaises(IndexError, mod.lane_for_coord, kind, matrix, r, c)
                    for c in (-1, cols):
                        for r in range(rows):
                            self.assertRaises(IndexError, mod.lane_for_coord, kind, matrix, r, c)

        # Formatting this index as decimal can itself raise ValueError on Python 3.13.
        huge = 10**5000
        self.assertRaises(IndexError, mod.lane_for_coord, F16_K16, "A", huge, 0)
        self.assertRaises(IndexError, mod.lane_for_coord, S8_K16, "B", 0, -huge)

    def test_accumulator_ascii_lane_grid(self):
        # Each ASCII cell is lane.index, with the lane padded to two digits.
        grid = [["...."] * 8 for _ in range(16)]
        for lane in range(32):
            for idx in range(4):
                r, c = mod.c_element_coord(F16_K16, lane, idx)
                grid[r][c] = f"{lane:02d}.{idx}"
        for row, expected in (
            (0, "00.0 00.1 01.0 01.1 02.0 02.1 03.0 03.1"),
            (3, "12.0 12.1 13.0 13.1 14.0 14.1 15.0 15.1"),
            (7, "28.0 28.1 29.0 29.1 30.0 30.1 31.0 31.1"),
            (8, "00.2 00.3 01.2 01.3 02.2 02.3 03.2 03.3"),
            (11, "12.2 12.3 13.2 13.3 14.2 14.3 15.2 15.3"),
            (15, "28.2 28.3 29.2 29.3 30.2 30.3 31.2 31.3"),
        ):
            self.assertEqual(" ".join(grid[row]), expected, row)

    def test_identical_accumulator_mapping_across_kinds(self):
        for lane in range(32):
            for idx in range(4):
                coord = mod.c_element_coord(F16_K16, lane, idx)
                self.assertEqual(mod.c_element_coord(F16_K8, lane, idx), coord)
                self.assertEqual(mod.c_element_coord(S8_K16, lane, idx), coord)
                for kind in KINDS:
                    self.assertEqual(mod.lane_for_coord(kind, "C", *coord), (lane, idx))


if __name__ == "__main__":
    unittest.main()
