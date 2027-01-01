"""Tests for the pure standard-library integer box algebra module."""

from __future__ import annotations

import importlib.util
import itertools
import random
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "intbox_set_algebra", ROOT / "tools" / "intbox_set_algebra.py"
)
assert SPEC is not None and SPEC.loader is not None
ALG = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ALG)


def points_for_box(box):
    ranges = [range(lo, hi + 1) for lo, hi in box]
    return set(itertools.product(*ranges))


def points_for_boxes(boxes):
    result = set()
    for box in boxes:
        result.update(points_for_box(box))
    return result


def assert_disjoint(testcase, boxes):
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            testcase.assertFalse(ALG.boxes_intersect(boxes[i], boxes[j]))


class IntboxSetAlgebraTests(unittest.TestCase):
    def test_validate_and_normalize(self):
        boxes = [((2, 3),), ((0, 1),), ((2, 3),)]
        self.assertEqual(ALG.normalize_boxes(boxes), [((0, 1),), ((2, 3),)])
        self.assertEqual(boxes, [((2, 3),), ((0, 1),), ((2, 3),)])
        ALG.validate_box(((0, 2), (4, 4)), dims=2)
        with self.assertRaises(ValueError):
            ALG.validate_box(())

    def test_intersection_contains_and_points(self):
        a = ((0, 3), (10, 12))
        b = ((3, 6), (8, 11))
        self.assertEqual(ALG.box_intersection(a, b), ((3, 3), (10, 11)))
        self.assertTrue(ALG.boxes_intersect(a, b))
        self.assertTrue(ALG.box_contains(a, ((1, 2), (10, 11))))
        self.assertFalse(ALG.box_contains(a, b))
        self.assertTrue(ALG.point_in_box((2, 11), a))
        self.assertFalse(ALG.point_in_box((4, 11), a))

    def test_manual_two_dimensional_subtraction(self):
        outer = ((0, 10), (0, 10))
        inner = ((2, 4), (3, 5))
        result = ALG.subtract_box(outer, inner)
        expected = {
            ((0, 1), (0, 10)),
            ((5, 10), (0, 10)),
            ((2, 4), (0, 2)),
            ((2, 4), (6, 10)),
        }
        self.assertEqual(set(result), expected)
        self.assertEqual(points_for_boxes(result), points_for_box(outer) - points_for_box(inner))
        assert_disjoint(self, result)

    def test_subtract_contained_and_separate(self):
        box = ((1, 4),)
        self.assertEqual(ALG.subtract_box(box, ((0, 8),)), [])
        self.assertEqual(ALG.subtract_box(box, ((8, 9),)), [box])
        self.assertEqual(ALG.subtract_box(box, ((2, 2),)), [((1, 1),), ((3, 4),)])

    def test_closed_interval_tangency(self):
        left = ((0, 1),)
        right = ((1, 2),)
        self.assertTrue(ALG.boxes_intersect(left, right))
        self.assertEqual(ALG.box_intersection(left, right), ((1, 1),))
        separated = ALG.union_boxes([((0, 1),), ((2, 3),)])
        self.assertEqual(separated, [((0, 1),), ((2, 3),)])
        self.assertEqual(points_for_boxes(separated), { (0,), (1,), (2,), (3,) })

    def test_union_and_intersection_examples(self):
        a = [((0, 3),), ((2, 5),)]
        b = [((4, 7),), ((8, 8),)]
        union = ALG.union_boxes(a)
        inter = ALG.intersect_boxes(a, b)
        self.assertEqual(points_for_boxes(union), points_for_boxes(a))
        self.assertEqual(points_for_boxes(inter), points_for_boxes(a) & points_for_boxes(b))
        assert_disjoint(self, union)
        assert_disjoint(self, inter)

    def test_subtract_boxes_and_overlap_indices(self):
        a = [((0, 4),), ((3, 6),)]
        b = [((2, 2),), ((5, 7),)]
        result = ALG.subtract_boxes(a, b)
        self.assertEqual(points_for_boxes(result), points_for_boxes(a) - points_for_boxes(b))
        assert_disjoint(self, result)
        self.assertEqual(ALG.boxes_overlap_any([((0, 1),), ((1, 2),), ((4, 5),)]), [(0, 1)])

    def test_volume(self):
        self.assertEqual(ALG.box_volume(((0, 3), (5, 6), (-2, 0))), 4 * 2 * 3)
        self.assertEqual(ALG.box_volume(((9, 9),)), 1)

    def test_canonicalize_adjacent_cover(self):
        boxes = [((0, 1), (4, 5)), ((2, 3), (4, 5)), ((0, 0), (0, 0))]
        result = ALG.canonicalize_cover(boxes)
        self.assertEqual(result, [((0, 0), (0, 0)), ((0, 3), (4, 5))])
        self.assertEqual(points_for_boxes(result), points_for_boxes(boxes))
        assert_disjoint(self, result)
        self.assertLessEqual(len(result), len(set(boxes)))

    def test_invalid_values_and_dimensions(self):
        invalid = [
            ((2, 1),),
            ((True, 2),),
            ((1.0, 2),),
            (),
        ]
        for box in invalid:
            with self.assertRaises(ValueError):
                ALG.validate_box(box)
        with self.assertRaises(ValueError):
            ALG.normalize_boxes([((0, 1),), ((0, 1), (0, 1))])
        with self.assertRaises(ValueError):
            ALG.box_intersection(((0, 1),), ((0, 1), (0, 1)))
        with self.assertRaises(ValueError):
            ALG.point_in_box((1, 2), ((0, 3),))
        with self.assertRaises(ValueError):
            ALG.point_in_box((True,), ((0, 3),))

    def test_invalid_error_does_not_include_repr(self):
        class Sentinel:
            def __repr__(self):
                return "SENTINEL_VALUE_SHOULD_NOT_APPEAR"

        sentinel = Sentinel()
        with self.assertRaises(ValueError) as context:
            ALG.validate_box(((sentinel, 2),))
        self.assertTrue("SENTINEL_VALUE_SHOULD_NOT_APPEAR" not in str(context.exception))

    def test_empty_collections(self):
        self.assertEqual(ALG.normalize_boxes([]), [])
        self.assertEqual(ALG.union_boxes([]), [])
        self.assertEqual(ALG.intersect_boxes([], [((0, 1),)]), [])
        self.assertEqual(ALG.subtract_boxes([], [((0, 1),)]), [])
        self.assertEqual(ALG.canonicalize_cover([]), [])
        self.assertEqual(ALG.boxes_overlap_any([]), [])

    def test_random_set_algebra_against_points(self):
        rng = random.Random(12345)
        for dims in (1, 2, 3):
            grid = itertools.product(range(-3, 11), repeat=dims)
            grid_points = tuple(grid)
            for _ in range(80):
                def make_boxes():
                    made = []
                    for _index in range(rng.randint(1, 8)):
                        intervals = []
                        for _dim in range(dims):
                            lo = rng.randint(-3, 8)
                            hi = rng.randint(lo, 10)
                            intervals.append((lo, hi))
                        made.append(tuple(intervals))
                    return made

                a = make_boxes()
                b = make_boxes()
                set_a = {p for p in grid_points if any(all(lo <= x <= hi for x, (lo, hi) in zip(p, box)) for box in a)}
                set_b = {p for p in grid_points if any(all(lo <= x <= hi for x, (lo, hi) in zip(p, box)) for box in b)}

                union = ALG.union_boxes(a)
                difference = ALG.subtract_boxes(a, b)
                intersection = ALG.intersect_boxes(a, b)
                canonical = ALG.canonicalize_cover(a)
                assert_disjoint(self, union)
                assert_disjoint(self, difference)
                assert_disjoint(self, intersection)
                assert_disjoint(self, canonical)
                self.assertEqual(points_for_boxes(union), set_a)
                self.assertEqual(points_for_boxes(difference), set_a - set_b)
                self.assertEqual(points_for_boxes(intersection), set_a & set_b)
                self.assertEqual(points_for_boxes(canonical), set_a)
                self.assertLessEqual(len(canonical), len(ALG.union_boxes(a)))

                pairwise_intersections = []
                for left in a:
                    for right in b:
                        common = ALG.box_intersection(left, right)
                        if common is not None:
                            pairwise_intersections.append(common)
                self.assertEqual(
                    points_for_boxes(pairwise_intersections),
                    set_a & set_b,
                )
                self.assertEqual(
                    points_for_boxes(ALG.subtract_boxes(a, b)),
                    set_a - points_for_boxes(ALG.intersect_boxes(a, b)),
                )

    def test_normalize_returns_new_sorted_data(self):
        source = [((2, 2),), ((0, 0),)]
        result = ALG.normalize_boxes(source)
        self.assertIsNot(result, source)
        self.assertEqual(result, [((0, 0),), ((2, 2),)])

    def test_box_intersection_disjoint(self):
        self.assertIsNone(ALG.box_intersection(((0, 1), (0, 1)), ((2, 3), (0, 1))))
        self.assertFalse(ALG.boxes_intersect(((0, 1),), ((2, 3),)))

    def test_dimension_argument(self):
        with self.assertRaises(ValueError):
            ALG.validate_box(((0, 1),), dims=2)
        ALG.validate_box(((0, 1), (2, 3)), dims=2)

    def test_canonicalize_same_row_and_l_shape(self):
        same_row = [((0, 2), (0, 1)), ((3, 5), (0, 1))]
        merged = ALG.canonicalize_cover(same_row)
        self.assertEqual(merged, [((0, 5), (0, 1))])
        self.assertEqual(points_for_boxes(merged), points_for_boxes(same_row))
        l_shape = [((0, 1), (0, 1)), ((0, 0), (2, 2))]
        l_result = ALG.canonicalize_cover(l_shape)
        self.assertEqual(points_for_boxes(l_result), points_for_boxes(l_shape))
        assert_disjoint(self, l_result)
        self.assertEqual(len(l_result), 2)

    def test_empty_collection_operations(self):
        self.assertEqual(ALG.normalize_boxes([]), [])
        self.assertEqual(ALG.union_boxes([]), [])
        self.assertEqual(ALG.intersect_boxes([], []), [])
        self.assertEqual(ALG.intersect_boxes([], [((0, 1),)]), [])
        self.assertEqual(ALG.subtract_boxes([], []), [])
        self.assertEqual(ALG.subtract_boxes([((0, 1),)], []), [((0, 1),)])
        self.assertEqual(ALG.canonicalize_cover([]), [])

    def test_large_random_small_box_cover(self):
        rng = random.Random(20270101)
        boxes = []
        for _ in range(500):
            lo = rng.randint(-2_000_000, 2_000_000)
            hi = lo + rng.randint(0, 3)
            boxes.append(((lo, hi),))
        union = ALG.union_boxes(boxes)
        canonical = ALG.canonicalize_cover(boxes)
        assert_disjoint(self, union)
        assert_disjoint(self, canonical)
        self.assertLessEqual(len(union), 500)
        self.assertLessEqual(len(canonical), 500)
        self.assertEqual(points_for_boxes(canonical), points_for_boxes(boxes))

    def test_intersection_duplicate_and_containment_inputs(self):
        a = [((0, 4), (0, 4)), ((0, 4), (0, 4)), ((1, 2), (1, 2))]
        b = [((-2, 8), (-2, 8)), ((1, 2), (1, 2)), ((1, 2), (1, 2))]
        result = ALG.intersect_boxes(a, b)
        self.assertEqual(result, [((0, 4), (0, 4))])
        self.assertEqual(points_for_boxes(result), points_for_boxes(a) & points_for_boxes(b))
        assert_disjoint(self, result)

    def test_random_box_volume_matches_points(self):
        rng = random.Random(8675309)
        for _ in range(100):
            dims = rng.randint(1, 3)
            box = []
            for _dim in range(dims):
                lo = rng.randint(-4, 4)
                hi = rng.randint(lo, 6)
                box.append((lo, hi))
            box = tuple(box)
            self.assertEqual(ALG.box_volume(box), len(points_for_box(box)))


if __name__ == "__main__":
    unittest.main()
