"""CPU-only integer indexing and address-set checks for strided views."""

import importlib.util
import itertools
import math
import random
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "tensor_stride_index_math", ROOT / "tools" / "tensor_stride_index_math.py"
)
ref = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ref)


class IndexingTests(unittest.TestCase):
    def test_shape_and_signed_strides(self):
        self.assertEqual(ref.normalize_shape([2, 0, 1]), (2, 0, 1))
        self.assertEqual(ref.normalize_shape(()), ())
        self.assertEqual(ref.normalize_strides([-7, 0, 2], 3), (-7, 0, 2))
        self.assertEqual(ref.normalize_strides([], 0), ())

    def test_axis_endpoints(self):
        self.assertEqual(ref.normalize_axis(-1, 3), 2)
        self.assertEqual(ref.normalize_axis(-3, 3), 0)
        self.assertEqual(ref.normalize_axis(0, 3), 0)
        self.assertEqual(ref.normalize_axis(2, 3), 2)
        for axis, ndim in ((-4, 3), (3, 3), (0, 0), (-1, 0), (0, -1)):
            with self.subTest(axis=axis, ndim=ndim), self.assertRaises(ValueError):
                ref.normalize_axis(axis, ndim)

    def test_c_and_fortran_products(self):
        for shape, row, column in (
            ((), (), ()),
            ((7,), (1,), (1,)),
            ((2, 3, 4), (12, 4, 1), (1, 2, 6)),
            ((2, 0, 3), (0, 3, 1), (1, 2, 0)),
            ((0, 1, 0), (0, 0, 1), (1, 0, 0)),
        ):
            with self.subTest(shape=shape):
                self.assertEqual(ref.contiguous_strides(shape), row)
                self.assertEqual(ref.fortran_strides(shape), column)

    def test_linear_offset_with_signs_and_large_integers(self):
        self.assertEqual(ref.linear_offset((), (), (), -8), -8)
        self.assertEqual(ref.linear_offset([1, 2, 3], [2, 3, 4], [-7, 0, 2], 5), 4)
        large = 2**100 + 1
        self.assertEqual(
            ref.linear_offset((large,), (large + 1,), (-large,), large),
            large - large * large,
        )

    def test_invalid_coordinates(self):
        for index in ((1,), (0, 0, 0), (-1, 0), (0, 3), (2, 1)):
            with self.subTest(index=index), self.assertRaises(ValueError):
                ref.linear_offset(index, (2, 3), (3, 1))
        with self.assertRaises(ValueError):
            ref.linear_offset((0,), (0,), (1,))
        with self.assertRaises(ValueError):
            ref.linear_offset((0,), (1,), ())


class BroadcastTests(unittest.TestCase):
    def test_shapes_right_aligned(self):
        self.assertEqual(ref.broadcast_shapes(), ())
        self.assertEqual(ref.broadcast_shapes((), ()), ())
        self.assertEqual(ref.broadcast_shapes([3, 1, 4], (1, 5, 1)), (3, 5, 4))
        self.assertEqual(ref.broadcast_shapes((5,), (3, 5)), (3, 5))
        self.assertEqual(ref.broadcast_shapes((), (2, 1, 1), (3, 1), (4,)), (2, 3, 4))

    def test_zero_extent_broadcasts(self):
        self.assertEqual(ref.broadcast_shapes((2, 0), (2, 1)), (2, 0))
        self.assertEqual(ref.broadcast_shapes((1,), (0,), (0,)), (0,))
        self.assertEqual(ref.broadcast_view_spec((2, 1), (2, 0)), (1, 0))
        self.assertEqual(ref.broadcast_view_spec((2, 0), (2, 0)), (0, 1))
        with self.assertRaises(ValueError):
            ref.broadcast_shapes((0,), (2,))
        with self.assertRaises(ValueError):
            ref.broadcast_index_map((1,), (0,), (0,))

    def test_new_expanded_and_unchanged_axes(self):
        self.assertEqual(ref.broadcast_view_spec((3, 1, 4), (3, 5, 4)), (4, 0, 1))
        self.assertEqual(ref.broadcast_view_spec((1, 3), (2, 1, 3)), (0, 3, 1))
        self.assertEqual(ref.broadcast_view_spec((5,), (3, 5)), (0, 1))
        self.assertEqual(
            ref.broadcast_index_map((3, 1, 4), (2, 3, 5, 4), (1, 2, 3, 1)),
            (2, 0, 1),
        )

    def test_scalar_broadcast(self):
        self.assertEqual(ref.broadcast_view_spec((), ()), ())
        self.assertEqual(ref.broadcast_view_spec((), (2, 4)), (0, 0))
        self.assertEqual(ref.broadcast_index_map((), (2, 4), (1, 3)), ())
        self.assertEqual(ref.broadcast_index_map((), (), ()), ())

    def test_target_must_be_the_broadcast_result(self):
        for src, dst in (((3,), (2,)), ((3,), (1,)), ((1, 3), (3,)), ((0,), (1,))):
            with self.subTest(src=src, dst=dst):
                with self.assertRaises(ValueError):
                    ref.broadcast_view_spec(src, dst)
                with self.assertRaises(ValueError):
                    ref.broadcast_index_map(src, dst, (0,) * len(dst))

    def test_validate_leading_and_expanded_coordinates_before_mapping(self):
        for index in ((2, 0), (0, -1), (0, 3), (0,), (0, 0, 0)):
            with self.subTest(index=index), self.assertRaises(ValueError):
                ref.broadcast_index_map((1,), (2, 3), index)

    def test_random_broadcast_addresses(self):
        rng = random.Random(137)
        for trial in range(50):
            rank = rng.randint(1, 4)
            dst = tuple(rng.randint(1, 4) for _ in range(rank))
            leading = rng.randint(0, rank)
            src = tuple(rng.choice((1, size)) for size in dst[leading:])
            with self.subTest(trial=trial, src=src, dst=dst):
                self.assertEqual(ref.broadcast_shapes(src, dst), dst)
                original = ref.contiguous_strides(src)
                expanded = ref.broadcast_view_spec(src, dst)
                for index in itertools.product(*(range(size) for size in dst)):
                    mapped = ref.broadcast_index_map(src, dst, index)
                    expected = tuple(
                        index[leading + d] if size > 1 else 0
                        for d, size in enumerate(src)
                    )
                    self.assertEqual(mapped, expected)
                    address = ref.linear_offset(mapped, src, original)
                    self.assertEqual(ref.linear_offset(index, dst, expanded), address)
                    self.assertEqual(ref.linear_offset(index, dst, expanded, 7), address + 7)


class StridedViewTests(unittest.TestCase):
    def test_scalar_has_one_address(self):
        self.assertEqual(
            ref.as_strided_numel_and_offsets((), (), offset=19),
            dict(numel=1, min_addr=19, max_addr=19, distinct_addr_count=1,
                 overlaps_itself=False),
        )
        self.assertTrue(ref.is_non_overlapping_exact((), ()))

    def test_empty_view_needs_no_storage_or_enumeration(self):
        shape, strides = (2**80, 0), (0, -1)
        self.assertEqual(
            ref.as_strided_numel_and_offsets(shape, strides, -9, max_numel_check=0),
            dict(numel=0, min_addr=None, max_addr=None, distinct_addr_count=0,
                 overlaps_itself=False),
        )
        self.assertTrue(ref.check_view_bounds(None, None, 0))
        self.assertTrue(ref.is_non_overlapping_exact(shape, strides))
        self.assertTrue(ref.conservative_nonoverlap_stride_rule(shape, strides))

    def test_reversing_a_vector_and_translating_it(self):
        for offset, bounds, fits in ((0, (-2, 0), False), (2, (0, 2), True), (3, (1, 3), False)):
            with self.subTest(offset=offset):
                view = ref.as_strided_numel_and_offsets((3,), (-1,), offset)
                self.assertEqual((view["min_addr"], view["max_addr"]), bounds)
                self.assertEqual(view["distinct_addr_count"], 3)
                self.assertFalse(view["overlaps_itself"])
                self.assertEqual(ref.check_view_bounds(*bounds, 3), fits)
        self.assertTrue(ref.is_non_overlapping_exact((3,), (-1,)))
        self.assertFalse(ref.check_view_bounds(0, 0, 0))
        self.assertFalse(ref.check_view_bounds(2, 1, 3))

    def test_collisions_with_zero_and_opposing_strides(self):
        for strides, distinct in (((0, 1), 3), ((1, -1), 4)):
            with self.subTest(strides=strides):
                view = ref.as_strided_numel_and_offsets((2, 3), strides)
                self.assertEqual(view["numel"], 6)
                self.assertEqual(view["distinct_addr_count"], distinct)
                self.assertTrue(view["overlaps_itself"])
                self.assertFalse(ref.is_non_overlapping_exact((2, 3), strides))
        self.assertFalse(ref.conservative_nonoverlap_stride_rule((2, 3), (0, 1)))

    def test_conservative_rule_handles_singletons_and_signed_permutations(self):
        shape, strides = (3, 1, 4), (-1, 0, 5)
        self.assertTrue(ref.conservative_nonoverlap_stride_rule(shape, strides))
        self.assertTrue(ref.is_non_overlapping_exact(shape, strides))
        self.assertTrue(ref.conservative_nonoverlap_stride_rule((10**12,), (-1,)))

    def test_element_cap_precedes_enumeration(self):
        view = ref.as_strided_numel_and_offsets((2, 3), (3, 1), max_numel_check=6)
        self.assertEqual(view["distinct_addr_count"], 6)
        with self.assertRaises(ValueError):
            ref.as_strided_numel_and_offsets((2, 3), (0, 0), max_numel_check=5)
        with self.assertRaises(ValueError):
            ref.as_strided_numel_and_offsets((2**80,), (1,))
        with self.assertRaises(ValueError):
            ref.is_non_overlapping_exact((200_001,), (0,))

    def test_random_views_against_independent_address_sets(self):
        rng = random.Random(77)
        choices = (-4, -2, -1, 0, 1, 2, 3, 5)
        for trial in range(200):
            rank = rng.randint(1, 4)
            shape = tuple(rng.randint(1, 4) for _ in range(rank))
            strides = tuple(rng.choice(choices) for _ in shape)
            offset = trial % 13 - 5
            with self.subTest(trial=trial, shape=shape, strides=strides):
                addresses = set()
                for index in itertools.product(*map(range, shape)):
                    addr = offset
                    for d in range(rank):
                        addr += index[d] * strides[d]
                    addresses.add(addr)
                numel = math.prod(shape)
                view = ref.as_strided_numel_and_offsets(shape, strides, offset)
                self.assertEqual(view["numel"], numel)
                self.assertEqual(view["distinct_addr_count"], len(addresses))
                self.assertEqual(view["min_addr"], min(addresses))
                self.assertEqual(view["max_addr"], max(addresses))
                self.assertEqual(view["overlaps_itself"], len(addresses) < numel)
                storage_size = trial % 17
                self.assertEqual(
                    ref.check_view_bounds(view["min_addr"], view["max_addr"], storage_size),
                    all(0 <= addr < storage_size for addr in addresses),
                )
                exact = ref.is_non_overlapping_exact(shape, strides)
                self.assertEqual(exact, len(addresses) == numel)
                if ref.conservative_nonoverlap_stride_rule(shape, strides):
                    self.assertTrue(exact)


class ValidationTests(unittest.TestCase):
    def test_invalid_inputs_do_not_appear_in_errors(self):
        class IntSubclass(int):
            pass

        cases = (
            (ref.normalize_shape, (range(3),), range(3)),
            (ref.normalize_shape, ((True,),), True),
            (ref.normalize_shape, ([-1729],), -1729),
            (ref.normalize_shape, ((IntSubclass(37),),), 37),
            (ref.normalize_strides, ((1.5,), 1), 1.5),
            (ref.normalize_strides, ((False,), 1), False),
            (ref.normalize_strides, ((123, 456), 1), (123, 456)),
            (ref.normalize_strides, ((1,), True), True),
            (ref.normalize_axis, (True, 2), True),
            (ref.normalize_axis, (0, False), False),
            (ref.normalize_axis, (197, 2), 197),
            (ref.linear_offset, ((False,), (1,), (1,)), False),
            (ref.linear_offset, ((71,), (1,), (1,)), 71),
            (ref.linear_offset, ((), (), (), True), True),
            (ref.broadcast_shapes, ((3,), (2,)), (3,)),
            (ref.broadcast_view_spec, ((1,), (True,)), True),
            (ref.broadcast_index_map, ((), (2,), (True,)), True),
            (ref.as_strided_numel_and_offsets, ((0,), (1,), False), False),
            (ref.as_strided_numel_and_offsets, ((0,), (33, 44)), (33, 44)),
            (ref.is_non_overlapping_exact, ((1,), (True,)), True),
            (ref.conservative_nonoverlap_stride_rule, ((0,), (False,)), False),
            (ref.check_view_bounds, (None, None, -137), -137),
            (ref.check_view_bounds, (None, None, False), False),
            (ref.check_view_bounds, (False, 1, 2), False),
            (ref.check_view_bounds, (0, True, 2), True),
        )
        for case, (func, args, invalid) in enumerate(cases):
            with self.subTest(case=case, function=func.__name__):
                with self.assertRaises(ValueError) as caught:
                    func(*args)
                self.assertTrue(repr(invalid) not in str(caught.exception))

    def test_invalid_enumeration_caps_even_on_empty_views(self):
        for limit in (False, True, -11, 1.5):
            with self.subTest(limit=limit):
                with self.assertRaises(ValueError) as caught:
                    ref.as_strided_numel_and_offsets((0,), (1,), max_numel_check=limit)
                self.assertTrue(repr(limit) not in str(caught.exception))


class BoundaryAndStressTests(unittest.TestCase):
    def test_five_dimensional_random_addresses(self):
        rng = random.Random(505)
        steps = (-(2**65), -11, -4, -1, 0, 1, 3, 7, 2**64 + 1)
        for trial in range(120):
            shape = tuple(rng.randint(1, 4) for _ in range(5))
            strides = tuple(rng.choice(steps) for _ in shape)
            offset = rng.randint(-100, 100) * rng.choice((1, 2**80))
            with self.subTest(trial=trial, shape=shape, strides=strides):
                addresses = {
                    offset + sum(i * s for i, s in zip(index, strides))
                    for index in itertools.product(*map(range, shape))
                }
                view = ref.as_strided_numel_and_offsets(shape, strides, offset)
                unique = len(addresses) == math.prod(shape)
                self.assertEqual(view["numel"], math.prod(shape))
                self.assertEqual(view["distinct_addr_count"], len(addresses))
                self.assertEqual(view["min_addr"], min(addresses))
                self.assertEqual(view["max_addr"], max(addresses))
                self.assertEqual(view["overlaps_itself"], not unique)
                self.assertEqual(ref.is_non_overlapping_exact(shape, strides), unique)
                if ref.conservative_nonoverlap_stride_rule(shape, strides):
                    self.assertTrue(unique)

    def test_scalar_and_empty_views_at_signed_offsets(self):
        for offset in (-(2**130) - 1, -1, 0, 1, 2**130 + 1):
            with self.subTest(offset=offset):
                scalar = ref.as_strided_numel_and_offsets(
                    (), (), offset, max_numel_check=1
                )
                self.assertEqual(scalar["numel"], 1)
                self.assertEqual(scalar["distinct_addr_count"], 1)
                self.assertEqual(scalar["min_addr"], offset)
                self.assertEqual(scalar["max_addr"], offset)
                self.assertFalse(scalar["overlaps_itself"])
                self.assertTrue(ref.is_non_overlapping_exact((), ()))
                self.assertEqual(ref.linear_offset((), (), (), offset), offset)
                self.assertEqual(ref.check_view_bounds(offset, offset, 1), offset == 0)
                with self.assertRaises(ValueError):
                    ref.as_strided_numel_and_offsets((), (), offset, max_numel_check=0)

                for shape in ((0,), (2, 0, 3), (0, 3, 0)):
                    strides = (-1,) * len(shape)
                    empty = ref.as_strided_numel_and_offsets(
                        shape, strides, offset, max_numel_check=0
                    )
                    self.assertEqual(empty["numel"], 0)
                    self.assertEqual(empty["distinct_addr_count"], 0)
                    self.assertIsNone(empty["min_addr"])
                    self.assertIsNone(empty["max_addr"])
                    self.assertFalse(empty["overlaps_itself"])
                    self.assertTrue(ref.is_non_overlapping_exact(shape, strides))
                    with self.assertRaises(ValueError):
                        ref.linear_offset((0,) * len(shape), shape, strides, offset)

    def test_large_inclusive_enumeration_limit(self):
        shape, strides = (400, 500), (-500, 1)
        numel = math.prod(shape)
        for limit in (numel, numel + 1):
            with self.subTest(limit=limit):
                view = ref.as_strided_numel_and_offsets(
                    shape, strides, offset=199_500, max_numel_check=limit
                )
                self.assertEqual(view["numel"], numel)
                self.assertEqual(view["distinct_addr_count"], numel)
                self.assertEqual(view["min_addr"], 0)
                self.assertEqual(view["max_addr"], numel - 1)
                self.assertFalse(view["overlaps_itself"])
        with self.assertRaises(ValueError):
            ref.as_strided_numel_and_offsets(shape, strides, max_numel_check=numel - 1)
        with self.assertRaises(ValueError):
            ref.as_strided_numel_and_offsets((numel + 1,), (0,))

    def test_random_shape_pairs_in_both_broadcast_directions(self):
        rng = random.Random(701)
        for trial in range(100):
            right = tuple(rng.randint(1, 4) for _ in range(rng.randint(1, 5)))
            if trial % 2 == 0:
                leading = rng.randint(0, len(right))
                left = tuple(rng.choice((1, n)) for n in right[leading:])
            else:
                left = tuple(rng.randint(1, 4) for _ in range(rng.randint(1, 5)))
                # Force two different non-unit extents on the same trailing axis.
                a, b = rng.sample((2, 3, 4), 2)
                left, right = left[:-1] + (a,), right[:-1] + (b,)

            for src, dst in ((left, right), (right, left)):
                with self.subTest(trial=trial, src=src, dst=dst):
                    allowed = len(src) <= len(dst) and all(
                        a == 1 or a == b for a, b in zip(reversed(src), reversed(dst))
                    )
                    if not allowed:
                        with self.assertRaises(ValueError):
                            ref.broadcast_view_spec(src, dst)
                        with self.assertRaises(ValueError):
                            ref.broadcast_index_map(src, dst, (0,) * len(dst))
                        continue

                    expanded = ref.broadcast_view_spec(src, dst)
                    original = ref.contiguous_strides(src)
                    offset = rng.randint(-100, 100)
                    for index in itertools.product(*map(range, dst)):
                        mapped = ref.broadcast_index_map(src, dst, index)
                        self.assertEqual(
                            ref.linear_offset(index, dst, expanded, offset),
                            ref.linear_offset(mapped, src, original, offset),
                        )

    def test_nonempty_rectangles_are_dense_in_both_orders(self):
        for rank in range(1, 6):
            for shape in itertools.product((1, 2, 3), repeat=rank):
                for layout in (ref.contiguous_strides, ref.fortran_strides):
                    with self.subTest(shape=shape, layout=layout.__name__):
                        strides = layout(shape)
                        self.assertTrue(ref.is_non_overlapping_exact(shape, strides))
                        view = ref.as_strided_numel_and_offsets(shape, strides)
                        self.assertEqual(view["min_addr"], 0)
                        self.assertEqual(view["max_addr"], math.prod(shape) - 1)


class InputSnapshotTests(unittest.TestCase):
    class ReusedList(list):
        """Deterministically simulate a caller overwriting a list after it is read."""

        def __iter__(self):
            yield from super().__iter__()
            self[:] = [True]

    def test_validation_and_arithmetic_use_the_same_values(self):
        for normalize, args in ((ref.normalize_shape, ()), (ref.normalize_strides, (1,))):
            with self.subTest(normalize=normalize.__name__):
                result = normalize(self.ReusedList([3]), *args)
                self.assertIs(type(result[0]), int)
                self.assertEqual(result, (3,))
        self.assertEqual(ref.linear_offset(self.ReusedList([0]), (2,), (3,)), 0)

    def test_broadcast_uses_both_validated_shapes(self):
        shape = (3,)
        for src, dst in ((self.ReusedList, tuple), (tuple, self.ReusedList)):
            with self.subTest(source=src.__name__, target=dst.__name__):
                self.assertEqual(ref.broadcast_view_spec(src(shape), dst(shape)), (1,))
                self.assertEqual(
                    ref.broadcast_index_map(src(shape), dst(shape), (2,)), (2,)
                )


if __name__ == "__main__":
    unittest.main()
