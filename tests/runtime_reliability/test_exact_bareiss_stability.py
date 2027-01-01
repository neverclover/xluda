"""Independent determinant and spectral checks for the exact matrix reference."""

import cmath
import json
import random
import unittest
from copy import deepcopy
from fractions import Fraction
from itertools import permutations

from tools.exact_bareiss_stability import (
    _as_frac_matrix,
    det_bareiss,
    det_exact,
    gershgorin_offdiag_radius_max,
    inverse_exact,
    matmul_exact,
    max_abs_diff,
    row_sum_norm_inf,
    spectral_stability_screen,
    to_fraction,
    verify_inverse_exact,
)


def _leibniz(matrix):
    """Expand the determinant by permutations, independently of elimination."""
    n = len(matrix)
    total = Fraction(0)
    for order in permutations(range(n)):
        inversions = sum(
            order[i] > order[j] for i in range(n) for j in range(i + 1, n)
        )
        term = Fraction(-1 if inversions % 2 else 1)
        for i, j in enumerate(order):
            term *= Fraction(matrix[i][j])
        total += term
    return total


def _integer_samples(rng, n):
    """Yield 16 matrices per size, including structured and dependent rows."""
    def dense():
        return [[rng.randint(-4, 4) for _ in range(n)] for _ in range(n)]

    for _ in range(8):
        yield dense()

    a = dense()
    yield [[a[i][j] if i <= j else 0 for j in range(n)] for i in range(n)]
    yield [[a[i][j] if i >= j else 0 for j in range(n)] for i in range(n)]

    a = dense()
    a[0] = [0] * n
    yield a
    a = dense()
    for row in a:
        row[0] = 0
    yield a

    for factor in (1, -2):
        a = dense()
        a[-1] = [factor * x for x in a[0]] if n > 1 else [0]
        yield a

    for _ in range(2):
        # The leading block has determinant one despite nearly equal rows.
        large = 2**60 + rng.randint(1, 1000)
        a = [[int(i == j) for j in range(n)] for i in range(n)]
        a[0][0] = large
        if n > 1:
            a[0][1] = large - 1
            a[1][:2] = [large + 1, large]
        yield a


class TestFractionInputs(unittest.TestCase):
    def test_integers_and_fractions(self):
        ratio = Fraction(-7, 9)
        self.assertIs(to_fraction(ratio), ratio)
        self.assertIsInstance(to_fraction(-3), Fraction)
        self.assertEqual(to_fraction(-3), Fraction(-3))

    def test_exact_float_conversion(self):
        self.assertEqual(to_fraction(0.5), Fraction(1, 2))
        self.assertEqual(to_fraction(0.1), Fraction(0.1))
        self.assertNotEqual(to_fraction(0.1), Fraction(1, 10))

    def test_invalid_scalars(self):
        for x in (True, False, "1", None, 1j, float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=x):
                with self.assertRaises(ValueError):
                    to_fraction(x)
                with self.assertRaises(ValueError):
                    det_exact([[x]])

    def test_matrix_copy_separates_repeated_rows(self):
        row = [1, 0.5]
        rows, n = _as_frac_matrix((row, row))
        self.assertEqual(n, 2)
        self.assertIsInstance(rows, list)
        self.assertIsNot(rows[0], row)
        self.assertIsNot(rows[0], rows[1])
        self.assertTrue(all(isinstance(x, Fraction) for r in rows for x in r))
        rows[0][0] = Fraction(3)
        self.assertEqual(row, [1, 0.5])
        self.assertEqual(rows[1][0], Fraction(1))

    def test_invalid_square_shapes(self):
        for matrix in (None, 1, [], [1], [[]], [[1, 2]], [[1], [2]], [[1, 2], [3]]):
            for operation in (
                det_exact, inverse_exact, row_sum_norm_inf,
                gershgorin_offdiag_radius_max, spectral_stability_screen,
            ):
                with self.subTest(matrix=matrix, operation=operation.__name__):
                    with self.assertRaises(ValueError):
                        operation(matrix)


class TestExactElimination(unittest.TestCase):
    def check_determinant(self, matrix):
        expected = _leibniz(matrix)
        actual = det_exact(matrix)
        self.assertIsInstance(actual, Fraction)
        self.assertEqual(actual, expected)
        self.assertEqual(det_bareiss(matrix), expected)
        if expected == 0:
            with self.assertRaises(ValueError) as error:
                inverse_exact(matrix)
            self.assertEqual(str(error.exception), "singular matrix")
        else:
            self.assertTrue(verify_inverse_exact(matrix))

    def test_leibniz_80_integer_matrices(self):
        rng = random.Random(806)
        for n in range(1, 6):
            samples = list(_integer_samples(rng, n))
            self.assertEqual(len(samples), 16)
            for i, matrix in enumerate(samples):
                with self.subTest(n=n, sample=i):
                    self.check_determinant(matrix)

    def test_leibniz_20_pivot_swaps(self):
        rng = random.Random(315)
        for n in range(2, 6):
            for k in range(5):
                a = [[0] * n for _ in range(n)]
                for i in range(n):
                    a[i][i] = rng.choice((-5, -3, 2, 4))
                    for j in range(i + 1, n):
                        a[i][j] = rng.randint(-7, 7)
                if k % 2:
                    # A late swap requires retaining the preceding nonunit pivot.
                    a[-1], a[-2] = a[-2], a[-1]
                else:
                    # Moving the first row to the end forces n - 1 swaps.
                    a = a[1:] + a[:1]
                with self.subTest(n=n, sample=k):
                    self.check_determinant(a)

    def test_fractional_pivots(self):
        matrix = (
            (0, Fraction(2, 3), -4),
            (Fraction(-5, 7), 0, 0.1),
            (1, Fraction(3, 5), Fraction(1, 2)),
        )
        self.check_determinant(matrix)

    def test_scalar(self):
        self.assertEqual(det_exact([[-3]]), Fraction(-3))
        self.assertEqual(inverse_exact([[-3]]), [[Fraction(-1, 3)]])
        self.check_determinant([[0]])

    def test_two_by_two_hand_calculation(self):
        matrix = [[1, 2], [3, 4]]
        self.assertEqual(det_exact(matrix), Fraction(-2))
        inverse = inverse_exact(matrix)
        self.assertEqual(inverse, [
            [Fraction(-2), Fraction(1)],
            [Fraction(3, 2), Fraction(-1, 2)],
        ])
        self.assertTrue(all(isinstance(x, Fraction) for row in inverse for x in row))

    def test_three_by_three_inverse_on_both_sides(self):
        matrix = [[0, 2, 1], [3, -1, 4], [1, 1, 0]]
        inverse = inverse_exact(matrix)
        identity = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        self.assertEqual(matmul_exact(matrix, inverse), identity)
        self.assertEqual(matmul_exact(inverse, matrix), identity)
        self.assertTrue(verify_inverse_exact(matrix))

    def test_diagonal_product(self):
        a = [[Fraction(3, 4), 0, 0], [0, -7, 0], [0, 0, Fraction(2, 5)]]
        self.assertEqual(det_exact(a), Fraction(-21, 10))

    def test_row_exchange_sign(self):
        matrix = [[0, 1], [1, 0]]
        self.assertEqual(det_exact(matrix), Fraction(-1))
        self.assertEqual(inverse_exact(matrix), matrix)

    def test_dependent_rows_and_missing_middle_pivot(self):
        self.check_determinant([[1, -2], [-3, 6]])
        self.check_determinant([[2, 4, 1], [1, 2, 5], [3, 6, -1]])

    def test_input_and_inverse_rows_are_independent(self):
        matrix = [[0, 1], [2, 3]]
        original = deepcopy(matrix)
        det_exact(matrix)
        inverse = inverse_exact(matrix)
        self.assertEqual(matrix, original)
        self.assertIsNot(inverse[0], inverse[1])
        for row in inverse:
            for source in matrix:
                self.assertIsNot(row, source)
        inverse[0][0] = Fraction(10)
        self.assertEqual(matrix, original)
        self.assertTrue(all(type(x) is int for row in matrix for x in row))


class TestRectangularOperations(unittest.TestCase):
    def test_rectangular_product(self):
        left = ((1, 2, 3), (-1, 0, 4))
        right = [[2, 1], [0, -1], [Fraction(1, 2), 3]]
        product = matmul_exact(left, right)
        self.assertEqual(product, [[Fraction(7, 2), 8], [0, 11]])
        self.assertTrue(all(isinstance(x, Fraction) for row in product for x in row))

    def test_invalid_products(self):
        for left, right in (
            ([[1, 2]], [[1]]), ([], [[1]]), ([[1]], [[]]),
            ([[1], [2, 3]], [[1]]), ([[1, 2]], [[1], [2, 3]]),
            ([[True]], [[1]]), ([[1]], [["1"]]),
        ):
            with self.subTest(left=left, right=right):
                with self.assertRaises(ValueError):
                    matmul_exact(left, right)

    def test_maximum_absolute_difference(self):
        a = [[-2, Fraction(2, 3), 3]]
        self.assertEqual(max_abs_diff(a, a), Fraction(0))
        diff = max_abs_diff(a, [[-1, 2, 3]])
        self.assertIsInstance(diff, Fraction)
        self.assertEqual(diff, Fraction(4, 3))

    def test_difference_requires_identical_shapes(self):
        for right in ([[1], [2]], [[1, 2]], [], [[1], [2, 3]]):
            with self.subTest(right=right):
                with self.assertRaises(ValueError):
                    max_abs_diff([[1]], right)


class TestStabilityScreen(unittest.TestCase):
    def test_maxima_can_come_from_different_rows(self):
        matrix = [[-4, Fraction(-1, 2)], [-3, 1]]
        self.assertEqual(row_sum_norm_inf(matrix), Fraction(9, 2))
        self.assertEqual(gershgorin_offdiag_radius_max(matrix), Fraction(3))
        self.assertEqual(gershgorin_offdiag_radius_max([[-7]]), Fraction(0))
        self.assertIsInstance(row_sum_norm_inf(matrix), Fraction)
        self.assertIsInstance(gershgorin_offdiag_radius_max(matrix), Fraction)

    def test_spectral_radius_bound_for_200_rational_matrices(self):
        rng = random.Random(2401)
        for i in range(200):
            a, b, c, d = (
                Fraction(rng.randint(-15, 15), rng.randint(1, 9)) for _ in range(4)
            )
            matrix = [[a, b], [c, d]]
            trace = a + d
            determinant = a * d - b * c
            root = cmath.sqrt(float(trace**2 - 4 * determinant))
            eigenvalues = ((float(trace) + root) / 2, (float(trace) - root) / 2)
            with self.subTest(sample=i, matrix=matrix):
                self.assertLessEqual(
                    max(map(abs, eigenvalues)), float(row_sum_norm_inf(matrix)) + 1e-9
                )

    def test_equality_is_inconclusive(self):
        half = Fraction(1, 2)
        result = spectral_stability_screen([[half, 0], [0, half]], threshold=half)
        self.assertIs(result["guaranteed_contractive"], False)
        self.assertEqual(result["reason"], "norm_bound_inconclusive_not_proof_of_instability")
        self.assertEqual(result["threshold"], "1/2")
        self.assertEqual(result["row_sum_norm_inf"], "1/2")

    def test_strict_bound_and_json_fields(self):
        result = spectral_stability_screen([[0.1, 0], [0, 0.1]])
        self.assertEqual(json.loads(json.dumps(result)), {
            "row_sum_norm_inf": str(Fraction(0.1)),
            "gershgorin_offdiag_max": "0",
            "threshold": "1",
            "guaranteed_contractive": True,
            "reason": "row_sum_norm_strictly_below_threshold",
        })
        self.assertIs(result["guaranteed_contractive"], True)
        for field in ("row_sum_norm_inf", "gershgorin_offdiag_max", "threshold"):
            self.assertIsInstance(result[field], str)

    def test_bound_below_threshold_by_less_than_float_precision(self):
        matrix = [[1 - Fraction(1, 2**80)]]
        result = spectral_stability_screen(matrix, threshold=1.0)
        self.assertIs(result["guaranteed_contractive"], True)

    def test_nilpotent_matrix_can_exceed_bound(self):
        matrix = [[0, -2], [0, 0]]
        self.assertEqual(matmul_exact(matrix, matrix), [[0, 0], [0, 0]])
        result = spectral_stability_screen(matrix)
        self.assertEqual(result["row_sum_norm_inf"], "2")
        self.assertEqual(result["gershgorin_offdiag_max"], "2")
        self.assertIs(result["guaranteed_contractive"], False)
        self.assertEqual(result["reason"], "norm_bound_inconclusive_not_proof_of_instability")

    def test_invalid_thresholds(self):
        for t in (0, -1, Fraction(-1, 5), False, "1", float("nan"), float("inf")):
            with self.subTest(threshold=t):
                with self.assertRaises(ValueError):
                    spectral_stability_screen([[0]], threshold=t)


class TestExactMatrixBoundaries(unittest.TestCase):
    def test_stable_triangular_matrix_has_inconclusive_bound(self):
        matrix = [[0.5, 1.0], [0.0, 0.5]]
        # The characteristic polynomial is (x - 1/2)**2.
        trace = to_fraction(matrix[0][0]) + to_fraction(matrix[1][1])
        self.assertEqual(trace**2 - 4 * det_exact(matrix), Fraction(0))
        self.assertEqual(abs(trace / 2), Fraction(1, 2))
        self.assertEqual(row_sum_norm_inf(matrix), Fraction(3, 2))
        result = spectral_stability_screen(matrix)
        self.assertEqual(result["row_sum_norm_inf"], "3/2")
        self.assertIs(result["guaranteed_contractive"], False)
        self.assertEqual(
            result["reason"], "norm_bound_inconclusive_not_proof_of_instability"
        )

    def test_three_by_three_offdiagonal_radii(self):
        matrix = [
            [-20, Fraction(-1, 3), Fraction(1, 6)],
            [Fraction(-5, 4), 2, Fraction(2, 3)],
            [Fraction(-3, 2), Fraction(1, 4), -5],
        ]
        # The three radii are 1/2, 23/12 and 7/4, respectively.
        self.assertEqual(gershgorin_offdiag_radius_max(matrix), Fraction(23, 12))
        self.assertEqual(row_sum_norm_inf(matrix), Fraction(41, 2))
        report = spectral_stability_screen(matrix)
        self.assertEqual(report["gershgorin_offdiag_max"], "23/12")

    def test_rectangular_product_with_large_cancellation(self):
        large = 2**100
        left = [
            [large, Fraction(1, 3), -large],
            [Fraction(1, 2), -1, Fraction(-1, 4)],
        ]
        right = [[1, Fraction(1, 2)], [2, -3], [1, Fraction(1, 2)]]
        product = matmul_exact(left, right)
        self.assertEqual(product, [
            [Fraction(2, 3), Fraction(-1)],
            [Fraction(-7, 4), Fraction(25, 8)],
        ])
        self.assertTrue(all(isinstance(x, Fraction) for row in product for x in row))

    def test_all_fraction_determinant_with_second_pivot_swap(self):
        matrix = [
            [Fraction(1, 2), Fraction(1, 3), Fraction(1, 4)],
            [Fraction(1, 4), Fraction(1, 6), Fraction(1, 2)],
            [Fraction(1, 3), Fraction(1, 2), Fraction(1, 5)],
        ]
        # Subtracting half the first row leaves [0, 0, 3/8] in row two.
        determinant = det_exact(matrix)
        self.assertIsInstance(determinant, Fraction)
        self.assertEqual(determinant, Fraction(-5, 96))
        self.assertEqual(determinant, _leibniz(matrix))

    def test_screen_preserves_large_fraction_just_below_one(self):
        digits = 5000
        scale = 10**digits
        value = Fraction(scale - 1, scale)
        report = spectral_stability_screen([[0, -value], [0, 0]])
        expected = "9" * digits + "/1" + "0" * digits
        self.assertEqual(report["row_sum_norm_inf"], expected)
        self.assertEqual(report["gershgorin_offdiag_max"], expected)
        self.assertIs(report["guaranteed_contractive"], True)
        self.assertEqual(json.loads(json.dumps(report)), report)

    def test_screen_preserves_large_integer_threshold_at_equality(self):
        scale = 10**5000
        report = spectral_stability_screen([[-scale]], threshold=scale)
        expected = "1" + "0" * 5000
        self.assertEqual(report["threshold"], expected)
        self.assertEqual(report["row_sum_norm_inf"], expected)
        self.assertEqual(report["gershgorin_offdiag_max"], "0")
        self.assertIs(report["guaranteed_contractive"], False)


if __name__ == "__main__":
    unittest.main()
