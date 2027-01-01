"""Exact reference calculations for small matrices using fractions.Fraction.

Use nonempty lists or tuples of rows. Only multiplication and comparison
accept rectangular matrices. Finite floats retain their exact binary values.
All elimination takes place on private copies. The determinant uses Bareiss
elimination with exact division by the preceding pivot. Gauss-Jordan
elimination on [A | I] supplies the inverse.

For a square matrix A, rho(A) <= ||A||_inf. Thus ||A||_inf < t suffices
to prove rho(A) < t. At t = 1 it also proves strict contraction in the
infinity norm. A matrix can have rho(A) < 1 even if its infinity norm
exceeds one. In that case the screen is inconclusive.

Import the functions from tools.exact_bareiss_stability. The screen returns
JSON-compatible fields with rational numbers written as integers or p/q.

>>> a = [[1, 2], [3, 4]]
>>> det_exact(a)
Fraction(-2, 1)
>>> verify_inverse_exact(a)
True
>>> spectral_stability_screen([[Fraction(1, 2)]])["guaranteed_contractive"]
True
>>> spectral_stability_screen([[0, 2], [0, 0]])["reason"]
'norm_bound_inconclusive_not_proof_of_instability'

This triangular matrix has both eigenvalues equal to 1/2. Its powers
converge to zero even though its largest absolute row sum is 3/2.

>>> report = spectral_stability_screen([[0.5, 1.0], [0.0, 0.5]])
>>> report["row_sum_norm_inf"], report["guaranteed_contractive"]
('3/2', False)

Run the examples and the full CPU test suite for this module from the repository root.

    python -B -X utf8 -m doctest tools/exact_bareiss_stability.py
    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p "test_exact_bareiss_stability.py" -v
"""

from decimal import Decimal
from fractions import Fraction
from math import isfinite


def to_fraction(x) -> Fraction:
    """Accept an integer, a finite float, or an existing Fraction."""
    if isinstance(x, Fraction):
        return x
    if isinstance(x, int) and not isinstance(x, bool):
        return Fraction(x)
    if isinstance(x, float) and isfinite(x):
        return Fraction(x)
    raise ValueError("expected a non-boolean integer, finite float, or Fraction")


def _as_rect_matrix(matrix) -> list[list[Fraction]]:
    """Copy and validate a matrix with at least one row and one column."""
    if not isinstance(matrix, (list, tuple)) or not matrix:
        raise ValueError("expected a nonempty matrix")
    rows = []
    for row in matrix:
        if not isinstance(row, (list, tuple)) or not row:
            raise ValueError("expected a nonempty row")
        if rows and len(row) != len(rows[0]):
            raise ValueError("matrix rows must have equal length")
        rows.append([to_fraction(value) for value in row])
    return rows


def _as_frac_matrix(matrix) -> tuple[list[list[Fraction]], int]:
    rows = _as_rect_matrix(matrix)
    n = len(rows)
    if len(rows[0]) != n:
        raise ValueError("expected a square matrix")
    return rows, n


def _pivot_row(rows, k: int) -> int | None:
    """Find the first available nonzero pivot in column k."""
    return next((r for r in range(k, len(rows)) if rows[r][k]), None)


def det_exact(matrix) -> Fraction:
    """Compute the exact determinant by the Bareiss recurrence."""
    rows, n = _as_frac_matrix(matrix)
    sign = 1
    prev_pivot = Fraction(1)
    for k in range(n - 1):
        r = _pivot_row(rows, k)
        if r is None:
            return Fraction(0)
        if r != k:
            # Swapping active rows changes the sign and leaves prev_pivot intact.
            rows[k], rows[r] = rows[r], rows[k]
            sign = -sign
        pivot = rows[k][k]
        for i in range(k + 1, n):
            factor = rows[i][k]
            for j in range(k + 1, n):
                rows[i][j] = (rows[i][j] * pivot - factor * rows[k][j]) / prev_pivot
        prev_pivot = pivot
    return sign * rows[-1][-1]


det_bareiss = det_exact


def _identity(n: int) -> list[list[Fraction]]:
    return [[Fraction(1 if i == j else 0) for j in range(n)] for i in range(n)]


def inverse_exact(matrix) -> list[list[Fraction]]:
    """Invert a square matrix by exact Gauss-Jordan elimination."""
    rows, n = _as_frac_matrix(matrix)
    for row, identity_row in zip(rows, _identity(n)):
        row.extend(identity_row)
    for k in range(n):
        r = _pivot_row(rows, k)
        if r is None:
            raise ValueError("singular matrix")
        if r != k:
            rows[k], rows[r] = rows[r], rows[k]
        pivot = rows[k][k]
        rows[k] = [value / pivot for value in rows[k]]
        for i, row in enumerate(rows):
            factor = row[k]
            if i != k and factor:
                rows[i] = [x - factor * y for x, y in zip(row, rows[k])]
    return [row[n:] for row in rows]


def matmul_exact(a, b) -> list[list[Fraction]]:
    """Multiply two nonempty matrices with matching inner dimensions."""
    left = _as_rect_matrix(a)
    right = _as_rect_matrix(b)
    if len(left[0]) != len(right):
        raise ValueError("incompatible matrix dimensions")
    columns = list(zip(*right))
    return [
        [sum(x * y for x, y in zip(row, column)) for column in columns]
        for row in left
    ]


def max_abs_diff(a, b) -> Fraction:
    """Return the largest absolute entrywise difference for equal shapes."""
    left = _as_rect_matrix(a)
    right = _as_rect_matrix(b)
    if len(left) != len(right) or len(left[0]) != len(right[0]):
        raise ValueError("matrix shapes must match")
    return max(abs(x - y) for u, v in zip(left, right) for x, y in zip(u, v))


def verify_inverse_exact(matrix) -> bool:
    """Check A times its computed inverse exactly. Singular inputs raise ValueError."""
    inverse = inverse_exact(matrix)
    return max_abs_diff(matmul_exact(matrix, inverse), _identity(len(inverse))) == Fraction(0)


def _row_bounds(matrix) -> tuple[Fraction, Fraction]:
    rows, _ = _as_frac_matrix(matrix)
    norm = radius = Fraction(0)
    for i, row in enumerate(rows):
        total = sum(map(abs, row))
        norm = max(norm, total)
        radius = max(radius, total - abs(row[i]))
    return norm, radius


def row_sum_norm_inf(matrix) -> Fraction:
    """Return the maximum absolute row sum, an upper bound on rho(A)."""
    return _row_bounds(matrix)[0]


def gershgorin_offdiag_radius_max(matrix) -> Fraction:
    """Return the largest Gershgorin disk radius, excluding each diagonal entry."""
    return _row_bounds(matrix)[1]


def _fraction_text(value: Fraction) -> str:
    """Keep Fraction's canonical form even for very large integers."""
    try:
        return str(value)
    except ValueError:
        # Python limits int-to-string conversion. Decimal(int) preserves every
        # digit independently of decimal precision and needs no global changes.
        numerator = str(Decimal(value.numerator))
        if value.denominator == 1:
            return numerator
        return numerator + "/" + str(Decimal(value.denominator))


def spectral_stability_screen(matrix, *, threshold: Fraction = Fraction(1)) -> dict:
    """Certify rho(A) < threshold when the infinity norm is strictly smaller.

    Equality or a larger norm leaves the test inconclusive. The Gershgorin
    radius alone omits the disk centers and is supplied for context only.
    """
    threshold = to_fraction(threshold)
    if threshold <= 0:
        raise ValueError("threshold must be positive")
    norm, radius = _row_bounds(matrix)
    guaranteed = norm < threshold
    return {
        "row_sum_norm_inf": _fraction_text(norm),
        "gershgorin_offdiag_max": _fraction_text(radius),
        "threshold": _fraction_text(threshold),
        "guaranteed_contractive": guaranteed,
        "reason": (
            "row_sum_norm_strictly_below_threshold"
            if guaranteed
            else "norm_bound_inconclusive_not_proof_of_instability"
        ),
    }
