"""Pure Python reference for group-wise INT4/INT8 quantization and dequantization.

ROADMAP.md Track 2E (quantization/dequantization fusion) and Principle 5
(numerical semantics). Use this CPU model to check kernel integer codes,
per-group parameters and reconstruction errors. Arithmetic uses Python floats.

Public API
    round_half_even(x) -> int and round_half_away(x) -> int implement
    PyTorch and C/CUDA tie rules respectively, on the supplied value.
    QuantSpec(bits, symmetric, rounding="half_even", unsigned=False) validates
    a format. qmin_qmax(bits, symmetric, unsigned=False) -> (qmin, qmax)
    uses -7..7 or -127..127 for signed symmetric formats. Affine formats
    use the full signed or unsigned range. Only 4 and 8 bits are supported.

    compute_scale_zero_point(values, spec_kwargs) -> (scale, zero_point)
    takes a nonempty group and a dict of QuantSpec arguments. Symmetric
    scale is max(abs(v) for v in values) / qmax with zero point 0. Affine calibration
    includes zero in [lo, hi], even for nonzero constants. Scale is
    (hi - lo) / (qmax - qmin). Round qmin - lo / scale with the selected
    tie rule and clamp to the code range. All-zero groups use scale 1.0
    and zero point 0 (symmetric) or qmin (affine).

    quantize_group(values, scale, zero_point, bits, symmetric, unsigned=False,
                   rounding="half_even") -> list[int]
    rounds each value / scale before adding the integer zero point, then
    saturates. dequantize_group(q_values, scale, zero_point) -> list[float]
    returns (q - zero_point) * scale. For calibrated groups the absolute
    reconstruction error is bounded by half a scale step up to floating
    point error. External scales that cause clipping can exceed this bound.

    quantize_grouped_tensor(rows, group_size, bits=8, symmetric=True,
                            unsigned=False, rounding="half_even") -> dict
    splits each row into consecutive independent groups. A short final
    group uses only its actual elements, with no padding or dropped values.
    dequantize_grouped_tensor(q_packed) -> list[list[float]] validates the
    format, dimensions, per-group scales and zero_points, and dense q rows.
    For N columns, each parameter row has ceil(N / group_size) entries.

Inputs must be finite int or float values (bool excluded), scales positive
and finite, codes and zero points integers. Matrices are nonempty rectangular
lists of lists. TypeError indicates an invalid type. ValueError indicates an
invalid format, shape, range, group size or quantization zero point. A
nonzero group's scale underflowing to zero or a reconstruction overflowing
the finite float range also raises ValueError.

Example with a short final group (rows are left unchanged)
    >>> rows = [[7.0, 2.5, -14.0]]
    >>> packed = quantize_grouped_tensor(rows, group_size=2, bits=4)
    >>> packed["scales"], packed["q"]
    ([[1.0, 2.0]], [[7, 2, -7]])
    >>> dequantize_grouped_tensor(packed)
    [[7.0, 2.0, -14.0]]

For element rows[i][j], use packed["scales"][i][j // group_size] to
check the half-step error bound. The CPU tests use seed 6174 for 100
distinct configurations and check both rounding modes on each one.

Run the full suite from the repository root
    python -B -m unittest discover -s tests/runtime_reliability -p "test_quant_group_plan.py" -v

Append -k GroupedBoundaryTests to run only the boundary and stress tests.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass


def _check_number(x: float, name: str) -> None:
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise TypeError(f"{name} must be an int or float, excluding bool")
    if isinstance(x, float) and not math.isfinite(x):
        raise ValueError(f"{name} must be finite")


def round_half_even(x: float) -> int:
    """Round to nearest, choosing the even integer at an exact tie."""
    _check_number(x, "x")
    return int(round(x))


def round_half_away(x: float) -> int:
    """Round exact representable .5 ties away from zero, as in C roundf.

    The input is already a Python number. Adding 0.5 can itself round the
    float just below 0.5 to 1.0 or change a large odd integer by one.
    Handle those cases before applying the floor/ceil formula.
    """
    _check_number(x, "x")
    if isinstance(x, int) or x.is_integer():
        return int(x)
    if abs(x) < 0.5:
        return 0
    return math.floor(x + 0.5) if x >= 0 else math.ceil(x - 0.5)


@dataclass(frozen=True)
class QuantSpec:
    """Validated parameters shared by calibration and quantization."""

    bits: int
    symmetric: bool
    rounding: str = "half_even"
    unsigned: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.bits, int) or self.bits not in (4, 8):
            raise ValueError("bits must be the integer 4 or 8")
        if not isinstance(self.symmetric, bool) or not isinstance(self.unsigned, bool):
            raise TypeError("symmetric and unsigned must be bool")
        if self.symmetric and self.unsigned:
            raise ValueError("symmetric quantization requires signed codes")
        if self.rounding not in ("half_even", "half_away"):
            raise ValueError("rounding must be 'half_even' or 'half_away'")

    def bounds(self) -> tuple[int, int]:
        if self.unsigned:
            return 0, (1 << self.bits) - 1
        half = 1 << (self.bits - 1)
        return (1 - half if self.symmetric else -half), half - 1

    def round(self, x: float) -> int:
        return round_half_even(x) if self.rounding == "half_even" else round_half_away(x)


def qmin_qmax(bits: int, symmetric: bool, unsigned: bool = False) -> tuple[int, int]:
    """Return inclusive code limits, reserving the most negative symmetric code."""
    return QuantSpec(bits, symmetric, unsigned=unsigned).bounds()


def _as_float(x: float, name: str) -> float:
    _check_number(x, name)
    try:
        return float(x)
    except OverflowError as exc:
        raise ValueError(f"{name} exceeds the finite float range") from exc


def _positive_scale(scale: float) -> float:
    scale = _as_float(scale, "scale")
    if scale <= 0:
        raise ValueError("scale must be positive")
    return scale


def _check_zero_point(zero_point: int, qmin: int, qmax: int) -> None:
    if (
        not isinstance(zero_point, int)
        or isinstance(zero_point, bool)
        or not qmin <= zero_point <= qmax
    ):
        raise ValueError(f"zero_point must be an integer in [{qmin}, {qmax}]")


def _check_sequence(values: Sequence, name: str) -> None:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be a numeric sequence")


def compute_scale_zero_point(values: Sequence[float], spec_kwargs: dict) -> tuple[float, int]:
    """Calibrate one group, using the requested rounding rule for affine zero points."""
    if not isinstance(spec_kwargs, dict):
        raise TypeError("spec_kwargs must be a dict of QuantSpec arguments")
    spec = QuantSpec(**spec_kwargs)
    qmin, qmax = spec.bounds()
    _check_sequence(values, "values")
    if not values:
        raise ValueError("calibration requires a nonempty group")
    numbers = [_as_float(v, "value") for v in values]
    vmin, vmax = min(numbers), max(numbers)
    if vmin == vmax == 0:
        return 1.0, 0 if spec.symmetric else qmin
    if spec.symmetric:
        return _positive_scale(max(abs(vmin), abs(vmax)) / qmax), 0

    lo, hi = min(vmin, 0.0), max(vmax, 0.0)
    levels = qmax - qmin
    span = hi - lo
    # Opposite finite extremes can overflow during subtraction.
    scale = span / levels if math.isfinite(span) else hi / levels - lo / levels
    scale = _positive_scale(scale)
    zp = spec.round(qmin - lo / scale)
    return scale, max(qmin, min(qmax, zp))


def quantize_group(
    values: Sequence[float],
    scale: float,
    zero_point: int,
    bits: int,
    symmetric: bool,
    unsigned: bool = False,
    rounding: str = "half_even",
) -> list[int]:
    """Round before adding zero_point, then saturate to the inclusive bounds."""
    spec = QuantSpec(bits, symmetric, rounding=rounding, unsigned=unsigned)
    qmin, qmax = spec.bounds()
    scale = _positive_scale(scale)
    _check_zero_point(zero_point, qmin, qmax)
    _check_sequence(values, "values")
    result = []
    for value in values:
        scaled = _as_float(value, "value") / scale
        # A finite input divided by a tiny scale can overflow to infinity.
        if math.isinf(scaled):
            result.append(qmin if scaled < 0 else qmax)
        else:
            q = spec.round(scaled) + zero_point
            result.append(max(qmin, min(qmax, q)))
    return result


def dequantize_group(
    q_values: Sequence[int], scale: float, zero_point: int
) -> list[float]:
    """Reconstruct float values from integer codes and one affine transform."""
    if not isinstance(zero_point, int) or isinstance(zero_point, bool):
        raise TypeError("zero_point must be an integer, excluding bool")
    _check_sequence(q_values, "q_values")
    return _dequantize_codes(q_values, scale, zero_point)


def _dequantize_codes(
    q_values: Sequence[int],
    scale: float,
    zero_point: int,
    bounds: tuple[int, int] | None = None,
) -> list[float]:
    scale = _positive_scale(scale)
    result = []
    for q in q_values:
        if not isinstance(q, int) or isinstance(q, bool):
            raise TypeError("each quantized value must be an integer, excluding bool")
        if bounds is not None and not bounds[0] <= q <= bounds[1]:
            raise ValueError(f"q must be in [{bounds[0]}, {bounds[1]}]")
        value = _as_float(q - zero_point, "q - zero_point") * scale
        if not math.isfinite(value):
            raise ValueError("dequantized value exceeds the finite float range")
        result.append(value)
    return result


def _check_size(size: int, name: str) -> None:
    if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _check_matrix(matrix: list, name: str, height: int, width: int) -> None:
    if not isinstance(matrix, list) or len(matrix) != height:
        raise ValueError(f"{name} must be a list of {height} rows")
    for i, row in enumerate(matrix):
        if not isinstance(row, list) or len(row) != width:
            raise ValueError(f"{name}[{i}] must be a list of length {width}")


def quantize_grouped_tensor(
    rows: list[list[float]],
    group_size: int,
    bits: int = 8,
    symmetric: bool = True,
    unsigned: bool = False,
    rounding: str = "half_even",
) -> dict:
    """Quantize each row independently, calibrating short tails at their true length."""
    _check_size(group_size, "group_size")
    if not isinstance(rows, list) or not rows or not isinstance(rows[0], list) or not rows[0]:
        raise ValueError("rows must be a nonempty matrix with nonempty rows")
    num_rows, cols = len(rows), len(rows[0])
    _check_matrix(rows, "rows", num_rows, cols)
    spec_kwargs = dict(bits=bits, symmetric=symmetric, unsigned=unsigned, rounding=rounding)
    scales, zero_points, q = [], [], []
    for row in rows:
        row_scales, row_zps, codes = [], [], []
        for start in range(0, cols, group_size):
            group = row[start:start + group_size]
            scale, zp = compute_scale_zero_point(group, spec_kwargs)
            row_scales.append(scale)
            row_zps.append(zp)
            codes.extend(quantize_group(group, scale, zp, **spec_kwargs))
        scales.append(row_scales)
        zero_points.append(row_zps)
        q.append(codes)
    return {
        **spec_kwargs,
        "group_size": group_size,
        "num_rows": num_rows,
        "cols": cols,
        "scales": scales,
        "zero_points": zero_points,
        "q": q,
    }


def dequantize_grouped_tensor(q_packed: dict) -> list[list[float]]:
    """Validate packed dimensions and parameters, then reconstruct dense float rows."""
    if not isinstance(q_packed, dict):
        raise TypeError("q_packed must be a dict")
    required = {
        "bits", "symmetric", "unsigned", "rounding", "group_size",
        "num_rows", "cols", "scales", "zero_points", "q",
    }
    missing = required.difference(q_packed)
    if missing:
        raise ValueError(f"q_packed is missing {', '.join(sorted(missing))}")
    spec = QuantSpec(
        q_packed["bits"], q_packed["symmetric"],
        rounding=q_packed["rounding"], unsigned=q_packed["unsigned"],
    )
    qmin, qmax = spec.bounds()
    for field in ("num_rows", "cols", "group_size"):
        _check_size(q_packed[field], field)
    num_rows, cols = q_packed["num_rows"], q_packed["cols"]
    group_size = q_packed["group_size"]
    num_groups = (cols + group_size - 1) // group_size
    _check_matrix(q_packed["scales"], "scales", num_rows, num_groups)
    _check_matrix(q_packed["zero_points"], "zero_points", num_rows, num_groups)
    _check_matrix(q_packed["q"], "q", num_rows, cols)

    rows = []
    for i, codes in enumerate(q_packed["q"]):
        row = []
        for g, start in enumerate(range(0, cols, group_size)):
            scale = q_packed["scales"][i][g]
            zp = q_packed["zero_points"][i][g]
            _check_zero_point(zp, qmin, qmax)
            group = codes[start:start + group_size]
            row.extend(_dequantize_codes(group, scale, zp, (qmin, qmax)))
        rows.append(row)
    return rows
