"""Reference W8/W4 weight quantization and calibration using standard Python floats.

Symmetric codes span [-Q, Q] with Q = 2**(bits - 1) - 1. Excluding the most
negative signed code (-128 for W8) makes negation and absolute value safe in
the signed storage type. The step is max(abs(x)) / Q, or 1.0 for empty and
all-zero inputs. An explicit max_scale overrides the step even in those cases.
It is a step size, so pass clip / Q for a positive calibrated threshold.
Round x / step with halves away from zero, saturate, and decode as code * step.
The mathematical rule is floor(x + 0.5) for x >= 0 and ceil(x - 0.5) for
x < 0. Comparing the fractional part directly avoids rounding twice near
half steps and preserves large integers exactly.

Each consecutive group, including a short tail, gets its own parameters.
Symmetric groups use zero point 0. For affine groups let U = 2**bits - 1.
The step is (max - min) / U and the zero point is round_half_away(-min / step)
clamped to [0, U]. Round x / step + zero_point, clamp to [0, U], and decode
as (code - zero_point) * step. A constant affine group uses step 1.0, code 0
and zero point -min to recover the constant exactly. Only this exception can
require a fractional zero point. The half-step error bound holds for values
within the representable interval. In a strictly positive or negative group,
clamping the zero point can saturate an endpoint beyond that bound.

Calibration uses the upper half of the absolute-value distribution (50 to
100 percent) for outlier clipping. Interpolate linearly at (n - 1) * p / 100.
SNR in dB is 10 * log10(mean(x**2) / MSE), using power without centering.
Zero noise gives +inf even for silence. Noisy silence gives -inf. Calibration
and error metrics require samples. Quantizing an empty sequence yields no
codes and grouping it yields no parameters. Inputs must be finite. A nonzero
range whose step underflows to zero raises ValueError. Error metrics use
scaled sums so even an unrepresentably large MSE need not spoil the SNR.

Use integer bits in [2, 16] and an integer group_size >= 1. Booleans are
invalid for both. Invalid widths, group sizes, out-of-range percentiles and
empty calibration samples raise ValueError. A nonnumeric percentile such
as a string raises TypeError. Result dataclasses are frozen but their lists
are mutable. Each decoder reads those lists and returns a fresh list.

Quantization, decoding and metrics take O(n) time. Grouping needs O(group_size)
scratch space. Other operations need at most O(n) space. Sorting for calibration
takes O(n log n) time. Inputs are never mutated.

Run directly from the repository root to print parameters, reconstruction
and errors against the original samples. Grouped mode defaults to affine.

    python -B python/cuda_a770/_quant_calib.py --bits 8 --percentile 90 -2 0 1 3 100
    python -B python/cuda_a770/_quant_calib.py --bits 4 --group-size 2 -2 1 3.25
    python -B python/cuda_a770/_quant_calib.py --group-size 3 --symmetric -1 0 1

Run all CPU tests from the repository root. Append -k BoundaryAndStressTests
to run just the boundary and performance checks. The 2.5 second budget covers
both W8 symmetric and grouped W4 affine round trips on 100,000 weights.

    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p "test_quant_calib.py" -v
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class SymQuantResult:
    codes: list[int]
    scale: float
    bits: int


@dataclass(frozen=True)
class GroupQuantResult:
    codes: list[int]
    scales: list[float]
    zero_points: list[int | float]  # Constant affine groups may need -3.25, etc.
    group_size: int
    bits: int


def _finite(x: float) -> float:
    if not math.isfinite(x):
        raise ValueError("expected a finite value")
    return float(x)


def round_half_away(x: float) -> int:
    """Round to the nearest integer, taking exact ties away from zero."""
    fraction, whole = math.modf(_finite(x))
    if fraction >= 0.5:
        return int(whole) + 1
    if fraction <= -0.5:
        return int(whole) - 1
    return int(whole)


def _code_max(bits: int, symmetric: bool) -> int:
    if not isinstance(bits, int) or isinstance(bits, bool) or not 2 <= bits <= 16:
        raise ValueError("bits must be an integer from 2 to 16")
    return (1 << (bits - 1 if symmetric else bits)) - 1


def _code(x: float, lower: int, upper: int) -> int:
    # Saturation commutes with rounding at integer bounds. Check first so
    # even a finite input divided by a tiny step can safely overflow to inf.
    if x <= lower:
        return lower
    if x >= upper:
        return upper
    return round_half_away(x)


def _positive_scale(scale: float) -> float:
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be positive and finite")
    return float(scale)


def _symmetric_codes(
    values: Sequence[float], qmax: int, max_scale: float | None = None
) -> tuple[list[int], float]:
    if max_scale is None:
        peak = max(map(abs, values), default=0.0)
        scale = _positive_scale(peak / qmax) if peak else 1.0
    else:
        scale = _positive_scale(max_scale)
    return [_code(v / scale, -qmax, qmax) for v in values], scale


def quantize_symmetric(
    values: Sequence[float], bits: int = 8, *, max_scale: float | None = None
) -> SymQuantResult:
    """Encode signed symmetric weights with an optional explicit step size."""
    qmax = _code_max(bits, True)
    samples = [_finite(v) for v in values]
    codes, scale = _symmetric_codes(samples, qmax, max_scale)
    return SymQuantResult(codes, scale, bits)


def dequantize_symmetric(res: SymQuantResult) -> list[float]:
    """Recover signed weights in the original units."""
    return [q * res.scale for q in res.codes]


def _affine_codes(
    group: Sequence[float], qmax: int
) -> tuple[list[int], float, int | float]:
    mn, mx = min(group), max(group)
    if mn == mx:
        return [0] * len(group), 1.0, -mn
    span = mx - mn
    if math.isfinite(span):
        scale = _positive_scale(span / qmax)
        scaled = [v / scale for v in group]
    else:
        # The span overflowed. Normalize by its half before multiplying by
        # half the code range, preserving exact half ties for opposite extrema.
        half_span = mx / 2 - mn / 2
        scale = 2 * (half_span / qmax)
        scaled = [(v / half_span) * (qmax / 2) for v in group]
    zp = _code(-min(scaled), 0, qmax)
    return [_code(v + zp, 0, qmax) for v in scaled], scale, zp


def quantize_per_group(
    values: Sequence[float], group_size: int, bits: int = 8, *, symmetric: bool = False
) -> GroupQuantResult:
    """Encode consecutive groups independently, retaining any partial group."""
    if not isinstance(group_size, int) or isinstance(group_size, bool) or group_size < 1:
        raise ValueError("group_size must be a positive integer")
    qmax = _code_max(bits, symmetric)
    codes: list[int] = []
    scales: list[float] = []
    zero_points: list[int | float] = []
    for start in range(0, len(values), group_size):
        group = [_finite(v) for v in values[start : start + group_size]]
        if symmetric:
            group_codes, scale = _symmetric_codes(group, qmax)
            zp = 0
        else:
            group_codes, scale, zp = _affine_codes(group, qmax)
        codes.extend(group_codes)
        scales.append(scale)
        zero_points.append(zp)
    return GroupQuantResult(codes, scales, zero_points, group_size, bits)


def dequantize_per_group(res: GroupQuantResult) -> list[float]:
    """Use the parameters belonging to each code, including the final group."""
    values = []
    for i, q in enumerate(res.codes):
        g = i // res.group_size
        values.append((q - res.zero_points[g]) * res.scales[g])
    return values


def calibrate_absmax_clip(values: Sequence[float], percentile: float) -> float:
    """Compute a linearly interpolated percentile of absolute magnitudes."""
    percentile = _finite(percentile)
    if not 50.0 <= percentile <= 100.0:
        raise ValueError("percentile must be between 50 and 100")
    magnitudes = sorted(abs(_finite(v)) for v in values)
    if not magnitudes:
        raise ValueError("calibration requires at least one sample")
    last = len(magnitudes) - 1
    rank = last * (percentile / 100.0)
    lo = math.floor(rank)
    hi = min(lo + 1, last)
    return magnitudes[lo] + (magnitudes[hi] - magnitudes[lo]) * (rank - lo)


def _power_scale(peak: float) -> tuple[float, int]:
    """Choose a power of two that scales a positive peak into [1, 2)."""
    exponent = math.frexp(peak)[1] - 1
    return math.ldexp(1.0, exponent), exponent


def evaluate_quant_error(
    original: Sequence[float], reconstructed: Sequence[float]
) -> dict[str, float]:
    """Measure error and signal-to-noise ratio for equal, nonempty sequences."""
    n = len(original)
    if n != len(reconstructed) or not n:
        raise ValueError("expected two nonempty sequences of equal length")
    signal = [_finite(x) for x in original]
    errors = [abs(x - _finite(y)) for x, y in zip(signal, reconstructed)]
    max_err = max(errors)
    if max_err == 0:
        return {"mse": 0.0, "mae": 0.0, "max_abs_err": 0.0, "snr_db": math.inf}

    # Even the subtraction can overflow for opposite finite extremes.
    error_peak = max_err
    factor = 1.0
    if math.isinf(max_err):
        errors = [abs(x / 2 - y / 2) for x, y in zip(signal, reconstructed)]
        error_peak = max(errors)
        factor = 2.0

    # Divide by a power of two to avoid rounding the significands. The
    # largest scaled error is in [1, 2), so both sums fit before averaging.
    unit, noise_exp = _power_scale(error_peak)
    mae = math.fsum(e / unit for e in errors) / n * unit * factor
    noise_power = math.fsum((e / unit) ** 2 for e in errors) / n
    mse = noise_power * unit * unit * factor * factor

    peak = max(map(abs, signal))
    if peak == 0:
        snr_db = -math.inf
    else:
        # Subtract the integer exponents before taking logs so equal powers
        # give exactly 0 dB, even near the limits of the float range.
        signal_unit, signal_exp = _power_scale(peak)
        signal_power = math.fsum((x / signal_unit) ** 2 for x in signal) / n
        snr_db = 10 * math.log10(signal_power / noise_power)
        snr_db += 20 * ((signal_exp - noise_exp) * math.log10(2) - math.log10(factor))
    return {"mse": mse, "mae": mae, "max_abs_err": max_err, "snr_db": snr_db}


def _main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Quantize and evaluate weight samples.")
    parser.add_argument("values", nargs="+", type=float)
    parser.add_argument("--bits", type=int, default=8)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--percentile", type=float, help="clip magnitudes at this percentile")
    mode.add_argument("--group-size", type=int, help="quantize consecutive groups")
    parser.add_argument("--symmetric", action="store_true", help="use signed groups")
    args = parser.parse_args()
    try:
        if args.group_size is not None:
            result = quantize_per_group(
                args.values, args.group_size, args.bits, symmetric=args.symmetric
            )
            restored = dequantize_per_group(result)
        else:
            values = args.values
            if args.percentile is not None:
                clip = calibrate_absmax_clip(values, args.percentile)
                # Explicit clipping also handles a zero percentile threshold.
                values = [max(-clip, min(clip, v)) for v in values]
            result = quantize_symmetric(values, args.bits)
            restored = dequantize_symmetric(result)
        metrics = evaluate_quant_error(args.values, restored)
    except ValueError as exc:
        parser.error(str(exc))
    print(result)
    print(restored)
    print(metrics)


if __name__ == "__main__":
    _main()
