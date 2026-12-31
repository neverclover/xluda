"""CPU reference schedules for ROADMAP Track 2E (diffusion fusion) and Phase 4 AIGC.

Use these functions to check UNet/DiT step sizes and timestep embeddings without
loading a GPU runtime. For 100 model evaluations, keep the terminal zero for
Euler integration and exclude it from timestep mapping and log interpolation.

    grid = karras_sigmas(100)
    dt = euler_steps(grid)
    indices = sigmas_to_timesteps(grid[:-1])
    levels = interpolate_log_sigmas(grid[:-1], 50)
    assert len(dt) == len(indices) == 100
    assert math.isclose(math.fsum(dt), grid[-1] - grid[0], rel_tol=0, abs_tol=1e-12)

Public API
    validate_positive_int(n, name="n") returns a positive integer unchanged.
    karras_sigmas(num_steps, sigma_min=0.0292, sigma_max=14.61, rho=7.0,
                  include_terminal_zero=True) returns num_steps positive EDM
        levels and, by default, a final zero (length num_steps + 1).
    interpolate_log_sigmas(sigmas, num_steps) resamples a strictly decreasing
        positive grid in log space. Matching source indices are copied exactly,
        so resampling to the same length preserves every level.
    flow_shift_timesteps(num_steps, shift=1.0) returns num_steps shifted
        sigma fractions in (0, 1], starting at 1, with no terminal zero.
    sigmas_to_timesteps(sigmas, num_train_timesteps=1000, sigma_max_for_norm=None)
        normalizes by the supplied maximum (None or zero uses the sample maximum),
        rounds to nearest (ties to even), and clips to [0, num_train_timesteps - 1].
    euler_steps(sigmas) returns len(sigmas) - 1 signed forward differences for
        a non-increasing grid, including any step to zero.

Counts must be positive integers (bool excluded). A one-step schedule keeps
only the start level before any optional zero. All real inputs must be finite.
Only include_terminal_zero accepts a boolean.
Invalid counts, ranges, lengths and ordering raise ValueError. Wrong types for
real values, sequences or flags raise TypeError.

Run all CPU tests from the repository root with
    python -B -m unittest discover -s tests/runtime_reliability -p "test_diffusion_sigmas.py" -v

Append -k DiffusionSigmaStressTests to run just the boundary and stress tests.
The 50 ms limit measures one call generating 1,000 shifted levels, excluding
module loading and result checks.
"""

import math
from collections.abc import Sequence
from itertools import pairwise


def validate_positive_int(n, name: str = "n") -> int:
    """Return n if it is an integer of at least one, excluding booleans."""
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise ValueError(f"{name} must be a positive integer")
    return n


def _finite_float(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is outside the finite float range") from exc
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def _positive_float(value: float, name: str) -> float:
    value = _finite_float(value, name)
    if value <= 0.0:
        raise ValueError(f"{name} must be positive")
    return value


def _finite_sigmas(sigmas: Sequence[float]) -> list[float]:
    if not isinstance(sigmas, Sequence) or isinstance(sigmas, (str, bytes, bytearray)):
        raise TypeError("sigmas must be a sequence of real numbers")
    return [_finite_float(s, f"sigmas[{i}]") for i, s in enumerate(sigmas)]


def karras_sigmas(
    num_steps: int,
    sigma_min: float = 0.0292,
    sigma_max: float = 14.61,
    rho: float = 7.0,
    include_terminal_zero: bool = True,
) -> list[float]:
    """Return the Karras et al. (2022) EDM grid, length num_steps + 1 by default.

    With a = sigma_max**(1/rho), b = sigma_min**(1/rho), the level at
    u = i / max(1, num_steps - 1) is (a + u * (b - a))**rho. One step
    starts at sigma_max. Disable include_terminal_zero for just the num_steps
    positive levels. The bounds must satisfy 0 < sigma_min < sigma_max.
    """
    validate_positive_int(num_steps, "num_steps")
    sigma_min = _positive_float(sigma_min, "sigma_min")
    sigma_max = _positive_float(sigma_max, "sigma_max")
    rho = _positive_float(rho, "rho")
    if sigma_min >= sigma_max:
        raise ValueError("sigma_min must be less than sigma_max")
    if not isinstance(include_terminal_zero, bool):
        raise TypeError("include_terminal_zero must be a bool")

    # Factor out a before taking the power. Computing b/a - 1 with expm1
    # avoids overflowing the roots for small rho or losing their gap for large rho.
    log_max = math.log(sigma_max)
    root_delta = math.expm1((math.log(sigma_min) - log_max) / rho)
    levels = [sigma_max]
    for i in range(1, num_steps - 1):
        u = i / (num_steps - 1)
        if rho == 1.0:
            level = sigma_max + u * (sigma_min - sigma_max)
        else:
            level = math.exp(log_max + rho * math.log1p(u * root_delta))
        levels.append(min(sigma_max, max(sigma_min, level)))
    if num_steps > 1:
        levels.append(sigma_min)
    if include_terminal_zero:
        levels.append(0.0)
    return levels


def interpolate_log_sigmas(sigmas: Sequence[float], num_steps: int) -> list[float]:
    """Interpolate num_steps levels at uniform fractional reference indices.

    Require at least two strictly decreasing positive levels. Preserve the
    endpoints exactly by copying samples at integer indices. A single step
    returns just the first sample.
    """
    validate_positive_int(num_steps, "num_steps")
    values = _finite_sigmas(sigmas)
    if len(values) < 2:
        raise ValueError("log interpolation requires at least two sigmas")
    if any(s <= 0.0 for s in values):
        raise ValueError("log interpolation requires positive sigmas")
    if any(a <= b for a, b in pairwise(values)):
        raise ValueError("sigmas must be strictly decreasing for log interpolation")

    logs = [math.log(s) for s in values]
    intervals = max(1, num_steps - 1)
    result = []
    for j in range(num_steps):
        # Split the rational position before rounding so exact grid points
        # never pass through a lossy log/exp round trip.
        i, remainder = divmod(j * (len(values) - 1), intervals)
        if remainder == 0:
            result.append(values[i])
        else:
            frac = remainder / intervals
            # Equivalent to (1 - frac) * log_i + frac * log_next, but
            # the nonpositive increment cannot round above log_i.
            log_val = logs[i] + frac * (logs[i + 1] - logs[i])
            # Roundoff in log/exp can cross nearly coincident sample bounds.
            result.append(min(values[i], max(values[i + 1], math.exp(log_val))))
    return result


def flow_shift_timesteps(num_steps: int, shift: float = 1.0) -> list[float]:
    """Return shifted flow-matching sigmas for u from 1 down to 1/num_steps.

    sigma = shift * u / (1 + (shift - 1) * u). For shift=1 this is u.
    Dividing by u gives shift / (shift + j / (num_steps - j)), avoiding
    cancellation at u=1 and premature underflow of shift * u. A level too
    small to represent as a positive float raises ValueError.
    """
    validate_positive_int(num_steps, "num_steps")
    shift = _positive_float(shift, "shift")
    if shift == 1.0:
        return [(num_steps - j) / num_steps for j in range(num_steps)]
    result = []
    for j in range(num_steps):
        sigma = shift / (shift + j / (num_steps - j))
        if sigma == 0.0:
            raise ValueError("shift is too small to represent every sigma as a positive float")
        result.append(sigma)
    return result


def sigmas_to_timesteps(
    sigmas: Sequence[float],
    num_train_timesteps: int = 1000,
    sigma_max_for_norm: float | None = None,
) -> list[int]:
    """Round sigma / maximum * num_train_timesteps and clip to valid indices.

    Empty input returns [] after argument validation. None or zero selects
    the sample maximum. The chosen maximum must be positive. Samples outside
    [0, maximum] saturate.
    """
    validate_positive_int(num_train_timesteps, "num_train_timesteps")
    if sigma_max_for_norm is not None:
        sigma_max_for_norm = _finite_float(sigma_max_for_norm, "sigma_max_for_norm")
        if sigma_max_for_norm < 0.0:
            raise ValueError("sigma_max_for_norm must be non-negative")
    values = _finite_sigmas(sigmas)
    if not values:
        return []
    scale = sigma_max_for_norm or _positive_float(max(values), "inferred maximum sigma")
    last = num_train_timesteps - 1
    result = []
    for s in values:
        # Saturate before division as well, since s / scale can overflow.
        if s <= 0.0:
            result.append(0)
        elif s >= scale:
            result.append(last)
        else:
            result.append(min(round(s / scale * num_train_timesteps), last))
    return result


def euler_steps(sigmas: Sequence[float]) -> list[float]:
    """Return signed dt = sigma_next - sigma_cur for x_next = x + dt * model_out.

    In decreasing timestep notation, x_{t-1} = x_t + (sigma_{t-1} - sigma_t) * d.
    A drop in noise gives dt < 0, so for model_out = noise epsilon the update
    is x - abs(dt) * epsilon. Equal levels give dt = 0. A final step from s > 0
    to zero gives dt = -s.
    """
    values = _finite_sigmas(sigmas)
    if len(values) < 2:
        raise ValueError("Euler steps require at least two sigmas")
    steps = []
    for current, following in pairwise(values):
        if following > current:
            raise ValueError("sigmas must be non-increasing for Euler steps")
        steps.append(following - current)
    return steps
