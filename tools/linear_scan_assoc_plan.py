"""CPU reference for inclusive affine scans and scalar S4 discretization.

An operator (a, b) maps h to a*h + b.  compose(first, second) applies
first, then second.  Prefix t includes op_t, so applying it to h0 gives
h_{t+1}.  Integers and Fractions preserve exact affine arithmetic.  Floating
point results can differ slightly when a scan regroups the operations.

In python/cuda_a770/shims/ssm_shim.py, selective_scan_fn optionally adds
delta_bias and applies softplus to delta (lines 413-417).  With the resulting
dt, lines 436 and 445-448 scan A_bar = exp(dt*A) and B_bar*u = dt*B*u.
The shim thus uses B_bar = dt*B.  Here ssm_scan takes dt directly and
models dh/dt = a*h + u with constant input on each interval.  Its default
ZOH input coefficient is (exp(a*dt) - 1)/a, with limit dt at a = 0.
The optional Euler mode also approximates the state multiplier by 1 + dt*a.

Examples
    >>> ops = [(2, 1), (3, 4)]
    >>> parallel_prefix_hillis_steele(ops)
    [(2, 1), (6, 7)]
    >>> parallel_scan_states(ops, 5)
    [11, 37]
    >>> ssm_scan(0.0, [2, 4], dt=0.5)
    [1.0, 3.0]

For nonuniform time steps, discretize each interval with its own input.
A zero-length interval leaves the state unchanged.

    >>> varying = []
    >>> for dt, u in [(0.25, 2.0), (0.0, -4.0), (0.75, 1.0)]:
    ...     a_bar, b_bar = zoh_discretize(-1.0, dt)
    ...     varying.append((a_bar, b_bar * u))
    >>> states = parallel_scan_states(varying, 0.5)
    >>> states[0] == states[1]
    True

Run the module's CPU tests and examples from the worktree root with

    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p "test_linear_scan_assoc_plan.py" -v
    python -B -X utf8 -m doctest tools/linear_scan_assoc_plan.py
"""

import math
import sys
from fractions import Fraction


_Number = int | float | Fraction
_Op = tuple[_Number, _Number]
_OpInput = _Op | list[_Number]


def _validate_num(value: object) -> _Number:
    if isinstance(value, bool) or not isinstance(value, (int, float, Fraction)):
        raise ValueError("Expected an int, float or Fraction")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Expected a finite number")
    return value


def _validate_op(op: object) -> _Op:
    if not isinstance(op, (tuple, list)) or len(op) != 2:
        raise ValueError("Expected an affine pair in a tuple or list")
    return _validate_num(op[0]), _validate_num(op[1])


def _require_sequence(values: object) -> None:
    if not isinstance(values, (list, tuple)):
        raise ValueError("Expected a list or tuple")


def compose(first: _OpInput, second: _OpInput) -> _Op:
    """Apply first (a1, b1) before second (a2, b2), yielding second(first(x)).

    For example, (2, 1) followed by (3, 4) gives (6, 7) and maps 5 to 37.
    """
    a1, b1 = _validate_op(first)
    a2, b2 = _validate_op(second)
    return a2 * a1, a2 * b1 + b2


def apply_op(op: _OpInput, x: _Number) -> _Number:
    """Evaluate the affine map at x without coercing exact inputs to float."""
    a, b = _validate_op(op)
    return a * _validate_num(x) + b


def sequential_prefix(ops: list) -> list[_Op]:
    """Return inclusive prefixes F_t = compose(F_{t-1}, op_t), F_0 = op_0."""
    _require_sequence(ops)
    prefixes = []
    for op in ops:
        prefixes.append(compose(prefixes[-1], op) if prefixes else _validate_op(op))
    return prefixes


def scan_states(ops: list, h0: _Number) -> list[_Number]:
    """Iterate the recurrence directly, returning h_1 through h_n."""
    _require_sequence(ops)
    h = _validate_num(h0)
    states = []
    for op in ops:
        h = apply_op(op, h)
        states.append(h)
    return states


def parallel_prefix_hillis_steele(ops: list) -> list[_Op]:
    """Model an inclusive Hillis-Steele scan in O(log n) rounds, O(n log n) work."""
    _require_sequence(ops)
    res = [_validate_op(op) for op in ops]
    n = len(res)
    d = 1
    while d < n:
        # old[i] covers up to d operators ending at i.  The adjacent earlier
        # block acts first, and both blocks must come from the same round.
        old = list(res)
        for i in range(d, n):
            res[i] = compose(old[i - d], old[i])
        d *= 2
    return res


def parallel_scan_states(ops: list, h0: _Number) -> list[_Number]:
    """Apply each Hillis-Steele prefix to the same initial state h0."""
    _validate_num(h0)
    return [apply_op(prefix, h0) for prefix in parallel_prefix_hillis_steele(ops)]


def _validate_step(a: float, dt: float) -> tuple[float, float]:
    _validate_num(a)
    if _validate_num(dt) < 0:
        raise ValueError("Time step must be nonnegative")
    return float(a), float(dt)


def zoh_discretize(a: float, dt: float) -> tuple[float, float]:
    """Discretize dh/dt = a*h + b_in with b_in held constant for dt.

    Return (a_bar, b_bar) for h_next = a_bar*h + b_bar*b_in.  The multiplier
    a_bar = exp(a*dt) and the input coefficient b_bar = (exp(a*dt) - 1)/a.
    Use the limit dt for abs(a) <= 1e-12 or when a*dt is subnormal or zero.
    Otherwise expm1 avoids cancellation in the numerator.
    """
    a, dt = _validate_step(a, dt)
    exponent = a * dt
    # A subnormal product can lose significant bits before division by a.
    # Here the relative correction to dt is about (a*dt)/2, below precision.
    if abs(a) <= 1e-12 or abs(exponent) < sys.float_info.min:
        b_bar = dt
    else:
        b_bar = math.expm1(exponent) / a
    return math.exp(exponent), b_bar


def euler_discretize(a: float, dt: float) -> tuple[float, float]:
    """Return the forward Euler coefficients (1 + dt*a, dt)."""
    a, dt = _validate_step(a, dt)
    return 1.0 + dt * a, dt


def ssm_scan(
    a: float, us: list, dt: float, h0: float = 0.0, mode: str = "zoh"
) -> list[float]:
    """Return scalar states after each input using ZOH or forward Euler."""
    if mode == "zoh":
        a_bar, b_bar = zoh_discretize(a, dt)
    elif mode == "euler":
        a_bar, b_bar = euler_discretize(a, dt)
    else:
        raise ValueError("Expected mode 'zoh' or 'euler'")
    _require_sequence(us)
    ops = [(a_bar, b_bar * float(_validate_num(u))) for u in us]
    return scan_states(ops, h0)
