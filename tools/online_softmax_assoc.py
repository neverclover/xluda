"""CPU reference for online softmax over disjoint key blocks, one query/head at a time.

For scores s_i and D-dimensional values v_i, put m = max(s_i) and
w_i = base ** (s_i - m). A state is a dict with four fields

    {"m": m, "l": sum(w_i), "acc": sum(w_i * v_i), "dim": D}.

The vector sum is componentwise. EMPTY has m=None, l=0 and D zero
accumulators. A masked float score (-inf) contributes nothing. An empty
or fully masked block produces EMPTY, without subtracting two infinities.
Float operations also accept zero mass with a zero vector as empty and
canonicalize it on merge. Empty output is a zero vector and LSE is -inf.

For two nonempty states choose M = max(m_a, m_b) and add the two (l, acc)
pairs after multiplying each by base ** (m - M). To see why any order and
grouping work, represent a state by (m, base ** m * l, base ** m * acc).
Merge takes the maximum of the first entries and adds the other entries.
These operations are associative and commutative, and the representation
is invertible by dividing the sums by base ** m. EMPTY contributes zero
sums and no maximum. Thus every reduction of a partition gives the same
state in exact arithmetic, including repeated maxima and empty blocks.

The exact model uses base 2, integer scores and int or Fraction values.
All weights and sums are rational. Fractions stay in memory and require
conversion for JSON. finalize_exact returns output, m and l, preserving
the expression m + log2(l) since log2(l) need not be rational.
lse_base2_float approximates this expression for an exact state.
The float model uses exp and natural-log LSE, m + ln(l), with ordinary
rounding error. Scores must be finite or -inf and even masked values
must be finite. Max shifting bounds the weights by one. The unnormalized
sums still need to fit in a float, or accumulation raises OverflowError.
In both models D is a positive int supplied explicitly.

python/cuda_a770/shims/flashinfer_shim.py merge_state takes two pairs
(v, s) of normalized vectors [..., H, D] and base-2 LSEs [..., H].
It returns the same shapes, v in the first vector's dtype and s in
float32. For each head use v = acc / l and s = lse_base2_float(exact_state)
or s = lse_ln(float_state) / ln(2). Equivalent logits in the exp model
are the base-2 scores multiplied by ln(2). With finite vectors the shim
also returns zeros and -inf when both LSEs are -inf.

Example usage
    >>> a = partial_state_exact([0], [[1, 2]], dim=2)
    >>> b = partial_state_exact([1], [[4, 5]], dim=2)
    >>> finalize_exact(merge_exact(a, b))["output"]
    [Fraction(3, 1), Fraction(4, 1)]
    >>> pages = [partial_state_float([0.0, -math.inf], [[5], [9]], 1)]
    >>> finalize_float(tree_merge(pages, 1, exact=False))
    ([5.0], 0.0)
    >>> logits = [0.0, math.log(2.0)]
    >>> natural = partial_state_float(logits, [[1, 2], [4, 5]], dim=2)
    >>> base2 = lse_base2_float(merge_exact(a, b))
    >>> math.isclose(lse_ln(natural), base2 * math.log(2.0), abs_tol=1e-12, rel_tol=0)
    True

Run the examples and the CPU suite from the worktree root

    python -B -X utf8 -m doctest tools/online_softmax_assoc.py
    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p "test_online_softmax_assoc.py" -v

Append -k BoundaryAndStressTests to the unittest command for the 500
random exact triples, empty identities, LSE conversions and score extremes.
"""

import math
from collections.abc import Sequence
from fractions import Fraction


def _check_options(dim: int, exact: bool) -> None:
    if type(dim) is not int or dim < 1:
        raise ValueError("dim must be a positive integer")
    if type(exact) is not bool:
        raise ValueError("exact must be a bool")


def empty_state(dim: int, *, exact: bool = False) -> dict:
    """Return a fresh identity of the requested dimension and numeric type."""
    _check_options(dim, exact)
    zero = Fraction(0) if exact else 0.0
    return {"m": None, "l": zero, "acc": [zero] * dim, "dim": dim}


def _finite(x) -> bool:
    if type(x) not in (int, float):
        return False
    try:
        return math.isfinite(x)
    except OverflowError:  # An integer outside the float range.
        return False


def _valid_component(x, exact: bool) -> bool:
    return type(x) in (int, Fraction) if exact else _finite(x)


def _valid_score(x, exact: bool) -> bool:
    if exact:
        return type(x) is int
    return _finite(x) or (type(x) is float and x == -math.inf)


def _check_inputs(scores: list, values: list, dim: int, *, exact: bool) -> None:
    _check_options(dim, exact)
    if not isinstance(scores, list) or not isinstance(values, list) or len(scores) != len(values):
        raise ValueError("scores and values must be lists of equal length")
    if not all(_valid_score(s, exact) for s in scores):
        raise ValueError("expected integer scores" if exact else "expected finite scores or -inf")
    for row in values:
        if not isinstance(row, Sequence) or len(row) != dim:
            raise ValueError("each value row must have length dim")
        if not all(_valid_component(x, exact) for x in row):
            raise ValueError("expected int or Fraction values" if exact else "expected finite values")


def _weight(score, maximum, *, exact: bool):
    if exact:
        return Fraction(1, 1 << (maximum - score))
    if score == -math.inf:
        return 0.0
    # Mixed subtraction rounds the int first, which can turn a unit gap
    # into zero or two near 2**53. Subtract integral scores as integers.
    if type(score) is not type(maximum):
        floating = score if type(score) is float else maximum
        if floating.is_integer():
            score, maximum = int(score), int(maximum)
    # A negative gap beyond float range has zero float weight.
    shift = score - maximum
    return math.exp(shift) if _finite(shift) else 0.0


def partial_state_exact(scores: list[int], values: list, dim: int) -> dict:
    """Accumulate base-2 weights without any floating-point intermediate."""
    _check_inputs(scores, values, dim, exact=True)
    if not scores:
        return empty_state(dim, exact=True)
    m = max(scores)
    weights = [_weight(s, m, exact=True) for s in scores]
    acc = [sum(w * Fraction(row[j]) for w, row in zip(weights, values)) for j in range(dim)]
    return {"m": m, "l": sum(weights), "acc": acc, "dim": dim}


def partial_state_float(scores: list[float], values: list[list[float]], dim: int) -> dict:
    """Accumulate max-shifted natural exponentials, allowing -inf masks."""
    _check_inputs(scores, values, dim, exact=False)
    m = max(scores, default=-math.inf)
    if m == -math.inf:
        return empty_state(dim)
    weights = [_weight(s, m, exact=False) for s in scores]
    acc = [math.fsum(w * row[j] for w, row in zip(weights, values)) for j in range(dim)]
    return {"m": m, "l": math.fsum(weights), "acc": acc, "dim": dim}


def validate_state(st: dict, *, exact: bool) -> list[str]:
    """Report structural and numeric errors without formatting input data."""
    if type(exact) is not bool:
        return ["exact must be a bool"]
    if type(st) is not dict or st.keys() != {"dim", "m", "l", "acc"}:
        return ["state must be a dict with fields dim, m, l and acc"]
    dim, m, mass, acc = st["dim"], st["m"], st["l"], st["acc"]
    errors = []
    if type(dim) is not int or dim < 1:
        errors.append("dim must be a positive integer")
    if type(acc) is not list or type(dim) is not int or len(acc) != dim:
        errors.append("acc must be a list of length dim")
    elif not all(_valid_component(x, exact) for x in acc):
        errors.append("invalid acc component")
    if not _valid_component(mass, exact):
        errors.append("invalid l")
    if m is not None and not _valid_score(m, exact):
        errors.append("invalid m")
    if errors:
        return errors

    if m is None or (not exact and mass == 0):
        if mass != 0 or any(x != 0 for x in acc):
            errors.append("empty state must have zero l and acc")
    else:
        if mass <= 0:
            errors.append("nonempty state must have positive l")
        if not exact and m == -math.inf:
            errors.append("nonempty state must have finite m")
    return errors


def _require_state(st: dict, *, exact: bool) -> None:
    errors = validate_state(st, exact=exact)
    if errors:
        raise ValueError(", ".join(errors))


def _merge(a: dict, b: dict, *, exact: bool) -> dict:
    _require_state(a, exact=exact)
    _require_state(b, exact=exact)
    dim = a["dim"]
    if dim != b["dim"]:
        raise ValueError("state dimensions must match")
    if a["l"] == 0 or b["l"] == 0:
        other = b if a["l"] == 0 else a
        if other["l"] == 0:
            return empty_state(dim, exact=exact)
        number = Fraction if exact else float
        return {
            "m": other["m"],
            "l": number(other["l"]),
            "acc": [number(x) for x in other["acc"]],
            "dim": dim,
        }

    m = max(a["m"], b["m"])
    sa = _weight(a["m"], m, exact=exact)
    sb = _weight(b["m"], m, exact=exact)
    mass = a["l"] * sa + b["l"] * sb
    acc = [x * sa + y * sb for x, y in zip(a["acc"], b["acc"])]
    # Float addition silently overflows, unlike fsum in partial_state_float.
    if not exact and (not math.isfinite(mass) or not all(map(math.isfinite, acc))):
        raise OverflowError("merged softmax sums exceed float range")
    return {"m": m, "l": mass, "acc": acc, "dim": dim}


def merge_exact(a: dict, b: dict) -> dict:
    """Merge two base-2 states exactly, leaving both inputs untouched."""
    return _merge(a, b, exact=True)


def merge_float(a: dict, b: dict) -> dict:
    """Merge two natural-exponential states, leaving both inputs untouched."""
    return _merge(a, b, exact=False)


def finalize_exact(st: dict) -> dict:
    """Return a Fraction vector and the exact ingredients of base-2 LSE."""
    _require_state(st, exact=True)
    mass = Fraction(st["l"])
    output = [x / mass for x in st["acc"]] if mass else [Fraction(0)] * st["dim"]
    return {"output": output, "m": st["m"], "l": mass}


def _restore_maximum(maximum, log_mass: float) -> float:
    """Round the sum once when the maximum exceeds binary64 integer precision."""
    if type(maximum) is int and abs(maximum) > (1 << 53):
        numerator, denominator = log_mass.as_integer_ratio()
        return (maximum * denominator + numerator) / denominator
    return maximum + log_mass


def lse_base2_float(st: dict) -> float:
    """Approximate log2 of total weight for an exact base-2 state."""
    _require_state(st, exact=True)
    if st["m"] is None:
        return -math.inf
    return _restore_maximum(st["m"], math.log2(float(st["l"])))


def lse_ln(st: dict) -> float:
    """Return natural-log LSE for a float state."""
    _require_state(st, exact=False)
    if st["l"] == 0:
        return -math.inf
    return _restore_maximum(st["m"], math.log(st["l"]))


lse_ln_float = lse_ln


def finalize_float(st: dict) -> tuple[list[float], float]:
    """Return the normalized vector and natural-log LSE."""
    lse = lse_ln(st)
    if st["l"] == 0:
        return [0.0] * st["dim"], lse
    return [x / st["l"] for x in st["acc"]], lse


def merge_many(states: list[dict], dim: int, *, exact: bool) -> dict:
    """Fold states from left to right starting with the identity."""
    result = empty_state(dim, exact=exact)
    merge = merge_exact if exact else merge_float
    for st in states:
        result = merge(result, st)
    return result


def tree_merge(states: list[dict], dim: int, *, exact: bool, pairing: str = "adjacent") -> dict:
    """Reduce adjacent pairs by level, or recursively divide at midpoints."""
    identity = empty_state(dim, exact=exact)
    if pairing not in ("adjacent", "divide"):
        raise ValueError("pairing must be adjacent or divide")
    if not states:
        return identity
    merge = merge_exact if exact else merge_float

    def divide(lo, hi):
        if hi - lo == 1:
            return states[lo]
        mid = (lo + hi) // 2
        return merge(divide(lo, mid), divide(mid, hi))

    if pairing == "divide":
        result = divide(0, len(states))
    else:
        level = states
        while len(level) > 1:
            pairs = [merge(level[i], level[i + 1]) for i in range(0, len(level) - 1, 2)]
            if len(level) % 2:
                pairs.append(level[-1])
            level = pairs
        result = level[0]
    # Enforce the requested dim and give even a singleton its own accumulator.
    return merge(identity, result)
