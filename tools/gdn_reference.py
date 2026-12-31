"""Single-head scalar Gated Delta Rule oracle for ROADMAP.md Track 2C.

Use this CPU reference to check an ESIMD kernel against the recurrence in
python/cuda_a770/shims/ssm_shim.py. All arithmetic uses Python floats.
S has shape [D_k, D_v] in row-major list storage. Row i is a key coordinate
and column j is a value coordinate. q and k have length D_k, v and o have
length D_v. Supply already scaled q and, if desired, normalized k. The
retention factor decay corresponds to exp(g) in the shim and is used as is.

Each step first decays the old state, then corrects its prediction and
reads the updated state.

    S_bar = decay * S
    err   = v - S_bar^T k
    S_new = S_bar + beta * outer(k, err)
    o     = S_new^T q

In coordinates, with i in range(D_k) and j in range(D_v),

    S_bar[i][j] = decay * S[i][j]
    err[j]      = v[j] - sum_i k[i] * S_bar[i][j]
    S_new[i][j] = S_bar[i][j] + beta * k[i] * err[j]
    o[j]        = sum_i q[i] * S_new[i][j]

Public API
    zeros_state(d_k, d_v) -> independent zero rows.
    step_gdr(state, q, k, v, decay, beta, *, allow_unbounded_decay=False)
        -> (new_state, out). All inputs are left unchanged.
    run_sequence(seq_len, d_k, d_v, inputs, s0=None)
        -> dict with final_state, outputs and states_trace. The trace holds
        one independent post-update snapshot per step. Each inputs[t] is a
        dict with q, k, v, decay and beta. seq_len must equal len(inputs).
    run_chunked_gdr(inputs, d_k, d_v, chunk_size, s0=None)
        -> dict with final_state, concatenated outputs, chunk_count and
        chunk_size. Each chunk starts from the previous chunk's final state.
        Both runners start from a copy of s0 or zeros. Empty inputs give
        that initial state, no outputs and zero steps or chunks.

Dimensions and chunk_size are positive integers, seq_len is a nonnegative
integer. Vectors and matrix rows are lists of finite ints or floats. Booleans
are excluded from all numeric fields. Both gates lie in [0, 1]. Setting
allow_unbounded_decay=True permits any finite decay, including negative
values, for extrapolation. Invalid inputs, including missing keys, raise
ValueError. If a later step fails validation, the caller's s0 stays unchanged.

Example with a final chunk of one step

    >>> step = dict(q=[1], k=[1], v=[4], decay=1.0, beta=0.5)
    >>> inputs = [step] * 3
    >>> ref = run_sequence(3, 1, 1, inputs)
    >>> ref["outputs"]
    [[2.0], [3.0], [3.5]]
    >>> chunks = run_chunked_gdr(inputs, 1, 1, chunk_size=2)
    >>> chunks["chunk_count"], chunks["final_state"]
    (2, [[3.5]])
    >>> chunks["outputs"] == ref["outputs"]
    True

With zero initial state, scaling all v vectors by c scales every output
and the final state by c. To preserve this property with nonzero s0, scale
s0 by c as well. For a unit key, the squared Frobenius norm satisfies
    ||S_new||_F^2 <= decay^2 ||S||_F^2 + beta ||v||_2^2.

Run the example and the full CPU suite from the repository root.
    python -B -m doctest tools/gdn_reference.py
    python -B -m unittest discover -s tests/runtime_reliability -p "test_gdn_reference.py" -v

Append -k SequencePropertyTests to the unittest command to check value
scaling, the 200-step norm bound, 37-step chunk and prefix agreement,
and preservation of s0 on a late input error.
"""

import math


def _check_int(value: int, name: str, minimum: int = 1) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be an int or float, excluding bool")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} exceeds the finite float range") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _vector(values: list[float], length: int, name: str) -> list[float]:
    if not isinstance(values, list) or len(values) != length:
        raise ValueError(f"{name} must be a list of length {length}")
    return [_finite(value, f"{name}[{i}]") for i, value in enumerate(values)]


def _copy_state(state: list[list[float]], name: str) -> list[list[float]]:
    if not isinstance(state, list) or not state:
        raise ValueError(f"{name} must be a nonempty list of rows")
    if not isinstance(state[0], list) or not state[0]:
        raise ValueError(f"{name}[0] must be a nonempty list")
    width = len(state[0])
    return [_vector(row, width, f"{name}[{i}]") for i, row in enumerate(state)]


def zeros_state(d_k: int, d_v: int) -> list[list[float]]:
    """Return a fresh D_k by D_v zero matrix."""
    _check_int(d_k, "d_k")
    _check_int(d_v, "d_v")
    return [[0.0] * d_v for _ in range(d_k)]


def _initial_state(
    d_k: int, d_v: int, s0: list[list[float]] | None
) -> list[list[float]]:
    if s0 is None:
        return zeros_state(d_k, d_v)
    _check_int(d_k, "d_k")
    _check_int(d_v, "d_v")
    state = _copy_state(s0, "s0")
    if len(state) != d_k or len(state[0]) != d_v:
        raise ValueError(f"s0 must have shape [{d_k}, {d_v}]")
    return state


def _read(state: list[list[float]], x: list[float]) -> list[float]:
    """Compute state^T x by accumulating one key row at a time."""
    result = [0.0] * len(state[0])
    for i, row in enumerate(state):
        for j, value in enumerate(row):
            result[j] += x[i] * value
    return result


def step_gdr(
    state: list[list[float]],
    q: list[float],
    k: list[float],
    v: list[float],
    decay: float,
    beta: float,
    *,
    allow_unbounded_decay: bool = False,
) -> tuple[list[list[float]], list[float]]:
    """Apply one decay and delta correction, then read with q."""
    new_state = _copy_state(state, "state")
    d_k, d_v = len(new_state), len(new_state[0])
    q = _vector(q, d_k, "q")
    k = _vector(k, d_k, "k")
    v = _vector(v, d_v, "v")
    decay = _finite(decay, "decay")
    beta = _finite(beta, "beta")
    if not isinstance(allow_unbounded_decay, bool):
        raise ValueError("allow_unbounded_decay must be a bool")
    if not allow_unbounded_decay and not 0.0 <= decay <= 1.0:
        raise ValueError("decay must be in [0, 1]")
    if not 0.0 <= beta <= 1.0:
        raise ValueError("beta must be in [0, 1]")

    # The private copy holds S_bar until the full prediction is available.
    for row in new_state:
        for j in range(d_v):
            row[j] *= decay

    if beta != 0.0:
        prediction = _read(new_state, k)
        err = [v[j] - prediction[j] for j in range(d_v)]
        for i, row in enumerate(new_state):
            for j in range(d_v):
                row[j] += beta * k[i] * err[j]

    return new_state, _read(new_state, q)


def run_sequence(
    seq_len: int,
    d_k: int,
    d_v: int,
    inputs: list[dict],
    s0: list[list[float]] | None = None,
) -> dict:
    """Return outputs, post-update snapshots and a separate final state."""
    _check_int(seq_len, "seq_len", minimum=0)
    if not isinstance(inputs, list) or len(inputs) != seq_len:
        raise ValueError("inputs must be a list of length seq_len")
    state = _initial_state(d_k, d_v, s0)
    outputs = []
    states_trace = []
    for t, item in enumerate(inputs):
        if not isinstance(item, dict):
            raise ValueError(f"inputs[{t}] must be a dict")
        for field in ("q", "k", "v", "decay", "beta"):
            if field not in item:
                raise ValueError(f"inputs[{t}] is missing {field!r}")
        state, out = step_gdr(
            state, item["q"], item["k"], item["v"], item["decay"], item["beta"]
        )
        outputs.append(out)
        # step_gdr allocates a fresh state each time. Only the final snapshot
        # would otherwise share storage with the returned final_state.
        states_trace.append(state)

    return {
        "final_state": [row[:] for row in state],
        "outputs": outputs,
        "states_trace": states_trace,
    }


def run_chunked_gdr(
    inputs: list[dict],
    d_k: int,
    d_v: int,
    chunk_size: int,
    s0: list[list[float]] | None = None,
) -> dict:
    """Run consecutive chunks, carrying only the final state across boundaries."""
    _check_int(chunk_size, "chunk_size")
    if not isinstance(inputs, list):
        raise ValueError("inputs must be a list")
    state = _initial_state(d_k, d_v, s0)
    outputs = []
    chunk_count = 0
    for start in range(0, len(inputs), chunk_size):
        chunk = inputs[start : start + chunk_size]
        result = run_sequence(len(chunk), d_k, d_v, chunk, s0=state)
        state = result["final_state"]
        outputs.extend(result["outputs"])
        chunk_count += 1
    return {
        "final_state": state,
        "outputs": outputs,
        "chunk_count": chunk_count,
        "chunk_size": chunk_size,
    }
