"""FP64 nested-list oracle for the recurrent Gated Delta Rule.

This module mirrors ``_gdr_prep_inputs`` and ``_recurrent_gdr_single`` in the
CUDA shim without importing a tensor library.  Inputs are regular nested Python
lists.  The recurrence stores ``S`` as ``[K][V]`` and performs, for every step,
``S *= exp(g)``, ``v_pred = k @ S``, ``u = beta * (v - v_pred)``,
``S += outer(k, u)``, and ``out = q @ S``.  Python ``float`` arithmetic is used
throughout.  When L2 normalization is requested, each original input row is
squared before conversion and its sum is accumulated with ``math.fsum``.  Only
``q`` is multiplied by ``scale`` after normalization, matching the shim.

``recurrent_gdr_fp64`` accepts time-first ``[B][T][H][D]`` lists by default and
head-first ``[B][H][T][D]`` lists with ``head_first=True``.  The returned output
uses the same layout and has value-head count ``Hv``.  ``initial_state`` is
always head-first ``[B][Hv][K][V]`` and is copied before use.  For a completely
empty time-first sequence, nested lists cannot encode the absent head and
feature dimensions.  The no-state form therefore uses one head and one feature
coordinate, while an ``initial_state`` supplies those dimensions exactly.

Run the focused test module from the repository root with
``python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p
"test_gdr_fp64_reference.py" -v``.  The tests cover hand calculations, both
layouts, empty sequences, GQA mapping, L2 normalization, and FP64-sensitive
updates.
"""

from __future__ import annotations

import math


def _as_float(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must contain only int or float values")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must contain finite values")
    return number


def _rectangular_shape(value, rank, name):
    """Validate a list tree and return dimensions, using None for empty tails."""
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a list with rank {rank}")
    if rank == 1:
        for index, item in enumerate(value):
            _as_float(item, f"{name}[{index}]")
        return (len(value),)
    if not value:
        return (0,) + (None,) * (rank - 1)
    first = _rectangular_shape(value[0], rank - 1, f"{name}[0]")
    for index in range(1, len(value)):
        current = _rectangular_shape(value[index], rank - 1, f"{name}[{index}]")
        if len(current) != len(first):
            raise ValueError(f"{name} is ragged")
        for axis, (left, right) in enumerate(zip(first, current), start=1):
            if left is not None and right is not None and left != right:
                raise ValueError(f"{name} is ragged at axis {axis}")
            if first[axis - 1] is None and right is not None:
                first = first[: axis - 1] + (right,) + first[axis:]
    return (len(value),) + first


def _known_dimension(shape, axis, name, minimum=1):
    value = shape[axis]
    if value is None or value < minimum:
        raise ValueError(f"{name} has an invalid dimension at axis {axis}")
    return value


def _convert_vector(row, name, *, normalize=False, scale=1.0, l2_eps=1e-6):
    values = [_as_float(item, f"{name}[{index}]") for index, item in enumerate(row)]
    if normalize:
        # Sum squares from the original row values, then use the precise fsum.
        square_sum = math.fsum(item * item for item in row)
        denominator = math.sqrt(square_sum + l2_eps)
        values = [item / denominator for item in values]
    if scale != 1.0:
        values = [item * scale for item in values]
    return values


def _copy_state(initial_state, batch, heads, kdim, vdim):
    shape = _rectangular_shape(initial_state, 4, "initial_state")
    expected = (batch, heads, kdim, vdim)
    if shape != expected:
        raise ValueError(
            f"initial_state must have shape [{batch}][{heads}][{kdim}][{vdim}]"
        )
    return [
        [
            [
                [_as_float(value, f"initial_state[{b}][{h}][{k}][{v}]") for v, value in enumerate(row)]
                for k, row in enumerate(head)
            ]
            for h, head in enumerate(batch_state)
        ]
        for b, batch_state in enumerate(initial_state)
    ]


def _zero_state(batch, heads, kdim, vdim):
    return [
        [[[0.0 for _ in range(vdim)] for _ in range(kdim)] for _ in range(heads)]
        for _ in range(batch)
    ]


def _get_row(data, head_first, b, h, t):
    return data[b][h][t] if head_first else data[b][t][h]


def _get_gate(data, head_first, b, h, t):
    return data[b][h][t] if head_first else data[b][t][h]


def recurrent_gdr_fp64(
    q,
    k,
    v,
    g,
    beta,
    *,
    scale=None,
    use_qk_l2norm=False,
    head_first=False,
    initial_state=None,
    output_final_state=False,
    l2_eps=1e-6,
    gqa_repeat=True,
):
    """Run the recurrent Gated Delta Rule using nested Python lists.

    ``q`` and ``k`` have ``Hq`` heads, ``v`` has ``Hv`` heads, and ``g`` and
    ``beta`` have ``Hg`` heads.  With ``gqa_repeat=True`` source heads are
    repeat-interleaved to ``Hv`` output heads.  With it disabled all three head
    counts must be equal.  Shape and numeric errors raise ``ValueError``.
    """
    if not isinstance(head_first, bool):
        raise ValueError("head_first must be a bool")
    if not isinstance(use_qk_l2norm, bool):
        raise ValueError("use_qk_l2norm must be a bool")
    if not isinstance(output_final_state, bool):
        raise ValueError("output_final_state must be a bool")
    if not isinstance(gqa_repeat, bool):
        raise ValueError("gqa_repeat must be a bool")
    eps = _as_float(l2_eps, "l2_eps")
    if eps < 0.0:
        raise ValueError("l2_eps must be nonnegative")

    q_shape = _rectangular_shape(q, 4, "q")
    k_shape = _rectangular_shape(k, 4, "k")
    v_shape = _rectangular_shape(v, 4, "v")
    g_shape = _rectangular_shape(g, 3, "g")
    beta_shape = _rectangular_shape(beta, 3, "beta")
    if q_shape[0] < 1:
        raise ValueError("batch dimension must be >= 1")
    if k_shape[0] != q_shape[0] or v_shape[0] != q_shape[0] or g_shape[0] != q_shape[0] or beta_shape[0] != q_shape[0]:
        raise ValueError("all inputs must have the same batch dimension")

    batch = q_shape[0]
    if head_first:
        hq = _known_dimension(q_shape, 1, "q")
        hv = _known_dimension(v_shape, 1, "v")
        hg = _known_dimension(g_shape, 1, "g")
        t = q_shape[2]
        if t is None:
            t = 0
        if k_shape[1] != hq or v_shape[2] != t or g_shape[2] != t or beta_shape[2] != t:
            raise ValueError("head-first time or head dimensions do not match")
        if k_shape[2] != t or k_shape[1] != hq or beta_shape[1] != hg:
            raise ValueError("head-first input dimensions do not match")
        kdim = q_shape[3]
        if kdim is None:
            kdim = k_shape[3]
        vdim = v_shape[3]
        if kdim is None or v_shape[3] is None or kdim < 1 or vdim is None or vdim < 1:
            # Empty sequences carry no vector row from which to infer K or V.
            kdim = kdim if kdim is not None else None
            vdim = vdim if vdim is not None else None
    else:
        t = q_shape[1]
        if t is None:
            t = 0
        hq = q_shape[2]
        hv = v_shape[2]
        hg = g_shape[2]
        if t > 0:
            hq = _known_dimension(q_shape, 2, "q")
            hv = _known_dimension(v_shape, 2, "v")
            hg = _known_dimension(g_shape, 2, "g")
            kdim = _known_dimension(q_shape, 3, "q")
            vdim = _known_dimension(v_shape, 3, "v")
        else:
            hq = hq if hq is not None and hq >= 1 else None
            hv = hv if hv is not None and hv >= 1 else None
            hg = hg if hg is not None and hg >= 1 else None
            kdim = q_shape[3]
            vdim = v_shape[3]

    state_shape = None
    if initial_state is not None:
        state_shape = _rectangular_shape(initial_state, 4, "initial_state")
        if state_shape[0] != batch:
            raise ValueError("initial_state batch dimension does not match inputs")
        if state_shape[1] is None or state_shape[2] is None or state_shape[3] is None:
            raise ValueError("initial_state dimensions must be nonzero")
        if hv is not None and hv != state_shape[1]:
            raise ValueError("initial_state head dimension does not match v")
        if kdim is not None and kdim != state_shape[2]:
            raise ValueError("initial_state K dimension does not match q")
        if vdim is not None and vdim != state_shape[3]:
            raise ValueError("initial_state V dimension does not match v")
        hv = state_shape[1]
        kdim = state_shape[2]
        vdim = state_shape[3]

    if hq is None:
        hq = hv if hv is not None else 1
    if hv is None:
        hv = 1
    if hg is None:
        hg = hv
    if kdim is None:
        kdim = 1
    if vdim is None:
        vdim = 1
    if min(hq, hv, hg, kdim, vdim) < 1:
        raise ValueError("head and feature dimensions must be >= 1")

    if not head_first:
        if t == 0:
            if q_shape[1] != 0 or k_shape[1] != 0 or v_shape[1] != 0 or g_shape[1] != 0 or beta_shape[1] != 0:
                raise ValueError("time dimensions do not match")
        else:
            if q_shape[1] != t or k_shape[1] != t or v_shape[1] != t or g_shape[1] != t or beta_shape[1] != t:
                raise ValueError("time dimensions do not match")
            if (q_shape[2], q_shape[3]) != (hq, kdim) or (k_shape[2], k_shape[3]) != (hq, kdim):
                raise ValueError("q and k dimensions do not match")
            if (v_shape[2], v_shape[3]) != (hv, vdim):
                raise ValueError("v dimensions do not match")
            if g_shape[2] != hg or beta_shape[2] != hg:
                raise ValueError("gate dimensions do not match")
    else:
        if (q_shape[1], k_shape[1], v_shape[1], g_shape[1], beta_shape[1]) != (hq, hq, hv, hg, hg):
            raise ValueError("head dimensions do not match")
        if q_shape[2] != t or k_shape[2] != t or v_shape[2] != t or g_shape[2] != t or beta_shape[2] != t:
            raise ValueError("time dimensions do not match")
        if t > 0 and ((q_shape[3], k_shape[3]) != (kdim, kdim) or v_shape[3] != vdim):
            raise ValueError("feature dimensions do not match")

    if gqa_repeat:
        if hv % hq != 0:
            raise ValueError("Hv must be divisible by Hq when gqa_repeat=True")
        if hv % hg != 0:
            raise ValueError("Hv must be divisible by Hg when gqa_repeat=True")
    elif not (hq == hv == hg):
        raise ValueError("Hq, Hv, and Hg must match when gqa_repeat=False")

    if scale is None:
        scale_value = kdim ** -0.5
    else:
        scale_value = _as_float(scale, "scale")
    if not math.isfinite(scale_value):
        raise ValueError("scale must be finite")

    if initial_state is None:
        state = _zero_state(batch, hv, kdim, vdim)
    else:
        state = _copy_state(initial_state, batch, hv, kdim, vdim)

    out_head_first = []
    for b in range(batch):
        batch_out = []
        for h_out in range(hv):
            hq_src = h_out // (hv // hq) if gqa_repeat else h_out
            hg_src = h_out // (hv // hg) if gqa_repeat else h_out
            head_out = []
            for time in range(t):
                q_row = _convert_vector(
                    _get_row(q, head_first, b, hq_src, time),
                    f"q[{b}]",
                    normalize=use_qk_l2norm,
                    scale=scale_value,
                    l2_eps=eps,
                )
                k_row = _convert_vector(
                    _get_row(k, head_first, b, hq_src, time),
                    f"k[{b}]",
                    normalize=use_qk_l2norm,
                    scale=1.0,
                    l2_eps=eps,
                )
                v_row = _convert_vector(_get_row(v, head_first, b, h_out, time), f"v[{b}]")
                gate = _as_float(_get_gate(g, head_first, b, hg_src, time), f"g[{b}]")
                beta_value = _as_float(_get_gate(beta, head_first, b, hg_src, time), f"beta[{b}]")
                decay = math.exp(gate)
                current = state[b][h_out]
                for key_index in range(kdim):
                    for value_index in range(vdim):
                        current[key_index][value_index] *= decay
                prediction = [
                    math.fsum(k_row[key_index] * current[key_index][value_index] for key_index in range(kdim))
                    for value_index in range(vdim)
                ]
                update = [beta_value * (v_row[value_index] - prediction[value_index]) for value_index in range(vdim)]
                for key_index in range(kdim):
                    for value_index in range(vdim):
                        current[key_index][value_index] += k_row[key_index] * update[value_index]
                head_out.append([
                    math.fsum(q_row[key_index] * current[key_index][value_index] for key_index in range(kdim))
                    for value_index in range(vdim)
                ])
            batch_out.append(head_out)
        out_head_first.append(batch_out)

    if head_first:
        out = out_head_first
    else:
        out = [
            [
                [
                    [out_head_first[b][h][time][value] for value in range(vdim)]
                    for h in range(hv)
                ]
                for time in range(t)
            ]
            for b in range(batch)
        ]
    final_state = state if output_final_state else None
    return out, final_state
