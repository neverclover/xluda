"""CPU reference for MoE dispatch, tiled grouped GEMM and weighted reduction.

From the repository root, pass the router's chosen expert IDs and weights
directly to the planner.

    from tools.moe_scatter_reduce_plan import (
        build_scatter_index_maps, plan_expert_dispatch, verify_plan_invariants,
    )

    plan = plan_expert_dispatch([[2, 0], [0]], [[0.5, 0.25], [1.0]], 3,
                                capacity=1, tile_m=2)
    assert verify_plan_invariants(plan) == []
    maps = build_scatter_index_maps(plan)
    assert maps["gather_padded_input_rows"] == [0, -1, 0, -1]
    assert maps["scatter_add_weights"] == [0.25, 0.5]

Run the full CPU suite from the repository root with Python 3.13.

    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p "test_moe_scatter_reduce_plan.py" -v

Append -k DispatchBoundaryTests to run only the stress and boundary tests.

The planner performs no routing, top-k selection or weight normalization.
Token t has one slot j per choice, with distinct experts within that token.
All indices start at zero. Ascending (expert, token, slot) order determines
both the audit order and which choices survive. Each expert independently
keeps its first capacity choices, or all of them when capacity is None.
Only kept choices occupy GEMM rows. Weights are applied once, on reduction.
Invalid inputs raise ValueError, including non-finite weights and kept
weight totals outside the float range.

plan_expert_dispatch returns a dict with these fields

* num_tokens, num_experts, k_flat_total, num_kept, num_dropped count tokens,
  experts, all choices, accepted choices and rejected choices, respectively.
* sorted_assignments lists every choice. Each dict has index (global audit
  index), expert, token, slot, weight (float), kept (bool) and grouped_pos
  (compact row for a kept choice, None for a drop).
* grouped_positions lists the kept choices in audit order. Each dict has
  index (compact row), expert, token, slot and weight.
* expert_offsets and padded_expert_offsets are E+1 prefix sums starting at
  zero. Expert e occupies [offsets[e], offsets[e+1]) in each layout. Its
  compact length c becomes c + (-c % tile_m) rows, with real rows first.
  padded_num_rows is the last padded offset.
* padded_row_to_grouped maps each padded row to its compact index or -1 for
  padding. grouped_row_to_padded maps each compact index back to its row.
* token_combine_map contains one dict per token. kept_pairs lists
  (compact index, weight), dropped_pairs lists (slot, weight), both in
  original slot order. total_weight is the float sum of kept weights.
  A token with zero slots has two empty lists and total_weight 0.0. Its
  output is zero, as for a token with all choices dropped.

For empty input num_tokens, k_flat_total, num_kept, num_dropped and
padded_num_rows are zero. num_experts remains E. Both offset lists contain
E+1 zeros. sorted_assignments, grouped_positions, padded_row_to_grouped,
grouped_row_to_padded and token_combine_map are empty lists.

build_scatter_index_maps returns a dict of four lists. gather_grouped_input_rows
and gather_padded_input_rows give unweighted source token rows in their
respective layouts. Mask -1 before indexing the input. scatter_add_output_rows
and scatter_add_weights give destination tokens and float multipliers in
compact order. Each compact list has num_kept entries. The padded gather
list has padded_num_rows entries. All four lists are empty for empty input.
Missing fields, inconsistent counts or list lengths, and invalid row
layouts raise ValueError before any index tables are returned.

verify_plan_invariants returns a list of errors, empty for a valid plan.
The fixed plan fields omit tile_m. The verifier checks that one common tile
size explains every segment, including the exact placement of padding.
"""

from collections.abc import Sequence
from fractions import Fraction
from math import gcd, isfinite


_PLAN_FIELDS = (
    "num_tokens", "num_experts", "k_flat_total", "num_kept", "num_dropped",
    "sorted_assignments", "grouped_positions", "expert_offsets",
    "padded_expert_offsets", "padded_num_rows", "padded_row_to_grouped",
    "grouped_row_to_padded", "token_combine_map",
)


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _weight(value):
    if type(value) not in (float, int):
        raise ValueError("weights must be floats or integers")
    try:
        weight = float(value)
    except OverflowError as exc:
        raise ValueError("weight exceeds float range") from exc
    if not isfinite(weight):
        raise ValueError("weights must be finite")
    return weight


def _is_row(row):
    return isinstance(row, Sequence) and not isinstance(row, (str, bytes, bytearray))


def _total_weight(pairs):
    total = sum((w for _, w in pairs), 0.0)
    if isfinite(total):
        return total
    # Large signed weights can cancel after an intermediate float overflow.
    try:
        return float(sum(Fraction(w) for _, w in pairs))
    except OverflowError as exc:
        raise ValueError("kept weight total exceeds float range") from exc


def plan_expert_dispatch(token_experts: list, token_weights: list, num_experts: int,
                         *, capacity: int | None = None, tile_m: int = 1) -> dict:
    """Bucket choices in input order, then compact and pad each expert separately."""
    _integer(num_experts, "num_experts", 1)
    _integer(tile_m, "tile_m", 1)
    if capacity is not None:
        _integer(capacity, "capacity", 1)
    if (not isinstance(token_experts, (list, tuple))
            or not isinstance(token_weights, (list, tuple))
            or len(token_experts) != len(token_weights)):
        raise ValueError("expert and weight tables must be equal-length lists or tuples")

    # Both views reference the same choices. Traversing buckets by expert is
    # already lexicographic because insertion order is (token, slot).
    buckets = [[] for _ in range(num_experts)]
    by_token = []
    for t, (experts, weights) in enumerate(zip(token_experts, token_weights)):
        if not _is_row(experts) or not _is_row(weights) or len(experts) != len(weights):
            raise ValueError(f"token {t} needs equal-length expert and weight sequences")
        seen = set()
        row = []
        for j, (e, w) in enumerate(zip(experts, weights)):
            if _integer(e, "expert") >= num_experts or e in seen:
                raise ValueError(f"token {t} has a duplicate or out-of-range expert")
            seen.add(e)
            choice = {"expert": e, "token": t, "slot": j, "weight": _weight(w)}
            buckets[e].append(choice)
            row.append(choice)
        by_token.append(row)

    audit = []
    grouped = []
    offsets = [0]
    padded_offsets = [0]
    to_grouped = []
    to_padded = []
    for bucket in buckets:
        start = len(grouped)
        for rank, choice in enumerate(bucket):
            kept = capacity is None or rank < capacity
            pos = len(grouped) if kept else None
            if kept:
                grouped.append({"index": pos, **choice})
            choice.update(index=len(audit), kept=kept, grouped_pos=pos)
            audit.append(choice)

        count = len(grouped) - start
        to_padded.extend(range(len(to_grouped), len(to_grouped) + count))
        to_grouped.extend(range(start, len(grouped)))
        to_grouped.extend([-1] * (-count % tile_m))
        offsets.append(len(grouped))
        padded_offsets.append(len(to_grouped))

    combine = []
    for row in by_token:
        kept_pairs = [(a["grouped_pos"], a["weight"]) for a in row if a["kept"]]
        dropped_pairs = [(a["slot"], a["weight"]) for a in row if not a["kept"]]
        combine.append({
            "kept_pairs": kept_pairs,
            "dropped_pairs": dropped_pairs,
            "total_weight": _total_weight(kept_pairs),
        })

    return {
        "num_tokens": len(by_token),
        "num_experts": num_experts,
        "k_flat_total": len(audit),
        "num_kept": len(grouped),
        "num_dropped": len(audit) - len(grouped),
        "sorted_assignments": audit,
        "grouped_positions": grouped,
        "expert_offsets": offsets,
        "padded_expert_offsets": padded_offsets,
        "padded_num_rows": len(to_grouped),
        "padded_row_to_grouped": to_grouped,
        "grouped_row_to_padded": to_padded,
        "token_combine_map": combine,
    }


def _check_plan_structure(plan):
    """Validate dimensions and row maps without traversing the audit or combine lists."""
    if not isinstance(plan, dict):
        raise ValueError("plan must be a dict")
    for name in _PLAN_FIELDS:
        if name not in plan:
            raise ValueError(f"missing plan field {name}")
    n = _integer(plan["num_tokens"], "num_tokens")
    e = _integer(plan["num_experts"], "num_experts", 1)
    total = _integer(plan["k_flat_total"], "k_flat_total")
    kept = _integer(plan["num_kept"], "num_kept")
    dropped = _integer(plan["num_dropped"], "num_dropped")
    padded = _integer(plan["padded_num_rows"], "padded_num_rows")
    if kept + dropped != total:
        raise ValueError("kept and dropped counts must sum to k_flat_total")
    for name, size in (
        ("sorted_assignments", total), ("grouped_positions", kept),
        ("expert_offsets", e + 1), ("padded_expert_offsets", e + 1),
        ("padded_row_to_grouped", padded), ("grouped_row_to_padded", kept),
        ("token_combine_map", n),
    ):
        if not isinstance(plan[name], list) or len(plan[name]) != size:
            raise ValueError(f"{name} must be a list of length {size}")
    _check_layout(plan)


def build_scatter_index_maps(plan: dict) -> dict:
    """Gather unscaled token rows and scatter weighted compact GEMM outputs."""
    _check_plan_structure(plan)
    n = plan["num_tokens"]
    tokens = []
    weights = []
    try:
        for a in plan["grouped_positions"]:
            t = _integer(a["token"], "token")
            if t >= n:
                raise ValueError("source token out of range")
            tokens.append(t)
            weights.append(_weight(a["weight"]))
    except (KeyError, TypeError) as exc:
        raise ValueError("invalid grouped positions") from exc
    padded = [-1 if i == -1 else tokens[i] for i in plan["padded_row_to_grouped"]]
    return {
        "gather_grouped_input_rows": tokens,
        "gather_padded_input_rows": padded,
        "scatter_add_output_rows": tokens.copy(),
        "scatter_add_weights": weights,
    }


def _check_layout(plan):
    offsets = plan["expert_offsets"]
    padded = plan["padded_expert_offsets"]
    forward = plan["grouped_row_to_padded"]
    reverse = plan["padded_row_to_grouped"]
    for name, values, end in (("expert_offsets", offsets, len(forward)),
                              ("padded_expert_offsets", padded, len(reverse))):
        if values[0] != 0 or values[-1] != end:
            raise ValueError(f"wrong endpoints for {name}")
        previous = 0
        for value in values:
            if _integer(value, name) < previous:
                raise ValueError(f"{name} must be nondecreasing")
            previous = value

    # Any valid tile divides the GCD of the padded widths. The GCD itself
    # works iff every expert has fewer than that many extra rows.
    alignment = 0
    max_padding = 0
    for e in range(plan["num_experts"]):
        count = offsets[e + 1] - offsets[e]
        width = padded[e + 1] - padded[e]
        if width < count:
            raise ValueError(f"padded segment too short for expert {e}")
        alignment = gcd(alignment, width)
        max_padding = max(max_padding, width - count)
        for j in range(width):
            p = padded[e] + j
            g = offsets[e] + j if j < count else -1
            if type(reverse[p]) is not int or reverse[p] != g:
                raise ValueError(f"invalid grouped index or padding at padded row {p}")
            if g != -1 and (type(forward[g]) is not int or forward[g] != p):
                raise ValueError(f"invalid padded index at grouped row {g}")
    if max_padding >= (alignment or 1):
        raise ValueError("padded expert lengths are inconsistent with a common tile_m")


def _check_choices(plan):
    offsets = plan["expert_offsets"]
    max_count = max(b - a for a, b in zip(offsets, offsets[1:]))
    slots = [{} for _ in range(plan["num_tokens"])]
    previous = (-1, -1)
    kept = 0
    for i, a in enumerate(plan["sorted_assignments"]):
        e = _integer(a["expert"], "expert")
        t = _integer(a["token"], "token")
        j = _integer(a["slot"], "slot")
        if e >= plan["num_experts"] or t >= len(slots):
            raise ValueError(f"out-of-range expert or token at assignment {i}")
        if (e, t) <= previous or j in slots[t] or _integer(a["index"], "index") != i:
            raise ValueError(f"unordered or duplicate assignment {i}")
        previous = e, t
        slots[t][j] = a
        if (type(a["kept"]) is not bool or type(a["weight"]) is not float
                or not isfinite(a["weight"])):
            raise ValueError(f"invalid kept flag or weight at assignment {i}")
        if a["kept"]:
            pos = _integer(a["grouped_pos"], "grouped_pos")
            if pos != kept or not offsets[e] <= kept < offsets[e + 1]:
                raise ValueError(f"wrong compact position for assignment {i}")
            g = plan["grouped_positions"][kept]
            if (_integer(g["index"], "index") != kept
                    or any(g[k] != a[k] or type(g[k]) is not type(a[k])
                           for k in ("expert", "token", "slot", "weight"))):
                raise ValueError(f"grouped row {kept} disagrees with the audit")
            kept += 1
        elif (a["grouped_pos"] is not None or kept != offsets[e + 1]
              or not max_count or offsets[e + 1] - offsets[e] != max_count):
            raise ValueError(f"invalid capacity drop at assignment {i}")
    if kept != plan["num_kept"]:
        raise ValueError("kept count disagrees with the audit")
    return slots


def _check_combine(entries, slots):
    for t, row in enumerate(slots):
        entry = entries[t]
        accepted = []
        dropped = []
        for j in range(len(row)):
            if j not in row:
                raise ValueError(f"missing slot {j} for token {t}")
            a = row[j]
            if a["kept"]:
                accepted.append((a["grouped_pos"], a["weight"]))
            else:
                dropped.append((j, a["weight"]))
        for name, expected in (("kept_pairs", accepted), ("dropped_pairs", dropped)):
            pairs = entry[name]
            if pairs != expected or any(
                type(i) is not int or type(w) is not float for i, w in pairs
            ):
                raise ValueError(f"{name} disagree with the audit for token {t}")
        total = entry["total_weight"]
        if type(total) is not float or not abs(total - _total_weight(accepted)) < 1e-9:
            raise ValueError(f"wrong total_weight for token {t}")


def verify_plan_invariants(plan: dict) -> list[str]:
    """Return the first structural or consistency error as a list, or []."""
    try:
        _check_plan_structure(plan)
        slots = _check_choices(plan)
        _check_combine(plan["token_combine_map"], slots)
    except (KeyError, IndexError, TypeError, ValueError, ArithmeticError) as exc:
        return [f"invalid dispatch plan: {exc}"]
    return []
