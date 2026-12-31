"""CPU reference for ROADMAP.md Track 2E, Fused MoE routing and expert grouping.

Use this plan to check gather, grouped GEMM and scatter against the same
assignments, including every choice lost to an expert's capacity limit.

Public API
    stable_softmax(logits: Sequence[float]) -> list[float]
        Normalize a nonempty list or tuple of finite ints/floats after
        subtracting the maximum. Underflow rounds up to the smallest
        positive float. Booleans and nonnumeric values raise TypeError.
    select_topk(probs: Sequence[float], top_k: int) -> list[tuple[int, float]]
        Select nonnegative finite floats in descending order, breaking ties
        by smaller expert index. The input need not sum to 1.
    route_tokens(logits_matrix: list[list[float]], top_k: int, *,
                 renormalize: bool = True, capacity_per_expert: int | None = None,
                 num_experts_for_norm: int | None = None) -> dict
        Route a rectangular batch. Divide by the selected probability mass
        when renormalizing, otherwise keep the full softmax probabilities.
        The optional num_experts_for_norm is a reserved positive integer
        and has no effect on either formula or on the inferred expert count.
        Experts within capacity keep token order. If no expert overflows,
        the plan matches the uncapped plan except for capacity_per_expert.
        An overloaded expert keeps lower (rank, token_idx) first.
        Drops never trigger a second normalization. Both accepted and dropped
        retain token_idx, expert_idx, weight and zero-based rank. The accepted
        slice for expert e runs from expert_offsets[e] to expert_offsets[e+1]
        (exclusive). Only accepted choices contribute to expert_counts,
        expert_offsets and token_accepted_weight_sums.
    build_expert_to_token_lists(route_result: dict) -> list[list[tuple[int, float]]]
        Return accepted (token_idx, weight) pairs in ascending token order for
        each expert, with an empty list for every unused expert.

Invalid shapes, nonfinite numbers, negative probabilities and invalid counts
raise ValueError. Input counts must be positive ints excluding bool. Invalid
logit and probability types or a non-boolean renormalize raise TypeError.
The requested top_k cannot exceed the row width. An empty batch [] accepts
any positive top_k and has zero experts, no counts and offsets [0].

Example with two tokens competing for the same expert
    logits = [[0.0, 2.0], [1.0, 3.0]]
    plan = route_tokens(logits, 1, capacity_per_expert=1)
    groups = build_expert_to_token_lists(plan)  # [[], [(0, 1.0)]]
    plan["dropped"][0]["token_idx"]  # 1
    plan["token_accepted_weight_sums"]  # [1.0, 0.0]

Run the full CPU suite from the repository root
    python -B -m unittest discover -s tests/runtime_reliability -p "test_moe_topk_plan.py" -v
    Append -k RoutingBoundaryTests to run the boundary checks and 50 seeded
    random batches. Each batch covers both weight modes with and without a cap.
"""

import math
from collections.abc import Sequence


def _require_positive_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer excluding bool")


def _checked_logit(index: int, value: float) -> int | float:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if not isinstance(value, float):
        raise TypeError(f"logits[{index}] must be an int or float excluding bool")
    if not math.isfinite(value):
        raise ValueError(f"logits[{index}] must be finite")
    # Keep subtraction exact for adjacent integers beyond float precision.
    return int(value) if value.is_integer() else value


def stable_softmax(logits: Sequence[float]) -> list[float]:
    """Compute strictly positive softmax probabilities without changing logits."""
    if not isinstance(logits, (list, tuple)):
        raise TypeError("logits must be a list or tuple")
    if not logits:
        raise ValueError("logits must contain at least one expert")

    values = [_checked_logit(i, value) for i, value in enumerate(logits)]
    peak = max(values)
    numerators = []
    for value in values:
        try:
            numerators.append(math.exp(value - peak))
        except OverflowError:
            # A nonpositive shift can exceed float range for Python's unbounded ints.
            numerators.append(0.0)
    total = math.fsum(numerators)
    # Division can also underflow, even when exp returned a positive subnormal.
    smallest = math.ulp(0.0)
    return [max(numerator / total, smallest) for numerator in numerators]


def select_topk(probs: Sequence[float], top_k: int) -> list[tuple[int, float]]:
    """Rank by decreasing probability and then increasing expert index."""
    _require_positive_int("top_k", top_k)
    if not isinstance(probs, Sequence) or isinstance(probs, (str, bytes)):
        raise TypeError("probs must be a sequence of probabilities")
    if top_k > len(probs):
        raise ValueError("top_k cannot exceed the number of probabilities")
    for index, prob in enumerate(probs):
        if not isinstance(prob, float):
            raise TypeError(f"probs[{index}] must be a float")
        if not math.isfinite(prob) or prob < 0:
            raise ValueError(f"probs[{index}] must be finite and nonnegative")
    return sorted(enumerate(probs), key=lambda pair: (-pair[1], pair[0]))[:top_k]


def route_tokens(
    logits_matrix: list[list[float]],
    top_k: int,
    *,
    renormalize: bool = True,
    capacity_per_expert: int | None = None,
    num_experts_for_norm: int | None = None,
) -> dict:
    """Group top-k choices by expert and audit the capacity cut.

    Choices follow token order unless the expert exceeds capacity. In that
    case (rank, token_idx) ascending decides which choices survive. Weights are
    fixed before admission, so a token's accepted mass can fall below one,
    even to zero. An empty batch has no inferred experts and offsets [0].
    """
    _require_positive_int("top_k", top_k)
    if capacity_per_expert is not None:
        _require_positive_int("capacity_per_expert", capacity_per_expert)
    if num_experts_for_norm is not None:
        _require_positive_int("num_experts_for_norm", num_experts_for_norm)
    if not isinstance(renormalize, bool):
        raise TypeError("renormalize must be a bool")
    if not isinstance(logits_matrix, list) or any(
        not isinstance(row, list) for row in logits_matrix
    ):
        raise ValueError("logits_matrix must be a list of lists")

    num_tokens = len(logits_matrix)
    num_experts = len(logits_matrix[0]) if num_tokens else 0
    if any(len(row) != num_experts for row in logits_matrix):
        raise ValueError("all logits_matrix rows must have the same length")
    if num_tokens and top_k > num_experts:
        raise ValueError("top_k cannot exceed the number of experts")

    by_expert = [[] for _ in range(num_experts)]
    for token_idx, row in enumerate(logits_matrix):
        top = select_topk(stable_softmax(row), top_k)
        mass = math.fsum(prob for _, prob in top) if renormalize else 1.0
        for rank, (expert_idx, prob) in enumerate(top):
            by_expert[expert_idx].append(
                {
                    "token_idx": token_idx,
                    "expert_idx": expert_idx,
                    "weight": prob / mass,
                    "rank": rank,
                }
            )

    accepted = []
    dropped = []
    expert_counts = []
    expert_offsets = [0]
    token_weights = [[] for _ in range(num_tokens)]
    for group in by_expert:
        if capacity_per_expert is not None and len(group) > capacity_per_expert:
            group.sort(key=lambda item: (item["rank"], item["token_idx"]))
            dropped.extend(group[capacity_per_expert:])
            del group[capacity_per_expert:]

        accepted.extend(group)
        expert_counts.append(len(group))
        expert_offsets.append(len(accepted))
        for item in group:
            token_weights[item["token_idx"]].append(item["weight"])

    total_accepted = len(accepted)
    total_dropped = len(dropped)
    assert total_accepted + total_dropped == num_tokens * top_k
    assert sum(expert_counts) == total_accepted
    return {
        "num_tokens": num_tokens,
        "num_experts": num_experts,
        "top_k": top_k,
        "renormalize": renormalize,
        "capacity_per_expert": capacity_per_expert,
        "accepted": accepted,
        "dropped": dropped,
        "total_accepted": total_accepted,
        "total_dropped": total_dropped,
        "expert_counts": expert_counts,
        "expert_offsets": expert_offsets,
        "token_accepted_weight_sums": [math.fsum(weights) for weights in token_weights],
    }


def build_expert_to_token_lists(route_result: dict) -> list[list[tuple[int, float]]]:
    """Read each accepted slice and sort its (token_idx, weight) pairs by token_idx."""
    counts = route_result["expert_counts"]
    offsets = route_result["expert_offsets"]
    accepted = route_result["accepted"]
    if len(counts) != route_result["num_experts"] or len(offsets) != len(counts) + 1:
        raise ValueError("expert_counts and expert_offsets must match num_experts")
    if offsets[0] != 0 or offsets[-1] != len(accepted):
        raise ValueError("expert_offsets must span the entire accepted list")

    groups = []
    for expert_idx, count in enumerate(counts):
        start, end = offsets[expert_idx], offsets[expert_idx + 1]
        if count < 0 or end - start != count:
            raise ValueError(f"offsets disagree with count for expert {expert_idx}")
        pairs = []
        for item in accepted[start:end]:
            if item["expert_idx"] != expert_idx:
                raise ValueError(f"misplaced assignment in slice for expert {expert_idx}")
            pairs.append((item["token_idx"], item["weight"]))
        pairs.sort(key=lambda pair: pair[0])
        groups.append(pairs)
    return groups
