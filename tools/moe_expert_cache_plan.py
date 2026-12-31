"""Offline CPU model of MoE expert streaming for ROADMAP.md Phase 4.

All layers share one pool of equal-sized VRAM slots. The host keeps a full
copy of the expert weights. The capacity ratio describes how much fits at
once. Trace locality determines the hit rate. These are simulated counts
and provide no measurement of throughput, latency or transfer overlap.

Example from the repository root
    from tools.moe_expert_cache_plan import (
        compare_policies, plan_expert_memory_budget, validate_steps,
    )

    budget = plan_expert_memory_budget(
        num_layers=64, num_experts_per_layer=256, expert_size_bytes=2 << 20,
        vram_total_bytes=16 << 30, vram_reserved_for_kv_and_activations_bytes=8 << 30,
        host_ram_available_bytes=32 << 30,
    )
    steps = validate_steps([[(0, 2), (0, 7)], [(0, 7)], [(1, 2), (0, 2)]],
                           top_k=2, num_experts=256)
    report = compare_policies(steps, capacity_experts=budget["unified_shared_budget"])
    choice = report["recommended"]
    assert choice["total_weight_transfers"] == 3

Each simulation starts with an empty cache. To measure reuse across two
passes, simulate steps and steps * 2 separately with prefetch disabled.
Subtract the first run's hits and accesses from the combined counts before
computing the second pass hit rate. The same expert index in two layers
occupies two slots, as (0, 2) and (1, 2) do above.

Use validate_steps with model dimensions before simulation. Each nonempty
inner list is one ordered step of up to num_experts distinct (layer, expert)
pairs. Sparse and fused steps can differ from the nominal top_k. Simulators
check the structure and nonnegative IDs independently. Only validate_trace
accepts flat input, which carries no step boundaries.

Demand accesses advance the clock individually, even within a step. LRU
evicts the oldest access. LFU decays all resident counts once per access
and adds one to the requested expert, breaking ties by oldest use. Remaining
ties favor eviction of the smallest pair. Optional one-step lookahead fills
only empty slots in next-step order and never evicts. Prefetch costs one
transfer and adds no demand frequency until the expert is used. A zero-slot
cache still transfers weights on every miss.

Belady MIN knows the entire ordered access stream. It minimizes misses among
demand-only policies that always admit the requested expert when capacity
is positive. Prefetch can turn misses into hits by moving transfers earlier,
so compare total_weight_transfers as well as hit rates. The ranking includes
only the requested policy variants. An empty trace has no hit rate or
recommended variant.

Run all planner tests from the repository root with the standard library
    python -B -m unittest discover -s tests/runtime_reliability -p test_moe_expert_cache_plan.py -v

Append -k CacheBoundaryTests to run only the capacity, reuse, layer identity,
sequential prefetch and boolean input checks. All tests run on the CPU.
"""

import heapq
import math
from collections import defaultdict, deque
from collections.abc import Iterable
from itertools import chain, product
from typing import NamedTuple


LayerExpert = tuple[int, int]


def _require_int(name: str, value: int, minimum: int = 0) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _check_expert(pair: LayerExpert, num_experts: int | None) -> None:
    if not isinstance(pair, tuple) or len(pair) != 2:
        raise ValueError("each access must be a (layer, expert) tuple")
    layer, expert = pair
    _require_int("layer", layer)
    _require_int("expert", expert)
    if num_experts is not None and expert >= num_experts:
        raise ValueError("expert index must be smaller than num_experts")


def validate_trace(
    trace: Iterable[LayerExpert], top_k: int, num_experts: int
) -> list[LayerExpert]:
    """Materialize a flat iterable without inferring boundaries from top_k."""
    _require_int("top_k", top_k, 1)
    _require_int("num_experts", num_experts, 1)
    try:
        pairs = list(trace)
    except TypeError as exc:
        raise ValueError("trace must be an iterable of pairs") from exc
    for pair in pairs:
        _check_expert(pair, num_experts)
    return pairs


def validate_steps(
    steps: list[list[LayerExpert]], top_k: int = 1, num_experts: int | None = None
) -> list[list[LayerExpert]]:
    """Check step boundaries and IDs, applying model limits when supplied."""
    _require_int("top_k", top_k, 1)
    if num_experts is not None:
        _require_int("num_experts", num_experts, 1)
    if not isinstance(steps, list):
        raise ValueError("steps must be a list of lists")
    for index, step in enumerate(steps):
        if not isinstance(step, list) or not step:
            raise ValueError(f"step {index} must be a nonempty list")
        if num_experts is not None and len(step) > num_experts:
            raise ValueError(f"step {index} exceeds num_experts")
        seen = set()
        for pair in step:
            _check_expert(pair, num_experts)
            if pair in seen:
                raise ValueError(f"duplicate expert in step {index}")
            seen.add(pair)
    return steps


class _Entry(NamedTuple):
    priority: float
    last_used: int
    expert: LayerExpert


class _Cache:
    """Keep the smallest eviction candidate first for all three policies."""

    def __init__(self, capacity: int):
        _require_int("capacity_experts", capacity)
        self.capacity = capacity
        self.resident: dict[LayerExpert, _Entry] = {}
        self._heap: list[_Entry] = []

    def update(self, expert: LayerExpert, priority: float, last_used: int) -> None:
        if not self.capacity:
            return
        if expert not in self.resident and len(self.resident) == self.capacity:
            # Hits replace the current entry. Skip obsolete heap records.
            while True:
                victim = heapq.heappop(self._heap)
                if self.resident.get(victim.expert) is victim:
                    del self.resident[victim.expert]
                    break
        entry = _Entry(priority, last_used, expert)
        self.resident[expert] = entry
        heapq.heappush(self._heap, entry)
        # Bound history even on arbitrarily long runs of hits.
        if len(self._heap) > 2 * len(self.resident):
            self._heap = list(self.resident.values())
            heapq.heapify(self._heap)

    def result(self, policy: str, accesses: int, hits: int, prefetch_loads: int = 0) -> dict:
        misses = accesses - hits
        return {
            "policy": policy,
            "capacity_experts": self.capacity,
            "accesses": accesses,
            "hits": hits,
            "misses": misses,
            "hit_rate": hits / accesses if accesses else None,
            "demand_loads": misses,
            "prefetch_loads": prefetch_loads,
            "total_weight_transfers": misses + prefetch_loads,
            "final_resident": sorted(self.resident),
        }


def _lfu_priority(previous: _Entry | None, log_weight: float) -> float:
    """Accumulate demand weights in log space without rescoring other slots.

    At clock t an access at i contributes decay**(t-i). Divide every score
    by the common factor decay**t so each new contribution is decay**(-i).
    Log addition avoids overflow on long traces and very small decay factors.
    """
    if previous is None:
        return log_weight
    old = previous.priority
    return max(old, log_weight) + math.log1p(math.exp(-abs(old - log_weight)))


def simulate_cache(
    steps: list[list[LayerExpert]],
    *,
    capacity_experts: int,
    policy: str = "lru",
    lfu_decay: float = 0.99,
    prefetch_next: bool = False,
) -> dict:
    """Simulate an initially empty shared cache in step and list order."""
    cache = _Cache(capacity_experts)
    if policy not in ("lru", "lfu"):
        raise ValueError("policy must be 'lru' or 'lfu'")
    if (
        isinstance(lfu_decay, bool)
        or not isinstance(lfu_decay, (int, float))
        or not 0 < lfu_decay <= 1
    ):
        raise ValueError("lfu_decay must be in (0, 1]")
    if not isinstance(prefetch_next, bool):
        raise ValueError("prefetch_next must be a boolean")
    validate_steps(steps)

    log_scale = -math.log(lfu_decay)
    accesses = hits = prefetch_loads = 0
    for index, step in enumerate(steps):
        for expert in step:
            accesses += 1
            previous = cache.resident.get(expert)
            if previous is not None:
                hits += 1
            priority = 0.0  # LRU compares only last_used and the pair.
            if policy == "lfu":
                priority = _lfu_priority(previous, accesses * log_scale)
            cache.update(expert, priority, accesses)

        if prefetch_next and index + 1 < len(steps):
            for expert in steps[index + 1]:
                if len(cache.resident) == capacity_experts:
                    break
                if expert not in cache.resident:
                    cache.update(expert, -math.inf if policy == "lfu" else 0.0, accesses)
                    prefetch_loads += 1

    return cache.result(policy, accesses, hits, prefetch_loads)


def belady_min_simulate(
    steps: list[list[LayerExpert]], *, capacity_experts: int
) -> dict:
    """Evict the resident with the most distant next demand, including within steps."""
    cache = _Cache(capacity_experts)
    validate_steps(steps)
    future: dict[LayerExpert, deque[int]] = defaultdict(deque)
    for position, expert in enumerate(chain.from_iterable(steps)):
        future[expert].append(position)

    accesses = hits = 0
    for expert in chain.from_iterable(steps):
        accesses += 1
        if expert in cache.resident:
            hits += 1
        positions = future[expert]
        positions.popleft()
        next_use = positions[0] if positions else math.inf
        # Negation puts the farthest use first. Ties go directly to the pair.
        cache.update(expert, -next_use, 0)

    return cache.result("belady_min", accesses, hits)


def compare_policies(
    steps: list[list[LayerExpert]],
    *,
    capacity_experts: int,
    policies: Iterable[str] = ("lru", "lfu"),
    prefetch_options: Iterable[bool] = (False, True),
) -> dict:
    """Rank by highest hit rate, then fewest demand loads, preserving input ties."""
    baseline = belady_min_simulate(steps, capacity_experts=capacity_experts)
    ranking = []
    for policy, prefetch in product(policies, prefetch_options):
        result = simulate_cache(
            steps, capacity_experts=capacity_experts, policy=policy, prefetch_next=prefetch
        )
        result["prefetch_next"] = prefetch
        ranking.append(result)

    def rank(row: dict) -> tuple[float, int]:
        rate = row["hit_rate"] if row["hit_rate"] is not None else -1.0
        return -rate, row["demand_loads"]

    ranking.sort(key=rank)
    return {
        "ranking": ranking,
        "belady_min": baseline,
        "recommended": ranking[0] if steps and ranking else None,
        "is_simulation_not_measured": True,
    }


def plan_expert_memory_budget(
    *,
    num_layers: int,
    num_experts_per_layer: int,
    expert_size_bytes: int,
    vram_total_bytes: int,
    vram_reserved_for_kv_and_activations_bytes: int,
    host_ram_available_bytes: int,
) -> dict:
    """Count whole expert slots across all layers and check full host backing."""
    _require_int("num_layers", num_layers, 1)
    _require_int("num_experts_per_layer", num_experts_per_layer, 1)
    _require_int("expert_size_bytes", expert_size_bytes, 1)
    _require_int("vram_total_bytes", vram_total_bytes)
    _require_int(
        "vram_reserved_for_kv_and_activations_bytes", vram_reserved_for_kv_and_activations_bytes
    )
    _require_int("host_ram_available_bytes", host_ram_available_bytes)

    total = num_layers * num_experts_per_layer
    needed = total * expert_size_bytes
    available = max(0, vram_total_bytes - vram_reserved_for_kv_and_activations_bytes)
    slots = min(total, available // expert_size_bytes)
    host_fits = host_ram_available_bytes >= needed
    warnings = []
    if not host_fits:
        warnings.append("Host RAM cannot hold all expert weights. SSD/disk offload is needed.")

    return {
        "total_experts": total,
        "expert_size_bytes": expert_size_bytes,
        "vram_for_experts_bytes": available,
        "max_resident_experts": slots,
        "vram_hit_capacity_ratio": slots / total,
        "host_ram_needed_bytes": needed,
        "host_fits": host_fits,
        "warnings": warnings,
        "unified_shared_budget": slots,
    }
