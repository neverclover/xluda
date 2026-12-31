"""CPU-only contract tests for the Phase 4 MoE expert cache planner."""

import importlib.util
import random
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "tools/moe_expert_cache_plan.py"
name = "_runtime_reliability_moe_expert_cache_plan"
spec = importlib.util.spec_from_file_location(name, TARGET)
mod = importlib.util.module_from_spec(spec)
sys.modules[name] = mod
spec.loader.exec_module(mod)

A, B, C, D, E = [(0, i) for i in range(5)]
GiB = 1 << 30
MiB = 1 << 20


class MemoryBudgetTests(unittest.TestCase):
    model = dict(
        num_layers=64,
        num_experts_per_layer=256,
        expert_size_bytes=2 * MiB,
        vram_total_bytes=16 * GiB,
        vram_reserved_for_kv_and_activations_bytes=8 * GiB,
        host_ram_available_bytes=32 * GiB,
    )

    def budget(self, **changes):
        return mod.plan_expert_memory_budget(**(self.model | changes))

    def test_a770_budget_and_full_host_copy(self):
        plan = self.budget()
        self.assertEqual(plan["total_experts"], 16384)
        self.assertEqual(plan["expert_size_bytes"], 2 * MiB)
        self.assertEqual(plan["vram_for_experts_bytes"], 8 * GiB)
        self.assertEqual(plan["max_resident_experts"], 4096)
        self.assertEqual(plan["unified_shared_budget"], 4096)
        self.assertEqual(plan["vram_hit_capacity_ratio"], 0.25)
        self.assertEqual(plan["host_ram_needed_bytes"], 32 * GiB)
        self.assertIs(plan["host_fits"], True)
        self.assertEqual(plan["warnings"], [])

        short = self.budget(host_ram_available_bytes=32 * GiB - 1)
        self.assertIs(short["host_fits"], False)
        self.assertEqual(short["host_ram_needed_bytes"], 32 * GiB)
        self.assertTrue(any("SSD" in warning for warning in short["warnings"]))

    def test_slot_rounding_and_limits(self):
        partial = self.budget(vram_total_bytes=8 * GiB + 4 * MiB - 1)
        self.assertEqual(partial["max_resident_experts"], 1)
        small = self.budget(num_layers=1, num_experts_per_layer=3)
        self.assertEqual(small["max_resident_experts"], 3)
        self.assertEqual(small["vram_hit_capacity_ratio"], 1.0)
        reserved = self.budget(vram_total_bytes=7 * GiB)
        self.assertEqual(reserved["vram_for_experts_bytes"], 0)
        self.assertEqual(reserved["unified_shared_budget"], 0)
        self.assertEqual(reserved["vram_hit_capacity_ratio"], 0.0)

    def test_invalid_sizes_and_dimensions(self):
        for field in self.model:
            for value in (-1, False, 1.5):
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    self.budget(**{field: value})
        for field in ("num_layers", "num_experts_per_layer", "expert_size_bytes"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.budget(**{field: 0})


class ValidationTests(unittest.TestCase):
    def test_flat_iterable_and_sparse_fused_steps(self):
        pairs = [A, (1, 0), B, A]
        self.assertEqual(mod.validate_trace(iter(pairs), 2, 2), pairs)
        self.assertEqual(mod.validate_trace([], 1, 1), [])
        steps = [[A, (1, 0), B], [A]]
        self.assertEqual(mod.validate_steps(steps, top_k=2, num_experts=3), steps)
        self.assertEqual(mod.validate_steps([], 1, 1), [])
        result = mod.simulate_cache(steps, capacity_experts=3)
        self.assertEqual(result["hits"], 1)
        self.assertEqual(result["final_resident"], [A, B, (1, 0)])

    def test_invalid_dimensions_even_for_empty_traces(self):
        for validate in (mod.validate_trace, mod.validate_steps):
            for invalid in (0, -1, True, 1.5):
                with self.subTest(validate=validate.__name__, invalid=invalid):
                    with self.assertRaises(ValueError):
                        validate([], invalid, 2)
                    with self.assertRaises(ValueError):
                        validate([], 2, invalid)

    def test_pair_shape_types_and_model_bounds(self):
        with self.assertRaises(ValueError):
            mod.validate_trace(None, 1, 2)
        bad_pairs = (
            None, 3, [0, 1], (0,), (0, 0, 0), (-1, 0), (0, -1),
            (False, 0), (0, True), (1.5, 0), (0, "1"), (0, 2),
        )
        for pair in bad_pairs:
            with self.subTest(pair=pair):
                with self.assertRaises(ValueError):
                    mod.validate_trace([pair], 1, 2)
                with self.assertRaises(ValueError):
                    mod.validate_steps([[pair]], top_k=1, num_experts=2)
        with self.assertRaises(ValueError):
            mod.validate_steps([[A, B, (1, 0)]], top_k=2, num_experts=2)

    def test_simulators_reject_invalid_grouping_and_duplicate_ids(self):
        for steps in (None, [A], ((A,),), [(A,)], [[]], [[A, B, A]], [[(-1, 0)]], [[[0, 1]]]):
            for simulate in (mod.simulate_cache, mod.belady_min_simulate, mod.compare_policies):
                with self.subTest(steps=steps, fn=simulate.__name__):
                    with self.assertRaises(ValueError):
                        simulate(steps, capacity_experts=2)

    def test_invalid_capacity_policy_and_decay(self):
        for capacity in (-1, 1.0, True, None):
            for simulate in (mod.simulate_cache, mod.belady_min_simulate, mod.compare_policies):
                with self.subTest(capacity=capacity, fn=simulate.__name__):
                    with self.assertRaises(ValueError):
                        simulate([], capacity_experts=capacity)
        for decay in (0, -1, 1.5, float("nan"), float("inf"), True, "0.9"):
            with self.subTest(decay=decay), self.assertRaises(ValueError):
                mod.simulate_cache([[A]], capacity_experts=1, policy="lfu", lfu_decay=decay)
        for policy in ("fifo", "belady_min", None):
            with self.subTest(policy=policy), self.assertRaises(ValueError):
                mod.simulate_cache([], capacity_experts=1, policy=policy)
        with self.assertRaises(ValueError):
            mod.simulate_cache([], capacity_experts=1, prefetch_next=1)


class CachePolicyTests(unittest.TestCase):
    def test_lru_hand_trace(self):
        steps = [[A], [B], [C], [A], [C], [D]]
        # A, B, C and A miss. The hit on C makes A the victim for D.
        self.assertEqual(
            mod.simulate_cache(steps, capacity_experts=2),
            {
                "policy": "lru",
                "capacity_experts": 2,
                "accesses": 6,
                "hits": 1,
                "misses": 5,
                "hit_rate": 1 / 6,
                "demand_loads": 5,
                "prefetch_loads": 0,
                "total_weight_transfers": 5,
                "final_resident": [C, D],
            },
        )

    def test_step_order_can_evict_a_later_request(self):
        late = mod.simulate_cache([[A, B], [C, A]], capacity_experts=2)
        early = mod.simulate_cache([[A, B], [A, C]], capacity_experts=2)
        self.assertEqual(late["hits"], 0)
        self.assertEqual(early["hits"], 1)
        self.assertEqual(early["final_resident"], [A, C])

    def test_zero_capacity_and_empty_input(self):
        for steps, capacity, count, rate in (([[A, B], [A]], 0, 3, 0.0), ([], 2, 0, None)):
            report = mod.compare_policies(steps, capacity_experts=capacity)
            for row in report["ranking"] + [report["belady_min"]]:
                with self.subTest(capacity=capacity, policy=row["policy"]):
                    self.assertEqual(row["accesses"], count)
                    self.assertEqual(row["hit_rate"], rate)
                    self.assertEqual(row["hits"], 0)
                    self.assertEqual(row["misses"], count)
                    self.assertEqual(row["demand_loads"], count)
                    self.assertEqual(row["prefetch_loads"], 0)
                    self.assertEqual(row["total_weight_transfers"], count)
                    self.assertEqual(row["final_resident"], [])
        self.assertIsNone(mod.compare_policies([], capacity_experts=2)["recommended"])

    def test_lfu_retains_a_hot_expert_across_cold_requests(self):
        steps = [[A] for _ in range(90)] + [[B], [C], [D], [E], [A]]
        lru = mod.simulate_cache(steps, capacity_experts=2)
        lfu = mod.simulate_cache(steps, capacity_experts=2, policy="lfu")
        self.assertEqual(lru["hits"], 89)
        self.assertEqual(lfu["hits"], 90)
        self.assertGreater(lfu["hit_rate"], lru["hit_rate"])
        self.assertEqual(lfu["final_resident"], [A, E])

    def test_lfu_aging_and_recency_tie_break(self):
        steps = [[A], [A], [A], [B], [C]]
        full = mod.simulate_cache(steps, capacity_experts=2, policy="lfu", lfu_decay=1)
        aged = mod.simulate_cache(steps, capacity_experts=2, policy="lfu", lfu_decay=0.5)
        # By B's insertion A has decayed to 1/2 + 1/4 + 1/8.
        self.assertEqual(full["final_resident"], [A, C])
        self.assertEqual(aged["final_resident"], [B, C])
        tied = mod.simulate_cache(
            [[B, A], [B, A], [C]], capacity_experts=2, policy="lfu", lfu_decay=1
        )
        self.assertEqual(tied["final_resident"], [A, C])

    def test_lfu_long_trace_with_fast_decay(self):
        # Directly computing decay**(-t) would overflow well before the end.
        steps = [[A] for _ in range(2000)] + [[B], [C]]
        row = mod.simulate_cache(steps, capacity_experts=2, policy="lfu", lfu_decay=0.01)
        self.assertEqual(row["hits"], 1999)
        self.assertEqual(row["misses"], 3)
        self.assertEqual(row["final_resident"], [B, C])

    def test_prefetch_skips_residents_and_only_uses_free_slots(self):
        for policy in ("lru", "lfu"):
            with self.subTest(policy=policy):
                options = dict(policy=policy, capacity_experts=2, prefetch_next=True)
                full = mod.simulate_cache([[A, B], [C, A]], **options)
                self.assertEqual(full["prefetch_loads"], 0)
                self.assertEqual(full["hits"], 0)
                # Skip A, fetch B into the only free slot and leave C for demand.
                row = mod.simulate_cache([[A], [A, B, C]], **options)
                self.assertEqual(row["accesses"], 4)
                self.assertEqual(row["hits"], 2)
                self.assertEqual(row["misses"], 2)
                self.assertEqual(row["demand_loads"], 2)
                self.assertEqual(row["prefetch_loads"], 1)
                self.assertEqual(row["total_weight_transfers"], 3)
                self.assertEqual(
                    row["total_weight_transfers"], row["misses"] + row["prefetch_loads"]
                )
                expected = [B, C] if policy == "lru" else [A, C]
                self.assertEqual(row["final_resident"], expected)

    def test_prefetch_starts_after_first_step_and_fills_multiple_slots(self):
        steps = [[B, A], [D, B, C], [C, D]]
        row = mod.simulate_cache(steps, capacity_experts=5, prefetch_next=True)
        self.assertEqual(row["demand_loads"], 2)
        self.assertEqual(row["prefetch_loads"], 2)
        self.assertEqual(row["hits"], 5)
        self.assertEqual(row["total_weight_transfers"], 4)
        self.assertEqual(row["final_resident"], [A, B, C, D])

    def test_belady_next_use_order_and_never_used_ties(self):
        # On the C miss both A and B recur in the next step, A first.
        row = mod.belady_min_simulate([[A, B], [C], [A, B]], capacity_experts=2)
        self.assertEqual(row["policy"], "belady_min")
        self.assertEqual(row["hits"], 1)
        self.assertEqual(row["demand_loads"], 4)
        self.assertEqual(row["prefetch_loads"], 0)
        self.assertEqual(row["final_resident"], [B, C])
        tied = mod.belady_min_simulate([[C, A], [D]], capacity_experts=2)
        self.assertEqual(tied["final_resident"], [C, D])

    def test_belady_bounds_seeded_uniform_and_zipf_traces(self):
        rng = random.Random(7)
        for trial in range(30):
            capacity = 1 + trial % 16
            width = rng.randint(6, 32)
            pool = [(layer, i) for layer in range(rng.randint(1, 3)) for i in range(width)]
            weights = [1 / (i + 1) for i in range(len(pool))]
            steps = []
            for _ in range(rng.randint(10, 80)):
                size = rng.randint(1, 5)
                if trial % 2:
                    step = []
                    while len(step) < size:
                        pair = rng.choices(pool, weights=weights)[0]
                        if pair not in step:
                            step.append(pair)
                else:
                    step = rng.sample(pool, size)
                steps.append(step)

            with self.subTest(trial=trial, capacity=capacity):
                mod.validate_steps(steps, top_k=5, num_experts=width)
                best = mod.belady_min_simulate(steps, capacity_experts=capacity)
                lru = mod.simulate_cache(steps, capacity_experts=capacity)
                lfu = mod.simulate_cache(steps, capacity_experts=capacity, policy="lfu")
                self.assertLessEqual(best["demand_loads"], lru["demand_loads"])
                self.assertLessEqual(best["demand_loads"], lfu["demand_loads"])
                for row in (best, lru, lfu):
                    self.assertEqual(row["accesses"], sum(map(len, steps)))
                    self.assertEqual(row["hits"] + row["misses"], row["accesses"])
                    self.assertEqual(row["demand_loads"], row["misses"])
                    self.assertEqual(row["total_weight_transfers"], row["misses"])
                    self.assertLessEqual(len(row["final_resident"]), capacity)
                    self.assertEqual(row["final_resident"], sorted(set(row["final_resident"])))

    def test_ranking_and_separate_offline_baseline(self):
        steps = [[A], [A], [A], [B], [C], [D], [E], [A]]
        report = mod.compare_policies(steps, capacity_experts=2)
        self.assertIs(report["is_simulation_not_measured"], True)
        ranking = report["ranking"]
        self.assertEqual([r["hit_rate"] for r in ranking], [4 / 8, 3 / 8, 3 / 8, 2 / 8])
        self.assertEqual([r["demand_loads"] for r in ranking], [4, 5, 5, 6])
        self.assertEqual(
            [(r["policy"], r["prefetch_next"]) for r in ranking],
            [("lfu", True), ("lru", True), ("lfu", False), ("lru", False)],
        )
        self.assertEqual(report["recommended"], ranking[0])
        baseline = mod.belady_min_simulate(steps, capacity_experts=2)
        self.assertEqual(report["belady_min"], baseline)
        self.assertEqual(report["belady_min"]["demand_loads"], 5)
        self.assertEqual(ranking[0]["total_weight_transfers"], 5)

    def test_custom_policy_subset(self):
        report = mod.compare_policies(
            [[A], [B]], capacity_experts=2, policies=("lfu",), prefetch_options=(False,)
        )
        self.assertEqual(len(report["ranking"]), 1)
        self.assertEqual(report["recommended"]["policy"], "lfu")
        self.assertIs(report["recommended"]["prefetch_next"], False)
        empty = mod.compare_policies([[A]], capacity_experts=1, policies=())
        self.assertIsNone(empty["recommended"])


class CacheBoundaryTests(unittest.TestCase):
    def test_oversized_cache_never_reloads_a_resident(self):
        experts = [(layer, i) for layer in range(64) for i in range(32)]
        sweep = [experts[i:i + 8] for i in range(0, len(experts), 8)]
        steps = sweep * 8
        report = mod.compare_policies(steps, capacity_experts=4096)
        for row in report["ranking"] + [report["belady_min"]]:
            with self.subTest(policy=row["policy"], prefetch=row.get("prefetch_next", False)):
                self.assertEqual(row["accesses"], 16384)
                self.assertEqual(row["total_weight_transfers"], 2048)
                self.assertEqual(row["demand_loads"] + row["prefetch_loads"], 2048)
                self.assertEqual(row["final_resident"], experts)

    def test_second_pass_hits_every_expert(self):
        steps = [[A, B], [C], [D, E], [A]]
        for policy in ("lru", "lfu"):
            with self.subTest(policy=policy):
                first = mod.simulate_cache(steps, capacity_experts=5, policy=policy)
                both = mod.simulate_cache(steps * 2, capacity_experts=5, policy=policy)
                # Subtract the cold prefix to isolate the warm half of one run.
                second_hits = both["hits"] - first["hits"]
                second_accesses = both["accesses"] - first["accesses"]
                self.assertEqual(first["hit_rate"], 1 / 6)
                self.assertEqual(second_accesses, 6)
                self.assertEqual(second_hits, second_accesses)
                self.assertEqual(both["demand_loads"], first["demand_loads"])
                self.assertEqual(both["hit_rate"], 7 / 12)
                self.assertGreater(second_hits / second_accesses, first["hit_rate"])

    def test_same_expert_number_in_different_layers_uses_separate_slots(self):
        x, y, z = (0, 7), (1, 7), (2, 7)
        steps = mod.validate_steps([[x, y], [x], [z], [x]], top_k=2, num_experts=8)
        report = mod.compare_policies(steps, capacity_experts=2, prefetch_options=(False,))
        for row in report["ranking"] + [report["belady_min"]]:
            with self.subTest(policy=row["policy"]):
                self.assertEqual(row["misses"], 3)
                self.assertEqual(row["hits"], 2)
                self.assertEqual(row["final_resident"], [x, z])

    def test_sequential_cycles_prefetch_shifts_demand_to_earlier_transfers(self):
        steps = [[A], [B], [C], [D]] * 3
        # Three slots thrash on each cycle. Four hold the whole working set.
        for capacity, transfers in ((3, 12), (4, 4)):
            for policy in ("lru", "lfu"):
                with self.subTest(capacity=capacity, policy=policy):
                    options = dict(capacity_experts=capacity, policy=policy)
                    demand = mod.simulate_cache(steps, **options)
                    ahead = mod.simulate_cache(steps, **options, prefetch_next=True)
                    self.assertEqual(demand["demand_loads"], transfers)
                    self.assertEqual(demand["prefetch_loads"], 0)
                    self.assertEqual(ahead["prefetch_loads"], capacity - 1)
                    self.assertEqual(ahead["demand_loads"], transfers - (capacity - 1))
                    self.assertEqual(ahead["total_weight_transfers"], transfers)
                    self.assertEqual(ahead["hits"] - demand["hits"], ahead["prefetch_loads"])
                    self.assertGreater(ahead["hit_rate"], demand["hit_rate"])
                    self.assertAlmostEqual(
                        ahead["hit_rate"] - demand["hit_rate"], (capacity - 1) / len(steps)
                    )

    def test_boolean_values_are_rejected_for_numeric_parameters(self):
        for flag in (False, True):
            for run in (mod.simulate_cache, mod.belady_min_simulate, mod.compare_policies):
                with self.subTest(flag=flag, function=run.__name__), self.assertRaises(ValueError):
                    run([[A]], capacity_experts=flag)
            with self.subTest(flag=flag):
                with self.assertRaises(ValueError):
                    mod.simulate_cache([[A]], capacity_experts=1, policy="lfu", lfu_decay=flag)
                with self.assertRaises(ValueError):
                    mod.validate_steps([[A]], top_k=flag, num_experts=2)
                with self.assertRaises(ValueError):
                    mod.validate_steps([[A]], top_k=1, num_experts=flag)
                for pair in ((flag, 0), (0, flag)):
                    with self.assertRaises(ValueError):
                        mod.simulate_cache([[pair]], capacity_experts=1)
            for field in MemoryBudgetTests.model:
                with self.subTest(flag=flag, field=field), self.assertRaises(ValueError):
                    mod.plan_expert_memory_budget(**(MemoryBudgetTests.model | {field: flag}))


if __name__ == "__main__":
    unittest.main()
