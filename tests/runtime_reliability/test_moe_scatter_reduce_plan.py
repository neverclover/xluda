"""CPU dispatch checks with an independent per-expert capacity reference."""

import importlib.util
import json
import math
import random
import unittest
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from threading import Barrier


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "moe_scatter_reduce_plan", ROOT / "tools" / "moe_scatter_reduce_plan.py"
)
moe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(moe)


def _mixed_plan(capacity=2, tile_m=3):
    return moe.plan_expert_dispatch(
        [[2, 0], [0, 1], [2, 1, 0], [0, 3, 1], [3, 2], []],
        [[0.5, 0.25], [1, 0.75], [3, 2, 1], [4, 5, 6], [7, 8], []],
        4, capacity=capacity, tile_m=tile_m,
    )


def _expert_vector(e, x):
    # Mix coordinates so that using the wrong expert or source row is visible.
    return [(e + 1.25) * value - (d + 1) * x[(d + 1) % 4] + e / 8
            for d, value in enumerate(x)]


def _accumulate(out, weight, vector):
    for d, value in enumerate(vector):
        out[d] += weight * value


def _direct(inputs, experts, weights, num_experts, capacity):
    accepted = set()
    for e in range(num_experts):
        candidates = [(t, j) for t, row in enumerate(experts)
                      for j, choice in enumerate(row) if choice == e]
        accepted.update(sorted(candidates)[:capacity])
    outputs = [[0.0] * 4 for _ in inputs]
    for t, row in enumerate(experts):
        for j, e in enumerate(row):
            if (t, j) in accepted:
                _accumulate(outputs[t], weights[t][j], _expert_vector(e, inputs[t]))
    return outputs, accepted


def _scatter(inputs, plan, maps, *, padded):
    offsets = plan["padded_expert_offsets" if padded else "expert_offsets"]
    gather = maps["gather_padded_input_rows" if padded else "gather_grouped_input_rows"]
    grouped = [None] * plan["num_kept"]
    outputs = [[0.0] * 4 for _ in inputs]
    for e, (start, end) in enumerate(zip(offsets, offsets[1:])):
        for row in range(start, end):
            g = plan["padded_row_to_grouped"][row] if padded else row
            if g == -1:
                continue
            grouped[g] = _expert_vector(e, inputs[gather[row]])
            dest = maps["scatter_add_output_rows"][g]
            _accumulate(outputs[dest], maps["scatter_add_weights"][g], grouped[g])
    return outputs, grouped


class DispatchTests(unittest.TestCase):
    def test_manual_layout_and_inverse(self):
        plan = moe.plan_expert_dispatch(
            [[2, 0], [0, 1]], [[0.5, 0.25], [1.0, 0.75]], 3, capacity=None, tile_m=2
        )
        self.assertEqual(plan["num_tokens"], 2)
        self.assertEqual(plan["num_experts"], 3)
        self.assertEqual(plan["k_flat_total"], 4)
        self.assertEqual(plan["num_kept"], 4)
        self.assertEqual(plan["num_dropped"], 0)
        # Expert 0 sees token 0 at slot 1 before token 1 at slot 0.
        expected = [
            {"index": 0, "expert": 0, "token": 0, "slot": 1, "weight": 0.25},
            {"index": 1, "expert": 0, "token": 1, "slot": 0, "weight": 1.0},
            {"index": 2, "expert": 1, "token": 1, "slot": 1, "weight": 0.75},
            {"index": 3, "expert": 2, "token": 0, "slot": 0, "weight": 0.5},
        ]
        self.assertEqual(plan["grouped_positions"], expected)
        self.assertEqual(plan["sorted_assignments"], [
            dict(entry, kept=True, grouped_pos=i) for i, entry in enumerate(expected)
        ])
        self.assertEqual(plan["expert_offsets"], [0, 2, 3, 4])
        self.assertEqual(plan["padded_expert_offsets"], [0, 2, 4, 6])
        self.assertEqual(plan["padded_num_rows"], 6)
        self.assertEqual(plan["padded_row_to_grouped"], [0, 1, 2, -1, 3, -1])
        self.assertEqual(plan["grouped_row_to_padded"], [0, 1, 2, 4])
        self.assertEqual(plan["token_combine_map"], [
            {"kept_pairs": [(3, 0.5), (0, 0.25)], "dropped_pairs": [], "total_weight": 0.75},
            {"kept_pairs": [(1, 1.0), (2, 0.75)], "dropped_pairs": [], "total_weight": 1.75},
        ])
        maps = moe.build_scatter_index_maps(plan)
        self.assertEqual(maps["gather_grouped_input_rows"], [0, 1, 1, 0])
        self.assertEqual(maps["gather_padded_input_rows"], [0, 1, 1, -1, 0, -1])
        self.assertEqual(maps["scatter_add_output_rows"], [0, 1, 1, 0])
        self.assertEqual(maps["scatter_add_weights"], [0.25, 1.0, 0.75, 0.5])
        self.assertEqual(moe.verify_plan_invariants(plan), [])

    def test_empty_batch_complete_schema(self):
        plan = moe.plan_expert_dispatch([], (), 3, capacity=2, tile_m=8)
        self.assertEqual(plan, {
            "num_tokens": 0, "num_experts": 3, "k_flat_total": 0,
            "num_kept": 0, "num_dropped": 0, "sorted_assignments": [],
            "grouped_positions": [], "expert_offsets": [0, 0, 0, 0],
            "padded_expert_offsets": [0, 0, 0, 0], "padded_num_rows": 0,
            "padded_row_to_grouped": [], "grouped_row_to_padded": [],
            "token_combine_map": [],
        })
        self.assertEqual(moe.build_scatter_index_maps(plan), {
            "gather_grouped_input_rows": [], "gather_padded_input_rows": [],
            "scatter_add_output_rows": [], "scatter_add_weights": [],
        })
        self.assertEqual(moe.verify_plan_invariants(plan), [])

    def test_all_tokens_inactive(self):
        plan = moe.plan_expert_dispatch([[], ()], [(), []], 2, tile_m=16)
        self.assertEqual(plan["num_tokens"], 2)
        self.assertEqual(plan["k_flat_total"], 0)
        self.assertEqual(plan["num_kept"], 0)
        self.assertEqual(plan["expert_offsets"], [0, 0, 0])
        self.assertEqual(plan["padded_expert_offsets"], [0, 0, 0])
        self.assertEqual(plan["padded_num_rows"], 0)
        self.assertEqual(plan["token_combine_map"], [
            {"kept_pairs": [], "dropped_pairs": [], "total_weight": 0.0},
            {"kept_pairs": [], "dropped_pairs": [], "total_weight": 0.0},
        ])
        self.assertIs(type(plan["token_combine_map"][0]["total_weight"]), float)
        self.assertEqual(moe.verify_plan_invariants(plan), [])

    def test_single_hot_expert_drops_three(self):
        plan = moe.plan_expert_dispatch([[0]] * 5, [[w] for w in range(1, 6)], 2,
                                        capacity=2, tile_m=4)
        self.assertEqual(plan["k_flat_total"], 5)
        self.assertEqual(plan["num_kept"], 2)
        self.assertEqual(plan["num_dropped"], 3)
        self.assertEqual(plan["expert_offsets"], [0, 2, 2])
        self.assertEqual(plan["padded_expert_offsets"], [0, 4, 4])
        self.assertEqual(plan["padded_row_to_grouped"], [0, 1, -1, -1])
        self.assertEqual([a["kept"] for a in plan["sorted_assignments"]],
                         [True, True, False, False, False])
        self.assertEqual([a["grouped_pos"] for a in plan["sorted_assignments"]],
                         [0, 1, None, None, None])
        self.assertEqual([a["token"] for a in plan["grouped_positions"]], [0, 1])
        for t in range(2, 5):
            entry = plan["token_combine_map"][t]
            self.assertEqual(entry["kept_pairs"], [])
            self.assertEqual(entry["dropped_pairs"], [(0, float(t + 1))])
            self.assertEqual(entry["total_weight"], 0.0)
        maps = moe.build_scatter_index_maps(plan)
        self.assertEqual(maps["scatter_add_output_rows"], [0, 1])
        self.assertEqual(maps["scatter_add_weights"], [1.0, 2.0])
        self.assertEqual(moe.verify_plan_invariants(plan), [])

    def test_independent_quotas_and_slot_order(self):
        plan = _mixed_plan()
        self.assertEqual(plan["k_flat_total"], 12)
        self.assertEqual(plan["num_kept"], 8)
        self.assertEqual(plan["num_dropped"], 4)
        self.assertEqual(plan["expert_offsets"], [0, 2, 4, 6, 8])
        self.assertEqual(plan["padded_expert_offsets"], [0, 3, 6, 9, 12])
        self.assertEqual(plan["grouped_row_to_padded"], [0, 1, 3, 4, 6, 7, 9, 10])
        self.assertEqual([a["index"] for a in plan["sorted_assignments"]], list(range(12)))
        self.assertEqual([a["index"] for a in plan["grouped_positions"]], list(range(8)))
        self.assertEqual([a["grouped_pos"] for a in plan["sorted_assignments"]],
                         [0, 1, None, None, 2, 3, None, 4, 5, None, 6, 7])
        entries = plan["token_combine_map"]
        self.assertEqual(entries[2]["kept_pairs"], [(5, 3.0), (3, 2.0)])
        self.assertEqual(entries[2]["dropped_pairs"], [(2, 1.0)])
        self.assertEqual(entries[2]["total_weight"], 5.0)
        self.assertEqual(entries[3]["kept_pairs"], [(6, 5.0)])
        self.assertEqual(entries[3]["dropped_pairs"], [(0, 4.0), (2, 6.0)])
        self.assertEqual(entries[4]["kept_pairs"], [(7, 7.0)])
        self.assertEqual(entries[4]["dropped_pairs"], [(1, 8.0)])
        self.assertEqual(entries[5]["total_weight"], 0.0)
        maps = moe.build_scatter_index_maps(plan)
        self.assertEqual(maps["gather_grouped_input_rows"], [0, 1, 1, 2, 0, 2, 3, 4])
        self.assertEqual(maps["gather_padded_input_rows"], [0, 1, -1, 1, 2, -1, 0, 2, -1, 3, 4, -1])
        self.assertEqual(maps["scatter_add_weights"], [0.25, 1.0, 0.75, 2.0, 0.5, 3.0, 5.0, 7.0])
        self.assertEqual(moe.verify_plan_invariants(plan), [])

    def test_capacity_sweep(self):
        for cap, kept in ((1, 4), (2, 8), (3, 11), (4, 12), (10, 12), (None, 12)):
            with self.subTest(cap=cap):
                plan = _mixed_plan(cap)
                self.assertEqual(plan["num_kept"], kept)
                self.assertEqual(plan["num_dropped"], 12 - kept)
                self.assertEqual(len(plan["grouped_positions"]), kept)
                self.assertEqual(sum(a["kept"] for a in plan["sorted_assignments"]), kept)
                self.assertEqual(moe.verify_plan_invariants(plan), [])
        self.assertEqual(_mixed_plan(4), _mixed_plan(None))

    def test_unit_tile_and_unused_experts(self):
        plan = moe.plan_expert_dispatch(((3, 1), (), (1,)), ((-2, 0), (), (1.5,)), 5)
        self.assertEqual(plan["expert_offsets"], [0, 0, 2, 2, 3, 3])
        self.assertEqual(plan["padded_expert_offsets"], plan["expert_offsets"])
        self.assertEqual(plan["padded_num_rows"], 3)
        self.assertEqual(plan["grouped_row_to_padded"], [0, 1, 2])
        self.assertEqual(plan["padded_row_to_grouped"], [0, 1, 2])
        self.assertEqual(plan["token_combine_map"][0]["kept_pairs"], [(2, -2.0), (0, 0.0)])
        self.assertEqual(plan["token_combine_map"][0]["total_weight"], -2.0)
        maps = moe.build_scatter_index_maps(plan)
        self.assertEqual(maps["gather_padded_input_rows"], [0, 2, 0])
        self.assertEqual(maps["scatter_add_weights"], [0.0, 1.5, -2.0])
        self.assertTrue(all(type(w) is float for w in maps["scatter_add_weights"]))
        self.assertEqual(moe.verify_plan_invariants(plan), [])

    def test_partial_tiles_and_empty_segments(self):
        plan = moe.plan_expert_dispatch([[1, 3], [1], [1], [1]], [[1, 1], [1], [1], [1]],
                                        5, tile_m=3)
        self.assertEqual(plan["expert_offsets"], [0, 0, 4, 4, 5, 5])
        self.assertEqual(plan["padded_expert_offsets"], [0, 0, 6, 6, 9, 9])
        self.assertEqual(plan["grouped_row_to_padded"], [0, 1, 2, 3, 6])
        self.assertEqual(plan["padded_row_to_grouped"], [0, 1, 2, 3, -1, -1, 4, -1, -1])
        self.assertEqual(moe.verify_plan_invariants(plan), [])

    def test_numerical_equivalence(self):
        rng = random.Random(7)
        num_experts = 6
        for n in (0, 1, 5, 20):
            inputs = [[rng.uniform(-2, 2) for _ in range(4)] for _ in range(n)]
            experts = [rng.sample(range(num_experts), rng.randrange(num_experts + 1))
                       for _ in range(n)]
            weights = [[rng.uniform(-1, 1) for _ in row] for row in experts]
            for cap in (None, 1, 2, 5):
                reference, accepted = _direct(inputs, experts, weights, num_experts, cap)
                for tile in (1, 2, 3, 8):
                    with self.subTest(n=n, capacity=cap, tile=tile):
                        plan = moe.plan_expert_dispatch(experts, weights, num_experts,
                                                        capacity=cap, tile_m=tile)
                        self.assertEqual(moe.verify_plan_invariants(plan), [])
                        self.assertEqual(plan["num_kept"], len(accepted))
                        actual_pairs = {(a["token"], a["slot"])
                                        for a in plan["grouped_positions"]}
                        self.assertEqual(actual_pairs, accepted)
                        expected_offsets = [0]
                        for e in range(num_experts):
                            count = sum(experts[t][j] == e for t, j in accepted)
                            width = math.ceil(count / tile) * tile
                            expected_offsets.append(expected_offsets[-1] + width)
                        self.assertEqual(plan["padded_expert_offsets"], expected_offsets)
                        maps = moe.build_scatter_index_maps(plan)
                        for p, g in enumerate(plan["padded_row_to_grouped"]):
                            source = maps["gather_padded_input_rows"][p]
                            if g == -1:
                                self.assertEqual(source, -1)
                                self.assertIs(type(g), int)
                            else:
                                self.assertEqual(source, maps["gather_grouped_input_rows"][g])
                                self.assertEqual(plan["grouped_row_to_padded"][g], p)
                        compact, grouped = _scatter(inputs, plan, maps, padded=False)
                        padded, real_rows = _scatter(inputs, plan, maps, padded=True)
                        self.assertEqual(real_rows, grouped)
                        self.assertEqual(compact, padded)
                        combined = [[0.0] * 4 for _ in range(n)]
                        for t, entry in enumerate(plan["token_combine_map"]):
                            for g, weight in entry["kept_pairs"]:
                                _accumulate(combined[t], weight, grouped[g])
                            self.assertEqual(entry["total_weight"],
                                             sum((w for _, w in entry["kept_pairs"]), 0.0))
                        self.assertEqual(combined, reference)
                        for actual in (compact, padded, combined):
                            self.assertEqual(len(actual), n)
                            for t in range(n):
                                self.assertEqual(len(actual[t]), 4)
                                for d in range(4):
                                    self.assertLess(abs(actual[t][d] - reference[t][d]), 1e-9)

    def test_invalid_experts(self):
        for row in ([0, 0], [1, 0, 1], [-1], [2], [True], [False], [1.0], ["0"], [None]):
            with self.subTest(row=row), self.assertRaises(ValueError):
                moe.plan_expert_dispatch([row], [[1] * len(row)], 2)

    def test_invalid_weights_even_if_dropped(self):
        for w in (math.nan, math.inf, -math.inf, True, False, None, "1", 1j, 10**400):
            with self.subTest(weight=w), self.assertRaises(ValueError):
                moe.plan_expert_dispatch([[0], [0]], [[1], [w]], 1, capacity=1)

    def test_large_weight_totals(self):
        with self.assertRaises(ValueError):
            moe.plan_expert_dispatch([[0, 1]], [[1e308, 1e308]], 2)
        plan = moe.plan_expert_dispatch([[0, 1, 2]], [[1e308, 1e308, -1e308]], 3)
        self.assertEqual(plan["token_combine_map"][0]["total_weight"], 1e308)
        self.assertEqual(moe.verify_plan_invariants(plan), [])

    def test_invalid_shapes(self):
        for experts, weights in (
            (None, []), ([], {}), (range(0), []), ([], [()]), ([[0]], []),
            ([0], [[1]]), ([[0]], [1]), ([[]], [[1]]), ([[0]], [[]]),
            ([{}], [[]]), ([""], [[]]), ([[]], [""]), ([[0]], [None]),
        ):
            with self.subTest(experts=experts, weights=weights), self.assertRaises(ValueError):
                moe.plan_expert_dispatch(experts, weights, 2)

    def test_positive_integer_options(self):
        for invalid in (0, -1, True, False, 1.0, "2", []):
            with self.subTest(value=invalid):
                with self.assertRaises(ValueError):
                    moe.plan_expert_dispatch([], [], invalid)
                with self.assertRaises(ValueError):
                    moe.plan_expert_dispatch([], [], 1, tile_m=invalid)
                with self.assertRaises(ValueError):
                    moe.plan_expert_dispatch([], [], 1, capacity=invalid)
        with self.assertRaises(ValueError):
            moe.plan_expert_dispatch([], [], 1, tile_m=None)
        with self.assertRaises(ValueError):
            moe.plan_expert_dispatch([], [], None)

    def test_missing_or_malformed_plan(self):
        plan = _mixed_plan()
        for bad in (None, [], 0, "bad", {}):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    moe.build_scatter_index_maps(bad)
                errors = moe.verify_plan_invariants(bad)
                self.assertIsInstance(errors, list)
                self.assertGreater(len(errors), 0)
                self.assertIsInstance(errors[0], str)
                self.assertTrue(errors[0])
        for key in plan:
            with self.subTest(key=key):
                bad = plan.copy()
                del bad[key]
                with self.assertRaises(ValueError):
                    moe.build_scatter_index_maps(bad)
                self.assertTrue(moe.verify_plan_invariants(bad))
                self.assertTrue(moe.verify_plan_invariants({**plan, key: None}))
        del plan["grouped_positions"][0]["weight"]
        with self.assertRaises(ValueError):
            moe.build_scatter_index_maps(plan)
        self.assertTrue(moe.verify_plan_invariants(plan))

    def test_invalid_prefixes_and_counts(self):
        plan = _mixed_plan()
        for key, value in (
            ("expert_offsets", [1, 2, 4, 6, 8]), ("expert_offsets", [0, 4, 3, 6, 8]),
            ("expert_offsets", [0, 2, 4, 6, 7]), ("expert_offsets", [0, 2, 8]),
            ("padded_expert_offsets", [0, 3, 5, 9, 12]),
            ("padded_expert_offsets", [0, 3, 9, 6, 12]),
            ("padded_expert_offsets", [0, 3, 6, 9, 11]),
            ("num_kept", 7), ("num_dropped", 3), ("k_flat_total", 11),
            ("num_tokens", False), ("padded_num_rows", 13),
        ):
            with self.subTest(key=key, value=value):
                self.assertTrue(moe.verify_plan_invariants({**plan, key: value}))

    def test_invalid_gather_indices(self):
        for index in (-2, -1.0, True, 8):
            plan = _mixed_plan()
            plan["padded_row_to_grouped"][2] = index
            with self.subTest(index=index), self.assertRaises(ValueError):
                moe.build_scatter_index_maps(plan)
        for token in (-1, 6, False):
            plan = _mixed_plan()
            plan["grouped_positions"][0]["token"] = token
            with self.subTest(token=token), self.assertRaises(ValueError):
                moe.build_scatter_index_maps(plan)

    def test_padding_hole_with_consistent_inverse(self):
        plan = _mixed_plan()
        plan["padded_row_to_grouped"][1:3] = [-1, 1]
        plan["grouped_row_to_padded"][1] = 2
        self.assertTrue(moe.verify_plan_invariants(plan))
        plan = _mixed_plan()
        plan["grouped_row_to_padded"][1] = 0
        self.assertTrue(moe.verify_plan_invariants(plan))
        for bad in (-1.0, 0, None, -2):
            plan = _mixed_plan()
            plan["padded_row_to_grouped"][2] = bad
            self.assertTrue(moe.verify_plan_invariants(plan))

    def test_incompatible_tile_sizes_with_valid_inverses(self):
        plan = moe.plan_expert_dispatch([[0, 1]], [[1, 2]], 2, tile_m=2)
        plan["padded_expert_offsets"] = [0, 2, 5]
        plan["padded_num_rows"] = 5
        plan["padded_row_to_grouped"].append(-1)
        self.assertEqual(plan["grouped_row_to_padded"], [0, 2])
        self.assertTrue(moe.verify_plan_invariants(plan))

    def test_corrupted_audit_and_combine(self):
        for key, i, field, value in (
            ("sorted_assignments", 0, "kept", False),
            ("sorted_assignments", 2, "grouped_pos", 2),
            ("sorted_assignments", 1, "token", 0),
            ("sorted_assignments", 1, "slot", 7),
            ("grouped_positions", 0, "index", 1),
            ("grouped_positions", 1, "weight", 0.125),
            ("token_combine_map", 1, "kept_pairs", [(True, 1.0), (2, 0.75)]),
            ("token_combine_map", 1, "kept_pairs", [(1, True), (2, 0.75)]),
            ("token_combine_map", 2, "kept_pairs", [(3, 2.0), (5, 3.0)]),
            ("token_combine_map", 4, "dropped_pairs", []),
            ("token_combine_map", 3, "total_weight", math.nan),
            ("token_combine_map", 5, "total_weight", 1e-9),
        ):
            with self.subTest(key=key, i=i, field=field):
                plan = _mixed_plan()
                plan[key][i][field] = value
                self.assertTrue(moe.verify_plan_invariants(plan))
        plan = _mixed_plan()
        plan["token_combine_map"][5]["total_weight"] = 0.5e-9
        self.assertEqual(moe.verify_plan_invariants(plan), [])

    def test_determinism_and_no_mutation(self):
        rng = random.Random(7)
        experts = [rng.sample(range(9), 6) for _ in range(24)]
        weights = [[rng.random() for _ in row] for row in experts]
        before = deepcopy((experts, weights))
        first = moe.plan_expert_dispatch(experts, weights, 9, capacity=5, tile_m=4)
        second = moe.plan_expert_dispatch(experts, weights, 9, capacity=5, tile_m=4)
        self.assertEqual((experts, weights), before)
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True))
        maps = moe.build_scatter_index_maps(first)
        self.assertEqual(moe.verify_plan_invariants(first), [])
        maps["scatter_add_output_rows"][0] = -1
        self.assertGreaterEqual(maps["gather_grouped_input_rows"][0], 0)
        self.assertEqual(first, second)
        first["grouped_positions"][0]["weight"] = -1.0
        self.assertNotEqual(first, second)
        self.assertEqual(moe.verify_plan_invariants(second), [])

    def test_eight_concurrent_callers(self):
        barrier = Barrier(8, timeout=30)

        def run():
            barrier.wait()
            plan = _mixed_plan()
            return plan, moe.build_scatter_index_maps(plan), moe.verify_plan_invariants(plan)

        expected = _mixed_plan()
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(run) for _ in range(8)]
            for future in futures:
                plan, maps, errors = future.result()
                self.assertEqual(plan, expected)
                self.assertEqual(maps, moe.build_scatter_index_maps(expected))
                self.assertEqual(errors, [])


class DispatchBoundaryTests(unittest.TestCase):
    @staticmethod
    def _plan_for_counts(counts, **options):
        # Expert e is active for exactly the first counts[e] tokens.
        experts = [[e for e, count in enumerate(counts) if t < count]
                   for t in range(max(counts))]
        weights = [[1.0] * len(row) for row in experts]
        return moe.plan_expert_dispatch(experts, weights, len(counts), **options)

    def test_large_random_dispatch(self):
        rng = random.Random(2027)
        n, num_experts = 500, 16
        experts = [rng.sample(range(num_experts), rng.randrange(num_experts + 1))
                   for _ in range(n)]
        weights = [[rng.uniform(-1, 1) for _ in row] for row in experts]
        counts = [sum(e in row for row in experts) for e in range(num_experts)]
        for capacity in (1, 128, 250, None):
            for tile in (1, 4, 8, 16):
                with self.subTest(capacity=capacity, tile=tile):
                    plan = moe.plan_expert_dispatch(experts, weights, num_experts,
                                                    capacity=capacity, tile_m=tile)
                    self.assertEqual(moe.verify_plan_invariants(plan), [])
                    self.assertEqual(plan["num_tokens"], n)
                    self.assertEqual(plan["num_experts"], num_experts)
                    self.assertEqual(plan["k_flat_total"], sum(counts))
                    self.assertEqual(plan["num_kept"] + plan["num_dropped"],
                                     plan["k_flat_total"])
                    kept = [min(c, capacity) if capacity is not None else c for c in counts]
                    self.assertEqual(plan["num_kept"], sum(kept))
                    self.assertEqual(plan["padded_num_rows"],
                                     sum(math.ceil(c / tile) * tile for c in kept))
                    maps = moe.build_scatter_index_maps(plan)
                    self.assertEqual(len(maps["scatter_add_weights"]), sum(kept))
                    self.assertEqual(maps["gather_padded_input_rows"].count(-1),
                                     plan["padded_num_rows"] - sum(kept))

    def test_tile_rounding_at_segment_boundaries(self):
        counts = [0, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33]
        for tile in (1, 4, 8, 16):
            with self.subTest(tile=tile):
                plan = self._plan_for_counts(counts, tile_m=tile)
                self.assertEqual(moe.verify_plan_invariants(plan), [])
                widths = [math.ceil(c / tile) * tile for c in counts]
                self.assertEqual(plan["padded_num_rows"], sum(widths))
                offsets = plan["padded_expert_offsets"]
                self.assertEqual([b - a for a, b in zip(offsets, offsets[1:])], widths)
                for e, count in enumerate(counts):
                    start, end = offsets[e:e + 2]
                    rows = plan["padded_row_to_grouped"][start:end]
                    self.assertEqual(rows[count:], [-1] * (widths[e] - count))
                    first = sum(counts[:e])
                    self.assertEqual(rows[:count], list(range(first, first + count)))

    def test_capacity_monotonicity_and_saturation(self):
        counts = [7, 0, 1, 3, 5, 2, 7]
        peak = max(counts)
        with self.assertRaises(ValueError):
            self._plan_for_counts(counts, capacity=0)
        previous_kept, previous_dropped = 0, sum(counts)
        unlimited = self._plan_for_counts(counts)
        for capacity in (1, 2, peak - 1, peak, peak * 1000):
            with self.subTest(capacity=capacity):
                plan = self._plan_for_counts(counts, capacity=capacity)
                self.assertEqual(moe.verify_plan_invariants(plan), [])
                self.assertGreaterEqual(plan["num_kept"], previous_kept)
                self.assertLessEqual(plan["num_dropped"], previous_dropped)
                self.assertEqual(plan["num_kept"], sum(min(c, capacity) for c in counts))
                self.assertEqual(plan["num_dropped"], sum(max(c - capacity, 0) for c in counts))
                if capacity >= peak:
                    self.assertEqual(plan, unlimited)
                previous_kept, previous_dropped = plan["num_kept"], plan["num_dropped"]

    def test_combine_preserves_strict_slot_order_after_drops(self):
        experts = [[4, 1], [1, 4], [5, 4, 2, 1, 3, 0], [2, 5, 4, 0, 3, 1], [0, 5], []]
        weights = [[float(10 * t + j) for j in range(len(row))]
                   for t, row in enumerate(experts)]
        plan = moe.plan_expert_dispatch(experts, weights, 6, capacity=2, tile_m=4)
        self.assertEqual(moe.verify_plan_invariants(plan), [])
        expected_slots = [[0, 1], [0, 1], [0, 2, 4, 5], [0, 1, 3, 4], [], []]
        for t, entry in enumerate(plan["token_combine_map"]):
            slots = []
            for g, weight in entry["kept_pairs"]:
                choice = plan["grouped_positions"][g]
                j = choice["slot"]
                self.assertEqual(choice["token"], t)
                self.assertEqual(choice["expert"], experts[t][j])
                self.assertEqual(weight, weights[t][j])
                slots.append(j)
            self.assertEqual(slots, expected_slots[t])
            for left, right in zip(slots, slots[1:]):
                self.assertLess(left, right)

    def test_maps_reject_missing_or_inconsistent_kept_counts(self):
        plan = _mixed_plan()
        for field in ("num_kept", "grouped_positions", "padded_row_to_grouped"):
            incomplete = plan.copy()
            del incomplete[field]
            with self.subTest(missing=field), self.assertRaises(ValueError):
                moe.build_scatter_index_maps(incomplete)
        for kept in (plan["num_kept"] - 1, plan["num_kept"] + 1):
            with self.subTest(kept=kept), self.assertRaises(ValueError):
                moe.build_scatter_index_maps(dict(plan, num_kept=kept))
            # Keep the arithmetic consistent while reporting the wrong row count.
            adjusted = dict(plan, num_kept=kept, num_dropped=plan["k_flat_total"] - kept)
            with self.subTest(adjusted=kept), self.assertRaises(ValueError):
                moe.build_scatter_index_maps(adjusted)

    def test_maps_reject_malformed_row_dimensions(self):
        plan = _mixed_plan()
        for field, value in (
            ("padded_num_rows", plan["padded_num_rows"] + 1),
            ("padded_row_to_grouped", plan["padded_row_to_grouped"][:-1]),
            ("grouped_row_to_padded", plan["grouped_row_to_padded"][:-1]),
            ("num_kept", float(plan["num_kept"])),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                moe.build_scatter_index_maps({**plan, field: value})
        for count in (0, 1):
            small = self._plan_for_counts([count])
            with self.subTest(count=count), self.assertRaises(ValueError):
                moe.build_scatter_index_maps(dict(small, num_kept=bool(count)))

    def test_maps_reject_redirected_padding_with_unchanged_lengths(self):
        plan = moe.plan_expert_dispatch([[0], [1]], [[1.0], [2.0]], 2, tile_m=4)
        maps = moe.build_scatter_index_maps(plan)
        self.assertEqual(maps["gather_padded_input_rows"], [0, -1, -1, -1, 1, -1, -1, -1])
        plan["padded_row_to_grouped"][3] = 1
        with self.assertRaises(ValueError):
            moe.build_scatter_index_maps(plan)


if __name__ == "__main__":
    unittest.main()
