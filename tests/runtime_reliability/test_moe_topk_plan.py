"""Pure CPU contract tests for the Track 2E MoE routing reference."""

import copy
import importlib.util
import math
import random
import sys
import unittest
from itertools import accumulate, product
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "tools/moe_topk_plan.py"
spec = importlib.util.spec_from_file_location("_runtime_reliability_moe_topk_plan", TARGET)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


class SoftmaxAndSelectionTests(unittest.TestCase):
    def test_softmax_hand_computed_probabilities(self):
        self.assertEqual(mod.stable_softmax([3.0] * 4), [0.25] * 4)
        self.assertEqual(mod.stable_softmax([1000.0, 1000.0]), [0.5, 0.5])
        logits = [0.0, math.log(3.0)]
        original = logits.copy()
        probs = mod.stable_softmax(logits)
        self.assertEqual(logits, original)
        self.assertAlmostEqual(probs[0], 0.25, delta=1e-12)
        self.assertAlmostEqual(probs[1], 0.75, delta=1e-12)
        self.assertEqual(mod.stable_softmax((-4,)), [1.0])

    def test_large_mixed_logits_retain_their_difference(self):
        probs = mod.stable_softmax([float(2**53), 2**53 + 1])
        self.assertAlmostEqual(probs[0], 1 / (1 + math.e), delta=1e-12)
        self.assertAlmostEqual(probs[1], math.e / (1 + math.e), delta=1e-12)

    def test_softmax_stays_positive_even_if_exp_or_division_underflows(self):
        for logits in ([0, 0, -745, -1000], [1e308, -1e308], [10**400, 1]):
            with self.subTest(logits=logits):
                probs = mod.stable_softmax(logits)
                self.assertEqual(len(probs), len(logits))
                self.assertLess(abs(sum(probs) - 1.0), 1e-12)
                for prob in probs:
                    self.assertGreater(prob, 0.0)

    def test_softmax_rejects_invalid_logits(self):
        for logits in ([], [math.nan], [math.inf], [0, -math.inf]):
            with self.subTest(logits=logits), self.assertRaises(ValueError):
                mod.stable_softmax(logits)
        for logits in (["a"], [True], [1.0, False], "12", None):
            with self.subTest(logits=logits), self.assertRaises(TypeError):
                mod.stable_softmax(logits)

    def test_selection_ties_and_cutoff_favor_smaller_expert_index(self):
        probs = [0.2, 0.3, 0.3, 0.2]
        self.assertEqual(mod.select_topk(probs, 2), [(1, 0.3), (2, 0.3)])
        self.assertEqual(mod.select_topk(probs, 1), [(1, 0.3)])
        self.assertEqual(mod.select_topk(probs, 3), [(1, 0.3), (2, 0.3), (0, 0.2)])
        self.assertEqual(probs, [0.2, 0.3, 0.3, 0.2])
        self.assertEqual(mod.select_topk((0.0, 1.0), 2), [(1, 1.0), (0, 0.0)])

    def test_selection_rejects_invalid_k_and_probabilities(self):
        for k in (0, -1, 3, True, False, 1.5):
            with self.subTest(k=k), self.assertRaises(ValueError):
                mod.select_topk([0.5, 0.5], k)
        for probs in ([], [0.9, -0.1], [math.inf], [-math.inf], [math.nan]):
            with self.subTest(probs=probs), self.assertRaises(ValueError):
                mod.select_topk(probs, 1)
        for prob in (True, "0.1", None):
            with self.subTest(prob=prob), self.assertRaises(TypeError):
                mod.select_topk([prob], 1)


class RoutingTests(unittest.TestCase):
    # Expert choices in rank order are (2, 0), (3, 0), (0, 2).
    logits = [[1, 0, 2, 0], [1, 0, 0, 2], [2, 0, 1, 0]]

    def test_top_one_raw_probability_and_normalized_weight(self):
        matrix = [[0.0, 2.0]]
        normalized = mod.route_tokens(matrix, 1)
        raw = mod.route_tokens(matrix, 1, renormalize=False)
        expected = math.exp(2) / (1 + math.exp(2))
        self.assertIs(normalized["renormalize"], True)
        self.assertIs(raw["renormalize"], False)
        self.assertEqual(
            normalized["accepted"],
            [{"token_idx": 0, "expert_idx": 1, "weight": 1.0, "rank": 0}],
        )
        self.assertEqual(normalized["token_accepted_weight_sums"], [1.0])
        self.assertAlmostEqual(raw["accepted"][0]["weight"], expected, delta=1e-12)
        self.assertAlmostEqual(raw["token_accepted_weight_sums"][0], expected, delta=1e-12)

    def test_top_two_uses_selected_mass_or_full_softmax(self):
        matrix = [[0, math.log(2), math.log(4)], [math.log(4), 0, math.log(2)]]
        for renormalize, denominator in ((True, 6), (False, 7)):
            with self.subTest(renormalize=renormalize):
                result = mod.route_tokens(matrix, 2, renormalize=renormalize)
                self.assertEqual(len(result["accepted"]), 4)
                for item in result["accepted"]:
                    expected = (4, 2)[item["rank"]] / denominator
                    self.assertAlmostEqual(item["weight"], expected, delta=1e-12)
                for mass in result["token_accepted_weight_sums"]:
                    self.assertAlmostEqual(mass, 6 / denominator, delta=1e-12)
                    if not renormalize:
                        self.assertLess(mass, 1.0)

    def test_uncapped_histogram_and_grouped_offsets(self):
        plan = mod.route_tokens(self.logits, 2)
        self.assertEqual(plan["num_tokens"], 3)
        self.assertEqual(plan["num_experts"], 4)
        self.assertEqual(plan["top_k"], 2)
        self.assertIsNone(plan["capacity_per_expert"])
        self.assertEqual(plan["dropped"], [])
        self.assertEqual(plan["total_dropped"], 0)
        self.assertEqual(plan["total_accepted"], 6)
        self.assertEqual(plan["expert_counts"], [3, 0, 2, 1])
        offsets = plan["expert_offsets"]
        self.assertEqual(len(offsets), 5)
        self.assertEqual(offsets, [0, 3, 3, 5, 6])
        self.assertEqual(offsets[-1], plan["total_accepted"])
        self.assertEqual(sum(plan["expert_counts"]), plan["total_accepted"])
        for expert, count in enumerate(plan["expert_counts"]):
            start, end = offsets[expert : expert + 2]
            self.assertEqual(end - start, count)
            group = plan["accepted"][start:end]
            self.assertEqual([item["expert_idx"] for item in group], [expert] * count)

    def test_capacity_prioritizes_rank_then_token_and_preserves_weights(self):
        plan = mod.route_tokens(self.logits, 2, capacity_per_expert=2)
        self.assertEqual(plan["capacity_per_expert"], 2)
        kept = [
            (a["rank"], a["token_idx"]) for a in plan["accepted"] if a["expert_idx"] == 0
        ]
        self.assertEqual(kept, [(0, 2), (1, 0)])
        self.assertEqual(plan["expert_counts"], [2, 0, 2, 1])
        self.assertEqual(plan["expert_offsets"], [0, 2, 2, 4, 5])
        self.assertEqual(plan["total_accepted"], 5)
        self.assertEqual(plan["total_dropped"], 1)
        self.assertEqual(plan["total_accepted"], len(plan["accepted"]))
        self.assertEqual(plan["total_dropped"], len(plan["dropped"]))
        self.assertEqual(
            plan["total_accepted"] + plan["total_dropped"],
            plan["num_tokens"] * plan["top_k"],
        )
        self.assertEqual(sum(plan["expert_counts"]), plan["total_accepted"])
        for count in plan["expert_counts"]:
            self.assertLessEqual(count, plan["capacity_per_expert"])

        dropped = plan["dropped"][0]
        self.assertEqual(set(dropped), {"token_idx", "expert_idx", "weight", "rank"})
        self.assertEqual(dropped["token_idx"], 1)
        self.assertEqual(dropped["expert_idx"], 0)
        self.assertEqual(dropped["rank"], 1)
        self.assertAlmostEqual(dropped["weight"], 1 / (1 + math.e), delta=1e-12)
        sums = plan["token_accepted_weight_sums"]
        self.assertEqual(len(sums), plan["num_tokens"])
        self.assertAlmostEqual(sums[0], 1.0, delta=1e-12)
        self.assertLess(sums[1], 1.0)
        self.assertAlmostEqual(sums[1], math.e / (1 + math.e), delta=1e-12)
        self.assertAlmostEqual(sums[2], 1.0, delta=1e-12)
        uncapped = mod.route_tokens(self.logits, 2)
        self.assertCountEqual(plan["accepted"] + plan["dropped"], uncapped["accepted"])

    def test_all_choices_of_a_token_can_be_dropped_and_audited(self):
        matrix = [[0, 0, 0], [0, 0, 0]]
        plan = mod.route_tokens(matrix, 2, renormalize=False, capacity_per_expert=1)
        self.assertEqual(
            plan["dropped"],
            [
                {"token_idx": 1, "expert_idx": 0, "weight": 1 / 3, "rank": 0},
                {"token_idx": 1, "expert_idx": 1, "weight": 1 / 3, "rank": 1},
            ],
        )
        self.assertEqual(plan["total_dropped"], 2)
        self.assertEqual(plan["expert_counts"], [1, 1, 0])
        self.assertEqual(plan["token_accepted_weight_sums"], [2 / 3, 0.0])

    def test_expert_lists_sort_only_accepted_pairs_by_token(self):
        plan = mod.route_tokens(self.logits, 2, capacity_per_expert=2)
        groups = mod.build_expert_to_token_lists(plan)
        self.assertEqual(len(groups), plan["num_experts"])
        self.assertEqual([len(group) for group in groups], plan["expert_counts"])
        self.assertEqual(groups[1], [])
        token_lists = [[t for t, _ in group] for group in groups]
        self.assertEqual(token_lists, [[0, 2], [], [0, 2], [1]])
        self.assertCountEqual(
            [(e, t, w) for e, group in enumerate(groups) for t, w in group],
            [(a["expert_idx"], a["token_idx"], a["weight"]) for a in plan["accepted"]],
        )

    def test_expert_lists_reject_inconsistent_group_boundaries(self):
        plan = mod.route_tokens(self.logits, 2)
        plan["expert_offsets"][1] -= 1
        with self.assertRaisesRegex(ValueError, "expert 0"):
            mod.build_expert_to_token_lists(plan)

    def test_empty_batch_has_no_inferred_experts(self):
        plan = mod.route_tokens([], 7)
        self.assertEqual(plan["num_tokens"], 0)
        self.assertEqual(plan["num_experts"], 0)
        self.assertEqual(plan["top_k"], 7)
        self.assertEqual(plan["total_accepted"], 0)
        self.assertEqual(plan["total_dropped"], 0)
        self.assertEqual(plan["accepted"], [])
        self.assertEqual(plan["dropped"], [])
        self.assertEqual(plan["expert_counts"], [])
        self.assertEqual(plan["expert_offsets"], [0])
        self.assertEqual(plan["token_accepted_weight_sums"], [])
        self.assertEqual(mod.build_expert_to_token_lists(plan), [])

    def test_reserved_expert_count_does_not_change_weights_or_shape(self):
        plan = mod.route_tokens(self.logits, 2, num_experts_for_norm=4)
        self.assertEqual(plan, mod.route_tokens(self.logits, 2))
        empty = mod.route_tokens([], 2, num_experts_for_norm=4)
        self.assertEqual(empty["num_experts"], 0)
        with self.assertRaises(ValueError):
            mod.route_tokens(self.logits, 2, num_experts_for_norm=True)

    def test_invalid_shapes_and_options(self):
        for matrix in (None, ((1, 2),), [1], [[]], [[1, 2], [3]]):
            with self.subTest(matrix=matrix), self.assertRaises(ValueError):
                mod.route_tokens(matrix, 1)
        with self.assertRaises(ValueError):
            mod.route_tokens([[1, 2]], 3)
        for invalid in (0, -1, True, False, 1.5):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    mod.route_tokens([], invalid)
                with self.assertRaises(ValueError):
                    mod.route_tokens(self.logits, 2, capacity_per_expert=invalid)
        with self.assertRaises(TypeError):
            mod.route_tokens(self.logits, 2, renormalize=1)


class RoutingBoundaryTests(unittest.TestCase):
    def test_randomized_routing_invariants(self):
        rng = random.Random(1729)
        for case in range(50):
            n = rng.randint(1, 40)
            experts = rng.randint(1, 12)
            k = rng.randint(1, experts)
            matrix = [[rng.randint(-4, 4) for _ in range(experts)] for _ in range(n)]
            # Rank the small integer logits directly, including ties.
            choices = [sorted(range(experts), key=row.__getitem__, reverse=True)[:k]
                       for row in matrix]
            capacities = (None, rng.randint(1, n))
            for normalize, cap in product((False, True), capacities):
                with self.subTest(
                    case=case, n=n, experts=experts, k=k, renormalize=normalize, capacity=cap
                ):
                    plan = mod.route_tokens(
                        matrix,
                        k,
                        renormalize=normalize,
                        capacity_per_expert=cap,
                        num_experts_for_norm=experts if case % 2 else None,
                    )
                    accepted, dropped = plan["accepted"], plan["dropped"]
                    self.assertEqual(plan["num_tokens"], n)
                    self.assertEqual(plan["num_experts"], experts)
                    self.assertEqual(plan["top_k"], k)
                    self.assertIs(plan["renormalize"], normalize)
                    self.assertEqual(plan["capacity_per_expert"], cap)
                    self.assertEqual(plan["total_accepted"], len(accepted))
                    self.assertEqual(plan["total_dropped"], len(dropped))
                    self.assertEqual(len(accepted) + len(dropped), n * k)
                    self.assertCountEqual(
                        [(a["token_idx"], a["rank"]) for a in accepted + dropped],
                        product(range(n), range(k)),
                    )

                    # Admit in rank-major order independently of expert grouping.
                    counts = [0] * experts
                    kept = set()
                    for rank, token in product(range(k), range(n)):
                        expert = choices[token][rank]
                        if cap is None or counts[expert] < cap:
                            counts[expert] += 1
                            kept.add((token, rank))
                    accepted_keys = {(a["token_idx"], a["rank"]) for a in accepted}
                    self.assertEqual(accepted_keys, kept)
                    self.assertEqual(plan["expert_counts"], counts)
                    offsets = list(accumulate(counts, initial=0))
                    self.assertEqual(plan["expert_offsets"], offsets)
                    self.assertEqual(sum(counts), len(accepted))
                    self.assertEqual(
                        [a["expert_idx"] for a in accepted],
                        [e for e, count in enumerate(counts) for _ in range(count)],
                    )

                    denominators = []
                    for row, top in zip(matrix, choices):
                        indices = top if normalize else range(experts)
                        denominators.append(math.fsum(math.exp(row[e]) for e in indices))
                    sums = [0.0] * n
                    for item in accepted + dropped:
                        token, rank = item["token_idx"], item["rank"]
                        expert = choices[token][rank]
                        self.assertEqual(item["expert_idx"], expert)
                        weight = math.exp(matrix[token][expert]) / denominators[token]
                        self.assertAlmostEqual(item["weight"], weight, delta=1e-12)
                        if (token, rank) in kept:
                            sums[token] += weight
                    actual_sums = plan["token_accepted_weight_sums"]
                    self.assertEqual(len(actual_sums), n)
                    for actual, expected in zip(actual_sums, sums):
                        self.assertAlmostEqual(actual, expected, delta=1e-12)

    def test_full_top_k_reaches_every_expert_once_per_token(self):
        matrix = [[3, 1, 0, 2], [0, 0, 0, 0], [2, 3, 1, 0]]
        n, experts = len(matrix), len(matrix[0])
        plan = mod.route_tokens(matrix, top_k=experts)
        self.assertEqual(plan["expert_counts"], [n] * experts)
        self.assertEqual(plan["total_accepted"], n * experts)
        self.assertEqual(plan["dropped"], [])
        for group in mod.build_expert_to_token_lists(plan):
            self.assertEqual([token for token, _ in group], list(range(n)))

    def test_large_capacity_matches_uncapped_plan_including_order(self):
        # Token 1 ranks expert 0 first, while token 0 ranks it second.
        matrix = [[1, 2, 0], [2, 1, 0], [1, 0, 2]]
        for normalize, cap in product((True, False), (len(matrix), 10**9)):
            with self.subTest(renormalize=normalize, capacity=cap):
                uncapped = mod.route_tokens(matrix, 2, renormalize=normalize)
                large = mod.route_tokens(
                    matrix, 2, renormalize=normalize, capacity_per_expert=cap
                )
                self.assertIsNone(uncapped["capacity_per_expert"])
                self.assertEqual(large, {**uncapped, "capacity_per_expert": cap})

    def test_extreme_logits_keep_strictly_ordered_positive_probabilities(self):
        probs = mod.stable_softmax([0, -100, -1000])
        self.assertGreater(probs[0], probs[1])
        self.assertGreater(probs[1], probs[2])
        self.assertGreater(probs[2], 0.0)
        self.assertLess(abs(sum(probs) - 1.0), 1e-12)

    def test_routing_does_not_mutate_nested_logits(self):
        matrix = [[-3.5, 1.0, 4.0], [0, 2, 2], [3, -100, 0]]
        original = copy.deepcopy(matrix)
        for normalize, cap in product((True, False), (None, 1)):
            with self.subTest(renormalize=normalize, capacity=cap):
                mod.route_tokens(matrix, 2, renormalize=normalize, capacity_per_expert=cap)
                self.assertEqual(matrix, original)


if __name__ == "__main__":
    unittest.main()
