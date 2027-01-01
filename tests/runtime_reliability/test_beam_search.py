"""CPU-only checks for incremental beam search with hand-scored paths."""

from dataclasses import FrozenInstanceError
import importlib.util
import math
from pathlib import Path
import sys
import unittest


spec = importlib.util.spec_from_file_location(
    "_runtime_reliability_beam_search",
    Path(__file__).resolve().parents[2] / "python/cuda_a770/_beam_search.py",
)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)

BeamSearchConfig = mod.BeamSearchConfig
BeamSearchState = mod.BeamSearchState
MASK = -math.inf


class BeamSearchTests(unittest.TestCase):
    def test_config_defaults_and_validation(self):
        config = BeamSearchConfig(1, 1, 0)
        self.assertEqual(config.length_penalty, 1.0)
        self.assertIs(config.early_stopping, False)
        with self.assertRaises(FrozenInstanceError):
            config.num_beams = 3

        valid = dict(num_beams=2, max_new_tokens=3, eos_token_id=0)
        for field, values in (
            ("num_beams", (0, -1, True, 1.0)),
            ("max_new_tokens", (0, -1, True, 2.0)),
            ("eos_token_id", (-1, False, 0.0)),
            ("length_penalty", (math.nan, math.inf, MASK, False, "1")),
            ("early_stopping", (0, 1, None)),
        ):
            for value in values:
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    BeamSearchConfig(**(valid | {field: value}))

    def test_initial_state_and_result_ownership(self):
        state = BeamSearchState(BeamSearchConfig(3, 2, 2))
        self.assertEqual(len(state.active), 1)
        self.assertEqual(state.active[0].tokens, ())
        self.assertEqual(state.active[0].cum_logprob, 0.0)
        self.assertEqual(state.finished, [])
        self.assertEqual(state.best(), {
            "token_ids": [], "score": 0.0, "penalized_score": 0.0,
            "length": 0, "steps": 0, "done": False,
        })
        state.step([[-1, -2, -3]])
        result = state.best()
        result["token_ids"].append(9)
        self.assertEqual(state.best()["token_ids"], [0])
        with self.assertRaises(FrozenInstanceError):
            state.active[0].cum_logprob = 1.0

    def test_two_steps_global_top_two_with_changed_width(self):
        state = BeamSearchState(BeamSearchConfig(2, 2, 2))
        state.step([[-0.5, -1.0, -3.0]])
        self.assertEqual([b.token_ids for b in state.active], [(0,), (1,)])
        self.assertEqual([b.cum_logprob for b in state.active], [-0.5, -1.0])
        self.assertEqual(state.finished[0].tokens, (2,))
        self.assertEqual(state.step_count, 1)
        self.assertFalse(state.done)

        # The four raw sums are -1.5, -0.6, -1.2, -1.4 in row-major order.
        state.step([[-1.0, -0.1], [-0.2, -0.4]])
        self.assertEqual([b.tokens for b in state.active], [(0, 1), (1, 0)])
        self.assertEqual([b.cum_logprob for b in state.active], [-0.6, -1.2])
        self.assertEqual(state.best(), {
            "token_ids": [0, 1], "score": -0.6, "penalized_score": -0.6 / 1.4,
            "length": 2, "steps": 2, "done": True,
        })
        self.assertEqual(len(state.top()), 2)
        self.assertEqual([r["token_ids"] for r in state.top(9)], [[0, 1], [1, 0], [2]])
        self.assertEqual(state.top(0), [])
        for n in (-1, True, 1.5):
            with self.subTest(n=n), self.assertRaises(ValueError):
                state.top(n)

    def test_both_winners_can_come_from_the_second_parent(self):
        state = BeamSearchState(BeamSearchConfig(2, 2, 3))
        state.step([[-0.5, -1.0, -3.0]])
        state.step([[-2.0, -3.0, -4.0], [-0.2, -0.1, -0.3]])
        self.assertEqual([b.parent_index for b in state.active], [1, 1])
        self.assertEqual([b.tokens for b in state.active], [(1, 1), (1, 0)])
        self.assertEqual([b.cum_logprob for b in state.active], [-1.1, -1.2])

    def test_raw_sums_survive_three_length_penalties(self):
        state = BeamSearchState(BeamSearchConfig(2, 3, 2, length_penalty=1.0))
        state.step([[-0.5, -1.0]])
        state.step([[-0.25, -3.0], [-2.0, -0.25]])
        self.assertEqual([b.cum_logprob for b in state.active], [-0.75, -1.25])
        self.assertEqual(state.best()["penalized_score"], -0.75 / 1.4)
        state.step([[-0.75, -2.0], [-1.0, -0.5]])
        self.assertEqual([b.tokens for b in state.active], [(0, 0, 0), (1, 1, 1)])
        self.assertEqual([b.cum_logprob for b in state.active], [-1.5, -1.75])
        self.assertEqual([r["penalized_score"] for r in state.top()], [-1.5 / 1.6, -1.75 / 1.6])

    def test_expansion_ties_use_parent_then_token_and_final_ties_use_tokens(self):
        state = BeamSearchState(BeamSearchConfig(3, 3, 3))
        state.step([[-1, -4, 0]])
        self.assertEqual([b.tokens for b in state.active], [(2,), (0,), (1,)])
        state.step([[-4, -2, -2], [-1, -1, -1], [-4, -4, -4]])
        self.assertEqual([b.cum_logprob for b in state.active], [-2, -2, -2])
        self.assertEqual([b.tokens for b in state.active], [(2, 1), (2, 2), (0, 0)])
        self.assertEqual([r["token_ids"] for r in state.top()], [[0, 0], [2, 1], [2, 2]])
        self.assertEqual(state.best()["token_ids"], [0, 0])

    def test_eos_is_scored_at_completion_and_competes_with_active(self):
        state = BeamSearchState(BeamSearchConfig(2, 4, 2))
        state.step([[-1.0, -2.0, -0.95]])
        self.assertEqual(len(state.active), 2)
        self.assertEqual(state.best()["token_ids"], [2])
        self.assertEqual(state.finished[0].penalized_score, -0.95 / 1.2)
        state.step([[-2, -3, -0.05], [-0.25, -0.5, -0.5]])
        self.assertEqual([b.tokens for b in state.active], [(1, 0), (1, 1)])
        self.assertEqual([b.tokens for b in state.finished], [(0, 2), (2,), (1, 2)])
        self.assertEqual([b.score for b in state.finished], [-1.05, -0.95, -2.5])
        self.assertEqual(state.finished[0].penalized_score, -1.05 / 1.4)
        self.assertEqual(state.best()["token_ids"], [0, 2])
        self.assertFalse(state.done)

    def test_length_penalty_sign_and_mixed_pool_ties(self):
        for alpha, winner, expected in (
            (-1.0, [1], -1.0 / (1.2 ** -1.0)),
            (0.0, [0, 0], -1.0),
            (2.0, [0, 0], -1.0 / (1.4 ** 2.0)),
        ):
            with self.subTest(alpha=alpha):
                state = BeamSearchState(BeamSearchConfig(1, 2, 1, alpha))
                state.step([[-1, -1]])
                self.assertEqual(state.best()["token_ids"], [0])
                state.step([[0, -5]])
                self.assertEqual(state.best()["token_ids"], winner)
                self.assertEqual(state.best()["score"], -1.0)
                self.assertEqual(state.best()["penalized_score"], expected)

    def test_extreme_finite_penalties_preserve_zero_and_never_produce_nan(self):
        for alpha, expected in ((1e308, -0.0), (-1e308, -math.inf)):
            with self.subTest(alpha=alpha):
                state = BeamSearchState(BeamSearchConfig(2, 1, 2, alpha))
                state.step([[-1.0, 0.0]])
                self.assertEqual(state.top(2)[1]["penalized_score"], expected)
                self.assertEqual(state.best()["penalized_score"], 0.0)
                self.assertEqual(state.active[0].tokens, (0,) if alpha > 0 else (1,))

    def test_nonzero_subnormal_divisor_uses_the_same_formula(self):
        divisor = 1.2 ** -4000.0
        self.assertGreater(divisor, 0.0)
        self.assertLess(divisor, sys.float_info.min)
        state = BeamSearchState(BeamSearchConfig(1, 1, 1, -4000.0))
        state.step([[-divisor]])
        self.assertEqual(state.best()["penalized_score"], -1.0)

    def test_all_eos_finishes_each_parent_and_rejects_further_steps(self):
        state = BeamSearchState(BeamSearchConfig(2, 5, 2))
        state.step([[-0.5, -1.0, MASK]])
        self.assertEqual(state.finished, [])
        state.step([[MASK, MASK, -0.75], [MASK, MASK, -0.25]])
        self.assertEqual(state.active, [])
        self.assertTrue(state.done)
        self.assertEqual([b.tokens for b in state.finished], [(0, 2), (1, 2)])
        self.assertEqual(state.best()["score"], -1.25)
        self.assertEqual(state.best()["length"], 2)
        with self.assertRaises(RuntimeError):
            state.step([])
        self.assertEqual(state.step_count, 2)

    def test_early_stopping_threshold_and_default_continuation(self):
        for early in (True, False):
            with self.subTest(early=early):
                state = BeamSearchState(BeamSearchConfig(2, 3, 2, early_stopping=early))
                state.step([[-0.25, -1, -2]])
                self.assertEqual(len(state.finished), 1)
                self.assertFalse(state.done)
                state.step([[-0.25, -0.5, -1], [-1, -2, MASK]])
                self.assertEqual(len(state.finished), 2)
                self.assertEqual(len(state.active), 2)
                self.assertIs(state.done, early)
                self.assertEqual(state.best()["token_ids"], [0, 0])
                if early:
                    with self.assertRaises(RuntimeError):
                        state.step([[0], [0]])
                    self.assertEqual(state.step_count, 2)
                else:
                    state.step([[0], [0]])
                    self.assertTrue(state.done)
                    self.assertEqual(state.step_count, 3)

    def test_one_token_limit_and_first_step_ties(self):
        state = BeamSearchState(BeamSearchConfig(2, 1, 3))
        state.step([[0, 0, 0]])
        self.assertEqual([b.tokens for b in state.active], [(0,), (1,)])
        self.assertEqual(state.step_count, 1)
        self.assertTrue(state.done)
        with self.assertRaises(RuntimeError):
            state.step([[0], [0]])

    def test_early_stopping_when_two_eos_cross_the_threshold_together(self):
        state = BeamSearchState(BeamSearchConfig(2, 5, 2, early_stopping=True))
        state.step([[-1, -2, -3]])
        state.step([[-1, -2, -3], [-1, -2, -3]])
        self.assertEqual(len(state.finished), 3)
        self.assertEqual(len(state.active), 2)
        self.assertEqual(state.step_count, 2)
        self.assertTrue(state.done)

    def test_finished_pool_keeps_best_penalized_scores_at_both_limits(self):
        for beams, capacity in ((2, 32), (9, 36)):
            with self.subTest(beams=beams):
                state = BeamSearchState(BeamSearchConfig(beams, capacity + 3, 1))
                # Lengths 2 and 3 beat length 4 on raw score but lose after
                # normalization. The first path wins and the last is worst.
                scores = {1: -0.125, 2: -2, 3: -2, capacity + 3: -16}
                for length in range(1, capacity + 4):
                    state.step([[0, scores.get(length, -2.125)]])
                self.assertEqual(len(state.finished), capacity)
                self.assertEqual([len(b.tokens) for b in state.finished],
                                 [1] + list(range(capacity + 2, 3, -1)))
                self.assertEqual(state.finished[-1].score, -2.125)
                self.assertEqual(state.finished[-1].penalized_score, -2.125 / 1.8)
                self.assertEqual(len(state.top(100)), capacity + 1)

    def test_masked_rows_can_shrink_the_active_set(self):
        state = BeamSearchState(BeamSearchConfig(3, 5, 2))
        state.step([[-1, -2, -3]])
        state.step([[MASK, MASK], [MASK, -0.5]])
        self.assertEqual([b.tokens for b in state.active], [(1, 1)])
        self.assertEqual(state.active[0].cum_logprob, -2.5)
        self.assertFalse(state.done)
        state.step([[MASK]])
        self.assertTrue(state.done)
        self.assertEqual(state.active, [])
        self.assertEqual(state.best()["token_ids"], [2])
        self.assertEqual(state.best()["length"], 1)
        self.assertEqual(state.best()["steps"], 3)

    def test_masked_out_search_with_no_finished_path(self):
        state = BeamSearchState(BeamSearchConfig(2, 5, 0))
        state.step([[MASK, MASK]])
        self.assertTrue(state.done)
        self.assertEqual(state.top(), [])
        self.assertEqual(state.best(), {
            "token_ids": [], "score": MASK, "penalized_score": MASK,
            "length": 0, "steps": 1, "done": True,
        })

    def test_invalid_input_is_atomic_even_after_local_eos_and_winners(self):
        state = BeamSearchState(BeamSearchConfig(2, 4, 0))
        state.step([[-3, -1, -2]])
        active = [(b.token_ids, b.cum_logprob) for b in state.active]
        finished = list(state.finished)
        invalid = [None, [], [[0]], [[0], [0], [0]], [[], []], [[0], [0, 1]], [0, 1]]
        for value in (math.nan, math.inf, True, "0", None, 10 ** 400):
            invalid.append([[-1, -2, -3], [-4, -5, value]])
        for rows in invalid:
            with self.subTest(rows=rows):
                with self.assertRaises(ValueError):
                    state.step(rows)
                self.assertEqual([(b.token_ids, b.cum_logprob) for b in state.active], active)
                self.assertEqual(state.finished, finished)
                self.assertEqual(state.step_count, 1)
                self.assertFalse(state.done)
        state.step([[-1, 0], [-2, 0]])
        self.assertEqual(state.step_count, 2)
        self.assertEqual(len(state.finished), 3)

    def test_raw_overflow_leaves_valid_prefix_intact(self):
        state = BeamSearchState(BeamSearchConfig(1, 2, 1))
        state.step([[-1e308]])
        before = state.best()
        with self.assertRaises(ValueError):
            state.step([[-1e308]])
        self.assertEqual(state.best(), before)
        self.assertEqual(state.step_count, 1)

    def test_callback_receives_prompt_and_only_live_paths(self):
        script = {
            (8, 9): [-0.5, -1, -3],
            (8, 9, 0): [-0.5, -0.25, -0.375],
            (8, 9, 1): [-0.75, -1, -0.25],
            (8, 9, 0, 1): [MASK, MASK, -0.5],
            (8, 9, 0, 0): [MASK, MASK, -1],
        }
        calls = []

        def logits_fn(sequences):
            calls.append(sequences)
            return [script[tuple(seq)] for seq in sequences]

        prompt = [8, 9]
        result = mod.run_beam_search(logits_fn, BeamSearchConfig(2, 4, 2), prompt)
        self.assertEqual(calls[0], [[8, 9]])
        self.assertEqual(calls[1], [[8, 9, 0], [8, 9, 1]])
        self.assertEqual(calls[2], [[8, 9, 0, 1], [8, 9, 0, 0]])
        self.assertEqual(len(calls), 3)
        self.assertEqual(prompt, [8, 9])
        self.assertEqual(result, {
            "token_ids": [0, 2], "score": -0.875, "penalized_score": -0.875 / 1.4,
            "length": 2, "steps": 3, "done": True,
        })


class BeamSearchBoundaryTests(unittest.TestCase):
    def test_single_beam_matches_greedy_argmax_at_each_step(self):
        rows = [
            [-1.0, -0.25, -2.0, MASK],
            [-0.5, -0.5, -1.0, MASK],
            [MASK, -2.0, -0.125, MASK],
            [-1.0, -2.0, -1.0, -0.25],
        ]
        config = BeamSearchConfig(1, 8, 3, length_penalty=0.0, early_stopping=True)
        state = BeamSearchState(config)
        greedy = []
        score = 0.0
        for step, row in enumerate(rows, 1):
            token = max(range(len(row)), key=row.__getitem__)
            greedy.append(token)
            score += row[token]
            state.step([row])
            self.assertEqual(state.step_count, step)
            self.assertEqual(state.best()["token_ids"], greedy)
            self.assertEqual(state.best()["score"], score)
            self.assertEqual(state.done, token == config.eos_token_id)
            if not state.done:
                self.assertEqual([b.tokens for b in state.active], [tuple(greedy)])
                self.assertEqual(state.active[0].cum_logprob, score)
        self.assertEqual(state.finished[0].tokens, (1, 0, 2, 3))
        self.assertEqual(state.finished[0].score, -1.125)

    def test_penalty_sign_reverses_three_equal_score_completions(self):
        short_to_long = [[2], [0, 2], [0, 1, 2]]
        for alpha, order in ((-1.5, short_to_long), (1.5, short_to_long[::-1])):
            with self.subTest(alpha=alpha):
                state = BeamSearchState(BeamSearchConfig(2, 5, 2, length_penalty=alpha))
                state.step([[-0.25, -0.5, -1.0]])
                state.step([[MASK, -0.25, -0.75], [MASK, MASK, MASK]])
                state.step([[MASK, MASK, -0.5]])
                self.assertEqual(state.active, [])
                self.assertEqual([b.score for b in state.finished], [-1.0] * 3)
                ranked = state.top(3)
                self.assertEqual([r["token_ids"] for r in ranked], order)
                self.assertEqual(state.best()["token_ids"], order[0])
                self.assertGreater(ranked[0]["penalized_score"], ranked[1]["penalized_score"])
                self.assertGreater(ranked[1]["penalized_score"], ranked[2]["penalized_score"])

    def test_disabled_early_stopping_runs_to_limit_despite_first_eos_winning(self):
        batches = []

        def logits_fn(sequences):
            batches.append([len(seq) for seq in sequences])
            return [[-0.25, -0.5, 0.0] for _ in sequences]

        config = BeamSearchConfig(2, 128, 2, early_stopping=False)
        result = mod.run_beam_search(logits_fn, config)
        self.assertEqual(len(batches), 128)
        self.assertEqual(batches, [[0]] + [[i, i] for i in range(1, 128)])
        self.assertEqual(result, {
            "token_ids": [2], "score": 0.0, "penalized_score": 0.0,
            "length": 1, "steps": 128, "done": True,
        })

    def test_masked_parents_shrink_then_refill_before_final_exhaustion(self):
        state = BeamSearchState(BeamSearchConfig(3, 8, 3, length_penalty=0.0))
        dead = [MASK] * 4
        state.step([[-0.5, -0.75, -1.0, MASK]])
        state.step([[MASK, -0.5, MASK, -2.0], dead, [0.0, MASK, MASK, MASK]])
        self.assertEqual([b.parent_index for b in state.active], [0, 2])
        self.assertEqual([b.tokens for b in state.active], [(0, 1), (2, 0)])
        self.assertEqual(state.finished[0].tokens, (0, 3))
        self.assertFalse(state.done)

        # Parent 2 was compacted to row 1. Its three children refill the beam.
        state.step([dead, [-0.25, -0.75, -0.5, MASK]])
        self.assertEqual([b.parent_index for b in state.active], [1, 1, 1])
        self.assertEqual([b.tokens for b in state.active], [(2, 0, 0), (2, 0, 2), (2, 0, 1)])
        self.assertEqual([b.cum_logprob for b in state.active], [-1.25, -1.5, -1.75])
        self.assertFalse(state.done)
        state.step([dead, [MASK, MASK, MASK, -0.5], dead])
        self.assertEqual(state.active, [])
        self.assertEqual([b.score for b in state.finished], [-2.0, -2.5])
        self.assertEqual(state.best()["token_ids"], [2, 0, 2, 3])
        self.assertEqual(state.step_count, 4)
        self.assertTrue(state.done)

    def test_top_ties_are_stable_and_all_returned_containers_are_isolated(self):
        state = BeamSearchState(BeamSearchConfig(2, 3, 2, length_penalty=0.0))
        state.step([[-1, -1, -1]])
        state.step([[0, 0, 0], [0, 0, 0]])
        expected = [
            {"token_ids": ids, "score": -1.0, "penalized_score": -1.0,
             "length": len(ids), "steps": 2, "done": False}
            for ids in ([0, 0], [0, 1], [0, 2], [1, 2], [2])
        ]
        first = state.top(5)
        second = state.top(5)
        self.assertEqual(first, expected)
        self.assertEqual(second, expected)
        for n in (1, 2, 3, 4, 5, 8):
            self.assertEqual(state.top(n), expected[:n])

        first[0]["token_ids"][0] = 99
        first[2]["token_ids"].clear()
        first[-1]["score"] = 100.0
        first[1].clear()
        first.pop()
        first.reverse()
        self.assertEqual(second, expected)
        self.assertEqual(state.top(5), expected)
        self.assertEqual(state.best(), expected[0])
        self.assertEqual([b.tokens for b in state.active], [(0, 0), (0, 1)])
        self.assertEqual([b.tokens for b in state.finished], [(0, 2), (1, 2), (2,)])


if __name__ == "__main__":
    unittest.main()
