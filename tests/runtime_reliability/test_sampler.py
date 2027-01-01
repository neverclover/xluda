"""In-memory checks for the CPU sampler, independent of package initialization."""

import importlib.util
import math
import random
import sys
import unittest
from collections import Counter
from dataclasses import FrozenInstanceError
from pathlib import Path
from unittest.mock import Mock


spec = importlib.util.spec_from_file_location(
    "_cuda_a770_runtime_reliability_sampler",
    Path(__file__).resolve().parents[2] / "python/cuda_a770/_sampler.py",
)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)

Config = mod.SamplerConfig
INF = math.inf


class SamplerTests(unittest.TestCase):
    def test_config_defaults_and_endpoints(self):
        cfg = Config()
        self.assertEqual(cfg.temperature, 1.0)
        self.assertEqual(cfg.top_k, 0)
        self.assertEqual(cfg.top_p, 1.0)
        self.assertEqual(cfg.min_p, 0.0)
        self.assertEqual(cfg.repetition_penalty, 1.0)
        with self.assertRaises(FrozenInstanceError):
            cfg.temperature = 0.0
        self.assertEqual(Config(temperature=0).temperature, 0)
        self.assertEqual(Config(min_p=1).min_p, 1)
        self.assertEqual(Config(repetition_penalty=0.5).repetition_penalty, 0.5)

    def test_config_invalid_values(self):
        invalid = {
            "temperature": [-0.01],
            "top_k": [-1, 1.5, 2.0],
            "top_p": [-0.1, 0.0, 1.2],
            "min_p": [-0.01, 1.01],
            "repetition_penalty": [-1, 0.0],
        }
        for field, values in invalid.items():
            for value in values + [False, True, math.nan, INF, -INF, "1", None]:
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    Config(**{field: value})

    def test_repetition_penalty_sign_deduplication_and_copy(self):
        scores = [-2.0, 4.0]
        penalized = mod.apply_repetition_penalty(scores, iter([1, 0, 1]), 2.0)
        self.assertEqual(penalized, [-4.0, 2.0])
        self.assertEqual(scores, [-2.0, 4.0])
        self.assertEqual(mod.apply_repetition_penalty([-2.0], [0, 0], 2.0), [-4.0])
        self.assertEqual(mod.apply_repetition_penalty(scores, [0, 1], 0.5), [-1.0, 8.0])
        self.assertEqual(mod.apply_repetition_penalty([0.0, -INF], [0, 1], 2), [0.0, -INF])
        copy = mod.apply_repetition_penalty(scores, [1])
        self.assertIsNot(copy, scores)
        self.assertEqual(copy, scores)
        for bad in (0.0, -1.0, True, INF, -INF, math.nan):
            with self.subTest(penalty=bad), self.assertRaises(ValueError):
                mod.apply_repetition_penalty(scores, [], bad)

    def test_softmax_matches_direct_exponentials(self):
        scores = [1.0, 2.0, 3.0]
        weights = [math.exp(x) for x in scores]
        expected = [w / sum(weights) for w in weights]
        probs = mod.softmax_probs(scores)
        self.assertEqual(len(probs), 3)
        self.assertLess(abs(sum(probs) - 1.0), 1e-12)
        for i, p in enumerate(expected):
            with self.subTest(token_id=i):
                self.assertAlmostEqual(probs[i], p, delta=1e-12)
                self.assertAlmostEqual(mod.probability_of(scores, i, Config()), p, delta=1e-12)
        self.assertEqual(mod.softmax_probs([1001, 1002, 1003]), probs)
        self.assertEqual(mod.softmax_probs([-999, -998, -997]), probs)
        self.assertEqual(mod.softmax_probs([1e308, -1e308]), [1.0, 0.0])

    def test_masks_and_infinities(self):
        self.assertEqual(mod.softmax_probs([-INF, -10, -INF]), [0.0, 1.0, 0.0])
        scores = [INF, 2, -INF, INF, 0]
        self.assertEqual(mod.softmax_probs(scores), [0.5, 0.0, 0.0, 0.5, 0.0])
        self.assertEqual(mod.probability_of(scores, 1, Config()), 0.0)
        self.assertEqual(mod.filter_logits(scores, Config(min_p=0.1)), [INF, -INF, -INF, INF, -INF])
        self.assertEqual(mod.filter_logits(scores, Config(top_p=0.5)), [INF] + [-INF] * 4)
        self.assertEqual(mod.filter_logits(scores, Config(top_p=0.6)), [INF, -INF, -INF, INF, -INF])
        self.assertEqual(mod.sample(scores, Config(temperature=0)), 0)

    def test_empty_nan_and_all_masked(self):
        for scores in ([], [math.nan], [INF, math.nan], [-INF, -INF]):
            with self.subTest(scores=scores):
                with self.assertRaises(ValueError):
                    mod.softmax_probs(scores)
                with self.assertRaises(ValueError):
                    mod.filter_logits(scores, Config())
                with self.assertRaises(ValueError):
                    mod.sample(scores)
                with self.assertRaises(ValueError):
                    mod.sample(scores, Config(temperature=0))

    def test_invalid_token_ids(self):
        scores = [2.0, 3.0]
        greedy = Config(temperature=0, repetition_penalty=2)
        for bad in (-1, 2, False, True, 1.0, "0"):
            with self.subTest(token_id=bad):
                with self.assertRaises(ValueError):
                    mod.apply_repetition_penalty(scores, [0, bad], 2.0)
                with self.assertRaises(ValueError):
                    mod.sample(scores, recent_tokens=[bad])
                with self.assertRaises(ValueError):
                    mod.sample(scores, greedy, recent_tokens=[bad])
                with self.assertRaises(ValueError):
                    mod.probability_of(scores, bad, Config())
                with self.assertRaises(ValueError):
                    mod.filter_logits(scores, Config(), filter_values={bad: -INF})

    def test_overrides_precede_penalty_and_temperature(self):
        scores = [1.0, -2.0, 9.0]
        overrides = {0: 8.0, 2: -INF}
        cfg = Config(temperature=2, repetition_penalty=2)
        result = mod.filter_logits(scores, cfg, recent_tokens=[0, 1, 0], filter_values=overrides)
        self.assertEqual(result, [2.0, -2.0, -INF])
        self.assertEqual(scores, [1.0, -2.0, 9.0])
        self.assertEqual(overrides, {0: 8.0, 2: -INF})
        self.assertIsNot(mod.filter_logits(scores, Config()), scores)
        with self.assertRaises(ValueError):
            mod.filter_logits(scores, cfg, filter_values={0: math.nan})
        with self.assertRaises(ValueError):
            mod.filter_logits([1], cfg, filter_values={0: -INF})

    def test_temperature_before_min_p(self):
        scores = [0.0, -2.0, -4.0]
        self.assertEqual(mod.filter_logits(scores, Config(min_p=0.3)), [0.0, -INF, -INF])
        cfg = Config(temperature=2.0, min_p=0.3)
        self.assertEqual(mod.filter_logits(scores, cfg), [0.0, -1.0, -INF])
        self.assertAlmostEqual(
            mod.probability_of(scores, 0, cfg), 1 / (1 + math.exp(-1)), delta=1e-12
        )
        self.assertEqual(mod.probability_of(scores, 2, cfg), 0.0)
        colder = Config(temperature=0.5)
        self.assertEqual(mod.probability_of([0, 2], 1, colder), 1 / (1 + math.exp(-4)))

    def test_tiny_temperature_preserves_winner(self):
        cfg = Config(temperature=math.ulp(0.0))
        self.assertEqual(mod.probability_of([1.0, 2.0], 1, cfg), 1.0)
        self.assertEqual(mod.probability_of([-2.0, -1.0], 1, cfg), 1.0)
        self.assertEqual(mod.probability_of([2.0, INF, INF], 0, cfg), 0.0)
        self.assertEqual(mod.probability_of([2.0, INF, INF], 2, cfg), 0.5)
        self.assertEqual(mod.filter_logits([2.0, INF, INF, -INF], cfg), [0.0, INF, INF, -INF])

    def test_min_p_is_relative_and_inclusive(self):
        scores = [math.log(0.5)] + [math.log(0.1)] * 5
        self.assertAlmostEqual(mod.softmax_probs(scores)[0], 0.5, delta=1e-12)
        self.assertAlmostEqual(mod.softmax_probs(scores)[1], 0.1, delta=1e-12)
        self.assertEqual(mod.filter_logits(scores, Config(min_p=0.3)), [scores[0]] + [-INF] * 5)
        edge = math.log(0.3)
        tied = [0.0, edge, math.nextafter(edge, -INF), 0.0]
        self.assertEqual(mod.filter_logits(tied, Config(min_p=0.3)), [0.0, edge, -INF, 0.0])
        self.assertEqual(mod.filter_logits(tied, Config(min_p=1.0)), [0.0, -INF, -INF, 0.0])
        self.assertEqual(mod.filter_logits(tied, Config(min_p=0.0)), tied)

    def test_top_k_probability_and_ties(self):
        scores = [1, 2, 3]
        cfg = Config(top_k=1)
        self.assertEqual(mod.probability_of(scores, 0, cfg), 0.0)
        self.assertEqual(mod.probability_of(scores, 1, cfg), 0.0)
        self.assertEqual(mod.probability_of(scores, 2, cfg), 1.0)
        self.assertEqual(mod.filter_logits([2, 2, 3, 2], Config(top_k=2)), [2, -INF, 3, -INF])
        self.assertEqual(mod.filter_logits(scores, Config(top_k=3)), scores)
        self.assertEqual(mod.filter_logits(scores, Config(top_k=99)), scores)
        self.assertEqual(mod.filter_logits([-INF, 1, -INF], Config(top_k=2)), [-INF, 1, -INF])

    def test_nucleus_crossing_and_sequential_ties(self):
        high = math.log(2)
        scores = [0.0, high, 0.0]
        self.assertEqual(mod.softmax_probs(scores), [0.25, 0.5, 0.25])
        self.assertEqual(mod.filter_logits(scores, Config(top_p=0.5)), [-INF, high, -INF])
        self.assertEqual(mod.filter_logits(scores, Config(top_p=0.5001)), [0.0, high, -INF])
        self.assertEqual(mod.filter_logits(scores, Config(top_p=0.75)), [0.0, high, -INF])
        self.assertEqual(mod.filter_logits(scores, Config(top_p=0.7501)), scores)
        self.assertEqual(mod.filter_logits(scores, Config(top_p=1e-300)), [-INF, high, -INF])
        self.assertEqual(mod.filter_logits([0.0] * 10, Config(top_p=0.8)), [0.0] * 8 + [-INF] * 2)
        self.assertEqual(mod.filter_logits([0.0, -1000.0], Config(top_p=1)), [0.0, -1000.0])

    def test_nucleus_exact_fraction_and_next_float(self):
        for value in (0.0, INF):
            with self.subTest(value=value):
                scores = [value] * 6
                at_edge = Config(top_p=5 / 6)
                above = Config(top_p=math.nextafter(5 / 6, 1.0))
                self.assertEqual(mod.filter_logits(scores, at_edge), [value] * 5 + [-INF])
                self.assertEqual(mod.filter_logits(scores, above), scores)

    def test_nucleus_renormalizes_after_earlier_filters(self):
        scores = [math.log(w) for w in (5, 3, 2, 1)]
        winner = [scores[0], -INF, -INF, -INF]
        self.assertEqual(mod.filter_logits(scores, Config(top_p=0.6)), scores[:2] + [-INF] * 2)
        self.assertEqual(mod.filter_logits(scores, Config(top_k=2, top_p=0.6)), winner)
        self.assertEqual(mod.filter_logits(scores, Config(min_p=0.5, top_p=0.6)), winner)
        cfg = Config(temperature=2, min_p=0.25, top_k=2, top_p=0.6, repetition_penalty=2)
        result = mod.filter_logits([8, 5, 3, 1], cfg, recent_tokens=[0, 0])
        self.assertEqual(result, [-INF, 2.5, -INF, -INF])

    def test_greedy_penalizes_before_argmax_and_preserves_rng(self):
        cfg = Config(temperature=0, top_k=1, top_p=0.01, min_p=1, repetition_penalty=2)
        scores = [6.0, 5.0, 5.0]
        recent = [0, 0]
        rng = random.Random(1234)
        state = rng.getstate()
        self.assertEqual(mod.filter_logits(scores, cfg, recent_tokens=recent), [3.0, 5.0, 5.0])
        self.assertEqual(mod.sample(scores, cfg, rng=rng, recent_tokens=iter(recent)), 1)
        self.assertEqual(rng.getstate(), state)
        self.assertEqual(mod.sample(scores, cfg), 0)
        self.assertEqual(mod.sample([-2, -3], cfg, recent_tokens=[0]), 1)
        self.assertEqual(mod.probability_of(scores, 0, cfg, recent_tokens=recent), 0.0)
        self.assertEqual(mod.probability_of(scores, 1, cfg, recent_tokens=recent), 1.0)
        self.assertEqual(mod.probability_of(scores, 2, cfg, recent_tokens=recent), 0.0)

    def test_roulette_skips_zero_intervals_and_handles_roundoff(self):
        rng = Mock(spec=random.Random)
        rng.random.side_effect = [0.0, 0.5, math.nextafter(1.0, 0.0)]
        scores = [-INF, 0, -INF, 0, -INF]
        self.assertEqual(mod.sample(scores, rng=rng), 1)
        self.assertEqual(mod.sample(scores, rng=rng), 3)
        # Ten additions of 0.1 end one representable step below one.
        self.assertEqual(mod.sample([0.0] * 10 + [-INF, -INF], rng=rng), 9)
        self.assertEqual(rng.random.call_count, 3)

    def test_seed_reproducibility_and_batch_stream(self):
        scores = [-2, 0, math.log(2), -1, math.log(3), -INF]
        cfg = Config(top_k=3)
        first = random.Random(1234)
        second = random.Random(1234)
        draws = [mod.sample(scores, cfg, rng=first) for _ in range(50)]
        self.assertEqual(draws, [mod.sample(scores, cfg, rng=second) for _ in range(50)])
        self.assertEqual(draws[:12], [4, 2, 1, 4, 4, 4, 4, 1, 4, 2, 1, 4])
        batch_rng = random.Random(1234)
        self.assertEqual(mod.sample_batch([scores] * 50, cfg, batch_rng), draws)
        self.assertEqual(batch_rng.getstate(), first.getstate())
        self.assertEqual(mod.sample_batch([], cfg, batch_rng), [])
        self.assertEqual(mod.sample_batch([[2], [-1, 0]], Config(temperature=0)), [0, 1])

    def test_seeded_frequencies_and_exclusions(self):
        scores = [-2, 0, math.log(2), -1, math.log(3), -INF]
        rng = random.Random(1234)
        cfg = Config(top_k=3)
        counts = Counter(mod.sample(scores, cfg, rng=rng) for _ in range(5000))
        self.assertEqual(sum(counts.values()), 5000)
        self.assertEqual(counts[0], 0)
        self.assertEqual(counts[3], 0)
        self.assertEqual(counts[5], 0)
        self.assertAlmostEqual(counts[1] / 5000, 1 / 6, delta=0.03)
        self.assertAlmostEqual(counts[2] / 5000, 2 / 6, delta=0.03)
        self.assertAlmostEqual(counts[4] / 5000, 3 / 6, delta=0.03)

    def test_extended_infinite_mass_and_masked_intervals(self):
        scores = [-INF, INF, 1000.0, INF, -INF, INF, -INF]
        expected = [0.0, 1 / 3, 0.0, 1 / 3, 0.0, 1 / 3, 0.0]
        self.assertEqual(mod.softmax_probs(scores), expected)
        self.assertEqual([mod.probability_of(scores, i) for i in range(len(scores))], expected)
        rng = random.Random(731)
        counts = Counter(mod.sample(scores, rng=rng) for _ in range(6000))
        self.assertEqual(set(counts), {1, 3, 5})
        for i in (1, 3, 5):
            self.assertAlmostEqual(counts[i] / 6000, 1 / 3, delta=0.03)

        # Exactly 15 of 20 equal intervals end at 0.75. Skip the masked gap.
        alternating = [INF, -INF] * 20
        boundary = Mock(spec=random.Random)
        boundary.random.side_effect = [math.nextafter(0.75, 0.0), 0.75]
        self.assertEqual(mod.sample(alternating, rng=boundary), 28)
        self.assertEqual(mod.sample(alternating, rng=boundary), 30)

    def test_extended_top_one_prefers_first_maximum(self):
        cfg = Config(top_k=1)
        rng = random.Random(42)
        for scores, winner in (
            ([-INF, 7, 2, 7, 7], 1),
            ([-3, -3, -3], 0),
            ([0, -INF, INF, INF], 2),
        ):
            with self.subTest(scores=scores):
                expected = [-INF] * len(scores)
                expected[winner] = scores[winner]
                self.assertEqual(mod.filter_logits(scores, cfg), expected)
                self.assertEqual(mod.probability_of(scores, winner, cfg), 1.0)
                self.assertEqual(mod.sample(scores, cfg, rng=rng), winner)

    def test_extended_temperature_monotonicity(self):
        scores = [-1.0, 2.0, 0.5]
        distributions = []
        for temperature in (0.5, 1.0, 2.0):
            cfg = Config(temperature=temperature)
            probs = [mod.probability_of(scores, i, cfg) for i in range(len(scores))]
            weights = [math.exp(x / temperature) for x in scores]
            for i, weight in enumerate(weights):
                self.assertAlmostEqual(probs[i], weight / sum(weights), delta=1e-12)
            distributions.append(probs)
        cold, normal, warm = distributions
        self.assertGreater(max(cold), max(normal))
        self.assertGreater(max(normal), max(warm))
        self.assertLess(min(cold), min(normal))
        self.assertLess(min(normal), min(warm))

    def test_extended_combined_filters_against_direct_weights(self):
        scores = [6.0, 3.5, -0.25, 2.5, 1.5, 1.25, -3.0, -INF, 2.5]
        recent = [0, 2, 0]
        for min_p, top_k, top_p in ((0.35, 3, 0.74), (0.35, 3, 0.75), (0.7, 6, 0.8)):
            cfg = Config(temperature=2, repetition_penalty=2, min_p=min_p, top_k=top_k, top_p=top_p)
            with self.subTest(cfg=cfg):
                # Only IDs 0 and 2 change, once each despite the repeated 0.
                penalized = scores.copy()
                penalized[0] /= cfg.repetition_penalty
                penalized[2] *= cfg.repetition_penalty
                scaled = [x / cfg.temperature for x in penalized]
                weights = [math.exp(x) for x in scaled]
                cutoff = min_p * max(weights)
                eligible = [i for i, w in enumerate(weights) if w >= cutoff]
                ranked = sorted(eligible, key=weights.__getitem__, reverse=True)[:top_k]
                target = top_p * sum(weights[i] for i in ranked)
                expected = [-INF] * len(scores)
                mass = 0.0
                for i in ranked:
                    expected[i] = scaled[i]
                    mass += weights[i]
                    if mass >= target:
                        break
                actual = mod.filter_logits(scores, cfg, recent_tokens=recent)
                self.assertEqual([x == -INF for x in actual], [x == -INF for x in expected])
                self.assertEqual(actual, expected)

    def test_extended_replay_with_history_and_unchanged_inputs(self):
        scores = [2.5, -0.5, 1.5, 2.0, -INF, 0.5]
        original = scores.copy()
        cfg = Config(temperature=1.25, repetition_penalty=2, top_k=4, min_p=0.1, top_p=0.9)
        rng = random.Random(923)
        draws = []
        for _ in range(128):
            recent = draws[-3:]
            chosen = mod.sample(scores, cfg, rng=rng, recent_tokens=recent)
            self.assertEqual(recent, draws[-3:])
            self.assertEqual(scores, original)
            draws.append(chosen)

        replay = random.Random(923)
        for step, chosen in enumerate(draws):
            recent = draws[max(0, step - 3):step]
            saved = recent.copy()
            probs = [
                mod.probability_of(scores, i, cfg, recent_tokens=recent)
                for i in range(len(scores))
            ]
            for p in probs:
                self.assertGreaterEqual(p, 0.0)
                self.assertLessEqual(p, 1.0)
            self.assertAlmostEqual(math.fsum(probs), 1.0, delta=1e-12)
            self.assertGreater(probs[chosen], 0.0)
            self.assertEqual(mod.sample(scores, cfg, rng=replay, recent_tokens=recent), chosen)
            self.assertEqual(scores, original)
            self.assertEqual(recent, saved)
        self.assertEqual(replay.getstate(), rng.getstate())


if __name__ == "__main__":
    unittest.main()
