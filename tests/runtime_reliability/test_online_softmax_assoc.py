"""CPU-only checks for exact base-2 and floating-point natural softmax."""

import importlib.util
import math
import random
import unittest
from copy import deepcopy
from fractions import Fraction
from pathlib import Path


_MODULE = Path(__file__).resolve().parents[2] / "tools" / "online_softmax_assoc.py"
_SPEC = importlib.util.spec_from_file_location("online_softmax_assoc", _MODULE)
sm = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(sm)


def _direct_exact(scores, values, dim):
    """Compute every column over the whole sequence, independent of merges."""
    if not scores:
        return {"m": None, "l": Fraction(0), "acc": [Fraction(0)] * dim, "dim": dim}
    maximum = max(scores)
    weights = [Fraction(1, 1 << (maximum - s)) for s in scores]
    acc = [sum(w * x for w, x in zip(weights, column)) for column in zip(*values)]
    return {"m": maximum, "l": sum(weights), "acc": acc, "dim": dim}


def _sample(rng):
    n, dim = rng.randint(0, 80), rng.randint(1, 5)
    scores = [rng.randint(-30, 30) for _ in range(n)]
    values = [[rng.randint(-20, 20) for _ in range(dim)] for _ in range(n)]
    return scores, values, dim


class ExactSoftmaxTests(unittest.TestCase):
    def check_exact(self, state, expected):
        self.assertEqual(state, expected)
        self.assertIs(type(state["l"]), Fraction)
        self.assertTrue(all(type(x) is Fraction for x in state["acc"]))
        result = sm.finalize_exact(state)
        mass = expected["l"]
        direct = [v / mass if mass else Fraction(0) for v in expected["acc"]]
        self.assertEqual(result, {"output": direct, "m": expected["m"], "l": mass})
        for actual, want in zip(result["output"], direct):
            self.assertIs(type(actual), Fraction)
            self.assertEqual(actual, want)

    def test_100_exact_sequences_against_direct_formula(self):
        rng = random.Random(2026)
        for k in range(100):
            with self.subTest(case=k):
                scores, values, dim = _sample(rng)
                state = sm.partial_state_exact(scores, values, dim)
                self.check_exact(state, _direct_exact(scores, values, dim))

    def test_200_exact_partitions_and_permutations(self):
        rng = random.Random(2026)
        for k in range(200):
            scores, values, dim = _sample(rng)
            expected = _direct_exact(scores, values, dim)
            n = len(scores)
            cuts = [rng.randint(0, n) for _ in range(rng.randint(2, 10) - 1)]
            if k % 2 == 0:
                cuts[0] = 0  # Force an empty interval even for long sequences.
            bounds = [0, *sorted(cuts), n]
            blocks = []
            for start, end in zip(bounds, bounds[1:]):
                s, v = scores[start:end], values[start:end]
                block = sm.partial_state_exact(s, v, dim)
                self.check_exact(block, _direct_exact(s, v, dim))
                blocks.append(block)
            shuffled = blocks + [sm.empty_state(dim, exact=True)]
            random.Random(k).shuffle(shuffled)
            for order, parts in (("original", blocks), ("shuffled", shuffled)):
                with self.subTest(case=k, order=order):
                    self.check_exact(sm.merge_many(parts, dim, exact=True), expected)
                    for pairing in ("adjacent", "divide"):
                        merged = sm.tree_merge(parts, dim, exact=True, pairing=pairing)
                        self.check_exact(merged, expected)

    def test_exact_binary_laws_and_tiny_rational_weights(self):
        scores = [-1200, 0, 0]
        values = [(Fraction(1, 3), 9), (0, -3), (0, Fraction(7, 5))]
        a, b, c = [sm.partial_state_exact([s], [v], 2) for s, v in zip(scores, values)]
        merge = sm.merge_exact
        self.assertEqual(merge(a, b), merge(b, a))
        left = merge(merge(a, b), c)
        self.assertEqual(left, merge(a, merge(b, c)))
        self.assertEqual(left["acc"][0], Fraction(1, 3 * (1 << 1200)))
        self.check_exact(left, _direct_exact(scores, values, 2))

    def test_exact_lse_keeps_irrational_log_out_of_output(self):
        st = sm.partial_state_exact([-3] * 3, [[1], [2], [4]], 1)
        result = sm.finalize_exact(st)
        self.assertEqual(result, {"m": -3, "l": Fraction(3), "output": [Fraction(7, 3)]})
        self.assertEqual(sm.lse_base2_float(st), -3 + math.log2(3))
        empty = sm.partial_state_exact([], [], 2)
        self.assertEqual(sm.lse_base2_float(empty), -math.inf)
        self.check_exact(empty, _direct_exact([], [], 2))


class FloatSoftmaxTests(unittest.TestCase):
    def test_float_reductions_against_unshifted_fp64(self):
        rng = random.Random(2026)
        for k in range(80):
            n, dim = rng.randint(2, 80), rng.randint(1, 5)
            radius = 500.0 if k % 2 else 5.0
            scores = [rng.uniform(-radius, radius) for _ in range(n)]
            values = [[rng.uniform(-20, 20) for _ in range(dim)] for _ in range(n)]
            # Direct exp is safe in this range and is independent of the max shift.
            weights = [math.exp(s) for s in scores]
            total = math.fsum(weights)
            expected = [math.fsum(w * x for w, x in zip(weights, col)) / total
                        for col in zip(*values)]
            expected_lse = math.log(total)
            full = sm.partial_state_float(scores, values, dim)
            pages = [sm.partial_state_float(scores[i:i + 5], values[i:i + 5], dim)
                     for i in range(0, n, 5)]
            mid = n // 2
            merged = sm.merge_float(sm.partial_state_float(scores[:mid], values[:mid], dim),
                                    sm.partial_state_float(scores[mid:], values[mid:], dim))
            results = [full, merged, sm.merge_many(pages, dim, exact=False),
                       sm.tree_merge(pages, dim, exact=False),
                       sm.tree_merge(pages, dim, exact=False, pairing="divide")]
            for index, state in enumerate(results):
                with self.subTest(case=k, reduction=index):
                    output, lse = sm.finalize_float(state)
                    self.assertEqual(len(output), dim)
                    for actual, want in zip(output + [lse], expected + [expected_lse]):
                        if actual != want:
                            self.assertLess(abs(actual - want), 1e-12 * abs(want))
                    self.assertEqual(lse, sm.lse_ln(state))

    def test_max_shift_and_extreme_gaps(self):
        for peak in (1000.0, -1000.0):
            scores = [peak, peak - 1, peak - 2000]
            st = sm.partial_state_float(scores, [[1], [3], [100]], 1)
            mass = 1.0 + math.exp(-1)
            self.assertEqual(st["l"], mass)
            self.assertEqual(sm.lse_ln(st), peak + math.log(mass))
            self.assertEqual(sm.finalize_float(st)[0], [(1 + 3 * math.exp(-1)) / mass])

    def test_gap_larger_than_float_range_underflows_to_zero_weight(self):
        for peak in (10**308, 1e308):
            high = sm.partial_state_float([peak], [[1]], 1)
            low = sm.partial_state_float([-peak], [[2]], 1)
            self.assertEqual(sm.partial_state_float([peak, -peak], [[1], [2]], 1), high)
            self.assertEqual(sm.merge_float(low, high), high)

    def test_unrepresentable_float_accumulator_raises(self):
        page = sm.partial_state_float([0.0], [[1e308]], 1)
        with self.assertRaises(OverflowError):
            sm.partial_state_float([0.0, 0.0], [[1e308], [1e308]], 1)
        with self.assertRaises(OverflowError):
            sm.merge_float(page, page)

    def test_log_bases_for_equivalent_scores(self):
        scores = [-2, 0, 1]
        values = [[1], [-1], [4]]
        exact = sm.partial_state_exact(scores, values, 1)
        logits = [s * math.log(2) for s in scores]
        fp = sm.partial_state_float(logits, values, 1)
        maximum = max(logits)
        expected_ln = maximum + math.log(sum(math.exp(s - maximum) for s in logits))
        self.assertEqual(sm.lse_ln(fp), expected_ln)
        self.assertAlmostEqual(sm.lse_ln(fp) / math.log(2), sm.lse_base2_float(exact), places=14)
        self.assertAlmostEqual(sm.finalize_float(fp)[0][0],
                               float(sm.finalize_exact(exact)["output"][0]), places=14)
        with self.assertRaises(ValueError):
            sm.lse_ln(exact)
        with self.assertRaises(ValueError):
            sm.lse_base2_float(fp)

    def test_masked_positions_contribute_nothing(self):
        masked = sm.partial_state_float([-math.inf, 1.0, -math.inf, 0.0],
                                        [[1e308], [3], [-1e308], [1]], 1)
        plain = sm.partial_state_float([1.0, 0.0], [[3], [1]], 1)
        self.assertEqual(masked, plain)
        self.assertEqual(sm.merge_float(sm.empty_state(1), masked), plain)

    def test_empty_fully_masked_and_zero_mass(self):
        empty = sm.empty_state(2)
        masked = sm.partial_state_float([-math.inf] * 2, [[2, 3], [4, 5]], 2)
        self.assertEqual(masked, empty)
        self.assertEqual(sm.partial_state_float([], [], 2), empty)
        valid = sm.partial_state_float([1.0], [[3, -2]], 2)
        for st in (empty, masked, dict(empty, m=7.0), dict(empty, m=-math.inf)):
            self.assertEqual(sm.finalize_float(st), ([0.0, 0.0], -math.inf))
            self.assertEqual(sm.lse_ln(st), -math.inf)
            self.assertEqual(sm.merge_float(st, st), empty)
            self.assertEqual(sm.merge_float(st, valid), valid)
            self.assertEqual(sm.merge_float(valid, st), valid)

    def test_rounding_distinguishes_reduction_orders(self):
        # A fifth unpaired page is carried into the next level for adjacent pairs.
        pages = [sm.partial_state_float([0.0], [[x]], 1) for x in (1e16, 0, -1e16, 1, 2)]
        self.assertEqual(sm.merge_many(pages, 1, exact=False)["acc"], [3.0])
        self.assertEqual(sm.tree_merge(pages, 1, exact=False)["acc"], [2.0])
        self.assertEqual(sm.tree_merge(pages, 1, exact=False, pairing="divide")["acc"], [4.0])


class StateContractTests(unittest.TestCase):
    def test_identity_and_empty_reductions(self):
        for exact, number in ((True, Fraction), (False, float)):
            empty = sm.empty_state(3, exact=exact)
            self.assertEqual(empty, {"m": None, "l": 0, "acc": [0, 0, 0], "dim": 3})
            self.assertIs(type(empty["l"]), number)
            self.assertTrue(all(type(x) is number for x in empty["acc"]))
            self.assertEqual(sm.validate_state(empty, exact=exact), [])
            self.assertEqual(sm.merge_many([], 3, exact=exact), empty)
            for pairing in ("adjacent", "divide"):
                self.assertEqual(sm.tree_merge([], 3, exact=exact, pairing=pairing), empty)

    def test_merge_and_finalize_have_no_aliases_or_input_mutations(self):
        for exact in (True, False):
            partial = sm.partial_state_exact if exact else sm.partial_state_float
            merge = sm.merge_exact if exact else sm.merge_float
            a, b = partial([1], [[2, 3]], 2), partial([-1], [[4, 5]], 2)
            empty = sm.empty_state(2, exact=exact)
            states = [a, empty, b]
            before = deepcopy(states)
            for left, right, expected in ((empty, a, a), (a, empty, a), (empty, empty, empty)):
                result = merge(left, right)
                self.assertEqual(result, expected)
                self.assertIsNot(result, expected)
                self.assertIsNot(result["acc"], expected["acc"])
            results = [merge(a, b), sm.merge_many(states, 2, exact=exact),
                       sm.tree_merge(states, 2, exact=exact), sm.tree_merge([a], 2, exact=exact),
                       sm.tree_merge(states, 2, exact=exact, pairing="divide")]
            for result in results:
                result["acc"][0] = 99
            vector = sm.finalize_exact(a)["output"] if exact else sm.finalize_float(a)[0]
            vector[0] = 99
            self.assertEqual(states, before)

    def test_dimensions_flags_and_pairing(self):
        for dim in (0, -1, True, 1.0, None):
            with self.assertRaises(ValueError):
                sm.empty_state(dim)
            for partial in (sm.partial_state_float, sm.partial_state_exact):
                with self.assertRaises(ValueError):
                    partial([], [], dim)
        for flag in (0, 1, None, "true"):
            for reduce in (sm.merge_many, sm.tree_merge):
                with self.assertRaises(ValueError):
                    reduce([], 2, exact=flag)
        with self.assertRaises(ValueError):
            sm.tree_merge([], 2, exact=True, pairing="invalid")
        for exact, merge in ((True, sm.merge_exact), (False, sm.merge_float)):
            one, two = sm.empty_state(1, exact=exact), sm.empty_state(2, exact=exact)
            with self.assertRaises(ValueError):
                merge(one, two)
            for reduce in (sm.merge_many, sm.tree_merge):
                with self.assertRaises(ValueError):
                    reduce([one], 2, exact=exact)

    def test_invalid_input_shapes(self):
        for partial in (sm.partial_state_float, sm.partial_state_exact):
            for scores, values in (([], [[1]]), ([0], []), ([0], [[]]), ([0], [3]),
                                   ([0, 1], [[1], [2, 3]]), ((0,), [[1]]), ([0], ([1],))):
                with self.assertRaises(ValueError):
                    partial(scores, values, 1)

    def test_exact_rejects_inexact_inputs_and_bools(self):
        for score in (True, 1.0, Fraction(1), -math.inf):
            with self.assertRaises(ValueError):
                sm.partial_state_exact([score], [[1]], 1)
        for value in (False, 0.5, 1.0, "1"):
            with self.assertRaises(ValueError):
                sm.partial_state_exact([0], [[value]], 1)

    def test_float_rejects_invalid_scores_and_masked_values(self):
        for score in (math.nan, math.inf, False, "1", Fraction(2)):
            with self.assertRaises(ValueError):
                sm.partial_state_float([0, score], [[1], [2]], 1)
        for value in (math.inf, -math.inf, math.nan, True, "1"):
            for score in (0.0, -math.inf):
                with self.assertRaises(ValueError):
                    sm.partial_state_float([score], [[value]], 1)

    def test_bad_states_rejected_before_merge_and_finalize(self):
        for exact in (True, False):
            partial = sm.partial_state_exact if exact else sm.partial_state_float
            merge = sm.merge_exact if exact else sm.merge_float
            finalize = sm.finalize_exact if exact else sm.finalize_float
            good = partial([1], [[4]], 1)
            empty = sm.empty_state(1, exact=exact)
            bad_states = [None, {}, dict(good, dim=True), dict(good, dim=0),
                          dict(good, acc=[]), dict(good, acc=[False]), dict(good, acc=[math.nan]),
                          dict(good, l=-1), dict(good, l=0), dict(good, l=True),
                          dict(good, l=math.inf), dict(good, m=False), dict(good, m=math.nan),
                          dict(good, m=-math.inf), dict(empty, l=1), dict(empty, acc=[3])]
            if exact:
                bad_states.extend([dict(good, m=1.0), dict(good, l=1.0), dict(good, acc=[4.0])])
            for bad in bad_states:
                self.assertTrue(sm.validate_state(bad, exact=exact))
                with self.assertRaises(ValueError):
                    merge(empty, bad)
                with self.assertRaises(ValueError):
                    merge(bad, empty)
                with self.assertRaises(ValueError):
                    finalize(bad)

    def test_validation_never_formats_a_sentinel(self):
        secret = "".join(("private", " detail"))
        rendered = []

        class Sentinel:
            def __repr__(self):
                rendered.append(True)
                return secret

        marker = Sentinel()
        for exact in (True, False):
            empty = sm.empty_state(1, exact=exact)
            for field, value in (("m", marker), ("l", marker), ("dim", marker), ("acc", [marker])):
                bad = {**empty, field: value}
                errors = sm.validate_state(bad, exact=exact)
                self.assertTrue(errors)
                out = " ".join(errors)
                self.assertTrue(secret not in out)
        self.assertFalse(rendered)


class BoundaryAndStressTests(unittest.TestCase):
    def assert_exact_state_equal(self, actual, expected):
        self.assertEqual(actual, expected)
        self.assertEqual(actual["m"], expected["m"])
        self.assertIs(type(actual["l"]), Fraction)
        self.assertEqual(actual["l"], expected["l"])
        for x, y in zip(actual["acc"], expected["acc"]):
            self.assertIs(type(x), Fraction)
            self.assertEqual(x, y)

    def test_500_random_exact_triples(self):
        rng = random.Random(2027)
        merge = sm.merge_exact
        for trial in range(500):
            dim = rng.randint(1, 5)
            blocks, scores, values = [], [], []
            for _ in range(3):
                n = rng.randint(1, 8)
                s = [rng.randint(-90, 90) for _ in range(n)]
                v = [[Fraction(rng.randint(-20, 20), rng.randint(1, 12))
                      for _ in range(dim)] for _ in range(n)]
                blocks.append(sm.partial_state_exact(s, v, dim))
                scores.extend(s)
                values.extend(v)
            a, b, c = blocks
            with self.subTest(trial=trial):
                left = merge(merge(a, b), c)
                right = merge(a, merge(b, c))
                self.assert_exact_state_equal(left, right)
                self.assert_exact_state_equal(left, _direct_exact(scores, values, dim))
                for x, y in ((a, b), (b, c), (c, a)):
                    self.assert_exact_state_equal(merge(x, y), merge(y, x))

    def test_signed_zero_small_negatives_and_large_positive_scores(self):
        for peak in (35.0, 1000.0):
            scores = [-0.0, -1e-9, -0.125, peak, peak - 0.5]
            # Give small but representable weights a visible contribution at 35.
            values = [[1e14, 2], [3, 5], [-7, 1], [2, -4], [5, 6]]
            low = sm.partial_state_float(scores[:3], values[:3], 2)
            high = sm.partial_state_float(scores[3:], values[3:], 2)
            weights = [math.exp(s - peak) for s in scores]
            mass = math.fsum(weights)
            for merged in (sm.merge_float(low, high), sm.merge_float(high, low)):
                output, lse = sm.finalize_float(merged)
                self.assertEqual(merged["m"], peak)
                self.assertAlmostEqual(merged["l"], mass, delta=1e-12)
                self.assertAlmostEqual(lse, peak + math.log(mass), delta=1e-12)
                for j in range(2):
                    total = math.fsum(w * row[j] for w, row in zip(weights, values))
                    self.assertAlmostEqual(output[j], total / mass, delta=1e-12)

    def test_empty_exact_partial_is_a_two_sided_identity(self):
        for dim in (1, 3, 17):
            empty = sm.partial_state_exact([], [], dim)
            self.assert_exact_state_equal(empty, sm.empty_state(dim, exact=True))
            self.assertIsNone(empty["m"])
            for scores in ([-300], [1, 1], [-20, 5, 2]):
                values = [[Fraction(s + j, j + 1) for j in range(dim)] for s in scores]
                full = sm.partial_state_exact(scores, values, dim)
                self.assert_exact_state_equal(sm.merge_exact(empty, full), full)
                self.assert_exact_state_equal(sm.merge_exact(full, empty), full)

    def test_empty_fold_preserves_dimension_and_numeric_type(self):
        for dim in (1, 7, 64):
            for exact, number in ((True, Fraction), (False, float)):
                folded = sm.merge_many([], dim, exact=exact)
                self.assertEqual(folded, sm.empty_state(dim, exact=exact))
                self.assertEqual(len(folded["acc"]), dim)
                self.assertIs(type(folded["l"]), number)
                self.assertTrue(all(type(x) is number for x in folded["acc"]))
                folded["acc"][0] = 1
                self.assertEqual(sm.merge_many([], dim, exact=exact)["acc"], [number(0)] * dim)

    def test_log_bases_match_independent_partition_sums(self):
        ln2 = math.log(2)
        for scores in ([-24, -18, -3], [0] * 7, [-11, -2, 0, 0, 5], [37, 36, 18, 0]):
            values = [[1] for _ in scores]
            logits = [s * ln2 for s in scores]
            exact = sm.partial_state_exact(scores, values, 1)
            natural = sm.partial_state_float(logits, values, 1)
            log2_lse = sm.lse_base2_float(exact)
            ln_lse = sm.lse_ln(natural)
            power_sum = sum(Fraction(2) ** s for s in scores)
            exp_sum = math.fsum(math.exp(x) for x in logits)
            self.assertAlmostEqual(log2_lse, math.log(float(power_sum)) / ln2, delta=1e-12)
            self.assertAlmostEqual(ln_lse, math.log(exp_sum), delta=1e-12)
            self.assertAlmostEqual(log2_lse * ln2, ln_lse, delta=1e-12)

    def test_mixed_integer_float_unit_gaps_at_large_offsets(self):
        base = 1 << 53
        values = [[1.0], [0.0]]
        target = 1.0 / (1.0 + math.exp(-1.0))
        for high, low in ((base + 1, float(base)), (float(base + 2), base + 1),
                          (float(-base), -base - 1), (-base - 1, float(-base - 2))):
            a = sm.partial_state_float([high], values[:1], 1)
            b = sm.partial_state_float([low], values[1:], 1)
            full = sm.partial_state_float([high, low], values, 1)
            for mode, state in (("full", full), ("ab", sm.merge_float(a, b)),
                                ("ba", sm.merge_float(b, a))):
                with self.subTest(high=high, mode=mode):
                    self.assertAlmostEqual(sm.finalize_float(state)[0][0], target, delta=1e-12)

    def test_large_integer_maximum_is_rounded_after_adding_log_mass(self):
        base = 1 << 53
        for m in (base + 1, -base - 3):
            # m is halfway between adjacent floats. Both log corrections
            # lie strictly between zero and one, so round toward m + 1.
            scores = [m, m - 1]
            exact = sm.partial_state_exact(scores, [[1], [0]], 1)
            natural = sm.partial_state_float(scores, [[1], [0]], 1)
            with self.subTest(m=m, model="natural"):
                self.assertEqual(sm.lse_ln(natural), float(m + 1))
            with self.subTest(m=m, model="base2"):
                self.assertEqual(sm.lse_base2_float(exact), float(m + 1))


if __name__ == "__main__":
    unittest.main()
