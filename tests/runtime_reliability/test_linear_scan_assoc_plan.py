"""CPU-only checks for affine prefixes, state recurrences and S4 steps."""

import importlib.util
import math
import random
import unittest
from copy import deepcopy
from fractions import Fraction
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "linear_scan_assoc_plan", ROOT / "tools" / "linear_scan_assoc_plan.py"
)
plan = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(plan)


def _fraction_op(rng):
    # Nonzero slopes keep the entire history visible in long prefixes.
    slope = Fraction(rng.choice((-5, -2, -1, 1, 2, 5)), 3)
    return slope, Fraction(rng.randint(-9, 9), 5)


class AffineScanTests(unittest.TestCase):
    def test_compose_applies_first_then_second(self):
        first, second = (2, 1), (3, 4)
        combined = plan.compose(first, second)
        self.assertEqual(combined, (6, 7))
        self.assertEqual(plan.apply_op(first, 5), 11)
        self.assertEqual(plan.apply_op(second, 11), 37)
        self.assertEqual(plan.apply_op(combined, 5), 37)
        self.assertEqual(plan.compose(second, first), (6, 9))

    def test_exact_arithmetic_preserves_fractions(self):
        op = plan.compose([Fraction(1, 3), 2], [Fraction(2, 5), Fraction(1, 7)])
        self.assertEqual(op, (Fraction(2, 15), Fraction(33, 35)))
        self.assertEqual(plan.apply_op(op, Fraction(3, 7)), 1)
        self.assertIsInstance(plan.apply_op(op, Fraction(3, 7)), Fraction)

    def test_fraction_associativity(self):
        rng = random.Random(831)
        for _ in range(200):
            a, b, c = (_fraction_op(rng) for _ in range(3))
            left = plan.compose(plan.compose(a, b), c)
            right = plan.compose(a, plan.compose(b, c))
            self.assertEqual(left, right)

    def test_float_associativity_on_points(self):
        rng = random.Random(832)
        for _ in range(200):
            a, b, c = [(rng.uniform(-3, 3), rng.uniform(-5, 5)) for _ in range(3)]
            left = plan.compose(plan.compose(a, b), c)
            right = plan.compose(a, plan.compose(b, c))
            x = rng.uniform(-10, 10)
            self.assertLess(abs(plan.apply_op(left, x) - plan.apply_op(right, x)), 1e-9)

    def test_inclusive_prefixes_and_input_ownership(self):
        ops = [[2, 1], [3, 4], [0, -2], [-1, 3]]
        for prefix in (plan.sequential_prefix, plan.parallel_prefix_hillis_steele):
            result = prefix(ops)
            self.assertEqual(result, [(2, 1), (6, 7), (0, -2), (0, 5)])
            self.assertIsNot(result, ops)
            self.assertEqual(ops, [[2, 1], [3, 4], [0, -2], [-1, 3]])
        self.assertEqual(plan.parallel_scan_states(ops, 5), [11, 37, -2, 5])

    def test_exact_prefixes_and_states_across_lengths(self):
        rng = random.Random(833)
        for n in (0, 1, 2, 3, 4, 7, 8, 9, 31, 64, 65, 100):
            with self.subTest(n=n):
                ops = [_fraction_op(rng) for _ in range(n)]
                h0 = Fraction(7, 11)
                h = h0
                expected = []
                for a, b in ops:
                    h = a * h + b
                    expected.append(h)
                prefixes = plan.sequential_prefix(ops)
                self.assertEqual(plan.parallel_prefix_hillis_steele(ops), prefixes)
                self.assertEqual([plan.apply_op(p, h0) for p in prefixes], expected)
                states = plan.scan_states(ops, h0)
                self.assertEqual(states, expected)
                self.assertEqual(plan.parallel_scan_states(ops, h0), states)

    def test_float_scans_against_direct_recurrence(self):
        rng = random.Random(834)
        for trial in range(100):
            with self.subTest(trial=trial):
                ops = [
                    (rng.uniform(-0.9, 0.9), rng.uniform(-5, 5))
                    for _ in range(rng.randint(1, 100))
                ]
                h0 = rng.uniform(-2, 2)
                h = h0
                expected = []
                for a, b in ops:
                    h = a * h + b
                    expected.append(h)
                states = plan.scan_states(ops, h0)
                prefixes = plan.sequential_prefix(ops)
                parallel_prefixes = plan.parallel_prefix_hillis_steele(ops)
                for (a, b), (pa, pb) in zip(prefixes, parallel_prefixes, strict=True):
                    self.assertLess(abs(a - pa), 1e-12)
                    self.assertLess(abs(b - pb), 1e-12)
                parallel = plan.parallel_scan_states(ops, h0)
                for direct, state, prefix, other in zip(
                    expected, states, prefixes, parallel, strict=True
                ):
                    self.assertLess(abs(state - direct), 1e-9)
                    self.assertLess(abs(plan.apply_op(prefix, h0) - state), 1e-12)
                    self.assertLess(abs(other - direct), 1e-12)


class ScanBoundaryTests(unittest.TestCase):
    def test_alternating_slopes_over_512_steps(self):
        ops = [(0.8 if i % 2 == 0 else -0.8, math.sin(0.31 * i)) for i in range(512)]
        h0 = -1.25
        direct = plan.scan_states(ops, h0)
        parallel = plan.parallel_scan_states(ops, h0)
        h = h0
        for (a, b), state, other in zip(ops, direct, parallel, strict=True):
            h = a * h + b
            self.assertEqual(state, h)
            self.assertLess(abs(other - state), 1e-12)

    def test_decay_across_float_range(self):
        steps = [
            (0.125, 1.0),
            (4, -2.0),
            (100, 0.5),
            (300, -3.0),
            (700, 0.0),
            (740, 0.0),
            (800, 7.0),
            (0.25, -1.0),
        ]
        ops = [(math.exp(-k), b) for k, b in steps]
        h0 = 1e150
        direct = plan.scan_states(ops, h0)
        parallel = plan.parallel_scan_states(ops, h0)
        exact = Fraction(h0)
        for (a, b), state, other in zip(ops, direct, parallel, strict=True):
            exact = Fraction(a) * exact + Fraction(b)
            for result in (state, other):
                self.assertTrue(math.isfinite(result))
                self.assertTrue(math.isclose(result, float(exact), rel_tol=1e-12))
        self.assertLess(parallel[4], 0.0)
        self.assertEqual(parallel[5:7], [0.0, 7.0])

    def test_scan_states_preserves_input_pairs_and_container(self):
        for container in (list, tuple):
            ops = container([[2, 1], (-1, 3), [Fraction(1, 2), 0]])
            before = deepcopy(ops)
            self.assertEqual(plan.scan_states(ops, 3), [7, -4, -2])
            self.assertEqual(ops, before)

    def test_parallel_prefix_results_are_independent(self):
        ops = [[2, 1], [3, 4], [-1, 2]]
        first = plan.parallel_prefix_hillis_steele(ops)
        self.assertIsNot(first, ops)
        first[0] = (0, 0)
        first[-1] = (1, 1)
        second = plan.parallel_prefix_hillis_steele(ops)
        self.assertIsNot(second, first)
        self.assertEqual(second, [(2, 1), (6, 7), (-6, -5)])
        self.assertEqual(ops, [[2, 1], [3, 4], [-1, 2]])

    def test_nonuniform_zoh_steps(self):
        dts = [0.125, 0.0, 1e-7, 0.75, 2.5, 0.01, 0.375]
        us = [2, -4, 1, 3, -0.5, 0, 1.25]
        ops = []
        for dt, u in zip(dts, us, strict=True):
            a_bar, b_bar = plan.zoh_discretize(-1.25, dt)
            ops.append((a_bar, b_bar * u))

        # Preserve each rounded ZOH pair exactly while testing regrouping.
        pairs = [(Fraction(a), Fraction(b)) for a, b in ops]
        h0 = Fraction(3, 4)
        exact = plan.scan_states(pairs, h0)
        self.assertEqual(plan.parallel_scan_states(pairs, h0), exact)
        self.assertEqual(
            plan.parallel_prefix_hillis_steele(pairs), plan.sequential_prefix(pairs)
        )
        direct = plan.scan_states(ops, float(h0))
        parallel = plan.parallel_scan_states(ops, float(h0))
        for expected, state, other in zip(exact, direct, parallel, strict=True):
            self.assertLess(abs(float(expected) - state), 1e-12)
            self.assertLess(abs(other - state), 1e-12)

    def test_zoh_preserves_input_when_rate_times_step_underflows(self):
        # The O(a*dt) relative correction is far below one ulp of the response.
        for a in (-1e-10, 1e-10):
            for dt in (1e-307, 1e-315):
                with self.subTest(a=a, dt=dt):
                    self.assertEqual(plan.zoh_discretize(a, dt), (1.0, dt))
                    self.assertEqual(plan.ssm_scan(a, [1e307], dt), [dt * 1e307])


class DiscretizationTests(unittest.TestCase):
    def test_zero_rate(self):
        self.assertEqual(plan.zoh_discretize(0.0, 0.375), (1.0, 0.375))
        self.assertEqual(plan.ssm_scan(0.0, [2, -4, 1], 0.5), [1.0, -1.0, -0.5])

    def test_zero_step_is_identity(self):
        for a in (-1.5, 0.0, 2.0):
            self.assertEqual(plan.zoh_discretize(a, 0.0), (1.0, 0.0))
            self.assertEqual(plan.euler_discretize(a, 0.0), (1.0, 0.0))
            self.assertEqual(plan.ssm_scan(a, [1, 2], 0.0, h0=3), [3.0, 3.0])

    def test_zoh_unit_decay(self):
        a_bar, b_bar = plan.zoh_discretize(-1.0, 1.0)
        self.assertAlmostEqual(a_bar, math.exp(-1.0), delta=1e-12)
        self.assertAlmostEqual(b_bar, 1.0 - math.exp(-1.0), delta=1e-12)

    def test_zoh_rate_threshold_includes_both_endpoints(self):
        dt = 1e12
        for a in (-1e-12, 1e-12):
            self.assertEqual(plan.zoh_discretize(a, dt), (math.exp(a * dt), dt))
        a = -2e-12
        _, b_bar = plan.zoh_discretize(a, dt)
        self.assertAlmostEqual(b_bar / dt, (1 - math.exp(-2)) / 2, delta=1e-12)

    def test_zoh_small_step_limit(self):
        dt = 1e-6
        a_bar, b_bar = plan.zoh_discretize(-2.0, dt)
        self.assertLess(abs((a_bar - 1) / dt + 2), 1e-4)
        self.assertLess(abs(b_bar / dt - 1), 1e-4)
        # exp(-dt) rounds to 1 here, but the input response remains nonzero.
        dt = 1e-20
        self.assertLess(abs(plan.zoh_discretize(-1.0, dt)[1] / dt - 1), 1e-12)

    def test_zoh_states_against_analytic_recurrence(self):
        a, dt, h0 = -0.75, 0.2, 1.25
        us = [1, -2.5, Fraction(3, 4), 0, 4]
        a_bar = math.exp(a * dt)
        b_bar = (a_bar - 1) / a
        states = plan.ssm_scan(a, us, dt, h0, mode="zoh")
        self.assertEqual(plan.ssm_scan(a, us, dt, h0), states)
        h = h0
        for u, state in zip(us, states, strict=True):
            h = a_bar * h + b_bar * float(u)
            self.assertLess(abs(state - h), 1e-12)

    def test_forward_euler_steps(self):
        self.assertEqual(plan.euler_discretize(-2.0, 0.25), (0.5, 0.25))
        states = plan.ssm_scan(-2.0, [4, 0, -2], 0.25, h0=2, mode="euler")
        self.assertEqual(states, [2.0, 1.0, 0.0])
        self.assertEqual(plan.ssm_scan(-2.0, [], 0.25), [])


class ValidationTests(unittest.TestCase):
    def test_malformed_operators_including_singleton_scans(self):
        for bad in (None, (), [1], (1, 2, 3), "12", {0: 1, 1: 2}):
            self.assertRaises(ValueError, plan.compose, bad, (1, 2))
            self.assertRaises(ValueError, plan.compose, (1, 2), bad)
            self.assertRaises(ValueError, plan.apply_op, bad, 1)
            self.assertRaises(ValueError, plan.sequential_prefix, [bad])
            self.assertRaises(ValueError, plan.parallel_prefix_hillis_steele, [bad])

    def test_invalid_numbers_and_initial_states(self):
        for bad in (True, False, math.nan, math.inf, -math.inf, "1", None):
            self.assertRaises(ValueError, plan.compose, (bad, 0), (1, 2))
            self.assertRaises(ValueError, plan.compose, (1, 2), (0, bad))
            self.assertRaises(ValueError, plan.apply_op, (1, 2), bad)
            self.assertRaises(ValueError, plan.scan_states, [], bad)
            self.assertRaises(ValueError, plan.parallel_scan_states, [], bad)
            self.assertRaises(ValueError, plan.ssm_scan, -1, [bad], 0.25)
            self.assertRaises(ValueError, plan.ssm_scan, -1, [], 0.25, bad)
            for discretize in (plan.zoh_discretize, plan.euler_discretize):
                self.assertRaises(ValueError, discretize, bad, 0.25)
                self.assertRaises(ValueError, discretize, -1, bad)

    def test_negative_step_and_invalid_mode(self):
        self.assertRaises(ValueError, plan.zoh_discretize, 1, -0.1)
        self.assertRaises(ValueError, plan.euler_discretize, 1, -0.1)
        self.assertRaises(ValueError, plan.ssm_scan, 1, [], -0.1)
        self.assertRaises(ValueError, plan.ssm_scan, 1, [], 0.1, mode="unknown")

    def test_errors_omit_value_repr(self):
        sentinel = object()
        marker = repr(sentinel)
        for function, args in (
            (plan.compose, ((1, sentinel), (2, 3))),
            (plan.apply_op, (sentinel, 2)),
            (plan.parallel_scan_states, ([], sentinel)),
            (plan.zoh_discretize, (1, sentinel)),
            (plan.ssm_scan, (1, [sentinel], 1)),
            (plan.ssm_scan, (1, [], 1, 0, sentinel)),
        ):
            with self.assertRaises(ValueError) as caught:
                function(*args)
            self.assertTrue(marker not in str(caught.exception))


if __name__ == "__main__":
    unittest.main()
