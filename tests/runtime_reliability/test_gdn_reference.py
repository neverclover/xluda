"""CPU-only checks for the single-head Gated Delta Rule oracle."""

import importlib.util
import math
import random
import sys
import unittest
from copy import deepcopy
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "tools/gdn_reference.py"
spec = importlib.util.spec_from_file_location("_runtime_reliability_gdn_reference", TARGET)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


class GatedDeltaRuleTests(unittest.TestCase):
    def test_hand_computed_step(self):
        state, out = mod.step_gdr(
            [[1, 2], [3, 4]], q=[1, 1], k=[1, 0], v=[5, 6], decay=0.5, beta=1.0
        )
        # S_bar = [[0.5, 1], [1.5, 2]], prediction = [0.5, 1], err = [4.5, 5].
        # All values are exactly representable in binary.
        self.assertEqual(state, [[5.0, 6.0], [1.5, 2.0]])
        self.assertEqual(out, [6.5, 8.0])

    def test_fractional_write_with_rectangular_state(self):
        state, out = mod.step_gdr(
            [[2, 4, -2], [4, -2, 6]],
            q=[2, -1], k=[0.5, -0.5], v=[1, 3, -4], decay=0.5, beta=0.5,
        )
        # Prediction [-0.5, 1.5, -2] gives opposite row corrections of err / 4.
        self.assertEqual(state, [[1.375, 2.375, -1.5], [1.625, -1.375, 3.5]])
        self.assertEqual(out, [1.125, 6.125, -6.5])

    def test_zero_beta_only_decays(self):
        state = [[1, -2], [3, 4]]
        for decay in (1.0, 0.7, 0.25, 0.0):
            with self.subTest(decay=decay):
                expected = [[decay * x for x in row] for row in state]
                state, out = mod.step_gdr(state, [1, 0], [2, -3], [8, 9], decay, 0.0)
                self.assertEqual(state, expected)
                self.assertEqual(out, expected[0])

    def test_same_unit_key_overwrites_instead_of_accumulating(self):
        key = [1, 0]
        first, second = [5, 6], [-2, 1]
        inputs = [
            dict(q=key, k=key, v=value, decay=1.0, beta=1.0)
            for value in (first, second)
        ]
        result = mod.run_sequence(2, 2, 2, inputs, s0=[[9, -3], [3, 4]])
        self.assertEqual(result["states_trace"][0], [[5, 6], [3, 4]])
        self.assertEqual(result["states_trace"][1], [[-2, 1], [3, 4]])
        self.assertEqual(result["final_state"][0], second)
        self.assertEqual(result["outputs"], [first, second])

    def test_unit_key_interpolates_between_prediction_and_value(self):
        # For q = k and k^T k = 1, o = (1 - beta) * prediction + beta * v.
        key = [0.6, 0.8]
        value = [5, -2]
        beta = 0.25
        _, out = mod.step_gdr([[1, 2], [3, 4]], key, key, value, 0.5, beta)
        for j, prediction in enumerate([1.5, 2.2]):
            expected = (1.0 - beta) * prediction + beta * value[j]
            self.assertAlmostEqual(out[j], expected, delta=1e-12)

    def test_zero_decay_discards_all_history(self):
        state, out = mod.step_gdr(
            [[100, -20, 10], [3, 8, 7]],
            q=[1, 1], k=[-1, 2], v=[4, -6, 8], decay=0.0, beta=0.25,
        )
        self.assertEqual(state, [[-1, 1.5, -2], [2, -3, 4]])
        self.assertEqual(out, [1, -1.5, 2])

    def test_zero_rows_and_calls_are_independent(self):
        state = mod.zeros_state(3, 3)
        other = mod.zeros_state(3, 3)
        self.assertEqual(state, [[0.0, 0.0, 0.0]] * 3)
        state[0][0] = 5
        self.assertEqual(state[1][0], 0.0)
        self.assertEqual(state[2][0], 0.0)
        self.assertEqual(other[0][0], 0.0)

    def test_step_leaves_inputs_unchanged(self):
        state = [[1, 2], [3, 4]]
        q, k, v = [1, 1], [1, 0], [5, 6]
        before = deepcopy((state, q, k, v))
        new_state, out = mod.step_gdr(state, q, k, v, 0.5, 1.0)
        self.assertEqual((state, q, k, v), before)
        self.assertIsNot(new_state, state)
        for old_row, new_row in zip(state, new_state, strict=True):
            self.assertIsNot(new_row, old_row)
        out[0] = new_state[1][0] = 99
        self.assertEqual((state, q, k, v), before)

    def test_independent_post_update_snapshots(self):
        step = dict(q=[1], k=[1], v=[4], decay=1.0, beta=0.5)
        result = mod.run_sequence(3, 1, 1, [step] * 3)
        trace = result["states_trace"]
        self.assertEqual(trace, [[[2.0]], [[3.0]], [[3.5]]])
        self.assertEqual(result["outputs"], [[2.0], [3.0], [3.5]])
        trace[0][0][0] = -1
        self.assertEqual(trace[1], [[3.0]])
        self.assertEqual(trace[-1], [[3.5]])
        self.assertEqual(result["final_state"], [[3.5]])
        trace[-1][0][0] = -2
        self.assertEqual(result["final_state"], [[3.5]])
        self.assertEqual(result["outputs"][-1], [3.5])

    def test_chunk_boundaries_preserve_every_output_and_final_state(self):
        rng = random.Random(7)
        d_k, d_v = 4, 6

        def vector(size):
            return [rng.uniform(-1.0, 1.0) for _ in range(size)]

        inputs = []
        for _ in range(25):
            key = vector(d_k)
            norm = math.sqrt(sum(x * x for x in key))
            inputs.append({
                "q": vector(d_k),
                "k": [x / norm for x in key],
                "v": vector(d_v),
                "decay": rng.uniform(0.5, 1.0),
                "beta": rng.uniform(0.0, 1.0),
            })
        s0 = [vector(d_v) for _ in range(d_k)]
        before = deepcopy((inputs, s0))
        expected = mod.run_sequence(25, d_k, d_v, inputs, s0)
        self.assertEqual(len(expected["outputs"]), 25)
        self.assertEqual(len(expected["states_trace"]), 25)
        self.assertEqual(expected["final_state"], expected["states_trace"][-1])
        self.assertEqual((inputs, s0), before)

        for size, count in ((1, 25), (4, 7), (7, 4), (25, 1), (100, 1)):
            with self.subTest(chunk_size=size):
                actual = mod.run_chunked_gdr(inputs, d_k, d_v, size, s0)
                self.assertEqual(actual["chunk_size"], size)
                self.assertEqual(actual["chunk_count"], count)
                for field, rows in (("outputs", 25), ("final_state", d_k)):
                    self.assertEqual(len(actual[field]), rows)
                    for i, row in enumerate(actual[field]):
                        self.assertEqual(len(row), d_v)
                        for j, value in enumerate(row):
                            self.assertLess(
                                abs(value - expected[field][i][j]), 1e-11,
                                f"{field}[{i}][{j}] differs at chunk_size={size}",
                            )
                self.assertEqual((inputs, s0), before)

    def test_empty_inputs_copy_initial_state(self):
        s0 = [[1, 2, 3], [-4, 5, 6]]
        seq = mod.run_sequence(0, 2, 3, [], s0)
        chunks = mod.run_chunked_gdr([], 2, 3, 4, s0)
        self.assertEqual(seq["states_trace"], [])
        self.assertEqual(chunks["chunk_count"], 0)
        self.assertEqual(chunks["chunk_size"], 4)
        for result in (seq, chunks):
            self.assertEqual(result["outputs"], [])
            self.assertEqual(result["final_state"], s0)
            self.assertIsNot(result["final_state"], s0)
            for row, original in zip(result["final_state"], s0, strict=True):
                self.assertIsNot(row, original)
            result["final_state"][0][0] = 77
            self.assertEqual(s0[0][0], 1)

    def test_empty_inputs_default_to_zeros(self):
        result = mod.run_chunked_gdr([], 2, 1, 3)
        self.assertEqual(result["final_state"], [[0.0], [0.0]])
        self.assertEqual(result["outputs"], [])
        self.assertEqual(result["chunk_count"], 0)
        self.assertEqual(mod.run_sequence(0, 2, 1, [])["final_state"], [[0.0], [0.0]])


class InputValidationTests(unittest.TestCase):
    def setUp(self):
        self.state = [[1.0, 2.0], [3.0, 4.0]]
        self.item = dict(q=[1, 0], k=[0, 1], v=[5, 6], decay=0.5, beta=0.5)

    def test_gate_ranges(self):
        for field, invalid in (("decay", (1.5, -0.1)), ("beta", (-0.01, 1.1))):
            for value in invalid:
                with self.subTest(field=field, value=value):
                    with self.assertRaisesRegex(ValueError, field):
                        mod.step_gdr(self.state, **{**self.item, field: value})

    def test_extrapolation_only_relaxes_decay_bounds(self):
        item = dict(self.item, decay=1.5, beta=0.0, allow_unbounded_decay=True)
        state, out = mod.step_gdr(self.state, **item)
        self.assertEqual(state, [[1.5, 3.0], [4.5, 6.0]])
        self.assertEqual(out, [1.5, 3.0])
        _, out = mod.step_gdr(self.state, **dict(item, decay=-0.5))
        self.assertEqual(out, [-0.5, -1.0])
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(decay=value), self.assertRaisesRegex(ValueError, "decay"):
                mod.step_gdr(self.state, **dict(item, decay=value))
        with self.assertRaisesRegex(ValueError, "beta"):
            mod.step_gdr(self.state, **dict(item, beta=1.1))
        with self.assertRaisesRegex(ValueError, "allow_unbounded_decay"):
            mod.step_gdr(self.state, **dict(item, allow_unbounded_decay=1))

    def test_vector_lengths_and_state_shape(self):
        for field, values in (("q", [1]), ("k", [1, 2, 3]), ("v", [])):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                mod.step_gdr(self.state, **{**self.item, field: values})
        for state in ([], [[]], [1, 2], [[1, 2], [3]], [[1], []], ((1, 2), (3, 4))):
            with self.subTest(state=state), self.assertRaisesRegex(ValueError, "state"):
                mod.step_gdr(state, **self.item)

    def test_reject_invalid_numbers_in_all_fields(self):
        for bad in (float("nan"), math.inf, -math.inf, True, "1", None, 10**400):
            with self.subTest(field="state", bad=bad):
                with self.assertRaisesRegex(ValueError, "state"):
                    mod.step_gdr([[1, 2], [3, bad]], **self.item)
            for field in ("q", "k", "v", "decay", "beta"):
                value = [1, bad] if field in ("q", "k", "v") else bad
                with self.subTest(field=field, bad=bad):
                    with self.assertRaisesRegex(ValueError, field):
                        mod.step_gdr(self.state, **{**self.item, field: value})

    def test_dimensions_and_chunk_size_must_be_positive_integers(self):
        for bad in (0, -1, True, 1.0, "2"):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "d_k"):
                    mod.zeros_state(bad, 2)
                with self.assertRaisesRegex(ValueError, "d_v"):
                    mod.zeros_state(2, bad)
                with self.assertRaisesRegex(ValueError, "chunk_size"):
                    mod.run_chunked_gdr([], 2, 2, bad)
        with self.assertRaisesRegex(ValueError, "d_k"):
            mod.run_sequence(0, True, 1, [], [[1]])

    def test_validate_initial_state_even_when_empty(self):
        for s0 in ([[1, 2]], [[1], [2]], [[1, 2], [3, math.nan]]):
            with self.subTest(s0=s0):
                with self.assertRaisesRegex(ValueError, "s0"):
                    mod.run_sequence(0, 2, 2, [], s0)
                with self.assertRaisesRegex(ValueError, "s0"):
                    mod.run_chunked_gdr([], 2, 2, 3, s0)

    def test_invalid_sequence_length_and_records(self):
        for length in (0, 2, -1, True, 1.0):
            with self.subTest(length=length), self.assertRaisesRegex(ValueError, "seq_len"):
                mod.run_sequence(length, 2, 2, [self.item])
        with self.assertRaisesRegex(ValueError, "inputs"):
            mod.run_chunked_gdr(None, 2, 2, 1)
        with self.assertRaisesRegex(ValueError, "dict"):
            mod.run_sequence(1, 2, 2, [None])
        for field in self.item:
            incomplete = self.item.copy()
            del incomplete[field]
            with self.subTest(missing=field), self.assertRaisesRegex(ValueError, field):
                mod.run_sequence(2, 2, 2, [self.item, incomplete])


class SequencePropertyTests(unittest.TestCase):
    def setUp(self):
        self.s0 = [[1, -2, 0], [3, 0, -1], [0, 4, 2], [-1, 2, 3]]
        self.d_k, self.d_v = len(self.s0), len(self.s0[0])

    def _inputs(self, length):
        rng = random.Random(37)

        def vector(size):
            return [rng.uniform(-1.0, 1.0) for _ in range(size)]

        inputs = []
        for _ in range(length):
            key = vector(self.d_k)
            norm = math.hypot(*key)
            inputs.append({
                "q": vector(self.d_k),
                "k": [x / norm for x in key],
                "v": vector(self.d_v),
                "decay": rng.uniform(0.8, 1.0),
                "beta": rng.random(),
            })
        return inputs

    def test_value_scaling_from_zero_state(self):
        inputs = self._inputs(37)
        c = -2.75
        scaled_inputs = [dict(item, v=[c * x for x in item["v"]]) for item in inputs]
        base = mod.run_sequence(37, self.d_k, self.d_v, inputs)
        scaled = mod.run_sequence(37, self.d_k, self.d_v, scaled_inputs)
        for field, rows in (("outputs", 37), ("final_state", self.d_k)):
            with self.subTest(field=field):
                self.assertEqual(len(scaled[field]), rows)
                for original, actual in zip(base[field], scaled[field], strict=True):
                    self.assertEqual(len(actual), self.d_v)
                    for x, y in zip(original, actual, strict=True):
                        self.assertAlmostEqual(y, c * x, delta=1e-11)

    def test_unit_keys_bound_frobenius_norm_for_200_steps(self):
        inputs = self._inputs(200)
        trace = mod.run_sequence(200, self.d_k, self.d_v, inputs)["states_trace"]
        self.assertEqual(len(trace), 200)
        bound_sq = 0.0
        for t, (item, state) in enumerate(zip(inputs, trace, strict=True)):
            with self.subTest(step=t):
                self.assertAlmostEqual(math.hypot(*item["k"]), 1.0, delta=1e-14)
                # Only the component along k changes after decay. Its new value
                # is a convex combination of the prediction and v, so
                # ||S_new||_F^2 <= decay^2 ||S||_F^2 + beta ||v||_2^2.
                bound_sq = (
                    item["decay"] ** 2 * bound_sq
                    + item["beta"] * math.fsum(x * x for x in item["v"])
                )
                norm = math.sqrt(math.fsum(x * x for row in state for x in row))
                self.assertTrue(math.isfinite(norm))
                self.assertLessEqual(norm, math.sqrt(bound_sq) + 1e-12)

    def test_37_steps_match_across_chunk_sizes(self):
        inputs = self._inputs(37)
        expected = mod.run_sequence(37, self.d_k, self.d_v, inputs, self.s0)
        for size, count in ((3, 13), (11, 4), (13, 3), (37, 1), (64, 1)):
            with self.subTest(chunk_size=size):
                actual = mod.run_chunked_gdr(inputs, self.d_k, self.d_v, size, self.s0)
                self.assertEqual(actual["chunk_size"], size)
                self.assertEqual(actual["chunk_count"], count)
                self.assertEqual(actual["outputs"], expected["outputs"])
                self.assertEqual(actual["final_state"], expected["final_state"])

    def test_each_snapshot_equals_its_prefix_final_state(self):
        inputs = self._inputs(37)
        result = mod.run_sequence(37, self.d_k, self.d_v, inputs, self.s0)
        self.assertEqual(len(result["states_trace"]), 37)
        for length, snapshot in enumerate(result["states_trace"], start=1):
            with self.subTest(prefix_length=length):
                prefix = mod.run_sequence(
                    length, self.d_k, self.d_v, inputs[:length], self.s0
                )
                self.assertEqual(snapshot, prefix["final_state"])

    def test_bad_fifth_step_leaves_initial_state_unchanged(self):
        inputs = self._inputs(7)
        inputs[4]["v"].pop()
        before = deepcopy(self.s0)
        with self.assertRaisesRegex(ValueError, "v must be a list of length"):
            mod.run_sequence(7, self.d_k, self.d_v, inputs, self.s0)
        self.assertEqual(self.s0, before)

        # The first chunk completes before the invalid value in the second.
        with self.assertRaisesRegex(ValueError, "v must be a list of length"):
            mod.run_chunked_gdr(inputs, self.d_k, self.d_v, 3, self.s0)
        self.assertEqual(self.s0, before)


if __name__ == "__main__":
    unittest.main()
