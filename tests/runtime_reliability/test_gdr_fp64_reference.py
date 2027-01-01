import copy
import math
import unittest

from tools.gdr_fp64_reference import recurrent_gdr_fp64


class GdrFp64ReferenceTests(unittest.TestCase):
    def test_single_step_hand_calculation(self):
        out, state = recurrent_gdr_fp64(
            [[[[1.0]]]], [[[[1.0]]]], [[[[2.0]]]], [[[0.0]]], [[[0.5]]],
            output_final_state=True,
        )
        self.assertEqual(out, [[[[1.0]]]])
        self.assertEqual(state, [[[[1.0]]]])

    def test_two_steps_exact_scalar_fraction(self):
        out, state = recurrent_gdr_fp64(
            [[[[1.0]], [[1.0]]]], [[[[1.0]], [[1.0]]]], [[[[2.0]], [[4.0]]]],
            [[[0.0], [0.0]]], [[[0.5], [0.5]]], output_final_state=True,
        )
        self.assertEqual(out, [[[[1.0]], [[2.5]]]])
        self.assertEqual(state, [[[[2.5]]]])

    def test_beta_zero_only_decays_state(self):
        initial = [[[[3.0]]]]
        out, state = recurrent_gdr_fp64(
            [[[[2.0]]]], [[[[4.0]]]], [[[[99.0]]]], [[[math.log(0.5)]]], [[[0.0]]],
            initial_state=initial, output_final_state=True, scale=1.0,
        )
        self.assertEqual(state, [[[[1.5]]]])
        self.assertEqual(out, [[[[3.0]]]])

    def test_outer_product_orientation(self):
        out, state = recurrent_gdr_fp64(
            [[[[1.0, 1.0]]]], [[[[1.0, 2.0]]]], [[[[3.0, 4.0]]]],
            [[[0.0]]], [[[1.0]]], scale=1.0, output_final_state=True,
        )
        self.assertEqual(state, [[[[3.0, 4.0], [6.0, 8.0]]]])
        self.assertEqual(out, [[[[9.0, 12.0]]]])

    def test_l2_normalization_scales_q_only(self):
        q = [[[[3.0, 4.0]]]]
        k = [[[[3.0, 4.0]]]]
        v = [[[[1.0]]]]
        g = [[[0.0]]]
        beta = [[[1.0]]]
        out, state = recurrent_gdr_fp64(
            q, k, v, g, beta, scale=2.0, use_qk_l2norm=True,
            output_final_state=True, l2_eps=0.0,
        )
        self.assertAlmostEqual(math.sqrt(sum(x * x for x in [2.0 * 3.0 / 5.0, 2.0 * 4.0 / 5.0])), 2.0)
        self.assertAlmostEqual(math.sqrt(sum(x[0] * x[0] for x in state[0][0])), 1.0)
        self.assertAlmostEqual(out[0][0][0][0], 2.0, places=14)

    def test_l2_normalization_uses_epsilon(self):
        out, state = recurrent_gdr_fp64(
            [[[[0.0, 0.0]]]], [[[[0.0, 0.0]]]], [[[[2.0]]]],
            [[[0.0]]], [[[1.0]]], use_qk_l2norm=True, l2_eps=4.0,
            scale=1.0, output_final_state=True,
        )
        self.assertEqual(state, [[[[0.0], [0.0]]]])
        self.assertEqual(out, [[[[0.0]]]])

    def test_gqa_matches_manual_non_gqa_repeat(self):
        q = [[[[1.0], [2.0]]]]
        k = [[[[1.0], [3.0]]]]
        v = [[[[2.0], [4.0], [6.0], [8.0]]]]
        g = [[[0.0, 0.1]]]
        beta = [[[0.5, 0.25]]]
        got, got_state = recurrent_gdr_fp64(q, k, v, g, beta, scale=1.0, output_final_state=True)
        q_rep = [[[[1.0], [1.0], [2.0], [2.0]]]]
        k_rep = [[[[1.0], [1.0], [3.0], [3.0]]]]
        g_rep = [[[0.0, 0.0, 0.1, 0.1]]]
        b_rep = [[[0.5, 0.5, 0.25, 0.25]]]
        expected, expected_state = recurrent_gdr_fp64(
            q_rep, k_rep, v, g_rep, b_rep, scale=1.0, gqa_repeat=False,
            output_final_state=True,
        )
        self.assertEqual(got, expected)
        self.assertEqual(got_state, expected_state)

    def test_head_first_layout(self):
        out, state = recurrent_gdr_fp64(
            [[[[1.0], [1.0]]]], [[[[1.0], [1.0]]]], [[[[2.0], [4.0]]]],
            [[[0.0, 0.0]]], [[[0.5, 0.5]]], head_first=True,
            output_final_state=True,
        )
        self.assertEqual(out, [[[[1.0], [2.5]]]])
        self.assertEqual(state, [[[[2.5]]]])

    def test_initial_state_is_not_modified(self):
        initial = [[[[1.5, -2.0], [3.0, 4.0]]]]
        snapshot = copy.deepcopy(initial)
        recurrent_gdr_fp64(
            [[[[1.0, 0.0]]]], [[[[0.0, 1.0]]]], [[[[2.0, 3.0]]]],
            [[[0.0]]], [[[0.5]]], scale=1.0, initial_state=initial,
            output_final_state=True,
        )
        self.assertEqual(initial, snapshot)

    def test_empty_time_dimension_with_initial_state(self):
        out, state = recurrent_gdr_fp64(
            [[]], [[]], [[]], [[]], [[]], initial_state=[[[[2.0, 3.0]]]],
            output_final_state=True,
        )
        self.assertEqual(out, [[]])
        self.assertEqual(state, [[[[2.0, 3.0]]]])

    def test_empty_time_dimension_without_final_state(self):
        out, state = recurrent_gdr_fp64([[]], [[]], [[]], [[]], [[]])
        self.assertEqual(out, [[]])
        self.assertIsNone(state)

    def test_mismatched_batch_is_rejected(self):
        with self.assertRaises(ValueError):
            recurrent_gdr_fp64([[[[1.0]]]], [[[[1.0]]]], [], [[[0.0]]], [[[1.0]]])

    def test_ragged_four_dimensional_input_is_rejected(self):
        q = [[[[1.0]], [[2.0, 3.0]]]]
        with self.assertRaises(ValueError):
            recurrent_gdr_fp64(q, q, [[[[1.0], [1.0]]]], [[[0.0, 0.0]]], [[[1.0, 1.0]]])

    def test_ragged_three_dimensional_input_is_rejected(self):
        q = [[[[1.0]], [[2.0]]]]
        g = [[[0.0], [0.1, 0.2]]]
        with self.assertRaises(ValueError):
            recurrent_gdr_fp64(q, q, [[[[1.0]], [[1.0]]]], g, [[[1.0], [1.0]]])

    def test_feature_dimension_mismatch_is_rejected(self):
        with self.assertRaises(ValueError):
            recurrent_gdr_fp64(
                [[[[1.0, 2.0]]]], [[[[1.0]]]], [[[[1.0]]]], [[[0.0]]], [[[1.0]]]
            )

    def test_gqa_divisibility_is_rejected(self):
        q = [[[[1.0], [2.0], [3.0]]]]
        k = [[[[1.0], [1.0], [1.0]]]]
        v = [[[[1.0], [1.0], [1.0], [1.0]]]]
        with self.assertRaises(ValueError):
            recurrent_gdr_fp64(q, k, v, [[[0.0]]], [[[1.0]]], scale=1.0)

    def test_non_repeating_heads_must_match(self):
        q = [[[[1.0]], [[2.0]]]]
        with self.assertRaises(ValueError):
            recurrent_gdr_fp64(q, q, [[[[1.0]]]], [[[0.0]]], [[[1.0]]], gqa_repeat=False)

    def test_scale_default_is_inverse_square_root_k(self):
        out, _ = recurrent_gdr_fp64(
            [[[[1.0, 0.0]]]], [[[[1.0, 0.0]]]], [[[[2.0]]]],
            [[[0.0]]], [[[1.0]]], output_final_state=False,
        )
        self.assertAlmostEqual(out[0][0][0][0], math.sqrt(2.0), places=14)

    def test_custom_scale_does_not_change_k_or_gates(self):
        first, first_state = recurrent_gdr_fp64(
            [[[[1.0]]]], [[[[2.0]]]], [[[[3.0]]]], [[[0.0]]], [[[1.0]]],
            scale=3.0, output_final_state=True,
        )
        second, second_state = recurrent_gdr_fp64(
            [[[[3.0]]]], [[[[2.0]]]], [[[[3.0]]]], [[[0.0]]], [[[1.0]]],
            scale=1.0, output_final_state=True,
        )
        self.assertEqual(first, second)
        self.assertEqual(first_state, second_state)

    def test_initial_state_shape_is_checked(self):
        with self.assertRaises(ValueError):
            recurrent_gdr_fp64(
                [[[[1.0]]]], [[[[1.0]]]], [[[[1.0]]]], [[[0.0]]], [[[1.0]]],
                initial_state=[[[[0.0, 1.0]]]],
            )

    def test_gate_and_beta_are_not_scaled(self):
        out, state = recurrent_gdr_fp64(
            [[[[1.0]]]], [[[[1.0]]]], [[[[2.0]]]], [[[math.log(0.5)]]], [[[0.5]]],
            scale=7.0, output_final_state=True,
        )
        self.assertEqual(out, [[[[7.0]]]])
        self.assertEqual(state, [[[[1.0]]]])

    def test_output_final_state_false_returns_none(self):
        _, state = recurrent_gdr_fp64(
            [[[[1.0]]]], [[[[1.0]]]], [[[[1.0]]]], [[[0.0]]], [[[1.0]]]
        )
        self.assertIsNone(state)

    def test_empty_time_initial_state_and_output_combinations(self):
        q = [[]]
        k = [[]]
        v = [[]]
        g = [[]]
        beta = [[]]
        initial = [[[[1.0, 2.0], [3.0, 4.0]]]]
        out, state = recurrent_gdr_fp64(q, k, v, g, beta)
        self.assertEqual(out, [[]])
        self.assertIsNone(state)
        out, state = recurrent_gdr_fp64(q, k, v, g, beta, output_final_state=True)
        self.assertEqual(out, [[]])
        self.assertEqual(state, [[[[0.0]]]])
        out, state = recurrent_gdr_fp64(
            q, k, v, g, beta, initial_state=initial, output_final_state=False
        )
        self.assertEqual(out, [[]])
        self.assertIsNone(state)
        out, state = recurrent_gdr_fp64(
            q, k, v, g, beta, initial_state=initial, output_final_state=True
        )
        self.assertEqual(out, [[]])
        self.assertEqual(state, initial)
        self.assertIsNot(state, initial)
        self.assertIsNot(state[0], initial[0])
        self.assertIsNot(state[0][0], initial[0][0])
        state[0][0][0][0] = 99.0
        self.assertEqual(initial[0][0][0][0], 1.0)

    def test_empty_time_head_first_shape_and_copy(self):
        q = [[[]]]
        k = [[[]]]
        v = [[[]]]
        g = [[[]]]
        beta = [[[]]]
        initial = [[[[5.0]]]]
        out, state = recurrent_gdr_fp64(
            q, k, v, g, beta, head_first=True, initial_state=initial,
            output_final_state=True,
        )
        self.assertEqual(out, [[[]]])
        self.assertEqual(state, [[[[5.0]]]])
        self.assertIsNot(state, initial)
        state[0][0][0][0] = -2.0
        self.assertEqual(initial, [[[[5.0]]]])

    def test_time_first_and_head_first_are_equivalent(self):
        q = [[[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]]]
        k = [[[[2.0, 1.0], [4.0, 3.0]], [[6.0, 5.0], [8.0, 7.0]]]]
        v = [[[[2.0, 1.0], [4.0, 3.0]], [[6.0, 5.0], [8.0, 7.0]]]]
        g = [[[0.0, 0.1], [0.2, 0.3]]]
        beta = [[[0.5, 0.25], [0.75, 0.125]]]
        out_time, state_time = recurrent_gdr_fp64(
            q, k, v, g, beta, scale=1.0, output_final_state=True
        )
        q_h = [[[[1.0, 2.0], [5.0, 6.0]], [[3.0, 4.0], [7.0, 8.0]]]]
        k_h = [[[[2.0, 1.0], [6.0, 5.0]], [[4.0, 3.0], [8.0, 7.0]]]]
        v_h = [[[[2.0, 1.0], [6.0, 5.0]], [[4.0, 3.0], [8.0, 7.0]]]]
        g_h = [[[0.0, 0.2], [0.1, 0.3]]]
        beta_h = [[[0.5, 0.75], [0.25, 0.125]]]
        out_head, state_head = recurrent_gdr_fp64(
            q_h, k_h, v_h, g_h, beta_h, scale=1.0, head_first=True,
            output_final_state=True,
        )
        out_from_head = [
            [[out_head[b][h][t] for h in range(2)] for t in range(2)]
            for b in range(1)
        ]
        for t in range(2):
            for h in range(2):
                for value in range(2):
                    self.assertLess(
                        abs(out_time[0][t][h][value] - out_from_head[0][t][h][value]),
                        1e-12,
                    )
        self.assertEqual(state_time, state_head)

    def test_second_step_retains_fp64_precision(self):
        q = [[[[1.0]], [[1.0]]]]
        k = [[[[1.0]], [[1.0]]]]
        v = [[[[123456.7890123]], [[-98765.432109]]]]
        g = [[[0.0], [0.0]]]
        beta = [[[0.5], [0.5]]]
        out, _ = recurrent_gdr_fp64(q, k, v, g, beta, scale=1.0)
        expected = 0.5 * 123456.7890123
        expected = expected + 0.5 * (-98765.432109 - expected)
        self.assertAlmostEqual(out[0][1][0][0], expected, places=12)
        self.assertGreater(abs(out[0][1][0][0] - (-18518.51953125)), 1e-4)

    def test_gqa_remainders_and_strict_nonrepeat_branch(self):
        q_three = [[[[1.0], [2.0], [3.0]]]]
        k_three = [[[[1.0], [1.0], [1.0]]]]
        v_four = [[[[1.0], [1.0], [1.0], [1.0]]]]
        with self.assertRaises(ValueError):
            recurrent_gdr_fp64(
                q_three, k_three, v_four, [[[0.0]]], [[[1.0]]], scale=1.0
            )
        q_one = [[[[1.0]]]]
        k_one = [[[[1.0]]]]
        g_three = [[[0.0, 0.0, 0.0]]]
        with self.assertRaises(ValueError):
            recurrent_gdr_fp64(
                q_one, k_one, v_four, g_three, [[[1.0, 1.0, 1.0]]], scale=1.0
            )
        with self.assertRaises(ValueError):
            recurrent_gdr_fp64(
                q_one, k_one, v_four, [[[0.0]]], [[[1.0]]],
                scale=1.0, gqa_repeat=False,
            )


if __name__ == "__main__":
    unittest.main()
