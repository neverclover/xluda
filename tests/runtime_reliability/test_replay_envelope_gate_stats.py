"""CPU-only checks for the paired replay envelope gate."""

from itertools import permutations, product
import math
import unittest

from tools.replay_envelope_gate_stats import (
    evaluate_envelope,
    linear_percentile,
    summarize_box,
)


def _matrix():
    return [
        {
            "box_id": f"{queue}/{pointer}/{stream}",
            "queue_kind": queue,
            "out_pointer_mode": pointer,
            "stream_mode": stream,
            "pairs_us": [[102, 100], [104, 100], [106, 100]],
            "replay_mean_alloc_count_per_iter": 0.0,
        }
        for queue, pointer, stream in product(
            ("immediate", "regular"), ("fixed", "rotated"), ("same_stream", "cross_stream")
        )
    ]


def _sample(pairs):
    return {**_matrix()[0], "pairs_us": pairs}


class LinearPercentileTests(unittest.TestCase):
    def test_one_pair_has_the_same_ratio_at_every_quantile(self):
        for q in (0, 0.1, 0.5, 1):
            with self.subTest(q=q):
                self.assertEqual(linear_percentile([10], q), 10.0)
        result = summarize_box(_sample([[20, 2]]))
        self.assertEqual(result["p10_ratio_of_ratios"], 10.0)
        self.assertEqual(result["ratio_of_p10_durations"], 10.0)
        self.assertEqual(result["median_ratio"], 10.0)

    def test_two_pairs_interpolate_one_tenth_of_the_gap(self):
        # pos = 0.1, so P10 = 10 + 0.1 * (20 - 10) = 11.
        self.assertEqual(linear_percentile([10, 20], 0.1), 11.0)
        self.assertEqual(linear_percentile([10, 20], 0.5), 15.0)
        result = summarize_box(_sample([[40, 2], [10, 1]]))
        self.assertEqual(result["p10_ratio_of_ratios"], 11.0)
        self.assertEqual(result["median_ratio"], 15.0)
        self.assertAlmostEqual(result["ratio_of_p10_durations"], 13 / 1.1)

    def test_five_values_inclusive_interpolation(self):
        values = [1, 2, 3, 4, 10]
        self.assertEqual(linear_percentile(values, 0.10), 1.4)
        self.assertEqual(linear_percentile(values, 0.5), 3)

    def test_unsorted_endpoints_and_even_median_preserve_order(self):
        values = [10, 1, 7, 3]
        self.assertEqual(linear_percentile(values, 0), 1)
        self.assertEqual(linear_percentile(values, 1), 10)
        self.assertEqual(linear_percentile(values, 0.5), 5)
        self.assertEqual(values, [10, 1, 7, 3])

    def test_singleton(self):
        self.assertEqual(linear_percentile([-7.5], 0.10), -7.5)

    def test_opposite_extremes_have_finite_midpoint(self):
        self.assertEqual(linear_percentile([-1e308, 1e308], 0.5), 0.0)

    def test_invalid_quantile_even_for_singleton(self):
        for q in (-0.1, 1.1, True, False, None, "0.5", math.nan, math.inf, -math.inf):
            with self.subTest(q=q), self.assertRaises(ValueError):
                linear_percentile([1], q)

    def test_empty_missing_and_nonfinite_values(self):
        for values in ([], None, [None], [True], [1, math.nan], [math.inf], [-math.inf]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                linear_percentile(values, 0.5)


class BoxTests(unittest.TestCase):
    def test_one_more_loss_at_the_p10_boundary_in_10001_pairs(self):
        # P10 selects zero-based index 1000. Exactly 1000 losses precede the tie.
        pairs = [[105, 100] for _ in range(9000)] + [[99, 100] for _ in range(1000)]
        pairs.append([100, 100])
        tied = summarize_box(_sample(pairs))
        self.assertEqual(tied["p10_ratio_of_ratios"], 1.0)
        self.assertEqual(tied["ratio_of_p10_durations"], 1.0)
        self.assertTrue(tied["passed_all"])

        pairs[-1] = [99, 100]
        lost = summarize_box(_sample(pairs))
        self.assertEqual(lost["p10_ratio_of_ratios"], 0.99)
        self.assertEqual(lost["ratio_of_p10_durations"], 0.99)
        self.assertTrue(lost["passed_median"])
        self.assertTrue(lost["passed_win_fraction"])
        self.assertFalse(lost["passed_all"])

    def test_summary_schema_and_inclusive_median_threshold(self):
        box = _sample([[102, 100]])
        self.assertEqual(summarize_box(box), {
            "box_id": box["box_id"],
            "n_pairs": 1,
            "median_ratio": 1.02,
            "p10_ratio_of_ratios": 1.02,
            "ratio_of_p10_durations": 1.02,
            "min_ratio": 1.02,
            "win_fraction": 1.0,
            "direct_median_us": 102,
            "replay_median_us": 100,
            "passed_median": True,
            "passed_p10_strict": True,
            "passed_win_fraction": True,
            "passed_all": True,
        })

    def test_pair_before_sorting_and_compute_separate_medians(self):
        result = summarize_box(_sample([[10, 10], [120, 100], [40, 20], [4, 8]]))
        # Sorted ratios are 0.5, 1, 1.2, 2. The duration medians are 25 and 15.
        self.assertEqual(result["n_pairs"], 4)
        self.assertEqual(result["median_ratio"], 1.1)
        self.assertEqual(result["direct_median_us"], 25)
        self.assertEqual(result["replay_median_us"], 15)
        self.assertEqual(result["min_ratio"], 0.5)
        self.assertEqual(result["win_fraction"], 0.75)

    def test_paired_p10_alone_vetoes_high_median(self):
        box = _sample([[80, 100], [11, 10], [11, 10], [12, 10], [12, 10]])
        result = summarize_box(box)
        # 0.8 + 0.4 * (1.1 - 0.8) = 0.92, while the duration P10s are 11 and 10.
        self.assertAlmostEqual(result["p10_ratio_of_ratios"], 0.92)
        self.assertAlmostEqual(result["ratio_of_p10_durations"], 1.1)
        self.assertTrue(result["passed_median"])
        self.assertTrue(result["passed_win_fraction"])
        self.assertFalse(result["passed_p10_strict"])
        self.assertFalse(result["passed_all"])

    def test_duration_p10_alone_vetoes_passing_paired_p10(self):
        box = _sample([[1, 10], [5, 2], [25, 10], [25, 10], [25, 10]])
        result = summarize_box(box)
        # 0.1 + 0.4 * (2.5 - 0.1) = 1.06, but the duration P10s are 2.6 and 5.2.
        self.assertAlmostEqual(result["p10_ratio_of_ratios"], 1.06)
        self.assertAlmostEqual(result["ratio_of_p10_durations"], 0.5)
        self.assertTrue(result["passed_median"])
        self.assertTrue(result["passed_win_fraction"])
        self.assertFalse(result["passed_p10_strict"])
        self.assertFalse(result["passed_all"])

    def test_ties_pass_both_p10_checks_but_miss_median(self):
        result = summarize_box(_sample([[10, 10], [10, 10], [11, 10]]))
        self.assertEqual(result["win_fraction"], 1.0)
        self.assertTrue(result["passed_p10_strict"])
        self.assertFalse(result["passed_median"])
        self.assertFalse(result["passed_all"])

    def test_win_fraction_boundary_includes_ties(self):
        result = summarize_box(_sample([[9, 10], [10, 10]]),
                               min_median_ratio=0.9, min_p10_ratio=0.9)
        self.assertEqual(result["win_fraction"], 0.5)
        self.assertTrue(result["passed_win_fraction"])
        self.assertTrue(result["passed_all"])

    def test_win_fraction_can_veto_custom_thresholds(self):
        result = summarize_box(_sample([[9, 10], [9, 10], [12, 10]]),
                               min_median_ratio=0.9, min_p10_ratio=0.9)
        self.assertEqual(result["win_fraction"], 1 / 3)
        self.assertTrue(result["passed_median"])
        self.assertTrue(result["passed_p10_strict"])
        self.assertFalse(result["passed_win_fraction"])
        self.assertFalse(result["passed_all"])


class EnvelopeTests(unittest.TestCase):
    def test_single_rotated_box_p10_failure_blocks_promotion(self):
        for index, candidate in enumerate(_matrix()):
            if candidate["out_pointer_mode"] != "rotated":
                continue
            with self.subTest(box_id=candidate["box_id"]):
                boxes = _matrix()
                boxes[index]["pairs_us"] = [[75, 100], [11, 10], [12, 10]]
                report = evaluate_envelope(boxes, canonical_fa_decode_ms=0.29)
                rotated = report["boxes"][index]
                self.assertAlmostEqual(rotated["p10_ratio_of_ratios"], 0.82)
                self.assertGreater(rotated["ratio_of_p10_durations"], 1.0)
                self.assertTrue(rotated["passed_median"])
                self.assertTrue(rotated["passed_win_fraction"])
                self.assertFalse(rotated["passed_p10_strict"])
                self.assertEqual(sum(b["passed_all"] for b in report["boxes"]), 7)
                self.assertEqual(report["failed_box_ids"], [candidate["box_id"]])
                self.assertFalse(report["approved"])

    def test_diagnostics_are_stable_across_all_six_box_permutations(self):
        boxes = _matrix()[:4]
        boxes[1].update(box_id="allocation", replay_mean_alloc_count_per_iter=1.5)
        boxes[2].update(box_id="timing", pairs_us=[[90, 100]])
        boxes.extend([dict(boxes[0], box_id="copy-a"), dict(boxes[3], box_id="copy-b")])
        missing = [
            ("regular", "fixed", "cross_stream"),
            ("regular", "fixed", "same_stream"),
            ("regular", "rotated", "cross_stream"),
            ("regular", "rotated", "same_stream"),
        ]
        duplicates = [("immediate", "fixed", "same_stream"),
                      ("immediate", "rotated", "cross_stream")]
        for order in permutations(boxes):
            ids = [box["box_id"] for box in order]
            report = evaluate_envelope(list(order), canonical_fa_decode_ms=0.29)
            self.assertEqual(report["missing_box_keys"], missing, ids)
            self.assertEqual(report["duplicate_box_keys"], duplicates, ids)
            self.assertEqual(report["failed_box_ids"], ["allocation", "timing"], ids)
            self.assertEqual([b["box_id"] for b in report["boxes"]], ids)
            self.assertFalse(report["approved"])

    def test_fa_rejects_true_and_nan_even_when_one_ms_is_allowed(self):
        # A numeric 1.0 must pass here so the timing cap cannot mask a bool bug.
        args = {"max_canonical_fa_decode_ms": 1.0}
        control = evaluate_envelope(_matrix(), canonical_fa_decode_ms=1.0, **args)
        self.assertTrue(control["approved"])
        for ms in (True, float("nan")):
            with self.subTest(ms=ms):
                report = evaluate_envelope(_matrix(), canonical_fa_decode_ms=ms, **args)
                self.assertTrue(report["fa_guard_checked"])
                self.assertFalse(report["fa_guard_passed"])
                self.assertFalse(report["approved"])

    def test_full_matrix_approved_and_summaries_keep_input_order(self):
        boxes = _matrix()[::-1]
        report = evaluate_envelope(boxes, canonical_fa_decode_ms=0.29)
        self.assertEqual(report, {
            "approved": True,
            "boxes": [summarize_box(box) for box in boxes],
            "missing_box_keys": [],
            "duplicate_box_keys": [],
            "failed_box_ids": [],
            "fa_guard_checked": True,
            "fa_guard_passed": True,
            "evaluated_box_count": 8,
            "input_errors": [],
        })

    def test_missing_fa_blocks_promotion(self):
        report = evaluate_envelope(_matrix())
        self.assertFalse(report["fa_guard_checked"])
        self.assertFalse(report["fa_guard_passed"])
        self.assertFalse(report["approved"])

    def test_slow_and_invalid_fa_measurements_fail(self):
        for ms in (0.313, 0, -0.1, math.nan, math.inf, -math.inf, False, "0.29"):
            with self.subTest(ms=ms):
                report = evaluate_envelope(_matrix(), canonical_fa_decode_ms=ms)
                self.assertTrue(report["fa_guard_checked"])
                self.assertFalse(report["fa_guard_passed"])
                self.assertFalse(report["approved"])

    def test_fa_limit_inclusive_and_configurable(self):
        report = evaluate_envelope(_matrix(), canonical_fa_decode_ms=0.312)
        self.assertTrue(report["approved"])
        report = evaluate_envelope(_matrix(), canonical_fa_decode_ms=0.29,
                                   max_canonical_fa_decode_ms=0.28)
        self.assertFalse(report["fa_guard_passed"])
        self.assertFalse(report["approved"])

    def test_missing_core_key(self):
        report = evaluate_envelope(_matrix()[:-1], canonical_fa_decode_ms=0.29)
        self.assertEqual(report["missing_box_keys"], [("regular", "rotated", "cross_stream")])
        self.assertEqual(report["evaluated_box_count"], 7)
        self.assertFalse(report["approved"])

    def test_repeated_key_reported_once_even_with_distinct_ids(self):
        boxes = _matrix()
        boxes.extend([dict(boxes[0], box_id="second"), dict(boxes[0], box_id="third")])
        report = evaluate_envelope(boxes, canonical_fa_decode_ms=0.29)
        self.assertEqual(report["duplicate_box_keys"], [("immediate", "fixed", "same_stream")])
        self.assertEqual(report["missing_box_keys"], [])
        self.assertEqual(report["evaluated_box_count"], 10)
        self.assertFalse(report["approved"])

    def test_custom_required_dimensions_and_thresholds(self):
        spec = {"queue_kind": "immediate", "out_pointer_mode": "fixed",
                "stream_mode": "same_stream"}
        boxes = [_sample([[101, 100]])]
        args = dict(required_boxes=[spec], canonical_fa_decode_ms=0.29)
        default = evaluate_envelope(boxes, **args)
        self.assertEqual(default["failed_box_ids"], [boxes[0]["box_id"]])
        self.assertFalse(default["approved"])
        relaxed = evaluate_envelope(boxes, **args, min_median_ratio=1.01, min_p10_ratio=1.01)
        self.assertTrue(relaxed["approved"])
        strict = evaluate_envelope(boxes, **args, min_median_ratio=1.01, min_p10_ratio=1.02)
        self.assertFalse(strict["boxes"][0]["passed_p10_strict"])
        self.assertFalse(strict["approved"])

    def test_extra_failing_box_blocks_custom_matrix(self):
        boxes = _matrix()[:2]
        boxes[1]["pairs_us"] = [[80, 100]]
        report = evaluate_envelope(boxes, required_boxes=boxes[:1], canonical_fa_decode_ms=0.29)
        self.assertEqual(report["missing_box_keys"], [])
        self.assertEqual(report["failed_box_ids"], [boxes[1]["box_id"]])
        self.assertFalse(report["approved"])

    def test_allocation_cap_applies_directly_and_inclusively(self):
        boxes = _matrix()
        boxes[3]["replay_mean_alloc_count_per_iter"] = 1.0
        self.assertTrue(evaluate_envelope(boxes, canonical_fa_decode_ms=0.29)["approved"])
        boxes[3]["replay_mean_alloc_count_per_iter"] = 1.25
        report = evaluate_envelope(boxes, canonical_fa_decode_ms=0.29)
        self.assertTrue(report["boxes"][3]["passed_all"])
        self.assertEqual(report["failed_box_ids"], [boxes[3]["box_id"]])
        self.assertEqual(report["input_errors"], [])
        self.assertFalse(report["approved"])
        raised = evaluate_envelope(boxes, canonical_fa_decode_ms=0.29, max_replay_alloc_ratio=1.25)
        self.assertTrue(raised["approved"])

    def test_negative_or_nonfinite_allocations_disqualify_box(self):
        for count in (-0.01, math.inf, -math.inf, math.nan, False, None):
            with self.subTest(count=count):
                boxes = _matrix()
                boxes[0]["replay_mean_alloc_count_per_iter"] = count
                report = evaluate_envelope(boxes, canonical_fa_decode_ms=0.29)
                self.assertEqual(report["failed_box_ids"], [boxes[0]["box_id"]])
                self.assertFalse(report["approved"])

    def test_invalid_pairs_are_isolated_and_other_boxes_still_run(self):
        boxes = _matrix()
        boxes[1]["pairs_us"] = [[10, 10], [0, 1]]
        boxes[4]["pairs_us"] = [[1, -1]]
        boxes[6]["pairs_us"] = []
        report = evaluate_envelope(boxes, canonical_fa_decode_ms=0.29)
        failed = [boxes[i]["box_id"] for i in (1, 4, 6)]
        self.assertEqual(report["failed_box_ids"], failed)
        self.assertEqual(len(report["input_errors"]), 3)
        for box_id, error in zip(failed, report["input_errors"]):
            self.assertIn(box_id, error)
            self.assertIn("pairs_us", error)
        self.assertEqual(report["evaluated_box_count"], 5)
        self.assertEqual(report["boxes"][-1]["box_id"], boxes[7]["box_id"])
        self.assertFalse(report["approved"])

    def test_bad_pair_shapes_and_nonfinite_durations(self):
        for pair in ([1], [1, 2, 3], None, "12", [False, 1], [1, True],
                     [math.nan, 1], [1, math.inf], [1, 0], [-1, 1], [1, "2"]):
            with self.subTest(pair=pair):
                box = _sample([pair])
                with self.assertRaises(ValueError):
                    summarize_box(box)
                report = evaluate_envelope([box], required_boxes=[], canonical_fa_decode_ms=0.29)
                self.assertEqual(report["failed_box_ids"], [box["box_id"]])
                self.assertTrue(report["input_errors"])
                self.assertFalse(report["approved"])

    def test_invalid_dimension_and_missing_id_are_diagnosed(self):
        boxes = _matrix()
        boxes[0]["queue_kind"] = []
        del boxes[1]["box_id"]
        boxes[2] = None
        report = evaluate_envelope(boxes, canonical_fa_decode_ms=0.29)
        self.assertEqual(report["failed_box_ids"],
                         [boxes[0]["box_id"], "matrix_boxes[1]", "matrix_boxes[2]"])
        self.assertEqual(len(report["input_errors"]), 3)
        self.assertFalse(report["approved"])


if __name__ == "__main__":
    unittest.main()
