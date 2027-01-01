"""CPU-only tests for the PCIe ceiling, staging ring and transfer estimates."""

import importlib.util
import math
import unittest
from collections import defaultdict
from pathlib import Path


TARGET = Path(__file__).resolve().parents[2] / "tools" / "pcie_staging_plan.py"
spec = importlib.util.spec_from_file_location("pcie_staging_plan", TARGET)
pcie = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pcie)

PAGE = 4096
BAD_RATES = (True, False, 0, -1, math.nan, math.inf, -math.inf, "10", None)
INVALID_NUMBERS = (math.inf, -math.inf, math.nan, True, False)


class LinkCeilingTests(unittest.TestCase):
    def test_one_way_x16_anchors(self):
        for gen, gt, expected in (
            (1, 2.5, 4.0),
            (2, 5.0, 8.0),
            (3, 8.0, 15.7538461538),
            (4, 16.0, 31.5076923077),
            (5, 32.0, 63.0153846154),
        ):
            with self.subTest(gen=gen):
                link = pcie.pcie_link_ceiling(gen, 16)
                self.assertEqual(link["kind"], "theoretical_link_ceiling")
                self.assertEqual((link["gen"], link["lanes"]), (gen, 16))
                self.assertEqual(link["gt_per_lane"], gt)
                self.assertAlmostEqual(link["theoretical_gbps"], expected, delta=1e-6)
                self.assertEqual(link["practical_factor"], 0.85)
                self.assertAlmostEqual(link["heuristic_practical_gbps"], expected * 0.85)

    def test_encoding_changes_at_gen3(self):
        for gen in (1, 2):
            self.assertEqual(pcie.pcie_link_ceiling(gen, 1)["encoding_efficiency"], 0.8)
        for gen in (3, 4, 5):
            self.assertEqual(pcie.pcie_link_ceiling(gen, 1)["encoding_efficiency"], 128 / 130)

    def test_width_and_factor_boundaries(self):
        self.assertEqual(pcie.pcie_link_ceiling(1, 1)["theoretical_gbps"], 0.25)
        link = pcie.pcie_link_ceiling(2, 64, practical_factor=1)
        self.assertIs(type(link["practical_factor"]), float)
        self.assertEqual(link["heuristic_practical_gbps"], 32.0)
        scaled = pcie.pcie_link_ceiling(2, 8, practical_factor=0.5)
        self.assertEqual(scaled["theoretical_gbps"], 4.0)
        self.assertEqual(scaled["heuristic_practical_gbps"], 2.0)

    def test_invalid_gen_and_width(self):
        for gen in (0, 6, -1, True, False, 3.0, "4"):
            with self.subTest(gen=gen), self.assertRaises(ValueError):
                pcie.pcie_link_ceiling(gen, 16)
        for lanes in (0, 65, -1, True, False, 1.0, "16"):
            with self.subTest(lanes=lanes), self.assertRaises(ValueError):
                pcie.pcie_link_ceiling(4, lanes)

    def test_invalid_practical_factor(self):
        for factor in (*BAD_RATES, 1.2):
            with self.subTest(factor=factor), self.assertRaises(ValueError):
                pcie.pcie_link_ceiling(4, 16, practical_factor=factor)


class StagingPlanTests(unittest.TestCase):
    def test_empty_transfer(self):
        plan = pcie.plan_staging_chunks(0)
        self.assertEqual(plan["total_bytes"], 0)
        self.assertEqual(plan["chunk_bytes"], 4 * 1024 * 1024)
        self.assertEqual(plan["num_buffers"], 2)
        self.assertEqual(plan["num_chunks"], 0)
        self.assertEqual(plan["last_chunk_size"], 0)
        self.assertEqual(plan["chunks"], [])
        self.assertEqual(pcie.verify_chunk_schedule(plan), [])

    def test_exact_chunks_and_partial_tails(self):
        for total, sizes in (
            (1, [1]),
            (PAGE, [PAGE]),
            (3 * PAGE, [PAGE, PAGE, PAGE]),
            (2 * PAGE + 17, [PAGE, PAGE, 17]),
        ):
            with self.subTest(total=total):
                plan = pcie.plan_staging_chunks(total, chunk_bytes=PAGE)
                self.assertEqual(plan["num_chunks"], len(sizes))
                self.assertEqual(plan["last_chunk_size"], sizes[-1])
                self.assertEqual([chunk["byte_size"] for chunk in plan["chunks"]], sizes)
                offsets = [chunk["byte_offset"] for chunk in plan["chunks"]]
                self.assertEqual(offsets, list(range(0, total, PAGE)))
                self.assertEqual(pcie.verify_chunk_schedule(plan), [])

    def test_slot_predecessors_and_fences(self):
        for buffers in (1, 2, 3, 16):
            with self.subTest(num_buffers=buffers):
                plan = pcie.plan_staging_chunks(
                    10 * PAGE + 1, chunk_bytes=PAGE, num_buffers=buffers
                )
                uses = [0] * buffers
                for i, chunk in enumerate(plan["chunks"]):
                    slot = i % buffers
                    previous = i - buffers if i >= buffers else None
                    self.assertEqual(chunk["index"], i)
                    self.assertEqual(chunk["slot"], slot)
                    self.assertEqual(chunk["wait_prev_chunk_index"], previous)
                    self.assertEqual(chunk["depends_on_chunk"], previous)
                    self.assertEqual(chunk["depends_on_slot_release"], slot if uses[slot] else None)
                    self.assertEqual(chunk["signals_slot_fence_index"], uses[slot])
                    uses[slot] += 1
                self.assertEqual(pcie.verify_chunk_schedule(plan), [])

    def test_invalid_chunk_parameters(self):
        for total in (-1, True, False, 0.0, "4096"):
            with self.subTest(total=total), self.assertRaises(ValueError):
                pcie.plan_staging_chunks(total)
        for size in (0, -PAGE, 1, PAGE - 1, PAGE + 1, True, False, float(PAGE)):
            with self.subTest(size=size), self.assertRaises(ValueError):
                pcie.plan_staging_chunks(0, chunk_bytes=size)
        for buffers in (0, -1, True, False, 2.0):
            with self.subTest(buffers=buffers), self.assertRaises(ValueError):
                pcie.plan_staging_chunks(PAGE, num_buffers=buffers)

    def test_chunk_count_cap(self):
        total = 100_000 * PAGE
        with self.assertRaises(ValueError):
            pcie.plan_staging_chunks(total + 1, chunk_bytes=PAGE)
        plan = pcie.plan_staging_chunks(total, chunk_bytes=PAGE)
        self.assertEqual(plan["num_chunks"], 100_000)
        self.assertEqual(len(plan["chunks"]), 100_000)
        self.assertEqual(plan["chunks"][-1]["wait_prev_chunk_index"], 99_997)
        self.assertEqual(pcie.verify_chunk_schedule(plan), [])


class ScheduleVerificationTests(unittest.TestCase):
    def assert_invalid(self, plan):
        errors = pcie.verify_chunk_schedule(plan)
        self.assertIsInstance(errors, list)
        self.assertGreater(len(errors), 0)
        for error in errors:
            self.assertIsInstance(error, str)
            self.assertTrue(error)

    def test_overlaps_gaps_and_incorrect_sizes(self):
        for index, field, value in (
            (0, "byte_offset", 1),
            (1, "byte_offset", PAGE - 1),
            (1, "byte_offset", PAGE + 1),
            (1, "byte_size", PAGE - 1),
            (2, "byte_size", 0),
            (2, "byte_size", 2),
            (0, "index", False),
            (1, "index", 2),
        ):
            with self.subTest(index=index, field=field, value=value):
                plan = pcie.plan_staging_chunks(2 * PAGE + 1, chunk_bytes=PAGE)
                plan["chunks"][index][field] = value
                self.assert_invalid(plan)

    def test_wrong_slot_self_forward_and_stale_dependencies(self):
        for field, value in (
            ("slot", 1),
            ("wait_prev_chunk_index", 4),
            ("wait_prev_chunk_index", 5),
            ("wait_prev_chunk_index", 0),
            ("wait_prev_chunk_index", None),
            ("depends_on_chunk", 3),
            ("depends_on_slot_release", 1),
            ("signals_slot_fence_index", 1),
            ("signals_slot_fence_index", 3),
        ):
            with self.subTest(field=field, value=value):
                plan = pcie.plan_staging_chunks(6 * PAGE, chunk_bytes=PAGE)
                plan["chunks"][4][field] = value
                self.assert_invalid(plan)

    def test_malformed_plans_return_diagnostics(self):
        for bad in (None, [], {}, {"total_bytes": 1}):
            self.assert_invalid(bad)
        plan = pcie.plan_staging_chunks(1)
        for field, value in (
            ("total_bytes", True),
            ("num_buffers", 0),
            ("num_chunks", True),
            ("last_chunk_size", 0),
            ("chunk_bytes", 7),
            ("chunks", None),
            ("chunks", []),
            ("chunks", [None]),
        ):
            with self.subTest(field=field, value=value):
                self.assert_invalid({**plan, field: value})
        del plan["chunks"][0]["wait_prev_chunk_index"]
        self.assert_invalid(plan)
        self.assertFalse("wait_prev_chunk_index" in plan["chunks"][0])

    def test_verification_does_not_fill_missing_fields(self):
        plan = defaultdict(int)
        self.assert_invalid(plan)
        self.assertEqual(plan, {})
        plan = defaultdict(list, pcie.plan_staging_chunks(0))
        del plan["chunks"]
        self.assert_invalid(plan)
        self.assertFalse("chunks" in plan)

    def test_incomplete_schedules_and_non_dict_inputs(self):
        for bad in (0, "plan", (), [None], object()):
            with self.subTest(input_type=type(bad)):
                self.assert_invalid(bad)

        plan = pcie.plan_staging_chunks(PAGE + 1, chunk_bytes=PAGE, num_buffers=1)
        for field in plan:
            with self.subTest(missing=field):
                incomplete = plan.copy()
                del incomplete[field]
                self.assert_invalid(incomplete)
        for i, chunk in enumerate(plan["chunks"]):
            for field in chunk:
                with self.subTest(chunk=i, missing=field):
                    chunks = plan["chunks"].copy()
                    chunks[i] = chunk.copy()
                    del chunks[i][field]
                    self.assert_invalid({**plan, "chunks": chunks})

    def test_invalid_schedule_numbers(self):
        plan = pcie.plan_staging_chunks(PAGE + 1, chunk_bytes=PAGE, num_buffers=1)
        first, reused = plan["chunks"]
        for value in INVALID_NUMBERS:
            for field in ("total_bytes", "chunk_bytes", "num_buffers", "num_chunks", "last_chunk_size"):
                with self.subTest(header=field, value=value):
                    self.assert_invalid({**plan, field: value})
            for field in reused:
                with self.subTest(chunk_field=field, value=value):
                    self.assert_invalid({**plan, "chunks": [first, {**reused, field: value}]})


class TransferModelTests(unittest.TestCase):
    def test_serial_bandwidth_and_default_provenance(self):
        model = pcie.model_overlap_bandwidth(10, 10, num_buffers=1)
        self.assertEqual(model["effective_overlap_gbps"], 5.0)
        self.assertEqual(model["bottleneck"], "dma")
        self.assertEqual(model["kind"], "caller_measured_inputs")
        self.assertIs(model["is_theoretical"], False)
        self.assertIs(type(model["dma_gbps"]), float)
        self.assertIs(type(model["stage_gbps"]), float)
        uneven = pcie.model_overlap_bandwidth(12, 4, num_buffers=1)
        self.assertEqual(uneven["effective_overlap_gbps"], 3.0)
        self.assertEqual(uneven["bottleneck"], "stage")

    def test_ideal_overlap_and_bottleneck(self):
        for dma, stage, buffers, expected, limit in (
            (10, 10, 2, 10.0, "dma"),
            (4, 12, 2, 4.0, "dma"),
            (12, 4, 3, 4.0, "stage"),
        ):
            with self.subTest(dma=dma, stage=stage, buffers=buffers):
                model = pcie.model_overlap_bandwidth(dma, stage, num_buffers=buffers)
                self.assertEqual(model["num_buffers"], buffers)
                self.assertEqual(model["effective_overlap_gbps"], expected)
                self.assertEqual(model["bottleneck"], limit)

    def test_explicit_theoretical_label(self):
        model = pcie.model_overlap_bandwidth(
            4, 10, num_buffers=2, kind_label="theoretical_link_ceiling"
        )
        self.assertEqual(model["kind"], "theoretical_link_ceiling")
        self.assertIs(model["is_theoretical"], True)

    def test_invalid_rates_even_for_zero_bytes(self):
        for rate in BAD_RATES:
            with self.subTest(rate=rate):
                with self.assertRaises(ValueError):
                    pcie.model_overlap_bandwidth(rate, 10, num_buffers=2)
                with self.assertRaises(ValueError):
                    pcie.model_overlap_bandwidth(10, rate, num_buffers=2)
                with self.assertRaises(ValueError):
                    pcie.estimate_transfer_time_us(0, rate)

    def test_invalid_buffers_and_labels(self):
        for buffers in (0, -1, True, False, 1.0):
            with self.subTest(buffers=buffers), self.assertRaises(ValueError):
                pcie.model_overlap_bandwidth(10, 10, num_buffers=buffers)
        for label in ("", None, True, 1):
            with self.subTest(label=label), self.assertRaises(ValueError):
                pcie.model_overlap_bandwidth(10, 10, num_buffers=2, kind_label=label)

    def test_decimal_gbps_to_microseconds(self):
        self.assertEqual(pcie.estimate_transfer_time_us(1_000_000_000, 10), 100_000.0)
        self.assertAlmostEqual(pcie.estimate_transfer_time_us(1 << 30, 10), 107_374.1824)
        self.assertEqual(pcie.estimate_transfer_time_us(0, 10), 0.0)
        for nbytes in (True, False, -1, 1.0):
            with self.subTest(nbytes=nbytes), self.assertRaises(ValueError):
                pcie.estimate_transfer_time_us(nbytes, 10)

    def test_analysis_separates_estimate_and_link_time(self):
        result = pcie.analyze_transfer_case(
            gen=1, lanes=16, total_bytes=10_000, chunk_bytes=PAGE, num_buffers=1,
            dma_gbps_measured=4, stage_gbps_measured=4,
        )
        self.assertEqual(result["link"]["kind"], "theoretical_link_ceiling")
        self.assertEqual(result["chunk_plan_summary"], {
            "num_chunks": 3, "last_chunk_size": 1808, "chunk_bytes": PAGE, "num_buffers": 1,
        })
        self.assertEqual(result["schedule_errors"], [])
        model = result["effective_overlap_model"]
        self.assertEqual(model["kind"], "modeled_from_caller_measured_inputs")
        self.assertIs(model["is_theoretical"], False)
        self.assertEqual(model["effective_overlap_gbps"], 2.0)
        self.assertAlmostEqual(result["estimated_transfer_us"], 5.0)
        self.assertAlmostEqual(result["theoretical_time_us_at_link_ceiling"], 2.5)

    def test_analysis_of_empty_transfer(self):
        result = pcie.analyze_transfer_case(
            gen=4, lanes=16, total_bytes=0, dma_gbps_measured=8, stage_gbps_measured=15
        )
        self.assertEqual(result["chunk_plan_summary"]["num_chunks"], 0)
        self.assertEqual(result["chunk_plan_summary"]["num_buffers"], 2)
        self.assertEqual(result["schedule_errors"], [])
        self.assertEqual(result["estimated_transfer_us"], 0.0)
        self.assertEqual(result["theoretical_time_us_at_link_ceiling"], 0.0)


class TransferBoundaryTests(unittest.TestCase):
    def test_unit_practical_factor_preserves_ceiling(self):
        for gen in range(1, 6):
            with self.subTest(gen=gen):
                link = pcie.pcie_link_ceiling(gen, 16, practical_factor=1.0)
                self.assertEqual(link["heuristic_practical_gbps"], link["theoretical_gbps"])

    def test_gen4_x16_analysis_with_both_bottlenecks(self):
        # At 16 GT/s x16, 32 * 128/130 GB/s takes 130/4096 s to move 1 GB.
        expected_link_us = 31_738.28125
        for dma, stage, bottleneck, expected_us in (
            (8.0, 12.0, "dma", 125_000.0),
            (16.0, 10.0, "stage", 100_000.0),
        ):
            with self.subTest(dma=dma, stage=stage):
                case = pcie.analyze_transfer_case(
                    gen=4, lanes=16, total_bytes=1_000_000_000, num_buffers=2,
                    dma_gbps_measured=dma, stage_gbps_measured=stage,
                )
                self.assertEqual(case["schedule_errors"], [])
                self.assertEqual(case["link"]["kind"], "theoretical_link_ceiling")
                self.assertAlmostEqual(case["theoretical_time_us_at_link_ceiling"], expected_link_us)
                model = case["effective_overlap_model"]
                self.assertEqual(model["kind"], "modeled_from_caller_measured_inputs")
                self.assertEqual(model["bottleneck"], bottleneck)
                self.assertAlmostEqual(case["estimated_transfer_us"], expected_us)

    def test_large_transfer_offsets_and_tail(self):
        chunk_bytes = 1 << 32
        total_bytes = 2 * chunk_bytes + 12_345
        plan = pcie.plan_staging_chunks(total_bytes, chunk_bytes=chunk_bytes)
        self.assertEqual(plan["num_chunks"], 3)
        self.assertEqual(plan["last_chunk_size"], 12_345)
        self.assertEqual(
            [chunk["byte_size"] for chunk in plan["chunks"]],
            [chunk_bytes, chunk_bytes, 12_345],
        )
        self.assertEqual(
            [chunk["byte_offset"] for chunk in plan["chunks"]],
            [0, chunk_bytes, 2 * chunk_bytes],
        )
        self.assertEqual(pcie.verify_chunk_schedule(plan), [])

    def test_analysis_at_chunk_limit_returns_only_summary(self):
        size = 4 * 1024 * 1024
        case = pcie.analyze_transfer_case(
            gen=4, lanes=16, total_bytes=100_000 * size - 1, num_buffers=3,
            dma_gbps_measured=10, stage_gbps_measured=12,
        )
        self.assertEqual(case["schedule_errors"], [])
        self.assertEqual(case["chunk_plan_summary"], {
            "num_chunks": 100_000, "last_chunk_size": size - 1,
            "chunk_bytes": size, "num_buffers": 3,
        })

    def test_invalid_numbers_in_each_public_argument(self):
        calls = (
            (pcie.pcie_link_ceiling, dict(gen=4, lanes=16, practical_factor=1.0)),
            (pcie.plan_staging_chunks, dict(total_bytes=1, chunk_bytes=PAGE, num_buffers=1)),
            (pcie.model_overlap_bandwidth, dict(dma_gbps=8, stage_gbps=12, num_buffers=2)),
            (pcie.estimate_transfer_time_us, dict(nbytes=1, effective_gbps=10)),
            (pcie.analyze_transfer_case, dict(
                gen=4, lanes=16, total_bytes=1, chunk_bytes=PAGE, num_buffers=2,
                dma_gbps_measured=8, stage_gbps_measured=12,
            )),
        )
        for function, valid in calls:
            for field in valid:
                for value in INVALID_NUMBERS:
                    with self.subTest(function=function.__name__, field=field, value=value):
                        with self.assertRaises(ValueError):
                            function(**{**valid, field: value})

    def test_time_conversion_avoids_intermediate_overflow(self):
        for nbytes, rate, expected_us in (
            (10**9, 1e305, 1e-299),
            (10**310, 1e308, 0.1),
        ):
            with self.subTest(rate=rate):
                actual = pcie.estimate_transfer_time_us(nbytes, rate)
                self.assertAlmostEqual(actual, expected_us, delta=expected_us * 1e-14)

    def test_time_outside_float_range(self):
        self.assertEqual(pcie.estimate_transfer_time_us(0, 1e-320), 0.0)
        self.assertEqual(pcie.estimate_transfer_time_us(1, 1e-320), math.inf)


if __name__ == "__main__":
    unittest.main()
