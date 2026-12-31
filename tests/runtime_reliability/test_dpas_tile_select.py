"""Offline CPU tests for DG2 dpas tile feasibility and heuristic ranking."""

import importlib.util
import math
from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "tools/dpas_tile_select.py"
spec = importlib.util.spec_from_file_location("_runtime_reliability_dpas_tile_select", TARGET)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


def tile(**changes):
    return {
        "bm": 64,
        "bn": 64,
        "bk": 16,
        "stages": 2,
        "threads": 256,
        "sg_size": 16,
        **changes,
    }


class CandidateTests(unittest.TestCase):
    def test_valid_subgroups_and_defaults(self):
        self.assertEqual(mod.DG2_SLM_LIMIT_BYTES, 65536)
        self.assertEqual(mod.DEFAULT_NUM_EUS, 512)
        self.assertIsNone(mod.validate_candidate(tile()))
        self.assertIsNone(mod.validate_candidate(tile(threads=96, sg_size=16)))
        self.assertIsNone(mod.validate_candidate(tile(sg_size=8, dtype_bytes=1)))
        self.assertIsNone(mod.validate_candidate(tile(sg_size=32, dtype_bytes=4)))

    def test_required_fields(self):
        for field in tile():
            with self.subTest(field=field):
                cand = tile()
                del cand[field]
                with self.assertRaisesRegex(ValueError, field):
                    mod.validate_candidate(cand)

    def test_invalid_values_and_alignment(self):
        for field, value in (
            ("threads", 100),
            ("sg_size", 64),
            ("bm", 6),
            ("bn", 14),
            ("bk", 18),
            ("dtype_bytes", 3),
            ("dtype_bytes", True),
            ("dtype_bytes", 2.0),
            ("acc_bytes", False),
            ("acc_bytes", 0),
            ("threads", True),
            ("stages", -1),
            ("bm", 64.0),
            ("sg_size", "16"),
        ):
            with self.subTest(field=field, value=value):
                with self.assertRaisesRegex(ValueError, field):
                    mod.validate_candidate(tile(**{field: value}))
        with self.assertRaisesRegex(ValueError, "sg_size"):
            mod.estimate_tile_resources(tile(sg_size=0))

    def test_resources_by_hand(self):
        cand = tile(threads=128, dtype_bytes=2)
        resources = mod.estimate_tile_resources(cand)
        # Two stages of A and B, each holding 1024 two-byte elements.
        self.assertEqual(resources["slm_bytes"], 8192)
        self.assertEqual(resources["threads"], 128)
        self.assertEqual(resources["sg_size"], 16)
        self.assertEqual(resources["warps_per_wg"], 8)
        self.assertEqual(resources["out_per_warp"], 512.0)
        self.assertEqual(resources["c_regs_per_lane_proxy"], 32.0)
        self.assertEqual(resources["ab_regs_proxy"], 16.0)
        self.assertIs(resources["uneven_c_partition"], False)
        self.assertIs(resources["k16_aligned"], True)
        self.assertEqual(resources, mod.estimate_tile_resources(tile(threads=128)))
        self.assertNotIn("acc_bytes", cand)

    def test_k_granularity_and_element_widths(self):
        cand = tile(bk=12, dtype_bytes=1, acc_bytes=8)
        resources = mod.estimate_tile_resources(cand)
        self.assertEqual(resources["slm_bytes"], 3072)
        self.assertEqual(resources["c_regs_per_lane_proxy"], 32.0)
        self.assertEqual(resources["ab_regs_proxy"], 6.0)
        self.assertIs(resources["k16_aligned"], False)
        self.assertEqual(mod.filter_feasible_candidates([cand])["feasible"][0]["bk"], 12)

    def test_uneven_partition_is_optional(self):
        cand = tile(bm=16, bn=16, threads=96)
        resources = mod.estimate_tile_resources(cand)
        self.assertEqual(resources["warps_per_wg"], 6)
        self.assertEqual(resources["out_per_warp"], 256 / 6)
        self.assertIs(resources["uneven_c_partition"], True)
        strict = mod.filter_feasible_candidates([cand])
        self.assertEqual(strict["feasible"], [])
        self.assertEqual(strict["rejected"][0]["reason"], "uneven_c_partition")
        relaxed = mod.filter_feasible_candidates([cand], reject_uneven_c_partition=False)
        self.assertEqual(relaxed["rejected"], [])
        self.assertEqual(relaxed["feasible"][0]["_resources"], resources)


class FilterTests(unittest.TestCase):
    def test_first_failure_priority(self):
        cands = [
            tile(bm=256, bn=256, bk=64, threads=1024),  # 131072 B and >512 threads
            tile(threads=528),  # 33 subgroups and an uneven partition
            tile(bm=128, bn=128, threads=96),  # Uneven and >128 C registers
            tile(bm=128, bn=128, threads=64),  # Even, 256 C registers
        ]
        result = mod.filter_feasible_candidates(cands)
        self.assertEqual(result["total_input"], 4)
        self.assertEqual(result["feasible"], [])
        self.assertEqual(result["invalid"], [])
        self.assertEqual(
            [item["reason"] for item in result["rejected"]],
            [
                "slm_exceeds_limit",
                "threads_exceed_limit",
                "uneven_c_partition",
                "register_pressure_proxy_too_high",
            ],
        )
        relaxed = mod.filter_feasible_candidates(cands[2:3], reject_uneven_c_partition=False)
        self.assertEqual(relaxed["rejected"][0]["reason"], "register_pressure_proxy_too_high")

    def test_inclusive_limits(self):
        cand = tile(bm=128, bn=128, bk=64, threads=128)
        result = mod.filter_feasible_candidates([cand], max_threads=128)
        resources = result["feasible"][0]["_resources"]
        self.assertEqual(resources["slm_bytes"], 65536)
        self.assertEqual(resources["c_regs_per_lane_proxy"], 128.0)
        for limits, reason in (
            ({"max_slm_bytes": 65535}, "slm_exceeds_limit"),
            ({"max_threads": 127}, "threads_exceed_limit"),
            ({"max_c_regs_proxy": 127.99}, "register_pressure_proxy_too_high"),
        ):
            with self.subTest(limits=limits):
                result = mod.filter_feasible_candidates([cand], **limits)
                self.assertEqual(result["rejected"], [{"cand": cand, "reason": reason}])

    def test_mixed_generator_keeps_evaluating_and_copies_inputs(self):
        bad, valid, large = tile(threads=100), tile(), tile(stages=17)
        cands = [bad, valid, large]
        originals = [cand.copy() for cand in cands]
        result = mod.filter_feasible_candidates(iter(cands))
        self.assertEqual(result["total_input"], 3)
        self.assertEqual(len(result["invalid"]), 1)
        self.assertEqual(result["invalid"][0]["cand"], bad)
        self.assertIsNot(result["invalid"][0]["cand"], bad)
        self.assertIn("threads", result["invalid"][0]["error"])
        self.assertEqual(len(result["feasible"]), 1)
        self.assertIsNot(result["feasible"][0], valid)
        self.assertEqual(result["feasible"][0]["_resources"]["slm_bytes"], 8192)
        self.assertNotIn("_resources", valid)
        self.assertEqual(result["rejected"], [{"cand": large, "reason": "slm_exceeds_limit"}])
        self.assertIsNot(result["rejected"][0]["cand"], large)
        self.assertEqual(cands, originals)

    def test_bad_filter_options_fail_even_with_empty_input(self):
        for name, value in (
            ("max_slm_bytes", -1),
            ("max_threads", True),
            ("max_c_regs_proxy", math.nan),
            ("reject_uneven_c_partition", 0),
        ):
            with self.subTest(option=name):
                with self.assertRaisesRegex(ValueError, name):
                    mod.filter_feasible_candidates([], **{name: value})


class RankingTests(unittest.TestCase):
    def test_two_full_waves_and_lower_cost_first(self):
        cands = [tile(), tile(bm=128, bn=128)]
        originals = [cand.copy() for cand in cands]
        result = mod.score_and_rank(cands, m=4096, n=4096, k=4096, num_eus=512)
        self.assertEqual((result["m"], result["n"], result["k"]), (4096, 4096, 4096))
        self.assertEqual(result["num_eus"], 512)
        self.assertIs(result["is_heuristic_estimate"], True)
        self.assertEqual(result["rejected_count"], 0)
        self.assertEqual(result["invalid_count"], 0)
        best = result["best"]
        self.assertEqual(best, result["ranked"][0])
        self.assertEqual((best["bm"], best["bn"]), (128, 128))
        self.assertEqual(best["tiles_m"], 32)
        self.assertEqual(best["tiles_n"], 32)
        self.assertEqual(best["tiles_k"], 256)
        self.assertEqual(best["total_ctas"], 1024)
        self.assertEqual(best["waves"], 2)
        self.assertEqual(best["last_wave_utilization"], 1.0)
        self.assertEqual(best["pad_waste"], 0.0)
        self.assertEqual(best["_resources"]["slm_bytes"], 16384)
        self.assertEqual([t["cost"] for t in result["ranked"]], [2130.56, 8130.56])
        self.assertEqual(cands, originals)

    def test_partial_wave_cost(self):
        result = mod.score_and_rank([tile()], m=2048, n=1536, k=65)
        best = result["best"]
        self.assertEqual(result["num_eus"], 512)
        self.assertEqual((best["tiles_m"], best["tiles_n"], best["tiles_k"]), (32, 24, 5))
        self.assertEqual(best["total_ctas"], 768)
        self.assertEqual(best["waves"], 2)
        self.assertEqual(best["last_wave_utilization"], 0.75)
        self.assertEqual(best["pad_waste"], 0.0)
        # 2 / (768 / 1024) * 1000 + 5 * 0.5 + 256 * 0.01
        self.assertTrue(math.isclose(best["cost"], 2671.726667, rel_tol=0, abs_tol=1e-6))

    def test_single_element(self):
        result = mod.score_and_rank([tile(bm=128, bn=128), tile()], m=1, n=1, k=1)
        self.assertEqual([t["bm"] for t in result["ranked"]], [64, 128])
        best = result["best"]
        self.assertEqual((best["tiles_m"], best["tiles_n"], best["tiles_k"]), (1, 1, 1))
        self.assertEqual(best["waves"], 1)
        self.assertEqual(best["last_wave_utilization"], 1 / 512)
        self.assertEqual(best["pad_waste"], 4095.0)
        self.assertEqual(best["cost"], 2559503.06)

    def test_padded_edges_and_custom_eu_count(self):
        result = mod.score_and_rank([tile()], m=4103, n=65, k=17, num_eus=128)
        best = result["best"]
        self.assertEqual(result["num_eus"], 128)
        self.assertEqual(best["tiles_m"], 65)
        self.assertEqual(best["tiles_n"], 2)
        self.assertEqual(best["tiles_k"], 2)
        self.assertEqual(best["total_ctas"], 130)
        self.assertEqual(best["waves"], 2)
        self.assertEqual(best["last_wave_utilization"], 130 / 256)
        # Padded area is 4160 * 128, compared with 4103 * 65.
        self.assertAlmostEqual(best["pad_waste"], 4089 / 4103)
        self.assertTrue(math.isclose(best["cost"], 4440.315470, rel_tol=0, abs_tol=1e-6))

    def test_integer_ceilings_beyond_float_precision(self):
        size = 2**60 + 1
        best = mod.score_and_rank([tile()], m=size, n=64, k=size)["best"]
        self.assertEqual(best["tiles_m"], 2**54 + 1)
        self.assertEqual(best["tiles_k"], 2**56 + 1)
        self.assertEqual(best["waves"], 2**45 + 1)

    def test_cost_ties_prefer_area_then_smaller_bk_and_are_repeatable(self):
        # 4096-element tiles use 2 waves at 3/4 utilization, 128x128 uses 1 at 3/8.
        # Both incur the same wave penalty, one K step and no padding.
        # The rectangular tiles each have one side larger than 128.
        cands = [
            tile(bm=256, bn=16),
            tile(bm=16, bn=256),
            tile(bm=128, bn=128, bk=32),
            tile(bm=128, bn=128, stages=3),
            tile(bm=128, bn=128, stages=1),
        ]
        result = mod.score_and_rank(cands, m=2048, n=1536, k=1)
        self.assertEqual(result, mod.score_and_rank(cands, m=2048, n=1536, k=1))
        ranked = result["ranked"]
        self.assertEqual([t["cost"] for t in ranked], [2669.726667] * 5)
        self.assertEqual(
            [(t["bm"], t["bk"], t["stages"]) for t in ranked],
            [(128, 16, 3), (128, 16, 1), (128, 32, 2), (256, 16, 2), (16, 16, 2)],
        )

    def test_no_feasible_tile(self):
        cands = [tile(), tile(bm=128, bn=128)]
        result = mod.score_and_rank(cands, m=32, n=64, k=16, max_slm_bytes=1024)
        self.assertEqual(result["ranked"], [])
        self.assertIsNone(result["best"])
        self.assertEqual(result["rejected_count"], 2)
        self.assertEqual(result["invalid_count"], 0)
        self.assertIs(result["is_heuristic_estimate"], True)
        self.assertEqual(
            result, mod.score_and_rank(cands, m=32, n=64, k=16, max_slm_bytes=1024)
        )

    def test_empty_and_mixed_inputs(self):
        empty = mod.score_and_rank([], m=32, n=32, k=16)
        self.assertEqual(empty["ranked"], [])
        self.assertIsNone(empty["best"])
        self.assertEqual(empty["rejected_count"], 0)
        self.assertEqual(empty["invalid_count"], 0)
        cands = [tile(stages=0), tile(threads=1024), tile(), tile(bm=6)]
        mixed = mod.score_and_rank(iter(cands), m=32, n=32, k=16)
        self.assertEqual(mixed["invalid_count"], 2)
        self.assertEqual(mixed["rejected_count"], 1)
        self.assertEqual(len(mixed["ranked"]), 1)
        self.assertEqual(mixed["best"]["threads"], 256)

    def test_invalid_problem_size_and_eu_count(self):
        for field in ("m", "n", "k", "num_eus"):
            for value in (0, -1, 1.5, True):
                with self.subTest(field=field, value=value):
                    args = dict(m=16, n=16, k=16, num_eus=512)
                    args[field] = value
                    with self.assertRaisesRegex(ValueError, field):
                        mod.score_and_rank([], **args)


class BoundaryTests(unittest.TestCase):
    def test_one_shot_generator_preserves_all_partitions(self):
        threads = (64, 100, 1024, 256)
        stream = (tile(index=i, threads=threads[i % 4]) for i in range(1024))
        result = mod.filter_feasible_candidates(stream)
        self.assertEqual(list(stream), [])
        self.assertEqual(result["total_input"], 1024)
        self.assertEqual(
            [cand["index"] for cand in result["feasible"]],
            [i for i in range(1024) if i % 4 in (0, 3)],
        )
        self.assertEqual(
            [entry["cand"]["index"] for entry in result["invalid"]], list(range(1, 1024, 4))
        )
        self.assertEqual(
            [entry["cand"]["index"] for entry in result["rejected"]], list(range(2, 1024, 4))
        )
        self.assertEqual({r["reason"] for r in result["rejected"]}, {"threads_exceed_limit"})

    def test_one_and_128_eus(self):
        # 12 * 16 = 192 CTAs occupy all 192 single-EU waves or 192 of 256 slots.
        for eus, waves, utilization in ((1, 192, 1.0), (128, 2, 0.75)):
            with self.subTest(num_eus=eus):
                result = mod.score_and_rank([tile()], m=768, n=1024, k=64, num_eus=eus)
                best = result["best"]
                self.assertEqual(result["num_eus"], eus)
                self.assertEqual(best["total_ctas"], 192)
                self.assertEqual(best["waves"], waves)
                self.assertEqual(best["last_wave_utilization"], utilization)

    def test_exact_c_registers_per_lane(self):
        # 96 * 64 / 256 = 24 accumulators per lane, with four bytes per register.
        for width, registers in ((2, 12.0), (4, 24.0), (8, 48.0)):
            with self.subTest(acc_bytes=width):
                resources = mod.estimate_tile_resources(tile(bm=96, acc_bytes=width))
                self.assertIsInstance(resources["c_regs_per_lane_proxy"], float)
                self.assertEqual(resources["c_regs_per_lane_proxy"], registers)

    def test_nested_result_edits_do_not_affect_later_rankings(self):
        cand = tile(metadata={"tags": ["original"]})
        shape = dict(m=768, n=1024, k=64)
        first = mod.score_and_rank([cand], **shape)
        first["best"]["_resources"]["slm_bytes"] = -1
        first["ranked"][0]["metadata"]["tags"].append("edited")

        second = mod.score_and_rank([cand], **shape)
        self.assertEqual(second["best"]["_resources"]["slm_bytes"], 8192)
        self.assertEqual(second["ranked"][0]["metadata"]["tags"], ["original"])
        self.assertEqual(cand, tile(metadata={"tags": ["original"]}))

    def test_extreme_gemv_metrics_are_finite(self):
        cands = [tile(), tile(bm=16, bn=128), tile(bm=128, bn=16)]
        for m, n in ((1, 8192), (8192, 1)):
            with self.subTest(m=m, n=n):
                result = mod.score_and_rank(cands, m=m, n=n, k=8192)
                self.assertEqual(len(result["ranked"]), 3)
                self.assertEqual(result["best"], result["ranked"][0])
                for cand in result["ranked"]:
                    metrics = {**cand, **cand["_resources"]}
                    for name in (
                        "last_wave_utilization", "pad_waste", "cost", "out_per_warp",
                        "c_regs_per_lane_proxy", "ab_regs_proxy",
                    ):
                        self.assertTrue(math.isfinite(metrics[name]), (m, n, name, metrics[name]))


if __name__ == "__main__":
    unittest.main()
