"""CPU-only regression tests for the DG2 SLM budget and GEMM tile planner."""

import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "tools/slm_tile_planner.py"
spec = importlib.util.spec_from_file_location("runtime_reliability_slm_tile_planner", TARGET)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


class DynamicSlmTests(unittest.TestCase):
    def test_exact_device_limit(self):
        self.assertEqual(mod.DG2_MAX_SLM_BYTES, 65536)
        self.assertEqual(mod.CUDA_SUCCESS, 0)
        result = mod.validate_dynamic_slm_request(32768, 32768)
        self.assertTrue(result["ok"])
        self.assertEqual(result["error_code"], 0)
        self.assertEqual(result["error_name"], "CUDA_SUCCESS")
        self.assertEqual(result["reason"], "ok")
        self.assertEqual(result["total_slm_bytes"], 65536)
        self.assertEqual(result["remaining_slm_bytes"], 0)

    def test_one_byte_over_device_limit(self):
        self.assertEqual(mod.CUDA_ERROR_INVALID_VALUE, 1)
        result = mod.validate_dynamic_slm_request(32768, 32769)
        self.assertFalse(result["ok"])
        self.assertEqual(result["error_code"], 1)
        self.assertEqual(result["error_name"], "CUDA_ERROR_INVALID_VALUE")
        self.assertEqual(result["total_slm_bytes"], 65537)
        self.assertEqual(result["reason"], "total_slm_exceeds_device_max_slm")

    def test_sm86_opt_in_size_exceeds_dg2(self):
        self.assertEqual(mod.RTX_3090_OPT_IN_SLM_BYTES, 101376)
        result = mod.validate_dynamic_slm_request(0, 101376)
        self.assertFalse(result["ok"])
        self.assertEqual(result["error_code"], 1)
        self.assertEqual(result["total_slm_bytes"], 101376)
        self.assertEqual(result["reason"], "dynamic_slm_exceeds_device_max_slm")

    def test_invalid_attribute_fails_before_launch(self):
        result = mod.validate_dynamic_slm_request(0, 4096, opt_in_slm_attr_value=70000)
        self.assertFalse(result["ok"])
        self.assertEqual(result["reason"], "attr_value_exceeds_device_max_slm")
        self.assertEqual(result["error_code"], 1)
        self.assertEqual(result["total_slm_bytes"], 4096)
        result = mod.validate_dynamic_slm_request(16384, 0, opt_in_slm_attr_value=49153)
        self.assertFalse(result["ok"])
        self.assertEqual(result["reason"], "static_plus_attr_exceeds_device_max_slm")
        self.assertEqual(result["total_slm_bytes"], 16384)

    def test_launch_obeys_function_attribute(self):
        result = mod.validate_dynamic_slm_request(0, 40000, opt_in_slm_attr_value=32768)
        self.assertFalse(result["ok"])
        self.assertEqual(result["reason"], "launch_smem_exceeds_func_attribute")
        self.assertEqual(result["error_code"], 1)
        self.assertEqual(result["total_slm_bytes"], 40000)
        equal = mod.validate_dynamic_slm_request(16384, 49152, opt_in_slm_attr_value=49152)
        self.assertTrue(equal["ok"])
        self.assertEqual(equal["remaining_slm_bytes"], 0)
        zero = mod.validate_dynamic_slm_request(0, 1, opt_in_slm_attr_value=0)
        self.assertFalse(zero["ok"])
        self.assertEqual(zero["reason"], "launch_smem_exceeds_func_attribute")

    def test_custom_budget_and_remaining_bytes(self):
        result = mod.validate_dynamic_slm_request(
            1024, 2048, opt_in_slm_attr_value=3072, max_slm_bytes=4096
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["remaining_slm_bytes"], 1024)
        self.assertFalse(mod.validate_dynamic_slm_request(1024, 3073, max_slm_bytes=4096)["ok"])
        self.assertTrue(mod.validate_dynamic_slm_request(0, 0, max_slm_bytes=0)["ok"])

    def test_invalid_byte_counts_raise_value_error(self):
        base = {"static_slm_bytes": 0, "requested_dynamic_slm_bytes": 0}
        for field in (*base, "opt_in_slm_attr_value", "max_slm_bytes"):
            for value in (-1, False, True, 1.0):
                with self.subTest(field=field, value=value):
                    with self.assertRaisesRegex(ValueError, field):
                        mod.validate_dynamic_slm_request(**{**base, field: value})


class GemmTileSlmTests(unittest.TestCase):
    def test_pipeline_bytes(self):
        # 2 * (1024 + 1024) * 2 and 3 * (768 + 2304) * 4.
        self.assertEqual(
            mod.compute_gemm_tile_slm_bytes(bm=64, bn=64, bk=16, dtype_bytes=2, stages=2),
            8192,
        )
        self.assertEqual(
            mod.compute_gemm_tile_slm_bytes(bm=32, bn=96, bk=24, dtype_bytes=4, stages=3),
            36864,
        )
        self.assertEqual(
            mod.compute_gemm_tile_slm_bytes(bm=128, bn=128, bk=64, dtype_bytes=2, stages=4),
            131072,
        )

    def test_c_buffer_is_allocated_once_per_tile(self):
        tile = dict(bm=32, bn=64, bk=16, stages=3, dtype_bytes=1, warps=8)
        self.assertEqual(mod.compute_gemm_tile_slm_bytes(**tile), 4608)
        self.assertEqual(mod.compute_gemm_tile_slm_bytes(**tile, store_c_in_slm=True), 12800)
        self.assertEqual(
            mod.compute_gemm_tile_slm_bytes(**tile, store_c_in_slm=True, c_accum_bytes=2),
            8704,
        )

    def test_invalid_tile_arguments(self):
        base = dict(bm=64, bn=64, bk=16)
        invalid = {
            "bm": (100, -8, True),
            "bn": (7, 16.0),
            "bk": (0, 17),
            "dtype_bytes": (3, True, 2.0),
            "stages": (-1, 0, False, 1.5),
            "warps": (0, True, 2.0),
            "c_accum_bytes": (1, 4.0),
            "store_c_in_slm": (1,),
        }
        for field, values in invalid.items():
            for value in values:
                with self.subTest(field=field, value=value):
                    with self.assertRaisesRegex(ValueError, field):
                        mod.compute_gemm_tile_slm_bytes(**{**base, field: value})


def _plan(**overrides):
    problem = dict(
        orig_bm=128, orig_bn=128, orig_bk=64, dtype_bytes=2, stages=4,
        m=4096, n=4096, k=4096,
    )
    return mod.plan_repacked_tiles(**{**problem, **overrides})


class RepackedTileTests(unittest.TestCase):
    def test_original_fits_at_budget(self):
        result = _plan(
            orig_bm=64, orig_bn=64, orig_bk=16, stages=2,
            max_slm_bytes=8192, candidate_tiles=[(8, 8, 8)],
        )
        self.assertTrue(result["ok"])
        self.assertTrue(result["original_fits"])
        self.assertEqual(result["original_slm_bytes"], 8192)
        self.assertEqual(result["selected"], {"bm": 64, "bn": 64, "bk": 16})
        self.assertEqual(len(result["candidates"]), 1)
        self.assertEqual(result["candidates"][0]["slm_bytes"], 8192)

    def test_repack_four_stage_128_kib_tile(self):
        result = _plan()
        self.assertTrue(result["ok"])
        self.assertFalse(result["original_fits"])
        self.assertEqual(result["original_slm_bytes"], 131072)
        self.assertEqual(result["max_slm_bytes"], 65536)
        candidates = result["candidates"]
        self.assertEqual(len(candidates), 9)
        self.assertEqual(result["selected"], candidates[0])
        self.assertEqual(
            result["selected"],
            dict(
                bm=128, bn=128, bk=32, slm_bytes=65536,
                waves=1024, k_iters=128, needs_tail_predication=False, tail_k=False,
            ),
        )
        for tile in candidates:
            self.assertLessEqual(tile["slm_bytes"], 65536)
            self.assertFalse(tile["needs_tail_predication"])
        # The two rectangular tiles tie. The two 64x64 tiles differ in K iterations.
        self.assertEqual(
            [(t["bm"], t["bn"], t["bk"]) for t in candidates[1:5]],
            [(128, 64, 32), (64, 128, 32), (64, 64, 64), (64, 64, 32)],
        )

    def test_no_over_budget_fallback(self):
        result = _plan(max_slm_bytes=4096)
        self.assertFalse(result["original_fits"])
        self.assertEqual(result["max_slm_bytes"], 4096)
        self.assertIsNone(result["selected"])
        self.assertFalse(result["ok"])
        self.assertEqual(result["candidates"], [])
        self.assertFalse(_plan(candidate_tiles=[])["ok"])

    def test_custom_tiles_keep_dtype_and_stages(self):
        result = _plan(
            dtype_bytes=4, stages=3, max_slm_bytes=24576,
            candidate_tiles=[(128, 128, 32), (64, 64, 16), (64, 64, 24)],
        )
        self.assertEqual(result["original_slm_bytes"], 196608)
        self.assertEqual(len(result["candidates"]), 1)
        self.assertEqual(result["selected"]["slm_bytes"], 24576)
        self.assertEqual(result["selected"]["bk"], 16)

    def test_irregular_problem_is_deterministic(self):
        result = _plan(m=4100, n=1027, allow_tail=True)
        self.assertEqual(result, _plan(m=4100, n=1027, allow_tail=True))
        self.assertTrue(result["ok"])
        self.assertEqual(result["selected"]["waves"], 297)
        for tile in result["candidates"]:
            self.assertTrue(tile["needs_tail_predication"])
        strict = _plan(m=4100, n=1027, allow_tail=False)
        self.assertFalse(strict["ok"])
        self.assertIsNone(strict["selected"])
        self.assertEqual(strict["candidates"], [])

    def test_alignment_precedes_wave_count_and_strict_mode_filters_tails(self):
        # A single 128x128 tile needs M predication. Three 32x128 tiles fit exactly.
        problem = dict(m=96, n=128, candidate_tiles=[(128, 128, 32), (32, 128, 32)])
        exact, partial = _plan(**problem)["candidates"]
        self.assertFalse(exact["needs_tail_predication"])
        self.assertEqual(exact["waves"], 3)
        self.assertTrue(partial["needs_tail_predication"])
        self.assertEqual(partial["waves"], 1)
        self.assertEqual(_plan(**problem, allow_tail=False)["candidates"], [exact])

    def test_equal_wave_and_iteration_counts_use_area_then_bk(self):
        result = _plan(
            m=31, n=31, k=40,
            candidate_tiles=[(32, 32, 24), (32, 64, 32), (64, 32, 24), (32, 32, 48)],
        )
        self.assertEqual(
            [(t["bm"], t["bn"], t["bk"]) for t in result["candidates"]],
            [(64, 32, 24), (32, 64, 32), (32, 32, 24)],
        )
        self.assertEqual(result["selected"]["k_iters"], 2)
        self.assertTrue(result["selected"]["tail_k"])

    def test_small_k_permits_only_bk_eight(self):
        result = _plan(k=7, allow_tail=False, candidate_tiles=[(64, 64, 16), (32, 32, 8)])
        self.assertEqual(len(result["candidates"]), 1)
        self.assertEqual(result["selected"]["bk"], 8)
        self.assertTrue(result["selected"]["tail_k"])
        self.assertEqual(result["selected"]["k_iters"], 1)
        self.assertFalse(result["selected"]["needs_tail_predication"])
        self.assertIsNone(_plan(k=7)["selected"])

    def test_invalid_problem_and_candidate_arguments(self):
        for field, value in (
            ("m", 0), ("n", 1.0), ("k", True), ("max_slm_bytes", -1), ("allow_tail", 1),
        ):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                _plan(**{field: value})
        for tile in ((8, 8), (100, 8, 8), (8, False, 8), (8, 8, 0), (8, 8, 16.0)):
            with self.subTest(tile=tile), self.assertRaises(ValueError):
                _plan(candidate_tiles=[(8, 8, 8), tile])


class SlmBoundaryTests(unittest.TestCase):
    def test_32_kib_budget_from_estimate_to_launch(self):
        budget = 32768
        original = mod.compute_gemm_tile_slm_bytes(bm=128, bn=128, bk=32, stages=4)
        self.assertEqual(original, 65536)
        self.assertTrue(_plan(orig_bk=32)["original_fits"])
        self.assertFalse(mod.validate_dynamic_slm_request(0, original, max_slm_bytes=budget)["ok"])

        plan = _plan(orig_bk=32, max_slm_bytes=budget)
        self.assertTrue(plan["ok"])
        self.assertFalse(plan["original_fits"])
        self.assertEqual(plan["original_slm_bytes"], original)
        self.assertEqual(plan["max_slm_bytes"], budget)
        self.assertEqual(len(plan["candidates"]), 5)
        for tile in plan["candidates"]:
            self.assertLessEqual(tile["slm_bytes"], budget)
        selected = plan["selected"]
        self.assertEqual((selected["bm"], selected["bn"], selected["bk"]), (64, 64, 32))
        self.assertEqual(selected["slm_bytes"], budget)
        launch = mod.validate_dynamic_slm_request(
            0, selected["slm_bytes"], opt_in_slm_attr_value=budget, max_slm_bytes=budget
        )
        self.assertTrue(launch["ok"])
        self.assertEqual(launch["remaining_slm_bytes"], 0)
        over = mod.validate_dynamic_slm_request(1, selected["slm_bytes"], max_slm_bytes=budget)
        self.assertEqual(over["error_code"], 1)
        self.assertEqual(over["total_slm_bytes"], 32769)

    def test_c_buffer_pushes_three_stage_tile_over_limit(self):
        # Each A/B stage costs (4096 + 2048) * 2 = 12288 bytes.
        # One C buffer costs 128 * 64 * 4 = 32768 bytes at either depth.
        tile = dict(bm=128, bn=64, bk=32, dtype_bytes=2, c_accum_bytes=4, store_c_in_slm=True)
        two = mod.compute_gemm_tile_slm_bytes(**tile, stages=2)
        three = mod.compute_gemm_tile_slm_bytes(**tile, stages=3)
        self.assertEqual(two, 57344)
        self.assertEqual(three, 69632)
        self.assertEqual(mod.validate_dynamic_slm_request(0, two)["remaining_slm_bytes"], 8192)
        self.assertFalse(mod.validate_dynamic_slm_request(0, three)["ok"])

    def test_unaligned_custom_tiles_are_always_rejected(self):
        for orig_bk in (64, 32):  # over budget and exactly at the limit
            for field, tile in (
                ("bm", (65, 64, 16)), ("bn", (64, 63, 16)), ("bk", (64, 64, 17)),
            ):
                with self.subTest(orig_bk=orig_bk, field=field):
                    with self.assertRaisesRegex(ValueError, field):
                        _plan(orig_bk=orig_bk, candidate_tiles=[(64, 64, 16), tile])

    def test_strict_mode_excludes_m_only_n_only_and_combined_tails(self):
        tiles = [(64, 16, 16), (32, 32, 16), (64, 32, 16)]
        problem = dict(m=96, n=80, candidate_tiles=tiles)
        default = _plan(**problem)
        self.assertEqual(default, _plan(**problem, allow_tail=True))
        self.assertEqual(len(default["candidates"]), 3)
        for tile in default["candidates"]:
            self.assertTrue(tile["needs_tail_predication"])
        strict = _plan(**problem, allow_tail=False)
        self.assertEqual(strict["candidates"], [])
        self.assertIsNone(strict["selected"])
        self.assertFalse(strict["ok"])

    def test_fully_tied_scores_preserve_caller_order(self):
        # All four shapes have rank (0, 8192, 256, -2048, 16) for 4096 cubed.
        tiles = [(64, 32, 16), (128, 16, 16), (16, 128, 16), (32, 64, 16)]
        for order in (tiles, tiles[::-1]):
            with self.subTest(first=order[0]):
                plan = _plan(candidate_tiles=order.copy())
                self.assertEqual(plan, _plan(candidate_tiles=order.copy()))
                self.assertEqual(plan["selected"], plan["candidates"][0])
                self.assertEqual(
                    [(t["bm"], t["bn"], t["bk"]) for t in plan["candidates"]], order
                )
                for tile in plan["candidates"]:
                    self.assertEqual((tile["waves"], tile["k_iters"]), (8192, 256))
                    self.assertFalse(tile["needs_tail_predication"])


if __name__ == "__main__":
    unittest.main()
