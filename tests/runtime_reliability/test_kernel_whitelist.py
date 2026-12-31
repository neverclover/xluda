"""CPU-only checks for the metadata gate and ESIMD execution accounting."""

import importlib.util
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
from itertools import combinations
from pathlib import Path
from threading import Barrier
from unittest.mock import Mock, sentinel


ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "python/cuda_a770/_kernel_whitelist.py"
spec = importlib.util.spec_from_file_location("_cuda_a770_whitelist_under_test", TARGET)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)

KernelSpecRule = mod.KernelSpecRule
KernelRouter = mod.KernelRouter

ZERO_STATS = {
    "attempts": 0,
    "hits": 0,
    "fallbacks": 0,
    "errors": 0,
    "esimd_calls_attempted": 0,
    "esimd_aborted_to_fallback": 0,
    "esimd_errors": 0,
}


class TestKernelWhitelist(unittest.TestCase):
    def setUp(self):
        self.rule = KernelSpecRule(
            "layernorm",
            ("fp16", "BF16", "fp32"),
            max_m=4,
            max_n=128,
            n_multiple_of=8,
            env_flag="USE_LAYERNORM",
        )
        self.router = KernelRouter([self.rule])
        self.meta = dict(shape=(4, 64), dtype="float16", contiguous=True, aligned_16=True)

    def assertFallback(self, reason, *, router=None, kernel="layernorm", **changes):
        if router is None:
            router = self.router
        self.assertEqual(
            router.route(kernel, **(self.meta | changes)),
            {"route": "fallback", "reason": reason, "kernel": kernel, "rule_matched": False},
        )

    def assertStats(self, **expected):
        stats = self.router.get_stats()
        self.assertEqual(stats["attempts"], stats["hits"] + stats["fallbacks"])
        self.assertEqual(stats, ZERO_STATS | expected)

    def test_rule_canonicalizes_aliases_and_is_frozen(self):
        self.assertEqual(self.rule.dtypes, ("float16", "bfloat16", "float32"))
        for alias, canonical in (("fp16", "float16"), ("BF16", "bfloat16"), ("FP32", "float32")):
            with self.subTest(alias=alias):
                short = self.router.route("layernorm", **(self.meta | {"dtype": alias}))
                full = self.router.route("layernorm", **(self.meta | {"dtype": canonical}))
                self.assertEqual(short, full)
                self.assertEqual(short["route"], "esimd")
        with self.assertRaises(FrozenInstanceError):
            self.rule.max_n = 256

    def test_invalid_rules(self):
        with self.assertRaisesRegex(ValueError, "fp8_magic"):
            KernelSpecRule("layernorm", ("float16", "fp8_magic"))
        with self.assertRaises(ValueError):
            KernelSpecRule(" ", ("fp16",))
        with self.assertRaises(ValueError):
            KernelSpecRule("gemv", ())
        with self.assertRaises(TypeError):
            KernelSpecRule("gemv", "fp16")
        with self.assertRaises(TypeError):
            KernelSpecRule("gemv", ("fp16",), contiguous_required=1)
        bad_limits = ((-1, ValueError), (0, ValueError), (True, TypeError), (1.5, TypeError))
        for field in ("max_m", "max_n", "n_multiple_of"):
            for value, error in bad_limits:
                with self.subTest(field=field, value=value), self.assertRaisesRegex(error, field):
                    KernelSpecRule("gemv", ("fp16",), **{field: value})

    def test_route_only_predicts_and_never_counts_a_hit(self):
        self.assertEqual(
            self.router.route("layernorm", **self.meta),
            {
                "route": "esimd",
                "reason": "whitelisted",
                "kernel": "layernorm",
                "rule_matched": True,
            },
        )
        self.assertFallback("kernel_not_whitelisted", kernel="unknown")
        self.assertStats()

    def test_switches_and_allowlist_precedence(self):
        for value in ("0", "OFF", "False", "no"):
            with self.subTest(value=value):
                env = {"CUDA_A770_ESIMD_L0": value, "CUDA_A770_ESIMD_WHITELIST": "layernorm"}
                router = KernelRouter([self.rule], env=env)
                self.assertFalse(router.esimd_enabled)
                self.assertFallback("esimd_disabled_by_env", router=router)
                self.assertFallback("esimd_disabled_by_env", router=router, kernel="unknown")
                self.assertFallback("nonpositive_dim_fallback", router=router, shape=(0, 64))
                router = KernelRouter([self.rule], env={"USE_LAYERNORM": value})
                self.assertFallback("rule_env_disabled", router=router)

        router = KernelRouter([self.rule], env={"CUDA_A770_ESIMD_WHITELIST": "rmsnorm"})
        self.assertFallback("kernel_not_in_env_allowlist", router=router)
        self.assertFallback("kernel_not_whitelisted", router=router, kernel="gemv")
        self.assertFallback("kernel_not_whitelisted", router=router, kernel="rmsnorm")
        for names in ("", "rmsnorm, layernorm, gemv"):
            env = {"CUDA_A770_ESIMD_WHITELIST": names, "USE_LAYERNORM": ""}
            router = KernelRouter([self.rule], env=env)
            self.assertTrue(router.esimd_enabled)
            self.assertEqual(router.route("layernorm", **self.meta)["route"], "esimd")

    def test_mismatch_reasons_and_priority(self):
        self.assertFallback("non_contiguous_input", contiguous=False)
        self.assertFallback("non_contiguous_input", has_noncontig_strides=True)
        self.assertFallback("pointer_alignment_below_16b", aligned_16=False)
        self.assertFallback("dtype_not_supported_by_rule", dtype="float64")
        self.assertFallback("shape_outside_rule_limits", shape=(4, 100))

        disabled = KernelRouter([self.rule], env={"USE_LAYERNORM": "0"})
        bad = dict(router=disabled, shape=(4, 100), dtype="float64", aligned_16=False)
        self.assertFallback("non_contiguous_input", contiguous=False, **bad)
        self.assertFallback("pointer_alignment_below_16b", **bad)
        self.assertFallback("dtype_not_supported_by_rule", **(bad | {"aligned_16": True}))
        self.assertFallback("shape_outside_rule_limits", router=disabled, shape=(4, 100))
        self.assertFallback("rule_env_disabled", router=disabled)

    def test_shape_boundaries_and_rank(self):
        for shape in ((0, 64), (-1, 64), (4, 0), (4, -1, 64)):
            with self.subTest(shape=shape):
                self.assertFallback("nonpositive_dim_fallback", shape=shape)
        self.assertFallback("shape_outside_rule_limits", shape=(5, 64))
        self.assertFallback("shape_outside_rule_limits", shape=(4, 136))
        meta = self.meta | {"shape": [4, 256, 128]}
        self.assertEqual(self.router.route("layernorm", **meta)["route"], "esimd")
        vector = KernelSpecRule("rmsnorm", ("fp16",), max_m=4, max_n=4, n_multiple_of=4)
        router = KernelRouter([vector])
        result = router.route("rmsnorm", **(self.meta | {"shape": (4,)}))
        self.assertEqual(result["route"], "esimd")
        self.assertEqual(result["reason"], "whitelisted")

    def test_invalid_metadata_is_rejected_before_routing(self):
        with self.assertRaisesRegex(TypeError, "kernel"):
            self.router.route(7, **self.meta)
        for shape in (64, "64", (True, 64), [4, 64.0], (0, False)):
            with self.subTest(shape=shape), self.assertRaisesRegex(TypeError, "shape"):
                self.router.route("unknown", **(self.meta | {"shape": shape}))
        with self.assertRaisesRegex(ValueError, "shape"):
            self.router.route("layernorm", **(self.meta | {"shape": ()}))
        for field in ("dtype", "aligned_16", "contiguous", "has_noncontig_strides"):
            with self.subTest(field=field), self.assertRaisesRegex(TypeError, field):
                self.router.route("layernorm", **(self.meta | {field: 1}))

    def test_variants_require_one_complete_match_in_registration_order(self):
        strict = KernelSpecRule("gemv", ("int8",), max_n=32, env_flag="STRICT")
        relaxed = KernelSpecRule(
            "gemv", ("int32",), contiguous_required=False, requires_16byte_align=False
        )
        router = KernelRouter(iter([strict, relaxed]), env={"STRICT": "0"})
        self.assertEqual(router.rules_by_kernel["gemv"], [strict, relaxed])
        meta = dict(dtype="int32", contiguous=False, has_noncontig_strides=True, aligned_16=False)
        self.assertEqual(router.route("gemv", **(self.meta | meta))["route"], "esimd")
        self.assertFallback(
            "shape_outside_rule_limits", router=router, kernel="gemv", dtype="int8"
        )
        self.assertFallback(
            "rule_env_disabled", router=router, kernel="gemv", dtype="int8", shape=(4, 32)
        )
        enabled = KernelSpecRule("gemv", ("int8",), max_n=32)
        router = KernelRouter([strict, enabled], env={"STRICT": "off"})
        meta = self.meta | {"shape": (4, 32), "dtype": "int8"}
        self.assertEqual(router.route("gemv", **meta)["route"], "esimd")

    def test_execute_hit_returns_shim_result(self):
        shim = Mock(return_value=sentinel.tensor)
        stock = Mock()
        result = self.router.execute("layernorm", shim, stock, sentinel.x, eps=1e-5, **self.meta)
        self.assertIs(result, sentinel.tensor)
        shim.assert_called_once_with(sentinel.x, eps=1e-5)
        stock.assert_not_called()
        self.assertStats(attempts=1, hits=1, fallbacks=0, esimd_calls_attempted=1)

    def test_execute_abort_forwards_arguments_to_fallback_without_a_hit(self):
        shim = Mock(return_value=None)
        stock = Mock(return_value=sentinel.stock)
        result = self.router.execute("layernorm", shim, stock, sentinel.x, eps=1e-5, **self.meta)
        self.assertIs(result, sentinel.stock)
        shim.assert_called_once_with(sentinel.x, eps=1e-5)
        stock.assert_called_once_with(sentinel.x, eps=1e-5)
        self.assertStats(
            attempts=1, hits=0, fallbacks=1, esimd_calls_attempted=1, esimd_aborted_to_fallback=1
        )

    def test_execute_rejected_route_never_calls_shim(self):
        shim = Mock(return_value=sentinel.tensor)
        stock = Mock(return_value=sentinel.stock)
        result = self.router.execute("unknown", shim, stock, sentinel.x, **self.meta)
        self.assertIs(result, sentinel.stock)
        self.assertEqual(shim.call_count, 0)
        stock.assert_called_once_with(sentinel.x)
        self.assertStats(attempts=1, fallbacks=1)

        result = self.router.execute(
            "layernorm", shim, stock, sentinel.y, has_noncontig_strides=True, **self.meta
        )
        self.assertIs(result, sentinel.stock)
        self.assertEqual(shim.call_count, 0)
        stock.assert_called_with(sentinel.y)
        self.assertStats(attempts=2, fallbacks=2)

    def test_missing_shim_falls_back_without_an_abort(self):
        stock = Mock(return_value=None)
        result = self.router.execute("layernorm", None, stock, **self.meta)
        self.assertIsNone(result)
        stock.assert_called_once_with()
        self.assertStats(attempts=1, fallbacks=1, esimd_calls_attempted=0)

    def test_shim_error_propagates_by_default_without_a_completed_attempt(self):
        shim = Mock(side_effect=RuntimeError("boom"))
        stock = Mock()
        with self.assertRaisesRegex(RuntimeError, "^boom$"):
            self.router.execute("layernorm", shim, stock, **self.meta)
        shim.assert_called_once_with()
        stock.assert_not_called()
        self.assertStats(attempts=0, hits=0, fallbacks=0, errors=1, esimd_calls_attempted=1)

    def test_opt_in_shim_error_recovery_is_a_fallback(self):
        self.router = KernelRouter([self.rule], fallback_on_esimd_error=True)
        shim = Mock(side_effect=RuntimeError("boom"))
        stock = Mock(return_value=sentinel.stock)
        result = self.router.execute("layernorm", shim, stock, sentinel.x, **self.meta)
        self.assertIs(result, sentinel.stock)
        shim.assert_called_once_with(sentinel.x)
        stock.assert_called_once_with(sentinel.x)
        self.assertStats(attempts=1, hits=0, fallbacks=1, esimd_calls_attempted=1, esimd_errors=1)

    def test_recovery_neither_retries_failing_fallback_nor_swallows_interrupts(self):
        self.router = KernelRouter([self.rule], fallback_on_esimd_error=True)
        shim = Mock(side_effect=RuntimeError("boom"))
        stock = Mock(side_effect=ValueError("stock failed"))
        with self.assertRaisesRegex(ValueError, "stock failed"):
            self.router.execute("layernorm", shim, stock, **self.meta)
        stock.assert_called_once_with()
        self.assertStats(attempts=0, errors=1, esimd_calls_attempted=1, esimd_errors=1)

        shim.side_effect = KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            self.router.execute("layernorm", shim, stock, **self.meta)
        self.assertEqual(stock.call_count, 1)

    def test_mixed_outcomes_snapshot_and_reset(self):
        shim = Mock(side_effect=[0, None, RuntimeError("boom")])
        stock = Mock(return_value=sentinel.stock)
        result = self.router.execute("layernorm", shim, stock, **self.meta)
        self.assertEqual(result, 0)
        self.assertStats(attempts=1, hits=1, esimd_calls_attempted=1)
        self.router.execute("layernorm", shim, stock, **self.meta)
        self.router.execute("unlisted", shim, stock, **self.meta)
        with self.assertRaisesRegex(RuntimeError, "boom"):
            self.router.execute("layernorm", shim, stock, **self.meta)
        snapshot = self.router.get_stats()
        snapshot["hits"] = 999
        self.assertStats(
            attempts=3,
            hits=1,
            fallbacks=2,
            errors=1,
            esimd_calls_attempted=3,
            esimd_aborted_to_fallback=1,
        )
        self.router.reset_stats()
        self.assertStats()
        self.assertEqual(self.router.route("layernorm", **self.meta)["route"], "esimd")
        self.assertFallback("shape_outside_rule_limits", shape=(4, 100))
        self.assertStats()

    def test_any_complete_rule_matches_in_either_order(self):
        small_batch = KernelSpecRule("gemv", ("fp16",), max_m=2, max_n=128)
        short_row = KernelSpecRule("gemv", ("fp16",), max_m=8, max_n=32)
        for rules in ((small_batch, short_row), (short_row, small_batch)):
            router = KernelRouter(rules)
            for shape in ((2, 128), (8, 32)):
                with self.subTest(first=rules[0], shape=shape):
                    decision = router.route("gemv", **(self.meta | {"shape": shape}))
                    self.assertEqual(decision["route"], "esimd")
                    self.assertEqual(decision["reason"], "whitelisted")
                    self.assertTrue(decision["rule_matched"])
            # The two limits cannot be borrowed from different rules.
            self.assertFallback(
                "shape_outside_rule_limits", router=router, kernel="gemv", shape=(8, 128)
            )

    def test_stride_conflict_overrides_contiguous_flag(self):
        meta = self.meta | {"contiguous": True, "has_noncontig_strides": True}
        self.assertFallback("non_contiguous_input", **meta)
        shim = Mock(return_value=sentinel.tensor)
        stock = Mock(return_value=sentinel.stock)
        result = self.router.execute("layernorm", shim, stock, sentinel.x, **meta)
        self.assertIs(result, sentinel.stock)
        shim.assert_not_called()
        stock.assert_called_once_with(sentinel.x)
        self.assertStats(attempts=1, fallbacks=1, esimd_calls_attempted=0)

    def test_concurrent_execute_exact_counts_with_32_threads(self):
        workers, rounds = 32, 64
        in_flight = Barrier(workers, timeout=30)

        def hit():
            # All workers must be inside execute before any hit can return.
            in_flight.wait()
            return sentinel.tensor

        def abort():
            return None

        def stock():
            return sentinel.stock

        def run_worker():
            execute = self.router.execute
            for _ in range(rounds):
                self.assertIs(execute("layernorm", hit, stock, **self.meta), sentinel.tensor)
                self.assertIs(execute("layernorm", abort, stock, **self.meta), sentinel.stock)
                self.assertIs(execute("unknown", abort, stock, **self.meta), sentinel.stock)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(run_worker) for _ in range(workers)]
            for future in futures:
                future.result()

        per_path = workers * rounds
        self.assertStats(
            attempts=3 * per_path,
            hits=per_path,
            fallbacks=2 * per_path,
            esimd_calls_attempted=2 * per_path,
            esimd_aborted_to_fallback=per_path,
        )

    def test_mismatch_priority_for_every_combination_of_failures(self):
        disabled = KernelRouter([self.rule], env={"USE_LAYERNORM": "off"})
        failures = (
            ("non_contiguous_input", {"has_noncontig_strides": True}),
            ("pointer_alignment_below_16b", {"aligned_16": False}),
            ("dtype_not_supported_by_rule", {"dtype": "float64"}),
            ("shape_outside_rule_limits", {"shape": (5, 129)}),
            ("rule_env_disabled", {"router": disabled}),
        )
        # combinations preserves the specified priority within each subset.
        for size in range(1, len(failures) + 1):
            for subset in combinations(failures, size):
                reasons = [reason for reason, _ in subset]
                with self.subTest(failures=reasons):
                    changes = {}
                    for _, override in subset:
                        changes.update(override)
                    self.assertFallback(reasons[0], **changes)

    def test_falsy_non_none_results_are_hits(self):
        stock = Mock(return_value=sentinel.stock)
        for count, value in enumerate((b"", [], 0, False), start=1):
            with self.subTest(value=value):
                shim = Mock(return_value=value)
                result = self.router.execute("layernorm", shim, stock, **self.meta)
                self.assertIs(result, value)
                shim.assert_called_once_with()
                stock.assert_not_called()
                self.assertStats(
                    attempts=count, hits=count, fallbacks=0, esimd_calls_attempted=count
                )


if __name__ == "__main__":
    unittest.main()
