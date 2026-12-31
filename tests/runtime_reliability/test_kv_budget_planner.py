"""CPU-only checks for exact KV sizes, page admission and dtype selection."""

import importlib.util
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "tools/kv_budget_planner.py"
spec = importlib.util.spec_from_file_location("runtime_reliability_kv_budget_planner", TARGET)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)

GIB = 1024**3
MODEL = dict(num_layers=32, num_kv_heads=8, head_dim=128)
UNIT = dict(num_layers=1, num_kv_heads=1, head_dim=1)
NO_FIXED_COST = dict(**UNIT, weights_bytes=0, activation_reserve_bytes=0, runtime_reserve_bytes=0)


class CacheSizeTests(unittest.TestCase):
    def test_payload_bytes(self):
        self.assertEqual(
            mod.DTYPE_BYTES,
            {"fp32": 4, "fp16": 2, "bf16": 2, "int8": 1, "fp8": 1, "int4": 0.5},
        )
        self.assertEqual(
            mod.kv_cache_bytes(**MODEL, total_tokens=1024), 2 * 32 * 8 * 128 * 1024 * 2
        )
        # Each of K and V contains three elements. Their six nibbles fill three bytes.
        for dtype, expected in (
            ("fp32", 24), ("fp16", 12), ("bf16", 12), ("int8", 6), ("fp8", 6), ("int4", 3)
        ):
            with self.subTest(dtype=dtype):
                size = mod.kv_cache_bytes(**UNIT, total_tokens=3, dtype=dtype)
                self.assertIs(type(size), int)
                self.assertEqual(size, expected)
                self.assertEqual(mod.kv_cache_bytes(**UNIT, total_tokens=0, dtype=dtype), 0)

    def test_int4_beyond_float_precision(self):
        length = 2**60 + 1
        self.assertEqual(mod.kv_cache_bytes(**UNIT, total_tokens=length, dtype="int4"), length)
        pool = mod.paged_pool_bytes(
            **UNIT, num_pages=3, block_size=length, dtype="int4", include_scale_overhead=True
        )
        self.assertEqual(pool["kv_bytes"], 3 * length)
        self.assertEqual(pool["scale_overhead_bytes"], 3 * 2 * (2**56 + 1))

    def test_padded_pool_and_partial_scale_groups_per_page(self):
        # Each 17-token page has 34 elements and needs two FP16 scales.
        for dtype, payload in (("int8", 102), ("int4", 51)):
            with self.subTest(dtype=dtype):
                args = dict(**UNIT, num_pages=3, block_size=17, dtype=dtype)
                raw = mod.paged_pool_bytes(**args)
                self.assertEqual(raw["scale_overhead_bytes"], 0)
                self.assertEqual(raw["total_bytes"], payload)
                self.assertEqual(
                    mod.paged_pool_bytes(**args, include_scale_overhead=True),
                    {
                        "num_pages": 3,
                        "block_size": 17,
                        "padded_tokens_capacity": 51,
                        "kv_bytes": payload,
                        "scale_overhead_bytes": 12,
                        "total_bytes": payload + 12,
                    },
                )
                # Groups of 8 need five scales on each page.
                custom = mod.paged_pool_bytes(
                    **args, include_scale_overhead=True, scale_group_size=8
                )
                self.assertEqual(custom["scale_overhead_bytes"], 30)
                self.assertEqual(custom["total_bytes"], payload + 30)

    def test_zero_pages_and_formats_without_scales(self):
        for dtype in ("fp32", "fp16", "bf16", "fp8"):
            with self.subTest(dtype=dtype):
                pool = mod.paged_pool_bytes(
                    **UNIT, num_pages=2, block_size=16, dtype=dtype, include_scale_overhead=True
                )
                self.assertEqual(pool["scale_overhead_bytes"], 0)
                self.assertEqual(pool["total_bytes"], 64 * mod.DTYPE_BYTES[dtype])
        empty = mod.paged_pool_bytes(
            **UNIT, num_pages=0, block_size=16, dtype="int8", include_scale_overhead=True
        )
        for field in ("padded_tokens_capacity", "kv_bytes", "scale_overhead_bytes", "total_bytes"):
            self.assertEqual(empty[field], 0)


class ContextBudgetTests(unittest.TestCase):
    def test_one_byte_below_whole_page_boundaries(self):
        # One bf16 page takes 2 * 16 * 2 = 64 bytes after 10 + 20 + 30 fixed bytes.
        for budget, pages in ((63, 0), (4 * 64 - 1, 3), (4 * 64, 4), (5 * 64 - 1, 4)):
            with self.subTest(budget=budget):
                plan = mod.plan_context_budget(
                    **UNIT,
                    weights_bytes=10,
                    activation_reserve_bytes=20,
                    runtime_reserve_bytes=30,
                    vram_total_bytes=60 + budget,
                )
                self.assertEqual(plan["kv_budget_bytes"], budget)
                self.assertEqual(plan["bytes_per_page"], 64)
                self.assertEqual(plan["max_pages"], pages)
                self.assertEqual(plan["max_tokens"], pages * 16)
                self.assertEqual(plan["total_vram_accounted_bytes"], 60 + pages * 64)
                self.assertIsNone(plan["sequence_admission"])

    def test_quantized_page_boundary_includes_scales(self):
        for dtype, page_bytes in (("int8", 34 + 4), ("int4", 17 + 4)):
            with self.subTest(dtype=dtype):
                plan = mod.plan_context_budget(
                    **NO_FIXED_COST,
                    vram_total_bytes=3 * page_bytes - 1,
                    dtype=dtype,
                    block_size=17,
                )
                self.assertEqual(plan["bytes_per_page"], page_bytes)
                self.assertEqual(plan["max_pages"], 2)
                self.assertEqual(plan["max_tokens"], 34)
                self.assertEqual(plan["total_vram_accounted_bytes"], 2 * page_bytes)

    def test_fragmentation_leaves_one_unusable_page(self):
        plan = mod.plan_context_budget(
            **NO_FIXED_COST, vram_total_bytes=4 * 64, target_batch_tokens=[17, 1, 31]
        )
        self.assertEqual(plan["max_tokens"], 64)
        self.assertEqual(plan["total_vram_accounted_bytes"], 256)
        self.assertEqual(
            plan["sequence_admission"],
            {
                "served_sequences": 2,
                "dropped_sequences": 1,
                "total_pages_used": 3,
                "remaining_pages": 1,
                "total_tokens_served": 18,
            },
        )

    def test_admission_stops_at_first_rejection(self):
        plan = mod.plan_context_budget(
            **NO_FIXED_COST, vram_total_bytes=128, target_batch_tokens=[0, 16, 17, 1]
        )
        admission = plan["sequence_admission"]
        self.assertEqual(admission["served_sequences"], 2)
        self.assertEqual(admission["dropped_sequences"], 2)
        self.assertEqual(admission["remaining_pages"], 1)
        self.assertEqual(admission["total_tokens_served"], 16)

    def test_empty_batch_and_exhausted_pool(self):
        for lengths, served, remaining in (([], 0, 1), ([16, 0, 1], 1, 0)):
            with self.subTest(lengths=lengths):
                plan = mod.plan_context_budget(
                    **NO_FIXED_COST, vram_total_bytes=64, target_batch_tokens=lengths
                )
                admission = plan["sequence_admission"]
                self.assertEqual(admission["served_sequences"], served)
                self.assertEqual(admission["dropped_sequences"], len(lengths) - served)
                self.assertEqual(admission["remaining_pages"], remaining)

    def test_fixed_costs_exhaust_or_exceed_physical_memory(self):
        for weights in (15 * GIB, 15 * GIB + 1, 24 * GIB):
            with self.subTest(weights=weights):
                plan = mod.plan_context_budget(
                    **MODEL, weights_bytes=weights, target_batch_tokens=[1]
                )
                self.assertEqual(plan["weights_bytes"], weights)
                self.assertEqual(plan["kv_budget_bytes"], 0)
                self.assertEqual(plan["max_pages"], 0)
                self.assertEqual(plan["max_tokens"], 0)
                self.assertIs(plan["fits_single_128k"], False)
                self.assertEqual(plan["sequence_admission"]["dropped_sequences"], 1)
                self.assertEqual(plan["total_vram_accounted_bytes"], 16 * GIB)

    def test_exact_128k_threshold(self):
        for vram, fits in ((131072 * 4 - 1, False), (131072 * 4, True)):
            with self.subTest(vram=vram):
                plan = mod.plan_context_budget(**NO_FIXED_COST, vram_total_bytes=vram)
                self.assertIs(plan["fits_single_128k"], fits)


class RecommendationTests(unittest.TestCase):
    def test_default_and_precision_transitions(self):
        result = mod.compare_kv_dtypes(**MODEL, weights_bytes=8 * GIB)
        self.assertEqual(result["recommendations"], ["bf16"])
        self.assertIn("bf16", result["recommendation_policy"])
        self.assertEqual(
            {dtype: plan["max_tokens"] for dtype, plan in result["options"].items()},
            {"bf16": 57344, "fp16": 57344, "int8": 107936, "int4": 203888},
        )
        # The model has 2**20 elements per page and 7 GiB left after fixed costs.
        self.assertEqual(result["options"]["int8"]["bytes_per_page"], 1048576 + 65536)
        self.assertEqual(result["options"]["int4"]["bytes_per_page"], 524288 + 65536)
        for target, expected in (
            (32768, "bf16"), (57344, "bf16"), (57345, "int8"),
            (107936, "int8"), (107937, "int4"), (203888, "int4"),
        ):
            with self.subTest(target=target):
                result = mod.compare_kv_dtypes(
                    **MODEL, weights_bytes=8 * GIB, min_tokens_target=target
                )
                self.assertEqual(result["recommendations"], [expected])
                self.assertEqual(result["warnings"], [])

    def test_unreachable_target_and_zero_capacity_tie(self):
        for weights, expected in ((8 * GIB, "int4"), (24 * GIB, "bf16")):
            with self.subTest(weights=weights):
                result = mod.compare_kv_dtypes(
                    **MODEL, weights_bytes=weights, min_tokens_target=10**9
                )
                self.assertEqual(result["recommendations"], [expected])
                self.assertIn(
                    "target_context_exceeds_capacity_best_effort_largest_cache", result["warnings"]
                )
                capacities = [option["max_tokens"] for option in result["options"].values()]
                self.assertEqual(result["options"][expected]["max_tokens"], max(capacities))
                self.assertLess(max(capacities), 10**9)

    def test_seeded_vram_and_page_invariants(self):
        rng = random.Random(770)
        for case in range(100):
            weights = rng.randint(4 * GIB, 24 * GIB)
            block = rng.choice((1, 8, 16, 32, 64))
            target = rng.randint(1024, 256 * 1024)
            result = mod.compare_kv_dtypes(
                num_layers=rng.randint(16, 80),
                num_kv_heads=rng.randint(1, 32),
                head_dim=rng.choice((64, 128)),
                weights_bytes=weights,
                block_size=block,
                min_tokens_target=target,
            )
            options = result["options"]
            selected = options[result["recommendations"][0]]
            largest = max(plan["max_tokens"] for plan in options.values())
            self.assertGreaterEqual(selected["max_tokens"], min(target, largest))
            self.assertEqual(bool(result["warnings"]), largest < target)
            for dtype, plan in options.items():
                with self.subTest(case=case, dtype=dtype):
                    self.assertEqual(plan["dtype"], dtype)
                    self.assertEqual(plan["block_size"], block)
                    self.assertEqual(plan["max_tokens"], plan["max_pages"] * block)
                    self.assertLessEqual(plan["total_vram_accounted_bytes"], 16 * GIB)
                    used = plan["max_pages"] * plan["bytes_per_page"]
                    budget = max(0, 15 * GIB - weights)
                    self.assertLessEqual(used, budget)
                    self.assertGreater(used + plan["bytes_per_page"], budget)
                    self.assertEqual(
                        plan["total_vram_accounted_bytes"], min(weights + GIB, 16 * GIB) + used
                    )


class ValidationTests(unittest.TestCase):
    def check_integer_fields(self, function, base, *, positive, nonnegative):
        for field in (*positive, *nonnegative):
            invalid = [-1, True, False, 1.5, "1"]
            if field in positive:
                invalid.append(0)
            for value in invalid:
                with self.subTest(field=field, value=value):
                    with self.assertRaisesRegex(ValueError, field):
                        function(**{**base, field: value})

    def test_dimensions_and_counts(self):
        self.check_integer_fields(
            mod.kv_cache_bytes,
            dict(**UNIT, total_tokens=1),
            positive=tuple(UNIT),
            nonnegative=("total_tokens",),
        )

    def test_pool_arguments(self):
        base = dict(**UNIT, num_pages=1, block_size=16)
        self.check_integer_fields(
            mod.paged_pool_bytes,
            base,
            positive=(*UNIT, "block_size", "scale_group_size"),
            nonnegative=("num_pages",),
        )
        with self.assertRaisesRegex(ValueError, "include_scale_overhead"):
            mod.paged_pool_bytes(**base, include_scale_overhead=1)

    def test_invalid_dtype(self):
        for dtype in ("fp64", "", None, []):
            with self.subTest(dtype=dtype):
                with self.assertRaisesRegex(ValueError, "dtype"):
                    mod.kv_cache_bytes(**UNIT, total_tokens=0, dtype=dtype)
                with self.assertRaisesRegex(ValueError, "dtype"):
                    mod.plan_context_budget(**NO_FIXED_COST, dtype=dtype)

    def test_budget_arguments_and_target(self):
        self.check_integer_fields(
            mod.compare_kv_dtypes,
            NO_FIXED_COST,
            positive=(*UNIT, "block_size"),
            nonnegative=(
                "weights_bytes",
                "activation_reserve_bytes",
                "runtime_reserve_bytes",
                "vram_total_bytes",
                "min_tokens_target",
            ),
        )

    def test_invalid_batch_including_unserved_tail(self):
        for lengths in ((1, 2), "16", [True], [1.5], [1024, -1], [16, False]):
            with self.subTest(lengths=lengths):
                with self.assertRaisesRegex(ValueError, "target_batch_tokens"):
                    mod.plan_context_budget(
                        **NO_FIXED_COST, vram_total_bytes=64, target_batch_tokens=lengths
                    )


class BudgetBoundaryTests(unittest.TestCase):
    def test_scale_group_size_64_exact_and_partial_groups(self):
        # Three pages of 64 or 66 elements each. Each page starts a new group.
        for block, default_cost, custom_cost in ((32, 12, 6), (33, 18, 12)):
            for dtype, bytes_per_token in (("int4", 1), ("int8", 2)):
                with self.subTest(block=block, dtype=dtype):
                    args = dict(
                        **UNIT,
                        num_pages=3,
                        block_size=block,
                        dtype=dtype,
                        include_scale_overhead=True,
                    )
                    default = mod.paged_pool_bytes(**args)
                    custom = mod.paged_pool_bytes(**args, scale_group_size=64)
                    self.assertEqual(default["scale_overhead_bytes"], default_cost)
                    self.assertEqual(custom["scale_overhead_bytes"], custom_cost)
                    self.assertEqual(custom["kv_bytes"], default["kv_bytes"])
                    self.assertEqual(
                        custom["total_bytes"], 3 * block * bytes_per_token + custom_cost
                    )

    def test_zero_pages_preserve_block_size_without_allocating_storage(self):
        for dtype in mod.DTYPE_BYTES:
            with self.subTest(dtype=dtype):
                pool = mod.paged_pool_bytes(
                    **MODEL, num_pages=0, block_size=17, dtype=dtype, include_scale_overhead=True
                )
                self.assertEqual(
                    pool,
                    {
                        "num_pages": 0,
                        "block_size": 17,
                        "padded_tokens_capacity": 0,
                        "kv_bytes": 0,
                        "scale_overhead_bytes": 0,
                        "total_bytes": 0,
                    },
                )

    def test_empty_batch_leaves_every_page_available(self):
        for pages in (0, 4):
            with self.subTest(pages=pages):
                plan = mod.plan_context_budget(
                    **NO_FIXED_COST, vram_total_bytes=pages * 64, target_batch_tokens=[]
                )
                self.assertEqual(plan["max_pages"], pages)
                self.assertEqual(
                    plan["sequence_admission"],
                    {
                        "served_sequences": 0,
                        "dropped_sequences": 0,
                        "total_pages_used": 0,
                        "remaining_pages": pages,
                        "total_tokens_served": 0,
                    },
                )

    def test_capacity_is_monotone_when_weights_drop_by_one_gib(self):
        # Large pages also exercise steps where an extra GiB buys no new page.
        for dtype in mod.DTYPE_BYTES:
            for block in (16, 17, 16384):
                with self.subTest(dtype=dtype, block=block):
                    args = dict(**MODEL, dtype=dtype, block_size=block)
                    previous = mod.plan_context_budget(**args, weights_bytes=24 * GIB)
                    self.assertEqual(previous["max_tokens"], 0)
                    for gib in range(23, -1, -1):
                        current = mod.plan_context_budget(**args, weights_bytes=gib * GIB)
                        self.assertGreaterEqual(
                            current["max_tokens"], previous["max_tokens"],
                            f"weights decreased from {gib + 1} GiB to {gib} GiB",
                        )
                        previous = current
                    self.assertGreater(previous["max_tokens"], 0)

    def test_equal_fp16_and_bf16_capacity_prefers_bf16(self):
        for block in (1, 16, 33):
            # Both 16-bit formats fit exactly three pages plus one spare byte.
            for target in (0, 1, 3 * block):
                with self.subTest(block=block, target=target):
                    result = mod.compare_kv_dtypes(
                        **NO_FIXED_COST,
                        vram_total_bytes=3 * block * 4 + 1,
                        block_size=block,
                        min_tokens_target=target,
                    )
                    bf16 = result["options"]["bf16"]
                    fp16 = result["options"]["fp16"]
                    self.assertEqual(bf16["bytes_per_page"], fp16["bytes_per_page"])
                    self.assertEqual(bf16["max_tokens"], fp16["max_tokens"])
                    self.assertEqual(bf16["max_tokens"], 3 * block)
                    self.assertEqual(result["recommendations"], ["bf16"])
                    self.assertEqual(result["warnings"], [])


if __name__ == "__main__":
    unittest.main()
