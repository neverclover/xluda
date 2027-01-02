"""CPU-only regression tests for the occupancy reference model."""

import random
import unittest
from itertools import product

from tools.occupancy_curve_model import (
    max_active_blocks_per_sm,
    occupancy_max_potential_block_size,
    query_max_active_blocks,
    validate_device_caps,
)


KIB = 1024
CAPS = dict(
    max_threads_per_block=1024,
    max_threads_per_sm=1536,
    hw_slm_bytes=128 * KIB,
    default_dynamic_slm_cap_bytes=48 * KIB,
    optin_slm_bytes=96 * KIB,
    regs_per_sm=65536,
    regs_per_block_limit=32768,
    max_blocks_per_sm=16,
    warp_size=32,
    smem_allocation_granularity=256,
    reg_allocation_granularity=256,
)


def active(static=0, dynamic=0, threads=128, regs=0, *, optin=False, **caps):
    return max_active_blocks_per_sm(
        static, dynamic, threads, regs, use_optin_slm=optin, device_caps=CAPS | caps
    )


class DeviceCapsTests(unittest.TestCase):
    def test_required_fields_and_types(self):
        self.assertIsNone(validate_device_caps(CAPS))
        for name in CAPS:
            missing = CAPS.copy()
            del missing[name]
            with self.subTest(missing=name), self.assertRaises(ValueError):
                validate_device_caps(missing)
            for value in (True, 1.0, "1", None, -1):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    validate_device_caps(CAPS | {name: value})
        for invalid in (None, [], "device"):
            with self.assertRaises(ValueError):
                validate_device_caps(invalid)

    def test_zero_capacity_and_positive_limits(self):
        zero = dict(hw_slm_bytes=0, default_dynamic_slm_cap_bytes=0,
                    optin_slm_bytes=0, regs_per_sm=0)
        self.assertIsNone(validate_device_caps(CAPS | zero))
        for name in CAPS.keys() - zero.keys():
            with self.subTest(name=name), self.assertRaises(ValueError):
                validate_device_caps(CAPS | {name: 0})
        self.assertEqual(active(**zero)["num_blocks"], 12)
        self.assertEqual(active(dynamic=1, **zero)["num_blocks"], 0)

    def test_optin_covers_default_and_sm_count_is_positive(self):
        with self.assertRaises(ValueError):
            validate_device_caps(dict(CAPS, optin_slm_bytes=48 * KIB - 1))
        for count in (0, -1, 1.0, True):
            with self.subTest(count=count), self.assertRaises(ValueError):
                validate_device_caps(dict(CAPS, sm_count=count))


class ActiveBlocksTests(unittest.TestCase):
    def test_threads_limit_and_unused_resources(self):
        self.assertEqual(active(threads=512), {
            "num_blocks": 3, "limiting_factor": "threads",
            "by_threads": 3, "by_slm": 16, "by_regs": 16,
            "by_max_blocks": 16, "slm_budget_bytes": 48 * KIB,
        })

    def test_block_limit_and_exact_slm_bytes(self):
        self.assertEqual(active(dynamic=257, threads=32, regs=1), {
            "num_blocks": 16, "limiting_factor": "max_blocks_per_sm",
            "by_threads": 48, "by_slm": 191, "by_regs": 256,
            "by_max_blocks": 16, "slm_budget_bytes": 48 * KIB,
        })

    def test_slm_limit_and_default_dynamic_allowance(self):
        result = active(static=8 * KIB, dynamic=48 * KIB)
        self.assertEqual(result["slm_budget_bytes"], 56 * KIB)
        self.assertEqual(result["num_blocks"], 1)
        self.assertEqual(result["limiting_factor"], "slm")
        self.assertEqual(active(8 * KIB, 48 * KIB + 1)["by_slm"], 0)
        self.assertEqual(active(8 * KIB, 48 * KIB + 1, optin=True)["by_slm"], 1)
        self.assertEqual(active(dynamic=16 * KIB)["by_slm"], 3)
        self.assertEqual(active(dynamic=16 * KIB, optin=True)["by_slm"], 6)

    def test_total_slm_is_capped_even_with_large_static_allocation(self):
        for optin in (False, True):
            with self.subTest(optin=optin):
                full = active(60 * KIB, 36 * KIB, optin=optin)
                self.assertEqual(full["slm_budget_bytes"], 96 * KIB)
                self.assertEqual(full["num_blocks"], 1)
                self.assertEqual(active(60 * KIB, 36 * KIB + 1, optin=optin)["by_slm"], 0)
                self.assertEqual(active(96 * KIB, optin=optin)["num_blocks"], 1)
                excess = active(96 * KIB + 1, optin=optin)
                self.assertEqual(excess["slm_budget_bytes"], 0)
                self.assertEqual(excess["num_blocks"], 0)
                self.assertEqual(excess["limiting_factor"], "static_slm_exceeds")

    def test_warp_padding_then_one_register_rounding_per_block(self):
        # 33 threads need two warps (320 registers), 96 need three (480).
        # Both allocations round to 512 once per block.
        for threads in (33, 96):
            with self.subTest(threads=threads):
                result = active(threads=threads, regs=5, regs_per_sm=4096)
                self.assertEqual(result["by_regs"], 8)
                self.assertEqual(result["num_blocks"], 8)
                self.assertEqual(result["limiting_factor"], "regs")
        fine = active(threads=33, regs=5, regs_per_sm=4096,
                      reg_allocation_granularity=64)
        self.assertEqual(fine["by_regs"], 12)

    def test_register_limit_uses_aligned_value_and_can_be_disabled(self):
        over = active(threads=96, regs=5, regs_per_block_limit=511)
        self.assertEqual(over["by_regs"], 0)
        self.assertEqual(over["num_blocks"], 0)
        self.assertEqual(over["limiting_factor"], "regs_per_block_limit")
        self.assertEqual(active(threads=96, regs=5, regs_per_block_limit=512)["by_regs"], 128)
        disabled = active(threads=512, regs=1000, regs_per_sm=0)
        self.assertEqual(disabled["by_regs"], 16)
        self.assertEqual(disabled["num_blocks"], 3)

    def test_normal_ties_follow_factor_order(self):
        for threads, dynamic, regs, expected in (
            (96, 0, 0, "threads"),
            (32, 3072, 128, "slm"),
            (32, 1, 128, "regs"),
            (32, 1, 1, "max_blocks_per_sm"),
        ):
            with self.subTest(expected=expected):
                result = active(0, dynamic, threads, regs)
                self.assertEqual(result["num_blocks"], 16)
                self.assertEqual(result["limiting_factor"], expected)

    def test_special_failures_precede_normal_zero_limits(self):
        for static, regs, expected in (
            (96 * KIB + 1, 64, "static_slm_exceeds"),
            (0, 64, "regs_per_block_limit"),
            (0, 0, "threads_per_block"),
        ):
            with self.subTest(expected=expected):
                result = active(static, 97 * KIB, 1025, regs)
                self.assertEqual(result["num_blocks"], 0)
                self.assertEqual(result["limiting_factor"], expected)

    def test_invalid_integer_thread_counts_return_zero(self):
        for threads in (-1, 0, 1025):
            with self.subTest(threads=threads):
                result = active(threads=threads, regs=1)
                self.assertEqual(result["by_threads"], 0)
                self.assertEqual(result["num_blocks"], 0)
                self.assertEqual(result["limiting_factor"], "threads_per_block")

    def test_non_integer_and_negative_resource_inputs(self):
        for name in ("static", "dynamic", "threads", "regs"):
            for value in (True, 1.5, None, "32"):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    active(**{name: value})
        for name in ("static", "dynamic", "regs"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                active(**{name: -1})
        with self.assertRaises(ValueError):
            active(optin=1)


class QueryTests(unittest.TestCase):
    def test_invalid_block_size_is_a_call_error(self):
        for threads in (-1, 0, 1025):
            with self.subTest(threads=threads):
                self.assertEqual(query_max_active_blocks(0, threads, 0, 0, device_caps=CAPS), {
                    "num_blocks": 0, "error_code": 1, "limiting_factor": "invalid_block_size",
                })
        self.assertEqual(query_max_active_blocks(0, 1024, 0, 0, device_caps=CAPS), {
            "num_blocks": 1, "error_code": 0, "limiting_factor": "threads",
        })

    def test_exceeding_only_sm_thread_limit_is_success(self):
        caps = dict(CAPS, max_threads_per_sm=512)
        self.assertEqual(query_max_active_blocks(0, 513, 0, 0, device_caps=caps), {
            "num_blocks": 0, "error_code": 0, "limiting_factor": "threads_per_block",
        })

    def test_resource_exhaustion_is_success(self):
        for dynamic, static, regs, optin, factor in (
            (48 * KIB + 1, 0, 0, False, "slm"),
            (80 * KIB, 16 * KIB + 1, 0, True, "slm"),
            (0, 96 * KIB + 1, 0, True, "static_slm_exceeds"),
            (0, 0, 257, False, "regs_per_block_limit"),
        ):
            with self.subTest(dynamic=dynamic, static=static, regs=regs):
                result = query_max_active_blocks(
                    dynamic, 128, static, regs, use_optin_slm=optin, device_caps=CAPS
                )
                self.assertEqual(result, {
                    "num_blocks": 0, "error_code": 0, "limiting_factor": factor,
                })
        result = query_max_active_blocks(
            48 * KIB + 1, 128, 0, 0, use_optin_slm=True, device_caps=CAPS
        )
        self.assertEqual(result, {"num_blocks": 1, "error_code": 0, "limiting_factor": "slm"})

    def test_query_checks_inputs_before_reporting_invalid_size(self):
        with self.assertRaises(ValueError):
            query_max_active_blocks(0, 0, 0, 0, device_caps={})
        for value in (-1, True, 0.1, "0"):
            for args in ((value, 0, 0, 0), (0, 0, value, 0), (0, 0, 0, value)):
                with self.subTest(args=args), self.assertRaises(ValueError):
                    query_max_active_blocks(*args, device_caps=CAPS)
        with self.assertRaises(ValueError):
            query_max_active_blocks(0, False, 0, 0, device_caps=CAPS)


class PotentialBlockSizeTests(unittest.TestCase):
    def test_default_step_is_32_independent_of_warp_size(self):
        caps = dict(CAPS, warp_size=64, max_threads_per_block=255)
        self.assertEqual(occupancy_max_potential_block_size(0, 0, 0, device_caps=caps), {
            "min_grid_size": 16, "block_size": 96,
            "max_occupancy_threads": 1536, "candidates_evaluated": 7,
        })

    def test_maximum_resident_threads_and_sm_scaling(self):
        for count in (1, 7):
            with self.subTest(count=count):
                result = occupancy_max_potential_block_size(
                    0, 0, 0, candidate_blocks=[64, 128, 320],
                    device_caps=dict(CAPS, sm_count=count),
                )
                self.assertEqual(result, {
                    "min_grid_size": 12 * count, "block_size": 128,
                    "max_occupancy_threads": 1536, "candidates_evaluated": 3,
                })

    def test_tie_prefers_smaller_block_even_with_larger_grid(self):
        result = occupancy_max_potential_block_size(
            0, 0, 0, candidate_blocks=[64, 256, 512, 768], device_caps=CAPS
        )
        self.assertEqual(result["block_size"], 256)
        self.assertEqual(result["max_occupancy_threads"], 1536)
        self.assertEqual(result["min_grid_size"], 6)

    def test_callback_overrides_fixed_slm_and_records_every_call_in_order(self):
        invoked = []
        recorded = [7]

        def dynamic(b):
            invoked.append(b)
            return 0 if b == 128 else 48 * KIB

        candidates = [32, 96, 128, 384]
        result = occupancy_max_potential_block_size(
            0, 97 * KIB, 0, candidate_blocks=candidates, device_caps=CAPS,
            callback_calls=recorded, callback=dynamic,
        )
        self.assertEqual(invoked, candidates)
        self.assertEqual(recorded, [7] + invoked)
        self.assertEqual(result, {
            "min_grid_size": 12, "block_size": 128,
            "max_occupancy_threads": 1536, "candidates_evaluated": 4,
        })

    def test_all_zero_uses_first_candidate_and_no_callback_has_no_trace(self):
        calls = []
        result = occupancy_max_potential_block_size(
            0, 49 * KIB, 0, candidate_blocks=[17, 33, 60],
            device_caps=dict(CAPS, sm_count=8), callback_calls=calls,
        )
        self.assertEqual(result, {
            "min_grid_size": 0, "block_size": 17,
            "max_occupancy_threads": 0, "candidates_evaluated": 3,
        })
        self.assertEqual(calls, [])

    def test_candidate_validation_precedes_callbacks(self):
        for candidates in ([], [0], [-1], [1025], [True], [1.0], ["32"],
                           [32, 32], [32, 96, 64], (32, 64)):
            calls = []
            with self.subTest(candidates=candidates), self.assertRaises(ValueError):
                occupancy_max_potential_block_size(
                    0, 0, 0, candidate_blocks=candidates, device_caps=CAPS,
                    callback=lambda b: 0, callback_calls=calls,
                )
            self.assertEqual(calls, [])

    def test_invalid_dynamic_slm_from_callback(self):
        for value in (-1, False, 1.5, None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                occupancy_max_potential_block_size(
                    0, 0, 0, device_caps=CAPS, callback=lambda b: value
                )

    def test_brute_force_all_block_sizes_including_partial_warps(self):
        sizes = list(range(1, CAPS["max_threads_per_block"] + 1))
        for regs, optin in ((13, False), (43, True), (128, True)):
            with self.subTest(regs=regs, optin=optin):
                scores = {
                    b: b * active(2048, 32 * b + 7, b, regs, optin=optin)["num_blocks"]
                    for b in sizes
                }
                peak = max(scores.values())
                first = min(b for b in sizes if scores[b] == peak)
                result = occupancy_max_potential_block_size(
                    2048, 0, regs, device_caps=CAPS, use_optin_slm=optin,
                    candidate_blocks=sizes, callback=lambda b: 32 * b + 7,
                )
                self.assertEqual(result["max_occupancy_threads"], peak)
                self.assertEqual(result["block_size"], first)
                self.assertEqual(result["min_grid_size"], peak // first)
                self.assertEqual(result["candidates_evaluated"], len(sizes))

    def test_inputs_remain_unchanged(self):
        caps = CAPS.copy()
        candidates = [1, 31, 123, 1024]
        validate_device_caps(caps)
        max_active_blocks_per_sm(0, 0, 32, 1, use_optin_slm=False, device_caps=caps)
        query_max_active_blocks(20, 32, 64, 1, device_caps=caps)
        occupancy_max_potential_block_size(
            64, 20, 1, candidate_blocks=candidates, device_caps=caps
        )
        self.assertEqual(caps, CAPS)
        self.assertEqual(candidates, [1, 31, 123, 1024])


class OccupancyStressTests(unittest.TestCase):
    def test_random_device_limits_bound_residency(self):
        rng = random.Random(20270102)
        for case in range(1000):
            block_limit = rng.randint(1, 1024)
            hw_slm = rng.randint(0, 128 * KIB)
            optin_cap = rng.randint(0, hw_slm)
            default_cap = rng.randint(0, optin_cap)
            reg_limit = rng.randint(1, 65536)
            caps = dict(
                max_threads_per_block=block_limit,
                max_threads_per_sm=rng.randint(block_limit, 4096),
                hw_slm_bytes=hw_slm,
                default_dynamic_slm_cap_bytes=default_cap,
                optin_slm_bytes=optin_cap,
                regs_per_sm=rng.choice((0, rng.randint(reg_limit, 131072))),
                regs_per_block_limit=reg_limit,
                max_blocks_per_sm=rng.randint(1, 32),
                warp_size=rng.choice((8, 16, 32, 64)),
                smem_allocation_granularity=rng.choice((1, 128, 256)),
                reg_allocation_granularity=rng.choice((1, 64, 96, 256)),
                sm_count=rng.randint(1, 128),
            )
            threads = rng.randint(1, block_limit)
            static = rng.randint(0, optin_cap)
            dynamic = rng.randint(0, optin_cap)
            regs = rng.randint(0, 255)
            optin = rng.choice((False, True))
            with self.subTest(case=case, caps=caps, threads=threads, static=static,
                              dynamic=dynamic, regs=regs, optin=optin):
                result = max_active_blocks_per_sm(
                    static, dynamic, threads, regs, use_optin_slm=optin, device_caps=caps
                )
                n = result["num_blocks"]
                self.assertGreaterEqual(n, 0)
                self.assertEqual(result["by_max_blocks"], caps["max_blocks_per_sm"])
                self.assertEqual(n, min(
                    result["by_threads"], result["by_slm"], result["by_regs"],
                    caps["max_blocks_per_sm"],
                ))
                self.assertLessEqual(n * threads, caps["max_threads_per_sm"])
                self.assertLessEqual(n * (static + dynamic), optin_cap)
                if not optin:
                    self.assertLessEqual(n * (static + dynamic), static + default_cap)

    def test_exhaustive_small_devices_against_feasible_block_counts(self):
        sizes = list(range(1, 9))
        max_blocks = 4

        def dynamic(b):
            return b // 2

        for threads, slm, static, optin in product(
            range(1, 17), range(13), (0, 1, 3), (False, True)
        ):
            caps = dict(
                CAPS, max_threads_per_block=sizes[-1], max_threads_per_sm=threads,
                hw_slm_bytes=slm, optin_slm_bytes=slm, default_dynamic_slm_cap_bytes=slm // 2,
                regs_per_sm=0, max_blocks_per_sm=max_blocks, sm_count=3,
            )
            with self.subTest(threads=threads, slm=slm, static=static, optin=optin):
                # Enumerate placements directly. Zero blocks is always feasible.
                feasible = (
                    (n * b, -b, n)
                    for b in sizes
                    for n in range(max_blocks + 1)
                    if n * b <= threads
                    and n * (static + dynamic(b)) <= slm
                    and (optin or n * (static + dynamic(b)) <= static + slm // 2)
                )
                peak, negative_size, count = max(feasible)
                result = occupancy_max_potential_block_size(
                    static, 0, 0, candidate_blocks=sizes, use_optin_slm=optin,
                    device_caps=caps, callback=dynamic,
                )
                self.assertEqual(result["max_occupancy_threads"], peak)
                self.assertEqual(result["block_size"], -negative_size)
                self.assertEqual(result["min_grid_size"], 3 * count)
                self.assertEqual(result["candidates_evaluated"], len(sizes))

    def test_invalid_later_callback_result_stops_search(self):
        for bad in (-1, -4096, True, 1.0, "0", None):
            with self.subTest(bad=bad):
                calls = []
                with self.assertRaises(ValueError):
                    occupancy_max_potential_block_size(
                        0, 0, 0, device_caps=CAPS, candidate_blocks=[96, 128, 256],
                        callback=lambda b: bad if b == 128 else 0, callback_calls=calls,
                    )
                self.assertEqual(calls, [96, 128])

    def test_invalid_candidate_lists_on_small_device(self):
        caps = dict(CAPS, max_threads_per_block=7)
        for sizes in ([1, 7, 6], [1, 6, 6], [0, 7], [True, 2, 7], [1, False], [1, 7, 8]):
            with self.subTest(sizes=sizes):
                original = sizes.copy()
                with self.assertRaises(ValueError):
                    occupancy_max_potential_block_size(
                        0, 0, 0, candidate_blocks=sizes, device_caps=caps, callback=self.fail
                    )
                self.assertEqual(sizes, original)

    def test_callback_cannot_mix_device_limits_during_search(self):
        caps = dict(CAPS, max_threads_per_sm=1024, sm_count=2)

        def dynamic(b):
            if b == 64:
                # Simulate a refresh of the caller's shared device information.
                caps.update(max_threads_per_sm=256, sm_count=5)
            return 0

        result = occupancy_max_potential_block_size(
            0, 0, 0, device_caps=caps, candidate_blocks=[32, 64, 128], callback=dynamic
        )
        self.assertEqual(result, {
            "block_size": 64, "max_occupancy_threads": 1024,
            "min_grid_size": 32, "candidates_evaluated": 3,
        })


if __name__ == "__main__":
    unittest.main()
