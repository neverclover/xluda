"""CPU checks for bottom-right masks, exact page membership and safe skips."""

import importlib.util
import json
import random
import sys
import unittest
from itertools import product
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "window_block_skip_plan", ROOT / "tools" / "window_block_skip_plan.py"
)
planner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(planner)


def _matrix(q_len, kv_len, *, causal=True, window_left=None, leftpad=0):
    return [
        planner.reference_mask_row(
            q_pos, q_len, kv_len,
            causal=causal, window_left=window_left, leftpad=leftpad,
        )
        for q_pos in range(q_len)
    ]


def _small_cases():
    for q_len, kv_len in product(range(11), range(13)):
        for leftpad, causal, window_left, block_m, block_n in product(
            range(min(kv_len, 4) + 1), (True, False), (None, -1, 0, 1, 3),
            (1, 3, 4), (1, 2, 5),
        ):
            yield q_len, kv_len, leftpad, causal, window_left, block_m, block_n


class WindowBlockSkipTests(unittest.TestCase):
    def _check_case(self, q_len, kv_len, leftpad, causal, window_left, block_m, block_n):
        seq = dict(q_len=q_len, kv_len=kv_len, leftpad=leftpad,
                   causal=causal, window_left=window_left)
        matrix = _matrix(**seq)
        # Check the row oracle independently using the cache shim's signed distance.
        for q_pos, row in enumerate(matrix):
            expected = []
            for col in range(kv_len):
                diff = col - (kv_len - q_len + q_pos)
                visible = col >= leftpad
                if causal:
                    visible &= diff <= 0
                if window_left is not None and window_left >= 0:
                    visible &= diff >= -window_left
                expected.append(visible)
            self.assertEqual(row, expected)
            self.assertTrue(all(type(entry) is bool for entry in row))

        plan = planner.plan_window_blocks(**seq, block_m=block_m, block_n=block_n)
        starts = range(0, q_len, block_m)
        self.assertEqual(
            {name: value for name, value in plan.items() if name != "blocks"},
            dict(**seq, block_m=block_m, block_n=block_n, num_q_blocks=len(starts),
                 num_kv_blocks=len(range(0, kv_len, block_n))),
        )
        self.assertEqual(len(plan["blocks"]), len(starts))
        for idx, q_start in enumerate(starts):
            block = plan["blocks"][idx]
            rows = matrix[q_start:q_start + block_m]
            # Map every True cell to its page, independently of the planner's ranges.
            brute_active = sorted({
                col // block_n
                for row in rows
                for col, visible in enumerate(row)
                if visible
            })
            self.assertEqual(block["m_block"], idx)
            self.assertEqual(block["q_start"], q_start)
            self.assertEqual(block["q_end"], q_start + len(rows))
            self.assertEqual(block["active_kv_blocks"], brute_active)
            start = block["n_block_start"]
            end = block["n_block_end"]
            if brute_active:
                self.assertEqual(start, brute_active[0])
                self.assertEqual(end, brute_active[-1] + 1)
                for row in rows:
                    self.assertFalse(any(row[:start * block_n]))
                    self.assertFalse(any(row[end * block_n:]))
            else:
                self.assertIsNone(start)
                self.assertIsNone(end)
                self.assertFalse(any(any(row) for row in rows))

    def test_small_grid_against_full_boolean_matrices(self):
        cases = list(_small_cases())
        self.assertEqual(len(cases), 54450)
        checked = 0
        for case in random.Random(2718).sample(cases, 3000):
            with self.subTest(case=case):
                self._check_case(*case)
                checked += 1
        self.assertGreaterEqual(checked, 2000)

    def test_square_causal_blocks(self):
        plan = planner.plan_window_blocks(
            q_len=4, kv_len=4, block_m=2, block_n=2, causal=True,
        )
        self.assertEqual(plan["blocks"], [
            dict(m_block=0, q_start=0, q_end=2, n_block_start=0, n_block_end=1,
                 active_kv_blocks=[0]),
            dict(m_block=1, q_start=2, q_end=4, n_block_start=0, n_block_end=2,
                 active_kv_blocks=[0, 1]),
        ])

    def test_bottom_right_offset_is_four(self):
        self.assertEqual(_matrix(2, 6), [
            [True, True, True, True, True, False],
            [True, True, True, True, True, True],
        ])
        plan = planner.plan_window_blocks(
            q_len=2, kv_len=6, block_m=1, block_n=1, causal=True,
        )
        self.assertEqual([b["n_block_end"] for b in plan["blocks"]], [5, 6])

    def test_causal_zero_window_with_left_padding(self):
        self.assertEqual(_matrix(2, 6, leftpad=2, window_left=0), [
            [False, False, False, False, True, False],
            [False, False, False, False, False, True],
        ])

    def test_causal_one_window_includes_previous_slot(self):
        self.assertEqual(_matrix(4, 4, window_left=1), [
            [True, False, False, False],
            [True, True, False, False],
            [False, True, True, False],
            [False, False, True, True],
        ])

    def test_noncausal_zero_window_keeps_future_slots(self):
        self.assertEqual(_matrix(3, 4, causal=False, window_left=0), [
            [False, True, True, True],
            [False, False, True, True],
            [False, False, False, True],
        ])

    def test_negative_window_disables_left_bound(self):
        for causal in (True, False):
            self.assertEqual(
                _matrix(3, 7, causal=causal, window_left=-9, leftpad=1),
                _matrix(3, 7, causal=causal, window_left=None, leftpad=1),
            )

    def test_negative_offset_can_mask_entire_leading_query_block(self):
        plan = planner.plan_window_blocks(
            q_len=5, kv_len=3, block_m=2, block_n=2, causal=True,
        )
        first, middle, last = plan["blocks"]
        self.assertEqual(first["active_kv_blocks"], [])
        self.assertIsNone(first["n_block_start"])
        self.assertIsNone(first["n_block_end"])
        self.assertEqual(middle["active_kv_blocks"], [0])
        self.assertEqual(last["active_kv_blocks"], [0, 1])

    def test_padding_does_not_renumber_partial_pages(self):
        self.assertEqual(_matrix(1, 7, leftpad=3), [
            [False, False, False, True, True, True, True],
        ])
        plan = planner.plan_window_blocks(
            q_len=1, kv_len=7, block_m=3, block_n=2, causal=True, leftpad=3,
        )
        self.assertEqual(plan["blocks"][0]["active_kv_blocks"], [1, 2, 3])

    def test_all_padding_skips_every_page(self):
        for causal in (True, False):
            plan = planner.plan_window_blocks(
                q_len=5, kv_len=6, block_m=2, block_n=4, causal=causal, leftpad=6,
            )
            self.assertEqual(len(plan["blocks"]), 3)
            self.assertEqual(plan["num_kv_blocks"], 2)
            for block in plan["blocks"]:
                self.assertEqual(block["active_kv_blocks"], [])
                self.assertIsNone(block["n_block_start"])
                self.assertIsNone(block["n_block_end"])

    def test_empty_queries_keep_kv_count(self):
        plan = planner.plan_window_blocks(
            q_len=0, kv_len=7, block_m=2, block_n=3, causal=True,
        )
        self.assertEqual(plan["num_q_blocks"], 0)
        self.assertEqual(plan["num_kv_blocks"], 3)
        self.assertEqual(plan["blocks"], [])

    def test_empty_kv_keeps_query_blocks(self):
        self.assertEqual(_matrix(3, 0), [[], [], []])
        self._check_case(3, 0, 0, False, 1, 2, 3)
        self._check_case(0, 0, 0, True, None, 2, 3)

    def test_bad_sequence_fields_rejected_by_both_apis(self):
        defaults = dict(q_len=2, kv_len=4, causal=True, window_left=None, leftpad=0)
        for name, invalid in {
            "q_len": (-1, True, 2.0),
            "kv_len": (-1, False, 4.0),
            "leftpad": (-1, 5, True, 1.0),
            "causal": (0, 1, None),
            "window_left": (True, False, 1.5, "1"),
        }.items():
            for value in invalid:
                with self.subTest(field=name, value=value):
                    seq = defaults | {name: value}
                    with self.assertRaises(ValueError):
                        planner.reference_mask_row(0, **seq)
                    with self.assertRaises(ValueError):
                        planner.plan_window_blocks(**seq, block_m=2, block_n=2)

    def test_query_position_must_index_an_existing_row(self):
        for q_pos, q_len in [(-1, 2), (2, 2), (0, 0), (True, 2), (0.5, 2)]:
            with self.subTest(q_pos=q_pos, q_len=q_len), self.assertRaises(ValueError):
                planner.reference_mask_row(
                    q_pos, q_len, 4, causal=True, window_left=None, leftpad=0,
                )

    def test_invalid_block_sizes_even_for_empty_inputs(self):
        for name in ("block_m", "block_n"):
            for value in (0, -1, True, 1.5):
                with self.subTest(field=name, value=value):
                    sizes = dict(block_m=2, block_n=3) | {name: value}
                    with self.assertRaises(ValueError):
                        planner.plan_window_blocks(q_len=0, kv_len=0, causal=False, **sizes)
                    with self.assertRaises(ValueError):
                        planner.plan_batch_varlen([], **sizes)

    def test_batch_order_defaults_and_overrides(self):
        specs = [
            dict(q_len=3, kv_len=7),
            dict(q_len=0, kv_len=2, leftpad=1),
            dict(q_len=4, kv_len=5, causal=False, window_left=0, leftpad=2),
        ]
        sizes = dict(block_m=3, block_n=2)
        self.assertEqual(planner.plan_batch_varlen(specs, **sizes), [
            planner.plan_window_blocks(
                q_len=3, kv_len=7, causal=True, window_left=None, leftpad=0, **sizes,
            ),
            planner.plan_window_blocks(q_len=0, kv_len=2, causal=True, leftpad=1, **sizes),
            planner.plan_window_blocks(**specs[2], **sizes),
        ])
        self.assertEqual(planner.plan_batch_varlen([], **sizes), [])

    def test_malformed_batches(self):
        for specs in (None, {}, (), [1], [{}], [{"q_len": 1}], [{"kv_len": 1}],
                      [{"q_len": 1, "kv_len": 1, "causal": 1}]):
            with self.subTest(specs=specs), self.assertRaises(ValueError):
                planner.plan_batch_varlen(specs, block_m=1, block_n=2)

    def test_zero_window_positive_delta(self):
        # The first aligned column is 4. Padding it must not shift later rows.
        for pad, targets in [(0, [4, 5, 6, 7, 8]), (5, [None, 5, 6, 7, 8])]:
            with self.subTest(leftpad=pad):
                self.assertEqual(
                    _matrix(5, 9, window_left=0, leftpad=pad),
                    [[col == target for col in range(9)] for target in targets],
                )
                self._check_case(5, 9, pad, True, 0, 2, 3)

    def test_zero_window_negative_delta(self):
        # Four diagonals fall before slot zero, then padding hides two more.
        for pad, targets in [(0, [None] * 4 + [0, 1, 2, 3, 4]), (2, [None] * 6 + [2, 3, 4])]:
            with self.subTest(leftpad=pad):
                self.assertEqual(
                    _matrix(9, 5, window_left=0, leftpad=pad),
                    [[col == target for col in range(5)] for target in targets],
                )
                self._check_case(9, 5, pad, True, 0, 2, 3)

    def test_random_non_power_of_two_blocks(self):
        rng = random.Random(7313)
        for trial in range(100):
            q_len = rng.randint(1, 100)
            kv_len = rng.randint(1, 160)
            pad = rng.randint(0, kv_len)
            causal = rng.choice((True, False))
            window = rng.choice((None, -1, 0, 1, 12, 13, 14, 39))
            with self.subTest(trial=trial, q=q_len, kv=kv_len, pad=pad,
                              causal=causal, window=window):
                self._check_case(q_len, kv_len, pad, causal, window, 7, 13)

    def test_large_causal_windows_against_independent_scan(self):
        q_len, kv_len = 2048, 8192
        block_m = block_n = 64
        num_q_blocks = q_len // block_m
        num_kv_blocks = kv_len // block_n
        rng = random.Random(2048)
        checked = 0
        # One plan has only 32 query blocks. Cover all of them, then sample
        # 18 distinct blocks with a different window and padding boundary.
        for pad, window, count in [(6001, 255, 32), (6151, 65, 18)]:
            plan = planner.plan_window_blocks(
                q_len=q_len, kv_len=kv_len, block_m=block_m, block_n=block_n,
                causal=True, window_left=window, leftpad=pad,
            )
            self.assertEqual(len(plan["blocks"]), num_q_blocks)
            self.assertEqual(plan["num_kv_blocks"], num_kv_blocks)
            previous_width = 0
            for idx in sorted(rng.sample(range(num_q_blocks), count)):
                with self.subTest(pad=pad, window=window, m_block=idx):
                    hits = [False] * num_kv_blocks
                    # Align by distance from the last row and scan every slot.
                    # Neither the planner's row mask nor its bounds enter this scan.
                    for q in range(idx * block_m, (idx + 1) * block_m):
                        aligned = (kv_len - 1) - (q_len - 1 - q)
                        for col in range(kv_len):
                            if col >= pad and 0 <= aligned - col <= window:
                                hits[col // block_n] = True

                    brute_active = [page for page, hit in enumerate(hits) if hit]
                    block = plan["blocks"][idx]
                    self.assertTrue(brute_active)
                    self.assertEqual(block["active_kv_blocks"], brute_active)
                    start, end = block["n_block_start"], block["n_block_end"]
                    self.assertEqual((start, end), (brute_active[0], brute_active[-1] + 1))
                    self.assertTrue(hits[start] and hits[end - 1])
                    self.assertFalse(any(hits[:start]))
                    self.assertFalse(any(hits[end:]))
                    # Each step moves a full page. Left padding only clips early windows.
                    self.assertGreaterEqual(end - start, previous_width)
                    previous_width = end - start
                    checked += 1
        self.assertEqual(checked, 50)

    def test_mixed_batch_windows_and_left_padding(self):
        specs = [
            dict(q_len=9, kv_len=5, causal=True, leftpad=2, window_left=0),
            dict(q_len=3, kv_len=17, causal=False, leftpad=7, window_left=1),
            dict(q_len=6, kv_len=11, causal=True, leftpad=0, window_left=None),
            dict(q_len=6, kv_len=11, causal=True, leftpad=11, window_left=-1),
            dict(q_len=6, kv_len=11, causal=True, leftpad=3, window_left=4),
        ]
        sizes = dict(block_m=3, block_n=5)
        expected = [planner.plan_window_blocks(**spec, **sizes) for spec in specs]
        self.assertEqual(planner.plan_batch_varlen(specs, **sizes), expected)

    def test_json_round_trip_for_single_and_batch_plans(self):
        plans = planner.plan_batch_varlen([
            dict(q_len=9, kv_len=5, leftpad=2, window_left=0),
            dict(q_len=2, kv_len=6, causal=False),
            dict(q_len=0, kv_len=0),
        ], block_m=3, block_n=2)
        for result in [*plans, plans]:
            self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)

    def test_all_padding_beyond_list_capacity(self):
        # A logical cache with no valid slots needs only the query block record.
        slots = sys.maxsize + 1
        plan = planner.plan_window_blocks(
            q_len=1, kv_len=slots, block_m=1, block_n=1, causal=True, leftpad=slots,
        )
        self.assertEqual(plan["num_kv_blocks"], slots)
        self.assertEqual(plan["blocks"], [
            dict(m_block=0, q_start=0, q_end=1, n_block_start=None, n_block_end=None,
                 active_kv_blocks=[]),
        ])


if __name__ == "__main__":
    unittest.main()
