"""CPU-only checks for greedy verification and paged KV rollback."""

import importlib.util
import itertools
import random
import unittest
from collections import Counter
from pathlib import Path


TARGET = Path(__file__).resolve().parents[2] / "tools/spec_decode_verify_plan.py"
spec = importlib.util.spec_from_file_location("spec_decode_verify_plan", TARGET)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


class IntSubclass(int):
    pass


INVALID_INTS = (False, True, -1, 1.0, "1", None, IntSubclass(1))


class GreedyVerifyTests(unittest.TestCase):
    def test_exhaustive_teacher_forcing_matches_greedy_generation(self):
        models = (
            lambda hist: (2 * sum(hist) + len(hist) + 1) % 3,
            lambda hist: (hist[-1] + 2 * hist[-2] + 2) % 3,
            lambda hist: (sum(i * x for i, x in enumerate(hist, 1)) + len(hist) ** 2) % 3,
        )
        base_prefix = (2, 0, 1)
        checked = 0
        for model_id, toy_model in enumerate(models):
            for k in range(5):
                for draft in itertools.product((0, 1, 2), repeat=k):
                    with self.subTest(model=model_id, draft=draft):
                        target = [toy_model(base_prefix + draft[:i]) for i in range(k + 1)]
                        result = mod.greedy_verify(
                            draft, target, committed_len=len(base_prefix), max_len=1000
                        )
                        # Generate from the model's own history, independent of the draft.
                        cur = base_prefix
                        ref = []
                        for _ in range(k + 1):
                            token = toy_model(cur)
                            ref.append(token)
                            cur += (token,)

                        emitted = result["emitted_tokens"]
                        self.assertGreaterEqual(len(emitted), 1)
                        self.assertLessEqual(len(emitted), k + 1)
                        self.assertEqual(emitted, ref[:len(emitted)])
                        n = next((i for i in range(k) if draft[i] != ref[i]), k)
                        self.assertEqual(result["accepted_draft_count"], n)
                        self.assertEqual(len(emitted), n + 1)
                        self.assertEqual(result["num_committed_new"], len(emitted))
                        self.assertEqual(result["new_committed_len"], len(base_prefix) + n + 1)
                        self.assertIs(result["bonus_emitted"], n == k)
                        checked += 1
        self.assertEqual(checked, 3 * 121)

    def test_empty_draft_emits_bonus_from_original_prefix(self):
        result = mod.greedy_verify((), [0], committed_len=12, max_len=13)
        self.assertEqual(result, {
            "emitted_tokens": [0],
            "accepted_draft_count": 0,
            "num_draft_tokens": 0,
            "bonus_emitted": True,
            "start_pos": 12,
            "new_committed_len": 13,
            "num_committed_new": 1,
        })

    def test_first_rejection_only_needs_space_for_correction(self):
        result = mod.greedy_verify([2, 3, 4], [7, 3, 4, 5], committed_len=6, max_len=7)
        self.assertEqual(result["accepted_draft_count"], 0)
        self.assertEqual(result["emitted_tokens"], [7])
        self.assertIs(result["bonus_emitted"], False)

    def test_later_equality_cannot_resume_acceptance(self):
        result = mod.greedy_verify([1, 2, 1], [1, 9, 1, 8], committed_len=4, max_len=6)
        self.assertEqual(result["accepted_draft_count"], 1)
        self.assertEqual(result["emitted_tokens"], [1, 9])
        self.assertEqual(result["new_committed_len"], 6)
        self.assertIs(result["bonus_emitted"], False)

    def test_all_match_and_exact_capacity_includes_bonus(self):
        draft = [1, 2, 3]
        target = (1, 2, 3, 4, None)  # The element after the bonus is outside the step.
        result = mod.greedy_verify(draft, target, committed_len=10, max_len=14)
        self.assertEqual(result["emitted_tokens"], [1, 2, 3, 4])
        self.assertEqual(result["accepted_draft_count"], 3)
        self.assertEqual(result["num_draft_tokens"], 3)
        self.assertEqual(result["new_committed_len"], 14)
        self.assertIs(result["bonus_emitted"], True)
        self.assertEqual(draft, [1, 2, 3])
        with self.assertRaises(ValueError):
            mod.greedy_verify(draft, target, committed_len=10, max_len=13)

    def test_missing_prediction_even_after_first_mismatch(self):
        for draft, target in (([], []), ([1, 2], [9, 2]), ([1], [1])):
            with self.subTest(draft=draft), self.assertRaises(ValueError):
                mod.greedy_verify(draft, target, committed_len=0, max_len=10)

    def test_rejected_suffix_still_requires_valid_tokens(self):
        for bad in INVALID_INTS:
            with self.subTest(bad_type=type(bad)):
                with self.assertRaises(ValueError):
                    mod.greedy_verify([1, bad], [2, 3, 4], committed_len=0, max_len=4)
                with self.assertRaises(ValueError):
                    mod.greedy_verify([1, 0], [2, 3, bad], committed_len=0, max_len=4)

    def test_invalid_sequences_and_lengths(self):
        for draft, target in ((range(1), [0, 1]), ([], "0"), (None, [1]), ([], {0: 1})):
            with self.assertRaises(ValueError):
                mod.greedy_verify(draft, target, committed_len=0, max_len=1)
        for bad in INVALID_INTS:
            with self.assertRaises(ValueError):
                mod.greedy_verify([], [0], committed_len=bad, max_len=10)
            with self.assertRaises(ValueError):
                mod.greedy_verify([], [0], committed_len=0, max_len=bad)
        for limit in (2, 3):
            with self.assertRaises(ValueError):
                mod.greedy_verify([], [1], committed_len=3, max_len=limit)

    def test_errors_do_not_format_invalid_values(self):
        class Unprintable:
            def __repr__(self):
                raise AssertionError("invalid input was formatted")

        with self.assertRaises(ValueError):
            mod.greedy_verify([Unprintable()], [1, 2], committed_len=0, max_len=2)


class BatchTests(unittest.TestCase):
    def test_mixed_batch_weights_each_draft_token(self):
        drafts = ([1, 2, 3], (5,), [])
        targets = [[1, 8, 3, 9], [5, 6], [7]]
        result = mod.greedy_verify_batch(drafts, targets, [4, 10, 0], (6, 12, 1))
        self.assertEqual([row["emitted_tokens"] for row in result["rows"]], [[1, 8], [5, 6], [7]])
        self.assertEqual([row["start_pos"] for row in result["rows"]], [4, 10, 0])
        self.assertEqual(result["batch_size"], 3)
        self.assertEqual(result["total_draft_tokens"], 4)
        self.assertEqual(result["total_accepted_drafts"], 2)
        self.assertEqual(result["total_emitted_tokens"], 5)
        self.assertEqual(result["mean_acceptance_rate"], 2 / 4)

    def test_empty_batch_and_zero_draft_denominator(self):
        self.assertEqual(mod.greedy_verify_batch([], (), [], ()), {
            "rows": [],
            "batch_size": 0,
            "total_draft_tokens": 0,
            "total_accepted_drafts": 0,
            "total_emitted_tokens": 0,
            "mean_acceptance_rate": None,
        })
        result = mod.greedy_verify_batch([[], ()], [[1], (2,)], [0, 1], [1, 2])
        self.assertEqual(result["total_emitted_tokens"], 2)
        self.assertIsNone(result["mean_acceptance_rate"])

    def test_batch_rejects_invalid_containers_and_unequal_lengths(self):
        for index in range(4):
            for invalid in ([], None, range(1)):
                args = [[[]], [[1]], [0], [1]]
                args[index] = invalid
                with self.subTest(index=index, invalid=invalid), self.assertRaises(ValueError):
                    mod.greedy_verify_batch(*args)

    def test_late_row_failure_aborts_batch(self):
        with self.assertRaises(ValueError):
            mod.greedy_verify_batch([[1], [2]], [[1, 0], [2, 0]], [0, 1], [2, 2])

    def test_batch_matches_independent_rows(self):
        shared = [1, 2, 3]
        cases = [
            (shared, [1, 2, 3, 4], 8, 12),
            ((), (6,), 0, 1),
            (shared, [4, 2, 3, 0], 20, 21),
            ((5, 6, 7, 8), (5, 6, 9, 8, 0), 1, 10),
            (shared, [1, 4, 3, 2], 8, 10),
        ]
        expected = [
            mod.greedy_verify(draft, target, committed_len=start, max_len=limit)
            for draft, target, start, limit in cases
        ]
        result = mod.greedy_verify_batch(*zip(*cases))
        self.assertEqual(result["rows"], expected)
        self.assertEqual(result["batch_size"], len(cases))
        self.assertEqual(result["total_draft_tokens"], 13)
        self.assertEqual(result["total_accepted_drafts"], 6)
        self.assertEqual(result["total_emitted_tokens"], 11)
        self.assertEqual(result["mean_acceptance_rate"], 6 / 13)
        self.assertEqual(shared, [1, 2, 3])

    def test_non_integral_batch_length_raises_value_error(self):
        # Built-in lists always report an int. A list subclass can break that contract.
        class InvalidLength(list):
            def __len__(self):
                return 1.5

        with self.assertRaises(ValueError):
            mod.greedy_verify_batch(InvalidLength([[]]), [[1]], [0], [1])


class PagedRollbackTests(unittest.TestCase):
    row = (7, 3, 9, 2, 5)

    def assert_preserved(self, plan, start, end, size, row=None):
        if row is None:
            row = self.row
        kept = plan["kept_block_table"]
        freed = plan["fully_reclaimable_phys_pages"]
        boundary = plan["boundary_partial_pages"]
        self.assertEqual(plan["next_seq_len"], end)
        self.assertEqual(len(kept), plan["needed_pages_for_commit"])
        self.assertTrue(set(kept).isdisjoint(freed))
        self.assertTrue({item["phys_page"] for item in boundary}.isdisjoint(freed))
        expected_slots = []
        for pos in range(end):
            original = row[pos // size] * size + pos % size
            self.assertEqual(kept[pos // size] * size + pos % size, original)
            if pos >= start:
                expected_slots.append([pos, original])
        self.assertEqual(plan["physical_slot_map_for_committed"], expected_slots)

    def test_cross_page_commit_before_inside_and_after_page_two(self):
        # Only two slots of page 3 were written. Page 4 is spare capacity.
        partial = {
            "logical_page": 2,
            "phys_page": 9,
            "valid_tokens_in_page": 2,
            "reusable_start_offset": 2,
            "page_end_offset": 16,
        }
        cases = (
            (32, [7, 3], [2], [9], []),
            (34, [7, 3, 9], [], [], [partial]),
            (48, [7, 3, 9], [], [], []),
        )
        for end, kept, logical, physical, boundary in cases:
            with self.subTest(end=end):
                plan = mod.plan_paged_kv_rollback(
                    self.row, start_pos=30, written_end=50, committed_end=end, page_size=16
                )
                self.assertEqual(plan["needed_pages_for_commit"], len(kept))
                self.assertEqual(plan["kept_block_table"], kept)
                self.assertEqual(plan["fully_reclaimable_logical_pages"], logical)
                self.assertEqual(plan["fully_reclaimable_phys_pages"], physical)
                self.assertEqual(plan["boundary_partial_pages"], boundary)
                self.assert_preserved(plan, 30, end, 16)

    def test_all_writes_rejected_reclaims_whole_pages_in_logical_order(self):
        plan = mod.plan_paged_kv_rollback(
            self.row, start_pos=30, written_end=64, committed_end=30, page_size=16
        )
        self.assertEqual(plan["kept_block_table"], [7, 3])
        self.assertEqual(plan["fully_reclaimable_logical_pages"], [2, 3])
        self.assertEqual(plan["fully_reclaimable_phys_pages"], [9, 2])
        self.assertEqual(plan["boundary_partial_pages"][0]["reusable_start_offset"], 14)
        self.assert_preserved(plan, 30, 30, 16)

    def test_page_local_upper_bound_and_empty_reuse_interval(self):
        for end in (49, 50):
            with self.subTest(end=end):
                plan = mod.plan_paged_kv_rollback(
                    self.row, start_pos=30, written_end=50, committed_end=end, page_size=16
                )
                self.assertEqual(plan["boundary_partial_pages"], [{
                    "logical_page": 3,
                    "phys_page": 2,
                    "valid_tokens_in_page": end - 48,
                    "reusable_start_offset": end - 48,
                    "page_end_offset": 2,
                }])
                self.assertEqual(plan["fully_reclaimable_phys_pages"], [])
                self.assert_preserved(plan, 30, end, 16)

    def test_no_writes_with_or_without_spare_capacity(self):
        for row in ([], self.row):
            plan = mod.plan_paged_kv_rollback(
                row, start_pos=0, written_end=0, committed_end=0, page_size=16
            )
            self.assertEqual(plan, {
                "next_seq_len": 0,
                "needed_pages_for_commit": 0,
                "kept_block_table": [],
                "fully_reclaimable_logical_pages": [],
                "fully_reclaimable_phys_pages": [],
                "boundary_partial_pages": [],
                "physical_slot_map_for_committed": [],
            })

    def test_small_page_layouts_against_slot_sets(self):
        for size in range(1, 5):
            pages = [set(range(i * size, (i + 1) * size)) for i in range(len(self.row))]
            for written in range(len(self.row) * size + 1):
                for end in range(written + 1):
                    with self.subTest(size=size, written=written, end=end):
                        start = end // 2
                        plan = mod.plan_paged_kv_rollback(
                            self.row, start_pos=start, written_end=written,
                            committed_end=end, page_size=size, max_pages_total=10,
                        )
                        committed = set(range(end))
                        discarded = set(range(end, written))
                        kept = [p for p, slots in zip(self.row, pages) if slots & committed]
                        free = [i for i, slots in enumerate(pages) if slots <= discarded]
                        self.assertEqual(plan["kept_block_table"], kept)
                        self.assertEqual(plan["needed_pages_for_commit"], len(kept))
                        self.assertEqual(plan["fully_reclaimable_logical_pages"], free)
                        self.assertEqual(plan["fully_reclaimable_phys_pages"], [self.row[i] for i in free])
                        self.assert_preserved(plan, start, end, size)

    def test_slot_map_limit_counts_only_new_positions_and_uses_integer_pages(self):
        size = 2 ** 60
        for count in (1, 4096, 4097):
            plan = mod.plan_paged_kv_rollback(
                [3, 0], start_pos=size, written_end=size + count,
                committed_end=size + count, page_size=size,
            )
            self.assertEqual(plan["needed_pages_for_commit"], 2)
            expected = [[size + i, i] for i in range(count)] if count <= 4096 else []
            self.assertEqual(plan["physical_slot_map_for_committed"], expected)

    def test_invalid_order_and_scalar_parameters(self):
        valid = dict(start_pos=0, written_end=3, committed_end=1, page_size=1)
        for field in valid:
            for bad in INVALID_INTS:
                with self.subTest(field=field, bad=bad), self.assertRaises(ValueError):
                    mod.plan_paged_kv_rollback(self.row, **{**valid, field: bad})
        for changes in ({"start_pos": 2}, {"committed_end": 4}, {"page_size": 0}):
            with self.assertRaises(ValueError):
                mod.plan_paged_kv_rollback(self.row, **{**valid, **changes})
        for limit in (0, -1, True, False, 10.0, IntSubclass(10)):
            with self.assertRaises(ValueError):
                mod.plan_paged_kv_rollback(self.row, **valid, max_pages_total=limit)

    def test_table_coverage_aliases_and_bounds_include_spares(self):
        args = dict(start_pos=1, written_end=5, committed_end=3, page_size=4)
        for row in (None, range(2), [0], [0, 0], [0, 1, 0], [0, 1, 3], [0, 1, 2, 3]):
            with self.subTest(row=row), self.assertRaises(ValueError):
                mod.plan_paged_kv_rollback(row, **args, max_pages_total=3)
        for bad in (*INVALID_INTS, []):
            with self.assertRaises(ValueError):
                mod.plan_paged_kv_rollback([2, 3, bad], **args)
        row = [2, 0, 1]
        plan = mod.plan_paged_kv_rollback(row, **args, max_pages_total=3)
        self.assertEqual(plan["kept_block_table"], [2])
        self.assertEqual(row, [2, 0, 1])

    def test_seeded_rollback_against_physical_slot_counts(self):
        rng = random.Random(42017)
        sizes = (1, 2, 4, 8, 16)
        tested_sizes = set()
        checked = 0
        for case in range(200):
            size = rng.choice(sizes)
            row = tuple(rng.sample(range(1024), rng.randint(1, 96)))
            written = rng.randint(0, len(row) * size)
            start = rng.randint(0, written)
            end = rng.randint(start, written)
            with self.subTest(case=case, size=size, start=start, end=end, written=written):
                plan = mod.plan_paged_kv_rollback(
                    row, start_pos=start, written_end=written, committed_end=end,
                    page_size=size, max_pages_total=1024,
                )
                self.assert_preserved(plan, start, end, size, row)
                # Count individual slots without using the planner's page rounding.
                committed = Counter(row[pos // size] for pos in range(end))
                writes = Counter(row[pos // size] for pos in range(start, written))
                self.assertEqual(plan["kept_block_table"], list(committed))
                full = {p for p, n in writes.items() if n == size and p not in committed}
                partial = {p for p, n in committed.items() if n < size}
                kept = set(plan["kept_block_table"])
                freed = set(plan["fully_reclaimable_phys_pages"])
                boundary = {b["phys_page"] for b in plan["boundary_partial_pages"]}
                self.assertTrue(boundary <= kept)
                self.assertEqual((freed | boundary) - kept, full)
                self.assertEqual((freed | boundary) & kept, partial)
                self.assertEqual(len(plan["boundary_partial_pages"]), len(partial))
                logical = [i for i, p in enumerate(row) if p in full]
                self.assertEqual(plan["fully_reclaimable_logical_pages"], logical)
                self.assertEqual(plan["fully_reclaimable_phys_pages"], [row[i] for i in logical])
                tested_sizes.add(size)
                checked += 1
        self.assertEqual(checked, 200)
        self.assertEqual(tested_sizes, set(sizes))

    def test_slot_map_at_4096_across_pages(self):
        row = tuple(reversed(range(260)))
        plan = mod.plan_paged_kv_rollback(
            row, start_pos=13, written_end=4160, committed_end=13 + 4096, page_size=16
        )
        self.assertEqual(len(plan["physical_slot_map_for_committed"]), 4096)
        self.assert_preserved(plan, 13, 13 + 4096, 16, row)

    def test_slot_map_at_4097_leaves_rollback_intact(self):
        row = tuple(reversed(range(260)))
        plan = mod.plan_paged_kv_rollback(
            row, start_pos=13, written_end=4160, committed_end=13 + 4097, page_size=16
        )
        self.assertEqual(plan["physical_slot_map_for_committed"], [])
        self.assertEqual(plan["next_seq_len"], 4110)
        self.assertEqual(plan["kept_block_table"], list(row[:257]))
        self.assertEqual(plan["fully_reclaimable_phys_pages"], [2, 1, 0])
        self.assertEqual(plan["boundary_partial_pages"][0]["reusable_start_offset"], 14)

    def test_exclusive_page_limit_for_kept_reclaimed_and_spare_pages(self):
        args = dict(start_pos=6, written_end=12, committed_end=8, page_size=4, max_pages_total=8)
        row = [2, 7, 1, 0]
        plan = mod.plan_paged_kv_rollback(row, **args)
        self.assertEqual(plan["physical_slot_map_for_committed"], [[6, 30], [7, 31]])
        self.assertEqual(plan["fully_reclaimable_phys_pages"], [1])
        for i in range(len(row)):
            invalid = row.copy()
            invalid[i] = 8
            with self.subTest(index=i), self.assertRaises(ValueError):
                mod.plan_paged_kv_rollback(invalid, **args)

    def test_append_after_rollback_reuses_boundary_before_reassigned_pages(self):
        first = mod.plan_paged_kv_rollback(
            self.row, start_pos=5, written_end=16, committed_end=6, page_size=4
        )
        self.assert_preserved(first, 5, 6, 4)
        # Return the two released pages in the opposite order for the next append.
        row = first["kept_block_table"] + first["fully_reclaimable_phys_pages"][::-1]
        self.assertEqual(row, [7, 3, 2, 9])
        second = mod.plan_paged_kv_rollback(
            row, start_pos=first["next_seq_len"], written_end=13, committed_end=13, page_size=4
        )
        self.assert_preserved(second, 6, 13, 4, row)
        slots = second["physical_slot_map_for_committed"]
        self.assertEqual(slots[:3], [[6, 14], [7, 15], [8, 8]])
        self.assertEqual(slots[-1], [12, 36])
        protected = {self.row[pos // 4] * 4 + pos % 4 for pos in range(6)}
        self.assertTrue(protected.isdisjoint(address for _, address in slots))


if __name__ == "__main__":
    unittest.main()
