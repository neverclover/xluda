"""Offline CPU tests for the paged prefill reference planner."""

import importlib.util
import random
import sys
import unittest
from copy import deepcopy
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "tools/paged_prefill_plan.py"
spec = importlib.util.spec_from_file_location("_runtime_reliability_paged_prefill_plan", TARGET)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


class PagedPrefillPlanTests(unittest.TestCase):
    def test_logical_positions_and_table_capacity(self):
        row = [5, 9, 2]
        slot = mod.map_logical_pos(17, row, 16)
        self.assertEqual(slot["logical_block"], 1)
        self.assertEqual(slot["offset_in_block"], 1)
        self.assertEqual(slot["physical_block"], 9)
        self.assertEqual(slot["flat_slot"], 145)

        # Three 16-token pages cover [0, 48). Position 31 ends the second page.
        self.assertEqual(mod.map_logical_pos(31, row, 16)["flat_slot"], 159)
        self.assertEqual(mod.map_logical_pos(32, row, 16)["flat_slot"], 32)
        last = mod.map_logical_pos(47, row, 16)
        self.assertEqual(last["logical_block"], 2)
        self.assertEqual(last["offset_in_block"], 15)
        self.assertEqual(last["physical_block"], 2)
        self.assertEqual(last["flat_slot"], 47)
        with self.assertRaises(IndexError):
            mod.map_logical_pos(48, row, 16)

        # With two pages the corresponding last position and limit are 31 and 32.
        short_row = [5, 2]
        self.assertEqual(mod.map_logical_pos(31, short_row, 16)["offset_in_block"], 15)
        self.assertEqual(mod.map_logical_pos(31, short_row, 16)["flat_slot"], 47)
        with self.assertRaises(IndexError):
            mod.map_logical_pos(32, short_row, 16)

    def test_null_page_never_maps_to_a_slot(self):
        self.assertEqual(mod.NULL_BLOCK_ID, -1)
        row = [0, -1, 2]
        self.assertEqual(mod.map_logical_pos(15, row, 16)["flat_slot"], 15)
        for pos in range(16, 32):
            with self.subTest(pos=pos):
                with self.assertRaisesRegex(ValueError, "unmapped_null_block_for_position"):
                    mod.map_logical_pos(pos, row, 16)
        self.assertEqual(mod.map_logical_pos(32, row, 16)["flat_slot"], 32)
        with self.assertRaisesRegex(ValueError, "unmapped_null_block_for_position"):
            mod.map_logical_pos(0, [-2], 16)
        for phys in (True, False, 1.0, None):
            with self.subTest(phys=phys), self.assertRaises(ValueError):
                mod.map_logical_pos(0, [phys], 16)

    def test_invalid_positions_and_block_sizes(self):
        for pos in (-1, True, False, 0.5):
            with self.subTest(pos=pos), self.assertRaisesRegex(ValueError, "pos"):
                mod.map_logical_pos(pos, [0], 16)
        for size in (0, -1, True, 2.0):
            with self.subTest(size=size):
                with self.assertRaisesRegex(ValueError, "block_size"):
                    mod.map_logical_pos(0, [1], size)
                with self.assertRaisesRegex(ValueError, "block_size"):
                    mod.plan_batch_prefill([], [], size)

    def test_chunked_causal_prefill_includes_prefix_and_self(self):
        row = [5, 9, 2]
        plan = mod.plan_batch_prefill([{"q_len": 3, "kv_len": 10}], [row], 4)
        self.assertIs(plan["causal"], True)
        self.assertEqual(plan["block_size"], 4)
        self.assertEqual(plan["total_queries"], 3)
        batch = plan["batches"][0]
        self.assertEqual(batch["q_start_in_kv"], 7)
        queries = batch["queries"]
        self.assertEqual([q["q_index"] for q in queries], [0, 1, 2])
        self.assertEqual([q["abs_kv_pos"] for q in queries], [7, 8, 9])
        self.assertEqual(
            [(q["kv_start"], q["kv_end"]) for q in queries],
            [(0, 8), (0, 9), (0, 10)],
        )
        for query in queries:
            single = {"kv_len": 10, "queries": [query]}
            self.assertTrue(mod.verify_page_runs_bruteforce(single, row, 4))
        self.assertTrue(mod.verify_page_runs_bruteforce(batch, row, 4))

    def test_noncausal_queries_see_all_pages(self):
        row = [9, 2, 5]
        info = [{"q_len": 3, "kv_len": 10}]
        plan = mod.plan_batch_prefill(info, [row], 4, causal=False)
        self.assertIs(plan["causal"], False)
        batch = plan["batches"][0]
        self.assertEqual([q["kv_end"] for q in batch["queries"]], [10, 10, 10])
        self.assertTrue(mod.verify_page_runs_bruteforce(batch, row, 4))

    def test_page_runs_clip_the_tail_and_restart_offsets(self):
        info = [{"q_len": 1, "kv_len": 10}]
        for row in ([5, 9, 2], [3, 3, 1]):
            with self.subTest(row=row):
                batch = mod.plan_batch_prefill(info, [row], 4)["batches"][0]
                runs = batch["queries"][0]["page_runs"]
                self.assertEqual([r["physical_block"] for r in runs], row)
                self.assertEqual([r["start_offset"] for r in runs], [0, 0, 0])
                self.assertEqual([r["length"] for r in runs], [4, 4, 2])
                self.assertEqual(
                    [(r["kv_start"], r["kv_end"]) for r in runs],
                    [(0, 4), (4, 8), (8, 10)],
                )
                self.assertTrue(mod.verify_page_runs_bruteforce(batch, row, 4))

    def test_explicit_query_window_only_requires_visible_pages(self):
        info = [{"q_len": 3, "kv_len": 12, "q_start_in_kv": 2}]
        row = [6, 1, -1]
        batch = mod.plan_batch_prefill(info, [row], 4)["batches"][0]
        self.assertEqual(batch["q_start_in_kv"], 2)
        self.assertEqual([q["abs_kv_pos"] for q in batch["queries"]], [2, 3, 4])
        self.assertEqual([q["kv_end"] for q in batch["queries"]], [3, 4, 5])
        self.assertTrue(mod.verify_page_runs_bruteforce(batch, row, 4))
        with self.assertRaisesRegex(ValueError, "unmapped_null_block_for_position"):
            mod.plan_batch_prefill(info, [row], 4, causal=False)
        with self.assertRaises(IndexError):
            mod.plan_batch_prefill(info, [[6]], 4)

    def test_skips_empty_queries_and_uses_input_row_order(self):
        info = [
            {"batch_id": 3, "q_len": 0, "kv_len": 8},
            {"batch_id": 0, "q_len": 2, "kv_len": 2},
            {"q_len": 0, "kv_len": 0},
            {"batch_id": 1, "q_len": 1, "kv_len": 4},
        ]
        plan = mod.plan_batch_prefill(info, [[-1], [7], [], [8]], 4)
        self.assertEqual(plan["skipped_batches"], [0, 2])
        self.assertEqual(plan["total_queries"], 3)
        batches = plan["batches"]
        self.assertEqual([b["batch_index"] for b in batches], [1, 3])
        self.assertEqual([b["q_len"] for b in batches], [2, 1])
        self.assertEqual([b["kv_len"] for b in batches], [2, 4])
        self.assertEqual(batches[0]["queries"][0]["page_runs"][0]["physical_block"], 7)
        self.assertEqual(batches[1]["queries"][0]["page_runs"][0]["physical_block"], 8)

    def test_invalid_sequence_lengths_and_windows(self):
        invalid = [
            {"q_len": 3, "kv_len": 2},
            {"q_len": 2, "kv_len": 4, "q_start_in_kv": 3},
            {"q_len": 2, "kv_len": 4, "q_start_in_kv": -1},
            {"q_len": 0, "kv_len": 4, "q_start_in_kv": 5},
            {"q_len": 1, "kv_len": 4, "q_start_in_kv": False},
            {"q_len": -1, "kv_len": 4},
            {"q_len": 0, "kv_len": -1},
            {"q_len": True, "kv_len": 4},
            {"q_len": 1, "kv_len": True},
            {"q_len": 1.5, "kv_len": 4},
        ]
        for info in invalid:
            with self.subTest(info=info), self.assertRaises(ValueError):
                mod.plan_batch_prefill([info], [[0]], 4)
        with self.assertRaises(ValueError):
            mod.plan_batch_prefill([{"q_len": 1, "kv_len": 1}], [], 4)
        with self.assertRaises(TypeError):
            mod.plan_batch_prefill({}, [], 4)
        with self.assertRaises(KeyError):
            mod.plan_batch_prefill([{"q_len": 1}], [[0]], 4)

    def test_verifier_rejects_bad_slots_order_and_coverage(self):
        info = [{"q_len": 2, "kv_len": 10}]
        row = [7, 3, 9]
        batch = mod.plan_batch_prefill(info, [row], 4)["batches"][0]
        self.assertTrue(mod.verify_page_runs_bruteforce(batch, row, 4))
        self.assertFalse(mod.verify_page_runs_bruteforce(batch, [3, 7, 9], 4))
        self.assertFalse(mod.verify_page_runs_bruteforce(batch, [7, -1, 9], 4))
        self.assertFalse(mod.verify_page_runs_bruteforce(batch, [7, 3], 4))
        for field, wrong in (
            ("physical_block", 8),
            ("start_offset", 1),
            ("length", 1),
            ("kv_start", 7),
            ("kv_end", 11),
        ):
            with self.subTest(field=field):
                broken = deepcopy(batch)
                broken["queries"][1]["page_runs"][-1][field] = wrong
                self.assertFalse(mod.verify_page_runs_bruteforce(broken, row, 4))
        batch["queries"][1]["page_runs"].pop()
        self.assertFalse(mod.verify_page_runs_bruteforce(batch, row, 4))

    def test_fifty_random_chunked_prefills(self):
        rng = random.Random(123)
        for case in range(50):
            q_len = rng.randint(1, 37)
            extra_prefix = rng.randint(0, 50)
            kv_len = q_len + extra_prefix
            size = rng.choice([1, 2, 4, 7, 16])
            row = list(range((kv_len + size - 1) // size))
            rng.shuffle(row)
            if len(row) > 1 and row == sorted(row):
                row.reverse()
            with self.subTest(case=case, q_len=q_len, kv_len=kv_len, size=size):
                info = [{"q_len": q_len, "kv_len": kv_len}]
                batch = mod.plan_batch_prefill(info, [row], size)["batches"][0]
                self.assertEqual(len(batch["queries"]), q_len)
                for j, query in enumerate(batch["queries"]):
                    end = extra_prefix + j + 1
                    self.assertEqual((query["kv_start"], query["kv_end"]), (0, end))
                    runs = query["page_runs"]
                    self.assertEqual(sum(r["length"] for r in runs), end)
                    self.assertEqual(len(runs), (end + size - 1) // size)
                self.assertTrue(mod.verify_page_runs_bruteforce(batch, row, size))

    def test_pack_tiles_cover_partial_tail_exactly(self):
        info = [{"q_len": 1, "kv_len": 10}]
        plan = mod.plan_batch_prefill(info, [[2, 8, 3]], 4)
        chunks = mod.pack_work_descriptors(plan, 4)
        self.assertEqual([c["batch_index"] for c in chunks], [0, 0, 0])
        self.assertEqual([c["q_index"] for c in chunks], [0, 0, 0])
        self.assertEqual([c["chunk_index"] for c in chunks], [0, 1, 2])
        bounds = [(c["kv_chunk_start"], c["kv_chunk_end"]) for c in chunks]
        self.assertEqual(bounds, [(0, 4), (4, 8), (8, 10)])
        self.assertTrue(all(0 < e - s <= 4 for s, e in bounds))
        self.assertEqual([i for s, e in bounds for i in range(s, e)], list(range(10)))
        for tile in (0, -1, True, 4.5):
            with self.subTest(tile=tile), self.assertRaisesRegex(ValueError, "max_kv_tile"):
                mod.pack_work_descriptors(plan, tile)

    def test_pack_restarts_per_query_and_skips_empty_rows(self):
        info = [
            {"q_len": 2, "kv_len": 4},
            {"q_len": 0, "kv_len": 0},
            {"q_len": 1, "kv_len": 2},
        ]
        plan = mod.plan_batch_prefill(info, [[1], [], [7]], 4)
        chunks = mod.pack_work_descriptors(plan, 3)
        self.assertEqual(
            [(c["batch_index"], c["q_index"], c["chunk_index"]) for c in chunks],
            [(0, 0, 0), (0, 1, 0), (0, 1, 1), (2, 0, 0)],
        )
        self.assertEqual(
            [(c["kv_chunk_start"], c["kv_chunk_end"]) for c in chunks],
            [(0, 3), (0, 3), (3, 4), (0, 2)],
        )

    def test_verify_and_tile_an_interval_starting_inside_a_page(self):
        runs = [
            {"physical_block": 7, "start_offset": 2, "length": 2, "kv_start": 2, "kv_end": 4},
            {"physical_block": 1, "start_offset": 0, "length": 3, "kv_start": 4, "kv_end": 7},
        ]
        query = {"q_index": 0, "kv_start": 2, "kv_end": 7, "page_runs": runs}
        batch = {"batch_index": 0, "kv_len": 8, "queries": [query]}
        self.assertTrue(mod.verify_page_runs_bruteforce(batch, [7, 1], 4))
        chunks = mod.pack_work_descriptors({"batches": [batch]}, 3)
        self.assertEqual(
            [(c["kv_chunk_start"], c["kv_chunk_end"]) for c in chunks],
            [(2, 5), (5, 7)],
        )

    def test_large_kv_4096_last_page_lengths(self):
        row = list(reversed(range(64)))
        info = [{"q_len": 2, "kv_len": 4096}]
        batch = mod.plan_batch_prefill(info, [row], 64)["batches"][0]
        partial, full = batch["queries"]
        for query, end, length in ((partial, 4095, 63), (full, 4096, 64)):
            with self.subTest(end=end):
                runs = query["page_runs"]
                self.assertEqual(query["kv_end"], end)
                self.assertEqual(len(runs), 64)
                self.assertEqual(runs[-1]["physical_block"], row[-1])
                self.assertEqual(runs[-1]["kv_start"], 4032)
                self.assertEqual(runs[-1]["kv_end"], end)
                self.assertEqual(runs[-1]["length"], length)

    def test_mixed_decode_and_long_prefill_keep_batch_indices(self):
        info = [
            {"batch_id": 1, "q_len": 1, "kv_len": 33},
            {"batch_id": 0, "q_len": 128, "kv_len": 160},
        ]
        rows = [[9, 8], [5, 7, 3, 6, 4]]
        plan = mod.plan_batch_prefill(info, rows, 32)
        self.assertEqual(plan["total_queries"], 129)
        decode, prefill = plan["batches"]
        self.assertEqual((decode["batch_index"], prefill["batch_index"]), (0, 1))
        self.assertEqual(len(decode["queries"]), 1)
        self.assertEqual(len(prefill["queries"]), 128)
        self.assertEqual(decode["queries"][0]["kv_end"], 33)
        self.assertEqual(prefill["queries"][0]["kv_end"], 33)
        self.assertEqual(prefill["queries"][-1]["kv_end"], 160)
        for i, batch in enumerate((decode, prefill)):
            runs = batch["queries"][-1]["page_runs"]
            self.assertEqual([r["physical_block"] for r in runs], rows[i])
        chunks = mod.pack_work_descriptors(plan, 160)
        self.assertEqual(
            [(c["batch_index"], c["q_index"]) for c in chunks],
            [(0, 0)] + [(1, j) for j in range(128)],
        )

    def test_invisible_null_tail_at_exact_page_boundary(self):
        row = [9, 0, -1, -1]
        info = {"q_len": 2, "kv_len": 16, "q_start_in_kv": 6}
        batch = mod.plan_batch_prefill([info], [row], 4)["batches"][0]
        self.assertEqual([q["kv_end"] for q in batch["queries"]], [7, 8])
        for query in batch["queries"]:
            self.assertEqual([r["physical_block"] for r in query["page_runs"]], [9, 0])
        self.assertTrue(mod.verify_page_runs_bruteforce(batch, row, 4))
        # One more visible token crosses into the first unmapped page.
        with self.assertRaisesRegex(ValueError, "unmapped_null_block_for_position"):
            mod.plan_batch_prefill([{**info, "q_len": 3}], [row], 4)

    def test_pack_100_random_intervals_without_gaps_or_overlap(self):
        rng = random.Random(123)
        for case in range(100):
            start = rng.randint(0, 4096)
            end = start + rng.randint(1, 1024)
            tile = rng.randint(1, 256)
            query = {"q_index": case, "kv_start": start, "kv_end": end}
            plan = {"batches": [{"batch_index": 0, "queries": [query]}]}
            with self.subTest(case=case, start=start, end=end, tile=tile):
                chunks = mod.pack_work_descriptors(plan, tile)
                self.assertEqual(len(chunks), (end - start + tile - 1) // tile)
                cursor = start
                for i, chunk in enumerate(chunks):
                    self.assertEqual(chunk["q_index"], case)
                    self.assertEqual(chunk["chunk_index"], i)
                    self.assertEqual(chunk["kv_chunk_start"], cursor)
                    self.assertEqual(chunk["kv_chunk_end"], min(cursor + tile, end))
                    self.assertTrue(0 < chunk["kv_chunk_end"] - cursor <= tile)
                    cursor = chunk["kv_chunk_end"]
                self.assertEqual(cursor, end)

    def test_negative_and_bool_positions_rejected_before_lookup(self):
        row = [3, 7]
        self.assertEqual(mod.map_logical_pos(0, row, 16)["flat_slot"], 48)
        self.assertEqual(mod.map_logical_pos(1, row, 16)["flat_slot"], 49)
        for pos in (-1, -16, -17, -32, -33, False, True):
            with self.subTest(pos=pos):
                with self.assertRaisesRegex(ValueError, "pos"):
                    mod.map_logical_pos(pos, row, 16)
                with self.assertRaisesRegex(ValueError, "pos"):
                    mod.map_logical_pos(pos, [], 16)


if __name__ == "__main__":
    unittest.main()
