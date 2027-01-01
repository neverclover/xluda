"""CPU-only tests for physical KV page ownership and request lifetimes."""

import importlib.util
import random
import sys
import unittest
from collections import Counter
from pathlib import Path


spec = importlib.util.spec_from_file_location(
    "_cuda_a770_runtime_reliability_kv_block_manager",
    Path(__file__).resolve().parents[2] / "python/cuda_a770/_kv_block_manager.py",
)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


class BlockPoolTests(unittest.TestCase):
    def test_exception_hierarchy_and_catches(self):
        self.assertEqual(mod.BlockPoolError.__bases__, (RuntimeError,))
        self.assertEqual(mod.OutOfBlocksError.__bases__, (mod.BlockPoolError,))
        for error in (mod.InvalidBlockIdError, mod.DoubleFreeError):
            self.assertEqual(error.__bases__, (mod.BlockPoolError, ValueError))
            self.assertIn(RuntimeError, error.__mro__)
            self.assertIn(ValueError, error.__mro__)

        pool = mod.BlockPool(1, 1)
        with self.assertRaises(ValueError) as caught:
            pool.ref_count(1)
        self.assertIs(type(caught.exception), mod.InvalidBlockIdError)
        with self.assertRaises(mod.BlockPoolError) as caught:
            pool.free([0])
        self.assertIs(type(caught.exception), mod.DoubleFreeError)
        with self.assertRaises(RuntimeError) as caught:
            pool.allocate(2)
        self.assertIs(type(caught.exception), mod.OutOfBlocksError)

    def test_size_validation_and_single_block(self):
        for invalid in (False, True, 0, -1, 1.0, "4", None):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    mod.BlockPool(invalid, 8)
                with self.assertRaises(ValueError):
                    mod.BlockPool(8, invalid)

        pool = mod.BlockPool(1, 1)
        self.assertEqual((pool.num_blocks, pool.block_size), (1, 1))
        self.assertEqual(pool.snapshot(), [(0, 0)])
        for invalid in (True, False, -1, 1.0, "1", None):
            with self.assertRaises(ValueError):
                pool.allocate(invalid)
        with self.assertRaises(ValueError):
            pool.allocate(1, allow_partial=1)
        self.assertEqual(pool.allocate(0), [])
        self.assertEqual(pool.utilization, 0.0)
        self.assertEqual(pool.allocate(), [0])
        self.assertEqual(pool.ref_count(0), 1)
        self.assertEqual(pool.utilization, 1.0)
        self.assertEqual(pool.allocate(0), [])
        self.assertEqual(pool.free([0]), [0])
        self.assertEqual(pool.free_blocks, 1)

    def test_full_and_partly_free_strict_overflow_is_atomic(self):
        pool = mod.BlockPool(5, 16)
        self.assertEqual(pool.allocate(5), [0, 1, 2, 3, 4])
        self.assertEqual(pool.free_blocks, 0)
        self.assertEqual(pool.allocated_blocks, 5)
        before = pool.snapshot()
        self.assertEqual(before, [(0, 1), (1, 1), (2, 1), (3, 1), (4, 1)])
        with self.assertRaises(mod.OutOfBlocksError):
            pool.allocate()
        self.assertEqual(pool.snapshot(), before)
        self.assertEqual(pool.free_blocks, 0)

        self.assertEqual(pool.free([4, 1]), [1, 4])
        before = pool.snapshot()
        with self.assertRaises(mod.OutOfBlocksError):
            pool.allocate(3)
        self.assertEqual(pool.snapshot(), before)
        self.assertEqual(pool.free_blocks, 2)
        self.assertEqual(pool.utilization, 0.6)
        self.assertEqual(pool.allocate(2), [1, 4])

    def test_oversized_integer_request_preserves_capacity_error(self):
        pool = mod.BlockPool(3, 8)
        pool.allocate()
        oversized = 10**5000
        with self.assertRaises(mod.OutOfBlocksError):
            pool.allocate(oversized)
        self.assertEqual(pool.snapshot(), [(0, 1), (1, 0), (2, 0)])
        self.assertEqual(pool.allocate(oversized, allow_partial=True), [1, 2])
        self.assertEqual(pool.free_blocks, 0)

    def test_partial_allocation_and_smallest_id_reuse(self):
        pool = mod.BlockPool(7, 8)
        self.assertEqual(pool.allocate(5, allow_partial=True), [0, 1, 2, 3, 4])
        self.assertEqual(pool.free([4, 0, 2]), [0, 2, 4])
        self.assertEqual(pool.allocate(2), [0, 2])
        self.assertEqual(pool.free_blocks, 3)
        self.assertEqual(pool.allocate(8, allow_partial=True), [4, 5, 6])
        self.assertEqual(pool.allocate(2, allow_partial=True), [])
        self.assertEqual(pool.allocate(0, allow_partial=True), [])
        self.assertEqual(pool.snapshot(), [(i, 1) for i in range(7)])
        self.assertEqual(pool.free_blocks, 0)

    def test_invalid_ids_are_rejected_before_any_changes(self):
        pool = mod.BlockPool(4, 16)
        pool.allocate(3)
        before = pool.snapshot()
        for invalid in (True, False, -1, 4, 5, 0.0, None, "2", []):
            with self.subTest(invalid=invalid):
                with self.assertRaises(mod.InvalidBlockIdError):
                    pool.ref_count(invalid)
                for operation in (pool.free, pool.add_ref):
                    with self.assertRaises(mod.InvalidBlockIdError):
                        operation(iter([0, 1, invalid]))
                    self.assertEqual(pool.snapshot(), before)
                    self.assertEqual(pool.free_blocks, 1)
                    # Even a preceding inactive ID must not hide a bad ID.
                    with self.assertRaises(mod.InvalidBlockIdError):
                        operation([3, invalid])
        self.assertEqual(pool.allocate(), [3])

    def test_repeated_references_and_sorted_release(self):
        pool = mod.BlockPool(4, 16)
        pool.allocate(4)
        self.assertIsNone(pool.add_ref(iter([3, 3, 1])))
        self.assertEqual(pool.ref_count(3), 3)
        self.assertEqual(pool.ref_count(1), 2)
        self.assertEqual(pool.allocated_blocks, 4)
        self.assertEqual(pool.free([3, 1, 3]), [])
        self.assertEqual(pool.snapshot(), [(0, 1), (1, 1), (2, 1), (3, 1)])
        pool.add_ref([3, 3])
        self.assertEqual(pool.free(iter([3, 2, 3, 0, 3])), [0, 2, 3])
        self.assertEqual(pool.snapshot(), [(0, 0), (1, 1), (2, 0), (3, 0)])
        self.assertEqual(pool.free_blocks, 3)
        self.assertEqual(pool.allocate(3), [0, 2, 3])

    def test_repeated_id_double_free_is_atomic(self):
        pool = mod.BlockPool(5, 16)
        pool.allocate(4)
        self.assertEqual(pool.ref_count(3), 1)
        before = pool.snapshot()
        for batch in ([3, 3], [0, 3, 1, 3], [2, 4], [4]):
            with self.assertRaises(mod.DoubleFreeError):
                pool.free(batch)
            self.assertEqual(pool.snapshot(), before)
            self.assertEqual(pool.free_blocks, 1)
        self.assertEqual(pool.allocate(), [4])
        self.assertEqual(pool.free([3]), [3])
        with self.assertRaises(mod.DoubleFreeError):
            pool.free([3])
        self.assertEqual(pool.allocate(), [3])
        self.assertEqual(pool.free_blocks, 0)

    def test_no_resurrection_and_detached_snapshot(self):
        pool = mod.BlockPool(3, 8)
        pool.allocate(3)
        snapshot = pool.snapshot()
        self.assertEqual(pool.free([2]), [2])
        self.assertEqual(snapshot, [(0, 1), (1, 1), (2, 1)])
        with self.assertRaises(TypeError):
            snapshot[0][1] = 10
        snapshot.clear()
        self.assertIsNone(pool.add_ref([]))
        self.assertEqual(pool.free([]), [])
        with self.assertRaises(ValueError) as caught:
            pool.add_ref([0, 0, 1, 2])
        self.assertIs(type(caught.exception), ValueError)
        self.assertEqual(pool.snapshot(), [(0, 1), (1, 1), (2, 0)])
        self.assertEqual(pool.allocate(), [2])


class SequenceTests(unittest.TestCase):
    def test_fork_keeps_three_pages_alive_until_last_release(self):
        pool = mod.BlockPool(5, 16)
        original = pool.new_sequence(tokens_per_block=16)
        self.assertIsInstance(original, mod.SequenceAllocation)
        self.assertEqual(original.block_table(), [])
        self.assertEqual(original.token_capacity, 0)
        self.assertEqual(mod.append_pages(pool, original, 3), [0, 1, 2])
        self.assertEqual(original.token_capacity, 48)
        single = [(0, 1), (1, 1), (2, 1), (3, 0), (4, 0)]
        self.assertEqual(pool.snapshot(), single)

        child = mod.fork_sequence(pool, original)
        self.assertIsNot(child.physical_blocks, original.physical_blocks)
        self.assertEqual(child.block_table(), [0, 1, 2])
        self.assertEqual(child.token_capacity, 48)
        self.assertEqual(pool.snapshot(), [(0, 2), (1, 2), (2, 2), (3, 0), (4, 0)])
        self.assertEqual(pool.free_blocks, 2)
        self.assertEqual(mod.release_sequence(pool, original), [])
        self.assertEqual(pool.snapshot(), single)
        self.assertEqual(pool.allocated_blocks, 3)
        self.assertEqual(pool.free_blocks, 2)
        self.assertEqual(child.block_table(), [0, 1, 2])
        self.assertEqual(mod.release_sequence(pool, child), [0, 1, 2])
        self.assertEqual(pool.snapshot(), [(i, 0) for i in range(5)])
        self.assertEqual(pool.free_blocks, 5)
        self.assertEqual(pool.allocated_blocks, 0)
        self.assertEqual(pool.utilization, 0.0)

    def test_logical_order_independent_copies_and_failed_append(self):
        pool = mod.BlockPool(5, 8)
        earlier = pool.new_sequence()
        mod.append_pages(pool, earlier, 2)
        parent = pool.new_sequence()
        pages = mod.append_pages(pool, parent, 2)
        pages.clear()
        self.assertEqual(parent.block_table(), [2, 3])
        child = mod.fork_sequence(pool, parent)
        mod.release_sequence(pool, earlier)
        self.assertEqual(mod.append_pages(pool, child, 2), [0, 1])
        table = child.block_table()
        self.assertEqual(table, [2, 3, 0, 1])
        table[0] = 4
        self.assertEqual(child.physical_blocks, [2, 3, 0, 1])
        self.assertEqual(child.token_capacity, 32)
        self.assertEqual(parent.block_table(), [2, 3])

        before = pool.snapshot()
        with self.assertRaises(mod.OutOfBlocksError):
            mod.append_pages(pool, child, 2)
        for invalid in (-1, False, 1.5):
            with self.assertRaises(ValueError):
                mod.append_pages(pool, child, invalid)
        self.assertEqual(mod.append_pages(pool, child, 0), [])
        self.assertEqual(pool.snapshot(), before)
        self.assertEqual(child.block_table(), [2, 3, 0, 1])
        self.assertEqual(mod.append_pages(pool, parent, 1), [4])
        self.assertEqual(mod.release_sequence(pool, child), [0, 1])
        self.assertEqual(mod.release_sequence(pool, parent), [2, 3, 4])

    def test_retired_handle_cannot_release_reused_pages(self):
        pool = mod.BlockPool(2, 4)
        old = pool.new_sequence()
        mod.append_pages(pool, old, 1)
        self.assertEqual(mod.release_sequence(pool, old), [0])
        self.assertEqual(old.token_capacity, 0)
        self.assertEqual(old.block_table(), [])
        fresh = pool.new_sequence()
        self.assertEqual(mod.append_pages(pool, fresh, 1), [0])
        with self.assertRaises(mod.DoubleFreeError):
            mod.release_sequence(pool, old)
        with self.assertRaises(mod.BlockPoolError):
            mod.append_pages(pool, old, 1)
        with self.assertRaises(mod.BlockPoolError):
            mod.fork_sequence(pool, old)
        self.assertEqual(pool.snapshot(), [(0, 1), (1, 0)])
        self.assertEqual(mod.release_sequence(pool, fresh), [0])
        empty = pool.new_sequence()
        self.assertEqual(mod.release_sequence(pool, empty), [])
        with self.assertRaises(mod.DoubleFreeError):
            mod.release_sequence(pool, empty)

    def test_mismatched_pool_and_page_size(self):
        pool = mod.BlockPool(2, 1)
        other = mod.BlockPool(2, 1)
        for invalid in (2, True, 1.0, -1, 0):
            with self.assertRaises(ValueError):
                pool.new_sequence(tokens_per_block=invalid)
        seq = pool.new_sequence()
        mod.append_pages(pool, seq, 1)
        other.allocate()
        with self.assertRaises(mod.BlockPoolError):
            mod.append_pages(other, seq, 1)
        with self.assertRaises(mod.BlockPoolError):
            mod.fork_sequence(other, seq)
        with self.assertRaises(mod.BlockPoolError):
            mod.release_sequence(other, seq)
        self.assertEqual(pool.snapshot(), [(0, 1), (1, 0)])
        self.assertEqual(other.snapshot(), [(0, 1), (1, 0)])
        self.assertEqual(mod.release_sequence(pool, seq), [0])


class RandomizedOwnershipTests(unittest.TestCase):
    def check_ownership(self, pool, model):
        # Keep the expected logical tables independent of the allocator's lists.
        expected = Counter()
        actual = Counter()
        for seq, table in model.items():
            self.assertEqual(seq.block_table(), table)
            self.assertEqual(seq.token_capacity, len(table) * pool.block_size)
            expected.update(table)
            actual.update(seq.physical_blocks)

        snapshot = pool.snapshot()
        self.assertGreaterEqual(min(count for _, count in snapshot), 0)
        self.assertEqual(snapshot, [(i, expected[i]) for i in range(pool.num_blocks)])
        self.assertEqual(
            [pool.ref_count(i) for i in range(pool.num_blocks)],
            [actual[i] for i in range(pool.num_blocks)],
        )
        zero_ids = [i for i, count in snapshot if count == 0]
        # Inspect the actual heap, including multiplicities, without perturbing it.
        self.assertEqual(sorted(pool._free), zero_ids)
        self.assertEqual(pool.free_blocks, len(zero_ids))
        self.assertEqual(pool.allocated_blocks, len(expected))
        self.assertEqual(pool.utilization, len(expected) / pool.num_blocks)

    def test_seeded_3000_step_ownership(self):
        self._run_ownership_steps(seed=12345, steps=3000)

    def _run_ownership_steps(self, seed, steps):
        rng = random.Random(seed)
        pool = mod.BlockPool(23, 16)
        model = {}
        operations = Counter()
        for step in range(steps):
            live = list(model)
            nonempty = [seq for seq in live if model[seq]]
            refs = Counter(i for table in model.values() for i in table)
            available = [i for i in range(pool.num_blocks) if refs[i] == 0]
            choices = ["allocate"]
            if live:
                # Both allocate and fork create handles. Balance them with releases.
                choices.extend(["append_pages", "fork", "release", "release"])
            if nonempty:
                choices.extend(["add_ref", "free"])
            op = rng.choice(choices)
            operations[op] += 1

            with self.subTest(step=step, operation=op):
                if op == "allocate":
                    seq = pool.new_sequence()
                    n = rng.randint(1, 6)
                    pages = pool.allocate(n, allow_partial=True)
                    self.assertEqual(pages, available[:n])
                    seq.physical_blocks.extend(pages)
                    model[seq] = available[:n]
                elif op == "append_pages":
                    seq = rng.choice(live)
                    n = rng.randint(1, 5)
                    if n > len(available):
                        with self.assertRaises(mod.OutOfBlocksError):
                            mod.append_pages(pool, seq, n)
                    else:
                        self.assertEqual(mod.append_pages(pool, seq, n), available[:n])
                        model[seq].extend(available[:n])
                elif op == "fork":
                    parent = rng.choice(live)
                    child = mod.fork_sequence(pool, parent)
                    model[child] = model[parent].copy()
                elif op == "add_ref":
                    source = rng.choice(nonempty)
                    target = rng.choice(live)
                    extra = rng.choices(model[source], k=rng.randint(1, 3))
                    pool.add_ref(iter(extra))
                    target.physical_blocks.extend(extra)
                    model[target].extend(extra)
                else:
                    if op == "free":
                        seq = rng.choice(nonempty)
                        n = rng.randint(1, len(model[seq]))
                        dropped = model[seq][-n:]
                        released = pool.free(iter(dropped))
                        del seq.physical_blocks[-n:]
                        del model[seq][-n:]
                    else:
                        seq = rng.choice(live)
                        dropped = model.pop(seq)
                        released = mod.release_sequence(pool, seq)
                    counts = Counter(dropped)
                    self.assertEqual(released, sorted(i for i in counts if counts[i] == refs[i]))

                self.check_ownership(pool, model)

        self.assertEqual(
            set(operations), {"allocate", "append_pages", "fork", "add_ref", "free", "release"}
        )
        for seq in model:
            mod.release_sequence(pool, seq)
        self.assertEqual(pool.snapshot(), [(i, 0) for i in range(23)])
        self.assertEqual(pool.allocate(23), list(range(23)))

    def test_five_seeds_2000_steps_each(self):
        for seed in (0, 17, 101, 2027, 65537):
            with self.subTest(seed=seed):
                self._run_ownership_steps(seed=seed, steps=2000)


class BlockPoolBoundaryTests(unittest.TestCase):
    def test_token_capacity_at_page_size_boundaries(self):
        for size, three_pages, full in ((1, 3, 5), (64, 192, 320)):
            with self.subTest(block_size=size):
                pool = mod.BlockPool(5, size)
                seq = pool.new_sequence(tokens_per_block=size)
                self.assertEqual(seq.token_capacity, 0)
                mod.append_pages(pool, seq, 3)
                self.assertEqual(seq.token_capacity, three_pages)
                fork = mod.fork_sequence(pool, seq)
                mod.append_pages(pool, fork, 2)
                self.assertEqual(fork.token_capacity, full)
                self.assertEqual(seq.token_capacity, three_pages)
                self.assertEqual(mod.release_sequence(pool, seq), [])
                self.assertEqual(seq.token_capacity, 0)
                self.assertEqual(fork.token_capacity, full)
                self.assertEqual(mod.release_sequence(pool, fork), [0, 1, 2, 3, 4])
                self.assertEqual(fork.token_capacity, 0)

    def test_single_pass_reference_batches(self):
        class PageNumber(int):
            __hash__ = None

        class SinglePass:
            def __init__(self, ids):
                self.ids = ids
                self.traversals = 0
                self.seen = []

            def __iter__(self):
                self.traversals += 1
                for block_id in self.ids:
                    self.seen.append(block_id)
                    yield PageNumber(block_id)

        pool = mod.BlockPool(3, 8)
        pool.allocate(3)
        added = SinglePass([2, 0, 2])
        pool.add_ref(added)
        self.assertEqual(added.traversals, 1)
        self.assertEqual(added.seen, [2, 0, 2])
        self.assertEqual(pool.snapshot(), [(0, 2), (1, 1), (2, 3)])
        removed = SinglePass([2, 1, 2, 0, 2])
        self.assertEqual(pool.free(removed), [1, 2])
        self.assertEqual(removed.traversals, 1)
        self.assertEqual(removed.seen, [2, 1, 2, 0, 2])
        self.assertEqual(pool.snapshot(), [(0, 1), (1, 0), (2, 0)])

        def interrupted():
            yield 0
            raise EOFError("incomplete batch")

        for operation in (pool.add_ref, pool.free):
            with self.assertRaises(EOFError):
                operation(interrupted())
            self.assertEqual(pool.snapshot(), [(0, 1), (1, 0), (2, 0)])
            self.assertEqual(pool.free_blocks, 2)

    def test_concrete_errors_caught_as_exception_and_pool_error(self):
        pool = mod.BlockPool(2, 8)
        cases = (
            (mod.InvalidBlockIdError, pool.ref_count, 2),
            (mod.DoubleFreeError, pool.free, [0]),
            (mod.OutOfBlocksError, pool.allocate, 3),
        )
        for expected, operation, argument in cases:
            for base in (Exception, mod.BlockPoolError):
                with self.subTest(error=expected.__name__, base=base.__name__):
                    with self.assertRaises(base) as caught:
                        operation(argument)
                    self.assertIs(type(caught.exception), expected)
                    self.assertIsInstance(caught.exception, mod.BlockPoolError)
                    self.assertIsInstance(caught.exception, Exception)
                    self.assertEqual(pool.snapshot(), [(0, 0), (1, 0)])

    def test_deterministic_allocation_replay(self):
        class Priority(int):
            # Caller-side ordering must not change the pool's numerical order.
            def __lt__(self, other):
                if isinstance(other, Priority):
                    return int(self) > int(other)
                return super().__lt__(other)

        def replay(id_type):
            pool = mod.BlockPool(6, 16)
            trace = [pool.allocate(6)]
            self.assertEqual(pool.free(id_type(i) for i in (0, 4, 2, 3)), [0, 2, 3, 4])
            trace.append(pool.allocate(2))
            self.assertEqual(pool.free(id_type(i) for i in (5, 1)), [1, 5])
            trace.append(pool.allocate(3))
            trace.append(pool.allocate(3, allow_partial=True))
            self.assertEqual(pool.free(id_type(i) for i in (5, 3, 1, 0, 4, 2)), list(range(6)))
            trace.append(pool.allocate(6))
            return trace

        first = replay(int)
        self.assertEqual(first, [list(range(6)), [0, 2], [1, 3, 4], [5], list(range(6))])
        self.assertEqual(replay(int), first)
        self.assertEqual(replay(Priority), first)


if __name__ == "__main__":
    unittest.main()
