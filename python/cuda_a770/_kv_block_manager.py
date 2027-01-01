"""Reference-counted physical pages for a preallocated paged KV cache.

A pool indexes the first dimension of the caller's cache. Page IDs range from
0 through num_blocks - 1. Each page holds block_size tokens. The pool manages
only IDs and ownership. Callers serialize access and arrange copy-on-write
before modifying shared KV data.

Every reference count is nonnegative. The free min-heap contains each ID with
count zero exactly once. Allocation always takes the lowest available IDs.
Strict allocation checks capacity before popping anything. With allow_partial
enabled, allocation takes as many pages as possible, possibly none.

Block IDs and sizes accept integers except booleans. The pool uses plain integer
values for comparisons, reference counts and heap ordering, even when callers
pass int subclasses. Each occurrence in add_ref or free represents one reference.
Both operations consume a batch once, so generators and repeated IDs are safe.
No references change until the entire batch has been read and validated.
Adding a reference to a free page raises ValueError. Releasing more references
than owned by the pool raises DoubleFreeError. Never release a handle's pages
separately unless also removing those entries from its physical_blocks list.

Typical request lifetime

    pool = BlockPool(num_blocks=8, block_size=16)
    request = pool.new_sequence()
    append_pages(pool, request, 3)
    branch = fork_sequence(pool, request)
    capacity = branch.token_capacity  # 48 tokens for three logical pages
    release_sequence(pool, request)
    table = branch.block_table()  # [0, 1, 2] for paged_decode or kv_append_paged
    release_sequence(pool, branch)

For N pages, construction and snapshot cost O(N). The pool uses O(N) space.
Allocation of k pages takes O(k log(N + 1)) time. For m input IDs and u distinct
IDs, batch validation and reference increments take O(m) expected time and O(u)
temporary space. Returning z pages to the heap in free adds O(z log(N + 1))
time including sorting. Fork and block_table copy the logical table in linear
time. Individual counts, capacity and utilization are constant-time queries.

Run the example from the repository root to print a shared table as JSON

    python -B python/cuda_a770/_kv_block_manager.py --num-blocks 8 --block-size 16 --pages 3

Run the CPU-only unittest suite from the same directory

    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p test_kv_block_manager.py

The ownership tests check every transition against independent request tables
for 3,000 steps with seed 12345 and 2,000 steps each with five other seeds.
"""

from __future__ import annotations

import heapq
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from operator import index


class BlockPoolError(RuntimeError):
    """Base error for physical page management."""


class OutOfBlocksError(BlockPoolError):
    """The pool cannot satisfy a strict allocation."""


class InvalidBlockIdError(BlockPoolError, ValueError):
    """A physical page ID is invalid for this pool."""


class DoubleFreeError(BlockPoolError, ValueError):
    """A release would underflow a count or reuse a released handle."""


def _checked_size(name: str, value: int, minimum: int) -> int:
    if isinstance(value, int) and not isinstance(value, bool):
        value = index(value)
        if value >= minimum:
            return value
    raise ValueError(f"{name} must be an integer >= {minimum}")


class BlockPool:
    """Fixed-size pool shared by requests using the same physical KV cache."""

    def __init__(self, num_blocks: int, block_size: int) -> None:
        num_blocks = _checked_size("num_blocks", num_blocks, 1)
        self._block_size = _checked_size("block_size", block_size, 1)
        self._ref_counts = [0] * num_blocks
        self._free = list(range(num_blocks))  # Already a min-heap.

    @property
    def num_blocks(self) -> int:
        return len(self._ref_counts)

    @property
    def block_size(self) -> int:
        return self._block_size

    @property
    def free_blocks(self) -> int:
        return len(self._free)

    @property
    def allocated_blocks(self) -> int:
        return self.num_blocks - self.free_blocks

    @property
    def utilization(self) -> float:
        return self.allocated_blocks / self.num_blocks

    def allocate(self, num_blocks: int = 1, *, allow_partial: bool = False) -> list[int]:
        """Give the caller one reference to each returned page, in ID order."""
        num_blocks = _checked_size("num_blocks", num_blocks, 0)
        if not isinstance(allow_partial, bool):
            raise ValueError("allow_partial must be a bool")
        if num_blocks > self.free_blocks:
            if not allow_partial:
                # Arbitrarily large requests may exceed Python's int-to-string limit.
                raise OutOfBlocksError(f"insufficient space, {self.free_blocks} blocks available")
            num_blocks = self.free_blocks

        blocks = [heapq.heappop(self._free) for _ in range(num_blocks)]
        for block_id in blocks:
            self._ref_counts[block_id] = 1
        return blocks

    def _checked_id(self, block_id: int) -> int:
        if isinstance(block_id, int) and not isinstance(block_id, bool):
            # Keep user-defined hashing and ordering out of the Counter and heap.
            block_id = index(block_id)
            if 0 <= block_id < self.num_blocks:
                return block_id
        raise InvalidBlockIdError(f"expected an integer block ID in [0, {self.num_blocks})")

    def ref_count(self, block_id: int) -> int:
        return self._ref_counts[self._checked_id(block_id)]

    def snapshot(self) -> list[tuple[int, int]]:
        """Return independent (physical ID, reference count) pairs in ID order."""
        return list(enumerate(self._ref_counts))

    def _multiplicities(self, block_ids: Iterable[int]) -> Counter[int]:
        return Counter(self._checked_id(block_id) for block_id in block_ids)

    def add_ref(self, block_ids: Iterable[int]) -> None:
        """Acquire one additional reference per occurrence of a live ID."""
        counts = self._multiplicities(block_ids)
        for block_id in counts:
            if self._ref_counts[block_id] == 0:
                raise ValueError(f"cannot share free block {block_id}")
        for block_id, count in counts.items():
            self._ref_counts[block_id] += count

    def free(self, block_ids: Iterable[int]) -> list[int]:
        """Drop one reference per occurrence and return newly free IDs in order."""
        counts = self._multiplicities(block_ids)
        for block_id, count in counts.items():
            if self._ref_counts[block_id] < count:
                raise DoubleFreeError(f"insufficient references to block {block_id}")

        released = []
        for block_id, count in counts.items():
            self._ref_counts[block_id] -= count
            if self._ref_counts[block_id] == 0:
                heapq.heappush(self._free, block_id)
                released.append(block_id)
        released.sort()
        return released

    def new_sequence(self, tokens_per_block: int | None = None) -> SequenceAllocation:
        """Create an empty request. An explicit page size must match this pool."""
        if tokens_per_block is not None:
            tokens_per_block = _checked_size("tokens_per_block", tokens_per_block, 1)
            if tokens_per_block != self.block_size:
                raise ValueError("tokens_per_block must match the pool's block_size")
        return SequenceAllocation(self)


@dataclass(eq=False, slots=True)
class SequenceAllocation:
    """One request's references in logical page order.

    Handles start empty. Prefer append_pages and fork_sequence to manage the
    list. Low-level users may also transfer already acquired references into
    physical_blocks, one reference per entry. Use block_table for a copy.
    Release clears the list and permanently retires the handle.
    """

    pool: BlockPool = field(repr=False)
    physical_blocks: list[int] = field(default_factory=list, init=False)
    _released: bool = field(default=False, init=False)

    @property
    def token_capacity(self) -> int:
        return len(self.physical_blocks) * self.pool.block_size

    def block_table(self) -> list[int]:
        """Copy the logical-to-physical page map without acquiring references."""
        return self.physical_blocks.copy()

    def _check_live(self, pool: BlockPool) -> None:
        if self._released:
            raise DoubleFreeError("sequence has already been released")
        if pool is not self.pool:
            raise BlockPoolError("sequence belongs to a different pool")


def append_pages(pool: BlockPool, seq: SequenceAllocation, n_pages: int) -> list[int]:
    """Append exactly n_pages or leave both pool and sequence unchanged."""
    seq._check_live(pool)
    pages = pool.allocate(n_pages)
    seq.physical_blocks.extend(pages)
    return pages


def fork_sequence(pool: BlockPool, seq: SequenceAllocation) -> SequenceAllocation:
    """Give an independent request one reference to each logical page."""
    seq._check_live(pool)
    child = pool.new_sequence()
    child.physical_blocks = seq.block_table()
    pool.add_ref(child.physical_blocks)
    return child


def release_sequence(pool: BlockPool, seq: SequenceAllocation) -> list[int]:
    """Retire a request once, returning the sorted IDs that became available."""
    seq._check_live(pool)
    released = pool.free(seq.physical_blocks)
    seq._released = True
    seq.physical_blocks.clear()
    return released


def _main() -> None:
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Allocate, share and release a KV page table.")
    parser.add_argument("--num-blocks", type=int, default=8)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--pages", type=int, default=3)
    args = parser.parse_args()
    try:
        pool = BlockPool(args.num_blocks, args.block_size)
        request = pool.new_sequence()
        append_pages(pool, request, args.pages)
    except (ValueError, OutOfBlocksError) as exc:
        parser.error(str(exc))

    branch = fork_sequence(pool, request)
    table = branch.block_table()
    capacity = branch.token_capacity
    shared_counts = [pool.ref_count(block_id) for block_id in table]
    release_sequence(pool, request)
    release_sequence(pool, branch)
    print(json.dumps({
        "block_table": table,
        "token_capacity": capacity,
        "shared_ref_counts": shared_counts,
        "free_blocks_after_release": pool.free_blocks,
    }))


if __name__ == "__main__":
    _main()
