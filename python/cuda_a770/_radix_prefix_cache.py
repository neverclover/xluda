"""Compressed radix cache for token or KV block ID sequences.

The root alone has label (). Every other label is a nonempty tuple of ints.
Each child is indexed by label[0], so outgoing edges have distinct first
tokens. Every non-root node without a value has at least two children.
Splits and merges preserve the child object and any leases on it. The empty
key is a normal entry and has_value distinguishes a stored None from a gap.

find reports both the number of matching tokens along the edges (even part
of an edge) and the longest complete cached prefix. PrefixMatch.path is None
on a miss and () for a root hit. Exact misses and stored None both return
None from lookup_exact. Use find to distinguish them. One successful read
or insert advances the clock once and touches the entire path to the entry.
A miss only increments misses. find(touch=False) leaves all statistics alone.
The node count includes the root. clear resets the counters and breaks
parent-child cycles in O(n) time so old values can be reclaimed promptly.

Only unpinned valued leaves can be evicted. A lease pins its target alone,
so each ancestor remains protected by its child. Releasing the last pin
preserves recency without a new touch. An overwrite refreshes the entry's
timestamp and leaves existing leases holding their original value reference.
A full cache with every leaf pinned declines new keys and still accepts
updates. Extending the only eligible leaf at capacity can evict the new
extension itself. Serialize access externally when sharing a cache between
threads.

acquire raises KeyError when no complete prefix matches. Insert () to
provide a fallback for all requests. Each acquire owns one pin. Both
shallow and deep copies refer to the same lease. Call acquire again for
an independent pin. The with block releases its lease even on exceptions.
A second release raises RuntimeError.

For k tokens and n entries, traversal is iterative and takes expected O(k)
time with dict indexing. A leaf touch or promotion costs O(log(n+1))
amortized for the LRU heap. Insert and eviction also copy O(b) tokens for
any split or merged edge of length b. The heap holds only integer ticks
and is periodically rebuilt to bound stale records. Storage is O(n + s)
for s total edge tokens, excluding user values and outstanding leases.

Example with cached physical block IDs and a longer request

    cache = RadixPrefixCache(max_entries=128)
    cache.insert([1, 2], [17])
    with cache.lease([1, 2, 3]) as lease:
        blocks = lease.value
        remaining = [1, 2, 3][len(lease.matched_tokens):]

CLI demo from the repository root, with sample keys (1, 2) and (1, 2, 3, 4)

    python -B python/cuda_a770/_radix_prefix_cache.py 1 2 3

Run the CPU-only tests from the repository root

    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p test_radix_prefix_cache.py -v

The 500-token stress test times 100 deep prefix queries, 499 leaf evictions
with edge merges and 100 exact queries on the compressed path. The combined
time limit is 0.5 seconds, excluding tree construction.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from heapq import heapify, heappop, heappush


@dataclass(slots=True, eq=False)
class _Node:
    label: tuple[int, ...]
    parent: _Node | None
    children: dict[int, _Node] = field(default_factory=dict)
    has_value: bool = False
    value: object | None = None
    last_used: int = 0
    pins: int = 0


@dataclass(frozen=True, slots=True)
class PrefixMatch:
    """Snapshot of the deepest complete entry, with a path even for stored None."""

    length: int
    value: object | None
    path: tuple[int, ...] | None

    @property
    def found(self) -> bool:
        return self.path is not None


@dataclass(frozen=True, slots=True)
class LookupResult:
    """matched_len includes partial edges. Only prefix.length is reusable."""

    matched_len: int
    prefix: PrefixMatch


@dataclass(slots=True)
class _Walk:
    node: _Node  # Last fully traversed node.
    depth: int
    partial: int  # Additional tokens matched inside an outgoing edge.
    best: _Node | None
    best_depth: int


def _key(tokens: Sequence[int]) -> tuple[int, ...]:
    if isinstance(tokens, str) or not isinstance(tokens, Sequence):
        raise TypeError("expected a sequence of integer IDs")
    key = tuple(tokens)
    for token in key:
        if not isinstance(token, int) or isinstance(token, bool):
            raise TypeError("IDs must be integers other than bool")
        hash(token)  # An int subclass can disable hashing.
    return key


class PrefixLease:
    """A single pin. Explicit release and context exit each consume it once."""

    __slots__ = ("matched_tokens", "value", "_pin")

    def __init__(self, cache: RadixPrefixCache, node: _Node, path: tuple[int, ...]) -> None:
        self.matched_tokens = path
        self.value = node.value
        self._pin: tuple[RadixPrefixCache, _Node] | None = (cache, node)

    def __copy__(self) -> PrefixLease:
        # A copied handle must observe the same single release as the original.
        return self

    def __deepcopy__(self, memo: dict[int, object]) -> PrefixLease:
        return self

    def release(self) -> None:
        if self._pin is None:
            raise RuntimeError("prefix lease already released")
        cache, node = self._pin
        cache._release(node)
        self._pin = None

    def __enter__(self) -> PrefixLease:
        if self._pin is None:
            raise RuntimeError("prefix lease already released")
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.release()


class RadixPrefixCache:
    """An entry-bounded radix tree. Structural nodes do not consume capacity."""

    def __init__(self, max_entries: int | None = None) -> None:
        if max_entries is not None:
            if isinstance(max_entries, bool) or not isinstance(max_entries, int):
                raise TypeError("max_entries must be an integer or None")
            if max_entries <= 0:
                raise ValueError("max_entries must be positive")
        self._max_entries = max_entries
        self._reset()

    def _reset(self) -> None:
        self._root = _Node((), None)
        self._nodes = 1
        self._entries = self._pins = 0
        self._hits = self._misses = self._evictions = self._clock = 0
        self._leaves: dict[int, _Node] = {}
        self._heap: list[int] = []

    @property
    def size(self) -> int:
        return self._entries

    @property
    def stats(self) -> dict[str, int]:
        return {
            "entries": self._entries,
            "nodes": self._nodes,
            "evictions": self._evictions,
            "hits": self._hits,
            "misses": self._misses,
            "clock": self._clock,
        }

    def clear(self) -> None:
        """Discard all entries and statistics unless any lease is active."""
        if self._pins:
            raise RuntimeError("cannot clear a cache with active leases")
        pending = [self._root]
        self._reset()
        while pending:
            node = pending.pop()
            pending.extend(node.children.values())
            node.children.clear()

    def _walk(self, key: tuple[int, ...]) -> _Walk:
        node = self._root
        best = node if node.has_value else None
        depth = best_depth = partial = 0
        while depth < len(key):
            child = node.children.get(key[depth])
            if child is None:
                break
            label = child.label
            limit = min(len(label), len(key) - depth)
            common = 1  # The dictionary lookup matched the first token.
            while common < limit and key[depth + common] == label[common]:
                common += 1
            if common < len(label):
                partial = common
                break
            node = child
            depth += common
            if node.has_value:
                best, best_depth = node, depth
        return _Walk(node, depth, partial, best, best_depth)

    def _offer_leaf(self, node: _Node) -> None:
        if node.has_value and not node.children and not node.pins:
            # All nodes sharing a tick lie on one path. At most one is a leaf.
            self._leaves[node.last_used] = node
            heappush(self._heap, node.last_used)

    def _compact_heap(self) -> None:
        if len(self._heap) > 2 * len(self._leaves) + 32:
            self._heap = list(self._leaves)
            heapify(self._heap)

    def _touch(self, node: _Node) -> None:
        self._clock += 1
        current: _Node | None = node
        while current is not None:
            # An internal node can share its old tick with a live descendant.
            if self._leaves.get(current.last_used) is current:
                del self._leaves[current.last_used]
            current.last_used = self._clock
            current = current.parent
        self._offer_leaf(node)
        self._compact_heap()

    def insert(self, tokens: Sequence[int], value: object) -> None:
        """Insert or replace an entry, then evict eligible leaves to capacity."""
        key = _key(tokens)
        walk = self._walk(key)
        node, depth = walk.node, walk.depth
        existing = depth == len(key) and node.has_value
        if self._entries == self._max_entries and not self._leaves and not existing:
            # Even inserting a shorter prefix could otherwise exceed capacity
            # with no leaf available to remove.
            self._touch(node)
            return

        if walk.partial:
            child = node.children[key[depth]]
            label = child.label
            mid = _Node(label[:walk.partial], node)
            node.children[label[0]] = mid
            child.label = label[walk.partial:]
            child.parent = mid
            mid.children[child.label[0]] = child
            node = mid
            depth += walk.partial
            self._nodes += 1
        if depth < len(key):
            child = _Node(key[depth:], node)
            node.children[child.label[0]] = child
            node = child
            self._nodes += 1
        if not node.has_value:
            node.has_value = True
            self._entries += 1
        node.value = value
        self._touch(node)
        if self._max_entries is not None and self._entries > self._max_entries:
            self.evict_lru()

    def _record_lookup(self, node: _Node | None) -> None:
        if node is None:
            self._misses += 1
        else:
            self._hits += 1
            self._touch(node)

    def lookup_exact(self, tokens: Sequence[int]) -> object | None:
        """Return the exact value, touching the path only for a complete hit."""
        key = _key(tokens)
        walk = self._walk(key)
        node = walk.node if walk.depth == len(key) and walk.node.has_value else None
        self._record_lookup(node)
        return None if node is None else node.value

    def find(self, tokens: Sequence[int], *, touch: bool = True) -> LookupResult:
        """Return the structural match length and the best complete entry."""
        key = _key(tokens)
        walk = self._walk(key)
        node = walk.best
        if touch:
            self._record_lookup(node)
        if node is None:
            prefix = PrefixMatch(0, None, None)
        else:
            prefix = PrefixMatch(walk.best_depth, node.value, key[:walk.best_depth])
        return LookupResult(walk.depth + walk.partial, prefix)

    def longest_prefix_value(self, tokens: Sequence[int]) -> PrefixMatch:
        """Return the longest stored prefix. A root hit has length zero."""
        return self.find(tokens).prefix

    def longest_prefix(self, tokens: Sequence[int]) -> tuple[list[int], int, object | None]:
        """Return the matched entry as a token list, length and value."""
        match = self.longest_prefix_value(tokens)
        return list(match.path or ()), match.length, match.value

    def acquire(self, tokens: Sequence[int]) -> PrefixLease:
        """Pin the longest cached prefix or raise KeyError on a miss."""
        path = self.longest_prefix_value(tokens).path
        if path is None:
            raise KeyError("no cached prefix")
        # A match owns no tree references. Follow only the edge heads on
        # this already validated path, without comparing the labels again.
        node = self._root
        depth = 0
        while depth < len(path):
            node = node.children[path[depth]]
            depth += len(node.label)
        node.pins += 1
        self._pins += 1
        self._leaves.pop(node.last_used, None)
        self._compact_heap()
        return PrefixLease(self, node, path)

    def lease(self, tokens: Sequence[int]) -> PrefixLease:
        """Acquire a lease for use with a with statement."""
        return self.acquire(tokens)

    def _release(self, node: _Node) -> None:
        node.pins -= 1
        self._pins -= 1
        if not node.pins:
            self._offer_leaf(node)

    def evict_lru(self, max_count: int | None = 1) -> int:
        """Remove up to max_count unpinned leaves. None and nonpositive mean zero."""
        if max_count is None:
            return 0
        if isinstance(max_count, bool) or not isinstance(max_count, int):
            raise TypeError("max_count must be an integer or None")
        removed = 0
        while removed < max_count and self._leaves:
            # A touch or a pin can leave an obsolete tick in the heap.
            node = self._leaves.pop(heappop(self._heap), None)
            if node is None:
                continue
            self._remove_leaf(node)
            removed += 1
        self._compact_heap()
        return removed

    def _remove_leaf(self, node: _Node) -> None:
        self._entries -= 1
        self._evictions += 1
        parent = node.parent
        if parent is None:
            node.has_value = False
            node.value = None
            return

        del parent.children[node.label[0]]
        self._nodes -= 1
        if parent.parent is not None and not parent.has_value and len(parent.children) == 1:
            # A structural parent had at least two children before removal.
            # Splice out the unary node, keeping the surviving child's pins.
            child = next(iter(parent.children.values()))
            child.label = parent.label + child.label
            child.parent = parent.parent
            child.parent.children[child.label[0]] = child
            self._nodes -= 1
        else:
            self._offer_leaf(parent)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Show partial and reusable prefix lengths.")
    parser.add_argument("tokens", nargs="*", type=int)
    demo = RadixPrefixCache()
    demo.insert((1, 2), [17])
    demo.insert((1, 2, 3, 4), [17, 23])
    print(demo.find(parser.parse_args().tokens))
