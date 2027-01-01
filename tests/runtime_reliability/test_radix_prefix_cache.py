"""CPU-only radix cache tests against tuple keys and explicit tree invariants."""

import importlib.util
import random
import sys
import unittest
import weakref
from copy import copy, deepcopy
from pathlib import Path
from time import perf_counter


spec = importlib.util.spec_from_file_location(
    "_runtime_reliability_radix_prefix_cache",
    Path(__file__).resolve().parents[2] / "python/cuda_a770/_radix_prefix_cache.py",
)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)
RadixPrefixCache = mod.RadixPrefixCache
PrefixMatch = mod.PrefixMatch


class RadixPrefixCacheTests(unittest.TestCase):
    def _check_tree(self, cache):
        """Reconstruct entries and eligible leaves independently of the indexes."""
        root = cache._root
        self.assertEqual(root.label, ())
        self.assertIsNone(root.parent)
        stack = [(root, ())]
        seen = set()
        entries = {}
        leaves = {}
        pins = 0
        while stack:
            node, path = stack.pop()
            self.assertNotIn(id(node), seen)
            seen.add(id(node))
            self.assertIsInstance(node.label, tuple)
            self.assertGreaterEqual(node.pins, 0)
            pins += node.pins
            if node.has_value:
                self.assertNotIn(path, entries)
                entries[path] = node.value
                if not node.pins and not node.children:
                    self.assertNotIn(node.last_used, leaves)
                    leaves[node.last_used] = node
            else:
                self.assertIsNone(node.value)
                self.assertEqual(node.pins, 0)
                if node is not root:
                    self.assertGreaterEqual(len(node.children), 2)
            first_tokens = set()
            for index, child in node.children.items():
                self.assertIs(child.parent, node)
                self.assertGreater(len(child.label), 0)
                self.assertEqual(index, child.label[0])
                self.assertNotIn(child.label[0], first_tokens)
                first_tokens.add(child.label[0])
                self.assertGreaterEqual(node.last_used, child.last_used)
                stack.append((child, path + child.label))
        self.assertEqual(cache.size, len(entries))
        self.assertEqual(cache.stats["entries"], len(entries))
        self.assertEqual(cache.stats["nodes"], len(seen))
        self.assertEqual(cache._pins, pins)
        self.assertEqual(cache._leaves, leaves)
        self.assertEqual(set(leaves).difference(cache._heap), set())
        return entries

    def test_two_interior_splits_and_update(self):
        cache = RadixPrefixCache()
        a, b, c = (1, 2, 3, 4, 5), (1, 2, 9, 8), (1, 2, 3, 7)
        cache.insert(a, "A")
        original = cache._root.children[1]
        cache.insert(b, "B")
        cache.insert(c, "C")
        common = cache._root.children[1]
        self.assertEqual(common.label, (1, 2))
        self.assertEqual(set(common.children), {3, 9})
        branch = common.children[3]
        self.assertEqual(branch.label, (3,))
        self.assertEqual(set(branch.children), {4, 7})
        self.assertIs(branch.children[4], original)
        self.assertEqual(original.label, (4, 5))
        self.assertEqual(original.last_used, 1)
        self.assertEqual(common.children[9].last_used, 2)
        self.assertEqual(branch.last_used, 3)
        self.assertEqual(cache.stats["nodes"], 6)
        self.assertEqual(cache.lookup_exact(a), "A")
        self.assertEqual(cache.lookup_exact(b), "B")
        self.assertEqual(cache.lookup_exact(c), "C")
        self.assertIsNone(cache.lookup_exact([1, 2, 3]))
        self.assertFalse(cache.longest_prefix_value([1, 2, 3]).found)
        cache.insert((), "root")
        self.assertEqual(cache.longest_prefix_value([1, 2, 3]), PrefixMatch(0, "root", ()))
        cache.insert([1, 2], "base")
        self.assertEqual(cache.longest_prefix_value([1, 2, 3]), PrefixMatch(2, "base", (1, 2)))
        self.assertEqual(cache.stats["nodes"], 6)
        self.assertEqual(cache.size, 5)
        cache.insert(a, "new")
        self.assertEqual(cache.size, 5)
        self.assertEqual(cache.lookup_exact(a), "new")
        self.assertEqual(self._check_tree(cache), {
            a: "new", b: "B", c: "C", (): "root", (1, 2): "base",
        })

    def test_shorter_key_split_and_partial_edge_match(self):
        cache = RadixPrefixCache()
        key = [1, 2, 3, 4, 5]
        cache.insert(key, "long")
        key[0] = 99
        partial = cache.find([1, 2, 3])
        self.assertEqual(partial.matched_len, 3)
        self.assertEqual(partial.prefix, PrefixMatch(0, None, None))
        cache.insert([1, 2], "short")
        self.assertEqual(cache._root.children[1].children[3].label, (3, 4, 5))
        for query in ([1, 2, 3, 4], [1, 2, 3, 4, 8]):
            self.assertIsNone(cache.lookup_exact(query))
            result = cache.find(query)
            self.assertEqual(result.matched_len, 4)
            self.assertEqual(result.prefix, PrefixMatch(2, "short", (1, 2)))
            self.assertEqual(cache.longest_prefix_value(query).length, 2)
            self.assertEqual(cache.longest_prefix(query), ([1, 2], 2, "short"))
        self.assertEqual(cache.lookup_exact((1, 2, 3, 4, 5)), "long")
        self.assertEqual(cache.find((1, 2, 3, 4, 5, 6)).matched_len, 5)
        self.assertEqual(cache.longest_prefix_value((1, 2, 3, 4, 5, 6)).length, 5)

    def test_empty_key_and_none_are_entries(self):
        cache = RadixPrefixCache()
        self.assertIsNone(cache.lookup_exact(()))
        self.assertEqual(cache.find([]).prefix, PrefixMatch(0, None, None))
        with self.assertRaises(KeyError):
            cache.acquire([8])
        self.assertEqual(cache.stats["misses"], 3)
        self.assertEqual(cache.stats["clock"], 0)
        cache.insert([], None)
        self.assertEqual(cache.size, 1)
        self.assertIsNone(cache.lookup_exact(()))
        self.assertEqual(cache.stats["hits"], 1)
        self.assertEqual(cache.longest_prefix_value([9]), PrefixMatch(0, None, ()))
        with cache.lease([9]) as root_lease:
            self.assertEqual(root_lease.matched_tokens, ())
            self.assertIsNone(root_lease.value)
            self.assertEqual(cache.evict_lru(), 0)
        cache.insert((), "root")
        cache.insert((9,), None)
        self.assertEqual(cache.size, 2)
        self.assertEqual(cache.lookup_exact([]), "root")
        self.assertEqual(cache.longest_prefix_value([9, 8]), PrefixMatch(1, None, (9,)))
        self.assertEqual(cache.evict_lru(2), 2)
        self.assertEqual(cache.size, 0)
        self.assertEqual(cache.stats["nodes"], 1)
        self.assertFalse(cache.find(()).prefix.found)

    def test_lru_order_peek_and_unpin_recency(self):
        cache = RadixPrefixCache(max_entries=3)
        for i, value in enumerate("ABC"):
            cache.insert([i], value)
        self.assertEqual([cache._root.children[i].last_used for i in range(3)], [1, 2, 3])
        self.assertEqual(cache.lookup_exact([0]), "A")
        before = cache.stats
        self.assertEqual(cache.find([1], touch=False).prefix.value, "B")
        self.assertFalse(cache.find([9], touch=False).prefix.found)
        self.assertEqual(cache.stats, before)
        cache.insert([3], "D")
        self.assertEqual(cache.stats, {
            "entries": 3, "nodes": 4, "evictions": 1, "hits": 1, "misses": 0, "clock": 5,
        })
        self.assertIsNone(cache.lookup_exact([1]))
        self.assertEqual(self._check_tree(cache), {(0,): "A", (2,): "C", (3,): "D"})
        cache.insert([1], "B")
        lease = cache.acquire([1, 8])
        self.assertEqual(lease.matched_tokens, (1,))
        self.assertEqual(lease.value, "B")
        self.assertEqual(cache._root.children[1].pins, 1)
        self.assertEqual(cache.lookup_exact([0]), "A")
        self.assertEqual(cache.lookup_exact([3]), "D")
        cache.insert([4], "E")
        self.assertEqual(self._check_tree(cache), {(1,): "B", (3,): "D", (4,): "E"})
        lease.release()
        self.assertEqual(cache._root.children[1].pins, 0)
        self.assertEqual(cache.evict_lru(), 1)
        self.assertIsNone(cache.lookup_exact([1]))
        self.assertEqual(cache.stats["evictions"], 4)
        with self.assertRaises(RuntimeError):
            lease.release()

    def test_nonleaf_pins_protect_ancestors_and_clear(self):
        cache = RadixPrefixCache()
        for depth in range(5):
            cache.insert(tuple(range(depth)), depth)
        first = cache.acquire([0, 1, 7])
        second = cache.acquire([0, 1])
        target = cache._root.children[0].children[1]
        self.assertEqual(target.pins, 2)
        self.assertEqual(target.parent.pins, 0)
        self.assertEqual(cache._root.pins, 0)
        self.assertEqual(cache.evict_lru(20), 2)
        self.assertEqual(self._check_tree(cache), {(): 0, (0,): 1, (0, 1): 2})
        first.release()
        self.assertEqual(target.pins, 1)
        self.assertEqual(cache.evict_lru(20), 0)
        before = cache.stats
        with self.assertRaises(RuntimeError):
            cache.clear()
        self.assertEqual(cache.stats, before)
        self.assertEqual(cache.lookup_exact(second.matched_tokens), 2)
        second.release()
        self.assertEqual(cache.evict_lru(), 1)
        self.assertEqual(cache.lookup_exact((0,)), 1)
        cache.clear()
        self.assertEqual(cache.stats, {
            "entries": 0, "nodes": 1, "evictions": 0, "hits": 0, "misses": 0, "clock": 0,
        })
        self.assertEqual(self._check_tree(cache), {})
        cache.insert((), "fresh")
        self.assertEqual(cache.lookup_exact(()), "fresh")

    def test_lease_survives_splits_merges_and_context_exception(self):
        cache = RadixPrefixCache()
        key = (5, 6, 7, 8, 9)
        blocks = [24, 25]
        cache.insert(key, blocks)
        original = cache._root.children[5]
        with self.assertRaisesRegex(ValueError, "request failed"):
            with cache.lease(key + (10,)) as lease:
                self.assertEqual(lease.matched_tokens, key)
                self.assertIs(lease.value, blocks)
                cache.insert((5, 6, 0), "other")
                cache.insert((5, 6, 7, 1), "third")
                self.assertEqual(original.label, (8, 9))
                self.assertEqual(original.pins, 1)
                self.assertEqual(cache.evict_lru(10), 2)
                self.assertIs(cache._root.children[5], original)
                self.assertEqual(original.label, key)
                self.assertEqual(cache.stats["nodes"], 2)
                self.assertIs(cache.lookup_exact(key), blocks)
                cache.insert(key, [42])
                self.assertIs(lease.value, blocks)
                self.assertEqual(cache.lookup_exact(key), [42])
                self.assertEqual(cache.evict_lru(), 0)
                raise ValueError("request failed")
        self.assertEqual(original.pins, 0)
        self.assertEqual(cache.evict_lru(10), 1)
        with self.assertRaises(RuntimeError):
            lease.release()
        self.assertEqual(self._check_tree(cache), {})

    def test_clear_and_release_detach_old_references(self):
        class Payload:
            pass

        cache = RadixPrefixCache()
        old_cache = weakref.ref(cache)
        payload = Payload()
        old_payload = weakref.ref(payload)
        cache.insert([1, 2, 3], payload)
        cache.insert([1, 2, 4], 42)
        del payload
        self.assertIsNotNone(old_payload())
        lease = cache.acquire([1, 2, 4])
        lease.release()
        cache.clear()
        self.assertIsNone(old_payload())
        del cache
        self.assertIsNone(old_cache())
        self.assertEqual(lease.value, 42)

    def test_capacity_with_no_available_victim(self):
        cache = RadixPrefixCache(max_entries=1)
        cache.insert([1, 2, 3], "held")
        with cache.lease([1, 2, 3, 4]) as lease:
            for key in ((), (1, 2), (1, 3), (1, 2, 3, 4), (4,)):
                cache.insert(key, "new")
                self.assertEqual(cache.size, 1)
                self.assertIsNone(cache.lookup_exact(key))
                self.assertEqual(cache.lookup_exact(lease.matched_tokens), "held")
            self.assertEqual(cache.stats["evictions"], 0)
            cache.insert(lease.matched_tokens, "replacement")
            self.assertEqual(cache.lookup_exact(lease.matched_tokens), "replacement")
        cache.insert([1, 2, 3, 4], "extension")
        self.assertEqual(cache.stats["evictions"], 1)
        self.assertEqual(self._check_tree(cache), {(1, 2, 3): "replacement"})
        cache.insert([1], "short")
        self.assertEqual(self._check_tree(cache), {(1,): "short"})

    def test_manual_eviction_promotes_parents_in_clock_order(self):
        cache = RadixPrefixCache()
        cache.insert((1,), "parent")
        cache.insert((1, 2), "child")
        cache.insert((8,), "other")
        self.assertEqual(cache.evict_lru(None), 0)
        self.assertEqual(cache.evict_lru(0), 0)
        self.assertEqual(cache.evict_lru(-7), 0)
        self.assertEqual(cache.size, 3)
        self.assertEqual(cache.evict_lru(2), 2)
        self.assertEqual(self._check_tree(cache), {(8,): "other"})
        cache.insert((1,), "parent")
        cache.insert((1, 2), "child")
        self.assertEqual(cache.longest_prefix_value((8, 1)).value, "other")
        self.assertEqual(cache.lookup_exact((1,)), "parent")
        self.assertEqual(cache.evict_lru(2), 2)
        self.assertEqual(self._check_tree(cache), {(1,): "parent"})
        self.assertEqual(cache.evict_lru(100), 1)
        self.assertEqual(cache.evict_lru(), 0)

    def test_validation_before_mutation(self):
        for count in (-1, 0):
            with self.assertRaises(ValueError):
                RadixPrefixCache(count)
        for count in (True, 1.5, "3"):
            with self.assertRaises(TypeError):
                RadixPrefixCache(count)

        class UnhashableInt(int):
            __hash__ = None

        cache = RadixPrefixCache()
        cache.insert((-7, 0, 1 << 80), 12)
        before = cache.stats
        queries = (cache.find, cache.lookup_exact, cache.longest_prefix_value, cache.acquire)
        for bad in (True, False, 1.0, None, [], "2", UnhashableInt(2)):
            key = [-7, 1, bad]
            with self.assertRaises(TypeError):
                cache.insert(key, 40)
            for query in queries:
                with self.assertRaises(TypeError):
                    query(key)
        for bad in (None, "", "12", 3, {1, 2}):
            with self.assertRaises(TypeError):
                cache.insert(bad, 0)
        with self.assertRaises(TypeError):
            cache.evict_lru(1.5)
        self.assertEqual(cache.stats, before)
        self.assertEqual(cache.lookup_exact([-7, 0, 1 << 80]), 12)
        self.assertEqual(cache.size, 1)

    def test_deep_tree_and_repeated_touches(self):
        cache = RadixPrefixCache()
        key = tuple(range(1100))
        for depth in range(1, len(key) + 1):
            cache.insert(key[:depth], depth)
        self.assertEqual(cache.stats["nodes"], 1101)
        self.assertEqual(cache.longest_prefix_value(key + (1100,)).length, 1100)
        self.assertEqual(cache.evict_lru(1099), 1099)
        self.assertEqual(self._check_tree(cache), {(0,): 1})
        for _ in range(200):
            self.assertEqual(cache.lookup_exact((0,)), 1)
        self.assertLess(len(cache._heap), 40)
        self.assertEqual(cache.evict_lru(2), 1)
        self.assertEqual(cache.stats["nodes"], 1)

    def test_random_dictionary_differential_2000_steps(self):
        rng = random.Random(71043)
        cache = RadixPrefixCache()
        ref_dict = {}
        keys = []
        for step in range(2000):
            length = rng.randrange(31)
            query = tuple(rng.randrange(8) for _ in range(length))
            if keys and rng.randrange(3) == 0:
                # Sample exact hits, extensions and cuts inside existing edges.
                source = rng.choice(keys)
                query = source if rng.randrange(2) else (source + query)[:length]
            if rng.randrange(3) == 0:
                value = None if step % 17 == 0 else step
                cache.insert(list(query), value)
                if query not in ref_dict:
                    keys.append(query)
                ref_dict[query] = value

            self.assertEqual(cache.lookup_exact(query), ref_dict.get(query), step)
            best = max(
                (key for key in ref_dict if query[:len(key)] == key),
                key=len,
                default=None,
            )
            match = cache.longest_prefix_value(query)
            self.assertEqual(match.length, 0 if best is None else len(best), step)
            self.assertEqual(match.path, best, step)
            self.assertEqual(match.found, best is not None, step)
            self.assertEqual(match.value, ref_dict.get(best), step)
            self.assertEqual(cache.size, len(ref_dict), step)
            if step % 200 == 199:
                self.assertEqual(self._check_tree(cache), ref_dict)
        self.assertGreater(len(ref_dict), 400)
        self.assertEqual(cache.stats["hits"] + cache.stats["misses"], 4000)
        self.assertEqual(cache.stats["evictions"], 0)

    def test_random_churn_preserves_live_leases_and_ancestors(self):
        rng = random.Random(23291)
        cache = RadixPrefixCache(10)
        protected = {
            (): "root",
            (1,): "parent",
            (1, 2, 3, 4): "left",
            (1, 2, 7): "right",
        }
        for key, value in protected.items():
            cache.insert(key, value)
        leases = [cache.acquire((1, 2, 3, 4, 8)), cache.acquire((1, 2, 7, 9))]
        for step in range(500):
            key = rng.choice(leases).matched_tokens
            cut = rng.randrange(len(key) + 1)
            new_key = key[:cut] + tuple(rng.randrange(8) for _ in range(rng.randrange(1, 8)))
            if new_key not in protected:
                cache.insert(new_key, step)
                # A new complete key can end above either pinned node.
                if any(lease.matched_tokens[:len(new_key)] == new_key for lease in leases):
                    protected[new_key] = step
            if rng.randrange(5) == 0:
                cache.evict_lru(rng.randrange(1, 6))
            self.assertLessEqual(cache.size, 10)
            for lease in leases:
                self.assertEqual(cache.lookup_exact(lease.matched_tokens), lease.value)
            entries = self._check_tree(cache)
            for path, value in protected.items():
                self.assertEqual(entries[path], value)
        self.assertGreater(cache.stats["evictions"], 200)
        cache.evict_lru(100)
        self.assertEqual(self._check_tree(cache), protected)
        right = leases[1].matched_tokens
        remaining = {k: v for k, v in protected.items() if right[:len(k)] == k}
        leases[0].release()
        self.assertEqual(cache.evict_lru(100), len(protected) - len(remaining))
        self.assertEqual(self._check_tree(cache), remaining)
        self.assertEqual(cache.lookup_exact(leases[1].matched_tokens), "right")
        leases[1].release()
        self.assertEqual(cache.evict_lru(100), len(remaining))
        self.assertEqual(self._check_tree(cache), {})

    def test_single_entry_capacity_and_overwrite_recency(self):
        a, b, c = (1, 2, 3), (1, 2, 4), (1, 2, 5)
        single = RadixPrefixCache(max_entries=1)
        single.insert(a, 10)
        single.insert(a, 11)
        self.assertEqual(single.size, 1)
        self.assertEqual(single.stats["clock"], 2)
        self.assertEqual(single.stats["evictions"], 0)
        self.assertEqual(single.lookup_exact(a), 11)
        single.insert(b, 20)
        self.assertEqual(single.stats["evictions"], 1)
        self.assertEqual(single.stats["nodes"], 2)
        self.assertIsNone(single.lookup_exact(a))
        self.assertEqual(self._check_tree(single), {b: 20})

        # Two eligible leaves distinguish an update from an ordinary overwrite
        # that leaves the old timestamp unchanged. Do no reads before inserting C.
        cache = RadixPrefixCache(max_entries=2)
        cache.insert(a, 10)
        cache.insert(b, 20)
        cache.insert(a, 11)
        self.assertEqual(cache.size, 2)
        self.assertEqual(cache.stats["evictions"], 0)
        self.assertEqual(cache._root.children[1].children[3].last_used, 3)
        cache.insert(c, 30)
        self.assertEqual(cache.stats["evictions"], 1)
        self.assertIsNone(cache.lookup_exact(b))
        self.assertEqual(self._check_tree(cache), {a: 11, c: 30})

    def test_exception_releases_only_its_own_pin_once(self):
        cache = RadixPrefixCache(max_entries=1)
        cache.insert((7, 8), "blocks")
        other = cache.acquire((7, 8))
        target = cache._root.children[7]
        with self.assertRaisesRegex(LookupError, "request aborted"):
            with cache.lease((7, 8, 9)) as lease:
                self.assertEqual(lease.matched_tokens, (7, 8))
                self.assertEqual((target.pins, cache._pins), (2, 2))
                alias = copy(lease)
                self.assertIs(deepcopy(lease), lease)
                raise LookupError("request aborted")
        self.assertEqual((target.pins, cache._pins), (1, 1))
        with self.assertRaises(RuntimeError):
            lease.release()
        # Copying a handle did not acquire another pin. It cannot release
        # the pin held by the outstanding independent request.
        with self.assertRaises(RuntimeError):
            alias.release()
        self.assertEqual((target.pins, cache._pins), (1, 1))
        self.assertEqual(cache.evict_lru(), 0)
        other.release()
        self.assertEqual((target.pins, cache._pins), (0, 0))
        with self.assertRaises(RuntimeError):
            other.release()
        self.assertEqual(cache.evict_lru(), 1)

    def test_root_key_update_during_lease_and_fallback(self):
        cache = RadixPrefixCache(max_entries=2)
        cache.insert((), "initial")
        self.assertEqual(cache.lookup_exact(()), "initial")
        with cache.lease(()) as lease:
            self.assertEqual(lease.matched_tokens, ())
            self.assertEqual(cache._root.pins, 1)
            cache.insert((), "updated")
            self.assertEqual(cache.size, 1)
            self.assertEqual(cache.lookup_exact(()), "updated")
            self.assertEqual(lease.value, "initial")
            cache.insert((5, 6, 7), "child")
            with cache.lease((5, 6)) as fallback:
                self.assertEqual(fallback.matched_tokens, ())
                self.assertEqual(fallback.value, "updated")
                self.assertEqual(cache._root.pins, 2)
                self.assertEqual(cache.evict_lru(2), 1)
            self.assertEqual(cache._root.pins, 1)
            self.assertEqual(cache.evict_lru(), 0)
        self.assertEqual(cache._root.pins, 0)
        self.assertEqual(cache.longest_prefix_value((99,)), PrefixMatch(0, "updated", ()))
        self.assertEqual(cache.evict_lru(), 1)
        self.assertIsNone(cache.lookup_exact(()))
        with self.assertRaises(KeyError):
            cache.acquire(())
        self.assertEqual(self._check_tree(cache), {})

    def test_all_leaves_pinned_then_selectively_released(self):
        cache = RadixPrefixCache(max_entries=3)
        keys = [(3, 4, 5), (3, 4, 6), (3, 7)]
        for index, key in enumerate(keys):
            cache.insert(key, index)
        leases = [cache.acquire(key) for key in keys]
        before = cache.stats
        self.assertEqual(cache.evict_lru(100), 0)
        self.assertEqual(cache.stats, before)
        self.assertEqual(self._check_tree(cache), dict(zip(keys, range(3))))
        leases[1].release()
        self.assertEqual(cache.evict_lru(100), 1)
        self.assertIsNone(cache.lookup_exact(keys[1]))
        self.assertEqual(self._check_tree(cache), {keys[0]: 0, keys[2]: 2})
        self.assertEqual(cache.evict_lru(), 0)
        leases[2].release()
        leases[0].release()
        self.assertEqual(cache.evict_lru(), 1)
        self.assertEqual(self._check_tree(cache), {keys[2]: 2})
        self.assertEqual(cache.evict_lru(100), 1)
        self.assertEqual(cache.stats["evictions"], 3)
        self.assertEqual(cache.stats["nodes"], 1)

    def test_500_token_path_before_and_after_merging(self):
        key = tuple(range(500))
        request = key + (500,)
        cache = RadixPrefixCache()
        cache.insert(key, "full")
        original = cache._root.children[0]
        self.assertEqual(original.label, key)
        for depth in range(1, 500):
            cache.insert(key[:depth] + (-1,), depth)
        self.assertEqual(cache.stats["nodes"], 1000)
        self.assertEqual(original.label, (499,))
        self.assertEqual(cache.lookup_exact(key), "full")

        start = perf_counter()
        deep = [cache.longest_prefix_value(request) for _ in range(100)]
        removed = cache.evict_lru(499)
        merged = [cache.lookup_exact(key) for _ in range(100)]
        elapsed = perf_counter() - start

        self.assertEqual(deep, [PrefixMatch(500, "full", key)] * 100)
        self.assertEqual(removed, 499)
        self.assertEqual(merged, ["full"] * 100)
        self.assertIs(cache._root.children[0], original)
        self.assertEqual(original.label, key)
        self.assertEqual(cache.stats["nodes"], 2)
        self.assertEqual(cache.find(key[:-1]).matched_len, 499)
        self.assertFalse(cache.longest_prefix_value(key[:-1]).found)
        self.assertEqual(self._check_tree(cache), {key: "full"})
        self.assertLess(elapsed, 0.5)


if __name__ == "__main__":
    unittest.main()
