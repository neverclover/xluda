"""CPU-only contracts for binary cache identity, PTX eviction and load retries."""

import hashlib
import random
import unittest
from dataclasses import FrozenInstanceError, replace
from unittest.mock import Mock, call

from tools.cache_fingerprint_retry_model import (
    BoundedLruCache,
    FingerprintInputs,
    ModuleLoadError,
    compute_cache_key,
    load_module_with_retry,
    sha256_hex,
)


class CacheKeyTests(unittest.TestCase):
    def setUp(self):
        self.source = b"kernel void example() {}\n"
        self.fields = {
            "source_sha256": sha256_hex(self.source),
            "target_sm": 86,
            "compiler_fp": "ocloc 1",
            "driver_fp": "umd 2",
            "cache_version": 2,
            "extra_salt": "",
        }

    def test_canonical_json_bytes_include_defaults_and_ascii_escapes(self):
        digest = hashlib.sha256(self.source).hexdigest()
        self.assertEqual(sha256_hex(self.source), digest)
        # Spell out the wire representation independently of the serializer.
        expected = (
            '{"cache_version":2,"compiler_fp":"ocloc \\u03b1","driver_fp":"umd 2",'
            '"extra_salt":"","source_sha256":"' + digest + '","target_sm":86}'
        ).encode("ascii")
        key = compute_cache_key(digest, 86, driver_fp="umd 2", compiler_fp="ocloc \u03b1")
        self.assertEqual(key, hashlib.sha256(expected).hexdigest())
        self.assertRegex(key, r"^[0-9a-f]{64}$")

    def test_recompile_or_relink_with_identical_inputs_reuses_key(self):
        cache_key = compute_cache_key(**self.fields)
        rebuilt_source = bytes(bytearray(self.source))
        rebuilt_key = compute_cache_key(
            sha256_hex(rebuilt_source), 86, driver_fp="umd 2", compiler_fp="ocloc 1"
        )
        self.assertEqual(cache_key, rebuilt_key)
        self.assertEqual(cache_key, compute_cache_key(**dict(reversed(self.fields.items()))))

    def test_each_field_alone_invalidates_key(self):
        baseline = compute_cache_key(**self.fields)
        changes = {
            "source_sha256": sha256_hex(self.source.rstrip()),
            "target_sm": 87,
            "compiler_fp": "ocloc 2",
            "driver_fp": "umd 3",
            "cache_version": 3,
            "extra_salt": "flags\n-O2",
        }
        for field, new_value in changes.items():
            with self.subTest(field=field):
                updated = {**self.fields, field: new_value}
                self.assertNotEqual(baseline, compute_cache_key(**updated))

    def test_inclusive_target_and_version_boundaries(self):
        for sm in (30, 120):
            with self.subTest(sm=sm):
                key = compute_cache_key(**{**self.fields, "target_sm": sm, "cache_version": 1})
                self.assertRegex(key, r"^[0-9a-f]{64}$")

    def test_invalid_key_fields(self):
        class DerivedInt(int):
            pass

        invalid = {
            "source_sha256": (
                None, b"a" * 64, "", "a" * 63, "a" * 65, "A" * 64,
                "0" * 63 + "g", "1" * 64 + "\n", "\u0661" * 64,
            ),
            "target_sm": (True, False, 29, 121, 80.0, "80", None, DerivedInt(80)),
            "compiler_fp": ("", None, b"v", 1),
            "driver_fp": ("", None, b"v", 1),
            "cache_version": (True, False, 0, -1, 2.0, "2", None, DerivedInt(2)),
            "extra_salt": (None, b"salt", 0),
        }
        for field, values in invalid.items():
            for value in values:
                with self.subTest(field=field, value=value):
                    with self.assertRaisesRegex(ValueError, field):
                        compute_cache_key(**{**self.fields, field: value})

    def test_fingerprint_tuple_is_frozen_and_has_fixed_field_order(self):
        inputs = FingerprintInputs("compiler", "umd", "ocloc")
        original = ("compiler", "umd", "ocloc", 2)
        self.assertEqual(inputs.fingerprint_tuple(), original)
        for index, field in enumerate((
            "compiler_version", "umd_driver_version", "ocloc_path_version", "cache_version"
        )):
            with self.subTest(field=field):
                changed = list(original)
                changed[index] = 3 if index == 3 else "updated"
                updated = replace(inputs, **{field: changed[index]})
                self.assertEqual(updated.fingerprint_tuple(), tuple(changed))
        with self.assertRaises(FrozenInstanceError):
            inputs.cache_version = 3


class BoundedLruTests(unittest.TestCase):
    def test_invalid_dimensions(self):
        for invalid in (True, False, -1, 0, 1.0, "1", None):
            with self.subTest(capacity=invalid), self.assertRaisesRegex(ValueError, "capacity"):
                BoundedLruCache(invalid, 1)
            with self.subTest(evict_count=invalid):
                with self.assertRaisesRegex(ValueError, "evict_count"):
                    BoundedLruCache(3, invalid)
        with self.assertRaisesRegex(ValueError, "evict_count"):
            BoundedLruCache(3, 4)

    def test_capacity_one_and_falsey_values(self):
        cache = BoundedLruCache(1, 1)
        for value in (False, 0, "", b"", []):
            cache.put("a", value)
            self.assertIs(cache.get("a"), value)
            self.assertEqual(cache.keys_mru_to_lru(), ["a"])
        self.assertEqual(cache.stats()["evictions_events"], 0)
        cache.put("b", 1)
        self.assertIsNone(cache.get("a"))
        self.assertEqual(cache.keys_mru_to_lru(), ["b"])
        self.assertEqual(cache.stats(), {
            "hits": 5, "misses": 1, "puts": 6, "evictions_events": 1,
            "evicted_entries": 1, "size": 1, "capacity": 1, "evict_count": 1,
        })

    def test_contains_does_not_count_or_promote_but_get_does(self):
        cache = BoundedLruCache(3, 2)
        for key in "abc":
            cache.put(key, key.upper())
        before = cache.stats()
        self.assertTrue(cache.contains("a"))
        self.assertFalse(cache.contains("x"))
        self.assertEqual(cache.stats(), before)
        self.assertEqual(cache.keys_mru_to_lru(), ["c", "b", "a"])
        self.assertEqual(cache.get("a"), "A")
        self.assertIsNone(cache.get("x"))
        self.assertEqual(cache.keys_mru_to_lru(), ["a", "c", "b"])
        cache.put("d", "D")
        self.assertEqual(cache.keys_mru_to_lru(), ["d", "a"])
        self.assertEqual(cache.stats(), {
            "hits": 1, "misses": 1, "puts": 4, "evictions_events": 1,
            "evicted_entries": 2, "size": 2, "capacity": 3, "evict_count": 2,
        })

    def test_full_overwrite_promotes_without_eviction(self):
        cache = BoundedLruCache(3, 3)
        for key in "abc":
            cache.put(key, 1)
        cache.put("a", 2)
        self.assertEqual(cache.keys_mru_to_lru(), ["a", "c", "b"])
        self.assertEqual(cache.stats()["puts"], 4)
        self.assertEqual(cache.stats()["evictions_events"], 0)
        self.assertEqual(cache.get("a"), 2)
        cache.put("d", 3)
        self.assertEqual(cache.keys_mru_to_lru(), ["d"])
        self.assertEqual(cache.stats()["evicted_entries"], 3)

    def test_none_rejected_before_overwrite_or_eviction(self):
        cache = BoundedLruCache(1, 1)
        cache.put("resident", 42)
        before = cache.stats()
        for key in ("resident", "new"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                cache.put(key, None)
            self.assertEqual(cache.stats(), before)
            self.assertEqual(cache.keys_mru_to_lru(), ["resident"])
        self.assertEqual(cache.get("resident"), 42)

    def test_snapshots_are_independent_and_clear_preserves_history(self):
        cache = BoundedLruCache(3, 2)
        for key in "abcd":
            cache.put(key, key)
        cache.get("d")
        cache.get("a")
        before = cache.stats()
        cache.stats().clear()
        cache.keys_mru_to_lru().clear()
        self.assertEqual(cache.stats(), before)
        self.assertEqual(cache.keys_mru_to_lru(), ["d", "c"])
        cache.clear()
        self.assertEqual(len(cache), 0)
        self.assertEqual(cache.keys_mru_to_lru(), [])
        self.assertEqual(cache.stats(), {**before, "size": 0})
        self.assertEqual(before["size"], 2)

    def test_default_batch_evicts_exactly_64_oldest_after_promotion(self):
        cache = BoundedLruCache()
        for key in range(256):
            cache.put(key, key)
        self.assertEqual(cache.stats()["evictions_events"], 0)
        self.assertTrue(cache.contains(1))
        self.assertEqual(cache.get(0), 0)
        cache.put(256, 256)
        self.assertEqual(cache.keys_mru_to_lru(), [256, 0, *range(255, 64, -1)])
        self.assertEqual(cache.stats(), {
            "hits": 1, "misses": 0, "puts": 257, "evictions_events": 1,
            "evicted_entries": 64, "size": 193, "capacity": 256, "evict_count": 64,
        })

    def test_partial_eviction_preserves_relative_order_of_survivors(self):
        for batch in range(1, 7):
            with self.subTest(batch=batch):
                cache = BoundedLruCache(7, batch)
                for key in "abcdefg":
                    cache.put(key, key)
                self.assertEqual(cache.get("b"), "b")
                cache.put("d", "updated")
                self.assertEqual(cache.get("a"), "a")
                before = ["a", "d", "b", "g", "f", "e", "c"]
                self.assertEqual(cache.keys_mru_to_lru(), before)

                cache.put("h", "h")
                self.assertEqual(cache.keys_mru_to_lru(), ["h", *before[:-batch]])
                self.assertEqual(cache.stats()["evictions_events"], 1)
                self.assertEqual(cache.stats()["evicted_entries"], batch)

    def test_reinsert_after_clear_counts_as_new_and_preserves_history(self):
        cache = BoundedLruCache(2, 1)
        for key in "abc":
            cache.put(key, key)
        self.assertEqual(cache.get("b"), "b")
        self.assertIsNone(cache.get("a"))
        cache.clear()
        self.assertEqual(cache.stats(), {
            "hits": 1, "misses": 1, "puts": 3, "evictions_events": 1,
            "evicted_entries": 1, "size": 0, "capacity": 2, "evict_count": 1,
        })
        self.assertIsNone(cache.get("b"))

        # Fill both slots so reinserting the old key must evict a new resident.
        cache.put("x", 1)
        cache.put("y", 2)
        cache.put("b", "fresh")
        self.assertEqual(cache.keys_mru_to_lru(), ["b", "y"])
        self.assertEqual(cache.get("b"), "fresh")
        self.assertEqual(cache.stats(), {
            "hits": 2, "misses": 2, "puts": 6, "evictions_events": 2,
            "evicted_entries": 2, "size": 2, "capacity": 2, "evict_count": 1,
        })

    def test_three_passes_over_320_keys_preserve_recent_192(self):
        cache = BoundedLruCache(256, 64)
        for step in range(3 * 320):
            key = step % 320
            if cache.get(key) is None:
                cache.put(key, key)
            size = cache.stats()["size"]
            self.assertLessEqual(size, 256)
            self.assertGreaterEqual(size, min(step + 1, 192))
            # All resident keys form a suffix of the cyclic access stream.
            expected = [(step - offset) % 320 for offset in range(size)]
            self.assertEqual(cache.keys_mru_to_lru(), expected)

    def test_2000_random_operations_against_list_and_dict(self):
        for capacity, batch in ((1, 1), (3, 2), (256, 64)):
            with self.subTest(capacity=capacity):
                rng = random.Random(2027 + capacity)
                cache = BoundedLruCache(capacity, batch)
                values = {}
                recent = []  # MRU first, with eviction by slicing the tail.
                counts = dict(hits=0, misses=0, puts=0, evictions_events=0, evicted_entries=0)
                for step in range(2000):
                    key = rng.randrange(2 * capacity)
                    op = rng.randrange(1000)
                    if op < 500:
                        value = (key, step)
                        cache.put(key, value)
                        counts["puts"] += 1
                        if key in values:
                            recent.remove(key)
                        elif len(recent) == capacity:
                            for victim in recent[-batch:]:
                                del values[victim]
                            del recent[-batch:]
                            counts["evictions_events"] += 1
                            counts["evicted_entries"] += batch
                        values[key] = value
                        recent.insert(0, key)
                    elif op < 850:
                        self.assertEqual(cache.get(key), values.get(key), step)
                        if key in values:
                            counts["hits"] += 1
                            recent.remove(key)
                            recent.insert(0, key)
                        else:
                            counts["misses"] += 1
                    elif op < 999:
                        self.assertEqual(cache.contains(key), key in values, step)
                    else:
                        cache.clear()
                        recent.clear()
                        values.clear()
                    self.assertEqual(len(cache), len(values), step)
                    self.assertEqual(cache.keys_mru_to_lru(), recent, step)
                    self.assertEqual(cache.stats(), {
                        **counts, "size": len(values), "capacity": capacity, "evict_count": batch,
                    }, step)


class ModuleRetryTests(unittest.TestCase):
    def test_error_code_must_be_integer_and_excludes_bool(self):
        error = ModuleLoadError(0, "bad image")
        self.assertEqual(error.code, 0)
        self.assertEqual(str(error), "bad image")
        for code in (True, False, "7", None, 7.0):
            with self.subTest(code=code), self.assertRaises(ValueError):
                ModuleLoadError(code)

    def test_negative_codes_require_exact_signed_membership(self):
        for code in (-7, -(2 ** 31)):
            with self.subTest(code=code):
                cache = {"kernel": b"old"}
                error = ModuleLoadError(code)
                self.assertEqual(error.code, code)
                compile_fn = Mock(return_value=b"new")
                loader = Mock(side_effect=error)
                with self.assertRaises(ModuleLoadError) as caught:
                    load_module_with_retry(
                        cache, "kernel", compile_fn, loader, recoverable_codes={-code, code + 1}
                    )
                self.assertIs(caught.exception, error)
                loader.assert_called_once_with(b"old")
                compile_fn.assert_not_called()
                self.assertEqual(cache, {"kernel": b"old"})

                loader = Mock(side_effect=[ModuleLoadError(code), "loaded"])
                result = load_module_with_retry(
                    cache, "kernel", compile_fn, loader, recoverable_codes=frozenset({code})
                )
                self.assertEqual(result["attempts"], 2)
                self.assertEqual(result["handle"], "loaded")
                compile_fn.assert_called_once_with()
                self.assertEqual(loader.call_args_list, [call(b"old"), call(b"new")])
                self.assertEqual(cache, {"kernel": b"new"})

    def test_hit_loads_once_without_compiling_and_accepts_zero_handle(self):
        cache = {"kernel": b"cached"}
        compile_fn = Mock()
        loader = Mock(return_value=0)
        result = load_module_with_retry(cache, "kernel", compile_fn, loader)
        self.assertEqual(result, {
            "ok": True, "handle": 0, "cache_hit": True, "attempts": 1,
            "compiled": False, "invalidated_cache": False,
        })
        self.assertIs(result["handle"], loader.return_value)
        compile_fn.assert_not_called()
        loader.assert_called_once_with(b"cached")
        self.assertEqual(cache, {"kernel": b"cached"})

    def test_miss_compiles_and_stores_before_loading(self):
        cache = {}
        handle = object()
        compile_fn = Mock(return_value=b"new")

        def load(image):
            self.assertIs(image, cache["kernel"])
            return handle

        loader = Mock(side_effect=load)
        result = load_module_with_retry(cache, "kernel", compile_fn, loader)
        self.assertEqual(result, {
            "ok": True, "handle": handle, "cache_hit": False, "attempts": 1,
            "compiled": True, "invalidated_cache": False,
        })
        compile_fn.assert_called_once_with()
        loader.assert_called_once_with(b"new")
        self.assertEqual(cache, {"kernel": b"new"})

    def test_recoverable_failure_removes_first_image_before_recompile(self):
        for hit in (True, False):
            with self.subTest(hit=hit):
                cache = {"other": b"keep"}
                if hit:
                    cache["kernel"] = b"old"
                images = iter([b"new"] if hit else [b"old", b"new"])

                def compile_image():
                    self.assertEqual(cache, {"other": b"keep"})
                    return next(images)

                def load(image):
                    self.assertIs(cache["kernel"], image)
                    if image == b"old":
                        raise ModuleLoadError(7)
                    return "loaded"

                compile_fn = Mock(side_effect=compile_image)
                loader = Mock(side_effect=load)
                result = load_module_with_retry(
                    cache, "kernel", compile_fn, loader, recoverable_codes={7}
                )
                self.assertEqual(result, {
                    "ok": True, "handle": "loaded", "cache_hit": hit, "attempts": 2,
                    "compiled": True, "invalidated_cache": True,
                })
                self.assertEqual(compile_fn.call_args_list, [call()] * (1 if hit else 2))
                self.assertEqual(loader.call_args_list, [call(b"old"), call(b"new")])
                self.assertEqual(cache, {"other": b"keep", "kernel": b"new"})

    def test_miss_retry_loads_second_compile_output_and_reuses_it_on_next_hit(self):
        cache = {}
        builds = []
        loads = []

        def compile_image():
            image = f"build {len(builds) + 1}".encode("ascii")
            builds.append(image)
            return image

        def load(image):
            loads.append(image)
            self.assertIs(image, cache["kernel"])
            if image == b"build 1":
                raise ModuleLoadError(7, "first build rejected")
            return "loaded"

        result = load_module_with_retry(
            cache, "kernel", compile_image, load, recoverable_codes={7}
        )
        self.assertEqual(result, {
            "ok": True, "handle": "loaded", "cache_hit": False, "attempts": 2,
            "compiled": True, "invalidated_cache": True,
        })
        self.assertEqual(builds, [b"build 1", b"build 2"])
        self.assertEqual(loads, builds)
        self.assertIs(loads[1], builds[1])
        self.assertIs(cache["kernel"], builds[1])

        hit = load_module_with_retry(cache, "kernel", compile_image, load)
        self.assertTrue(hit["cache_hit"])
        self.assertFalse(hit["compiled"])
        self.assertEqual(len(builds), 2)
        self.assertEqual(loads, [b"build 1", b"build 2", b"build 2"])

    def test_none_handle_on_retry_retains_first_failure_context(self):
        cache = {"kernel": b"old"}
        first = ModuleLoadError(-7, "incompatible image")
        compile_fn = Mock(return_value=b"new")
        loader = Mock(side_effect=[first, None])
        with self.assertRaisesRegex(RuntimeError, "loader_fn") as caught:
            load_module_with_retry(cache, "kernel", compile_fn, loader, recoverable_codes={-7})
        self.assertIs(caught.exception.__context__, first)
        compile_fn.assert_called_once_with()
        self.assertEqual(loader.call_args_list, [call(b"old"), call(b"new")])
        self.assertEqual(cache, {"kernel": b"new"})

    def test_unlisted_failure_preserves_cached_image_exception_and_cause(self):
        cache = {"kernel": b"old"}
        cause = OSError("device unavailable")
        error = ModuleLoadError(13)
        compile_fn = Mock()

        def load(image):
            raise error from cause

        loader = Mock(side_effect=load)
        with self.assertRaises(ModuleLoadError) as caught:
            load_module_with_retry(cache, "kernel", compile_fn, loader, recoverable_codes={7})
        self.assertIs(caught.exception, error)
        self.assertIs(caught.exception.__cause__, cause)
        compile_fn.assert_not_called()
        loader.assert_called_once_with(b"old")
        self.assertEqual(cache, {"kernel": b"old"})

    def test_miss_default_policy_keeps_first_build_and_propagates_error(self):
        cache = {}
        compile_fn = Mock(return_value=b"first")
        error = ModuleLoadError(7)
        loader = Mock(side_effect=error)
        with self.assertRaises(ModuleLoadError) as caught:
            load_module_with_retry(cache, "kernel", compile_fn, loader)
        self.assertIs(caught.exception, error)
        compile_fn.assert_called_once_with()
        loader.assert_called_once_with(b"first")
        self.assertEqual(cache, {"kernel": b"first"})

    def test_second_failure_propagates_with_context_and_never_loads_again(self):
        for hit in (True, False):
            for second_code in (7, 13):
                with self.subTest(hit=hit, second_code=second_code):
                    cache = {"kernel": b"first"} if hit else {}
                    builds = [b"second"] if hit else [b"first", b"second"]
                    compile_fn = Mock(side_effect=builds)
                    first = ModuleLoadError(7)
                    second = ModuleLoadError(second_code)
                    loader = Mock(side_effect=[first, second, "unexpected third load"])
                    with self.assertRaises(ModuleLoadError) as caught:
                        load_module_with_retry(
                            cache, "kernel", compile_fn, loader, recoverable_codes=frozenset({7})
                        )
                    self.assertIs(caught.exception, second)
                    self.assertIs(second.__context__, first)
                    self.assertEqual(compile_fn.call_count, len(builds))
                    self.assertEqual(loader.call_args_list, [call(b"first"), call(b"second")])
                    self.assertEqual(cache, {"kernel": b"second"})

    def test_invalid_compile_output_never_pollutes_cache(self):
        for bad in (b"", None, "text", bytearray(b"image"), memoryview(b"image"), 1):
            for hit in (True, False):
                with self.subTest(output=bad, hit=hit):
                    cache = {"other": b"keep"}
                    if hit:
                        cache["kernel"] = b"old"
                    compile_fn = Mock(return_value=bad)
                    loader = Mock(side_effect=ModuleLoadError(7))
                    with self.assertRaisesRegex(RuntimeError, "compile_fn"):
                        load_module_with_retry(
                            cache, "kernel", compile_fn, loader, recoverable_codes={7}
                        )
                    compile_fn.assert_called_once_with()
                    self.assertEqual(loader.call_args_list, [call(b"old")] if hit else [])
                    self.assertEqual(cache, {"other": b"keep"})

    def test_miss_failed_recompile_leaves_rejected_first_build_absent(self):
        cache = {"other": b"keep"}
        compile_fn = Mock(side_effect=[b"first", b""])
        failure = ModuleLoadError(7)
        loader = Mock(side_effect=failure)
        with self.assertRaisesRegex(RuntimeError, "compile_fn") as caught:
            load_module_with_retry(cache, "kernel", compile_fn, loader, recoverable_codes={7})
        self.assertIs(caught.exception.__context__, failure)
        self.assertEqual(compile_fn.call_args_list, [call(), call()])
        loader.assert_called_once_with(b"first")
        self.assertEqual(cache, {"other": b"keep"})

    def test_only_loader_module_errors_are_candidates_for_retry(self):
        cache = {}
        error = ModuleLoadError(7)
        compile_fn = Mock(side_effect=error)
        loader = Mock()
        with self.assertRaises(ModuleLoadError) as caught:
            load_module_with_retry(cache, "kernel", compile_fn, loader, recoverable_codes={7})
        self.assertIs(caught.exception, error)
        compile_fn.assert_called_once_with()
        loader.assert_not_called()
        self.assertEqual(cache, {})

        cache["kernel"] = b"old"
        error = OSError("unrelated failure")
        loader.side_effect = error
        with self.assertRaises(OSError) as caught:
            load_module_with_retry(cache, "kernel", compile_fn, loader, recoverable_codes={7})
        self.assertIs(caught.exception, error)
        compile_fn.assert_called_once_with()
        loader.assert_called_once_with(b"old")
        self.assertEqual(cache, {"kernel": b"old"})

    def test_none_is_not_a_valid_module_handle(self):
        cache = {"kernel": b"old"}
        compile_fn = Mock()
        loader = Mock(return_value=None)
        with self.assertRaisesRegex(RuntimeError, "loader_fn"):
            load_module_with_retry(cache, "kernel", compile_fn, loader, recoverable_codes={7})
        loader.assert_called_once_with(b"old")
        compile_fn.assert_not_called()
        self.assertEqual(cache, {"kernel": b"old"})

    def test_500_random_error_sequences_against_first_result_rule(self):
        rng = random.Random(807)
        for case in range(500):
            hit = rng.choice((True, False))
            allowed = frozenset(rng.sample(range(4), rng.randrange(5)))
            codes = [rng.choice((None, None, 0, 1, 2, 3, 4)) for _ in range(3)]
            with self.subTest(case=case, hit=hit, allowed=allowed, codes=codes):
                cache = {"other": b"keep"}
                if hit:
                    cache["kernel"] = b"cached"
                compile_fn = Mock(side_effect=[b"build 1", b"build 2"])
                outcomes = [object() if code is None else ModuleLoadError(code) for code in codes]
                loader = Mock(side_effect=outcomes)

                # Select the terminal outcome directly from the first code.
                retry = codes[0] in allowed
                terminal = int(retry)
                images = [b"cached", b"build 1"] if hit else [b"build 1", b"build 2"]
                if codes[terminal] is None:
                    result = load_module_with_retry(
                        cache, "kernel", compile_fn, loader, recoverable_codes=allowed
                    )
                    self.assertEqual(result, {
                        "ok": True, "handle": outcomes[terminal], "cache_hit": hit,
                        "attempts": 1 + terminal, "compiled": retry or not hit,
                        "invalidated_cache": retry,
                    })
                else:
                    with self.assertRaises(ModuleLoadError) as caught:
                        load_module_with_retry(
                            cache, "kernel", compile_fn, loader, recoverable_codes=allowed
                        )
                    self.assertIs(caught.exception, outcomes[terminal])
                self.assertEqual(compile_fn.call_count, int(not hit) + terminal)
                self.assertEqual(loader.call_args_list, [call(i) for i in images[:terminal + 1]])
                self.assertEqual(cache, {"other": b"keep", "kernel": images[terminal]})


if __name__ == "__main__":
    unittest.main()
