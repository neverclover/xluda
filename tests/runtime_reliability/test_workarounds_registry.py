"""CPU-only tests for workaround policies, cache integrity and concurrency."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import itertools
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch


# Load the standalone module without running cuda_a770's optional auto-enable hook.
_PATH = Path(__file__).resolve().parents[2] / "python" / "cuda_a770" / "_workarounds.py"
_SPEC = importlib.util.spec_from_file_location("_workarounds", _PATH)
wa = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(wa)

FP8 = wa.Workaround("fp8", "2.10", "exact", "CUDA_A770_WORKAROUND_FP8")
PROBE_ONLY = wa.Workaround("fallback", "", "emulation", "CUDA_A770_FALLBACK", 2)


class PolicyTests(unittest.TestCase):
    def test_version_order(self):
        pairs = [
            (None, "0"),
            ("", "0.0.0.dev0"),
            ("unknown", "2.8.0+xpu"),
            ("2.8.0+xpu", "2.9"),
            ("2.9", "2.10"),
            ("2.9.9", "2.9.10"),
            ("2.9.11", "2.10.0rc1"),
            ("2.10.0.dev1", "2.10.0a1"),
            ("2.10.0a2", "2.10.0b1"),
            ("2.10.0b1", "2.10.0rc1"),
            ("2.10.0rc2", "2.10.0rc10"),
            ("2.10.0rc1", "2.10.0"),
            ("2.10.0rc1+xpu", "2.10"),
            ("2.10", "2.10.0.post0"),
            ("2.10", "2.11.0.post2"),
            ("2.11.0", "2.11.0.post2"),
            ("2.11.0.post2", "2.11.0.post10"),
            ("2.11.0.post10+xpu", "2.11.1"),
            ("2.99.99", "3"),
        ]
        for left, right in pairs:
            with self.subTest(left=left, right=right):
                self.assertLess(wa.parse_version(left), wa.parse_version(right))
                self.assertTrue(wa.parse_version(right).is_known)
        for bad in (None, "", "unknown", "2..8", "2.9oops", "2.10.0+"):
            with self.subTest(bad=bad):
                self.assertFalse(wa.parse_version(bad).is_known)
                self.assertEqual(wa.parse_version(bad), wa.parse_version(None))
        self.assertEqual(wa.parse_version("2.8.0+xpu"), wa.parse_version("2.8"))
        self.assertEqual(wa.parse_version("2.10.0.0"), wa.parse_version("v2.10"))

    def test_overrides_win_for_every_probe_and_version(self):
        overrides = {"1": True, "on": True, "force": True, "0": False, "off": False}
        for override, version, result in itertools.product(
            overrides, ("unknown", "2.9", "2.10", "2.11.0.post2"), (None, False, True)
        ):
            with self.subTest(override=override, version=version, result=result):
                armed = overrides[override]
                reason = "env_force_on" if armed else "env_force_off"
                self.assertEqual(
                    wa.decide(FP8, version, probe_result=result, env_override=override),
                    wa.Decision(armed, reason),
                )

    def test_default_decisions(self):
        cases = [
            (FP8, "2.10.0+xpu", None, False, "version_fixed_upstream", False),
            (FP8, "2.10", False, False, "version_fixed_upstream", False),
            (FP8, "2.11.0.post2", True, False, "version_fixed_upstream", False),
            (FP8, "unknown", None, True, "conservative_unknown_version", True),
            (FP8, None, False, True, "probe_failed_unknown_version", False),
            (FP8, "", True, True, "conservative_unknown_version", False),
            (FP8, "2.10.0rc1", None, True, "probe_pending_conservative", True),
            (FP8, "2.9", False, True, "probe_failed", False),
            (FP8, "2.9", True, False, "probe_healthy", False),
            (PROBE_ONLY, "3", None, True, "probe_pending_conservative", True),
            (PROBE_ONLY, "3", False, True, "probe_failed", False),
            (PROBE_ONLY, "3", True, False, "probe_healthy", False),
        ]
        for w, version, result, armed, reason, pending in cases:
            for override in (None, "", "auto"):
                with self.subTest(w=w.id, version=version, result=result, override=override):
                    self.assertEqual(
                        wa.decide(w, version, probe_result=result, env_override=override),
                        wa.Decision(armed, reason, pending),
                    )


class CacheAndRegistryTests(unittest.TestCase):
    def setUp(self):
        root = Path(os.environ.get("TEMP") or tempfile.gettempdir()) / "RA2_WORKAROUNDS"
        root.mkdir(parents=True, exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=root)
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.fp = {"torch": "2.9", "driver": {"revision": 1}}
        self.cache = wa.ProbeCache(self.directory, self.fp)

    def test_round_trip_and_canonical_identity(self):
        self.assertIsNone(self.cache.get("fp8", 1))
        self.cache.put("fp8", 1, False, {"message": "unsupported"})
        identity = {"workaround_id": "fp8", "probe_version": 1, "fingerprint": self.fp}
        payload = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
        path = self.directory / (hashlib.sha256(payload).hexdigest() + ".json")
        record = json.loads(path.read_text(encoding="utf-8"))
        self.assertGreater(record["ts"], 0)
        expected = dict(identity, healthy=False, detail={"message": "unsupported"}, ts=record["ts"])
        self.assertEqual(record, expected)
        other = wa.ProbeCache(self.directory, dict(reversed(self.fp.items())))
        self.assertEqual(other.get("fp8", 1), record)
        self.assertIsNone(self.cache.get("fp8", 2))
        self.fp["driver"]["revision"] = 2
        self.assertIsNone(wa.ProbeCache(self.directory, self.fp).get("fp8", 1))
        self.assertEqual(self.cache.get("fp8", 1), record)
        self.cache.put("fp8", 1, True, {})
        self.assertIs(other.get("fp8", 1)["healthy"], True)
        self.assertEqual(list(self.directory.iterdir()), [path])

    def test_corrupt_or_mismatched_record_is_a_miss(self):
        self.cache.put("fp8", 1, True, {})
        path, = self.directory.iterdir()
        record = self.cache.get("fp8", 1)
        for bad in (b"{", b"\xff", b"null", b"[]", b"{}"):
            with self.subTest(bad=bad):
                path.write_bytes(bad)
                self.assertIsNone(self.cache.get("fp8", 1))
        for field, value in [
            ("workaround_id", "other"), ("probe_version", 2), ("probe_version", True),
            ("fingerprint", {"torch": "2.9", "driver": {"revision": True}}),
            ("healthy", 1), ("detail", []), ("detail", {"elapsed": float("nan")}),
            ("ts", "yesterday"),
        ]:
            with self.subTest(field=field, value=value):
                path.write_text(json.dumps({**record, field: value}), encoding="utf-8")
                self.assertIsNone(self.cache.get("fp8", 1))

    def test_failed_replace_keeps_previous_record_and_cleans_up(self):
        self.cache.put("fp8", 1, True, {})
        original = self.cache.get("fp8", 1)
        with patch.object(wa.os, "replace", side_effect=OSError("replace failed")) as replace:
            with self.assertRaises(OSError):
                self.cache.put("fp8", 1, False, {})
        source, destination = map(Path, replace.call_args.args)
        self.assertEqual(source.parent, destination.parent)
        self.assertRegex(source.name, rf"^\.{os.getpid()}\.[^.]+\.tmp$")
        self.assertEqual(list(self.directory.iterdir()), [destination])
        self.assertEqual(self.cache.get("fp8", 1), original)

    def test_evict_by_mtime_and_clear_matching(self):
        cache = wa.ProbeCache(self.directory, self.fp, max_entries=2)
        cache.put("keep", 1, False, {})
        cache.put("old", 1, True, {})
        for path in self.directory.iterdir():
            if json.loads(path.read_text(encoding="utf-8"))["workaround_id"] == "old":
                os.utime(path, (1000000000, 1000000000))
        cache.put("new", 2, True, {})
        self.assertIsNone(cache.get("old", 1))
        self.assertIsNotNone(cache.get("keep", 1))
        cache.clear_matching("keep")
        self.assertIsNone(cache.get("keep", 1))
        self.assertIsNotNone(cache.get("new", 2))
        cache.clear_matching()
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_eight_concurrent_writers(self):
        cache = wa.ProbeCache(self.directory, self.fp, max_entries=11)
        start = threading.Barrier(8, timeout=20)

        def write(worker):
            start.wait()
            for i in range(worker, 50, 8):
                cache.put(str(i), 1, i % 2 == 0, {"i": i})

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(write, range(8)))
        files = list(self.directory.iterdir())
        self.assertEqual(len(files), cache.max_entries)
        for path in files:
            self.assertEqual(path.suffix, ".json")
            record = json.loads(path.read_text(encoding="utf-8"))
            i = record["detail"]["i"]
            self.assertEqual(record, cache.get(str(i), 1))
            self.assertIs(record["healthy"], i % 2 == 0)

    def test_single_flight_with_and_without_disk(self):
        for cache in (self.cache, None):
            with self.subTest(disk=cache is not None):
                registry = wa.WorkaroundRegistry()
                registry.register(FP8)
                start = threading.Barrier(16, timeout=20)
                counter_lock = threading.Lock()
                calls = 0

                def probe(w):
                    nonlocal calls
                    self.assertEqual(w, FP8)
                    with counter_lock:
                        calls += 1
                    time.sleep(0.03)  # Let other callers reach the in-flight probe.
                    return False, {"checked": True}

                def resolve(_):
                    start.wait()
                    return registry.resolve(
                        "2.9", cache, env={}, probe_runner=probe, fingerprint=self.fp
                    )

                with ThreadPoolExecutor(max_workers=16) as pool:
                    results = list(pool.map(resolve, range(16)))
                self.assertEqual(calls, 1)
                self.assertEqual(results, [{"fp8": wa.Decision(True, "probe_failed")}] * 16)
        self.assertIs(self.cache.get("fp8", 1)["healthy"], False)

    def test_overlapping_resolves_share_results_even_after_eviction(self):
        registry = wa.WorkaroundRegistry()
        registry.register(FP8)
        registry.register(PROBE_ONLY)
        cache = wa.ProbeCache(self.directory, self.fp, max_entries=1)
        started = threading.Event()
        resume = threading.Event()
        calls = []

        class DelayedEnv(dict):
            def get(self, name, default=None):
                started.set()
                if not resume.wait(20):
                    raise TimeoutError("other resolution did not finish")
                return super().get(name, default)

        def probe(w):
            calls.append(w.id)
            return True, {}

        with ThreadPoolExecutor(max_workers=1) as pool:
            delayed = pool.submit(registry.resolve, "2.9", cache, DelayedEnv(), probe)
            try:
                self.assertTrue(started.wait(20))
                decisions = registry.resolve("2.9", cache, env={}, probe_runner=probe)
                self.assertIsNone(cache.get("fp8", 1))
            finally:
                resume.set()
            self.assertEqual(delayed.result(), decisions)
        self.assertEqual(calls, ["fp8", "fallback"])

    def test_resolve_skips_unneeded_probes_and_limits_status_fields(self):
        registry = wa.WorkaroundRegistry()
        registry.register(FP8)
        registry.register(PROBE_ONLY)
        env = {PROBE_ONLY.env_var: "off"}
        decisions = registry.resolve("2.10", self.cache, env=env, probe_runner=self.fail)
        self.assertEqual(decisions["fp8"], wa.Decision(False, "version_fixed_upstream"))
        self.assertEqual(decisions["fallback"], wa.Decision(False, "env_force_off"))
        self.assertTrue(registry.resolve("2.9", self.cache, env=env)["fp8"].needs_probe)

        self.cache.put("fallback", 2, True, {"diagnostics": "private"})
        env = {FP8.env_var: "force"}
        decisions = registry.resolve("2.10", self.cache, env=env, probe_runner=self.fail)
        self.assertEqual(wa.status_table(decisions), [
            {"id": "fp8", "armed": True, "reason": "env_force_on", "needs_probe": False},
            {"id": "fallback", "armed": False, "reason": "probe_healthy", "needs_probe": False},
        ])

    def test_registry_fingerprint_and_invalidation(self):
        registry = wa.WorkaroundRegistry()
        registry.register(FP8)
        self.cache.put("fp8", 1, True, {})
        changed = {"torch": "2.9", "driver": {"revision": 2}}
        decisions = registry.resolve(
            "2.9", self.cache, env={}, probe_runner=lambda w: (False, {}), fingerprint=changed
        )
        self.assertTrue(decisions["fp8"].armed)
        self.assertIs(wa.ProbeCache(self.directory, changed).get("fp8", 1)["healthy"], False)
        original = registry.resolve("2.9", self.cache, env={}, probe_runner=self.fail)
        self.assertFalse(original["fp8"].armed)
        self.cache.clear_matching("fp8")
        self.assertTrue(registry.resolve("2.9", self.cache, env={})["fp8"].needs_probe)
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_very_long_version_strings(self):
        local = "2.10.0+" + "xpu" * 10000
        self.assertEqual(wa.parse_version(local), wa.parse_version("2.10"))
        for invalid in ("2." + "0." * 10000 + "?", local + "+", "2.10rc" + "9" * 10000):
            with self.subTest(length=len(invalid)):
                self.assertEqual(wa.parse_version(invalid), wa.parse_version(None))
                decision = wa.decide(FP8, invalid, probe_result=True, env_override=None)
                self.assertEqual(decision, wa.Decision(True, "conservative_unknown_version"))

    def test_empty_override_preserves_fix_and_probe_handling(self):
        registry = wa.WorkaroundRegistry()
        registry.register(FP8)
        registry.register(PROBE_ONLY)
        calls = []

        def probe(w):
            calls.append(w.id)
            return True, {}

        env = {FP8.env_var: "", PROBE_ONLY.env_var: ""}
        decisions = registry.resolve("2.10", env=env, probe_runner=probe)
        self.assertEqual(decisions["fp8"], wa.Decision(False, "version_fixed_upstream"))
        self.assertEqual(decisions["fallback"], wa.Decision(False, "probe_healthy"))
        self.assertEqual(calls, ["fallback"])

    def test_probe_error_is_local_and_retryable(self):
        for cache in (None, self.cache):
            with self.subTest(disk=cache is not None):
                registry = wa.WorkaroundRegistry()
                registry.register(FP8)
                registry.register(PROBE_ONLY)
                calls = []

                def probe(w):
                    calls.append(w.id)
                    if calls == ["fp8"]:
                        raise RuntimeError("private diagnostics")
                    return True, {}

                first = registry.resolve("2.9", cache, env={}, probe_runner=probe)
                self.assertEqual(first["fp8"], wa.Decision(True, "probe_error", needs_probe=True))
                self.assertEqual(first["fallback"], wa.Decision(False, "probe_healthy"))
                self.assertNotIn("private diagnostics", json.dumps(wa.status_table(first)))
                if cache is not None:
                    self.assertIsNone(cache.get("fp8", 1))
                    self.assertIs(cache.get("fallback", 2)["healthy"], True)
                second = registry.resolve("2.9", cache, env={}, probe_runner=probe)
                self.assertEqual(second["fp8"], wa.Decision(False, "probe_healthy"))
                self.assertEqual(calls, ["fp8", "fallback", "fp8"])

    def test_probe_error_shared_only_by_overlapping_calls(self):
        registry = wa.WorkaroundRegistry()
        registry.register(FP8)
        joined = threading.Barrier(16, timeout=20)
        calls = []

        class ConcurrentEnv(dict):
            def get(self, name, default=None):
                # All callers have joined the same batch before the probe can fail.
                joined.wait()
                return super().get(name, default)

        def fail_probe(w):
            calls.append(w.id)
            raise TimeoutError("probe timed out")

        def resolve(_):
            return registry.resolve("unknown", self.cache, ConcurrentEnv(), fail_probe)["fp8"]

        with ThreadPoolExecutor(max_workers=16) as pool:
            decisions = list(pool.map(resolve, range(16)))
        self.assertEqual(calls, ["fp8"])
        self.assertEqual(decisions, [wa.Decision(True, "probe_error", needs_probe=True)] * 16)
        self.assertEqual(list(self.directory.iterdir()), [])
        retry = registry.resolve("unknown", self.cache, env={}, probe_runner=lambda w: (False, {}))
        self.assertEqual(retry["fp8"], wa.Decision(True, "probe_failed_unknown_version"))

    def test_invalid_probe_result_cannot_disarm_a_workaround(self):
        invalid = (("false", {}), (True, []), (True, {"elapsed": float("nan")}),
                   (True, {"value": object()}))
        for cache, result in itertools.product((None, self.cache), invalid):
            with self.subTest(disk=cache is not None, result=result):
                registry = wa.WorkaroundRegistry()
                registry.register(FP8)
                decisions = registry.resolve("2.9", cache, env={}, probe_runner=lambda w: result)
                self.assertEqual(decisions["fp8"], wa.Decision(True, "probe_error", True))
                self.assertEqual(list(self.directory.iterdir()), [])

    def test_probe_interrupt_propagates(self):
        registry = wa.WorkaroundRegistry()
        registry.register(FP8)

        def interrupt(w):
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            registry.resolve("2.9", self.cache, env={}, probe_runner=interrupt)
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_missing_cache_directory_created_on_first_write(self):
        directory = self.directory / "nested" / "probes"
        cache = wa.ProbeCache(directory, self.fp)
        self.assertIsNone(cache.get("fp8", 1))
        cache.clear_matching()
        self.assertFalse(directory.parent.exists())
        cache.put("fp8", 1, True, {"test": "first write"})
        self.assertTrue(directory.is_dir())
        self.assertEqual(cache.get("fp8", 1)["detail"], {"test": "first write"})
        self.assertEqual(len(list(directory.iterdir())), 1)

    def test_small_cache_concurrent_eviction_across_fingerprints(self):
        caches = [wa.ProbeCache(self.directory, {"driver": i}, max_entries=5) for i in range(2)]
        start = threading.Barrier(8, timeout=20)

        def write(worker):
            driver = worker % 2
            start.wait()
            for n in range(8):
                w_id = f"{worker // 2}-{n}"
                caches[driver].put(w_id, 1, driver == 0, {"worker": worker, "n": n})

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(write, range(8)))
        paths = list(self.directory.iterdir())
        self.assertEqual(len(paths), 5)
        for path in paths:
            self.assertRegex(path.name, r"^[0-9a-f]{64}\.json$")
            record = json.loads(path.read_text(encoding="utf-8"))
            worker = record["detail"]["worker"]
            driver = worker % 2
            w_id = f"{worker // 2}-{record['detail']['n']}"
            self.assertEqual(record, caches[driver].get(w_id, 1))
            self.assertIs(record["healthy"], driver == 0)


if __name__ == "__main__":
    unittest.main()
