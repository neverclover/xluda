"""CPU-only wire format, boundary cases and replay checks for C++ cache traces."""

import json
import unittest

from tools.cache_c_golden_vectors import (
    LRU_TRACE_SCHEMA,
    RETRY_TRACE_SCHEMA,
    _replay_retry,
    build_lru_trace_scenarios,
    build_retry_trace_scenarios,
    validate_cache_traces,
)
from tools.cache_fingerprint_retry_model import BoundedLruCache, ModuleLoadError


def by_name(doc):
    return {case["name"]: case for case in doc["scenarios"]}


class TraceDocumentTests(unittest.TestCase):
    def test_lru_determinism_and_json_round_trip(self):
        doc = build_lru_trace_scenarios()
        self.assertEqual(doc, build_lru_trace_scenarios(seed=77, random_count=10))
        self.assertEqual(json.loads(json.dumps(doc, allow_nan=False)), doc)
        self.assertEqual(doc["schema_version"], LRU_TRACE_SCHEMA)
        self.assertEqual(LRU_TRACE_SCHEMA, 1)
        self.assertEqual(len(by_name(doc)), len(doc["scenarios"]))

    def test_retry_determinism_and_json_round_trip(self):
        doc = build_retry_trace_scenarios()
        self.assertEqual(doc, build_retry_trace_scenarios())
        self.assertEqual(json.loads(json.dumps(doc, allow_nan=False)), doc)
        self.assertEqual(doc["schema_version"], RETRY_TRACE_SCHEMA)
        self.assertEqual(RETRY_TRACE_SCHEMA, 1)
        self.assertEqual(len(by_name(doc)), len(doc["scenarios"]))

    def test_seed_controls_only_random_traces(self):
        fixed = build_lru_trace_scenarios(random_count=0)["scenarios"]
        first = build_lru_trace_scenarios(seed=5, random_count=3)["scenarios"]
        second = build_lru_trace_scenarios(seed=6, random_count=3)["scenarios"]
        self.assertEqual(first[:len(fixed)], fixed)
        self.assertEqual(second[:len(fixed)], fixed)
        self.assertEqual(len(first), len(fixed) + 3)
        self.assertNotEqual(first[-1]["ops"], second[-1]["ops"])
        for case in first[len(fixed):]:
            self.assertEqual(len(case["ops"]), 120)
            keys = {op["key"] for op in case["ops"] if op["op"] != "clear"}
            self.assertLessEqual(len(keys), 12)
            self.assertGreater(case["final_stats"]["hits"], 0)

    def test_invalid_random_count(self):
        for count in (-1, True, 1.5):
            with self.subTest(count=count), self.assertRaises(ValueError):
                build_lru_trace_scenarios(random_count=count)

    def test_round_tripped_inputs_replay_without_mutation(self):
        docs = [build_lru_trace_scenarios(), build_retry_trace_scenarios()]
        decoded = json.loads(json.dumps(docs))
        self.assertEqual(validate_cache_traces(*decoded), [])
        self.assertEqual(decoded, docs)


class LruTraceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = by_name(build_lru_trace_scenarios(random_count=0))

    def test_every_step_has_a_typed_snapshot(self):
        for name, case in self.cases.items():
            with self.subTest(name=name):
                states = case["expected_states"]
                self.assertEqual(len(states), len(case["ops"]))
                self.assertEqual(states[-1]["stats"], case["final_stats"])
                for state in states:
                    self.assertEqual(state.keys(), {"return_value", "mru_to_lru", "stats"})
                    self.assertEqual(state["stats"]["size"], len(state["mru_to_lru"]))
                    self.assertTrue(all(type(v) is int for v in state["stats"].values()))

    def test_capacity_one_evicts_on_each_new_key_after_first(self):
        case = self.cases["capacity_one"]
        states = case["expected_states"]
        self.assertEqual([s["mru_to_lru"] for s in states[:3]], [["a"], ["b"], ["c"]])
        self.assertEqual(case["final_stats"]["evictions_events"], 2)
        self.assertEqual(case["final_stats"]["evicted_entries"], 2)
        self.assertIsNone(states[3]["return_value"])
        self.assertEqual(states[4]["return_value"], "3")

    def test_batch_eviction_preserves_survivor_order(self):
        states = self.cases["batch_evict_three"]["expected_states"]
        self.assertEqual(states[5]["mru_to_lru"], ["a", "e", "d", "c", "b"])
        self.assertEqual(states[6]["mru_to_lru"], ["f", "a", "e"])
        self.assertEqual(states[6]["stats"]["evictions_events"], 1)
        self.assertEqual(states[6]["stats"]["evicted_entries"], 3)
        self.assertIsNone(states[7]["return_value"])

    def test_get_promotes_a_and_evicts_b(self):
        case = self.cases["get_promotes"]
        self.assertEqual((case["capacity"], case["evict_count"]), (2, 1))
        states = case["expected_states"]
        self.assertEqual(states[2]["return_value"], "1")
        self.assertEqual(states[3]["mru_to_lru"], ["c", "a"])
        self.assertIsNone(states[4]["return_value"])
        self.assertEqual(states[4]["stats"]["misses"], 1)

    def test_overwrite_promotes_without_evicting(self):
        states = self.cases["overwrite_at_capacity"]["expected_states"]
        self.assertEqual(states[2]["mru_to_lru"], ["a", "b"])
        self.assertEqual(states[2]["stats"]["evicted_entries"], 0)
        self.assertEqual(states[2]["stats"]["puts"], 3)
        self.assertEqual(states[3]["mru_to_lru"], ["c", "a"])
        self.assertEqual(states[4]["return_value"], "new")

    def test_contains_neither_promotes_nor_counts_lookups(self):
        states = self.cases["contains_observes"]["expected_states"]
        self.assertIs(states[2]["return_value"], True)
        self.assertIs(states[3]["return_value"], False)
        for state in states[2:4]:
            self.assertEqual(state["mru_to_lru"], states[1]["mru_to_lru"])
            self.assertEqual(state["stats"], states[1]["stats"])
        self.assertEqual(states[4]["mru_to_lru"], ["c", "b"])

    def test_clear_preserves_counters_and_allows_reinsert(self):
        states = self.cases["clear_keeps_stats"]["expected_states"]
        self.assertEqual(states[5]["mru_to_lru"], [])
        self.assertEqual(states[5]["stats"], {**states[4]["stats"], "size": 0})
        self.assertIsNone(states[6]["return_value"])
        self.assertEqual(states[7]["stats"]["puts"], 4)
        self.assertEqual(states[8]["return_value"], "fresh")

    def test_scan_crosses_default_eviction_boundary(self):
        states = self.cases["scan_300"]["expected_states"]
        self.assertEqual(states[255]["stats"]["size"], 256)
        self.assertEqual(states[256]["stats"]["size"], 193)
        self.assertEqual(states[299]["stats"]["size"], 236)
        self.assertEqual(states[299]["mru_to_lru"][-1], "k64")
        self.assertIsNone(states[300]["return_value"])
        self.assertEqual(states[301]["return_value"], "v64")
        self.assertEqual(states[301]["mru_to_lru"][0], "k64")
        self.assertEqual(states[302]["return_value"], "v299")


class RetryTraceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = by_name(build_retry_trace_scenarios())

    def test_clean_hit_and_cold_miss(self):
        for name, hit, calls in (("hit_ok", True, 0), ("miss_ok", False, 1)):
            with self.subTest(name=name):
                expected = self.cases[name]["expected"]
                self.assertIs(expected["cache_hit_initial"], hit)
                self.assertIs(expected["ok"], True)
                self.assertIsNone(expected["error_code"])
                self.assertEqual(expected["attempts_loader_calls"], 1)
                self.assertEqual(expected["compile_calls"], calls)
                self.assertEqual(expected["loader_received_inputs"], ["v1"])
                self.assertEqual(expected["cache_final"], {"module": "v1"})

    def test_recoverable_hit_loader_receives_recompiled_bytes(self):
        case = self.cases["hit_retry_ok"]
        expected = case["expected"]
        old = case["initial_cache"][case["cache_key"]]
        fresh, = case["compile_outputs"]
        self.assertNotEqual(old, fresh)
        self.assertEqual(expected["loader_received_inputs"], [old, fresh])
        self.assertEqual(expected["cache_final"], {"module": fresh, "other": "keep"})
        self.assertEqual(expected["compile_calls"], 1)
        self.assertEqual(expected["attempts_loader_calls"], 2)
        self.assertIs(expected["ok"], True)

    def test_unlisted_signed_code_keeps_initial_image(self):
        case = self.cases["hit_fatal"]
        expected = case["expected"]
        code = case["loader_script"][0]["error_code"]
        self.assertTrue(code not in case["recoverable_codes"])
        self.assertIs(expected["ok"], False)
        self.assertEqual(expected["error_code"], code)
        self.assertEqual(expected["compile_calls"], 0)
        self.assertEqual(expected["attempts_loader_calls"], 1)
        self.assertEqual(expected["cache_final"], case["initial_cache"])

    def test_recoverable_miss_compiles_twice(self):
        expected = self.cases["miss_retry_ok"]["expected"]
        self.assertIs(expected["cache_hit_initial"], False)
        self.assertIs(expected["ok"], True)
        self.assertEqual(expected["compile_calls"], 2)
        self.assertEqual(expected["attempts_loader_calls"], 2)
        self.assertEqual(expected["loader_received_inputs"], ["v1", "v2"])
        self.assertEqual(expected["cache_final"], {"module": "v2"})

    def test_fatal_miss_keeps_first_build(self):
        expected = self.cases["miss_fatal"]["expected"]
        self.assertIs(expected["ok"], False)
        self.assertEqual(expected["error_code"], 7)
        self.assertEqual(expected["compile_calls"], 1)
        self.assertEqual(expected["attempts_loader_calls"], 1)
        self.assertEqual(expected["cache_final"], {"other": "keep", "module": "v1"})

    def test_second_error_stops_and_keeps_replacement(self):
        for name, calls, code in (
            ("hit_retry_recoverable", 1, 7), ("hit_retry_fatal", 1, 9),
            ("miss_retry_recoverable", 2, -7), ("miss_retry_fatal", 2, 9),
        ):
            with self.subTest(name=name):
                expected = self.cases[name]["expected"]
                self.assertIs(expected["ok"], False)
                self.assertEqual(expected["error_code"], code)
                self.assertEqual(expected["attempts_loader_calls"], 2)
                self.assertEqual(expected["compile_calls"], calls)
                self.assertEqual(expected["loader_received_inputs"], ["v1", "v2"])
                self.assertEqual(expected["cache_final"], {"module": "v2"})


class TraceValidationTests(unittest.TestCase):
    def setUp(self):
        self.lru = build_lru_trace_scenarios(random_count=0)
        self.retry = build_retry_trace_scenarios()
        self.anchor = by_name(self.lru)["get_promotes"]
        self.hit = by_name(self.retry)["hit_retry_ok"]

    def assert_rejected(self, field):
        errors = validate_cache_traces(self.lru, self.retry)
        self.assertTrue(any(field in message for message in errors), errors)

    def test_rejects_reordered_snapshot(self):
        self.anchor["expected_states"][3]["mru_to_lru"].reverse()
        self.assert_rejected("mru_to_lru")

    def test_replays_changed_put_value(self):
        self.anchor["ops"][0]["value"] = "changed"
        self.assert_rejected("return_value")

    def test_rejects_wrong_final_stats(self):
        self.anchor["final_stats"]["hits"] += 1
        self.assert_rejected("final_stats.hits")

    def test_rejects_loader_count(self):
        self.hit["expected"]["attempts_loader_calls"] = 1
        self.assert_rejected("attempts_loader_calls")

    def test_rejects_stale_final_cache(self):
        self.hit["expected"]["cache_final"]["module"] = "v1"
        self.assert_rejected("cache_final")

    def test_rejects_stale_loader_input(self):
        self.hit["expected"]["loader_received_inputs"][1] = "v1"
        self.assert_rejected("loader_received_inputs")

    def test_rejects_bool_in_place_of_count(self):
        self.hit["expected"]["compile_calls"] = True
        self.assert_rejected("compile_calls")

    def test_rejects_exhausted_or_unused_scripts(self):
        for field in ("loader_script", "compile_outputs"):
            for change in ("short", "long"):
                with self.subTest(field=field, change=change):
                    original = self.hit[field]
                    self.hit[field] = original[:-1] if change == "short" else original * 2
                    self.assert_rejected(field)
                    self.hit[field] = original

    def test_reports_invalid_inputs_in_both_documents(self):
        self.anchor["ops"][0]["op"] = "touch"
        self.hit["loader_script"][0]["error_code"] = True
        errors = validate_cache_traces(self.lru, self.retry)
        self.assertTrue(any("ops[0].op" in error for error in errors))
        self.assertTrue(any("loader_script[0].error_code" in error for error in errors))

    def test_rejects_duplicate_names_and_wrong_schema_type(self):
        self.lru["scenarios"].append(self.anchor)
        self.retry["schema_version"] = True
        errors = validate_cache_traces(self.lru, self.retry)
        self.assertTrue(any("name" in error for error in errors))
        self.assertTrue(any("retry.schema_version" in error for error in errors))


class TraceBoundaryTests(unittest.TestCase):
    def test_every_retry_has_one_or_two_loader_calls(self):
        cases = build_retry_trace_scenarios()["scenarios"]
        self.assertGreaterEqual(len(cases), 8)
        for case in cases:
            with self.subTest(name=case["name"]):
                expected = case["expected"]
                calls = expected["attempts_loader_calls"]
                self.assertIs(type(calls), int)
                self.assertIn(calls, (1, 2))
                self.assertEqual(calls, len(expected["loader_received_inputs"]))
                self.assertEqual(calls, len(case["loader_script"]))
                first = case["loader_script"][0]
                retry = first != "OK" and first["error_code"] in case["recoverable_codes"]
                self.assertEqual(calls, 2 if retry else 1)

    def test_loader_script_exhausted_on_second_call(self):
        cases = by_name(build_retry_trace_scenarios())
        for name in ("hit_retry_ok", "miss_retry_ok"):
            with self.subTest(name=name):
                case = cases[name]
                case["loader_script"] = case["loader_script"][:1]
                with self.assertRaisesRegex(ValueError, "^loader_script exhausted$") as caught:
                    _replay_retry(case)
                first_error = caught.exception.__context__
                self.assertIsInstance(first_error, ModuleLoadError)
                self.assertEqual(first_error.code, case["loader_script"][0]["error_code"])

    def test_clear_matches_real_model_before_and_after(self):
        case = by_name(build_lru_trace_scenarios(random_count=0))["clear_keeps_stats"]
        cache = BoundedLruCache(case["capacity"], case["evict_count"])
        for i, step in enumerate(case["ops"]):
            if step["op"] == "clear":
                break
            if step["op"] == "put":
                cache.put(step["key"], step["value"])
            else:
                self.assertEqual(step["op"], "get")
                cache.get(step["key"])
        else:
            self.fail("clear operation missing")
        before = cache.stats()
        self.assertGreater(before["size"], 0)
        self.assertEqual(case["expected_states"][i - 1]["stats"], before)
        cache.clear()
        after = case["expected_states"][i]["stats"]
        self.assertEqual(after, cache.stats())
        self.assertEqual(after["size"], 0)
        for field in ("hits", "misses", "puts"):
            self.assertGreater(before[field], 0)
            self.assertEqual(after[field], before[field])

    def test_random_traces_match_list_and_dict_replay(self):
        doc = build_lru_trace_scenarios(seed=999, random_count=30, random_steps=200)
        cases = [s for s in doc["scenarios"] if s["name"].startswith("random_")]
        self.assertEqual(len(cases), 30)
        for case in cases:
            with self.subTest(name=case["name"]):
                self.assertEqual(len(case["ops"]), 200)
                self.assertEqual(len(case["expected_states"]), 200)
                self.check_naive_replay(case)

    def check_naive_replay(self, case):
        capacity, batch = case["capacity"], case["evict_count"]
        values = {}
        newest_first = []
        stats = {
            "hits": 0, "misses": 0, "puts": 0, "evictions_events": 0,
            "evicted_entries": 0, "size": 0, "capacity": capacity, "evict_count": batch,
        }
        for i, step in enumerate(case["ops"]):
            op, key = step["op"], step["key"]
            result = None
            if op == "put":
                stats["puts"] += 1
                if key in values:
                    newest_first.remove(key)
                elif len(values) == capacity:
                    stats["evictions_events"] += 1
                    for _ in range(batch):
                        del values[newest_first.pop()]
                        stats["evicted_entries"] += 1
                values[key] = step["value"]
                newest_first.insert(0, key)
            elif op == "get":
                if key in values:
                    stats["hits"] += 1
                    result = values[key]
                    newest_first.remove(key)
                    newest_first.insert(0, key)
                else:
                    stats["misses"] += 1
            elif op == "contains":
                result = key in values
            elif op == "clear":
                values.clear()
                newest_first.clear()
            else:
                self.fail(f"unexpected op {op}")
            stats["size"] = len(values)
            state = case["expected_states"][i]
            self.assertIs(type(state["return_value"]), type(result), i)
            self.assertEqual(state["return_value"], result, i)
            self.assertEqual(state["mru_to_lru"], newest_first, i)
            self.assertEqual(state["stats"], stats, i)
        self.assertEqual(case["final_stats"], stats)

    def test_random_steps_require_a_positive_integer(self):
        for count in (0, -1, True, 2.5):
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, "random_steps"):
                build_lru_trace_scenarios(random_steps=count)
        single = build_lru_trace_scenarios(random_count=1, random_steps=1)
        self.assertEqual(len(single["scenarios"][-1]["ops"]), 1)

    def test_rejects_unpaired_surrogates_even_in_unobserved_text(self):
        lru = build_lru_trace_scenarios(random_count=0)
        retry = build_retry_trace_scenarios()
        bad = chr(0xD800)
        # The first value is evicted without a get, so replay alone cannot detect it.
        by_name(lru)["capacity_one"]["ops"][0]["value"] = bad
        hit = by_name(retry)["hit_ok"]
        hit["initial_cache"][bad] = hit["expected"]["cache_final"][bad] = "keep"
        errors = validate_cache_traces(*json.loads(json.dumps([lru, retry])))
        self.assertTrue(any("ops[0].value" in e and "UTF-8" in e for e in errors), errors)
        self.assertTrue(any("initial_cache" in e and "UTF-8" in e for e in errors), errors)

    def test_valid_non_ascii_text_survives_json_round_trip(self):
        lru = build_lru_trace_scenarios(random_count=0)
        retry = build_retry_trace_scenarios()
        text = "\u955c\u50cf\U0001f680"
        by_name(lru)["capacity_one"]["ops"][0]["value"] = text
        hit = by_name(retry)["hit_ok"]
        hit["initial_cache"]["module"] = text
        hit["expected"]["cache_final"]["module"] = text
        hit["expected"]["loader_received_inputs"] = [text]
        self.assertEqual(validate_cache_traces(*json.loads(json.dumps([lru, retry]))), [])


if __name__ == "__main__":
    unittest.main()
