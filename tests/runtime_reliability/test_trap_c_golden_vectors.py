"""CPU checks for deterministic trap traces, replay, and C++ embedding."""

import json
import random
import unittest
from copy import deepcopy
from enum import Enum

from tools import trap_c_golden_vectors as vectors


def hand_document():
    return vectors.build_golden_scenarios(num_random_scenarios=0)


class GenerationTests(unittest.TestCase):
    def test_version_and_exact_cpp_mapping(self):
        self.assertEqual(vectors.SCHEMA_VERSION, 1)
        self.assertEqual(vectors.C_OP_MAP, {
            "trap": "a770_test_inject_trap",
            "sync": "cuCtxSynchronize_or_streamSync",
            "get_last_error": "cudaGetLastError",
            "peek_last_error": "cudaPeekAtLastError",
            "set_last_error": "cudaTestSetLastError",
            "reset_context": "cuDevicePrimaryCtxReset",
        })

    def test_same_seed_is_repeatable_and_does_not_change_global_rng(self):
        state = random.getstate()
        first = vectors.build_golden_scenarios(seed=39)
        self.assertEqual(first, vectors.build_golden_scenarios(seed=39))
        self.assertEqual(random.getstate(), state)

    def test_seed_changes_steps_independently_of_scenario_names(self):
        def random_steps(seed):
            doc = vectors.build_golden_scenarios(num_random_scenarios=2, seed=seed)
            return [s["steps"] for s in doc["scenarios"] if s["name"].startswith("rand_")]

        self.assertNotEqual(random_steps(39), random_steps(40))

    def test_default_document_and_random_coverage(self):
        doc = vectors.build_golden_scenarios()
        self.assertEqual(doc["schema_version"], 1)
        self.assertEqual(doc["trap_return_code"], 710)
        names = [s["name"] for s in doc["scenarios"]]
        self.assertEqual(len(names), len(set(names)))
        hand = hand_document()["scenarios"]
        self.assertGreaterEqual(len(hand), 6)
        self.assertEqual(doc["scenarios"][:len(hand)], hand)
        self.assertEqual(names[len(hand):], [f"rand_20270102_{i}" for i in range(12)])
        for scenario in doc["scenarios"][len(hand):]:
            with self.subTest(name=scenario["name"]):
                steps = scenario["steps"]
                self.assertTrue(30 <= len(steps) <= 80)
                self.assertEqual({s["op"] for s in steps}, set(vectors.C_OP_MAP))
                for step in steps:
                    self.assertIs(type(step["thread_id"]), int)
                    self.assertIn(step["thread_id"], range(scenario["initial_threads"]))
                    self.assertEqual("code" in step, step["op"] in ("trap", "set_last_error"))

    def test_invalid_random_parameters(self):
        for kwargs in ({"num_random_scenarios": -1}, {"num_random_scenarios": True},
                       {"seed": None}, {"seed": False}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                vectors.build_golden_scenarios(**kwargs)

    def test_all_steps_have_typed_results_and_normalized_snapshots(self):
        self.assertIn("thread_last_errors", vectors.NORMALIZE_NOTE)
        for scenario in vectors.build_golden_scenarios()["scenarios"]:
            steps = scenario["steps"]
            returns = scenario["expected_returns"]
            states = scenario["expected_snapshots_after_each_step"]
            self.assertEqual(len(steps), len(returns))
            self.assertEqual(len(steps), len(states))
            self.assertEqual(scenario["expected_final_snapshot"], states[-1])
            self.assertIsNot(scenario["expected_final_snapshot"], states[-1])
            for step, result, state in zip(steps, returns, states):
                if step["op"] in ("set_last_error", "reset_context"):
                    self.assertIsNone(result)
                elif step["op"] == "trap":
                    self.assertIs(type(result), bool)
                else:
                    self.assertIs(type(result), int)
                self.assertEqual(state["context_id"], scenario["name"])
                pairs = state["thread_last_errors"]
                self.assertIs(type(pairs), list)
                self.assertEqual([p[0] for p in pairs], sorted({p[0] for p in pairs}))
                for pair in pairs:
                    self.assertIs(type(pair), list)
                    tid, code = pair
                    self.assertIs(type(tid), int)
                    self.assertIs(type(code), int)
                    self.assertNotEqual(code, 0)


class HandScenarioTests(unittest.TestCase):
    def setUp(self):
        self.cases = {s["name"]: s for s in hand_document()["scenarios"]}

    def test_first_writer_keeps_raw_code_and_losers_get_mapped_error(self):
        case = self.cases["hand_first_writer"]
        self.assertEqual([s["code"] for s in case["steps"][:3]], [17, 29, 17])
        self.assertIs(case["expected_returns"][0], True)
        self.assertIs(case["expected_returns"][1], False)
        self.assertIs(case["expected_returns"][2], False)
        state = case["expected_final_snapshot"]
        self.assertEqual(state["trap_flag"], 17)
        self.assertEqual(state["trap_event_count"], 3)
        self.assertEqual(state["thread_last_errors"], [[0, 710], [1, 710], [3, 710]])

    def test_cross_thread_get_does_not_clear_sticky_flag(self):
        case = self.cases["hand_cross_thread_sticky"]
        self.assertEqual([(s["op"], s["thread_id"]) for s in case["steps"]], [
            ("trap", 1), ("get_last_error", 2), ("peek_last_error", 1),
            ("get_last_error", 1), ("sync", 2), ("peek_last_error", 1), ("sync", 1),
        ])
        self.assertEqual(case["expected_returns"], [True, 0, 710, 710, 710, 0, 710])
        self.assertEqual(case["expected_final_snapshot"]["thread_last_errors"], [])
        self.assertEqual(case["expected_final_snapshot"]["trap_flag"], 31)

    def test_clear_on_sync_preserves_slot_and_permits_new_writer(self):
        case = self.cases["hand_clear_on_sync"]
        self.assertEqual(case["sticky_policy"], "clear_on_sync")
        self.assertEqual(case["expected_returns"], [True, 83, 0, 83, True, 83, 0])
        states = case["expected_snapshots_after_each_step"]
        self.assertEqual([s["trap_flag"] for s in states], [11, 0, 0, 0, 47, 0, 0])
        self.assertEqual(states[1]["thread_last_errors"], [[0, 83]])

    def test_consecutive_resets_clear_slots_and_retain_counts(self):
        case = self.cases["hand_reset_twice"]
        self.assertEqual(case["expected_returns"], [True, None, 710, None, None, 0, 0, 0])
        for count, state in enumerate(case["expected_snapshots_after_each_step"][3:5], 1):
            self.assertEqual(state["trap_flag"], 0)
            self.assertEqual(state["thread_last_errors"], [])
            self.assertEqual(state["context_reset_count"], count)
            self.assertEqual(state["trap_event_count"], 1)
            self.assertEqual(state["sync_calls_count"], 1)

    def test_negative_raw_and_mapped_codes_are_distinct(self):
        case = self.cases["hand_negative_code"]
        self.assertEqual(case["expected_final_snapshot"]["trap_flag"], -12)
        self.assertEqual(case["expected_returns"], [True, False, -83, -83])

    def test_setting_and_clearing_slot_leaves_shared_flag(self):
        case = self.cases["hand_set_after_trap"]
        self.assertEqual(case["expected_returns"], [True, None, 7, 710, None, 0, 710])
        self.assertEqual(case["expected_final_snapshot"]["thread_last_errors"], [])
        self.assertTrue(all(s["trap_flag"] == 19 for s in case["expected_snapshots_after_each_step"]))


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.doc = hand_document()
        self.case = self.doc["scenarios"][0]

    def assert_error_at(self, path):
        errors = vectors.validate_golden_document(self.doc)
        self.assertTrue(any(path in error for error in errors), (path, errors))

    def test_valid_document_replays_without_mutation(self):
        doc = vectors.build_golden_scenarios()
        before = deepcopy(doc)
        self.assertEqual(vectors.validate_golden_document(doc), [])
        self.assertEqual(doc, before)

    def test_changed_sync_return(self):
        self.case["expected_returns"][-1] = 0
        self.assert_error_at("scenarios[0].expected_returns[4]")

    def test_boolean_return_cannot_be_replaced_with_equal_integer(self):
        self.case["expected_returns"][1] = 0
        self.assert_error_at("expected_returns[1]")

    def test_deleted_step_breaks_both_lengths(self):
        self.case["steps"].pop()
        self.assert_error_at("expected_returns")
        self.assert_error_at("expected_snapshots_after_each_step")

    def test_zero_boolean_and_missing_trap_codes(self):
        for code in (0, True, None):
            with self.subTest(code=code):
                self.case["steps"][0]["code"] = code
                self.assert_error_at("steps[0].code")
        del self.case["steps"][0]["code"]
        self.assert_error_at("steps[0].code")

    def test_unknown_operation(self):
        self.case["steps"][0]["op"] = "device_trap"
        self.assert_error_at("steps[0].op")

    def test_duplicate_name(self):
        self.doc["scenarios"].append(deepcopy(self.case))
        self.assert_error_at("name")

    def test_invalid_schema_version(self):
        for version in (2, True, 1.0):
            with self.subTest(version=version):
                self.doc["schema_version"] = version
                self.assert_error_at("schema_version")

    def test_invalid_top_level_and_scenario_mappings(self):
        for target in (self.doc, self.case):
            for code in (0, False, -1.0):
                with self.subTest(code=code):
                    target["trap_return_code"] = code
                    self.assert_error_at("trap_return_code")
            target["trap_return_code"] = 710

    def test_invalid_policy(self):
        self.case["sticky_policy"] = "clear_on_get"
        self.assert_error_at("sticky_policy")

    def test_boolean_thread_and_set_error_codes(self):
        self.case["steps"][0]["thread_id"] = False
        self.assert_error_at("steps[0].thread_id")
        case = next(s for s in self.doc["scenarios"] if s["name"] == "hand_set_after_trap")
        case["steps"][1]["code"] = True
        self.assert_error_at("steps[1].code")

    def test_replay_detects_intermediate_snapshot_change(self):
        self.case["expected_snapshots_after_each_step"][1]["trap_flag"] = 29
        self.assert_error_at("expected_snapshots_after_each_step[1]")

    def test_replay_detects_consistent_but_wrong_final_snapshots(self):
        final = self.case["expected_final_snapshot"]
        final["thread_last_errors"][0][0] = False
        self.case["expected_snapshots_after_each_step"][-1] = deepcopy(final)
        self.assert_error_at("expected_final_snapshot")
        self.assert_error_at("expected_snapshots_after_each_step[4]")

    def test_malformed_containers_return_diagnostics(self):
        for scenarios in (None, {}, [], [None], [{}]):
            with self.subTest(scenarios=scenarios):
                self.doc["scenarios"] = scenarios
                self.assert_error_at("scenarios")


class RenderingTests(unittest.TestCase):
    def test_canonical_json_round_trip(self):
        doc = vectors.build_golden_scenarios()
        payload = vectors.render_json()
        self.assertEqual(payload, json.dumps(doc, sort_keys=True, indent=2, ensure_ascii=True))
        decoded = json.loads(payload)
        self.assertEqual(decoded, doc)
        self.assertEqual(vectors.validate_golden_document(decoded), [])

    def test_custom_document_uses_ascii_and_respects_empty_dict(self):
        self.assertEqual(vectors.render_json({}), "{}")
        self.assertEqual(vectors.render_json({"z": "雪", "a": 1}),
                         '{\n  "a": 1,\n  "z": "\\u96ea"\n}')

    def test_header_structure_and_exact_raw_payload(self):
        doc = hand_document()
        header = vectors.render_cpp_header_stub(document=doc)
        self.assertTrue(header.startswith("#pragma once\n// Generated"))
        declaration = 'inline const char kTrapGoldenJson[] = R"XLUDA_JSON('
        before, opening, rest = header.partition(declaration)
        self.assertIn("Do not edit", before)
        self.assertEqual(opening, declaration)
        payload, closing, tail = rest.partition(')XLUDA_JSON";')
        self.assertEqual(closing, ')XLUDA_JSON";')
        self.assertEqual(tail, "\n")
        self.assertEqual(payload, vectors.render_json(doc))
        self.assertEqual(json.loads(payload), doc)

    def test_custom_identifier_and_invalid_names(self):
        header = vectors.render_cpp_header_stub("_vectors7", {})
        self.assertIn('inline const char _vectors7[] = R"XLUDA_JSON({})XLUDA_JSON";', header)
        for bad in ("", "7start", "bad-name", "a b", "x\n", "é", None):
            with self.subTest(name=bad), self.assertRaises(ValueError):
                vectors.render_cpp_header_stub(bad, {})

    def test_json_string_ending_can_close_raw_literal(self):
        doc = {"name": "ends with )XLUDA_JSON"}
        self.assertIn(')XLUDA_JSON"', vectors.render_json(doc))
        with self.assertRaises(ValueError):
            vectors.render_cpp_header_stub(document=doc)


class BoundaryAndStressTests(unittest.TestCase):
    def test_fifty_random_scenarios_replay_and_render_byte_for_byte(self):
        doc = vectors.build_golden_scenarios(num_random_scenarios=50)
        random_cases = [s for s in doc["scenarios"] if s["name"].startswith("rand_")]
        self.assertEqual(len(random_cases), 50)
        self.assertEqual(vectors.validate_golden_document(doc), [])
        first = vectors.render_json(doc).encode("utf-8")
        regenerated = vectors.build_golden_scenarios(num_random_scenarios=50)
        second = vectors.render_json(regenerated).encode("utf-8")
        self.assertEqual(first, second)
        self.assertEqual(vectors.validate_golden_document(json.loads(second)), [])

    def test_clear_on_sync_reports_only_first_of_three_syncs(self):
        case = vectors._scenario(
            "three_syncs",
            [
                {"op": "trap", "code": -19, "thread_id": 0},
                {"op": "sync", "thread_id": 2},
                {"op": "sync", "thread_id": 0},
                {"op": "sync", "thread_id": 1},
            ],
            sticky_policy="clear_on_sync",
            trap_return_code=913,
        )
        self.assertEqual(case["expected_returns"], [True, 913, 0, 0])
        states = case["expected_snapshots_after_each_step"]
        self.assertEqual([s["trap_flag"] for s in states], [-19, 0, 0, 0])
        self.assertEqual([s["sync_calls_count"] for s in states], [0, 1, 2, 3])
        for state in states:
            self.assertEqual(state["thread_last_errors"], [[0, 913]])

    def test_thread_slots_use_numeric_order_across_digit_widths(self):
        case = {
            "name": "numeric_thread_order",
            "initial_threads": 11,
            "sticky_policy": "context_sticky",
            "trap_return_code": 710,
            "steps": [
                {"op": "set_last_error", "thread_id": 10, "code": -7},
                {"op": "trap", "thread_id": 2, "code": 35},
                {"op": "set_last_error", "thread_id": 1, "code": 8},
            ],
        }
        case.update(vectors._replay(case))
        decoded = json.loads(vectors.render_json(case))
        states = decoded["expected_snapshots_after_each_step"]
        self.assertEqual(states[1]["thread_last_errors"], [[2, 710], [10, -7]])
        ordered = [[1, 8], [2, 710], [10, -7]]
        self.assertEqual(states[2]["thread_last_errors"], ordered)
        self.assertEqual(decoded["expected_final_snapshot"]["thread_last_errors"], ordered)

    def test_fixed_raw_delimiter_is_unique_and_rejects_nested_key_collision(self):
        closing = ')XLUDA_JSON"'
        doc = vectors.build_golden_scenarios()
        self.assertEqual(vectors.render_json(doc).count(closing), 0)
        self.assertEqual(vectors.render_cpp_header_stub(document=doc).count(closing), 1)
        collision = {"nested": [{"field)XLUDA_JSON": 1}]}
        self.assertIn(closing, vectors.render_json(collision))
        with self.assertRaises(ValueError):
            vectors.render_cpp_header_stub(document=collision)

    def test_cpp_keywords_cannot_name_the_header_variable(self):
        for name in ("class", "and", "nullptr", "static_cast", "char16_t"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                vectors.render_cpp_header_stub(name, {})

    def test_header_writes_the_same_identifier_that_passed_validation(self):
        class Label(str, Enum):
            VECTORS = "kVectors"

        self.assertEqual(
            vectors.render_cpp_header_stub(Label.VECTORS, {}),
            vectors.render_cpp_header_stub("kVectors", {}),
        )

    def test_nonfinite_numbers_cannot_enter_cross_language_json(self):
        for number in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(number=number):
                doc = {"expected_returns": [number]}
                with self.assertRaises(ValueError):
                    vectors.render_json(doc)
                with self.assertRaises(ValueError):
                    vectors.render_cpp_header_stub(document=doc)


if __name__ == "__main__":
    unittest.main()
