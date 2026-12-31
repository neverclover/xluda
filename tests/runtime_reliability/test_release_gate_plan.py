"""Offline CPU tests for the release gate planner."""

import importlib.util
import random
import sys
import unittest
from copy import deepcopy
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "scripts/release_gate_plan.py"
spec = importlib.util.spec_from_file_location("_runtime_reliability_release_gate_plan", TARGET)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


def gate(gate_id, *deps, resource="cpu", timeout_s=1):
    return {"id": gate_id, "resource": resource, "timeout_s": timeout_s, "deps": list(deps)}


class GateSpecTests(unittest.TestCase):
    def test_defaults_are_valid_and_independent(self):
        gates = mod.default_release_gates()
        self.assertEqual(mod.RESOURCE_TAGS, ("gpu", "cpu"))
        self.assertEqual(mod.validate_gate_spec(gates), {"ok": True, "errors": [], "gate_count": 7})
        self.assertIsNone(mod.detect_cycle(gates))
        original = deepcopy(gates)
        gates[0]["timeout_s"] = 42
        gates[2]["deps"].append("extra")
        gates.pop()
        self.assertEqual(mod.default_release_gates(), original)
        self.assertEqual(mod.DEFAULT_GATES, original)

    def test_empty_spec(self):
        self.assertEqual(mod.validate_gate_spec([]), {"ok": True, "errors": [], "gate_count": 0})
        self.assertIsNone(mod.detect_cycle([]))

    def test_validation_error_codes(self):
        cases = [
            ([gate("a"), gate("a")], "duplicate_gate_id:a"),
            ([gate("a", "gone", "gone")], "unknown_dep:a->gone"),
            ([gate("a", "a")], "self_dependency:a"),
            ([gate("a", timeout_s=0)], "invalid_timeout:a"),
            ([gate("a", timeout_s=True)], "invalid_timeout:a"),
            ([gate("a", timeout_s=-1)], "invalid_timeout:a"),
            ([gate("a", timeout_s=1.5)], "invalid_timeout:a"),
            ([gate("a", resource="tpu")], "invalid_resource:a"),
            ([gate("  ")], "invalid_gate_id:0"),
            ([gate(42)], "invalid_gate_id:0"),
            ([None], "invalid_gate:0"),
            ([gate("a", 7)], "invalid_deps:a"),
            ([dict(gate("a"), deps="abc")], "invalid_deps:a"),
        ]
        for gates, code in cases:
            with self.subTest(gates=gates):
                validation = mod.validate_gate_spec(gates)
                self.assertFalse(validation["ok"])
                self.assertEqual(validation["errors"], [code])
                self.assertEqual(validation["gate_count"], len(gates))
        self.assertFalse(mod.validate_gate_spec(None)["ok"])

    def test_missing_and_repeated_dependencies(self):
        gates = [gate("child", "root", "root"), gate("root")]
        del gates[1]["deps"]
        original = deepcopy(gates)
        self.assertTrue(mod.validate_gate_spec(gates)["ok"])
        self.assertIsNone(mod.detect_cycle(gates))
        plan = mod.plan_parallel_waves(gates)
        self.assertEqual([w["gate_ids"] for w in plan["waves"]], [["root"], ["child"]])
        self.assertEqual(plan["estimated_critical_path_s"], 2)
        result = mod.plan_after_failures(gates, ["root"])
        self.assertEqual(result["transitively_blocked"], ["child"])
        self.assertEqual(gates, original)

    def test_three_node_cycle(self):
        gates = [gate("a", "b"), gate("b", "c"), gate("c", "a")]
        cycle = mod.detect_cycle(gates)
        self.assertIsNotNone(cycle)
        self.assertEqual(cycle[0], cycle[-1])
        self.assertEqual(set(cycle), {"a", "b", "c"})
        self.assertEqual(cycle, ["a", "b", "c", "a"])
        self.assertEqual(
            mod.plan_parallel_waves(gates),
            {"ok": False, "error": "cycle_detected", "cycle": cycle, "waves": []},
        )

    def test_self_dependency_fails_validation_before_planning(self):
        gates = [gate("a", "a")]
        self.assertEqual(mod.detect_cycle(gates), ["a", "a"])
        validation = mod.validate_gate_spec(gates)
        self.assertIn("self_dependency:a", validation["errors"])
        self.assertEqual(
            mod.plan_parallel_waves(gates),
            {"ok": False, "error": "invalid_gate_spec", "details": validation, "waves": []},
        )

    def test_cycle_search_skips_unknown_edges_and_excludes_prefix(self):
        gates = [gate("prefix", "absent", "a"), gate("a", "b"), gate("b")]
        self.assertIsNone(mod.detect_cycle(gates))
        gates[-1]["deps"].append("a")
        self.assertEqual(mod.detect_cycle(gates), ["a", "b", "a"])
        self.assertEqual(mod.plan_parallel_waves(gates)["error"], "invalid_gate_spec")

    def test_deep_dependency_walk(self):
        gates = [gate(str(i), str(i + 1)) for i in range(1500)] + [gate("1500")]
        self.assertIsNone(mod.detect_cycle(gates))
        gates[-1]["deps"] = ["1499"]
        self.assertEqual(mod.detect_cycle(gates), ["1499", "1500", "1499"])


class ParallelWaveTests(unittest.TestCase):
    def assert_wave_invariants(self, gates, plan):
        self.assertTrue(plan["ok"])
        waves = plan["waves"]
        self.assertEqual(plan["total_waves"], len(waves))
        by_id = {g["id"]: g for g in gates}
        wave_index = {}
        for i, wave in enumerate(waves):
            ids = wave["gate_ids"]
            self.assertEqual(wave["wave_index"], i)
            self.assertTrue(ids)
            self.assertEqual(ids, sorted(ids))
            self.assertIn(wave["resource"], ("gpu", "cpu"))
            if wave["resource"] == "gpu":
                self.assertIs(wave["parallel"], False)
                self.assertEqual(len(ids), 1)
            else:
                self.assertIs(wave["parallel"], True)
            for gate_id in ids:
                self.assertNotIn(gate_id, wave_index)
                self.assertEqual(by_id[gate_id]["resource"], wave["resource"])
                wave_index[gate_id] = i
            self.assertEqual(wave["wave_timeout_s"], max(by_id[g]["timeout_s"] for g in ids))

        self.assertEqual(set(wave_index), set(by_id))
        for gate_id, item in by_id.items():
            for dep in item.get("deps", []):
                self.assertLess(wave_index[dep], wave_index[gate_id])
        self.assertEqual(plan["serial_budget_upper_s"], sum(w["wave_timeout_s"] for w in waves))
        return wave_index

    def test_default_gpu_exclusivity_and_cpu_parallelism(self):
        gates = mod.default_release_gates()
        plan = mod.plan_parallel_waves(gates)
        wave_index = self.assert_wave_invariants(gates, plan)
        self.assertEqual(plan["total_waves"], 6)
        waves = plan["waves"]
        self.assertEqual(waves[0]["gate_ids"], ["ptx_audit_cpu", "unit_cpu"])
        self.assertEqual(waves[0]["resource"], "cpu")
        self.assertTrue(waves[0]["parallel"])
        gpu_waves = [w for w in waves if w["resource"] == "gpu"]
        self.assertEqual(len(gpu_waves), 4)
        self.assertEqual(
            [w["gate_ids"] for w in gpu_waves],
            [["quick_140"], ["ai_ops_100"], ["frontier_96"], ["production_apps"]],
        )
        self.assertNotEqual(wave_index["ai_ops_100"], wave_index["frontier_96"])
        self.assertEqual(waves[-1]["gate_ids"], ["scorecard_verify"])

    def test_default_budgets(self):
        plan = mod.plan_parallel_waves(mod.default_release_gates())
        self.assertEqual(
            [w["wave_timeout_s"] for w in plan["waves"]],
            [120, 900, 1800, 2400, 3600, 60],
        )
        self.assertEqual(plan["serial_budget_upper_s"], 8880)
        self.assertEqual(plan["estimated_critical_path_s"], 7080)

    def test_recheck_ready_gates_after_each_cpu_and_gpu_wave(self):
        gates = [
            gate("z_gpu", resource="gpu"),
            gate("b_gpu", resource="gpu"),
            gate("first", timeout_s=2),
            gate("peer", timeout_s=11),
            gate("second", "first", timeout_s=3),
            gate("a_gpu", "b_gpu", resource="gpu"),
            gate("after_gpu", "b_gpu"),
        ]
        plan = mod.plan_parallel_waves(gates)
        self.assert_wave_invariants(gates, plan)
        self.assertEqual(
            [wave["gate_ids"] for wave in plan["waves"]],
            [["first", "peer"], ["second"], ["b_gpu"], ["after_gpu"], ["a_gpu"], ["z_gpu"]],
        )
        self.assertEqual(plan["serial_budget_upper_s"], 18)
        self.assertEqual(plan["estimated_critical_path_s"], 11)
        self.assertEqual(mod.plan_parallel_waves(gates[::-1]), plan)

    def test_empty_plan_and_unknown_policy(self):
        plan = mod.plan_parallel_waves([])
        self.assertTrue(plan["ok"])
        self.assertEqual(plan["waves"], [])
        self.assertEqual(plan["total_waves"], 0)
        self.assertEqual(plan["serial_budget_upper_s"], 0)
        self.assertEqual(plan["estimated_critical_path_s"], 0)
        with self.assertRaisesRegex(ValueError, "unknown"):
            mod.plan_parallel_waves([], policy="unknown")

    def test_seeded_random_dag_invariants(self):
        rng = random.Random(1729)
        names = [f"g{i:02d}" for i in range(15)]
        for case in range(20):
            order = rng.sample(names, rng.randint(1, 15))
            with self.subTest(case=case, nodes=len(order)):
                gates = []
                for i, name in enumerate(order):
                    # Only earlier nodes in the sampled order can be dependencies.
                    deps = [dep for dep in order[:i] if rng.random() < 0.3]
                    resource = rng.choice(("gpu", "cpu"))
                    timeout = rng.randint(1, 900)
                    gates.append(gate(name, *deps, resource=resource, timeout_s=timeout))
                rng.shuffle(gates)
                plan = mod.plan_parallel_waves(gates)
                self.assert_wave_invariants(gates, plan)
                self.assertGreaterEqual(
                    plan["serial_budget_upper_s"], plan["estimated_critical_path_s"]
                )

    def test_shuffled_input_preserves_waves(self):
        rng = random.Random(314159)
        gates = mod.default_release_gates()
        expected = mod.plan_parallel_waves(gates)["waves"]
        self.assertEqual(len(expected), 6)
        for case in range(10):
            with self.subTest(case=case):
                rng.shuffle(gates)
                plan = mod.plan_parallel_waves(gates)
                self.assertTrue(plan["ok"])
                self.assertEqual(plan["waves"], expected)

    def test_single_gate_exact_plans(self):
        for resource, parallel in (("cpu", True), ("gpu", False)):
            with self.subTest(resource=resource):
                plan = mod.plan_parallel_waves([gate("only", resource=resource, timeout_s=1)])
                wave = {
                    "wave_index": 0,
                    "parallel": parallel,
                    "resource": resource,
                    "gate_ids": ["only"],
                    "wave_timeout_s": 1,
                }
                self.assertEqual(
                    plan,
                    {
                        "ok": True,
                        "waves": [wave],
                        "total_waves": 1,
                        "serial_budget_upper_s": 1,
                        "estimated_critical_path_s": 1,
                    },
                )


class FailurePlanTests(unittest.TestCase):
    def assert_partition(self, gates, result):
        categories = {
            "failed",
            "completed",
            "transitively_blocked",
            "runnable_now",
            "pending_unblocked_future",
        }
        self.assertEqual(set(result), categories)
        seen = set()
        for ids in result.values():
            self.assertEqual(ids, sorted(set(ids)))
            self.assertTrue(seen.isdisjoint(ids))
            seen.update(ids)
        self.assertEqual(seen, {g["id"] for g in gates})

    def test_failed_ai_ops_leaves_frontier_runnable(self):
        gates = mod.default_release_gates()
        completed = {"unit_cpu", "ptx_audit_cpu", "quick_140"}
        result = mod.plan_after_failures(gates, {"ai_ops_100"}, completed)
        self.assert_partition(gates, result)
        self.assertEqual(result["failed"], ["ai_ops_100"])
        self.assertEqual(result["completed"], sorted(completed))
        self.assertEqual(result["runnable_now"], ["frontier_96"])
        self.assertEqual(result["transitively_blocked"], ["production_apps", "scorecard_verify"])
        self.assertNotIn("ai_ops_100", result["transitively_blocked"])
        self.assertEqual(result["pending_unblocked_future"], [])

    def test_failed_quick_blocks_both_branches_and_their_join(self):
        gates = mod.default_release_gates()
        result = mod.plan_after_failures(gates, {"quick_140"}, {"unit_cpu", "ptx_audit_cpu"})
        self.assert_partition(gates, result)
        self.assertEqual(result["failed"], ["quick_140"])
        self.assertEqual(
            result["transitively_blocked"],
            ["ai_ops_100", "frontier_96", "production_apps", "scorecard_verify"],
        )
        self.assertEqual(result["runnable_now"], [])
        self.assertEqual(result["pending_unblocked_future"], [])

    def test_completed_descendants_keep_their_status(self):
        gates = mod.default_release_gates()
        completed = {"unit_cpu", "ai_ops_100", "frontier_96"}
        result = mod.plan_after_failures(gates, {"quick_140"}, completed)
        self.assert_partition(gates, result)
        self.assertEqual(result["completed"], sorted(completed))
        self.assertEqual(result["transitively_blocked"], ["production_apps", "scorecard_verify"])
        self.assertEqual(result["runnable_now"], ["ptx_audit_cpu"])

    def test_independent_pending_chain_and_multiple_failures(self):
        gates = [
            gate("bad"),
            gate("also_bad", "bad"),
            gate("blocked", "also_bad"),
            gate("past"),
            gate("ready", "past"),
            gate("independent"),
            gate("later", "ready"),
        ]
        failed = iter(["bad", "also_bad", "bad"])
        result = mod.plan_after_failures(gates, failed, iter(["past"]))
        self.assert_partition(gates, result)
        self.assertEqual(result["failed"], ["also_bad", "bad"])
        self.assertEqual(result["completed"], ["past"])
        self.assertEqual(result["transitively_blocked"], ["blocked"])
        self.assertEqual(result["runnable_now"], ["independent", "ready"])
        self.assertEqual(result["pending_unblocked_future"], ["later"])

    def test_empty_and_initial_history(self):
        self.assert_partition([], mod.plan_after_failures([], []))
        gates = mod.default_release_gates()
        result = mod.plan_after_failures(gates, [])
        self.assert_partition(gates, result)
        self.assertEqual(result["runnable_now"], ["ptx_audit_cpu", "unit_cpu"])
        self.assertEqual(len(result["pending_unblocked_future"]), 5)
        self.assertEqual(result["transitively_blocked"], [])

    def test_reject_overlap_unknown_ids_and_invalid_graphs(self):
        gates = mod.default_release_gates()
        with self.assertRaisesRegex(ValueError, "unit_cpu"):
            mod.plan_after_failures(gates, ["unit_cpu"], ["unit_cpu"])
        with self.assertRaisesRegex(ValueError, "missing"):
            mod.plan_after_failures(gates, ["missing"])
        with self.assertRaisesRegex(ValueError, "missing"):
            mod.plan_after_failures(gates, [], ["missing"])
        with self.assertRaisesRegex(ValueError, "unknown_dep"):
            mod.plan_after_failures([gate("a", "missing")], [])
        with self.assertRaisesRegex(ValueError, "cycle"):
            mod.plan_after_failures([gate("a", "b"), gate("b", "a")], [])

    def test_late_upstream_failure_preserves_completed_history(self):
        gates = [
            gate("root"),
            gate("finished", "root"),
            gate("next", "finished"),
            gate("independent"),
        ]
        before = mod.plan_after_failures(gates, [], {"root", "finished"})
        self.assert_partition(gates, before)
        self.assertEqual(before["completed"], ["finished", "root"])
        self.assertEqual(before["runnable_now"], ["independent", "next"])

        after = mod.plan_after_failures(gates, {"root"}, {"finished"})
        self.assert_partition(gates, after)
        self.assertEqual(after["failed"], ["root"])
        self.assertEqual(after["completed"], ["finished"])
        self.assertEqual(after["transitively_blocked"], ["next"])
        self.assertEqual(after["runnable_now"], ["independent"])
        self.assertEqual(after["pending_unblocked_future"], [])

    def test_partial_overlap_of_failed_and_completed_raises(self):
        gates = mod.default_release_gates()
        failed = {"quick_140", "ptx_audit_cpu"}
        completed = {"unit_cpu", "quick_140"}
        with self.assertRaisesRegex(ValueError, "quick_140"):
            mod.plan_after_failures(gates, failed, completed)


if __name__ == "__main__":
    unittest.main()
