"""Unit tests for the graph executable update policy oracle."""

from __future__ import annotations

import copy
import random
import unittest

from tools.graph_exec_update_policy import (
    CUDA_GRAPH_UPDATE_ERROR,
    CUDA_GRAPH_UPDATE_ERROR_FUNCTION_CHANGED,
    CUDA_GRAPH_UPDATE_ERROR_NODE_TYPE_CHANGED,
    CUDA_GRAPH_UPDATE_ERROR_PARAMETERS_CHANGED,
    CUDA_GRAPH_UPDATE_ERROR_TOPOLOGY_CHANGED,
    CUDA_GRAPH_UPDATE_SUCCESS,
    apply_graph_update,
    compare_graphs,
    validate_graph,
)


class GraphExecUpdatePolicyTests(unittest.TestCase):
    def kernel_graph(self):
        return [
            {"id": "root", "kind": "empty", "deps": []},
            {
                "id": "k",
                "kind": "kernel",
                "deps": ["root"],
                "func": "kernel_a",
                "params": {"alpha": 1, "ordered_args": [2, 3]},
            },
            {
                "id": "copy",
                "kind": "memcpy",
                "deps": ["k"],
                "bytes": 16,
                "kind_flag": "d2d",
            },
        ]

    def test_constants_have_cuda12_values(self):
        self.assertEqual(
            [
                CUDA_GRAPH_UPDATE_SUCCESS,
                CUDA_GRAPH_UPDATE_ERROR,
                CUDA_GRAPH_UPDATE_ERROR_TOPOLOGY_CHANGED,
                CUDA_GRAPH_UPDATE_ERROR_NODE_TYPE_CHANGED,
                CUDA_GRAPH_UPDATE_ERROR_FUNCTION_CHANGED,
                CUDA_GRAPH_UPDATE_ERROR_PARAMETERS_CHANGED,
            ],
            list(range(6)),
        )

    def test_validate_accepts_all_supported_kinds(self):
        nodes = [
            {"id": "k", "kind": "kernel", "deps": [], "func": "f", "params": {"x": (1, True)}},
            {"id": "m", "kind": "memcpy", "deps": ["k"], "bytes": 0, "kind_flag": "h2d"},
            {"id": "s", "kind": "memset", "deps": ["m"], "bytes": 4},
            {"id": "h", "kind": "host", "deps": ["s"]},
            {"id": "r", "kind": "event_record", "deps": ["h"], "event": "evt"},
            {"id": "w", "kind": "event_wait", "deps": ["r"], "event": "evt"},
            {"id": "e", "kind": "empty", "deps": ["w"]},
        ]
        self.assertEqual(validate_graph(nodes), [])

    def test_equal_graphs_return_success(self):
        base = self.kernel_graph()
        result = compare_graphs(base, copy.deepcopy(base))
        self.assertEqual(result["update_result"], CUDA_GRAPH_UPDATE_SUCCESS)
        self.assertTrue(result["updatable"])
        self.assertIsNone(result["error_node"])
        self.assertEqual(result["changed_nodes"], [])

    def test_parameter_change_is_updatable_and_replaces_graph(self):
        base = self.kernel_graph()
        new = copy.deepcopy(base)
        new[1]["params"]["alpha"] = 9
        result = compare_graphs(base, new)
        self.assertEqual(result["update_result"], CUDA_GRAPH_UPDATE_ERROR_PARAMETERS_CHANGED)
        self.assertTrue(result["updatable"])
        applied = apply_graph_update(base, new)
        self.assertTrue(applied["ok"])
        self.assertEqual(applied["update_result"], CUDA_GRAPH_UPDATE_ERROR_PARAMETERS_CHANGED)
        self.assertEqual(applied["graph"], new)
        self.assertIsNone(applied["error_node"])

    def test_parameter_change_can_be_disallowed_without_mutation(self):
        base = self.kernel_graph()
        new = copy.deepcopy(base)
        new[2]["bytes"] = 32
        original = copy.deepcopy(base)
        result = compare_graphs(base, new, allow_param_value_change=False)
        self.assertEqual(result["update_result"], CUDA_GRAPH_UPDATE_ERROR_PARAMETERS_CHANGED)
        self.assertFalse(result["updatable"])
        applied = apply_graph_update(base, new, allow_param_value_change=False)
        self.assertFalse(applied["ok"])
        self.assertEqual(applied["graph"], original)
        self.assertEqual(base, original)

    def test_added_node_changes_topology(self):
        base = self.kernel_graph()
        new = copy.deepcopy(base)
        new.append({"id": "tail", "kind": "empty", "deps": ["copy"]})
        result = compare_graphs(base, new)
        self.assertEqual(result["update_result"], CUDA_GRAPH_UPDATE_ERROR_TOPOLOGY_CHANGED)
        self.assertFalse(result["updatable"])

    def test_removed_node_changes_topology(self):
        base = self.kernel_graph()
        result = compare_graphs(base, base[:-1])
        self.assertEqual(result["update_result"], CUDA_GRAPH_UPDATE_ERROR_TOPOLOGY_CHANGED)
        self.assertIn("copy", result["changed_nodes"])

    def test_changed_edge_changes_topology(self):
        base = self.kernel_graph()
        new = copy.deepcopy(base)
        new[2]["deps"] = ["root"]
        result = compare_graphs(base, new)
        self.assertEqual(result["update_result"], CUDA_GRAPH_UPDATE_ERROR_TOPOLOGY_CHANGED)
        self.assertEqual(result["error_node"], None)
        self.assertIn("copy", result["changed_nodes"])

    def test_kind_change_returns_node_type_error(self):
        base = self.kernel_graph()
        new = copy.deepcopy(base)
        new[1] = {"id": "k", "kind": "empty", "deps": ["root"]}
        result = compare_graphs(base, new)
        self.assertEqual(result["update_result"], CUDA_GRAPH_UPDATE_ERROR_NODE_TYPE_CHANGED)
        self.assertEqual(result["error_node"], "k")

    def test_function_change_has_priority_over_parameter_change(self):
        base = self.kernel_graph()
        new = copy.deepcopy(base)
        new[1]["func"] = "kernel_b"
        new[1]["params"]["alpha"] = 8
        result = compare_graphs(base, new)
        self.assertEqual(result["update_result"], CUDA_GRAPH_UPDATE_ERROR_FUNCTION_CHANGED)
        self.assertEqual(result["error_node"], "k")

    def test_topology_change_has_priority_over_function_change(self):
        base = self.kernel_graph()
        new = copy.deepcopy(base)
        new[1]["func"] = "kernel_b"
        new[2]["deps"] = ["root"]
        result = compare_graphs(base, new)
        self.assertEqual(result["update_result"], CUDA_GRAPH_UPDATE_ERROR_TOPOLOGY_CHANGED)

    def test_duplicate_id_is_invalid(self):
        nodes = self.kernel_graph()
        nodes.append(copy.deepcopy(nodes[0]))
        result = compare_graphs(nodes, self.kernel_graph())
        self.assertEqual(result["update_result"], CUDA_GRAPH_UPDATE_ERROR)
        self.assertFalse(result["updatable"])
        self.assertIsNone(result["error_node"])
        self.assertIn("invalid_graph", result["reason"])
        self.assertTrue(any("duplicate id" in issue for issue in validate_graph(nodes)))

    def test_cycle_is_invalid(self):
        nodes = [
            {"id": "a", "kind": "empty", "deps": ["b"]},
            {"id": "b", "kind": "empty", "deps": ["a"]},
        ]
        self.assertIn("cycle detected", validate_graph(nodes))
        result = compare_graphs(nodes, nodes)
        self.assertEqual(result["update_result"], CUDA_GRAPH_UPDATE_ERROR)
        self.assertIsNone(result["error_node"])

    def test_unknown_dependency_and_self_loop_are_invalid(self):
        unknown = [{"id": "a", "kind": "empty", "deps": ["missing"]}]
        self_loop = [{"id": "a", "kind": "empty", "deps": ["a"]}]
        forward = [
            {"id": "a", "kind": "empty", "deps": ["b"]},
            {"id": "b", "kind": "empty", "deps": []},
        ]
        unknown_issues = validate_graph(unknown)
        self.assertTrue(any("unknown dependency" in issue for issue in unknown_issues))
        self.assertTrue(any("self-loop" in issue for issue in validate_graph(self_loop)))
        self.assertEqual(validate_graph(forward), [])

    def test_missing_fields_and_bool_bytes_are_invalid(self):
        nodes = [
            {"id": "k", "kind": "kernel", "deps": [], "func": "f"},
            {"id": "m", "kind": "memcpy", "deps": ["k"], "bytes": True, "kind_flag": "h2d"},
        ]
        issues = validate_graph(nodes)
        self.assertTrue(any("params" in issue and "missing" in issue for issue in issues))
        self.assertTrue(any("non-negative int" in issue for issue in issues))
        result = compare_graphs(nodes, self.kernel_graph())
        self.assertEqual(result["update_result"], CUDA_GRAPH_UPDATE_ERROR)
        self.assertIsNone(result["error_node"])

    def test_invalid_nodes_argument_is_reported(self):
        self.assertEqual(validate_graph(tuple()), ["nodes must be a list"])

    def test_parameter_value_order_in_nested_dict_does_not_change_value(self):
        base = self.kernel_graph()
        base[1]["params"]["nested"] = {"a": 1, "b": [2, 3]}
        base[1]["params"]["signed_zero"] = -0.0
        new = copy.deepcopy(base)
        new[1]["params"]["nested"] = {"b": [2, 3], "a": 1}
        new[1]["params"]["signed_zero"] = 0.0
        result = compare_graphs(base, new)
        self.assertEqual(result["update_result"], CUDA_GRAPH_UPDATE_SUCCESS)

    def test_event_and_memset_parameter_changes_are_classified(self):
        base = [
            {"id": "e", "kind": "event_record", "deps": [], "event": "one"},
            {"id": "s", "kind": "memset", "deps": ["e"], "bytes": 4},
        ]
        new = copy.deepcopy(base)
        new[0]["event"] = "two"
        new[1]["bytes"] = 8
        result = compare_graphs(base, new)
        self.assertEqual(result["update_result"], CUDA_GRAPH_UPDATE_ERROR_PARAMETERS_CHANGED)
        self.assertEqual(result["changed_nodes"], ["e", "s"])

    def test_allow_param_value_change_must_be_bool(self):
        with self.assertRaises(ValueError):
            compare_graphs(self.kernel_graph(), self.kernel_graph(), allow_param_value_change=1)
        with self.assertRaises(ValueError):
            apply_graph_update(self.kernel_graph(), self.kernel_graph(), allow_param_value_change=None)

    def test_apply_deep_copies_inputs_and_output(self):
        base = self.kernel_graph()
        new = copy.deepcopy(base)
        new[1]["params"]["alpha"] = 5
        base_before = copy.deepcopy(base)
        new_before = copy.deepcopy(new)
        applied = apply_graph_update(base, new)
        applied["graph"][1]["params"]["alpha"] = 99
        self.assertEqual(base, base_before)
        self.assertEqual(new, new_before)
        self.assertEqual(new[1]["params"]["alpha"], 5)

    def test_checks_report_category_state(self):
        base = self.kernel_graph()
        new = copy.deepcopy(base)
        new[1]["params"]["alpha"] = 7
        checks = compare_graphs(base, new)["checks"]
        self.assertTrue(checks["base_valid"])
        self.assertTrue(checks["new_valid"])
        self.assertTrue(checks["topology_same"])
        self.assertTrue(checks["kinds_same"])
        self.assertTrue(checks["functions_same"])
        self.assertFalse(checks["params_same"])
        self.assertTrue(checks["sizes_same"])

    def test_required_fields_for_every_supported_kind(self):
        templates = {
            "kernel": {"id": "n", "kind": "kernel", "deps": [], "func": "f", "params": {}},
            "memcpy": {"id": "n", "kind": "memcpy", "deps": [], "bytes": 1, "kind_flag": "h2d"},
            "memset": {"id": "n", "kind": "memset", "deps": [], "bytes": 1},
            "host": {"id": "n", "kind": "host", "deps": []},
            "event_record": {"id": "n", "kind": "event_record", "deps": [], "event": "evt"},
            "event_wait": {"id": "n", "kind": "event_wait", "deps": [], "event": "evt"},
            "empty": {"id": "n", "kind": "empty", "deps": []},
        }
        required = {
            "kernel": ("func", "params"),
            "memcpy": ("bytes", "kind_flag"),
            "memset": ("bytes",),
            "host": (),
            "event_record": ("event",),
            "event_wait": ("event",),
            "empty": (),
        }
        for kind, template in templates.items():
            with self.subTest(kind=kind):
                self.assertEqual(validate_graph([template]), [])
                for field in required[kind]:
                    missing = copy.deepcopy(template)
                    del missing[field]
                    issues = validate_graph([missing])
                    self.assertTrue(
                        any(field in issue and "missing" in issue for issue in issues),
                        msg=f"missing {kind}.{field} was not reported",
                    )

    def test_three_layer_diamond_reordering_keeps_topology(self):
        base = [
            {"id": "root", "kind": "empty", "deps": []},
            {"id": "a1", "kind": "empty", "deps": ["root"]},
            {"id": "a2", "kind": "empty", "deps": ["root"]},
            {"id": "b1", "kind": "empty", "deps": ["a1", "a2"]},
            {"id": "b2", "kind": "empty", "deps": ["a1", "a2"]},
            {"id": "sink", "kind": "empty", "deps": ["b1", "b2"]},
        ]
        reordered = [
            {"id": "root", "kind": "empty", "deps": []},
            {"id": "a2", "kind": "empty", "deps": ["root"]},
            {"id": "a1", "kind": "empty", "deps": ["root"]},
            {"id": "b2", "kind": "empty", "deps": ["a2", "a1"]},
            {"id": "b1", "kind": "empty", "deps": ["a2", "a1"]},
            {"id": "sink", "kind": "empty", "deps": ["b2", "b1"]},
        ]
        result = compare_graphs(base, reordered)
        self.assertEqual(result["update_result"], CUDA_GRAPH_UPDATE_SUCCESS)
        self.assertTrue(result["checks"]["topology_same"])
        self.assertEqual(result["changed_nodes"], [])

    def test_random_small_graphs_obey_result_priority_invariants(self):
        rng = random.Random(20270102)
        allowed_results = {
            CUDA_GRAPH_UPDATE_SUCCESS,
            CUDA_GRAPH_UPDATE_ERROR,
            CUDA_GRAPH_UPDATE_ERROR_TOPOLOGY_CHANGED,
            CUDA_GRAPH_UPDATE_ERROR_NODE_TYPE_CHANGED,
            CUDA_GRAPH_UPDATE_ERROR_FUNCTION_CHANGED,
            CUDA_GRAPH_UPDATE_ERROR_PARAMETERS_CHANGED,
        }
        for iteration in range(240):
            base = self.kernel_graph()
            new = copy.deepcopy(base)
            mutation = rng.randrange(6)
            if mutation == 1:
                new[1]["params"]["alpha"] = rng.randrange(1, 1000)
            elif mutation == 2:
                new[1]["func"] = f"kernel_{rng.randrange(1, 1000)}"
            elif mutation == 3:
                new[1] = {"id": "k", "kind": "empty", "deps": ["root"]}
            elif mutation == 4:
                new[2]["deps"] = ["root"]
            elif mutation == 5:
                new.append({"id": "root", "kind": "empty", "deps": []})
            result = compare_graphs(base, new)
            with self.subTest(iteration=iteration, mutation=mutation):
                self.assertIn(result["update_result"], allowed_results)
                self.assertEqual(result["updatable"], result["update_result"] in (0, 5))

    def test_nested_parameter_values_are_deep_copied(self):
        base = self.kernel_graph()
        new = copy.deepcopy(base)
        new[1]["params"]["nested"] = {
            "mapping": {"items": [1, {"tuple_value": ("x", 2)}]},
            "tuple_value": ({"inside": [3, 4]},),
        }
        expected = copy.deepcopy(new)
        applied = apply_graph_update(base, new)
        new[1]["params"]["nested"]["mapping"]["items"][1]["tuple_value"] = ("changed",)
        new[1]["params"]["nested"]["tuple_value"][0]["inside"].append(5)
        self.assertEqual(applied["graph"], expected)


if __name__ == "__main__":
    unittest.main()
