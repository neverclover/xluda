"""CPU-only tests for capture planning, without importing cuda_a770."""

import importlib.util
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "python/cuda_a770/_graph_plan.py"
spec = importlib.util.spec_from_file_location("_runtime_reliability_graph_plan", TARGET)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


class CaptureGraphTests(unittest.TestCase):
    def setUp(self):
        self.graph = mod.CaptureGraph()

    def test_empty_capture(self):
        self.assertEqual(self.graph.topological_levels(), [])
        self.assertEqual(self.graph.topological_order(), [])
        self.assertEqual(self.graph.validate_dag(), {
            "ok": True, "node_count": 0, "edge_count": 0,
            "levels": 0, "stream_count": 0, "cross_stream_edges": 0,
        })

    def test_default_stream_fifo(self):
        graph = self.graph
        for name in ("n0", "n1", "n2"):
            result = graph.add_node(name, stream=0, kind="kernel", payload_hash="h-" + name)
            self.assertEqual(result, name)
        self.assertEqual(graph.nodes["n0"]["deps"], set())
        self.assertIn("n0", graph.nodes["n1"]["deps"])
        self.assertEqual(graph.nodes["n2"]["deps"], {"n1"})
        self.assertEqual(graph.nodes["n2"]["payload_hash"], "h-n2")
        self.assertEqual([n["order_in_stream"] for n in graph.nodes.values()], [0, 1, 2])
        self.assertEqual(graph.last_on_stream, {0: "n2"})
        self.assertEqual(graph.topological_order(), ["n0", "n1", "n2"])
        self.assertEqual(graph.topological_levels(), [["n0"], ["n1"], ["n2"]])
        self.assertEqual(graph.validate_dag()["edge_count"], 2)
        self.assertEqual(graph.validate_dag()["cross_stream_edges"], 0)

    def test_diamond_fork_join(self):
        graph = self.graph
        graph.add_node("root", stream=0, kind="host")
        graph.add_node("b", stream=2, kind="memcpy", deps=["root"])
        graph.add_node("a", stream=1, kind="kernel", deps=["root"])
        graph.add_node("c", stream=3, kind="memset", deps=["b", "a", "b"])
        levels = graph.topological_levels()
        self.assertEqual(levels, [["root"], ["a", "b"], ["c"]])
        self.assertEqual(graph.topological_order(), ["root", "a", "b", "c"])
        self.assertEqual(graph.nodes["c"]["deps"], {"a", "b"})
        self.assertEqual(graph.validate_dag(), {
            "ok": True, "node_count": 4, "edge_count": 4,
            "levels": 3, "stream_count": 4, "cross_stream_edges": 4,
        })
        index = {name: i for i, level in enumerate(levels) for name in level}
        for child, node in graph.nodes.items():
            for parent in node["deps"]:
                self.assertLess(index[parent], index[child])

    def test_multiple_roots_and_overlapping_dependencies(self):
        graph = self.graph
        graph.add_node("z", stream=0, kind="event_record", event_record="ready")
        graph.add_node("b", stream="copy", kind="custom")
        graph.add_node(
            "a", stream=0, kind="event_wait", event_wait="ready", deps=iter(["z", "b", "z"])
        )
        self.assertEqual(graph.nodes["a"]["deps"], {"z", "b"})
        self.assertEqual(graph.nodes["a"]["order_in_stream"], 1)
        self.assertEqual(graph.topological_levels(), [["b", "z"], ["a"]])
        self.assertEqual(graph.validate_dag()["edge_count"], 2)
        self.assertEqual(graph.validate_dag()["cross_stream_edges"], 1)

    def test_wait_binds_to_latest_record_at_issue_time(self):
        graph = self.graph
        graph.add_node("r1", stream="s1", kind="event_record", event_record="e0")
        graph.add_node("w1", stream="s2", kind="event_wait", event_wait="e0")
        self.assertIn("r1", graph.nodes["w1"]["deps"])
        self.assertNotIn("w1", graph.nodes["r1"]["deps"])
        graph.add_node("r2", stream="s1", kind="event_record", event_record="e0")
        graph.add_node("w2", stream="s2", kind="event_wait", event_wait="e0")
        self.assertEqual(graph.event_records, {"e0": "r2"})
        self.assertEqual(graph.nodes["w1"]["deps"], {"r1"})
        self.assertEqual(graph.nodes["r2"]["deps"], {"r1"})
        self.assertIn("r2", graph.nodes["w2"]["deps"])
        self.assertNotIn("r1", graph.nodes["w2"]["deps"])
        self.assertEqual(graph.nodes["w2"]["deps"], {"w1", "r2"})
        levels = graph.topological_levels()
        self.assertEqual(levels, [["r1"], ["r2", "w1"], ["w2"]])
        index = {name: i for i, level in enumerate(levels) for name in level}
        self.assertLess(index["r2"], index["w2"])
        self.assertEqual(graph.validate_dag()["cross_stream_edges"], 2)

    def test_wait_precedes_record_and_failed_insert_is_atomic(self):
        graph = self.graph
        with self.assertRaises(mod.GraphBuildError) as caught:
            graph.add_node("w", stream="s", kind="event_wait", event_wait="e", event_record="e")
        self.assertEqual(caught.exception.code, "unrecorded_event")
        self.assertEqual(
            str(caught.exception), "unrecorded_event: event e waited before record in capture"
        )
        self.assertEqual(graph.nodes, {})
        self.assertEqual(graph.event_records, {})
        self.assertEqual(graph.last_on_stream, {})
        self.assertEqual(graph.streams_used, set())

        graph.add_node("r", stream=0, kind="event_record", event_record="e")
        graph.add_node("w", stream="s", kind="host", event_wait="e", event_record="e")
        self.assertEqual(graph.nodes["w"]["deps"], {"r"})
        self.assertEqual(graph.event_records, {"e": "w"})

    def test_duplicate_forward_and_self_references(self):
        graph = self.graph
        graph.add_node("root", stream=0, kind="kernel")
        with self.assertRaises(mod.GraphBuildError) as caught:
            graph.add_node("root", stream=1, kind="host")
        self.assertEqual(caught.exception.code, "duplicate_node")
        with self.assertRaises(mod.GraphBuildError) as caught:
            graph.add_node("a", stream=0, kind="kernel", deps=["root", "later"])
        self.assertEqual(caught.exception.code, "unknown_node_dep")
        with self.assertRaises(mod.GraphBuildError) as caught:
            graph.add_node("a", stream=0, kind="kernel", deps=["a"])
        self.assertEqual(caught.exception.code, "cycle_detected")
        self.assertEqual(graph.topological_order(), ["root"])
        self.assertEqual(graph.last_on_stream, {0: "root"})

    def test_invalid_streams_and_metadata(self):
        for stream in (-1, True, 1.5, None, [], ""):
            with self.subTest(stream=stream):
                with self.assertRaises(mod.GraphBuildError) as caught:
                    self.graph.add_node("n", stream=stream, kind="kernel")
                self.assertEqual(caught.exception.code, "invalid_stream")
        for name, kind in (("", "kernel"), (None, "kernel"), ("n", ""), ("n", 1)):
            with self.subTest(name=name, kind=kind), self.assertRaises(mod.GraphBuildError):
                self.graph.add_node(name, stream=0, kind=kind)
        invalid = [{"payload_hash": 1}, {"event_wait": []}, {"event_record": 0}, {"deps": "n"}]
        for kwargs in invalid:
            with self.subTest(kwargs=kwargs), self.assertRaises(TypeError):
                self.graph.add_node("n", stream=0, kind="kernel", **kwargs)
        self.assertEqual(self.graph.nodes, {})

    def test_defensive_cycle_checks(self):
        graph = self.graph
        graph.add_node("a", stream=0, kind="kernel")
        graph.add_node("b", stream=0, kind="kernel")
        # Simulate a corrupted table that refers to the next command.
        graph.nodes["a"]["deps"].add("c")
        with self.assertRaises(mod.GraphBuildError) as caught:
            graph.add_node("c", stream=0, kind="kernel", event_record="e")
        self.assertEqual(caught.exception.code, "cycle_detected")
        self.assertNotIn("c", graph.nodes)
        self.assertNotIn("e", graph.event_records)
        self.assertEqual(graph.last_on_stream, {0: "b"})
        with self.assertRaises(mod.GraphBuildError) as caught:
            graph.validate_dag()
        self.assertEqual(caught.exception.code, "unknown_node_dep")

        graph.nodes["a"]["deps"] = {"b"}
        for method in (graph.topological_levels, graph.topological_order, graph.validate_dag):
            with self.subTest(method=method.__name__):
                with self.assertRaises(mod.GraphBuildError) as caught:
                    method()
                self.assertEqual(caught.exception.code, "cycle_detected")


class CyclePathTests(unittest.TestCase):
    def test_acyclic_and_external_targets(self):
        self.assertIsNone(mod.find_cycle_path({}))
        self.assertIsNone(mod.find_cycle_path({"a": ["b", "c"], "b": ["c"], "c": []}))
        self.assertIsNone(mod.find_cycle_path({"a": ["outside"]}))
        self.assertEqual(mod.find_cycle_path({"x": ["outside", "x"]}), ["x", "x"])

    def test_closed_cycle_excludes_prefix(self):
        cycle = mod.find_cycle_path({
            "entry": ["a"], "a": ["b"], "b": ["c"], "c": ["a"],
        })
        self.assertEqual(cycle[0], cycle[-1])
        self.assertEqual(set(cycle), {"a", "b", "c"})
        self.assertEqual(len(cycle), 4)
        self.assertEqual(cycle, ["a", "b", "c", "a"])
        self.assertEqual(mod.find_cycle_path({"x": ["x"]}), ["x", "x"])

    def test_first_cycle_in_neighbor_order(self):
        adj = {"a": [], "b": iter(["external", "z", "c"]), "c": ["b"], "z": ["b"]}
        self.assertEqual(mod.find_cycle_path(adj), ["b", "z", "b"])
        adj["b"] = {"z", "c"}
        self.assertEqual(mod.find_cycle_path(adj), ["b", "c", "b"])

    def test_invalid_adjacency(self):
        for adj in ([], {0: []}, {"x": [None]}, {"x": None}):
            with self.subTest(adj=adj), self.assertRaises(TypeError):
                mod.find_cycle_path(adj)

    def test_long_path_uses_explicit_stack(self):
        adj = {str(i): [str(i + 1)] for i in range(5000)}
        self.assertIsNone(mod.find_cycle_path(adj))
        adj["5000"] = ["4999"]
        self.assertEqual(mod.find_cycle_path(adj), ["4999", "5000", "4999"])


class ReplayUpdateTests(unittest.TestCase):
    def test_identical_payloads_and_empty_capture(self):
        for old, new in (({"b": "2", "a": "1"}, {"a": "1", "b": "2"}), ({}, {})):
            with self.subTest(old=old):
                result = mod.plan_replay_update(old, new)
                self.assertTrue(result["can_reuse_graph"])
                self.assertEqual(result["reason"], "all_payloads_identical_instant_replay")
                self.assertEqual(result["changed_nodes"], [])
                self.assertEqual(result["added_nodes"], [])
                self.assertEqual(result["removed_nodes"], [])

    def test_changed_added_removed_separately(self):
        old = {"a": "ptr1", "b": "v"}
        cases = [
            ({"a": "ptr2", "b": "v"}, ["a"], [], []),
            ({"a": "ptr1", "b": "v", "c": ""}, [], ["c"], []),
            ({"a": "ptr1"}, [], [], ["b"]),
        ]
        for new, changed, added, removed in cases:
            with self.subTest(new=new):
                result = mod.plan_replay_update(old, new)
                self.assertFalse(result["can_reuse_graph"])
                self.assertEqual(result["changed_nodes"], changed)
                self.assertEqual(result["added_nodes"], added)
                self.assertEqual(result["removed_nodes"], removed)
                self.assertEqual(
                    result["reason"], "params_or_topology_changed_requires_recapture_or_node_update"
                )

    def test_mixed_updates_sorted_and_disjoint(self):
        old = {"z": "0", "y": "1", "b": "2", "a": "3", "same": ""}
        new = {"y": "2", "k": "4", "a": "5", "j": "6", "same": ""}
        result = mod.plan_replay_update(old, new)
        self.assertFalse(result["can_reuse_graph"])
        self.assertEqual(result["changed_nodes"], ["a", "y"])
        self.assertEqual(result["added_nodes"], ["j", "k"])
        self.assertEqual(result["removed_nodes"], ["b", "z"])

    def test_invalid_hash_inputs(self):
        with self.assertRaises(TypeError):
            mod.plan_replay_update([], {})
        with self.assertRaises(TypeError):
            mod.plan_replay_update({}, {"n": None})
        with self.assertRaises(ValueError):
            mod.plan_replay_update({"": "h"}, {})


class GraphPlanBoundaryTests(unittest.TestCase):
    def test_complex_fork_join_orders_every_edge(self):
        graph = mod.CaptureGraph()
        graph.add_node("root", stream=0, kind="host")
        for stream, name in ((3, "c"), (2, "b"), (1, "a")):
            graph.add_node(name, stream=stream, kind="kernel", deps=["root"])
        graph.add_node("x", stream=1, kind="kernel", deps=["b"])
        graph.add_node("y", stream=4, kind="kernel", deps=["b", "c"])
        graph.add_node("z", stream=3, kind="memcpy", deps=["x"])
        graph.add_node("merge", stream=2, kind="kernel", deps=["x", "y"])
        graph.add_node("final", stream=0, kind="host", deps=["z", "merge", "y"])

        levels = graph.topological_levels()
        self.assertEqual(
            levels, [["root"], ["a", "b", "c"], ["x", "y"], ["merge", "z"], ["final"]]
        )
        self.assertEqual(graph.nodes["final"]["deps"], {"root", "z", "merge", "y"})
        self.assertEqual(graph.validate_dag()["edge_count"], 16)
        level_of = {name: i for i, level in enumerate(levels) for name in level}
        for child, node in graph.nodes.items():
            for parent in node["deps"]:
                self.assertLess(level_of[parent], level_of[child], f"{parent} -> {child}")

    def test_mixed_events_cross_stream_edges(self):
        graph = mod.CaptureGraph()
        graph.add_node("upload", stream=0, kind="event_record", event_record="data")
        graph.add_node(
            "start", stream="compute", kind="event_wait", event_wait="data", deps=["upload"]
        )
        graph.add_node("copy", stream="copy", kind="event_wait", event_wait="data")
        graph.add_node("done", stream="compute", kind="event_record", event_record="done")
        graph.add_node("ack", stream=0, kind="event_wait", event_wait="done")
        graph.add_node("next", stream="copy", kind="event_record", event_record="data")
        graph.add_node("read", stream="compute", kind="event_wait", event_wait="data")
        graph.add_node("local", stream="copy", kind="event_wait", event_wait="data", deps=["ack"])

        # Four cross-stream waits and one explicit edge. The local wait
        # overlaps FIFO, and the explicit upload -> start repeats a wait.
        cross = {
            (parent, child)
            for child, node in graph.nodes.items()
            for parent in node["deps"]
            if graph.nodes[parent]["stream"] != node["stream"]
        }
        self.assertEqual(cross, {
            ("upload", "start"), ("upload", "copy"), ("done", "ack"),
            ("next", "read"), ("ack", "local"),
        })
        stats = graph.validate_dag()
        self.assertEqual(stats["cross_stream_edges"], 5)
        self.assertEqual(stats["edge_count"], 10)
        self.assertEqual(stats["stream_count"], 3)

    def test_set_and_generator_dependencies(self):
        graph = mod.CaptureGraph()
        graph.add_node("a", stream=0, kind="kernel")
        graph.add_node("b", stream=1, kind="kernel")
        parents = {"a", "b"}
        graph.add_node("x", stream=2, kind="kernel", deps=parents)
        parents.clear()
        graph.add_node("y", stream=3, kind="kernel", deps=(n for n in ("b", "a", "b")))
        self.assertEqual(graph.nodes["x"]["deps"], {"a", "b"})
        self.assertEqual(graph.nodes["y"]["deps"], {"a", "b"})
        self.assertEqual(graph.topological_levels(), [["a", "b"], ["x", "y"]])

        # A lazy dependency source can capture another command before yielding.
        def capture_record():
            graph.add_node("out", stream=4, kind="event_record", event_record="ready")
            yield "x"

        with self.assertRaises(mod.GraphBuildError) as caught:
            graph.add_node("out", stream=5, kind="kernel", deps=capture_record())
        self.assertEqual(caught.exception.code, "duplicate_node")
        self.assertEqual(graph.nodes["out"]["stream"], 4)
        self.assertEqual(graph.nodes["out"]["kind"], "event_record")
        self.assertEqual(graph.event_records["ready"], "out")
        self.assertNotIn(5, graph.last_on_stream)
        self.assertNotIn(5, graph.streams_used)

    def test_500_node_fifo_chain(self):
        graph = mod.CaptureGraph()
        names = [f"n{i}" for i in range(500)]
        for name in names:
            graph.add_node(name, stream=0, kind="kernel")
        levels = graph.topological_levels()
        self.assertEqual(len(levels), 500)
        self.assertEqual(levels, [[name] for name in names])
        self.assertEqual(graph.topological_order(), names)
        self.assertEqual(graph.validate_dag()["edge_count"], 499)

    def test_replay_ignores_dict_insertion_order(self):
        old = {"z": "1", "m": "2", "a": "3", "keep": ""}
        new = {"z": "4", "d": "5", "a": "6", "b": "7", "keep": ""}
        reversed_old = dict(reversed(old.items()))
        reversed_new = dict(reversed(new.items()))
        self.assertTrue(mod.plan_replay_update(old, reversed_old)["can_reuse_graph"])
        expected = mod.plan_replay_update(old, new)
        self.assertFalse(expected["can_reuse_graph"])
        self.assertEqual(expected["changed_nodes"], ["a", "z"])
        self.assertEqual(expected["added_nodes"], ["b", "d"])
        self.assertEqual(expected["removed_nodes"], ["m"])
        self.assertEqual(mod.plan_replay_update(reversed_old, new), expected)
        self.assertEqual(mod.plan_replay_update(old, reversed_new), expected)
        self.assertEqual(mod.plan_replay_update(reversed_old, reversed_new), expected)


if __name__ == "__main__":
    unittest.main()
