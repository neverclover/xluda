"""CPU-only examples and seeded properties for critical-path scheduling."""

from copy import deepcopy
import json
import random
import unittest

from tools.dag_critical_path_scheduler import (
    brute_force_optimal_makespan,
    critical_path_lengths,
    critical_path_schedule,
    topological_levels,
    validate_dag,
)


def random_dag(rng, size):
    """Choose a hidden topological order independent of the node labels."""
    nodes = [f"n{i}" for i in range(size)]
    durations = {node: rng.randint(1, 15) for node in nodes}
    rng.shuffle(nodes)
    density = rng.uniform(0.05, 0.6)
    deps = {}
    for i, node in enumerate(nodes):
        parents = [parent for parent in nodes[:i] if rng.random() < density]
        if parents:
            deps[node] = parents
    return durations, deps


class DagSchedulerTests(unittest.TestCase):
    def assert_valid_levels(self, durations, deps):
        levels = topological_levels(durations, deps)
        self.assertCountEqual([n for level in levels for n in level], list(durations))
        index = {node: i for i, level in enumerate(levels) for node in level}
        for i, level in enumerate(levels):
            self.assertTrue(level)
            self.assertEqual(level, sorted(level))
            for node in level:
                parents = deps.get(node, ())
                for parent in parents:
                    self.assertLess(index[parent], i)
                self.assertEqual(i, 1 + max((index[p] for p in parents), default=-1))

    def assert_valid_schedule(self, durations, deps, workers, result):
        rows = result["schedule"]
        self.assertEqual(result["priority_policy"], "cp_desc_dur_desc_id_asc")
        self.assertCountEqual([row["node"] for row in rows], list(durations))
        order = [(row["start"], row["worker"], row["node"]) for row in rows]
        self.assertEqual(order, sorted(order))
        finishes = {row["node"]: row["finish"] for row in rows}
        self.assertEqual(result["makespan"], max(finishes.values(), default=0))
        timelines = {str(w): [] for w in range(workers)} if rows else {}
        events = []
        for row in rows:
            node, worker = row["node"], row["worker"]
            start, finish = row["start"], row["finish"]
            self.assertIs(type(worker), int)
            self.assertIn(worker, range(workers))
            self.assertGreaterEqual(start, 0)
            self.assertEqual(finish - start, durations[node])
            for parent in deps.get(node, ()):
                self.assertGreaterEqual(start, finishes[parent])
            line = timelines[str(worker)]
            if line:
                self.assertGreaterEqual(start, line[-1][2])
            line.append([node, start, finish])
            events.extend([(start, 1), (finish, -1)])
        self.assertEqual(result["worker_timelines"], timelines)

        # At a common endpoint process departures before arrivals for [start, finish).
        active = 0
        for _, delta in sorted(events):
            active += delta
            self.assertLessEqual(active, workers)
            self.assertGreaterEqual(active, 0)
        self.assertEqual(active, 0)

    def test_chain(self):
        durations = {"m": 5, "a": 3, "z": 2}
        deps = {"m": ("a",), "a": ["z"]}
        self.assertEqual(topological_levels(durations, deps), [["z"], ["a"], ["m"]])
        self.assertEqual(
            critical_path_lengths(durations, deps),
            ({"z": 10, "a": 8, "m": 5}, {"z": 2, "a": 5, "m": 10}),
        )
        self.assertEqual(brute_force_optimal_makespan(durations, deps, 4), 10)
        self.assertEqual(critical_path_schedule(durations, deps, 4)["makespan"], 10)

    def test_diamond(self):
        durations = {"s": 2, "a": 3, "b": 5, "t": 4}
        deps = {"b": ["s"], "a": ["s"], "t": ["b", "a"]}
        self.assertEqual(topological_levels(durations, deps), [["s"], ["a", "b"], ["t"]])
        self.assertEqual(
            critical_path_lengths(durations, deps),
            ({"s": 11, "a": 7, "b": 9, "t": 4}, {"s": 2, "a": 5, "b": 7, "t": 11}),
        )
        self.assertEqual(brute_force_optimal_makespan(durations, deps, 2), 11)
        self.assertEqual(critical_path_schedule(durations, deps, 2)["makespan"], 11)

    def test_side_branch_and_isolated_node(self):
        durations = {"s": 2, "a": 4, "b": 1, "c": 3, "d": 7, "e": 2, "i": 5}
        deps = {"a": ["s"], "b": ["s"], "c": ["a", "s"], "d": ["b"], "e": ["c"]}
        self.assertEqual(
            topological_levels(durations, deps), [["i", "s"], ["a", "b"], ["c", "d"], ["e"]]
        )
        self.assertEqual(
            critical_path_lengths(durations, deps),
            (
                {"s": 11, "a": 9, "b": 8, "c": 5, "d": 7, "e": 2, "i": 5},
                {"s": 2, "a": 6, "b": 3, "c": 9, "d": 10, "e": 11, "i": 5},
            ),
        )
        # s,b,a,c,e on one worker and i,d on the other both fill 12 ticks.
        self.assertEqual(brute_force_optimal_makespan(durations, deps, 2), 12)
        self.assertEqual(critical_path_schedule(durations, deps, 2)["makespan"], 13)

    def test_downstream_priority_over_longer_ready_task(self):
        durations = {"a": 6, "b": 1, "c": 8}
        rows = critical_path_schedule(durations, {"c": ["b"]}, 1)["schedule"]
        self.assertEqual([r["node"] for r in rows], ["b", "c", "a"])

    def test_duration_breaks_equal_path_tie(self):
        durations = {"a": 2, "child": 2, "z": 4}
        rows = critical_path_schedule(durations, {"child": ["a"]}, 1)["schedule"]
        self.assertEqual([r["node"] for r in rows], ["z", "a", "child"])

    def test_lexical_id_breaks_equal_path_and_duration_tie(self):
        durations = {"n2": 3, "n10": 3, "n1": 3}
        rows = critical_path_schedule(durations, {}, 2)["schedule"]
        self.assertEqual(
            [(r["node"], r["worker"], r["start"]) for r in rows],
            [("n1", 0, 0), ("n10", 1, 0), ("n2", 0, 3)],
        )

    def test_simultaneous_completions_before_dispatch(self):
        durations = {"a": 2, "b": 2, "x": 3, "join": 5, "z": 1}
        deps = {"x": ["a"], "join": ["a", "b"]}
        result = critical_path_schedule(durations, deps, 2)
        self.assertEqual(
            result["worker_timelines"],
            {
                "0": [["a", 0, 2], ["join", 2, 7]],
                "1": [["b", 0, 2], ["x", 2, 5], ["z", 5, 6]],
            },
        )
        self.assertEqual(json.loads(json.dumps(result)), result)
        self.assert_valid_schedule(durations, deps, 2, result)

    def test_event_jump_to_long_task_release(self):
        ticks = 10**12
        durations = {"long": ticks, "short": 1, "other": 2}
        result = critical_path_schedule(durations, {"short": ["long"]}, 2)
        self.assertEqual(
            result["schedule"][-1],
            {"node": "short", "worker": 0, "start": ticks, "finish": ticks + 1},
        )
        self.assertEqual(result["makespan"], ticks + 1)

    def test_optimum_leaves_a_worker_free_at_zero(self):
        durations = {"a": 2, "b": 2, "c": 2, "d": 4, "e": 4}
        deps = {"b": ["a"], "c": ["a"], "d": ["b", "c"]}
        # Start a alone, run b and c together at 2, then d and e together at 4.
        self.assertEqual(brute_force_optimal_makespan(durations, deps, 2), 8)
        self.assertEqual(critical_path_schedule(durations, deps, 2)["makespan"], 10)

    def test_optimum_can_skip_dispatch_at_a_completion(self):
        durations = {"a": 2, "b": 2, "c": 2, "d": 4, "e": 4, "f": 1}
        deps = {"b": ["a"], "c": ["a"], "d": ["b", "c"]}
        # To finish at 8, f must fit beside a. At time 1, starting e would
        # block one branch of the fork, so the optimal action is the empty set.
        self.assertEqual(brute_force_optimal_makespan(durations, deps, 2), 8)
        self.assertEqual(critical_path_schedule(durations, deps, 2)["makespan"], 10)

    def test_empty_graph(self):
        self.assertEqual(validate_dag({}, {}), [])
        self.assertEqual(topological_levels({}, {}), [])
        self.assertEqual(critical_path_lengths({}, {}), ({}, {}))
        self.assertEqual(brute_force_optimal_makespan({}, {}, 3), 0)
        self.assertEqual(
            critical_path_schedule({}, {}, 3),
            {
                "makespan": 0,
                "schedule": [],
                "worker_timelines": {},
                "priority_policy": "cp_desc_dur_desc_id_asc",
            },
        )

    def test_diagnostics_and_rejection_by_all_consumers(self):
        pair = {"a": 1, "b": 2}
        cases = [
            (pair, {"a": ["a"]}, "SELF_LOOP:a"),
            (pair, {"a": ["b"], "b": ["a"]}, "CYCLE"),
            (pair, {"a": ["missing"]}, "UNKNOWN_DEP:a->missing"),
            (pair, {"extra": ["b"]}, "UNKNOWN_NODE:extra"),
            (pair, {"b": ["a", "a"]}, "DUPLICATE_DEP:b"),
            (pair, {"b": "a"}, "BAD_DEPS:b"),
            ({}, {"x": []}, "UNKNOWN_NODE:x"),
        ]
        for value in (True, False, 0, -1, 2.5, "1"):
            cases.append(({"x": value}, {}, "BAD_DURATION:x"))
        for durations, deps, error in cases:
            with self.subTest(durations=durations, deps=deps):
                self.assertEqual(validate_dag(durations, deps), [error])
                for function, args in (
                    (topological_levels, ()),
                    (critical_path_lengths, ()),
                    (critical_path_schedule, (2,)),
                    (brute_force_optimal_makespan, (2,)),
                ):
                    with self.assertRaisesRegex(ValueError, "invalid DAG"):
                        function(durations, deps, *args)

    def test_valid_edges_still_detect_cycle_once_among_errors(self):
        durations = {"b": 1, "a": 2, "c": 0, "d": 3, "e": 2}
        deps = {"b": ["a", "a", "a"], "a": ["b", "q"], "e": ["d"], "d": ["e"]}
        expected = ["BAD_DURATION:c", "DUPLICATE_DEP:b", "UNKNOWN_DEP:a->q", "CYCLE"]
        self.assertEqual(validate_dag(durations, deps), expected)
        reversed_deps = {n: deps[n][::-1] for n in reversed(deps)}
        self.assertEqual(validate_dag(dict(reversed(durations.items())), reversed_deps), expected)

    def test_invalid_worker_counts(self):
        for workers in (0, -1, True, False, 2.0, "2", None):
            for function in (critical_path_schedule, brute_force_optimal_makespan):
                with self.subTest(workers=workers, function=function.__name__):
                    with self.assertRaises(ValueError):
                        function({}, {}, workers)

    def test_exact_search_limits(self):
        nine = {str(i): 1 for i in range(9)}
        self.assertEqual(brute_force_optimal_makespan(nine, {}, 4), 3)
        with self.assertRaises(ValueError):
            brute_force_optimal_makespan(nine | {"extra": 1}, {}, 4)
        with self.assertRaises(ValueError):
            brute_force_optimal_makespan(nine, {}, 5)
        self.assertEqual(critical_path_schedule(nine, {}, 5)["makespan"], 2)

    def test_input_order_does_not_change_output(self):
        durations = {"d": 3, "a": 2, "c": 3, "b": 2, "e": 1}
        deps = {"d": ["a", "b"], "c": ["b", "a"], "e": ["c", "d"]}
        other_times = dict(reversed(durations.items()))
        other_deps = {node: deps[node][::-1] for node in reversed(deps)}
        for workers in range(1, 5):
            self.assertEqual(
                critical_path_schedule(durations, deps, workers),
                critical_path_schedule(other_times, other_deps, workers),
            )

    def test_no_input_mutation(self):
        durations = {"s": 1, "t": 5, "u": 3}
        deps = {"s": [], "u": ["s"], "t": ["u", "s"]}
        original = deepcopy((durations, deps))
        self.assertEqual(validate_dag(durations, deps), [])
        self.assertEqual((durations, deps), original)
        topological_levels(durations, deps)
        critical_path_lengths(durations, deps)
        critical_path_schedule(durations, deps, 2)
        brute_force_optimal_makespan(durations, deps, 2)
        self.assertEqual((durations, deps), original)
        invalid = {"t": ["u", "u", "s"]}
        self.assertEqual(validate_dag(durations, invalid), ["DUPLICATE_DEP:t"])
        self.assertEqual(invalid["t"], ["u", "u", "s"])

    def test_single_worker_equals_total_work(self):
        rng = random.Random(510)
        for size in range(1, 8):
            durations, deps = random_dag(rng, size)
            total = sum(durations.values())
            self.assertEqual(critical_path_schedule(durations, deps, 1)["makespan"], total)
            self.assertEqual(brute_force_optimal_makespan(durations, deps, 1), total)

    def test_random_levels_and_schedules(self):
        rng = random.Random(913)
        for case in range(100):
            durations, deps = random_dag(rng, rng.randint(1, 25))
            self.assert_valid_levels(durations, deps)
            downstream, upstream = critical_path_lengths(durations, deps)
            longest = max(downstream.values())
            self.assertEqual(longest, max(upstream.values()))
            work = sum(durations.values())
            for workers in range(1, 5):
                with self.subTest(case=case, workers=workers):
                    result = critical_path_schedule(durations, deps, workers)
                    self.assert_valid_schedule(durations, deps, workers, result)
                    self.assertGreaterEqual(result["makespan"], longest)
                    self.assertGreaterEqual(result["makespan"], (work + workers - 1) // workers)

    def test_small_random_graphs_against_exact_optimum(self):
        rng = random.Random(414)
        for case in range(20):
            durations, deps = random_dag(rng, rng.randint(2, 7))
            longest = max(critical_path_lengths(durations, deps)[0].values())
            for workers in range(1, 5):
                with self.subTest(case=case, workers=workers):
                    opt = brute_force_optimal_makespan(durations, deps, workers)
                    greedy = critical_path_schedule(durations, deps, workers)["makespan"]
                    self.assertGreaterEqual(opt, longest)
                    self.assertGreaterEqual(greedy, longest)
                    self.assertLessEqual(opt, greedy)
                    self.assertLessEqual(greedy, 2 * opt)
                    self.assertLessEqual(workers * greedy, (2 * workers - 1) * opt)

    def test_waiting_after_root_beats_both_non_delay_orders(self):
        durations = {"root": 1, "gate": 2, "side": 6, "left": 2, "right": 3, "join": 6, "end": 1}
        deps = {
            "gate": ["root"], "side": ["root"],
            "left": ["gate"], "right": ["gate"],
            "join": ["left", "right"], "end": ["side", "join"],
        }
        # Non-delay forces gate and side to start at 1. Side occupies a worker
        # until 7, so either order of left and right runs serially from 3 to 8.
        result = critical_path_schedule(durations, deps, 2)
        starts = {row["node"]: row["start"] for row in result["schedule"]}
        self.assertEqual((starts["gate"], starts["side"], starts["join"]), (1, 1, 8))
        self.assertEqual(result["makespan"], 15)
        # Instead, leave one worker idle at 1. Start both branches at 3,
        # side at 5 and join at 6. End finishes at the critical path bound.
        optimal = brute_force_optimal_makespan(durations, deps, 2)
        self.assertEqual(optimal, 13)
        self.assertEqual(optimal, critical_path_lengths(durations, deps)[0]["root"])
        self.assertGreater(result["makespan"], optimal)

    def test_tuple_and_list_predecessors_match(self):
        durations = {"a": 3, "b": 1, "c": 4, "d": 2, "e": 5}
        lists = {"a": [], "c": ["a", "b"], "d": ["b"], "e": ["d", "c"]}
        tuples = {node: tuple(parents) for node, parents in lists.items()}
        for function in (validate_dag, topological_levels, critical_path_lengths):
            with self.subTest(function=function.__name__):
                self.assertEqual(function(durations, tuples), function(durations, lists))
        for workers in range(1, 5):
            for function in (critical_path_schedule, brute_force_optimal_makespan):
                with self.subTest(function=function.__name__, workers=workers):
                    self.assertEqual(
                        function(durations, tuples, workers), function(durations, lists, workers)
                    )

    def test_more_workers_than_nodes_start_all_sources(self):
        for width in (3, 257):
            with self.subTest(width=width):
                sources = {f"source{i}": 1 + i % 7 for i in range(width)}
                durations = sources | {"join": 3, "finish": 1}
                deps = {"source0": [], "join": list(sources), "finish": ["join"]}
                workers = len(durations) + 4
                result = critical_path_schedule(durations, deps, workers)
                self.assert_valid_schedule(durations, deps, workers, result)
                initial = [row for row in result["schedule"] if row["start"] == 0]
                self.assertCountEqual([row["node"] for row in initial], list(sources))
                self.assertEqual([row["worker"] for row in initial], list(range(width)))
                self.assertEqual(result["makespan"], max(sources.values()) + 4)

    def test_exact_size_boundaries_for_each_worker_count(self):
        nine = {str(i): i for i in range(1, 10)}
        ten = nine | {"10": 10}
        for workers, optimum in enumerate((45, 23, 15, 12), start=1):
            with self.subTest(workers=workers):
                self.assertEqual(brute_force_optimal_makespan({}, {}, workers), 0)
                self.assertEqual(brute_force_optimal_makespan(nine, {}, workers), optimum)
                with self.assertRaises(ValueError):
                    brute_force_optimal_makespan(ten, {}, workers)

    def test_exact_rejects_invalid_graph_containers(self):
        for durations, deps in ((None, {}), (0, {}), ({}, None)):
            with self.subTest(durations=durations, deps=deps):
                self.assertEqual(validate_dag(durations, deps), ["BAD_GRAPH_INPUT"])
                with self.assertRaisesRegex(ValueError, "invalid DAG"):
                    brute_force_optimal_makespan(durations, deps, 2)

    def test_deep_chain_uses_iterative_passes(self):
        nodes = [str(i) for i in range(2048)]
        durations = dict.fromkeys(nodes, 1)
        deps = {child: (parent,) for parent, child in zip(nodes, nodes[1:])}
        self.assertEqual(topological_levels(durations, deps), [[node] for node in nodes])
        downstream, upstream = critical_path_lengths(durations, deps)
        self.assertEqual(downstream[nodes[0]], len(nodes))
        self.assertEqual(upstream[nodes[-1]], len(nodes))
        result = critical_path_schedule(durations, deps, 4)
        self.assertEqual(result["makespan"], len(nodes))
        self.assert_valid_schedule(durations, deps, 4, result)


if __name__ == "__main__":
    unittest.main()
