"""CPU-only checks of the A770 dispatch cost model, calibration and CLI."""

from dataclasses import fields, replace
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock


MODULE_PATH = Path(__file__).resolve().parents[2] / "tools" / "l0_graph_policy.py"
spec = importlib.util.spec_from_file_location("l0_graph_policy", MODULE_PATH)
policy = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = policy
spec.loader.exec_module(policy)

CostModel = policy.CostModel
WorkloadSignature = policy.WorkloadSignature
choose_dispatch = policy.choose_dispatch


def scan_break_even(workload, model, mode, counts, enable_graph=False):
    """Independent cumulative batch totals over R executions of one recording."""
    n = workload.num_nodes
    gpu = workload.avg_gpu_kernel_us
    if gpu is None:
        gpu = model.gpu_kernel_us_per_node
    queue = 0 if workload.is_immediate_stream else model.non_imm_queue_extra_us
    for r in counts:
        torch_gpu = r * n * gpu
        esimd_gpu = torch_gpu / workload.esimd_speedup_vs_torch
        direct = r * (
            n * (model.direct_launch_host_us + model.wrapper_overhead_us) + model.prod_flush_us
        )
        cl = (
            model.cl_create_overhead_us + n * model.rerecord_per_node_us
            + r * (model.cl_replay_host_us + model.prod_flush_us + queue)
        )
        totals = {
            "torch_fallback": max(r * n * model.torch_op_host_us, torch_gpu),
            "direct_l0": max(direct, esimd_gpu),
            "command_list_replay": max(cl, esimd_gpu),
        }
        if enable_graph:
            graph = model.graph_instantiate_us + r * (
                model.graph_replay_host_us + model.prod_flush_us
            )
            totals["graph_replay"] = max(graph, esimd_gpu)
        if totals[mode] == min(totals.values()):
            return r
    return None


class DispatchTests(unittest.TestCase):
    model = CostModel(
        direct_launch_host_us=40, wrapper_overhead_us=12, prod_flush_us=6,
        cl_replay_host_us=14, rerecord_per_node_us=30, cl_create_overhead_us=40,
        non_imm_queue_extra_us=9, graph_replay_host_us=4, graph_instantiate_us=180,
        torch_op_host_us=75, gpu_kernel_us_per_node=3,
    )
    workload = WorkloadSignature(4, replays_per_recording=5)

    def test_direct_cost_and_single_flush_per_batch(self):
        result = choose_dispatch(self.workload, model=self.model, enable_replay=False)
        self.assertEqual(result.mode, "direct_l0")
        self.assertEqual(result.reason, "lowest_e2e")
        # (4 * (40 + 12) + 6) / 4
        self.assertAlmostEqual(result.est_host_us_per_call, 53.5, delta=1e-9)
        self.assertAlmostEqual(result.est_e2e_us_per_call, 53.5, delta=1e-9)
        self.assertEqual(result.amortized_record_us_per_call, 0)
        self.assertEqual(result.break_even_replays, 1)

    def test_cl_setup_and_native_queue(self):
        immediate = choose_dispatch(self.workload, model=self.model)
        regular = choose_dispatch(
            replace(self.workload, is_immediate_stream=False), model=self.model
        )
        self.assertEqual(immediate.mode, "command_list_replay")
        self.assertEqual(regular.mode, "command_list_replay")
        # (40 + 4 * 30) / (4 * 5) = 8, plus (14 + 6) / 4, plus 9 / 4 on a queue.
        self.assertAlmostEqual(immediate.amortized_record_us_per_call, 8, delta=1e-9)
        self.assertAlmostEqual(immediate.est_host_us_per_call, 13, delta=1e-9)
        self.assertAlmostEqual(immediate.est_e2e_us_per_call, 13, delta=1e-9)
        self.assertAlmostEqual(regular.amortized_record_us_per_call, 8, delta=1e-9)
        self.assertAlmostEqual(regular.est_host_us_per_call, 15.25, delta=1e-9)
        self.assertAlmostEqual(regular.est_e2e_us_per_call, 15.25, delta=1e-9)

    def test_graph_cost_and_exact_tie(self):
        result = choose_dispatch(self.workload, model=self.model, enable_graph=True)
        self.assertEqual(result.mode, "graph_replay")
        # 180 / (5 * 4) + (4 + 6) / 4
        self.assertAlmostEqual(result.amortized_record_us_per_call, 9, delta=1e-9)
        self.assertAlmostEqual(result.est_host_us_per_call, 11.5, delta=1e-9)
        self.assertAlmostEqual(result.est_e2e_us_per_call, 11.5, delta=1e-9)
        self.assertEqual(result.break_even_replays, 2)
        tied = choose_dispatch(WorkloadSignature(4, 2), model=self.model, enable_graph=True)
        self.assertEqual(tied.mode, "command_list_replay")
        self.assertEqual(tied.reason, "stable_tie_break")
        self.assertAlmostEqual(tied.est_e2e_us_per_call, 25, delta=1e-9)

    def test_pipeline_and_gpu_speedup(self):
        workload = replace(self.workload, avg_gpu_kernel_us=120, esimd_speedup_vs_torch=2)
        fast = choose_dispatch(workload, model=self.model)
        self.assertEqual(fast.mode, "command_list_replay")
        self.assertEqual(fast.reason, "lower_host_on_tie")
        self.assertAlmostEqual(fast.est_host_us_per_call, 13, delta=1e-9)
        self.assertAlmostEqual(fast.est_e2e_us_per_call, 60, delta=1e-9)
        self.assertEqual(fast.break_even_replays, 1)
        # Torch has the lower host cost, but ESIMD saves more on the GPU.
        cheap_host = replace(self.model, torch_op_host_us=30)
        direct = choose_dispatch(workload, model=cheap_host, enable_replay=False)
        self.assertEqual(direct.mode, "direct_l0")
        self.assertAlmostEqual(direct.est_e2e_us_per_call, 60, delta=1e-9)
        tied_gpu = choose_dispatch(
            replace(workload, esimd_speedup_vs_torch=1), model=cheap_host, enable_replay=False
        )
        self.assertEqual(tied_gpu.mode, "torch_fallback")
        self.assertEqual(tied_gpu.reason, "lower_host_on_tie")
        self.assertAlmostEqual(tied_gpu.est_e2e_us_per_call, 120, delta=1e-9)

    def test_slow_esimd_and_preference_override(self):
        model = replace(self.model, gpu_kernel_us_per_node=50)
        workload = replace(self.workload, esimd_speedup_vs_torch=0.5)
        slow = choose_dispatch(workload, model=model, enable_graph=True)
        self.assertEqual(slow.mode, "torch_fallback")
        self.assertEqual(slow.reason, "lowest_e2e")
        self.assertEqual(slow.amortized_record_us_per_call, 0)
        self.assertAlmostEqual(slow.est_host_us_per_call, 75, delta=1e-9)
        self.assertAlmostEqual(slow.est_e2e_us_per_call, 75, delta=1e-9)
        forced = choose_dispatch(workload, model=model, prefer_torch_when_faster=False)
        self.assertEqual(forced.mode, "command_list_replay")
        self.assertAlmostEqual(forced.est_e2e_us_per_call, 100, delta=1e-9)
        old_wrapper = choose_dispatch(
            WorkloadSignature(1), model=CostModel(wrapper_overhead_us=80)
        )
        self.assertEqual(old_wrapper.mode, "torch_fallback")

    def test_workload_gpu_override_including_zero(self):
        workload = WorkloadSignature(16, 200)
        model = CostModel(gpu_kernel_us_per_node=123)
        self.assertEqual(choose_dispatch(workload).est_e2e_us_per_call, 8)
        self.assertEqual(choose_dispatch(workload, model=model).est_e2e_us_per_call, 123)
        explicit = choose_dispatch(replace(workload, avg_gpu_kernel_us=8), model=model)
        self.assertEqual(explicit.est_e2e_us_per_call, 8)
        zero = choose_dispatch(replace(workload, avg_gpu_kernel_us=0), model=model)
        self.assertAlmostEqual(zero.est_e2e_us_per_call, 1.18125, delta=1e-9)

    def test_non_xpu_always_uses_torch(self):
        workload = WorkloadSignature(
            16, 200, avg_gpu_kernel_us=110, is_xpu_device=False, esimd_speedup_vs_torch=10
        )
        for prefer in (True, False):
            result = choose_dispatch(workload, prefer_torch_when_faster=prefer, enable_graph=True)
            self.assertEqual(result.mode, "torch_fallback")
            self.assertEqual(result.reason, "non_xpu")
            self.assertEqual(result.est_host_us_per_call, 70)
            self.assertEqual(result.est_e2e_us_per_call, 110)
            self.assertIsNone(result.break_even_replays)

    def test_default_modes_and_feature_gates(self):
        single = choose_dispatch(WorkloadSignature(1, 1))
        self.assertEqual(single.mode, "direct_l0")
        self.assertEqual(single.est_host_us_per_call, 69)
        repeated = WorkloadSignature(16, 200)
        cl = choose_dispatch(repeated)
        self.assertEqual(cl.mode, "command_list_replay")
        self.assertAlmostEqual(cl.est_host_us_per_call, 1.18125, delta=1e-9)
        self.assertEqual(cl.est_e2e_us_per_call, 8)
        self.assertEqual(choose_dispatch(repeated, enable_graph=True).mode, "graph_replay")
        unsupported = replace(repeated, graph_supported=False)
        self.assertEqual(choose_dispatch(unsupported, enable_graph=True), cl)
        disabled = choose_dispatch(repeated, enable_graph=True, enable_replay=False)
        self.assertEqual(disabled.mode, "direct_l0")
        only = choose_dispatch(repeated, enable_replay=False, prefer_torch_when_faster=False)
        self.assertEqual(only.reason, "only_candidate")
        self.assertIsNone(only.break_even_replays)
        with self.assertRaises(ValueError):
            policy.break_even_replays(unsupported, "graph_replay", enable_graph=True)

    def test_dynamic_shapes_rebuild_on_each_execution(self):
        small = WorkloadSignature(1, 1000, requires_dynamic_shapes=True)
        self.assertEqual(choose_dispatch(small, enable_graph=True).mode, "direct_l0")
        self.assertIsNone(policy.break_even_replays(small, "command_list_replay"))
        self.assertIsNone(policy.break_even_replays(small, "graph_replay", enable_graph=True))
        large = replace(small, num_nodes=4)
        rebuilt = choose_dispatch(large, enable_graph=True)
        self.assertEqual(rebuilt, choose_dispatch(WorkloadSignature(4, 1), enable_graph=True))
        self.assertEqual(rebuilt.mode, "command_list_replay")
        self.assertEqual(rebuilt.break_even_replays, 1)
        self.assertAlmostEqual(rebuilt.amortized_record_us_per_call, 60, delta=1e-9)
        self.assertAlmostEqual(rebuilt.est_e2e_us_per_call, 63.75, delta=1e-9)


class BreakEvenTests(unittest.TestCase):
    def test_closed_form_against_batch_scan(self):
        default = CostModel()
        single = WorkloadSignature(1)
        cl = "command_list_replay"
        graph = "graph_replay"
        cases = [
            (single, default, "direct_l0", False, 1),
            (single, default, cl, False, 2),
            (WorkloadSignature(16), default, cl, False, 1),
            (single, replace(default, cl_replay_host_us=69), cl, False, None),
            (single, replace(default, cl_replay_host_us=69, cl_create_overhead_us=0,
                             rerecord_per_node_us=0), cl, False, 1),
            (single, replace(default, torch_op_host_us=25), cl, False, 11),
            (replace(single, is_immediate_stream=False), default, cl, False, 3),
            (replace(single, avg_gpu_kernel_us=90, esimd_speedup_vs_torch=0.5),
             default, cl, False, None),
            # Graph must beat the declining CL cost too, not just direct launch.
            (single, default, graph, True, 232),
            (single, default, cl, True, 2),
            # At N=2 the GPU floor is reached before host costs cross.
            (WorkloadSignature(2), default, graph, True, 200),
            (single, replace(default, graph_replay_host_us=15), graph, True, None),
        ]
        for workload, model, mode, enabled, expected in cases:
            with self.subTest(workload=workload, model=model, mode=mode):
                scanned = scan_break_even(workload, model, mode, range(1, 5000), enabled)
                self.assertEqual(scanned, expected)
                threshold = policy.break_even_replays(
                    workload, mode, model=model, enable_graph=enabled,
                )
                self.assertEqual(threshold, scanned)

    def test_full_scan_including_hundred_thousandth_replay(self):
        workload = WorkloadSignature(1, 100001)
        model = CostModel(cl_replay_host_us=68, cl_create_overhead_us=99955)
        decision = choose_dispatch(workload, model=model)
        self.assertEqual(decision.mode, "command_list_replay")
        self.assertEqual(decision.break_even_replays, 100000)
        scanned = scan_break_even(workload, model, decision.mode, range(1, 100001))
        self.assertEqual(scanned, decision.break_even_replays)

    def test_threshold_can_precede_host_win(self):
        at_threshold = choose_dispatch(WorkloadSignature(2, 200), enable_graph=True)
        later = choose_dispatch(WorkloadSignature(2, 300), enable_graph=True)
        self.assertEqual(at_threshold.mode, "command_list_replay")
        self.assertEqual(later.mode, "graph_replay")
        self.assertEqual(later.break_even_replays, 200)
        self.assertEqual(at_threshold.est_e2e_us_per_call, later.est_e2e_us_per_call)
        self.assertLess(later.est_host_us_per_call, at_threshold.est_host_us_per_call)

    def test_decimal_ceiling_at_exact_crossing(self):
        model = CostModel(direct_launch_host_us=0.3, wrapper_overhead_us=0,
                          cl_replay_host_us=0.2, cl_create_overhead_us=0.3,
                          rerecord_per_node_us=0, gpu_kernel_us_per_node=0)
        # Binary float subtraction would round 0.3 / (0.3 - 0.2) above 3.
        exact = choose_dispatch(WorkloadSignature(1, 3), model=model)
        later = choose_dispatch(WorkloadSignature(1, 4), model=model)
        self.assertEqual(exact.mode, "direct_l0")
        self.assertEqual(exact.reason, "stable_tie_break")
        self.assertEqual(later.mode, "command_list_replay")
        self.assertEqual(later.break_even_replays, 3)


class ValidationTests(unittest.TestCase):
    def test_every_cost_rejects_invalid_values(self):
        for field in fields(CostModel):
            for value in (-1, float("nan"), float("inf"), True, False, "1", None):
                with self.subTest(name=field.name, value=value):
                    with self.assertRaisesRegex(ValueError, field.name):
                        CostModel(**{field.name: value})
        zero = CostModel(**dict.fromkeys(CostModel().to_dict(), 0))
        decision = choose_dispatch(WorkloadSignature(1), model=zero, enable_graph=True)
        self.assertEqual(decision.mode, "direct_l0")
        self.assertEqual(decision.est_e2e_us_per_call, 0)
        self.assertEqual(decision.break_even_replays, 1)

    def test_workload_types_bounds_and_hashability(self):
        workload = WorkloadSignature(1)
        self.assertEqual({workload: 42}[WorkloadSignature(1)], 42)
        for name in ("num_nodes", "replays_per_recording"):
            for value in (0, -1, True, 1.0, 1.5, "1", None, float("nan"), float("inf")):
                with self.subTest(name=name, value=value):
                    with self.assertRaisesRegex(ValueError, name):
                        replace(workload, **{name: value})
        for value in (-1, True, False, "1", float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                replace(workload, avg_gpu_kernel_us=value)
            with self.assertRaises(ValueError):
                replace(workload, esimd_speedup_vs_torch=value)
        with self.assertRaises(ValueError):
            replace(workload, esimd_speedup_vs_torch=0)
        flags = ("is_immediate_stream", "is_xpu_device", "graph_supported", "requires_dynamic_shapes")
        for name in flags:
            with self.assertRaisesRegex(ValueError, name):
                replace(workload, **{name: 1})
        for name in ("enable_graph", "enable_replay", "prefer_torch_when_faster"):
            with self.assertRaisesRegex(ValueError, name):
                choose_dispatch(workload, **{name: "false"})

    def test_decision_rejects_invalid_costs_and_overflow(self):
        workload = WorkloadSignature(1)
        result = choose_dispatch(workload)
        for name in ("est_host_us_per_call", "est_e2e_us_per_call", "amortized_record_us_per_call"):
            for invalid in (True, -1, float("inf"), float("nan")):
                with self.assertRaisesRegex(ValueError, name):
                    replace(result, **{name: invalid})
        for invalid in (0, -1, 1.0, True):
            with self.assertRaisesRegex(ValueError, "break_even_replays"):
                replace(result, break_even_replays=invalid)
        huge = CostModel(direct_launch_host_us=1e308, wrapper_overhead_us=1e308)
        with self.assertRaises(ValueError):
            choose_dispatch(workload, model=huge, enable_replay=False, prefer_torch_when_faster=False)

    def test_strict_calibration_schema(self):
        model = CostModel(prod_flush_us=4.75)
        data = model.to_dict()
        self.assertEqual(policy.validate_policy_dict(data), [])
        self.assertEqual(CostModel.from_dict(data), model)
        self.assertTrue(policy.validate_policy_dict([]))
        del data["prod_flush_us"]
        data["extra"] = 1
        data["wrapper_overhead_us"] = True
        errors = policy.validate_policy_dict(data)
        self.assertEqual(len(errors), 3)
        self.assertTrue(any("prod_flush_us" in error for error in errors))
        self.assertTrue(any("extra" in error for error in errors))
        self.assertTrue(any("wrapper_overhead_us" in error for error in errors))
        with self.assertRaises(ValueError):
            CostModel.from_dict(data)
        self.assertEqual(model.prod_flush_us, 4.75)

    def test_round_trip_and_failed_atomic_replace(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "calibration.json"
            old = CostModel(prod_flush_us=8.5).to_dict()
            new = CostModel(prod_flush_us=2).to_dict()
            policy.save_policy(path, old)
            self.assertEqual(policy.load_policy(path), old)
            original = path.read_bytes()
            with self.assertRaises(ValueError):
                policy.save_policy(path, {**new, "prod_flush_us": float("inf")})
            self.assertEqual(path.read_bytes(), original)
            with mock.patch.object(policy.os, "replace", side_effect=OSError("rename failed")):
                with self.assertRaises(OSError):
                    policy.save_policy(path, new)
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(list(path.parent.iterdir()), [path])
            policy.save_policy(path, new)
            self.assertEqual(policy.load_policy(path), new)
            self.assertNotEqual(path.read_bytes(), original)

    def test_corrupt_json_and_invalid_calibration_fail_closed(self):
        data = CostModel().to_dict()
        duplicate = '{"prod_flush_us": 5, ' + json.dumps(data)[1:]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "calibration.json"
            for text in ("{", "null", "{}", duplicate, json.dumps({**data, "other": 3}),
                         json.dumps({**data, "torch_op_host_us": float("nan")})):
                with self.subTest(text=text):
                    path.write_text(text, encoding="utf-8")
                    with self.assertRaises(ValueError):
                        policy.load_policy(path)


class SweepTests(unittest.TestCase):
    def test_dimensions_order_and_deterministic_json(self):
        rows = policy.estimate_sweep()
        self.assertEqual(len(rows), 30)
        self.assertEqual(json.dumps(rows).encode(), json.dumps(policy.estimate_sweep()).encode())
        self.assertEqual(rows[0]["mode"], "direct_l0")
        self.assertEqual(rows[-1]["mode"], "command_list_replay")
        custom = policy.estimate_sweep((4, 1), iter((20, 1)))
        pairs = [(row["num_nodes"], row["replays_per_recording"]) for row in custom]
        self.assertEqual(pairs, [(4, 20), (4, 1), (1, 20), (1, 1)])
        self.assertEqual(policy.estimate_sweep((), (1,)), [])
        for row in rows:
            workload = WorkloadSignature(row["num_nodes"], row["replays_per_recording"])
            decision = choose_dispatch(workload)
            self.assertEqual({k: row[k] for k in decision.to_dict()}, decision.to_dict())

    def test_demo_cli_json_and_table(self):
        command = [sys.executable, "-B", str(MODULE_PATH), "--demo"]
        result = subprocess.run([*command, "--json"], capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        rows = json.loads(result.stdout)
        self.assertIsInstance(rows, list)
        self.assertEqual(rows, policy.estimate_sweep())
        table = subprocess.run(command, capture_output=True, text=True, timeout=30)
        self.assertEqual(table.returncode, 0, table.stderr)
        self.assertEqual(len(table.stdout.splitlines()), 31)
        self.assertIn("break_even_replays", table.stdout.splitlines()[0])
        self.assertIn("command_list_replay", table.stdout)


class PolicyBoundaryTests(unittest.TestCase):
    def test_speedup_moves_decisions_monotonically_away_from_torch(self):
        # At equal GPU times torch's 30 us host beats direct, but loses to replay.
        model = CostModel(torch_op_host_us=30)
        cases = [
            (1, False, "direct_l0", 2.0, 69),
            (10, False, "command_list_replay", 1.0, 50),
            (300, True, "graph_replay", 1.0, 50),
        ]
        for r, graph, mode, switch, fastest in cases:
            with self.subTest(replays=r, graph=graph):
                previous = 100
                for speedup in (0.5, 1.0, 2.0):
                    workload = WorkloadSignature(
                        1, r, avg_gpu_kernel_us=100, esimd_speedup_vs_torch=speedup
                    )
                    result = choose_dispatch(workload, model=model, enable_graph=graph)
                    self.assertEqual(result.mode, mode if speedup >= switch else "torch_fallback")
                    self.assertLessEqual(result.est_e2e_us_per_call, previous)
                    self.assertEqual(result.est_e2e_us_per_call, fastest if speedup == 2 else 100)
                    previous = result.est_e2e_us_per_call

    def test_queue_penalty_delays_and_can_prevent_cl_break_even(self):
        immediate = WorkloadSignature(2, 2)
        regular = replace(immediate, is_immediate_stream=False)
        baseline = choose_dispatch(immediate)
        self.assertEqual(baseline.mode, "command_list_replay")
        self.assertEqual(baseline.est_host_us_per_call, 45)
        # At 48 us extra per batch, the CL ties direct at 69 us per node.
        # At 123 us extra, even its limiting host cost reaches 69 us.
        cases = ((0, 2), (6, 2), (24, 2), (47, 2), (48, 2), (54, 3), (123, None))
        for extra, threshold in cases:
            with self.subTest(extra=extra):
                model = CostModel(non_imm_queue_extra_us=extra)
                self.assertEqual(choose_dispatch(immediate, model=model), baseline)
                result = choose_dispatch(regular, model=model)
                expected = "command_list_replay" if extra < 48 else "direct_l0"
                self.assertEqual(result.mode, expected)
                self.assertEqual(result.est_host_us_per_call, min(45 + extra / 2, 69))
                self.assertEqual(result.est_e2e_us_per_call, result.est_host_us_per_call)
                self.assertEqual(
                    policy.break_even_replays(regular, "command_list_replay", model=model),
                    threshold,
                )

    def test_graph_setup_moves_crossing_against_best_non_graph_mode(self):
        workload = WorkloadSignature(1)
        previous = 0
        # 12 + setup/R <= 15 + 105/R. At these crossings CL beats direct and torch.
        for setup, expected in ((800, 232), (8000, 2632), (12500, 4132)):
            with self.subTest(setup=setup):
                model = CostModel(graph_instantiate_us=setup)
                threshold = policy.break_even_replays(
                    workload, "graph_replay", model=model, enable_graph=True
                )
                self.assertEqual(threshold, expected)
                self.assertGreater(threshold, previous)
                scanned = scan_break_even(workload, model, "graph_replay", range(1, 5000), True)
                self.assertEqual(threshold, scanned)
                previous = threshold
                before = WorkloadSignature(1, threshold - 1)
                at = WorkloadSignature(1, threshold)
                alternative = choose_dispatch(at, model=model, enable_graph=False)
                self.assertEqual(alternative.mode, "command_list_replay")
                self.assertEqual(
                    choose_dispatch(before, model=model, enable_graph=True),
                    choose_dispatch(before, model=model, enable_graph=False),
                )
                winner = choose_dispatch(at, model=model, enable_graph=True)
                self.assertEqual(winner.mode, "graph_replay")
                self.assertEqual(winner.break_even_replays, threshold)
                self.assertLess(winner.est_e2e_us_per_call, alternative.est_e2e_us_per_call)

    def test_million_replays_converge_to_per_node_submission_cost(self):
        model = CostModel(prod_flush_us=4)
        for graph, mode, limit, setup in (
            (False, "command_list_replay", 19 / 16, 780 / 16),
            (True, "graph_replay", 16 / 16, 800 / 16),
        ):
            with self.subTest(mode=mode):
                previous = None
                for r in (10**3, 10**6, 10**12):
                    workload = WorkloadSignature(16, r)
                    result = choose_dispatch(workload, model=model, enable_graph=graph)
                    self.assertEqual(result.mode, mode)
                    amortized = setup / r
                    self.assertAlmostEqual(result.amortized_record_us_per_call, amortized, delta=1e-15)
                    self.assertAlmostEqual(result.est_host_us_per_call, limit + amortized, delta=1e-14)
                    self.assertEqual(result.est_e2e_us_per_call, 8)
                    self.assertGreater(result.est_host_us_per_call, limit)
                    if previous is not None:
                        self.assertLess(result.est_host_us_per_call, previous)
                    previous = result.est_host_us_per_call

    def test_manual_calibration_round_trip_and_strict_schema(self):
        raw = {
            "non_imm_queue_extra_us": 0,
            "torch_op_host_us": 71.5,
            "graph_instantiate_us": 910,
            "graph_replay_host_us": 10.0,
            "cl_create_overhead_us": 63,
            "rerecord_per_node_us": 40.25,
            "cl_replay_host_us": 13.75,
            "prod_flush_us": 2,
            "wrapper_overhead_us": 80,
            "direct_launch_host_us": 48.8,
            "gpu_kernel_us_per_node": 9.25,
        }
        original = json.dumps(raw, sort_keys=True)
        self.assertEqual(policy.validate_policy_dict(raw), [])
        model = CostModel.from_dict(raw)
        exported = model.to_dict()
        self.assertEqual(json.dumps(exported, sort_keys=True), original)
        self.assertEqual(CostModel.from_dict(exported), model)
        exported["prod_flush_us"] = 12
        self.assertEqual(model.prod_flush_us, 2)
        self.assertEqual(json.dumps(raw, sort_keys=True), original)
        for name in raw:
            with self.subTest(field=name):
                missing = raw.copy()
                del missing[name]
                for invalid in (missing, {**raw, name: True}, {**raw, name: str(raw[name])}):
                    with self.assertRaisesRegex(ValueError, name):
                        CostModel.from_dict(invalid)
        for extra in ("num_nodes", "enable_graph", "graph_supported"):
            with self.assertRaisesRegex(ValueError, extra):
                CostModel.from_dict({**raw, extra: 1})

    def test_json_nonzero_cost_cannot_silently_underflow_to_zero(self):
        data = CostModel().to_dict()
        del data["prod_flush_us"]
        prefix = json.dumps(data)[:-1] + ', "prod_flush_us": '
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "calibration.json"
            for literal in ("-1e-400", "1E-400"):
                with self.subTest(literal=literal):
                    path.write_text(prefix + literal + "}", encoding="utf-8")
                    with self.assertRaises(ValueError):
                        policy.load_policy(path)
            for literal in ("0.0e-400", "5e-324"):
                with self.subTest(literal=literal):
                    path.write_text(prefix + literal + "}", encoding="utf-8")
                    self.assertEqual(policy.load_policy(path)["prod_flush_us"], float(literal))

    def test_deeply_nested_invalid_policy_raises_value_error(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "calibration.json"
            # CPython's C JSON decoder can exceed the Python recursion limit.
            depth = 10_000
            path.write_text("[" * depth + "0" + "]" * depth, encoding="utf-8")
            with self.assertRaises(ValueError):
                policy.load_policy(path)


class MeasuredCostModelBuilderTests(unittest.TestCase):
    def _synth_calibration(self):
        def branch(ex2_a, ex2_b, rp_a, rp_b, fresh_a, fresh_b, reset_a, reset_b, single_us):
            pts = {}
            for x in (1, 8, 16, 32):
                pts[str(x)] = {
                    "ex2_batch_host_us": ex2_a + ex2_b * x,
                    "replay_run_host_us": rp_a + rp_b * x,
                    "fresh_create_plus_record_close_us": fresh_a + fresh_b * x,
                    "warm_reset_record_close_us": reset_a + reset_b * x,
                }
            return {"points": pts, "single_launch_host_us": single_us}

        return {
            "immediate": branch(5.0, 27.5, 10.0, 0.4, 50.0, 35.0, 20.0, 22.0, 40.84),
            "queue": branch(8.0, 42.0, 100.0, 2.5, 400.0, 300.0, 250.0, 120.0, 55.12),
        }

    def test_fit_line_recovers_exact_linear_parameters(self):
        intercept, slope = policy._fit_line([1.0, 2.0, 4.0, 10.0], [3.25 + 2.5 * x for x in (1.0, 2.0, 4.0, 10.0)])
        self.assertAlmostEqual(intercept, 3.25, places=12)
        self.assertAlmostEqual(slope, 2.5, places=12)
        with self.assertRaises(ValueError):
            policy._fit_line([1.0], [2.0])
        with self.assertRaises(ValueError):
            policy._fit_line([1.0, 1.0], [2.0, 3.0])
        with self.assertRaises(ValueError):
            policy._fit_line([1.0, 2.0], [1.0])

    def test_builder_exact_parameters_per_api_mode_and_branch(self):
        cal = self._synth_calibration()
        m_imm_ex2_fresh = policy.build_measured_cost_model(cal, is_immediate_stream=True, api="ex2", rebind_mode="fresh", python_wrapper_us=12.0)
        self.assertAlmostEqual(m_imm_ex2_fresh.direct_launch_host_us, 27.5, places=6)
        self.assertAlmostEqual(m_imm_ex2_fresh.wrapper_overhead_us, 12.0, places=6)
        self.assertAlmostEqual(m_imm_ex2_fresh.cl_replay_host_us, 10.0 + 0.4 * ((1 + 8 + 16 + 32) / 4.0), places=6)
        self.assertAlmostEqual(m_imm_ex2_fresh.cl_create_overhead_us, 50.0, places=6)
        self.assertAlmostEqual(m_imm_ex2_fresh.rerecord_per_node_us, 35.0, places=6)
        self.assertEqual(m_imm_ex2_fresh.prod_flush_us, 0.0)
        self.assertEqual(m_imm_ex2_fresh.non_imm_queue_extra_us, 0.0)

        m_imm_launch_reset = policy.build_measured_cost_model(cal, is_immediate_stream=True, api="launch", rebind_mode="reset")
        self.assertAlmostEqual(m_imm_launch_reset.direct_launch_host_us, 40.84, places=6)
        self.assertAlmostEqual(m_imm_launch_reset.cl_create_overhead_us, 20.0, places=6)
        self.assertAlmostEqual(m_imm_launch_reset.rerecord_per_node_us, 22.0, places=6)

        m_q = policy.build_measured_cost_model(cal, is_immediate_stream=False, api="ex2", rebind_mode="fresh")
        self.assertAlmostEqual(m_q.direct_launch_host_us, 42.0, places=6)
        self.assertAlmostEqual(m_q.cl_replay_host_us, 100.0 + 2.5 * ((1 + 8 + 16 + 32) / 4.0), places=6)
        self.assertAlmostEqual(m_q.rerecord_per_node_us, 300.0, places=6)

        for m in (m_imm_ex2_fresh, m_imm_launch_reset, m_q):
            self.assertEqual(policy.validate_policy_dict(m.to_dict()), [])
            self.assertEqual(policy.CostModel.from_dict(m.to_dict()), m)

    def test_builder_choose_dispatch_matches_independent_closed_form(self):
        cal = self._synth_calibration()
        model = policy.build_measured_cost_model(cal, is_immediate_stream=True, api="ex2", rebind_mode="fresh")
        w = WorkloadSignature(16, replays_per_recording=50, avg_gpu_kernel_us=2.0)
        got = policy.choose_dispatch(w, model=model, prefer_torch_when_faster=False)
        # Batch replay host = mean of synth rp values = 15.7; CL per node = (15.7/16) + (50 + 16*35)/(16*50)
        self.assertEqual(got.mode, "command_list_replay")
        expected_host = ((10.0 + 0.4 * ((1 + 8 + 16 + 32) / 4.0)) / 16.0) + (50.0 + 16.0 * 35.0) / (16.0 * 50.0)
        self.assertAlmostEqual(got.est_host_us_per_call, expected_host, delta=1e-5)
        self.assertAlmostEqual(got.est_e2e_us_per_call, max(expected_host, 2.0), delta=1e-5)

    def test_embedded_measured_cost_model_schema_roundtrip_and_no_double_prod(self):
        for imm in (True, False):
            for api in ("ex2", "launch"):
                m = policy.measured_cost_model(is_immediate_stream=imm, api=api)
                self.assertEqual(policy.validate_policy_dict(m.to_dict()), [])
                self.assertEqual(policy.CostModel.from_dict(m.to_dict()), m)
                self.assertEqual(m.prod_flush_us, 0.0)
                self.assertEqual(m.non_imm_queue_extra_us, 0.0)
                self.assertGreater(m.direct_launch_host_us, 0.0)
                self.assertGreater(m.cl_replay_host_us, 0.0)
                self.assertGreater(m.rerecord_per_node_us, 0.0)

    def test_embedded_measured_model_captures_stream_cost_asymmetry(self):
        imm = policy.measured_cost_model(is_immediate_stream=True)
        q = policy.measured_cost_model(is_immediate_stream=False)
        # Measured non-immediate batch replay submission and recording cost far exceed immediate.
        self.assertGreater(q.cl_replay_host_us, 2.5 * imm.cl_replay_host_us)
        self.assertGreater(q.rerecord_per_node_us, 3.0 * imm.rerecord_per_node_us)

    def test_embedded_measured_model_high_reuse_static_chain_selects_replay(self):
        for imm in (True, False):
            model = policy.measured_cost_model(is_immediate_stream=imm)
            w = WorkloadSignature(32, replays_per_recording=200, is_immediate_stream=imm, avg_gpu_kernel_us=5.0)
            got = policy.choose_dispatch(w, model=model, prefer_torch_when_faster=False)
            self.assertEqual(got.mode, "command_list_replay")
            # At 200 replays amortized recording cost per node is tiny relative to 32 direct launches
            self.assertLess(got.est_host_us_per_call, model.direct_launch_host_us)

    def test_builder_rejects_invalid_options_and_bad_calibration(self):
        cal = self._synth_calibration()
        with self.assertRaises(ValueError):
            policy.build_measured_cost_model(cal, api="bogus")
        with self.assertRaises(ValueError):
            policy.build_measured_cost_model(cal, rebind_mode="bogus")
        with self.assertRaises(ValueError):
            policy.build_measured_cost_model(cal, python_wrapper_us=-1)
        with self.assertRaises(ValueError):
            policy.build_measured_cost_model(cal, python_wrapper_us=float("nan"))
        with self.assertRaises(ValueError):
            policy.build_measured_cost_model({"immediate": {"points": {"1": cal["immediate"]["points"]["1"]}}})
        broken = self._synth_calibration()
        broken["queue"]["points"]["8"]["replay_run_host_us"] = float("nan")
        with self.assertRaises(ValueError):
            policy.build_measured_cost_model(broken, is_immediate_stream=False)
        no_single = self._synth_calibration()
        del no_single["immediate"]["single_launch_host_us"]
        with self.assertRaises(ValueError):
            policy.build_measured_cost_model(no_single, api="launch")


if __name__ == "__main__":
    unittest.main()
