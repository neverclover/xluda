"""Pure-CPU unit tests for tools/esimd_replay_envelope_bench.py (no GPU, 0 SKIP)."""

from __future__ import annotations

import copy
import importlib.util
import pathlib
import random
import subprocess
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]
TOOL = ROOT / "tools" / "esimd_replay_envelope_bench.py"


def _load():
    spec = importlib.util.spec_from_file_location("env_bench_under_test", TOOL)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["env_bench_under_test"] = mod
    spec.loader.exec_module(mod)
    return mod


m = _load()


def _pt(x, y, qualifies=True, ratio=1.2):
    return {"meta": {"x": x, "y": y}, "measurement": {"qualifies": qualifies, "median_ratio": ratio}}


class FakeClock:
    def __init__(self):
        self.t = 0.0


class FakeEvent:
    def __init__(self, clock):
        self.clock = clock
        self.t = None

    def record(self):
        self.t = self.clock.t

    def elapsed_time(self, other):
        # torch Event elapsed_time returns milliseconds between self and other
        return (other.t - self.t) / 1000.0


class FakeXPU:
    def __init__(self, clock):
        self.clock = clock

    def Event(self, enable_timing=False):
        return FakeEvent(self.clock)

    def synchronize(self):
        return None


class FakeTorch:
    def __init__(self, clock):
        self.xpu = FakeXPU(clock)


class FakeGraph:
    def __init__(self, clock, label, us_per_node, trace):
        self.clock = clock
        self.label = label
        self.us_per_node = us_per_node
        self.trace = trace
        self.closed = False
        self.fail_at_call = None
        self.calls = 0

    def run(self):
        self.calls += 1
        self.trace.append(self.label)
        if self.fail_at_call is not None and self.calls >= self.fail_at_call:
            return False
        self.clock.t += self.us_per_node * 10  # caller sets chain accordingly via us_per_node*len(nodes) handled below
        return True

    def close(self):
        self.closed = True


class FakeSession:
    def __init__(self, clock, trace, cand_us, base_us):
        self.clock = clock
        self.trace = trace
        self.cand_us = cand_us
        self.base_us = base_us
        self.graphs = []
        self.fail_label = None
        self.fail_after_runs = None

    def create_graph(self, nodes):
        label = "cand" if nodes[0][0] == "c_stem" else "base"
        us = self.cand_us if label == "cand" else self.base_us
        g = FakeGraph(self.clock, label, us, self.trace)
        # Scale clock advance by len(nodes) so per-node timing is exact.
        real_run = g.run

        def run_impl():
            g.calls += 1
            g.trace.append(label)
            if self.fail_label == label and self.fail_after_runs is not None and g.calls >= self.fail_after_runs:
                return False
            self.clock.t += us * len(nodes)
            return True

        g.run = run_impl
        self.graphs.append(g)
        return g


class EnvBenchCoreTests(unittest.TestCase):
    def test_01_percentile_math_and_validation(self):
        vals = [10.0, 20.0, 30.0, 40.0]
        self.assertAlmostEqual(m.percentile(vals, 0.0), 10.0)
        self.assertAlmostEqual(m.percentile(vals, 1.0), 40.0)
        self.assertAlmostEqual(m.percentile(vals, 0.5), 25.0)
        self.assertAlmostEqual(m.percentile([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 0.1), 1.9)
        self.assertEqual(m.percentile([7.0], 0.1), 7.0)
        for bad in ([], [1, 2, 3]):
            for q in (-0.01, 1.01, float("nan")):
                if bad:
                    with self.assertRaises(ValueError):
                        m.percentile(bad, q)
        with self.assertRaises(ValueError):
            m.percentile([], 0.5)

    def test_02_analyze_pairs_exact_stats_and_ratio_direction(self):
        pairs = [(10.0, 5.0), (12.0, 6.0), (20.0, 10.0)]  # all ratios 2.0
        d = m.analyze_pairs(pairs)
        self.assertEqual(d["rounds"], 3)
        self.assertAlmostEqual(d["baseline_us_per_node_median"], 12.0)
        self.assertAlmostEqual(d["candidate_us_per_node_median"], 6.0)
        self.assertAlmostEqual(d["median_ratio"], 2.0)
        self.assertAlmostEqual(d["p10_ratio"], 2.0)
        self.assertAlmostEqual(d["ratio_of_medians"], 2.0)
        self.assertTrue(d["qualifies"])
        self.assertIn("baseline_us_per_node/candidate_us_per_node", d["ratio_direction"])

    def test_03_p10_tail_guard_catches_candidate_stall_median_misses(self):
        # 9 rounds at ratio 1.03, 1 round candidate stall ratio 0.5 -> median 1.03 (>=1.02) but p10 < 1.0.
        pairs = [(10.3, 10.0)] * 9 + [(5.0, 10.0)]
        d = m.analyze_pairs(pairs)
        self.assertAlmostEqual(d["median_ratio"], 1.03, places=3)
        self.assertLess(d["p10_ratio"], 1.0)
        self.assertFalse(d["qualifies"])
        # Explicitly relaxing p10 bound with full knowledge makes it qualify (thresholds are explicit config).
        d2 = m.analyze_pairs(pairs, min_median_ratio=1.02, min_p10_ratio=0.5)
        self.assertTrue(d2["qualifies"])

    def test_04_analyze_pairs_invalid_inputs_rejected(self):
        bad_cases = [
            [], [[]], [(1.0,)], [(1.0, 2.0, 3.0)], [(0.0, 1.0)], [(1.0, -1.0)],
            [(float("nan"), 1.0)], [(1.0, float("inf"))], [("10", 2.0)], [(True, 2.0)],
        ]
        for bc in bad_cases:
            with self.subTest(bc=bc), self.assertRaises(ValueError):
                m.analyze_pairs(bc)
        for bad_th in (-0.1, float("nan")):
            with self.assertRaises(ValueError):
                m.analyze_pairs([(10.0, 5.0)], min_median_ratio=bad_th)
            with self.assertRaises(ValueError):
                m.analyze_pairs([(10.0, 5.0)], min_p10_ratio=bad_th)

    def test_05_normalize_config_strict_types(self):
        cfg = m.normalize_config()
        self.assertEqual(cfg["chain_len"], 32)
        self.assertEqual(cfg["min_p10_ratio"], 1.0)
        cfg2 = m.normalize_config({"chain_len": 16, "min_median_ratio": 1.05})
        self.assertEqual(cfg2["chain_len"], 16)
        self.assertEqual(cfg2["min_median_ratio"], 1.05)
        for bad in (
            {"chain_len": True}, {"chain_len": 1.5}, {"rounds": 0}, {"reps_per_round": -1},
            {"batches_per_round": 0}, {"min_median_ratio": -0.1}, {"unknown_key": 1},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                m.normalize_config(bad)
        with self.assertRaises(ValueError):
            m.normalize_config("not a dict")


class DeriveBoxesTests(unittest.TestCase):
    def _assert_boxes_valid_and_maximal(self, boxes, pts, xk="x", yk="y"):
        pt_map = {(p["meta"][xk], p["meta"][yk]): p for p in pts}
        rects = []
        for b in boxes:
            x0, x1 = b[xk + "_range"]
            y0, y1 = b[yk + "_range"]
            self.assertLessEqual(x0, x1)
            self.assertLessEqual(y0, y1)
            inside = [p for (x, y), p in pt_map.items() if x0 <= x <= x1 and y0 <= y <= y1]
            # Verify no unmeasured holes on the measured coordinate sets within range:
            xs_in = sorted({x for (x, _) in pt_map if x0 <= x <= x1})
            ys_in = sorted({y for (_, y) in pt_map if y0 <= y <= y1})
            self.assertEqual(len(inside), len(xs_in) * len(ys_in), "box has missing holes")
            self.assertTrue(all(p["measurement"]["qualifies"] for p in inside), "box contains failing point")
            self.assertEqual(b["point_count"], len(inside))
            rects.append((x0, x1, y0, y1))
        # No box strictly contained in another box in returned list
        for i, r1 in enumerate(rects):
            for j, r2 in enumerate(rects):
                if i != j:
                    strict = (r1[0] >= r2[0] and r1[1] <= r2[1] and r1[2] >= r2[2] and r1[3] <= r2[3])
                    eq = r1 == r2
                    self.assertFalse(strict and not eq, f"box {r1} subsumed by {r2} yet both returned")

    def test_06_full_grid_single_box(self):
        pts = [_pt(x, y, True, 1.1 + 0.01 * x) for x in range(3) for y in range(4)]
        boxes = m.derive_grid_boxes(pts, x_key="x", y_key="y")
        self.assertEqual(len(boxes), 1)
        b = boxes[0]
        self.assertEqual(b["x_range"], [0, 2])
        self.assertEqual(b["y_range"], [0, 3])
        self.assertEqual(b["point_count"], 12)
        self.assertAlmostEqual(b["min_median_ratio"], min(p["measurement"]["median_ratio"] for p in pts), places=4)

    def test_07_hole_in_grid_never_spanned_and_permutation_deterministic(self):
        pts = [_pt(x, y, not (x == 1 and y == 1), 1.2 if not (x == 1 and y == 1) else 0.8) for x in range(3) for y in range(3)]
        boxes = m.derive_grid_boxes(pts, x_key="x", y_key="y")
        self.assertGreater(len(boxes), 1)
        self._assert_boxes_valid_and_maximal(boxes, pts)
        shuffled = list(pts)
        for seed in range(8):
            random.Random(seed).shuffle(shuffled)
            self.assertEqual(m.derive_grid_boxes(shuffled, x_key="x", y_key="y"), boxes)

    def test_08_missing_unmeasured_point_blocks_rectangle_span(self):
        # 3x3 minus center completely missing -> no rectangle may span across center.
        pts = [_pt(x, y, True, 1.3) for x in range(3) for y in range(3) if not (x == 1 and y == 1)]
        boxes = m.derive_grid_boxes(pts, x_key="x", y_key="y")
        self._assert_boxes_valid_and_maximal(boxes, pts)
        # A 2x2 corner all-present block is reported (point_count 4)
        self.assertTrue(any(b["point_count"] == 3 and b["x_range"] == [0, 2] and b["y_range"] == [0, 0] for b in boxes))

    def test_09_empty_and_bad_grid_inputs(self):
        self.assertEqual(m.derive_grid_boxes([], x_key="x", y_key="y"), [])
        with self.assertRaises(ValueError):
            m.derive_grid_boxes([_pt(1, 1), _pt(1, 1)], x_key="x", y_key="y")
        with self.assertRaises(ValueError):
            m.derive_grid_boxes([{"meta": {"x": True, "y": 1}, "measurement": {"qualifies": True, "median_ratio": 1.1}}], x_key="x", y_key="y")
        with self.assertRaises(ValueError):
            m.derive_grid_boxes([{"meta": {"x": 1, "y": 1}, "measurement": {"qualifies": 1, "median_ratio": 1.1}}], x_key="x", y_key="y")

    def test_10_disjoint_islands_and_noncontiguous_coordinates(self):
        # Two disjoint qualifying clusters separated by failing diagonal line
        pts = []
        for x in range(5):
            for y in range(5):
                q = (x + y < 2) or (x + y > 6)
                pts.append(_pt(x * 10, y * 10, q, 1.15 if q else 0.7))
        boxes = m.derive_grid_boxes(pts, x_key="x", y_key="y")
        self.assertGreaterEqual(len(boxes), 2)
        self._assert_boxes_valid_and_maximal(boxes, pts)


class ReportValidationTests(unittest.TestCase):
    def _sample_report(self):
        specs = [
            {"case_id": "c0", "meta": {"M": 64, "K": 4096}, "payload": 1},
            {"case_id": "c1", "meta": {"M": 4096, "K": 1024}, "payload": 2},
        ]

        def fake_measure(spec, cfg):
            assert cfg["chain_len"] == 16
            if spec["meta"]["M"] == 64:
                return [(9.0 + 0.05 * i, 4.0) for i in range(16)]
            return [(4.0, 8.0) for _ in range(16)]

        return m.build_report(specs, fake_measure, candidate_stem="cand_k", baseline_stem="base_k", config={"chain_len": 16})

    def test_11_build_and_validate_report_happy_path(self):
        specs = [
            {"case_id": "c0", "meta": {"M": 64, "K": 4096}, "payload": 1},
            {"case_id": "c1", "meta": {"M": 4096, "K": 1024}, "payload": 2},
        ]
        seen_payloads = []

        def fake_measure(spec, cfg):
            seen_payloads.append(spec["payload"])
            self.assertEqual(cfg["rounds"], 7)
            return [(9.0, 4.0) for _ in range(cfg["rounds"])] if spec["meta"]["M"] == 64 else [(4.0, 8.0) for _ in range(cfg["rounds"])]

        rep = m.build_report(specs, fake_measure, candidate_stem="cand_k", baseline_stem="base_k")
        self.assertEqual(seen_payloads, [1, 2])
        self.assertEqual(m.validate_report(rep), [])
        self.assertEqual(rep["summary"]["total_cases"], 2)
        self.assertEqual(rep["summary"]["qualified_cases"], 1)
        self.assertEqual(rep["summary"]["qualified_fraction"], 0.5)
        self.assertTrue(rep["results"][0]["measurement"]["qualifies"])
        self.assertFalse(rep["results"][1]["measurement"]["qualifies"])
        # meta copied, not aliased to caller dict
        specs[0]["meta"]["M"] = 999
        self.assertEqual(rep["results"][0]["meta"]["M"], 64)

    def test_12_build_report_input_guards(self):
        specs = [{"case_id": "a", "meta": {}}, {"case_id": "a", "meta": {}}]
        with self.assertRaises(ValueError):
            m.build_report(specs, lambda s, c: [(1, 1)], candidate_stem="c", baseline_stem="b")
        with self.assertRaises(ValueError):
            m.build_report([], lambda s, c: [(1, 1)], candidate_stem="c", baseline_stem="b")
        with self.assertRaises(ValueError):
            m.build_report([{"case_id": "a"}], lambda s, c: [(1, 1)], candidate_stem="same", baseline_stem="same")
        with self.assertRaises(ValueError):
            m.build_report([{"case_id": "a"}], lambda s, c: [(1, 1)], candidate_stem="  ", baseline_stem="b")
        with self.assertRaises(ValueError):
            m.build_report([{"case_id": "a", "meta": []}], lambda s, c: [(1, 1)], candidate_stem="c", baseline_stem="b")
        with self.assertRaises(ValueError):
            m.build_report([{"case_id": "a"}], "not callable", candidate_stem="c", baseline_stem="b")

    def test_13_validate_report_catches_tampering(self):
        base = self._sample_report()
        self.assertEqual(m.validate_report(base), [])
        mutations = [
            lambda r: r.update(schema_version=2),
            lambda r: r.update(schema_version=True),
            lambda r: r.update(schema_version=1.0),
            lambda r: r.update(kind="wrong_kind"),
            lambda r: r.update(baseline_stem=r["candidate_stem"]),
            lambda r: r["results"][1]["measurement"].update(qualifies=True),
            lambda r: r["results"][0]["measurement"].update(median_ratio=0.2),
            lambda r: r["results"][0]["measurement"].update(qualifies=1),
            lambda r: r["results"][0]["measurement"].update(baseline_us_per_node_median=0),
            lambda r: r["results"][0]["measurement"].update(rounds=0),
            lambda r: r["results"][0].update(case_id=r["results"][1]["case_id"]),
            lambda r: r["summary"].update(total_cases=99),
            lambda r: r["summary"].update(qualified_cases=99),
            lambda r: r.update(derived_boxes="not-a-list"),
            lambda r: r["config"].update(rounds=0),
        ]
        for idx, mut in enumerate(mutations):
            r = copy.deepcopy(base)
            mut(r)
            errs = m.validate_report(r)
            self.assertTrue(errs, f"mutation {idx} not caught")
        with self.assertRaises(ValueError):
            m.analyze_pairs([(0.0, 1.0)])
        r_bad = copy.deepcopy(base)
        r_bad["results"][0]["meta"] = "bad"
        self.assertTrue(m.validate_report(r_bad))


class CliAndImportTests(unittest.TestCase):
    def test_14_module_import_is_stdlib_only_under_dash_S(self):
        code = (
            "import importlib.util, sys\n"
            f"p = r'{TOOL}'\n"
            "s = importlib.util.spec_from_file_location('eb_clean', p)\n"
            "m = importlib.util.module_from_spec(s)\n"
            "s.loader.exec_module(m)\n"
            "assert 'torch' not in sys.modules, 'torch imported at module top!'\n"
            "print('CLEAN_STDLIB_IMPORT_OK')\n"
        )
        p = subprocess.run([sys.executable, "-B", "-S", "-c", code], capture_output=True, text=True, timeout=60)
        self.assertEqual(p.returncode, 0, p.stderr[-500:])
        self.assertIn("CLEAN_STDLIB_IMPORT_OK", p.stdout)

    def test_15_cli_rejects_bad_grid_before_touching_gpu(self):
        common = ["--family", "gemv_bf16", "--candidate-stem", "c", "--baseline-stem", "b"]
        rc1 = m.main(common + ["--grid", "{not valid json"])
        self.assertEqual(rc1, 2)
        rc2 = m.main(common + ["--grid", "[]"])
        self.assertEqual(rc2, 2)
        # Invalid config threshold also rejected (ValueError) before hardware init
        with self.assertRaises(ValueError):
            m.main(common + ["--grid", '[{"M":64,"K":1024}]', "--chain-len", "0"])


class HardwareRunnerLogicMockTests(unittest.TestCase):
    def _make_runner(self, cand_us=4.0, base_us=8.0):
        clock = FakeClock()
        trace = []
        r = object.__new__(m.L0ReplayPairRunner)
        r._torch = FakeTorch(clock)
        r._closed = False
        r._sess = FakeSession(clock, trace, cand_us, base_us)
        r._clock = clock
        r._trace = trace
        return r

    def test_16_measure_node_pair_exact_per_node_math_and_alternating_order(self):
        r = self._make_runner(cand_us=4.0, base_us=8.0)
        chain = 5
        cfg = m.normalize_config({"chain_len": chain, "rounds": 3, "reps_per_round": 4, "batches_per_round": 4})
        cand_nodes = [("c_stem", 1, (1,))] * chain
        base_nodes = [("b_stem", 1, (1,))] * chain
        pairs = r.measure_node_pair(cand_nodes, base_nodes, cfg)
        self.assertEqual(len(pairs), 3)
        for b_us, c_us in pairs:
            self.assertAlmostEqual(b_us, 8.0, places=6)
            self.assertAlmostEqual(c_us, 4.0, places=6)
        # Per batch (reps_per_round=4 runs each): first batch order base(4 calls), cand(4 calls); second batch cand(4), base(4)
        run_trace = [t for t in r._trace]
        self.assertEqual(r._trace[:8], ["cand", "base"] * 4)
        post_warm = r._trace[8:]
        # Round 0 batch 0: base x4 then cand x4; batch 1: cand x4 then base x4
        self.assertEqual(post_warm[:8], ["base"] * 4 + ["cand"] * 4)
        self.assertEqual(post_warm[8:16], ["cand"] * 4 + ["base"] * 4)
        # Both graphs closed in finally
        self.assertTrue(all(g.closed for g in r._sess.graphs))

    def test_17_measure_node_pair_failure_closes_graphs_and_raises(self):
        r = self._make_runner()
        r._sess.fail_label = "cand"
        r._sess.fail_after_runs = 10  # fails during timed phase (after warmup)
        cfg = m.normalize_config({"chain_len": 2, "rounds": 2})
        with self.assertRaises(RuntimeError):
            r.measure_node_pair([("c_stem", 1, (1,))] * 2, [("b_stem", 1, (1,))] * 2, cfg)
        self.assertTrue(all(g.closed for g in r._sess.graphs))

    def test_18_runner_argument_guards_and_closed_state(self):
        r = self._make_runner()
        cfg = m.normalize_config()
        with self.assertRaises(ValueError):
            r.measure_node_pair([], [], cfg)
        with self.assertRaises(ValueError):
            r.measure_node_pair([("c_stem", 1, ())], [("b_stem", 1, ()), ("b_stem", 1, ())], cfg)
        r._closed = True
        with self.assertRaises(RuntimeError):
            r.measure_node_pair([("c_stem", 1, ())], [("b_stem", 1, ())], cfg)


class ShapeAndStemPreValidationTests(unittest.TestCase):
    def test_19_shape_and_stem_validation_without_gpu(self):
        self.assertEqual(m._validate_family_shapes("gemv_bf16", [{"M": 64, "K": 1024}], "c", "b", True), [{"M": 64, "K": 1024}])
        for bad_shapes in (
            [{"M": 0, "K": 1024}], [{"M": 64, "K": -1}], [{"M": True, "K": 1024}],
            [{"M": 64}], ["not-a-dict"], [{"M": 64, "K": 1024}, {"M": 64, "K": 1024}],
        ):
            with self.subTest(bad=bad_shapes), self.assertRaises(ValueError):
                m._validate_family_shapes("gemv_bf16", bad_shapes, "c", "b", True)
        # Non-unique allowed when not deriving boxes, but rejected when deriving boxes
        dup = [{"M": 64, "K": 1024}, {"M": 64, "K": 1024}]
        self.assertEqual(len(m._validate_family_shapes("gemv_bf16", dup, "c", "b", False)), 2)
        with self.assertRaises(ValueError):
            m._validate_family_shapes("gemv_bf16", dup, "c", "b", True)
        with self.assertRaises(ValueError):
            m._validate_family_shapes("gemv_bf16", [{"M": 1, "K": 1024}], "same", "same", False)
        # CLI --derive-boxes with duplicate grid returns rc=2 cleanly offline before touching GPU
        rc = m.main(["--family", "gemv_bf16", "--candidate-stem", "c", "--baseline-stem", "b",
                     "--grid", '[{"M":64,"K":1024},{"M":64,"K":1024}]', "--derive-boxes"])
        self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main()
