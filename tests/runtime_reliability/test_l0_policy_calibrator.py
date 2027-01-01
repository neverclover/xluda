"""CPU-only checks for fitting Level Zero dispatch costs."""

import importlib.util
import json
import math
import random
import sys
import unittest
from dataclasses import replace
from itertools import product
from pathlib import Path


TOOLS = Path(__file__).resolve().parents[2] / "tools"
spec = importlib.util.spec_from_file_location(
    "l0_policy_calibrator", TOOLS / "l0_policy_calibrator.py"
)
cal = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cal)
pol = cal._load_policy()

NODES = (2, 4, 8, 16)
REPLAYS = (2, 4, 8, 16, 64)
FITTED = ("direct_launch_host_us", "cl_replay_host_us", "rerecord_per_node_us")


def _samples(model, immediate):
    """Convert the policy's per-node estimates into one total per batch."""
    rows = []
    flush = model.prod_flush_us
    queue = 0.0 if immediate else model.non_imm_queue_extra_us
    for n in NODES:
        direct = model.direct_launch_host_us + model.wrapper_overhead_us + flush / n
        rows.append({
            "kind": "direct",
            "num_nodes": n,
            "host_us_total": n * direct,
            "wrapper_overhead_us": n * model.wrapper_overhead_us + flush,
        })
        submit = (model.cl_replay_host_us + flush + queue) / n
        setup = (model.cl_create_overhead_us + n * model.rerecord_per_node_us) / n
        for r in REPLAYS:
            rows.append({
                "kind": "replay",
                "num_nodes": n,
                "replays_per_recording": r,
                "host_us_total": n * (submit + setup / r),
            })
    return rows


def _replay(n, r, total, **extra):
    return dict(kind="replay", num_nodes=n, replays_per_recording=r,
                host_us_total=total, **extra)


class LinearAlgebraTests(unittest.TestCase):
    def test_two_by_two_pivots_and_preserves_inputs(self):
        matrix, rhs = [[0, 2], [3, 4]], [-4, 1]
        x, y = cal.solve_linear_system(matrix, rhs)
        self.assertAlmostEqual(x, 3, delta=1e-9)
        self.assertAlmostEqual(y, -2, delta=1e-9)
        self.assertEqual(matrix, [[0, 2], [3, 4]])
        self.assertEqual(rhs, [-4, 1])

    def test_three_by_three(self):
        matrix = [[2, 1, -1], [-3, -1, 2], [-2, 1, 2]]
        result = cal.solve_linear_system(matrix, [8, -11, -3])
        for actual, expected in zip(result, (2, 3, -1), strict=True):
            self.assertAlmostEqual(actual, expected, delta=1e-9)

    def test_singular_and_pivot_threshold(self):
        with self.assertRaises(ValueError):
            cal.solve_linear_system([[1, 2], [3, 6]], [1, 3])
        with self.assertRaises(ValueError):
            cal.solve_linear_system([[-1e-16]], [1.0])
        self.assertEqual(cal.solve_linear_system([[-1e-15]], [2e-15]), [-2.0])

    def test_overflow_during_elimination_is_rejected(self):
        # Both rows are finite but the second pivot would overflow to infinity.
        with self.assertRaises(ValueError):
            cal.solve_linear_system([[1e308, 1e308], [-1e308, 1e308]], [1e308, 0])
        with self.assertRaises(ValueError):
            cal.least_squares([[1e200]], [1])

    def test_invalid_dimensions(self):
        for matrix, rhs in (([], []), ([[]], [1]), ([[1], [2, 3]], [4, 5]),
                            ([[1, 2]], [1]), ([[1]], []), ([[1]], [1, 2]),
                            ([1], [2]), (None, [])):
            for solve in (cal.solve_linear_system, cal.least_squares):
                with self.subTest(solve=solve.__name__, matrix=matrix, rhs=rhs):
                    with self.assertRaises(ValueError):
                        solve(matrix, rhs)
        with self.assertRaises(ValueError):
            cal.solve_linear_system([[1], [2]], [3, 4])

    def test_invalid_coefficients_targets_and_ridge(self):
        for bad in (True, False, math.inf, -math.inf, math.nan, None, "1", 10**500):
            for solve in (cal.solve_linear_system, cal.least_squares):
                with self.assertRaises(ValueError):
                    solve([[bad]], [1])
                with self.assertRaises(ValueError):
                    solve([[1]], [bad])
            with self.assertRaises(ValueError):
                cal.least_squares([[1]], [1], ridge=bad)
        with self.assertRaises(ValueError):
            cal.least_squares([[1]], [1], ridge=-0.01)

    def test_exact_line(self):
        xs = range(-4, 5)
        result = cal.least_squares([[1, x] for x in xs], [2.5 - 3 * x for x in xs])
        self.assertLess(abs(result["coef"][0] - 2.5), 1e-7)
        self.assertLess(abs(result["coef"][1] + 3.0), 1e-7)
        self.assertLess(abs(result["r_squared"] - 1), 1e-9)
        self.assertLess(result["residual_norm"], 1e-7)
        self.assertEqual((result["n_samples"], result["n_features"]), (9, 2))

    def test_residual_norm_and_constant_target_convention(self):
        fit = cal.least_squares([[1], [1]], [1, 3], ridge=0)
        self.assertAlmostEqual(fit["residual_norm"], math.sqrt(2))
        self.assertEqual(fit["r_squared"], 0.0)
        exact = cal.least_squares([[1], [1], [1]], [0.1] * 3, ridge=0)
        self.assertEqual(exact["r_squared"], 1.0)
        shrunk = cal.least_squares([[1], [1]], [2, 2], ridge=2)
        self.assertEqual(shrunk["coef"], [1.0])
        self.assertEqual(shrunk["r_squared"], 0.0)

    def test_regularization_is_optional(self):
        matrix = [[1, 1], [2, 2]]
        with self.assertRaises(ValueError):
            cal.least_squares(matrix, [2, 4], ridge=0)
        fit = cal.least_squares(matrix, [2, 4], ridge=1)
        for value in fit["coef"]:
            self.assertAlmostEqual(value, 10 / 11)


class CalibrationTests(unittest.TestCase):
    def test_real_policy_module_and_measured_defaults(self):
        self.assertEqual(Path(pol.__file__).resolve(), TOOLS / "l0_graph_policy.py")
        self.assertIs(sys.modules[pol.__name__], pol)
        self.assertIs(cal._load_policy(), pol)
        model = cal.calibrate_cost_model([])
        self.assertIsInstance(model, pol.CostModel)
        self.assertEqual(model, pol.measured_cost_model())

    def test_direct_fit_uses_batch_offset_and_origin(self):
        samples = [
            {"num_nodes": 1, "host_us_total": 5},
            {"num_nodes": 3, "host_us_total": 11, "wrapper_overhead_us": 2},
        ]
        self.assertAlmostEqual(cal.calibrate_direct_launch_us(samples), 32 / 10)
        samples[1]["wrapper_overhead_us"] = 20
        with self.assertRaises(ValueError):
            cal.calibrate_direct_launch_us(samples)

    def test_noiseless_recovery_and_dispatch_on_both_streams(self):
        for immediate in (True, False):
            with self.subTest(immediate=immediate):
                base = pol.measured_cost_model(
                    is_immediate_stream=immediate, api="ex2", rebind_mode="reset"
                )
                samples = _samples(base, immediate)
                fitted = cal.calibrate_cost_model(samples, is_immediate_stream=immediate)
                for field in FITTED:
                    truth = getattr(base, field)
                    self.assertLess(abs(getattr(fitted, field) - truth) / truth, 1e-6)
                for n, r in product(NODES, REPLAYS):
                    workload = pol.WorkloadSignature(
                        num_nodes=n, replays_per_recording=r, is_immediate_stream=immediate
                    )
                    original = pol.choose_dispatch(workload, model=base)
                    updated = pol.choose_dispatch(workload, model=fitted)
                    self.assertEqual(updated.mode, original.mode)
                    difference = updated.est_host_us_per_call - original.est_host_us_per_call
                    self.assertLess(abs(difference), 1e-6)

    def test_changed_costs_drive_actual_dispatch(self):
        truth = replace(pol.measured_cost_model(), direct_launch_host_us=3.0,
                        cl_replay_host_us=16.0, rerecord_per_node_us=16.0)
        fitted = cal.calibrate_cost_model(_samples(truth, True))
        direct = pol.choose_dispatch(pol.WorkloadSignature(2, 2), model=fitted)
        self.assertEqual(direct.mode, "direct_l0")
        self.assertAlmostEqual(direct.est_host_us_per_call, 3.0)
        replay = pol.choose_dispatch(pol.WorkloadSignature(16, 64), model=fitted)
        self.assertEqual(replay.mode, "command_list_replay")
        self.assertAlmostEqual(replay.est_host_us_per_call, 1.25)
        self.assertAlmostEqual(replay.amortized_record_us_per_call, 0.25)

    def test_deterministic_noise_on_both_streams(self):
        rng = random.Random(12345)
        for immediate in (True, False):
            with self.subTest(immediate=immediate):
                base = pol.measured_cost_model(is_immediate_stream=immediate)
                rows = _samples(base, immediate)
                design, targets = [], []
                for row in rows:
                    row["host_us_total"] *= rng.uniform(0.95, 1.05)
                    if row["kind"] == "replay":
                        r = row["replays_per_recording"]
                        design.append([1.0, row["num_nodes"] / r])
                        targets.append(row["host_us_total"] - base.cl_create_overhead_us / r)
                fitted = cal.calibrate_cost_model(rows, is_immediate_stream=immediate)
                for field in FITTED:
                    truth = getattr(base, field)
                    self.assertLess(abs(getattr(fitted, field) - truth) / truth, 0.08)
                fit = cal.least_squares(design, targets, ridge=0)
                self.assertGreater(fit["r_squared"], 0.9)
                self.assertAlmostEqual(fit["coef"][0], fitted.cl_replay_host_us)
                self.assertAlmostEqual(fit["coef"][1], fitted.rerecord_per_node_us)

    def test_nonzero_flush_wrapper_and_queue(self):
        model = pol.CostModel(prod_flush_us=3, non_imm_queue_extra_us=7,
                              wrapper_overhead_us=2, cl_create_overhead_us=13)
        for immediate in (True, False):
            rows = _samples(model, immediate)
            direct = [row for row in rows if row["kind"] == "direct"]
            replay = [row for row in rows if row["kind"] == "replay"]
            self.assertAlmostEqual(cal.calibrate_direct_launch_us(direct),
                                   model.direct_launch_host_us)
            result = cal.calibrate_replay_params(
                replay, fixed_cl_create_overhead_us=model.cl_create_overhead_us,
                is_immediate_stream=immediate, base_model=model,
            )
            self.assertAlmostEqual(result["cl_replay_host_us"], model.cl_replay_host_us)
            self.assertAlmostEqual(result["rerecord_per_node_us"], model.rerecord_per_node_us)

    def test_effective_per_row_overrides(self):
        rows = [
            _replay(2, 2, 21, flush_us=1, queue_extra_us=2),
            _replay(8, 4, 26, prod_flush_us=2, non_imm_queue_extra_us=4),
        ]
        result = cal.calibrate_replay_params(
            rows, fixed_cl_create_overhead_us=8, is_immediate_stream=False
        )
        self.assertAlmostEqual(result["cl_replay_host_us"], 10)
        self.assertAlmostEqual(result["rerecord_per_node_us"], 4)

    def test_missing_kinds_preserve_other_costs(self):
        options = dict(is_immediate_stream=False, api="launch", rebind_mode="fresh")
        base = pol.measured_cost_model(**options)
        direct = [{"kind": "direct", "num_nodes": 4, "host_us_total": 48.0}]
        self.assertEqual(cal.calibrate_cost_model(direct, **options),
                         replace(base, direct_launch_host_us=12.0))
        truth = replace(base, cl_replay_host_us=5, rerecord_per_node_us=3)
        replay = [row for row in _samples(truth, False) if row["kind"] == "replay"]
        actual = cal.calibrate_cost_model(replay, **options)
        for field, value in truth.to_dict().items():
            self.assertAlmostEqual(getattr(actual, field), value)

    def test_insufficient_data_and_collinear_ratios(self):
        with self.assertRaises(ValueError):
            cal.calibrate_direct_launch_us([])
        for rows in ([], [_replay(1, 2, 4)],
                     [_replay(2, 4, 10), _replay(4, 8, 11)],
                     [_replay(101 * n, 3 * n, 5) for n in NODES]):
            with self.assertRaises(ValueError):
                cal.calibrate_replay_params(rows)

    def test_invalid_measurements_and_options(self):
        first, second = _replay(1, 2, 12), _replay(2, 2, 14)
        for key in ("num_nodes", "replays_per_recording", "host_us_total",
                    "flush_us", "queue_extra_us"):
            for bad in (True, -2.5, math.nan, math.inf, None):
                with self.assertRaises(ValueError) as caught:
                    cal.calibrate_replay_params([{**first, key: bad}, second])
                self.assertTrue(repr(bad) not in str(caught.exception))
        for key in ("num_nodes", "replays_per_recording", "host_us_total"):
            with self.assertRaises(ValueError):
                cal.calibrate_cost_model([{**first, key: 0}, second])
        for key in ("num_nodes", "replays_per_recording"):
            with self.assertRaises(ValueError):
                cal.calibrate_replay_params([{**first, key: 1.0}, second])
        for bad in (True, -1, math.nan, math.inf):
            with self.assertRaises(ValueError):
                cal.calibrate_direct_launch_us([dict(first, wrapper_overhead_us=bad)])
            with self.assertRaises(ValueError):
                cal.calibrate_replay_params([first, second], fixed_cl_create_overhead_us=bad)
        for invalid in (None, [None], [{}], [dict(kind="direct")], [dict(kind="other")]):
            with self.assertRaises(ValueError):
                cal.calibrate_cost_model(invalid)
        with self.assertRaises(ValueError):
            cal.calibrate_cost_model([], is_immediate_stream=1)

    def test_diagnostics_exclude_input_values(self):
        secret = ("private " + "sample ") * 3
        for options in ({"api": secret}, {"rebind_mode": secret}):
            with self.assertRaises(ValueError) as caught:
                cal.calibrate_cost_model([], **options)
            self.assertTrue(secret not in str(caught.exception))
        for sample in (dict(kind=secret), dict(kind="direct", num_nodes=1, host_us_total=secret)):
            with self.assertRaises(ValueError) as caught:
                cal.calibrate_cost_model([sample])
            self.assertTrue(secret not in str(caught.exception))
        errors = cal.validate_calibrated_model_dict({"cl_replay_host_us": secret})
        self.assertTrue(secret not in " ".join(errors))

    def test_model_validation_and_zero_fit(self):
        valid = pol.measured_cost_model().to_dict()
        self.assertEqual(cal.validate_calibrated_model_dict(valid), [])
        for field in valid:
            for value in (True, -1, math.inf, math.nan):
                errors = cal.validate_calibrated_model_dict({**valid, field: value})
                self.assertEqual(len(errors), 1)
                self.assertIn(field, errors[0])
        self.assertTrue(cal.validate_calibrated_model_dict(None))
        self.assertEqual(len(cal.validate_calibrated_model_dict({})), 2)
        for name in ("direct_launch_host_us", "cl_replay_host_us"):
            self.assertTrue(cal.validate_calibrated_model_dict({**valid, name: 0}))
        report = cal.build_calibration_report([
            dict(kind="direct", num_nodes=2, host_us_total=3, wrapper_overhead_us=3)
        ])
        self.assertEqual(report["model"]["direct_launch_host_us"], 0)
        self.assertEqual(len(report["validation_errors"]), 1)

    def test_report_counts_and_json_round_trip(self):
        options = dict(is_immediate_stream=False, api="launch", rebind_mode="fresh")
        base = pol.measured_cost_model(**options)
        samples = _samples(base, False)
        report = cal.build_calibration_report(samples, **options)
        self.assertEqual(report, {
            **options,
            "model": cal.calibrate_cost_model(samples, **options).to_dict(),
            "sample_counts": {"direct": 4, "replay": 20},
            "validation_errors": [],
        })
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)


class CalibrationBoundaryTests(unittest.TestCase):
    def test_direct_subtracts_each_nonzero_batch_wrapper_once(self):
        slope = 2.375
        rows = [
            dict(num_nodes=n, host_us_total=slope * n + offset, wrapper_overhead_us=offset)
            for n, offset in ((1, 9.5), (3, 1.25), (19, 50.0), (1024, 7.75))
        ]
        self.assertAlmostEqual(cal.calibrate_direct_launch_us(rows), slope, delta=1e-12)

    def test_standalone_replay_accepts_unlabelled_measurements(self):
        # A standalone fit has no kind column or direct observations.
        rows = [
            dict(num_nodes=1, replays_per_recording=2, host_us_total=19.25),
            dict(num_nodes=6, replays_per_recording=3, host_us_total=24.0),
            dict(num_nodes=8, replays_per_recording=4, host_us_total=23.0),
        ]
        result = cal.calibrate_replay_params(rows, fixed_cl_create_overhead_us=12.0)
        self.assertEqual(result.keys(), {"cl_replay_host_us", "rerecord_per_node_us"})
        self.assertAlmostEqual(result["cl_replay_host_us"], 11.0)
        self.assertAlmostEqual(result["rerecord_per_node_us"], 4.5)

    def test_direct_only_report_preserves_measured_replay(self):
        options = dict(is_immediate_stream=False, api="launch", rebind_mode="fresh")
        base = pol.measured_cost_model(**options)
        sample = dict(kind="direct", num_nodes=8, host_us_total=84.0, wrapper_overhead_us=4.0)
        report = cal.build_calibration_report([sample], **options)
        self.assertEqual(report["sample_counts"], {"direct": 1, "replay": 0})
        self.assertEqual(report["validation_errors"], [])
        self.assertAlmostEqual(report["model"]["direct_launch_host_us"], 10.0)
        for name in ("cl_replay_host_us", "rerecord_per_node_us", "cl_create_overhead_us"):
            self.assertAlmostEqual(report["model"][name], getattr(base, name))

    def test_replay_only_report_preserves_measured_direct(self):
        options = dict(is_immediate_stream=False, api="launch", rebind_mode="reset")
        base = pol.measured_cost_model(**options)
        rows = [_replay(n, r, 9 + (base.cl_create_overhead_us + n * 2.5) / r)
                for n, r in ((1, 4), (6, 2), (8, 1))]
        report = cal.build_calibration_report(rows, **options)
        self.assertEqual(report["sample_counts"], {"direct": 0, "replay": 3})
        self.assertEqual(report["validation_errors"], [])
        model = report["model"]
        self.assertAlmostEqual(model["direct_launch_host_us"], base.direct_launch_host_us)
        self.assertAlmostEqual(model["wrapper_overhead_us"], base.wrapper_overhead_us)
        self.assertAlmostEqual(model["cl_replay_host_us"], 9.0)
        self.assertAlmostEqual(model["rerecord_per_node_us"], 2.5)

    def test_validation_flags_each_invalid_creation_cost(self):
        model = pol.measured_cost_model().to_dict()
        for bad in (True, float("nan"), -1.0):
            with self.subTest(value_type=type(bad).__name__):
                invalid = dict(model, cl_create_overhead_us=bad)
                errors = cal.validate_calibrated_model_dict(invalid)
                self.assertIsInstance(errors, list)
                self.assertTrue(errors)
                self.assertIn("cl_create_overhead_us", errors[0])

    def test_all_measured_configurations_refit_and_preserve_other_fields(self):
        for imm, api, mode in product((True, False), ("ex2", "launch"), ("reset", "fresh")):
            options = dict(is_immediate_stream=imm, api=api, rebind_mode=mode)
            with self.subTest(**options):
                base = pol.measured_cost_model(**options)
                truth = replace(
                    base,
                    direct_launch_host_us=base.direct_launch_host_us + 1.5,
                    cl_replay_host_us=base.cl_replay_host_us + 3.0,
                    rerecord_per_node_us=base.rerecord_per_node_us + 0.75,
                )
                fitted = cal.calibrate_cost_model(_samples(truth, imm), **options)
                self.assertIsInstance(fitted, pol.CostModel)
                for name, expected in truth.to_dict().items():
                    self.assertAlmostEqual(getattr(fitted, name), expected, delta=1e-9, msg=name)

    def test_zero_slope_in_measured_fresh_recordings(self):
        base = pol.measured_cost_model(is_immediate_stream=True, rebind_mode="fresh")
        self.assertEqual(base.rerecord_per_node_us, 0.0)
        for points in (((1, 1), (2, 1), (8, 1)), ((1, 2), (1, 17))):
            with self.subTest(points=points):
                rows = [_replay(n, r, base.cl_replay_host_us + base.cl_create_overhead_us / r)
                        for n, r in points]
                fitted = cal.calibrate_cost_model(rows, rebind_mode="fresh")
                self.assertAlmostEqual(fitted.cl_replay_host_us, base.cl_replay_host_us)
                self.assertAlmostEqual(fitted.rerecord_per_node_us, 0.0, delta=1e-12)

    def test_zero_slope_respects_different_measurement_precisions(self):
        base = pol.measured_cost_model(rebind_mode="fresh")
        fixed = base.cl_create_overhead_us
        rows = [_replay(1, r, base.cl_replay_host_us + fixed / r) for r in (1, 4096)]
        result = cal.calibrate_replay_params(rows, fixed_cl_create_overhead_us=fixed)
        self.assertEqual(result["rerecord_per_node_us"], 0.0)
        for row in rows:
            predicted = result["cl_replay_host_us"] + fixed / row["replays_per_recording"]
            observed = row["host_us_total"]
            self.assertLessEqual(abs(predicted - observed), math.ulp(observed))

    def test_small_distinct_replay_ratios_remain_identifiable(self):
        for points in (((1, 65536), (1, 65537)), ((1, 10**8), (2, 10**8))):
            with self.subTest(points=points):
                rows = [_replay(n, r, 5.0 + 16.0 * n / r) for n, r in points]
                result = cal.calibrate_replay_params(rows)
                self.assertAlmostEqual(result["cl_replay_host_us"], 5.0, delta=1e-9)
                self.assertAlmostEqual(result["rerecord_per_node_us"], 16.0, delta=1e-6)

    def test_negative_replay_slope_still_fails(self):
        with self.assertRaises(ValueError):
            cal.calibrate_replay_params([_replay(1, 1, 10.0), _replay(2, 1, 9.999999)])

    def test_finite_direct_slope_despite_large_products(self):
        for n, total, expected in ((1000, 1e307, 1e304), (10**160, 2.5e160, 2.5)):
            with self.subTest(nodes=n):
                fitted = cal.calibrate_direct_launch_us([dict(num_nodes=n, host_us_total=total)])
                self.assertTrue(math.isclose(fitted, expected, rel_tol=1e-14))

    def test_many_replays_with_uneven_reuse(self):
        rows = [
            _replay(n, r, 23.75 + (15.0 + 4.125 * n) / r)
            for n, r in product(range(1, 1025), (1, 2, 3, 31, 127, 256, 4096, 65536))
        ]
        fitted = cal.calibrate_replay_params(rows, fixed_cl_create_overhead_us=15.0)
        self.assertAlmostEqual(fitted["cl_replay_host_us"], 23.75, delta=1e-9)
        self.assertAlmostEqual(fitted["rerecord_per_node_us"], 4.125, delta=1e-9)


if __name__ == "__main__":
    unittest.main()
