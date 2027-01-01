"""CPU checks for the Wave N2 proposal, independent of accelerator libraries."""

import copy
import itertools
import json
import math
import unittest

from tools.nx2_debate_route_model import build_default_params, evaluate_routes


def scenario(**edits):
    params = build_default_params()
    params["assumed_params"].update(edits)
    return {row["route_id"]: row for row in evaluate_routes(params)}


class TestRouteModel(unittest.TestCase):
    def test_deterministic_and_independent(self):
        params = build_default_params()
        before = copy.deepcopy(params)
        first = evaluate_routes(params)
        self.assertEqual(first, evaluate_routes(params))
        self.assertEqual(params, before)
        first[0]["phases_ms"]["kernel"] = 0
        params["measured_inputs"]["queue"]["cl_replay_host_us"] = 0
        self.assertEqual(build_default_params(), before)
        self.assertGreater(evaluate_routes(before)[0]["phases_ms"]["kernel"], 0)

    def test_measured_anchors_and_assumptions_are_separate(self):
        params = build_default_params()
        m, a = params["measured_inputs"], params["assumed_params"]
        self.assertTrue(m.keys().isdisjoint(a))
        self.assertEqual(m["total_score"], 100.0)
        self.assertEqual(m["fused_recurrent_gated_delta_rule_ms"], 2.1678400022210553)
        self.assertEqual(m["fi_paged_prefill_b2_q256_kv512_ms"], 3.762)
        self.assertEqual(m["fa_kvcache_paged_decode_b8_s1024_ms"], 0.297)
        self.assertEqual((m["rope_append_pair_us"], m["rope_append_fused_us"]), (119.67, 59.45))
        self.assertIn("gdn_kernel_ms", a)
        self.assertIn("prefill_legacy_gather_ms", a)
        self.assertIn("replays_per_recording", a)
        self.assertEqual(json.loads(json.dumps(params, allow_nan=False)), params)

    def test_contract_and_accounting_across_switches(self):
        flags = ("fuse_gdn_prep", "eliminate_kv_gather", "tile_gathered_prefill",
                 "fuse_rope_append", "replay_chain", "is_immediate_stream")
        for switches in itertools.product((False, True), repeat=len(flags)):
            params = build_default_params()
            params["assumed_params"].update(zip(flags, switches))
            rows = evaluate_routes(params)
            self.assertEqual([r["route_id"] for r in rows], ["R1", "R2", "R3"])
            for row in rows:
                with self.subTest(switches=switches, route=row["route_id"]):
                    self.assertEqual(row["model_kind"], "estimated_route_model")
                    self.assertIsInstance(row["assumptions"], list)
                    self.assertGreater(len(row["assumptions"]), 0)
                    costs = row["phases_ms"].values()
                    self.assertTrue(all(math.isfinite(v) and v >= 0 for v in costs))
                    self.assertGreater(row["estimated_ms"], 0)
                    self.assertAlmostEqual(sum(costs), row["estimated_ms"], delta=1e-9)
                    self.assertAlmostEqual(row["speedup"], row["baseline_ms"] / row["estimated_ms"])

    def test_disabled_routes_recover_same_layer_controls(self):
        rows = scenario(fuse_gdn_prep=False, eliminate_kv_gather=False, replay_chain=False)
        for key, ms in (("R1", 2.1678400022210553), ("R2", 3.762), ("R3", 0.11967)):
            self.assertAlmostEqual(rows[key]["baseline_ms"], ms, delta=1e-12)
            self.assertAlmostEqual(rows[key]["estimated_ms"], ms, delta=1e-12)
            self.assertAlmostEqual(rows[key]["speedup"], 1.0)
        self.assertEqual(rows["R3"]["layer"], "prebound_native_wall")
        fused = scenario(replay_chain=False, fuse_rope_append=True)["R3"]
        self.assertAlmostEqual(fused["estimated_ms"], 0.05945)
        self.assertAlmostEqual(fused["speedup"], 119.67 / 59.45)

    def test_fused_gdn_charges_norm_and_layout_work_once(self):
        old = scenario(fuse_gdn_prep=False)["R1"]
        new = scenario()["R1"]
        for key in ("prep", "restore_layout"):
            self.assertGreater(old["phases_ms"][key], 0)
            self.assertEqual(new["phases_ms"][key], 0)
        self.assertEqual(old["phases_ms"]["fused_work"], 0)
        self.assertGreater(new["phases_ms"]["fused_work"], 0)
        self.assertEqual(new["phases_ms"]["kernel"], old["phases_ms"]["kernel"])
        # Only explicit prep and restore budgets can disappear. Keep the
        # unprofiled part of the official call in both arms.
        retained = 2.1678400022210553 - (0.645 + 0.70 + 0.09)
        self.assertAlmostEqual(new["estimated_ms"],
                               retained + 0.42 + 0.12 + 0.02 + 0.05 + 0.085 + 0.90 / 10)
        self.assertLess(new["estimated_ms"], old["estimated_ms"])

    def test_direct_pages_isolate_gather_with_same_tiled_backend(self):
        tiled = scenario(eliminate_kv_gather=False, tile_gathered_prefill=True)["R2"]
        direct = scenario()["R2"]
        old, new = tiled["phases_ms"], direct["phases_ms"]
        self.assertEqual(old["kernel"], new["kernel"])
        self.assertGreater(old["kv_gather"], 0)
        self.assertEqual(new["kv_gather"], 0)
        self.assertEqual(old["page_walk"], 0)
        self.assertGreater(new["page_walk"], 0)
        self.assertAlmostEqual(tiled["estimated_ms"] - direct["estimated_ms"], 1.35 - 0.055)

    def test_shorter_service_never_increases_time(self):
        for route, knob in (("R1", "gdn_kernel_ms"), ("R1", "gdn_launch_ms"),
                            ("R2", "prefill_kernel_ms"), ("R2", "prefill_launch_ms"),
                            ("R3", "rope_pair_device_us"), ("R3", "replay_dispatch_us")):
            with self.subTest(knob=knob):
                times = [scenario(**{knob: v})[route]["estimated_ms"] for v in (0, 0.1, 10, 50)]
                self.assertEqual(times, sorted(times))
                self.assertLess(times[0], times[-1])

    def test_replay_overlaps_submit_with_device_service(self):
        direct, replay = scenario(replay_chain=False)["R3"], scenario()["R3"]
        p = replay["phases_ms"]
        self.assertLess(p["launch"], direct["phases_ms"]["launch"])
        self.assertEqual(p["kernel"], direct["phases_ms"]["kernel"])
        self.assertAlmostEqual(p["rebind"], 2 * 10.32816 / 16 / 1000)
        self.assertAlmostEqual(replay["estimated_ms"], (max(30, 17.5965 + 6) + 9) / 1000 + p["rebind"])
        self.assertLess(replay["estimated_ms"], direct["estimated_ms"])
        self.assertEqual(scenario(replay_dispatch_us=0)["R3"]["estimated_ms"], replay["estimated_ms"])

    def test_queue_rebind_can_lose_and_fusion_changes_node_count(self):
        frequent = scenario(is_immediate_stream=False, replays_per_recording=1)["R3"]
        stable = scenario(is_immediate_stream=False, replays_per_recording=16)["R3"]
        fused = scenario(is_immediate_stream=False, fuse_rope_append=True)["R3"]
        self.assertLess(frequent["speedup"], 1)
        self.assertLess(stable["estimated_ms"], frequent["estimated_ms"])
        self.assertAlmostEqual(frequent["phases_ms"]["rebind"], (60.962397 + 2 * 60.753762) / 1000)
        self.assertAlmostEqual(fused["phases_ms"]["rebind"], (60.962397 + 60.753762) / 16000)

    def test_fa_decode_control_cannot_subsidize_rope(self):
        params = build_default_params()
        before = evaluate_routes(params)
        params["measured_inputs"]["fa_kvcache_paged_decode_b8_s1024_ms"] *= 2
        self.assertEqual(evaluate_routes(params), before)

    def test_bad_costs_flags_and_negative_control_residuals_fail(self):
        for edits in ({"replay_chain": 1}, {"fuse_gdn_prep": "False"},
                      {"replays_per_recording": 0}, {"replays_per_recording": True},
                      {"prefill_kernel_ms": math.nan}, {"gdn_launch_ms": math.inf},
                      {"batch_sync_ms": -0.1}, {"fuse_gdn_prep": False, "gdn_kernel_ms": 3},
                      {"eliminate_kv_gather": False, "prefill_legacy_gather_ms": 5}):
            with self.subTest(edits=edits), self.assertRaises(ValueError):
                scenario(**edits)

    def test_gdn_input_only_keeps_output_and_unattributed_time(self):
        old = scenario(fuse_gdn_prep=False)["R1"]
        prep = scenario(gdn_write_bthd=False)["R1"]
        both = scenario()["R1"]
        for key in ("unattributed", "python_overhead", "launch", "batch_tail", "kernel"):
            self.assertAlmostEqual(old["phases_ms"][key], prep["phases_ms"][key])
            self.assertAlmostEqual(prep["phases_ms"][key], both["phases_ms"][key])
        self.assertEqual(prep["phases_ms"]["restore_layout"], 0.09)
        self.assertEqual(prep["phases_ms"]["bthd_write"], 0.0)
        self.assertAlmostEqual(old["estimated_ms"] - prep["estimated_ms"], 0.70 - 0.12)
        self.assertAlmostEqual(prep["estimated_ms"] - both["estimated_ms"], 0.09 - 0.02)
        zero = scenario(gdn_fused_work_ms=0, gdn_write_bthd=False)["R1"]
        self.assertAlmostEqual(zero["estimated_ms"], old["baseline_ms"] - 0.70)

    def test_gdn_replacement_cannot_spend_unknown_wall_time(self):
        # Change only the reference anchor. Unexplained extra time survives.
        params = build_default_params()
        before = evaluate_routes(params)[0]
        params["measured_inputs"][before["metric"]] += 0.25
        after = evaluate_routes(params)[0]
        self.assertAlmostEqual(after["estimated_ms"] - before["estimated_ms"], 0.25)
        self.assertAlmostEqual(after["phases_ms"]["unattributed"] -
                               before["phases_ms"]["unattributed"], 0.25)
        self.assertLess(scenario(gdn_fused_work_ms=0.90)["R1"]["speedup"], 1)

    def test_prefill_replaces_the_complete_backend_once(self):
        old = scenario(eliminate_kv_gather=False)["R2"]
        tiled = scenario(eliminate_kv_gather=False, tile_gathered_prefill=True)["R2"]
        direct = scenario()["R2"]
        self.assertEqual(old["phases_ms"]["legacy_attention"], 1.80)
        self.assertEqual(old["phases_ms"]["kernel"], 0.0)
        for row in (tiled, direct):
            self.assertEqual(row["phases_ms"]["legacy_attention"], 0.0)
            self.assertEqual(row["phases_ms"]["kernel"], 0.43)
            self.assertAlmostEqual(row["phases_ms"]["unattributed"], 3.762 - 0.205 - 1.35 - 1.80)
        self.assertAlmostEqual(old["estimated_ms"] - tiled["estimated_ms"], 1.80 - 0.43)
        self.assertAlmostEqual(direct["estimated_ms"], 3.762 - 1.35 - 1.80 + 0.055 + 0.43)

    def test_missed_proposed_paths_keep_canonical_production_control(self):
        rows = scenario(gdn_match=False, prefill_match=False, tile_gathered_prefill=True)
        for r in rows.values():
            self.assertTrue(any(s.startswith("whitelist_note") for s in r["assumptions"]))
        self.assertEqual(rows["R1"], scenario(fuse_gdn_prep=False)["R1"])
        self.assertEqual(rows["R2"], scenario(eliminate_kv_gather=False)["R2"])
        self.assertIn("cu_seqlens=None", rows["R1"]["assumptions"][0])

    def test_replay_signature_changes_replace_the_periodic_reset(self):
        for immediate, reset_us in ((True, 2 * 10.32816), (False, 60.962397 + 2 * 60.753762)):
            for rate in (0, 0.25, 1):
                r = scenario(is_immediate_stream=immediate, signature_change_rate=rate)["R3"]
                self.assertAlmostEqual(r["phases_ms"]["rebind"], rate * reset_us / 1000)
                self.assertEqual(r, scenario(is_immediate_stream=immediate,
                                             signature_change_rate=rate, replays_per_recording=1)["R3"])

    def test_replay_mix_charges_setup_reset_and_terminal_paths_exclusively(self):
        row = scenario(cold_rate=0.1, cold_setup_us=200, new_stream_rate=0.1,
                       new_stream_setup_us=300, direct_rate=0.2, direct_step_us=100,
                       fallback_rate=0.1, fallback_step_us=140, signature_change_rate=0.5)["R3"]
        p = row["phases_ms"]
        self.assertAlmostEqual(p["kernel"], 0.7 * 0.030)
        self.assertAlmostEqual(p["batch_tail"], 0.7 * 0.009)
        self.assertAlmostEqual(p["rebind"], 0.5 * 0.5 * 2 * 10.32816 / 1000)
        self.assertAlmostEqual(row["estimated_ms"],
                               (0.7 * 39 + 0.25 * 2 * 10.32816 + 20 + 30 + 20 + 14) / 1000)
        terminal = scenario(fallback_rate=1, fallback_step_us=180)["R3"]
        self.assertEqual(terminal["estimated_ms"], 0.180)
        self.assertEqual(terminal["phases_ms"]["fallback"], 0.180)

    def test_node_specific_replay_calibration_and_overrides(self):
        for immediate, single in ((True, 19.907), (False, 41.983)):
            edits = dict(is_immediate_stream=immediate, signature_change_rate=0,
                         pair_replay_host_us=42, replay_extra_node_us=3)
            pair = scenario(**edits)["R3"]
            fused = scenario(fuse_rope_append=True, **edits)["R3"]
            self.assertAlmostEqual(pair["estimated_ms"], (42 + 6 + 3 + 9) / 1000)
            self.assertAlmostEqual(fused["estimated_ms"], (single + 6 + 9) / 1000)

    def test_reject_impossible_mix_unknown_cost_and_inflated_lab_control(self):
        for edits in ({"signature_change_rate": 1.1}, {"new_stream_rate": -0.1},
                      {"cold_rate": 0.1}, {"new_stream_rate": 1}, {"direct_rate": 0.2},
                      {"fallback_rate": 1, "fallback_step_us": 0},
                      {"direct_rate": 0.6, "fallback_rate": 0.5,
                       "direct_step_us": 50, "fallback_step_us": 80},
                      {"replay_chain": False, "rope_pair_device_us": 115},
                      {"gdn_prep_ms": 2}, {"prefill_legacy_backend_ms": 3},
                      {"unpriced_ms": 0.1}):
            with self.subTest(edits=edits), self.assertRaises(ValueError):
                scenario(**edits)

    def test_old_snapshot_does_not_pay_for_output_addressing_twice(self):
        params = build_default_params()
        a = params["assumed_params"]
        del a["gdn_bthd_write_ms"]
        a["gdn_fused_work_ms"] = 0.14
        for stream in ("immediate", "queue"):
            del params["measured_inputs"][stream]["single_replay_host_us"]
        r = evaluate_routes(params)[0]
        self.assertEqual(r["phases_ms"]["bthd_write"], 0.0)
        self.assertAlmostEqual(r["estimated_ms"], scenario()["R1"]["estimated_ms"])


if __name__ == "__main__":
    unittest.main()
