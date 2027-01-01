"""CPU-only contract tests for the offline decode trace auditor."""

from enum import StrEnum
import importlib.util
from itertools import product
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter
import unittest


TOOL = Path(__file__).resolve().parents[2] / "tools/decode_chain_trace_audit.py"
spec = importlib.util.spec_from_file_location("decode_chain_trace_audit", TOOL)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)

REPLAY = "command_list_replay"
DIRECT = "direct_l0"
LEGACY = "legacy_fallback"
TIERS = (REPLAY, DIRECT, LEGACY)
MARKER = "".join(("SENSITIVE_", "SENTINEL_", "XYZ"))


def event(signature=1, **changes):
    row = {
        "gkey_id": 0,
        "qptr": 1,
        "mode_requested": "auto",
        "tier_executed": REPLAY,
        "sig_key": [signature],
        "rebound": False,
        "host_us": 1.0,
        "live_graphs": 0,
        "scratch_cached": 0,
    }
    row.update(changes)
    return row


def trace(sequence, **changes):
    return [event(value, **changes) for value in sequence]


def finding(start, end, period, cycles, distinct, gkey=0):
    return {
        "gkey_id": gkey,
        "start_index": start,
        "end_index": end,
        "period": period,
        "cycles": cycles,
        "repeated_signatures": distinct,
    }


class ValidationTests(unittest.TestCase):
    def test_valid_types_and_optional_fields(self):
        events = [
            event(sig_key=(-1, 0, 2), host_us=0, max_graphs=1, tier_host_us={}),
            event(0, gkey_id=2, tier_host_us={REPLAY: 1.25, DIRECT: 0, LEGACY: 4}),
        ]
        self.assertEqual(audit.validate_events(events), [])
        audit.audit_trace(events)
        self.assertIsInstance(events[0]["sig_key"], tuple)
        self.assertIsInstance(events[1]["sig_key"], list)

    def test_wrong_containers_and_each_missing_field(self):
        for bad in (None, {}, (event(),), 0, "text", [None], [[]], [event(), 2]):
            self.assertTrue(audit.validate_events(bad))
            with self.assertRaises(ValueError):
                audit.audit_trace(bad)
        for field in event():
            incomplete = event()
            del incomplete[field]
            errors = audit.validate_events([event(), incomplete])
            self.assertTrue(any(f"events[1].{field}" in error for error in errors))

    def test_invalid_values_report_only_field_locations(self):
        bad_times = [True, False, -0.5, float("nan"), float("inf"), -float("inf"), "1", None]
        bad_fields = {
            "gkey_id": [True, -1, 1.0],
            "qptr": [False, True, 0, -1, 1.5],
            "mode_requested": ["invalid", "AUTO", None, []],
            "tier_executed": ["replay", 1, {}],
            "sig_key": [None, [], (), "abc", [0, False], (1.0,), [[1]]],
            "rebound": [0, 1, None],
            "host_us": bad_times,
            "live_graphs": [-1, True, 1.0],
            "scratch_cached": [-1, False, 1.0],
            "max_graphs": [0, -1, True, 2.0, None],
            "tier_host_us": [None, [], {"other": 1}, {1: 0}] + [{DIRECT: v} for v in bad_times],
        }
        for field, values in bad_fields.items():
            for index, value in enumerate(values):
                with self.subTest(field=field, index=index):
                    rows = [event(), event(**{field: value})]
                    errors = audit.validate_events(rows)
                    self.assertTrue(any(f"events[1].{field}" in error for error in errors))
                    with self.assertRaises(ValueError):
                        audit.audit_trace(rows)

    def test_validation_does_not_disclose_object_representations(self):
        class Sensitive:
            def __repr__(self):
                return MARKER

        class BrokenList(list):
            def __iter__(self):
                raise RuntimeError(MARKER)

        obj = Sensitive()
        for bad in (
            [event(sig_key=[obj])], [event(host_us=obj)], [event(mode_requested=obj)],
            [event(tier_host_us={obj: 1})], [event(tier_host_us={DIRECT: obj})],
            [event(tier_host_us={MARKER: 0})], BrokenList([event()]),
        ):
            errors = audit.validate_events(bad)
            self.assertTrue(errors)
            self.assertTrue(MARKER not in "\n".join(errors))
            with self.assertRaises(ValueError) as raised:
                audit.audit_trace(bad)
            self.assertTrue(MARKER not in str(raised.exception))

    def test_parameter_lower_bounds_and_exact_integer_types(self):
        for name in ("max_period", "min_cycles"):
            for invalid in (True, 0, 1, 2.0, None, "4"):
                with self.assertRaises(ValueError):
                    audit.find_periodic_ping_pong([], **{name: invalid})
        for name in ("warmup_runs", "max_graphs_default"):
            for invalid in (False, True, -1, 2.0, None, "1"):
                with self.assertRaises(ValueError):
                    audit.audit_trace([], **{name: invalid})
        with self.assertRaises(ValueError):
            audit.audit_trace([], max_graphs_default=0)


class PingPongTests(unittest.TestCase):
    def test_period_two_and_partial_tail(self):
        rows = trace([8] + [1, 2] * 5 + [1, 9], gkey_id=7)
        rows[3]["sig_key"] = (1,)
        expected = [finding(1, 11, 2, 5, 2, 7)]
        self.assertEqual(audit.find_periodic_ping_pong(rows), expected)
        self.assertEqual(audit.audit_trace(rows)["ping_pong"], {
            "finding_count": 1, "involved_event_count": 10, "findings": expected,
        })

    def test_constant_signatures_never_match(self):
        for length in (4, 8, 128):
            self.assertEqual(audit.find_periodic_ping_pong(trace([1] * length), min_cycles=2), [])

    def test_period_three_and_max_period_cutoff(self):
        rows = trace([1, 2, 3] * 4)
        self.assertEqual(audit.find_periodic_ping_pong(rows), [finding(0, 12, 3, 4, 3)])
        self.assertEqual(audit.find_periodic_ping_pong(rows, max_period=2), [])

    def test_nonconstant_cycle_can_repeat_one_signature(self):
        rows = trace([1, 1, 2, 1] * 4)
        self.assertEqual(audit.find_periodic_ping_pong(rows), [finding(0, 16, 4, 4, 2)])

    def test_two_regions_and_smallest_period_on_tie(self):
        rows = trace([1, 2] * 8 + [0, 0, 0] + [1, 2] * 4)
        self.assertEqual(audit.find_periodic_ping_pong(rows), [
            finding(0, 16, 2, 8, 2), finding(19, 27, 2, 4, 2),
        ])

    def test_cycle_threshold_and_next_scan_position(self):
        for threshold in (2, 4, 5):
            short = [1, 2] * (threshold - 1)
            find = audit.find_periodic_ping_pong
            self.assertEqual(find(trace(short), min_cycles=threshold), [])
            self.assertEqual(find(trace(short + [1]), min_cycles=threshold), [])
            self.assertEqual(find(trace(short + [1, 2]), min_cycles=threshold), [
                finding(0, 2 * threshold, 2, threshold, 2),
            ])
        rows = trace([1, 2] * 4 + [1, 3] * 4)
        self.assertEqual(find(rows), [finding(0, 8, 2, 4, 2), finding(8, 16, 2, 4, 2)])

    def test_interleaved_keys_keep_original_indices_and_sum_widths(self):
        rows = [event(9, gkey_id=5)]
        for value in [1, 2] * 4:
            rows.extend([event(value, gkey_id=8), event(value, gkey_id=5)])
        report = audit.audit_trace(rows)
        self.assertEqual(report["ping_pong"], {
            "finding_count": 2,
            "involved_event_count": 30,
            "findings": [finding(1, 16, 2, 4, 2, 8), finding(2, 17, 2, 4, 2, 5)],
        })
        self.assertEqual(report["signature_run_length"]["segment_count"], 17)

    def test_all_short_binary_sequences_against_exhaustive_slices(self):
        # Independently try every complete candidate, longest first.
        def reference(seq):
            result = []
            start = 0
            while start < len(seq):
                for stop in range(len(seq), start + 3, -1):
                    segment = seq[start:stop]
                    for period in range(2, min(4, len(segment) // 2) + 1):
                        cycle = segment[:period]
                        count = len(segment) // period
                        if len(set(cycle)) > 1 and cycle * count == segment:
                            result.append(finding(start, stop, period, count, 2))
                            break
                    else:
                        continue
                    start = stop
                    break
                else:
                    start += 1
            return result

        for size in range(11):
            for seq in product((0, 1), repeat=size):
                actual = audit.find_periodic_ping_pong(trace(seq), min_cycles=2)
                self.assertEqual(actual, reference(seq), msg=f"sequence {seq}")


class AuditTests(unittest.TestCase):
    def test_empty_report_including_every_denominator(self):
        counts = dict.fromkeys(TIERS, 0)
        self.assertEqual(audit.audit_trace([]), {
            "runs": 0, "effective_warmup": 0, "steady_state_runs": 0,
            "steady_state": {"tier_counts": counts, "rebind_ratio": None, "replay_tier_share": None},
            "all_runs": {
                "tier_counts": counts, "rebind_ratio": None,
                "mean_host_us_by_tier": dict.fromkeys(TIERS), "mean_host_us_overall": None,
            },
            "non_direct_requested_runs": 0, "replay_to_direct_or_legacy_count": 0,
            "non_direct_fallback_rate": None, "direct_requested_runs": 0,
            "direct_to_legacy_count": 0, "direct_legacy_fallback_rate": None,
            "policy_regret": {"sample_count": 0, "mean_regret_us": None},
            "graph_bounds": {
                "max_live_graphs_seen": 0, "max_scratch_cached_seen": 0,
                "bound_violation_count": 0, "scratch_limit_violation_count": 0,
            },
            "ping_pong": {"finding_count": 0, "involved_event_count": 0, "findings": []},
            "signature_run_length": {
                "segment_count": 0, "median_run_length": None, "max_run_length": 0,
            },
        })

    def test_warmup_zero_equal_or_above_total(self):
        rows = [event(rebound=True), event(tier_executed=DIRECT)]
        report = audit.audit_trace(rows, warmup_runs=0)
        self.assertEqual(report["effective_warmup"], 0)
        self.assertEqual(report["steady_state_runs"], 2)
        self.assertEqual(report["steady_state"], {
            "tier_counts": {REPLAY: 1, DIRECT: 1, LEGACY: 0},
            "rebind_ratio": 0.5, "replay_tier_share": 0.5,
        })
        for warmup in (2, 3, 20):
            cooled = audit.audit_trace(rows, warmup_runs=warmup)
            self.assertEqual(cooled["all_runs"], report["all_runs"])
            self.assertEqual(cooled["effective_warmup"], 2)
            self.assertEqual(cooled["steady_state_runs"], 0)
            self.assertEqual(cooled["steady_state"], {
                "tier_counts": dict.fromkeys(TIERS, 0),
                "rebind_ratio": None, "replay_tier_share": None,
            })

    def test_partial_warmup_and_weighted_host_means(self):
        rows = [
            event(host_us=9, rebound=True, tier_executed=DIRECT),
            event(host_us=0, rebound=True, gkey_id=2), event(host_us=3),
        ]
        report = audit.audit_trace(rows, warmup_runs=1)
        self.assertEqual(report["steady_state"], {
            "tier_counts": {REPLAY: 2, DIRECT: 0, LEGACY: 0},
            "rebind_ratio": 0.5, "replay_tier_share": 1.0,
        })
        self.assertEqual(report["all_runs"], {
            "tier_counts": {REPLAY: 2, DIRECT: 1, LEGACY: 0},
            "rebind_ratio": 2 / 3,
            "mean_host_us_by_tier": {REPLAY: 1.5, DIRECT: 9.0, LEGACY: None},
            "mean_host_us_overall": 4.0,
        })

    def test_fallbacks_use_requested_mode_denominators_including_warmup(self):
        non_direct = [event(), event(mode_requested="replay", tier_executed=DIRECT),
                      event(tier_executed=LEGACY)]
        direct = [event(mode_requested="direct", tier_executed=t) for t in (LEGACY, DIRECT)]
        self.assertIsNone(audit.audit_trace(non_direct)["direct_legacy_fallback_rate"])
        self.assertIsNone(audit.audit_trace(direct)["non_direct_fallback_rate"])
        report = audit.audit_trace(non_direct + direct)
        self.assertEqual(report["non_direct_requested_runs"], 3)
        self.assertEqual(report["replay_to_direct_or_legacy_count"], 2)
        self.assertEqual(report["non_direct_fallback_rate"], 2 / 3)
        self.assertEqual(report["direct_requested_runs"], 2)
        self.assertEqual(report["direct_to_legacy_count"], 1)
        self.assertEqual(report["direct_legacy_fallback_rate"], 0.5)

    def test_regret_requires_executed_tier_and_uses_estimates(self):
        skipped = [event(), event(tier_host_us={}), event(tier_host_us={DIRECT: 0})]
        self.assertEqual(audit.audit_trace(skipped)["policy_regret"],
                         {"sample_count": 0, "mean_regret_us": None})
        rows = [
            event(host_us=99, tier_host_us={REPLAY: 8, DIRECT: 6, LEGACY: 2}),
            event(tier_executed=DIRECT, tier_host_us={REPLAY: 7, DIRECT: 0.5}),
            event(tier_executed=LEGACY, tier_host_us={LEGACY: 3}),
        ]
        self.assertEqual(audit.audit_trace(rows[1:])["policy_regret"]["mean_regret_us"], 0.0)
        self.assertEqual(audit.audit_trace(rows + skipped)["policy_regret"],
                         {"sample_count": 3, "mean_regret_us": 2.0})

    def test_per_event_limits_override_default_in_both_directions(self):
        rows = [
            event(live_graphs=4, scratch_cached=8),
            event(live_graphs=5, scratch_cached=8),
            event(live_graphs=7, scratch_cached=14, max_graphs=7),
            event(live_graphs=2, scratch_cached=5, max_graphs=2),
            event(live_graphs=3, scratch_cached=4, max_graphs=2),
        ]
        self.assertEqual(audit.audit_trace(rows, max_graphs_default=4)["graph_bounds"], {
            "max_live_graphs_seen": 7, "max_scratch_cached_seen": 14,
            "bound_violation_count": 2, "scratch_limit_violation_count": 1,
        })

    def test_odd_and_even_segment_medians_across_keys(self):
        rows = trace([1, 1, 3, 3, 3, 3, 2])
        self.assertEqual(audit.audit_trace(rows)["signature_run_length"], {
            "segment_count": 3, "median_run_length": 2.0, "max_run_length": 4,
        })
        rows.insert(1, event(1, gkey_id=3))
        rows.extend(trace([1, 1], gkey_id=3))
        self.assertEqual(audit.audit_trace(rows)["signature_run_length"], {
            "segment_count": 4, "median_run_length": 2.5, "max_run_length": 4,
        })

    def test_markdown_is_stable_and_formats_ratios_and_intervals(self):
        empty = audit.render_markdown(audit.audit_trace([]))
        self.assertIn("N/A", empty)
        self.assertTrue("None" not in empty)
        rows = trace([1, 2] * 4 + [0], gkey_id=3)
        rows[0]["rebound"] = True
        report = audit.audit_trace(rows, warmup_runs=0)
        text = audit.render_markdown(report)
        self.assertEqual(text, audit.render_markdown(report))
        self.assertIn("11.1111%", text)
        self.assertIn("100.0000%", text)
        self.assertIn("| 3 | 0 | 8 | 2 | 4 | 2 |", text)


class CommandLineTests(unittest.TestCase):
    def setUp(self):
        base = Path(r"G:\xluda-esimd\tmp") / "NX1C03_TRACE_AUDIT"
        base.mkdir(parents=True, exist_ok=True)
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory(dir=base)))

    def invoke(self, path, *args):
        return subprocess.run(
            [sys.executable, "-B", "-X", "utf8", str(TOOL), "--input", str(path), *args],
            capture_output=True, encoding="utf-8", timeout=30,
        )

    def test_json_list_to_default_markdown(self):
        path = self.folder / "trace.json"
        rows = trace([1, 2] * 11)
        path.write_text(json.dumps(rows), encoding="utf-8")
        result = self.invoke(path)
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stderr, "")
        self.assertEqual(result.stdout, audit.render_markdown(audit.audit_trace(rows)))
        self.assertIn("20 warmup", result.stdout)

    def test_jsonl_with_blank_lines_and_options_to_json(self):
        path = self.folder / "trace.jsonl"
        rows = [event(live_graphs=3), event(tier_executed=LEGACY)]
        path.write_text("\n" + "\n \t\n".join(map(json.dumps, rows)) + "\n", encoding="utf-8")
        result = self.invoke(path, "--warmup", "1", "--max-graphs-default", "2", "--format", "json")
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stderr, "")
        self.assertEqual(json.loads(result.stdout),
                         audit.audit_trace(rows, warmup_runs=1, max_graphs_default=2))

    def test_input_failures_are_single_line_and_sanitized(self):
        for suffix, contents in (
            (".json", None),
            (".json", "[" + MARKER),
            (".jsonl", json.dumps(event()) + "\n" + MARKER),
            (".json", json.dumps([event(extra=float("nan"))])),
            (".jsonl", json.dumps(event(extra=float("inf")))),
            (".json", json.dumps([event(host_us=MARKER)])),
            (".json", json.dumps(event())),
            (".jsonl", json.dumps([event()])),
        ):
            path = self.folder / (MARKER + suffix)
            if contents is not None:
                path.write_text(contents, encoding="utf-8")
            result = self.invoke(path)
            self.assertEqual(result.returncode, 2)
            self.assertTrue(not result.stdout)
            self.assertEqual(len(result.stderr.splitlines()), 1)
            self.assertTrue(MARKER not in result.stderr)


class AcceptanceTests(unittest.TestCase):
    def test_interleaved_periods_use_global_half_open_intervals(self):
        left = trace([9] + [1, 2] * 4 + [8] * 5, gkey_id=91)
        right = trace([3, 4, 5] * 4 + [6, 7], gkey_id=36)
        rows = [row for pair in zip(left, right, strict=True) for row in pair]
        expected = [finding(1, 24, 3, 4, 3, 36), finding(2, 17, 2, 4, 2, 91)]
        self.assertEqual(audit.find_periodic_ping_pong(rows), expected)
        self.assertEqual(audit.audit_trace(rows)["ping_pong"], {
            "finding_count": 2, "involved_event_count": 38, "findings": expected,
        })
        for item in expected:
            first, last = item["start_index"], item["end_index"] - 1
            self.assertEqual(rows[first]["gkey_id"], item["gkey_id"])
            self.assertEqual(rows[last]["gkey_id"], item["gkey_id"])

    def test_alternation_across_constant_keys_is_not_a_repetition(self):
        rows = [event(i % 2, gkey_id=i % 2) for i in range(16)]
        self.assertEqual(audit.find_periodic_ping_pong(rows), [])
        self.assertEqual(audit.audit_trace(rows)["signature_run_length"], {
            "segment_count": 2, "median_run_length": 8.0, "max_run_length": 8,
        })

    def test_longest_complete_span_then_smallest_period(self):
        # Period 4 covers 16 signatures in both traces. Period 2 ties, then wins outright.
        for cycles in (8, 9):
            rows = trace([9] + [1, 2] * cycles + [8])
            self.assertEqual(audit.find_periodic_ping_pong(rows, max_period=4, min_cycles=4),
                             [finding(1, 1 + 2 * cycles, 2, cycles, 2)])

    def test_zero_estimates_and_one_ulp_regret_are_preserved(self):
        rows = [
            event(tier_host_us={REPLAY: 0.0, DIRECT: 0.25}),
            event(tier_executed=DIRECT, tier_host_us={REPLAY: 0.0, DIRECT: 0.0}),
            event(tier_host_us={REPLAY: 0.1 + 0.2, DIRECT: 0.3}),
        ]
        regret = audit.audit_trace(rows)["policy_regret"]
        self.assertEqual(regret["sample_count"], 3)
        self.assertEqual(regret["mean_regret_us"], math.ulp(0.3) / 3)
        rows.append(event(tier_host_us={REPLAY: 0.1, LEGACY: 0.0}))
        regret = audit.audit_trace(rows)["policy_regret"]
        self.assertEqual(regret["sample_count"], 4)
        self.assertAlmostEqual(regret["mean_regret_us"], 0.025, places=15)

    def test_thousand_event_audit_under_one_second(self):
        changing = trace([1, 2] * 250, rebound=True, tier_host_us={REPLAY: 2, DIRECT: 1})
        stable = trace([5] * 500, gkey_id=1, mode_requested="direct", tier_executed=DIRECT)
        rows = [row for pair in zip(changing, stable, strict=True) for row in pair]
        started = perf_counter()
        report = audit.audit_trace(rows)
        elapsed = perf_counter() - started
        self.assertLess(elapsed, 1.0)
        self.assertEqual(report["runs"], 1000)
        self.assertEqual(report["steady_state_runs"], 980)
        self.assertEqual(report["steady_state"]["rebind_ratio"], 0.5)
        self.assertEqual(report["ping_pong"]["findings"], [finding(0, 999, 2, 250, 2)])
        self.assertEqual(report["signature_run_length"], {
            "segment_count": 501, "median_run_length": 1.0, "max_run_length": 500,
        })
        self.assertEqual(report["policy_regret"], {"sample_count": 500, "mean_regret_us": 1.0})

    def test_markdown_repeats_exactly_and_covers_all_summary_sections(self):
        rows = trace([1, 2] * 4, gkey_id=6)
        rows.extend([
            event(3, gkey_id=6, tier_executed=DIRECT, host_us=3.0, rebound=True,
                  tier_host_us={DIRECT: 0.5, REPLAY: 0.0}),
            event(4, gkey_id=6, tier_executed=LEGACY, mode_requested="direct", host_us=5,
                  live_graphs=3, scratch_cached=5, max_graphs=2),
        ])
        report = audit.audit_trace(rows, warmup_runs=2)
        text = audit.render_markdown(report)
        self.assertEqual(text, audit.render_markdown(report))
        lines = text.splitlines()
        for line in (
            "# Decode chain trace audit",
            "Total runs 10, 2 warmup, 8 steady state",
            "| Executed tier | All runs | Steady runs | Mean host (us, all) |",
            "| command_list_replay | 8 | 6 | 1.0000 |",
            "| direct_l0 | 1 | 1 | 3.0000 |",
            "| legacy_fallback | 1 | 1 | 5.0000 |",
            "- Overall mean host time (us) 1.6000",
            "- Rebind ratio 10.0000% overall, 12.5000% in steady state",
            "- Steady replay share 75.0000%",
            "| Fallback | Requests | Fallbacks | Rate |",
            "| Auto/replay to direct or legacy | 9 | 1 | 11.1111% |",
            "| Direct to legacy | 1 | 1 | 100.0000% |",
            "- Mean policy regret (us) 0.5000, sample count 1",
            "- Peak live graphs 3, limit violations 1",
            "- Peak cached scratch 5, limit violations 1",
            "- Constant signature segments 10, median length 1.0, maximum 1",
            "- Ping-pong findings 1, events in summed intervals 8",
            "| gkey_id | Start | End (exclusive) | Period | Cycles | Distinct signatures |",
            "| 6 | 0 | 8 | 2 | 4 | 2 |",
        ):
            self.assertIn(line, lines)

    def test_string_enum_labels_agree_with_json_round_trip(self):
        class Mode(StrEnum):
            DIRECT = "direct"

        class Tier(StrEnum):
            DIRECT = "direct_l0"
            LEGACY = "legacy_fallback"
            UNKNOWN = "unknown"

        rows = [event(mode_requested=Mode.DIRECT, tier_executed=Tier.LEGACY,
                      tier_host_us={Tier.LEGACY: 2.5, Tier.DIRECT: 0.0})]
        self.assertEqual(audit.validate_events(rows), [])
        report = audit.audit_trace(rows)
        self.assertEqual(report, audit.audit_trace(json.loads(json.dumps(rows))))
        self.assertEqual(report["direct_to_legacy_count"], 1)
        self.assertEqual(report["policy_regret"], {"sample_count": 1, "mean_regret_us": 2.5})
        self.assertTrue(audit.validate_events([event(tier_executed=Tier.UNKNOWN)]))
        self.assertTrue(audit.validate_events([event(tier_host_us={Tier.UNKNOWN: 0})]))

    def test_custom_string_methods_cannot_disguise_an_unknown_tier(self):
        class DisguisedTier(str):
            def __str__(self):
                return REPLAY

            def __eq__(self, other):
                return True

        rows = [event(tier_executed=DisguisedTier("unknown"))]
        self.assertTrue(audit.validate_events(rows))
        with self.assertRaises(ValueError):
            audit.audit_trace(rows)


if __name__ == "__main__":
    unittest.main()
