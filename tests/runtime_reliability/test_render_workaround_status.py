"""CPU-only tests for the offline ROADMAP P0.5 status report."""

import copy
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import unicodedata
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "scripts/render_workaround_status.py"
spec = importlib.util.spec_from_file_location("_test_p05_render_workaround_status", TARGET)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


class StatusPanelTests(unittest.TestCase):
    def test_full_panel_and_stable_order(self):
        snapshot = {
            "runtime": {
                "torch_version": "2.9.0",
                "cuda_version_str": "12.6",
                "device_name": "Test Device",
                "compute_cap": "8.6",
            },
            "routing": {
                "esimd_enabled": True,
                "native_launch": False,
                "last_backend_used": "esimd_l0",
            },
            "esimd_stats": {
                "attempts": 200, "hits": 150, "fallbacks": 50,
                "kernels": {
                    "zeta_kernel": {"hits": 10, "fallbacks": 30},
                    "alpha_kernel": {"hits": 140, "fallbacks": 20},
                },
            },
            "workarounds": [
                {"id": "wa_z", "armed": False, "reason": "fixed", "tier": "T2"},
                {"id": "wa_a", "armed": True, "reason": "needed", "source": "env"},
                {"id": "wa_m", "armed": True, "needs_probe": True,
                 "reason": "check driver", "source": "probe_cache"},
            ],
            "probes": {"cached": 7, "pending": 1},
        }
        before = copy.deepcopy(snapshot)
        panel = mod.render_status_panel(snapshot)
        summary = mod.summarize_snapshot(snapshot)
        self.assertEqual(snapshot, before)
        self.assertEqual(panel.encode(), mod.render_status_panel(snapshot).encode())
        self.assertEqual(json.loads(json.dumps(summary)), summary)
        for title in ("[XLUDA Status]", "Runtime", "Routing & ESIMD", "Workarounds", "Warnings"):
            self.assertEqual(panel.splitlines().count(title), 1)
        for value in ("2.9.0", "12.6", "Test Device", "8.6", "esimd_l0", "probe_cache"):
            self.assertIn(value, panel)
        self.assertIn("esimd_enabled: ON", panel)
        self.assertIn("native_launch: off", panel)
        self.assertIn("cached=7 pending=1", panel)
        self.assertIn("alpha_kernel: hits=140 fallbacks=20", panel)
        self.assertLess(panel.index("alpha_kernel"), panel.index("zeta_kernel"))
        self.assertLess(panel.index("wa_a"), panel.index("wa_m"))
        self.assertLess(panel.index("wa_m"), panel.index("wa_z"))
        self.assertRegex(panel, r"ID\s+\| STATE\s+\| TIER\s+\| REASON")
        self.assertRegex(panel, r"wa_a\s+\| ON\s+\|")
        self.assertRegex(panel, r"wa_m\s+\| PENDING\s+\|")
        self.assertRegex(panel, r"wa_z\s+\| off\s+\| T2\s+\| fixed")
        self.assertEqual(summary["active_workaround_ids"], ["wa_a"])
        self.assertNotIn("wa_m", summary["active_workaround_ids"])
        self.assertEqual(summary["pending_probe_ids"], ["wa_m"])
        self.assertEqual(summary["warnings"], ["probes_pending"])
        self.assertNotIn("\x1b", panel)

    def test_no_attempts_is_not_a_zero_percent_hit_rate(self):
        snapshot = {"esimd_stats": {"attempts": 0, "hits": 0, "fallbacks": 0}}
        panel = mod.render_status_panel(snapshot)
        summary = mod.summarize_snapshot(snapshot)
        self.assertIn("hit_rate: n/a", panel)
        self.assertNotIn("0.0%", panel)
        self.assertIsNone(summary["esimd_hit_rate"])
        self.assertTrue(summary["esimd_counters_consistent"])

    def test_all_fallbacks_have_a_measured_zero_rate(self):
        snapshot = {"esimd_stats": {"attempts": 7, "hits": 0, "fallbacks": 7}}
        self.assertEqual(mod.summarize_snapshot(snapshot)["esimd_hit_rate"], 0.0)
        self.assertIn("hit_rate: 0.0%", mod.render_status_panel(snapshot))

    def test_balanced_counters(self):
        snapshot = {"esimd_stats": {"attempts": 200, "hits": 150, "fallbacks": 50}}
        summary = mod.summarize_snapshot(snapshot)
        panel = mod.render_status_panel(snapshot)
        self.assertEqual(summary["esimd_hit_rate"], 0.75)
        self.assertIn("hit_rate: 75.0%", panel)
        self.assertTrue(summary["esimd_counters_consistent"])
        self.assertEqual(summary["warnings"], [])
        self.assertIn("OK: no anomalies detected", panel)

    def test_mismatch_is_visible_at_top_and_in_warnings(self):
        snapshot = {"esimd_stats": {"attempts": 100, "hits": 80, "fallbacks": 10}}
        summary = mod.summarize_snapshot(snapshot)
        panel = mod.render_status_panel(snapshot)
        self.assertFalse(summary["esimd_counters_consistent"])
        self.assertIn("esimd_counter_mismatch", summary["warnings"])
        self.assertIn("inconsistent_counters", panel.split("Runtime")[0])
        self.assertIn("inconsistent_counters", panel.split("\nWarnings\n")[1])
        self.assertNotIn("OK: no anomalies detected", panel)
        self.assertEqual(summary["esimd_hit_rate"], 0.8)

    def test_six_disjoint_decisions(self):
        snapshot = {"workarounds": [
            {"id": "f", "armed": False, "needs_probe": True},
            {"id": "e", "armed": True},
            {"id": "d", "armed": False, "needs_probe": False},
            {"id": "c", "armed": True, "needs_probe": True},
            {"id": "b", "armed": False},
            {"id": "a", "armed": True, "needs_probe": False},
        ]}
        summary = mod.summarize_snapshot(snapshot)
        counts = summary["workaround_counts"]
        self.assertEqual(counts, {"armed": 2, "inactive": 2, "pending_probe": 2, "total": 6})
        self.assertEqual(counts["armed"] + counts["inactive"] + counts["pending_probe"],
                         counts["total"])
        self.assertEqual(counts["total"], 6)
        self.assertEqual(summary["active_workaround_ids"], ["a", "e"])
        self.assertEqual(summary["pending_probe_ids"], ["c", "f"])
        table = mod.render_status_panel(snapshot).splitlines()
        inactive = [line.split("|")[0].strip() for line in table if "| off " in line]
        self.assertEqual(inactive, ["b", "d"])

    def test_empty_and_null_snapshots(self):
        for snapshot in (
            {},
            dict.fromkeys(("runtime", "routing", "esimd_stats", "workarounds", "probes")),
            {
                "runtime": {"torch_version": None},
                "routing": {"esimd_enabled": None, "last_backend_used": None},
                "esimd_stats": {"attempts": None, "hits": None, "kernels": {"k": None}},
                "probes": {"cached": None, "pending": None},
                "workarounds": [{"id": None, "armed": None, "reason": None}],
            },
        ):
            with self.subTest(snapshot=snapshot):
                panel = mod.render_status_panel(snapshot)
                self.assertEqual(panel, mod.render_status_panel(snapshot))
                self.assertIn("torch_version: unknown", panel)
                self.assertIn("last_backend_used: unknown", panel)
                self.assertIn("attempts: unknown", panel)
                self.assertIn("hit_rate: n/a", panel)
                self.assertNotIn("OK: no anomalies detected", panel)
                summary = mod.summarize_snapshot(snapshot)
                self.assertIsNone(summary["esimd_hit_rate"])
                self.assertFalse(summary["esimd_counters_consistent"])
                self.assertNotIn("esimd_counter_mismatch", summary["warnings"])

    def test_missing_counter_is_not_replaced_with_zero(self):
        snapshot = {"esimd_stats": {"attempts": 5, "hits": 5}}
        summary = mod.summarize_snapshot(snapshot)
        self.assertEqual(summary["esimd_hit_rate"], 1.0)
        self.assertFalse(summary["esimd_counters_consistent"])
        self.assertEqual(summary["warnings"], ["esimd_counters_unknown"])
        self.assertIn("fallbacks: unknown", mod.render_status_panel(snapshot))

    def test_incomplete_decisions_do_not_invent_ids_or_states(self):
        snapshot = {"workarounds": [{"id": "undecided"}, {"id": None, "armed": True}]}
        summary = mod.summarize_snapshot(snapshot)
        self.assertEqual(summary["active_workaround_ids"], [])
        self.assertEqual(summary["workaround_counts"]["armed"], 1)
        self.assertIn("incomplete_workaround", summary["warnings"])
        self.assertRegex(mod.render_status_panel(snapshot), r"undecided\s+\| unknown\s+\|")

    def test_control_characters_cannot_change_table_layout(self):
        identifier = "wa\nname"
        snapshot = {"workarounds": [
            {"id": identifier, "armed": True, "tier": "A\tB", "reason": "\x1b[31mtext"},
        ]}
        panel = mod.render_status_panel(snapshot)
        self.assertNotIn("\x1b", panel)
        self.assertNotIn("\t", panel)
        self.assertIn(r"wa\nname", panel)
        self.assertIn(r"\x1b[31mtext", panel)
        self.assertEqual(mod.summarize_snapshot(snapshot)["active_workaround_ids"], [identifier])

    def test_long_reason_and_id_are_lossless_at_minimum_width(self):
        identifier = "a_very_long_identifier_" * 5
        reason = ("Keep all the words in this long reason even when the terminal "
                  "is very narrow and the following item has no spaces " + "x" * 65)
        snapshot = {"workarounds": [{"id": identifier, "armed": True, "reason": reason}]}
        panel = mod.render_status_panel(snapshot, width=40)
        compact = "".join(panel.split())
        self.assertNotIn(reason, panel)
        self.assertIn("".join(reason.split()), compact)
        self.assertIn(identifier, compact)
        self.assertLessEqual(max(map(len, panel.splitlines())), 40)
        self.assertEqual(panel, mod.render_status_panel(snapshot, width=40))

    def test_invalid_arguments(self):
        for function in (mod.render_status_panel, mod.summarize_snapshot):
            with self.assertRaisesRegex(TypeError, "snapshot"):
                function(None)
            with self.assertRaisesRegex(ValueError, "hits"):
                function({"esimd_stats": {"hits": -1}})
            with self.assertRaisesRegex(TypeError, "attempts"):
                function({"esimd_stats": {"attempts": True}})
            with self.assertRaisesRegex(TypeError, "workarounds"):
                function({"workarounds": {}})
            with self.assertRaisesRegex(TypeError, "armed"):
                function({"workarounds": [{"armed": "False"}]})
        with self.assertRaisesRegex(ValueError, "40"):
            mod.render_status_panel({}, width=39)
        with self.assertRaisesRegex(TypeError, "width"):
            mod.render_status_panel({}, width="40")
        with self.assertRaisesRegex(TypeError, "paths"):
            mod.load_snapshot_from_files({})
        with self.assertRaisesRegex(TypeError, "Path"):
            mod.load_snapshot_from_files([None])


class SnapshotFileTests(unittest.TestCase):
    def setUp(self):
        temp_root = r"G:\xluda-esimd\tmp\RC04_WORKAROUND_PANEL"
        os.makedirs(temp_root, exist_ok=True)
        d = tempfile.mkdtemp(dir=temp_root)
        self.addCleanup(shutil.rmtree, d, True)
        self.directory = Path(d)

    def test_later_sections_replace_earlier_sections(self):
        first = self.directory / "first.json"
        last = self.directory / "last.json"
        first.write_text('{"runtime":{"device_name":"old"},"probes":{"cached":4}}',
                         encoding="utf-8")
        last.write_text('{"runtime":{"torch_version":"2.9.0"},"workarounds":[]}',
                        encoding="utf-8-sig")
        expected = {"runtime": {"torch_version": "2.9.0"},
                    "probes": {"cached": 4}, "workarounds": []}
        self.assertEqual(mod.load_snapshot_from_files([first, last]), expected)
        reversed_result = mod.load_snapshot_from_files([last, first])
        self.assertEqual(reversed_result["runtime"], {"device_name": "old"})
        self.assertEqual(mod.load_snapshot_from_files([]), {})

    def test_missing_and_broken_files_preserve_good_data(self):
        first = self.directory / "stats.json"
        missing = self.directory / "missing.json"
        broken = self.directory / "broken.json"
        last = self.directory / "runtime.json"
        stats = {"attempts": 200, "hits": 150, "fallbacks": 50}
        first.write_text(json.dumps({"esimd_stats": stats}), encoding="utf-8")
        broken.write_text('{"routing":', encoding="utf-8")
        last.write_text('{"runtime":{"device_name":"device"}}', encoding="utf-8")
        snapshot = mod.load_snapshot_from_files([first, missing, broken, last])
        self.assertEqual(snapshot["esimd_stats"], stats)
        self.assertEqual(snapshot["runtime"], {"device_name": "device"})
        errors = snapshot["_load_errors"]
        self.assertEqual(len(errors), 2)
        self.assertEqual([e["path"] for e in errors], [str(missing), str(broken)])
        for error in errors:
            self.assertEqual(sorted(error), ["error", "path"])
            self.assertIsInstance(error["error"], str)
            self.assertGreater(len(error["error"]), 0)
        self.assertIn("load_errors", mod.summarize_snapshot(snapshot)["warnings"])
        self.assertNotIn("OK: no anomalies detected", mod.render_status_panel(snapshot))

    def test_non_object_and_invalid_encoding(self):
        array = self.directory / "array.json"
        array.write_text("[]", encoding="utf-8")
        invalid = self.directory / "invalid.json"
        invalid.write_bytes(b"\xff")
        result = mod.load_snapshot_from_files([array, invalid])
        self.assertEqual(list(result), ["_load_errors"])
        self.assertEqual(len(result["_load_errors"]), 2)
        self.assertIn("object", result["_load_errors"][0]["error"])
        self.assertEqual(result["_load_errors"][1]["path"], str(invalid))


class StatusBoundaryTests(unittest.TestCase):
    def test_width_and_snapshot_type_boundaries(self):
        for width in (-1, 0, 39):
            with self.subTest(width=width), self.assertRaisesRegex(ValueError, "40"):
                mod.render_status_panel({}, width=width)
        for width in (False, True, None, 40.0, "88"):
            with self.subTest(width=width), self.assertRaisesRegex(TypeError, "width"):
                mod.render_status_panel({}, width=width)
        for value in ([], (), "", 0, False, None):
            for function in (mod.render_status_panel, mod.summarize_snapshot):
                with self.subTest(value=value, function=function.__name__):
                    with self.assertRaisesRegex(TypeError, "snapshot"):
                        function(value)
        self.assertIn("=" * 40, mod.render_status_panel({}, width=40).splitlines())

    def test_missing_optional_fields_match_explicit_nulls(self):
        decision = {"id": "wa_min", "armed": True, "reason": "compatibility"}
        stats = {"attempts": 2, "hits": 1, "fallbacks": 1}
        minimal = {"workarounds": [decision], "esimd_stats": stats}
        explicit = {
            "workarounds": [dict(decision, tier=None, needs_probe=None, source=None)],
            "esimd_stats": dict(stats, kernels=None),
            "runtime": None,
            "routing": {"last_backend_used": None},
            "probes": {"cached": None, "pending": None},
        }
        panel = mod.render_status_panel(minimal)
        summary = mod.summarize_snapshot(minimal)
        self.assertEqual(panel, mod.render_status_panel(explicit))
        self.assertEqual(summary, mod.summarize_snapshot(explicit))
        self.assertIn("last_backend_used: unknown", panel)
        self.assertIn("cached=unknown pending=unknown", panel)
        self.assertRegex(panel, r"wa_min\s+\| ON\s+\| n/a\s+\| compatibility")
        self.assertNotIn("source=", panel)
        self.assertNotIn("kernels:", panel)
        self.assertEqual(summary["active_workaround_ids"], ["wa_min"])
        self.assertEqual(summary["pending_probe_ids"], [])
        self.assertEqual(summary["warnings"], [])

    def test_utf8_reason_wraps_within_terminal_columns(self):
        reason = "驱动更新后仍需核验缓存，暂时保留兼容路径。" * 4 + " café 日本語"
        kernel = "矩阵乘法" * 12
        snapshot = {
            "esimd_stats": {"kernels": {kernel: {"hits": 1, "fallbacks": 0}}},
            "workarounds": [{"id": "wa", "armed": True, "reason": reason}],
        }
        panel = mod.render_status_panel(snapshot, width=40)
        again = mod.render_status_panel(snapshot, width=40)
        self.assertEqual(panel.encode("utf-8"), again.encode("utf-8"))
        self.assertNotIn(reason, panel)
        self.assertIn("".join(reason.split()), "".join(panel.split()))
        self.assertIn("kernels:\n    矩阵乘法", panel)
        self.assertIn(kernel, "".join(panel.split()))
        for line in panel.splitlines():
            columns = sum(2 if unicodedata.east_asian_width(c) in ("W", "F") else 1
                          for c in line)
            self.assertLessEqual(columns, 40, line)

    def test_billion_attempts_round_only_the_displayed_percentage(self):
        for hits, expected in (
            (123_499_999, "12.3%"),
            (123_500_000, "12.4%"),
            (123_500_001, "12.4%"),
            (122_500_000, "12.2%"),
            (987_654_321, "98.8%"),
        ):
            with self.subTest(hits=hits):
                snapshot = {"esimd_stats": {
                    "attempts": 10**9, "hits": hits, "fallbacks": 10**9 - hits,
                }}
                summary = mod.summarize_snapshot(snapshot)
                panel = mod.render_status_panel(snapshot)
                self.assertEqual(summary["esimd_hit_rate"], hits / 10**9)
                self.assertTrue(summary["esimd_counters_consistent"])
                self.assertEqual(summary["warnings"], [])
                self.assertIn("attempts: 1000000000", panel)
                self.assertIn(f"hit_rate: {expected}", panel)

    def test_empty_file_list_returns_clean_empty_snapshot(self):
        snapshot = mod.load_snapshot_from_files([])
        self.assertEqual(snapshot, {})
        self.assertNotIn("_load_errors", snapshot)
        self.assertNotIn("load_errors", mod.summarize_snapshot(snapshot)["warnings"])


if __name__ == "__main__":
    unittest.main()
