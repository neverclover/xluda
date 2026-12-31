"""Offline tests for the release switch planner. No releases are created."""

import importlib.util
import sys
import unittest
from copy import deepcopy
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "scripts/release_version_switch.py"
spec = importlib.util.spec_from_file_location("_reliability_release_version_switch", TARGET)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)

INSTALL = "G:/xluda-install"
A, B, C = "v0.1.0", "v0.2.0", "v0.3.0"
ACTIONS = [
    "verify_payload",
    "stage_junction",
    "atomic_swap_pointer",
    "commit_junction",
    "cleanup_staging",
]


class VersionAndLayoutTests(unittest.TestCase):
    def test_valid_tags(self):
        for tag in ("v0.1.0", "v2.10.3", "v1.0.0-rc.1", "v0.0.0", "v12.0.8-beta.23"):
            with self.subTest(tag=tag):
                self.assertEqual(mod.validate_version_tag(tag), tag)

    def test_invalid_tags(self):
        for tag in (
            "v1.0", "1.0.0", "v01.0.0", "v1.00.0", "v1.0.01",
            "v1.0.0-", "v1.0.0rc1", "v1.0.0-rc.0", "v1.0.0-beta.01",
            "v1.0.0-alpha.1", "../v1.0.0", "v1.0.0\n", "", None, 1,
        ):
            with self.subTest(tag=tag), self.assertRaises(ValueError):
                mod.validate_version_tag(tag)

    def test_windows_layout(self):
        layout = mod.validate_layout(r"G:\xluda-install")
        self.assertEqual(layout["root"], "G:/xluda-install")
        self.assertEqual(layout["releases_dir"], "G:/xluda-install/releases")
        self.assertEqual(layout["current_json"], "G:/xluda-install/current.json")
        self.assertEqual(layout["current_link"], "G:/xluda-install/current")
        self.assertEqual(mod.validate_layout("G:/xluda-install/"), layout)
        self.assertEqual(mod.validate_layout(r"C:\Apps\xluda")["root"], "C:/Apps/xluda")

    def test_sensitive_roots(self):
        for root in (
            "C:\\", r"C:\Windows", r"C:\Windows\System32", "/",
            "c:/wInDoWs/sYsTeM32/", "C:/Apps/../Windows", "C:/Windows.",
            r"\\?\C:\Windows", r"\\.\C:\Windows\System32",
        ):
            with self.subTest(root=root), self.assertRaises(ValueError):
                mod.validate_layout(root)

    def test_empty_or_relative_roots(self):
        for root in ("", "   ", None, 42, "xluda-install", r"G:relative", r"\apps"):
            with self.subTest(root=root), self.assertRaises(ValueError):
                mod.validate_layout(root)

    def test_invalid_windows_names(self):
        for root in ("9:/invalid", "G:/con", "G:/xluda:bad", "G:/x?y", "G:/app./bin"):
            with self.subTest(root=root), self.assertRaises(ValueError):
                mod.validate_layout(root)
        self.assertEqual(mod.validate_layout("G:/My Apps/xluda")["root"], "G:/My Apps/xluda")

    def test_layout_separator_consistency(self):
        for root in ("G:/My Apps/xluda", "//store/share/xluda"):
            expected = {
                "root": root,
                "releases_dir": root + "/releases",
                "current_json": root + "/current.json",
                "current_link": root + "/current",
            }
            for path in (root, root.replace("/", "\\"), root + "\\./"):
                with self.subTest(path=path):
                    self.assertEqual(mod.validate_layout(path), expected)

        for root in ("C:/Windows/System32", "//store/../xluda", "//../share/xluda",
                     "//store/./xluda"):
            for path in (root, root.replace("/", "\\")):
                with self.subTest(path=path), self.assertRaises(ValueError):
                    mod.validate_layout(path)


class ReleasePlanTests(unittest.TestCase):
    def setUp(self):
        self.manifests = {
            tag: {"commit": commit, "files": {"bin/app.dll": {"size": 123}}}
            for tag, commit in ((A, "abc123"), (B, "def456"), (C, "789abc"))
        }

    def _plan(self, planner, state, *args, root_dir=INSTALL, **kwargs):
        saved_state, saved_manifests = deepcopy((state, self.manifests))
        try:
            return planner(state, self.manifests, *args, root_dir=root_dir, **kwargs)
        finally:
            self.assertEqual(state, saved_state)
            self.assertEqual(self.manifests, saved_manifests)

    def test_first_install(self):
        plan = self._plan(mod.plan_switch, None, A, root_dir=r"G:\xluda-install")
        self.assertIs(plan["ok"], True)
        self.assertIs(plan["noop"], False)
        self.assertEqual(plan["reason"], "switch_ready")
        self.assertEqual(plan["new_state"], {
            "current_version": "v0.1.0",
            "previous_version": None,
            "junction_target": "G:/xluda-install/releases/v0.1.0",
            "updated_at": "2027-01-01T00:00:00Z",
            "schema_version": 1,
        })
        self.assertEqual([step["action"] for step in plan["steps"]], ACTIONS)
        verify, stage, pointer, commit, cleanup = plan["steps"]
        release = "G:/xluda-install/releases/v0.1.0"
        staged = "G:/xluda-install/current.__next__"
        self.assertEqual(verify, {
            "action": "verify_payload", "version": A, "expected_dir": release,
        })
        self.assertEqual(stage, {
            "action": "stage_junction", "link_name": staged, "target_dir": release,
        })
        self.assertEqual(pointer, {
            "action": "atomic_swap_pointer",
            "current_json_path": "G:/xluda-install/current.json",
            "temp_file_suffix": ".tmp",
            "write_then_replace": True,
        })
        self.assertEqual(commit, {
            "action": "commit_junction",
            "link_path": "G:/xluda-install/current",
            "staged_link": staged,
            "target_dir": release,
        })
        self.assertEqual(cleanup, {"action": "cleanup_staging", "paths": [staged]})

    def test_already_current_preserves_timestamp_and_history(self):
        first = self._plan(mod.plan_switch, None, B)["new_state"]
        state = self._plan(mod.plan_switch, first, A)["new_state"]
        plan = self._plan(mod.plan_switch, state, A, now_iso="2027-01-02T18:10:00Z")
        self.assertIs(plan["ok"], True)
        self.assertIs(plan["noop"], True)
        self.assertEqual(plan["reason"], "already_current_noop")
        self.assertEqual(plan["steps"], [])
        self.assertEqual(plan["new_state"], state)

    def test_invalid_tag_and_unsafe_root_raise_before_lookup(self):
        with self.assertRaisesRegex(ValueError, "vMAJOR"):
            self._plan(mod.plan_switch, None, "../v1.0.0", root_dir="")
        with self.assertRaises(ValueError):
            self._plan(mod.plan_switch, None, "v01.0.0")
        with self.assertRaises(ValueError):
            self._plan(mod.plan_switch, None, A, root_dir=r"C:\Windows")

    def test_invalid_planner_arguments(self):
        with self.assertRaisesRegex(TypeError, "current_state"):
            self._plan(mod.plan_switch, [], A)
        with self.assertRaisesRegex(KeyError, "current_version"):
            self._plan(mod.plan_switch, {}, A)
        with self.assertRaisesRegex(ValueError, "now_iso"):
            self._plan(mod.plan_switch, None, A, now_iso=" ")
        with self.assertRaisesRegex(TypeError, "current_state"):
            self._plan(mod.plan_rollback, None)
        with self.assertRaisesRegex(KeyError, "previous_version"):
            self._plan(mod.plan_rollback, {"current_version": A})
        with self.assertRaises(ValueError):
            self._plan(mod.plan_rollback, {"current_version": A, "previous_version": "../B"})
        self.manifests = []
        with self.assertRaisesRegex(TypeError, "available_manifests"):
            self._plan(mod.plan_switch, None, A)

    def test_missing_version(self):
        state = self._plan(mod.plan_switch, None, A)["new_state"]
        plan = self._plan(mod.plan_switch, state, "v9.9.9")
        self.assertIs(plan["ok"], False)
        self.assertEqual(plan["reason"], "version_not_installed")
        self.assertNotIn("new_state", plan)
        self.assertFalse(plan.get("steps"))

    def test_corrupt_manifest(self):
        state = self._plan(mod.plan_switch, None, A)["new_state"]
        for bad in (
            None, [], {}, {"files": {"app": 1}},
            {"commit": "", "files": {"app": 1}},
            {"commit": "  ", "files": {"app": 1}},
            {"commit": 123, "files": {"app": 1}},
            {"commit": "abc"},
            {"commit": "abc", "files": {}},
            {"commit": "abc", "files": ["app"]},
        ):
            with self.subTest(manifest=bad):
                self.manifests[B] = bad
                plan = self._plan(mod.plan_switch, state, B)
                self.assertIs(plan["ok"], False)
                self.assertEqual(plan["reason"], "manifest_invalid")
                self.assertNotIn("new_state", plan)
                self.assertFalse(plan.get("steps"))

    def test_manifest_checked_even_for_current_version(self):
        state = self._plan(mod.plan_switch, None, A)["new_state"]
        self.manifests[A]["files"].clear()
        invalid = self._plan(mod.plan_switch, state, A)
        self.assertEqual(invalid, {"ok": False, "reason": "manifest_invalid"})
        del self.manifests[A]
        missing = self._plan(mod.plan_switch, state, A)
        self.assertEqual(missing, {"ok": False, "reason": "version_not_installed"})

    def test_no_previous_version(self):
        state = self._plan(mod.plan_switch, None, A)["new_state"]
        self.assertIsNone(state["previous_version"])
        plan = self._plan(mod.plan_rollback, state)
        self.assertEqual(plan, {"ok": False, "reason": "no_previous_version"})

    def test_rollback_never_skips_missing_or_corrupt_predecessor(self):
        first = self._plan(mod.plan_switch, None, A)["new_state"]
        state = self._plan(mod.plan_switch, first, B)["new_state"]
        self.manifests[A]["files"].clear()
        invalid = self._plan(mod.plan_rollback, state)
        self.assertEqual(invalid, {"ok": False, "reason": "manifest_invalid"})
        del self.manifests[A]
        missing = self._plan(mod.plan_rollback, state)
        self.assertEqual(missing, {"ok": False, "reason": "version_not_installed"})

    def test_rollback_twice_toggles_a_and_b(self):
        first = self._plan(mod.plan_switch, None, A)["new_state"]
        second = self._plan(mod.plan_switch, first, B)["new_state"]
        self.assertEqual(second["current_version"], B)
        self.assertEqual(second["previous_version"], A)
        back = self._plan(mod.plan_rollback, second)
        self.assertIs(back["ok"], True)
        self.assertEqual(back["new_state"], {**first, "previous_version": B})
        again = self._plan(mod.plan_rollback, back["new_state"])
        self.assertEqual(again["new_state"], second)

    def test_three_releases_track_only_the_last_transition(self):
        a = self._plan(mod.plan_switch, None, A)["new_state"]
        b = self._plan(mod.plan_switch, a, B)["new_state"]
        self.assertEqual((b["current_version"], b["previous_version"]), (B, A))
        c = self._plan(mod.plan_switch, b, C, now_iso="2027-02-03T00:00:00Z")["new_state"]
        self.assertEqual((c["current_version"], c["previous_version"]), (C, B))
        self.assertEqual(c["junction_target"], "G:/xluda-install/releases/v0.3.0")
        self.assertEqual(c["updated_at"], "2027-02-03T00:00:00Z")
        back = self._plan(mod.plan_rollback, c, now_iso="2027-02-04T10:20:30Z")
        self.assertEqual(back["new_state"], {
            **b, "previous_version": C, "updated_at": "2027-02-04T10:20:30Z",
        })
        again = self._plan(mod.plan_rollback, back["new_state"])
        self.assertEqual(again["new_state"]["current_version"], C)
        self.assertEqual(again["new_state"]["previous_version"], B)

    def test_switch_and_rollback_leave_outgoing_release_alone(self):
        first = self._plan(mod.plan_switch, None, A)["new_state"]
        upgrade = self._plan(mod.plan_switch, first, B)
        rollback = self._plan(mod.plan_rollback, upgrade["new_state"])
        for plan, old, new in ((upgrade, A, B), (rollback, B, A)):
            with self.subTest(old=old, new=new):
                steps = plan["steps"]
                self.assertEqual([step["action"] for step in steps], ACTIONS)
                old_dir = f"{INSTALL}/releases/{old}"
                new_dir = f"{INSTALL}/releases/{new}"
                self.assertEqual(plan["new_state"]["junction_target"], new_dir)
                self.assertEqual(steps[0]["expected_dir"], new_dir)
                self.assertEqual(steps[1]["target_dir"], new_dir)
                self.assertEqual(steps[3]["target_dir"], new_dir)
                self.assertEqual(steps[4]["paths"], [f"{INSTALL}/current.__next__"])
                for step in steps:
                    self.assertNotIn("delete", step["action"])
                    self.assertNotIn(old_dir, step.get("target_dir", ""))
                    for path in step.get("paths", []):
                        self.assertNotIn(old_dir, path)

    def test_null_and_non_dict_manifests_on_switch_and_rollback(self):
        first = self._plan(mod.plan_switch, None, A)["new_state"]
        current = self._plan(mod.plan_switch, first, B)["new_state"]
        expected = {"ok": False, "reason": "manifest_invalid"}
        for bad in (None, False, 123, "invalid", [{"commit": "abc"}]):
            with self.subTest(manifest=bad):
                self.manifests[A] = bad
                self.assertEqual(self._plan(mod.plan_switch, current, A), expected)
                self.assertEqual(self._plan(mod.plan_rollback, current), expected)
                self.assertTrue(self._plan(mod.plan_switch, current, C)["ok"])

    def test_custom_now_iso_passes_through_verbatim(self):
        installed = "2027-01-15T18:00:00.123400-07:00"
        switched = "2027-01-16T06:30:01.987654+05:30"
        reverted = "2027-01-16T01:02:03.000Z"
        a = self._plan(mod.plan_switch, None, A, now_iso=installed)["new_state"]
        b = self._plan(mod.plan_switch, a, B, now_iso=switched)["new_state"]
        back = self._plan(mod.plan_rollback, b, now_iso=reverted)["new_state"]
        self.assertEqual(a["updated_at"], installed)
        self.assertEqual(b["updated_at"], switched)
        self.assertEqual(back["updated_at"], reverted)
        self.assertEqual(back["current_version"], A)

    def test_twenty_switches_preserve_all_older_releases(self):
        versions = [f"v1.0.{i}" for i in range(21)]
        self.manifests = {
            version: {"commit": f"{i:08x}", "files": {"app.dll": i + 1}}
            for i, version in enumerate(versions)
        }
        state = self._plan(mod.plan_switch, None, versions[0])["new_state"]
        for previous, target in zip(versions, versions[1:]):
            with self.subTest(target=target):
                plan = self._plan(mod.plan_switch, state, target)
                self.assertIs(plan["ok"], True)
                self.assertIs(plan["noop"], False)
                state = plan["new_state"]
                self.assertEqual(state["previous_version"], previous)
                self.assertEqual(state["current_version"], target)
                release = f"{INSTALL}/releases/{target}"
                self.assertEqual(state["junction_target"], release)
                steps = plan["steps"]
                self.assertEqual([step["action"] for step in steps], ACTIONS)
                self.assertEqual(steps[0]["expected_dir"], release)
                targets = [s["target_dir"] for s in steps if "target_dir" in s]
                cleanup = [path for s in steps for path in s.get("paths", [])]
                self.assertEqual(targets, [release, release])
                self.assertEqual(cleanup, [f"{INSTALL}/current.__next__"])
        self.assertEqual(state["current_version"], "v1.0.20")
        self.assertEqual(list(self.manifests), versions)

    def test_invalid_previous_version_matches_switch_error(self):
        state = self._plan(mod.plan_switch, None, B)["new_state"]
        for invalid in ("", "  ", "1.0.0", "v01.0.0", "v1.0.0-rc.0", "../v1.0.0"):
            with self.subTest(previous=invalid):
                state["previous_version"] = invalid
                with self.assertRaisesRegex(ValueError, "vMAJOR") as direct:
                    self._plan(mod.plan_switch, state, invalid)
                with self.assertRaises(ValueError) as rollback:
                    self._plan(mod.plan_rollback, state)
                self.assertEqual(rollback.exception.args, direct.exception.args)


if __name__ == "__main__":
    unittest.main()
