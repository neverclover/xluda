"""Offline tests for the P0.6 single-DLL probe planner and result reports."""

import ast
from contextlib import redirect_stdout
from copy import deepcopy
import importlib.util
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import Mock, patch


TARGET = Path(__file__).resolve().parents[2] / "tools/driver_only_load_planner.py"
spec = importlib.util.spec_from_file_location("_driver_only_load_planner", TARGET)
planner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(planner)

BIN = "C:/release/bin"
REDIST = "D:/shared runtimes"
SYSTEM = ["%SystemRoot%/System32", "%SystemRoot%"]
CLANGXX = "CUDA_A770_NVRTC_CLANGXX"
DLLS = ["e.dll", "b.dll", "a.dll", "c.dll", "d.dll"]
SCENARIOS = (
    "win_only_path",
    "win_plus_install_bin",
    "win_install_bin_redist_dir",
    "no_clangxx_forced",
)


class ProbePlanTests(unittest.TestCase):
    def test_no_redist_keeps_disabled_metadata_and_only_fifteen_tasks(self):
        plan = planner.build_probe_plan(BIN, dll_names=DLLS)
        self.assertEqual(planner.PROBE_SCENARIOS, SCENARIOS)
        self.assertEqual(plan["version"], 1)
        self.assertEqual(plan["install_bin_dir"], BIN)
        self.assertIsNone(plan["redist_dir"])
        scenarios = plan["scenarios"]
        self.assertEqual(tuple(s["scenario_id"] for s in scenarios), SCENARIOS)
        self.assertEqual([s["enabled"] for s in scenarios], [True, True, False, True])
        self.assertIs(scenarios[2]["requires_redist_dir"], True)
        self.assertTrue(all(s["description"].strip() for s in scenarios))
        self.assertEqual(plan["total_planned_tasks"], 15)
        self.assertEqual(
            [task["task_key"] for task in plan["tasks"]],
            [f"{s}::{name}" for s in SCENARIOS if s != SCENARIOS[2] for name in DLLS],
        )

    def test_with_redist_all_twenty_tasks_and_exact_path_order(self):
        plan = planner.build_probe_plan(BIN, redist_dir=REDIST, dll_names=tuple(DLLS))
        self.assertEqual(plan["redist_dir"], REDIST)
        self.assertEqual(plan["total_planned_tasks"], 20)
        self.assertEqual(len(plan["tasks"]), 20)
        paths = {
            SCENARIOS[0]: ("windows_system_only", SYSTEM),
            SCENARIOS[1]: ("system_plus_install_bin", SYSTEM + [BIN]),
            SCENARIOS[2]: ("system_plus_install_bin_and_redist", SYSTEM + [BIN, REDIST]),
            SCENARIOS[3]: ("system_plus_install_bin", SYSTEM + [BIN]),
        }
        for entry in plan["scenarios"] + plan["tasks"]:
            self.assertIs(entry["enabled"], True)
            self.assertEqual(
                (entry["path_mode"], entry["path_entries"]), paths[entry["scenario_id"]]
            )
        self.assertEqual(
            [t["task_key"] for t in plan["tasks"]],
            [f"{s}::{dll}" for s in SCENARIOS for dll in DLLS],
        )
        self.assertEqual(json.loads(json.dumps(plan)), plan)

    def test_only_fault_injection_sets_custom_clangxx(self):
        missing = "E:/absent toolchain/clang++.exe"
        plan = planner.build_probe_plan(
            BIN, redist_dir=REDIST, dll_names=DLLS, nvrtc_clangxx_path=missing
        )
        for entry in plan["scenarios"] + plan["tasks"]:
            expected = {CLANGXX: missing} if entry["scenario_id"] == SCENARIOS[3] else {}
            self.assertEqual(entry["env_overrides"], expected)

    def test_default_clangxx_even_when_no_dlls(self):
        plan = planner.build_probe_plan(BIN)
        self.assertEqual(plan["tasks"], [])
        self.assertEqual(plan["total_planned_tasks"], 0)
        self.assertEqual(
            [s["env_overrides"] for s in plan["scenarios"]],
            [{}, {}, {}, {CLANGXX: "C:/nonexistent/xluda_no_clang/clang++.exe"}],
        )

    def test_exact_argv_preserves_special_characters_as_separate_arguments(self):
        install = r"C:\My Tools\bin & more"
        python = r"D:\Python 3\python.exe"
        names = ["one & two.dll", "三 (%x%).dll"]
        plan = planner.build_probe_plan(install, python_exe=python, dll_names=names)
        code = planner.render_probe_child_code()
        self.assertTrue(install not in code)
        for task in plan["tasks"]:
            self.assertIsInstance(task["argv"], list)
            self.assertIn(task["dll_name"], names)
            self.assertEqual(
                task["argv"],
                [python, "-B", "-c", code, "--install-bin", install, "--dlls", task["dll_name"]],
            )
        for scenario in plan["scenarios"]:
            self.assertEqual(scenario["argv"][:3], [python, "-B", "-c"])
            self.assertNotEqual(scenario["argv"][3], code)
            self.assertEqual(scenario["argv"][4:], ["--install-bin", install, "--dlls", *names])

    def test_deduplication_preserves_first_seen_order_and_inputs(self):
        names = ["z.dll", "z.dll", "a.dll", "z.dll"]
        before = names.copy()
        plan = planner.build_probe_plan("/offline/bin", dll_names=names)
        self.assertEqual([t["dll_name"] for t in plan["tasks"]], ["z.dll", "a.dll"] * 3)
        self.assertEqual(names, before)

    def test_mutating_one_task_does_not_change_siblings_or_scenario(self):
        plan = planner.build_probe_plan(BIN, dll_names=DLLS)
        last = plan["tasks"].pop()
        before = deepcopy(plan)
        last["env_overrides"].clear()
        last["path_entries"].clear()
        last["argv"].clear()
        self.assertEqual(plan, before)

    def test_bad_directory_arguments(self):
        for invalid in ("", " ", None, 5, "C:bin", "C:/a;D:/b", "C:/a\0b"):
            with self.subTest(install=invalid), self.assertRaises(ValueError):
                planner.build_probe_plan(invalid)
        with self.assertRaises(ValueError):
            planner.build_probe_plan(BIN, redist_dir=" ")

    def test_bad_executable_arguments(self):
        for key in ("python_exe", "nvrtc_clangxx_path"):
            for value in ("", " \t", None, 42):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    planner.build_probe_plan(BIN, **{key: value})

    def test_dll_names_must_be_nonempty_string_basenames(self):
        for invalid in ([""], ["  "], ["a.dll", 7], [None], "one.dll", [r"..\a.dll"],
                        ["D:/other/b.dll"], ["../a.dll"], [".."], ["a.dll:stream"]):
            with self.subTest(names=invalid), self.assertRaises(ValueError):
                planner.build_probe_plan(BIN, dll_names=invalid)

    def test_import_and_public_calls_never_spawn_or_load(self):
        loader = Mock(side_effect=AssertionError("must not load"))
        with (
            patch.object(subprocess, "run", side_effect=AssertionError("must not spawn")),
            patch.object(subprocess, "Popen", side_effect=AssertionError("must not spawn")),
            patch.dict(sys.modules, {"ctypes": Mock(WinDLL=loader)}),
        ):
            fresh = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(fresh)
            fresh.build_probe_plan(BIN, dll_names=DLLS, redist_dir=REDIST)
            fresh.render_probe_child_code()
            results = [{"scenario_id": "s", "dll_name": "a.dll", "ok": False}]
            fresh.summarize_probe_results(results)
            fresh.classify_load_failures(results)
        loader.assert_not_called()


class ChildTemplateTests(unittest.TestCase):
    def test_deterministic_stdlib_source_without_environment_access(self):
        code = planner.render_probe_child_code()
        self.assertEqual(code, planner.render_probe_child_code())
        self.assertTrue("environ" not in code)
        tree = ast.parse(code)
        imports = {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import)
                   for alias in node.names}
        self.assertEqual(imports, {"ctypes", "json", "os", "sys"})
        self.assertFalse(any(isinstance(n, ast.ImportFrom) for n in ast.walk(tree)))

    def run_template(self, *, error=None, extra=()):
        task = planner.build_probe_plan(BIN, dll_names=["运行库.dll"])["tasks"][0]
        argv = task["argv"]
        loader = Mock(side_effect=error)
        output = StringIO()
        with (
            patch.dict(sys.modules, {"ctypes": Mock(WinDLL=loader)}),
            patch.object(sys, "argv", ["-c", *argv[4:], *extra]),
            redirect_stdout(output),
            self.assertRaises(SystemExit) as exit_info,
        ):
            exec(compile(argv[3], "<probe_child>", "exec"), {})
        lines = output.getvalue().splitlines()
        self.assertEqual(len(lines), 1)
        return exit_info.exception.code, json.loads(lines[0]), loader

    def test_one_load_and_one_success_json_line(self):
        rc, result, loader = self.run_template()
        loader.assert_called_once_with(os.path.join(BIN, "运行库.dll"))
        self.assertEqual(rc, 0)
        self.assertEqual(result, {
            "dll": "运行库.dll", "ok": True, "winerror": None, "error": None,
        })

    def test_failures_preserve_winerror_but_discard_exception_details(self):
        private = "private " + "diagnostic"
        for code in (126, 193, 5, None):
            with self.subTest(code=code):
                exc = OSError(private + "\n" + "x" * 500)
                exc.winerror = code
                rc, result, loader = self.run_template(error=exc)
                loader.assert_called_once_with(os.path.join(BIN, "运行库.dll"))
                self.assertEqual(rc, 1)
                self.assertEqual(result["dll"], "运行库.dll")
                self.assertIs(result["ok"], False)
                self.assertEqual(result["winerror"], code)
                self.assertTrue(0 < len(result["error"]) <= 200)
                self.assertTrue(private not in result["error"])

    def test_missing_dependency_without_numeric_winerror_survives_redaction(self):
        private = "local " + "directory"
        exc = FileNotFoundError(f"Could not find module '{private}' or one of its dependencies")
        rc, result, loader = self.run_template(error=exc)
        loader.assert_called_once()
        self.assertEqual(rc, 1)
        self.assertIsNone(result["winerror"])
        self.assertTrue(private not in result["error"])
        rows = [record("system", result["dll"], rc=rc, stdout_json=result)]
        buckets = planner.classify_load_failures(rows)
        self.assertEqual(buckets["winerror_126_missing_module"], {
            "count": 1, "task_keys": ["system::运行库.dll"],
        })

    def test_multiple_dll_arguments_rejected_before_loading(self):
        rc, result, loader = self.run_template(extra=["another.dll"])
        loader.assert_not_called()
        self.assertEqual(rc, 1)
        self.assertIs(result["ok"], False)


def record(scenario, dll, **fields):
    return {"scenario_id": scenario, "dll_name": dll, **fields}


class SummaryTests(unittest.TestCase):
    def test_two_scenario_three_dll_matrix(self):
        records = [
            record("second", "z.dll", ok=False),
            record("second", "b.dll", ok=True),
            record("second", "a.dll", ok=False),
            record("first", "a.dll", ok=True),
            record("first", "b.dll", ok=True),
            record("first", "z.dll", ok=False),
        ]
        before = deepcopy(records)
        report = planner.summarize_probe_results(records, dll_count=3)
        self.assertEqual(records, before)
        self.assertEqual(report, {
            "per_scenario": {
                "second": {"total": 3, "passed": 1, "failed": 2, "pass_rate_pct": 33.33,
                           "failed_dlls": ["a.dll", "z.dll"]},
                "first": {"total": 3, "passed": 2, "failed": 1, "pass_rate_pct": 66.67,
                          "failed_dlls": ["z.dll"]},
            },
            "overall_ok": False,
            "dlls_ok_in_all_scenarios": ["b.dll"],
            "partial_dlls": {"a.dll": ["second"], "z.dll": ["first", "second"]},
            "errors_count": 3,
        })

    def test_all_pass_with_and_without_expected_count(self):
        rows = [record(s, d, ok=True) for s in ("x", "y") for d in ("z.dll", "a.dll")]
        for expected in (None, 2):
            report = planner.summarize_probe_results(rows, dll_count=expected)
            self.assertIs(report["overall_ok"], True)
            self.assertEqual(report["errors_count"], 0)
            self.assertEqual(report["dlls_ok_in_all_scenarios"], ["a.dll", "z.dll"])
            self.assertEqual(report["partial_dlls"], {})
            self.assertEqual(report["per_scenario"]["x"]["pass_rate_pct"], 100.0)

    def test_empty_input_cannot_pass(self):
        self.assertEqual(planner.summarize_probe_results([]), {
            "per_scenario": {}, "overall_ok": False, "dlls_ok_in_all_scenarios": [],
            "partial_dlls": {}, "errors_count": 0,
        })

    def test_expected_dll_count_must_be_a_nonnegative_integer(self):
        for value in (-1, True, 2.5, "2"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                planner.summarize_probe_results([], dll_count=value)
        self.assertIs(planner.summarize_probe_results([], dll_count=0)["overall_ok"], False)

    def test_missing_enabled_batch_has_zero_results_and_prevents_pass(self):
        rows = [{"scenario_id": "empty"}, {"scenario_id": "x"}, record("x", "a.dll", ok=True)]
        report = planner.summarize_probe_results(rows)
        self.assertIs(report["overall_ok"], False)
        self.assertEqual(report["per_scenario"]["empty"], {
            "total": 0, "passed": 0, "failed": 0, "pass_rate_pct": 0.0, "failed_dlls": [],
        })
        self.assertEqual(report["dlls_ok_in_all_scenarios"], [])
        self.assertEqual(report["errors_count"], 0)

    def test_absence_and_duplicates_cannot_satisfy_expected_coverage(self):
        rows = [record("x", "a", ok=True), record("x", "b", ok=True), record("y", "a", ok=True)]
        for extra in ([], [record("y", "a", ok=True)], [record("y", "c", ok=True)]):
            report = planner.summarize_probe_results(rows + extra, dll_count=2)
            self.assertIs(report["overall_ok"], False)
            self.assertEqual(report["dlls_ok_in_all_scenarios"], ["a"])
            self.assertEqual(report["partial_dlls"], {})

    def test_explicit_ok_overrides_both_rc_and_payload(self):
        rows = [
            record("x", "a", ok=True, rc=1, stdout_json=None),
            record("x", "b", ok=False, rc=0, stdout_json={"ok": True}),
        ]
        report = planner.summarize_probe_results(rows)
        self.assertIs(report["overall_ok"], False)
        self.assertEqual(report["dlls_ok_in_all_scenarios"], ["a"])
        self.assertEqual(report["partial_dlls"], {"b": ["x"]})

    def test_implicit_pass_requires_zero_rc_and_child_success(self):
        rows = [
            record("x", "a", rc=0, stdout_json={"ok": True}),
            record("x", "b", rc=1, stdout_json={"ok": True}),
            record("x", "c", rc=0, stdout_json={"ok": False}),
            record("x", "d", rc=0, stdout_json=None),
            record("x", "e", stdout_json={"ok": True}),
        ]
        report = planner.summarize_probe_results(rows)
        self.assertEqual(report["errors_count"], 4)
        self.assertEqual(report["dlls_ok_in_all_scenarios"], ["a"])
        self.assertEqual(report["per_scenario"]["x"]["failed_dlls"], ["b", "c", "d", "e"])

    def test_any_failed_attempt_excludes_dll_from_common_passes(self):
        rows = [record("s", "a", ok=ok) for ok in (False, True, False)]
        report = planner.summarize_probe_results(rows)
        self.assertEqual(report["errors_count"], 2)
        self.assertEqual(report["dlls_ok_in_all_scenarios"], [])
        self.assertEqual(report["partial_dlls"], {"a": ["s"]})


class FailureClassificationTests(unittest.TestCase):
    def test_localized_text_structured_codes_and_unknowns(self):
        rows = [
            record("s", "a", ok=False, winerror=126),
            record("s", "b", rc=1, stdout_json={"winerror": 193}),
            record("s", "c", ok=False, error="找不到指定的模块。"),
            record("s", "d", ok=False, error="%1 不是有效的 Win32 应用程序。"),
            record("s", "e", rc=1, stdout_json={"error": "CANNOT find the specified file"}),
            record("s", "f", ok=False, error="Not a valid Win32 application"),
            record("s", "g", ok=False, error="The specified module could not be found"),
            record("s", "h", ok=False, error="WinError 193"),
            record("s", "i", ok=False, error="1126 or 1932\n" + "x" * 500),
            record("s", "j", rc=1, stdout_json=None),
        ]
        self.assertEqual(planner.classify_load_failures(rows), {
            "winerror_126_missing_module": {
                "count": 4, "task_keys": ["s::a", "s::c", "s::e", "s::g"],
            },
            "winerror_193_bad_format": {
                "count": 4, "task_keys": ["s::b", "s::d", "s::f", "s::h"],
            },
            "other_or_unknown": {"count": 2, "task_keys": ["s::i", "s::j"]},
        })

    def test_missing_evidence_wins_once_even_with_conflicting_sources(self):
        rows = [
            record("x", "a", ok=False, winerror=126, error="WinError 193"),
            record("y", "b", ok=False, winerror=193, stdout_json={"error": "[WinError 126]"}),
            record("z", "c", ok=False, winerror=193, error="cannot find"),
        ]
        buckets = planner.classify_load_failures(rows)
        self.assertEqual(sum(b["count"] for b in buckets.values()), 3)
        self.assertEqual(buckets["winerror_126_missing_module"]["task_keys"],
                         ["x::a", "y::b", "z::c"])

    def test_exclude_successes_and_empty_scenario_markers(self):
        rows = [
            {"scenario_id": "empty"},
            record("s", "a", ok=True, rc=1, winerror=126),
            record("s", "b", rc=0, stdout_json={"ok": True, "error": "193"}),
        ]
        self.assertEqual(planner.classify_load_failures(rows), planner.classify_load_failures([]))
        for bucket in planner.classify_load_failures(rows).values():
            self.assertEqual(bucket, {"count": 0, "task_keys": []})


class ProbeBoundaryTests(unittest.TestCase):
    def test_repeated_dll_names_match_unique_task_count_with_and_without_redist(self):
        names = [f"runtime_{i:02d}.dll" for i in range(32)]
        duplicates = (names + names[::-1]) * 64
        for redist, expected in ((None, 96), (REDIST, 128)):
            with self.subTest(redist=redist):
                plan = planner.build_probe_plan(BIN, redist_dir=redist, dll_names=duplicates)
                tasks = plan["tasks"]
                self.assertEqual(plan["total_planned_tasks"], expected)
                self.assertEqual(len(tasks), plan["total_planned_tasks"])
                self.assertEqual(len({t["task_key"] for t in tasks}), expected)
                self.assertEqual([t["dll_name"] for t in tasks], names * (expected // 32))

    def test_rc_and_child_ok_truth_table_without_runner_ok(self):
        for rc, child_ok, expected in (
            (0, True, True),
            (0, False, False),
            (1, True, False),
            (1, False, False),
        ):
            with self.subTest(rc=rc, child_ok=child_ok):
                rows = [record("s", "a.dll", rc=rc, stdout_json={"ok": child_ok})]
                report = planner.summarize_probe_results(rows, dll_count=1)
                self.assertIs(report["overall_ok"], expected)
                self.assertEqual(report["errors_count"], 0 if expected else 1)
                self.assertEqual(report["per_scenario"]["s"], {
                    "total": 1,
                    "passed": int(expected),
                    "failed": int(not expected),
                    "pass_rate_pct": 100.0 if expected else 0.0,
                    "failed_dlls": [] if expected else ["a.dll"],
                })

    def test_no_child_output_is_an_unknown_failure_even_with_zero_exit(self):
        rows = [
            record("sys", "crash.dll", rc=0xC0000005, stdout_json=None),
            record("bin", "silent.dll", rc=0, stdout_json=None),
        ]
        report = planner.summarize_probe_results(rows)
        self.assertIs(report["overall_ok"], False)
        self.assertEqual(report["errors_count"], 2)
        self.assertEqual(report["partial_dlls"], {"crash.dll": ["sys"], "silent.dll": ["bin"]})
        self.assertEqual(planner.classify_load_failures(rows), {
            "winerror_126_missing_module": {"count": 0, "task_keys": []},
            "winerror_193_bad_format": {"count": 0, "task_keys": []},
            "other_or_unknown": {"count": 2, "task_keys": ["sys::crash.dll", "bin::silent.dll"]},
        })

    def test_ten_mixed_winerrors_preserve_exact_counts_and_key_order(self):
        rows = [
            record("sys", "a.dll", rc=1, stdout_json={"ok": False, "winerror": 193}),
            record("bin", "a.dll", ok=False, winerror=126),
            record("sys", "b.dll", rc=0, stdout_json={"ok": False, "winerror": 126}),
            record("bin", "b.dll", ok=False, winerror=193),
            record("sys", "c.dll", ok=False, winerror=126),
            record("bin", "c.dll", rc=1, stdout_json={"ok": False, "winerror": 126}),
            record("sys", "d.dll", ok=False, winerror=193),
            record("bin", "d.dll", rc=1, stdout_json={"ok": False, "winerror": 193}),
            record("sys", "e.dll", ok=False, winerror=126),
            record("bin", "e.dll", rc=1, stdout_json={"ok": False, "winerror": 126}),
        ]
        self.assertEqual(planner.summarize_probe_results(rows)["errors_count"], 10)
        self.assertEqual(planner.classify_load_failures(rows), {
            "winerror_126_missing_module": {
                "count": 6,
                "task_keys": ["bin::a.dll", "sys::b.dll", "sys::c.dll",
                              "bin::c.dll", "sys::e.dll", "bin::e.dll"],
            },
            "winerror_193_bad_format": {
                "count": 4,
                "task_keys": ["sys::a.dll", "bin::b.dll", "sys::d.dll", "bin::d.dll"],
            },
            "other_or_unknown": {"count": 0, "task_keys": []},
        })

    def test_non_boolean_ok_and_non_integer_rc_cannot_fake_success(self):
        for fields in (
            {"ok": "false", "rc": 0, "stdout_json": {"ok": True}},
            {"rc": 0, "stdout_json": {"ok": "false"}},
            {"rc": 0, "stdout_json": {"ok": 1}},
            {"rc": False, "stdout_json": {"ok": True}},
            {"rc": 0.0, "stdout_json": {"ok": True}},
        ):
            with self.subTest(fields=fields):
                rows = [record("s", "a.dll", **fields)]
                self.assertIs(planner.summarize_probe_results(rows)["overall_ok"], False)
                self.assertEqual(planner.classify_load_failures(rows)["other_or_unknown"],
                                 {"count": 1, "task_keys": ["s::a.dll"]})

    def test_non_object_json_does_not_abort_other_results(self):
        rows = [
            record("s", "a.dll", rc=0, stdout_json=[{"ok": True}]),
            record("s", "b.dll", rc=0, stdout_json="false"),
            record("s", "c.dll", rc=0, stdout_json=True),
            record("s", "d.dll", rc=0, stdout_json={"ok": True}),
        ]
        report = planner.summarize_probe_results(rows)
        self.assertEqual(report["errors_count"], 3)
        self.assertEqual(report["dlls_ok_in_all_scenarios"], ["d.dll"])
        self.assertEqual(planner.classify_load_failures(rows)["other_or_unknown"], {
            "count": 3, "task_keys": ["s::a.dll", "s::b.dll", "s::c.dll"],
        })

    def test_non_text_error_does_not_hide_other_failure_evidence(self):
        rows = [
            record("s", "a", rc=1, error=["message"], stdout_json={"winerror": 193}),
            record("s", "b", rc=1, error=5, stdout_json={"error": "cannot find module"}),
            record("s", "c", rc=1, stdout_json={"error": {"code": 126}}),
        ]
        self.assertEqual(planner.classify_load_failures(rows), {
            "winerror_126_missing_module": {"count": 1, "task_keys": ["s::b"]},
            "winerror_193_bad_format": {"count": 1, "task_keys": ["s::a"]},
            "other_or_unknown": {"count": 1, "task_keys": ["s::c"]},
        })


if __name__ == "__main__":
    unittest.main()
