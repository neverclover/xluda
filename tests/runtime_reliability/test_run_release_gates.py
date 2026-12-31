"""Offline release runner tests. All gates, process launches and probes are fakes."""

from contextlib import redirect_stderr
from datetime import datetime, timezone
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "_runtime_reliability_run_release_gates", ROOT / "scripts/run_release_gates.py"
)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


def step(name, **options):
    return {"id": name, "resource": "cpu", "argv": ["fake", name], "timeout_s": 20, **options}


class ReleaseRunnerTests(unittest.TestCase):
    def setUp(self):
        base = Path(os.environ.get("TEMP") or tempfile.gettempdir()) / "EXT02_RELEASE_GATE_RUNNER"
        base.mkdir(parents=True, exist_ok=True)
        folder = tempfile.TemporaryDirectory(dir=base)
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.out = root / "run 1"
        self.testbed = root / "testbed"
        self.install = root / "install"
        self.card = self.out / "quick.json"
        self.quick = step("quick_140", min_score=140.0, scorecard_path=self.card)
        self.manifest = self.out / "release_gate_manifest.json"
        self.fingerprint = {"commit_sha": "a" * 40, "driver_version": "未知"}
        self.calls = []
        self.cards = {}
        self.results = {}
        self.base_env = {"CUDA_A770_TRACE": "1", "PYTHONHOME": "old", "Path": "tools"}
        self.enterContext(mock.patch.object(mod, "TESTBED_ROOT", self.testbed))
        self.enterContext(mock.patch.object(mod, "INSTALL_ROOT", self.install))
        self.launch = self.enterContext(mock.patch.object(
            mod.subprocess, "Popen", side_effect=AssertionError("Unexpected process launch")
        ))

    def fake(self, gate, env, cwd, timeout_s):
        name = gate["id"]
        self.calls.append(name)
        self.assertNotIn("PYTHONHOME", env)
        self.assertNotIn("CUDA_A770_TRACE", env)
        self.assertEqual(timeout_s, gate["timeout_s"])
        self.assertEqual(env["TEMP"], str(self.out / "tmp"))
        self.assertEqual(env["CUDA_A770_TESTBED"], str(self.testbed))
        self.assertEqual(env["CUDA_A770_BIN_DIR"], str(self.install / "bin"))
        result = self.results.get(name, 0)
        if isinstance(result, Exception):
            raise result
        if name in self.cards:
            path = Path(gate["scorecard_path"])
            self.assertTrue(path.is_relative_to(self.out.parent))
            path.parent.mkdir(parents=True, exist_ok=True)
            card = self.cards[name]
            text = card if isinstance(card, str) else json.dumps(card)
            path.write_text(text, encoding="utf-8")
        return {"rc": result, "duration_s": 0.25}

    def execute(self, gates, **options):
        ticks = iter((datetime(2026, 1, 1, tzinfo=timezone.utc), 1767225603.5))
        return mod.run_gates(
            gates, out_dir=self.out, base_env=self.base_env, runner_fn=self.fake,
            now_fn=lambda: next(ticks), fingerprint_fn=lambda: self.fingerprint,
            install_root=self.install, testbed_root=self.testbed, **options,
        )

    def cli(self, *args):
        with mock.patch.object(mod.os, "environ", self.base_env):
            return mod.main(list(args), runner_fn=self.fake, fingerprint_fn=lambda: self.fingerprint)

    def read_manifest(self):
        manifest = json.loads(self.manifest.read_text(encoding="utf-8"))
        unsigned = dict(manifest)
        digest = unsigned.pop("manifest_sha256")
        canonical = json.dumps(unsigned, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        self.assertEqual(digest, hashlib.sha256(canonical.encode("utf-8")).hexdigest())
        self.assertFalse(self.manifest.with_suffix(".json.tmp").exists())
        return manifest

    def test_full_plan_passes_at_floors_and_atomically_replaces_manifest(self):
        self.cards = {
            "quick_140": {"total_score": 140.0, "total_applicable_max": 140.0},
            "ai_ops_100": {"total_score": 100, "gate_status": "PASS"},
            "frontier_96": {"total_score": 96, "gate_status": " pass "},
            "production_core": {"prod_score": 30.0},
            "python_ai_ecosystem": {"score": 15, "status": "PASS"},
            "performance_parity": {"applicable_total": 12.0},
        }
        gates = mod.default_gate_steps("xpu.exe", "test.cmd", self.testbed, out_dir=self.out)
        self.out.mkdir()
        self.manifest.write_text("old", encoding="utf-8")
        with mock.patch.object(mod.os, "replace", wraps=os.replace) as replace:
            report = self.execute(gates)
        replace.assert_called_once_with(self.manifest.with_suffix(".json.tmp"), self.manifest)
        self.assertEqual(report, self.read_manifest())
        self.assertEqual(report["schema_version"], 1)
        self.assertEqual(report["started_utc"], "2026-01-01T00:00:00Z")
        self.assertEqual(report["finished_utc"], "2026-01-01T00:00:03.500000Z")
        self.assertEqual(report["duration_s"], 3.5)
        self.assertTrue(report["all_passed"])
        self.assertFalse(report["partial_selection"])
        self.assertEqual(report["environment"], self.fingerprint)
        self.assertEqual(report["commit_sha"], self.fingerprint["commit_sha"])
        self.assertEqual(report["failed_steps"], [])
        self.assertEqual(report["skipped_steps"], [])
        self.assertEqual(self.calls, [g["id"] for g in gates])
        self.assertEqual([r["id"] for r in report["steps"]], self.calls)
        self.assertEqual([r["score"] for r in report["steps"][-6:]], [140, 100, 96, 30, 15, 12])
        for record in report["steps"]:
            self.assertTrue(record["ok"])
            self.assertEqual(record["rc"], 0)
            self.assertEqual(record["duration_s"], 0.25)
            self.assertEqual(record["score_reasons"], [])
        self.launch.assert_not_called()

    def test_failed_manifest_replace_preserves_previous_run(self):
        self.out.mkdir()
        self.manifest.write_text("previous run", encoding="utf-8")
        with mock.patch.object(mod.os, "replace", side_effect=PermissionError()):
            with self.assertRaises(PermissionError):
                self.execute([step("ok")])
        self.assertEqual(self.manifest.read_text(encoding="utf-8"), "previous run")
        self.assertFalse(self.manifest.with_suffix(".json.tmp").exists())

    def test_nonzero_rc_stops_and_lists_every_unrun_step(self):
        self.results["quick_140"] = 9
        self.cards["quick_140"] = {"total_score": 140}
        report = self.execute([step("pre"), self.quick, step("next"), step("last")])
        self.assertEqual(self.calls, ["pre", "quick_140"])
        self.assertEqual(report["failed_steps"], ["quick_140"])
        self.assertEqual(report["skipped_steps"], ["next", "last"])
        self.assertFalse(report["all_passed"])
        self.assertEqual(report["steps"][-1]["rc"], 9)
        self.assertFalse(report["steps"][-1]["ok"])
        self.assertEqual(report, self.read_manifest())

    def test_zero_rc_cannot_hide_fractional_regression(self):
        self.cards["quick_140"] = {"total_score": 139.5, "score": 140.0, "status": "PASS"}
        report = self.execute([self.quick, step("later")])
        self.assertFalse(report["all_passed"])
        self.assertEqual(report["skipped_steps"], ["later"])
        record = report["steps"][0]
        self.assertEqual(record["rc"], 0)
        self.assertEqual(record["score"], 139.5)
        self.assertEqual(record["score_reasons"], ["score_below_threshold"])

    def test_nonpass_status_vetoes_a_full_score(self):
        for field, status in (("status", "SKIP"), ("gate_status", "FAIL"), ("status", None)):
            with self.subTest(field=field, status=status):
                self.cards["quick_140"] = {"score": 140, "gate_status": "PASS", field: status}
                record = self.execute([self.quick])["steps"][0]
                self.assertFalse(record["ok"])
                self.assertIn(field + "_not_pass", record["score_reasons"])

    def test_missing_or_stale_card_never_passes(self):
        for gate in (self.quick, step("no_path", min_score=0)):
            record = self.execute([gate])["steps"][0]
            self.assertFalse(record["ok"])
            self.assertIsNone(record["score"])
            self.assertEqual(record["score_reasons"], ["missing_scorecard"])
        self.card.write_text('{"total_score": 140}', encoding="utf-8")
        stale = self.execute([self.quick])["steps"][0]
        self.assertFalse(stale["ok"])
        self.assertEqual(stale["score_reasons"], ["stale_scorecard"])

    def test_malformed_and_nonfinite_cards_fail_with_serializable_results(self):
        for card, reason in (
            ("{", "invalid_scorecard"), ([], "invalid_scorecard"),
            ({"total_applicable_max": 140}, "missing_score"),
            ({"score": True}, "invalid_score"), ({"score": "140"}, "invalid_score"),
            ({"score": float("nan")}, "invalid_score"), ({"score": float("inf")}, "invalid_score"),
        ):
            with self.subTest(card=card):
                self.cards["quick_140"] = card
                record = self.execute([self.quick])["steps"][0]
                self.assertFalse(record["ok"])
                self.assertIsNone(record["score"])
                self.assertIn(reason, record["score_reasons"])

    def test_continue_runs_independent_gates_and_skips_blocked_chain(self):
        self.results["pre"] = 1
        self.cards["quick_140"] = {"total_score": 130}
        report = self.execute([
            step("pre"), step("child", deps=["pre"]), self.quick,
            step("grandchild", deps=["child"]), step("other"),
        ], fail_fast=False)
        self.assertEqual(self.calls, ["pre", "quick_140", "other"])
        self.assertFalse(report["all_passed"])
        self.assertEqual(report["skipped_steps"], ["child", "grandchild"])
        self.assertEqual(report["failed_steps"], ["pre", "quick_140"])
        self.assertTrue(report["steps"][-1]["ok"])

    def test_timeouts_and_launch_errors_are_manifest_failures(self):
        self.results = {
            "slow": subprocess.TimeoutExpired(["fake"], 20), "lock": 2**32 - 999,
            "missing": FileNotFoundError(), "other": TimeoutError(),
        }
        report = self.execute([step(name) for name in self.results], fail_fast=False)
        self.assertEqual(report["failed_steps"], list(self.results))
        self.assertEqual(report["steps"][0]["rc"], 124)
        self.assertEqual(report["steps"][2]["error"], "FileNotFoundError")
        for i in (0, 1, 3):
            self.assertTrue(report["steps"][i]["timed_out"])
        self.assertEqual(report, self.read_manifest())

    def test_process_timeout_uses_only_the_started_pid_tree_and_logs_both_streams(self):
        proc = mock.Mock(pid=4321)
        proc.wait.side_effect = [subprocess.TimeoutExpired(["fake"], 20), 1]
        proc.poll.return_value = None
        self.launch.side_effect = None
        self.launch.return_value = proc
        logs = self.out / "logs"
        logs.mkdir(parents=True)
        with mock.patch.object(mod.subprocess, "run") as kill:
            result = mod._run_process(step("slow"), {}, ROOT, 20, logs_dir=logs)
        self.assertEqual(result["rc"], 124)
        self.assertGreaterEqual(result["duration_s"], 0)
        self.assertEqual(proc.wait.call_args_list[0], mock.call(timeout=20))
        kill.assert_called_once()
        self.assertEqual(kill.call_args.args[0], ["taskkill", "/F", "/T", "/PID", "4321"])
        kwargs = self.launch.call_args.kwargs
        self.assertEqual(kwargs["stderr"], subprocess.STDOUT)
        self.assertEqual(Path(kwargs["stdout"].name), logs / "slow.log")
        self.assertTrue(kwargs["stdout"].closed)
        proc.kill.assert_not_called()

    def test_default_order_lock_budget_optional_build_and_private_paths(self):
        args = ("xpu.exe", "test.cmd", self.testbed)
        plain = mod.default_gate_steps(*args, out_dir=self.out)
        self.assertEqual(plain[0]["id"], "ptx_unit")
        self.assertNotIn("build_all", [g["id"] for g in plain])
        gates = mod.default_gate_steps(*args, out_dir=self.out, include_build=True,
                                       comfy_dir=self.out / "apps")
        self.assertEqual([g["id"] for g in gates[:5]],
                         ["build_all", "build_tests", "ptx_unit", "layerb_l0", "runtime_reliability"])
        self.assertIn("cpp_driver_runtime", [g["id"] for g in gates])
        self.assertIn("xpu.exe", gates[3]["argv"])
        for gate in gates:
            args = gate["argv"]
            self.assertIs(type(gate["timeout_s"]), int)
            self.assertGreater(gate["timeout_s"], 0)
            if gate["id"] in ("build_all", "build_tests", "ptx_unit"):
                self.assertEqual(gate["resource"], "cpu")
                self.assertNotIn(str(mod.GPU_LOCK), args)
            else:
                self.assertEqual(gate["resource"], "gpu")
                self.assertEqual(args[1:8], ["-B", str(mod.GPU_LOCK), "--wait-timeout", "1800",
                                             "--cmd-timeout", "600", "--"])
                self.assertGreater(gate["timeout_s"], 2400)
            if "--only" in args:
                for flag in ("--json", "--md"):
                    path = Path(args[args.index(flag) + 1])
                    self.assertTrue(path.is_relative_to(self.out))
                    self.assertEqual(path.suffix, "." + flag[2:])
                self.assertEqual(args[args.index("--json") + 1], gate["scorecard_path"])
            if gate["id"] == "python_ai_ecosystem":
                self.assertEqual(gate["env"]["CUDA_A770_COMFY_DIR"], str(self.out / "apps"))
            else:
                self.assertNotIn("CUDA_A770_COMFY_DIR", gate.get("env", {}))
        for gate, stem in zip(gates[-6:-3], ("compat", "ai_ops", "frontier"), strict=True):
            self.assertEqual(Path(gate["scorecard_path"]),
                             self.testbed / "results" / f"{stem}_scorecard.json")
            self.assertNotIn("--json", gate["argv"])

    def test_three_argument_plan_binds_both_private_paths_without_mutating_specs(self):
        plan = mod.default_gate_steps("xpu.exe", ["test.cmd"], self.testbed)
        production = next(g for g in plan if g["id"] == "production_core")
        original = production["argv"].copy()
        self.assertIn("blender_studio,native_cuda_apps", original)
        self.assertIn("--production", original)
        self.cards["production_core"] = {"prod_score": 30.0}
        captured = mock.Mock(wraps=self.fake)
        with mock.patch.object(self, "fake", captured):
            report = self.execute([production])
        self.assertTrue(report["all_passed"])
        gate = captured.call_args.args[0]
        for flag in ("--json", "--md"):
            path = Path(gate["argv"][gate["argv"].index(flag) + 1])
            self.assertTrue(path.is_relative_to(self.out))
        self.assertTrue(Path(gate["scorecard_path"]).is_file())
        self.assertEqual(production["argv"], original)
        self.assertFalse(Path(production["scorecard_path"]).is_absolute())

    def test_invalid_plan_rejected_before_launch(self):
        for bad in (
            [], [step("a"), step("a")], [step("../elsewhere")], [step("a", timeout_s=True)],
            [step("a", timeout_s=0)], [step("a", resource="other")], [step("a", argv=[])],
            [step("a", deps=["later"])], [step("a", min_score=float("nan"))],
            [step("a", argv=["fake", "--only", "part"])],
            [step("a", argv=["fake", "--only", "part", "--json", str(self.card),
                             "--md", str(self.testbed / "outside.md")], scorecard_path=self.card)],
        ):
            with self.subTest(gates=bad), self.assertRaises(ValueError):
                self.execute(bad)
        self.assertEqual(self.calls, [])
        self.assertFalse(self.manifest.exists())

    def test_clean_env_case_insensitive_replacement_and_no_mutation(self):
        base = dict(self.base_env, cuda_a770_cache_dir="old", CUDA_A770_BIN_DIR="old",
                    CUDA_A770_TESTBED="old", PythonPath="old", Temp="old", keep="yes")
        before = base.copy()
        env = mod.build_clean_env(base, out_dir=self.out, install_root=self.install,
                                  testbed_root=self.testbed)
        self.assertEqual(base, before)
        self.assertEqual(env["keep"], "yes")
        self.assertNotIn("PYTHONHOME", env)
        self.assertNotIn("PythonPath", env)
        self.assertEqual(env["PYTHONPATH"], str(ROOT / "python"))
        self.assertEqual(env["PYTHONDONTWRITEBYTECODE"], "1")
        self.assertEqual(env["PATH"].split(os.pathsep), [str(self.install / "bin"), "tools"])
        self.assertEqual(env["TEMP"], env["TMP"])
        self.assertEqual(Path(env["TMP"]).parent, self.out)
        self.assertTrue(Path(env["TMP"]).is_dir())
        self.assertEqual({k for k in env if k.upper().startswith("CUDA_A770_")},
                         {"CUDA_A770_TESTBED", "CUDA_A770_BIN_DIR"})

    def test_fingerprint_git_driver_fallback_and_missing_binary(self):
        folder = self.install / "bin"
        folder.mkdir(parents=True)
        (folder / "nvcuda.dll").write_bytes(b"test image")
        git = mock.Mock(return_value=subprocess.CompletedProcess([], 0, "abcd\n"))
        registry = mock.MagicMock()
        registry.OpenKey.side_effect = [FileNotFoundError(), mock.MagicMock()]
        registry.QueryValueEx.return_value = ("1.2.3", 1)
        with mock.patch.dict(sys.modules, {"winreg": registry}):
            info = mod.collect_environment_fingerprint(
                testbed_root=self.testbed, install_root=self.install, runner=git)
        self.assertEqual(git.call_args.args[0], ["git", "rev-parse", "HEAD"])
        self.assertEqual(git.call_args.kwargs["cwd"], ROOT)
        self.assertEqual(info["commit_sha"], "abcd")
        self.assertTrue(info["python_version"])
        self.assertEqual(info["driver_version"], "1.2.3")
        self.assertEqual(registry.OpenKey.call_count, 2)
        self.assertEqual(info["binary_sha256"]["nvcuda.dll"], hashlib.sha256(b"test image").hexdigest())
        self.assertEqual(info["missing_binaries"], ["cuda_a770_core.dll", "cuda_a770_layerb_l0.dll"])
        for name in info["missing_binaries"]:
            self.assertIsNone(info["binary_sha256"][name])
        registry.OpenKey.side_effect = PermissionError()
        git.side_effect = FileNotFoundError()
        with mock.patch.dict(sys.modules, {"winreg": registry}):
            info = mod.collect_environment_fingerprint(
                testbed_root=self.testbed, install_root=self.install, runner=git)
        self.assertEqual(info["commit_sha"], "unknown")
        self.assertEqual(info["driver_version"], "unknown")

    def test_cli_only_step_repeats_preserve_order_and_hash_partial_flag(self):
        self.cards["production_core"] = {"prod_score": 30}
        rc = self.cli("--out-dir", str(self.out), "--only-step", "blender_native_30",
                      "--only-step", "ptx_unit", "--only-step", "production_core")
        self.assertEqual(rc, 0)
        self.assertEqual(self.calls, ["ptx_unit", "production_core"])
        report = self.read_manifest()
        self.assertTrue(report["partial_selection"])
        self.assertTrue(report["all_passed"])
        self.assertEqual(report["skipped_steps"], [])

    def test_cli_continue_returns_two_on_failures(self):
        self.results["ptx_unit"] = 1
        rc = self.cli("--out-dir", str(self.out), "--continue-on-error",
                      "--only-step", "ptx_unit", "--only-step", "quick_140")
        self.assertEqual(rc, 2)
        self.assertEqual(self.read_manifest()["failed_steps"], ["ptx_unit", "quick_140"])

    def test_cli_requires_output_and_rejects_unknown_or_disabled_ids(self):
        for args in ([], ["--out-dir", str(self.out), "--only-step", "typo"],
                     ["--out-dir", str(self.out), "--only-step", "build_all"]):
            with self.subTest(args=args), redirect_stderr(io.StringIO()) as errors:
                with self.assertRaises(SystemExit) as caught:
                    self.cli(*args)
                self.assertEqual(caught.exception.code, 2)
                self.assertIn("--out-dir" if not args else args[-1], errors.getvalue())
        self.assertFalse(self.manifest.exists())
        self.assertFalse(self.calls)

    def test_boundary_clean_env_removes_arbitrary_presets_from_each_child(self):
        for i in range(512):
            prefix = ("CUDA_A770_", "cuda_a770_", "CuDa_A770_")[i % 3]
            self.base_env[f"{prefix}UNLISTED_{i}"] = str(i)
        self.base_env.update({
            "cuda_a770_bin_dir": "old", "CUDA_A770_TESTBED": "old",
            "CUDA_A770_": "old", "CUDA_A770_COMFY_DIR": "old", "CUDA_OTHER": "keep",
        })
        capture = mock.Mock(wraps=self.fake)
        with mock.patch.object(self, "fake", capture):
            report = self.execute([step("first"), step("second")])
        self.assertTrue(report["all_passed"])
        self.assertEqual(capture.call_count, 2)
        for call in capture.call_args_list:
            child = call.args[1]
            names = {name for name in child if name.upper().startswith("CUDA_A770_")}
            self.assertTrue(names == {"CUDA_A770_TESTBED", "CUDA_A770_BIN_DIR"})
            self.assertEqual(child["CUDA_OTHER"], "keep")
        self.assertIsNot(capture.call_args_list[0].args[1], capture.call_args_list[1].args[1])

    def test_boundary_verify_manifest_detects_content_and_digest_changes(self):
        self.cards["quick_140"] = {"total_score": 140.0}
        original = self.execute([self.quick])
        saved = self.read_manifest()
        self.assertTrue(mod.verify_manifest(saved))
        self.assertTrue(mod.verify_manifest(dict(reversed(saved.items()))))
        self.assertEqual(original, saved)
        saved["steps"][0]["score"] = 139.5
        self.assertFalse(mod.verify_manifest(saved))
        self.assertTrue(mod.verify_manifest(original))
        digest = original["manifest_sha256"]
        altered = ("1" if digest[0] == "0" else "0") + digest[1:]
        self.assertFalse(mod.verify_manifest(dict(original, manifest_sha256=altered)))
        self.assertFalse(mod.verify_manifest(dict(original, manifest_sha256=None)))
        self.assertFalse(mod.verify_manifest(dict(original, duration_s=float("nan"))))
        del saved["manifest_sha256"]
        self.assertFalse(mod.verify_manifest(saved))
        self.assertFalse(mod.verify_manifest(None))

    def test_boundary_same_plan_twice_preserves_execution_and_manifest_order(self):
        names = [f"gate_{(i * 73) % 257:03d}" for i in range(257)]
        plan = [step(name) for name in names]
        first = self.execute(plan)
        first_calls = self.calls.copy()
        self.calls.clear()
        second = self.execute(plan)
        self.assertTrue(first["all_passed"] and second["all_passed"])
        self.assertEqual(first_calls, names)
        self.assertEqual(self.calls, first_calls)
        self.assertEqual([r["id"] for r in first["steps"]], first_calls)
        self.assertEqual([r["id"] for r in second["steps"]], first_calls)
        self.assertEqual([r["id"] for r in self.read_manifest()["steps"]], first_calls)

    def test_boundary_cli_identifies_unknown_only_step_before_running_valid_ids(self):
        for unknown in ("not_a_gate", ""):
            with self.subTest(unknown=unknown), redirect_stderr(io.StringIO()) as errors:
                with self.assertRaises(SystemExit) as caught:
                    self.cli("--out-dir", str(self.out), "--only-step", "ptx_unit",
                             "--only-step", unknown)
                self.assertEqual(caught.exception.code, 2)
                diagnostic = errors.getvalue().strip().splitlines()[-1]
                self.assertIn("--only-step", diagnostic)
                self.assertIn("unknown", diagnostic.lower())
                self.assertIn(repr(unknown), diagnostic)
        self.assertFalse(self.calls)
        self.assertFalse(self.out.exists())

    def test_boundary_clean_env_never_mutates_or_aliases_base_mapping(self):
        self.base_env.update({"tmp": "before", "PYTHONPATH": "before", "keep": "before"})
        before = self.base_env.copy()
        clean = mod.build_clean_env(self.base_env, out_dir=self.out,
                                    install_root=self.install, testbed_root=self.testbed)
        self.assertIsNot(clean, self.base_env)
        self.assertEqual(self.base_env, before)
        clean["keep"] = "child"
        clean.pop("PATH")
        self.assertEqual(self.base_env, before)
        self.base_env["keep"] = "parent"
        self.assertEqual(clean["keep"], "child")


if __name__ == "__main__":
    unittest.main()
