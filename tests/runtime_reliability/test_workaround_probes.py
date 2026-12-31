"""CPU-only tests for lazy workaround probes and cached status snapshots."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
PKG_PYTHON = ROOT / "python"

_saved_disable = os.environ.get("CUDA_A770_DISABLE")
_saved_auto = os.environ.get("CUDA_A770_AUTO_ENABLE")
os.environ["CUDA_A770_DISABLE"] = "1"
os.environ.pop("CUDA_A770_AUTO_ENABLE", None)
if str(PKG_PYTHON) not in sys.path:
    sys.path.insert(0, str(PKG_PYTHON))
import cuda_a770._workaround_probes as wp  # noqa: E402

if _saved_disable is None:
    os.environ.pop("CUDA_A770_DISABLE", None)
else:
    os.environ["CUDA_A770_DISABLE"] = _saved_disable
if _saved_auto is not None:
    os.environ["CUDA_A770_AUTO_ENABLE"] = _saved_auto


class WorkaroundProbesTests(unittest.TestCase):
    def setUp(self):
        base = Path(r"G:\xluda-esimd\tmp")
        base.mkdir(parents=True, exist_ok=True)
        self.tmp = Path(tempfile.mkdtemp(dir=str(base)))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.fp = {"torch_meta_version": "2.8.0", "driver_pnp": "32.0.101.9150", "probe_schema": 1}

    def test_module_source_does_not_import_torch_at_top_level(self):
        import ast
        tree = ast.parse(Path(wp.__file__).read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Import):
                self.assertFalse(any(a.name.split(".")[0] == "torch" for a in node.names))
            elif isinstance(node, ast.ImportFrom):
                self.assertFalse((node.module or "").split(".")[0] == "torch")

    def test_run_probes_false_never_calls_runners_and_reports_pending(self):
        calls = []

        def fake_fn(w):
            calls.append(w.id)
            return False, {"x": 1}

        snap = wp.collect_status_snapshot(
            run_probes=False, cache_dir=self.tmp, fingerprint=self.fp,
            probe_runner_map={wp.FP8_WA_ID: lambda: fake_fn("fp8"), wp.GQA_WA_ID: lambda: fake_fn("gqa")},
        )
        self.assertEqual(calls, [])
        self.assertFalse(snap["live_probes"])
        for w in snap["workarounds"]:
            self.assertEqual(w["state"], "pending_probe")
            self.assertTrue(w["needs_probe"])
            # Engine conservative fallback keeps armed=True until a healthy probe disarms it,
            # and state='pending_probe' explicitly marks it as unmeasured.
            self.assertTrue(w["armed"])
        self.assertIn("pending_probes_not_executed_pass_live_probes_to_measure", snap["warnings"])
        self.assertEqual(list(self.tmp.glob("*.json")), [])

    def test_live_probes_cache_and_second_read_without_runner(self):
        calls = []
        mapping = {
            wp.FP8_WA_ID: lambda: (calls.append("fp8") or (False, {"native_fp8_broken": True})),
            wp.GQA_WA_ID: lambda: (calls.append("gqa") or (True, {"max_abs_err": 0.001})),
        }
        snap1 = wp.collect_status_snapshot(run_probes=True, cache_dir=self.tmp, fingerprint=self.fp, probe_runner_map=mapping)
        self.assertEqual(sorted(calls), ["fp8", "gqa"])
        by_id1 = {w["id"]: w for w in snap1["workarounds"]}
        self.assertEqual(by_id1[wp.FP8_WA_ID]["state"], "armed")
        self.assertEqual(by_id1[wp.FP8_WA_ID]["reason"], "probe_failed")
        self.assertEqual(by_id1[wp.GQA_WA_ID]["state"], "inactive")
        self.assertEqual(by_id1[wp.GQA_WA_ID]["reason"], "probe_healthy")

        # Second read with run_probes=False and no runner map uses disk cache only.
        def explode():
            raise AssertionError("must not execute probes during cached read")

        snap2 = wp.collect_status_snapshot(run_probes=False, cache_dir=self.tmp, fingerprint=self.fp, probe_runner_map={wp.FP8_WA_ID: explode, wp.GQA_WA_ID: explode})
        by_id2 = {w["id"]: w for w in snap2["workarounds"]}
        self.assertEqual(by_id2[wp.FP8_WA_ID]["state"], "armed")
        self.assertEqual(by_id2[wp.GQA_WA_ID]["state"], "inactive")
        self.assertNotIn("pending_probes_not_executed_pass_live_probes_to_measure", snap2["warnings"])
        json.dumps(snap2, allow_nan=False)

    def test_fingerprint_change_invalidates_cache_view(self):
        mapping = {wp.FP8_WA_ID: lambda: (True, {}), wp.GQA_WA_ID: lambda: (True, {})}
        wp.collect_status_snapshot(run_probes=True, cache_dir=self.tmp, fingerprint=self.fp, probe_runner_map=mapping)
        fp2 = dict(self.fp, driver_pnp="32.0.101.9999")
        snap = wp.collect_status_snapshot(run_probes=False, cache_dir=self.tmp, fingerprint=fp2)
        self.assertTrue(all(w["state"] == "pending_probe" for w in snap["workarounds"]))

    def test_env_overrides_force_on_and_off_without_probing(self):
        def never():
            raise AssertionError("override decisions must not run probes when version already known or override wins")

        env_off = {"CUDA_A770_WORKAROUND_FP8": "0", "CUDA_A770_WORKAROUND_ENABLE_GQA": "off"}
        snap_off = wp.collect_status_snapshot(run_probes=True, cache_dir=self.tmp, fingerprint=self.fp, env=env_off, probe_runner_map={wp.FP8_WA_ID: never, wp.GQA_WA_ID: never})
        by_id = {w["id"]: w for w in snap_off["workarounds"]}
        self.assertEqual(by_id[wp.FP8_WA_ID]["state"], "inactive")
        self.assertEqual(by_id[wp.FP8_WA_ID]["reason"], "env_force_off")

        env_on = {"CUDA_A770_WORKAROUND_FP8": "1", "CUDA_A770_WORKAROUND_ENABLE_GQA": "force"}
        snap_on = wp.collect_status_snapshot(run_probes=True, cache_dir=self.tmp, fingerprint=self.fp, env=env_on, probe_runner_map={wp.FP8_WA_ID: never, wp.GQA_WA_ID: never})
        by_id_on = {w["id"]: w for w in snap_on["workarounds"]}
        self.assertEqual(by_id_on[wp.FP8_WA_ID]["reason"], "env_force_on")
        self.assertEqual(by_id_on[wp.GQA_WA_ID]["reason"], "env_force_on")
        self.assertTrue(by_id_on[wp.FP8_WA_ID]["armed"] and by_id_on[wp.GQA_WA_ID]["armed"])

    def test_reprobe_clears_cache_and_reprobes_when_live(self):
        first = {wp.FP8_WA_ID: lambda: (False, {}), wp.GQA_WA_ID: lambda: (True, {})}
        wp.collect_status_snapshot(run_probes=True, cache_dir=self.tmp, fingerprint=self.fp, probe_runner_map=first)
        second = {wp.FP8_WA_ID: lambda: (True, {"fixed_by_driver": True}), wp.GQA_WA_ID: lambda: (True, {})}
        env = {"CUDA_A770_WORKAROUND_FP8": "reprobe"}
        snap = wp.collect_status_snapshot(run_probes=True, cache_dir=self.tmp, fingerprint=self.fp, env=env, probe_runner_map=second)
        by_id = {w["id"]: w for w in snap["workarounds"]}
        self.assertEqual(by_id[wp.FP8_WA_ID]["state"], "inactive")
        self.assertEqual(by_id[wp.FP8_WA_ID]["reason"], "probe_healthy")

        # Reprobe with live off clears cache and notes it.
        snap_nr = wp.collect_status_snapshot(run_probes=False, cache_dir=self.tmp, fingerprint=self.fp, env={"CUDA_A770_WORKAROUND_FP8": "reprobe"})
        self.assertIn("reprobe_cache_cleared_but_live_probes_off", snap_nr["warnings"])

    def test_probe_error_from_raising_runner_keeps_pending_conservative(self):
        def broken():
            raise RuntimeError("synthetic probe crash")

        snap = wp.collect_status_snapshot(run_probes=True, cache_dir=self.tmp, fingerprint=self.fp, probe_runner_map={wp.FP8_WA_ID: broken, wp.GQA_WA_ID: broken})
        for w in snap["workarounds"]:
            self.assertEqual(w["reason"], "probe_error")
            self.assertEqual(w["state"], "pending_probe")
            self.assertTrue(w["needs_probe"])

    def test_default_fingerprint_is_fast_and_json_serializable(self):
        fp = wp.default_probe_fingerprint()
        self.assertIn("torch_meta_version", fp)
        self.assertIn("driver_pnp", fp)
        self.assertEqual(fp["probe_schema"], wp.PROBE_SCHEMA_VERSION)
        json.dumps(fp)
        d = wp.default_cache_dir()
        self.assertTrue(str(d).endswith("probes"))

    def test_cli_json_output_valid(self):
        import subprocess
        env = dict(os.environ)
        env["CUDA_A770_DISABLE"] = "1"
        env["PYTHONPATH"] = str(ROOT / "python")
        r = subprocess.run([sys.executable, "-B", "-m", "cuda_a770._workaround_probes", "status", "--json", "--cache-dir", str(self.tmp)],
                           env=env, capture_output=True, text=True, timeout=30, encoding="utf-8")
        self.assertEqual(r.returncode, 0, r.stderr)
        data = json.loads(r.stdout)
        self.assertEqual(len(data["workarounds"]), 2)


if __name__ == "__main__":
    unittest.main()
