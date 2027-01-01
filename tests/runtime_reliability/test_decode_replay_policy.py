"""CPU unit tests for decode_replay policy bridge and DecodeChainExecutor state machine.

Pure stdlib (no torch, no GPU). Run with system Python 3.13:
  python -B -m unittest discover -s tests/runtime_reliability -p "test_decode_replay_policy.py" -v
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
DR_PATH = ROOT / "python/cuda_a770/shims/decode_replay.py"
POL_PATH = ROOT / "tools/l0_graph_policy.py"


def _load(alias: str, path: Path):
    spec = importlib.util.spec_from_file_location(alias, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


class _FakeTorch:
    float32 = "float32"

    def __init__(self):
        self.allocated = []

    def empty(self, shape, dtype=None, device=None):
        t = object()
        self.allocated.append((shape, dtype, str(device), t))
        return t


class _FakeGraph:
    def __init__(self):
        self.closed = False
        self.run_calls = []
        self.close_calls = 0
        self.rerecords = 0
        self.runs = 0
        self.script = []

    def run(self, nodes=None):
        self.run_calls.append(nodes)
        if self.script:
            action = self.script.pop(0)
            if isinstance(action, BaseException):
                raise action
            if action is False:
                return False
        if self.closed:
            return False
        self.runs += 1
        return True

    def close(self):
        self.close_calls += 1
        self.closed = True

    def stats(self):
        return {"closed": self.closed, "runs": self.runs, "rerecords": self.rerecords}


class _FakeSession:
    def __init__(self):
        self.graphs = []
        self.closed = False

    def create_graph(self, nodes):
        g = _FakeGraph()
        self.graphs.append(g)
        return g

    def close(self):
        self.closed = True


class _FakeFD:
    def __init__(self):
        self.calls = []
        self.script = []

    def _submit(self, stem, gx, values, index):
        self.calls.append((stem, gx, tuple(values), index))
        if self.script:
            action = self.script.pop(0)
            if isinstance(action, BaseException):
                raise action
            return bool(action)
        return True


class DecodeReplayPolicyCpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dr = _load("_cpu_test_decode_replay", DR_PATH)
        cls.pol = _load("_cpu_test_l0_graph_policy", POL_PATH)

    def _make_exec(self, dr=None, **kw):
        dr = dr or self.dr
        ft = _FakeTorch()
        sess = _FakeSession()
        fd = _FakeFD()
        kw.setdefault("torch_module", ft)
        kw.setdefault("l0_session_factory", lambda es: sess)
        kw.setdefault("fast_dispatch_factory", lambda es: fd)
        ex = dr.DecodeChainExecutor(object(), **kw)
        return ex, ft, sess, fd

    @staticmethod
    def _nodes(n=2, tag=0):
        return [(f"stem_{i}", 64 + i, (1000 + tag * 10 + i, 16 + i)) for i in range(n)]

    @staticmethod
    def _exec_call(ex, gkey, nodes, mode="auto", is_imm=True, fb=None, scratch=()):
        return ex.execute(
            gkey,
            nodes=nodes,
            scratch_tensors=scratch,
            mode=mode,
            is_immediate_stream=is_imm,
            device_index=0,
            fallback_fn=fb if fb is not None else (lambda: True),
        )

    def test_01_embedded_params_match_measured_model(self):
        dr = self.dr
        for imm in (True, False):
            cm = self.pol.measured_cost_model(is_immediate_stream=imm, api="ex2", rebind_mode="reset").to_dict()
            emb = dr._EMBEDDED_MODEL_PARAMS[imm]
            self.assertEqual(set(emb.keys()), set(cm.keys()))
            for k, v in emb.items():
                self.assertAlmostEqual(float(v), float(cm[k]), places=9, msg=f"imm={imm} key={k}")

    def test_02_grid_parity_embedded_policy_and_default(self):
        dr = self.dr
        checked = 0
        for n in (1, 2, 3, 4, 8):
            for r in (1, 2, 3, 4, 8, 16, 64, 500):
                for imm in (True, False):
                    for er in (True, False):
                        r_emb = dr.choose_decode_dispatch(
                            n, is_immediate_stream=imm, replays_per_recording=r, enable_replay=er, use_embedded=True
                        )
                        r_pol = dr.choose_decode_dispatch(
                            n, is_immediate_stream=imm, replays_per_recording=r, enable_replay=er, policy_module=self.pol
                        )
                        self.assertEqual(r_emb["mode"], r_pol["mode"], msg=f"n={n} r={r} imm={imm} er={er}")
                        self.assertEqual(r_emb["via"], "embedded_measured")
                        self.assertEqual(r_pol["via"], "l0_graph_policy")
                        self.assertAlmostEqual(r_emb["est_host_us_per_call"], r_pol["est_host_us_per_call"], places=8)
                        self.assertAlmostEqual(r_emb["est_e2e_us_per_call"], r_pol["est_e2e_us_per_call"], places=8)

                        w = self.pol.WorkloadSignature(
                            num_nodes=n, replays_per_recording=r, is_immediate_stream=imm, is_xpu_device=True
                        )
                        cm = self.pol.measured_cost_model(is_immediate_stream=imm, api="ex2", rebind_mode="reset")
                        d = self.pol.choose_dispatch(
                            w, model=cm, enable_replay=er, enable_graph=False, prefer_torch_when_faster=False
                        )
                        expected_mode = d.mode if d.mode in ("direct_l0", "command_list_replay") else "direct_l0"
                        self.assertEqual(r_emb["mode"], expected_mode)

                        r_def = dr.choose_decode_dispatch(n, is_immediate_stream=imm, replays_per_recording=r, enable_replay=er)
                        self.assertEqual(r_def["mode"], expected_mode)
                        self.assertEqual(r_def["via"], "l0_graph_policy")
                        checked += 1
        self.assertEqual(checked, 5 * 8 * 2 * 2)

    def test_03_invalid_args_raise_value_error(self):
        dr = self.dr
        for bad_n in (0, -1, True, 1.5, "2"):
            with self.assertRaises(ValueError):
                dr.choose_decode_dispatch(bad_n)
        for bad_r in (0, -3, False, 2.5):
            with self.assertRaises(ValueError):
                dr.choose_decode_dispatch(2, replays_per_recording=bad_r)
        with self.assertRaises(ValueError):
            dr.choose_decode_dispatch(2, is_immediate_stream=1)
        with self.assertRaises(ValueError):
            dr.choose_decode_dispatch(2, enable_replay=0)
        with self.assertRaises(ValueError):
            dr.choose_decode_dispatch(2, use_embedded=1)
        with self.assertRaises(ValueError):
            dr.DecodeChainExecutor(object(), max_graphs=0)

    def test_04_executor_auto_replay_selection_and_scratch_isolation(self):
        ex, ft, sess, _fd = self._make_exec(replays_per_recording=16)
        nd = self._nodes(2)
        s1 = ex.get_scratch(("k", 1), "seq", (4,), "int32", "xpu:0")
        s1b = ex.get_scratch(("k", 1), "seq", (4,), "int32", "xpu:0")
        s2 = ex.get_scratch(("k", 2), "seq", (4,), "int32", "xpu:0")
        self.assertIs(s1, s1b)
        self.assertIsNot(s1, s2)
        self.assertEqual(len(ft.allocated), 2)

        self.assertTrue(self._exec_call(ex, ("k", 1), nd, scratch=(s1,)))
        self.assertTrue(self._exec_call(ex, ("k", 1), nd, scratch=(s1,)))
        st = ex.stats()
        self.assertEqual(st["replay_runs"], 2)
        self.assertEqual(st["direct_runs"], 0)
        self.assertEqual(st["graphs_created"], 1)
        self.assertEqual(st["live_graphs"], 1)
        # create_graph pre-records; fixed-signature calls replay via run(nodes=None)
        self.assertEqual(sess.graphs[0].run_calls, [None, None])

        # Changed vals scalar triggers rebind via run(nodes=new_nodes)
        nd_b = self._nodes(2, tag=5)
        self.assertTrue(self._exec_call(ex, ("k", 1), nd_b, scratch=(s1,)))
        self.assertEqual(sess.graphs[0].run_calls[2], nd_b)
        # Next identical call replays via run(nodes=None) again
        self.assertTrue(self._exec_call(ex, ("k", 1), nd_b, scratch=(s1,)))
        self.assertIsNone(sess.graphs[0].run_calls[3])

        # Non-immediate stream choice matches policy model
        expected = self.pol.choose_dispatch(
            self.pol.WorkloadSignature(num_nodes=2, replays_per_recording=16, is_immediate_stream=False, is_xpu_device=True),
            model=self.pol.measured_cost_model(is_immediate_stream=False, api="ex2", rebind_mode="reset"),
            enable_replay=True, enable_graph=False, prefer_torch_when_faster=False,
        ).mode
        r0 = ex.stats()["replay_runs"]
        d0 = ex.stats()["direct_runs"]
        self.assertTrue(self._exec_call(ex, ("k_nonimm", 1), nd, is_imm=False))
        st2 = ex.stats()
        if expected == "command_list_replay":
            self.assertEqual(st2["replay_runs"] - r0, 1)
        else:
            self.assertEqual(st2["direct_runs"] - d0, 1)
        self.assertEqual(st2["legacy_fallback_runs"], 0)
        ex.close()

    def test_05_executor_tiered_fallback_and_exceptions(self):
        ex, _ft, sess, fd = self._make_exec()
        nd = self._nodes(2)
        self.assertTrue(self._exec_call(ex, ("g", 1), nd, mode="replay"))
        self.assertEqual(ex.stats()["replay_runs"], 1)

        g1 = sess.graphs[0]
        g1.script.append(False)
        self.assertTrue(self._exec_call(ex, ("g", 1), nd, mode="replay"))
        self.assertTrue(g1.closed)
        st = ex.stats()
        self.assertEqual(st["replay_failures"], 1)
        self.assertEqual(st["direct_runs"], 1)
        self.assertEqual(st["legacy_fallback_runs"], 0)

        calls_fb = []

        def fb_ok():
            calls_fb.append(1)
            return True

        self.assertTrue(self._exec_call(ex, ("g_r", 2), nd, mode="replay"))
        gr = [g for g in sess.graphs if not g.closed][0]
        gr.script.append(False)
        fd.script.extend([False])
        self.assertTrue(self._exec_call(ex, ("g_r", 2), nd, mode="replay", fb=fb_ok))
        self.assertEqual(len(calls_fb), 1)
        self.assertEqual(ex.stats()["legacy_fallback_runs"], 1)

        def fb_raise():
            raise RuntimeError("boom")

        fd.script.extend([False])
        self.assertFalse(self._exec_call(ex, ("g_fb2", 1), nd, mode="direct", fb=fb_raise))

        fd.script.extend([RuntimeError("submit boom")])
        self.assertTrue(self._exec_call(ex, ("g_fb3", 1), nd, mode="direct", fb=lambda: True))

        ex_nosess, _ft2, _s2, _fd2 = self._make_exec(l0_session_factory=lambda es: None)
        self.assertTrue(self._exec_call(ex_nosess, ("g_ns", 1), nd, mode="replay", fb=lambda: False))
        self.assertEqual(ex_nosess.stats()["direct_runs"], 1)
        ex_nosess.close()
        ex.close()

    def test_06_executor_validation_bounds_and_close(self):
        ex, _ft, sess, _fd = self._make_exec(max_graphs=3)
        nd = self._nodes(2)
        with self.assertRaises(ValueError):
            self._exec_call(ex, "x", nd, mode="bad")
        with self.assertRaises(ValueError):
            self._exec_call(ex, "x", [])
        with self.assertRaises(ValueError):
            self._exec_call(ex, "x", [("stem_0", 0, (1, 2))])

        for k in range(7):
            self.assertTrue(self._exec_call(ex, ("bound", k), nd, mode="replay"))
            self.assertLessEqual(ex.stats()["live_graphs"], 3)
        st = ex.stats()
        self.assertEqual(st["graphs_created"], 7)
        self.assertEqual(st["graphs_evicted_closed"], 4)
        self.assertEqual(sum(1 for g in sess.graphs if g.closed), 4)

        ex.close()
        ex.close()
        self.assertTrue(all(g.closed for g in sess.graphs))
        self.assertTrue(sess.closed)
        self.assertEqual(ex.stats()["live_graphs"], 0)
        self.assertTrue(self._exec_call(ex, "z", nd, mode="replay", fb=lambda: True))
        self.assertFalse(self._exec_call(ex, "z", nd, mode="replay", fb=lambda: False))
        with self.assertRaises(RuntimeError):
            ex.get_scratch(("z",), "s", (1,), "int32", "xpu:0")

    def test_07_choose_decode_mode_cached_and_no_torch_import(self):
        dr = self.dr
        m1 = dr.choose_decode_mode_cached(2, True, 16, True)
        m2 = dr.choose_decode_mode_cached(2, True, 16, True)
        self.assertEqual(m1, m2)
        self.assertIn(m1, ("direct_l0", "command_list_replay"))

        code = (
            "import sys, importlib.util;"
            f"spec = importlib.util.spec_from_file_location('dr_iso', r'{DR_PATH}');"
            "m = importlib.util.module_from_spec(spec); sys.modules['dr_iso'] = m; spec.loader.exec_module(m);"
            "assert 'torch' not in sys.modules, 'torch imported';"
            "assert m.choose_decode_dispatch(2)['mode'] in ('direct_l0', 'command_list_replay');"
            "print('DR_NO_TORCH_OK')"
        )
        p = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, timeout=60)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("DR_NO_TORCH_OK", p.stdout)


if __name__ == "__main__":
    unittest.main()
