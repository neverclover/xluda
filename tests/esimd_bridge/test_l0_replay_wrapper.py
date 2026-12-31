"""Unit + on-device tests for cuda_a770.l0_replay.

CPU mock tests run anywhere without torch/DLL. On-device tests run on A770 when
torch.xpu and the replay-enabled layerb_l0 DLL are present (post Track-2B build).
Run from worktree root under gpu_lock.py with xpu-daily Python:
    python G:\\xluda-esimd\\gpu_lock.py --wait-timeout 900 --cmd-timeout 300 -- \
      G:\\cuda-a770-testbed\\venvs\\xpu-daily\\Scripts\\python.exe -B -X utf8 \
      -m unittest discover -s tests/esimd_bridge -p "test_l0_replay_wrapper.py" -v
"""
from __future__ import annotations

import ctypes as C
import importlib.util
import pathlib
import sys
import types
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("_l0_replay_under_test", ROOT / "python/cuda_a770/l0_replay.py")
lr = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = lr
SPEC.loader.exec_module(lr)

Spec = types.SimpleNamespace
MOCK_SPECS = {
    "k_ln": Spec(stem="k_ln", bx=128, sig="ppppif"),
    "k_rm": Spec(stem="k_rm", bx=64, sig="pppif"),
    "k_mv": Spec(stem="k_mv", bx=128, sig="pppiii"),
}


class FakeTensor:
    def __init__(self, ptr: int, dev_type: str = "xpu", tag: str = "t"):
        self._ptr = ptr
        self.device = types.SimpleNamespace(type=dev_type)
        self.tag = tag

    def data_ptr(self):
        return self._ptr


class MockLib:
    """Simulates C++ 3-state (recording/closed/needs_reset) replay state machine."""

    def __init__(self):
        self.events = []
        self.next_replay = 100
        self.refs_by_kernel = {}
        self.closed_lists = {}
        self.open_lists = {}
        self.states = {}
        self.next_kernel = 10
        self.run_rc = 0
        self.fail_append_at = None
        self.fail_run_rc_once = None
        self.destroy_order = []
        self.last_err = b"mock error"

    def set_err(self, msg):
        self.last_err = msg.encode("utf-8")

    def a770_lb_get_last_error(self):
        return self.last_err

    def make_fake_kernel(self, stem):
        self.next_kernel += 1
        kh = self.next_kernel
        self.refs_by_kernel[kh] = None
        return types.SimpleNamespace(stem=stem, h=kh, refs=None)

    def a770_lb_create_kernel(self, *args):
        pass

    def a770_lb_destroy_kernel(self, h):
        self.events.append(("destroy_kernel", int(h.value if isinstance(h, C.c_void_p) else h)))
        self.destroy_order.append("kernel")

    def a770_lb_replay_create(self, qptr, anchor, out_ptr):
        q = int(qptr.value if isinstance(qptr, C.c_void_p) else qptr)
        self.next_replay += 1
        rid = self.next_replay
        self.open_lists[rid] = {"qptr": q, "nodes": []}
        self.states[rid] = "recording"
        self.events.append(("create", rid, q))
        out_ptr._obj.value = rid
        return 0

    def a770_lb_replay_append(self, rid_c, kh_c, gx_c):
        rid = int(rid_c.value)
        kh = int(kh_c.value)
        gx = int(gx_c.value)
        if self.states.get(rid) != "recording":
            return -2
        self.events.append(("append", rid, kh, gx))
        if self.fail_append_at is not None and len(self.open_lists[rid]["nodes"]) == self.fail_append_at:
            self.states[rid] = "needs_reset"
            self.set_err("injected append failure")
            return -2
        refs = self.refs_by_kernel[kh]
        snapshot = tuple(r.value for r in refs)
        self.open_lists[rid]["nodes"].append((kh, gx, snapshot))
        return 0

    def a770_lb_replay_close(self, rid_c):
        rid = int(rid_c.value)
        if self.states.get(rid) != "recording" or not self.open_lists[rid]["nodes"]:
            self.states[rid] = "needs_reset"
            return -2
        self.closed_lists[rid] = self.open_lists.pop(rid)
        self.states[rid] = "closed"
        self.events.append(("close", rid))
        return 0

    def a770_lb_replay_run(self, rid_c, q_c):
        rid = int(rid_c.value)
        q = int(q_c.value)
        self.events.append(("run", rid, q))
        if self.states.get(rid) != "closed":
            return -1
        if self.run_rc < 0:
            return self.run_rc
        if self.closed_lists.get(rid, {}).get("qptr") != q:
            return -3
        return self.run_rc

    def a770_lb_replay_reset(self, rid_c):
        rid = int(rid_c.value)
        self.events.append(("reset", rid))
        if rid not in self.states:
            return -2
        prev_q = (self.closed_lists.get(rid) or self.open_lists.get(rid) or {"qptr": 0x5000}).get("qptr", 0x5000)
        self.closed_lists.pop(rid, None)
        self.open_lists[rid] = {"qptr": prev_q, "nodes": []}
        self.states[rid] = "recording"
        return 0

    def a770_lb_replay_stats(self, rid_c, n_p, r_p, l_p):
        rid = int(rid_c.value)
        if rid not in self.states:
            return -2
        entry = self.closed_lists.get(rid) or self.open_lists.get(rid) or {}
        n_p._obj.value = len(entry.get("nodes", []))
        r_p._obj.value = sum(1 for e in self.events if e[0] == "run" and e[1] == rid and self.states.get(rid) == "closed")
        l_p._obj.value = self.run_rc
        return 0

    def a770_lb_replay_destroy(self, rid_c):
        rid = int(rid_c.value)
        if rid not in self.states:
            return -2
        self.closed_lists.pop(rid, None)
        self.open_lists.pop(rid, None)
        self.states.pop(rid, None)
        self.events.append(("destroy_replay", rid))
        self.destroy_order.append("replay")
        return 0


def make_mock_env(lib):
    fake_kernel_handles = []

    def fake_create_native_kernel(lib_arg, spec, kdir, sample_ptr, torch_mod):
        kh = lib_arg.make_fake_kernel(spec.stem)
        refs = []
        for ch in spec.sig:
            refs.append(C.c_uint64(0) if ch == "p" else (C.c_float(0.0) if ch == "f" else C.c_int32(0)))
        kh.refs = refs
        lib_arg.refs_by_kernel[kh.h] = refs
        fake_kernel_handles.append(kh)
        return kh

    mock_rt = types.SimpleNamespace()
    state = {"qptr": 0x5000, "ze_ctx": 0x7000, "is_imm": 1}
    mock_rt._stream_info = lambda torch_mod: (state["qptr"], state["ze_ctx"], state["qptr"], state["is_imm"])

    es_mock = types.SimpleNamespace(
        _KERNEL_SPECS=MOCK_SPECS,
        _find_kernel_dir=lambda: pathlib.Path(r"G:\fake_kernels"),
        _create_native_kernel=fake_create_native_kernel,
        _rt=lambda: mock_rt,
        get_stats=lambda: {"fallback_reasons": {}},
    )
    return es_mock, state, fake_kernel_handles


class L0ReplayMockTests(unittest.TestCase):
    def setUp(self):
        self.lib = MockLib()
        self.es_mock, self.state, self.fk = make_mock_env(self.lib)
        self._orig_import_torch = lr._import_torch
        self._orig_rt_stream_info = None
        fake_torch = types.SimpleNamespace()
        lr._import_torch = lambda: fake_torch
        # _stream_info in mock_rt ignores torch_mod and uses state, so changing state works live
        self.sess = lr.L0ReplaySession.create(lib=self.lib, esimd_mod=self.es_mock)
        self.assertIsNotNone(self.sess)

    def tearDown(self):
        lr._import_torch = self._orig_import_torch

    def _nodes(self):
        x = FakeTensor(0x100000, tag="x")
        w = FakeTensor(0x200000, tag="w")
        b = FakeTensor(0x300000, tag="b")
        y1 = FakeTensor(0x400000, tag="y1")
        y2 = FakeTensor(0x500000, tag="y2")
        return [
            ("k_ln", 8, (x, w, b, y1, 1024, 1e-5)),
            ("k_ln", 8, (y1, w, b, y2, 1024, 1e-5)),
            ("k_rm", 8, (y2, w, x, 1024, 1e-6)),
        ]

    def test_module_top_has_no_torch_dependency_and_api_config(self):
        import subprocess
        code = (
            "import importlib.util, sys; "
            "s=importlib.util.spec_from_file_location('m', r'" + str(ROOT / "python/cuda_a770/l0_replay.py") + "'); "
            "m=importlib.util.module_from_spec(s); sys.modules['m']=m; s.loader.exec_module(m); "
            "assert 'torch' not in sys.modules; print('NO_TORCH_AT_IMPORT_OK')"
        )
        r = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("NO_TORCH_AT_IMPORT_OK", r.stdout)

    def test_session_create_none_when_exports_missing(self):
        class BareLib:
            pass
        self.assertIsNone(lr.L0ReplaySession.create(lib=BareLib(), esimd_mod=self.es_mock))
        self.assertFalse(lr.is_replay_supported(None))

    def test_same_stem_twice_binds_distinct_args_at_record(self):
        nodes = self._nodes()
        g = self.sess.create_graph(nodes)
        self.assertIsNotNone(g)
        st = g.stats()
        self.assertEqual(st["nodes"], 3)
        self.assertEqual(len(self.lib.closed_lists[g._h]["nodes"]), 3)
        n0 = self.lib.closed_lists[g._h]["nodes"][0][2]
        n1 = self.lib.closed_lists[g._h]["nodes"][1][2]
        self.assertEqual(n0[0], 0x100000)
        self.assertEqual(n1[0], 0x400000)
        self.assertNotEqual(n0, n1)
        # Fifth arg is int 1024, last is float eps
        self.assertEqual(n0[4], 1024)
        self.assertAlmostEqual(n0[5], 1e-5, places=12)

    def test_static_values_do_not_rerecord_and_stats_track(self):
        nodes = self._nodes()
        g = self.sess.create_graph(nodes)
        self.assertIsNotNone(g)
        for _ in range(5):
            self.assertTrue(g.run())
        self.assertEqual(g.runs, 5)
        self.assertEqual(g.rerecords, 0)
        st = g.stats()
        self.assertEqual(st["c_runs"], 5)

    def test_pointer_change_triggers_rerecord_and_keepalive_swap(self):
        nodes = self._nodes()
        g = self.sess.create_graph(nodes)
        self.assertTrue(g.run())
        old_tensors = list(g._keepalive)
        x_new = FakeTensor(0x900000, tag="x_new")
        new_nodes = [
            ("k_ln", 8, (x_new, nodes[0][2][1], nodes[0][2][2], nodes[0][2][3], 1024, 1e-5)),
        ]
        self.assertTrue(g.run(new_nodes))
        self.assertEqual(g.rerecords, 1)
        self.assertEqual(g.stats()["nodes"], 1)
        self.assertTrue(any(t is x_new for t in g._keepalive))
        self.assertFalse(any(t is old_tensors[0] for t in g._keepalive))

    def test_stream_change_triggers_rerecord_and_context_mismatch_safe(self):
        nodes = self._nodes()
        g = self.sess.create_graph(nodes)
        self.assertTrue(g.run())
        old_h = g._h
        self.state["qptr"] = 0x6000
        self.assertTrue(g.run(nodes))
        self.assertNotEqual(g._h, old_h)
        self.assertEqual(g.rerecords, 1)

    def test_negative_replay_rc_invokes_fallback_or_false(self):
        nodes = self._nodes()
        g = self.sess.create_graph(nodes)
        self.lib.run_rc = -5
        called = []

        def fb():
            called.append(1)
            return True

        self.assertTrue(g.run(fallback_fn=fb))
        self.assertEqual(len(called), 1)
        self.assertFalse(g.run())
        self.assertNotEqual(g.last_error, "")
        self.lib.run_rc = 1
        self.assertTrue(g.run())
        self.assertEqual(g.sync_fallback_runs, 1)

    def test_record_failure_cleans_new_handle_keeps_session_usable(self):
        self.lib.fail_append_at = 1
        g = self.sess.create_graph(self._nodes())
        self.assertIsNone(g)
        self.lib.fail_append_at = None
        g2 = self.sess.create_graph(self._nodes())
        self.assertIsNotNone(g2)
        self.assertTrue(g2.run())

    def test_invalid_arguments_raise_valueerror(self):
        with self.assertRaises(ValueError):
            self.sess.create_graph([])
        with self.assertRaises(ValueError):
            lr._normalize_nodes([("k_ln", 8, (FakeTensor(1),))], MOCK_SPECS)
        with self.assertRaises(ValueError):
            lr._normalize_nodes([("k_ln", 8, (FakeTensor(1, "cpu"), FakeTensor(2), FakeTensor(3), FakeTensor(4), 16, 1e-5))], MOCK_SPECS)
        with self.assertRaises(ValueError):
            lr._normalize_nodes([("unknown_stem_xyz", 8, (1, 2))], MOCK_SPECS)
        with self.assertRaises(ValueError):
            lr._normalize_nodes([("k_ln", 0, (1, 2, 3, 4, 16, 1e-5))], MOCK_SPECS)

    def test_same_stream_rerecord_reuses_handle_via_reset(self):
        nodes = self._nodes()
        g = self.sess.create_graph(nodes)
        self.assertIsNotNone(g)
        h0 = g._h
        self.assertTrue(g.run())
        x_new = FakeTensor(0xABCDEF00, tag="xn")
        n2 = [("k_rm", 8, (x_new, nodes[0][2][1], nodes[0][2][3], 1024, 1e-6))]
        self.assertTrue(g.run(n2))
        self.assertEqual(g._h, h0, "same stream should reuse handle via in-place reset")
        self.assertEqual(g.rerecords, 1)
        self.assertEqual(g.stats()["nodes"], 1)
        # Check a reset event occurred and no new create for the in-place rerecord
        self.assertTrue(any(e[0] == "reset" and e[1] == h0 for e in self.lib.events))

    def test_failed_rerecord_enters_needs_reset_then_recovers(self):
        nodes = self._nodes()
        g = self.sess.create_graph(nodes)
        self.assertIsNotNone(g)
        self.assertTrue(g.run())
        h0 = g._h
        # Fail during re-record append on same stream
        x_new = FakeTensor(0xBEEF0000, tag="x2")
        n2 = [("k_rm", 8, (x_new, nodes[0][2][1], nodes[0][2][3], 1024, 1e-6))]
        self.lib.fail_append_at = 0
        fb_called = []
        ok = g.run(n2, fallback_fn=lambda: fb_called.append(1) or True)
        self.assertTrue(ok)
        self.assertEqual(len(fb_called), 1)
        self.assertEqual(self.lib.states[g._h], "needs_reset")
        self.assertIsNone(g._recorded)
        # Mock replay_run refuses needs_reset state; clear fault and verify automatic recovery
        self.lib.fail_append_at = None
        self.assertTrue(g.run(n2))
        self.assertEqual(g._h, h0)
        self.assertIsNotNone(g._recorded)
        self.assertEqual(self.lib.states[g._h], "closed")

    def test_close_order_replays_before_kernels_and_idempotent(self):
        g1 = self.sess.create_graph(self._nodes())
        self.assertIsNotNone(g1)
        self.sess.close()
        self.sess.close()
        self.assertTrue(g1._closed)
        self.assertEqual(g1.run(fallback_fn=lambda: False), False)
        self.assertGreaterEqual(self.lib.destroy_order.count("kernel"), 2)
        first_kernel_idx = self.lib.destroy_order.index("kernel")
        last_replay_idx = max(i for i, x in enumerate(self.lib.destroy_order) if x == "replay")
        self.assertLess(last_replay_idx, first_kernel_idx)


def _load_esimd_on_device():
    p = ROOT / "python/cuda_a770/shims/esimd_l0.py"
    spec = importlib.util.spec_from_file_location("_esimd_l0_for_replay_test", p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@unittest.skipUnless(importlib.util.find_spec("torch") is not None, "torch unavailable")
class L0ReplayOnDeviceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.torch = torch
        if not torch.xpu.is_available():
            raise unittest.SkipTest("torch.xpu not available")
        cls.es = _load_esimd_on_device()
        cls.sess = lr.L0ReplaySession.create(esimd_mod=cls.es)
        if cls.sess is None:
            raise unittest.SkipTest("layerb_l0 DLL lacks command-list replay exports")

    @classmethod
    def tearDownClass(cls):
        if getattr(cls, "sess", None) is not None:
            cls.sess.close()

    def setUp(self):
        self.torch.manual_seed(123)

    def _mk_ln_chain_inputs(self, rows=16, cols=256, scale=1.0):
        t = self.torch
        x = (t.randn(rows, cols, device="xpu", dtype=t.float16) * scale).contiguous()
        w1 = t.randn(cols, device="xpu", dtype=t.float16).contiguous()
        b1 = t.randn(cols, device="xpu", dtype=t.float16).contiguous()
        w2 = t.randn(cols, device="xpu", dtype=t.float16).contiguous()
        b2 = t.randn(cols, device="xpu", dtype=t.float16).contiguous()
        w_rms = t.randn(cols, device="xpu", dtype=t.float16).contiguous()
        y1 = t.empty_like(x)
        y2 = t.empty_like(x)
        y3 = t.empty_like(x)
        nodes = [
            ("layernorm_f16_wb", rows, (x, w1, b1, y1, cols, 1e-5)),
            ("layernorm_f16_wb", rows, (y1, w2, b2, y2, cols, 1e-5)),
            ("rmsnorm_f16", rows, (y2, w_rms, y3, cols, 1e-6)),
        ]
        return (x, w1, b1, w2, b2, w_rms, y1, y2, y3), nodes

    def _ref_chain(self, data):
        import torch.nn.functional as F
        x, w1, b1, w2, b2, w_rms, *_ = data
        t1 = F.layer_norm(x.float(), (x.shape[1],), w1.float(), b1.float(), 1e-5)
        t2 = F.layer_norm(t1, (x.shape[1],), w2.float(), b2.float(), 1e-5)
        rms = t2.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()
        out = (t2 / rms * w_rms.float()).to(t1.dtype)
        return out

    def test_chain_with_repeated_stem_matches_fp32_reference(self):
        data, nodes = self._mk_ln_chain_inputs()
        g = self.sess.create_graph(nodes)
        self.assertIsNotNone(g, f"graph create failed; reasons={self.es.get_stats().get('fallback_reasons')}")
        self.assertTrue(g.run())
        self.torch.xpu.synchronize()
        got = data[-1].float()
        ref = self._ref_chain(data).float()
        err = float((got - ref).abs().max().item())
        self.assertLess(err, 4e-2, f"chain max abs err {err}")

    def test_static_pointer_replay_reads_updated_contents_without_rerecord(self):
        data, nodes = self._mk_ln_chain_inputs()
        g = self.sess.create_graph(nodes)
        self.assertIsNotNone(g)
        for step in range(6):
            if step > 0:
                data[0].mul_(1.05)
                data[0].add_(0.01)
            self.assertTrue(g.run(nodes))
            self.torch.xpu.synchronize()
            ref = self._ref_chain(data).float()
            err = float((data[-1].float() - ref).abs().max().item())
            self.assertLess(err, 4e-2, f"step {step} err {err}")
        self.assertEqual(g.rerecords, 0)

    def test_pointer_change_auto_rerecords_and_preserves_old_output(self):
        data, nodes = self._mk_ln_chain_inputs()
        g = self.sess.create_graph(nodes)
        self.assertIsNotNone(g)
        self.assertTrue(g.run())
        self.torch.xpu.synchronize()
        old_out_snapshot = data[-1].clone()
        data2, nodes2 = self._mk_ln_chain_inputs(scale=2.0)
        self.assertTrue(g.run(nodes2))
        self.torch.xpu.synchronize()
        self.assertGreaterEqual(g.rerecords, 1)
        err2 = float((data2[-1].float() - self._ref_chain(data2).float()).abs().max().item())
        self.assertLess(err2, 4e-2)
        self.assertLess(float((data[-1].float() - old_out_snapshot.float()).abs().max().item()), 1e-4)

    def test_stream_ordering_with_surrounding_torch_ops_no_mid_sync(self):
        data, nodes = self._mk_ln_chain_inputs()
        g = self.sess.create_graph(nodes)
        self.assertIsNotNone(g)
        # First run once to bake current pointers and drain
        self.assertTrue(g.run())
        self.torch.xpu.synchronize()
        # Enqueue torch writes -> replay -> torch reads, no sync in between
        data[0].mul_(1.5)
        self.assertTrue(g.run())
        extra = data[-1].float() * 2.0
        self.torch.xpu.synchronize()
        x_after = data[0].clone().float()
        data_ref = list(data)
        data_ref[0] = x_after
        ref = self._ref_chain(data_ref).float() * 2.0
        err = float((extra - ref).abs().max().item())
        self.assertLess(err, 8e-2, f"surrounding torch order err {err}")

    def test_nondefault_stream_record_run_and_switch_back(self):
        t = self.torch
        default_s = t.xpu.current_stream()
        s = t.xpu.Stream()
        data, nodes = self._mk_ln_chain_inputs()
        # Inputs were produced on default_s; establish explicit cross-stream dependency before running on s.
        s.wait_stream(default_s)
        with t.xpu.stream(s):
            g = self.sess.create_graph(nodes)
            self.assertIsNotNone(g)
            self.assertTrue(g.run())
        s.synchronize()
        ref = self._ref_chain(data).float()
        self.assertLess(float((data[-1].float() - ref).abs().max().item()), 4e-2)
        # Running outside nondefault stream (on default stream) must auto re-record onto default stream and stay correct
        with t.xpu.stream(default_s):
            self.assertTrue(g.run(nodes))
        t.xpu.synchronize()
        self.assertGreaterEqual(g.rerecords, 1)
        self.assertLess(float((data[-1].float() - ref).abs().max().item()), 4e-2)

    def test_closed_graph_fallback_and_context_isolation(self):
        data, nodes = self._mk_ln_chain_inputs()
        g = self.sess.create_graph(nodes)
        self.assertIsNotNone(g)
        self.assertTrue(g.run())
        g.close()
        g.close()
        called = []
        ok = g.run(fallback_fn=lambda: called.append(1) or True)
        self.assertTrue(ok)
        self.assertEqual(called, [1])
        # Invalid stem rejected with ValueError (programmer input contract)
        bad_nodes = [("stem_that_does_not_exist_123", 1, (1,))]
        with self.assertRaises(ValueError):
            lr._normalize_nodes(bad_nodes, self.es._KERNEL_SPECS)


if __name__ == "__main__":
    unittest.main(verbosity=2)
