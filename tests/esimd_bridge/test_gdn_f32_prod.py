"""Production tests for promoted gdn_recurrent_f32 ESIMD stem (44 stems total) and ssm_shim wiring.

Covers manifest/_KERNEL_SPECS/audit consistency at 44, native spill=0/SLM/arg checks,
native vs forced Python L0 vs non-default stream parity vs independent FP32 reference,
all h0/h_final flag combinations and state resume, negative guards, ssm_shim public
fused_recurrent_gated_delta_rule fast path (non-grad) vs OFF parity and same-session ON/OFF
latency on the canonical benchmark shape, autograd and cu_seqlens staying on legacy torch
paths with unchanged gradients, and L0 command-list replay compatibility. 0 SKIP.

Run under gpu_lock.py with xpu-daily Python:
  python -B -m unittest discover -s tests/esimd_bridge -p "test_gdn_f32_prod.py" -v
"""
from __future__ import annotations

import ctypes as C
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
KERNEL_DIR = ROOT / "python/cuda_a770/kernels_dg2"
SHIMS = ROOT / "python/cuda_a770/shims"

os.environ["CUDA_A770_DISABLE"] = "1"
os.environ.setdefault("CUDA_A770_LAYERB_L0_DLL", r"C:\Users\swh\AppData\Local\cuda-a770\bin\cuda_a770_layerb_l0.dll")
os.environ["CUDA_A770_ESIMD_NATIVE_LAUNCH"] = "1"
os.environ["CUDA_A770_ESIMD_KERNEL_DIR"] = str(KERNEL_DIR)
for _k in list(sys.modules) if "sys" in dir() else []:
    pass
import sys
for _k in list(sys.modules):
    if _k == "cuda_a770" or _k.startswith("cuda_a770."):
        del sys.modules[_k]
sys.path.insert(0, str(ROOT / "python"))

from cuda_a770.shims import esimd_l0 as es  # noqa: E402
from cuda_a770.shims import ssm_shim  # noqa: E402

STEM = "gdn_recurrent_f32"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class GdnF32ProdTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.torch = torch
        torch.manual_seed(20270101)
        torch.xpu.init()
        cls.lib = es._native_lib()
        assert cls.lib is not None, "native layerb_l0 DLL unavailable"
        cls._exc0 = int(es._STAT["internal_exceptions"])

    def _prep_fp32(self, b=2, h=4, t=70, k=16, v=20, scale=None, seed=1):
        torch = self.torch
        g = torch.Generator(device="cpu").manual_seed(seed)
        qh = torch.randn((b, h, t, k), generator=g, dtype=torch.float32)
        kh = torch.randn((b, h, t, k), generator=g, dtype=torch.float32)
        vh = (torch.randn((b, h, t, v), generator=g, dtype=torch.float32) * 0.5)
        gh = -torch.rand((b, h, t), generator=g, dtype=torch.float32) * 0.3
        bh = torch.sigmoid(torch.randn((b, h, t), generator=g, dtype=torch.float32))
        if scale is not None:
            qh = qh * float(scale)
        h0 = torch.randn((b, h, k, v), generator=g, dtype=torch.float32) * 0.2
        # Real GDR contract normalizes q/k before the raw recurrence (stable: beta*||k||^2 <= 1).
        qh = torch.nn.functional.normalize(qh, p=2, dim=-1)
        kh = torch.nn.functional.normalize(kh, p=2, dim=-1)
        return tuple(x.contiguous().xpu() for x in (qh, kh, vh, gh, bh)), h0.contiguous().xpu()

    def _torch_ref(self, qh, kh, vh, gh, bh, h0=None, store_hf=False):
        torch = self.torch
        b, hq, t, kdim = qh.shape
        vdim = vh.shape[-1]
        state = h0.to(dtype=torch.float32).clone() if h0 is not None else torch.zeros((b, hq, kdim, vdim), dtype=torch.float32, device=qh.device)
        outs = []
        for ti in range(t):
            qt, kt, vt = qh[:, :, ti], kh[:, :, ti], vh[:, :, ti]
            gt = torch.exp(gh[:, :, ti])[..., None, None]
            bt = bh[:, :, ti][..., None]
            state = state * gt
            vp = torch.matmul(kt.unsqueeze(-2), state).squeeze(-2)
            u = bt * (vt - vp)
            state = state + torch.matmul(kt.unsqueeze(-1), u.unsqueeze(-2))
            ot = torch.matmul(qt.unsqueeze(-2), state).squeeze(-2)
            outs.append(ot)
        out = torch.stack(outs, dim=2)
        return out, (state if store_hf else None)

    def test_01_specs_manifest_sha_and_audit_43(self):
        self.assertEqual(len(es._KERNEL_SPECS), 44)
        sp = es._KERNEL_SPECS[STEM]
        self.assertEqual((sp.bx, sp.sig), (64, "pppppppp" + "iiii"))
        mf = json.loads((KERNEL_DIR / "manifest.json").read_text(encoding="utf-8"))
        files = sorted(p.stem for p in KERNEL_DIR.glob("*.zebin"))
        self.assertEqual(len(files), 44)
        self.assertEqual(sorted(k[:-6] for k in mf["kernels"]), files)
        self.assertEqual(sorted(es._KERNEL_SPECS), files)
        raw = (KERNEL_DIR / f"{STEM}.zebin").read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), mf["kernels"][f"{STEM}.zebin"]["sha256"])
        self.assertEqual(mf["kernels"][f"{STEM}.zebin"]["num_args"], 12)
        audit = _load("_gdn_prod_audit", ROOT / "scripts/audit_esimd_manifest.py")
        rep = audit.audit_kernel_dir(KERNEL_DIR, SHIMS / "esimd_l0.py")
        self.assertTrue(rep["ok"], rep["issues"])
        self.assertEqual((rep["zebin_count"], rep["manifest_count"], rep["registered_count"], rep["unregistered_count"]), (44, 44, 44, 0))

    def test_02_native_handle_spill0_slm_and_num_args(self):
        (qh, kh, vh, gh, bh), h0 = self._prep_fp32(b=2, h=4, t=16, k=16, v=20, scale=0.25, seed=2)
        pair = es.try_gdn_recurrent_f32(qh, kh, vh, gh, bh, initial_state=h0, output_final_state=True)
        self.assertIsNotNone(pair)
        self.torch.xpu.synchronize()
        self.assertIn(STEM, es._NATIVE_HANDLES)
        nk = es._NATIVE_HANDLES[STEM]
        local, priv, spill = C.c_uint32(), C.c_uint32(), C.c_uint32()
        nprop = self.lib.a770_lb_kernel_properties(C.c_void_p(int(nk.h)), C.byref(local), C.byref(priv), C.byref(spill))
        self.assertEqual(spill.value, 0, f"spill_mem={spill.value}")
        self.assertEqual(nprop, 12)
        self.assertEqual(self.lib.a770_lb_num_args(C.c_void_p(int(nk.h))), 12)
        self.assertEqual(local.value, 17408, f"SLM bytes reported={local.value}")

    def test_03_three_launch_modes_parity_with_fp32_reference(self):
        torch = self.torch
        shapes = [
            (1, 2, 5, 64, 64),
            (2, 4, 70, 16, 20),
            (3, 2, 13, 33, 17),
            (1, 1, 1, 1, 1),
            (1, 3, 32, 64, 8),
        ]
        # Mode 1: native default
        for i, (b, h, t, k, v) in enumerate(shapes):
            (qh, kh, vh, gh, bh), h0 = self._prep_fp32(b=b, h=h, t=t, k=k, v=v, scale=(k ** -0.5), seed=100 + i)
            with patch.object(es, "_NATIVE_ALLOWED_CACHE", True):
                n0 = es._STAT["launches_native_by_stem"].get(STEM, 0)
                pair = es.try_gdn_recurrent_f32(qh, kh, vh, gh, bh, initial_state=h0, output_final_state=True)
                self.assertIsNotNone(pair)
                torch.xpu.synchronize()
                self.assertGreater(es._STAT["launches_native_by_stem"].get(STEM, 0), n0)
            ref_o, ref_s = self._torch_ref(qh, kh, vh, gh, bh, h0=h0, store_hf=True)
            torch.testing.assert_close(pair[0], ref_o, rtol=2e-4, atol=2e-5)
            torch.testing.assert_close(pair[1], ref_s, rtol=2e-4, atol=2e-5)

        # Mode 2: forced Python L0 launcher
        (qh, kh, vh, gh, bh), h0 = self._prep_fp32(b=2, h=2, t=23, k=16, v=20, scale=0.25, seed=211)
        with patch.object(es, "_NATIVE_ALLOWED_CACHE", False):
            p0 = es._STAT["launches_python_by_stem"].get(STEM, 0)
            pair_py = es.try_gdn_recurrent_f32(qh, kh, vh, gh, bh, initial_state=h0, output_final_state=True)
            self.assertIsNotNone(pair_py)
            torch.xpu.synchronize()
            self.assertGreater(es._STAT["launches_python_by_stem"].get(STEM, 0), p0)
        ref_o, ref_s = self._torch_ref(qh, kh, vh, gh, bh, h0=h0, store_hf=True)
        torch.testing.assert_close(pair_py[0], ref_o, rtol=2e-4, atol=2e-5)
        torch.testing.assert_close(pair_py[1], ref_s, rtol=2e-4, atol=2e-5)

        # Mode 3: non-default torch stream
        s = torch.xpu.Stream()
        (qh, kh, vh, gh, bh), h0 = self._prep_fp32(b=2, h=3, t=37, k=48, v=32, scale=0.14, seed=212)
        with torch.xpu.stream(s), patch.object(es, "_NATIVE_ALLOWED_CACHE", True):
            pair_s = es.try_gdn_recurrent_f32(qh, kh, vh, gh, bh, initial_state=h0, output_final_state=True)
            self.assertIsNotNone(pair_s)
            s.synchronize()
        torch.testing.assert_close(pair_s[0], ref_o_new := self._torch_ref(qh, kh, vh, gh, bh, h0=h0, store_hf=True)[0], rtol=2e-4, atol=2e-5)
        self.assertIsNotNone(ref_o_new)

    def test_04_flag_combinations_and_streaming_state_resume(self):
        torch = self.torch
        (qh, kh, vh, gh, bh), h0 = self._prep_fp32(b=2, h=3, t=41, k=20, v=28, scale=0.2, seed=301)
        for load_h0 in (False, True):
            for store_hf in (False, True):
                pair = es.try_gdn_recurrent_f32(qh, kh, vh, gh, bh, initial_state=(h0 if load_h0 else None), output_final_state=store_hf)
                self.assertIsNotNone(pair)
                self.assertEqual(pair[1] is not None, store_hf)
                ref_o, ref_s = self._torch_ref(qh, kh, vh, gh, bh, h0=(h0 if load_h0 else None), store_hf=store_hf)
                torch.xpu.synchronize()
                torch.testing.assert_close(pair[0], ref_o, rtol=2e-4, atol=2e-5)
                if store_hf:
                    torch.testing.assert_close(pair[1], ref_s, rtol=2e-4, atol=2e-5)

        # Chained state continuation T1+T2 == one-pass T1+T2
        t1, t2 = 19, 22
        q_full = qh[:, :, : t1 + t2].contiguous()
        qa, qb = q_full[:, :, :t1].contiguous(), q_full[:, :, t1:].contiguous()
        ka, kb = kh[:, :, :t1].contiguous(), kh[:, :, t1:].contiguous()
        va, vb = vh[:, :, :t1].contiguous(), vh[:, :, t1:].contiguous()
        ga, gb = gh[:, :, :t1].contiguous(), gh[:, :, t1:].contiguous()
        ba, bb = bh[:, :, :t1].contiguous(), bh[:, :, t1:].contiguous()
        p1 = es.try_gdn_recurrent_f32(qa, ka, va, ga, ba, initial_state=h0, output_final_state=True)
        self.assertIsNotNone(p1)
        p2 = es.try_gdn_recurrent_f32(qb, kb, vb, gb, bb, initial_state=p1[1], output_final_state=True)
        self.assertIsNotNone(p2)
        full = es.try_gdn_recurrent_f32(q_full, kh, vh, gh, bh, initial_state=h0, output_final_state=True)
        self.assertIsNotNone(full)
        torch.xpu.synchronize()
        torch.testing.assert_close(p2[0], full[0][:, :, t1:], rtol=3e-4, atol=3e-5)
        torch.testing.assert_close(p2[1], full[1], rtol=3e-4, atol=3e-5)
        torch.testing.assert_close(p1[0], full[0][:, :, :t1], rtol=3e-4, atol=3e-5)

    def test_05_negative_guards_return_none_and_switch_off(self):
        torch = self.torch
        (qh, kh, vh, gh, bh), h0 = self._prep_fp32(b=2, h=2, t=8, k=16, v=20, seed=401)
        exc0 = int(es._STAT["internal_exceptions"])
        self.assertIsNone(es.try_gdn_recurrent_f32(qh.float(), kh.cpu(), vh, gh, bh))
        self.assertIsNone(es.try_gdn_recurrent_f32(qh.bfloat16(), kh, vh, gh, bh))
        self.assertIsNone(es.try_gdn_recurrent_f32(qh.clone().requires_grad_(True), kh, vh, gh, bh))
        qh_nc = qh.repeat_interleave(2, dim=2)[:, :, ::2]
        self.assertFalse(qh_nc.is_contiguous())
        self.assertIsNone(es.try_gdn_recurrent_f32(qh_nc, kh, vh, gh, bh))
        self.assertIsNone(es.try_gdn_recurrent_f32(qh, kh, vh, gh, bh, initial_state=h0[:, :, :8, :].contiguous()))
        with patch.object(es, "_ESIMD_GDN_ENABLED", False):
            self.assertIsNone(es.try_gdn_recurrent_f32(qh, kh, vh, gh, bh))
        args_k65 = self._prep_fp32(b=1, h=1, t=4, k=65, v=20, seed=402)[0]
        args_v65 = self._prep_fp32(b=1, h=1, t=4, k=64, v=65, seed=404)[0]
        self.assertIsNone(es.try_gdn_recurrent_f32(*args_k65))
        self.assertIsNone(es.try_gdn_recurrent_f32(*args_v65))
        self.assertEqual(int(es._STAT["internal_exceptions"]), exc0)

    def test_06_ssm_public_api_non_grad_fast_path_and_on_off_parity(self):
        torch = self.torch
        b, t, h, k, v = 2, 70, 4, 16, 20
        g = torch.Generator(device="cpu").manual_seed(501)
        qc = torch.randn((b, t, h, k), generator=g) * 0.7
        kc = torch.randn((b, t, h, k), generator=g) * 0.7
        vc = torch.randn((b, t, h, v), generator=g) * 0.5
        gc = -torch.rand((b, t, h), generator=g) * 0.3
        bc = torch.sigmoid(torch.randn((b, t, h), generator=g))
        scale = k ** -0.5

        for dtype in (torch.float32, torch.float16):
            for hf in (False, True):
                def to_x(t_):
                    tt = t_.to(dtype) if dtype != torch.float32 or t_.dim() == 4 else t_
                    tt = tt.xpu()
                    return tt

                if hf:
                    qt, kt, vt = qc.transpose(1, 2).contiguous().to(dtype).xpu(), kc.transpose(1, 2).contiguous().to(dtype).xpu(), vc.transpose(1, 2).contiguous().to(dtype).xpu()
                else:
                    qt, kt, vt = qc.to(dtype).xpu(), kc.to(dtype).xpu(), vc.to(dtype).xpu()
                gt = gc.transpose(1, 2).contiguous().xpu() if hf else gc.xpu()
                bt = bc.transpose(1, 2).contiguous().xpu() if hf else bc.xpu()
                self.assertFalse(qt.requires_grad)

                with patch.object(es, "_ESIMD_GDN_ENABLED", False):
                    o_off, f_off = ssm_shim.fused_recurrent_gated_delta_rule(
                        qt, kt, vt, gt, bt, scale=scale, output_final_state=True, use_qk_l2norm_in_kernel=True, head_first=hf,
                    )
                torch.xpu.synchronize()
                n_before = es._STAT["launches_native_by_stem"].get(STEM, 0)
                with patch.object(es, "_ESIMD_GDN_ENABLED", True):
                    o_on, f_on = ssm_shim.fused_recurrent_gated_delta_rule(
                        qt, kt, vt, gt, bt, scale=scale, output_final_state=True, use_qk_l2norm_in_kernel=True, head_first=hf,
                    )
                torch.xpu.synchronize()
                n_after = es._STAT["launches_native_by_stem"].get(STEM, 0)
                self.assertGreater(n_after, n_before, "non-grad public fast path did not launch gdn_recurrent_f32 natively")
                self.assertEqual(o_on.dtype, dtype)
                tol = 5e-4 if dtype == torch.float32 else 3e-3
                torch.testing.assert_close(o_on, o_off, rtol=tol, atol=tol)
                torch.testing.assert_close(f_on, f_off, rtol=tol, atol=tol)

    def test_07_autograd_backward_and_cu_seqlens_stay_on_legacy(self):
        torch = self.torch
        b, t, h, k, v = 2, 70, 4, 16, 20
        q_c = torch.randn(b, t, h, k, device="xpu", requires_grad=True)
        k_c = torch.randn(b, t, h, k, device="xpu", requires_grad=True)
        v_c = (torch.randn(b, t, h, v, device="xpu") * 0.5).requires_grad_(True)
        g_c = (-torch.rand(b, t, h, device="xpu") * 0.3).requires_grad_(True)
        beta_c = torch.sigmoid(torch.randn(b, t, h, device="xpu")).requires_grad_(True)
        s0_c = (torch.randn(b, h, k, v, device="xpu") * 0.2).requires_grad_(True)
        go = torch.randn(b, t, h, v, device="xpu")
        gfs = torch.randn(b, h, k, v, device="xpu")
        scale = k ** -0.5

        def run_grad():
            for x in (q_c, k_c, v_c, g_c, beta_c, s0_c):
                if x.grad is not None:
                    x.grad.zero_()
            o, fs = ssm_shim.fused_recurrent_gated_delta_rule(
                q_c, k_c, v_c, g_c, beta_c, scale=scale, initial_state=s0_c,
                output_final_state=True, use_qk_l2norm_in_kernel=True, head_first=False,
            )
            ((o * go).sum() + (fs * gfs).sum()).backward()
            return o, fs, tuple(x.grad.clone() for x in (q_c, k_c, v_c, g_c, beta_c, s0_c))

        n_before = es._STAT["launches_native_by_stem"].get(STEM, 0)
        with patch.object(es, "_ESIMD_GDN_ENABLED", False):
            res_off = run_grad()
        with patch.object(es, "_ESIMD_GDN_ENABLED", True):
            res_on = run_grad()
        torch.xpu.synchronize()
        self.assertEqual(es._STAT["launches_native_by_stem"].get(STEM, 0), n_before, "autograd path used inference kernel!")
        self.assertTrue(torch.equal(res_off[0], res_on[0]))
        for g_off, g_on in zip(res_off[2], res_on[2]):
            self.assertTrue(torch.equal(g_off, g_on), "backward gradient changed by ESIMD wiring!")

        # cu_seqlens varlen path also stays legacy
        cu = torch.tensor([0, 10, 25], dtype=torch.int32, device="xpu")
        qt = torch.randn(2, 15, h, k, device="xpu")
        kt = torch.randn(2, 15, h, k, device="xpu")
        vt = torch.randn(2, 15, h, v, device="xpu")
        gt = -torch.rand(2, 15, h, device="xpu") * 0.2
        bt = torch.rand(2, 15, h, device="xpu")
        n0 = es._STAT["launches_native_by_stem"].get(STEM, 0)
        oa, _ = ssm_shim.fused_recurrent_gated_delta_rule(qt, kt, vt, gt, bt, cu_seqlens=cu)
        ob, _ = ssm_shim.fused_recurrent_gated_delta_rule(qt, kt, vt, gt, bt, cu_seqlens=cu)
        torch.xpu.synchronize()
        self.assertEqual(es._STAT["launches_native_by_stem"].get(STEM, 0), n0)
        self.assertTrue(torch.allclose(oa, ob, atol=1e-5))

    def test_08_canonical_gdr_benchmark_shape_on_vs_off_same_session(self):
        torch = self.torch
        b, t, h, k, v = 2, 70, 4, 16, 20
        torch.manual_seed(0)
        q_bench = torch.randn(b, t, h, k, device="xpu")
        k_bench = torch.randn(b, t, h, k, device="xpu")
        v_bench = (torch.randn(b, t, h, v, device="xpu") * 0.5)
        g_bench = -torch.rand(b, t, h, device="xpu") * 0.3
        b_bench = torch.sigmoid(torch.randn(b, t, h, device="xpu"))
        scale = k ** -0.5

        def fn():
            return ssm_shim.fused_recurrent_gated_delta_rule(
                q_bench, k_bench, v_bench, g_bench, b_bench,
                scale=scale, use_qk_l2norm_in_kernel=True, head_first=False,
            )

        def bench(warmup=3, iters=10):
            for _ in range(warmup):
                fn()
            torch.xpu.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                fn()
            torch.xpu.synchronize()
            return (time.perf_counter() - t0) * 1000.0 / iters

        with patch.object(es, "_ESIMD_GDN_ENABLED", False):
            off_o, _ = fn()
            off_ms = sorted(bench() for _ in range(3))[1]
        with patch.object(es, "_ESIMD_GDN_ENABLED", True):
            on_o, _ = fn()
            on_ms = sorted(bench() for _ in range(5))[2]
        torch.xpu.synchronize()
        torch.testing.assert_close(on_o, off_o, rtol=5e-4, atol=5e-4)
        print(f"\nGDN canonical-shape ssm benchmark: OFF={off_ms:.3f} ms ON={on_ms:.3f} ms speedup={off_ms / on_ms:.2f}x", flush=True)
        self.assertLess(on_ms, off_ms * 0.5, f"ON ({on_ms}) not faster than OFF ({off_ms})")

    def test_09_alternating_shapes_handles_stay_correct(self):
        torch = self.torch
        specs = [
            (5, 7, 13, 16, 20), (1, 1, 1, 64, 64), (2, 3, 65, 17, 33),
            (4, 2, 64, 32, 32), (1, 8, 9, 7, 11),
        ]
        cached = []
        for i, (b, h, t, k, v) in enumerate(specs):
            (qh, kh, vh, gh, bh), h0 = self._prep_fp32(b=b, h=h, t=t, k=k, v=v, scale=(k ** -0.5), seed=600 + i)
            ro, rs = self._torch_ref(qh, kh, vh, gh, bh, h0=h0, store_hf=True)
            cached.append((qh, kh, vh, gh, bh, h0, ro, rs))
        for it in range(20):
            qh, kh, vh, gh, bh, h0, ro, rs = cached[it % len(cached)]
            pair = es.try_gdn_recurrent_f32(qh, kh, vh, gh, bh, initial_state=h0, output_final_state=True)
            self.assertIsNotNone(pair)
            torch.xpu.synchronize()
            torch.testing.assert_close(pair[0], ro, rtol=2e-4, atol=2e-5)
            torch.testing.assert_close(pair[1], rs, rtol=2e-4, atol=2e-5)

    def test_10_l0_replay_session_with_gdn_nodes(self):
        torch = self.torch
        lr = _load("_gdn_prod_l0_replay", ROOT / "python/cuda_a770/l0_replay.py")
        sess = lr.L0ReplaySession.create(lib=self.lib, esimd_mod=es)
        self.assertIsNotNone(sess)
        self.addCleanup(sess.close)

        nodes = []
        refs = []
        ptr_keep = []
        for j in range(3):
            (qh, kh, vh, gh, bh), h0 = self._prep_fp32(b=1, h=2, t=11 + j, k=16, v=20, scale=0.2, seed=700 + j)
            out = torch.empty_like(vh)
            hf = torch.empty_like(h0)
            ptr_keep.extend([qh, kh, vh, gh, bh, h0, out, hf])
            vals = (
                int(qh.data_ptr()), int(kh.data_ptr()), int(vh.data_ptr()), int(gh.data_ptr()), int(bh.data_ptr()),
                int(h0.data_ptr()), int(out.data_ptr()), int(hf.data_ptr()),
                int(qh.shape[2]), int(qh.shape[3]), int(vh.shape[3]), 3,
            )
            nodes.append((STEM, 1 * 2, vals))
            refs.append((out, hf, self._torch_ref(qh, kh, vh, gh, bh, h0=h0, store_hf=True)))
        g = sess.create_graph(nodes)
        self.assertIsNotNone(g)
        self.addCleanup(g.close)
        self.assertTrue(g.run(nodes=None))
        torch.xpu.synchronize()
        for out, hf, (ro, rs) in refs:
            torch.testing.assert_close(out, ro, rtol=2e-4, atol=2e-5)
            torch.testing.assert_close(hf, rs, rtol=2e-4, atol=2e-5)

    def test_11_zero_internal_exceptions_positive_paths(self):
        (qh, kh, vh, gh, bh), h0 = self._prep_fp32(b=2, h=2, t=32, k=16, v=20, seed=801)
        exc0 = int(es._STAT["internal_exceptions"])
        for mode in (True, True, False, True):
            with patch.object(es, "_ESIMD_GDN_ENABLED", True), patch.object(es, "_NATIVE_ALLOWED_CACHE", mode):
                pair = es.try_gdn_recurrent_f32(qh, kh, vh, gh, bh, initial_state=h0, output_final_state=True)
                self.assertIsNotNone(pair)
        self.torch.xpu.synchronize()
        self.assertEqual(int(es._STAT["internal_exceptions"]), exc0)


if __name__ == "__main__":
    unittest.main()
