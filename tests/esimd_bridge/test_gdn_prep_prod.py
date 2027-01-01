"""Production A770 tests for promoted gdn_prep_bthd_f32 ESIMD kernel (44 stems) and public GDN wiring.

Run under gpu_lock.py with xpu-daily Python from worktree root:
  python -B -X utf8 -m unittest discover -s tests/esimd_bridge -p "test_gdn_prep_prod.py" -v

All tests require real A770 execution: 0 SKIP, spill=0, 3 launch modes parity, flags 0..3 (L2 x layout),
initial/final state combinations, GQA, odd tails, fallback torch.equal with OFF, zero internal exceptions,
ABBA 21-cycle benchmark gate and large-shape report.
"""
from __future__ import annotations

import ctypes as C
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import statistics
import time
import unittest
from unittest.mock import patch

ROOT = Path(r"G:\xluda-esimd\worktrees\INTEG")
if not (ROOT / "src" / "esimd_kernels").is_dir():
    ROOT = Path(__file__).resolve().parents[2]
KERNEL_DIR = ROOT / "python/cuda_a770/kernels_dg2"
SHIMS = ROOT / "python/cuda_a770/shims"

os.environ["CUDA_A770_DISABLE"] = "1"
os.environ.setdefault("CUDA_A770_LAYERB_L0_DLL", r"C:\Users\swh\AppData\Local\cuda-a770\bin\cuda_a770_layerb_l0.dll")
os.environ["CUDA_A770_ESIMD_NATIVE_LAUNCH"] = "1"
os.environ["CUDA_A770_ESIMD_KERNEL_DIR"] = str(KERNEL_DIR)

import sys
import torch  # noqa: E402
for _k in list(sys.modules):
    if _k == "cuda_a770" or _k.startswith("cuda_a770."):
        del sys.modules[_k]
sys.path.insert(0, str(ROOT / "python"))

from cuda_a770.shims import esimd_l0 as es  # noqa: E402
from cuda_a770.shims import ssm_shim  # noqa: E402

PREP = "gdn_prep_bthd_f32"
GDN = "gdn_recurrent_f32"
SIG_EXPECT = "p" * 10 + "i" * 7 + "fi"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class GdnPrepProdTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.torch = torch
        torch.manual_seed(20270103)
        torch.xpu.init()
        cls.lib = es._native_lib()
        assert cls.lib is not None, "native layerb_l0 DLL unavailable"

    def setUp(self):
        self.exc0 = int(es._STAT["internal_exceptions"])

    def tearDown(self):
        self.assertEqual(int(es._STAT["internal_exceptions"]), self.exc0, "internal_exceptions must not increase")

    def _mk_inputs(self, B=2, T=70, Hq=4, Hv=4, Hg=4, K=16, V=20, dtype=None, head_first=False, seed=1):
        torch = self.torch
        if dtype is None:
            dtype = torch.float32
        g = torch.Generator(device="cpu").manual_seed(seed)
        q = torch.randn((B, T, Hq, K), generator=g, dtype=torch.float32) * 0.7
        k = torch.randn((B, T, Hq, K), generator=g, dtype=torch.float32) * 0.7
        v = torch.randn((B, T, Hv, V), generator=g, dtype=torch.float32) * 0.5
        gg = (-torch.rand((B, T, Hg), generator=g) * 0.3).float()
        beta = torch.sigmoid(torch.randn((B, T, Hg), generator=g)).float()
        if head_first:
            q, k, v = q.transpose(1, 2).contiguous(), k.transpose(1, 2).contiguous(), v.transpose(1, 2).contiguous()
            gg, beta = gg.transpose(1, 2).contiguous(), beta.transpose(1, 2).contiguous()
        q, k, v, gg, beta = (t.to(dtype).xpu().contiguous() for t in (q, k, v, gg, beta))
        return q, k, v, gg, beta

    def _ref_prep(self, q, k, v, g, beta, scale, l2, hf):
        return self.ssm_prep(q, k, v, g, beta, scale, l2, hf)

    def ssm_prep(self, *args):
        return ssm_shim._gdr_prep_inputs(*args)

    def _launch_counter(self, stem=None):
        if stem is None:
            return (sum(es._STAT["launches_native_by_stem"].values()), sum(es._STAT["launches_python_by_stem"].values()))
        return es._STAT["launches_native_by_stem"].get(stem, 0) + es._STAT["launches_python_by_stem"].get(stem, 0)

    def test_01_specs_manifest_sha_and_audit_44(self):
        self.assertEqual(len(es._KERNEL_SPECS), 44)
        sp = es._KERNEL_SPECS[PREP]
        self.assertEqual(sp.bx, 32)
        self.assertEqual(sp.sig, SIG_EXPECT)
        self.assertEqual(len(sp.sig), 19)
        mf = json.loads((KERNEL_DIR / "manifest.json").read_text(encoding="utf-8"))
        files = sorted(p.stem for p in KERNEL_DIR.glob("*.zebin"))
        self.assertEqual(len(files), 44)
        self.assertEqual(sorted(k[:-6] for k in mf["kernels"]), files)
        self.assertEqual(sorted(es._KERNEL_SPECS), files)
        raw = (KERNEL_DIR / f"{PREP}.zebin").read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), mf["kernels"][f"{PREP}.zebin"]["sha256"])
        self.assertEqual(mf["kernels"][f"{PREP}.zebin"]["num_args"], 19)
        audit = _load("_gdn_prep_prod_audit", ROOT / "scripts/audit_esimd_manifest.py")
        rep = audit.audit_kernel_dir(KERNEL_DIR, SHIMS / "esimd_l0.py")
        self.assertTrue(rep["ok"], rep["issues"])
        self.assertEqual((rep["zebin_count"], rep["manifest_count"], rep["registered_count"], rep["unregistered_count"]), (44, 44, 44, 0))

    def test_02_native_handle_spill0_slm_num_args(self):
        q, k, v, g, beta = self._mk_inputs()
        with patch.object(es, "_NATIVE_ALLOWED_CACHE", True):
            out = es.try_gdn_prep_bthd_f32(q, k, v, g, beta, 16 ** -0.5, True, False)
            self.assertIsNotNone(out)
            self.torch.xpu.synchronize()
            self.assertIn(PREP, es._NATIVE_HANDLES)
            nk = es._NATIVE_HANDLES[PREP]
            local, priv, spill = C.c_uint32(), C.c_uint32(), C.c_uint32()
            self.lib.a770_lb_kernel_properties(C.c_void_p(int(nk.h)), C.byref(local), C.byref(priv), C.byref(spill))
            self.assertEqual(spill.value, 0, f"spill_mem={spill.value}")
            self.assertEqual(self.lib.a770_lb_num_args(C.c_void_p(int(nk.h))), 19)
            self.assertGreaterEqual(local.value, 256)
            self.assertLessEqual(local.value, 4096)

    def test_03_three_launch_modes_parity(self):
        torch = self.torch
        shapes = [(2, 70, 4, 4, 4, 16, 20), (1, 23, 3, 6, 6, 17, 31), (2, 15, 2, 4, 2, 33, 65 - 1)]
        for idx, (b, t, hq, hv, hg, kd, vd) in enumerate(shapes):
            for hf in (False, True):
                q, k, v, g, beta = self._mk_inputs(b, t, hq, hv, hg, kd, vd, head_first=hf, seed=100 + idx)
                ref = self._ref_prep(q, k, v, g, beta, None, True, hf)
                # Mode 1 native default
                with patch.object(es, "_NATIVE_ALLOWED_CACHE", True):
                    n0 = es._STAT["launches_native_by_stem"].get(PREP, 0)
                    got = es.try_gdn_prep_bthd_f32(q, k, v, g, beta, None, True, hf)
                    self.assertIsNotNone(got)
                    torch.xpu.synchronize()
                    self.assertEqual(es._STAT["launches_native_by_stem"].get(PREP, 0) - n0, 1)
                for g_, r_ in zip(got, ref[:5]):
                    torch.testing.assert_close(g_, r_, rtol=2e-4, atol=2e-5)
                # Mode 2 forced Python L0
                with patch.object(es, "_NATIVE_ALLOWED_CACHE", False):
                    p0 = es._STAT["launches_python_by_stem"].get(PREP, 0)
                    got_py = es.try_gdn_prep_bthd_f32(q, k, v, g, beta, None, True, hf)
                    self.assertIsNotNone(got_py)
                    torch.xpu.synchronize()
                    self.assertEqual(es._STAT["launches_python_by_stem"].get(PREP, 0) - p0, 1)
                for g_, r_ in zip(got_py, ref[:5]):
                    torch.testing.assert_close(g_, r_, rtol=2e-4, atol=2e-5)
                # Mode 3 non-default stream full public chain
                s = torch.xpu.Stream()
                ref_pub = ssm_shim.fused_recurrent_gated_delta_rule(q, k, v, g, beta, use_qk_l2norm_in_kernel=True, head_first=hf)
                with torch.xpu.stream(s), patch.object(es, "_NATIVE_ALLOWED_CACHE", True):
                    out_s, fs_s = ssm_shim.fused_recurrent_gated_delta_rule(q, k, v, g, beta, use_qk_l2norm_in_kernel=True, head_first=hf)
                    s.synchronize()
                torch.testing.assert_close(out_s, ref_pub[0], rtol=5e-4, atol=5e-4)

    def test_04_flags_0_to_3_l2_and_layout_matrix(self):
        for l2 in (False, True):
            for hf in (False, True):
                with self.subTest(l2=l2, head_first=hf):
                    q, k, v, g, beta = self._mk_inputs(2, 19, 4, 8, 4, 24, 20, head_first=hf, seed=301)
                    ref = self._ref_prep(q, k, v, g, beta, 0.33, l2, hf)
                    got = es.try_gdn_prep_bthd_f32(q, k, v, g, beta, 0.33, l2, hf)
                    self.assertIsNotNone(got)
                    self.torch.xpu.synchronize()
                    for g_, r_ in zip(got, ref[:5]):
                        torch.testing.assert_close(g_, r_, rtol=2e-4, atol=2e-5)
                    o_on, f_on = ssm_shim.fused_recurrent_gated_delta_rule(
                        q, k, v, g, beta, scale=0.33, output_final_state=True, use_qk_l2norm_in_kernel=l2, head_first=hf,
                    )
                    with patch.object(es, "_ESIMD_GDN_PREP_ENABLED", False):
                        o_off, f_off = ssm_shim.fused_recurrent_gated_delta_rule(
                            q, k, v, g, beta, scale=0.33, output_final_state=True, use_qk_l2norm_in_kernel=l2, head_first=hf,
                        )
                    torch.testing.assert_close(o_on, o_off, rtol=5e-4, atol=5e-4)
                    torch.testing.assert_close(f_on, f_off, rtol=5e-4, atol=5e-4)

    def test_05_gqa_4d_gates_and_kv_extremes(self):
        for hq, hv, hg in ((1, 4, 1), (2, 4, 4), (2, 8, 2), (4, 8, 8), (3, 6, 3)):
            for kd, vd in ((1, 1), (7, 5), (16, 64), (64, 16), (63, 63), (64, 64)):
                q, k, v, g, beta = self._mk_inputs(1, 11, hq, hv, hg, kd, vd, seed=400)
                for four_d in (False, True):
                    gg = g.unsqueeze(-1).contiguous() if four_d else g
                    bb = beta.unsqueeze(-1).contiguous() if four_d else beta
                    ref = self._ref_prep(q, k, v, gg, bb, None, True, False)
                    got = es.try_gdn_prep_bthd_f32(q, k, v, gg, bb, None, True, False)
                    self.assertIsNotNone(got, (hq, hv, hg, kd, vd, four_d))
                    self.torch.xpu.synchronize()
                    for g_, r_ in zip(got, ref[:5]):
                        torch.testing.assert_close(g_, r_, rtol=2e-4, atol=2e-5)

    def test_06_initial_state_and_final_state_and_cpu_h0(self):
        q, k, v, g, beta = self._mk_inputs(2, 29, 4, 4, 4, 16, 20, seed=501)
        h0_xpu = (torch.randn((2, 4, 16, 20), device="xpu") * 0.1).contiguous()
        h0_cpu = h0_xpu.cpu()
        for name, h0 in (("none", None), ("xpu", h0_xpu), ("cpu", h0_cpu), ("wrong_shape", torch.ones((1, 4, 16, 20), device="xpu"))):
            for store_hf in (False, True):
                with patch.object(es, "_ESIMD_GDN_PREP_ENABLED", True):
                    o_on, f_on = ssm_shim.fused_recurrent_gated_delta_rule(
                        q, k, v, g, beta, initial_state=h0, output_final_state=store_hf, use_qk_l2norm_in_kernel=True, head_first=False,
                    )
                with patch.object(es, "_ESIMD_GDN_PREP_ENABLED", False):
                    o_old, f_old = ssm_shim.fused_recurrent_gated_delta_rule(
                        q, k, v, g, beta, initial_state=h0, output_final_state=store_hf, use_qk_l2norm_in_kernel=True, head_first=False,
                    )
                torch.testing.assert_close(o_on, o_old, rtol=5e-4, atol=5e-4)
                self.assertEqual(f_on is not None, store_hf)
                if store_hf:
                    torch.testing.assert_close(f_on, f_old, rtol=5e-4, atol=5e-4)

    def test_07_fallbacks_bit_identical_to_off_and_zero_prep_launches(self):
        torch = self.torch
        q, k, v, g, beta = self._mk_inputs(2, 21, 4, 4, 4, 16, 20, seed=601)
        s0 = torch.randn((2, 4, 16, 20), device="xpu")

        def total_launches():
            return self._launch_counter()

        # 1. Master switch OFF: torch.equal vs itself and 0 prep launches
        p0 = self._launch_counter(PREP)
        with patch.object(es, "_ESIMD_GDN_ENABLED", False):
            o_master_off, f_master_off = ssm_shim.fused_recurrent_gated_delta_rule(q, k, v, g, beta, output_final_state=True, use_qk_l2norm_in_kernel=True)
        with patch.object(es, "_ESIMD_GDN_ENABLED", False), patch.object(es, "_ESIMD_GDN_PREP_ENABLED", False):
            o_master_off2, f_master_off2 = ssm_shim.fused_recurrent_gated_delta_rule(q, k, v, g, beta, output_final_state=True, use_qk_l2norm_in_kernel=True)
        torch.xpu.synchronize()
        self.assertTrue(torch.equal(o_master_off, o_master_off2))
        self.assertEqual(self._launch_counter(PREP), p0, "PREP launched while master GDN disabled")

        # 2. Non-contiguous inputs -> fallback to old prep (prep counter delta 0)
        q_nc = torch.randn((2, 42, 4, 16), device="xpu")[:, ::2].contiguous().transpose(1, 2).transpose(1, 2)[:, ::2]
        self.assertFalse(q_nc.is_contiguous())
        p0 = self._launch_counter(PREP)
        o_a = ssm_shim.fused_recurrent_gated_delta_rule(q_nc, k, v, g, beta, use_qk_l2norm_in_kernel=True)[0]
        with patch.object(es, "_ESIMD_GDN_PREP_ENABLED", False):
            o_b = ssm_shim.fused_recurrent_gated_delta_rule(q_nc, k, v, g, beta, use_qk_l2norm_in_kernel=True)[0]
        torch.xpu.synchronize()
        self.assertTrue(torch.equal(o_a, o_b), "non-contiguous fallback must be bit-identical to PREP OFF")
        self.assertEqual(self._launch_counter(PREP), p0)

        # 3. Neg view (is_neg=True, is_contiguous=True) -> rejected by prep wrapper, torch.equal to PREP OFF
        q_neg = torch._neg_view(q)
        self.assertTrue(q_neg.is_neg())
        self.assertTrue(q_neg.is_contiguous())
        p0 = self._launch_counter(PREP)
        self.assertIsNone(es.try_gdn_prep_bthd_f32(q_neg, k, v, g, beta, None, True, False))
        o_neg_a = ssm_shim.fused_recurrent_gated_delta_rule(q_neg, k, v, g, beta, use_qk_l2norm_in_kernel=True)[0]
        with patch.object(es, "_ESIMD_GDN_PREP_ENABLED", False):
            o_neg_b = ssm_shim.fused_recurrent_gated_delta_rule(q_neg, k, v, g, beta, use_qk_l2norm_in_kernel=True)[0]
        torch.xpu.synchronize()
        self.assertTrue(torch.equal(o_neg_a, o_neg_b), "is_neg fallback must be bit-identical to PREP OFF")
        self.assertEqual(self._launch_counter(PREP), p0)

        # 4. K=65 out of range and T=0 -> prep 0 launches and exact OFF parity
        q65 = torch.randn((2, 21, 4, 65), device="xpu")
        k65 = torch.randn((2, 21, 4, 65), device="xpu")
        p0 = self._launch_counter(PREP)
        o65a = ssm_shim.fused_recurrent_gated_delta_rule(q65, k65, v, g, beta)[0]
        with patch.object(es, "_ESIMD_GDN_ENABLED", False):
            o65b = ssm_shim.fused_recurrent_gated_delta_rule(q65, k65, v, g, beta)[0]
        torch.xpu.synchronize()
        self.assertTrue(torch.equal(o65a, o65b))
        self.assertEqual(self._launch_counter(PREP), p0)

        q_t0 = torch.randn((2, 0, 4, 16), device="xpu")
        k_t0 = torch.randn((2, 0, 4, 16), device="xpu")
        v_t0 = torch.randn((2, 0, 4, 20), device="xpu")
        g_t0 = torch.randn((2, 0, 4), device="xpu")
        b_t0 = torch.randn((2, 0, 4), device="xpu")
        o_t0a, f_t0a = ssm_shim.fused_recurrent_gated_delta_rule(q_t0, k_t0, v_t0, g_t0, b_t0, output_final_state=True)
        with patch.object(es, "_ESIMD_GDN_ENABLED", False):
            o_t0b, f_t0b = ssm_shim.fused_recurrent_gated_delta_rule(q_t0, k_t0, v_t0, g_t0, b_t0, output_final_state=True)
        self.assertTrue(torch.equal(o_t0a, o_t0b))
        self.assertTrue(torch.equal(f_t0a, f_t0b))

        # 5. cu_seqlens varlen: zero prep launches and torch.equal to OFF including gradients
        cu = torch.tensor([0, 7, 21], dtype=torch.int32, device="xpu")
        p0 = self._launch_counter(PREP)
        g_before = self._launch_counter(GDN)
        oa = ssm_shim.fused_recurrent_gated_delta_rule(q, k, v, g, beta, cu_seqlens=cu, use_qk_l2norm_in_kernel=True)[0]
        with patch.object(es, "_ESIMD_GDN_ENABLED", False):
            ob = ssm_shim.fused_recurrent_gated_delta_rule(q, k, v, g, beta, cu_seqlens=cu, use_qk_l2norm_in_kernel=True)[0]
        torch.xpu.synchronize()
        self.assertTrue(torch.equal(oa, ob), "varlen must be torch.equal to GDN OFF")
        self.assertEqual(self._launch_counter(PREP), p0)
        self.assertEqual(self._launch_counter(GDN), g_before, "varlen must not launch GDN ESIMD kernels")

        # 6. Autograd: zero ESIMD launches (both prep and recurrence) and torch.equal outputs & all grads vs OFF
        qg = q.clone().requires_grad_(True)
        kg = k.clone().requires_grad_(True)
        vg = v.clone().requires_grad_(True)
        gg = g.clone().requires_grad_(True)
        bg = beta.clone().requires_grad_(True)
        s0g = s0.clone().requires_grad_(True)
        inputs_grad = (qg, kg, vg, gg, bg, s0g)
        go = torch.randn((2, 21, 4, 20), device="xpu")
        gfs = torch.randn((2, 4, 16, 20), device="xpu")

        def run_grad():
            for t in inputs_grad:
                t.grad = None
            o, fs = ssm_shim.fused_recurrent_gated_delta_rule(
                qg, kg, vg, gg, bg, initial_state=s0g, output_final_state=True, use_qk_l2norm_in_kernel=True,
            )
            ((o * go).sum() + (fs * gfs).sum()).backward()
            return o, fs, [t.grad.clone() for t in inputs_grad]

        p0 = self._launch_counter(PREP)
        g0 = self._launch_counter(GDN)
        with patch.object(es, "_ESIMD_GDN_ENABLED", True), patch.object(es, "_ESIMD_GDN_PREP_ENABLED", True):
            res_on = run_grad()
        with patch.object(es, "_ESIMD_GDN_ENABLED", False):
            res_off = run_grad()
        torch.xpu.synchronize()
        self.assertEqual(self._launch_counter(PREP), p0)
        self.assertEqual(self._launch_counter(GDN), g0)
        self.assertTrue(torch.equal(res_on[0], res_off[0]))
        self.assertTrue(torch.equal(res_on[1], res_off[1]))
        for a_, b_ in zip(res_on[2], res_off[2]):
            self.assertTrue(torch.equal(a_, b_), "autograd gradient changed by ESIMD wiring")

    def test_08_prep_only_off_still_uses_esimd_recurrent(self):
        q, k, v, g, beta = self._mk_inputs(seed=701)
        with patch.object(es, "_ESIMD_GDN_ENABLED", True), patch.object(es, "_ESIMD_GDN_PREP_ENABLED", True):
            o_on, _ = ssm_shim.fused_recurrent_gated_delta_rule(q, k, v, g, beta, use_qk_l2norm_in_kernel=True)
        self.torch.xpu.synchronize()
        p_before = self._launch_counter(PREP)
        g_before = es._STAT["launches_native_by_stem"].get(GDN, 0)
        with patch.object(es, "_ESIMD_GDN_ENABLED", True), patch.object(es, "_ESIMD_GDN_PREP_ENABLED", False):
            o_poff, _ = ssm_shim.fused_recurrent_gated_delta_rule(q, k, v, g, beta, use_qk_l2norm_in_kernel=True)
        self.torch.xpu.synchronize()
        self.assertEqual(self._launch_counter(PREP), p_before, "PREP OFF must not launch prep kernel")
        self.assertGreater(es._STAT["launches_native_by_stem"].get(GDN, 0), g_before, "PREP OFF with GDN ON must still launch gdn_recurrent_f32")
        self.torch.testing.assert_close(o_on, o_poff, rtol=5e-4, atol=5e-4)

    def test_09_negative_guards_dtype_device_gqa_and_t0(self):
        q, k, v, g, beta = self._mk_inputs(seed=801)
        self.assertIsNone(es.try_gdn_prep_bthd_f32(q.half(), k, v, g, beta, None, True, False))
        self.assertIsNone(es.try_gdn_prep_bthd_f32(q.bfloat16(), k, v, g, beta, None, True, False))
        self.assertIsNone(es.try_gdn_prep_bthd_f32(q.cpu(), k, v, g, beta, None, True, False))
        self.assertIsNone(es.try_gdn_prep_bthd_f32(q, k, v.cpu(), g, beta, None, True, False))
        qg = q.clone().requires_grad_(True)
        self.assertIsNone(es.try_gdn_prep_bthd_f32(qg, k, v, g, beta, None, True, False))
        # Non-divisible GQA Hq=3, Hv=4 -> None cleanly (not exception)
        q3 = torch.randn((1, 5, 3, 16), device="xpu")
        k3 = torch.randn((1, 5, 3, 16), device="xpu")
        v4 = torch.randn((1, 5, 4, 20), device="xpu")
        g4 = torch.randn((1, 5, 4), device="xpu")
        self.assertIsNone(es.try_gdn_prep_bthd_f32(q3, k3, v4, g4, g4, None, True, False))
        # Scale invalid types (Tensor / string / NaN / bool) -> None without exceptions
        self.assertIsNone(es.try_gdn_prep_bthd_f32(q, k, v, g, beta, torch.tensor(0.25), True, False))
        self.assertIsNone(es.try_gdn_prep_bthd_f32(q, k, v, g, beta, "0.25", True, False))
        self.assertIsNone(es.try_gdn_prep_bthd_f32(q, k, v, g, beta, float("nan"), True, False))
        self.assertIsNone(es.try_gdn_prep_bthd_f32(q, k, v, g, beta, True, True, False))
        # Outputs contiguity and exact shapes
        out = es.try_gdn_prep_bthd_f32(q, k, v, g, beta, None, True, False)
        self.assertIsNotNone(out)
        shapes = [tuple(t.shape) for t in out]
        self.assertEqual(shapes, [(2, 4, 70, 16), (2, 4, 70, 16), (2, 4, 70, 20), (2, 4, 70), (2, 4, 70)])
        for t in out:
            self.assertTrue(t.is_contiguous() and t.dtype == self.torch.float32)

    def test_10_handle_reuse_alternating_shapes_200_launches(self):
        torch = self.torch
        cases = []
        for i, (b, t, h, kd, vd) in enumerate([(2, 17, 4, 16, 20), (1, 31, 8, 33, 64), (3, 9, 2, 64, 7), (2, 50, 4, 16, 20)]):
            q, k, v, g, beta = self._mk_inputs(b, t, h, h, h, kd, vd, head_first=(i % 2 == 1), seed=900 + i)
            ref = self._ref_prep(q, k, v, g, beta, None, True, i % 2 == 1)
            cases.append(((q, k, v, g, beta), i % 2 == 1, ref[:5]))
        for step in range(200):
            (q, k, v, g, beta), hf, ref5 = cases[step % len(cases)]
            got = es.try_gdn_prep_bthd_f32(q, k, v, g, beta, None, True, hf)
            self.assertIsNotNone(got)
            if step % 20 == 19:
                torch.xpu.synchronize()
                for g_, r_ in zip(got, ref5):
                    torch.testing.assert_close(g_, r_, rtol=2e-4, atol=2e-5)
        torch.xpu.synchronize()

    def test_11_canonical_abba_21_cycle_gate(self):
        torch = self.torch
        b, t, h, kdim, vdim = 2, 70, 4, 16, 20
        torch.manual_seed(2027)
        q = torch.randn((b, t, h, kdim), device="xpu")
        k = torch.randn((b, t, h, kdim), device="xpu")
        v = torch.randn((b, t, h, vdim), device="xpu") * 0.5
        g = -torch.rand((b, t, h), device="xpu") * 0.3
        beta = torch.sigmoid(torch.randn((b, t, h), device="xpu"))
        scale = kdim ** -0.5

        def call():
            return ssm_shim.fused_recurrent_gated_delta_rule(
                q, k, v, g, beta, scale=scale, use_qk_l2norm_in_kernel=True, head_first=False,
            )

        # Handle prewarm (both paths warm so handles compiled)
        for _ in range(5):
            with patch.object(es, "_ESIMD_GDN_ENABLED", True), patch.object(es, "_ESIMD_GDN_PREP_ENABLED", True):
                call()
        torch.xpu.synchronize()
        for _ in range(2):
            for mode in ("off", "on", "on", "off"):
                with patch.object(es, "_ESIMD_GDN_ENABLED", True), patch.object(es, "_ESIMD_GDN_PREP_ENABLED", mode == "on"):
                    for _ in range(5):
                        call()
        torch.xpu.synchronize()

        off_batches, on_batches, cycle_ratios = [], [], []
        wins = 0
        exc0 = int(es._STAT["internal_exceptions"])
        for c in range(21):
            on_means = []
            off_means = []
            for mode in ("off", "on", "on", "off"):
                with patch.object(es, "_ESIMD_GDN_ENABLED", True), patch.object(es, "_ESIMD_GDN_PREP_ENABLED", mode == "on"):
                    pn0 = es._STAT["launches_native_by_stem"].get(PREP, 0)
                    gn0 = es._STAT["launches_native_by_stem"].get(GDN, 0)
                    torch.xpu.synchronize()
                    t0 = time.perf_counter()
                    for _ in range(10):
                        call()
                    torch.xpu.synchronize()
                    dt_ms = (time.perf_counter() - t0) * 1000.0 / 10.0
                    pn1 = es._STAT["launches_native_by_stem"].get(PREP, 0)
                    gn1 = es._STAT["launches_native_by_stem"].get(GDN, 0)
                self.assertEqual(gn1 - gn0, 10, "every 10-call batch must launch gdn_recurrent_f32 10 times natively")
                if mode == "on":
                    self.assertEqual(pn1 - pn0, 10, "ON batch must launch fused prep natively 10 times")
                    on_means.append(dt_ms)
                    on_batches.append(dt_ms)
                else:
                    self.assertEqual(pn1 - pn0, 0, "PREP OFF batch must launch prep kernel 0 times")
                    off_means.append(dt_ms)
                    off_batches.append(dt_ms)
            om = (off_means[0] + off_means[1]) / 2.0
            nm = (on_means[0] + on_means[1]) / 2.0
            cycle_ratios.append(om / nm)
            if nm < om:
                wins += 1
        self.assertEqual(int(es._STAT["internal_exceptions"]), exc0, "internal_exceptions grew during benchmark")

        overall_ratio = statistics.median(off_batches) / statistics.median(on_batches)
        paired_ratio = statistics.median(cycle_ratios)
        out_rec = {
            "overall_median_ratio": round(overall_ratio, 4),
            "paired_median_ratio": round(paired_ratio, 4),
            "wins_of_21_cycles": wins,
            "off_median_ms": round(statistics.median(off_batches), 4),
            "on_median_ms": round(statistics.median(on_batches), 4),
        }
        print(f"\n  [GDN ABBA 21-cycle canonical benchmark] {out_rec}", flush=True)
        outp = Path(r"G:\xluda-esimd\runs\gdn_promo\abba_benchmark_results.json")
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps(out_rec, indent=2), encoding="utf-8")

        self.assertGreaterEqual(overall_ratio, 1.5, f"overall ratio {overall_ratio:.3f} < 1.5")
        self.assertGreaterEqual(paired_ratio, 1.5, f"paired median ratio {paired_ratio:.3f} < 1.5")
        self.assertGreaterEqual(wins, 17, f"wins {wins}/21 < 17")

    def test_12_large_shape_report_only_and_parity(self):
        torch = self.torch
        b, t, h, kd, vd = 2, 128, 16, 64, 64
        q = torch.randn((b, t, h, kd), device="xpu")
        k = torch.randn((b, t, h, kd), device="xpu")
        v = torch.randn((b, t, h, vd), device="xpu") * 0.5
        g = -torch.rand((b, t, h), device="xpu") * 0.2
        beta = torch.sigmoid(torch.randn((b, t, h), device="xpu"))

        def call():
            return ssm_shim.fused_recurrent_gated_delta_rule(q, k, v, g, beta, use_qk_l2norm_in_kernel=True, head_first=False)[0]

        with patch.object(es, "_ESIMD_GDN_PREP_ENABLED", True):
            o_on = call()
            times_on = []
            for _ in range(5):
                torch.xpu.synchronize(); t0 = time.perf_counter(); call(); torch.xpu.synchronize()
                times_on.append((time.perf_counter() - t0) * 1000.0)
        with patch.object(es, "_ESIMD_GDN_PREP_ENABLED", False):
            o_old = call()
            times_off = []
            for _ in range(5):
                torch.xpu.synchronize(); t0 = time.perf_counter(); call(); torch.xpu.synchronize()
                times_off.append((time.perf_counter() - t0) * 1000.0)
        torch.testing.assert_close(o_on, o_old, rtol=5e-4, atol=5e-4)
        mo, mf = statistics.median(times_on), statistics.median(times_off)
        print(f"\n  [Large shape K=V=64 report-only] PREP ON={mo:.4f} ms PREP OFF(old prep)={mf:.4f} ms ratio={mf/mo:.3f}x (informational, no >=1.5 gate)", flush=True)
