"""Unit and on-device tests for the Layer-B native L0 launcher and ESIMD hooks.

Pure unit tests run anywhere without a GPU or torch. Integration tests skip cleanly when
PyTorch XPU / the A770 native library is unavailable. On a shared host run GPU tests via:
  python gpu_lock.py -- python -m unittest tests.esimd_bridge.test_layerb_native_l0 -v
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
ESIMD_PY = ROOT / "python" / "cuda_a770" / "shims" / "esimd_l0.py"


def _load_esimd_module_no_torch():
    name = "esimd_l0_unit_standalone"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(ESIMD_PY))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class LayerBArchitecturePureTests(unittest.TestCase):
    def test_module_loads_without_torch(self):
        before = "torch" in sys.modules
        mod = _load_esimd_module_no_torch()
        if not before:
            self.assertNotIn("torch", sys.modules)
        self.assertTrue(hasattr(mod, "get_stats"))
        self.assertTrue(hasattr(mod, "try_apply_rope"))

    def test_kernel_specs_well_formed(self):
        mod = _load_esimd_module_no_torch()
        for stem, sp in mod._KERNEL_SPECS.items():
            self.assertEqual(sp.stem, stem)
            self.assertGreaterEqual(sp.bx, 1)
            self.assertLessEqual(sp.bx, 1024, f"{stem} bx must be in [1, 1024] for native L0 workgroups")
            self.assertTrue(set(sp.sig) <= set("pif"), stem)
        self.assertEqual(len(mod._KERNEL_SPECS["paged_decode_f16_d128"].sig), 12)
        self.assertEqual(len(mod._KERNEL_SPECS["rope_packed_f16"].sig), 16)
        self.assertEqual(len(mod._KERNEL_SPECS["kv_append_paged_f16"].sig), 21)

    def test_sha256_manifest_integrity_helper(self):
        import hashlib
        import json
        mod = _load_esimd_module_no_torch()
        blob = b"\x7fELF fake zebin payload"
        good = hashlib.sha256(blob).hexdigest()
        saved_mf = mod._MANIFEST
        try:
            mod._MANIFEST = {"kernels": {"x.zebin": {"sha256": good}}}
            self.assertTrue(mod._manifest_blob_sha_ok("x.zebin", blob))
            self.assertFalse(mod._manifest_blob_sha_ok("x.zebin", blob + b"tamper"))
            mod._MANIFEST = {"kernels": {}}
            self.assertTrue(mod._manifest_blob_sha_ok("unlisted.zebin", blob))
        finally:
            mod._MANIFEST = saved_mf


def _torch_xpu_available() -> bool:
    try:
        import torch
        return bool(torch.xpu.is_available())
    except Exception:
        return False


@unittest.skipUnless(_torch_xpu_available(), "PyTorch XPU not available in this interpreter")
class LayerBNativeOnDeviceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(ROOT / "python"))
        cls.torch = __import__("torch")
        from cuda_a770.shims import esimd_l0, flashinfer_shim
        cls.esimd = esimd_l0
        cls.fi = flashinfer_shim

    def test_native_fast_path_and_stats(self):
        if os.environ.get("CUDA_A770_ESIMD_NATIVE_LAUNCH", "1") == "0":
            self.skipTest("native launch disabled by env")
        st = self.esimd.get_stats()
        if not st["native_available"]:
            self.skipTest(f"native DLL not available: {st['native_lib_error']}")
        self.esimd.reset_stats()
        x = self.torch.randn(16, 128, device="xpu", dtype=self.torch.float16)
        w = self.torch.randn(128, device="xpu", dtype=self.torch.float16)
        y = self.fi.rmsnorm(x, w)
        self.torch.xpu.synchronize()
        st2 = self.esimd.get_stats()
        self.assertIsNotNone(y)
        self.assertEqual(st2["launches_python_total"], 0, st2)
        self.assertGreater(st2["launches_native_total"], 0, st2)
        self.assertEqual(st2["internal_exceptions"], 0, st2)

    def test_rope_native_vs_reference(self):
        import math
        q = self.torch.randn(11, 4, 64, device="xpu", dtype=self.torch.float16)
        k = self.torch.randn(11, 2, 64, device="xpu", dtype=self.torch.float16)
        indptr = self.torch.tensor([0, 5, 11], device="xpu", dtype=self.torch.int32)
        offsets = self.torch.tensor([2, 100], device="xpu", dtype=self.torch.int32)
        for interleave in (False, True):
            out = self.esimd.try_apply_rope(q, k, indptr, offsets, interleave=interleave, rope_scale=1.0, rope_theta=1e4)
            self.assertIsNotNone(out)
            qo, ko = out
            pos = self.torch.cat([self.torch.arange(5) + 2, self.torch.arange(6) + 100]).float()
            inv = 1.0 / (1e4 ** (self.torch.arange(0, 32, dtype=self.torch.float32) / 32.0))
            freqs = self.torch.outer(pos, inv)
            cos = self.torch.cos(freqs).unsqueeze(1)
            sin = self.torch.sin(freqs).unsqueeze(1)

            def ref(x):
                xr = x.cpu().float()
                r = 32
                if interleave:
                    x1, x2 = xr[..., 0::2], xr[..., 1::2]
                    return self.torch.stack((x1 * cos.cpu() - x2 * sin.cpu(), x1 * sin.cpu() + x2 * cos.cpu()), dim=-1).flatten(-2).to(self.torch.float16)
                x1, x2 = xr[..., :r], xr[..., r:]
                return self.torch.cat((x1 * cos.cpu() - x2 * sin.cpu(), x1 * sin.cpu() + x2 * cos.cpu()), dim=-1).to(self.torch.float16)

            self.assertLess((qo.cpu().float() - ref(q).float()).abs().max().item(), 5e-3)
            self.assertLess((ko.cpu().float() - ref(k).float()).abs().max().item(), 5e-3)

    def test_kv_append_paged_exact_and_fa_hook(self):
        from cuda_a770.shims import flash_attn_shim as fa_shim
        t = self.torch
        b, ps, hkv, d, sk_new = 4, 16, 2, 128, 2
        kc = t.zeros((256, ps, hkv, d), device="xpu", dtype=t.float16)
        vc = t.zeros_like(kc)
        kc0, vc0 = kc.clone(), vc.clone()
        bt = t.stack([t.randperm(128, device="xpu")[:20] for _ in range(b)]).to(t.int32)
        seqlens = t.tensor([13, 0, 37, 16], device="xpu", dtype=t.int32)
        kn = t.randn((b, sk_new, hkv, d), device="xpu", dtype=t.float16)
        vn = t.randn((b, sk_new, hkv, d), device="xpu", dtype=t.float16)
        self.esimd.reset_stats()
        seq_after = self.esimd.try_kv_append_paged(kc, vc, kn, vn, bt, seqlens, sk_new)
        self.assertIsNotNone(seq_after)
        t.xpu.synchronize()
        exp_k, exp_v = kc0.clone(), vc0.clone()
        for i, sl in enumerate(seqlens.tolist()):
            for s in range(sk_new):
                lp, off = divmod(sl + s, ps)
                phys = int(bt[i, lp].item())
                exp_k[phys, off] = kn[i, s]
                exp_v[phys, off] = vn[i, s]
        self.assertEqual((kc.float() - exp_k.float()).abs().max().item(), 0.0)
        self.assertEqual((vc.float() - exp_v.float()).abs().max().item(), 0.0)
        self.assertTrue((seq_after.cpu() == (seqlens.cpu() + sk_new)).all())
        st = self.esimd.get_stats()
        self.assertGreater(st["launches_native_by_stem"].get("kv_append_paged_f16", 0), 0)

        q = t.randn((b, 1, hkv * 2, d), device="xpu", dtype=t.float16)
        out = fa_shim.flash_attn_with_kvcache(
            q, kc, vc, k=kn[:, :1], v=vn[:, :1], cache_seqlens=seqlens, block_table=bt, causal=True
        )
        t.xpu.synchronize()
        self.assertEqual(tuple(out.shape), (b, 1, hkv * 2, d))
        self.assertTrue(t.isfinite(out.float()).all())

    def test_fi_paged_prefill_ragged_kv_batched_and_custom_mask(self):
        t = self.torch
        b, ps, hq, hkv, d = 4, 16, 16, 4, 128
        kc = t.randn((256, ps, hkv, d), device="xpu", dtype=t.float16)
        vc = t.randn((256, ps, hkv, d), device="xpu", dtype=t.float16)
        qls, kls = [8, 8, 8, 8], [37, 16, 64, 23]
        qo_l, kv_l, lpl_l, idx_l = [0], [0], [], []
        for ql, kl in zip(qls, kls):
            qo_l.append(qo_l[-1] + ql)
            npg = (kl + ps - 1) // ps
            kv_l.append(kv_l[-1] + npg)
            lpl_l.append(kl - (npg - 1) * ps)
            idx_l.extend(range(len(idx_l), len(idx_l) + npg))
        qo_ip = t.tensor(qo_l, device="xpu", dtype=t.long)
        kv_ip = t.tensor(kv_l, device="xpu", dtype=t.long)
        lpl = t.tensor(lpl_l, device="xpu", dtype=t.long)
        idx = t.tensor(idx_l, device="xpu", dtype=t.long)
        q_cat = t.randn((sum(qls), hq, d), device="xpu", dtype=t.float16)

        w = self.fi.BatchPrefillWithPagedKVCacheWrapper(None, kv_layout="NHD")
        w.plan(qo_ip, kv_ip, idx, lpl, hq, hkv, d, ps, causal=True)
        got = w.run(q_cat, (kc, vc))
        t.xpu.synchronize()
        ref_o = []
        for i in range(b):
            npg = kv_l[i + 1] - kv_l[i]
            pages = idx[kv_l[i] : kv_l[i] + npg]
            ki = kc[pages].reshape(-1, hkv, d)[: kls[i]]
            vi = vc[pages].reshape(-1, hkv, d)[: kls[i]]
            ref_o.append(self.fi.single_prefill_with_kv_cache(q_cat[qo_l[i] : qo_l[i + 1]], ki, vi, causal=True))
        ref = t.cat(ref_o, dim=0)
        self.assertLess((got.float() - ref.float()).abs().max().item(), 4e-3)

        cm = t.zeros((sum(qls), 64), dtype=t.bool, device="xpu")
        cm[:, :3] = True
        w.plan(qo_ip, kv_ip, idx, lpl, hq, hkv, d, ps, causal=False, custom_mask=cm)
        got_cm = w.run(q_cat, (kc, vc))
        t.xpu.synchronize()
        ref_cm = []
        for i in range(b):
            npg = kv_l[i + 1] - kv_l[i]
            pages = idx[kv_l[i] : kv_l[i] + npg]
            ki = kc[pages].reshape(-1, hkv, d)[: kls[i]]
            vi = vc[pages].reshape(-1, hkv, d)[: kls[i]]
            ref_cm.append(self.fi.single_prefill_with_kv_cache(
                q_cat[qo_l[i] : qo_l[i + 1]], ki, vi, causal=False, custom_mask=cm[qo_l[i] : qo_l[i + 1], : kls[i]]
            ))
        ref_c = t.cat(ref_cm, dim=0)
        self.assertLess((got_cm.float() - ref_c.float()).abs().max().item(), 4e-3)


if __name__ == "__main__":
    unittest.main()
