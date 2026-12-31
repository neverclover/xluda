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
            self.assertLessEqual(sp.bx, 128, f"{stem} bx must be <= 128 on DG2 ESIMD")
            self.assertTrue(set(sp.sig) <= set("pif"), stem)
        self.assertEqual(len(mod._KERNEL_SPECS["paged_decode_f16_d128"].sig), 12)
        self.assertEqual(len(mod._KERNEL_SPECS["rope_packed_f16"].sig), 16)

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


if __name__ == "__main__":
    unittest.main()
