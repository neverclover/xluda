"""Production integration tests for XLUDA self-written opt BF16 GEMV & FP16 LayerNorm stems.

Covers 38-stem manifest/_KERNEL_SPECS consistency, whitelist envelopes, esimd_l0 try_*
routing + native counters + fallbacks + guards, FastDispatch default-off / opt-in flags,
multi-stream isolation, L0 command-list replay with new stems, Python L0 native-off path,
and torch.ops.xluda.* custom ops both FastDispatch tiers.

Run on A770 under gpu_lock.py with xpu-daily:
  python -B -m unittest discover -s tests/esimd_bridge -p "test_opt_gemv_ln_prod.py" -v
Expected: 14 tests OK, 0 SKIP.
"""

from __future__ import annotations

import ctypes as C
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SHIMS = ROOT / "python/cuda_a770/shims"
KERNEL_DIR = ROOT / "python/cuda_a770/kernels_dg2"
L0_REPLAY_PY = ROOT / "python/cuda_a770/l0_replay.py"

OPT_GEMV = "gemv_bf16_t2b_opt"
OPT_LN16 = "layernorm_f16_t2b_opt_bx16"
OPT_LN48 = "layernorm_f16_t2b_opt_bx48"


def _dll_candidates():
    return [
        Path(os.environ["CUDA_A770_LAYERB_L0_DLL"]) if os.environ.get("CUDA_A770_LAYERB_L0_DLL") else None,
        Path(r"C:\Users\swh\AppData\Local\cuda-a770\bin\cuda_a770_layerb_l0.dll"),
        Path(r"G:\cuda-a770-testbed\build\bin\Release\cuda_a770_layerb_l0.dll"),
        Path(r"G:\xluda-esimd\worktrees\INTEG\build\bin\Release\cuda_a770_layerb_l0.dll"),
        ROOT / "build/bin/Release/cuda_a770_layerb_l0.dll",
    ]


def _setup_env():
    if not os.environ.get("CUDA_A770_LAYERB_L0_DLL"):
        for c in _dll_candidates():
            if c is not None and c.is_file():
                os.environ["CUDA_A770_LAYERB_L0_DLL"] = str(c)
                break
    os.environ["CUDA_A770_ESIMD_KERNEL_DIR"] = str(KERNEL_DIR)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_setup_env()


def _child_python_l0():
    import torch
    es = _load("_opt_prod_child_es", SHIMS / "esimd_l0.py")
    torch.manual_seed(3)
    torch.xpu.init()
    assert not es._native_launch_allowed(), "child expected CUDA_A770_ESIMD_NATIVE_LAUNCH=0"

    w = (torch.randn(256, 4096) * 0.05).to(torch.bfloat16).xpu()
    x = (torch.randn(1, 4096) * 0.5).to(torch.bfloat16).xpu()
    y = torch.empty(1, 256, dtype=torch.bfloat16, device="xpu")
    assert es._launch(OPT_GEMV, (256 + 3) // 4, (w.data_ptr(), x.data_ptr(), y.data_ptr(), 256, 4096), w.data_ptr(), torch)
    torch.xpu.synchronize()
    ref_g = torch.nn.functional.linear(x.float(), w.float())
    rel_g = (y.float() - ref_g).norm().item() / ref_g.norm().item()
    assert rel_g < 0.004, f"py-L0 gemv rel {rel_g}"

    xl = torch.randn(8, 256, device="xpu", dtype=torch.float16)
    wl = torch.ones(256, device="xpu", dtype=torch.float16)
    bl = torch.zeros(256, device="xpu", dtype=torch.float16)
    yl = torch.empty_like(xl)
    assert es._launch(OPT_LN16, 8, (xl.data_ptr(), wl.data_ptr(), bl.data_ptr(), yl.data_ptr(), 256, 1e-5), xl.data_ptr(), torch)
    xl3 = torch.randn(4, 1536, device="xpu", dtype=torch.float16)
    wl3 = torch.ones(1536, device="xpu", dtype=torch.float16)
    bl3 = torch.zeros(1536, device="xpu", dtype=torch.float16)
    yl3 = torch.empty_like(xl3)
    assert es._launch(OPT_LN48, 4, (xl3.data_ptr(), wl3.data_ptr(), bl3.data_ptr(), yl3.data_ptr(), 1536, 1e-5), xl3.data_ptr(), torch)
    torch.xpu.synchronize()
    mae1 = (yl.float() - torch.nn.functional.layer_norm(xl.float(), (256,), None, None, 1e-5)).abs().max().item()
    mae3 = (yl3.float() - torch.nn.functional.layer_norm(xl3.float(), (1536,), None, None, 1e-5)).abs().max().item()
    assert mae1 < 6e-3 and mae3 < 6e-3, f"py-L0 LN mae {mae1} {mae3}"

    for stem in (OPT_GEMV, OPT_LN16, OPT_LN48):
        assert es._STAT["launches_python_by_stem"].get(stem, 0) >= 1, f"py stem counter {stem}"
        assert es._STAT["launches_native_by_stem"].get(stem, 0) == 0, f"unexpected native launch {stem}"
    print("CHILD_PYTHON_L0_OK")


def _child_ops():
    import torch
    import torch.nn.functional as F
    wt = Path(os.environ["OPT_PROD_EXPECT_ROOT"]).resolve()
    import cuda_a770.ops as ops_mod
    from cuda_a770.shims import esimd_l0 as es
    assert str(Path(ops_mod.__file__).resolve()).startswith(str(wt)), f"ops provenance {ops_mod.__file__}"
    assert str(Path(es.__file__).resolve()).startswith(str(wt)), f"es provenance {es.__file__}"

    torch.manual_seed(21)
    torch.xpu.init()
    n0 = es._STAT["launches_native_by_stem"].get(OPT_GEMV, 0)
    nl16_0 = es._STAT["launches_native_by_stem"].get(OPT_LN16, 0)

    xg = (torch.randn(1, 4096) * 0.5).to(torch.bfloat16).xpu()
    wg = (torch.randn(256, 4096) * 0.05).to(torch.bfloat16).xpu()
    yg = torch.ops.xluda.linear(xg, wg)
    xl = torch.randn(8, 256, device="xpu", dtype=torch.float16)
    wl = (torch.randn(256, device="xpu", dtype=torch.float16) * 0.2 + 1.0)
    bl = torch.randn(256, device="xpu", dtype=torch.float16) * 0.05
    yl = torch.ops.xluda.layernorm(xl, wl, bl, 1e-5)
    torch.xpu.synchronize()

    dg = es._STAT["launches_native_by_stem"].get(OPT_GEMV, 0) - n0
    dl = es._STAT["launches_native_by_stem"].get(OPT_LN16, 0) - nl16_0
    assert dg >= 1 and dl >= 1, f"custom op did not route to opt native stems: dg={dg} dl={dl} mode_fd={os.environ.get('CUDA_A770_OPS_FAST_DISPATCH')}"
    assert torch.isfinite(yg.float()).all() and torch.isfinite(yl.float()).all()
    rel_g = (yg.float() - F.linear(xg.float(), wg.float())).norm().item() / F.linear(xg.float(), wg.float()).norm().item()
    assert rel_g < 0.004, f"ops linear rel {rel_g}"
    torch.testing.assert_close(yl.float(), F.layer_norm(xl.float(), (256,), wl.float(), bl.float(), 1e-5), rtol=2e-3, atol=6e-3)
    print(f"CHILD_OPS_OK fd={os.environ.get('CUDA_A770_OPS_FAST_DISPATCH')} dg={dg} dl={dl}")


if __name__ == "__main__" and "--child-python-l0" in sys.argv:
    _child_python_l0()
    sys.exit(0)
if __name__ == "__main__" and "--child-ops" in sys.argv:
    _child_ops()
    sys.exit(0)


class OptGemvLnProductionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _setup_env()
        import torch
        import torch.nn.functional as F
        cls.torch = torch
        cls.F = F
        cls.es = _load("_opt_prod_es_l0", SHIMS / "esimd_l0.py")
        cls.fd = _load("_opt_prod_fast", SHIMS / "esimd_fastpath_lab.py")
        torch.manual_seed(1234)
        torch.xpu.init()

    def _launch_spy(self):
        es = self.es
        orig = es._launch
        calls = []

        def wrapped(stem, gx, vals, sample_ptr, torch_mod):
            ok = orig(stem, gx, vals, sample_ptr, torch_mod)
            calls.append((stem, gx, ok))
            return ok

        return calls, patch.object(es, "_launch", side_effect=wrapped)

    def test_01_specs_manifest_and_sha_38(self):
        es = self.es
        self.assertEqual(len(es._KERNEL_SPECS), 38)
        expected = {
            OPT_GEMV: (32, "pppii"),
            OPT_LN16: (16, "ppppif"),
            OPT_LN48: (48, "ppppif"),
        }
        for stem, (bx, sig) in expected.items():
            self.assertIn(stem, es._KERNEL_SPECS)
            spec = es._KERNEL_SPECS[stem]
            self.assertEqual(spec.stem, stem)
            self.assertEqual(spec.bx, bx)
            self.assertEqual(spec.sig, sig)
        manifest = json.loads((KERNEL_DIR / "manifest.json").read_text(encoding="utf-8"))
        files = sorted(p.stem for p in KERNEL_DIR.glob("*.zebin"))
        self.assertEqual(len(files), 38)
        self.assertEqual(sorted(k[:-6] for k in manifest["kernels"]), files)
        self.assertEqual(sorted(es._KERNEL_SPECS.keys()), files)
        for fname, info in manifest["kernels"].items():
            raw = (KERNEL_DIR / fname).read_bytes()
            self.assertEqual(hashlib.sha256(raw).hexdigest(), info["sha256"], fname)
            self.assertEqual(len(raw), info["bytes"], fname)
            spec = es._KERNEL_SPECS[fname[:-6]]
            self.assertEqual(info["num_args"], len(spec.sig), fname)
            self.assertTrue(info["entry_name"], fname)
        # Both LN bx buckets are fanouts of the same compiled image (distinct handle group sizes).
        self.assertEqual(
            manifest["kernels"][f"{OPT_LN16}.zebin"]["sha256"],
            manifest["kernels"][f"{OPT_LN48}.zebin"]["sha256"],
        )

    def test_02_manifest_auditor_clean_38(self):
        audit = _load("_opt_prod_audit", ROOT / "scripts/audit_esimd_manifest.py")
        report = audit.audit_kernel_dir(KERNEL_DIR, SHIMS / "esimd_l0.py")
        self.assertTrue(report["ok"], report["issues"])
        self.assertEqual(report["zebin_count"], 38)
        self.assertEqual(report["manifest_count"], 38)
        self.assertEqual(report["registered_count"], 38)
        self.assertEqual(report["unregistered_count"], 0)
        self.assertEqual(report["issues"], {k: [] for k in report["issues"]})

    def test_03_whitelist_cpu_boundaries(self):
        es = self.es
        # GEMV envelope
        self.assertTrue(es._gemv_bf16_opt_preferred(1, 1024))
        self.assertTrue(es._gemv_bf16_opt_preferred(512, 1024))
        self.assertFalse(es._gemv_bf16_opt_preferred(512, 1023))
        self.assertFalse(es._gemv_bf16_opt_preferred(512, 1056))  # K % 64 != 0
        self.assertTrue(es._gemv_bf16_opt_preferred(512, 16384))
        self.assertFalse(es._gemv_bf16_opt_preferred(512, 16448))  # > 16384
        self.assertFalse(es._gemv_bf16_opt_preferred(513, 2048))   # 512 < M <= 4096 requires K >= 4096
        self.assertTrue(es._gemv_bf16_opt_preferred(513, 4096))
        self.assertTrue(es._gemv_bf16_opt_preferred(4096, 8192))
        self.assertFalse(es._gemv_bf16_opt_preferred(4097, 8192))
        self.assertFalse(es._gemv_bf16_opt_preferred(0, 4096))
        self.assertFalse(es._gemv_bf16_opt_preferred(64, 0))
        # LN envelopes (exact stem match per box)
        self.assertEqual(es._layernorm_f16_opt_stem(64, 1), OPT_LN16)
        self.assertEqual(es._layernorm_f16_opt_stem(512, 16), OPT_LN16)
        self.assertIsNone(es._layernorm_f16_opt_stem(512, 17))
        self.assertIsNone(es._layernorm_f16_opt_stem(32, 4))       # below measured 64
        self.assertIsNone(es._layernorm_f16_opt_stem(544, 4))      # bx32 gap
        self.assertIsNone(es._layernorm_f16_opt_stem(1024, 4))     # bx32 gap (1024 excluded from L3)
        self.assertEqual(es._layernorm_f16_opt_stem(1056, 1), OPT_LN48)
        self.assertEqual(es._layernorm_f16_opt_stem(1536, 8), OPT_LN48)
        self.assertIsNone(es._layernorm_f16_opt_stem(1536, 9))
        self.assertIsNone(es._layernorm_f16_opt_stem(1568, 4))     # > 1536
        self.assertIsNone(es._layernorm_f16_opt_stem(1008, 4))     # 1008 % 32 = 16 != 0
        self.assertIsNone(es._layernorm_f16_opt_stem(256, 0))

    def test_04_gemv_opt_native_routing_and_accuracy(self):
        torch = self.torch
        es = self.es
        F = self.F
        for m, k in ((256, 4096), (512, 8192), (1024, 4096), (1, 16384), (384, 3072)):
            with self.subTest(m=m, k=k):
                w = (torch.randn(m, k) * 0.05).to(torch.bfloat16).xpu()
                x = (torch.randn(k) * 0.5).to(torch.bfloat16).xpu()  # 1-D input path
                calls, cm = self._launch_spy()
                n0 = es._STAT["launches_native_by_stem"].get(OPT_GEMV, 0)
                with cm:
                    y = es.try_gemv(w, x)
                self.assertIsNotNone(y)
                self.assertEqual(tuple(y.shape), (m,))
                stems = [c[0] for c in calls]
                self.assertIn(OPT_GEMV, stems, stems)
                self.assertNotIn("gemv_bf16_r1", stems)
                self.assertEqual(es._STAT["launches_native_by_stem"].get(OPT_GEMV, 0), n0 + 1)
                ref = F.linear(x.float().view(1, k), w.float()).view(m)
                rel = (y.float() - ref).norm().item() / max(1e-12, ref.norm().item())
                self.assertLess(rel, 0.004)
                # B=2 batch rows should not use opt stem
                calls2, cm2 = self._launch_spy()
                xb = (torch.randn(2, k) * 0.5).to(torch.bfloat16).xpu()
                with cm2:
                    yb = es.try_gemv(w, xb)
                self.assertIsNotNone(yb)
                self.assertNotIn(OPT_GEMV, [c[0] for c in calls2])
                self.assertIn("gemv_bf16_r2", [c[0] for c in calls2])

    def test_05_gemv_nonwhitelist_fallback_and_guards(self):
        torch = self.torch
        es = self.es
        for m, k in ((64, 512), (2048, 1024), (1024, 1008), (512, 16448)):
            with self.subTest(m=m, k=k):
                w = (torch.randn(m, k) * 0.05).to(torch.bfloat16).xpu()
                x = (torch.randn(1, k) * 0.5).to(torch.bfloat16).xpu()
                calls, cm = self._launch_spy()
                with cm:
                    y = es.try_gemv(w, x)
                self.assertIsNotNone(y)
                self.assertNotIn(OPT_GEMV, [c[0] for c in calls])
                self.assertIn("gemv_bf16_r1", [c[0] for c in calls])
                ref = torch.nn.functional.linear(x.float(), w.float())
                rel = (y.float() - ref).norm().item() / max(1e-12, ref.norm().item())
                self.assertLess(rel, 0.004)
        # Opt env flag patched off -> opt stem never called
        w = (torch.randn(256, 4096) * 0.05).to(torch.bfloat16).xpu()
        x = (torch.randn(1, 4096) * 0.5).to(torch.bfloat16).xpu()
        calls, cm = self._launch_spy()
        with patch.object(es, "_ESIMD_GEMV_OPT_ENABLED", False), cm:
            y = es.try_gemv(w, x)
        self.assertIsNotNone(y)
        self.assertNotIn(OPT_GEMV, [c[0] for c in calls])
        # Unaligned x slice (2-byte offset) -> guard returns None
        xu_base = torch.randn(4098, dtype=torch.bfloat16, device="xpu")
        xu = xu_base[1:1 + 4096]
        self.assertNotEqual(xu.data_ptr() % 16, 0)
        self.assertIsNone(es.try_gemv(w, xu))
        # Non-contiguous weight -> None
        wt_nc = w.t().contiguous().t()
        self.assertFalse(wt_nc.is_contiguous())
        self.assertIsNone(es.try_gemv(wt_nc, x))
        # CPU tensor -> None
        self.assertIsNone(es.try_gemv(w.cpu(), x.cpu()))

    def test_06_layernorm_opt_native_routing_and_accuracy(self):
        torch = self.torch
        es = self.es
        F = self.F
        for rows, cols, exp_stem in (
            (1, 64, OPT_LN16), (8, 256, OPT_LN16), (16, 512, OPT_LN16),
            (4, 1312, OPT_LN48), (8, 1536, OPT_LN48), (1, 1056, OPT_LN48),
        ):
            with self.subTest(rows=rows, cols=cols):
                x = torch.randn(rows, cols, dtype=torch.float32).to(torch.float16).xpu()
                w = (torch.randn(cols, dtype=torch.float32) * 0.2 + 1.0).to(torch.float16).xpu()
                b = (torch.randn(cols, dtype=torch.float32) * 0.05).to(torch.float16).xpu()
                calls, cm = self._launch_spy()
                n0 = es._STAT["launches_native_by_stem"].get(exp_stem, 0)
                with cm:
                    y = es.try_layernorm(x, w, b, 1e-5)
                self.assertIsNotNone(y)
                self.assertEqual([c[0] for c in calls], [exp_stem])
                self.assertEqual(es._STAT["launches_native_by_stem"].get(exp_stem, 0), n0 + 1)
                ref = F.layer_norm(x.float(), (cols,), w.float(), b.float(), 1e-5)
                torch.testing.assert_close(y.float(), ref, rtol=2e-3, atol=6e-3)

        # Constant rows (origin-centered moment invariant) and outlier magnitudes
        for cval in (0.37, 10.0, -2.5):
            for stem_test, cols, rows in ((OPT_LN16, 256, 5), (OPT_LN48, 1408, 3)):
                x = torch.full((rows, cols), cval, dtype=torch.float16, device="xpu")
                w = (torch.randn(cols, dtype=torch.float32) * 0.1 + 1.0).to(torch.float16).xpu()
                b = (torch.randn(cols, dtype=torch.float32) * 0.05).to(torch.float16).xpu()
                with patch.object(es, "_layernorm_f16_opt_stem", wraps=es._layernorm_f16_opt_stem):
                    y = es.try_layernorm(x, w, b, 1e-5)
                self.assertIsNotNone(y)
                ref = F.layer_norm(x.float(), (cols,), w.float(), b.float(), 1e-5)
                torch.testing.assert_close(y.float(), ref, rtol=2e-3, atol=6e-3)

    def test_07_layernorm_nonwhitelist_fallback_and_guards(self):
        torch = self.torch
        es = self.es
        for rows, cols in ((32, 256), (17, 512), (4, 1024), (4, 544), (9, 1536), (2, 2048)):
            with self.subTest(rows=rows, cols=cols):
                x = torch.randn(rows, cols, dtype=torch.float32).to(torch.float16).xpu()
                w = torch.ones(cols, dtype=torch.float16, device="xpu")
                b = torch.zeros(cols, dtype=torch.float16, device="xpu")
                calls, cm = self._launch_spy()
                with cm:
                    y = es.try_layernorm(x, w, b, 1e-5)
                self.assertIsNotNone(y)
                stems = [c[0] for c in calls]
                self.assertNotIn(OPT_LN16, stems)
                self.assertNotIn(OPT_LN48, stems)
                self.assertIn("layernorm_f16_wb", stems)
                ref = torch.nn.functional.layer_norm(x.float(), (cols,), None, None, 1e-5)
                torch.testing.assert_close(y.float(), ref, rtol=3e-3, atol=8e-3)

        # Non-multiple-of-32 but %8==0 cols (1008): must never touch opt stem
        x = torch.randn(4, 1008, device="xpu", dtype=torch.float16)
        w = torch.ones(1008, device="xpu", dtype=torch.float16)
        b = torch.zeros(1008, device="xpu", dtype=torch.float16)
        calls, cm = self._launch_spy()
        with cm:
            y = es.try_layernorm(x, w, b, 1e-5)
        self.assertIsNotNone(y)
        self.assertNotIn(OPT_LN16, [c[0] for c in calls])
        self.assertNotIn(OPT_LN48, [c[0] for c in calls])
        torch.testing.assert_close(y.float(), torch.nn.functional.layer_norm(x.float(), (1008,), None, None, 1e-5), rtol=3e-3, atol=8e-3)

        # Env switch off: opt disabled even for L1 box
        x1 = torch.randn(4, 256, device="xpu", dtype=torch.float16)
        w1 = torch.ones(256, device="xpu", dtype=torch.float16)
        b1 = torch.zeros(256, device="xpu", dtype=torch.float16)
        calls, cm = self._launch_spy()
        with patch.object(es, "_ESIMD_LN_OPT_ENABLED", False), cm:
            y1 = es.try_layernorm(x1, w1, b1, 1e-5)
        self.assertIsNotNone(y1)
        self.assertNotIn(OPT_LN16, [c[0] for c in calls])

        # Non-contiguous and unaligned weight -> returns None or safe fallback without opt stems
        x_nc = torch.randn(256, 4, device="xpu", dtype=torch.float16).t()
        self.assertIsNone(es.try_layernorm(x_nc, w1, b1, 1e-5))
        w_un = torch.ones(514, device="xpu", dtype=torch.float16)[1:257]
        self.assertNotEqual(w_un.data_ptr() % 16, 0)
        self.assertIsNone(es.try_layernorm(x1, w_un, b1, 1e-5))

    def test_08_fastdispatch_opt_flags_default_on_and_explicit_off(self):
        torch = self.torch
        es = self.es
        fd_mod = self.fd
        fast_default = fd_mod.FastDispatch(es)
        self.assertTrue(fast_default._ln_opt and fast_default._gemv_opt)
        fast_stock = fd_mod.FastDispatch(es, enable_ln_opt=False, enable_gemv_opt=False)
        self.assertFalse(fast_stock._ln_opt)
        self.assertFalse(fast_stock._gemv_opt)

        xg = (torch.randn(1, 4096) * 0.5).to(torch.bfloat16).xpu()
        wg = (torch.randn(256, 4096) * 0.05).to(torch.bfloat16).xpu()
        ys_stock = fast_stock.linear(xg, wg)
        self.assertIsNotNone(ys_stock)
        self.assertIn("gemv_bf16_r1", fast_stock._writers)
        self.assertNotIn(OPT_GEMV, fast_stock._writers)
        y0 = fast_default.linear(xg, wg)
        self.assertIsNotNone(y0)
        self.assertIn(OPT_GEMV, fast_default._writers)

        # Explicit opt-in instance routes to opt stems and caches separate writers
        fast_opt = fd_mod.FastDispatch(es, enable_ln_opt=True, enable_gemv_opt=True)
        self.assertTrue(fast_opt._ln_opt and fast_opt._gemv_opt)
        n0 = es._STAT["launches_native_by_stem"].get(OPT_GEMV, 0)
        nl0 = es._STAT["launches_native_by_stem"].get(OPT_LN16, 0)
        yg = fast_opt.linear(xg, wg)
        self.assertIsNotNone(yg)
        self.assertEqual(es._STAT["launches_native_by_stem"].get(OPT_GEMV, 0), n0 + 1)
        self.assertIn(OPT_GEMV, fast_opt._writers)

        xl1 = torch.randn(8, 256, device="xpu", dtype=torch.float16)
        xl2 = torch.randn(8, 256, device="xpu", dtype=torch.float16) * 2.0 + 0.5
        wl = torch.ones(256, device="xpu", dtype=torch.float16)
        bl = torch.zeros(256, device="xpu", dtype=torch.float16)
        yl1 = fast_opt.layernorm(xl1, wl, bl, 1e-5)
        yl2 = fast_opt.layernorm(xl2, wl, bl, 1e-5)
        self.assertIsNotNone(yl1)
        self.assertIsNotNone(yl2)
        self.assertNotEqual(yl1.data_ptr(), yl2.data_ptr())  # zero output storage caching
        self.assertEqual(es._STAT["launches_native_by_stem"].get(OPT_LN16, 0), nl0 + 2)
        torch.testing.assert_close(yl1.float(), torch.nn.functional.layer_norm(xl1.float(), (256,), None, None, 1e-5), rtol=2e-3, atol=6e-3)
        torch.testing.assert_close(yl2.float(), torch.nn.functional.layer_norm(xl2.float(), (256,), None, None, 1e-5), rtol=2e-3, atol=6e-3)
        # Non-whitelist GEMV still goes to r1 writer in opt-enabled FastDispatch
        xg_small = torch.randn(1, 512, dtype=torch.bfloat16, device="xpu")
        wg_small = torch.randn(256, 512, dtype=torch.bfloat16, device="xpu")
        ys = fast_opt.linear(xg_small, wg_small)
        self.assertIsNotNone(ys)
        self.assertIn("gemv_bf16_r1", fast_opt._writers)

    def test_09_fastdispatch_opt_multistream_isolation(self):
        torch = self.torch
        es = self.es
        fast_opt = self.fd.FastDispatch(es, enable_ln_opt=True, enable_gemv_opt=True)
        default_s = torch.xpu.current_stream()
        streams = [torch.xpu.Stream() for _ in range(4)]
        payloads = []
        for i, s in enumerate(streams):
            s.wait_stream(default_s)
            with torch.xpu.stream(s):
                xl = torch.randn(8, 256 + 0, device="xpu", dtype=torch.float16) * (1.0 + i)
                wl = torch.full((256,), 1.0, device="xpu", dtype=torch.float16)
                bl = torch.full((256,), float(i) * 0.01, device="xpu", dtype=torch.float16)
                yl = fast_opt.layernorm(xl, wl, bl, 1e-5)
                xg = (torch.randn(1, 4096) * 0.5).to(torch.bfloat16).xpu()
                wg = (torch.randn(128, 4096) * 0.05).to(torch.bfloat16).xpu()
                yg = fast_opt.linear(xg, wg)
                payloads.append((xl, wl, bl, yl, xg, wg, yg))
        for s in streams:
            s.synchronize()
        default_s.wait_stream(streams[-1])
        for s in streams:
            default_s.wait_stream(s)
        torch.xpu.synchronize()
        for i, (xl, wl, bl, yl, xg, wg, yg) in enumerate(payloads):
            self.assertIsNotNone(yl)
            self.assertIsNotNone(yg)
            torch.testing.assert_close(yl.float(), torch.nn.functional.layer_norm(xl.float(), (256,), wl.float(), bl.float(), 1e-5), rtol=2e-3, atol=6e-3)
            refg = torch.nn.functional.linear(xg.float(), wg.float())
            rel = (yg.float() - refg).norm().item() / max(1e-12, refg.norm().item())
            self.assertLess(rel, 0.004)

    def test_10_kernel_handle_properties_spill0_and_num_args(self):
        torch = self.torch
        es = self.es
        lib = es._native_lib()
        self.assertIsNotNone(lib, es._NATIVE_LIB_ERROR)
        xg = (torch.randn(256, 4096) * 0.05).to(torch.bfloat16).xpu()
        wv = (torch.randn(1, 4096) * 0.5).to(torch.bfloat16).xpu()
        self.assertIsNotNone(es.try_gemv(xg, wv))
        xl = torch.randn(8, 256, device="xpu", dtype=torch.float16)
        wl = torch.ones(256, device="xpu", dtype=torch.float16)
        bl = torch.zeros(256, device="xpu", dtype=torch.float16)
        self.assertIsNotNone(es.try_layernorm(xl, wl, bl, 1e-5))
        xl3 = torch.randn(4, 1536, device="xpu", dtype=torch.float16)
        wl3 = torch.ones(1536, device="xpu", dtype=torch.float16)
        bl3 = torch.zeros(1536, device="xpu", dtype=torch.float16)
        self.assertIsNotNone(es.try_layernorm(xl3, wl3, bl3, 1e-5))

        lib.a770_lb_kernel_properties.argtypes = [C.c_void_p, C.POINTER(C.c_uint32), C.POINTER(C.c_uint32), C.POINTER(C.c_uint32)]
        lib.a770_lb_kernel_properties.restype = C.c_uint64
        lib.a770_lb_num_args.argtypes = [C.c_void_p]
        lib.a770_lb_num_args.restype = C.c_uint32
        for stem in (OPT_GEMV, OPT_LN16, OPT_LN48):
            self.assertIn(stem, es._NATIVE_HANDLES, f"native handle missing for {stem} (native launch must succeed, not Python L0 fallback)")
            nk = es._NATIVE_HANDLES[stem]
            lm = C.c_uint32(0); pm = C.c_uint32(0); spm = C.c_uint32(0)
            n_args_prop = lib.a770_lb_kernel_properties(C.c_void_p(int(nk.h)), C.byref(lm), C.byref(pm), C.byref(spm))
            self.assertEqual(spm.value, 0, f"{stem} spill_mem={spm.value}")
            self.assertEqual(lib.a770_lb_num_args(C.c_void_p(int(nk.h))), len(es._KERNEL_SPECS[stem].sig))
            self.assertEqual(n_args_prop, len(es._KERNEL_SPECS[stem].sig))
            self.assertEqual(len(nk.refs), len(es._KERNEL_SPECS[stem].sig))

    def test_11_l0_replay_with_new_opt_stems(self):
        torch = self.torch
        es = self.es
        lr = _load("_opt_prod_l0_replay", L0_REPLAY_PY)
        sess = lr.L0ReplaySession.create(lib=es._native_lib(), esimd_mod=es)
        self.assertIsNotNone(sess)
        try:
            # Build 16 alternating nodes of opt LN (bx16) and opt GEMV on persistent tensors
            x = torch.randn(8, 256, device="xpu", dtype=torch.float16)
            wn = torch.ones(256, device="xpu", dtype=torch.float16)
            bn = torch.zeros(256, device="xpu", dtype=torch.float16)
            y_ln = [torch.empty_like(x) for _ in range(8)]
            wg = (torch.randn(256, 4096) * 0.05).to(torch.bfloat16).xpu()
            xg = (torch.randn(1, 4096) * 0.5).to(torch.bfloat16).xpu()
            y_gm = [torch.empty((1, 256), dtype=torch.bfloat16, device="xpu") for _ in range(8)]
            nodes = []
            direct_stems = []
            for i in range(8):
                nodes.append((OPT_LN16, 8, (x.data_ptr(), wn.data_ptr(), bn.data_ptr(), y_ln[i].data_ptr(), 256, 1e-5)))
                direct_stems.append(OPT_LN16)
                nodes.append((OPT_GEMV, 64, (wg.data_ptr(), xg.data_ptr(), y_gm[i].data_ptr(), 256, 4096)))
                direct_stems.append(OPT_GEMV)
            # Warm handles via direct _launch into separate reference buffers
            ref_ln = [torch.empty_like(x) for _ in range(8)]
            ref_gm = [torch.empty_like(y) for y in y_gm]
            for i in range(8):
                self.assertTrue(es._launch(OPT_LN16, 8, (x.data_ptr(), wn.data_ptr(), bn.data_ptr(), ref_ln[i].data_ptr(), 256, 1e-5), x.data_ptr(), torch))
                self.assertTrue(es._launch(OPT_GEMV, 64, (wg.data_ptr(), xg.data_ptr(), ref_gm[i].data_ptr(), 256, 4096), wg.data_ptr(), torch))
            torch.xpu.synchronize()
            g = sess.create_graph(nodes)
            self.assertIsNotNone(g)
            self.assertTrue(g.run())
            torch.xpu.synchronize()
            for i in range(8):
                self.assertTrue(torch.equal(y_ln[i], ref_ln[i]), f"LN node {i} replay != direct")
                self.assertTrue(torch.equal(y_gm[i], ref_gm[i]), f"GEMV node {i} replay != direct")
            g.close()
        finally:
            sess.close()

    def test_12_python_l0_child_path(self):
        env = dict(os.environ)
        env["CUDA_A770_ESIMD_NATIVE_LAUNCH"] = "0"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env.pop("PYTHONHOME", None)
        p = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--child-python-l0"], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180)
        self.assertEqual(p.returncode, 0, (p.stdout or "")[-600:] + "\n" + (p.stderr or "")[-1200:])
        self.assertIn("CHILD_PYTHON_L0_OK", p.stdout)

    def _run_ops_child(self, fd_flag: str):
        env = dict(os.environ)
        env["CUDA_A770_DISABLE"] = "1"
        env.pop("PYTHONHOME", None)
        env["PYTHONPATH"] = str(ROOT / "python")
        env["CUDA_A770_OPS_FAST_DISPATCH"] = fd_flag
        env["CUDA_A770_ESIMD_LN_OPT"] = "1"
        env["CUDA_A770_ESIMD_GEMV_OPT"] = "1"
        env["CUDA_A770_ESIMD_NATIVE_LAUNCH"] = "1"
        env["OPT_PROD_EXPECT_ROOT"] = str(ROOT)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        p = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--child-ops"], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180)
        self.assertEqual(p.returncode, 0, f"fd={fd_flag} failed:\n" + (p.stdout or "")[-600:] + "\n" + (p.stderr or "")[-1500:])
        self.assertIn("CHILD_OPS_OK", p.stdout)

    def test_13_ops_custom_ops_tier1_fastdispatch_opt_child(self):
        self._run_ops_child("1")

    def test_14_ops_custom_ops_tier2_try_opt_child(self):
        self._run_ops_child("0")


if __name__ == "__main__":
    unittest.main()
