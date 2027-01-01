"""Production tests for 4 promoted wave32 ESIMD kernels (corpus total now 43 stems).

Covers swiglu_bf16_opt, row_absmax_f16_opt, gemm_skinny_f16_opt, int8_dot_gemv_i32_opt
through esimd_l0 try_* wrappers, FastDispatch.swiglu and torch.ops.xluda.swiglu (both
FastDispatch on and off). All on-device runs require real native handles (no silent
fallback) and 0 SKIP. Run under gpu_lock.py with xpu-daily Python:
  python -B -m unittest discover -s tests/esimd_bridge -p "test_wave32_opt_prod.py" -v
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

S_SWIGLU = "swiglu_bf16_opt"
S_ABSMAX = "row_absmax_f16_opt"
S_GEMM = "gemm_skinny_f16_opt"
S_INT8 = "int8_dot_gemv_i32_opt"
ALL_NEW = (S_SWIGLU, S_ABSMAX, S_GEMM, S_INT8)


def _setup_env():
    if not os.environ.get("CUDA_A770_LAYERB_L0_DLL"):
        for c in (
            Path(r"C:\Users\swh\AppData\Local\cuda-a770\bin\cuda_a770_layerb_l0.dll"),
            Path(r"G:\cuda-a770-testbed\build\bin\Release\cuda_a770_layerb_l0.dll"),
            ROOT / "build/bin/Release/cuda_a770_layerb_l0.dll",
        ):
            if c.is_file():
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
    es = _load("_w32p_child_es", SHIMS / "esimd_l0.py")
    torch.manual_seed(5)
    torch.xpu.init()
    assert not es._native_launch_allowed()

    # SwiGLU BF16 (M rows=16, cols=256)
    xs = (torch.randn(16, 512) * 0.7).to(torch.bfloat16).xpu()
    ys = torch.empty(16, 256, dtype=torch.bfloat16, device="xpu")
    assert es._launch(S_SWIGLU, 16, (xs.data_ptr(), ys.data_ptr(), 256, 16), xs.data_ptr(), torch)
    torch.xpu.synchronize()
    import torch.nn.functional as F
    torch.testing.assert_close(ys.float(), (F.silu(xs[:, :256].float()) * xs[:, 256:].float()), rtol=1 / 64, atol=2e-3)

    # Row absmax
    xa = torch.randn(33, 100, dtype=torch.float16, device="xpu")
    ya = torch.empty(33, dtype=torch.float32, device="xpu")
    assert es._launch(S_ABSMAX, (33 + 31) // 32, (xa.data_ptr(), ya.data_ptr(), 100, 33), xa.data_ptr(), torch)

    # Skinny GEMM M=16 N=256 K=512
    ga = (torch.randn(16, 512) * 0.3).half().xpu()
    gb = (torch.randn(512, 256) * 0.3).half().xpu()
    gc = torch.empty(16, 256, dtype=torch.float16, device="xpu")
    gx_g = (16 // 8) * (256 // 16)
    assert es._launch(S_GEMM, gx_g, (ga.data_ptr(), gb.data_ptr(), gc.data_ptr(), 16, 256, 512), ga.data_ptr(), torch)

    # INT8 exact
    iw = torch.randint(-128, 128, (32, 1000), dtype=torch.int8).xpu()
    ix = torch.randint(-128, 128, (1000,), dtype=torch.int8).xpu()
    iy = torch.empty(32, dtype=torch.int32, device="xpu")
    assert es._launch(S_INT8, (32 + 7) // 8, (iw.data_ptr(), ix.data_ptr(), iy.data_ptr(), 32, 1000), iw.data_ptr(), torch)

    torch.xpu.synchronize()
    assert torch.equal(ya, xa.float().abs().amax(dim=-1)), "py-L0 absmax not exact"
    rel_g = (gc.float() - torch.mm(ga.float(), gb.float())).norm().item() / torch.mm(ga.float(), gb.float()).norm().item()
    assert rel_g < 0.005, f"py-L0 gemm rel {rel_g}"
    ref_i = (iw.cpu().long() @ ix.cpu().long()).int().xpu()
    assert torch.equal(iy, ref_i), "py-L0 int8 not exact"

    for stem in ALL_NEW:
        assert es._STAT["launches_python_by_stem"].get(stem, 0) >= 1, f"py counter {stem}"
        assert es._STAT["launches_native_by_stem"].get(stem, 0) == 0, f"native used for {stem}"
    print("CHILD_W32P_PYTHON_L0_OK")


def _child_ops():
    import torch
    import torch.nn.functional as F
    wt = Path(os.environ["W32P_EXPECT_ROOT"]).resolve()
    import cuda_a770.ops as ops_mod
    from cuda_a770.shims import esimd_l0 as es
    assert str(Path(ops_mod.__file__).resolve()).startswith(str(wt))
    assert str(Path(es.__file__).resolve()).startswith(str(wt))
    torch.manual_seed(31)
    torch.xpu.init()

    xb = (torch.randn(64, 2 * 4096) * 0.8).to(torch.bfloat16).xpu()
    n0 = es._STAT["launches_native_by_stem"].get(S_SWIGLU, 0)
    yb = torch.ops.xluda.swiglu(xb)
    torch.xpu.synchronize()
    dn = es._STAT["launches_native_by_stem"].get(S_SWIGLU, 0) - n0
    assert dn >= 1, f"ops.swiglu BF16 did not hit opt stem (dn={dn})"
    torch.testing.assert_close(yb.float(), F.silu(xb[:, :4096].float()) * xb[:, 4096:].float(), rtol=1 / 64, atol=2e-3)

    # FP16 path unchanged (uses silu_and_mul_f16, never BF16 opt stem)
    nf0 = es._STAT["launches_native_by_stem"].get(S_SWIGLU, 0)
    xf = torch.randn(8, 512, device="xpu", dtype=torch.float16)
    yf = torch.ops.xluda.swiglu(xf)
    torch.xpu.synchronize()
    assert es._STAT["launches_native_by_stem"].get(S_SWIGLU, 0) == nf0
    assert yf.dtype == torch.float16 and tuple(yf.shape) == (8, 256)
    torch.testing.assert_close(yf.float(), F.silu(xf[:, :256].float()) * xf[:, 256:].float(), rtol=2e-2, atol=2e-2)

    # torch.compile eager fullgraph compatibility (register_fake shape match on BF16 opt path)
    def f(x):
        return torch.ops.xluda.swiglu(x) * 2.0

    comp = torch.compile(f, backend="eager", fullgraph=True)
    yc = comp(xb[:4].clone())
    torch.xpu.synchronize()
    assert tuple(yc.shape) == (4, 4096)
    torch.testing.assert_close(yc.float(), 2.0 * (F.silu(xb[:4, :4096].float()) * xb[:4, 4096:].float()), rtol=2e-2, atol=3e-3)
    print(f"CHILD_W32P_OPS_OK fd={os.environ.get('CUDA_A770_OPS_FAST_DISPATCH')} dn={dn}")


if __name__ == "__main__" and "--child-python-l0" in sys.argv:
    _child_python_l0()
    sys.exit(0)
if __name__ == "__main__" and "--child-ops" in sys.argv:
    _child_ops()
    sys.exit(0)


class Wave32OptProdTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _setup_env()
        import torch
        import torch.nn.functional as F
        cls.torch = torch
        cls.F = F
        cls.es = _load("_w32p_es_l0", SHIMS / "esimd_l0.py")
        cls.fd = _load("_w32p_fast", SHIMS / "esimd_fastpath_lab.py")
        torch.manual_seed(4321)
        torch.xpu.init()
        cls._exc0 = cls.es._STAT["internal_exceptions"]

    def _spy(self):
        es = self.es
        orig = es._launch
        calls = []

        def wrapped(stem, gx, vals, sample_ptr, torch_mod):
            ok = orig(stem, gx, vals, sample_ptr, torch_mod)
            calls.append((stem, gx, ok))
            return ok

        return calls, patch.object(es, "_launch", side_effect=wrapped)

    def test_01_specs_manifest_sha_42(self):
        es = self.es
        self.assertEqual(len(es._KERNEL_SPECS), 43)
        exp = {
            S_SWIGLU: (32, "ppii", 4),
            S_ABSMAX: (32, "ppii", 4),
            S_GEMM: (16, "pppiii", 6),
            S_INT8: (8, "pppii", 5),
        }
        for stem, (bx, sig, na) in exp.items():
            sp = es._KERNEL_SPECS[stem]
            self.assertEqual((sp.stem, sp.bx, sp.sig), (stem, bx, sig))
        mf = json.loads((KERNEL_DIR / "manifest.json").read_text(encoding="utf-8"))
        files = sorted(p.stem for p in KERNEL_DIR.glob("*.zebin"))
        self.assertEqual(len(files), 43)
        self.assertEqual(sorted(k[:-6] for k in mf["kernels"]), files)
        self.assertEqual(sorted(es._KERNEL_SPECS), files)
        for fname, info in mf["kernels"].items():
            raw = (KERNEL_DIR / fname).read_bytes()
            self.assertEqual(hashlib.sha256(raw).hexdigest(), info["sha256"])
            self.assertEqual(info["num_args"], len(es._KERNEL_SPECS[fname[:-6]].sig))
            self.assertTrue(info["entry_name"])

    def test_02_audit_clean_42(self):
        audit = _load("_w32p_audit", ROOT / "scripts/audit_esimd_manifest.py")
        rep = audit.audit_kernel_dir(KERNEL_DIR, SHIMS / "esimd_l0.py")
        self.assertTrue(rep["ok"], rep["issues"])
        self.assertEqual((rep["zebin_count"], rep["manifest_count"], rep["registered_count"], rep["unregistered_count"]), (43, 43, 43, 0))
        self.assertEqual(rep["issues"], {k: [] for k in rep["issues"]})

    def test_03_pure_envelopes_and_grid(self):
        torch = self.torch
        es = self.es
        # Guard against patch regressions deleting module-level env switch globals or breaking stock wrappers
        for g in ("_ESIMD_LN_ENABLED", "_ESIMD_SOFTMAX_ENABLED", "_ESIMD_GEMV_ENABLED", "_ESIMD_GEMV_OPT_ENABLED",
                  "_ESIMD_LN_OPT_ENABLED", "_ESIMD_SWIGLU_OPT_ENABLED", "_ESIMD_ROW_ABSMAX_ENABLED",
                  "_ESIMD_SKINNY_GEMM_ENABLED", "_ESIMD_INT8_GEMV_ENABLED"):
            self.assertIsInstance(getattr(es, g, None), bool, f"missing bool module switch {g}")
        xs_ln = torch.randn(4, 256, device="xpu", dtype=torch.float16)
        yl_stock = es.try_layernorm(xs_ln, torch.ones(256, device="xpu", dtype=torch.float16), torch.zeros(256, device="xpu", dtype=torch.float16), 1e-5)
        self.assertIsNotNone(yl_stock, "stock try_layernorm broken")
        self.assertTrue(es._swiglu_bf16_opt_preferred(1, 8))
        self.assertTrue(es._swiglu_bf16_opt_preferred(512, 8192))
        self.assertFalse(es._swiglu_bf16_opt_preferred(513, 8192))
        self.assertTrue(es._swiglu_bf16_opt_preferred(64, 16384))
        self.assertFalse(es._swiglu_bf16_opt_preferred(65, 16384))
        self.assertFalse(es._swiglu_bf16_opt_preferred(64, 16392))
        self.assertFalse(es._swiglu_bf16_opt_preferred(64, 100))  # 100 % 8 != 0
        self.assertFalse(es._swiglu_bf16_opt_preferred(0, 64))
        self.assertTrue(es._row_absmax_f16_preferred(1, 1))
        self.assertTrue(es._row_absmax_f16_preferred(1024, 8192))
        self.assertFalse(es._row_absmax_f16_preferred(1025, 64))
        self.assertFalse(es._row_absmax_f16_preferred(64, 8193))
        for m in (1, 4, 16, 32):
            self.assertEqual(es._mm_skinny_f16_grid(m, 1024, 2048)[0], (m // (1 if m == 1 else 4 if m == 4 else 8)) * (1024 // 16))
        self.assertIsNone(es._mm_skinny_f16_grid(8, 256, 1024))
        self.assertIsNone(es._mm_skinny_f16_grid(1, 1024, 256) if False else es._mm_skinny_f16_grid(1, 48, 1024))
        self.assertIsNone(es._mm_skinny_f16_grid(1, 128, 128))
        self.assertTrue(es._int8_gemv_i32_preferred(4096, 16384))
        self.assertFalse(es._int8_gemv_i32_preferred(4104, 4096))
        self.assertFalse(es._int8_gemv_i32_preferred(1024, 16448))

    def test_04_swiglu_bf16_routing_and_accuracy(self):
        torch, es, F = self.torch, self.es, self.F
        for rows, cols in ((1, 8), (7, 1000), (64, 4096), (32, 11008), (512, 4096), (32, 12288)):
            with self.subTest(rows=rows, cols=cols):
                x = (torch.randn(rows, 2 * cols) * 0.8).to(torch.bfloat16).xpu()
                calls, cm = self._spy()
                n0 = es._STAT["launches_native_by_stem"].get(S_SWIGLU, 0)
                with cm:
                    y = es.try_swiglu(x)
                self.assertIsNotNone(y)
                self.assertEqual(tuple(y.shape), (rows, cols))
                self.assertIn(S_SWIGLU, [c[0] for c in calls])
                self.assertEqual(es._STAT["launches_native_by_stem"].get(S_SWIGLU, 0), n0 + 1)
                ref = (F.silu(x[:, :cols].float()) * x[:, cols:].float())
                torch.testing.assert_close(y.float(), ref, rtol=1 / 64, atol=1e-3)
        # 3-D input leading dims flattened into rows, output shape preserved
        x3 = (torch.randn(2, 3, 2 * 512) * 0.5).to(torch.bfloat16).xpu()
        y3 = es.try_swiglu(x3)
        self.assertIsNotNone(y3)
        self.assertEqual(tuple(y3.shape), (2, 3, 512))
        ref3 = F.silu(x3[..., :512].float()) * x3[..., 512:].float()
        torch.testing.assert_close(y3.float(), ref3, rtol=1 / 64, atol=1e-3)

    def test_05_swiglu_guards_and_fp16_delegation(self):
        torch, es = self.torch, self.es
        for rows, cols in ((1, 12), (513, 8192), (65, 16384), (128, 10000), (1, 0)):
            with self.subTest(rows=rows, cols=cols):
                x = (torch.randn(max(1, rows), 2 * max(1, cols)) * 0.5).to(torch.bfloat16).xpu()
                calls, cm = self._spy()
                with cm:
                    r = es.try_swiglu(x)
                self.assertIsNone(r)
                self.assertNotIn(S_SWIGLU, [c[0] for c in calls])
        # Unaligned 16B (2-byte aligned offset view)
        raw = torch.zeros(64 * 128 * 2 + 2, dtype=torch.uint8, device="xpu")
        xu = raw[2:2 + 64 * 256].view(torch.bfloat16).reshape(64, 128)
        self.assertNotEqual(xu.data_ptr() % 16, 0)
        self.assertIsNone(es.try_swiglu(xu))
        # Non-contiguous / requires_grad / CPU
        xnc = torch.randn(64, 2 * 512, dtype=torch.bfloat16, device="xpu")[:, :1023].t()
        self.assertIsNone(es.try_swiglu(xnc))
        xg = torch.randn(4, 1024, dtype=torch.bfloat16, device="xpu", requires_grad=True)
        self.assertIsNone(es.try_swiglu(xg))
        self.assertIsNone(es.try_swiglu(torch.randn(4, 1024, dtype=torch.bfloat16)))
        with patch.object(es, "_ESIMD_SWIGLU_OPT_ENABLED", False):
            self.assertIsNone(es.try_swiglu((torch.randn(4, 1024)).bfloat16().xpu()))
        # FP16 delegates to silu_and_mul_f16 (never BF16 opt stem)
        xf = torch.randn(16, 1024, dtype=torch.float16, device="xpu")
        calls, cm = self._spy()
        with cm:
            yf = es.try_swiglu(xf)
        self.assertIsNotNone(yf)
        self.assertNotIn(S_SWIGLU, [c[0] for c in calls])
        self.assertIn("silu_and_mul_f16", [c[0] for c in calls])
        ref_f = self.F.silu(xf[:, :512].float()) * xf[:, 512:].float()
        torch.testing.assert_close(yf.float(), ref_f, rtol=2e-2, atol=2e-2)

    def test_06_row_absmax_exact_and_specials(self):
        torch, es = self.torch, self.es
        for rows, cols in ((1, 1), (17, 31), (33, 1000), (64, 4097), (128, 512), (1024, 128)):
            with self.subTest(rows=rows, cols=cols):
                x = torch.randn(rows, cols, dtype=torch.float16, device="xpu")
                calls, cm = self._spy()
                with cm:
                    y = es.try_row_absmax_f16(x)
                self.assertIsNotNone(y)
                self.assertEqual(tuple(y.shape), (rows,))
                self.assertEqual(y.dtype, torch.float32)
                self.assertIn(S_ABSMAX, [c[0] for c in calls])
                self.assertTrue(torch.equal(y, x.float().abs().amax(-1)))
        # Special values: NaN, +inf, -0.0, max finite
        xs = torch.tensor([
            [float("nan"), 1.0, -3.0],
            [float("inf"), -2.0, 0.5],
            [float("-inf"), -1.0, 0.0],
            [-0.0, 0.0, -0.0],
            [65504.0, -1.0, 2.0],
        ], dtype=torch.float16, device="xpu")
        ys = es.try_row_absmax_f16(xs)
        self.assertIsNotNone(ys)
        self.assertTrue(torch.isnan(ys[0]))
        self.assertEqual(float(ys[1]), float("inf"))
        self.assertEqual(float(ys[2]), float("inf"))
        self.assertEqual(float(ys[3]), 0.0)
        self.assertFalse(torch.signbit(ys[3]))
        self.assertEqual(float(ys[4]), 65504.0)
        # 3-D input shape
        x3 = torch.randn(2, 3, 64, dtype=torch.float16, device="xpu")
        y3 = es.try_row_absmax_f16(x3)
        self.assertEqual(tuple(y3.shape), (2, 3))
        self.assertTrue(torch.equal(y3, x3.float().abs().amax(-1)))

    def test_07_row_absmax_guards(self):
        torch, es = self.torch, self.es
        self.assertIsNone(es.try_row_absmax_f16(torch.randn(2, 8200, dtype=torch.float16, device="xpu")))
        self.assertIsNone(es.try_row_absmax_f16(torch.randn(1040, 64, dtype=torch.float16, device="xpu")))
        x = torch.randn(16, 64, dtype=torch.float16, device="xpu")
        self.assertIsNone(es.try_row_absmax_f16(x, torch.empty(16, dtype=torch.float16, device="xpu")))
        self.assertIsNone(es.try_row_absmax_f16(x.t()))
        self.assertIsNone(es.try_row_absmax_f16(x.cpu()))
        self.assertIsNone(es.try_row_absmax_f16(x.half().bfloat16()))
        with patch.object(es, "_ESIMD_ROW_ABSMAX_ENABLED", False):
            self.assertIsNone(es.try_row_absmax_f16(x))

    def test_08_gemm_skinny_routing_accuracy_and_align2(self):
        torch, es = self.torch, self.es
        for m, n, k in ((1, 256, 1024), (4, 512, 512), (16, 1024, 2048), (32, 64, 256), (1, 64, 256), (32, 1024, 2048)):
            with self.subTest(m=m, n=n, k=k):
                a = (torch.randn(m, k) * 0.3).half().xpu()
                b = (torch.randn(k, n) * 0.3).half().xpu()
                r_tile = 1 if m == 1 else (4 if m == 4 else 8)
                exp_gx = (m // r_tile) * (n // 16)
                calls, cm = self._spy()
                with cm:
                    c = es.try_mm_skinny_f16(a, b)
                self.assertIsNotNone(c)
                self.assertIn(S_GEMM, [x[0] for x in calls])
                gemm_calls = [x for x in calls if x[0] == S_GEMM]
                self.assertEqual(gemm_calls[0][1], exp_gx, f"gx mismatch {gemm_calls[0][1]} != {exp_gx}")
                ref = torch.mm(a.float(), b.float())
                rel = (c.float() - ref).norm().item() / max(1e-12, ref.norm().item())
                self.assertLess(rel, 0.005)
        # 2-byte aligned but not 16-byte aligned A -> internal Align=2 path
        raw_a = torch.randn(16 * 512 + 8, device="xpu", dtype=torch.float16)
        a_u = raw_a[1:1 + 16 * 512].view(16, 512)
        self.assertNotEqual(a_u.data_ptr() % 16, 0)
        self.assertTrue(a_u.is_contiguous())
        b = (torch.randn(512, 256) * 0.3).half().xpu()
        c = es.try_mm_skinny_f16(a_u, b)
        self.assertIsNotNone(c)
        ref = torch.mm(a_u.float(), b.float())
        self.assertLess((c.float() - ref).norm().item() / ref.norm().item(), 0.005)

    def test_09_gemm_skinny_guards_spy_zero_launch(self):
        torch, es = self.torch, self.es
        bad_pairs = [
            (2, 256, 1024), (8, 256, 1024), (64, 256, 1024),  # M outside {1,4,16,32}
            (16, 48, 1024), (16, 2048, 1024), (16, 100, 1024),  # N out of range / %16 != 0
            (16, 256, 128), (16, 256, 4096), (16, 256, 258),    # K out of range / %16 != 0
        ]
        for m, n, k in bad_pairs:
            with self.subTest(m=m, n=n, k=k):
                a = torch.randn(m, k, dtype=torch.float16, device="xpu")
                b = torch.randn(k, n, dtype=torch.float16, device="xpu")
                calls, cm = self._spy()
                with cm:
                    r = es.try_mm_skinny_f16(a, b)
                self.assertIsNone(r)
                self.assertEqual(calls, [])
        a = torch.randn(4, 512, dtype=torch.float16, device="xpu")
        b = torch.randn(512, 256, dtype=torch.float16, device="xpu")
        self.assertIsNone(es.try_mm_skinny_f16(a, torch.randn(256, 512, dtype=torch.float16, device="xpu")))
        self.assertIsNone(es.try_mm_skinny_f16(a, b.t()))
        self.assertIsNone(es.try_mm_skinny_f16(a, b, torch.empty(4, 128, dtype=torch.float16, device="xpu")))
        with patch.object(es, "_ESIMD_SKINNY_GEMM_ENABLED", False):
            self.assertIsNone(es.try_mm_skinny_f16(a, b))

    def test_10_int8_exact_extremes_and_odd_k(self):
        torch, es = self.torch, self.es
        for m, k in ((1, 1), (7, 15), (9, 63), (65, 65), (63, 127), (1001, 1001), (512, 4097), (256, 16384)):
            with self.subTest(m=m, k=k):
                w = torch.randint(-128, 128, (m, k), dtype=torch.int8).xpu()
                x = torch.randint(-128, 128, (k,), dtype=torch.int8).xpu()
                calls, cm = self._spy()
                with cm:
                    y = es.try_int8_gemv_i32(w, x)
                self.assertIsNotNone(y)
                self.assertEqual(y.dtype, torch.int32)
                self.assertIn(S_INT8, [c[0] for c in calls])
                ref = (w.cpu().long() @ x.cpu().long()).int()
                self.assertTrue(torch.equal(y.cpu(), ref), f"exact mismatch m={m} k={k} maxdiff={(y.cpu().long()-ref.long()).abs().max()}")
        # All -128 extreme -> K * 16384 exact
        w = torch.full((32, 4096), -128, dtype=torch.int8, device="xpu")
        x = torch.full((4096,), -128, dtype=torch.int8, device="xpu")
        y = es.try_int8_gemv_i32(w, x)
        self.assertIsNotNone(y)
        self.assertTrue(torch.all(y == 4096 * 16384))
        # Preallocated out tensor returned as-is
        out = torch.empty(32, dtype=torch.int32, device="xpu")
        y2 = es.try_int8_gemv_i32(w, x, out)
        self.assertIs(y2, out)
        self.assertTrue(torch.all(out == 4096 * 16384))

    def test_11_int8_guards(self):
        torch, es = self.torch, self.es
        w = torch.randint(-10, 10, (256, 512), dtype=torch.int8, device="xpu")
        x = torch.randint(-10, 10, (512,), dtype=torch.int8, device="xpu")
        self.assertIsNone(es.try_int8_gemv_i32(torch.randint(-10, 10, (4112, 512), dtype=torch.int8, device="xpu"), x))
        self.assertIsNone(es.try_int8_gemv_i32(torch.randint(-10, 10, (256, 16448), dtype=torch.int8, device="xpu"), torch.randint(-10, 10, (16448,), dtype=torch.int8, device="xpu")))
        self.assertIsNone(es.try_int8_gemv_i32(w, x.view(1, 512)))  # x must be 1-D
        self.assertIsNone(es.try_int8_gemv_i32(w.t(), torch.randint(-10, 10, (256,), dtype=torch.int8, device="xpu")))
        self.assertIsNone(es.try_int8_gemv_i32(w.half(), x))
        self.assertIsNone(es.try_int8_gemv_i32(w, x, torch.empty(256, dtype=torch.int16, device="xpu")))
        self.assertIsNone(es.try_int8_gemv_i32(w.cpu(), x.cpu()))
        with patch.object(es, "_ESIMD_INT8_GEMV_ENABLED", False):
            self.assertIsNone(es.try_int8_gemv_i32(w, x))

    def test_12_native_handles_spill0_num_args(self):
        torch, es = self.torch, self.es
        # Ensure all 4 launched natively at least once
        self.assertIsNotNone(es.try_swiglu(torch.randn(8, 1024).bfloat16().xpu()))
        self.assertIsNotNone(es.try_row_absmax_f16(torch.randn(8, 128).half().xpu()))
        self.assertIsNotNone(es.try_mm_skinny_f16(torch.randn(4, 512).half().xpu(), torch.randn(512, 256).half().xpu()))
        self.assertIsNotNone(es.try_int8_gemv_i32(torch.randint(-5, 5, (64, 512), dtype=torch.int8, device="xpu"), torch.randint(-5, 5, (512,), dtype=torch.int8, device="xpu")))
        lib = es._native_lib()
        self.assertIsNotNone(lib)
        lib.a770_lb_kernel_properties.argtypes = [C.c_void_p, C.POINTER(C.c_uint32), C.POINTER(C.c_uint32), C.POINTER(C.c_uint32)]
        lib.a770_lb_kernel_properties.restype = C.c_uint64
        lib.a770_lb_num_args.argtypes = [C.c_void_p]
        lib.a770_lb_num_args.restype = C.c_uint32
        for stem in ALL_NEW:
            self.assertIn(stem, es._NATIVE_HANDLES, f"native handle missing {stem}")
            nk = es._NATIVE_HANDLES[stem]
            lm = C.c_uint32(0); pm = C.c_uint32(0); spm = C.c_uint32(0)
            np_prop = lib.a770_lb_kernel_properties(C.c_void_p(int(nk.h)), C.byref(lm), C.byref(pm), C.byref(spm))
            self.assertEqual(spm.value, 0, f"{stem} spill_mem {spm.value}")
            self.assertEqual(lib.a770_lb_num_args(C.c_void_p(int(nk.h))), len(es._KERNEL_SPECS[stem].sig))
            self.assertEqual(np_prop, len(es._KERNEL_SPECS[stem].sig))

    def test_13_l0_replay_mixed_4_stems_bit_equal(self):
        torch, es = self.torch, self.es
        lr = _load("_w32p_lr", L0_REPLAY_PY)
        sess = lr.L0ReplaySession.create(lib=es._native_lib(), esimd_mod=es)
        self.assertIsNotNone(sess)
        try:
            xs = (torch.randn(16, 1024) * 0.7).bfloat16().xpu()
            ys = [torch.empty(16, 512, dtype=torch.bfloat16, device="xpu") for _ in range(3)]
            ry = [torch.empty_like(y) for y in ys]

            xa = torch.randn(64, 333, dtype=torch.float16, device="xpu")
            ya = [torch.empty(64, dtype=torch.float32, device="xpu") for _ in range(3)]
            rya = [torch.empty_like(y) for y in ya]

            ga = (torch.randn(16, 512) * 0.3).half().xpu()
            gb = (torch.randn(512, 256) * 0.3).half().xpu()
            yg = [torch.empty(16, 256, dtype=torch.float16, device="xpu") for _ in range(3)]
            ryg = [torch.empty_like(y) for y in yg]

            iw = torch.randint(-64, 64, (64, 1000), dtype=torch.int8, device="xpu")
            ix = torch.randint(-64, 64, (1000,), dtype=torch.int8, device="xpu")
            yi = [torch.empty(64, dtype=torch.int32, device="xpu") for _ in range(3)]
            ryi = [torch.empty_like(y) for y in yi]

            nodes = []
            for i in range(3):
                nodes.append((S_SWIGLU, 16, (xs.data_ptr(), ys[i].data_ptr(), 512, 16)))
                nodes.append((S_ABSMAX, 2, (xa.data_ptr(), ya[i].data_ptr(), 333, 64)))
                nodes.append((S_GEMM, (16 // 8) * (256 // 16), (ga.data_ptr(), gb.data_ptr(), yg[i].data_ptr(), 16, 256, 512)))
                nodes.append((S_INT8, 8, (iw.data_ptr(), ix.data_ptr(), yi[i].data_ptr(), 64, 1000)))
                self.assertTrue(es._launch(S_SWIGLU, 16, (xs.data_ptr(), ry[i].data_ptr(), 512, 16), xs.data_ptr(), torch))
                self.assertTrue(es._launch(S_ABSMAX, 2, (xa.data_ptr(), rya[i].data_ptr(), 333, 64), xa.data_ptr(), torch))
                self.assertTrue(es._launch(S_GEMM, (16 // 8) * (256 // 16), (ga.data_ptr(), gb.data_ptr(), ryg[i].data_ptr(), 16, 256, 512), ga.data_ptr(), torch))
                self.assertTrue(es._launch(S_INT8, 8, (iw.data_ptr(), ix.data_ptr(), ryi[i].data_ptr(), 64, 1000), iw.data_ptr(), torch))
            torch.xpu.synchronize()
            g = sess.create_graph(nodes)
            self.assertIsNotNone(g)
            self.assertTrue(g.run())
            torch.xpu.synchronize()
            for i in range(3):
                self.assertTrue(torch.equal(ys[i], ry[i]), f"swiglu node {i} not bit equal")
                self.assertTrue(torch.equal(ya[i], rya[i]), f"absmax node {i} not bit equal")
                self.assertTrue(torch.equal(yg[i], ryg[i]), f"gemm node {i} not bit equal")
                self.assertTrue(torch.equal(yi[i], ryi[i]), f"int8 node {i} not bit equal")
            g.close()
        finally:
            sess.close()

    def test_14_fastdispatch_swiglu_paths(self):
        torch, es = self.torch, self.es
        fd_mod = self.fd
        f_def = fd_mod.FastDispatch(es)
        self.assertTrue(f_def._swiglu_enabled)
        xb = (torch.randn(16, 2048) * 0.7).bfloat16().xpu()
        n0 = es._STAT["launches_native_by_stem"].get(S_SWIGLU, 0)
        yb = f_def.swiglu(xb)
        self.assertIsNotNone(yb)
        self.assertEqual(tuple(yb.shape), (16, 1024))
        self.assertEqual(es._STAT["launches_native_by_stem"].get(S_SWIGLU, 0), n0 + 1)
        self.assertIn(S_SWIGLU, f_def._writers)
        torch.testing.assert_close(yb.float(), self.F.silu(xb[:, :1024].float()) * xb[:, 1024:].float(), rtol=1 / 64, atol=1e-3)
        # Outside envelope returns None (caller fallback)
        x_out = (torch.randn(600, 16384)).bfloat16().xpu()
        self.assertIsNone(f_def.swiglu(x_out))
        # FP16 delegates to stock try_silu_and_mul
        xf = torch.randn(4, 512, dtype=torch.float16, device="xpu")
        yf = f_def.swiglu(xf)
        self.assertIsNotNone(yf)
        # Disabled constructor flag -> None on BF16
        f_off = fd_mod.FastDispatch(es, enable_swiglu=False)
        self.assertFalse(f_off._swiglu_enabled)
        self.assertIsNone(f_off.swiglu(xb))

        # Skinny GEMM on FastDispatch is default OFF (eager wrapper parity honest boundary),
        # explicit opt-in enable_mm_skinny=True uses pre-packed _submit path and works.
        f_plain = fd_mod.FastDispatch(es)
        self.assertFalse(f_plain._mm_skinny_enabled)
        a = (torch.randn(4, 512) * 0.3).half().xpu()
        b = (torch.randn(512, 256) * 0.3).half().xpu()
        self.assertIsNone(f_plain.mm_skinny(a, b))
        f_mm = fd_mod.FastDispatch(es, enable_mm_skinny=True)
        self.assertTrue(f_mm._mm_skinny_enabled)
        c_out = torch.empty(4, 256, dtype=torch.float16, device="xpu")
        n0m = es._STAT["launches_native_by_stem"].get(S_GEMM, 0)
        c = f_mm.mm_skinny(a, b, c_out)
        self.assertIs(c, c_out)
        self.assertEqual(es._STAT["launches_native_by_stem"].get(S_GEMM, 0), n0m + 1)
        ref = torch.mm(a.float(), b.float())
        self.assertLess((c.float() - ref).norm().item() / ref.norm().item(), 0.005)
        # Non-envelope on FastDispatch opt instance declines cleanly (caller falls back to torch.mm)
        self.assertIsNone(f_mm.mm_skinny(a, torch.randn(512, 2048, dtype=torch.float16, device="xpu")))

    def _run_ops_child(self, fd_flag):
        env = dict(os.environ)
        env["CUDA_A770_DISABLE"] = "1"
        env.pop("PYTHONHOME", None)
        env["PYTHONPATH"] = str(ROOT / "python")
        env["CUDA_A770_OPS_FAST_DISPATCH"] = fd_flag
        env["CUDA_A770_ESIMD_SWIGLU_OPT"] = "1"
        env["CUDA_A770_ESIMD_NATIVE_LAUNCH"] = "1"
        env["W32P_EXPECT_ROOT"] = str(ROOT)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        p = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--child-ops"], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=240)
        self.assertEqual(p.returncode, 0, f"fd={fd_flag}:\n{(p.stdout or '')[-500:]}\n{(p.stderr or '')[-1400:]}")

    def test_15_ops_swiglu_fd_on_child(self):
        self._run_ops_child("1")

    def test_16_ops_swiglu_fd_off_child(self):
        self._run_ops_child("0")

    def test_17_python_l0_child(self):
        env = dict(os.environ)
        env["CUDA_A770_ESIMD_NATIVE_LAUNCH"] = "0"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env.pop("PYTHONHOME", None)
        p = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--child-python-l0"], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=240)
        self.assertEqual(p.returncode, 0, (p.stdout or "")[-500:] + "\n" + (p.stderr or "")[-1200:])
        self.assertIn("CHILD_W32P_PYTHON_L0_OK", p.stdout)

    def test_18_opt_in_isolation_and_zero_internal_exceptions(self):
        # New wrappers must not be referenced by __init__.py or default non-ops shims (opt-in only)
        init_src = (ROOT / "python/cuda_a770/__init__.py").read_text(encoding="utf-8")
        for fn in ("try_swiglu", "try_row_absmax_f16", "try_mm_skinny_f16", "try_int8_gemv_i32"):
            self.assertNotIn(fn, init_src)
        # All 17 preceding tests exercised native + replay paths: internal_exceptions must not have grown
        self.assertEqual(self.es._STAT["internal_exceptions"], self._exc0, f"internal_exceptions grew: {self.es._STAT['internal_exceptions']} vs {self._exc0}")


if __name__ == "__main__":
    unittest.main()
