"""DG2 A770 lab. Run with gpu_lock.py and xpu-daily, using unittest discover.

The lab GEMV ABI is (W, X, Y, M, K), BF16 storage and B=1. Stock r1 also
takes B. Both affine FP16 LayerNorm kernels take (X, W, bias, Y, cols, eps).
Only the offline build helper is usable without owning the GPU lock.
"""
import ctypes as C
import hashlib
import importlib.util
import inspect
import os
from pathlib import Path
import re
from statistics import median
import sys
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src/esimd_kernels/gemv_ln_opt_lab.cpp"
BUILDER = ROOT / "scripts/build_esimd_kernels.py"
SHIM = ROOT / "python/cuda_a770/shims/esimd_l0.py"
STOCK = ROOT / "python/cuda_a770/kernels_dg2"
BUILD = Path(r"G:\xluda-esimd\lab_builds\T2B03_ESIMD_GEMV_LN_OPT")
DLL = Path(r"G:\xluda-esimd\worktrees\INTEG\build\bin\Release\cuda_a770_layerb_l0.dll")
GEMV = "gemv_bf16_t2b_opt"
NORM = "layernorm_f16_t2b_opt"
BASE_G = "gemv_bf16_r1"
BASE_N = "layernorm_f16_wb"


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def compile_module(build, work):
    """Mirror build_target's split-by-source chain, keeping both ESIMD entries."""
    def run(label, *args):
        rc, _ = build.run_cmd(args, work, work / (label + ".log"))
        if rc:
            raise RuntimeError(f"{label} failed ({rc}) in {work}")

    raw, linked, device = (work / f"step{i}.bc" for i in range(3))
    run("icpx", build.ICPX, "-fsycl", "-fsycl-targets=spir64_gen", "-fsycl-device-only",
        "-O3", "-std=c++17", "-c", SRC, "-o", raw)
    run("link", build.LLVM_LINK, raw, "-o", linked, "--suppress-warnings")
    run("libs", build.LLVM_LINK, "-only-needed", linked,
        *sorted(build.CLIB_DIR.glob("libsycl-*.bc")), "-o", device, "--suppress-warnings")
    table = work / "postlink.table"
    run("postlink", build.SPL, "-O2", "-device-globals", "-properties", "-spec-const=emulation",
        "-split=source", "-emit-only-kernels-as-entry-points", "-emit-param-info", "-symbols",
        "-emit-exported-symbols", "-emit-imported-symbols", "-split-esimd", "-lower-esimd",
        "-out-dir", work, "-o", table.name, device)
    modules = [work / line.split("|")[0] for line in table.read_text().splitlines()
               if line.strip() and not line.startswith("[")]
    for i, code in enumerate(modules):
        spv = work / f"mod{i}.spv"
        run(f"spirv{i}", build.LLVM_SPIRV, code, "-o", spv, *build.SPIRV_FLAGS)
        name, = build.entry_point_names(spv.read_bytes())
        stem, = [s for s in (GEMV, NORM) if s in name]
        spv.replace(work / f"{stem}.spv")
        run(stem, build.OCLOC, "compile", "-file", work / f"{stem}.spv", "-device", "dg2",
            "-spirv_input", "-output", work / stem, "-output_no_suffix")
        binary = work / f"{stem}.bin"
        run(f"disasm{i}", build.OCLOC, "disasm", "-file", binary, "-dump", work / stem)
        binary.replace(work / f"{stem}.zebin")


def build_lab():
    # Importing the project builder sets TEMP/TMP. Confine compiler scratch
    # to this lab and restore the parent environment for the XPU runtime.
    digest = hashlib.sha256(SRC.read_bytes() + BUILDER.read_bytes()
                            + inspect.getsource(compile_module).encode()).hexdigest()[:20]
    work = BUILD / digest
    os.makedirs(work, exist_ok=True)
    with patch.dict(os.environ, XLUDA_BUILD_TMP=str(work)):
        builder = load_file("_gemv_ln_builder", BUILDER)
        if not all((work / f"{s}.zebin").is_file() for s in (GEMV, NORM)):
            compile_module(builder, work)
    kernels = {}
    for stem in (GEMV, NORM):
        blob = (work / f"{stem}.zebin").read_bytes()
        name, = builder.entry_point_names((work / f"{stem}.spv").read_bytes())
        if blob[:4] != b"\x7fELF" or stem not in name:
            raise ValueError(f"Unexpected binary or entry for {stem}")
        info = builder.parse_ze_info(work / stem)
        log = (work / f"{stem}.log").read_text(encoding="utf-8")
        spills = re.findall(r"Spill memory used\s*=\s*(\d+)", log)
        if not info or any(map(int, spills)) or any(info["scratch_sizes"]):
            raise ValueError(f"Invalid ze_info or spill/scratch for {stem}: {info}, {spills}")
        kernels[stem] = (blob, name.encode("ascii"), info)
    return work, kernels


def gemv_grid(m, k):
    if m <= 0 or k <= 0 or k % 16:
        raise ValueError("GEMV requires M > 0 and K a positive multiple of 16")
    return (m + 3) // 4, 32


def norm_grid(rows, cols):
    if rows <= 0 or cols < 32 or cols > 4096 or cols % 32:
        raise ValueError("LayerNorm requires rows > 0 and 32..4096 cols in steps of 32")
    return rows, ((cols // 32 + 15) // 16) * 16


class NativeKernel:
    """One fixed group size per handle. Keep torch buffers alive across launches."""
    def __init__(self, lib, ctx, dev, stem, blob, entry, sig, bx):
        self.stem = stem
        self.sig = sig
        self.bx = bx
        self.lib = lib
        self.slots = []
        types = {"p": C.c_uint64, "i": C.c_int32, "f": C.c_float}
        sizes = (C.c_uint32 * len(sig))(*(C.sizeof(types[c]) for c in sig))
        status = C.c_int32()
        self.handle = lib.a770_lb_create_kernel(
            ctx, dev, C.create_string_buffer(blob), len(blob), entry, sizes,
            len(sig), bx, C.byref(status))
        if not self.handle or status.value:
            raise RuntimeError(f"{stem} create {status.value}: {lib.a770_lb_get_last_error()!r}")
        try:
            local, private, spill = C.c_uint32(), C.c_uint32(), C.c_uint32()
            lib.a770_lb_kernel_properties(self.handle, C.byref(local), C.byref(private),
                                          C.byref(spill))
            self.local, self.private, self.spill = local.value, private.value, spill.value
            storage = lib.a770_lb_arg_storage(self.handle)
            if not storage:
                raise RuntimeError(f"{stem} has no argument storage")
            for i, kind in enumerate(sig):
                off = C.c_uint32()
                if lib.a770_lb_arg_offset(self.handle, i, C.byref(off)):
                    raise RuntimeError(f"{stem} missing argument {i}")
                self.slots.append(types[kind].from_address(storage + off.value))
        except Exception:
            self.close()
            raise

    def close(self):
        self.lib.a770_lb_destroy_kernel(self.handle)

    def bind(self, *args):
        if len(args) != len(self.sig):
            raise ValueError(f"{self.stem} expects {len(self.sig)} arguments")
        for kind, value in zip(self.sig, args):
            if kind == "p" and (value.device.type != "xpu" or not value.is_contiguous()
                                or not value.numel() or value.data_ptr() % 16):
                raise ValueError("expected nonempty, contiguous, aligned XPU tensor")
        self.args = args
        for kind, slot, value in zip(self.sig, self.slots, args):
            slot.value = value.data_ptr() if kind == "p" else value


def pipeline(lib, queue, kernel, gx, launches):
    """Wall time per native launch, including one amortized final synchronization."""
    launch, handle = lib.a770_lb_launch, kernel.handle
    start = time.perf_counter_ns()
    for _ in range(launches):
        rc = launch(queue, handle, gx)
        if rc:
            raise RuntimeError(f"{kernel.stem} launch {rc}: {lib.a770_lb_get_last_error()!r}")
    torch.xpu.synchronize()
    return (time.perf_counter_ns() - start) / (1000 * launches)


class GemvLayerNormLab(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global torch
        cls.work, cls.binaries = build_lab()
        import torch
        if not torch.xpu.is_available():
            raise RuntimeError("A770 XPU required")
        with patch.dict(os.environ, CUDA_A770_LAYERB_L0_DLL=str(DLL),
                        CUDA_A770_ESIMD_KERNEL_DIR=str(STOCK)):
            cls.es = load_file("_gemv_ln_esimd_l0", SHIM)
            cls.lib = cls.es._native_lib()
            if cls.lib is None:
                raise RuntimeError(cls.es._NATIVE_LIB_ERROR)
            rt = cls.es._rt()
        if rt is None:
            raise RuntimeError("esimd_l0 runtime unavailable")
        sample = torch.empty(1, device="xpu")
        cls.queue, cls.ctx, _, _ = rt._stream_info(torch)
        cls.dev = rt._device_for_context(cls.ctx, sample.data_ptr())
        cls.handles = {}
        print(f"\nDG2 lab {cls.work}", flush=True)

    @classmethod
    def tearDownClass(cls):
        try:
            torch.xpu.synchronize()
        finally:
            for kernel in cls.handles.values():
                kernel.close()
            cls.handles.clear()

    def setUp(self):
        torch.manual_seed(715)

    def kernel(self, stem, bx=None):
        if stem in self.binaries:
            blob, entry, _ = self.binaries[stem]
            sig = "pppii" if stem == GEMV else "ppppif"
        else:
            spec = self.es._KERNEL_SPECS[stem]
            sig, bx = spec.sig, spec.bx
            blob = (STOCK / f"{stem}.zebin").read_bytes()
            entry = None  # Stock r1 and affine LayerNorm are single-entry modules.
        key = (stem, bx)
        if key not in self.handles:
            self.handles[key] = NativeKernel(self.lib, self.ctx, self.dev, stem, blob,
                                             entry, sig, bx)
        kernel = self.handles[key]
        self.assertTrue(kernel.handle)
        self.assertEqual(kernel.spill, 0, stem)
        self.assertEqual(kernel.private, 0, stem)
        return kernel

    def run_one(self, kernel, gx):
        torch.xpu.synchronize()
        pipeline(self.lib, self.queue, kernel, gx, 1)

    def test_01_entries_and_isa(self):
        self.assertEqual(Path(self.lib._name), DLL)
        self.assertTrue(self.ctx and self.dev and self.queue)
        self.assertEqual(self.es._rt().kdir, STOCK)
        for stem, (blob, entry, info) in self.binaries.items():
            with self.subTest(stem=stem):
                self.assertTrue(blob.startswith(b"\x7fELF"))
                self.assertIn(stem.encode(), entry)
                self.assertEqual(info["arg_indices"], list(range(5 if stem == GEMV else 6)))
                self.assertFalse(any(info["scratch_sizes"]))
                self.assertTrue(info["grf_count"])
                kernel = self.kernel(stem, 32)
                self.assertGreater(kernel.local, 0)
                asm = (self.work / stem / (".text." + entry.decode() + ".asm")).read_text()
                blocks = sorted(set(re.findall(r"(?:load|store)\.ugm\.[\w.]+", asm)))
                barriers = asm.count("sync.bar")
                mad16 = len(re.findall(r"\bmad\s+\(16\|", asm))
                print(f"\n{stem} local/private/spill={kernel.local}/{kernel.private}/{kernel.spill}"
                      f" ISA {blocks} mad16={mad16} sync.bar={barriers}"
                      f" math.rsqt={asm.count('math.rsqt')}", flush=True)
                self.assertEqual(barriers, 1)
                self.assertTrue(any(op.startswith("load.ugm.d64x") for op in blocks))
                if stem == GEMV:
                    self.assertGreater(mad16, 0)
                else:
                    self.assertIn("math.rsqt", asm)

    def test_02_stock_abi(self):
        specs = {BASE_G: (256, "pppiii"), "gemv_f16_r1": (128, "pppiii"),
                 BASE_N: (128, "ppppif"), "layernorm_bf16_wg64": (64, "ppppifi"),
                 "layernorm_bf16_wg128": (128, "ppppifi")}
        for stem, (bx, sig) in specs.items():
            kernel = self.kernel(stem)
            self.assertEqual(kernel.bx, bx)
            self.assertEqual(kernel.sig, sig)
            self.assertEqual(len(kernel.slots), len(sig))

    def test_03_invalid_shapes_and_arguments(self):
        self.assertEqual(gemv_grid(9, 16), (3, 32))
        self.assertEqual(norm_grid(7, 4096), (7, 128))
        for m, k in ((0, 64), (-1, 64), (3, 0), (3, -16), (7, 17)):
            with self.assertRaises(ValueError):
                gemv_grid(m, k)
        for rows, cols in ((0, 32), (1, 0), (1, 63), (1, 4128)):
            with self.assertRaises(ValueError):
                norm_grid(rows, cols)
        kernel = self.kernel(GEMV, 32)
        with self.assertRaises(ValueError):
            kernel.bind(1, 2)
        t = torch.zeros(32, device="xpu", dtype=torch.bfloat16)
        for bad in (t[1:17], t[::2], t[:0], t.cpu()):
            with self.assertRaises(ValueError):
                kernel.bind(t, bad, t, 1, 16)

    def check_gemv(self, m, k):
        gx, bx = gemv_grid(m, k)
        w = torch.randn(m, k, device="xpu").bfloat16()
        x = torch.randn(k, device="xpu").bfloat16()
        guard = torch.full((m + 32,), -97.0, dtype=w.dtype, device=w.device)
        y = guard[16:-16]
        y.fill_(float("nan"))
        kernel = self.kernel(GEMV, bx)
        kernel.bind(w, x, y, m, k)
        self.run_one(kernel, gx)
        ref = torch.mv(w.float(), x.float())
        self.assertEqual(y.shape, (m,))
        self.assertEqual(y.dtype, torch.bfloat16)
        self.assertTrue(torch.isfinite(y).all().item())
        self.assertTrue((guard[:16] == -97).all().item())
        self.assertTrue((guard[-16:] == -97).all().item())
        rel = ((y.float() - ref).norm() / ref.norm()).item()
        print(f"\nGEMV {m}x{k} rel-L2={rel:.6g}", flush=True)
        self.assertLessEqual(rel, 0.02)

    def test_04_gemv_shapes(self):
        for m, k in ((4096, 4096), (1024, 4096), (768, 1024), (1000, 512)):
            with self.subTest(m=m, k=k):
                self.check_gemv(m, k)

    def test_05_gemv_partial_rows_and_k_tail(self):
        for m, k in ((1, 16), (7, 48), (9, 80), (1003, 544), (17, 4144), (11, 4096)):
            with self.subTest(m=m, k=k):
                self.check_gemv(m, k)

    def check_norm(self, x, weight, bias, eps=1e-5):
        rows, cols = x.shape
        gx, bx = norm_grid(rows, cols)
        guard = torch.full((rows * cols + 32,), -97.0, device=x.device, dtype=x.dtype)
        y = guard[16:-16].view_as(x)
        y.fill_(float("nan"))
        kernel = self.kernel(NORM, bx)
        kernel.bind(x, weight, bias, y, cols, eps)
        self.run_one(kernel, gx)
        ref = torch.nn.functional.layer_norm(x.float(), (cols,), weight.float(), bias.float(), eps)
        self.assertEqual(y.shape, ref.shape)
        self.assertEqual(y.dtype, torch.float16)
        self.assertTrue(y.is_contiguous())
        self.assertTrue(torch.isfinite(y).all().item())
        self.assertTrue((guard[:16] == -97).all().item())
        self.assertTrue((guard[-16:] == -97).all().item())
        error = (y.float() - ref).abs().max().item()
        print(f"\nLayerNorm {rows}x{cols} max-abs={error:.6g}", flush=True)
        self.assertLessEqual(error, 0.02)
        return y.float()

    def test_06_affine_layernorm(self):
        for cols in (64, 512, 1024, 2048, 4096, 672, 32):
            with self.subTest(cols=cols):
                x = torch.randn(32, cols, device="xpu").half()
                w = torch.randn(cols, device="xpu").half()
                b = torch.randn(cols, device="xpu").half()
                self.check_norm(x, w, b)

    def test_07_layernorm_constant_and_small_variance(self):
        x = torch.full((3, 1024), 256.0, device="xpu", dtype=torch.float16)
        w = torch.ones_like(x[0])
        b = torch.zeros_like(w)
        x[1, ::2] += 0.25
        x[2, :512] -= 0.25
        y = self.check_norm(x, w, b, eps=1e-4)
        self.assertEqual(y[0].abs().max().item(), 0.0)
        self.assertLess(y.mean(dim=1).abs().max().item(), 1e-4)
        self.assertGreater(y[1:].square().mean(dim=1).min().item(), 0.99)

    def benchmark(self, jobs, repeats=5):
        # Bind and resolve all handles before warming up. Alternate order to
        # limit clock/temperature bias, and compare medians of batch averages.
        torch.xpu.synchronize()
        samples = {k.stem: [] for k, _ in jobs}
        for kernel, gx in jobs:
            pipeline(self.lib, self.queue, kernel, gx, 12)
        for i in range(repeats):
            for kernel, gx in (reversed(jobs) if i % 2 else jobs):
                us = pipeline(self.lib, self.queue, kernel, gx, 200)
                samples[kernel.stem].append(us)
        return {name: median(values) for name, values in samples.items()}

    def test_08_gemv_pipeline(self):
        m, k = 4096, 4096
        gx, bx = gemv_grid(m, k)
        w = torch.randn(m, k, device="xpu").bfloat16()
        x = torch.randn(k, device="xpu").bfloat16()
        y = torch.full((m,), float("nan"), device="xpu", dtype=w.dtype)
        old, opt = self.kernel(BASE_G), self.kernel(GEMV, bx)
        old.bind(w, x, y.clone(), m, k, 1)
        opt.bind(w, x, y, m, k)
        f16 = self.kernel("gemv_f16_r1")
        f16.bind(w.half(), x.half(), y.half(), m, k, 1)
        times = self.benchmark([(old, (m + 15) // 16), (opt, gx), (f16, (m + 7) // 8)])
        print("\nGEMV 4096x4096 B=1, native pipeline us (median of 5 x 200)"
              "\n  bf16_r1  bf16_lab   speedup    f16_r1"
              f"\n{times[BASE_G]:9.2f} {times[GEMV]:9.2f} {times[BASE_G]/times[GEMV]:8.3f}x"
              f" {times[f16.stem]:9.2f}", flush=True)
        ref = torch.mv(w.float(), x.float())
        for kernel in (old, opt, f16):
            out = kernel.args[2].float()
            self.assertLessEqual(((out - ref).norm() / ref.norm()).item(), 0.02, kernel.stem)
        self.assertLess(times[GEMV], times[BASE_G], times)

    def test_09_layernorm_pipeline(self):
        print("\nLayerNorm native pipeline us (median of 5 x 200)"
              "\n  rows  cols     f16_wb    f16_lab   speedup   bf16_wg    bf16_us")
        rows = 32
        for cols in (64, 512, 1024, 2048, 4096):
            gx, bx = norm_grid(rows, cols)
            x = torch.randn(rows, cols, device="xpu").half()
            w = torch.ones_like(x[0])
            b = torch.randn_like(w) * 0.125
            y = torch.full_like(x, float("nan"))
            old, opt = self.kernel(BASE_N), self.kernel(NORM, bx)
            bf = self.kernel("layernorm_bf16_wg64" if cols <= 1024 else "layernorm_bf16_wg128")
            old.bind(x, w, b, y.clone(), cols, 1e-5)
            opt.bind(x, w, b, y, cols, 1e-5)
            bf.bind(x.bfloat16(), w.bfloat16(), b.bfloat16(), y.bfloat16(), cols, 1e-5, 3)
            times = self.benchmark([(old, gx), (opt, gx), (bf, gx)])
            print(f"{rows:6} {cols:5} {times[BASE_N]:10.2f} {times[NORM]:10.2f}"
                  f" {times[BASE_N]/times[NORM]:8.3f}x {bf.bx:9} {times[bf.stem]:10.2f}",
                  flush=True)
            for kernel in (old, opt, bf):
                data, weight, bias, out = kernel.args[:4]
                ref = torch.nn.functional.layer_norm(data.float(), (cols,), weight.float(),
                                                     bias.float(), 1e-5)
                self.assertLessEqual((out.float() - ref).abs().max().item(),
                                     0.04 if kernel is bf else 0.02, kernel.stem)

    def test_10_gemv_masked_rows_minimum_alignment(self):
        # Offset all buffers by 16 bytes. In the last group either one or
        # three rows are valid, and the last valid row must still be written.
        k = 512
        for m in (63, 1001):
            with self.subTest(m=m):
                gx, bx = gemv_grid(m, k)
                self.assertEqual(4 * gx - m, 1 if m == 63 else 3)
                w = torch.randn(m * k + 8, device="xpu").bfloat16()[8:].view(m, k)
                x = torch.randn(k + 8, device="xpu").bfloat16()[8:]
                buf = torch.full((m + 24,), -97.0, device="xpu", dtype=w.dtype)
                y = buf[8:8 + m]
                y.fill_(float("nan"))
                for t in (w, x, y):
                    self.assertEqual(t.data_ptr() % 32, 16)
                kernel = self.kernel(GEMV, bx)
                kernel.bind(w, x, y, m, k)
                self.run_one(kernel, gx)
                self.assertTrue((buf[:8] == -97).all().item())
                self.assertTrue((buf[8 + m:] == -97).all().item())
                torch.testing.assert_close(y.float(), torch.mv(w.float(), x.float()),
                                           rtol=0.005, atol=1e-4)

    def test_11_gemv_k_sweep(self):
        for k in (512, 1024, 2048, 8192):
            with self.subTest(k=k):
                self.check_gemv(1001, k)

    def test_12_gemv_zero_and_scaled_operands(self):
        m, k = 63, 2048
        gx, bx = gemv_grid(m, k)
        kernel = self.kernel(GEMV, bx)
        w0 = torch.randn(m, k, device="xpu")
        x0 = torch.randn(k, device="xpu")
        for sw, sx in ((0, 0), (0, 10), (10, 0), (1e-4, 1e-4), (10, 10), (1e-4, 10)):
            with self.subTest(weight_scale=sw, input_scale=sx):
                w, x = (w0 * sw).bfloat16(), (x0 * sx).bfloat16()
                y = torch.full((m,), float("nan"), device="xpu", dtype=w.dtype)
                kernel.bind(w, x, y, m, k)
                self.run_one(kernel, gx)
                self.assertTrue(torch.isfinite(y).all().item())
                if not sw or not sx:
                    self.assertEqual(torch.count_nonzero(y).item(), 0)
                else:
                    ref = torch.mv(w.float(), x.float())
                    self.assertGreater(ref.norm().item(), 0)
                    self.assertLessEqual(((y.float() - ref).norm() / ref.norm()).item(), 0.02)

    def test_13_layernorm_input_scales(self):
        rows, cols = 7, 2048
        x = torch.randn(rows, cols, device="xpu")
        w = torch.linspace(0.5, 1.5, cols, device="xpu").half()
        bias = torch.randn_like(w)
        for scale in (0.0, 1e-4, 10.0):
            with self.subTest(scale=scale):
                y = self.check_norm((x * scale).half(), w, bias)
                if not scale:
                    self.assertTrue(torch.equal(y, bias.float().expand_as(y)))

    def test_14_gemv_stock_elementwise(self):
        m, k = 1001, 4096
        gx, bx = gemv_grid(m, k)
        w = torch.randn(m, k, device="xpu").bfloat16()
        x = torch.randn(k, device="xpu").bfloat16()
        ref = torch.mv(w.float(), x.float())
        old, opt = self.kernel(BASE_G), self.kernel(GEMV, bx)
        baseline = torch.full((m,), float("nan"), device="xpu", dtype=w.dtype)
        lab = baseline.clone()
        old.bind(w, x, baseline, m, k, 1)
        opt.bind(w, x, lab, m, k)
        self.run_one(old, (m + 15) // 16)
        self.run_one(opt, gx)
        for out in (baseline, lab):
            torch.testing.assert_close(out.float(), ref, rtol=0.005, atol=2e-4)
        # Different FP32 reduction orders may round across a BF16 boundary.
        torch.testing.assert_close(lab.float(), baseline.float(), rtol=0.008, atol=4e-4)

    def test_15_layernorm_stock_elementwise(self):
        rows, cols = 17, 1024
        gx, bx = norm_grid(rows, cols)
        x = torch.randn(rows, cols, device="xpu").half()
        w, b = torch.randn_like(x[0]), torch.randn_like(x[0])
        ref = torch.nn.functional.layer_norm(x.float(), (cols,), w.float(), b.float(), 1e-5)
        old, opt = self.kernel(BASE_N), self.kernel(NORM, bx)
        baseline = torch.full_like(x, float("nan"))
        lab = baseline.clone()
        for kernel, out in ((old, baseline), (opt, lab)):
            kernel.bind(x, w, b, out, cols, 1e-5)
            self.run_one(kernel, gx)
            torch.testing.assert_close(out.float(), ref, rtol=0, atol=0.02)
        torch.testing.assert_close(lab.float(), baseline.float(), rtol=0, atol=0.02)

    def test_16_gemv_alternating_replay(self):
        # Interleave torch copies and native launches on the same queue.
        # Keep every result, so stale intermediate outputs cannot go unnoticed.
        m, k = 63, 8192
        gx, bx = gemv_grid(m, k)
        kernel = self.kernel(GEMV, bx)
        w = torch.randn(m, k, device="xpu").bfloat16()
        inputs = torch.randn(2, k, device="xpu").bfloat16()
        refs = torch.stack([torch.mv(w.float(), v.float()) for v in inputs])
        self.assertGreater((refs[0] - refs[1]).norm().item(), 1.0)
        x = torch.empty_like(inputs[0])
        y = torch.full((m,), float("nan"), device="xpu", dtype=w.dtype)
        history = torch.empty((32, m), device="xpu", dtype=y.dtype)
        kernel.bind(w, x, y, m, k)
        for i, snapshot in enumerate(history):
            x.copy_(inputs[i % 2])
            self.assertEqual(self.lib.a770_lb_launch(self.queue, kernel.handle, gx), 0)
            snapshot.copy_(y)
        torch.xpu.synchronize()
        torch.testing.assert_close(history.float(), refs.repeat(16, 1), rtol=0.005, atol=2e-4)
        self.assertTrue(torch.equal(history[2:], history[:-2]))

    def test_17_layernorm_constant_ragged_tiles(self):
        # A constant row has zero variance and must produce the bias exactly,
        # even when the count of active tiles has a non-binary reciprocal.
        for cols in (96, 672, 1312, 4064):
            with self.subTest(cols=cols):
                values = torch.tensor([10, -1000, 8192, 65504], device="xpu", dtype=torch.float16)
                x = values[:, None].expand(-1, cols).contiguous()
                w, b = torch.ones_like(x[0]), torch.zeros_like(x[0])
                gx, bx = norm_grid(x.size(0), cols)
                kernel = self.kernel(NORM, bx)
                y = torch.full_like(x, float("nan"))
                kernel.bind(x, w, b, y, cols, 1e-5)
                self.run_one(kernel, gx)
                self.assertEqual(y.float().abs().max().item(), 0.0)

    def test_18_layernorm_outlier_tiles(self):
        # Put the only outlier at either end of a nearly constant row. The
        # variance must stay accurate independently of the tile used as origin.
        for cols in (1312, 4096):
            with self.subTest(cols=cols):
                x = torch.full((2, cols), 10.0, device="xpu", dtype=torch.float16)
                x[0, :32] = -512
                x[1, -32:] = -512
                y = self.check_norm(x, torch.ones_like(x[0]), torch.zeros_like(x[0]))
                self.assertLess(y.mean(dim=1).abs().max().item(), 1e-3)
                self.assertLess((y.square().mean(dim=1) - 1).abs().max().item(), 0.002)

    def test_19_layernorm_alternating_replay(self):
        rows, cols, pairs = 5, 1312, 8
        gx, bx = norm_grid(rows, cols)
        kernel = self.kernel(NORM, bx)
        inputs = torch.randn(2, rows, cols, device="xpu").half()
        weights = torch.randn(2, cols, device="xpu").half()
        biases = torch.randn_like(weights)
        refs = torch.stack([torch.nn.functional.layer_norm(v.float(), (cols,), w.float(),
                                                           b.float(), 1e-5)
                            for v, w, b in zip(inputs, weights, biases)])
        x = torch.empty_like(inputs[0])
        w, b = torch.empty_like(weights[0]), torch.empty_like(biases[0])
        y = torch.full_like(x, float("nan"))
        history = torch.empty((2 * pairs, rows, cols), device=x.device, dtype=x.dtype)
        kernel.bind(x, w, b, y, cols, 1e-5)
        for i, snapshot in enumerate(history):
            x.copy_(inputs[i % 2])
            w.copy_(weights[i % 2])
            b.copy_(biases[i % 2])
            self.assertEqual(self.lib.a770_lb_launch(self.queue, kernel.handle, gx), 0)
            snapshot.copy_(y)
        torch.xpu.synchronize()
        self.assertFalse(torch.equal(history[0], history[1]))
        self.assertTrue(torch.equal(history[2:], history[:-2]))
        torch.testing.assert_close(history.float(), refs.repeat(pairs, 1, 1), rtol=0, atol=0.02)


if __name__ == "__main__":
    unittest.main()
