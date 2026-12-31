r"""Standalone DG2 fused FP16 residual add + LayerNorm lab.

One work-group per row (gx = rows, BX = 64). Inputs and output are contiguous
16-byte-aligned FP16 XPU tensors. Matrix widths are multiples of 16 in
16 <= cols <= 4096, with one FP16 weight and bias per column. Both operands
are promoted before addition. The group caches deviations from the first
FP32 sum, computes the mean and biased variance in those coordinates and
rounds the affine result to FP16.

Use launch_fused_add_ln(x, res, w, b, eps, runner=runner, out=optional_buffer)
with a TorchL0Runner for the current XPU. It accepts widths such as 48, requires
finite positive FP32 eps and a disjoint output, and returns the result tensor.
Unsupported inputs return None before submission. Level Zero errors propagate.

From the worktree root with the deployed bin on PATH and CUDA_A770_BIN_DIR
pointing to it, clear PYTHONHOME, set PYTHONPATH to this worktree's python
directory and TEMP and TMP to G:\xluda-esimd\tmp. Set PYTHONDONTWRITEBYTECODE=1
and run under the shared lock from cmd.exe:
  python -B G:\xluda-esimd\gpu_lock.py --wait-timeout 1800 --cmd-timeout 600 -- ^
    G:\cuda-a770-testbed\venvs\xpu-daily\Scripts\python.exe -B -X utf8 ^
    -m unittest discover -s tests/esimd_bridge -p "test_fused_add_ln_lab.py" -v

Compile once per test process in the isolated lab. Launch the native ELF on
a synchronous immediate command list in the current PyTorch XPU context.
"""
import ctypes as C
from functools import cache
import importlib.util
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "src/esimd_kernels/fused_add_ln_f16.cpp"
LAB = Path(r"G:\xluda-esimd\tmp\EXT09_FUSED_ADD_LN_LAB\fused_add_ln_lab")
ZEBIN = LAB / "fused_add_ln_f16.zebin"
BX = 64


def _build_tools():
    name = "_fused_add_ln_build_tools"
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts/build_esimd_kernels.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@cache
def _build():
    """Mirror build_target locally without touching its build tree or manifest."""
    os.makedirs(LAB, exist_ok=True)
    tools = _build_tools()

    def run(stage, args, product):
        log = LAB / f"{stage}.log"
        # A previous run may have populated this directory. Require fresh output.
        previous = product.stat().st_mtime_ns if product.is_file() else None
        try:
            rc, output = tools.run_cmd(args, LAB, log)
        except (OSError, subprocess.TimeoutExpired) as exc:
            tail = str(getattr(exc, "output", ""))[-2000:]
            raise RuntimeError(f"{stage} failed: {exc}\n{tail}") from exc
        stat = product.stat() if product.is_file() else None
        if rc or not stat or not stat.st_size or stat.st_mtime_ns == previous:
            raise RuntimeError(
                f"{stage} failed (rc={rc}, expected fresh {product}, log {log})\n{output[-2000:]}"
            )
        return output

    bc0, bc1, bc2 = (LAB / f"step{i}.bc" for i in range(3))
    run("1_icpx", [tools.ICPX, "-fsycl", "-fsycl-targets=spir64_gen", "-fsycl-device-only",
                   "-O3", "-std=c++17", "-c", SOURCE, "-o", bc0], bc0)
    run("1b_link", [tools.LLVM_LINK, bc0, "-o", bc1, "--suppress-warnings"], bc1)
    libs = sorted(tools.CLIB_DIR.glob("libsycl-*.bc"))
    if not libs:
        raise RuntimeError(f"No SYCL device libraries in {tools.CLIB_DIR}")
    run("1c_link_libs", [tools.LLVM_LINK, "-only-needed", bc1, *libs,
                         "-o", bc2, "--suppress-warnings"], bc2)
    table = LAB / "postlink.table"
    run("2_postlink", [
        tools.SPL, "-O2", "-device-globals", "-properties", "-spec-const=emulation",
        "-split=source", "-emit-only-kernels-as-entry-points", "-emit-param-info",
        "-symbols", "-emit-exported-symbols", "-emit-imported-symbols",
        "-split-esimd", "-lower-esimd", "-out-dir", LAB, "-o", table.name, bc2,
    ], table)

    entries = []
    for i, line in enumerate(table.read_text(encoding="utf-8").splitlines()):
        if not line.strip() or line.startswith("["):
            continue
        code = LAB / line.split("|")[0].strip()
        spv = LAB / f"mod{i}.spv"
        run(f"3_spirv_{i}", [tools.LLVM_SPIRV, code, "-o", spv, *tools.SPIRV_FLAGS], spv)
        entries.extend((name, spv) for name in tools.entry_point_names(spv.read_bytes()))
    if len(entries) != 1 or not entries[0][0].startswith("_Z"):
        raise RuntimeError(f"Expected one mangled SPIR-V entry, got {entries}")
    entry, spv = entries[0]

    native = LAB / "fused_add_ln_f16.bin"
    log = run("4_ocloc", [tools.OCLOC, "compile", "-file", spv, "-device", "dg2",
                          "-spirv_input", "-output", native.with_suffix(""), "-output_no_suffix"], native)
    if native.read_bytes()[:4] != b"\x7fELF":
        raise RuntimeError(f"Expected native DG2 ELF at {native}\n{log[-2000:]}")
    shutil.copyfile(native, ZEBIN)
    dump = LAB / "disasm"
    run("5_disasm", [tools.OCLOC, "disasm", "-file", ZEBIN, "-dump", dump], dump / ".ze_info")
    info = tools.parse_ze_info(dump)
    spill = max(map(int, re.findall(r"Spill memory used\s*=\s*(\d+)", log)), default=0)
    if spill or any(info["scratch_sizes"]) or info["arg_indices"] != list(range(7)):
        raise RuntimeError(f"Unexpected kernel metadata: spill={spill}, {info}\n{log[-2000:]}")
    return entry, spv, info, spill


# Level Zero ABI on Windows x64. The SYCL queue owns the borrowed context.
P, U = C.c_void_p, C.c_uint32


class _ModuleDesc(C.Structure):
    _fields_ = [("stype", U), ("next", P), ("format", U), ("size", C.c_size_t),
                ("binary", C.c_char_p), ("flags", P), ("constants", P)]


class _KernelDesc(C.Structure):
    _fields_ = [("stype", U), ("next", P), ("flags", U), ("name", C.c_char_p)]


class _QueueDesc(C.Structure):
    _fields_ = [("stype", U), ("next", P), ("ordinal", U), ("index", U),
                ("flags", U), ("mode", U), ("priority", U)]


class _AllocationProperties(C.Structure):
    _fields_ = [("stype", U), ("next", P), ("type", U), ("id", C.c_uint64),
                ("page_size", C.c_uint64)]


class _KernelProperties(C.Structure):
    _fields_ = [("stype", U), ("next", P), ("num_args", U), ("required_group", U * 3),
                ("required_subgroups", U), ("required_subgroup_size", U),
                ("max_subgroup_size", U), ("max_subgroups", U), ("local_mem", U),
                ("private_mem", U), ("spill_mem", U), ("uuid", C.c_ubyte * 32)]


def _check(result, func, args):
    if result:
        raise RuntimeError(f"{func.__name__} failed with {result:#010x}")
    return result


def _level_zero():
    ze = C.WinDLL(r"C:\Windows\System32\ze_loader.dll")
    for name, types in {
        "zeMemGetAllocProperties": [P, P, P, C.POINTER(P)],
        "zeModuleCreate": [P, P, P, C.POINTER(P), P],
        "zeModuleDestroy": [P],
        "zeKernelCreate": [P, P, C.POINTER(P)],
        "zeKernelDestroy": [P],
        "zeKernelGetProperties": [P, P],
        "zeKernelSetGroupSize": [P, U, U, U],
        "zeKernelSetArgumentValue": [P, U, C.c_size_t, P],
        "zeCommandListCreateImmediate": [P, P, P, C.POINTER(P)],
        "zeCommandListAppendLaunchKernel": [P, P, P, P, U, P],
        "zeCommandListDestroy": [P],
    }.items():
        fn = getattr(ze, name)
        fn.argtypes, fn.restype, fn.errcheck = types, U, _check
    return ze


def _torch_context(queue):
    # Use the SYCL runtime already loaded by torch. On MSVC x64 the hidden
    # context return buffer follows the queue's this pointer.
    handle = C.WinDLL("kernel32").GetModuleHandleW
    handle.argtypes, handle.restype = [C.c_wchar_p], P
    sycl = handle("sycl8.dll")
    if not sycl:
        raise RuntimeError("PyTorch has no loaded sycl8.dll")
    lib = C.CDLL("sycl8.dll", handle=sycl)
    get_context = lib["?get_context@queue@_V1@sycl@@QEBA?AVcontext@23@XZ"]
    get_context.argtypes, get_context.restype = [P, P], None
    native = lib["?getNative@context@_V1@sycl@@AEBA_KXZ"]
    native.argtypes, native.restype = [P], P
    ctx = C.create_string_buffer(64)
    get_context(queue, ctx)
    ptr = native(ctx)
    destroy = getattr(lib, "??1context@_V1@sycl@@QEAA@XZ", None)
    if destroy:
        destroy.argtypes, destroy.restype = [P], None
        destroy(ctx)
    if not ptr:
        raise RuntimeError("Null Level Zero context on torch stream")
    return ptr


class TorchL0Runner:
    """Keep one module, kernel and synchronous immediate list for the suite."""

    def __init__(self, entry, cleanup):
        sample = torch.empty(1, device="xpu")
        self.device = sample.device
        self.stream = torch.xpu.current_stream()
        ctx = _torch_context(self.stream.sycl_queue)
        self.ze = ze = _level_zero()
        dev = P()
        alloc = _AllocationProperties(0x17)
        ze.zeMemGetAllocProperties(ctx, sample.data_ptr(), C.byref(alloc), C.byref(dev))
        if not dev:
            raise RuntimeError("No Level Zero device for torch XPU allocation")

        blob = ZEBIN.read_bytes()
        md = _ModuleDesc(0x1B, None, 1, len(blob), blob)  # ZE_MODULE_FORMAT_NATIVE
        module = P()
        ze.zeModuleCreate(ctx, dev, C.byref(md), C.byref(module), None)
        cleanup(ze.zeModuleDestroy, module)
        kd = _KernelDesc(0x1D, None, 0, entry.encode("ascii"))
        self.kernel = P()
        ze.zeKernelCreate(module, C.byref(kd), C.byref(self.kernel))
        cleanup(ze.zeKernelDestroy, self.kernel)
        self.props = _KernelProperties(0x1E)
        ze.zeKernelGetProperties(self.kernel, C.byref(self.props))
        if self.props.num_args != 7:
            raise RuntimeError(f"Expected seven native arguments, got {self.props.num_args}")
        ze.zeKernelSetGroupSize(self.kernel, BX, 1, 1)

        qd = _QueueDesc(0x0E, mode=1)  # compute ordinal 0, ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS
        self.commands = P()
        ze.zeCommandListCreateImmediate(ctx, dev, C.byref(qd), C.byref(self.commands))
        cleanup(ze.zeCommandListDestroy, self.commands)

    def _validate(self, x, res, w, b, out, eps):
        inputs = (x, res, w, b)
        tensors = inputs if out is None else (*inputs, out)
        for t in tensors:
            if not isinstance(t, torch.Tensor) or t.layout != torch.strided or t.is_nested:
                raise TypeError("expected dense tensors")
            if t.dtype != torch.float16 or t.device != self.device:
                raise TypeError("expected FP16 tensors on the current XPU")
        if x.ndim != 2:
            raise ValueError("x must be a matrix")
        rows, cols = x.shape
        if not 1 <= rows <= 0xFFFFFFFF or not 16 <= cols <= 4096 or cols % 16:
            raise ValueError("invalid rows or cols")
        if (res.shape != x.shape or (out is not None and out.shape != x.shape)
                or w.shape != (cols,) or b.shape != (cols,)):
            raise ValueError("incompatible tensor shapes")
        for t in tensors:
            if t.is_neg() or not t.is_contiguous() or not t.data_ptr() or t.data_ptr() % 16:
                raise ValueError("expected contiguous, 16-byte aligned tensors")
        if out is not None:
            # Overlap with another row or a shared affine vector can race across groups.
            start = out.data_ptr()
            end = start + out.nbytes
            if any(t.data_ptr() < end and start < t.data_ptr() + t.nbytes for t in inputs):
                raise ValueError("output overlaps an input")
        if type(eps) not in (float, int):
            raise TypeError("eps must be a real scalar")
        eps = C.c_float(eps).value
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("eps must be finite and positive in FP32")
        return eps

    def launch(self, x, res, w, b, out, eps):
        """Strict entry for tests that check individual validation errors."""
        eps = self._validate(x, res, w, b, out, eps)
        return self._submit(x, res, w, b, out, eps)

    def _submit(self, x, res, w, b, out, eps):
        if out is None:
            out = torch.empty_like(x)
        rows, cols = x.shape
        tensors = (x, res, w, b, out)
        # Exact native ABI: 0 x, 1 res, 2 w, 3 b, 4 out, 5 cols (i32), 6 eps (f32).
        args = [("ptr", t.data_ptr()) for t in tensors] + [("i32", cols), ("f32", eps)]
        types = {"ptr": P, "i32": C.c_int32, "f32": C.c_float}
        for i, (kind, value) in enumerate(args):
            arg = types[kind](value)
            self.ze.zeKernelSetArgumentValue(self.kernel, i, C.sizeof(arg), C.byref(arg))
        # Finish torch producers before using our own list. Synchronous append
        # completes the kernel before the next torch consumer or argument change.
        torch.xpu.current_stream(self.device).synchronize()
        groups = (U * 3)(rows, 1, 1)
        self.ze.zeCommandListAppendLaunchKernel(self.commands, self.kernel, groups, None, 0, None)
        return out


def launch_fused_add_ln(x, res, w, b, eps, *, runner, out=None):
    """Return None for unsupported inputs. Never hide a failed device launch."""
    try:
        eps = runner._validate(x, res, w, b, out, eps)
    except (TypeError, ValueError, OverflowError):
        return None
    return runner._submit(x, res, w, b, out, eps)


class FusedAddLayerNormLab(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.entry, cls.spv, cls.info, cls.spill = _build()
        if not torch.xpu.is_available():
            raise unittest.SkipTest("PyTorch XPU unavailable")
        cls.runner = TorchL0Runner(cls.entry, cls.addClassCleanup)

    def test_compiled_entry_and_resources(self):
        self.assertTrue(self.spv.is_file())
        self.assertTrue(self.entry.startswith("_Z"))
        self.assertTrue(ZEBIN.is_file())
        self.assertGreater(ZEBIN.stat().st_size, 4)
        self.assertEqual(ZEBIN.read_bytes()[:4], b"\x7fELF")
        self.assertEqual(self.info["arg_indices"], list(range(7)))
        self.assertFalse(any(self.info["scratch_sizes"]))
        self.assertEqual(self.spill, 0)
        props = self.runner.props
        self.assertEqual(props.num_args, 7)
        self.assertEqual(props.private_mem, 0)
        self.assertEqual(props.spill_mem, 0)
        self.assertGreater(props.local_mem, 0)
        self.assertLessEqual(props.local_mem, 65536)

    def _inputs(self, rows, cols, *, offset=0.0, identity=False):
        rng = torch.Generator().manual_seed(rows * 4096 + cols)
        x = torch.randn(rows, cols, generator=rng) + offset
        res = torch.randn(rows, cols, generator=rng)
        w = torch.ones(cols) if identity else 1 + 0.3 * torch.randn(cols, generator=rng)
        b = torch.zeros(cols) if identity else 0.4 * torch.randn(cols, generator=rng)
        return tuple(t.to(device="xpu", dtype=torch.float16) for t in (x, res, w, b))

    def _check_output(self, x, res, w, b, eps, out=None):
        ref = F.layer_norm(x.float() + res.float(), (x.size(1),),
                           w.float(), b.float(), eps).to(torch.float16)
        if out is None:
            out = torch.empty_like(x)
        out.fill_(float("nan"))
        self.runner.launch(x, res, w, b, out, eps)
        self._assert_result(x, out, ref)
        return out

    def _assert_result(self, x, out, ref):
        self.assertIsNotNone(out)
        self.assertEqual(out.shape, ref.shape)
        self.assertEqual(out.dtype, torch.float16)
        self.assertEqual(out.device, x.device)
        self.assertTrue(torch.isfinite(out).all().item())
        error = (out.float() - ref.float()).abs()
        self.assertLessEqual(error.max().item(), 0.02)
        self.assertLess(error.mean().item(), 5e-3)
        # Relative L2 avoids dividing by individual outputs close to zero.
        self.assertLessEqual(error.norm().item(), 5e-3 * ref.float().norm().item() + 1e-6)

    def test_affine_shapes_and_eps(self):
        for rows, cols in [(1, 64), (8, 256), (33, 1024), (4, 2048), (3, 4096)]:
            inputs = self._inputs(rows, cols)
            for eps in (1e-5, 1e-6):
                with self.subTest(rows=rows, cols=cols, eps=eps):
                    self._check_output(*inputs, eps)

    def test_identity_affine_row_statistics(self):
        inputs = self._inputs(9, 768, identity=True)
        y = self._check_output(*inputs, 1e-5).float()
        self.assertLess(y.mean(dim=1).abs().max().item(), 2e-2)
        self.assertLess((y.var(dim=1, unbiased=False) - 1).abs().max().item(), 2e-2)

    def test_large_mean(self):
        for offset in (5.0, 1024.0):
            with self.subTest(offset=offset):
                inputs = self._inputs(7, 2048, offset=offset, identity=True)
                y = self._check_output(*inputs, 1e-6).float()
                self.assertLess(y.mean(1).abs().max().item(), 0.002)
                self.assertGreater(y.var(1, unbiased=False).min().item(), 0.99)

    def test_add_in_fp32_before_normalizing(self):
        x, res, w, b = self._inputs(3, 64, identity=True)
        x.fill_(64)
        res[:, ::2] = 1 / 512
        res[:, 1::2] = -1 / 512
        # FP16 addition discards these residuals. It is a negative control only.
        rounded = F.layer_norm((x + res).float(), (64,), w.float(), b.float(), 1e-5).half()
        self.assertTrue(torch.equal(x + res, x))
        self.assertLess(rounded.abs().max().item(), 0.01)
        y = self._check_output(x, res, w, b, 1e-5)
        self.assertGreater((y - rounded).abs().min().item(), 0.5)
        small_eps = self._check_output(x, res, w, b, 1e-6)
        self.assertGreater((small_eps - y).abs().min().item(), 0.3)

    def test_constant_rows_reduce_to_bias(self):
        x, res, w, b = self._inputs(2, 80)
        x[0].fill_(8)
        x[1].fill_(-8)
        res.fill_(0.5)
        y = self._check_output(x, res, w, b, 1e-6)
        self.assertTrue(torch.equal(y[0], b))
        self.assertTrue(torch.equal(y[1], b))

    def test_constant_large_offset_and_small_residual(self):
        # Repeatedly accumulating 1024 + a small FP16 residual can perturb
        # the FP32 mean enough for rsqrt(eps) to amplify the error.
        x, res, w, b = self._inputs(2, 4096, identity=True)
        x.fill_(1024)
        res[0].fill_(0.005)
        res[1].fill_(0.1)
        y = self._check_output(x, res, w, b, 1e-6)
        self.assertEqual(y.abs().max().item(), 0.0)

    def test_constant_rows_with_partial_waves(self):
        # On these constant rows the XPU torch reduction can round the mean
        # by one FP32 ulp at 1024. Cross-check the exact zero against torch's
        # CPU LayerNorm as well. The output always comes from the L0 kernel.
        for cols in (80, 1008, 4080):
            with self.subTest(cols=cols):
                x, res, w, b = self._inputs(2, cols, identity=True)
                x.fill_(1024)
                res[0].fill_(0.005)
                res[1].fill_(0.1)
                out = torch.full_like(x, float("nan"))
                self.runner.launch(x, res, w, b, out, 1e-6)
                ref = F.layer_norm(x.cpu().float() + res.cpu().float(), (cols,),
                                   w.cpu().float(), b.cpu().float(), 1e-6).half()
                self.assertEqual(out.abs().max().item(), 0.0)
                self.assertTrue(torch.equal(out.cpu(), ref))

    def test_aligned_slices_and_guard_regions(self):
        # Includes fewer columns than threads and incomplete waves of 16-wide stores.
        for cols in (16, 48, 64, 80, 1040, 4080):
            with self.subTest(cols=cols):
                original = self._inputs(5, cols)
                buffers = []
                views = []
                for src in (*original, original[0]):  # output has the same shape as x
                    buf = torch.full((src.numel() + 16,), -777., dtype=src.dtype, device="xpu")
                    view = buf[8:-8].view_as(src)
                    self.assertEqual(view.storage_offset(), 8)
                    self.assertEqual(view.data_ptr() % 16, 0)
                    self.assertTrue(view.is_contiguous())
                    buffers.append(buf)
                    views.append(view)
                for view, src in zip(views, original):
                    view.copy_(src)
                self._check_output(*views[:4], 1e-5, out=views[4])
                for buf in buffers:
                    self.assertTrue((buf[:8] == -777).all().item())
                    self.assertTrue((buf[-8:] == -777).all().item())
                for view, src in zip(views, original):
                    self.assertTrue(torch.equal(view, src))

    def test_five_repeated_launches(self):
        inputs = self._inputs(33, 1008)
        out = torch.empty_like(inputs[0])
        first = self._check_output(*inputs, 1e-6, out=out).clone()
        for i in range(4):
            with self.subTest(repeat=i + 2):
                self._check_output(*inputs, 1e-6, out=out)
                self.assertTrue(torch.equal(out, first))

    def test_invalid_dimensions(self):
        for shape in [(0, 64), (1, 0), (1, 8), (2, 63), (2, 65), (1, 4112)]:
            with self.subTest(shape=shape):
                inputs = self._inputs(*shape)
                with self.assertRaisesRegex(ValueError, "rows or cols"):
                    self.runner.launch(*inputs, torch.empty_like(inputs[0]), 1e-5)
        x, res, w, b = self._inputs(2, 64)
        out = torch.empty_like(x)
        with self.assertRaisesRegex(ValueError, "matrix"):
            self.runner.launch(x[0], res, w, b, out, 1e-5)
        for i in range(1, 5):
            args = [x, res, w, b, out]
            args[i] = args[i][:-1]
            with self.assertRaisesRegex(ValueError, "shapes"):
                self.runner.launch(*args, 1e-5)

    def test_invalid_storage_and_eps(self):
        x, res, w, b = self._inputs(3, 64)
        out = torch.empty_like(x)
        with self.assertRaisesRegex(TypeError, "FP16"):
            self.runner.launch(x, res, w.float(), b, out, 1e-5)
        with self.assertRaisesRegex(TypeError, "XPU"):
            self.runner.launch(x, res, w, b.cpu(), out, 1e-5)
        with self.assertRaisesRegex(ValueError, "contiguous"):
            self.runner.launch(x, res.t().contiguous().t(), w, b, out, 1e-5)
        unaligned = torch.empty(x.numel() + 1, device="xpu", dtype=x.dtype)[1:].view_as(x)
        self.assertNotEqual(unaligned.data_ptr() % 16, 0)
        with self.assertRaisesRegex(ValueError, "aligned"):
            self.runner.launch(x, res, w, b, unaligned, 1e-5)
        for eps in (0.0, -1e-5, float("nan"), float("inf"), 1e-60):
            with self.subTest(eps=eps), self.assertRaisesRegex(ValueError, "eps"):
                self.runner.launch(x, res, w, b, out, eps)

    def _assert_rejected(self, x, res, w, b, eps=1e-5, out=None):
        # Intercept the entire submission path, including argument binding.
        with patch.object(self.runner, "_submit") as submit:
            result = launch_fused_add_ln(x, res, w, b, eps, runner=self.runner, out=out)
            submit.assert_not_called()
            self.assertIsNone(result)

    def test_wrapper_supported_widths(self):
        for cols in (16, 32, 48, 112, 2032, 4096):
            with self.subTest(cols=cols):
                x, res, w, b = self._inputs(7, cols)
                out = torch.full_like(x, float("nan"))
                got = launch_fused_add_ln(x, res, w, b, 1e-6, runner=self.runner, out=out)
                self.assertIs(got, out)
                ref = F.layer_norm(x.float() + res.float(), (cols,), w.float(), b.float(), 1e-6)
                self._assert_result(x, got, ref.half())

    def test_wrapper_rejects_widths_without_submission(self):
        for cols in (0, 8, 15, 17, 47, 49, 4095, 4097, 4112):
            with self.subTest(cols=cols):
                inputs = self._inputs(2, cols)
                out = torch.full_like(inputs[0], 37)
                self._assert_rejected(*inputs, out=out)
                self.assertTrue((out == 37).all().item())
        self._assert_rejected(*self._inputs(0, 48))

    def test_wrapper_rejects_noncontiguous_tensors(self):
        inputs = self._inputs(3, 48)
        for index in range(5):
            with self.subTest(index=index):
                args = [*inputs, torch.empty_like(inputs[0])]
                t = args[index]
                backing = torch.empty((*t.shape, 2), dtype=t.dtype, device=t.device)
                args[index] = backing[..., 0]
                self.assertEqual(args[index].data_ptr() % 16, 0)
                self.assertFalse(args[index].is_contiguous())
                self._assert_rejected(*args[:4], out=args[4])

    def test_wrapper_rejects_invalid_arguments(self):
        x, res, w, b = self._inputs(3, 48)
        self._assert_rejected(x[0], res, w, b)
        self._assert_rejected(x, res[:-1], w, b)
        self._assert_rejected(x, res, w[:-1], b)
        self._assert_rejected(x, res, w, None)
        self._assert_rejected(x, res, w, b.view(1, -1))
        self._assert_rejected(x.float(), res, w, b)
        self._assert_rejected(x, res, w.cpu(), b)
        self._assert_rejected(x, res, w, b, out=torch.empty_like(x[:-1]))
        unaligned = torch.empty(49, dtype=w.dtype, device=w.device)[1:]
        self.assertNotEqual(unaligned.data_ptr() % 16, 0)
        self._assert_rejected(x, res, unaligned, b)
        for eps in (None, True, 0, -1, 1e-60, 1e50, math.nan, math.inf):
            with self.subTest(eps=eps):
                self._assert_rejected(x, res, w, b, eps)

    def test_wrapper_rejects_overlapping_output(self):
        x, res, w, b = self._inputs(7, 48)
        shared = torch.full((x.numel() + 8,), 3., device=x.device, dtype=x.dtype)
        out = shared[8:].view_as(x)
        self._assert_rejected(shared[:-8].view_as(x), res, w, b, out=out)
        self._assert_rejected(x, res, shared[:48], b, out=out)
        self._assert_rejected(x, res, w, out[-1], out=out)
        self.assertTrue((shared == 3).all().item())

    def test_wrapper_random_affine_range_ten(self):
        rng = torch.Generator().manual_seed(1701)
        for rows, cols in ((17, 48), (33, 1008), (8, 4096)):
            x, res, _, _ = self._inputs(rows, cols)
            affine = torch.empty(2, cols).uniform_(-10, 10, generator=rng)
            w, b = affine.to(device=x.device, dtype=x.dtype).unbind()
            for vector in (w, b):
                self.assertLess(vector.min().item(), -8)
                self.assertGreater(vector.max().item(), 8)
            for eps in (1e-5, 1e-6):
                with self.subTest(rows=rows, cols=cols, eps=eps):
                    got = launch_fused_add_ln(x, res, w, b, eps, runner=self.runner)
                    ref = F.layer_norm(x.float() + res.float(), (cols,), w.float(), b.float(), eps)
                    self._assert_result(x, got, ref.half())

    def test_wrapper_alternating_xpu_streams(self):
        streams = (torch.xpu.Stream(), torch.xpu.Stream())
        self.assertNotEqual(streams[0].sycl_queue, streams[1].sycl_queue)
        pending = []
        for step in range(8):
            stream = streams[step % 2]
            with torch.xpu.stream(stream):
                self.assertEqual(torch.xpu.current_stream().sycl_queue, stream.sycl_queue)
                cols = (48, 1040, 256, 4080)[step % 4]
                eps = (1e-5, 1e-6)[step % 2]
                x, res, w, b = self._inputs(step + 1, cols)
                # Enqueue a producer and consumer on the selected stream.
                res.mul_(step + 1)
                got = launch_fused_add_ln(x, res, w, b, eps, runner=self.runner)
                self.assertIsNotNone(got)
                consumed = got.neg()
                ref = F.layer_norm(x.float() + res.float(), (cols,), w.float(), b.float(), eps)
                pending.append((x, consumed, -ref.half()))
        for stream in streams:
            stream.synchronize()
        for step, (x, got, ref) in enumerate(pending):
            with self.subTest(step=step):
                self._assert_result(x, got, ref)

    def test_wrapper_small_variation_on_large_offset(self):
        for cols in (48, 1008, 4096):
            with self.subTest(cols=cols):
                x, res, w, b = self._inputs(7, cols, identity=True)
                x.fill_(1024)
                res.mul_(0.001)
                got = launch_fused_add_ln(x, res, w, b, 1e-6, runner=self.runner)
                # LayerNorm is invariant to a row-wise translation. Subtract a
                # known constant after the FP32 add so the reference retains
                # fluctuations below one ulp of the unshifted row mean.
                sums = x.float() + res.float()
                ref = F.layer_norm(sums - 1024, (cols,), w.float(), b.float(), 1e-6)
                self._assert_result(x, got, ref.half())
                self.assertLess(got.float().mean(1).abs().max().item(), 0.002)


if __name__ == "__main__":
    unittest.main()
