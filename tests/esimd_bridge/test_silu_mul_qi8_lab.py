r"""DG2 SwiGLU + static symmetric INT8 lab.

From the worktree root with the XPU DLL path configured, run
    python G:\xluda-esimd\gpu_lock.py --wait-timeout 1800 --cmd-timeout 600 -- G:\cuda-a770-testbed\venvs\xpu-daily\Scripts\python.exe -B -X utf8 -m unittest discover -s tests/esimd_bridge -p test_silu_mul_qi8_lab.py -v

The lab builds only in G:\xluda-esimd\kernels_lab\silu_mul_qi8_lab and loads
the native ELF in PyTorch's XPU context. One 64-thread group handles one row.
The six individual arguments are x, out, rows, cols, x_row_stride, inv_scale.
Like silu_and_mul_f16.cpp, x is FP16 [rows, 2*cols] with gate first and
value second. The stride counts elements including any trailing row padding.
out is dense INT8 [rows, cols] with stride cols. cols is a positive multiple
of 16. inv_scale is a finite positive FP32 scalar shared by the whole tensor.

For FP32 z = SiLU(gate) * value * inv_scale, round half away from zero with
floor(z+0.5) for z >= 0 and ceil(z-0.5) otherwise. Map |z| < 0.5 to zero
before a rounded FP32 addition can turn a near tie into a tie. Clamp to
[-127, 127] before conversion. All cases require exact torch.equal equality.
"""
import ctypes as C
from contextlib import ExitStack
import importlib.util
import math
import os
from pathlib import Path
import re
import sys
import unittest
from unittest.mock import Mock

import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "src/esimd_kernels/silu_mul_qi8_f16.cpp"
BUILD_SCRIPT = ROOT / "scripts/build_esimd_kernels.py"
LAB = Path(r"G:\xluda-esimd\kernels_lab\silu_mul_qi8_lab")
ZEBIN = LAB / "silu_mul_qi8_f16.zebin"
BX = 64


def _build_tools():
    name = "_silu_mul_qi8_build_tools"
    spec = importlib.util.spec_from_file_location(name, BUILD_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _build():
    """Mirror build_target using only lab paths, including for ocloc disasm."""
    os.makedirs(LAB, exist_ok=True)
    b = _build_tools()
    bc0, bc1, bc2 = (LAB / f"step{i}.bc" for i in range(3))
    table = LAB / "postlink.table"
    spv = LAB / "kernel.spv"
    native = LAB / "native.bin"
    dump = LAB / "disasm"
    logs = []

    def run(stage, args, output):
        log = LAB / f"{stage}.log"
        logs.append(log)
        rc, stdout = b.run_cmd(args, LAB, log)
        if rc or not output.is_file():
            raise RuntimeError(f"{stage} failed (rc={rc}, expected {output})")
        return stdout

    def check_entry():
        names = b.entry_point_names(spv.read_bytes())
        if len(names) != 1 or not names[0].startswith("_Z"):
            raise RuntimeError(f"Expected a single _Z entry, got {names}")
        return names[0]

    try:
        inputs = (SOURCE, BUILD_SCRIPT, Path(__file__))
        cached = (ZEBIN.is_file() and spv.is_file() and (dump / ".ze_info").is_file()
                  and (LAB / "4_ocloc.log").is_file()
                  and ZEBIN.stat().st_mtime_ns >= max(p.stat().st_mtime_ns for p in inputs))
        if cached:
            logs.append(LAB / "4_ocloc.log")
            oclog = logs[-1].read_text(encoding="utf-8")
            entry = check_entry()
            blob = ZEBIN.read_bytes()
        else:
            run("1_icpx", [b.ICPX, "-fsycl", "-fsycl-targets=spir64_gen",
                           "-fsycl-device-only", "-O3", "-std=c++17", "-c",
                           SOURCE, "-o", bc0], bc0)
            run("1b_link", [b.LLVM_LINK, bc0, "-o", bc1, "--suppress-warnings"], bc1)
            libs = sorted(b.CLIB_DIR.glob("libsycl-*.bc"))
            if not libs:
                raise RuntimeError(f"No device libraries under {b.CLIB_DIR}")
            run("1c_libs", [b.LLVM_LINK, "-only-needed", bc1, *libs,
                            "-o", bc2, "--suppress-warnings"], bc2)
            run("2_postlink", [
                b.SPL, "-O2", "-device-globals", "-properties", "-spec-const=emulation",
                "-split=source", "-emit-only-kernels-as-entry-points", "-emit-param-info",
                "-symbols", "-emit-exported-symbols", "-emit-imported-symbols",
                "-split-esimd", "-lower-esimd", "-out-dir", LAB, "-o", table.name, bc2,
            ], table)
            modules = [LAB / line.split("|")[0] for line in table.read_text().splitlines()
                       if line.strip() and not line.startswith("[")]
            if len(modules) != 1:
                raise RuntimeError(f"Unexpected post-link modules {modules}")
            run("3_spirv", [b.LLVM_SPIRV, modules[0], "-o", spv, *b.SPIRV_FLAGS], spv)
            entry = check_entry()
            oclog = run("4_ocloc", [b.OCLOC, "compile", "-file", spv, "-device", "dg2",
                                     "-spirv_input", "-output", native.with_suffix(""),
                                     "-output_no_suffix"], native)
            blob = native.read_bytes()
            run("5_disasm", [b.OCLOC, "disasm", "-file", native, "-dump", dump],
                dump / ".ze_info")

        if not blob.startswith(b"\x7fELF"):
            raise RuntimeError("Invalid native ELF magic")
        info = b.parse_ze_info(dump)
        spills = re.findall(r"Spill memory used\s*=\s*(\d+)", oclog)
        if (info.get("arg_indices") != list(range(6)) or any(map(int, spills))
                or any(info["scratch_sizes"])):
            raise RuntimeError(f"Invalid DG2 kernel metadata {info}, spills={spills}")
        if not cached:
            ZEBIN.write_bytes(blob)
        return entry, info
    except Exception as exc:
        details = "\n".join(p.read_text(encoding="utf-8") for p in logs if p.is_file())
        raise RuntimeError(f"DG2 build failed in {LAB} ({exc})\n{details}") from exc


# Only the Win64 Level Zero structures used by this single-kernel lab.
P, U32 = C.c_void_p, C.c_uint32


class _Header(C.Structure):
    _fields_ = [("stype", U32), ("pNext", P)]


class _AllocationProperties(_Header):
    _fields_ = [("type", U32), ("id", C.c_uint64), ("pageSize", C.c_uint64)]


class _ModuleDesc(_Header):
    _fields_ = [("format", U32), ("inputSize", C.c_size_t), ("pInputModule", P),
                ("pBuildFlags", P), ("pConstants", P)]


class _KernelDesc(_Header):
    _fields_ = [("flags", U32), ("pKernelName", C.c_char_p)]


class _KernelProperties(_Header):
    _fields_ = [("numKernelArgs", U32), ("requiredGroupSize", U32 * 3),
                ("requiredNumSubGroups", U32), ("requiredSubgroupSize", U32),
                ("maxSubgroupSize", U32), ("maxNumSubgroups", U32),
                ("localMemSize", U32), ("privateMemSize", U32),
                ("spillMemSize", U32), ("uuid", C.c_ubyte * 32)]


class _QueueDesc(_Header):
    _fields_ = [("ordinal", U32), ("index", U32), ("flags", U32),
                ("mode", U32), ("priority", U32)]


def _ze(func, *args):
    # Handles, pointers and size_t are explicitly typed at each call site.
    rc = func(*args)
    if rc:
        raise RuntimeError(f"{func.__name__} failed with 0x{rc & 0xffffffff:08x}")


def _torch_context(device, resources):
    # Use the SYCL runtime already loaded by PyTorch's XPU backend.
    stream = torch.xpu.current_stream(device)
    sycl = C.CDLL("sycl8.dll", winmode=0)
    get_context = getattr(sycl, "?get_context@queue@_V1@sycl@@QEBA?AVcontext@23@XZ")
    get_context.argtypes = [P, P]
    get_context.restype = None
    native = getattr(sycl, "?getNative@context@_V1@sycl@@AEBA_KXZ")
    native.argtypes = [P]
    native.restype = P
    context = C.create_string_buffer(64)
    get_context(stream.sycl_queue, context)
    destroy = getattr(sycl, "??1context@_V1@sycl@@QEAA@XZ", None)
    if destroy is not None:
        destroy.argtypes = [P]
        destroy.restype = None
        resources.callback(destroy, context)
    handle = native(context)
    if not handle:
        raise RuntimeError("PyTorch returned a null Level Zero context")
    return P(handle)


class _Kernel:
    """Own a synchronous immediate list in the context of the XPU allocation."""

    def __init__(self, sample):
        self.entry, self.info = _build()
        self.device = sample.device
        self.z = z = C.CDLL(r"C:\Windows\System32\ze_loader.dll")
        with ExitStack() as resources:
            ctx = _torch_context(sample.device, resources)
            dev = P()
            props = _AllocationProperties(stype=0x17)
            _ze(z.zeMemGetAllocProperties, ctx, P(sample.data_ptr()), C.byref(props), C.byref(dev))
            if not dev:
                raise RuntimeError("No Level Zero device for the input allocation")

            blob = ZEBIN.read_bytes()
            buf = C.create_string_buffer(blob)
            md = _ModuleDesc(stype=0x1B, format=1, inputSize=len(blob),
                             pInputModule=C.addressof(buf))
            module = P()
            _ze(z.zeModuleCreate, ctx, dev, C.byref(md), C.byref(module), None)
            resources.callback(_ze, z.zeModuleDestroy, module)
            count = U32()
            _ze(z.zeModuleGetKernelNames, module, C.byref(count), None)
            names = (C.c_char_p * count.value)()
            _ze(z.zeModuleGetKernelNames, module, C.byref(count), names)
            if list(names) != [self.entry.encode("ascii")]:
                raise RuntimeError(f"Native entries {list(names)} disagree with {self.entry}")

            kd = _KernelDesc(stype=0x1D, pKernelName=names[0])
            self.handle = P()
            _ze(z.zeKernelCreate, module, C.byref(kd), C.byref(self.handle))
            resources.callback(_ze, z.zeKernelDestroy, self.handle)
            self.props = p = _KernelProperties(stype=0x1E)
            _ze(z.zeKernelGetProperties, self.handle, C.byref(p))
            if p.numKernelArgs != 6 or p.privateMemSize or p.spillMemSize:
                raise RuntimeError(f"args={p.numKernelArgs}, private={p.privateMemSize}, "
                                   f"spill={p.spillMemSize}")
            _ze(z.zeKernelSetGroupSize, self.handle, BX, 1, 1)

            # DG2 compute ordinal 0, ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS.
            qd = _QueueDesc(stype=0x0E, mode=1)
            self.commands = P()
            _ze(z.zeCommandListCreateImmediate, ctx, dev, C.byref(qd), C.byref(self.commands))
            resources.callback(_ze, z.zeCommandListDestroy, self.commands)
            self.resources = resources.pop_all()

    def close(self):
        self.resources.close()

    def launch(self, x, out, scale):
        rows, cols = out.shape
        args = (P(x.data_ptr()), P(out.data_ptr()), C.c_int32(rows), C.c_int32(cols),
                C.c_int32(x.stride(0)), C.c_float(scale))
        for i, arg in enumerate(args):
            _ze(self.z.zeKernelSetArgumentValue, self.handle, i,
                C.c_size_t(C.sizeof(arg)), C.byref(arg))
        groups = (U32 * 3)(rows, 1, 1)
        # Finish PyTorch writes before dispatch. Synchronous append completes
        # before the caller can consume or recycle either tensor.
        torch.xpu.synchronize(self.device)
        _ze(self.z.zeCommandListAppendLaunchKernel, self.commands, self.handle,
            groups, None, 0, None)


def launch_silu_mul_qi8(x, out, inv_scale, *, kernel=None):
    """Return False before loading or dispatching for unsupported inputs."""
    if not isinstance(x, torch.Tensor) or not isinstance(out, torch.Tensor):
        return False
    if x.dtype != torch.float16 or out.dtype != torch.int8:
        return False
    if x.device.type != "xpu" or out.device != x.device:
        return False
    if x.layout != torch.strided or out.layout != torch.strided or x.ndim != 2 or out.ndim != 2:
        return False
    rows, cols = out.shape
    if rows < 1 or cols < 16 or cols % 16 or x.shape != (rows, 2 * cols):
        return False
    if x.stride(1) != 1 or not 2 * cols <= x.stride(0) < 2**31 or rows >= 2**31:
        return False
    if out.stride() != (cols, 1) or x.untyped_storage().data_ptr() == out.untyped_storage().data_ptr():
        return False
    if isinstance(inv_scale, bool) or not isinstance(inv_scale, (int, float)):
        return False
    try:
        scale = C.c_float(inv_scale).value
    except OverflowError:
        return False
    if not math.isfinite(scale) or scale <= 0:
        return False
    with ExitStack() as resources:
        if kernel is None:
            kernel = _Kernel(x)
            resources.callback(kernel.close)
        elif kernel.device != x.device:
            return False
        kernel.launch(x, out, scale)
    return True


def _reference(x_view, cols, inv_scale):
    gate = x_view[:, :cols].float()
    value = x_view[:, cols:].float()
    z = (F.silu(gate) * value) * inv_scale
    q = torch.where(z >= 0, torch.floor(z + 0.5), torch.ceil(z - 0.5))
    q = torch.where(z.abs() < 0.5, 0.0, q)
    return q.clamp(-127, 127).to(torch.int8).contiguous()


class SiluMulQi8LabTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.xpu.is_available():
            raise unittest.SkipTest("PyTorch XPU unavailable")
        cls.kernel = _Kernel(torch.empty(1, device="xpu"))
        cls.addClassCleanup(cls.kernel.close)

    def test_native_contract(self):
        self.assertEqual(ZEBIN.read_bytes()[:4], b"\x7fELF")
        self.assertTrue(self.kernel.entry.startswith("_Z"))
        self.assertEqual(self.kernel.info["arg_indices"], list(range(6)))
        self.assertFalse(any(self.kernel.info["scratch_sizes"]))
        self.assertEqual(self.kernel.props.numKernelArgs, 6)
        self.assertEqual(self.kernel.props.privateMemSize, 0)
        self.assertEqual(self.kernel.props.spillMemSize, 0)

    def _compare(self, storage, cols, scale):
        # Slice after copying the entire backing allocation so both views retain padding.
        rows, stride = storage.shape
        host = storage[:, :2 * cols]
        device_storage = storage.to("xpu")
        x_view = device_storage[:, :2 * cols]
        self.assertEqual(host.stride(), (stride, 1))
        self.assertEqual(x_view.stride(), host.stride())
        if stride > 2 * cols:
            self.assertFalse(x_view.is_contiguous())
        expected = _reference(host, cols, scale)
        guarded = torch.full((rows * cols + 2,), -128, dtype=torch.int8, device="xpu")
        out = guarded[1:-1].view(rows, cols)
        self.assertTrue(launch_silu_mul_qi8(x_view, out, scale, kernel=self.kernel))
        result = guarded.cpu()
        self.assertEqual(result[0].item(), -128)
        self.assertEqual(result[-1].item(), -128)
        actual = result[1:-1].view(rows, cols)
        self.assertTrue(torch.equal(device_storage.cpu(), storage))
        self.assertGreaterEqual(actual.min().item(), -127)
        self.assertLessEqual(actual.max().item(), 127)
        delta = (actual.short() - expected.short()).abs()
        self.assertTrue(torch.equal(actual.contiguous().flatten(), expected.flatten()),
                        f"{delta.count_nonzero().item()} differences, max {delta.max().item()} LSB")
        return actual

    def test_packed_and_padded_rows(self):
        rng = torch.Generator().manual_seed(6174)
        for rows, cols in ((4, 64), (17, 128), (2, 1024), (33, 256)):
            data = torch.randn(rows, 2 * cols, generator=rng).half()
            with self.subTest(rows=rows, cols=cols):
                packed = self._compare(data, cols, 10.0)
                padded = F.pad(data, (0, 32), value=512.0)
                self.assertEqual(padded.stride(0), 2 * cols + 32)
                self.assertTrue(torch.equal(self._compare(padded, cols, 10.0), packed))

    def test_second_vector_iteration_and_odd_stride(self):
        cols = BX * 16 + 16
        rng = torch.Generator().manual_seed(141)
        data = torch.randn(3, 2 * cols + 1, generator=rng).half()
        self.assertEqual(data.stride(0) % 2, 1)
        actual = self._compare(data, cols, 4.0)
        self.assertGreater(actual[:, -16:].count_nonzero().item(), 0)

    def test_zero(self):
        actual = self._compare(torch.zeros(4, 128, dtype=torch.float16), 64, 10.0)
        self.assertEqual(actual.count_nonzero().item(), 0)

    def test_saturation_both_signs(self):
        for sign in (1, -1):
            with self.subTest(sign=sign):
                data = torch.full((3, 128), 65504.0, dtype=torch.float16)
                data[:, 64:] *= sign
                actual = self._compare(data, 64, 10.0)
                self.assertTrue((actual == sign * 127).all().item())
                self.assertFalse((actual == -128).any().item())

    def test_half_away_minimum_width(self):
        # In FP32, 1 + exp(-32) == 1. Binary fractions give exact ties.
        data = torch.full((1, 32), 32.0, dtype=torch.float16)
        z = torch.tensor([0.0, 0.499, 0.5, 1.5, 2.5, 3.5, 126.5, 127.5])
        data[0, 16:] = torch.cat((z, -z)) / 32
        actual = self._compare(data, 16, 1.0)
        self.assertEqual(actual[0, :8].tolist(), [0, 0, 1, 2, 3, 4, 127, 127])
        self.assertEqual(actual[0, 8:].tolist(), [0, 0, -1, -2, -3, -4, -127, -127])

    def test_just_below_half(self):
        # The preceding FP32 number below 0.5 adds to 1.0 under ties-to-even.
        data = torch.full((2, 32), 32.0, dtype=torch.float16)
        data[0, 16:] = 1 / 64
        data[1, 16:] = -1 / 64
        scale = 1.0 - 2.0**-24
        expected = _reference(data, 16, scale)
        self.assertEqual(expected.count_nonzero().item(), 0)
        out = torch.full_like(expected, -128, device="xpu")
        self.assertTrue(launch_silu_mul_qi8(data.to("xpu"), out, scale))
        self.assertTrue(torch.equal(out.cpu(), expected))
        ties = self._compare(data, 16, 1.0)
        self.assertEqual(ties[:, 0].tolist(), [1, -1])

    def test_fp32_intermediate(self):
        # SiLU(1.5) * 28.125 is about 34.4914. An intermediate FP16 store
        # rounds that to 34.5 and would incorrectly emit 35.
        data = torch.full((2, 32), 1.5, dtype=torch.float16)
        data[0, 16:] = 28.125
        data[1, 16:] = -28.125
        actual = self._compare(data, 16, 1.0)
        self.assertTrue((actual[0] == 34).all().item())
        self.assertTrue((actual[1] == -34).all().item())

    def test_scale_and_gate_order(self):
        data = torch.full((2, 32), 32.0, dtype=torch.float16)
        data[:, 16:] = 0.25
        data[1, 16:] *= -1
        small = self._compare(data, 16, 0.1)
        large = self._compare(data, 16, 10.0)
        self.assertEqual(small[:, 0].tolist(), [1, -1])
        self.assertEqual(large[:, 0].tolist(), [80, -80])
        self.assertFalse(torch.equal(small, large))

    def _inputs(self):
        x = torch.ones(2, 32, device="xpu", dtype=torch.float16)
        out = torch.full((2, 16), -128, device="xpu", dtype=torch.int8)
        return x, out

    def _reject(self, x, out, scale=1.0):
        kernel = Mock(spec=_Kernel, device=self.kernel.device)
        self.assertIs(launch_silu_mul_qi8(x, out, scale, kernel=kernel), False)
        kernel.launch.assert_not_called()

    def test_reject_dtype_and_device(self):
        x, out = self._inputs()
        self._reject(x.float(), out)
        self._reject(x.bfloat16(), out)
        self._reject(x, out.half())
        self._reject(x, out.byte())
        self._reject(x.cpu(), out.cpu())
        self._reject(x, out.cpu())
        self._reject(None, out)
        self._reject(x, None)
        self.assertTrue((out.cpu() == -128).all().item())

    def test_reject_rank_shape_and_width(self):
        x, out = self._inputs()
        self._reject(x.flatten(), out)
        self._reject(x, out.unsqueeze(0))
        self._reject(x[:, :-1], out)
        self._reject(x, out[:1])
        self._reject(x[:0], out[:0])
        for cols in (0, 8, 15, 17, 24, 31):
            with self.subTest(cols=cols):
                self._reject(x.new_empty((2, 2 * cols)), out.new_empty((2, cols)))
        self.assertTrue((out.cpu() == -128).all().item())

    def test_reject_strides_and_alias(self):
        x, out = self._inputs()
        self._reject(x.new_empty((2, 64))[:, ::2], out)
        self._reject(x[:1].expand_as(x), out)
        self._reject(x, out.new_empty((2, 17))[:, :16])
        self._reject(x, out.new_empty((16, 2)).t())
        self._reject(x, x.view(torch.int8).flatten()[:32].view(2, 16))
        self.assertTrue((x.cpu() == 1).all().item())

    def test_reject_scale(self):
        x, out = self._inputs()
        for scale in (0, -1.0, -0.0, math.nan, math.inf, -math.inf, 1e-60, 1e60, True, None):
            with self.subTest(scale=scale):
                self._reject(x, out, scale)
        self.assertTrue((out.cpu() == -128).all().item())


if __name__ == "__main__":
    unittest.main()
