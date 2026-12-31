r"""DG2 lab for unsigned INT4 weights with one FP32 scale per flat group.

From the worktree root with the xpu-daily environment, run

    python -B G:\xluda-esimd\gpu_lock.py --wait-timeout 1800 --cmd-timeout 600 -- G:\cuda-a770-testbed\venvs\xpu-daily\Scripts\python.exe -B -X utf8 -m unittest discover -s tests/esimd_bridge -p "test_dequant_u4_lab.py" -v

All compiler outputs and the validated binary cache live in LAB. A synchronous
Level Zero command list uses the context and device of the current torch XPU.
Call launch_dequant_u4(runner, packed, scales, out, n, group_size) with contiguous
buffers. The five kernel arguments have widths 8, 8, 8, 4, 4 bytes. Both counts
must be positive int32 values and group_size must divide n. Each of 64 work-items
handles eight outputs, including partial vectors and groups spanning rows.
Even indices use the low nibble. Multiply by scales[i // group_size] in FP32
and round once to nearest-even FP16. Invalid inputs return False before dispatch.
Raw pointers require materialized data. Resolve lazy negative input views with
resolve_neg() and pass an output without view flags. Append -k test_stress to
the command above to run the randomized, boundary and handle reuse tests.
"""

import ctypes as C
import hashlib
import importlib.util
import os
from pathlib import Path
import random
import re
import struct
import subprocess
import sys
import unittest
from unittest.mock import Mock

import torch


ROOT = Path(__file__).resolve().parents[2]
LAB = Path(r"G:\xluda-esimd\kernels_lab\dequant_u4_lab")
SOURCE = ROOT / "src/esimd_kernels/dequant_u4_f16.cpp"
BUILDER = ROOT / "scripts/build_esimd_kernels.py"
BX, EPT = 64, 8


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


layout = _load("dequant_lab_layout", ROOT / "tools/qweight_layout.py")


def _build_zebin():
    """Mirror build_target in the lab directory without touching the shared manifest."""
    os.makedirs(LAB, exist_ok=True)
    b = _load("dequant_lab_builder", BUILDER)
    bc0, bc1, bc2 = (LAB / f"step{i}.bc" for i in range(3))
    table = LAB / "postlink.table"
    spv = LAB / "dequant_u4_f16.spv"
    native = LAB / "dequant_u4_f16.bin"
    zebin = native.with_suffix(".zebin")
    dump = LAB / "disasm"
    oclog = LAB / "ocloc.log"
    stamp = LAB / "build.sha256"

    def fingerprint():
        digest = hashlib.sha256()
        for path in (SOURCE, BUILDER, Path(__file__), spv, zebin, oclog, dump / ".ze_info"):
            digest.update(path.read_bytes())
        return digest.hexdigest()

    try:
        cached = stamp.read_text("ascii") == fingerprint()
    except FileNotFoundError:
        cached = False

    logs = []

    def run(stage, command):
        log = LAB / f"{stage}.log"
        try:
            rc, _ = b.run_cmd(command, LAB, log)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"{exc}\n{exc.stdout or b''}") from exc
        logs.append(log.read_text("utf-8"))
        if rc:
            raise RuntimeError(f"{stage} exited with {rc}")

    try:
        if not cached:
            run("icpx", [b.ICPX, "-fsycl", "-fsycl-targets=spir64_gen", "-fsycl-device-only",
                         "-O3", "-std=c++17", "-c", SOURCE, "-o", bc0])
            run("link", [b.LLVM_LINK, bc0, "-o", bc1, "--suppress-warnings"])
            libs = sorted(b.CLIB_DIR.glob("libsycl-*.bc"))
            run("link_libs", [b.LLVM_LINK, "-only-needed", bc1, *libs, "-o", bc2, "--suppress-warnings"])
            run("postlink", [
                b.SPL, "-O2", "-device-globals", "-properties", "-spec-const=emulation",
                "-split=source", "-emit-only-kernels-as-entry-points", "-emit-param-info",
                "-symbols", "-emit-exported-symbols", "-emit-imported-symbols",
                "-split-esimd", "-lower-esimd", "-out-dir", LAB, "-o", table.name, bc2,
            ])
            rows = [line.split("|")[0] for line in table.read_text("utf-8").splitlines()
                    if line.strip() and not line.startswith("[")]
            if len(rows) != 1:
                raise RuntimeError(f"Expected one post-link module, got {rows}")
            run("spirv", [b.LLVM_SPIRV, LAB / rows[0], "-o", spv, *b.SPIRV_FLAGS])

        names = b.entry_point_names(spv.read_bytes())
        if len(names) != 1 or not names[0].startswith("_Z"):
            raise RuntimeError(f"Unexpected SPIR-V entries {names}")
        if not cached:
            run("ocloc", [b.OCLOC, "compile", "-file", spv, "-device", "dg2", "-spirv_input",
                          "-output", native.with_suffix(""), "-output_no_suffix"])
        blob = (zebin if cached else native).read_bytes()
        if not blob.startswith(b"\x7fELF"):
            raise RuntimeError("Expected native ELF from ocloc")
        if not cached:
            run("disasm", [b.OCLOC, "disasm", "-file", native, "-dump", dump])
        info = b.parse_ze_info(dump)
        spills = re.findall(r"Spill memory used\s*=\s*(\d+)", oclog.read_text("utf-8"))
        if info.get("arg_indices") != list(range(5)):
            raise RuntimeError(f"Expected five separate arguments, got {info}")
        if any(map(int, spills)) or any(info["scratch_sizes"]):
            raise RuntimeError(f"Unexpected spill or scratch memory {spills}, {info}")
        if not cached:
            zebin.write_bytes(blob)
            stamp.write_text(fingerprint(), encoding="ascii")
        return zebin.read_bytes(), names[0]
    except Exception as exc:
        raise RuntimeError(f"Dequant build failed in {LAB} ({exc})\n" + "\n".join(logs)) from exc


def _torch_context(add_cleanup):
    # MSVC returns sycl::context in caller-provided storage on Windows x64.
    queue = torch.xpu.current_stream().sycl_queue
    sycl = C.CDLL("sycl8.dll")
    get_context = sycl["?get_context@queue@_V1@sycl@@QEBA?AVcontext@23@XZ"]
    get_context.argtypes = [C.c_void_p, C.c_void_p]
    get_context.restype = None
    native = sycl["?getNative@context@_V1@sycl@@AEBA_KXZ"]
    native.argtypes = [C.c_void_p]
    native.restype = C.c_void_p
    destroy = sycl["??1context@_V1@sycl@@QEAA@XZ"]
    destroy.argtypes = [C.c_void_p]
    destroy.restype = None
    storage = C.create_string_buffer(64)
    get_context(queue, storage)
    # Release the returned SYCL object after all borrowed-context users.
    add_cleanup(destroy, storage)
    context = native(storage)
    if not context:
        raise RuntimeError("Missing native Level Zero context on torch stream")
    return context


def _checked(result, func, args):
    if result:
        raise RuntimeError(f"{func.__name__} failed with {result:#x}")
    return result


def _level_zero():
    ze = C.WinDLL("ze_loader.dll")
    ptr, u32 = C.c_void_p, C.c_uint32
    signatures = {
        "zeInit": [u32],
        "zeMemGetAllocProperties": [ptr, ptr, ptr, ptr],
        "zeModuleCreate": [ptr, ptr, ptr, ptr, ptr],
        "zeModuleGetKernelNames": [ptr, ptr, ptr],
        "zeModuleDestroy": [ptr],
        "zeKernelCreate": [ptr, ptr, ptr],
        "zeKernelGetProperties": [ptr, ptr],
        "zeKernelSetGroupSize": [ptr, u32, u32, u32],
        "zeKernelSetArgumentValue": [ptr, u32, C.c_size_t, ptr],
        "zeKernelDestroy": [ptr],
        "zeCommandListCreateImmediate": [ptr, ptr, ptr, ptr],
        "zeCommandListAppendLaunchKernel": [ptr, ptr, ptr, ptr, u32, ptr],
        "zeCommandListDestroy": [ptr],
    }
    for name, types in signatures.items():
        fn = getattr(ze, name)
        fn.argtypes = types
        fn.restype = u32
        fn.errcheck = _checked
    ze.zeInit(0)
    return ze


class _KernelProperties(C.Structure):
    """ze_kernel_properties_t for the native argument and memory checks."""

    _fields_ = [
        ("stype", C.c_uint32), ("pNext", C.c_void_p), ("numKernelArgs", C.c_uint32),
        ("requiredGroupSize", C.c_uint32 * 3),
        ("requiredNumSubGroups", C.c_uint32), ("requiredSubgroupSize", C.c_uint32),
        ("maxSubgroupSize", C.c_uint32), ("maxNumSubgroups", C.c_uint32),
        ("localMemSize", C.c_uint32), ("privateMemSize", C.c_uint32),
        ("spillMemSize", C.c_uint32), ("uuid", C.c_ubyte * 32),
    ]


class _Runner:
    """Own one native module, kernel and synchronous compute list for the test class."""

    def __init__(self, blob, entry, add_cleanup):
        self.ze = ze = _level_zero()
        sample = torch.empty(1, device="xpu")
        self.device = sample.device
        ctx = _torch_context(add_cleanup)
        dev = C.c_void_p()
        alloc = (C.c_uint32 * 16)(0x17)  # ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES
        ze.zeMemGetAllocProperties(ctx, sample.data_ptr(), alloc, C.byref(dev))
        if not dev.value:
            raise RuntimeError("No Level Zero device for torch allocation")

        image = C.create_string_buffer(blob)
        desc = C.create_string_buffer(64)
        # ze_module_desc_t with ZE_MODULE_FORMAT_NATIVE, size and input pointer.
        struct.pack_into("<I12xI4xQQ", desc, 0, 0x1B, 1, len(blob), C.addressof(image))
        module = C.c_void_p()
        ze.zeModuleCreate(ctx, dev, desc, C.byref(module), None)
        add_cleanup(ze.zeModuleDestroy, module)
        count = C.c_uint32()
        ze.zeModuleGetKernelNames(module, C.byref(count), None)
        if count.value != 1:
            raise RuntimeError(f"Expected one native kernel, got {count.value}")
        names = (C.c_char_p * 1)()
        ze.zeModuleGetKernelNames(module, C.byref(count), names)
        if names[0] != entry.encode("ascii"):
            raise RuntimeError(f"Native entry {names[0]!r} differs from {entry}")

        kd = C.create_string_buffer(32)
        name = C.create_string_buffer(names[0])
        struct.pack_into("<I20xQ", kd, 0, 0x1D, C.addressof(name))  # ze_kernel_desc_t
        self.kernel = C.c_void_p()
        ze.zeKernelCreate(module, kd, C.byref(self.kernel))
        add_cleanup(ze.zeKernelDestroy, self.kernel)
        self.props = _KernelProperties(stype=0x1E)
        ze.zeKernelGetProperties(self.kernel, C.byref(self.props))
        ze.zeKernelSetGroupSize(self.kernel, BX, 1, 1)

        # ze_command_queue_desc_t, compute ordinal/index 0, synchronous mode 1.
        queue_desc = C.create_string_buffer(40)
        struct.pack_into("<I12xIIIII", queue_desc, 0, 0x0E, 0, 0, 0, 1, 0)
        self.commands = C.c_void_p()
        ze.zeCommandListCreateImmediate(ctx, dev, queue_desc, C.byref(self.commands))
        add_cleanup(ze.zeCommandListDestroy, self.commands)

    def launch(self, packed, scales, out, n, group_size):
        args = (C.c_void_p(packed.data_ptr()), C.c_void_p(scales.data_ptr()),
                C.c_void_p(out.data_ptr()), C.c_int32(n), C.c_int32(group_size))
        for i, arg in enumerate(args):
            self.ze.zeKernelSetArgumentValue(self.kernel, i, C.sizeof(arg), C.byref(arg))
        gx = (n + BX * EPT - 1) // (BX * EPT)
        groups = (C.c_uint32 * 3)(gx, 1, 1)
        # This command list is separate from torch's queue. Wait for torch producers.
        torch.xpu.synchronize(self.device)
        self.ze.zeCommandListAppendLaunchKernel(self.commands, self.kernel, groups, None, 0, None)


def launch_dequant_u4(runner, packed, scales, out, n, group_size):
    """Reject invalid shapes or storage before passing any pointers to Level Zero."""
    if type(n) is not int or type(group_size) is not int:
        return False
    if not 0 < group_size <= n <= 0x7FFFFFFF or n % group_size:
        return False
    for buf, dtype, size in ((packed, torch.uint8, (n + 1) // 2),
                             (scales, torch.float32, n // group_size),
                             (out, torch.float16, n)):
        # A contiguous view may still negate its storage on reads and writes.
        # Level Zero only receives the raw pointer and cannot see this flag.
        if (not isinstance(buf, torch.Tensor) or buf.device != runner.device or
                buf.dtype != dtype or buf.numel() != size or not buf.is_contiguous() or buf.is_neg()):
            return False
    for src in (packed, scales):
        if out.data_ptr() < src.data_ptr() + src.nbytes and src.data_ptr() < out.data_ptr() + out.nbytes:
            return False
    runner.launch(packed, scales, out, n, group_size)
    return True


class DequantU4LabTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.xpu.is_available():
            raise unittest.SkipTest("PyTorch XPU unavailable")
        cls.blob, cls.entry = _build_zebin()
        cls.runner = _Runner(cls.blob, cls.entry, cls.addClassCleanup)

    def test_native_contract(self):
        self.assertEqual(self.blob[:4], b"\x7fELF")
        self.assertTrue(self.entry.startswith("_Z"))
        self.assertEqual(C.sizeof(C.c_void_p), 8)
        self.assertEqual(C.sizeof(C.c_int32), 4)
        self.assertEqual(self.runner.props.numKernelArgs, 5)
        self.assertEqual(self.runner.props.privateMemSize, 0)
        self.assertEqual(self.runner.props.spillMemSize, 0)
        self.assertEqual(self.runner.device.type, "xpu")

    def _check(self, codes, group_size, scales, rows=1):
        n = len(codes)
        payload = layout.pack_uint4(codes)
        unpacked = layout.unpack_uint4(payload, n)
        self.assertEqual(len(payload), (n + 1) // 2)
        self.assertEqual(unpacked, codes)
        manual = []
        for b in payload:
            manual.extend((b & 15, b >> 4))
        if n % 2:
            self.assertEqual(manual.pop(), 0)
        self.assertEqual(manual, codes)

        scale_cpu = torch.tensor(scales, dtype=torch.float32)
        self.assertEqual(scale_cpu.numel() * group_size, n)
        ref = torch.tensor(unpacked, dtype=torch.float32) * scale_cpu.repeat_interleave(group_size)
        fp32 = scale_cpu.tolist()
        by_index = [q * fp32[i // group_size] for i, q in enumerate(manual)]
        self.assertTrue(torch.equal(ref, torch.tensor(by_index, dtype=torch.float32)))

        # Also exercise an odd byte address for the matrix case.
        prefix = b"\xff" if rows > 1 else b""
        packed = torch.tensor(list(prefix + payload), dtype=torch.uint8).to("xpu")[len(prefix):]
        scale_gpu = scale_cpu.to("xpu")
        # Offset the output by one half and guard the whole padded work-group.
        sentinel = -1234.0
        storage = torch.full((1 + n + BX * EPT,), sentinel, device="xpu", dtype=torch.float16)
        out = storage[1:1 + n].view(rows, -1)
        self.assertIs(launch_dequant_u4(self.runner, packed, scale_gpu, out, n, group_size), True)
        result = storage.cpu()
        self.assertEqual(result[0].item(), sentinel)
        self.assertTrue((result[1 + n:] == sentinel).all().item())
        got = result[1:1 + n]
        self.assertTrue(torch.isfinite(got).all().item())
        torch.testing.assert_close(got.float(), ref, rtol=5e-4, atol=0)
        expected = ref.half()
        torch.testing.assert_close(got, expected, rtol=0, atol=0)
        self.assertTrue(torch.equal(got.view(torch.int16), expected.view(torch.int16)))
        return got

    def test_random_groups(self):
        rng = random.Random(2027)
        for n, group_size in ((64, 16), (1024, 128), (4096, 64), (768, 48), (1000, 8)):
            with self.subTest(n=n, group_size=group_size):
                codes = [rng.randrange(16) for _ in range(n)]
                scales = [rng.uniform(0.001, 0.5) for _ in range(n // group_size)]
                self._check(codes, group_size, scales)

    def test_power_of_two_scales_bit_exact_across_rows(self):
        # The first scale group straddles the end of the first 10-element row.
        codes = list(range(16)) * 5
        scales = [0.25, 0.5, 0.0078125, 1.0, 0.0625]
        got = self._check(codes, 16, scales, rows=8)
        expected = torch.tensor([i * s for s in scales for i in range(16)], dtype=torch.float16)
        self.assertTrue(torch.equal(got, expected))
        self.assertEqual(got[10].item(), 2.5)
        self.assertEqual(got[17].item(), 0.5)

    def test_fp32_scale_rounds_only_after_multiply(self):
        scale = torch.tensor(0.1, dtype=torch.float32)
        expected = (scale * 3).half().item()
        self.assertNotEqual(expected, (scale.half().float() * 3).half().item())
        got = self._check([3] * 16, 8, [scale.item(), 0.0])
        self.assertEqual(got[0].item(), expected)
        self.assertEqual(got[8:].count_nonzero().item(), 0)

    def test_halfway_values_round_to_even(self):
        # Adjacent FP16 intervals near 1.0 have alternating even endpoints.
        step = 2.0 ** -10
        for group_size in (3, 8):
            with self.subTest(group_size=group_size):
                got = self._check([1] * (2 * group_size), group_size,
                                  [1 + step / 2, 1 + 3 * step / 2])
                self.assertEqual(got[0].item(), 1.0)
                self.assertEqual(got[group_size].item(), 1 + 2 * step)

    def test_all_zero(self):
        got = self._check([0] * 64, 16, [0.125, 0.25, 0.5, 1.0])
        self.assertEqual(got.count_nonzero().item(), 0)

    def test_all_fifteen(self):
        got = self._check([15] * 64, 16, [0.125, 0.25, 0.5, 1.0])
        self.assertEqual(got.tolist(), [1.875] * 16 + [3.75] * 16 + [7.5] * 16 + [15.0] * 16)

    def test_checkerboard_nibble_order(self):
        pattern = [value for i in range(8) for value in (i, 15 - i)]
        self.assertEqual(layout.pack_uint4(pattern), bytes.fromhex("f0 e1 d2 c3 b4 a5 96 87"))
        got = self._check(pattern * 4, 16, [1.0] * 4)
        self.assertEqual(got[::2].tolist(), list(range(8)) * 4)
        self.assertEqual(got[1::2].tolist(), list(range(15, 7, -1)) * 4)

    def test_partial_vector_and_odd_group_boundaries(self):
        for n, group_size in ((1, 1), (8, 1), (10, 5), (511, 7), (513, 3), (525, 15)):
            with self.subTest(n=n, group_size=group_size):
                self._check([i % 15 + 1 for i in range(n)], group_size,
                            [2.0 ** -(i % 7) for i in range(n // group_size)])

    def test_invalid_counts_never_launch(self):
        runner = Mock(device=self.runner.device)
        p = torch.zeros(32, dtype=torch.uint8, device="xpu")
        s = torch.ones(4, dtype=torch.float32, device="xpu")
        y = torch.full((64,), -1, dtype=torch.float16, device="xpu")
        for n, group_size in ((0, 16), (-64, 16), (64, 0), (64, -16), (64, 15), (63, 16),
                              (64, 65), (2**31, 1), (64, 2**31), (64.0, 16), (64, 16.0),
                              (True, 1), (64, True), (None, 8)):
            with self.subTest(n=n, group_size=group_size):
                self.assertIs(launch_dequant_u4(runner, p, s, y, n, group_size), False)
        runner.launch.assert_not_called()
        self.assertTrue((y.cpu() == -1).all().item())

    def test_invalid_storage_never_launches(self):
        runner = Mock(device=self.runner.device)
        p = torch.zeros(32, dtype=torch.uint8, device="xpu")
        s = torch.ones(4, dtype=torch.float32, device="xpu")
        y = torch.full((64,), -1, dtype=torch.float16, device="xpu")

        def rejected(packed, scales, out):
            return launch_dequant_u4(runner, packed, scales, out, 64, 16) is False

        self.assertTrue(rejected(p[:-1], s, y))
        self.assertTrue(rejected(p, s[:-1], y))
        self.assertTrue(rejected(p, s, y[:-1]))
        self.assertTrue(rejected(p.char(), s, y))
        self.assertTrue(rejected(p, s.half(), y))
        self.assertTrue(rejected(p, s, y.float()))
        self.assertTrue(rejected(p.cpu(), s, y))
        self.assertTrue(rejected(p, s.cpu(), y))
        self.assertTrue(rejected(p, s, y.cpu()))
        self.assertTrue(rejected(p.view(4, 8).t(), s, y))
        self.assertTrue(rejected(p, s.view(2, 2).t(), y))
        self.assertTrue(rejected(p, s, y.view(8, 8).t()))
        self.assertTrue(rejected(y.view(torch.uint8)[4:36], s, y))
        self.assertTrue(rejected(p, y.view(torch.float32)[:4], y))
        runner.launch.assert_not_called()
        self.assertTrue((y.cpu() == -1).all().item())

    def test_stress_random_shapes(self):
        rng = random.Random(770)
        # Sample both the vector path and groups splitting a packed byte.
        sizes = rng.sample(range(8, 257, 8), 5) + rng.sample(range(3, 129, 2), 5)
        shapes = [(g * rng.randrange(17, 180), g) for g in sizes]
        self.assertEqual(len(set(shapes)), 10)
        for n, group_size in shapes:
            with self.subTest(n=n, group_size=group_size):
                codes = [rng.randrange(16) for _ in range(n)]
                scales = [rng.uniform(1e-4, 64.0) for _ in range(n // group_size)]
                self._check(codes, group_size, scales)

    def test_stress_extreme_scales(self):
        for group_size in (16, 17):
            with self.subTest(group_size=group_size):
                codes = [i % 16 for i in range(group_size)] * 2
                got = self._check(codes, group_size, [1e-4, 64.0])
                self.assertEqual(got[1].item(), torch.tensor(1e-4, dtype=torch.float32).half().item())
                self.assertGreater(got[1].item(), 0)
                self.assertEqual(got[group_size + 15].item(), 960.0)

    def test_stress_reject_unsupported_combinations(self):
        runner = Mock(device=self.runner.device)
        # Neither rounding the scale count down nor padding it makes a partial
        # group valid. The other buffers match each proposed element count.
        cases = ((0, 8, 0), (1, 2, 1), (511, 8, 63), (511, 8, 64),
                 (513, 16, 32), (513, 16, 33), (1000, 48, 20), (1000, 48, 21),
                 (8, True, 8), (16, 8, 3))
        for n, group_size, count in cases:
            with self.subTest(n=n, group_size=group_size, scale_count=count):
                packed = torch.full(((n + 1) // 2,), 255, dtype=torch.uint8, device="xpu")
                scales = torch.ones(count, dtype=torch.float32, device="xpu")
                out = torch.full((n,), -1, dtype=torch.float16, device="xpu")
                self.assertIs(launch_dequant_u4(runner, packed, scales, out, n, group_size), False)
                runner.launch.assert_not_called()
                self.assertTrue((out.cpu() == -1).all().item())

    def test_stress_reject_lazy_negative_scale_view(self):
        # The imaginary part reads as +0.25 while the raw pointer holds -0.25.
        scales = torch.tensor([1 - 0.25j], dtype=torch.complex64).to("xpu").conj().imag
        self.assertTrue(scales.is_contiguous())
        self.assertTrue(scales.is_neg())
        self.assertEqual(scales.item(), 0.25)
        packed = torch.full((4,), 0x11, dtype=torch.uint8, device="xpu")
        out = torch.full((8,), -1, dtype=torch.float16, device="xpu")
        runner = Mock(device=self.runner.device)
        self.assertIs(launch_dequant_u4(runner, packed, scales, out, 8, 8), False)
        runner.launch.assert_not_called()
        self.assertTrue((out.cpu() == -1).all().item())
        self.assertIs(launch_dequant_u4(self.runner, packed, scales.resolve_neg(), out, 8, 8), True)
        self.assertEqual(out.cpu().tolist(), [0.25] * 8)

    def test_stress_reuse_kernel_handle(self):
        handle = self.runner.kernel.value
        self.assertIsNotNone(handle)
        # Keep every allocation alive so the allocator cannot reuse an address
        # and hide a stale pointer. Change both scalar arguments across launches.
        jobs = []
        shapes = [(1024, 128), (1024, 8), (513, 3), (1000, 8), (64, 16), (525, 15)]
        for step, (n, group_size) in enumerate(shapes * 2):
            codes = [(i * 7 + step) % 16 for i in range(n)]
            payload = layout.pack_uint4(codes)
            packed = torch.tensor(list(payload), dtype=torch.uint8).to("xpu")
            scales = (torch.arange(n // group_size, dtype=torch.float32) + step + 1) / 32
            ref = torch.tensor(codes, dtype=torch.float32) * scales.repeat_interleave(group_size)
            storage = torch.full((1024 + BX * EPT,), -1, dtype=torch.float16, device="xpu")
            jobs.append((packed, scales.to("xpu"), storage, group_size, ref.half()))

        for packed, scales, storage, group_size, expected in jobs:
            n = expected.numel()
            self.assertIs(launch_dequant_u4(self.runner, packed, scales, storage[:n], n, group_size), True)
            self.assertEqual(self.runner.kernel.value, handle)

        # Read back only after the last launch to catch overwrites of earlier outputs.
        for step, (_, _, storage, group_size, expected) in enumerate(jobs):
            n = expected.numel()
            with self.subTest(step=step, n=n, group_size=group_size):
                result = storage.cpu()
                torch.testing.assert_close(result[:n], expected, rtol=0, atol=0)
                self.assertTrue((result[n:] == -1).all().item())


if __name__ == "__main__":
    unittest.main()
