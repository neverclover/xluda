"""A770 Level Zero replay lab. Run under gpu_lock.py with xpu-daily -B -X utf8
-m unittest discover -s tests/esimd_bridge -p test_layerb_l0_replay_lab.py -v
and CUDA_A770_DISABLE=1. Builds a private DLL from this checkout on every run.

The v1 staging ABI feeds both a770_lb_launch and a770_lb_launch_ex2(q,k,gx,flags).
For replay use a770_lb_replay_create(q,anchor,&r), a770_lb_replay_append(r,k,gx)
per staged node, a770_lb_replay_close(r), then a770_lb_replay_run(r,q).
a770_lb_replay_stats(r,&nodes,&runs,&last) reports current nodes, lifetime runs
and last operation status. a770_lb_replay_reset(r) permits rebinding pointers.
a770_lb_replay_destroy(r) waits for outstanding work. Keep all USM tensors and
the stream alive. Status +1 indicates the synchronous queue fallback. The direct
graph comparison uses a private asynchronous immediate list for capture.

Measurements on Xeon D-1581 / Arc A770, Windows WDDM, FP16 layernorm (32, 1024).
Times in microseconds per call or per 16-node chain are medians of three batches
of 200 after eight warmups. The queue columns use the default torch settings.
The immediate columns use UR_L0_USE_IMMEDIATE_COMMANDLISTS=1 at process start.

                         queue host   queue e2e   immediate host   immediate e2e
  1 launch                    42.95       53.37            24.34           24.69
  1 ex2 flags=0               43.13       52.45            20.86           21.18
  1 ex2 flags=2               41.09       49.91            20.32           20.63
 16 launch                   861.43      873.38           373.98          374.63
 16 replay                   144.75      174.17            12.79           13.09

Timing uses staged arguments and a cached sycl_queue. Host time includes ctypes
and any internal wait on ring reuse. End-to-end time includes one final XPU sync
per batch. Queue mode records 32 fenced copies up front. Immediate mode uses one
list. Recording and allocation are outside both timings. Flag 2 omits the SYCL
producer flush and is used only for isolated measurements after synchronization.

The additional FP16 RMSNorm chain test uses (8, 1024), independent sign weights
at every node, eight warmups and a single batch of 200. Measured microseconds
per chain on the same A770, with each intermediate checked against FP32 torch
and the corresponding direct kernel result, were as follows.

                         queue host   queue e2e   immediate host   immediate e2e
 32 launch                  1865.90     1871.64           719.33          720.00
 16 replay                    64.67       78.28            13.34           13.70
 32 replay                   119.61      143.92            12.33           12.65

The 500-run check compares process handles, live torch XPU tensor bytes and
launcher kernel counts after 64 and 500 submissions. It does not measure
driver-private allocations.
"""

import ctypes as C
import importlib.util
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import unittest


ROOT = Path(__file__).resolve().parents[2]
KERNELS = ROOT / "python/cuda_a770/kernels_dg2"
BUILD = Path(r"G:\xluda-esimd\lab_builds\T2B01_CPP_LAUNCH_REPLAY\build")
TEMP = Path(r"G:\xluda-esimd\tmp\T2B01_CPP_LAUNCH_REPLAY")
DLL = BUILD / "bin/Release/cuda_a770_layerb_l0.dll"
LN, RMS, MV = "layernorm_f16_wb", "rmsnorm_f16", "gemv_f16_r1"
WIDTH, EPS = 1024, 1e-5
P, U, Q, I = C.c_void_p, C.c_uint32, C.c_uint64, C.c_int32
PP, PU, PQ, PI = map(C.POINTER, (P, U, Q, I))
TYPES = {"p": Q, "i": I, "f": C.c_float}


class LaunchStats(C.Structure):
    _fields_ = [(name, Q) for name in ("immediate", "ring", "errors", "created", "destroyed")]


def signatures(lib):
    for name, result, args in [
        ("runtime_check", I, []),
        ("get_last_error", C.c_char_p, []),
        ("last_l0_result", U, []),
        ("create_kernel", P, [Q, Q, P, Q, C.c_char_p, PU, U, U, PI]),
        ("destroy_kernel", None, [P]),
        ("arg_storage", P, [P]),
        ("arg_offset", I, [P, U, PU]),
        ("num_args", U, [P]),
        ("kernel_properties", Q, [P, PU, PU, PU]),
        ("get_stats", None, [C.POINTER(LaunchStats)]),
        ("launch", I, [P, P, U]),
        ("launch_ex2", I, [P, P, U, U]),
        ("replay_create", I, [P, P, PP]),
        ("replay_append", I, [P, P, U]),
        ("replay_close", I, [P]),
        ("replay_run", I, [P, P]),
        ("replay_reset", I, [P]),
        ("replay_stats", I, [P, PQ, PQ, PI]),
        ("replay_destroy", I, [P]),
    ]:
        fn = getattr(lib, "a770_lb_" + name)
        fn.argtypes, fn.restype = args, result


def load_shim():
    path = ROOT / "python/cuda_a770/shims/esimd_l0.py"
    spec = importlib.util.spec_from_file_location("_lab_esimd_l0", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def reference(stem, x, w, bias=None, eps=EPS):
    x, w = x.float(), w.float()
    if stem == LN:
        return torch.nn.functional.layer_norm(x, (WIDTH,), w, bias.float(), eps)
    if stem == RMS:
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * w
    return torch.nn.functional.linear(x, w)


class ReplayLab(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        TEMP.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, CUDA_A770_BUILD_ROOT=str(BUILD), TEMP=str(TEMP), TMP=str(TEMP))
        build = subprocess.run(
            ["cmd.exe", "/d", "/c", str(ROOT / "scripts/build_layerb_launcher.bat")],
            cwd=TEMP, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        if build.returncode or not DLL.is_file():
            raise AssertionError(f"launcher build failed ({build.returncode})\n"
                                 + build.stdout.decode("mbcs", errors="replace"))
        print(f"\nBuilt {DLL}", flush=True)
        global torch
        import torch

        if not torch.xpu.is_available():
            raise AssertionError("A770 XPU required")
        cls.lib = C.CDLL(str(DLL))
        signatures(cls.lib)
        cls.shim = load_shim()
        cls.rt = cls.shim._rt()
        if cls.rt is None or cls.rt.kdir.resolve() != KERNELS.resolve():
            raise AssertionError("expected the worktree ESIMD runtime and kernel directory")
        sample = torch.empty(1, device="xpu")
        cls.q, cls.ctx, cls.native, cls.imm = cls.rt._stream_info(torch)
        cls.dev = cls.rt._device_for_context(cls.ctx, sample.data_ptr())
        if cls.lib.a770_lb_runtime_check() != 0:
            raise AssertionError(cls.lib.a770_lb_get_last_error())
        print(f"{torch.xpu.get_device_name()}  immediate={cls.imm}", flush=True)

    def setUp(self):
        self.rng = torch.Generator().manual_seed(713)
        self.keep = []
        self.args = {}
        self.records = set()

    def check(self, rc):
        if rc != 0:
            self.fail(f"launcher rc={rc} {self.lib.a770_lb_get_last_error().decode(errors='replace')}")

    def stats(self, r):
        n, runs, last = Q(), Q(), I()
        self.check(self.lib.a770_lb_replay_stats(r, C.byref(n), C.byref(runs), C.byref(last)))
        return n.value, runs.value, last.value

    def launches(self):
        stats = LaunchStats()
        self.lib.a770_lb_get_stats(C.byref(stats))
        return stats.immediate + stats.ring

    def kernel(self, stem, ctx=None):
        spec = self.shim._KERNEL_SPECS[stem]
        path = KERNELS / (stem + ".zebin")
        self.rt._verify_hash(path, self.rt._expected_sha.get(stem, ""))
        blob = path.read_bytes()
        sizes = (U * len(spec.sig))(*spec.sizes)
        status = I(-1)
        k = self.lib.a770_lb_create_kernel(
            ctx or self.ctx, self.dev, C.create_string_buffer(blob), len(blob),
            None, sizes, len(sizes), spec.bx, C.byref(status),
        )
        self.check(status.value)
        self.assertTrue(k)
        self.args[k] = []
        self.addCleanup(self.release, k)
        local, private, spill = U(), U(), U()
        self.assertEqual(self.lib.a770_lb_kernel_properties(
            k, C.byref(local), C.byref(private), C.byref(spill)), len(spec.sig))
        self.assertEqual(spill.value, 0)
        self.assertEqual(self.lib.a770_lb_num_args(k), len(spec.sig))
        base = self.lib.a770_lb_arg_storage(k)
        self.assertTrue(base)
        end = 0
        for i, kind in enumerate(spec.sig):
            off = U()
            self.check(self.lib.a770_lb_arg_offset(k, i, C.byref(off)))
            typ = TYPES[kind]
            self.assertGreaterEqual(off.value, end)
            self.assertEqual((base + off.value) % C.alignment(typ), 0)
            self.args[k].append(typ.from_address(base + off.value))
            end = off.value + C.sizeof(typ)
        return k

    def release(self, k):
        if k in self.args:
            del self.args[k]
            self.lib.a770_lb_destroy_kernel(k)

    def stage(self, k, *values):
        for dst, value in zip(self.args[k], values, strict=True):
            if isinstance(dst, Q):
                self.keep.append(value)
                dst.value = value.data_ptr()
            else:
                dst.value = value

    def create(self, anchor, q=None):
        out = P()
        self.check(self.lib.a770_lb_replay_create(q or self.q, anchor, C.byref(out)))
        self.assertTrue(out.value)
        self.records.add(out.value)
        self.addCleanup(self.destroy, out.value)
        return out.value

    def destroy(self, r):
        if r in self.records:
            self.check(self.lib.a770_lb_replay_destroy(r))
            self.records.remove(r)

    def record(self, nodes, q=None):
        r = self.create(nodes[0][0], q)
        for k, gx in nodes:
            self.check(self.lib.a770_lb_replay_append(r, k, gx))
        self.check(self.lib.a770_lb_replay_close(r))
        self.assertEqual(self.stats(r), (len(nodes), 0, 0))
        return r

    def replay(self, r, q=None):
        rc = self.lib.a770_lb_replay_run(r, q or self.q)
        if rc != 1:
            self.check(rc)
        return rc

    def rand(self, *shape):
        return torch.randn(shape, generator=self.rng).half()

    def inputs(self, rows=8):
        return self.rand(rows, WIDTH), 1 + self.rand(WIDTH) / 16, self.rand(WIDTH) / 32

    def assert_output(self, actual, ref, gemv=False):
        self.assertEqual(actual.dtype, torch.float16)
        self.assertEqual(actual.shape, ref.shape)
        self.assertEqual(actual.device.type, "xpu")
        cpu = actual.cpu().float()
        self.assertTrue(torch.isfinite(cpu).all().item())
        if gemv:
            self.assertGreater(ref.norm().item(), 0)
            self.assertLessEqual(((cpu - ref).norm() / ref.norm()).item(), 0.02)
        else:
            torch.testing.assert_close(cpu, ref, atol=0.02, rtol=0)
            torch.testing.assert_close(cpu.mean(-1), ref.mean(-1), atol=0.001, rtol=0)

    def test_single_launch_all_signatures(self):
        before = self.launches()
        for stem in (LN, RMS, MV):
            with self.subTest(stem=stem):
                k = self.kernel(stem)
                x, w, b = self.inputs()
                gx = x.size(0)
                if stem == MV:
                    x, w = x[:1], self.rand(512, WIDTH) / 32
                    gx = (w.size(0) + 7) // 8
                ref = reference(stem, x, w, b)
                dx, dw, db = x.xpu(), w.xpu(), b.xpu()
                outputs = []
                for flags in (None, 0):
                    y = torch.full(ref.shape, float("nan"), device="xpu", dtype=torch.half)
                    if stem == MV:
                        self.stage(k, dw, dx, y, w.size(0), WIDTH, 1)
                    elif stem == RMS:
                        self.stage(k, dx, dw, y, WIDTH, EPS)
                    else:
                        self.stage(k, dx, dw, db, y, WIDTH, EPS)
                    if flags is None:
                        self.check(self.lib.a770_lb_launch(self.q, k, gx))
                    else:
                        self.check(self.lib.a770_lb_launch_ex2(self.q, k, gx, flags))
                    outputs.append(y)
                torch.xpu.synchronize()
                for y in outputs:
                    self.assert_output(y, ref, stem == MV)
                self.assertTrue(torch.equal(*outputs))
        self.assertEqual(self.launches() - before, 6)

    def test_mixed_replay_snapshots_each_node(self):
        x, w, b = self.inputs(1)
        matrix = self.rand(512, WIDTH) / 32
        dx, dw, db, mat = x.xpu(), w.xpu(), b.xpu(), matrix.xpu()
        handles = {stem: self.kernel(stem) for stem in (LN, RMS, MV)}
        r = self.create(handles[LN])
        direct, recorded, refs = [], [], []
        ref = x
        for stem in (LN, RMS, LN, RMS, MV):
            k = handles[stem]
            gx = 64 if stem == MV else 1
            ref = reference(stem, ref.half(), matrix if stem == MV else w, b)
            refs.append(ref)
            for outputs in (direct, recorded):
                src = outputs[-1] if outputs else dx
                out = torch.full(ref.shape, float("nan"), device="xpu", dtype=torch.half)
                if stem == MV:
                    self.stage(k, mat, src, out, 512, WIDTH, 1)
                elif stem == LN:
                    self.stage(k, src, dw, db, out, WIDTH, EPS)
                else:
                    self.stage(k, src, dw, out, WIDTH, EPS)
                if outputs is direct:
                    self.check(self.lib.a770_lb_launch(self.q, k, gx))
                else:
                    self.check(self.lib.a770_lb_replay_append(r, k, gx))
                outputs.append(out)
        self.check(self.lib.a770_lb_replay_close(r))
        torch.xpu.synchronize()
        self.assertTrue(all(torch.isnan(t.cpu()).all() for t in recorded))
        rc = self.replay(r)
        torch.xpu.synchronize()
        self.assertEqual(self.stats(r), (5, 1, rc))
        for actual, expected, ref in zip(recorded, direct, refs):
            self.assertTrue(torch.equal(actual, expected))
            self.assert_output(actual, ref, ref.size(-1) == 512)

    def stream_order(self):
        q = torch.xpu.current_stream().sycl_queue
        k = self.kernel(LN)
        x, w, b = self.inputs(32)
        source = x.xpu()
        dx, out = torch.zeros_like(source), torch.full_like(source, float("nan"))
        self.stage(k, dx, w.xpu(), b.xpu(), out, WIDTH, EPS)
        r = self.record([(k, 32)], q)
        # Vary the producer and consume each result across a full 32-slot wrap.
        shifts = range(1, 36)
        results = []
        for shift in shifts:
            dx.copy_(source.roll(shift, dims=1))
            self.replay(r, q)
            results.append(out * 2)
        torch.xpu.synchronize()
        self.assertEqual(self.stats(r)[:2], (1, len(shifts)))
        for y, shift in zip(results, shifts, strict=True):
            self.assert_output(y, 2 * reference(LN, x.roll(shift, dims=1), w, b))

    def test_default_stream_order(self):
        self.assertEqual(torch.xpu.current_stream().sycl_queue, self.q)
        self.stream_order()

    def test_other_stream_order(self):
        stream = torch.xpu.Stream()
        self.keep.append(stream)
        with torch.xpu.stream(stream):
            self.assertNotEqual(stream.sycl_queue, self.q)
            self.stream_order()

    def test_reset_rebinds_and_drains(self):
        k = self.kernel(RMS)
        x, w, _ = self.inputs()
        x2 = self.rand(*x.shape)
        a, b = torch.empty_like(x, device="xpu"), torch.empty_like(x, device="xpu")
        self.stage(k, x.xpu(), w.xpu(), a, WIDTH, EPS)
        r = self.record([(k, 8)])
        self.stage(k, x2.xpu(), w.xpu(), b, WIDTH, 0.25)
        for _ in range(33):
            self.replay(r)
        self.check(self.lib.a770_lb_replay_reset(r))
        self.assertEqual(self.stats(r), (0, 33, 0))
        self.check(self.lib.a770_lb_replay_append(r, k, 8))
        self.check(self.lib.a770_lb_replay_close(r))
        rc = self.replay(r)
        self.assertEqual(self.stats(r), (1, 34, rc))
        self.destroy(r)
        self.assert_output(a, reference(RMS, x, w))
        self.assert_output(b, reference(RMS, x2, w, eps=0.25))
        self.assertFalse(torch.equal(a, b))

    def test_destroy_after_async_launch(self):
        x, w, _ = self.inputs()
        k = self.kernel(RMS)
        dx, neg, dw = x.xpu(), (-x).xpu(), w.xpu()
        a = torch.full_like(x, float("nan"), device="xpu")
        b = torch.full_like(a, float("nan"))
        self.stage(k, dx, dw, a, WIDTH, EPS)
        self.check(self.lib.a770_lb_launch(self.q, k, 8))
        self.stage(k, neg, dw, b, WIDTH, EPS)
        self.check(self.lib.a770_lb_launch_ex2(self.q, k, 8, 0))
        self.release(k)
        self.assertEqual(self.lib.a770_lb_num_args(k), 0)
        self.assert_output(a, reference(RMS, x, w))
        self.assert_output(b, reference(RMS, -x, w))

    def test_released_kernel_pinned_by_recording(self):
        k = self.kernel(RMS)
        x, w, _ = self.inputs()
        out = torch.full_like(x, float("nan"), device="xpu")
        self.stage(k, x.xpu(), w.xpu(), out, WIDTH, EPS)
        r = self.record([(k, 8)])
        self.release(k)
        replacement = self.kernel(RMS)
        self.assertNotEqual(k, replacement)
        self.assertIsNone(self.lib.a770_lb_arg_storage(k))
        self.assertLess(self.lib.a770_lb_launch_ex2(self.q, k, 8, 0), 0)
        self.replay(r)
        self.destroy(r)
        self.assertLess(self.lib.a770_lb_replay_run(r, self.q), 0)
        self.assertLess(self.lib.a770_lb_replay_destroy(r), 0)
        self.assert_output(out, reference(RMS, x, w))

    def test_reject_invalid_layout(self):
        spec = self.shim._KERNEL_SPECS[RMS]
        blob = (KERNELS / (RMS + ".zebin")).read_bytes()
        data = C.create_string_buffer(blob)
        for layout, bx, expected in [
            (spec.sizes, 0, -6),
            (spec.sizes, 1025, -6),
            (spec.sizes[:-1], spec.bx, -4),
            ((0, *spec.sizes[1:]), spec.bx, -9),
        ]:
            status = I()
            sizes = (U * len(layout))(*layout)
            k = self.lib.a770_lb_create_kernel(self.ctx, self.dev, data, len(blob), None,
                                               sizes, len(layout), bx, C.byref(status))
            self.assertIsNone(k)
            self.assertEqual(status.value, expected)
            self.assertTrue(self.lib.a770_lb_get_last_error())

    def test_reject_invalid_handles_and_flags(self):
        lib = self.lib
        k = self.kernel(LN)
        out = P()
        for bad in (None, k + 1, 0xfffffffffffffff0):
            self.assertLess(lib.a770_lb_launch_ex2(self.q, bad, 1, 0), 0)
            self.assertTrue(lib.a770_lb_get_last_error())
            self.assertLess(lib.a770_lb_launch(self.q, bad, 1), 0)
            self.assertLess(lib.a770_lb_replay_create(self.q, bad, C.byref(out)), 0)
            self.assertIsNone(out.value)
            self.assertLess(lib.a770_lb_replay_reset(bad), 0)
            self.assertLess(lib.a770_lb_replay_close(bad), 0)
            self.assertLess(lib.a770_lb_replay_run(bad, self.q), 0)
            self.assertLess(lib.a770_lb_replay_destroy(bad), 0)
        self.assertLess(lib.a770_lb_arg_offset(k, 6, C.byref(U())), 0)
        self.assertLess(lib.a770_lb_arg_offset(k, 0, None), 0)
        self.assertLess(lib.a770_lb_launch_ex2(None, k, 1, 0), 0)
        self.assertLess(lib.a770_lb_launch_ex2(self.q, k, 0, 0), 0)
        self.assertLess(lib.a770_lb_launch_ex2(self.q, k, 1, 1), 0)
        self.assertLess(lib.a770_lb_replay_create(self.q, k, None), 0)

    def test_state_transitions_and_wrong_stream(self):
        k = self.kernel(RMS)
        r = self.create(k)
        lib = self.lib
        self.assertLess(lib.a770_lb_replay_close(r), 0)
        self.assertLess(lib.a770_lb_replay_run(r, self.q), 0)
        self.assertLess(lib.a770_lb_replay_append(r, None, 1), 0)
        self.assertLess(lib.a770_lb_replay_append(r, k, 0), 0)
        err = lib.a770_lb_replay_append(r, k + 1, 1)
        self.assertLess(err, 0)
        self.assertTrue(lib.a770_lb_get_last_error())
        self.assertEqual(self.stats(r), (0, 0, err))
        self.assertLess(lib.a770_lb_replay_stats(r, None, None, None), 0)
        x, w, _ = self.inputs()
        self.stage(k, x.xpu(), w.xpu(), torch.empty_like(x, device="xpu"), WIDTH, EPS)
        self.check(lib.a770_lb_replay_append(r, k, 8))
        self.check(lib.a770_lb_replay_close(r))
        self.assertLess(lib.a770_lb_replay_close(r), 0)
        self.assertLess(lib.a770_lb_replay_append(r, k, 8), 0)
        self.assertLess(lib.a770_lb_replay_run(r, None), 0)
        other = torch.xpu.Stream()
        err = lib.a770_lb_replay_run(r, other.sycl_queue)
        self.assertLess(err, 0)
        self.assertEqual(self.stats(r), (1, 0, err))

    def test_cross_context_refused(self):
        z = self.rt.z
        z.zeContextCreate.argtypes, z.zeContextCreate.restype = [P, P, PP], I
        z.zeContextDestroy.argtypes, z.zeContextDestroy.restype = [P], I
        count = U()
        self.assertEqual(z.zeDriverGet(C.byref(count), None), 0)
        drivers = (P * count.value)()
        self.assertEqual(z.zeDriverGet(C.byref(count), drivers), 0)
        for driver in drivers:
            n = U()
            self.assertEqual(z.zeDeviceGet(driver, C.byref(n), None), 0)
            devices = (P * n.value)()
            self.assertEqual(z.zeDeviceGet(driver, C.byref(n), devices), 0)
            if self.dev in devices:
                break
        else:
            self.fail("cannot locate torch device's L0 driver")
        ctx = P()
        desc = (Q * 3)(0x0D, 0, 0)  # ZE_STRUCTURE_TYPE_CONTEXT_DESC
        self.assertEqual(z.zeContextCreate(driver, desc, C.byref(ctx)), 0)
        self.addCleanup(lambda: self.assertEqual(z.zeContextDestroy(ctx), 0))
        self.assertNotEqual(ctx.value, self.ctx)
        foreign = self.kernel(RMS, ctx.value)
        r = self.create(self.kernel(RMS))
        self.assertEqual(self.lib.a770_lb_launch(self.q, foreign, 1), -5)
        self.assertEqual(self.lib.a770_lb_launch_ex2(self.q, foreign, 1, 0), -5)
        self.assertEqual(self.lib.a770_lb_replay_create(self.q, foreign, C.byref(P())), -5)
        self.assertEqual(self.lib.a770_lb_replay_append(r, foreign, 1), -5)
        self.assertEqual(self.stats(r), (0, 0, -5))

    def test_executable_graph_comparison(self):
        # Use an isolated capture list so a failed capture cannot redirect torch.
        z = self.rt.z
        for name, args in [
            ("zeCommandListCreateImmediate", [P, P, P, PP]),
            ("zeCommandListGetOrdinal", [P, PU]),
            ("zeCommandQueueGetOrdinal", [P, PU]),
            ("zeCommandListBeginGraphCaptureExt", [P, P]),
            ("zeCommandListEndGraphCaptureExt", [P, P, PP]),
            ("zeGraphInstantiateExt", [P, P, PP]),
            ("zeCommandListAppendGraphExt", [P, P, P, P, U, PP]),
            ("zeCommandListHostSynchronize", [P, Q]),
            ("zeExecutableGraphDestroyExt", [P]),
            ("zeGraphDestroyExt", [P]),
            ("zeCommandListDestroy", [P]),
            ("zeKernelDestroy", [P]),
            ("zeModuleDestroy", [P]),
        ]:
            fn = getattr(z, name)
            fn.argtypes, fn.restype = args, I

        class QueueDesc(C.Structure):
            _fields_ = [("stype", U), ("pNext", P), ("ordinal", U), ("index", U),
                        ("flags", U), ("mode", U), ("priority", U)]

        ordinal = U()
        get_ord = z.zeCommandListGetOrdinal if self.imm else z.zeCommandQueueGetOrdinal
        self.assertEqual(get_ord(self.native, C.byref(ordinal)), 0)
        desc = QueueDesc(0x0E, None, ordinal.value, 0, 2, 2, 0)  # in-order, async
        cl, graph, executable = P(), P(), P()
        x, w, _ = self.inputs()
        dx, dw = x.xpu(), w.xpu()
        y = torch.full_like(dx, float("nan"))
        torch.xpu.synchronize()
        spec = self.shim._KERNEL_SPECS[RMS]
        hk = self.rt._get_kernel(self.ctx, self.dev, RMS)
        key = (self.ctx, RMS)
        self.addCleanup(lambda: self.assertEqual(z.zeModuleDestroy(self.rt._modules.pop(key)), 0))
        self.addCleanup(lambda: self.assertEqual(z.zeKernelDestroy(self.rt._kernels.pop(key)), 0))
        self.assertEqual(z.zeKernelSetGroupSize(hk, spec.bx, 1, 1), 0)
        values = (dx.data_ptr(), dw.data_ptr(), y.data_ptr(), WIDTH, EPS)
        for i, (kind, value) in enumerate(zip(spec.sig, values, strict=True)):
            arg = TYPES[kind](value)
            self.assertEqual(z.zeKernelSetArgumentValue(hk, i, C.sizeof(arg), C.byref(arg)), 0)
        self.assertEqual(z.zeCommandListCreateImmediate(self.ctx, self.dev, C.byref(desc), C.byref(cl)), 0)
        self.addCleanup(lambda: self.assertEqual(z.zeCommandListDestroy(cl), 0))
        rc = z.zeCommandListBeginGraphCaptureExt(cl, None)
        if rc in (0x78000002, 0x78000003, 0x78000025):
            print(f"Graph capture unsupported by driver (ze_result_t=0x{rc:08x})")
            self.assertTrue(torch.isnan(y.cpu()).all())
            return
        self.assertEqual(rc, 0)
        gc = self.shim._Gc(x.size(0), 1, 1)
        append_rc = z.zeCommandListAppendLaunchKernel(cl, hk, C.byref(gc), None, 0, None)
        self.assertEqual(z.zeCommandListEndGraphCaptureExt(cl, None, C.byref(graph)), 0)
        self.addCleanup(lambda: self.assertEqual(z.zeGraphDestroyExt(graph), 0))
        self.assertEqual(append_rc, 0)
        self.assertTrue(torch.isnan(y.cpu()).all())
        self.assertEqual(z.zeGraphInstantiateExt(graph, None, C.byref(executable)), 0)
        self.addCleanup(lambda: self.assertEqual(z.zeExecutableGraphDestroyExt(executable), 0))
        for data in (x, -x):
            dx.copy_(data)
            torch.xpu.synchronize()
            self.assertEqual(z.zeCommandListAppendGraphExt(cl, executable, None, None, 0, None), 0)
            self.assertEqual(z.zeCommandListHostSynchronize(cl, Q(-1)), 0)
            self.assert_output(y, reference(RMS, data, w))

    def test_pipeline_benchmark(self):
        # Pre-stage all 16 distinct launches so baseline timing excludes Python
        # writes, tensor allocation, current_stream lookup and record construction.
        x, w, b = self.inputs(32)
        src, dw, db = x.xpu(), w.xpu(), b.xpu()
        nodes, stages = [], []
        for _ in range(16):
            k = self.kernel(LN)
            dst = torch.empty_like(src)
            self.stage(k, src, dw, db, dst, WIDTH, EPS)
            nodes.append((k, 32))
            stages.append(dst)
            src = dst
        r = self.record(nodes)
        q, first = self.q, nodes[0][0]
        old, ex, run = self.lib.a770_lb_launch, self.lib.a770_lb_launch_ex2, self.lib.a770_lb_replay_run

        def direct():
            for k, gx in nodes:
                rc = old(q, k, gx)
                if rc:
                    return rc
            return 0

        batch = 200

        def measure(label, submit):
            torch.xpu.synchronize()
            for _ in range(8):
                self.check(submit())
            torch.xpu.synchronize()
            hosts, totals = [], []
            for _ in range(3):
                start = time.perf_counter_ns()
                for _ in range(batch):
                    rc = submit()
                    if rc:
                        self.check(rc)
                queued = time.perf_counter_ns()
                torch.xpu.synchronize()
                end = time.perf_counter_ns()
                hosts.append((queued - start) / (1000 * batch))
                totals.append((end - start) / (1000 * batch))
            host, e2e = statistics.median(hosts), statistics.median(totals)
            print(f"{label:24} host={host:8.2f} us  e2e={e2e:8.2f} us", flush=True)
            return host

        print("\nFP16 layernorm (32, 1024), median of 3 x 200, us/submission")
        before = self.launches()
        measure("1 launch", lambda: old(q, first, 32))
        stages[0].fill_(float("nan"))
        measure("1 ex2 flags=0", lambda: ex(q, first, 32, 0))
        self.assert_output(stages[0], reference(LN, x, w, b))
        stages[0].fill_(float("nan"))
        measure("1 ex2 flags=2", lambda: ex(q, first, 32, 2))
        self.assert_output(stages[0], reference(LN, x, w, b))
        baseline = measure("16 launch", direct)
        expected = [y.cpu() for y in stages]
        for y in stages:
            y.fill_(float("nan"))
        replay = measure("16 replay", lambda: run(r, q))
        self.assertEqual(self.launches() - before, (3 + 16) * (8 + 3 * batch))
        self.assertEqual(self.stats(r), (16, 8 + 3 * batch, 0))
        for got, want in zip(stages, expected):
            self.assertTrue(torch.isfinite(want).all().item())
            self.assertTrue(torch.equal(got.cpu(), want))
        print(f"16 nodes host ratio = {replay / baseline:.2%}")
        self.assertLessEqual(replay, 0.50 * baseline)

    def test_all_registered_layouts_create_and_release(self):
        # Exercise the width checks against every DG2 ABI, including entries
        # that have both stateless pointers and four-byte bindless indices.
        before, after = LaunchStats(), LaunchStats()
        self.lib.a770_lb_get_stats(C.byref(before))
        specs = self.shim._KERNEL_SPECS
        for stem in sorted(specs):
            with self.subTest(stem=stem):
                k = self.kernel(stem)
                self.release(k)
        self.lib.a770_lb_get_stats(C.byref(after))
        self.assertEqual(after.created - before.created, len(specs))
        self.assertEqual(after.destroyed - before.destroyed, len(specs))
        self.assertEqual(after.errors, before.errors)

    def test_reject_mismatched_argument_widths(self):
        # WithArguments does not receive arg_sizes. Reject invalid layouts
        # before a caller can submit a pointer assembled from adjacent fields.
        for stem in (RMS, "gelu_and_mul_f16"):
            spec = self.shim._KERNEL_SPECS[stem]
            data = C.create_string_buffer((KERNELS / (stem + ".zebin")).read_bytes())
            for index, width in enumerate(spec.sizes):
                with self.subTest(stem=stem, index=index):
                    sizes = (U * len(spec.sig))(*spec.sizes)
                    sizes[index] = 4 if width == 8 else 8
                    status = I()
                    k = self.lib.a770_lb_create_kernel(
                        self.ctx, self.dev, data, len(data) - 1, None, sizes, len(sizes), spec.bx, C.byref(status))
                    if k:
                        self.addCleanup(self.lib.a770_lb_destroy_kernel, k)
                    self.assertIsNone(k)
                    self.assertEqual(status.value, -9)
                    self.assertIn(f"argument {index} ".encode(), self.lib.a770_lb_get_last_error())
            self.assertTrue(self.kernel(stem))

    def test_invalid_grid_and_flags_preserve_recording(self):
        lib = self.lib
        k = self.kernel(RMS)
        x, w, _ = self.inputs(2)
        out = torch.full_like(x, float("nan"), device="xpu")
        self.stage(k, x.xpu(), w.xpu(), out, WIDTH, EPS)
        r = self.create(k)
        self.check(lib.a770_lb_replay_append(r, k, 1))
        before = self.launches()
        self.assertEqual(lib.a770_lb_launch(self.q, k, 0), -1)
        for gx, flags in ((0, 0), (0, 2), (1, 3), (1, 0x80000002), (1, 0xffffffff)):
            self.assertEqual(lib.a770_lb_launch_ex2(self.q, k, gx, flags), -1)
            self.assertTrue(lib.a770_lb_get_last_error())
        self.assertEqual(lib.a770_lb_replay_append(r, k, 0), -1)
        self.assertEqual(self.stats(r), (1, 0, -1))
        self.assertEqual(self.launches(), before)
        self.assertTrue(torch.isnan(out.cpu()).all().item())
        self.check(lib.a770_lb_replay_close(r))
        self.assertEqual(self.stats(r), (1, 0, 0))
        rc = self.replay(r)
        torch.xpu.synchronize()
        self.assertEqual(self.stats(r), (1, 1, rc))
        self.assert_output(out[:1], reference(RMS, x[:1], w))
        self.assertTrue(torch.isnan(out[1].cpu()).all().item())

    def test_500_replays_stable_resources(self):
        # Observe native kernel counts, process handles and live XPU tensor
        # bytes after warming all slots. Preallocate the entire result history.
        win = C.WinDLL("kernel32", use_last_error=True)
        win.GetCurrentProcess.argtypes, win.GetCurrentProcess.restype = [], P
        win.GetProcessHandleCount.argtypes, win.GetProcessHandleCount.restype = [P, PU], I

        def resources():
            count, stats = U(), LaunchStats()
            self.assertTrue(win.GetProcessHandleCount(win.GetCurrentProcess(), C.byref(count)))
            self.lib.a770_lb_get_stats(C.byref(stats))
            return count.value, torch.xpu.memory_allocated(), stats.created, stats.destroyed

        k = self.kernel(RMS)
        x, w, _ = self.inputs(2)
        variants = torch.stack((x, -x)).xpu()
        dx = torch.empty_like(variants[0])
        out = torch.empty_like(dx)
        history = torch.empty((500, *x.shape), device="xpu", dtype=torch.half)
        self.stage(k, dx, w.xpu(), out, WIDTH, EPS)
        r = self.record([(k, 2)])
        for i in range(500):
            dx.copy_(variants[i % 2])
            out.fill_(float("nan"))
            rc = self.replay(r)
            history[i].copy_(out)
            if i == 63:
                torch.xpu.synchronize()
                before = resources()
        torch.xpu.synchronize()
        after = resources()
        self.assertEqual(self.stats(r), (1, 500, rc))
        self.assertEqual(after[1:], before[1:])
        self.assertLessEqual(after[0], before[0])
        expected = reference(RMS, x, w)
        self.assert_output(history, torch.stack((expected, -expected)).repeat(250, 1, 1))
        self.assertTrue(torch.equal(history[::2], history[0].expand_as(history[::2])))
        self.assertTrue(torch.equal(history[1::2], history[1].expand_as(history[1::2])))
        self.destroy(r)
        self.release(k)
        self.assertEqual(resources()[2:], (before[2], before[3] + 1))
        self.assertFalse(self.records)
        self.assertFalse(self.args)

    def test_alternating_streams_share_kernel(self):
        # Both recordings use the same native kernel, but their pointers,
        # producer writes, consumers and stream-local submission counts differ.
        k = self.kernel(LN)
        streams = (torch.xpu.current_stream(), torch.xpu.Stream())
        self.keep.extend(streams)
        self.assertNotEqual(streams[0].sycl_queue, streams[1].sycl_queue)
        lanes = []
        for stream in streams:
            with torch.xpu.stream(stream):
                x, w, b = self.inputs(4)
                src = x.xpu()
                dx, y = torch.empty_like(src), torch.empty_like(src)
                self.stage(k, dx, w.xpu(), b.xpu(), y, WIDTH, EPS)
                r = self.record([(k, 4)], stream.sycl_queue)
                lanes.append((r, src, dx, y, x, w, b))
        results = []
        for i in range(37):
            for j, stream in enumerate(streams):
                r, src, dx, y, *_ = lanes[j]
                with torch.xpu.stream(stream):
                    dx.copy_(src.roll(i + j, dims=1))
                    self.replay(r, torch.xpu.current_stream().sycl_queue)
                    results.append((j, i, y * (j + 1)))
        torch.xpu.synchronize()
        for r, *_ in lanes:
            self.assertEqual(self.stats(r)[:2], (1, 37))
        for j, i, y in results:
            x, w, b = lanes[j][-3:]
            self.assert_output(y, (j + 1) * reference(LN, x.roll(i + j, dims=1), w, b))

    def test_reset_changes_chain_length_grid_and_scalars(self):
        k = self.kernel(RMS)
        r = self.create(k)
        previous = []
        runs = 0
        for length, rows in ((3, 7), (1, 1), (5, 3), (2, 8)):
            self.check(self.lib.a770_lb_replay_reset(r))
            self.assertEqual(self.stats(r), (0, runs, 0))
            for old in previous:
                old.fill_(float("nan"))
            x, w, _ = self.inputs(rows)
            src, dw = x.xpu(), w.xpu()
            outputs = []
            for i in range(length):
                eps = (i + 1) / 16
                y = torch.full_like(src, float("nan"))
                self.stage(k, src, dw, y, WIDTH, eps)
                self.check(self.lib.a770_lb_replay_append(r, k, rows))
                self.assertEqual(self.stats(r), (i + 1, runs, 0))
                ref = reference(RMS, x, w, eps=eps)
                outputs.append((y, ref))
                src, x = y, ref.half()
            self.check(self.lib.a770_lb_replay_close(r))
            for _ in range(35):
                rc = self.replay(r)
                runs += 1
            self.assertEqual(self.stats(r), (length, runs, rc))
            torch.xpu.synchronize()
            for y, ref in outputs:
                self.assert_output(y, ref)
            for old in previous:
                self.assertTrue(torch.isnan(old.cpu()).all().item())
            previous = [y for y, _ in outputs]

    def test_concurrent_replay_and_thread_local_errors(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier

        x, w, _ = self.inputs()
        k = self.kernel(RMS)
        out = torch.full_like(x, float("nan"), device="xpu")
        self.stage(k, x.xpu(), w.xpu(), out, WIDTH, EPS)
        r = self.record([(k, 8)])
        torch.xpu.synchronize()
        both = Barrier(2, timeout=15)

        def worker(which):
            # No shared staging writes. Both errors must be visible to their
            # own callers after both DLL calls have finished.
            if which:
                rc = self.lib.a770_lb_replay_run(None, self.q)
            else:
                rc = self.lib.a770_lb_launch_ex2(self.q, k, 0, 0)
            both.wait()
            message = self.lib.a770_lb_get_last_error()
            for _ in range(70):
                self.replay(r)
            return rc, message

        with ThreadPoolExecutor(max_workers=2) as workers:
            a, b = workers.map(worker, (0, 1))
        self.assertEqual((a[0], b[0]), (-1, -1))
        self.assertIn(b"group count", a[1])
        self.assertIn(b"replay handle", b[1])
        self.assertEqual(self.stats(r)[:2], (1, 140))
        self.destroy(r)
        self.assert_output(out, reference(RMS, x, w))

    def test_32_node_chain_scaling(self):
        # Distinct sign vectors make every intermediate observable without
        # multiplying the dynamic range over 32 FP16 rounding boundaries.
        rows, batch = 8, 200
        x = self.rand(rows, WIDTH)
        src = x.xpu()
        nodes, stages, refs = [], [], []
        for _ in range(32):
            k = self.kernel(RMS)
            w = (torch.randint(2, (WIDTH,), generator=self.rng) * 2 - 1).half()
            y = torch.full_like(src, float("nan"))
            self.stage(k, src, w.xpu(), y, WIDTH, EPS)
            nodes.append((k, rows))
            stages.append(y)
            refs.append(reference(RMS, x, w))
            src, x = y, refs[-1].half()
        short = self.record(nodes[:16])
        full = self.record(nodes)
        launch, run, q = self.lib.a770_lb_launch, self.lib.a770_lb_replay_run, self.q

        def direct():
            for handle, gx in nodes:
                rc = launch(q, handle, gx)
                if rc:
                    return rc
            return 0

        def measure(submit):
            for _ in range(8):
                self.check(submit())
            torch.xpu.synchronize()
            start = time.perf_counter_ns()
            for _ in range(batch):
                rc = submit()
                if rc:
                    self.check(rc)
            queued = time.perf_counter_ns()
            torch.xpu.synchronize()
            done = time.perf_counter_ns()
            return (queued - start) / (1000 * batch), (done - start) / (1000 * batch)

        before = self.launches()
        base, base_e2e = measure(direct)
        expected = [y.cpu() for y in stages]
        half, half_e2e = measure(lambda: run(short, q))
        for y in stages:
            y.fill_(float("nan"))
        host, e2e = measure(lambda: run(full, q))
        self.assertEqual(self.launches() - before, (batch + 8) * 32)
        self.assertEqual(self.stats(short), (16, batch + 8, 0))
        self.assertEqual(self.stats(full), (32, batch + 8, 0))
        for y, want, ref in zip(stages, expected, refs, strict=True):
            self.assertTrue(torch.equal(y.cpu(), want))
            self.assert_output(y, ref)
        print(f"\nRMSNorm (8, 1024), host/e2e us per chain, {batch} submissions"
              f"\n32 direct {base:.2f}/{base_e2e:.2f}, 16 replay {half:.2f}/{half_e2e:.2f},"
              f" 32 replay {host:.2f}/{e2e:.2f}"
              f"\n32/16 replay host {host / half:.2f}x, e2e {e2e / half_e2e:.2f}x,"
              f" 32 replay/direct host {host / base:.2%}", flush=True)
        self.assertLessEqual(host, 0.50 * base)


if __name__ == "__main__":
    unittest.main()
