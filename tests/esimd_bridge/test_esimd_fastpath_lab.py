"""A770 integration and timing tests. Run under gpu_lock.py with xpu-daily."""

import ctypes
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
from statistics import median
import sys
from time import perf_counter_ns
from timeit import repeat
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
SHIMS = ROOT / "python/cuda_a770/shims"
BUILD = Path(r"G:\xluda-esimd\tmp\T2B02_PY_DISPATCH_FAST\kernels_dg2")
DLL = r"G:\xluda-esimd\worktrees\INTEG\build\bin\Release\cuda_a770_layerb_l0.dll"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _stage_kernels():
    # These Aurex sources are not build_esimd_kernels.py targets. Reuse the
    # shipped DG2 AOT images for both paths, checking the manifest on each run.
    source = SHIMS.parent / "kernels_dg2"
    BUILD.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    kernels = {}
    for name, info in manifest["kernels"].items():
        if not name.startswith(("layernorm_", "softmax_", "gemv_", "rmsnorm_")):
            continue
        target = BUILD / name
        if not target.exists() or hashlib.sha256(target.read_bytes()).hexdigest() != info["sha256"]:
            blob = (source / name).read_bytes()
            if hashlib.sha256(blob).hexdigest() != info["sha256"]:
                raise ValueError(f"unexpected zebin contents for {name}")
            target.write_bytes(blob)
        kernels[name] = info
    (BUILD / "manifest.json").write_text(json.dumps({"kernels": kernels}), encoding="utf-8")


def _rand(*shape, dtype):
    return torch.randn(shape, dtype=dtype, device="xpu")


def _native_count():
    stats = (ctypes.c_uint64 * 5)()
    es._NATIVE_LIB.a770_lb_get_stats(stats)
    return stats[0] + stats[1]  # immediate + queue ring


class FastDispatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global torch, F, lab, es
        _stage_kernels()
        for name, value in (("CUDA_A770_LAYERB_L0_DLL", DLL),
                            ("CUDA_A770_ESIMD_KERNEL_DIR", str(BUILD))):
            old = os.environ.get(name)
            if old is None:
                cls.addClassCleanup(os.environ.pop, name, None)
            else:
                cls.addClassCleanup(os.environ.__setitem__, name, old)
            os.environ[name] = value
        es = _load("lab_worktree_l0", SHIMS / "esimd_l0.py")
        lab = _load("lab_worktree_fast", SHIMS / "esimd_fastpath_lab.py")
        import torch
        import torch.nn.functional as F

        torch.manual_seed(531)
        torch.xpu.init()
        cls.fast = lab.FastDispatch(es)
        lib = es._native_lib()
        if lib is None or Path(lib._name) != Path(DLL):
            raise RuntimeError(f"expected the integration DLL, got {es._NATIVE_LIB_ERROR}")
        lib.a770_lb_get_stats.argtypes = [ctypes.POINTER(ctypes.c_uint64)]
        lib.a770_lb_get_stats.restype = None

    def _compare(self, stem, method, args, ref):
        original = {"layernorm": es.try_layernorm, "softmax": es.try_softmax,
                    "linear": es.try_gemv, "rmsnorm": es.try_rmsnorm}[method]
        counter = es._STAT[f"launches_{self.mode}_by_stem"]
        before = counter.get(stem, 0)
        result = getattr(self.fast, method)(*args)
        self.assertIsNotNone(result, stem)
        self.assertEqual(counter.get(stem), before + 1, stem)
        other = original(*(args[::-1] if method == "linear" else args))
        self.assertIsNotNone(other, stem)
        self.assertEqual(counter.get(stem), before + 2, stem)
        self.assertEqual(result.shape, ref.shape)
        self.assertEqual(result.dtype, args[0].dtype)
        self.assertEqual(result.device, args[0].device)
        self.assertTrue(result.is_contiguous())
        self.assertEqual(result.stride(), other.stride())
        self.assertNotEqual(result.data_ptr(), args[0].data_ptr())
        actual = result.cpu()
        torch.testing.assert_close(actual, other.cpu(), rtol=0, atol=0)
        got = actual.float()
        self.assertTrue(torch.isfinite(got).all())
        if method == "linear":
            self.assertLessEqual((got - ref).norm().item() / ref.norm().item(), 0.02)
        elif method == "softmax":
            self.assertGreaterEqual(got.min().item(), 0)
            self.assertLessEqual(got.max().item(), 1)
            self.assertLess((got.sum(-1) - 1).abs().max().item(), 0.006)
            torch.testing.assert_close(got, ref, atol=5e-4, rtol=0.01)
        else:
            tol = {torch.float16: 0.003, torch.bfloat16: 0.012, torch.float32: 5e-5}[actual.dtype]
            torch.testing.assert_close(got, ref, atol=tol, rtol=tol)

    def _matrix(self, mode):
        self.mode = mode
        before = _native_count()
        start = es._STAT[f"launches_{mode}_total"]
        rng = random.Random(142)
        for dt, tag, limit in ((torch.float16, "f16", 1024), (torch.bfloat16, "bf16", 1024),
                               (torch.float32, "f32", 512)):
            for c in (128, limit, limit + 8):
                for flags in range(4):
                    with self.subTest(ln=(dt, c, flags)):
                        eps = 10 ** rng.uniform(-6, -1)
                        rows = rng.randint(1, 6)
                        x = _rand(2, rows, c, dtype=dt) if c == 128 else _rand(rows, c, dtype=dt)
                        w = _rand(c, dtype=dt) if flags & 1 else None
                        b = _rand(c, dtype=dt) if flags & 2 else None
                        if dt == torch.float16 and w is None:
                            self.assertIsNone(self.fast.layernorm(x, w, b, eps))
                            self.assertIsNone(es.try_layernorm(x, w, b, eps))
                            continue
                        suffix = "wg64" if c <= limit else "wg128"
                        if dt == torch.float16:
                            suffix = "w" if b is None else "wb"
                        ref = F.layer_norm(x.cpu().float(), (c,), None if w is None else w.cpu().float(),
                                           None if b is None else b.cpu().float(), eps)
                        exp_stem = f"layernorm_{tag}_{suffix}"
                        if dt == torch.float16 and suffix == "wb":
                            opt_s = es._layernorm_f16_opt_stem(c, int(x.numel()) // c)
                            if opt_s is not None:
                                exp_stem = opt_s
                        self._compare(exp_stem, "layernorm", (x, w, b, eps), ref)
            if dt == torch.float32:
                continue
            for c in (8, 100, 128, 129, 150, 512, 1000, 1024, 1032, 2048):
                with self.subTest(sm=(dt, c)):
                    x = _rand(rng.randint(9, 23), c, dtype=dt)
                    stem = "softmax_f16"
                    if dt == torch.bfloat16:
                        suffix = "sm" if c <= 128 else "reg1024" if c in (512, 1000, 1024) else "online"
                        stem = f"softmax_bf16_{suffix}"
                    self._compare(stem, "softmax", (x, rng.choice((-1, 1))), torch.softmax(x.cpu().float(), -1))
                    self.assertIsNone(self.fast.softmax(x, 0))
                    self.assertIsNone(es.try_softmax(x, 0))
            for rows in (None, 1, 2, 3, 4):
                for k in (128, 520):
                    with self.subTest(gemv=(dt, rows, k)):
                        m = rng.randint(33, 121)
                        x = _rand(*((rows, k) if rows else (k,)), dtype=dt)
                        w = _rand(m, k, dtype=dt)
                        self._compare(f"gemv_{tag}_r{rows or 1}", "linear", (x, w),
                                      F.linear(x.cpu().float(), w.cpu().float()))
            x, w = _rand(2, 130, dtype=dt), _rand(32, 130, dtype=dt)
            self.assertIsNone(self.fast.linear(x, w))
            self.assertIsNone(es.try_gemv(w, x))
            for c in (64, 136, 1024, 2048):
                with self.subTest(rms=(dt, c)):
                    x = _rand(rng.randint(1, 7), c, dtype=dt)
                    w = _rand(c, dtype=dt)
                    eps = 10 ** rng.uniform(-6, -1)
                    xf = x.cpu().float()
                    ref = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps) * w.cpu().float()
                    self._compare(f"rmsnorm_{tag}", "rmsnorm", (x, w, eps), ref)
        delta = es._STAT[f"launches_{mode}_total"] - start
        self.assertGreater(delta, 0)
        self.assertEqual(_native_count() - before, delta if mode == "native" else 0)
        self.assertEqual(es._STAT["internal_exceptions"], 0)

    def test_01_default_native(self):
        self.assertTrue(es._native_launch_allowed())
        self._matrix("native")
        self.assertEqual(len(self.fast._writers), 21)
        self.assertIn("layernorm_f16_t2b_opt_bx16", self.fast._writers)
        # Compare with the DLL's actual storage, independently of the ctypes
        # refs used to construct the writer. No synthetic arguments are launched.
        lib = es._native_lib()
        rng = random.Random(724)
        with es._LOCK:
            for stem, (handle, pack) in self.fast._writers.items():
                spec = es._KERNEL_SPECS[stem]
                storage = pack.args[0]
                base = lib.a770_lb_arg_storage(handle.h)
                self.assertEqual(base, ctypes.addressof(storage))
                for i, (ref, size) in enumerate(zip(handle.refs, spec.sizes, strict=True)):
                    off = ctypes.c_uint32()
                    self.assertEqual(lib.a770_lb_arg_offset(handle.h, i, ctypes.byref(off)), 0)
                    self.assertEqual(base + off.value, ctypes.addressof(ref))
                    self.assertEqual(ctypes.sizeof(ref), size)
                    self.assertLessEqual(off.value + size, len(storage))
                saved = [ref.value for ref in handle.refs]
                try:
                    for _ in range(32):
                        vals = [rng.uniform(-0.1, 0.1) if k == "f" else
                                rng.getrandbits(64 if k == "p" else 31) for k in spec.sig]
                        pack(*vals)
                        got = bytes(storage)
                        for ref, val in zip(handle.refs, vals):
                            ref.value = val
                        self.assertEqual(got, bytes(storage), stem)
                finally:
                    for ref, val in zip(handle.refs, saved):
                        ref.value = val

    def test_02_python_l0(self):
        saved = es._native_launch_allowed
        with patch.object(es, "_native_launch_allowed", lambda: False):
            self._matrix("python")
        self.assertIs(es._native_launch_allowed, saved)
        self.assertGreaterEqual(len(es._rt()._kernels), 20)

    def test_03_nondefault_stream(self):
        default = torch.xpu.current_stream()
        stream = torch.xpu.Stream()
        with torch.xpu.stream(stream):
            self.assertNotEqual(torch.xpu.current_stream().sycl_queue, default.sycl_queue)
            self._matrix("native")
        self.assertEqual(torch.xpu.current_stream(), default)

    def _expect_no_launch(self):
        def counts():
            return (_native_count(), es._STAT["launches_native_total"],
                    es._STAT["launches_python_total"], es._STAT["internal_exceptions"])

        before = counts()
        self.addCleanup(lambda: self.assertEqual(counts(), before))

    def test_04_cpu_and_device_mismatch(self):
        self._expect_no_launch()
        f = self.fast
        cpu = torch.randn(2, 64, dtype=torch.float16)
        w, mat = cpu[0], cpu
        self.assertIsNone(f.layernorm(cpu, w, w))
        self.assertIsNone(f.softmax(cpu))
        self.assertIsNone(f.linear(cpu, mat))
        self.assertIsNone(f.rmsnorm(cpu, w))
        x = cpu.xpu()
        self.assertIsNone(f.layernorm(x, w))
        self.assertIsNone(f.layernorm(x, x[0], w))
        self.assertIsNone(f.linear(x, mat))
        self.assertIsNone(f.rmsnorm(x, w))

    def test_05_grad_layout_alignment(self):
        self._expect_no_launch()
        f = self.fast
        x = _rand(2, 64, dtype=torch.float16)
        w = x[0]
        shifted = _rand(129, dtype=x.dtype)[1:].view(2, 64)
        self.assertTrue(shifted.is_contiguous())
        self.assertNotEqual(shifted.data_ptr() & 15, 0)
        for bad in (x.detach().requires_grad_(), x.t().contiguous().t(),
                    _rand(2, 128, dtype=x.dtype)[:, ::2], shifted):
            self.assertIsNone(f.layernorm(bad, w, w))
            self.assertIsNone(f.softmax(bad))
            self.assertIsNone(f.linear(bad, x))
            self.assertIsNone(f.rmsnorm(bad, w))
            self.assertIsNone(f.linear(x, bad))
        for bad in (w.detach().requires_grad_(), x.flatten()[::2], shifted[0]):
            self.assertIsNone(f.layernorm(x, bad))
            self.assertIsNone(f.layernorm(x, w, bad))
            self.assertIsNone(f.rmsnorm(x, bad))

    def test_06_ranks_and_dtypes(self):
        self._expect_no_launch()
        f = self.fast
        x = _rand(2, 64, dtype=torch.bfloat16)
        w = x[0]
        for bad in (w[:56], w.reshape(1, -1), w.half()):
            self.assertIsNone(f.layernorm(x, bad))
            self.assertIsNone(f.layernorm(x, w, bad))
            self.assertIsNone(f.rmsnorm(x, bad))
        self.assertIsNone(f.layernorm(x.long()))
        self.assertIsNone(f.softmax(x.float()))
        self.assertIsNone(f.softmax(x, -2))
        self.assertIsNone(f.softmax(x, 2))
        self.assertIsNone(f.rmsnorm(x.float(), w.float()))
        self.assertIsNone(f.linear(x.float(), x.float()))
        self.assertIsNone(f.linear(x, x.half()))
        self.assertIsNone(f.linear(x, w))
        self.assertIsNone(f.linear(x.unsqueeze(0), x))
        self.assertIsNone(f.linear(w[:56], x))
        self.assertIsNone(f.linear(x[:, :56].contiguous(), x))
        self.assertIsNone(f.linear(_rand(5, 64, dtype=x.dtype), x))
        scalar = w[0]
        self.assertIsNone(f.layernorm(scalar))
        self.assertIsNone(f.softmax(scalar))
        self.assertIsNone(f.rmsnorm(scalar, w))

    def test_07_size_limits(self):
        self._expect_no_launch()
        f = self.fast
        for n, c in ((0, 64), (2, 0), (2, 17), (1, 65544)):
            x = _rand(n, c, dtype=torch.bfloat16)
            w = _rand(c, dtype=x.dtype)
            self.assertIsNone(f.layernorm(x, w))
            self.assertIsNone(f.rmsnorm(x, w))
            if c != 17:
                self.assertIsNone(f.softmax(x))
        x = _rand(1, 32776, dtype=torch.float16)
        self.assertIsNone(f.rmsnorm(x, x[0]))
        self.assertIsNone(f.softmax(x))
        for n, m, k in ((0, 8, 64), (1, 0, 64), (1, 8, 0), (1, 8, 131080)):
            self.assertIsNone(f.linear(_rand(n, k, dtype=x.dtype), _rand(m, k, dtype=x.dtype)))

    def test_08_switches(self):
        f = lab.FastDispatch(es, enable_ln=False, enable_gemv=False, enable_softmax=False,
                             enable_rmsnorm=False)
        x = _rand(2, 64, dtype=torch.bfloat16)
        self.assertIsNone(f.layernorm(x))
        self.assertIsNone(f.softmax(x))
        self.assertIsNone(f.linear(x, x))
        self.assertIsNone(f.rmsnorm(x, x[0]))
        with patch.object(os.environ, "get", side_effect=AssertionError("late environment lookup")):
            self.assertIsNotNone(self.fast.layernorm(x))
            self.assertIsNotNone(self.fast.softmax(x))
            self.assertIsNotNone(self.fast.linear(x, x))
            self.assertIsNotNone(self.fast.rmsnorm(x, x[0]))

    def test_09_component_costs(self):
        x = _rand(32, 1024, dtype=torch.bfloat16)
        w, b = x[0], x[1]
        y = self.fast.layernorm(x, w, b)
        self.assertIsNotNone(y)
        stem = "layernorm_bf16_wg64"
        handle, pack = self.fast._writers[stem]
        vals = (x.data_ptr(), w.data_ptr(), b.data_ptr(), y.data_ptr(), 1024, 1e-5, 3)
        refs = handle.refs

        def loop():
            for r, v in zip(refs, vals):
                r.value = v

        variants = {
            "size": lambda: x.size(-1),
            "shape": lambda: x.shape[-1],
            "is_xpu": lambda: x.is_xpu,
            "device": lambda: x.device.type == "xpu",
            "empty": lambda: torch.empty(x.shape, dtype=x.dtype, device=x.device),
            "like": lambda: torch.empty_like(x),
            "new": lambda: x.new_empty(x.shape),
            "queue": lambda: torch.xpu.current_stream().sycl_queue,
            "refs": loop,
            "pack": lambda: pack(*vals),
        }
        if self.fast._empty_2d:
            alloc = self.fast._empty_2d
            variants["inductor"] = lambda: alloc((32, 1024), (1024, 1), x.dtype)
        raw = getattr(torch._C, "_xpu_getCurrentRawStream", None)
        if raw:
            with torch.xpu.stream(torch.xpu.Stream()):
                self.assertEqual(raw(x.get_device()), torch.xpu.current_stream().sycl_queue)
            self.assertEqual(raw(x.get_device()), torch.xpu.current_stream().sycl_queue)
            variants["raw"] = lambda: raw(x.get_device())
        with es._LOCK:
            for name, fn in variants.items():
                us = median(repeat(fn, number=3000, repeat=5)) * 1e6 / 3000
                print(f"{name}={us:.2f}", end=" ", flush=True)
            print("us", flush=True)

    def test_rank_one_and_handle_rebinding(self):
        self.mode = "native"
        x = _rand(128, dtype=torch.bfloat16)
        xf = x.cpu().float()
        self._compare("softmax_bf16_sm", "softmax", (x, 0), torch.softmax(xf, 0))
        self._compare("rmsnorm_bf16", "rmsnorm", (x, x), F.rms_norm(xf, (128,), xf, 1e-6))
        stem = "layernorm_bf16_wg64"
        self._compare(stem, "layernorm", (x,), F.layer_norm(xf, (128,)))
        handle = es._NATIVE_HANDLES[stem]
        # Change the Python wrapper identity while retaining the real DLL handle.
        alias = es._NativeKernel(stem, handle.h, handle.refs)
        matrix = x.view(1, -1)
        with patch.dict(es._NATIVE_HANDLES, {stem: alias}), patch.object(self.fast, "_empty_2d", None):
            self._compare(stem, "layernorm", (matrix,), F.layer_norm(xf.view(1, -1), (128,)))
            self.assertIs(self.fast._writers[stem][0], alias)
        self._compare(stem, "layernorm", (x,), F.layer_norm(xf, (128,)))
        self.assertIs(self.fast._writers[stem][0], handle)

    def _pin_benchmark_thread(self):
        # Keep the timed thread on the same logical CPU across all three paths.
        win = ctypes.WinDLL("kernel32", use_last_error=True)
        win.GetCurrentThread.restype = ctypes.c_void_p
        win.SetThreadAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        win.SetThreadAffinityMask.restype = ctypes.c_size_t
        thread = win.GetCurrentThread()
        # Keep clear of the boot processor handling device interrupts.
        mask = ctypes.c_size_t()
        system = ctypes.c_size_t()
        win.GetCurrentProcess.restype = ctypes.c_void_p
        win.GetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t),
                                               ctypes.POINTER(ctypes.c_size_t)]
        win.GetProcessAffinityMask(win.GetCurrentProcess(), ctypes.byref(mask), ctypes.byref(system))
        processors = mask.value & ~3 or mask.value
        previous = win.SetThreadAffinityMask(thread, processors & -processors)
        if previous:
            self.addCleanup(win.SetThreadAffinityMask, thread, previous)

    def _measure(self, fns, n, rounds):
        """Each batch starts with an empty queue. Rotate the order to share drift."""
        samples = [[], [], []]
        for r in range(rounds):
            for i in range(3):
                idx = (i + r) % 3
                fn = fns[idx]
                before = _native_count()
                start = perf_counter_ns()
                for _ in range(n):
                    fn()
                host = perf_counter_ns()
                torch.xpu.synchronize()
                end = perf_counter_ns()
                self.assertEqual(_native_count() - before, n if idx < 2 else 0)
                samples[idx].append(((host - start) / (1000 * n), (end - start) / (1000 * n)))
        return [tuple(map(median, zip(*sample))) for sample in samples]

    def test_10_pipeline_and_host(self):
        self._pin_benchmark_thread()
        print("\nMedian us/call (32 host, 500 enqueue, 500 e2e)", flush=True)
        print(f"{'input':22} {'fast':>23} {'try_*':>23} {'torch':>23}   fast/try host")
        f = self.fast
        x = _rand(32, 1024, dtype=torch.bfloat16)
        w, b = _rand(1024, dtype=x.dtype), _rand(1024, dtype=x.dtype)
        s = _rand(128, 512, dtype=x.dtype)
        a = _rand(1, 4096, dtype=torch.float16)
        mat = _rand(4096, 4096, dtype=a.dtype)
        u, v = _rand(32, 1024, dtype=a.dtype), _rand(1024, dtype=a.dtype)
        cases = (
            ("LN bf16 32x1024", lambda: f.layernorm(x, w, b, 1e-5),
             lambda: es.try_layernorm(x, w, b, 1e-5), lambda: F.layer_norm(x, (1024,), w, b, 1e-5)),
            ("SM bf16 128x512", lambda: f.softmax(s, -1),
             lambda: es.try_softmax(s, -1), lambda: torch.softmax(s, -1)),
            ("GEMV f16 B1 4096x4096", lambda: f.linear(a, mat),
             lambda: es.try_gemv(mat, a), lambda: F.linear(a, mat)),
            # Same-dtype public API. This XPU build lacks an aten::_fused_rms_norm kernel.
            ("RMS f16 32x1024", lambda: f.rmsnorm(u, v, 1e-6),
             lambda: es.try_rmsnorm(u, v, 1e-6), lambda: F.rms_norm(u, (1024,), v, 1e-6)),
        )
        for name, *fns in cases:
            for fn in fns:
                for _ in range(32):
                    self.assertIsNotNone(fn())
            torch.xpu.synchronize()
            # Ring reuse can block the host on slot 33. Both 500-call
            # measurements include that wait. Each batch has one final sync.
            bursts = self._measure(fns, 32, 60)
            full = self._measure(fns, 500, 9)
            times = [(burst[0], *pipeline) for burst, pipeline in zip(bursts, full)]
            ratio = times[0][0] / times[1][0]
            print(f"{name:22} " + " ".join(f"{h:7.2f} {t:7.2f} {e:7.2f}" for h, t, e in times)
                  + f"  {ratio:7.2%}", flush=True)
            with self.subTest(case=name):
                self.assertLessEqual(times[0][0], 0.70 * times[1][0])

    def test_11_thousand_alternating_launches(self):
        # All calls share the same staging buffer. Vary its pointer, int, float
        # and flags fields. Keep every output alive until the burst is complete.
        groups = []
        for flags, (rows, cols, eps) in enumerate(((1, 64, 0.25), (3, 136, 0.01),
                                                   (7, 256, 1e-6), (2, 512, 1.0))):
            x = torch.randn(250, rows, cols, dtype=torch.bfloat16)
            w = torch.randn(cols, dtype=x.dtype) if flags & 1 else None
            b = torch.randn(cols, dtype=x.dtype) if flags & 2 else None
            ref = F.layer_norm(x.float(), (cols,), None if w is None else w.float(),
                               None if b is None else b.float(), eps)
            groups.append((x.xpu().unbind(), None if w is None else w.xpu(),
                           None if b is None else b.xpu(), eps, ref))

        calls = [(xs[i], w, b, eps) for i in range(250) for xs, w, b, eps, _ in groups]
        stem = "layernorm_bf16_wg64"
        counts = es._STAT["launches_native_by_stem"]
        start = counts.get(stem, 0)
        before = _native_count()
        results = [self.fast.layernorm(*args) for args in calls]
        torch.xpu.synchronize()
        self.assertEqual(len(results), 1000)
        self.assertEqual(_native_count() - before, 1000)
        self.assertEqual(counts[stem] - start, 1000)
        for i, result in enumerate(results):
            self.assertIsNotNone(result, i)
            self.assertEqual(result.shape, calls[i][0].shape, i)
            self.assertEqual(result.dtype, torch.bfloat16, i)
        for j, group in enumerate(groups):
            actual = torch.stack(results[j::4]).cpu().float()
            torch.testing.assert_close(actual, group[-1], atol=0.012, rtol=0.012)

    def test_12_shared_dispatch_four_threads(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier, get_ident

        # Start with a cold per-instance writer cache. Each thread submits to
        # its own queue, contending for the same four DLL argument buffers.
        shared = lab.FastDispatch(es)
        barrier = Barrier(4, timeout=30)
        streams = [torch.xpu.Stream() for _ in range(4)]
        self.assertEqual(len({s.sycl_queue for s in streams}), 4)
        inputs, refs = [], []
        for i, cols in enumerate((256, 384, 512, 768)):
            x = torch.randn(2, cols, dtype=torch.float16)
            w = torch.randn(cols, dtype=x.dtype)
            b = torch.randn(cols, dtype=x.dtype)
            mat = torch.randn(33 + i, cols, dtype=x.dtype)
            eps = 10.0 ** (i - 3)
            inputs.append((x.xpu(), w.xpu(), b.xpu(), mat.xpu(), eps))
            refs.append((F.layer_norm(x.float(), (cols,), w.float(), b.float(), eps),
                         x.float().softmax(-1), F.linear(x.float(), mat.float()),
                         F.rms_norm(x.float(), (cols,), w.float(), eps)))
        torch.xpu.synchronize()

        def worker(i):
            x, w, b, mat, eps = inputs[i]
            stream = streams[i]
            with torch.xpu.stream(stream):
                calls = (lambda: shared.layernorm(x, w, b, eps), lambda: shared.softmax(x),
                         lambda: shared.linear(x, mat), lambda: shared.rmsnorm(x, w, eps))
                outputs = []
                for step in range(64):
                    barrier.wait()
                    outputs.append(calls[step % 4]())
                stream.synchronize()
                return get_ident(), torch.xpu.current_stream().sycl_queue, outputs

        before = _native_count()
        start = es._STAT["launches_native_total"]
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(worker, i) for i in range(4)]
            batches = [future.result(timeout=60) for future in futures]
        self.assertEqual(len({tid for tid, _, _ in batches}), 4)
        self.assertEqual(_native_count() - before, 256)
        self.assertEqual(es._STAT["launches_native_total"] - start, 256)
        for i, (_, queue, outputs) in enumerate(batches):
            self.assertEqual(queue, streams[i].sycl_queue)
            self.assertEqual(len(outputs), 64)
            self.assertTrue(all(y is not None and y.dtype == torch.float16 for y in outputs))
            for op, ref in enumerate(refs[i]):
                got = torch.stack(outputs[op::4]).cpu().float()
                expected = ref.expand(16, *ref.shape)
                if op == 2:
                    errors = (got - expected).flatten(1).norm(dim=1) / ref.norm()
                    self.assertLessEqual(errors.max().item(), 0.02)
                else:
                    tol = 5e-4 if op == 1 else 0.003
                    torch.testing.assert_close(got, expected, atol=tol, rtol=tol)

    def test_13_individual_switches(self):
        switches = ("enable_ln", "enable_softmax", "enable_gemv", "enable_rmsnorm")
        for disabled, name in enumerate(switches):
            dispatch = lab.FastDispatch(es, **{name: False})
            for dt in (torch.float16, torch.bfloat16):
                x = _rand(2, 64, dtype=dt)
                calls = ((dispatch.layernorm, (x, x[0], x[1])), (dispatch.softmax, (x,)),
                         (dispatch.linear, (x, x)), (dispatch.rmsnorm, (x, x[0])))
                for _ in range(3):
                    for i, (fn, args) in enumerate(calls):
                        before = _native_count()
                        result = fn(*args)
                        if i == disabled:
                            self.assertIsNone(result, name)
                            self.assertEqual(_native_count(), before)
                        else:
                            self.assertIsNotNone(result, name)
                            self.assertEqual(_native_count(), before + 1)
        self.assertEqual(es._STAT["internal_exceptions"], 0)

    def test_14_output_storage_independence(self):
        # A different data_ptr alone cannot rule out two views of one storage.
        base = torch.empty((5, 128), dtype=torch.float16, device="xpu").normal_()
        x, w, b = base[1:3], base[3], base[4]
        mat = _rand(128, 128, dtype=x.dtype)
        self.assertGreater(x.storage_offset(), 0)
        snapshots = base.cpu(), mat.cpu()
        for allocator in (self.fast._empty_2d, None):
            with patch.object(self.fast, "_empty_2d", allocator):
                results = [fn(*args) for _ in range(2) for fn, args in (
                    (self.fast.layernorm, (x, w, b)), (self.fast.softmax, (x,)),
                    (self.fast.linear, (x, mat)), (self.fast.rmsnorm, (x, w)))]
            occupied = {base.untyped_storage().data_ptr(), mat.untyped_storage().data_ptr()}
            for y in results:
                self.assertIsNotNone(y)
                self.assertEqual(y.shape, x.shape)
                self.assertEqual(y.stride(), x.stride())
                self.assertEqual(y.storage_offset(), 0)
                address = y.untyped_storage().data_ptr()
                self.assertNotIn(address, occupied)
                occupied.add(address)
            saved = torch.stack(results[4:]).cpu()
            for y in results[:4]:
                y.fill_(37)
            torch.testing.assert_close(torch.stack(results[4:]).cpu(), saved, atol=0, rtol=0)
            torch.testing.assert_close(base.cpu(), snapshots[0], atol=0, rtol=0)
            torch.testing.assert_close(mat.cpu(), snapshots[1], atol=0, rtol=0)

    def test_15_column_boundaries(self):
        self.mode = "native"
        for dt, tag in ((torch.float16, "f16"), (torch.bfloat16, "bf16"), (torch.float32, "f32")):
            for cols in (64, 8192):
                with self.subTest(dtype=dt, ln=cols):
                    x = _rand(3, cols, dtype=dt)
                    w, b = _rand(cols, dtype=dt), _rand(cols, dtype=dt)
                    suffix = "wb" if dt == torch.float16 else ("wg64" if cols == 64 else "wg128")
                    ref = F.layer_norm(x.cpu().float(), (cols,), w.cpu().float(), b.cpu().float())
                    exp_stem = f"layernorm_{tag}_{suffix}"
                    if dt == torch.float16:
                        opt_s = es._layernorm_f16_opt_stem(cols, 3)
                        if opt_s is not None:
                            exp_stem = opt_s
                    self._compare(exp_stem, "layernorm", (x, w, b), ref)
        for cols in (1024, 1025, 32768):
            with self.subTest(softmax=cols):
                x = _rand(9, cols, dtype=torch.bfloat16)
                # Include a maximum in the last column to expose dropped tails.
                x[0, -1] = 10
                suffix = "reg1024" if cols == 1024 else "online"
                self._compare(f"softmax_bf16_{suffix}", "softmax", (x, -1),
                              torch.softmax(x.cpu().float(), -1))
        self.assertIsNone(self.fast.softmax(_rand(1, 32769, dtype=torch.bfloat16)))

    def test_16_singleton_strides(self):
        self.mode = "native"
        x = _rand(3, 64, dtype=torch.bfloat16)[::3]
        self.assertEqual(x.shape, (1, 64))
        self.assertTrue(x.is_contiguous())
        self.assertNotEqual(x.stride(0), x.size(1))
        xf = x.cpu().float()
        w = _rand(64, dtype=x.dtype)
        for stem, method, args, ref in (
            ("layernorm_bf16_wg64", "layernorm", (x,), F.layer_norm(xf, (64,))),
            ("softmax_bf16_sm", "softmax", (x,), xf.softmax(-1)),
            ("rmsnorm_bf16", "rmsnorm", (x, w), F.rms_norm(xf, (64,), w.cpu().float(), 1e-6)),
        ):
            with self.subTest(method=method):
                self._compare(stem, method, args, ref)
        column = _rand(9, 1, dtype=x.dtype).as_strided((9, 1), (1, 17))
        self.assertTrue(column.is_contiguous())
        self._compare("softmax_bf16_sm", "softmax", (column,), column.cpu().float().softmax(-1))

    def test_17_lazy_negative_views(self):
        self._expect_no_launch()
        x = _rand(2, 64, dtype=torch.float16)
        neg = torch._neg_view(x)
        self.assertTrue(neg.is_neg())
        self.assertTrue(neg.is_contiguous())
        self.assertEqual(neg.data_ptr(), x.data_ptr())
        self.assertFalse(torch.equal(neg.cpu(), x.cpu()))
        f = self.fast
        for method, args in (
            (f.layernorm, (neg, x[0])), (f.layernorm, (x, neg[0])),
            (f.layernorm, (x, x[0], neg[1])), (f.softmax, (neg,)),
            (f.linear, (neg, x)), (f.linear, (x, neg)),
            (f.rmsnorm, (neg, x[0])), (f.rmsnorm, (x, neg[0])),
        ):
            with self.subTest(op=method.__name__, negative=[a.is_neg() for a in args]):
                self.assertIsNone(method(*args))


if __name__ == "__main__":
    unittest.main()
