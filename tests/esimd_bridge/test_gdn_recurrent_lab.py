r"""Track 2C single-launch FP32 gated delta rule on Intel Arc A770.

Run ensure_compiled() with tests\esimd_bridge on sys.path to populate the
source-keyed cache in G:\xluda-esimd\kernels_lab\gdn_recurrent_lab. To isolate
a build, point GDN_LAB_BUILD_ROOT at a scratch directory for both compilation
and testing. Append -k test_stress_ for the boundary and reuse tests. Use
xpu-daily under gpu_lock from the repository root
    python -B -m unittest discover -s tests\esimd_bridge -p test_gdn_recurrent_lab.py -v

run_lab requires contiguous FP32 XPU inputs. Each of B*H workgroups owns
one 64x64 state and consumes the entire sequence in order. All comparisons
use the post-update output, with an independent Python float oracle for
short sequences. Timings include queue submission and one final sync per
batch. The native benchmark reuses its output buffers and argument slots.

Sample A770 wall times with B=4, H=8, T=256 and flags=3
    ESIMD, 5 warm-ups then 20 launches        2346.50 us/call
    _recurrent_gdr_single, 1 then 5 calls      303.771 ms/call
The measured speedup was 129.46x. The 256-group run with T=64 processed
6.76 million head-steps per second. Level Zero reported 17408 bytes of
local memory, zero private bytes and zero spill bytes.
"""

import ctypes as C
import hashlib
import importlib.util
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import unittest


ROOT = Path(__file__).resolve().parents[2]
SHIMS = ROOT / "python" / "cuda_a770" / "shims"
STEM = "gdn_recurrent_lab"
SOURCE = ROOT / "src" / "esimd_kernels" / (STEM + ".cpp")
LAB = Path(os.environ.get("GDN_LAB_BUILD_ROOT", r"G:\xluda-esimd\kernels_lab")) / STEM
SPEC_SIG = "pppppppp" + "iiii"
SPEC_BX = 64
UNWRITTEN = -12345.0
os.environ.setdefault(
    "CUDA_A770_LAYERB_L0_DLL",
    r"C:\Users\swh\AppData\Local\cuda-a770\bin\cuda_a770_layerb_l0.dll",
)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def ensure_compiled() -> Path:
    """Compile one DG2 device module without loading torch or the native DLL."""
    digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    stamp = LAB / "source.sha256"
    binary = LAB / (STEM + ".zebin")
    if binary.is_file() and stamp.is_file() and stamp.read_text("ascii").strip() == digest:
        return binary

    LAB.mkdir(parents=True, exist_ok=True)
    tc = _load("_gdn_lab_tools", ROOT / "scripts" / "build_esimd_kernels.py")

    def run(*args):
        subprocess.run([str(a) for a in args], cwd=LAB, check=True, timeout=300)

    bc0, bc1, bc2 = (LAB / f"step{i}.bc" for i in range(3))
    run(tc.ICPX, "-fsycl", "-fsycl-targets=spir64_gen", "-fsycl-device-only",
        "-O3", "-std=c++17", "-c", SOURCE, "-o", bc0)
    run(tc.LLVM_LINK, bc0, "-o", bc1, "--suppress-warnings")
    libs = sorted(tc.CLIB_DIR.glob("libsycl-*.bc"))
    run(tc.LLVM_LINK, "-only-needed", bc1, *libs, "-o", bc2, "--suppress-warnings")
    table = LAB / "postlink.table"
    run(tc.SPL, "-O2", "-device-globals", "-properties", "-spec-const=emulation",
        "-split=source", "-emit-only-kernels-as-entry-points", "-emit-param-info",
        "-symbols", "-emit-exported-symbols", "-emit-imported-symbols",
        "-split-esimd", "-lower-esimd", "-out-dir", LAB, "-o", table.name, bc2)
    modules = [line.split("|")[0] for line in table.read_text("utf-8").splitlines()
               if line and not line.startswith("[")]
    if len(modules) != 1:
        raise RuntimeError(f"Expected one ESIMD module, got {modules}")
    spv = LAB / "mod0.spv"
    run(tc.LLVM_SPIRV, LAB / modules[0], "-o", spv, *tc.SPIRV_FLAGS)
    base = LAB / (STEM + "_native")
    run(tc.OCLOC, "compile", "-file", spv, "-device", "dg2", "-spirv_input",
        "-output", base, "-output_no_suffix")
    native = base.with_suffix(".bin")
    with native.open("rb") as stream:
        if stream.read(4) != b"\x7fELF":
            raise RuntimeError("ocloc did not produce native ELF")
    native.replace(binary)
    stamp.write_text(digest + "\n", encoding="ascii")
    return binary


class _Stats(C.Structure):
    _fields_ = [(field, C.c_uint64) for field in (
        "launches_immediate", "launches_queue_ring", "errors_total",
        "kernels_created", "kernels_destroyed",
    )]

    @property
    def native(self):
        return self.launches_immediate + self.launches_queue_ring


def _inputs(B, H, T, seed, flags=3):
    rng = torch.Generator(device="xpu").manual_seed(seed)
    options = dict(device="xpu", dtype=torch.float32, generator=rng)
    q, k = (torch.randn(B, H, T, 64, **options) * 0.1 for _ in range(2))
    v = torch.randn(B, H, T, 64, **options)
    g = torch.rand(B, H, T, **options) * -0.1
    beta = torch.rand(B, H, T, **options) * 0.5
    if flags & 1:
        h0 = torch.randn(B, H, 64, 64, **options) * 0.1
    else:
        h0 = q.new_zeros((B, H, 64, 64))
    return q, k, v, g, beta, h0


def _reference(q, k, v, g, beta, h0, flags):
    """FP32 recurrence batched over heads. Keep the S[k,v] orientation."""
    state = h0 if flags & 1 else torch.zeros_like(h0)
    outputs = []
    for t in range(q.shape[2]):
        key = k[:, :, t]
        state = state * g[:, :, t].exp()[..., None, None]
        pred = torch.matmul(key.unsqueeze(-2), state).squeeze(-2)
        u = beta[:, :, t, None] * (v[:, :, t] - pred)
        state = state + key.unsqueeze(-1) * u.unsqueeze(-2)
        outputs.append(torch.matmul(q[:, :, t, None, :], state).squeeze(-2))
    return torch.stack(outputs, dim=2), state


def _close(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-5)


class TestGdnRecurrentLab(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        blob = ensure_compiled().read_bytes()
        global torch
        import torch

        es = _load("_gdn_lab_l0", SHIMS / "esimd_l0.py")
        cls.lib = lib = es._native_lib()
        if lib is None:
            raise RuntimeError(es._NATIVE_LIB_ERROR)
        lib.a770_lb_get_stats.argtypes = [C.POINTER(_Stats)]
        lib.a770_lb_get_stats.restype = None
        sample = torch.empty(1, dtype=torch.float32, device="xpu")
        rt = es._rt()
        if rt is None:
            raise RuntimeError("Could not initialize the Level Zero runtime")
        _, ze_ctx, _, _ = rt._stream_info(torch)
        ze_dev = rt._device_for_context(ze_ctx, sample.data_ptr())
        sizes = {"p": 8, "i": 4, "f": 4}
        size_array = (C.c_uint32 * len(SPEC_SIG))(*(sizes[ch] for ch in SPEC_SIG))
        status = C.c_int32()
        handle = lib.a770_lb_create_kernel(
            ze_ctx, ze_dev, C.create_string_buffer(blob), len(blob), None,
            size_array, len(SPEC_SIG), SPEC_BX, C.byref(status),
        )
        if not handle or status.value:
            raise RuntimeError(f"create_kernel rc={status.value} {lib.a770_lb_get_last_error()!r}")
        cls.kernel = C.c_void_p(handle)
        cls.addClassCleanup(lib.a770_lb_destroy_kernel, cls.kernel)
        base = lib.a770_lb_arg_storage(cls.kernel)
        if not base:
            raise RuntimeError("Missing native argument storage")
        types = {"p": C.c_uint64, "i": C.c_int32, "f": C.c_float}
        cls.args = []
        for i, ch in enumerate(SPEC_SIG):
            offset = C.c_uint32()
            if lib.a770_lb_arg_offset(cls.kernel, i, C.byref(offset)) != 0:
                raise RuntimeError(f"Missing native argument {i}")
            cls.args.append(types[ch].from_address(base + offset.value))

    def setUp(self):
        local, private, spill = C.c_uint32(), C.c_uint32(), C.c_uint32()
        num_args = self.lib.a770_lb_kernel_properties(
            self.kernel, C.byref(local), C.byref(private), C.byref(spill),
        )
        self.assertEqual(num_args, len(SPEC_SIG))
        self.assertEqual(spill.value, 0)
        self.assertGreaterEqual(local.value, 17408)
        self.assertLessEqual(local.value, 32768)
        self.resources = (num_args, local.value, private.value, spill.value)

    def _stats(self):
        stats = _Stats()
        self.lib.a770_lb_get_stats(C.byref(stats))
        return stats

    def _bind(self, q, k, v, g, beta, h0, *, flags, gx=None):
        """Validate before touching the shared native argument slots."""
        if q.ndim != 4:
            raise ValueError("q must have rank four")
        B, H, T, D = q.shape
        if min(B, H, T) < 1 or D != 64 or flags not in range(4):
            raise ValueError("Expected positive B,H,T, width 64 and two flag bits")
        if gx is not None and gx != B * H:
            raise ValueError("gx must equal B*H")
        tensors = (q, k, v, g, beta, h0)
        shapes = (q.shape, q.shape, q.shape, (B, H, T), (B, H, T), (B, H, 64, 64))
        for x, shape in zip(tensors, shapes, strict=True):
            if (x.shape != shape or x.dtype != torch.float32 or x.device.type != "xpu"
                    or x.device != q.device or not x.is_contiguous()):
                raise ValueError("Expected contiguous FP32 XPU inputs with matching shapes")
        out = torch.full_like(q, math.nan)
        final = torch.full_like(h0, UNWRITTEN)
        pointers = [x.data_ptr() for x in (*tensors, out, final)]
        for slot, value in zip(self.args, (*pointers, B, H, T, flags), strict=True):
            slot.value = value
        return out, final, B * H

    def run_lab(self, *inputs, flags=3, gx=None):
        """Reject noncontiguous inputs, then enqueue once on the current stream."""
        out, final, groups = self._bind(*inputs, flags=flags, gx=gx)
        queue = C.c_void_p(torch.xpu.current_stream().sycl_queue)
        rc = self.lib.a770_lb_launch(queue, self.kernel, groups)
        self.assertEqual(rc, 0, self.lib.a770_lb_get_last_error())
        return out, final

    def _check(self, inputs, flags=3, result=None):
        out, final = self.run_lab(*inputs, flags=flags) if result is None else result
        expected, state = _reference(*inputs, flags)
        _close(out, expected)
        if flags & 2:
            _close(final, state)
        else:
            self.assertTrue(torch.all(final == UNWRITTEN).item())
        return out, final

    def _measure_native(self, inputs, count):
        out, final, gx = self._bind(*inputs, flags=3)
        queue = C.c_void_p(torch.xpu.current_stream().sycl_queue)
        launch = self.lib.a770_lb_launch
        before = self._stats()
        warmup = [launch(queue, self.kernel, gx) for _ in range(5)]
        torch.xpu.synchronize()
        start = time.perf_counter_ns()
        codes = [launch(queue, self.kernel, gx) for _ in range(count)]
        torch.xpu.synchronize()
        elapsed_us = (time.perf_counter_ns() - start) / (1000 * count)
        after = self._stats()
        self.assertEqual(warmup + codes, [0] * (5 + count), self.lib.a770_lb_get_last_error())
        self.assertEqual(after.native - before.native, 5 + count)
        self.assertEqual(after.errors_total, before.errors_total)
        return elapsed_us, (out, final)

    def test_abi_and_slm(self):
        print(f"\n{torch.xpu.get_device_name()}",
              "GDR args=%d local=%d private=%d spill=%d" % self.resources, flush=True)

    def test_impulse(self):
        inputs = _inputs(1, 1, 4, 1, flags=2)
        q, k, v, g, beta, _ = inputs
        q.zero_()[..., 7] = 1
        k.zero_()[..., 0, 7] = 1
        v.zero_()[..., 0, 51] = 1
        g.fill_(math.log(0.5))
        beta.fill_(1)
        out, _ = self._check(inputs, flags=2)
        _close(out[0, 0, :, 51], out.new_tensor([1., 0.5, 0.25, 0.125]))

    def test_constant_sequence(self):
        inputs = _inputs(1, 1, 5, 2, flags=2)
        for x, value in zip(inputs[:5], (0.125, 0.125, 2., 0., 0.5), strict=True):
            x.fill_(value)
        out, _ = self._check(inputs, flags=2)
        _close(out[0, 0, :, 0], out.new_tensor([1., 1.5, 1.75, 1.875, 1.9375]))

    def test_standard_flags(self):
        for flags in range(4):
            with self.subTest(flags=flags):
                self._check(_inputs(4, 8, 256, 3, flags), flags)

    def test_single_step_loads_h0(self):
        inputs = _inputs(2, 3, 1, 4)
        out, _ = self._check(inputs)
        zero_out, _ = self._check(_inputs(2, 3, 1, 4, flags=2), flags=2)
        self.assertGreater((out - zero_out).abs().max().item(), 0.01)

    def test_two_steps(self):
        self._check(_inputs(1, 2, 2, 5))

    def test_prediction_uses_decayed_state(self):
        inputs = _inputs(1, 1, 1, 33)
        q, k, v, g, beta, h0 = inputs
        q.zero_()[..., 9] = 1
        k.copy_(q)
        h0.zero_()[..., 9, 41] = 8
        g.fill_(math.log(0.25))
        v.zero_()[..., 41] = 6
        beta.fill_(0.5)
        # Prediction 8 * 0.25 = 2, followed by 2 + 0.5 * (6 - 2) = 4.
        out, final = self._check(inputs)
        _close(out[..., 41], out.new_full((1, 1, 1), 4))
        _close(final[..., 9, 41], out.new_full((1, 1), 4))

    def test_odd_heads_and_length(self):
        self._check(_inputs(1, 3, 37, 6))

    def test_consecutive_seeds(self):
        first, second = (_inputs(2, 3, 19, seed) for seed in (7, 8))
        a = self.run_lab(*first)
        b = self.run_lab(*second)
        self._check(first, result=a)
        self._check(second, result=b)
        self.assertFalse(torch.equal(a[0], b[0]))

    def test_outputs_disjoint_and_inputs_unchanged(self):
        inputs = _inputs(2, 3, 17, 9)
        saved = [x.clone() for x in inputs]
        out, final = self._check(inputs)
        buffers = (*inputs, out, final)
        self.assertEqual(len({x.untyped_storage().data_ptr() for x in buffers}), len(buffers))
        for x, original in zip(inputs, saved, strict=True):
            self.assertTrue(torch.equal(x, original))

    def test_reject_invalid_launches(self):
        inputs = _inputs(2, 3, 7, 10)
        q = inputs[0].transpose(-1, -2).contiguous().transpose(-1, -2)
        empty = tuple(x[:, :, :0] for x in inputs[:5]) + (inputs[-1],)
        before = self._stats().native
        with self.assertRaisesRegex(ValueError, "contiguous"):
            self.run_lab(q, *inputs[1:])
        with self.assertRaisesRegex(ValueError, "gx"):
            self.run_lab(*inputs, gx=7)
        with self.assertRaisesRegex(ValueError, "positive"):
            self.run_lab(*empty)
        self.assertEqual(self._stats().native, before)

    def test_python_float_oracle(self):
        oracle = _load("_gdn_lab_oracle", ROOT / "tools" / "gdn_reference.py")
        for B, H in ((1, 1), (2, 3)):
            inputs = _inputs(B, H, 4, 11)
            out, final = self._check(inputs)
            for b in range(B):
                for h in range(H):
                    with self.subTest(batch=b, head=h, shape=(B, H)):
                        q, k, v, g, beta, h0 = (x[b, h].cpu().tolist() for x in inputs)
                        steps = [dict(q=q[t], k=k[t], v=v[t], decay=math.exp(g[t]), beta=beta[t])
                                 for t in range(len(g))]
                        ref = oracle.run_sequence(len(steps), 64, 64, steps, s0=h0)
                        for actual, key in ((out, "outputs"), (final, "final_state")):
                            expected = torch.tensor(ref[key], dtype=torch.float64)
                            torch.testing.assert_close(actual[b, h].cpu().double(), expected,
                                                       rtol=0, atol=1e-4)

    def test_beta_zero_only_decays(self):
        inputs = _inputs(2, 3, 37, 12)
        q, _, _, g, beta, h0 = inputs
        beta.zero_()
        out, final = self._check(inputs)
        decay = g.cumsum(dim=2).exp().unsqueeze(-1)
        _close(out, torch.matmul(q, h0) * decay)
        _close(final, h0 * decay[:, :, -1:])

    def test_beta_one_unit_key(self):
        inputs = _inputs(2, 3, 17, 13)
        q, k, v, _, beta, _ = inputs
        beta.fill_(1)
        k.zero_()[..., 29] = 1
        q.copy_(k)
        out, _ = self._check(inputs)
        _close(out, v)

    def test_no_decay_long_sequence(self):
        inputs = _inputs(1, 3, 512, 14)
        inputs[3].zero_()
        self._check(inputs)

    def test_strong_decay(self):
        inputs = _inputs(2, 3, 65, 15)
        q, k, v, g, beta, _ = inputs
        g.fill_(-20)
        out, _ = self._check(inputs)
        _close(out, ((q * k).sum(dim=-1) * beta).unsqueeze(-1) * v)

    def test_alternating_shapes_reset_state(self):
        lengths = (1, 7, 63, 64, 65, 200, 7, 65, 1, 63)
        cases = []
        for i, T in enumerate(lengths):
            flags = 3 if i % 2 == 0 else 2
            cases.append((_inputs(1 + i % 2, 1 + i % 3, T, 20 + i, flags), flags))
        results = [self.run_lab(*inputs, flags=flags) for inputs, flags in cases]
        for (inputs, flags), result in zip(cases, results, strict=True):
            with self.subTest(shape=inputs[0].shape, flags=flags):
                self._check(inputs, flags, result)

    def test_resume_from_final_state(self):
        inputs = _inputs(2, 3, 65, 34)
        whole, state = self._check(inputs)
        prefix = tuple(x[:, :, :37].contiguous() for x in inputs[:5])
        suffix = tuple(x[:, :, 37:].contiguous() for x in inputs[:5])
        left, middle = self.run_lab(*prefix, inputs[-1])
        right, resumed = self.run_lab(*suffix, middle)
        _close(torch.cat((left, right), dim=2), whole)
        _close(resumed, state)

    def test_large_grid_throughput(self):
        inputs = _inputs(16, 16, 64, 31)
        us, result = self._measure_native(inputs, count=5)
        self._check(inputs, result=result)
        print(f"\n256 groups, T=64, {us:.2f} us/call, {256 * 64 / us:.2f} M head-steps/s",
              flush=True)

    def test_pipeline_speedup(self):
        shim = _load("_gdn_lab_shim", SHIMS / "ssm_shim.py")
        baseline = shim._recurrent_gdr_single
        inputs = _inputs(4, 8, 256, 32)
        native_us, result = self._measure_native(inputs, count=20)
        baseline(*inputs, True)
        torch.xpu.synchronize()
        start = time.perf_counter_ns()
        for _ in range(5):
            expected = baseline(*inputs, True)
        torch.xpu.synchronize()
        python_ms = (time.perf_counter_ns() - start) / (5 * 1e6)
        for actual, ref in zip(result, expected, strict=True):
            _close(actual, ref)
        ratio = python_ms * 1000 / native_us
        print("\nA770 FP32 B=4 H=8 T=256 D=64 flags=3"
              "\nImplementation                 Calls     Mean wall time"
              f"\nESIMD a770_lb_launch              20     {native_us:.2f} us"
              f"\nPython _recurrent_gdr_single       5     {python_ms:.3f} ms"
              f"\nSpeedup {ratio:.2f}x", flush=True)
        self.assertLess(native_us, python_ms * 1000 / 5)

    def test_stress_oracle_state_trace(self):
        """Check every prefix against scalar steps, including each intermediate S."""
        oracle = _load("_gdn_lab_oracle", ROOT / "tools" / "gdn_reference.py")
        B, H, T = 2, 3, 7
        inputs = _inputs(B, H, T, 41)
        inputs[3][:, :, 1::2] = 0
        inputs[4][:, :, ::3] = 0
        inputs[4][:, :, 2::3] = 1
        # Preserve the oracle's inputs before any device write can affect them.
        original = [x.cpu() for x in inputs]
        out, final = self._check(inputs)
        states = []
        for end in range(1, T):
            prefix = tuple(x[:, :, :end].contiguous() for x in inputs[:5])
            prefix_out, state = self.run_lab(*prefix, inputs[-1])
            _close(prefix_out, out[:, :, :end])
            states.append(state)
        trace = torch.stack([*states, final], dim=2).cpu().double()
        for b in range(B):
            for h in range(H):
                with self.subTest(batch=b, head=h):
                    q, k, v, g, beta, state = (x[b, h].tolist() for x in original)
                    outputs, expected_states = [], []
                    for t in range(T):
                        state, value = oracle.step_gdr(
                            state, q[t], k[t], v[t], math.exp(g[t]), beta[t],
                        )
                        outputs.append(value)
                        expected_states.append(state)
                    torch.testing.assert_close(
                        out[b, h].cpu().double(), torch.tensor(outputs, dtype=torch.float64),
                        rtol=0, atol=1e-4,
                    )
                    torch.testing.assert_close(
                        trace[b, h], torch.tensor(expected_states, dtype=torch.float64),
                        rtol=0, atol=1e-4,
                    )

    def test_stress_beta_zero_ignores_keys_and_values(self):
        inputs = _inputs(2, 5, 65, 42)
        q, k, v, g, beta, h0 = inputs
        beta.zero_()
        decay = g.cpu().double().sum(dim=2).exp()[..., None, None]
        expected = h0.cpu().double() * decay
        out, final = self._check(inputs)
        changed = (q, -3 * k, 100 * v + 1, g, beta, h0)
        other_out, other_final = self._check(changed)
        self.assertTrue(torch.equal(out, other_out))
        self.assertTrue(torch.equal(final, other_final))
        _close(final.cpu().double(), expected)

    def test_stress_beta_one_rotating_keys(self):
        inputs = _inputs(2, 3, 128, 43)
        q, k, v, g, beta, h0 = inputs
        g.zero_()
        beta.fill_(1)
        rows = torch.eye(64, device=k.device, dtype=k.dtype).repeat(2, 1)
        k.copy_(rows)
        q.copy_(rows.roll(-1, dims=0))
        # Two sweeps replace one row at a time. Query the next row before
        # it is overwritten, including the wrap from row 63 to row 0.
        history = torch.cat((h0, v), dim=2)
        out, final = self._check(inputs)
        _close(out, history[:, :, 1:1 + v.shape[2]])
        self.assertTrue(torch.equal(v, history[:, :, 64:]))
        _close(final, history[:, :, -64:])

    def test_stress_no_decay_512_preserves_untouched_rows(self):
        inputs = _inputs(2, 3, 512, 44)
        q, k, _, g, _, h0 = inputs
        g.zero_()
        k[..., 32:] = 0
        q[:, :, 1::2, :32] = 0
        untouched = h0[:, :, 32:].clone()
        expected = torch.matmul(q[:, :, 1::2, 32:], untouched)
        out, final = self._check(inputs)
        self.assertTrue(torch.equal(h0[:, :, 32:], untouched))
        self.assertTrue(torch.equal(final[:, :, 32:], untouched))
        _close(out[:, :, 1::2], expected)

    def test_stress_ten_lengths_one_handle(self):
        lengths = (1, 7, 63, 64, 65, 200, 33, 100, 50, 128)
        cases = []
        for i, T in enumerate(lengths):
            flags = 3 if i % 2 == 0 else 2
            inputs = _inputs(2, 3, T, 50 + i, flags)
            if flags == 2:
                # The first output must be exactly zero even after a nonzero state.
                inputs[4][:, :, 0] = 0
            cases.append((inputs, flags))
        handle = self.kernel.value
        before = self._stats()
        results = [self.run_lab(*inputs, flags=flags) for inputs, flags in cases]
        after = self._stats()
        self.assertEqual(self.kernel.value, handle)
        self.assertEqual(after.kernels_created, before.kernels_created)
        self.assertEqual(after.native - before.native, len(lengths))
        self.assertEqual(after.errors_total, before.errors_total)
        for (inputs, flags), result in zip(cases, results, strict=True):
            with self.subTest(T=inputs[0].shape[2], flags=flags):
                out, _ = self._check(inputs, flags, result)
                if flags == 2:
                    self.assertEqual(torch.count_nonzero(out[:, :, 0]).item(), 0)

    def test_stress_128_groups_full_state(self):
        inputs = _inputs(8, 16, 256, 60)
        expected_out, expected_state = _reference(*inputs, flags=3)
        out, final = self.run_lab(*inputs, flags=3, gx=128)
        self.assertEqual(out.shape, (8, 16, 256, 64))
        self.assertEqual(final.shape, (8, 16, 64, 64))
        _close(out, expected_out)
        _close(final, expected_state)
