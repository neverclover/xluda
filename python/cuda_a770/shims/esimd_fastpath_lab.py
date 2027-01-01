"""Opt-in inference dispatch for the DG2 kernels in esimd_l0.

Construct once after configuring the launcher, e.g. fast = FastDispatch(esimd_l0)
and call y = fast.layernorm(x, w, b). All four methods return None on a guard
failure or unavailable launch. The caller owns the PyTorch fallback.
The input device must be current, as for esimd_l0. No tensor, tensor metadata,
output storage or stream is cached. The shared launcher lock protects both
argument staging and submission, including calls from the original API.

The first call per stem uses the original loader for manifest, argument count,
spill and context validation. A cached writer is valid only while that exact
native handle remains installed. Python L0 uses the original launcher.
Additional safety checks cover actual K for 1-D linear and the vector shape
and 16-byte alignment for RMSNorm. A lazy negative view has the same raw
pointer as its positive backing tensor. Such inputs, weights and biases
return None so the caller can apply the logical sign in its fallback.

Use one instance for all threads and streams of the current device. Select
the stream in each calling thread before dispatch. For example, call
fast.softmax(x, -1), fast.linear(x, weight) or fast.rmsnorm(x, weight).
The launcher module owns its cached environment switches. Set them before
loading it. Constructor switches can further restrict the whitelist.

On a Xeon D-1581 / A770 with xpu-daily, median component costs in us were
0.39 for shape[-1] vs 0.52 for size(-1), 0.18 for is_xpu vs 1.08 for
device.type, 0.40 for the current raw queue vs 7.90 for current_stream,
and 0.52 for a bound pack_into vs 1.39 for seven ctypes assignments.
For contiguous BF16 [32, 1024], empty took 7.57, empty_like 5.84 and
PyTorch's internal XPU strided allocator 3.46. Use the latter for dense
matrices on the current device when available. For shape-preserving ops,
empty_like preserves unusual strides in contiguous singleton dimensions
and covers higher ranks and builds without that entry point. The public
stream API is also a fallback. No queue pointer survives a call.

Run the A770 suite under gpu_lock.py from the checkout with xpu-daily
and python -B -m unittest discover -s tests/esimd_bridge -p
"test_esimd_fastpath_lab.py" -v. Tests compare against FP32 and the
worktree launcher, retain all 1000 alternating outputs until completion,
and exercise four concurrent streams, per-op switches, storage isolation
and column boundaries. Pass enable_ln=False, enable_softmax=False,
enable_gemv=False or enable_rmsnorm=False to disable an individual method.
enable_ln_opt and enable_gemv_opt default True, matching esimd_l0.try_layernorm
and try_gemv default routing so FastDispatch and try_* select the identical stem
and produce bit-identical outputs for every input (verified in test_esimd_fastpath_lab).
Pass enable_ln_opt=False / enable_gemv_opt=False to force original stems on this
instance; launcher env switches CUDA_A770_ESIMD_LN_OPT=0 / CUDA_A770_ESIMD_GEMV_OPT=0
also override them (read once in esimd_l0 per process). Missed whitelists or failed
launches fall back to original stems.

The integration benchmark measures host enqueue within the DLL's 32-slot
ring and also reports 500-call submission and end-to-end wall times.
The latter two include waits for busy slots, especially on large GEMV.
One run gave host medians in us (fast / original) of 73.68 / 123.03 for
BF16 LN [32,1024], 67.50 / 109.38 for BF16 softmax [128,512], 66.12 /
120.13 for FP16 GEMV [1,4096] x [4096,4096].T and 71.66 / 111.26 for
FP16 RMSNorm [32,1024]. GEMV pipeline times were 120.03 / 120.13 us.
"""

import ctypes
import struct
from functools import partial


def _writer(spec, handle):
    """Build a bounded view using the DLL offsets already resolved in refs."""
    refs = handle.refs
    base = ctypes.addressof(refs[0])
    end = 0
    fmt = "<"
    for kind, size, ref in zip(spec.sig, spec.sizes, refs, strict=True):
        offset = ctypes.addressof(ref) - base
        code = {"p": "Q", "f": "f", "i": "i"}[kind]
        if offset < end or ctypes.sizeof(ref) != size or struct.calcsize("<" + code) != size:
            raise ValueError("unexpected Layer-B argument layout")
        if offset > end:
            fmt += f"{offset - end}x"
        fmt += code
        end = offset + size
    layout = struct.Struct(fmt)
    storage = (ctypes.c_ubyte * layout.size).from_address(base)
    return handle, partial(layout.pack_into, storage, 0)


class FastDispatch:
    """A per-launcher cache. Create a new instance to change operation switches."""

    def __init__(self, esimd_l0_module, *, enable_ln=True, enable_softmax=True,
                 enable_gemv=True, enable_rmsnorm=True, enable_ln_opt=True, enable_gemv_opt=True, enable_swiglu=True,
                 enable_mm_skinny=False):
        import torch

        es = self._es = esimd_l0_module
        self._torch = torch
        self._half = torch.float16
        self._bf = torch.bfloat16
        self._low = (self._half, self._bf)
        self._ln_types = (*self._low, torch.float32)
        self._empty_like = torch.empty_like
        guards = getattr(getattr(torch._C, "_dynamo", None), "guards", None)
        self._empty_2d = getattr(guards, "_empty_strided_xpu", None)
        self._device = getattr(torch._C, "_xpu_getDevice", torch.xpu.current_device)
        self._queue = getattr(torch._C, "_xpu_getCurrentRawStream", None)
        if self._queue is None:
            self._queue = lambda index: torch.xpu.current_stream(index).sycl_queue
        self._launch = es._launch
        self._rt = es._rt
        self._lock = es._LOCK
        self._writers = {}
        self._gemv = {
            dt: tuple(f"gemv_{tag}_r{r}" for r in range(1, 5))
            for dt, tag in ((self._half, "f16"), (self._bf, "bf16"))
        }
        with self._lock:
            enabled = es._is_enabled() and es._find_kernel_dir() is not None
            self._ln = enabled and enable_ln and es._ESIMD_LN_ENABLED
            self._sm = enabled and enable_softmax and es._ESIMD_SOFTMAX_ENABLED
            self._linear = enabled and enable_gemv and es._ESIMD_GEMV_ENABLED
            self._rms = enabled and enable_rmsnorm
            self._ln_opt = self._ln and bool(enable_ln_opt) and getattr(es, "_ESIMD_LN_OPT_ENABLED", False)
            self._gemv_opt = self._linear and bool(enable_gemv_opt) and getattr(es, "_ESIMD_GEMV_OPT_ENABLED", False)
            self._swiglu_enabled = bool(enable_swiglu) and getattr(es, "_ESIMD_SWIGLU_OPT_ENABLED", True)
            self._mm_skinny_enabled = bool(enable_mm_skinny) and getattr(es, "_ESIMD_SKINNY_GEMM_ENABLED", True)
            lib = es._native_lib() if enabled and es._native_launch_allowed() else None
            self._native = lib.a770_lb_launch if lib is not None else None

    def _output(self, x, shape, rows, cols, dt):
        # Singleton dimensions may have arbitrary strides even when contiguous.
        if self._empty_2d is not None and len(shape) == 2 and rows > 1 and cols > 1:
            return self._empty_2d((rows, cols), (cols, 1), dt)
        return self._empty_like(x)

    def _submit(self, stem, gx, values, index):
        es = self._es
        with self._lock:
            if (self._native is None or not es._native_launch_allowed()
                    or stem in es._NATIVE_DISABLED_STEMS):
                return self._launch(stem, gx, values, values[0], self._torch)
            writer = self._writers.get(stem)
            if writer is None or writer[0] is not es._NATIVE_HANDLES.get(stem):
                ok = self._launch(stem, gx, values, values[0], self._torch)
                handle = es._NATIVE_HANDLES.get(stem)
                if ok and handle is not None:
                    self._writers[stem] = _writer(es._KERNEL_SPECS[stem], handle)
                return ok

            handle, pack = writer
            try:
                pack(*values)
            except OverflowError:
                # ctypes casts out-of-range float32 values where struct raises.
                return self._launch(stem, gx, values, values[0], self._torch)
            rc = self._native(self._queue(index), handle.h, gx)
            if rc == 0:
                stats = es._STAT
                stats["launches_native_total"] += 1
                counts = stats["launches_native_by_stem"]
                counts[stem] = counts.get(stem, 0) + 1
                return True

            es._note_fallback(f"native_launch_rc_{rc}:{stem}")
            if rc == -5:  # Context mismatch, let the original loader rebuild it.
                es._NATIVE_HANDLES.pop(stem, None)
                self._writers.pop(stem, None)
                return self._launch(stem, gx, values, values[0], self._torch)
            if rc == -3:
                es._NATIVE_DISABLED_STEMS.add(stem)
            # Do not resubmit a failed append to the DLL on the same context.
            rt = self._rt()
            if rt is None:
                return False
            spec = es._KERNEL_SPECS[stem]
            args = [(es._KIND_TO_NAME[k], v, s)
                    for k, v, s in zip(spec.sig, values, spec.sizes, strict=True)]
            if not rt.launch(stem, gx, spec.bx, args, values[0], self._torch):
                es._note_fallback(f"py_launch_false:{stem}")
                return False
            es._STAT["launches_python_total"] += 1
            counts = es._STAT["launches_python_by_stem"]
            counts[stem] = counts.get(stem, 0) + 1
            return True

    def layernorm(self, x, weight=None, bias=None, eps=1e-5):
        try:
            if not self._ln or not x.is_xpu or x.requires_grad or not x.is_contiguous() or x.is_neg():
                return None
            dt = x.dtype
            shape = x.shape
            if dt not in self._ln_types or not shape or (dt is self._half and weight is None):
                return None
            cols = shape[-1]
            if not 0 < cols <= 65536 or cols % 8:
                return None
            rows = shape[0] if len(shape) == 2 else x.numel() // cols
            if not 0 < rows <= 0xFFFFFFFF:
                return None
            dev = x.device
            if dev.index != self._device():
                return None
            if weight is not None and (
                weight.requires_grad or weight.dtype is not dt or weight.device != dev
                or weight.shape != (cols,) or not weight.is_contiguous() or weight.is_neg()
            ):
                return None
            if bias is not None and (
                bias.requires_grad or bias.dtype is not dt or bias.device != dev
                or bias.shape != (cols,) or not bias.is_contiguous() or bias.is_neg()
            ):
                return None
            y = self._output(x, shape, rows, cols, dt)
            xp, yp = x.data_ptr(), y.data_ptr()
            wp = weight.data_ptr() if weight is not None else xp
            bp = bias.data_ptr() if bias is not None else xp
            if not (xp and wp and bp and yp) or (xp | wp | bp | yp) & 15:
                return None
            if dt is self._half:
                if bias is None:
                    stem, vals = "layernorm_f16_w", (xp, wp, yp, cols, float(eps))
                else:
                    stem, vals = "layernorm_f16_wb", (xp, wp, bp, yp, cols, float(eps))
            else:
                if dt is self._bf:
                    stem = "layernorm_bf16_wg64" if cols <= 1024 else "layernorm_bf16_wg128"
                else:
                    stem = "layernorm_f32_wg64" if cols <= 512 else "layernorm_f32_wg128"
                flags = (1 if weight is not None else 0) | (2 if bias is not None else 0)
                vals = (xp, wp, bp, yp, cols, float(eps), flags)
            if stem == "layernorm_f16_wb" and self._ln_opt:
                opt_fn = getattr(self._es, "_layernorm_f16_opt_stem", None)
                opt_stem = opt_fn(cols, rows) if opt_fn is not None else None
                if opt_stem is not None and self._submit(opt_stem, rows, vals, dev.index):
                    return y
            return y if self._submit(stem, rows, vals, dev.index) else None
        except Exception as exc:
            self._es._note_exception("fast_layernorm", exc)
            return None

    def softmax(self, x, dim=-1):
        try:
            if not self._sm or not x.is_xpu or x.requires_grad or not x.is_contiguous() or x.is_neg():
                return None
            dt = x.dtype
            shape = x.shape
            nd = len(shape)
            index = x.get_device()
            if (index != self._device() or dt not in self._low or nd < 1
                    or (dim != -1 and dim != nd - 1)):
                return None
            cols = shape[-1]
            if not 0 < cols <= 32768:
                return None
            rows = shape[0] if len(shape) == 2 else x.numel() // cols
            if not 0 < rows <= 0x7FFFFFFF:
                return None
            y = self._output(x, shape, rows, cols, dt)
            xp, yp = x.data_ptr(), y.data_ptr()
            if not xp or not yp or (xp | yp) & 15:
                return None
            if dt is self._half:
                stem, gx, vals = "softmax_f16", rows, (xp, yp, cols)
            elif cols <= 128:
                stem, gx, vals = "softmax_bf16_sm", (rows + 7) // 8, (xp, yp, rows, cols)
            elif cols <= 1024 and cols % 8 == 0:
                stem, gx, vals = "softmax_bf16_reg1024", rows, (xp, yp, cols)
            else:
                stem, gx, vals = "softmax_bf16_online", rows, (xp, yp, cols)
            return y if self._submit(stem, gx, vals, index) else None
        except Exception as exc:
            self._es._note_exception("fast_softmax", exc)
            return None

    def linear(self, x, weight):
        try:
            if (not self._linear or not x.is_xpu or x.requires_grad
                    or not x.is_contiguous() or x.is_neg()):
                return None
            dt = x.dtype
            if (dt not in self._low or weight.dtype is not dt or weight.requires_grad
                    or weight.device != x.device or weight.ndim != 2
                    or not weight.is_contiguous() or weight.is_neg()):
                return None
            shape = x.shape
            nd = len(shape)
            index = x.get_device()
            if nd not in (1, 2) or index != self._device():
                return None
            m, k = weight.shape
            batch = 1 if nd == 1 else shape[0]
            if (not 1 <= batch <= 4 or not 0 < m <= 0x7FFFFFFF
                    or not 0 < k <= 131072 or k % 8 or shape[-1] != k):
                return None
            if nd == 2 and self._empty_2d is not None:
                y = self._empty_2d((batch, m), (m, 1), dt)
            else:
                y = x.new_empty((m,) if nd == 1 else (batch, m))
            wp, xp, yp = weight.data_ptr(), x.data_ptr(), y.data_ptr()
            if not (wp and xp and yp) or (wp | xp | yp) & 15:
                return None
            if self._gemv_opt and dt is self._bf and batch == 1:
                pref_fn = getattr(self._es, "_gemv_bf16_opt_preferred", None)
                if pref_fn is not None and pref_fn(m, k) and self._submit(
                    "gemv_bf16_t2b_opt", (m + 3) // 4, (wp, xp, yp, m, k), index,
                ):
                    return y
            stem = self._gemv[dt][batch - 1]
            gx = (m + 7) // 8 if dt is self._half else (m + 15) // 16
            vals = (wp, xp, yp, m, k, batch)
            return y if self._submit(stem, gx, vals, index) else None
        except Exception as exc:
            self._es._note_exception("fast_linear", exc)
            return None



    def swiglu(self, x):
        """Fast packed SwiGLU for contiguous BF16 [..., 2*cols] -> [..., cols].

        Uses swiglu_bf16_opt pre-packed writer inside measured envelope; returns None on
        guard miss / non-whitelist / failed submit (caller owns fallback, or use try_swiglu).
        FP16 delegates to launcher try_silu_and_mul for convenience.
        """
        try:
            if not self._swiglu_enabled or not x.is_xpu or x.requires_grad or not x.is_contiguous() or x.is_neg():
                return None
            if x.dtype is not self._bf:
                return self._es.try_silu_and_mul(x) if x.dtype is self._half else None
            shape = x.shape
            if not shape or int(shape[-1]) % 2 != 0:
                return None
            cols = int(shape[-1]) // 2
            denom = int(shape[-1])
            if cols <= 0 or int(x.numel()) % denom != 0:
                return None
            rows = int(x.numel()) // denom
            if rows <= 0 or cols < 8 or cols % 8 != 0:
                return None
            pref = getattr(self._es, "_swiglu_bf16_opt_preferred", None)
            if pref is None or not pref(rows, cols):
                return None
            out_shape = tuple(shape[:-1]) + (cols,)
            if len(out_shape) == 2 and out_shape[0] > 1 and out_shape[1] > 1 and self._empty_2d is not None:
                y = self._empty_2d(out_shape, (cols, 1), self._bf)
            else:
                y = x.new_empty(out_shape)
            xp, yp = x.data_ptr(), y.data_ptr()
            if not (xp and yp) or (xp | yp) & 15:
                return None
            gx = rows * ((cols + 511) // 512)
            return y if self._submit("swiglu_bf16_opt", gx, (xp, yp, cols, rows), x.get_device()) else None
        except Exception as exc:
            self._es._note_exception("fast_swiglu", exc)
            return None




    def mm_skinny(self, a, b, out=None):
        """Pre-packed skinny DPAS C = A @ B via gemm_skinny_f16_opt inside measured envelope.

        Returns None on guard/envelope miss or submit failure; caller falls back to torch.mm.
        Pass preallocated contiguous FP16 `out` (M,N) to avoid per-call allocation.
        """
        try:
            if not self._mm_skinny_enabled or a.dtype is not self._half or b.dtype is not self._half:
                return None
            if a.ndim != 2 or b.ndim != 2 or a.requires_grad or b.requires_grad or not a.is_contiguous() or not b.is_contiguous() or not a.is_xpu or b.device != a.device:
                return None
            m, k = int(a.shape[0]), int(a.shape[1])
            if int(b.shape[0]) != k:
                return None
            n = int(b.shape[1])
            g_fn = getattr(self._es, "_mm_skinny_f16_grid", None)
            if g_fn is None:
                return None
            g = g_fn(m, n, k)
            if g is None:
                return None
            if out is None:
                if m > 1 and n > 1 and self._empty_2d is not None:
                    c = self._empty_2d((m, n), (n, 1), self._half)
                else:
                    c = a.new_empty((m, n))
            else:
                if out.dtype is not self._half or tuple(out.shape) != (m, n) or not out.is_contiguous() or out.device != a.device:
                    return None
                c = out
            ap, bp, cp = a.data_ptr(), b.data_ptr(), c.data_ptr()
            if not (ap and bp and cp):
                return None
            return c if self._submit("gemm_skinny_f16_opt", g[0], (ap, bp, cp, m, n, k), a.get_device()) else None
        except Exception as exc:
            self._es._note_exception("fast_mm_skinny", exc)
            return None


    def rmsnorm(self, x, weight, eps=1e-6):
        try:
            if not self._rms or not x.is_xpu or x.requires_grad or not x.is_contiguous() or x.is_neg():
                return None
            dt = x.dtype
            shape = x.shape
            dev = x.device
            if (dt not in self._low or not shape or weight.dtype is not dt or weight.requires_grad
                    or weight.device != dev or dev.index != self._device()
                    or not weight.is_contiguous() or weight.is_neg()):
                return None
            cols = shape[-1]
            if not 0 < cols <= 32768 or cols % 8 or weight.shape != (cols,):
                return None
            rows = shape[0] if len(shape) == 2 else x.numel() // cols
            if not 0 < rows <= 0xFFFFFFFF:
                return None
            y = self._output(x, shape, rows, cols, dt)
            xp, wp, yp = x.data_ptr(), weight.data_ptr(), y.data_ptr()
            if not (xp and wp and yp) or (xp | wp | yp) & 15:
                return None
            stem = "rmsnorm_f16" if dt is self._half else "rmsnorm_bf16"
            vals = (xp, wp, yp, cols, float(eps))
            return y if self._submit(stem, rows, vals, dev.index) else None
        except Exception as exc:
            self._es._note_exception("fast_rmsnorm", exc)
            return None
