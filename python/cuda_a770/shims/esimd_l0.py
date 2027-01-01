"""Pure Level-Zero .zebin kernel launcher for Layer-B PyTorch XPU tensors.

Architecture (two-tier, both sharing the same precompiled DG2 ESIMD/Aurex .zebin binaries):
1. Native fast path (default when available): ``cuda_a770_layerb_l0.dll`` (pure MSVC L0, no SYCL
   runtime ABI dependency) holds one native ``ze_kernel_handle_t`` per (stem, primary context),
   validates ``numKernelArgs`` and ``spillMemSize`` at load, verifies .zebin SHA-256 against
   ``manifest.json``, stages arguments in C-owned memory and appends directly to torch's current
   L0 stream (immediate CL or 32-slot IN_ORDER CL/fence ring) after flushing ``ext_oneapi_prod``.
   Also verifies stream ze_ctx matches kernel ze_ctx on every launch.
2. Pure-Python ctypes L0 fallback (``_Runtime``): used automatically if the native DLL is absent,
   disabled via ``CUDA_A770_ESIMD_NATIVE_LAUNCH=0``, fails context check, or returns an L0 error.
   ``CUDA_A770_ESIMD_L0=0`` disables all Layer-B ESIMD L0 hooks entirely.

All public ``try_*`` functions enforce strict whitelists and return ``None``/``False`` on mismatch
so callers transparently fall back to their PyTorch reference implementation.
Coverage & launch parameters: all 35 shipped `.zebin` binaries are registered in ``_KERNEL_SPECS``
(flat ``p``/``i``/``f`` signatures, ``bx`` in 1..1024 on the native launcher, which still validates
``zeKernelSetGroupSize``, ``numKernelArgs`` and ``spill == 0``); both native and Python L0 paths
verify `.zebin` SHA-256 against ``manifest.json`` before first load per stem. Explicit whitelisted
wrappers ``try_layernorm`` / ``try_softmax`` / ``try_gemv`` (and ``try_rmsnorm``) require
``device.type == 'xpu'`` and return ``None`` for CPU tensors. Their per-process env switches
``CUDA_A770_ESIMD_LN``, ``CUDA_A770_ESIMD_SOFTMAX``, ``CUDA_A770_ESIMD_GEMV`` and
``CUDA_A770_ESIMD_NATIVE_LAUNCH`` are read once per process (cached), default enabled.
Self-written opt stems (42 total registered): ``gemv_bf16_t2b_opt`` (bx=32, sig pppii) and
``layernorm_f16_t2b_opt_bx16``/``_bx48`` (sig ppppif; same compiled DG2 image instantiated at
two fixed group sizes). Opt-in preference envelopes above fall back to Aurex stems on miss/failure.
Observability: ``get_stats()`` returns per-path launch counters, fallback reasons and errors.
Set ``CUDA_A770_ESIMD_DEBUG=1`` to print concise internal exception traces to stderr.
"""
from __future__ import annotations

import ctypes as C
from ctypes import wintypes
from dataclasses import dataclass
import hashlib
import json
import math
import os
import pathlib
import struct
import sys
import threading

_ENABLED_CACHE = None
_LOCK = threading.RLock()
_ZEBIN_DIR = None
_STATE = None
_MANIFEST = None

# Native fast-path state
_NATIVE_LIB = None
_NATIVE_LIB_INIT_DONE = False
_NATIVE_LIB_ERROR = ""
_NATIVE_HANDLES = {}
_NATIVE_DISABLED_STEMS = set()
_CUR_STREAM_FN = None

# Pure-constant GPU inv_freq cache (keyed ONLY by scalar hyperparameters + device; bounded)
_INV_FREQ_CACHE = {}
_INV_FREQ_MAX = 64
_BT_INDPTR_CACHE = {}

# Observability counters (guarded by _LOCK on update)
_STAT = {
    "launches_native_total": 0,
    "launches_python_total": 0,
    "launches_native_by_stem": {},
    "launches_python_by_stem": {},
    "fallback_reasons": {},
    "kernels_native_loaded": 0,
    "internal_exceptions": 0,
}
_DEBUG_ENV = os.environ.get("CUDA_A770_ESIMD_DEBUG", "0") == "1"
_DEBUG_LOG_BUDGET = [32]


@dataclass(frozen=True)
class _KernelSpec:
    stem: str
    bx: int
    sig: str  # 'p' = 8-byte pointer/usm address, 'i' = int32, 'f' = float32

    @property
    def sizes(self) -> tuple[int, ...]:
        return tuple(8 if c == "p" else 4 for c in self.sig)


# Declarative single source of truth for native-launched kernels (bx validated in [1, 1024]).
_KERNEL_SPECS = {
    "gemv_bf16_r1": _KernelSpec("gemv_bf16_r1", 256, ("ppp" + "iii")),
    "gemv_bf16_r2": _KernelSpec("gemv_bf16_r2", 256, ("ppp" + "iii")),
    "gemv_bf16_r3": _KernelSpec("gemv_bf16_r3", 256, ("ppp" + "iii")),
    "gemv_bf16_r4": _KernelSpec("gemv_bf16_r4", 256, ("ppp" + "iii")),
    "gemv_bf16_t2b_opt": _KernelSpec("gemv_bf16_t2b_opt", 32, "pppii"),
    "swiglu_bf16_opt": _KernelSpec("swiglu_bf16_opt", 32, "ppii"),
    "row_absmax_f16_opt": _KernelSpec("row_absmax_f16_opt", 32, "ppii"),
    "gemm_skinny_f16_opt": _KernelSpec("gemm_skinny_f16_opt", 16, "pppiii"),
    "int8_dot_gemv_i32_opt": _KernelSpec("int8_dot_gemv_i32_opt", 8, "pppii"),
    "gemv_f16_r1": _KernelSpec("gemv_f16_r1", 128, ("ppp" + "iii")),
    "gemv_f16_r2": _KernelSpec("gemv_f16_r2", 128, ("ppp" + "iii")),
    "gemv_f16_r3": _KernelSpec("gemv_f16_r3", 128, ("ppp" + "iii")),
    "gemv_f16_r4": _KernelSpec("gemv_f16_r4", 128, ("ppp" + "iii")),
    "layernorm_bf16_wg128": _KernelSpec("layernorm_bf16_wg128", 128, ("pppp" + "i" + "f" + "i")),
    "layernorm_bf16_wg64": _KernelSpec("layernorm_bf16_wg64", 64, ("pppp" + "i" + "f" + "i")),
    "layernorm_f16_w": _KernelSpec("layernorm_f16_w", 128, ("ppp" + "i" + "f")),
    "layernorm_f16_wb": _KernelSpec("layernorm_f16_wb", 128, ("pppp" + "i" + "f")),
    "layernorm_f16_t2b_opt_bx16": _KernelSpec("layernorm_f16_t2b_opt_bx16", 16, "ppppif"),
    "layernorm_f16_t2b_opt_bx48": _KernelSpec("layernorm_f16_t2b_opt_bx48", 48, "ppppif"),
    "layernorm_f32_wg128": _KernelSpec("layernorm_f32_wg128", 128, ("pppp" + "i" + "f" + "i")),
    "layernorm_f32_wg64": _KernelSpec("layernorm_f32_wg64", 64, ("pppp" + "i" + "f" + "i")),
    "rope_f16_q": _KernelSpec("rope_f16_q", 128, ("p" + "i" * 5 + "f")),
    "rope_f16_qk": _KernelSpec("rope_f16_qk", 128, ("pp" + "i" * 6 + "f")),
    "sdpa_decode_f16_o1_d64_s4_aligned": _KernelSpec("sdpa_decode_f16_o1_d64_s4_aligned", 128, ("pppp" + "i" * 4 + "f")),
    "sdpa_decode_o1_d128_s16_aligned": _KernelSpec("sdpa_decode_o1_d128_s16_aligned", 512, ("pppp" + "i" * 4 + "f")),
    "sdpa_decode_o1_d64_s16_aligned": _KernelSpec("sdpa_decode_o1_d64_s16_aligned", 512, ("pppp" + "i" * 4 + "f")),
    "softmax_bf16_online": _KernelSpec("softmax_bf16_online", 128, "ppi"),
    "softmax_bf16_reg1024": _KernelSpec("softmax_bf16_reg1024", 128, "ppi"),
    "softmax_bf16_sm": _KernelSpec("softmax_bf16_sm", 128, "ppii"),
    "softmax_f16": _KernelSpec("softmax_f16", 128, "ppi"),
    "rmsnorm_f16": _KernelSpec("rmsnorm_f16", 64, ("ppp" + "i" + "f")),
    "rmsnorm_bf16": _KernelSpec("rmsnorm_bf16", 64, ("ppp" + "i" + "f")),
    "fused_add_rmsnorm_f16": _KernelSpec("fused_add_rmsnorm_f16", 64, ("ppppp" + "i" + "f")),
    "fused_add_rmsnorm_bf16": _KernelSpec("fused_add_rmsnorm_bf16", 64, ("ppppp" + "i" + "f")),
    "seq_lens_from_csr": _KernelSpec("seq_lens_from_csr", 64, ("ppp" + "ii")),
    "paged_decode_f16_d128": _KernelSpec("paged_decode_f16_d128", 64, ("ppppppp" + "iiii" + "f")),
    "paged_decode_f16_d64": _KernelSpec("paged_decode_f16_d64", 64, ("ppppppp" + "iiii" + "f")),
    "silu_and_mul_f16": _KernelSpec("silu_and_mul_f16", 64, ("pp" + "ii")),
    "gelu_and_mul_f16": _KernelSpec("gelu_and_mul_f16", 64, ("pp" + "ii")),
    "rope_packed_f16": _KernelSpec("rope_packed_f16", 64, "ppppppp" + "iiiiiiiii"),
    "sdpa_decode_f16_o1_d128_s4_aligned": _KernelSpec("sdpa_decode_f16_o1_d128_s4_aligned", 128, "pppp" + "iiii" + "f"),
    "kv_append_paged_f16": _KernelSpec("kv_append_paged_f16", 64, "ppppppp" + "i" * 14),
    "gdn_recurrent_f32": _KernelSpec("gdn_recurrent_f32", 64, "pppppppp" + "iiii"),
    "gdn_prep_bthd_f32": _KernelSpec("gdn_prep_bthd_f32", 32, "ppppppppppiiiiiiifi"),
}

_KIND_TO_NAME = {"p": "ptr", "i": "i32", "f": "f32"}


def _note_fallback(reason: str) -> None:
    d = _STAT["fallback_reasons"]
    if reason in d:
        d[reason] += 1
    elif len(d) < 128:
        d[reason] = 1


def _note_exception(where: str, exc: BaseException) -> None:
    _STAT["internal_exceptions"] += 1
    _note_fallback(f"exc:{where}:{type(exc).__name__}")
    if _DEBUG_ENV and _DEBUG_LOG_BUDGET[0] > 0:
        _DEBUG_LOG_BUDGET[0] -= 1
        try:
            sys.stderr.write(f"[cuda-a770/esimd_l0] {where}: {type(exc).__name__}: {exc}\n")
        except Exception:
            pass


def get_stats() -> dict:
    """Return JSON-serializable snapshot of launcher dispatch/fallback statistics."""
    with _LOCK:
        out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in _STAT.items()}
        lib_ok = _native_lib() is not None
    out["native_available"] = lib_ok
    out["enabled"] = _is_enabled()
    out["native_disabled_stems"] = sorted(_NATIVE_DISABLED_STEMS)
    out["native_lib_error"] = _NATIVE_LIB_ERROR
    out["registered_specs"] = len(_KERNEL_SPECS)
    return out


def reset_stats() -> None:
    with _LOCK:
        for k in ("launches_native_total", "launches_python_total", "kernels_native_loaded", "internal_exceptions"):
            _STAT[k] = 0
        for k in ("launches_native_by_stem", "launches_python_by_stem", "fallback_reasons"):
            _STAT[k].clear()


def _is_enabled() -> bool:
    global _ENABLED_CACHE
    if _ENABLED_CACHE is None:
        _ENABLED_CACHE = os.environ.get("CUDA_A770_ESIMD_L0", "1") != "0"
    return _ENABLED_CACHE


_NATIVE_ALLOWED_CACHE = None
_ESIMD_LN_ENABLED = os.environ.get("CUDA_A770_ESIMD_LN", "1") != "0"
_ESIMD_SOFTMAX_ENABLED = os.environ.get("CUDA_A770_ESIMD_SOFTMAX", "1") != "0"
_ESIMD_GEMV_ENABLED = os.environ.get("CUDA_A770_ESIMD_GEMV", "1") != "0"
_ESIMD_GEMV_OPT_ENABLED = os.environ.get("CUDA_A770_ESIMD_GEMV_OPT", "1") != "0"
_ESIMD_LN_OPT_ENABLED = os.environ.get("CUDA_A770_ESIMD_LN_OPT", "1") != "0"
_ESIMD_SWIGLU_OPT_ENABLED = os.environ.get("CUDA_A770_ESIMD_SWIGLU_OPT", "1") != "0"
_ESIMD_ROW_ABSMAX_ENABLED = os.environ.get("CUDA_A770_ESIMD_ROW_ABSMAX", "1") != "0"
_ESIMD_SKINNY_GEMM_ENABLED = os.environ.get("CUDA_A770_ESIMD_SKINNY_GEMM", "1") != "0"
_ESIMD_GDN_ENABLED = os.environ.get("CUDA_A770_ESIMD_GDN", "1") != "0"
_ESIMD_GDN_PREP_ENABLED = os.environ.get("CUDA_A770_ESIMD_GDN_PREP", "1") != "0"
_ESIMD_INT8_GEMV_ENABLED = os.environ.get("CUDA_A770_ESIMD_INT8_GEMV", "1") != "0"
_DECODE_FAST_PATH_MODE_RAW = os.environ.get("CUDA_A770_DECODE_FAST_PATH", "auto")
_DECODE_REPLAY_MOD_CACHE = None


def _normalize_decode_fast_path(v) -> str:
    s = str(v or "").strip().lower()
    if s in ("0", "off", "false", "no", "disable", "disabled"):
        return "off"
    if s in ("replay", "direct", "auto"):
        return s
    return "auto"


_DECODE_FAST_PATH_MODE = _normalize_decode_fast_path(_DECODE_FAST_PATH_MODE_RAW)


def _decode_replay_module():
    global _DECODE_REPLAY_MOD_CACHE
    if _DECODE_REPLAY_MOD_CACHE is not None:
        return _DECODE_REPLAY_MOD_CACHE
    try:
        from . import decode_replay as _pkg_dr
        _DECODE_REPLAY_MOD_CACHE = _pkg_dr
        return _pkg_dr
    except Exception:
        pass
    try:
        import importlib.util as _ilu
        cached = sys.modules.get("_esimd_l0_decode_replay")
        if cached is not None:
            _DECODE_REPLAY_MOD_CACHE = cached
            return cached
        p = pathlib.Path(__file__).resolve().parent / "decode_replay.py"
        if not p.is_file():
            return None
        spec = _ilu.spec_from_file_location("_esimd_l0_decode_replay", p)
        mod = _ilu.module_from_spec(spec)
        sys.modules["_esimd_l0_decode_replay"] = mod
        spec.loader.exec_module(mod)
        _DECODE_REPLAY_MOD_CACHE = mod
        return mod
    except Exception:
        return None


def get_decode_replay_executor():
    """Return the shared DecodeChainExecutor singleton used by decode fast paths (or None)."""
    dr = _decode_replay_module()
    _sm = sys.modules.get(__name__)
    if dr is None or _sm is None:
        return None
    return dr.get_executor(_sm)


def get_decode_replay_stats() -> dict:
    """Return stats snapshot of the shared DecodeChainExecutor (initialized=False if unused)."""
    ex = get_decode_replay_executor()
    if ex is None:
        return {"initialized": False}
    out = ex.stats()
    out["initialized"] = True
    return out


def _vals_int_ptrs(vals_t, torch_mod) -> tuple:
    return tuple(int(v.data_ptr()) if isinstance(v, torch_mod.Tensor) else v for v in vals_t)


def _swiglu_bf16_opt_preferred(rows: int, cols: int) -> bool:
    """Measured BF16 SwiGLU winning envelope for swiglu_bf16_opt vs torch BF16 chain.

    Requires cols % 8 == 0 (16B vector alignment on gate/value/tail). Measured via XPU
    event pipelined loops with _launch wrapper path:
      - 1 <= rows <= 512 and 8 <= cols <= 8192: 1.43x..3.5x vs torch BF16 chain (~4-5.8x vs ops FP32 fallback)
      - 1 <= rows <= 64 and 8192 < cols <= 16384: 20 interior/corner points min 1.85x, mean 2.58x vs torch BF16 chain
    """
    if rows < 1 or cols < 8 or (cols % 8) != 0:
        return False
    if cols <= 8192 and rows <= 512:
        return True
    if cols <= 16384 and rows <= 64:
        return True
    return False


def _row_absmax_f16_preferred(rows: int, cols: int) -> bool:
    """Measured FP16 row absmax envelope (row_absmax_f16_opt vs torch abs+amax)."""
    return 1 <= rows <= 1024 and 1 <= cols <= 8192


def _mm_skinny_f16_opt_preferred(m: int, n: int, k: int) -> bool:
    """Measured skinny DPAS GEMM envelope where it beats torch.mm across all M in {1,4,16,32}.

    Measured on pre-packed direct native loop vs pipelined torch.mm: 24 random interior
    points of N in [64,1024] (N%16==0) x K in [256,2048] (K%16==0) gave min speedup over all
    M in {1,4,16,32} of 1.426x (mean 1.822x). Larger N/K regress to oneMKL so stay excluded.
    """
    if m not in (1, 4, 16, 32):
        return False
    return 64 <= n <= 1024 and (n % 16) == 0 and 256 <= k <= 2048 and (k % 16) == 0


def _mm_skinny_f16_grid(m: int, n: int, k: int):
    """Return (gx, r_tile) for gemm_skinny_f16_opt when preferred, else None.

    Kernel template dispatch uses R=1 for M=1, R=4 for M=4 and R=8 for M=16/32;
    gx = (M // R) * (N // 16) workgroups of bx=16 threads.
    """
    if not _mm_skinny_f16_opt_preferred(m, n, k):
        return None
    r_tile = 1 if m == 1 else (4 if m == 4 else 8)
    return (m // r_tile) * (n // 16), r_tile


def _int8_gemv_i32_preferred(m: int, k: int) -> bool:
    """Measured exact INT8 dot GEMV envelope (K <= 16384 < 65536 overflow bound).

    Produces exact int32 sums; vs torch FP16 dequant mv measured 3.96x..7.84x faster
    across interior points (and 4.25x..9.31x vs torch FP32 mv).
    """
    return 1 <= m <= 4096 and 1 <= k <= 16384


def _gemv_bf16_opt_preferred(m_dim: int, k_dim: int) -> bool:
    """Measured A770 pure-GPU winning envelope for gemv_bf16_t2b_opt vs gemv_bf16_r1 (B=1).

    Requires K % 64 == 0 (pure 64-wide main loop, no tail path). Verified across interior
    grids via 32-node L0 command-list replay (zero points below 1.0x):
      - 1 <= M <= 512 and 1024 <= K <= 16384: 1.08x..4.64x vs r1 (mean ~1.5x+)
      - 513 <= M <= 4096 and 4096 <= K <= 16384: 1.03x..1.65x+ vs r1 (mean ~1.6x)
    Outside this envelope (small K large M) r1 is retained because its 16-row workgroups
    amortize SLM reduction better. Note standalone WDDM eager launches still see the
    ~45-50us per-launch submission floor on Xeon D-1581; gains apply to kernel execution
    inside multi-op chains / L0 command-list replay and large-K GPU-bound calls.
    """
    if m_dim < 1 or k_dim < 1024 or k_dim > 16384 or (k_dim % 64) != 0:
        return False
    if m_dim <= 512:
        return True
    return k_dim >= 4096 and m_dim <= 4096


def _layernorm_f16_opt_stem(cols: int, rows: int) -> str | None:
    """Return matching bx-bucket stem for measured FP16 LayerNorm decode regions, else None.

    Kernel assigns one 32-wide tile per work-item at col=lid*32, so bx MUST cover
    round_up(cols/32, 16) (all bx SLM slots are initialized before the single barrier):
      - 64 <= cols <= 512 (bx16), 1 <= rows <= 16: 60 interior points, min 1.006x, mean 1.074x
      - 1024 < cols <= 1536 (bx48), 1 <= rows <= 8: 48 interior points, min 1.014x, mean 1.062x
    Other column ranges (including bx32 / bx64 buckets) fall back to layernorm_f16_wb.
    """
    if rows < 1 or (cols % 32) != 0:
        return None
    if 64 <= cols <= 512 and rows <= 16:
        return "layernorm_f16_t2b_opt_bx16"
    if 1024 < cols <= 1536 and rows <= 8:
        return "layernorm_f16_t2b_opt_bx48"
    return None


def _native_launch_allowed() -> bool:
    global _NATIVE_ALLOWED_CACHE
    if _NATIVE_ALLOWED_CACHE is None:
        _NATIVE_ALLOWED_CACHE = os.environ.get("CUDA_A770_ESIMD_NATIVE_LAUNCH", "1") != "0"
    return _NATIVE_ALLOWED_CACHE


def _find_kernel_dir():
    global _ZEBIN_DIR, _MANIFEST
    if _ZEBIN_DIR is not None:
        return _ZEBIN_DIR
    candidates = []
    env_dir = os.environ.get("CUDA_A770_ESIMD_KERNEL_DIR")
    if env_dir:
        candidates.append(pathlib.Path(env_dir))
    here = pathlib.Path(__file__).resolve()
    candidates.append(here.parent.parent / "kernels_dg2")
    candidates.append(here.parent.parent / "bin" / "esimd_kernels")
    for c in candidates:
        if (c / "rmsnorm_f16.zebin").is_file():
            _ZEBIN_DIR = c
            mf = c / "manifest.json"
            if mf.is_file():
                try:
                    _MANIFEST = json.loads(mf.read_text(encoding="utf-8"))
                except Exception:
                    _MANIFEST = None
            return c
    return None


class _Gc(C.Structure):
    _fields_ = [("x", C.c_uint32), ("y", C.c_uint32), ("z", C.c_uint32)]


class _Runtime:
    def __init__(self, kdir: pathlib.Path):
        self.kdir = kdir
        manifest_path = kdir / "manifest.json"
        self._expected_sha = {}
        self._verified_stems = set()
        if manifest_path.is_file():
            try:
                m = json.loads(manifest_path.read_text(encoding="utf-8"))
                for fname, info in (m.get("kernels") or {}).items():
                    if isinstance(info, dict) and info.get("sha256"):
                        key_stem = fname[:-6] if str(fname).endswith(".zebin") else str(fname)
                        self._expected_sha[key_stem] = str(info["sha256"]).lower()
            except Exception:
                self._expected_sha = {}

        self.z = C.CDLL(r"C:\Windows\System32\ze_loader.dll")
        z = self.z
        for name, args in [
            ("zeModuleCreate", [C.c_void_p, C.c_void_p, C.c_void_p, C.POINTER(C.c_void_p), C.c_void_p]),
            ("zeModuleGetKernelNames", [C.c_void_p, C.POINTER(C.c_uint32), C.c_void_p]),
            ("zeKernelCreate", [C.c_void_p, C.c_void_p, C.POINTER(C.c_void_p)]),
            ("zeKernelSetArgumentValue", [C.c_void_p, C.c_uint32, C.c_size_t, C.c_void_p]),
            ("zeKernelSetGroupSize", [C.c_void_p, C.c_uint32, C.c_uint32, C.c_uint32]),
            ("zeCommandListCreate", [C.c_void_p, C.c_void_p, C.c_void_p, C.POINTER(C.c_void_p)]),
            ("zeCommandListAppendLaunchKernel", [C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p, C.c_uint32, C.c_void_p]),
            ("zeCommandListClose", [C.c_void_p]),
            ("zeCommandListReset", [C.c_void_p]),
            ("zeCommandQueueExecuteCommandLists", [C.c_void_p, C.c_uint32, C.c_void_p, C.c_void_p]),
            ("zeFenceCreate", [C.c_void_p, C.c_void_p, C.POINTER(C.c_void_p)]),
            ("zeFenceHostSynchronize", [C.c_void_p, C.c_uint64]),
            ("zeFenceReset", [C.c_void_p]),
            ("zeDriverGet", [C.POINTER(C.c_uint32), C.c_void_p]),
            ("zeDeviceGet", [C.c_void_p, C.POINTER(C.c_uint32), C.c_void_p]),
            ("zeMemGetAllocProperties", [C.c_void_p, C.c_void_p, C.c_void_p, C.POINTER(C.c_void_p)]),


        ]:
            f = getattr(z, name)
            f.argtypes = args
            f.restype = C.c_int32

        k32 = C.WinDLL("kernel32", use_last_error=True)
        k32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
        k32.GetModuleHandleW.restype = wintypes.HMODULE
        k32.GetProcAddress.argtypes = [wintypes.HMODULE, C.c_char_p]
        k32.GetProcAddress.restype = C.c_void_p
        self._k32 = k32

        sycl8 = k32.GetModuleHandleW("sycl8.dll")
        if not sycl8:
            # torch XPU has not loaded sycl8 yet; try loading standard name without touching global PATH
            self._sycl8_lib = C.CDLL("sycl8.dll", winmode=0)
            sycl8 = k32.GetModuleHandleW("sycl8.dll")
        if not sycl8:
            raise RuntimeError("sycl8.dll handle not available")
        self._sycl8_handle = sycl8

        def gp(name, proto):
            addr = k32.GetProcAddress(sycl8, name.encode("ascii"))
            if not addr:
                raise RuntimeError(f"sycl8 export missing: {name}")
            return proto(addr)

        self.fn_get_context = gp("?get_context@queue@_V1@sycl@@QEBA?AVcontext@23@XZ", C.CFUNCTYPE(None, C.c_void_p, C.c_void_p))
        self.fn_ctx_native = gp("?getNative@context@_V1@sycl@@AEBA_KXZ", C.CFUNCTYPE(C.c_size_t, C.c_void_p))
        self.fn_q_native = gp("?getNative@queue@_V1@sycl@@QEBA_KAEAH@Z", C.CFUNCTYPE(C.c_size_t, C.c_void_p, C.POINTER(C.c_int32)))
        self.fn_prod = gp("?ext_oneapi_prod@queue@_V1@sycl@@QEAAXXZ", C.CFUNCTYPE(None, C.c_void_p))

        self._dev_cache = {}
        # cache per ze_ctx
        self._modules = {}   # (ze_ctx, stem) -> ze_module_handle_t
        self._kernels = {}   # (ze_ctx, stem) -> ze_kernel_handle_t
        # CL slot pools per (is_imm, native_queue) for non-immediate queues
        self._pools = {}     # nat_queue -> dict(cl=[], fence=[], busy=[], cur=0)
        self._arg_cache = {}  # signature tuple -> (ctypes scalar objs, int addr list)
        self._gc_obj = _Gc(0, 1, 1)
        self._gc_ptr = C.byref(self._gc_obj)
        self._cl_arr = (C.c_void_p * 1)()
        self._cur_stream_fn = None


    @staticmethod
    def _verify_hash(path: pathlib.Path, expected: str) -> None:
        if expected and hashlib.sha256(path.read_bytes()).hexdigest().lower() != str(expected).lower():
            raise RuntimeError(f".zebin sha256 mismatch: {path.name}")

    def _device_for_context(self, ze_ctx, sample_ptr) -> int:
        cached = self._dev_cache.get(ze_ctx)
        if cached is not None:
            return cached
        props = (C.c_ubyte * 64)()
        struct.pack_into("<I", props, 0, 0x17)  # ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES
        dev = C.c_void_p()
        rc = self.z.zeMemGetAllocProperties(C.c_void_p(ze_ctx), C.c_void_p(sample_ptr), props, C.byref(dev))
        if rc == 0 and dev.value:
            self._dev_cache[ze_ctx] = dev.value
            return dev.value
        # Fallback: driver device list
        ndrv = C.c_uint32(0)
        self.z.zeDriverGet(C.byref(ndrv), None)
        drvs = (C.c_void_p * max(1, ndrv.value))()
        self.z.zeDriverGet(C.byref(ndrv), drvs)
        for i in range(ndrv.value):
            ndev = C.c_uint32(0)
            self.z.zeDeviceGet(drvs[i], C.byref(ndev), None)
            if ndev.value > 0:
                dl = (C.c_void_p * ndev.value)()
                self.z.zeDeviceGet(drvs[i], C.byref(ndev), dl)
                self._dev_cache[ze_ctx] = dl[0]
                return dl[0]
        raise RuntimeError("no L0 device found")

    def _stream_info(self, torch_mod):
        if self._cur_stream_fn is None:
            self._cur_stream_fn = torch_mod.xpu.current_stream
        qptr = self._cur_stream_fn().sycl_queue
        if not qptr:
            raise RuntimeError("empty sycl_queue")
        is_imm = C.c_int32(0)
        nat = self.fn_q_native(C.c_void_p(qptr), C.byref(is_imm))
        if not nat:
            raise RuntimeError("null native stream handle")
        ctx_buf = C.create_string_buffer(64)
        self.fn_get_context(C.c_void_p(qptr), C.addressof(ctx_buf))
        ze_ctx = self.fn_ctx_native(C.addressof(ctx_buf))
        if not ze_ctx:
            raise RuntimeError("null ze_context from torch stream")
        return qptr, ze_ctx, nat, int(is_imm.value)

    def _get_kernel(self, ze_ctx, ze_dev, stem):
        key = (ze_ctx, stem)
        hk = self._kernels.get(key)
        if hk is not None:
            return hk
        path = self.kdir / f"{stem}.zebin"
        if not path.is_file():
            raise RuntimeError(f"missing .zebin: {path}")
        if stem not in self._verified_stems:
            self._verify_hash(path, self._expected_sha.get(stem, ""))
            self._verified_stems.add(stem)
        blob = path.read_bytes()
        buf = C.create_string_buffer(blob)
        md = (C.c_ubyte * 64)()
        struct.pack_into("<I", md, 0, 0x1B)  # ZE_STRUCTURE_TYPE_MODULE_DESC
        struct.pack_into("<I", md, 16, 1)    # ZE_MODULE_FORMAT_NATIVE = 1
        struct.pack_into("<Q", md, 24, len(blob))
        struct.pack_into("<Q", md, 32, C.addressof(buf))
        mod = C.c_void_p()
        rc = self.z.zeModuleCreate(C.c_void_p(ze_ctx), C.c_void_p(ze_dev), C.byref(md), C.byref(mod), None)
        if rc != 0 or not mod.value:
            raise RuntimeError(f"zeModuleCreate failed for {stem}: {hex(rc & 0xffffffff)}")

        cnt = C.c_uint32(0)
        self.z.zeModuleGetKernelNames(mod, C.byref(cnt), None)
        arr = (C.c_void_p * max(1, cnt.value))()
        self.z.zeModuleGetKernelNames(mod, C.byref(cnt), arr)
        entry_str = None
        for ap in arr[:cnt.value]:
            s = C.string_at(ap).decode(errors="replace")
            if s.startswith("_Z"):
                entry_str = s
                break
        if not entry_str:
            raise RuntimeError(f"no kernel entry in {stem}")
        name_buf = C.create_string_buffer(entry_str.encode("ascii"))
        kd = (C.c_ubyte * 32)()
        struct.pack_into("<I", kd, 0, 0x1D)  # ZE_STRUCTURE_TYPE_KERNEL_DESC
        struct.pack_into("<Q", kd, 24, C.addressof(name_buf))
        hk_obj = C.c_void_p()
        kr = self.z.zeKernelCreate(mod, C.byref(kd), C.byref(hk_obj))
        if kr != 0 or not hk_obj.value:
            raise RuntimeError(f"zeKernelCreate failed for {stem}: {hex(kr & 0xffffffff)}")
        self._modules[key] = mod
        self._kernels[key] = hk_obj.value
        return hk_obj.value

    def _pool_for_queue(self, nat, ze_ctx, ze_dev):
        pool = self._pools.get(nat)
        if pool is not None:
            return pool
        cls, fns, busy = [], [], []
        for _ in range(16):
            cd = (C.c_ubyte * 32)()
            struct.pack_into("<I", cd, 0, 0x0F)  # ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC
            struct.pack_into("<I", cd, 16, 0)    # ordinal 0 compute
            struct.pack_into("<I", cd, 20, 8)    # flags = ZE_COMMAND_LIST_FLAG_IN_ORDER (ZE_BIT(3)=8)
            cl = C.c_void_p()
            rc = self.z.zeCommandListCreate(C.c_void_p(ze_ctx), C.c_void_p(ze_dev), C.byref(cd), C.byref(cl))
            if rc != 0 or not cl.value:
                raise RuntimeError("zeCommandListCreate failed")
            fd = (C.c_ubyte * 32)()
            struct.pack_into("<I", fd, 0, 0x12)  # ZE_STRUCTURE_TYPE_FENCE_DESC
            fv = C.c_void_p()
            rc = self.z.zeFenceCreate(C.c_void_p(nat), C.byref(fd), C.byref(fv))
            if rc != 0 or not fv.value:
                raise RuntimeError("zeFenceCreate failed")
            cls.append(cl.value)
            fns.append(fv.value)
            busy.append(False)
        pool = {"cl": cls, "fence": fns, "busy": busy, "cur": 0}
        self._pools[nat] = pool
        return pool

    def launch(self, stem, gx, bx, args, sample_ptr, torch_mod):
        if not _is_enabled() or gx <= 0 or bx <= 0 or not sample_ptr:
            return False
        with _LOCK:
            qptr, ze_ctx, nat, is_imm = self._stream_info(torch_mod)
            ze_dev = self._device_for_context(ze_ctx, sample_ptr)
            hk = self._get_kernel(ze_ctx, ze_dev, stem)

            sig = tuple((a[0], a[2]) for a in args)
            cached = self._arg_cache.get(sig)
            if cached is None:
                bufs = []
                for kind, _, _ in args:
                    if kind == "ptr":
                        bufs.append(C.c_uint64(0))
                    elif kind == "i32":
                        bufs.append(C.c_int32(0))
                    elif kind == "f32":
                        bufs.append(C.c_float(0.0))
                    else:
                        raise ValueError(kind)
                addrs = [C.addressof(b) for b in bufs]
                self._arg_cache[sig] = (bufs, addrs)
            else:
                bufs, addrs = cached
            set_arg = self.z.zeKernelSetArgumentValue
            for i, (kind, val, sz) in enumerate(args):
                if kind == "f32":
                    bufs[i].value = float(val)
                else:
                    bufs[i].value = int(val)
                rc = set_arg(hk, i, sz, addrs[i])
                if rc != 0:
                    return False
            rc = self.z.zeKernelSetGroupSize(hk, bx, 1, 1)
            if rc != 0:
                return False

            self.fn_prod(qptr)
            gc = self._gc_obj
            gc.x = gx
            gc_ptr = self._gc_ptr
            zcl = self.z.zeCommandListAppendLaunchKernel
            if is_imm == 1:
                rc = zcl(nat, hk, gc_ptr, None, 0, None)
                return rc == 0

            pool = self._pool_for_queue(nat, ze_ctx, ze_dev)
            s = pool["cur"]
            if pool["busy"][s]:
                rc = self.z.zeFenceHostSynchronize(pool["fence"][s], 0xFFFFFFFFFFFFFFFF)
                if rc != 0:
                    return False
                self.z.zeCommandListReset(pool["cl"][s])
                pool["busy"][s] = False
            cl = pool["cl"][s]
            rc = zcl(cl, hk, gc_ptr, None, 0, None)
            if rc != 0:
                return False
            self.z.zeFenceReset(pool["fence"][s])
            if self.z.zeCommandListClose(cl) != 0:
                return False
            self._cl_arr[0] = cl
            rc = self.z.zeCommandQueueExecuteCommandLists(nat, 1, self._cl_arr, pool["fence"][s])
            if rc != 0:
                return False
            pool["busy"][s] = True
            pool["cur"] = (s + 1) % 16
            return True


def _manifest_blob_sha_ok(fname: str, blob: bytes) -> bool:
    """Pure integrity check of .zebin bytes against manifest.json sha256 (True if no hash listed)."""
    if not _MANIFEST or not isinstance(_MANIFEST.get("kernels"), dict):
        return True
    info = _MANIFEST["kernels"].get(fname)
    if not isinstance(info, dict) or not info.get("sha256"):
        return True
    return hashlib.sha256(blob).hexdigest().lower() == str(info["sha256"]).lower()


class _NativeKernel:
    __slots__ = ("stem", "h", "refs")

    def __init__(self, stem: str, h: int, refs: list):
        self.stem = stem
        self.h = h
        self.refs = refs


def _native_lib():
    """Load cuda_a770_layerb_l0.dll once; returns configured ctypes CDLL or None."""
    global _NATIVE_LIB, _NATIVE_LIB_INIT_DONE, _NATIVE_LIB_ERROR
    if _NATIVE_LIB_INIT_DONE:
        return _NATIVE_LIB or None
    with _LOCK:
        if _NATIVE_LIB_INIT_DONE:
            return _NATIVE_LIB or None
        _NATIVE_LIB_INIT_DONE = True
        if not _native_launch_allowed():
            _NATIVE_LIB_ERROR = "disabled_by_CUDA_A770_ESIMD_NATIVE_LAUNCH"
            return None
        try:
            here = pathlib.Path(__file__).resolve()
            roots = []
            env_dll = os.environ.get("CUDA_A770_LAYERB_L0_DLL")
            if env_dll:
                roots.append(pathlib.Path(env_dll))
            env_bin = os.environ.get("CUDA_A770_BIN_DIR")
            if env_bin:
                roots.append(pathlib.Path(env_bin) / "cuda_a770_layerb_l0.dll")
            if len(here.parents) > 3:
                roots.append(here.parents[3] / "bin" / "cuda_a770_layerb_l0.dll")
                roots.append(here.parents[3] / "build" / "bin" / "Release" / "cuda_a770_layerb_l0.dll")
            roots.append(pathlib.Path("cuda_a770_layerb_l0.dll"))

            last_exc = None
            lib = None
            for cand in roots:
                try:
                    s = str(cand)
                    p = pathlib.Path(s)
                    if p.is_absolute():
                        if not p.is_file():
                            continue
                        os.add_dll_directory(str(p.parent))
                    lib = C.CDLL(s)
                    break
                except OSError as e:
                    last_exc = e
                    continue
            if lib is None:
                _NATIVE_LIB_ERROR = f"dll_not_found: {last_exc}"
                return None

            lib.a770_lb_runtime_check.argtypes = []
            lib.a770_lb_runtime_check.restype = C.c_int32
            lib.a770_lb_get_last_error.argtypes = []
            lib.a770_lb_get_last_error.restype = C.c_char_p
            lib.a770_lb_create_kernel.argtypes = [
                C.c_uint64, C.c_uint64, C.c_void_p, C.c_size_t, C.c_char_p,
                C.POINTER(C.c_uint32), C.c_uint32, C.c_uint32, C.POINTER(C.c_int32),
            ]
            lib.a770_lb_create_kernel.restype = C.c_void_p
            lib.a770_lb_destroy_kernel.argtypes = [C.c_void_p]
            lib.a770_lb_destroy_kernel.restype = None
            lib.a770_lb_arg_storage.argtypes = [C.c_void_p]
            lib.a770_lb_arg_storage.restype = C.c_void_p
            lib.a770_lb_arg_offset.argtypes = [C.c_void_p, C.c_uint32, C.POINTER(C.c_uint32)]
            lib.a770_lb_arg_offset.restype = C.c_int32
            lib.a770_lb_kernel_properties.argtypes = [C.c_void_p, C.POINTER(C.c_uint32), C.POINTER(C.c_uint32), C.POINTER(C.c_uint32)]
            lib.a770_lb_kernel_properties.restype = C.c_uint64
            lib.a770_lb_launch.argtypes = [C.c_void_p, C.c_void_p, C.c_uint32]
            lib.a770_lb_launch.restype = C.c_int32

            rc = lib.a770_lb_runtime_check()
            if rc != 0:
                _NATIVE_LIB_ERROR = f"runtime_check_failed rc={rc} msg={lib.a770_lb_get_last_error().decode(errors='replace')}"
                return None
            _NATIVE_LIB = lib
            return lib
        except Exception as e:
            _NATIVE_LIB_ERROR = f"{type(e).__name__}: {e}"
            _note_exception("native_lib_init", e)
            return None


def _create_native_kernel(lib, spec: _KernelSpec, kdir: pathlib.Path, sample_ptr: int, torch_mod):
    """Create and validate a native kernel handle under _LOCK; returns _NativeKernel or None."""
    fname = f"{spec.stem}.zebin"
    fpath = kdir / fname
    if not fpath.is_file():
        _note_fallback(f"missing_zebin:{spec.stem}")
        return None
    blob = fpath.read_bytes()
    entry_name = None
    if _MANIFEST and isinstance(_MANIFEST.get("kernels"), dict):
        info = _MANIFEST["kernels"].get(fname)
        if isinstance(info, dict):
            if not _manifest_blob_sha_ok(fname, blob):
                _note_fallback(f"sha256_mismatch:{spec.stem}")
                _NATIVE_DISABLED_STEMS.add(spec.stem)
                return None
            if info.get("entry_name"):
                entry_name = str(info["entry_name"]).encode("ascii")

    rt = _rt()
    if rt is None:
        return None
    try:
        _qptr, ze_ctx, _nat, _is_imm = rt._stream_info(torch_mod)
        ze_dev = rt._device_for_context(ze_ctx, sample_ptr)
    except Exception as e:
        _note_exception("resolve_ctx_for_native_create", e)
        return None

    bbuf = C.create_string_buffer(blob)
    sizes = spec.sizes
    sz_arr = (C.c_uint32 * len(sizes))(*sizes)
    st = C.c_int32(0)
    h = lib.a770_lb_create_kernel(
        int(ze_ctx), int(ze_dev), bbuf, len(blob),
        entry_name, sz_arr, len(sizes), spec.bx, C.byref(st),
    )
    if not h or st.value != 0:
        msg = lib.a770_lb_get_last_error().decode("utf-8", errors="replace")
        _note_fallback(f"native_create_refused:{spec.stem}:st{st.value}")
        if _DEBUG_ENV:
            sys.stderr.write(f"[cuda-a770/esimd_l0] native create refused for {spec.stem}: {msg}\n")
        if st.value in (-4, -6, -7, -8, -9):
            _NATIVE_DISABLED_STEMS.add(spec.stem)
        return None

    lm = C.c_uint32(0)
    pm = C.c_uint32(0)
    sm = C.c_uint32(0)
    lib.a770_lb_kernel_properties(C.c_void_p(h), C.byref(lm), C.byref(pm), C.byref(sm))
    if sm.value != 0:
        lib.a770_lb_destroy_kernel(C.c_void_p(h))
        _note_fallback(f"native_spill_nonzero:{spec.stem}")
        _NATIVE_DISABLED_STEMS.add(spec.stem)
        return None

    base = lib.a770_lb_arg_storage(C.c_void_p(h))
    refs = []
    for i, ch in enumerate(spec.sig):
        off = C.c_uint32(0)
        lib.a770_lb_arg_offset(C.c_void_p(h), i, C.byref(off))
        addr = base + off.value
        if ch == "p":
            refs.append(C.c_uint64.from_address(addr))
        elif ch == "i":
            refs.append(C.c_int32.from_address(addr))
        elif ch == "f":
            refs.append(C.c_float.from_address(addr))
        else:
            raise ValueError(f"unsupported sig char {ch!r} for {spec.stem}")
    return _NativeKernel(spec.stem, h, refs)


def _launch(stem: str, gx: int, vals: tuple, sample_ptr: int, torch_mod) -> bool:
    """Unified dispatch: native C++ L0 fast path with transparent pure-Python L0 fallback."""
    global _CUR_STREAM_FN
    if not _is_enabled() or gx <= 0:
        return False
    spec = _KERNEL_SPECS.get(stem)

    with _LOCK:
        lib = _native_lib() if spec is not None and _native_launch_allowed() else None
        if lib is not None and stem not in _NATIVE_DISABLED_STEMS:
            if len(vals) != len(spec.sig):
                _note_fallback(f"arg_len_mismatch:{stem}")
                return False
            try:
                hk = _NATIVE_HANDLES.get(stem)
                if hk is None:
                    kdir = _find_kernel_dir()
                    if kdir is not None and sample_ptr:
                        hk = _create_native_kernel(lib, spec, kdir, sample_ptr, torch_mod)
                        if hk is not None:
                            _NATIVE_HANDLES[stem] = hk
                            _STAT["kernels_native_loaded"] += 1
                if hk is not None:
                    for r, v in zip(hk.refs, vals):
                        r.value = v
                    if _CUR_STREAM_FN is None:
                        _CUR_STREAM_FN = torch_mod.xpu.current_stream
                    qptr = _CUR_STREAM_FN().sycl_queue
                    rc = lib.a770_lb_launch(qptr, hk.h, gx)
                    if rc == 0:
                        _STAT["launches_native_total"] += 1
                        nb = _STAT["launches_native_by_stem"]
                        nb[stem] = nb.get(stem, 0) + 1
                        return True
                    _note_fallback(f"native_launch_rc_{rc}:{stem}")
                    if rc == -5:
                        _NATIVE_HANDLES.pop(stem, None)
                        kdir = _find_kernel_dir()
                        hk2 = _create_native_kernel(lib, spec, kdir, sample_ptr, torch_mod) if kdir else None
                        if hk2 is not None:
                            _NATIVE_HANDLES[stem] = hk2
                            for r, v in zip(hk2.refs, vals):
                                r.value = v
                            qptr2 = _CUR_STREAM_FN().sycl_queue
                            rc2 = lib.a770_lb_launch(qptr2, hk2.h, gx)
                            if rc2 == 0:
                                _STAT["launches_native_total"] += 1
                                nb = _STAT["launches_native_by_stem"]
                                nb[stem] = nb.get(stem, 0) + 1
                                return True
                        _note_fallback(f"native_ctx_recreate_failed:{stem}")
                    elif rc == -3:
                        _NATIVE_DISABLED_STEMS.add(stem)
            except Exception as e:
                _note_exception(f"native_launch:{stem}", e)

        rt = _rt()
        if rt is None or not sample_ptr:
            return False
        try:
            if spec is not None:
                args = [
                    (_KIND_TO_NAME[ch], vals[i], 8 if ch == "p" else 4)
                    for i, ch in enumerate(spec.sig)
                ]
                bx = spec.bx
            else:
                _note_fallback(f"no_spec:{stem}")
                return False
            ok = rt.launch(stem, gx, bx, args, sample_ptr, torch_mod)
            if ok:
                _STAT["launches_python_total"] += 1
                pb = _STAT["launches_python_by_stem"]
                pb[stem] = pb.get(stem, 0) + 1
            else:
                _note_fallback(f"py_launch_false:{stem}")
            return bool(ok)
        except Exception as e:
            _note_exception(f"py_launch:{stem}", e)
            return False


def _rt():
    global _STATE
    if not _is_enabled():
        return None
    if _STATE is None:
        kdir = _find_kernel_dir()
        if kdir is None:
            return None
        try:
            _STATE = _Runtime(kdir)
        except Exception as e:
            _note_exception("py_runtime_init", e)
            return None
    return _STATE


def try_rmsnorm(input_t, weight_t, eps=1e-6, out=None):
    try:
        import torch
        if input_t.dtype not in (torch.float16, torch.bfloat16) or weight_t.dtype != input_t.dtype:
            return None
        if input_t.device.type != "xpu" or weight_t.device != input_t.device:
            return None
        if input_t.requires_grad or weight_t.requires_grad:
            return None
        if not input_t.is_contiguous() or not weight_t.is_contiguous() or input_t.ndim < 1:
            return None
        orig_shape = input_t.shape
        cols = int(orig_shape[-1])
        rows = int(input_t.numel()) // cols if cols > 0 else 0
        if rows <= 0 or cols <= 0 or cols > 32768 or (cols % 8) != 0:
            return None
        if out is None:
            out_t = torch.empty_like(input_t)
        else:
            if out.dtype != input_t.dtype or out.shape != orig_shape or not out.is_contiguous():
                return None
            out_t = out
        is_f16 = input_t.dtype == torch.float16
        stem = "rmsnorm_f16" if is_f16 else "rmsnorm_bf16"
        ok = _launch(stem, rows, (
            int(input_t.data_ptr()), int(weight_t.data_ptr()), int(out_t.data_ptr()),
            int(cols), float(eps),
        ), int(input_t.data_ptr()), torch)
        return out_t if ok else None
    except Exception as e:
        _note_exception("try_rmsnorm", e)
        return None



def try_layernorm(input_t, weight_t=None, bias_t=None, eps=1e-5, out=None):
    """Whitelisted native/Py-L0 LayerNorm via Aurex zebin stems.

    Requires inference tensors (requires_grad=False), contiguous last-dim `cols` divisible by 8,
    and 16-byte aligned pointers for vector loads. Returns `out` tensor or None for fallback.
    FP16 weight+bias shapes inside measured decode boxes (_layernorm_f16_opt_stem) try XLUDA's
    self-written layernorm_f16_t2b_opt_bx16/bx48 first and fall back to layernorm_f16_wb.
    Set `CUDA_A770_ESIMD_LN=0` to disable all LN ESIMD or `CUDA_A770_ESIMD_LN_OPT=0` to disable
    only the self-written opt LN (both read once per process).
    """
    try:
        import torch
        if not _ESIMD_LN_ENABLED:
            return None
        if input_t.dtype not in (torch.float16, torch.bfloat16, torch.float32) or input_t.ndim < 1:
            return None
        if not input_t.is_contiguous() or input_t.device.type != "xpu" or input_t.requires_grad:
            return None
        cols = int(input_t.shape[-1])
        rows = int(input_t.numel()) // cols if cols > 0 else 0
        if rows <= 0 or cols <= 0 or (cols % 8) != 0 or cols > 65536:
            return None
        w_ok = weight_t is not None and not weight_t.requires_grad and weight_t.dtype == input_t.dtype and tuple(weight_t.shape) == (cols,) and weight_t.is_contiguous() and weight_t.device == input_t.device
        b_ok = bias_t is not None and not bias_t.requires_grad and bias_t.dtype == input_t.dtype and tuple(bias_t.shape) == (cols,) and bias_t.is_contiguous() and bias_t.device == input_t.device
        if weight_t is not None and not w_ok:
            return None
        if bias_t is not None and not b_ok:
            return None

        dt = input_t.dtype
        if dt == torch.float16:
            if weight_t is not None and bias_t is not None:
                stem = "layernorm_f16_wb"
            elif weight_t is not None and bias_t is None:
                stem = "layernorm_f16_w"
            else:
                return None
        elif dt == torch.bfloat16:
            stem = "layernorm_bf16_wg64" if cols <= 1024 else "layernorm_bf16_wg128"
        else:
            stem = "layernorm_f32_wg64" if cols <= 512 else "layernorm_f32_wg128"

        if out is None:
            out_t = torch.empty_like(input_t)
        else:
            if out.dtype != input_t.dtype or tuple(out.shape) != tuple(input_t.shape) or not out.is_contiguous() or out.device != input_t.device:
                return None
            out_t = out

        ptrs = [input_t.data_ptr(), out_t.data_ptr()]
        if weight_t is not None:
            ptrs.append(weight_t.data_ptr())
        if bias_t is not None:
            ptrs.append(bias_t.data_ptr())
        if any((int(pt) & 15) != 0 for pt in ptrs):
            return None

        xp = int(input_t.data_ptr())
        wp = int(weight_t.data_ptr()) if weight_t is not None else xp
        bp = int(bias_t.data_ptr()) if bias_t is not None else xp
        yp = int(out_t.data_ptr())
        if stem == "layernorm_f16_wb":
            vals = (xp, wp, bp, yp, cols, float(eps))
        elif stem == "layernorm_f16_w":
            vals = (xp, wp, yp, cols, float(eps))
        else:
            flags = (1 if weight_t is not None else 0) | (2 if bias_t is not None else 0)
            vals = (xp, wp, bp, yp, cols, float(eps), flags)

        if stem == "layernorm_f16_wb" and _ESIMD_LN_OPT_ENABLED:
            opt_stem = _layernorm_f16_opt_stem(cols, rows)
            if opt_stem is not None and _launch(opt_stem, rows, vals, xp, torch):
                return out_t
        ok = _launch(stem, rows, vals, xp, torch)
        return out_t if ok else None
    except Exception as e:
        _note_exception("try_layernorm", e)
        return None


def try_softmax(input_t, dim: int = -1, out=None):
    """Whitelisted last-dim softmax via Aurex zebin stems (fp16 + bf16 variants).

    Only last-dimension inference softmax on contiguous tensors is accepted; `cols`<=32768.
    Set `CUDA_A770_ESIMD_SOFTMAX=0` to disable explicitly.
    """
    try:
        import torch
        if not _ESIMD_SOFTMAX_ENABLED:
            return None
        if input_t.dtype not in (torch.float16, torch.bfloat16) or input_t.ndim < 1:
            return None
        if input_t.device.type != "xpu" or input_t.requires_grad or not input_t.is_contiguous():
            return None
        nd = input_t.ndim
        norm_dim = dim if dim >= 0 else dim + nd
        if norm_dim != nd - 1:
            return None
        cols = int(input_t.shape[-1])
        rows = int(input_t.numel()) // cols if cols > 0 else 0
        if rows <= 0 or cols <= 0 or cols > 32768:
            return None
        if out is None:
            out_t = torch.empty_like(input_t)
        else:
            if out.dtype != input_t.dtype or tuple(out.shape) != tuple(input_t.shape) or not out.is_contiguous() or out.device != input_t.device:
                return None
            out_t = out
        xp, yp = int(input_t.data_ptr()), int(out_t.data_ptr())
        if (xp & 15) != 0 or (yp & 15) != 0:
            return None

        if input_t.dtype == torch.float16:
            stem, gx, vals = "softmax_f16", rows, (xp, yp, cols)
        else:
            if cols <= 128:
                stem, gx, vals = "softmax_bf16_sm", (rows + 7) // 8, (xp, yp, rows, cols)
            elif cols <= 1024 and (cols % 8) == 0:
                stem, gx, vals = "softmax_bf16_reg1024", rows, (xp, yp, cols)
            else:
                stem, gx, vals = "softmax_bf16_online", rows, (xp, yp, cols)
        ok = _launch(stem, gx, vals, xp, torch)
        return out_t if ok else None
    except Exception as e:
        _note_exception("try_softmax", e)
        return None


def try_gemv(weight_t, x_t, out=None):
    """Whitelisted skinny GEMV / small-batch linear x @ W.T (batch rows 1..4) via Aurex gemv stems.

    `weight_t` is [M, K] row-major contiguous, `x_t` is [K] or [B, K] with B in {1,2,3,4}.
    Requires K divisible by 8 and 16-byte aligned pointers for vector loads.
    BF16 B=1 shapes inside the measured winning envelope (_gemv_bf16_opt_preferred)
    try XLUDA's self-written gemv_bf16_t2b_opt (K%64==0) first and fall back to r1.
    Set `CUDA_A770_ESIMD_GEMV=0` to disable all GEMV ESIMD or `CUDA_A770_ESIMD_GEMV_OPT=0`
    to disable only the self-written opt GEMV (both read once per process).
    """
    try:
        import torch
        if not _ESIMD_GEMV_ENABLED:
            return None
        if weight_t.dtype not in (torch.float16, torch.bfloat16) or x_t.dtype != weight_t.dtype:
            return None
        if weight_t.ndim != 2 or x_t.ndim not in (1, 2):
            return None
        if weight_t.requires_grad or x_t.requires_grad or not weight_t.is_contiguous() or not x_t.is_contiguous():
            return None
        m_dim, k_dim = int(weight_t.shape[0]), int(weight_t.shape[1])
        x_was_1d = x_t.ndim == 1
        b_rows = 1 if x_was_1d else int(x_t.shape[0])
        xk = k_dim if x_was_1d else int(x_t.shape[1])
        if xk != k_dim or b_rows not in (1, 2, 3, 4):
            return None
        if m_dim <= 0 or k_dim <= 0 or k_dim > 131072 or (k_dim % 8) != 0:
            return None
        if weight_t.device.type != "xpu" or x_t.device != weight_t.device:
            return None
        if out is None:
            full_out = torch.empty((b_rows, m_dim), dtype=weight_t.dtype, device=weight_t.device)
        else:
            want_shape = (m_dim,) if x_was_1d else (b_rows, m_dim)
            if out.dtype != weight_t.dtype or tuple(out.shape) != want_shape or not out.is_contiguous() or out.device != weight_t.device:
                return None
            full_out = out if not x_was_1d else out.view(1, m_dim)

        wptr, xptr, yptr = int(weight_t.data_ptr()), int(x_t.data_ptr()), int(full_out.data_ptr())
        if (wptr & 15) or (xptr & 15) or (yptr & 15):
            return None
        if b_rows == 1 and weight_t.dtype == torch.bfloat16 and _ESIMD_GEMV_OPT_ENABLED and _gemv_bf16_opt_preferred(m_dim, k_dim):
            if _launch("gemv_bf16_t2b_opt", (m_dim + 3) // 4, (wptr, xptr, yptr, m_dim, k_dim), wptr, torch):
                return full_out.view(m_dim) if x_was_1d else full_out
        stem = (f"gemv_f16_r{b_rows}" if weight_t.dtype == torch.float16 else f"gemv_bf16_r{b_rows}")
        gx = (m_dim + 7) // 8 if weight_t.dtype == torch.float16 else (m_dim + 15) // 16
        ok = _launch(stem, gx, (wptr, xptr, yptr, m_dim, k_dim, b_rows), wptr, torch)
        if not ok:
            return None
        return full_out.view(m_dim) if x_was_1d else full_out
    except Exception as e:
        _note_exception("try_gemv", e)
        return None


def try_fused_add_rmsnorm(input_t, residual_t, weight_t, eps=1e-6) -> bool:
    try:
        import torch
        if input_t.dtype not in (torch.float16, torch.bfloat16) or residual_t.dtype != input_t.dtype or weight_t.dtype != input_t.dtype:
            return False
        if input_t.requires_grad or residual_t.requires_grad or weight_t.requires_grad:
            return False
        if input_t.shape != residual_t.shape or not input_t.is_contiguous() or not residual_t.is_contiguous() or not weight_t.is_contiguous():
            return False
        cols = int(input_t.shape[-1])
        rows = int(input_t.numel()) // cols if cols > 0 else 0
        if rows <= 0 or cols <= 0 or cols > 32768 or (cols % 8) != 0:
            return False
        is_f16 = input_t.dtype == torch.float16
        stem = "fused_add_rmsnorm_f16" if is_f16 else "fused_add_rmsnorm_bf16"
        x_ptr = int(input_t.data_ptr())
        res_ptr = int(residual_t.data_ptr())
        return bool(_launch(stem, rows, (
            x_ptr, res_ptr, int(weight_t.data_ptr()), res_ptr, x_ptr,
            int(cols), float(eps),
        ), x_ptr, torch))
    except Exception as e:
        _note_exception("try_fused_add_rmsnorm", e)
        return False


def try_sdpa_decode(q, k_cache, v_cache, seq_len: int, max_seq_len: int, scale=None):
    """Decode attention Q=1 per (batch, head) with uniform valid KV length seq_len."""
    try:
        import torch
        if q.dtype not in (torch.float16, torch.bfloat16):
            return None
        if k_cache.dtype != q.dtype or v_cache.dtype != q.dtype:
            return None
        if q.requires_grad or k_cache.requires_grad or v_cache.requires_grad:
            return None
        if q.ndim != 3 or k_cache.ndim != 4 or v_cache.ndim != 4:
            return None
        if not q.is_contiguous() or not k_cache.is_contiguous() or not v_cache.is_contiguous():
            return None
        b, hq, d = (int(v) for v in q.shape)
        b_k, hkv, mseq_k, d_k = (int(v) for v in k_cache.shape)
        if b_k != b or d_k != d or hkv <= 0 or (hq % hkv) != 0:
            return None
        if d != 128:
            return None
        seq_len = int(seq_len)
        max_seq_len = int(max_seq_len) if max_seq_len and max_seq_len > 0 else seq_len
        if max_seq_len < mseq_k:
            max_seq_len = mseq_k
        if seq_len <= 0 or seq_len > max_seq_len or (seq_len % 32) != 0:
            return None
        scale_f = 0.0 if (scale is None or float(scale) <= 0.0) else float(scale)
        out = torch.empty_like(q)
        if q.dtype == torch.float16:
            ok = _launch("sdpa_decode_f16_o1_d128_s4_aligned", b * hq, (
                int(q.data_ptr()), int(k_cache.data_ptr()), int(v_cache.data_ptr()), int(out.data_ptr()),
                hq, hkv, seq_len, max_seq_len, float(scale_f),
            ), int(q.data_ptr()), torch)
        else:
            rt = _rt()
            if rt is None:
                return None
            stem = "sdpa_decode_o1_d128_s16_aligned"
            args = [
                ("ptr", int(q.data_ptr()), 8), ("ptr", int(k_cache.data_ptr()), 8),
                ("ptr", int(v_cache.data_ptr()), 8), ("ptr", int(out.data_ptr()), 8),
                ("i32", hq, 4), ("i32", hkv, 4), ("i32", seq_len, 4), ("i32", max_seq_len, 4),
                ("f32", scale_f, 4),
            ]
            ok = rt.launch(stem, b * hq, 512, args, int(q.data_ptr()), torch)
        return out if ok else None
    except Exception as e:
        _note_exception("try_sdpa_decode", e)
        return None


def try_paged_sdpa_decode(
    q,
    k_cache,
    v_cache,
    indptr,
    indices,
    last_page_len,
    page_size: int,
    kv_layout: str,
    scale=None,
    num_heads_q: int | None = None,
    num_heads_kv: int | None = None,
    pos_encoding_mode: str = "NONE",
    rope_scale=None,
    rope_theta=None,
):
    """Zero-host-sync paged decode SDPA using XLUDA's ESIMD kernels on torch's L0 stream.

    Reads seq_lens on GPU (computed by a tiny L0 ESIMD kernel from indptr/last_page_len),
    never calls .item() or synchronizes host on GPU metadata. Returns None to fall back.
    """
    try:
        import torch
        if q.dtype != torch.float16 or k_cache.dtype != torch.float16 or v_cache.dtype != torch.float16:
            return None
        if q.requires_grad or k_cache.requires_grad or v_cache.requires_grad:
            return None
        if q.ndim != 3 or k_cache.ndim != 4 or v_cache.ndim != 4 or k_cache.shape != v_cache.shape:
            return None
        if not (q.is_contiguous() and k_cache.is_contiguous() and v_cache.is_contiguous()):
            return None
        layout = str(kv_layout).upper()
        if layout not in ("NHD", "HND"):
            return None

        b, hq, d = (int(v) for v in q.shape)
        if b <= 0 or hq <= 0 or d not in (64, 128):
            return None
        ps = int(page_size)
        if ps <= 0:
            return None
        if layout == "NHD":
            _, ps_k, hkv, d_k = (int(v) for v in k_cache.shape)
            layout_is_hnd = 0
        else:
            _, hkv, ps_k, d_k = (int(v) for v in k_cache.shape)
            layout_is_hnd = 1
        if d_k != d or ps_k != ps or hkv <= 0 or (hq % hkv) != 0:
            return None
        if num_heads_q is not None and int(num_heads_q) != hq:
            return None
        if num_heads_kv is not None and int(num_heads_kv) != hkv:
            return None

        scale_f = (d ** -0.5) if scale is None else float(scale)
        if scale_f <= 0.0 or scale_f != scale_f:
            return None

        if indptr.numel() != b + 1 or last_page_len.numel() != b or indices.numel() <= 0:
            return None
        dev = q.device
        if dev.type != "xpu":
            return None
        ip32 = indptr if (indptr.dtype == torch.int32 and indptr.is_contiguous() and indptr.device == dev) else indptr.to(device=dev, dtype=torch.int32, non_blocking=True).contiguous()
        idx32 = indices if (indices.dtype == torch.int32 and indices.is_contiguous() and indices.device == dev) else indices.to(device=dev, dtype=torch.int32, non_blocking=True).contiguous()
        lpl32 = last_page_len if (last_page_len.dtype == torch.int32 and last_page_len.is_contiguous() and last_page_len.device == dev) else last_page_len.to(device=dev, dtype=torch.int32, non_blocking=True).contiguous()

        pos_str = str(pos_encoding_mode or "NONE").upper()
        if pos_str not in ("NONE", "ROPE_LLAMA"):
            return None

        seq_lens = torch.empty((b,), dtype=torch.int32, device=dev)
        out = torch.empty((b, hq, d), dtype=torch.float16, device=dev)
        if (q.data_ptr() | k_cache.data_ptr() | v_cache.data_ptr() | out.data_ptr()) & 63:
            return None

        if _DECODE_FAST_PATH_MODE != "off" and pos_str == "NONE" and _native_launch_allowed():
            dr = _decode_replay_module()
            _sm = sys.modules.get(__name__)
            if dr is not None and _sm is not None:
                try:
                    ex = dr.get_executor(_sm)
                    qptr_now = int(torch.xpu.current_stream().sycl_queue)
                    rt = _rt()
                    _is_imm = True
                    dev_idx = int(dev.index if dev.index is not None else torch.xpu.current_device())
                    if rt is not None:
                        try:
                            _q_tmp, _ctx_tmp, _nat_tmp, is_imm_val = rt._stream_info(torch)
                            _is_imm = bool(is_imm_val)
                        except Exception:
                            _is_imm = True
                    stem = "paged_decode_f16_d128" if d == 128 else "paged_decode_f16_d64"
                    gkey = ("fi_paged_pd", int(dev_idx), qptr_now, int(b), int(hq), int(d), int(hkv), int(ps), int(layout_is_hnd), float(scale_f))
                    seq_lens_s = ex.get_scratch(gkey, "seq_lens", (b,), torch.int32, dev)
                    rn_meta = (ip32, lpl32, seq_lens_s, int(ps), int(b))
                    rn_pd = (q, k_cache, v_cache, out, seq_lens_s, ip32, idx32, int(ps), int(layout_is_hnd), int(hq), int(hkv), float(scale_f))
                    if len(rn_meta) == len(_KERNEL_SPECS["seq_lens_from_csr"].sig) and len(rn_pd) == len(_KERNEL_SPECS[stem].sig):
                        nodes_i = [
                            ("seq_lens_from_csr", (b + 63) // 64, _vals_int_ptrs(rn_meta, torch)),
                            (stem, b * hq, _vals_int_ptrs(rn_pd, torch)),
                        ]

                        def _fb_paged(_sl=seq_lens_s, _out=out, _stem=stem, _q=q, _kc=k_cache, _vc=v_cache, _ip=ip32, _lpl=lpl32, _ix=idx32):
                            ok_m = _launch("seq_lens_from_csr", (b + 63) // 64, (
                                int(_ip.data_ptr()), int(_lpl.data_ptr()), int(_sl.data_ptr()), int(ps), int(b),
                            ), int(_ip.data_ptr()), torch)
                            if not ok_m:
                                return False
                            ok_p = _launch(_stem, b * hq, (
                                int(_q.data_ptr()), int(_kc.data_ptr()), int(_vc.data_ptr()), int(_out.data_ptr()),
                                int(_sl.data_ptr()), int(_ip.data_ptr()), int(_ix.data_ptr()),
                                int(ps), int(layout_is_hnd), int(hq), int(hkv), float(scale_f),
                            ), int(_q.data_ptr()), torch)
                            return bool(ok_p)

                        ok_fast = ex.execute(
                            gkey,
                            nodes=nodes_i,
                            scratch_tensors=(seq_lens_s,),
                            mode=_DECODE_FAST_PATH_MODE,
                            is_immediate_stream=_is_imm,
                            device_index=int(dev_idx),
                            fallback_fn=_fb_paged,
                        )
                        return out if ok_fast else None
                except Exception as _fe:
                    _note_exception("try_paged_sdpa_decode_fast", _fe)

        gx_meta = (b + 63) // 64
        ok_meta = _launch("seq_lens_from_csr", gx_meta, (
            int(ip32.data_ptr()), int(lpl32.data_ptr()), int(seq_lens.data_ptr()), int(ps), int(b),
        ), int(ip32.data_ptr()), torch)
        if not ok_meta:
            return None

        q_eff = q
        if pos_str == "ROPE_LLAMA":
            r_scale = 1.0 if rope_scale is None else float(rope_scale)
            r_theta = 1e4 if rope_theta is None else float(rope_theta)
            if r_scale <= 0.0 or r_theta <= 0.0:
                return None
            sl_ptr = int(seq_lens.data_ptr())
            inv_c = _get_cached_inv_freq(torch, dev, d // 2, r_theta, r_scale, False)
            q_rot = torch.empty_like(q)
            if q_rot.data_ptr() & 63:
                return None
            gx_rope = (b * hq + 63) // 64
            q_ptr = int(q.data_ptr())
            ok_rope = _launch("rope_packed_f16", gx_rope, (
                q_ptr, q_ptr, int(q_rot.data_ptr()), int(q_rot.data_ptr()),
                sl_ptr, sl_ptr, int(inv_c.data_ptr()),
                int(b), int(hq), int(0), int(d), int(d),
                int(0), int(0), int(3), int(b),
            ), q_ptr, torch)
            if not ok_rope:
                return None
            q_eff = q_rot

        stem = "paged_decode_f16_d128" if d == 128 else "paged_decode_f16_d64"
        qe_ptr = int(q_eff.data_ptr())
        ok = _launch(stem, b * hq, (
            qe_ptr, int(k_cache.data_ptr()), int(v_cache.data_ptr()), int(out.data_ptr()),
            int(seq_lens.data_ptr()), int(ip32.data_ptr()), int(idx32.data_ptr()),
            int(ps), int(layout_is_hnd), int(hq), int(hkv), float(scale_f),
        ), qe_ptr, torch)
        return out if ok else None
    except Exception as e:
        _note_exception("try_paged_sdpa_decode", e)
        return None


def _try_gated_mul(stem, input_t, out):
    try:
        import torch
        if input_t.dtype != torch.float16 or input_t.ndim < 1 or input_t.shape[-1] % 2 != 0:
            return None
        if input_t.requires_grad or not input_t.is_contiguous():
            return None
        cols = int(input_t.shape[-1]) // 2
        if cols <= 0 or input_t.numel() == 0:
            return None
        rows = int(input_t.numel()) // (2 * cols)
        out_shape = tuple(input_t.shape[:-1]) + (cols,)
        if out is None:
            out_t = torch.empty(out_shape, dtype=torch.float16, device=input_t.device)
        else:
            if out.dtype != torch.float16 or tuple(out.shape) != out_shape or not out.is_contiguous():
                return None
            out_t = out
        ok = _launch(stem, rows, (
            int(input_t.data_ptr()), int(out_t.data_ptr()), int(cols), int(2 * cols),
        ), int(input_t.data_ptr()), torch)
        return out_t if ok else None
    except Exception as e:
        _note_exception(f"gated_mul:{stem}", e)
        return None


def try_silu_and_mul(input_t, out=None):
    return _try_gated_mul("silu_and_mul_f16", input_t, out)


def try_gelu_and_mul(input_t, out=None):
    return _try_gated_mul("gelu_and_mul_f16", input_t, out)


def _get_cached_inv_freq(torch_mod, dev, half: int, theta: float, scale: float, is_llama31: bool,
                         low_f: float = 1.0, high_f: float = 4.0, old_ctx: float = 8192.0):
    key = (str(dev), int(half), float(theta), float(scale), bool(is_llama31),
           float(low_f), float(high_f), float(old_ctx))
    with _LOCK:
        hit = _INV_FREQ_CACHE.get(key)
        if hit is not None:
            return hit
    inv = 1.0 / (float(theta) ** (torch_mod.arange(0, half, device=dev, dtype=torch_mod.float32) / float(half)))
    if not is_llama31:
        out_v = inv / float(scale)
    else:
        low_wl = float(old_ctx) / float(low_f)
        high_wl = float(old_ctx) / float(high_f)
        wavelen = (2.0 * math.pi) / inv
        inv_scaled = inv / float(scale)
        denom = max(float(high_f) - float(low_f), 1e-12)
        smooth = (float(old_ctx) / wavelen - float(low_f)) / denom
        inv_smooth = (1.0 - smooth) * inv_scaled + smooth * inv
        out_v = torch_mod.where(wavelen < high_wl, inv, inv_smooth)
        out_v = torch_mod.where(wavelen > low_wl, inv_scaled, out_v)
    out_v = out_v.contiguous()
    with _LOCK:
        if len(_INV_FREQ_CACHE) >= _INV_FREQ_MAX:
            oldest_key = next(iter(_INV_FREQ_CACHE))
            _INV_FREQ_CACHE.pop(oldest_key, None)
        _INV_FREQ_CACHE[key] = out_v
    return out_v


def _try_rope_common(q, k, indptr, offsets, rotary_dim, interleave, rope_scale, rope_theta,
                     is_llama31=False, low_freq_factor=1.0, high_freq_factor=4.0, old_context_len=8192):
    try:
        import torch
        if q.dtype != torch.float16 or k.dtype != torch.float16:
            return None
        if q.requires_grad or k.requires_grad:
            return None
        if q.ndim != 3 or k.ndim != 3 or not q.is_contiguous() or not k.is_contiguous():
            return None
        if q.device.type != "xpu" or k.device.type != "xpu":
            return None
        total, hq, d = (int(v) for v in q.shape)
        k_tok, hkv, dk = (int(v) for v in k.shape)
        if k_tok != total or dk != d or total <= 0 or hq <= 0 or hkv <= 0 or d <= 0:
            return None
        d_rot = d if rotary_dim is None else int(rotary_dim)
        if d_rot <= 0 or d_rot > d or (d_rot % 2) != 0:
            return None
        theta_f = float(rope_theta)
        scale_f = float(rope_scale)
        if theta_f <= 0.0 or scale_f <= 0.0:
            return None

        if indptr.ndim != 1 or int(indptr.numel()) < 2:
            return None
        batch_size = int(indptr.numel()) - 1
        dev = q.device
        ip32 = indptr.to(device=dev, dtype=torch.int32, non_blocking=True).contiguous()

        offs_c = None
        if isinstance(offsets, torch.Tensor):
            offs_t = offsets.to(device=dev, dtype=torch.int32, non_blocking=True)
            if offs_t.dim() == 0:
                offsets_mode = 2
                offs_c = offs_t.contiguous()
                offs_ptr = int(offs_c.data_ptr())
                off_val = 0
            elif offs_t.dim() == 1 and int(offs_t.numel()) >= batch_size:
                offs_c = offs_t.contiguous()
                offsets_mode = 1
                offs_ptr = int(offs_c.data_ptr())
                off_val = 0
            else:
                return None
        else:
            offsets_mode = 0
            off_val = int(offsets)
            offs_ptr = int(ip32.data_ptr())

        half = d_rot // 2
        inv_c = _get_cached_inv_freq(
            torch, dev, half, theta_f, scale_f, bool(is_llama31),
            float(low_freq_factor), float(high_freq_factor), float(old_context_len),
        )

        oq = torch.empty_like(q)
        ok = torch.empty_like(k)
        gx = (total * (hq + hkv) + 63) // 64
        vals = (
            int(q.data_ptr()), int(k.data_ptr()), int(oq.data_ptr()), int(ok.data_ptr()),
            int(ip32.data_ptr()), int(offs_ptr), int(inv_c.data_ptr()),
            int(total), int(hq), int(hkv), int(d), int(d_rot),
            int(1 if interleave else 0), int(off_val), int(offsets_mode), int(batch_size),
        )
        ok_l = _launch("rope_packed_f16", gx, vals, int(q.data_ptr()), torch)
        return (oq, ok) if ok_l else None
    except Exception as e:
        _note_exception("try_rope", e)
        return None


def try_apply_rope(q, k, indptr, offsets, rotary_dim=None, interleave=False, rope_scale=1.0, rope_theta=1e4):
    return _try_rope_common(q, k, indptr, offsets, rotary_dim, interleave, rope_scale, rope_theta, is_llama31=False)


def try_apply_llama31_rope(q, k, indptr, offsets, rotary_dim=None, interleave=False, rope_scale=8.0,
                           rope_theta=5e5, low_freq_factor=1.0, high_freq_factor=4.0, old_context_len=8192):
    return _try_rope_common(
        q, k, indptr, offsets, rotary_dim, interleave, rope_scale, rope_theta,
        is_llama31=True, low_freq_factor=low_freq_factor, high_freq_factor=high_freq_factor,
        old_context_len=old_context_len,
    )


def _get_cached_bt_indptr(torch_mod, dev, b: int, max_cols: int):
    key = (str(dev), int(b), int(max_cols))
    hit = _BT_INDPTR_CACHE.get(key)
    if hit is not None:
        return hit
    with _LOCK:
        hit = _BT_INDPTR_CACHE.get(key)
        if hit is not None:
            return hit
        t = torch_mod.arange(0, (b + 1) * max_cols, max_cols, dtype=torch_mod.int32, device=dev).contiguous()
        if len(_BT_INDPTR_CACHE) >= 32:
            _BT_INDPTR_CACHE.clear()
        _BT_INDPTR_CACHE[key] = t
        return t


def try_flash_attn_kvcache_paged(q_eff, k_cache, v_cache, block_table, seq_lens_gpu, page_size: int, scale=None):
    """Single-launch zero-host-sync paged decode for FA flash_attn_with_kvcache (sq=1, NHD cache).

    block_table: [B, max_pages] logical->physical page ids (row-major). seq_lens_gpu: int32 [B] on GPU
    (already including any newly written k/v tokens). Returns [B, Hq, D] tensor or None to fall back.
    """
    try:
        import torch
        if q_eff.dtype != torch.float16 or k_cache.dtype != torch.float16 or v_cache.dtype != torch.float16:
            return None
        if q_eff.requires_grad or k_cache.requires_grad or v_cache.requires_grad:
            return None
        if q_eff.ndim != 3 or k_cache.ndim != 4 or v_cache.ndim != 4 or k_cache.shape != v_cache.shape:
            return None
        if not (q_eff.is_contiguous() and k_cache.is_contiguous() and v_cache.is_contiguous()):
            return None
        b, hq, d = (int(v) for v in q_eff.shape)
        _, ps_k, hkv, d_k = (int(v) for v in k_cache.shape)
        ps = int(page_size)
        if b <= 0 or hq <= 0 or d not in (64, 128) or ps <= 0 or ps_k != ps or d_k != d or hkv <= 0 or (hq % hkv) != 0:
            return None
        if block_table.ndim != 2 or int(block_table.shape[0]) != b or int(block_table.shape[1]) <= 0:
            return None
        max_cols = int(block_table.shape[1])
        if seq_lens_gpu.ndim != 1 or int(seq_lens_gpu.numel()) != b:
            return None

        dev = q_eff.device
        if dev.type != "xpu":
            return None
        bt32 = block_table.to(device=dev, dtype=torch.int32, non_blocking=True).contiguous()
        seq32 = seq_lens_gpu if (seq_lens_gpu.dtype == torch.int32 and seq_lens_gpu.is_contiguous()) else seq_lens_gpu.to(device=dev, dtype=torch.int32).contiguous()
        indptr_const = _get_cached_bt_indptr(torch, dev, b, max_cols)
        scale_f = (d ** -0.5) if scale is None else float(scale)
        if scale_f <= 0.0 or scale_f != scale_f:
            return None

        out = torch.empty((b, hq, d), dtype=torch.float16, device=dev)
        if (q_eff.data_ptr() | k_cache.data_ptr() | v_cache.data_ptr() | out.data_ptr()) & 63:
            return None
        stem = "paged_decode_f16_d128" if d == 128 else "paged_decode_f16_d64"
        ok = _launch(stem, b * hq, (
            int(q_eff.data_ptr()), int(k_cache.data_ptr()), int(v_cache.data_ptr()), int(out.data_ptr()),
            int(seq32.data_ptr()), int(indptr_const.data_ptr()), int(bt32.data_ptr()),
            int(ps), int(0), int(hq), int(hkv), float(scale_f),
        ), int(q_eff.data_ptr()), torch)
        return out if ok else None
    except Exception as e:
        _note_exception("try_flash_attn_kvcache_paged", e)
        return None


def try_kv_append_paged(k_cache, v_cache, k_new, v_new, block_table, seq_lens_gpu, sk_new: int):
    """Single-launch paged KV append into NHD [num_pages, page_size, H_kv, D] caches.

    Writes k_new/v_new at positions cache_seqlens[b] + [0, sk_new) via block_table and returns
    an int32 [B] tensor holding cache_seqlens[b] + sk_new on device (zero host sync). Returns None
    on guard/launch failure; the write itself is idempotent so fallback is always safe.
    """
    try:
        import torch
        if k_cache.dtype != torch.float16 or v_cache.dtype != torch.float16:
            return None
        if (k_cache.requires_grad or v_cache.requires_grad or k_new.requires_grad or v_new.requires_grad):
            return None
        if k_cache.ndim != 4 or v_cache.shape != k_cache.shape or v_cache.dtype != torch.float16:
            return None
        if k_new.ndim != 4 or v_new.ndim != 4 or v_new.shape != k_new.shape:
            return None
        ps = int(k_cache.shape[1])
        npg = int(k_cache.shape[0])
        _, ps_n, hkv, d = (int(v) for v in k_cache.shape)
        b = int(k_new.shape[0])
        if ps <= 0 or npg <= 0 or ps_n != ps or d <= 0 or hkv <= 0 or b <= 0:
            return None
        if int(k_new.shape[1]) != int(sk_new) or sk_new <= 0 or int(k_new.shape[2]) != hkv or int(k_new.shape[3]) != d:
            return None
        if block_table.ndim != 2 or int(block_table.shape[0]) != b:
            return None
        if block_table.dtype not in (torch.int32, torch.int64):
            return None
        if seq_lens_gpu.ndim != 1 or int(seq_lens_gpu.numel()) != b or seq_lens_gpu.dtype not in (torch.int32, torch.int64):
            return None
        dev = k_cache.device
        if dev.type != "xpu" or v_cache.device != dev or k_new.device != dev or v_new.device != dev:
            return None
        if block_table.device != dev or seq_lens_gpu.device != dev:
            return None
        strides = tuple(int(s) for s in k_cache.stride())
        if v_cache.stride() != k_cache.stride() or any(s < 0 or s >= (1 << 31) for s in strides):
            return None
        if int(block_table.stride(1)) != 1:
            return None
        bt_s0 = int(block_table.stride(0))
        bt_cols = int(block_table.shape[1])
        if bt_s0 < 0 or bt_s0 >= (1 << 31) or bt_cols <= 0 or bt_cols >= (1 << 31):
            return None
        seq_c = seq_lens_gpu.contiguous()
        seq_s0 = int(seq_c.stride(0))
        if seq_s0 < 0 or seq_s0 >= (1 << 31):
            return None
        k_src = k_new if k_new.dtype == torch.float16 and k_new.is_contiguous() else k_new.to(torch.float16).contiguous()
        v_src = v_new if v_new.dtype == torch.float16 and v_new.is_contiguous() else v_new.to(torch.float16).contiguous()
        seq_after = torch.empty((b,), dtype=torch.int32, device=dev)
        ok = _launch("kv_append_paged_f16", b * int(sk_new) * hkv, (
            int(k_cache.data_ptr()), int(v_cache.data_ptr()), int(k_src.data_ptr()), int(v_src.data_ptr()),
            int(block_table.data_ptr()), int(seq_c.data_ptr()), int(seq_after.data_ptr()),
            int(ps), int(hkv), int(d), int(sk_new),
            strides[0], strides[1], strides[2], strides[3],
            bt_s0, seq_s0, bt_cols, npg,
            1 if block_table.dtype == torch.int64 else 0,
            1 if seq_c.dtype == torch.int64 else 0,
        ), int(k_cache.data_ptr()), torch)
        return seq_after if ok else None
    except Exception as e:
        _note_exception("try_kv_append_paged", e)
        return None


def try_swiglu(input_t, out=None):
    """Whitelisted SwiGLU for FP16 (via try_silu_and_mul) and BF16 (swiglu_bf16_opt stem).

    Input last dimension is 2*cols (gate first, value second). BF16 requires cols % 8 == 0,
    16-byte aligned input/output pointers and measured envelope _swiglu_bf16_opt_preferred.
    Returns `out` tensor or None on guard miss / non-whitelist / failed launch (caller owns
    PyTorch fallback). Env switches (read once per process): CUDA_A770_ESIMD_SWIGLU_OPT=0
    disables BF16 opt stem; FP16 behavior matches try_silu_and_mul.
    """
    try:
        import torch
        if input_t.dtype == torch.float16:
            return try_silu_and_mul(input_t, out)
        if not _ESIMD_SWIGLU_OPT_ENABLED or input_t.dtype != torch.bfloat16:
            return None
        if input_t.ndim < 1 or not input_t.is_contiguous() or input_t.requires_grad:
            return None
        if input_t.device.type != "xpu" or input_t.shape[-1] % 2 != 0:
            return None
        cols = int(input_t.shape[-1]) // 2
        rows = int(input_t.numel()) // int(input_t.shape[-1]) if input_t.shape[-1] else 0
        if cols <= 0 or rows <= 0 or int(input_t.numel()) != rows * 2 * cols:
            return None
        if not _swiglu_bf16_opt_preferred(rows, cols):
            return None
        out_shape = tuple(input_t.shape[:-1]) + (cols,)
        if out is None:
            out_t = torch.empty(out_shape, dtype=torch.bfloat16, device=input_t.device)
        else:
            if out.dtype != torch.bfloat16 or tuple(out.shape) != out_shape or not out.is_contiguous() or out.device != input_t.device:
                return None
            out_t = out
        xp, op = int(input_t.data_ptr()), int(out_t.data_ptr())
        if (xp | op) & 15:
            return None
        gx = rows * ((cols + 511) // 512)
        ok = _launch("swiglu_bf16_opt", gx, (xp, op, cols, rows), xp, torch)
        return out_t if ok else None
    except Exception as e:
        _note_exception("try_swiglu", e)
        return None


def try_row_absmax_f16(input_t, out=None):
    """Whitelisted last-dim row absmax FP16 -> FP32 [..., ] via row_absmax_f16_opt.

    No divisibility constraint on cols (2-byte input alignment / 4-byte output alignment only).
    Requires 1 <= rows <= 1024 and 1 <= cols <= 8192 and contiguous inference tensor on XPU.
    Set CUDA_A770_ESIMD_ROW_ABSMAX=0 to disable.
    """
    try:
        import torch
        if not _ESIMD_ROW_ABSMAX_ENABLED or input_t.dtype != torch.float16:
            return None
        if input_t.ndim < 1 or not input_t.is_contiguous() or input_t.requires_grad or input_t.device.type != "xpu":
            return None
        cols = int(input_t.shape[-1])
        if cols <= 0:
            return None
        rows = int(input_t.numel()) // cols
        if rows <= 0 or not _row_absmax_f16_preferred(rows, cols):
            return None
        out_shape = tuple(input_t.shape[:-1])
        if out is None:
            out_t = torch.empty(out_shape, dtype=torch.float32, device=input_t.device)
        else:
            if out.dtype != torch.float32 or tuple(out.shape) != out_shape or not out.is_contiguous() or out.device != input_t.device:
                return None
            out_t = out
        xp, op = int(input_t.data_ptr()), int(out_t.data_ptr())
        if (op & 3) != 0:
            return None
        gx = (rows + 31) // 32
        ok = _launch("row_absmax_f16_opt", gx, (xp, op, cols, rows), xp, torch)
        return out_t if ok else None
    except Exception as e:
        _note_exception("try_row_absmax_f16", e)
        return None


def try_mm_skinny_f16(a, b, out=None):
    """Whitelisted skinny DPAS C = A @ B (row-major A [M,K], B [K,N]) for M in {1,4,16,32}.

    Restricted to measured winning envelope N in [64,1024], K in [256,2048] (both %16==0)
    where gemm_skinny_f16_opt beats torch.mm for all four M values (interior min 1.426x).
    Returns FP16 `out` or None on miss/failure. Set CUDA_A770_ESIMD_SKINNY_GEMM=0 to disable.

    Opt-in helper only (never called by default shims). Layer honesty: pure kernel GPU
    time in L0 command-list replay is ~19-21 us at small tiles and tight pre-packed loops
    beat torch.mm, but per-call Python wrapper + allocation in eager calls (~120-135 us
    pipelined) is at parity/slower than C++ torch.mm (~117-121 us). Best used inside L0
    command-list replay chains or repeated static-buffer loops; pass `out=` to avoid
    per-call output allocation.
    """
    try:
        import torch
        if not _ESIMD_SKINNY_GEMM_ENABLED:
            return None
        if a.dtype != torch.float16 or b.dtype != torch.float16 or a.ndim != 2 or b.ndim != 2:
            return None
        if a.requires_grad or b.requires_grad or not a.is_contiguous() or not b.is_contiguous():
            return None
        if a.device.type != "xpu" or b.device != a.device:
            return None
        m, k = int(a.shape[0]), int(a.shape[1])
        if int(b.shape[0]) != k:
            return None
        n = int(b.shape[1])
        g = _mm_skinny_f16_grid(m, n, k)
        if g is None:
            return None
        gx = g[0]
        if out is None:
            out_t = torch.empty((m, n), dtype=torch.float16, device=a.device)
        else:
            if out.dtype != torch.float16 or tuple(out.shape) != (m, n) or not out.is_contiguous() or out.device != a.device:
                return None
            out_t = out
        ap, bp, cp = int(a.data_ptr()), int(b.data_ptr()), int(out_t.data_ptr())
        if (ap | bp | cp) == 0:
            return None
        ok = _launch("gemm_skinny_f16_opt", gx, (ap, bp, cp, m, n, k), ap, torch)
        return out_t if ok else None
    except Exception as e:
        _note_exception("try_mm_skinny_f16", e)
        return None


def try_int8_gemv_i32(weight_i8, x_i8, out=None):
    """Whitelisted exact signed INT8 dot GEMV y = w[m,:] . x[:] into int32 via DP4A stem.

    Requires w [M, K] and x [K] contiguous int8 on same XPU device, out int32 [M] 4-byte
    aligned, and 1 <= M <= 4096, 1 <= K <= 16384 (measured winning & overflow-safe envelope).
    Results are exact integers (verified by torch.equal against int64 CPU reference).
    Returns `out` or None. Set CUDA_A770_ESIMD_INT8_GEMV=0 to disable.
    """
    try:
        import torch
        if not _ESIMD_INT8_GEMV_ENABLED:
            return None
        if weight_i8.dtype != torch.int8 or x_i8.dtype != torch.int8:
            return None
        if weight_i8.ndim != 2 or x_i8.ndim != 1:
            return None
        if not weight_i8.is_contiguous() or not x_i8.is_contiguous():
            return None
        if weight_i8.device.type != "xpu" or x_i8.device != weight_i8.device:
            return None
        m, k = int(weight_i8.shape[0]), int(weight_i8.shape[1])
        if int(x_i8.shape[0]) != k or not _int8_gemv_i32_preferred(m, k):
            return None
        if out is None:
            out_t = torch.empty((m,), dtype=torch.int32, device=weight_i8.device)
        else:
            if out.dtype != torch.int32 or tuple(out.shape) != (m,) or not out.is_contiguous() or out.device != weight_i8.device:
                return None
            out_t = out
        wp, xp, yp = int(weight_i8.data_ptr()), int(x_i8.data_ptr()), int(out_t.data_ptr())
        if (yp & 3) != 0 or wp == 0 or xp == 0:
            return None
        gx = (m + 7) // 8
        ok = _launch("int8_dot_gemv_i32_opt", gx, (wp, xp, yp, m, k), wp, torch)
        return out_t if ok else None
    except Exception as e:
        _note_exception("try_int8_gemv_i32", e)
        return None

def try_kv_append_and_paged_decode(q_eff, k_cache, v_cache, k_new, v_new, block_table, seq_lens_in, page_size, scale=None):
    """Combined opt-in 2-node chain: paged KV append (int32 inputs) then NHD paged decode.

    Used by flash_attn_shim.flash_attn_with_kvcache fast path. Returns (out [B,Hq,D] fp16,
    seq_after int32 [B]) or None on guard/envelope miss (caller runs legacy path).
    `out` is freshly allocated per call; `seq_after` is stream-isolated internal scratch
    owned by DecodeChainExecutor. KV append writes are idempotent so direct/legacy fallback
    tiers safely overwrite identical results.
    """
    try:
        import torch
        if _DECODE_FAST_PATH_MODE == "off" or not _native_launch_allowed():
            return None
        if q_eff.dtype != torch.float16 or k_cache.dtype != torch.float16 or v_cache.dtype != torch.float16:
            return None
        if k_new.dtype != torch.float16 or v_new.dtype != torch.float16:
            return None
        if q_eff.requires_grad or k_cache.requires_grad or v_cache.requires_grad or k_new.requires_grad or v_new.requires_grad:
            return None
        if q_eff.ndim != 3 or k_cache.ndim != 4 or v_cache.shape != k_cache.shape or k_new.ndim != 4 or v_new.shape != k_new.shape:
            return None
        if not (q_eff.is_contiguous() and k_cache.is_contiguous() and v_cache.is_contiguous() and k_new.is_contiguous() and v_new.is_contiguous()):
            return None
        if block_table.dtype != torch.int32 or seq_lens_in.dtype != torch.int32:
            return None
        if block_table.ndim != 2 or not block_table.is_contiguous() or seq_lens_in.ndim != 1 or not seq_lens_in.is_contiguous():
            return None

        b, hq, d = (int(v) for v in q_eff.shape)
        _, ps_k, hkv, d_k = (int(v) for v in k_cache.shape)
        ps = int(page_size)
        if b <= 0 or hq <= 0 or d not in (64, 128) or ps <= 0 or ps_k != ps or d_k != d or hkv <= 0 or (hq % hkv) != 0:
            return None
        if int(k_new.shape[0]) != b or int(k_new.shape[2]) != hkv or int(k_new.shape[3]) != d:
            return None
        sk_new = int(k_new.shape[1])
        if sk_new <= 0 or int(block_table.shape[0]) != b or int(block_table.shape[1]) <= 0 or int(seq_lens_in.numel()) != b:
            return None
        dev = q_eff.device
        if dev.type != "xpu" or v_cache.device != dev or k_new.device != dev or v_new.device != dev:
            return None
        if block_table.device != dev or seq_lens_in.device != dev:
            return None
        strides = tuple(int(s) for s in k_cache.stride())
        if v_cache.stride() != k_cache.stride() or any(s < 0 or s >= (1 << 31) for s in strides):
            return None
        if int(block_table.stride(1)) != 1:
            return None
        bt_s0 = int(block_table.stride(0))
        bt_cols = int(block_table.shape[1])
        seq_s0 = int(seq_lens_in.stride(0))
        if bt_s0 < 0 or bt_s0 >= (1 << 31) or bt_cols >= (1 << 31) or seq_s0 < 0 or seq_s0 >= (1 << 31):
            return None
        scale_f = (d ** -0.5) if scale is None else float(scale)
        if scale_f <= 0.0 or not math.isfinite(scale_f):
            return None
        if (int(q_eff.data_ptr()) | int(k_cache.data_ptr()) | int(v_cache.data_ptr())) & 63:
            return None

        dr = _decode_replay_module()
        _sm = sys.modules.get(__name__)
        if dr is None or _sm is None:
            return None
        ex = dr.get_executor(_sm)
        npg = int(k_cache.shape[0])
        gx_kv = b * sk_new * hkv
        gx_pd = b * hq
        stem = "paged_decode_f16_d128" if d == 128 else "paged_decode_f16_d64"
        qptr_now = int(torch.xpu.current_stream().sycl_queue)
        dev_idx = int(dev.index if dev.index is not None else torch.xpu.current_device())
        _is_imm = True
        rt = _rt()
        if rt is not None:
            try:
                _q_tmp, _ctx_tmp, _nat_tmp, is_imm_val = rt._stream_info(torch)
                _is_imm = bool(is_imm_val)
            except Exception:
                _is_imm = True
        gkey = ("kv_pd_fa", int(dev_idx), qptr_now, int(b), int(hq), int(hkv), int(d), int(ps), int(sk_new), int(bt_cols), float(scale_f))
        seq_after = ex.get_scratch(gkey, "seq_after", (b,), torch.int32, dev)
        out = torch.empty((b, hq, d), dtype=torch.float16, device=dev)
        indptr_const = _get_cached_bt_indptr(torch, dev, b, bt_cols)

        vals_kv_t = (
            k_cache, v_cache, k_new, v_new, block_table, seq_lens_in, seq_after,
            int(ps), int(hkv), int(d), int(sk_new),
            strides[0], strides[1], strides[2], strides[3],
            bt_s0, seq_s0, bt_cols, npg,
            0, 0,
        )
        vals_pd_t = (
            q_eff, k_cache, v_cache, out, seq_after, indptr_const, block_table,
            int(ps), int(0), int(hq), int(hkv), float(scale_f),
        )
        if len(vals_kv_t) != len(_KERNEL_SPECS["kv_append_paged_f16"].sig):
            return None
        if len(vals_pd_t) != len(_KERNEL_SPECS[stem].sig):
            return None

        vals_kv_i = _vals_int_ptrs(vals_kv_t, torch)
        vals_pd_i = _vals_int_ptrs(vals_pd_t, torch)
        nodes_i = [("kv_append_paged_f16", gx_kv, vals_kv_i), (stem, gx_pd, vals_pd_i)]

        def _fb_kv_pd():
            ok1 = _launch("kv_append_paged_f16", gx_kv, vals_kv_i, int(k_cache.data_ptr()), torch)
            if not ok1:
                return False
            return bool(_launch(stem, gx_pd, vals_pd_i, int(q_eff.data_ptr()), torch))

        ok_fast = ex.execute(
            gkey,
            nodes=nodes_i,
            scratch_tensors=(seq_after,),
            mode=_DECODE_FAST_PATH_MODE,
            is_immediate_stream=_is_imm,
            device_index=int(dev_idx),
            fallback_fn=_fb_kv_pd,
        )
        if not ok_fast:
            return None
        return out, seq_after
    except Exception as e:
        _note_exception("try_kv_append_and_paged_decode", e)
        return None



def try_gdn_prep_bthd_f32(q, k, v, g, beta, scale=None, use_qk_l2norm_in_kernel=False, head_first=False):
    """Single-launch GDN fused prep producing five contiguous FP32 head-first buffers.

    Whitelist: all 5 inputs FP32 on the same XPU device, contiguous, non-grad, non-neg/conj views;
    K,V in [1,64], H_v % H_q == 0, H_v % H_g == 0, T >= 1; g/beta 3D or 4D with trailing singleton 1.
    Reads inputs zero-copy in either BTHD (head_first=False) or BHTD (head_first=True) via flags bit1.
    Returns (qh, kh, vh, gh, bh) or None on any guard/launch miss. Expected guard misses never touch
    _STAT["internal_exceptions"]; dynamic module globals _ESIMD_GDN_ENABLED and _ESIMD_GDN_PREP_ENABLED
    are read at call time so patch.object switches take effect immediately.
    """
    try:
        if not _is_enabled() or not _ESIMD_GDN_ENABLED or not _ESIMD_GDN_PREP_ENABLED:
            return None
        import math
        import torch
        if not all(isinstance(t, torch.Tensor) for t in (q, k, v, g, beta)):
            return None
        if g.ndim == 4 and g.shape[-1] == 1:
            g = g.squeeze(-1)
        if beta.ndim == 4 and beta.shape[-1] == 1:
            beta = beta.squeeze(-1)
        for t in (q, k, v, g, beta):
            if t.dtype != torch.float32 or t.device.type != "xpu" or t.requires_grad:
                return None
            if t.is_neg() or t.is_conj():
                return None
        if q.ndim != 4 or k.ndim != 4 or v.ndim != 4 or g.ndim != 3 or beta.ndim != 3:
            return None
        if q.shape != k.shape or g.shape != beta.shape:
            return None
        if not (q.is_contiguous() and k.is_contiguous() and v.is_contiguous() and g.is_contiguous() and beta.is_contiguous()):
            return None
        if q.device != k.device or v.device != q.device or g.device != q.device or beta.device != q.device:
            return None

        bsz = int(q.shape[0])
        tdim = int(q.shape[2] if head_first else q.shape[1])
        hq = int(q.shape[1] if head_first else q.shape[2])
        kdim = int(q.shape[-1])
        bv = int(v.shape[0])
        hv = int(v.shape[1] if head_first else v.shape[2])
        tv = int(v.shape[2] if head_first else v.shape[1])
        vdim = int(v.shape[-1])
        bg = int(g.shape[0])
        tg = int(g.shape[2] if head_first else g.shape[1])
        hg = int(g.shape[1] if head_first else g.shape[2])

        if bsz < 1 or tdim < 1 or hq < 1 or hv < 1 or hg < 1:
            return None
        if bv != bsz or tv != tdim or bg != bsz or tg != tdim:
            return None
        if kdim < 1 or kdim > 64 or vdim < 1 or vdim > 64:
            return None
        if hv % hq != 0 or hv % hg != 0:
            return None

        if scale is None:
            sc = float(kdim) ** -0.5
        elif isinstance(scale, (int, float)) and not isinstance(scale, bool):
            sc = float(scale)
        else:
            return None
        if not math.isfinite(sc):
            return None

        flags = (1 if use_qk_l2norm_in_kernel else 0) | (2 if head_first else 0)
        gx = bsz * hv * tdim
        if gx <= 0:
            return None
    except (IndexError, TypeError, ValueError, ZeroDivisionError, OverflowError, AttributeError):
        return None
    except Exception as e:
        _note_exception("try_gdn_prep_bthd_f32_guard", e)
        return None

    try:
        qh = torch.empty((bsz, hv, tdim, kdim), dtype=torch.float32, device=q.device)
        kh = torch.empty((bsz, hv, tdim, kdim), dtype=torch.float32, device=q.device)
        vh = torch.empty((bsz, hv, tdim, vdim), dtype=torch.float32, device=q.device)
        gh = torch.empty((bsz, hv, tdim), dtype=torch.float32, device=q.device)
        bh = torch.empty((bsz, hv, tdim), dtype=torch.float32, device=q.device)
    except Exception:
        return None

    in_ptrs = tuple(int(t.data_ptr()) for t in (q, k, v, g, beta))
    out_ptrs = tuple(int(o.data_ptr()) for o in (qh, kh, vh, gh, bh))
    if len(set(in_ptrs + out_ptrs)) != 10 or any((p & 3) for p in in_ptrs + out_ptrs):
        return None

    vals = in_ptrs + out_ptrs + (bsz, tdim, hq, hv, hg, kdim, vdim, float(sc), int(flags))
    sig = _KERNEL_SPECS["gdn_prep_bthd_f32"].sig
    if len(vals) != len(sig) or len(vals) != 19:
        return None
    ok = _launch("gdn_prep_bthd_f32", gx, vals, vals[0], torch)
    if not ok:
        return None
    return (qh, kh, vh, gh, bh)


def try_gdn_recurrent_f32(qh, kh, vh, gh, bh, initial_state=None, output_final_state=False):
    """Single-launch FP32 recurrent gated delta rule (head-first tensors, K_dim/V_dim in [1, 64]).

    Inputs match _recurrent_gdr_single post-prep layout:
      qh, kh: contiguous FP32 [B, H, T, K_dim] (already scaled by caller), vh: [B, H, T, V_dim],
      gh, bh: contiguous FP32 [B, H, T], initial_state (optional) contiguous FP32 [B, H, K_dim, V_dim].
    Returns (out FP32 [B, H, T, V_dim], final_state FP32 [B, H, K_dim, V_dim] or None) or None on
    guard/launch miss. Never accepts requires_grad tensors (caller keeps torch autograd path).
    Native launch geometry: bx=64, gx=B*H. Kernel stem gdn_recurrent_f32 (sig 12 args:
    q, k, v, g, beta, h0, out, h_final, T, K_dim, V_dim, flags).
    """
    try:
        import torch
        if not _ESIMD_GDN_ENABLED or not _is_enabled():
            return None
        for t in (qh, kh, vh, gh, bh):
            if t.dtype != torch.float32 or t.device.type != "xpu" or t.requires_grad or not t.is_contiguous():
                return None
        if qh.ndim != 4 or kh.shape != qh.shape or vh.ndim != 4 or gh.ndim != 3 or bh.shape != gh.shape:
            return None
        bsz, nheads, seqlen, kdim = (int(x) for x in qh.shape)
        vdim = int(vh.shape[-1])
        if vh.shape != (bsz, nheads, seqlen, vdim) or gh.shape != (bsz, nheads, seqlen):
            return None
        if bsz < 1 or nheads < 1 or seqlen < 1 or not (1 <= kdim <= 64) or not (1 <= vdim <= 64):
            return None
        dev = qh.device
        if kh.device != dev or vh.device != dev or gh.device != dev or bh.device != dev:
            return None

        load_h0 = initial_state is not None
        if load_h0:
            if initial_state.dtype != torch.float32 or initial_state.device != dev or initial_state.requires_grad:
                return None
            if tuple(initial_state.shape) != (bsz, nheads, kdim, vdim) or not initial_state.is_contiguous():
                return None
        store_hf = bool(output_final_state)

        out = torch.empty((bsz, nheads, seqlen, vdim), dtype=torch.float32, device=dev)
        h_final = torch.empty((bsz, nheads, kdim, vdim), dtype=torch.float32, device=dev) if store_hf else out
        h0_t = initial_state if load_h0 else qh
        flags = (1 if load_h0 else 0) | (2 if store_hf else 0)

        vals = (
            int(qh.data_ptr()), int(kh.data_ptr()), int(vh.data_ptr()),
            int(gh.data_ptr()), int(bh.data_ptr()), int(h0_t.data_ptr()),
            int(out.data_ptr()), int(h_final.data_ptr()),
            int(seqlen), int(kdim), int(vdim), int(flags),
        )
        sig = _KERNEL_SPECS["gdn_recurrent_f32"].sig
        if len(vals) != len(sig) or len(sig) != 12:
            return None
        if (vals[0] | vals[1] | vals[2] | vals[6]) & 3:
            return None
        gx = int(bsz) * int(nheads)
        ok = _launch("gdn_recurrent_f32", gx, vals, vals[0], torch)
        if not ok:
            return None
        return out, (h_final if store_hf else None)
    except Exception as e:
        _note_exception("try_gdn_recurrent_f32", e)
        return None

