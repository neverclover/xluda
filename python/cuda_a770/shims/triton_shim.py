"""Triton compatibility adapter for Intel Arc A770 PyTorch XPU.

Two modes:
1. If real ``triton`` (e.g. ``pytorch-triton-xpu``) is installed in the environment,
   wraps ``triton.runtime.driver`` and device selection so CUDA-written
   ``@triton.jit`` kernels target the active XPU device cleanly.
2. If ``triton`` is NOT installed (for example on Python 3.13 Windows builds
   where ``pytorch-triton-xpu`` wheels are absent), provides a minimal safe
   module shim so imports succeed, plus fast vectorized PyTorch XPU helpers
   such as ``int8_rowwise_quantize_xpu``.
"""

from __future__ import annotations

import glob
import pathlib
import importlib.util
import os
import shutil
import types
from typing import Any, Callable, Optional, Tuple

import torch

IS_REAL_TRITON = False
__version__ = "3.2.0-a770-shim"


def _real_triton_spec():
    spec = importlib.util.find_spec("triton")
    if spec is None:
        return None
    if getattr(spec, "origin", None) in (None, "cuda_a770_triton_shim"):
        return None
    return spec


def int8_rowwise_quantize_xpu(
    x: torch.Tensor,
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fast vectorized PyTorch XPU replacement for Triton rowwise INT8 quantization.

    Useful for INT4/INT8 quantized diffusion & LLM paths (e.g. ComfyUI-INT4-Fast-main)
    on Python 3.13 environments without ``pytorch-triton-xpu``.

    Returns:
        (q, scales):
            - ``q``: ``torch.int8`` tensor with same shape as ``x``
            - ``scales``: ``torch.float32`` tensor with shape ``x.shape[:-1] + (1,)``
    """
    x_f = x.float() if x.dtype not in (torch.float16, torch.bfloat16, torch.float32) else x
    abs_max = x_f.abs().amax(dim=-1, keepdim=True).float()
    scales = (abs_max / 127.0).clamp_(min=eps)
    q = torch.round(x_f.float() / scales).clamp_(-127.0, 127.0).to(torch.int8)
    return q, scales


def int8_rowwise_dequantize_xpu(
    q: torch.Tensor,
    scales: torch.Tensor,
    dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """Inverse of :func:`int8_rowwise_quantize_xpu`."""
    return (q.float() * scales.float()).to(dtype)


def run_triton_or_xpu(
    triton_fn: Optional[Callable[..., Any]],
    xpu_fallback_fn: Callable[..., Any],
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Execute ``triton_fn`` if real Triton XPU is active, else ``xpu_fallback_fn``."""
    if IS_REAL_TRITON and triton_fn is not None:
        return triton_fn(*args, **kwargs)
    return xpu_fallback_fn(*args, **kwargs)


_SAVED_TRITON_STATE: dict[str, Any] = {}
_ENV_KEYS_MANAGED = ("CC", "CXX", "LIB", "INCLUDE", "PATH", "ONEAPI_ROOT", "TRITON_CACHE_DIR")


def _save_env(key: str) -> None:
    if key not in _SAVED_TRITON_STATE:
        _SAVED_TRITON_STATE[key] = os.environ.get(key)


def _set_env(key: str, value: Optional[str]) -> None:
    _save_env(key)
    if value is None:
        os.environ.pop(key, None)
    else:
        os.environ[key] = value


def _find_msvc_cl_exe() -> Optional[str]:
    """Return MSVC cl.EXE path with uppercase ``.EXE`` suffix.

    ``pytorch-triton-xpu`` 3.4's ``triton/runtime/build.py`` checks
    ``"cl.EXE" in cc`` case-sensitively; lowercase ``cl.exe`` causes GCC flags
    like ``-shared`` / ``-Wno-psabi`` to be passed to MSVC.
    """
    candidates: list[str] = []
    which_cl = shutil.which("cl")
    if which_cl:
        candidates.append(which_cl)
    matches = sorted(
        glob.glob(r"C:\Program Files (x86)\Microsoft Visual Studio\*\*\VC\Tools\MSVC\*\bin\Hostx64\x64\cl.exe"),
        reverse=True,
    )
    candidates.extend(matches)
    if not candidates:
        return None
    cl_path = candidates[0]
    if cl_path.lower().endswith(".exe") and not cl_path.endswith(".EXE"):
        cl_path = cl_path[:-4] + ".EXE"
    return cl_path


def _find_msvc_sdk_dirs(cl_path: str) -> Tuple[list[str], list[str]]:
    inc_dirs: list[str] = []
    lib_dirs: list[str] = []
    msvc_root = os.path.abspath(os.path.join(os.path.dirname(cl_path), "..", "..", ".."))
    m_inc = os.path.join(msvc_root, "include")
    m_lib = os.path.join(msvc_root, "lib", "x64")
    if os.path.isdir(m_inc):
        inc_dirs.append(m_inc)
    if os.path.isdir(m_lib):
        lib_dirs.append(m_lib)
    kits_inc = sorted(glob.glob(r"C:\Program Files (x86)\Windows Kits\10\Include\*"), reverse=True)
    kits_lib = sorted(glob.glob(r"C:\Program Files (x86)\Windows Kits\10\Lib\*"), reverse=True)
    if kits_inc:
        for sub in ("ucrt", "shared", "um"):
            p = os.path.join(kits_inc[0], sub)
            if os.path.isdir(p):
                inc_dirs.append(p)
    if kits_lib:
        for sub in ("ucrt", "um"):
            p = os.path.join(kits_lib[0], sub, "x64")
            if os.path.isdir(p):
                lib_dirs.append(p)
    return inc_dirs, lib_dirs


def _has_intel_sycl_rt_sycl8() -> bool:
    try:
        import importlib.metadata as _md

        files = _md.files("intel-sycl-rt") or []
        has_lib = any(f.name == "sycl8.lib" for f in files)
        has_hdr = any(f.name == "sycl.hpp" for f in files)
        return has_lib and has_hdr
    except Exception:
        return False


def _configure_windows_triton_env(is_real_triton: bool) -> None:
    """Configure Windows compiler/SYCL env so pytorch-triton-xpu matches torch's sycl8.dll.

    All mutations are recorded in ``_SAVED_TRITON_STATE`` for exact restore by
    :func:`restore_triton_env`.
    """
    if os.name != "nt":
        return

    # Align compiler/SYCL runtime when intel-sycl-rt (matching torch+xpu's sycl8.dll)
    # is available so oneAPI 2026.1 (sycl9) / 2025.3 headers don't cause WinError 1114.
    if is_real_triton and _has_intel_sycl_rt_sycl8():
        cur_path = os.environ.get("PATH", "")
        parts = cur_path.split(";") if cur_path else []
        filtered = [p for p in parts if "oneapi\\compiler" not in p.lower()]
        if len(filtered) != len(parts):
            _set_env("PATH", ";".join(filtered))

        if "ONEAPI_ROOT" in os.environ:
            _set_env("ONEAPI_ROOT", None)

        cl_exe = _find_msvc_cl_exe()
        if cl_exe:
            _set_env("CC", cl_exe)
            _set_env("CXX", cl_exe)
            inc_dirs, lib_dirs = _find_msvc_sdk_dirs(cl_exe)
            if inc_dirs:
                cur_inc = os.environ.get("INCLUDE", "")
                inc_items = [x for x in cur_inc.split(";") if x]
                for d in inc_dirs:
                    if d.lower() not in {x.lower() for x in inc_items}:
                        inc_items.append(d)
                _set_env("INCLUDE", ";".join(inc_items))
            if lib_dirs:
                cur_lib = os.environ.get("LIB", "")
                # Drop mismatched oneAPI compiler\2025.3\lib / latest\lib when using intel-sycl-rt
                lib_items = [x for x in cur_lib.split(";") if x and "oneapi\\compiler" not in x.lower()]
                for d in lib_dirs:
                    if d.lower() not in {x.lower() for x in lib_items}:
                        lib_items.append(d)
                _set_env("LIB", ";".join(lib_items))

        # Level Zero SDK (ze_api.h + ze_loader.lib) is not inside the sycl8 wheel and lives in its own
        # Program Files\LevelZeroSDK root (pure L0 headers/import-lib, independent of sycl9 vs sycl8 runtime).
        # Without these, triton-xpu native extensions including sycl_functions.h fail cl C1083 / LNK1181.
        l0_inc = ""
        l0_lib = ""
        env_l0 = os.environ.get("LEVEL_ZERO_SDK_ROOT")
        cand_roots = []
        if env_l0:
            cand_roots.append(pathlib.Path(env_l0))
        cand_roots.extend(sorted((pathlib.Path(p) for p in glob.glob(r"C:\Program Files\LevelZeroSDK\*")), reverse=True))
        for rdir in cand_roots:
            inc_p = rdir / "include"
            lib_p = rdir / "lib"
            if (inc_p / "level_zero" / "ze_api.h").is_file() and (lib_p / "ze_loader.lib").is_file():
                l0_inc = str(inc_p)
                l0_lib = str(lib_p)
                break
        if l0_inc:
            cur_inc = os.environ.get("INCLUDE", "")
            inc_items = [x for x in cur_inc.split(";") if x]
            if l0_inc.lower() not in {x.lower() for x in inc_items}:
                inc_items.append(l0_inc)
            _set_env("INCLUDE", ";".join(inc_items))
        if l0_lib:
            cur_lib = os.environ.get("LIB", "")
            lib_items = [x for x in cur_lib.split(";") if x]
            if l0_lib.lower() not in {x.lower() for x in lib_items}:
                lib_items.append(l0_lib)
            _set_env("LIB", ";".join(lib_items))

        # Use an isolated cache dir when TRITON_CACHE_DIR is unset so any stale
        # WinError-1114 spirv_utils.pyd compiled with sycl9 headers is never reused.
        if not os.environ.get("TRITON_CACHE_DIR"):
            local_app = os.environ.get("LOCALAPPDATA")
            if local_app:
                iso_cache = os.path.join(local_app, "cuda-a770", "triton_cache")
                try:
                    os.makedirs(iso_cache, exist_ok=True)
                    _set_env("TRITON_CACHE_DIR", iso_cache)
                except OSError:
                    pass
        return

    # Fallback mode (e.g. shim without real triton or no intel-sycl-rt wheel)
    if not os.environ.get("CC"):
        cc = _find_msvc_cl_exe() or shutil.which("icx") or shutil.which("gcc")
        if not cc:
            icx_p = r"C:\Program Files (x86)\Intel\oneAPI\compiler\latest\bin\icx.exe"
            if os.path.exists(icx_p):
                cc = icx_p
        if cc:
            _set_env("CC", cc)
    sycl8_dir = r"C:\Program Files (x86)\Intel\oneAPI\compiler\2025.3\lib"
    if os.path.exists(os.path.join(sycl8_dir, "sycl8.lib")):
        cur_lib = os.environ.get("LIB", "")
        if sycl8_dir.lower() not in cur_lib.lower():
            _set_env("LIB", f"{sycl8_dir};{cur_lib}" if cur_lib else sycl8_dir)


def restore_triton_env() -> None:
    """Undo env and driver mutations made by patch_real_triton or shim builders."""
    for key in _ENV_KEYS_MANAGED:
        if key in _SAVED_TRITON_STATE:
            old = _SAVED_TRITON_STATE.pop(key)
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old
    drv_ref = _SAVED_TRITON_STATE.pop("driver_ref", None)
    if drv_ref is not None:
        old_active = _SAVED_TRITON_STATE.pop("driver_active", None)
        try:
            if hasattr(drv_ref, "set_active") and old_active is not None:
                drv_ref.set_active(old_active)
            elif old_active is not None:
                drv_ref.active = old_active
            if hasattr(drv_ref, "_cuda_a770_patched"):
                delattr(drv_ref, "_cuda_a770_patched")
        except Exception:
            pass
    at_ref = _SAVED_TRITON_STATE.pop("autotuner_cls", None)
    orig_prune = _SAVED_TRITON_STATE.pop("autotuner_prune_configs", None)
    if at_ref is not None and orig_prune is not None:
        try:
            at_ref.prune_configs = orig_prune
        except Exception:
            pass


def _install_a770_autotuner_clamp(mod: types.ModuleType) -> None:
    """Clamp oversized CUDA-tuned matmul Triton configs for Intel Arc A770's 256 KB PTSS limit.

    On DG2/A770, H100/Ada tile sizes like (128x256x64, num_stages=3/4) trigger
    IGC RetryManager (>100s compile) and fail with ZE_RESULT 0x70000004
    ("total scratch space exceeds HW supported limit: 314880 > 262144 bytes").
    Clamping oversized BLOCK_M/BLOCK_N/BLOCK_K tiles and num_stages lets real
    @triton.jit matmul kernels compile and execute cleanly on A770.
    """
    try:
        at_mod = getattr(getattr(mod, "runtime", None), "autotuner", None)
        if at_mod is None:
            import triton.runtime.autotuner as at_mod  # type: ignore
        at_cls = getattr(at_mod, "Autotuner", None)
        if at_cls is None or not hasattr(at_cls, "prune_configs"):
            return
        if "autotuner_cls" in _SAVED_TRITON_STATE:
            return
        orig_prune = at_cls.prune_configs
        config_cls = getattr(mod, "Config", None)

        def _a770_prune_configs(self: Any, *args: Any, **kwargs: Any) -> Any:
            cfgs = orig_prune(self, *args, **kwargs)
            if not cfgs or config_cls is None:
                return cfgs
            clamped = []
            seen: set[Any] = set()
            for c in cfgs:
                ckw = getattr(c, "kwargs", None)
                if (
                    isinstance(ckw, dict)
                    and "BLOCK_M" in ckw
                    and "BLOCK_N" in ckw
                    and "BLOCK_K" in ckw
                ):
                    bm = int(ckw["BLOCK_M"])
                    bn = int(ckw["BLOCK_N"])
                    bk = int(ckw["BLOCK_K"])
                    stages = int(getattr(c, "num_stages", 1) or 1)
                    warps = int(getattr(c, "num_warps", 4) or 4)
                    if bm * bn > 4096 or bk > 32 or stages > 2 or warps > 4:
                        new_kw = dict(ckw)
                        new_kw["BLOCK_M"] = min(bm, 64)
                        new_kw["BLOCK_N"] = min(bn, 32)
                        new_kw["BLOCK_K"] = min(bk, 32)
                        stages = min(stages, 1)
                        warps = min(warps, 4)
                        c = config_cls(new_kw, num_warps=warps, num_stages=stages)
                        ckw = c.kwargs
                    key = (tuple(sorted((k, repr(v)) for k, v in ckw.items())), int(getattr(c, "num_stages", 0) or 0), int(getattr(c, "num_warps", 0) or 0))
                    if key in seen:
                        continue
                    seen.add(key)
                clamped.append(c)
            return clamped if clamped else cfgs

        _SAVED_TRITON_STATE["autotuner_cls"] = at_cls
        _SAVED_TRITON_STATE["autotuner_prune_configs"] = orig_prune
        at_cls.prune_configs = _a770_prune_configs
    except Exception:
        pass


def patch_real_triton(mod: types.ModuleType) -> types.ModuleType:
    """Attach XPU device normalization hooks to a real ``pytorch-triton-xpu`` module."""
    global IS_REAL_TRITON, __version__
    IS_REAL_TRITON = True
    __version__ = getattr(mod, "__version__", __version__)

    try:
        runtime = getattr(mod, "runtime", None)
        driver = getattr(runtime, "driver", None) if runtime is not None else None
        if driver is not None and hasattr(driver, "active"):
            # Force Intel XPUDriver when both XPUDriver and CudaDriver (from our nvcuda.dll)
            # are detected simultaneously by pytorch-triton-xpu.
            try:
                from triton.backends.intel.driver import XPUDriver
                if "driver_ref" not in _SAVED_TRITON_STATE:
                    _SAVED_TRITON_STATE["driver_ref"] = driver
                    _SAVED_TRITON_STATE["driver_active"] = getattr(driver, "active", None)
                xpu_drv = XPUDriver()
                if hasattr(driver, "set_active"):
                    driver.set_active(xpu_drv)
                else:
                    driver.active = xpu_drv
            except Exception:
                pass
            setattr(driver, "_cuda_a770_patched", True)
    except Exception:
        pass

    _configure_windows_triton_env(is_real_triton=True)
    _install_a770_autotuner_clamp(mod)

    mod.int8_rowwise_quantize_xpu = int8_rowwise_quantize_xpu
    mod.int8_rowwise_dequantize_xpu = int8_rowwise_dequantize_xpu
    mod.run_triton_or_xpu = run_triton_or_xpu
    mod._cuda_a770_real_triton = True
    return mod


# ---------------------------------------------------------------------------
# Minimal shim classes when real triton is unavailable
# ---------------------------------------------------------------------------
class _ShimJitFunction:
    def __init__(self, fn: Callable[..., Any]):
        self.fn = fn
        self.__name__ = getattr(fn, "__name__", "triton_kernel")
        self.__doc__ = getattr(fn, "__doc__", None)

    def __getitem__(self, grid: Any):
        def _launcher(*args: Any, **kwargs: Any):
            raise RuntimeError(
                f"Triton kernel '{self.__name__}' cannot launch because pytorch-triton-xpu is not "
                "installed in this Python environment. Use a PyTorch XPU fallback "
                "(e.g. cuda_a770.shims.triton_shim.int8_rowwise_quantize_xpu or run_triton_or_xpu)."
            )

        return _launcher

    def __call__(self, *args: Any, **kwargs: Any):
        raise RuntimeError(
            f"Triton kernel '{self.__name__}' cannot execute because pytorch-triton-xpu is not installed."
        )


def _jit(fn: Optional[Callable[..., Any]] = None, **kwargs: Any):
    del kwargs
    if fn is not None:
        return _ShimJitFunction(fn)

    def _decorator(f: Callable[..., Any]) -> _ShimJitFunction:
        return _ShimJitFunction(f)

    return _decorator


def _autotune(configs: Any = None, key: Any = None, **kwargs: Any):
    del configs, key, kwargs
    return lambda fn: fn


def _heuristics(values: Any = None):
    del values
    return lambda fn: fn


def _cdiv(x: int, div: int) -> int:
    return (x + div - 1) // div


def _next_power_of_2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def build_triton_shim_module() -> types.ModuleType:
    """Build a safe minimal ``triton`` module shim when real Triton is absent."""
    mod = types.ModuleType("triton")
    mod.__version__ = __version__
    mod._cuda_a770_shim = True
    mod._cuda_a770_real_triton = False
    mod.jit = _jit
    mod.autotune = _autotune
    mod.heuristics = _heuristics
    mod.cdiv = _cdiv
    mod.next_power_of_2 = _next_power_of_2
    mod.Config = lambda kwargs=None, num_warps=4, num_stages=2, **extra: types.SimpleNamespace(
        kwargs=kwargs or {}, num_warps=num_warps, num_stages=num_stages, **extra
    )
    _configure_windows_triton_env(is_real_triton=False)

    mod.int8_rowwise_quantize_xpu = int8_rowwise_quantize_xpu
    mod.int8_rowwise_dequantize_xpu = int8_rowwise_dequantize_xpu
    mod.run_triton_or_xpu = run_triton_or_xpu

    tl = types.ModuleType("triton.language")
    tl.constexpr = Any
    tl.float16 = torch.float16
    tl.bfloat16 = torch.bfloat16
    tl.float32 = torch.float32
    tl.int8 = torch.int8
    tl.int16 = torch.int16
    tl.int32 = torch.int32
    tl.int64 = torch.int64
    tl.uint8 = torch.uint8
    tl.bool = torch.bool
    tl.cdiv = _cdiv
    mod.language = tl

    runtime = types.ModuleType("triton.runtime")
    driver = types.SimpleNamespace(active=None, _cuda_a770_shim=True)
    runtime.driver = driver
    mod.runtime = runtime
    return mod


def build_triton_submodules(root: types.ModuleType) -> dict[str, types.ModuleType]:
    return {
        "triton": root,
        "triton.language": root.language,
        "triton.runtime": root.runtime,
    }
