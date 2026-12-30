"""pynvml-compatible shim backed by cuda-a770's ``nvml.dll`` (with graceful fallback).

Searches for ``nvml.dll`` in:
1. ``CUDA_A770_BIN_DIR`` environment variable (if set)
2. Package-relative build directories (``../build/bin``, ``../../build/bin``)
3. Standard Windows ``PATH`` / system loader

If ``nvml.dll`` is not found or cannot load, the shim gracefully falls back to
``torch.xpu`` queries (if available) or static Intel Arc A770 metadata so
monitoring / HuggingFace / ComfyUI scripts never crash on import or init.
"""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path
from typing import Any, List, Optional, Tuple

from ..hook import _default_compute_cap, _parse_compute_cap_env

# ---------------------------------------------------------------------------
# NVML constants
# ---------------------------------------------------------------------------
NVML_SUCCESS = 0
NVML_ERROR_UNINITIALIZED = 1
NVML_ERROR_INVALID_ARGUMENT = 2
NVML_ERROR_NOT_SUPPORTED = 3
NVML_ERROR_NO_PERMISSION = 4
NVML_ERROR_ALREADY_INITIALIZED = 5
NVML_ERROR_NOT_FOUND = 6
NVML_ERROR_INSUFFICIENT_SIZE = 7
NVML_ERROR_INSUFFICIENT_POWER = 8
NVML_ERROR_DRIVER_NOT_LOADED = 9
NVML_ERROR_TIMEOUT = 10
NVML_ERROR_IRQ_ISSUE = 11
NVML_ERROR_LIBRARY_NOT_FOUND = 12
NVML_ERROR_FUNCTION_NOT_FOUND = 13
NVML_ERROR_CORRUPTED_INFOROM = 14
NVML_ERROR_GPU_IS_LOST = 15
NVML_ERROR_RESET_REQUIRED = 16
NVML_ERROR_OPERATING_SYSTEM = 17
NVML_ERROR_LIB_RM_VERSION_MISMATCH = 18
NVML_ERROR_IN_USE = 19
NVML_ERROR_MEMORY = 20
NVML_ERROR_NO_DATA = 21
NVML_ERROR_VGPU_ECC_NOT_SUPPORTED = 22
NVML_ERROR_UNKNOWN = 999

NVML_TEMPERATURE_GPU = 0
NVML_CLOCK_GRAPHICS = 0
NVML_CLOCK_SM = 1
NVML_CLOCK_MEM = 2
NVML_CLOCK_VIDEO = 3

NVML_COMPUTEMODE_DEFAULT = 0
NVML_FEATURE_DISABLED = 0
NVML_FEATURE_ENABLED = 1
NVML_BRAND_GEFORCE = 2
NVML_DEVICE_ARCH_PASCAL = 4
NVML_DEVICE_ARCH_TURING = 6
NVML_DEVICE_ARCH_AMPERE = 7
NVML_DEVICE_ARCH_UNKNOWN = 0xFFFFFFFF
NVML_PCIE_UTIL_TX_BYTES = 0
NVML_PCIE_UTIL_RX_BYTES = 1

NVML_DEVICE_NAME_BUFFER_SIZE = 96
NVML_DEVICE_UUID_BUFFER_SIZE = 96
NVML_SYSTEM_DRIVER_VERSION_BUFFER_SIZE = 80
NVML_SYSTEM_NVML_VERSION_BUFFER_SIZE = 80

_DEFAULT_VRAM_BYTES = 16 * 1024 * 1024 * 1024  # Intel Arc A770 16GB


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------
class NVMLError(Exception):
    def __init__(self, value: int, message: str = ""):
        self.value = value
        self.message = message or _ERROR_MESSAGES.get(value, f"NVML Error {value}")
        super().__init__(self.message)


class NVMLError_Uninitialized(NVMLError):
    def __init__(self) -> None:
        super().__init__(NVML_ERROR_UNINITIALIZED)


class NVMLError_InvalidArgument(NVMLError):
    def __init__(self) -> None:
        super().__init__(NVML_ERROR_INVALID_ARGUMENT)


class NVMLError_NotSupported(NVMLError):
    def __init__(self) -> None:
        super().__init__(NVML_ERROR_NOT_SUPPORTED)


class NVMLError_NotFound(NVMLError):
    def __init__(self) -> None:
        super().__init__(NVML_ERROR_NOT_FOUND)


class NVMLError_LibraryNotFound(NVMLError):
    def __init__(self, msg: str = "") -> None:
        super().__init__(NVML_ERROR_LIBRARY_NOT_FOUND, msg)


class NVMLError_DriverNotLoaded(NVMLError):
    def __init__(self) -> None:
        super().__init__(NVML_ERROR_DRIVER_NOT_LOADED)


class NVMLError_GpuIsLost(NVMLError):
    def __init__(self) -> None:
        super().__init__(NVML_ERROR_GPU_IS_LOST)


class NVMLError_Unknown(NVMLError):
    def __init__(self, msg: str = "") -> None:
        super().__init__(NVML_ERROR_UNKNOWN, msg)


_ERROR_MESSAGES = {
    NVML_SUCCESS: "Success",
    NVML_ERROR_UNINITIALIZED: "Uninitialized",
    NVML_ERROR_INVALID_ARGUMENT: "Invalid Argument",
    NVML_ERROR_NOT_SUPPORTED: "Not Supported",
    NVML_ERROR_NO_PERMISSION: "Insufficient Permissions",
    NVML_ERROR_ALREADY_INITIALIZED: "Already Initialized",
    NVML_ERROR_NOT_FOUND: "Not Found",
    NVML_ERROR_INSUFFICIENT_SIZE: "Insufficient Size",
    NVML_ERROR_INSUFFICIENT_POWER: "Insufficient Power",
    NVML_ERROR_DRIVER_NOT_LOADED: "Driver Not Loaded",
    NVML_ERROR_TIMEOUT: "Timeout",
    NVML_ERROR_LIBRARY_NOT_FOUND: "NVML Shared Library Not Found",
    NVML_ERROR_FUNCTION_NOT_FOUND: "Function Not Found",
    NVML_ERROR_GPU_IS_LOST: "GPU is lost",
    NVML_ERROR_UNKNOWN: "Unknown Error",
}


# ---------------------------------------------------------------------------
# C structs matching NVML ABI
# ---------------------------------------------------------------------------
class c_nvmlMemory_t(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


class c_nvmlMemory_v2_t(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_uint),
        ("total", ctypes.c_ulonglong),
        ("reserved", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


class c_nvmlUtilization_t(ctypes.Structure):
    _fields_ = [
        ("gpu", ctypes.c_uint),
        ("memory", ctypes.c_uint),
    ]


class c_nvmlPciInfo_t(ctypes.Structure):
    _fields_ = [
        ("busIdLegacy", ctypes.c_char * 16),
        ("domain", ctypes.c_uint),
        ("bus", ctypes.c_uint),
        ("device", ctypes.c_uint),
        ("pciDeviceId", ctypes.c_uint),
        ("pciSubSystemId", ctypes.c_uint),
        ("busId", ctypes.c_char * 32),
    ]


class c_nvmlProcessInfo_t(ctypes.Structure):
    _fields_ = [
        ("pid", ctypes.c_uint),
        ("usedGpuMemory", ctypes.c_ulonglong),
        ("gpuInstanceId", ctypes.c_uint),
        ("computeInstanceId", ctypes.c_uint),
    ]


nvmlMemory_t = c_nvmlMemory_t
nvmlMemory_v2_t = c_nvmlMemory_v2_t
nvmlUtilization_t = c_nvmlUtilization_t
nvmlPciInfo_t = c_nvmlPciInfo_t
nvmlProcessInfo_t = c_nvmlProcessInfo_t

# ---------------------------------------------------------------------------
# Library loading state
# ---------------------------------------------------------------------------
_nvml_lib: Optional[ctypes.CDLL] = None
_dll_dir_handles: List[Any] = []
_initialized = False
_fallback_mode = False
_load_error: Optional[str] = None
_SPOOF_NAME: Optional[str] = None
_COMPUTE_CAP: Optional[Tuple[int, int]] = None
_BACKEND_MODE = "uninitialized"


def configure(spoof_name: Optional[str] = None, compute_capability: Optional[Tuple[int, int]] = None) -> None:
    global _SPOOF_NAME, _COMPUTE_CAP
    _SPOOF_NAME = spoof_name
    _COMPUTE_CAP = compute_capability


def get_backend_mode() -> str:
    return _BACKEND_MODE


def _candidate_dll_paths() -> List[Path]:
    paths: List[Path] = []
    env_dir = os.environ.get("CUDA_A770_BIN_DIR")
    if env_dir:
        p = Path(env_dir)
        paths.append(p / "nvml.dll" if p.is_dir() else p)
    here = Path(__file__).resolve()
    for parent in here.parents:
        for rel in ("build/bin/nvml.dll", "build/Release/nvml.dll", "build/nvml.dll", "bin/nvml.dll"):
            cand = parent / rel
            if cand.exists():
                paths.append(cand)
    return paths


_loaded_dll_dirs: set[str] = set()


def _try_load_nvml_dll() -> Optional[ctypes.CDLL]:
    global _load_error
    # Temporarily expose oneAPI compiler\latest\bin (sycl9.dll / libmmd.dll / irc_msg.dll)
    # during LoadLibrary so nvml.dll loads cleanly even when triton_shim strips oneAPI
    # from PATH to protect PyTorch's sycl8.dll runtime.
    temp_handles: List[Any] = []
    if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
        oneapi_latest = r"C:\Program Files (x86)\Intel\oneAPI\compiler\latest\bin"
        if os.path.isdir(oneapi_latest):
            try:
                temp_handles.append(os.add_dll_directory(oneapi_latest))
            except OSError:
                pass
    try:
        for cand in _candidate_dll_paths():
            if cand.exists():
                parent_str = str(cand.parent)
                if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
                    key = parent_str.lower()
                    if key not in _loaded_dll_dirs:
                        try:
                            _dll_dir_handles.append(os.add_dll_directory(parent_str))
                            _loaded_dll_dirs.add(key)
                        except OSError:
                            pass
                try:
                    return ctypes.CDLL(str(cand))
                except OSError as exc:
                    if sys.platform == "win32":
                        try:
                            return ctypes.CDLL(str(cand), winmode=0)
                        except OSError as exc2:
                            _load_error = f"{cand}: {exc2}"
                    else:
                        _load_error = f"{cand}: {exc}"
        try:
            name = "nvml.dll" if sys.platform == "win32" else "libnvidia-ml.so.1"
            return ctypes.CDLL(name, winmode=0) if sys.platform == "win32" else ctypes.CDLL(name)
        except OSError as exc:
            if not _load_error:
                _load_error = str(exc)
            return None
    finally:
        for h in temp_handles:
            try:
                h.close()
            except Exception:
                pass


def _check_ret(ret: int) -> None:
    if ret != NVML_SUCCESS:
        if ret == NVML_ERROR_UNINITIALIZED:
            raise NVMLError_Uninitialized()
        if ret == NVML_ERROR_INVALID_ARGUMENT:
            raise NVMLError_InvalidArgument()
        if ret == NVML_ERROR_NOT_SUPPORTED:
            raise NVMLError_NotSupported()
        if ret == NVML_ERROR_NOT_FOUND:
            raise NVMLError_NotFound()
        if ret == NVML_ERROR_DRIVER_NOT_LOADED:
            raise NVMLError_DriverNotLoaded()
        if ret == NVML_ERROR_GPU_IS_LOST:
            raise NVMLError_GpuIsLost()
        raise NVMLError(ret)


def _has_func(name: str) -> bool:
    return _nvml_lib is not None and hasattr(_nvml_lib, name)


def _ensure_init() -> None:
    if not _initialized:
        raise NVMLError_Uninitialized()


def _xpu_module():
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and hasattr(torch_mod, "xpu"):
        return torch_mod.xpu
    return None


def _fallback_device_count() -> int:
    xpu = _xpu_module()
    if xpu is not None:
        try:
            if xpu.is_available():
                return int(xpu.device_count())
        except Exception:
            pass
    return 1


def _handle_to_index(handle: Any) -> int:
    if isinstance(handle, int):
        return handle
    if hasattr(handle, "value") and isinstance(handle.value, int):
        return handle.value
    return 0


def _decode_name(val: Any) -> str:
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace").rstrip("\x00")
    return str(val)


# ---------------------------------------------------------------------------
# Public NVML API
# ---------------------------------------------------------------------------
def nvmlInit() -> None:
    global _nvml_lib, _initialized, _fallback_mode, _BACKEND_MODE
    if _initialized:
        return
    if os.environ.get("CUDA_A770_NVML_FORCE_FALLBACK") != "1":
        _nvml_lib = _try_load_nvml_dll()
    else:
        _nvml_lib = None

    if _nvml_lib is not None and _has_func("nvmlInit_v2"):
        ret = _nvml_lib.nvmlInit_v2()
        if ret == NVML_SUCCESS:
            _initialized = True
            _fallback_mode = False
            _BACKEND_MODE = "dll"
            return
    if _nvml_lib is not None and _has_func("nvmlInit"):
        ret = _nvml_lib.nvmlInit()
        if ret == NVML_SUCCESS:
            _initialized = True
            _fallback_mode = False
            _BACKEND_MODE = "dll"
            return

    _nvml_lib = None
    _fallback_mode = True
    _initialized = True
    _BACKEND_MODE = "xpu-fallback"
    if os.environ.get("CUDA_A770_VERBOSE") == "1":
        print(
            f"[cuda_a770.nvml] nvml.dll unavailable ({_load_error or 'not found'}); "
            "using torch.xpu fallback mode.",
            file=sys.stderr,
        )


def nvmlInitWithFlags(flags: int) -> None:
    nvmlInit()


def nvmlShutdown() -> None:
    global _initialized, _nvml_lib, _fallback_mode, _BACKEND_MODE
    if _initialized and _nvml_lib is not None and _has_func("nvmlShutdown"):
        try:
            _nvml_lib.nvmlShutdown()
        except Exception:
            pass
    _initialized = False
    _nvml_lib = None
    _fallback_mode = False
    _BACKEND_MODE = "uninitialized"


def nvmlErrorString(result: int) -> str:
    if _nvml_lib is not None and _has_func("nvmlErrorString"):
        _nvml_lib.nvmlErrorString.restype = ctypes.c_char_p
        s = _nvml_lib.nvmlErrorString(ctypes.c_int(result))
        if s:
            return s.decode("utf-8", errors="replace")
    return _ERROR_MESSAGES.get(result, f"NVML Error {result}")


def nvmlSystemGetDriverVersion() -> str:
    _ensure_init()
    if not _fallback_mode and _has_func("nvmlSystemGetDriverVersion"):
        buf = ctypes.create_string_buffer(NVML_SYSTEM_DRIVER_VERSION_BUFFER_SIZE)
        _check_ret(_nvml_lib.nvmlSystemGetDriverVersion(buf, len(buf)))
        return _decode_name(buf.value)
    return "560.94"


def nvmlSystemGetNVMLVersion() -> str:
    _ensure_init()
    if not _fallback_mode and _has_func("nvmlSystemGetNVMLVersion"):
        buf = ctypes.create_string_buffer(NVML_SYSTEM_NVML_VERSION_BUFFER_SIZE)
        _check_ret(_nvml_lib.nvmlSystemGetNVMLVersion(buf, len(buf)))
        return _decode_name(buf.value)
    return "12.560.94"


def nvmlSystemGetCudaDriverVersion() -> int:
    _ensure_init()
    if not _fallback_mode and _has_func("nvmlSystemGetCudaDriverVersion"):
        ver = ctypes.c_int(0)
        _check_ret(_nvml_lib.nvmlSystemGetCudaDriverVersion(ctypes.byref(ver)))
        return int(ver.value)
    return 12040


nvmlSystemGetCudaDriverVersion_v2 = nvmlSystemGetCudaDriverVersion


def nvmlDeviceGetCount() -> int:
    _ensure_init()
    if not _fallback_mode:
        fn = getattr(_nvml_lib, "nvmlDeviceGetCount_v2", None) or getattr(_nvml_lib, "nvmlDeviceGetCount", None)
        if fn is not None:
            cnt = ctypes.c_uint(0)
            _check_ret(fn(ctypes.byref(cnt)))
            return int(cnt.value)
    return _fallback_device_count()


def nvmlDeviceGetHandleByIndex(index: int) -> Any:
    _ensure_init()
    if not _fallback_mode:
        fn = getattr(_nvml_lib, "nvmlDeviceGetHandleByIndex_v2", None) or getattr(
            _nvml_lib, "nvmlDeviceGetHandleByIndex", None
        )
        if fn is not None:
            handle = ctypes.c_void_p()
            _check_ret(fn(ctypes.c_uint(index), ctypes.byref(handle)))
            return handle
    if index < 0 or index >= _fallback_device_count():
        raise NVMLError_InvalidArgument()
    return ctypes.c_void_p(index)


def nvmlDeviceGetHandleByPciBusId(pciBusId: Any) -> Any:
    _ensure_init()
    if not _fallback_mode:
        raw = pciBusId.encode("utf-8") if isinstance(pciBusId, str) else pciBusId
        fn = getattr(_nvml_lib, "nvmlDeviceGetHandleByPciBusId_v2", None) or getattr(
            _nvml_lib, "nvmlDeviceGetHandleByPciBusId", None
        )
        if fn is not None:
            handle = ctypes.c_void_p()
            _check_ret(fn(ctypes.c_char_p(raw), ctypes.byref(handle)))
            return handle
    return ctypes.c_void_p(0)


def nvmlDeviceGetHandleByUUID(uuid: Any) -> Any:
    _ensure_init()
    if not _fallback_mode and _has_func("nvmlDeviceGetHandleByUUID"):
        raw = uuid.encode("utf-8") if isinstance(uuid, str) else uuid
        handle = ctypes.c_void_p()
        _check_ret(_nvml_lib.nvmlDeviceGetHandleByUUID(ctypes.c_char_p(raw), ctypes.byref(handle)))
        return handle
    return ctypes.c_void_p(0)


def nvmlDeviceGetIndex(handle: Any) -> int:
    _ensure_init()
    if not _fallback_mode and _has_func("nvmlDeviceGetIndex"):
        idx = ctypes.c_uint(0)
        _check_ret(_nvml_lib.nvmlDeviceGetIndex(handle, ctypes.byref(idx)))
        return int(idx.value)
    return _handle_to_index(handle)


def nvmlDeviceGetName(handle: Any) -> str:
    _ensure_init()
    spoof = _SPOOF_NAME or os.environ.get("CUDA_A770_SPOOF_NAME")
    if spoof:
        return spoof
    if not _fallback_mode and _has_func("nvmlDeviceGetName"):
        buf = ctypes.create_string_buffer(NVML_DEVICE_NAME_BUFFER_SIZE)
        _check_ret(_nvml_lib.nvmlDeviceGetName(handle, buf, len(buf)))
        return _decode_name(buf.value)
    xpu = _xpu_module()
    idx = _handle_to_index(handle)
    if xpu is not None:
        try:
            if xpu.is_available():
                return str(xpu.get_device_name(idx))
        except Exception:
            pass
    return "Intel(R) Arc(TM) A770 Graphics"


def nvmlDeviceGetUUID(handle: Any) -> str:
    _ensure_init()
    if not _fallback_mode and _has_func("nvmlDeviceGetUUID"):
        buf = ctypes.create_string_buffer(NVML_DEVICE_UUID_BUFFER_SIZE)
        _check_ret(_nvml_lib.nvmlDeviceGetUUID(handle, buf, len(buf)))
        return _decode_name(buf.value)
    idx = _handle_to_index(handle)
    return f"GPU-a7700000-0000-0000-0000-00000000000{idx}"


def nvmlDeviceGetSerial(handle: Any) -> str:
    _ensure_init()
    return f"A770-{_handle_to_index(handle):04d}"


def nvmlDeviceGetMemoryInfo(handle: Any, version: Any = None) -> Any:
    _ensure_init()
    if not _fallback_mode:
        if version is not None and _has_func("nvmlDeviceGetMemoryInfo_v2"):
            info = c_nvmlMemory_v2_t()
            info.version = int(version)
            _check_ret(_nvml_lib.nvmlDeviceGetMemoryInfo_v2(handle, ctypes.byref(info)))
            return info
        if _has_func("nvmlDeviceGetMemoryInfo"):
            info = c_nvmlMemory_t()
            _check_ret(_nvml_lib.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(info)))
            return info

    xpu = _xpu_module()
    idx = _handle_to_index(handle)
    total = _DEFAULT_VRAM_BYTES
    used = 0
    free = total
    if xpu is not None:
        try:
            if xpu.is_available():
                props = xpu.get_device_properties(idx)
                total = int(props.total_memory)
                if hasattr(xpu, "mem_get_info"):
                    free, total = (int(v) for v in xpu.mem_get_info(idx))
                    used = max(0, total - free)
                else:
                    used = int(xpu.memory_reserved(idx))
                    free = max(0, total - used)
        except Exception:
            pass
    if version is not None:
        return c_nvmlMemory_v2_t(version=int(version), total=total, reserved=0, free=free, used=used)
    return c_nvmlMemory_t(total=total, free=free, used=used)


def nvmlDeviceGetUtilizationRates(handle: Any) -> c_nvmlUtilization_t:
    _ensure_init()
    if not _fallback_mode and _has_func("nvmlDeviceGetUtilizationRates"):
        u = c_nvmlUtilization_t()
        _check_ret(_nvml_lib.nvmlDeviceGetUtilizationRates(handle, ctypes.byref(u)))
        return u
    return c_nvmlUtilization_t(gpu=0, memory=0)


def nvmlDeviceGetTemperature(handle: Any, sensor: int = NVML_TEMPERATURE_GPU) -> int:
    _ensure_init()
    if not _fallback_mode and _has_func("nvmlDeviceGetTemperature"):
        t = ctypes.c_uint(0)
        _check_ret(_nvml_lib.nvmlDeviceGetTemperature(handle, ctypes.c_int(sensor), ctypes.byref(t)))
        return int(t.value)
    return 45


def nvmlDeviceGetPowerUsage(handle: Any) -> int:
    _ensure_init()
    if not _fallback_mode and _has_func("nvmlDeviceGetPowerUsage"):
        mw = ctypes.c_uint(0)
        _check_ret(_nvml_lib.nvmlDeviceGetPowerUsage(handle, ctypes.byref(mw)))
        return int(mw.value)
    return 43000  # mW idle-ish placeholder


def nvmlDeviceGetPowerManagementLimit(handle: Any) -> int:
    _ensure_init()
    if not _fallback_mode and _has_func("nvmlDeviceGetPowerManagementLimit"):
        mw = ctypes.c_uint(0)
        _check_ret(_nvml_lib.nvmlDeviceGetPowerManagementLimit(handle, ctypes.byref(mw)))
        return int(mw.value)
    return 225000  # 225W Arc A770 LE


nvmlDeviceGetEnforcedPowerLimit = nvmlDeviceGetPowerManagementLimit


def nvmlDeviceGetClockInfo(handle: Any, clock_type: int = NVML_CLOCK_GRAPHICS) -> int:
    _ensure_init()
    if not _fallback_mode and _has_func("nvmlDeviceGetClockInfo"):
        mhz = ctypes.c_uint(0)
        _check_ret(_nvml_lib.nvmlDeviceGetClockInfo(handle, ctypes.c_int(clock_type), ctypes.byref(mhz)))
        return int(mhz.value)
    return 2100 if clock_type in (NVML_CLOCK_GRAPHICS, NVML_CLOCK_SM) else 2000


def nvmlDeviceGetMaxClockInfo(handle: Any, clock_type: int = NVML_CLOCK_GRAPHICS) -> int:
    _ensure_init()
    if not _fallback_mode and _has_func("nvmlDeviceGetMaxClockInfo"):
        mhz = ctypes.c_uint(0)
        _check_ret(_nvml_lib.nvmlDeviceGetMaxClockInfo(handle, ctypes.c_int(clock_type), ctypes.byref(mhz)))
        return int(mhz.value)
    return 2400 if clock_type in (NVML_CLOCK_GRAPHICS, NVML_CLOCK_SM) else 2187


def nvmlDeviceGetPciInfo(handle: Any) -> c_nvmlPciInfo_t:
    _ensure_init()
    if not _fallback_mode:
        fn = getattr(_nvml_lib, "nvmlDeviceGetPciInfo_v3", None) or getattr(_nvml_lib, "nvmlDeviceGetPciInfo", None)
        if fn is not None:
            info = c_nvmlPciInfo_t()
            _check_ret(fn(handle, ctypes.byref(info)))
            return info
    idx = _handle_to_index(handle)
    info = c_nvmlPciInfo_t()
    bus_id = f"0000:{idx + 3:02X}:00.0".encode("ascii")
    info.busIdLegacy = bus_id
    info.busId = bus_id
    info.domain = 0
    info.bus = idx + 3
    info.device = 0
    info.pciDeviceId = 0x56A08086  # Arc A770 PCI ID
    info.pciSubSystemId = 0x10218086
    return info


def nvmlDeviceGetCudaComputeCapability(handle: Any) -> Tuple[int, int]:
    _ensure_init()
    if _COMPUTE_CAP is not None:
        return _COMPUTE_CAP
    env_cap = _parse_compute_cap_env()
    if env_cap is not None:
        return env_cap
    if not _fallback_mode and _has_func("nvmlDeviceGetCudaComputeCapability"):
        maj = ctypes.c_int(0)
        minor = ctypes.c_int(0)
        _check_ret(
            _nvml_lib.nvmlDeviceGetCudaComputeCapability(handle, ctypes.byref(maj), ctypes.byref(minor))
        )
        return (int(maj.value), int(minor.value))
    return _default_compute_cap()


def nvmlDeviceGetComputeMode(handle: Any) -> int:
    _ensure_init()
    if not _fallback_mode and _has_func("nvmlDeviceGetComputeMode"):
        mode = ctypes.c_int(0)
        _check_ret(_nvml_lib.nvmlDeviceGetComputeMode(handle, ctypes.byref(mode)))
        return int(mode.value)
    return NVML_COMPUTEMODE_DEFAULT


def nvmlDeviceGetFanSpeed(handle: Any) -> int:
    _ensure_init()
    if not _fallback_mode and _has_func("nvmlDeviceGetFanSpeed"):
        speed = ctypes.c_uint(0)
        _check_ret(_nvml_lib.nvmlDeviceGetFanSpeed(handle, ctypes.byref(speed)))
        return int(speed.value)
    return 35


def nvmlDeviceGetPersistenceMode(handle: Any) -> int:
    _ensure_init()
    return NVML_FEATURE_DISABLED


def nvmlDeviceGetComputeRunningProcesses(handle: Any) -> List[c_nvmlProcessInfo_t]:
    _ensure_init()
    if not _fallback_mode:
        fn = getattr(_nvml_lib, "nvmlDeviceGetComputeRunningProcesses_v3", None) or getattr(
            _nvml_lib, "nvmlDeviceGetComputeRunningProcesses", None
        )
        if fn is not None:
            cnt = ctypes.c_uint(0)
            ret = fn(handle, ctypes.byref(cnt), None)
            if ret == NVML_SUCCESS or cnt.value == 0:
                return []
            if ret == NVML_ERROR_INSUFFICIENT_SIZE:
                arr = (c_nvmlProcessInfo_t * cnt.value)()
                ret2 = fn(handle, ctypes.byref(cnt), arr)
                if ret2 == NVML_SUCCESS:
                    return list(arr[: cnt.value])
    return []


def nvmlDeviceGetGraphicsRunningProcesses(handle: Any) -> List[c_nvmlProcessInfo_t]:
    _ensure_init()
    return []


def nvmlDeviceGetTotalEnergyConsumption(handle: Any) -> int:
    _ensure_init()
    return 0


def nvmlDeviceGetBrand(handle: Any) -> int:
    _ensure_init()
    return NVML_BRAND_GEFORCE


def nvmlDeviceGetArchitecture(handle: Any) -> int:
    major, minor = nvmlDeviceGetCudaComputeCapability(handle)
    if (major, minor) == (6, 1):
        return NVML_DEVICE_ARCH_PASCAL
    if (major, minor) == (7, 5):
        return NVML_DEVICE_ARCH_TURING
    if major == 8 and minor in (0, 6, 7):
        return NVML_DEVICE_ARCH_AMPERE
    return NVML_DEVICE_ARCH_UNKNOWN


def nvmlDeviceGetMinorNumber(handle: Any) -> int:
    _ensure_init()
    return _handle_to_index(handle)


def nvmlDeviceGetPerformanceState(handle: Any) -> int:
    _ensure_init()
    return 0


def nvmlDeviceGetPcieThroughput(handle: Any, counter: int = NVML_PCIE_UTIL_TX_BYTES) -> int:
    _ensure_init()
    return 0


def nvmlDeviceGetMaxPcieLinkGeneration(handle: Any) -> int:
    _ensure_init()
    return 4


def nvmlDeviceGetMaxPcieLinkWidth(handle: Any) -> int:
    _ensure_init()
    return 16


def nvmlDeviceGetCurrPcieLinkGeneration(handle: Any) -> int:
    _ensure_init()
    return 4


def nvmlDeviceGetCurrPcieLinkWidth(handle: Any) -> int:
    _ensure_init()
    return 16


__version__ = "12.560.94"
