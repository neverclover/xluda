"""Layer B Transparent Python CUDA -> Intel Arc A770 PyTorch XPU Hook.

Call ``cuda_a770.enable()`` before or after ``import torch`` to transparently
redirect ``torch.cuda`` calls, CUDA device specs, AMP autocast/GradScaler,
``safetensors``, ``flash_attn``, ``xformers``, ``bitsandbytes``, ``pynvml``,
and ``triton`` onto native Intel Arc A770 PyTorch XPU with near-zero overhead.

Set ``CUDA_A770_FUSE_MATMUL_FLOAT=0`` before enabling the hook to require
intermediate FP16 rounding even for ``torch.matmul(a, b).float()``.
"""

from __future__ import annotations

import contextlib
import dis
import functools
import importlib.abc
import importlib.machinery
import importlib.metadata
import importlib.util
import json
import os
import re
import struct
import sys
import types
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

_VERSION_SPOOF = "12.4"
_DEFAULT_COMPUTE_CAP = (8, 6)
_SHIM_DIST_VERSIONS: Dict[str, str] = {
    "bitsandbytes": "0.48.2",
    "flash-attn": "2.7.4.post1",
    "flash_attn": "2.7.4.post1",
    "xformers": "0.0.29",
    "pynvml": "12.0.0",
    "nvidia-ml-py": "12.560.30",
    "sageattention": "2.1.1",
    "spas-sage-attn": "0.1.0",
    "flashinfer": "0.2.3",
    "flashinfer-python": "0.2.3",
    "transformer-engine": "1.14.0",
    "causal-conv1d": "1.5.0",
    "mamba-ssm": "2.2.4",
    "flash-linear-attention": "0.2.1",
    "liger-kernel": "0.5.4",
    "apex": "0.1",
    "nvdiffrast": "0.3.3",
    "gsplat": "1.4.0",
    "torch-scatter": "2.1.2",
}


@dataclass
class _HookState:
    enabled: bool = False
    torch_patched: bool = False
    safetensors_patched: bool = False
    safetensors_root_patched: bool = False
    metadata_patched: bool = False
    spoof_name: Optional[str] = None
    compute_capability: Tuple[int, int] = _DEFAULT_COMPUTE_CAP
    compute_capability_explicit: bool = False
    verbose: bool = False
    force_sdpa: bool = True
    spoof_version: bool = True
    is_cuda_patched: bool = False
    finder: Optional[Any] = None
    saved_attrs: List[Tuple[Any, str, Any, bool]] = field(default_factory=list)
    injected_modules: Dict[str, types.ModuleType] = field(default_factory=dict)
    replaced_modules: Dict[str, types.ModuleType] = field(default_factory=dict)
    registered_jit_ids: List[int] = field(default_factory=list)
    saved_hf_dist_map_keys: List[str] = field(default_factory=list)


_STATE = _HookState()


def _log(msg: str) -> None:
    if _STATE.verbose:
        print(f"[cuda_a770] {msg}", file=sys.stderr)


def _parse_compute_cap_env() -> Optional[Tuple[int, int]]:
    raw = os.environ.get("CUDA_A770_COMPUTE_CAP", "")
    if len(raw) >= 256:  # compute_cap.h reads the environment into a 256-byte buffer.
        return None
    raw = raw.strip(" \t\n\r\v\f")
    if raw[:3].lower() == "sm_":
        raw = raw[3:]

    parts = re.fullmatch(r"([0-9]{1,2})[.,]([0-9])", raw)
    if parts is not None:
        major, minor = map(int, parts.groups())
        return (major, minor) if major else None

    if re.fullmatch(r"[0-9]{1,3}", raw) is None:
        return None
    sm = int(raw)
    if sm == 0:
        return None
    return (sm, 0) if sm < 10 else divmod(sm, 10)


def _default_compute_cap() -> Tuple[int, int]:
    profile = os.environ.get("CUDA_A770_CC_PROFILE", "").lower()
    if profile == "unified" or os.environ.get("CUDA_A770_DISABLE_PROCESS_CC_PROFILE") == "1":
        return _DEFAULT_COMPUTE_CAP

    executable = sys.executable
    if sys.platform == "win32":
        import ctypes

        path = ctypes.create_unicode_buffer(260)
        get_module_filename = ctypes.WinDLL("kernel32").GetModuleFileNameW
        get_module_filename.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint32]
        get_module_filename.restype = ctypes.c_uint32
        if not get_module_filename(None, path, len(path) - 1):
            return _DEFAULT_COMPUTE_CAP
        executable = path.value

    name = executable.replace("\\", "/").rsplit("/", 1)[-1].lower()
    if name.startswith("blender"):
        return (8, 7)
    if name.startswith(("llama-", "ggml-")):
        return (6, 1)
    return _DEFAULT_COMPUTE_CAP


def _effective_spoof_name() -> Optional[str]:
    return _STATE.spoof_name or os.environ.get("CUDA_A770_SPOOF_NAME") or None


def _effective_compute_cap() -> Tuple[int, int]:
    return _STATE.compute_capability


def _save_and_set(obj: Any, attr: str, value: Any) -> bool:
    """Save original attribute state (for exact restore in disable()) and set new value."""
    try:
        existed = hasattr(obj, attr)
        orig = getattr(obj, attr) if existed else None
        setattr(obj, attr, value)
        _STATE.saved_attrs.append((obj, attr, orig, existed))
        return True
    except (TypeError, AttributeError):
        return False


def _restore_all_attrs() -> None:
    for obj, attr, orig, existed in reversed(_STATE.saved_attrs):
        try:
            if existed:
                setattr(obj, attr, orig)
            else:
                if hasattr(obj, attr):
                    delattr(obj, attr)
        except (TypeError, AttributeError):
            pass
    _STATE.saved_attrs.clear()


# ---------------------------------------------------------------------------
# Device properties / Stream / Event wrappers
# ---------------------------------------------------------------------------
class _FakeCudaDeviceProperties:
    """Exposes NVIDIA-style device properties backed by real ``_XpuDeviceProperties``."""

    def __init__(
        self,
        xpu_props: Any,
        spoof_name: Optional[str],
        compute_capability: Tuple[int, int],
    ):
        self._xpu_props = xpu_props
        self.name = spoof_name or getattr(xpu_props, "name", "Intel(R) Arc(TM) A770 Graphics")
        self.major = int(compute_capability[0])
        self.minor = int(compute_capability[1])
        self.total_memory = int(getattr(xpu_props, "total_memory", 16 * 1024**3))
        # On Arc A770: 32 Xe cores (gpu_subslice_count) / 512 EUs (gpu_eu_count)
        mp = getattr(xpu_props, "gpu_subslice_count", None) or getattr(xpu_props, "gpu_eu_count", 32)
        self.multi_processor_count = int(mp)
        self.warp_size = 32
        local_mem = int(getattr(xpu_props, "local_mem_size", 65536))
        self.shared_memory_per_block = local_mem
        self.shared_memory_per_block_optin = local_mem
        self.shared_memory_per_multiprocessor = local_mem
        self.regs_per_block = 65536
        self.regs_per_multiprocessor = 65536
        self.max_threads_per_multi_processor = 1024
        self.is_integrated = int(bool(getattr(xpu_props, "is_integrated_gpu", False)))
        self.is_multi_gpu_board = 0
        self.L2_cache_size = int(getattr(xpu_props, "last_level_cache_size", 16 * 1024 * 1024))
        self.memory_clock_rate = int(getattr(xpu_props, "memory_clock_rate", 0))
        self.memory_bus_width = int(getattr(xpu_props, "memory_bus_width", 256))
        self.gcnArchName = ""
        self.uuid = getattr(xpu_props, "uuid", None)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._xpu_props, name)

    def __repr__(self) -> str:
        return (
            f"_CudaDeviceProperties(name={self.name!r}, major={self.major}, minor={self.minor}, "
            f"total_memory={self.total_memory // (1024 * 1024)}MB, "
            f"multi_processor_count={self.multi_processor_count}, "
            f"warp_size={self.warp_size})"
        )


def _make_stream_wrapper(xpu: Any, norm_dev: Callable[[Any], Any]):
    class _CudaStreamWrapper:
        __slots__ = ("_inner",)

        def __init__(self, device: Any = None, priority: int = 0, _inner: Any = None, **kwargs: Any):
            if _inner is not None:
                self._inner = _inner
            else:
                dev = norm_dev(device) if device is not None else None
                if dev is not None:
                    self._inner = xpu.Stream(device=dev, priority=priority, **kwargs)
                else:
                    self._inner = xpu.Stream(priority=priority, **kwargs)

        def synchronize(self) -> None:
            self._inner.synchronize()

        def query(self) -> bool:
            return bool(self._inner.query())

        def wait_event(self, event: Any) -> None:
            inner_ev = event._inner if hasattr(event, "_inner") else event
            self._inner.wait_event(inner_ev)

        def wait_stream(self, stream: Any) -> None:
            inner_s = stream._inner if hasattr(stream, "_inner") else stream
            self._inner.wait_stream(inner_s)

        def record_event(self, event: Any = None) -> Any:
            if event is None:
                ev = _EventWrapper()
                ev.record(self)
                return ev
            inner_ev = event._inner if hasattr(event, "_inner") else event
            self._inner.record_event(inner_ev)
            return event

        @property
        def device(self) -> Any:
            return self._inner.device

        @property
        def device_index(self) -> int:
            return int(self._inner.device_index)

        @property
        def cuda_stream(self) -> int:
            return int(getattr(self._inner, "sycl_queue", getattr(self._inner, "stream_id", 0)) or 0)

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

        def __repr__(self) -> str:
            return f"<cuda_a770.Stream wrapping {self._inner!r}>"

    class _EventWrapper:
        __slots__ = ("_inner",)

        def __init__(self, enable_timing: bool = False, blocking: bool = False, interprocess: bool = False, _inner: Any = None):
            del interprocess
            if _inner is not None:
                self._inner = _inner
            else:
                try:
                    self._inner = xpu.Event(enable_timing=enable_timing, blocking=blocking)
                except TypeError:
                    self._inner = xpu.Event(enable_timing=enable_timing)

        def record(self, stream: Any = None) -> None:
            if stream is None:
                self._inner.record()
            else:
                inner_s = stream._inner if hasattr(stream, "_inner") else stream
                self._inner.record(inner_s)

        def synchronize(self) -> None:
            self._inner.synchronize()

        def query(self) -> bool:
            return bool(self._inner.query())

        def elapsed_time(self, end_event: Any) -> float:
            inner_end = end_event._inner if hasattr(end_event, "_inner") else end_event
            return float(self._inner.elapsed_time(inner_end))

        def wait(self, stream: Any = None) -> None:
            if stream is None:
                self._inner.wait()
            else:
                inner_s = stream._inner if hasattr(stream, "_inner") else stream
                self._inner.wait(inner_s)

        def wait_event(self, event: Any) -> None:
            inner_ev = event._inner if hasattr(event, "_inner") else event
            if hasattr(self._inner, "wait_event"):
                self._inner.wait_event(inner_ev)
            else:
                inner_ev.synchronize()

        def wait_stream(self, stream: Any) -> None:
            inner_s = stream._inner if hasattr(stream, "_inner") else stream
            if hasattr(self._inner, "wait_stream"):
                self._inner.wait_stream(inner_s)
            else:
                inner_s.synchronize()

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

        def __repr__(self) -> str:
            return f"<cuda_a770.Event wrapping {self._inner!r}>"

    return _CudaStreamWrapper, _EventWrapper


# ---------------------------------------------------------------------------
# Patching torch
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=256)
def _matmul_float_callee_tag(code: types.CodeType, offset: int) -> Optional[Tuple]:
    """Resolve callee provenance of a temporary immediately consumed by ``.float()``.

    Returns a hashable tag describing how to find the callable that ``f_lasti``
    belongs to, or ``None`` when the bytecode shape is not a bare ``mm(...).float()``.
    Any unfamiliar opcode fails closed (no fusion).
    """
    # f_lasti can point inside CALL's inline cache. Use logical instructions
    # instead of assuming particular opcode numbers or cache sizes.
    instructions = [inst for inst in dis.get_instructions(code) if inst.opname != "CACHE"]
    prev_idx = None
    for idx, inst in enumerate(instructions):
        if inst.offset > offset:
            break
        prev_idx = idx
    if prev_idx is None or prev_idx + 2 >= len(instructions):
        return None
    previous = instructions[prev_idx]
    if previous.opname not in ("CALL", "CALL_METHOD", "CALL_FUNCTION"):
        return None
    inst = instructions[prev_idx + 1]
    if inst.opname not in ("LOAD_METHOD", "LOAD_ATTR") or inst.argval != "float":
        return None
    call_idx = prev_idx + 2
    if instructions[call_idx].opname == "PRECALL":  # CPython 3.11
        call_idx += 1
    if call_idx >= len(instructions):
        return None
    call = instructions[call_idx]
    if call.opname not in ("CALL", "CALL_METHOD") or call.arg != 0:
        return None

    # Find stack-balanced straight-line suffixes ending at the matmul CALL that
    # never touch stack slots below their own base. All such suffixes must agree
    # on the callee tag, which proves it is the callable executed at prev_idx.
    jump_targets = {
        inst.argval for inst in instructions if inst.opcode in dis.hasjrel or inst.opcode in dis.hasjabs
    }

    def simulate_suffix(start: int) -> Optional[Tuple]:
        stack: List[Any] = []
        for cur in instructions[start : prev_idx + 1]:
            before = len(stack)
            try:
                se = (
                    dis.stack_effect(cur.opcode, cur.arg, jump=False)
                    if cur.opcode in dis.hasarg
                    else dis.stack_effect(cur.opcode)
                )
            except ValueError:
                return None
            name = cur.opname
            if name in ("RESUME", "NOP", "PRECALL", "KW_NAMES"):
                pass
            elif name == "LOAD_GLOBAL":
                if se not in (1, 2):
                    return None
                if se == 2:
                    stack.append(("null",))
                stack.append(("global", cur.argval))
            elif name in ("LOAD_NAME", "LOAD_FAST", "LOAD_FAST_CHECK", "LOAD_DEREF", "LOAD_CLASSDEREF"):
                stack.append(("local", cur.argval))
            elif name == "LOAD_CONST":
                stack.append(None)
            elif name == "PUSH_NULL":
                stack.append(("null",))
            elif name in ("LOAD_ATTR", "LOAD_METHOD"):
                if not stack or se < 0:
                    return None
                base = stack.pop()
                for _ in range(se):
                    stack.append(None)
                stack.append(("attr", base, cur.argval))
            elif name in ("CALL", "CALL_FUNCTION"):
                if not isinstance(cur.arg, int):
                    return None
                pops = 1 - se
                if len(stack) < pops or pops < cur.arg + 2:
                    return None
                popped = stack[-pops:]
                del stack[-pops:]
                stack.append(("call", popped[-(cur.arg + 1)]))
            elif name in ("STORE_FAST", "STORE_NAME", "STORE_DEREF", "POP_TOP"):
                if not stack:
                    return None
                stack.pop()
            elif name in ("BINARY_OP", "BINARY_SUBSCR"):
                if len(stack) < 2:
                    return None
                stack.pop()
            elif name in ("UNARY_POSITIVE", "UNARY_NEGATIVE", "UNARY_NOT"):
                if not stack:
                    return None
            elif name in ("BUILD_TUPLE", "BUILD_LIST"):
                if not isinstance(cur.arg, int) or len(stack) < cur.arg:
                    return None
                if cur.arg:
                    del stack[-cur.arg:]
                stack.append(None)
            else:
                return None
            if len(stack) - before != se:
                return None
        if len(stack) != 1 or not isinstance(stack[0], tuple) or len(stack[0]) != 2 or stack[0][0] != "call":
            return None
        return stack[0][1]

    found: Optional[Tuple] = None
    window_start = max(0, prev_idx - 160)
    for start in range(prev_idx - 1, window_start - 1, -1):
        seg = instructions[start:prev_idx]
        if any(
            cur.opcode in dis.hasjrel
            or cur.opcode in dis.hasjabs
            or cur.opname in ("RETURN_VALUE", "RAISE_VARARGS")
            or (cur.offset in jump_targets and cur.offset != instructions[start].offset)
            for cur in seg
        ):
            break
        tag = simulate_suffix(start)
        if tag is None:
            continue
        if found is None:
            found = tag
        elif tag != found:
            return None
    return found


def _is_matmul_wrapper_callee(caller: types.FrameType, callee_tag: Optional[Tuple], wrapper_fn: Any) -> bool:
    """Confirm the CALL's callee resolves to our wrapper without invoking descriptors."""
    if not isinstance(callee_tag, tuple) or len(callee_tag) < 2:
        return False
    kind = callee_tag[0]
    if kind == "global":
        return caller.f_globals.get(callee_tag[1]) is wrapper_fn
    if kind == "local":
        return caller.f_locals.get(callee_tag[1]) is wrapper_fn
    if kind == "attr" and len(callee_tag) == 3:
        base_tag, attr_name = callee_tag[1], callee_tag[2]
        if not isinstance(base_tag, tuple) or len(base_tag) != 2:
            return False
        if base_tag[0] == "global":
            base_obj = caller.f_globals.get(base_tag[1])
        elif base_tag[0] == "local":
            base_obj = caller.f_locals.get(base_tag[1])
        else:
            return False
        if not isinstance(base_obj, types.ModuleType):
            return False
        return base_obj.__dict__.get(attr_name) is wrapper_fn
    return False


def _patch_torch(torch_mod: types.ModuleType) -> None:
    if _STATE.torch_patched:
        return
    if not hasattr(torch_mod, "xpu"):
        _log("torch.xpu not found; skipping torch patching.")
        return

    xpu = torch_mod.xpu
    orig_device_cls = torch_mod.device
    xpu_device_0 = orig_device_cls("xpu", 0)
    xpu_device_bare = orig_device_cls("xpu")

    def _norm_device(dev: Any) -> Any:
        if dev is None:
            return None
        t = type(dev)
        if t is str:
            if dev == "cuda":
                return "xpu"
            if dev.startswith("cuda:"):
                return "xpu:" + dev[5:]
            return dev
        if t is orig_device_cls:
            if dev.type == "cuda":
                return orig_device_cls("xpu", dev.index) if dev.index is not None else xpu_device_bare
            return dev
        if t is int:
            return orig_device_cls("xpu", dev)
        return dev

    def _norm_device_idx(dev: Any) -> Optional[int]:
        if dev is None:
            return None
        t = type(dev)
        if t is int:
            return dev
        if t is str:
            if dev == "cuda" or dev == "xpu":
                return int(xpu.current_device())
            if dev.startswith("cuda:"):
                return int(dev[5:])
            if dev.startswith("xpu:"):
                return int(dev[4:])
            return None
        if t is orig_device_cls:
            return int(dev.index) if dev.index is not None else int(xpu.current_device())
        return None

    def _norm_map_location(loc: Any) -> Any:
        if loc is None:
            return None
        if isinstance(loc, str):
            return _norm_device(loc)
        if isinstance(loc, orig_device_cls):
            return _norm_device(loc)
        if isinstance(loc, dict):
            return {_norm_device(k): _norm_device(v) for k, v in loc.items()}
        if callable(loc):
            def _wrapped_loc(storage: Any, location: str) -> Any:
                return loc(storage, _norm_device(location))
            return _wrapped_loc
        return loc

    def _norm_device_type(device_type: Any) -> Any:
        if device_type == "cuda":
            return "xpu"
        if isinstance(device_type, str) and device_type.startswith("cuda:"):
            return "xpu:" + device_type[5:]
        return device_type

    # --- Stream / Event wrappers ---
    StreamWrapper, EventWrapper = _make_stream_wrapper(xpu, _norm_device)

    # --- torch.cuda core functions ---
    cuda_mod = torch_mod.cuda

    def _is_available() -> bool:
        return bool(xpu.is_available())

    def _device_count() -> int:
        return int(xpu.device_count())

    def _current_device() -> int:
        return int(xpu.current_device())

    def _set_device(device: Any) -> None:
        idx = _norm_device_idx(device)
        xpu.set_device(0 if idx is None else idx)

    def _get_device_name(device: Any = None) -> str:
        spoof = _effective_spoof_name()
        if spoof:
            return spoof
        idx = _norm_device_idx(device)
        return str(xpu.get_device_name(xpu.current_device() if idx is None else idx))

    def _get_device_capability(device: Any = None) -> Tuple[int, int]:
        del device
        return _effective_compute_cap()

    def _get_device_properties(device: Any = None) -> _FakeCudaDeviceProperties:
        idx = _norm_device_idx(device)
        props = xpu.get_device_properties(xpu.current_device() if idx is None else idx)
        return _FakeCudaDeviceProperties(props, _effective_spoof_name(), _effective_compute_cap())

    def _get_arch_list() -> List[str]:
        major, minor = _effective_compute_cap()
        return [f"sm_{major}{minor}"]

    def _is_bf16_supported(including_emulation: bool = True) -> bool:
        del including_emulation
        if hasattr(xpu, "is_bf16_supported"):
            return bool(xpu.is_bf16_supported())
        return True

    def _is_tf32_supported() -> bool:
        if hasattr(xpu, "is_tf32_supported"):
            return bool(xpu.is_tf32_supported())
        return True

    def _mem_get_info(device: Any = None) -> Tuple[int, int]:
        idx = _norm_device_idx(device)
        d = xpu.current_device() if idx is None else idx
        if hasattr(xpu, "mem_get_info"):
            try:
                free, total = xpu.mem_get_info(d)
                if int(total) > 0:
                    return int(free), int(total)
            except Exception:
                pass
        try:
            from .shims import nvml_shim

            nvml_shim.nvmlInit()
            h = nvml_shim.nvmlDeviceGetHandleByIndex(int(d))
            mi = nvml_shim.nvmlDeviceGetMemoryInfo(h)
            if int(mi.total) > 0:
                return int(mi.free), int(mi.total)
        except Exception:
            pass
        total = int(xpu.get_device_properties(d).total_memory)
        reserved = int(xpu.memory_reserved(d))
        return max(0, total - reserved), total

    def _memory_allocated(device: Any = None) -> int:
        idx = _norm_device_idx(device)
        return int(xpu.memory_allocated(xpu.current_device() if idx is None else idx))

    def _max_memory_allocated(device: Any = None) -> int:
        idx = _norm_device_idx(device)
        return int(xpu.max_memory_allocated(xpu.current_device() if idx is None else idx))

    def _memory_reserved(device: Any = None) -> int:
        idx = _norm_device_idx(device)
        return int(xpu.memory_reserved(xpu.current_device() if idx is None else idx))

    def _max_memory_reserved(device: Any = None) -> int:
        idx = _norm_device_idx(device)
        return int(xpu.max_memory_reserved(xpu.current_device() if idx is None else idx))

    def _reset_peak_memory_stats(device: Any = None) -> None:
        idx = _norm_device_idx(device)
        xpu.reset_peak_memory_stats(xpu.current_device() if idx is None else idx)

    def _reset_accumulated_memory_stats(device: Any = None) -> None:
        idx = _norm_device_idx(device)
        if hasattr(xpu, "reset_accumulated_memory_stats"):
            xpu.reset_accumulated_memory_stats(xpu.current_device() if idx is None else idx)

    def _memory_stats(device: Any = None) -> Dict[str, Any]:
        idx = _norm_device_idx(device)
        if hasattr(xpu, "memory_stats"):
            return dict(xpu.memory_stats(xpu.current_device() if idx is None else idx))
        return {}

    def _memory_summary(device: Any = None, abbreviated: bool = False) -> str:
        del abbreviated
        idx = _norm_device_idx(device)
        d = xpu.current_device() if idx is None else idx
        alloc = _memory_allocated(d) / (1024 * 1024)
        resv = _memory_reserved(d) / (1024 * 1024)
        peak = _max_memory_allocated(d) / (1024 * 1024)
        return (
            f"cuda_a770 XPU Memory Summary (device {d})\n"
            f"  Allocated : {alloc:.2f} MiB\n"
            f"  Reserved  : {resv:.2f} MiB\n"
            f"  Peak Alloc: {peak:.2f} MiB\n"
        )

    def _empty_cache() -> None:
        xpu.empty_cache()

    def _ipc_collect() -> None:
        return None

    _xpu_sync = xpu.synchronize

    def _synchronize(device: Any = None) -> None:
        if device is None:
            _xpu_sync()
        else:
            _xpu_sync(_norm_device_idx(device))

    def _current_stream(device: Any = None) -> StreamWrapper:
        idx = _norm_device_idx(device)
        s = xpu.current_stream(xpu.current_device() if idx is None else idx)
        return StreamWrapper(_inner=s)

    def _default_stream(device: Any = None) -> StreamWrapper:
        idx = _norm_device_idx(device)
        d = xpu.current_device() if idx is None else idx
        if hasattr(xpu, "default_stream"):
            return StreamWrapper(_inner=xpu.default_stream(d))
        return StreamWrapper(_inner=xpu.current_stream(d))

    def _set_stream(stream: Any) -> None:
        inner = stream._inner if hasattr(stream, "_inner") else stream
        xpu.set_stream(inner)

    @contextlib.contextmanager
    def _stream_ctx(stream: Any) -> Iterator[None]:
        if stream is None:
            yield
            return
        inner = stream._inner if hasattr(stream, "_inner") else stream
        with xpu.stream(inner):
            yield

    @contextlib.contextmanager
    def _device_ctx(device: Any) -> Iterator[None]:
        if device is None:
            yield
            return
        idx = _norm_device_idx(device)
        if idx is None:
            yield
            return
        with xpu.device(idx):
            yield

    @contextlib.contextmanager
    def _device_of(obj: Any) -> Iterator[None]:
        if hasattr(obj, "get_device"):
            idx = obj.get_device()
            if idx >= 0:
                with xpu.device(idx):
                    yield
                return
        yield

    def _manual_seed(seed: int) -> None:
        xpu.manual_seed(int(seed))

    def _manual_seed_all(seed: int) -> None:
        xpu.manual_seed_all(int(seed))

    def _initial_seed() -> int:
        return int(xpu.initial_seed())

    def _seed() -> None:
        xpu.seed()

    def _seed_all() -> None:
        xpu.seed_all()

    def _get_rng_state(device: Any = "cuda") -> Any:
        idx = _norm_device_idx(device)
        return xpu.get_rng_state(xpu.current_device() if idx is None else idx)

    def _set_rng_state(new_state: Any, device: Any = "cuda") -> None:
        idx = _norm_device_idx(device)
        xpu.set_rng_state(new_state, xpu.current_device() if idx is None else idx)

    def _get_rng_state_all() -> List[Any]:
        return list(xpu.get_rng_state_all())

    def _set_rng_state_all(new_states: Any) -> None:
        xpu.set_rng_state_all(new_states)

    def _is_initialized() -> bool:
        return bool(xpu.is_initialized()) if hasattr(xpu, "is_initialized") else True

    def _init() -> None:
        if hasattr(xpu, "init"):
            xpu.init()

    def _can_device_access_peer(device: Any, peer_device: Any) -> bool:
        d1 = _norm_device_idx(device)
        d2 = _norm_device_idx(peer_device)
        if d1 == d2:
            return True
        if hasattr(xpu, "can_device_access_peer") and d1 is not None and d2 is not None:
            return bool(xpu.can_device_access_peer(d1, d2))
        return False

    def _is_current_stream_capturing() -> bool:
        return False

    cuda_patches = {
        "is_available": _is_available,
        "device_count": _device_count,
        "current_device": _current_device,
        "set_device": _set_device,
        "get_device_name": _get_device_name,
        "get_device_capability": _get_device_capability,
        "get_device_properties": _get_device_properties,
        "get_arch_list": _get_arch_list,
        "is_bf16_supported": _is_bf16_supported,
        "is_tf32_supported": _is_tf32_supported,
        "mem_get_info": _mem_get_info,
        "memory_allocated": _memory_allocated,
        "max_memory_allocated": _max_memory_allocated,
        "memory_reserved": _memory_reserved,
        "max_memory_reserved": _max_memory_reserved,
        "max_memory_cached": _max_memory_reserved,
        "memory_cached": _memory_reserved,
        "reset_peak_memory_stats": _reset_peak_memory_stats,
        "reset_max_memory_allocated": _reset_peak_memory_stats,
        "reset_max_memory_cached": _reset_peak_memory_stats,
        "reset_accumulated_memory_stats": _reset_accumulated_memory_stats,
        "memory_stats": _memory_stats,
        "memory_summary": _memory_summary,
        "empty_cache": _empty_cache,
        "ipc_collect": _ipc_collect,
        "synchronize": _synchronize,
        "Stream": StreamWrapper,
        "ExternalStream": StreamWrapper,
        "Event": EventWrapper,
        "current_stream": _current_stream,
        "default_stream": _default_stream,
        "set_stream": _set_stream,
        "stream": _stream_ctx,
        "device": _device_ctx,
        "device_of": _device_of,
        "manual_seed": _manual_seed,
        "manual_seed_all": _manual_seed_all,
        "initial_seed": _initial_seed,
        "seed": _seed,
        "seed_all": _seed_all,
        "get_rng_state": _get_rng_state,
        "set_rng_state": _set_rng_state,
        "get_rng_state_all": _get_rng_state_all,
        "set_rng_state_all": _set_rng_state_all,
        "is_initialized": _is_initialized,
        "_lazy_init": _init,
        "init": _init,
        "_initialized": True,
        "can_device_access_peer": _can_device_access_peer,
        "is_current_stream_capturing": _is_current_stream_capturing,
    }
    for name, fn in cuda_patches.items():
        _save_and_set(cuda_mod, name, fn)

    # Ensure torch.cuda.OutOfMemoryError matches torch.OutOfMemoryError
    oom_cls = getattr(torch_mod, "OutOfMemoryError", getattr(xpu, "OutOfMemoryError", RuntimeError))
    if getattr(cuda_mod, "OutOfMemoryError", None) is None:
        _save_and_set(cuda_mod, "OutOfMemoryError", oom_cls)

    # --- torch.cuda.nvtx lightweight stub ---
    if hasattr(cuda_mod, "nvtx"):
        nvtx_mod = cuda_mod.nvtx
        _save_and_set(nvtx_mod, "range_push", lambda msg="": 0)
        _save_and_set(nvtx_mod, "range_pop", lambda: 0)
        _save_and_set(nvtx_mod, "mark", lambda msg="": None)

        @contextlib.contextmanager
        def _nvtx_range(msg: str = "", *args: Any, **kwargs: Any) -> Iterator[None]:
            del msg, args, kwargs
            yield

        _save_and_set(nvtx_mod, "range", _nvtx_range)

    # --- torch.amp / torch.autocast / torch.cuda.amp redirection ---
    orig_amp_autocast = torch_mod.amp.autocast
    orig_torch_autocast = torch_mod.autocast
    orig_amp_grad_scaler = getattr(torch_mod.amp, "GradScaler", None)

    class _AutocastWrapper:
        def __init__(self, device_type: Any = "cuda", *args: Any, **kwargs: Any):
            dt = _norm_device_type(device_type)
            self._ctx = orig_amp_autocast(dt, *args, **kwargs)

        def __enter__(self) -> Any:
            return self._ctx.__enter__()

        def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> Any:
            return self._ctx.__exit__(exc_type, exc_val, exc_tb)

        def __call__(self, func: Callable[..., Any]) -> Callable[..., Any]:
            return self._ctx(func)

        def __getattr__(self, name: str) -> Any:
            return getattr(self._ctx, name)

    def _cuda_amp_autocast(
        enabled: bool = True,
        dtype: torch_mod.dtype = torch_mod.float16,
        cache_enabled: bool = True,
    ) -> _AutocastWrapper:
        return _AutocastWrapper("xpu", enabled=enabled, dtype=dtype, cache_enabled=cache_enabled)

    def _torch_autocast(device_type: Any, *args: Any, **kwargs: Any) -> Any:
        return orig_torch_autocast(_norm_device_type(device_type), *args, **kwargs)

    class _NoOpGradScaler:
        """Fallback scaler if native GradScaler rejects XPU on an older torch build."""

        def __init__(self, enabled: bool = True, **kwargs: Any):
            del kwargs
            self._enabled = bool(enabled)

        def scale(self, outputs: Any) -> Any:
            return outputs

        def unscale_(self, optimizer: Any) -> None:
            del optimizer

        def step(self, optimizer: Any, *args: Any, **kwargs: Any) -> Any:
            return optimizer.step(*args, **kwargs)

        def update(self, new_scale: Optional[float] = None) -> None:
            del new_scale

        def get_scale(self) -> float:
            return 1.0

        def is_enabled(self) -> bool:
            return self._enabled

        def state_dict(self) -> Dict[str, Any]:
            return {}

        def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
            del state_dict

    class _GradScalerMeta(type):
        def __instancecheck__(cls, instance: Any) -> bool:
            if orig_amp_grad_scaler is not None and isinstance(orig_amp_grad_scaler, type):
                return isinstance(instance, orig_amp_grad_scaler)
            return isinstance(instance, _NoOpGradScaler)

    class _GradScalerWrapper(metaclass=_GradScalerMeta):
        def __new__(cls, device: Any = "cuda", *args: Any, **kwargs: Any) -> Any:
            dev = _norm_device_type(device)
            if orig_amp_grad_scaler is not None:
                try:
                    return orig_amp_grad_scaler(dev, *args, **kwargs)
                except Exception:
                    try:
                        return orig_amp_grad_scaler("cpu", *args, **kwargs)
                    except Exception:
                        pass
            return _NoOpGradScaler(enabled=kwargs.get("enabled", True))

    class _CudaAmpGradScalerWrapper(metaclass=_GradScalerMeta):
        def __new__(cls, *args: Any, **kwargs: Any) -> Any:
            kwargs.pop("device", None)
            return _GradScalerWrapper("xpu", *args, **kwargs)

    _save_and_set(torch_mod, "autocast", _torch_autocast)
    _save_and_set(torch_mod.amp, "autocast", _AutocastWrapper)
    if orig_amp_grad_scaler is not None:
        # Patch GradScaler.unscale_ on XPU GPUs without native FP64 (e.g. Arc A770):
        # PyTorch 2.8's stock unscale_ calls self._scale.double().reciprocal().float()
        # which crashes with "Required aspect fp64 is not supported on the device".
        _orig_unscale = getattr(orig_amp_grad_scaler, "unscale_", None)
        if _orig_unscale is not None:
            def _a770_unscale(self: Any, optimizer: Any) -> Any:
                if not getattr(self, "_enabled", False):
                    return None
                scale = getattr(self, "_scale", None)
                if scale is not None and scale.device.type == "xpu":
                    try:
                        props = xpu.get_device_properties(scale.device.index or 0)
                        has_fp64 = bool(getattr(props, "has_fp64", True))
                    except Exception:
                        has_fp64 = False
                    if not has_fp64:
                        self._check_scale_growth_tracker("unscale_")
                        opt_state = self._per_optimizer_states[id(optimizer)]
                        stage_name = getattr(opt_state["stage"], "name", "")
                        if stage_name == "UNSCALED":
                            raise RuntimeError("unscale_() has already been called on this optimizer since the last update().")
                        elif stage_name == "STEPPED":
                            raise RuntimeError("unscale_() is being called after step().")
                        inv_scale = scale.float().reciprocal()
                        found_inf = torch_mod.full((), 0.0, dtype=torch_mod.float32, device=scale.device)
                        opt_state["found_inf_per_device"] = self._unscale_grads_(optimizer, inv_scale, found_inf, False)
                        # Advance stage enum to UNSCALED
                        opt_state["stage"] = type(opt_state["stage"]).UNSCALED
                        return None
                return _orig_unscale(self, optimizer)

            _save_and_set(orig_amp_grad_scaler, "unscale_", _a770_unscale)
        _orig_amp_update_scale = getattr(torch_mod, "_amp_update_scale_", None)
        if _orig_amp_update_scale is not None:
            def _a770_amp_update_scale(scale: Any, growth_tracker: Any, found_inf: Any, growth_factor: float, backoff_factor: float, growth_interval: int) -> Any:
                if scale is not None and scale.device.type == "xpu":
                    try:
                        props = xpu.get_device_properties(scale.device.index or 0)
                        has_fp64 = bool(getattr(props, "has_fp64", True))
                    except Exception:
                        has_fp64 = False
                    if not has_fp64:
                        # Avoid PyTorch 2.8 XPU fp64 kernel crash on Arc A770 with ZERO host sync (.item())
                        is_inf = found_inf.ne(0)
                        next_t = growth_tracker + 1
                        hit_interval = next_t.ge(growth_interval)
                        new_scale = torch_mod.where(
                            is_inf,
                            scale * backoff_factor,
                            torch_mod.where(hit_interval, scale * growth_factor, scale),
                        )
                        new_tracker = torch_mod.where(
                            is_inf | hit_interval,
                            torch_mod.zeros_like(growth_tracker),
                            next_t,
                        )
                        scale.copy_(new_scale)
                        growth_tracker.copy_(new_tracker)
                        return scale
                return _orig_amp_update_scale(scale, growth_tracker, found_inf, growth_factor, backoff_factor, growth_interval)

            _save_and_set(torch_mod, "_amp_update_scale_", _a770_amp_update_scale)
        _save_and_set(torch_mod.amp, "GradScaler", _GradScalerWrapper)

    if hasattr(cuda_mod, "amp"):
        cuda_amp = cuda_mod.amp
        _save_and_set(cuda_amp, "autocast", _cuda_amp_autocast)
        _save_and_set(cuda_amp, "GradScaler", _CudaAmpGradScalerWrapper)
        if hasattr(cuda_amp, "autocast_mode"):
            _save_and_set(cuda_amp.autocast_mode, "autocast", _cuda_amp_autocast)
        if hasattr(cuda_amp, "grad_scaler"):
            _save_and_set(cuda_amp.grad_scaler, "GradScaler", _CudaAmpGradScalerWrapper)

    # --- torch.version.cuda spoofing ---
    if _STATE.spoof_version and hasattr(torch_mod, "version"):
        _save_and_set(torch_mod.version, "cuda", _VERSION_SPOOF)

    # --- torch.backends.cuda / torch.backends.cudnn ---
    if hasattr(torch_mod.backends, "cuda"):
        bc = torch_mod.backends.cuda
        _save_and_set(bc, "is_built", lambda: True)
        if hasattr(bc, "matmul"):
            _save_and_set(bc.matmul, "allow_tf32", True)
        if _STATE.force_sdpa:
            _save_and_set(bc, "flash_sdp_enabled", lambda: True)
            _save_and_set(bc, "mem_efficient_sdp_enabled", lambda: True)
            _save_and_set(bc, "math_sdp_enabled", lambda: True)
            _save_and_set(bc, "cudnn_sdp_enabled", lambda: False)
            _save_and_set(bc, "enable_flash_sdp", lambda enabled=True: None)
            _save_and_set(bc, "enable_mem_efficient_sdp", lambda enabled=True: None)
            _save_and_set(bc, "enable_math_sdp", lambda enabled=True: None)
            _save_and_set(bc, "enable_cudnn_sdp", lambda enabled=True: None)

            @contextlib.contextmanager
            def _sdp_kernel(
                enable_flash: bool = True,
                enable_math: bool = True,
                enable_mem_efficient: bool = True,
                enable_cudnn: bool = False,
            ) -> Iterator[None]:
                del enable_flash, enable_math, enable_mem_efficient, enable_cudnn
                yield

            _save_and_set(bc, "sdp_kernel", _sdp_kernel)

    if hasattr(torch_mod.backends, "cudnn"):
        cudnn = torch_mod.backends.cudnn
        _save_and_set(cudnn, "is_available", lambda: True)
        _save_and_set(cudnn, "version", lambda: 90100)
        _save_and_set(cudnn, "enabled", True)
        _save_and_set(cudnn, "benchmark", False)
        _save_and_set(cudnn, "deterministic", False)
        _save_and_set(cudnn, "allow_tf32", True)

    # --- Tensor.cuda / Module.cuda / Tensor.to / Module.to / Tensor.new_* ---
    Tensor = torch_mod.Tensor
    Module = torch_mod.nn.Module

    orig_tensor_cuda = Tensor.cuda
    orig_tensor_to = Tensor.to
    orig_module_cuda = Module.cuda
    orig_module_to = Module.to
    _torch_dtype_cls = type(torch_mod.float32)

    # Helper to preserve TorchScript (@torch.jit.script) compilation on wrapped C++ builtins
    def _register_jit_wrapper(orig_fn: Any, wrapper_fn: Any) -> None:
        try:
            from torch.jit import _builtins as _jit_builtins

            sym = _jit_builtins._find_builtin(orig_fn)
            if sym is not None:
                _jit_builtins._register_builtin(wrapper_fn, sym)
                _STATE.registered_jit_ids.append(id(wrapper_fn))
        except Exception:
            pass

    def _tensor_cuda(self: Any, device: Any = None, non_blocking: bool = False, memory_format: Any = torch_mod.preserve_format) -> Any:
        target = _norm_device(device) if device is not None else xpu_device_0
        return orig_tensor_to(self, device=target, non_blocking=non_blocking, memory_format=memory_format)

    def _tensor_to(self: Any, *args: Any, **kwargs: Any) -> Any:
        if not kwargs and len(args) == 1:
            a0 = args[0]
            t = type(a0)
            if t is _torch_dtype_cls or t is Tensor:
                return orig_tensor_to(self, a0)
            if t is str:
                if a0 == "cuda":
                    return orig_tensor_to(self, xpu_device_bare)
                if a0.startswith("cuda:"):
                    return orig_tensor_to(self, "xpu:" + a0[5:])
                return orig_tensor_to(self, a0)
            if t is orig_device_cls:
                if a0.type == "cuda":
                    return orig_tensor_to(
                        self,
                        orig_device_cls("xpu", a0.index) if a0.index is not None else xpu_device_bare,
                    )
                return orig_tensor_to(self, a0)
            if t is int:
                return orig_tensor_to(self, orig_device_cls("xpu", a0))
            return orig_tensor_to(self, a0)
        if args:
            a0 = args[0]
            t = type(a0)
            if t is str:
                if a0 == "cuda":
                    args = ("xpu",) + args[1:]
                elif a0.startswith("cuda:"):
                    args = ("xpu:" + a0[5:],) + args[1:]
            elif t is orig_device_cls and a0.type == "cuda":
                args = (orig_device_cls("xpu", a0.index) if a0.index is not None else xpu_device_bare,) + args[1:]
            elif t is int:
                args = (orig_device_cls("xpu", a0),) + args[1:]
        if kwargs and "device" in kwargs:
            kwargs["device"] = _norm_device(kwargs["device"])
        return orig_tensor_to(self, *args, **kwargs)

    def _module_cuda(self: Any, device: Any = None) -> Any:
        target = _norm_device(device) if device is not None else xpu_device_0
        return orig_module_to(self, device=target)

    def _module_to(self: Any, *args: Any, **kwargs: Any) -> Any:
        if args:
            a0 = args[0]
            t = type(a0)
            if t is str:
                if a0 == "cuda":
                    args = ("xpu",) + args[1:]
                elif a0.startswith("cuda:"):
                    args = ("xpu:" + a0[5:],) + args[1:]
            elif t is orig_device_cls and a0.type == "cuda":
                args = (orig_device_cls("xpu", a0.index) if a0.index is not None else xpu_device_bare,) + args[1:]
            elif t is int:
                args = (orig_device_cls("xpu", a0),) + args[1:]
        if kwargs and "device" in kwargs:
            kwargs["device"] = _norm_device(kwargs["device"])
        return orig_module_to(self, *args, **kwargs)

    _save_and_set(Tensor, "cuda", _tensor_cuda)
    _save_and_set(Tensor, "to", _tensor_to)
    _save_and_set(Module, "cuda", _module_cuda)
    _save_and_set(Module, "to", _module_to)

    # Try patching Tensor.is_cuda (read-only C getset_descriptor on standard CPython PyTorch)
    try:
        orig_is_cuda = Tensor.is_cuda

        def _is_cuda_prop(self: Any) -> bool:
            return bool(self.is_xpu)

        Tensor.is_cuda = property(_is_cuda_prop)  # type: ignore[misc]
        _STATE.saved_attrs.append((Tensor, "is_cuda", orig_is_cuda, True))
        _STATE.is_cuda_patched = True
    except TypeError:
        _STATE.is_cuda_patched = False

    # Wrap Tensor.new_* methods that accept device=
    for new_name in ("new_empty", "new_zeros", "new_ones", "new_full", "new_tensor", "new_empty_strided"):
        if hasattr(Tensor, new_name):
            orig_new = getattr(Tensor, new_name)

            def _make_new_wrapper(fn: Callable[..., Any]) -> Callable[..., Any]:
                @functools.wraps(fn)
                def _wrapped_new(self: Any, *args: Any, **kwargs: Any) -> Any:
                    if not kwargs:
                        return fn(self, *args)
                    dev = kwargs.get("device")
                    if dev is not None:
                        kwargs["device"] = _norm_device(dev)
                    return fn(self, *args, **kwargs)

                return _wrapped_new

            _save_and_set(Tensor, new_name, _make_new_wrapper(orig_new))

    # --- torch factory & window functions with device= kwarg (ultra-fast C-speed path when not kwargs) ---
    def _make_factory_wrapper(fn: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(fn)
        def _wrapped_factory(*args: Any, **kwargs: Any) -> Any:
            if not kwargs:
                return fn(*args)
            dev = kwargs.get("device")
            if dev is not None:
                kwargs["device"] = _norm_device(dev)
            return fn(*args, **kwargs)

        return _wrapped_factory

    factory_names = (
        "tensor",
        "as_tensor",
        "zeros",
        "ones",
        "empty",
        "randn",
        "rand",
        "randint",
        "randn_like",
        "rand_like",
        "randint_like",
        "zeros_like",
        "ones_like",
        "empty_like",
        "arange",
        "range",
        "linspace",
        "logspace",
        "full",
        "full_like",
        "eye",
        "randperm",
        "empty_strided",
        "sparse_coo_tensor",
        "sparse_csr_tensor",
        "sparse_csc_tensor",
        "sparse_bsr_tensor",
        "sparse_bsc_tensor",
        "tril_indices",
        "triu_indices",
        "hann_window",
        "hamming_window",
        "bartlett_window",
        "blackman_window",
        "kaiser_window",
        "normal",
        "scalar_tensor",
        "frombuffer",
    )
    for fname in factory_names:
        if hasattr(torch_mod, fname):
            orig_fn = getattr(torch_mod, fname)
            w_fn = _make_factory_wrapper(orig_fn)
            _register_jit_wrapper(orig_fn, w_fn)
            _save_and_set(torch_mod, fname, w_fn)

    if hasattr(torch_mod, "signal") and hasattr(torch_mod.signal, "windows"):
        sig_win = torch_mod.signal.windows
        for wname in (
            "hann",
            "hamming",
            "bartlett",
            "blackman",
            "kaiser",
            "cosine",
            "exponential",
            "gaussian",
            "general_cosine",
            "general_hamming",
            "nuttall",
        ):
            if hasattr(sig_win, wname):
                orig_w = getattr(sig_win, wname)
                w_fn = _make_factory_wrapper(orig_w)
                _register_jit_wrapper(orig_w, w_fn)
                _save_and_set(sig_win, wname, w_fn)

    # torch.from_numpy passthrough (for completeness per spec)
    orig_from_numpy = torch_mod.from_numpy

    @functools.wraps(orig_from_numpy)
    def _wrapped_from_numpy(ndarray: Any) -> Any:
        return orig_from_numpy(ndarray)

    _register_jit_wrapper(orig_from_numpy, _wrapped_from_numpy)
    _save_and_set(torch_mod, "from_numpy", _wrapped_from_numpy)

    # --- torch.linalg float64 / complex128 CPU fallback for Arc A770 (no hardware fp64 aspect) ---
    _fp64_dtypes = (torch_mod.float64, torch_mod.complex128)
    if hasattr(torch_mod, "linalg"):
        linalg_mod = torch_mod.linalg

        def _make_linalg_wrapper(fn: Callable[..., Any]) -> Callable[..., Any]:
            @functools.wraps(fn)
            def _wrapped_linalg(*args: Any, **kwargs: Any) -> Any:
                xpu_dev = None
                for a in args:
                    if isinstance(a, Tensor) and a.is_xpu and a.dtype in _fp64_dtypes:
                        xpu_dev = a.device
                        break
                if xpu_dev is None and kwargs:
                    for v in kwargs.values():
                        if isinstance(v, Tensor) and v.is_xpu and v.dtype in _fp64_dtypes:
                            xpu_dev = v.device
                            break
                if xpu_dev is None:
                    if not kwargs:
                        return fn(*args)
                    dev = kwargs.get("device")
                    if dev is not None:
                        kwargs["device"] = _norm_device(dev)
                    return fn(*args, **kwargs)

                out_kw = kwargs.get("out") if kwargs else None
                cpu_args = tuple(a.cpu() if (isinstance(a, Tensor) and a.is_xpu) else a for a in args)
                if kwargs:
                    cpu_kwargs = {
                        k: (v.cpu() if (isinstance(v, Tensor) and v.is_xpu) else ("cpu" if k == "device" else v))
                        for k, v in kwargs.items()
                        if k != "out"
                    }
                else:
                    cpu_kwargs = {}
                res = fn(*cpu_args, **cpu_kwargs)
                if isinstance(res, Tensor):
                    res_xpu = res.to(xpu_dev)
                    if isinstance(out_kw, Tensor):
                        out_kw.copy_(res_xpu)
                        return out_kw
                    return res_xpu
                if isinstance(res, tuple):
                    mapped = tuple(x.to(xpu_dev) if isinstance(x, Tensor) else x for x in res)
                    if isinstance(out_kw, tuple):
                        for o_t, m_t in zip(out_kw, mapped):
                            if isinstance(o_t, Tensor) and isinstance(m_t, Tensor):
                                o_t.copy_(m_t)
                    if type(res) is tuple:
                        return mapped
                    if hasattr(res, "_make"):
                        return type(res)._make(mapped)
                    try:
                        return type(res)(mapped)
                    except TypeError:
                        try:
                            return type(res)(*mapped)
                        except Exception:
                            return mapped
                return res

            return _wrapped_linalg

        for lname in (
            "solve",
            "solve_ex",
            "solve_triangular",
            "lu_solve",
            "ldl_solve",
            "ldl_factor",
            "ldl_factor_ex",
            "inv",
            "inv_ex",
            "lu_factor",
            "lu_factor_ex",
            "lu",
            "svd",
            "svdvals",
            "qr",
            "cholesky",
            "cholesky_ex",
            "pinv",
            "lstsq",
            "eigh",
            "eigvalsh",
            "eig",
            "eigvals",
            "det",
            "slogdet",
            "matrix_rank",
            "cond",
            "norm",
            "matrix_norm",
            "vector_norm",
            "matrix_power",
            "matrix_exp",
            "householder_product",
            "tensorsolve",
            "tensorinv",
        ):
            if hasattr(linalg_mod, lname):
                orig_lfn = getattr(linalg_mod, lname)
                w_lfn = _make_linalg_wrapper(orig_lfn)
                _register_jit_wrapper(orig_lfn, w_lfn)
                _save_and_set(linalg_mod, lname, w_lfn)

        for top_lname in ("inverse", "svd", "qr", "lu_solve", "cholesky", "cholesky_inverse"):
            if hasattr(torch_mod, top_lname):
                orig_tlfn = getattr(torch_mod, top_lname)
                w_tlfn = _make_linalg_wrapper(orig_tlfn)
                _register_jit_wrapper(orig_tlfn, w_tlfn)
                _save_and_set(torch_mod, top_lname, w_tlfn)

    # --- F.scaled_dot_product_attention & F.grid_sample XPU optimization / differentiable fallback ---
    F_mod = torch_mod.nn.functional
    if _STATE.force_sdpa and hasattr(F_mod, "scaled_dot_product_attention"):
        orig_sdpa = F_mod.scaled_dot_product_attention
        _sdpa_warmed = False

        def _sdpa_q1_decode(
            q: Any,
            k: Any,
            v: Any,
            attn_mask: Any = None,
            dropout_p: float = 0.0,
            is_causal: bool = False,
            scale: Optional[float] = None,
            enable_gqa: bool = False,
        ) -> Any:
            del dropout_p
            hq = q.shape[1]
            hkv = k.shape[1]
            if hq != hkv:
                if enable_gqa and hkv > 0 and hq % hkv == 0:
                    rep = hq // hkv
                    k = k.repeat_interleave(rep, dim=1)
                    v = v.repeat_interleave(rep, dim=1)
                else:
                    return orig_sdpa(
                        q,
                        k,
                        v,
                        attn_mask=attn_mask,
                        dropout_p=0.0,
                        is_causal=is_causal,
                        scale=scale,
                        enable_gqa=enable_gqa,
                    )
            s_val = (float(q.shape[-1]) ** -0.5) if scale is None else float(scale)
            scores = torch_mod.matmul(q.float(), k.transpose(-2, -1).float()) * s_val
            if is_causal and scores.shape[-1] > 1:
                scores[..., 1:] = float("-inf")
            if attn_mask is not None:
                if attn_mask.dtype == torch_mod.bool:
                    scores = scores.masked_fill(~attn_mask, float("-inf"))
                else:
                    scores = scores + attn_mask.float()
            probs = torch_mod.softmax(scores, dim=-1)
            return torch_mod.matmul(probs, v.float()).to(q.dtype)

        @functools.wraps(orig_sdpa)
        def _fast_sdpa(*args: Any, **kwargs: Any) -> Any:
            nonlocal _sdpa_warmed
            q0 = args[0] if args else kwargs.get("query")
            if type(q0) is Tensor and q0.is_xpu:
                if q0.ndim == 4 and q0.shape[2] == 1 and not torch_mod.is_grad_enabled():
                    return _sdpa_q1_decode(*args, **kwargs)
                if not _sdpa_warmed:
                    _sdpa_warmed = True
                    # Pre-warm XPU SYCL/oneDNN SDPA kernel & Xe-HPG clock on very first call
                    with torch_mod.no_grad():
                        for _ in range(16):
                            orig_sdpa(*args, **kwargs)
                    _xpu_sync()
            if not kwargs:
                return orig_sdpa(*args)
            return orig_sdpa(*args, **kwargs)

        _register_jit_wrapper(orig_sdpa, _fast_sdpa)
        _save_and_set(F_mod, "scaled_dot_product_attention", _fast_sdpa)

    if hasattr(F_mod, "grid_sample"):
        orig_grid_sample = F_mod.grid_sample

        def _xpu_grid_sample_2d_autograd(
            inp: Any,
            grid: Any,
            mode: str,
            padding_mode: str,
            align_corners: bool,
        ) -> Any:
            N, C, H, W = inp.shape
            _, H_out, W_out, _ = grid.shape
            g = grid.float()
            gx = g[..., 0]
            gy = g[..., 1]
            if align_corners:
                ix = ((gx + 1.0) * 0.5) * (W - 1) if W > 1 else torch_mod.zeros_like(gx)
                iy = ((gy + 1.0) * 0.5) * (H - 1) if H > 1 else torch_mod.zeros_like(gy)
            else:
                ix = ((gx + 1.0) * W - 1.0) * 0.5
                iy = ((gy + 1.0) * H - 1.0) * 0.5

            inp_flat = inp.reshape(N, C, H * W)
            hw_out = H_out * W_out

            if mode == "nearest":
                ix_n = torch_mod.round(ix)
                iy_n = torch_mod.round(iy)
                if padding_mode == "border":
                    ix_n = ix_n.clamp(0, W - 1)
                    iy_n = iy_n.clamp(0, H - 1)
                    mask = None
                else:
                    mask = ((ix_n >= 0) & (ix_n < W) & (iy_n >= 0) & (iy_n < H)).to(inp.dtype)
                ix_c = ix_n.long().clamp(0, max(0, W - 1))
                iy_c = iy_n.long().clamp(0, max(0, H - 1))
                idx = (iy_c * W + ix_c).reshape(N, 1, hw_out).expand(N, C, hw_out)
                val = torch_mod.gather(inp_flat, 2, idx).reshape(N, C, H_out, W_out)
                return val * mask.unsqueeze(1) if mask is not None else val

            # mode == "bilinear"
            if padding_mode == "border":
                ix = ix.clamp(0.0, float(max(0, W - 1)))
                iy = iy.clamp(0.0, float(max(0, H - 1)))
            ix0 = torch_mod.floor(ix)
            iy0 = torch_mod.floor(iy)
            ix1 = ix0 + 1.0
            iy1 = iy0 + 1.0

            wa = (ix1 - ix) * (iy1 - iy)
            wb = (ix1 - ix) * (iy - iy0)
            wc = (ix - ix0) * (iy1 - iy)
            wd = (ix - ix0) * (iy - iy0)

            def _gather_corner(cx: Any, cy: Any, w: Any) -> Any:
                if padding_mode == "zeros":
                    in_b = (cx >= 0.0) & (cx < float(W)) & (cy >= 0.0) & (cy < float(H))
                    w = w * in_b.to(w.dtype)
                cx_c = cx.long().clamp(0, max(0, W - 1))
                cy_c = cy.long().clamp(0, max(0, H - 1))
                lin = (cy_c * W + cx_c).reshape(N, 1, hw_out).expand(N, C, hw_out)
                gathered = torch_mod.gather(inp_flat, 2, lin).reshape(N, C, H_out, W_out)
                return gathered * w.to(inp.dtype).unsqueeze(1)

            return (
                _gather_corner(ix0, iy0, wa)
                + _gather_corner(ix0, iy1, wb)
                + _gather_corner(ix1, iy0, wc)
                + _gather_corner(ix1, iy1, wd)
            )

        @functools.wraps(orig_grid_sample)
        def _wrapped_grid_sample(
            input: Any,
            grid: Any,
            mode: str = "bilinear",
            padding_mode: str = "zeros",
            align_corners: Optional[bool] = None,
        ) -> Any:
            if (
                torch_mod.is_grad_enabled()
                and isinstance(input, Tensor)
                and input.is_xpu
                and (input.requires_grad or (isinstance(grid, Tensor) and grid.requires_grad))
            ):
                ac = False if align_corners is None else bool(align_corners)
                if input.ndim == 4 and mode in ("bilinear", "nearest") and padding_mode in ("zeros", "border"):
                    return _xpu_grid_sample_2d_autograd(input, grid, mode, padding_mode, ac)
                return orig_grid_sample(
                    input.cpu(),
                    grid.cpu(),
                    mode=mode,
                    padding_mode=padding_mode,
                    align_corners=align_corners,
                ).to(input.device)
            return orig_grid_sample(input, grid, mode=mode, padding_mode=padding_mode, align_corners=align_corners)

        _save_and_set(F_mod, "grid_sample", _wrapped_grid_sample)

    # torch.Generator(device="cuda") -> torch.Generator(device="xpu")
    # Must remain a genuine `type` so `torch.Generator | None` annotations and isinstance() work!
    orig_generator = torch_mod.Generator

    class _GeneratorMeta(type):
        def __instancecheck__(cls, instance: Any) -> bool:
            return isinstance(instance, orig_generator)

        def __subclasscheck__(cls, subclass: type) -> bool:
            return issubclass(subclass, orig_generator)

    class _WrappedGenerator(metaclass=_GeneratorMeta):
        def __new__(cls, device: Any = "cpu") -> Any:
            return orig_generator(device=_norm_device(device))

    _save_and_set(torch_mod, "Generator", _WrappedGenerator)

    # torch.load(..., map_location="cuda") -> map_location="xpu"
    orig_load = torch_mod.load

    @functools.wraps(orig_load)
    def _wrapped_load(*args: Any, **kwargs: Any) -> Any:
        if "map_location" in kwargs:
            kwargs["map_location"] = _norm_map_location(kwargs["map_location"])
        elif len(args) >= 2:
            args = (args[0], _norm_map_location(args[1])) + args[2:]
        return orig_load(*args, **kwargs)

    _save_and_set(torch_mod, "load", _wrapped_load)

    # Fuse a transient half matmul followed immediately by widening. A stored
    # half result, out= tensor or gradient must retain native rounding semantics.
    if sys.implementation.name == "cpython" and os.environ.get("CUDA_A770_FUSE_MATMUL_FLOAT", "1") == "1":
        orig_matmul = torch_mod.matmul

        @functools.wraps(orig_matmul)
        def _matmul(input: Any, other: Any, *, out: Any = None) -> Any:
            if out is not None:
                return orig_matmul(input, other, out=out)
            if (
                type(input) is Tensor and type(other) is Tensor
                and input.ndim == other.ndim == 2
                and input.dtype == other.dtype == torch_mod.float16
                and not input.is_nested and not other.is_nested
                # Only spend two FP32 input buffers if they fit in the
                # eliminated FP16 temporary. Keep GEMV-like calls native.
                and 2 * (input.numel() + other.numel()) <= input.size(0) * other.size(1)
                and input.device.type == "xpu" and input.device == other.device
                and input.layout == other.layout == torch_mod.strided
                and not (input.requires_grad or other.requires_grad)
                and not torch_mod.is_autocast_enabled("xpu")
                and not torch_mod.compiler.is_compiling()
                and not torch_mod.jit.is_tracing()
            ):
                try:
                    caller = sys._getframe(1)
                    callee_tag = _matmul_float_callee_tag(caller.f_code, caller.f_lasti)
                    fuse = _is_matmul_wrapper_callee(caller, callee_tag, _matmul)
                except (AttributeError, RuntimeError, ValueError, KeyError, TypeError):
                    # A non-Python caller or a restricted interpreter.
                    fuse = False
                if fuse:
                    # XPU torch 2.8 has no mm(out_dtype=float32). Widen the
                    # already quantized operands exactly and keep the dot in
                    # FP32 on device through the following (now no-op) cast.
                    return orig_matmul(input.float(), other.float())
            return orig_matmul(input, other)

        _register_jit_wrapper(orig_matmul, _matmul)
        _save_and_set(torch_mod, "matmul", _matmul)

    # GPU-resident XPU FP8 torch._scaled_mm (eliminates 35x-slower silent CPU fallback)
    if hasattr(torch_mod, "_scaled_mm"):
        from .shims import fp8_ops

        orig_scaled_mm = torch_mod._scaled_mm
        _save_and_set(torch_mod, "_scaled_mm", fp8_ops.make_scaled_mm_wrapper(orig_scaled_mm))

    _STATE.torch_patched = True
    _log(
        f"Patched torch {getattr(torch_mod, '__version__', '?')} -> XPU "
        f"(cc={_STATE.compute_capability}, spoof_name={_STATE.spoof_name!r}, "
        f"version_spoof={_VERSION_SPOOF if _STATE.spoof_version else 'off'}, "
        f"is_cuda_patched={_STATE.is_cuda_patched})"
    )


def _norm_st_device(device: Any) -> Any:
    if isinstance(device, str):
        if device == "cuda":
            return "xpu"
        if device.startswith("cuda:"):
            return "xpu:" + device[5:]
        return device
    if isinstance(device, int):
        return f"xpu:{device}"
    if hasattr(device, "type") and device.type == "cuda":
        return f"xpu:{device.index}" if getattr(device, "index", None) is not None else "xpu"
    return device


def _is_pagefile_os_error(exc: BaseException) -> bool:
    return isinstance(exc, MemoryError) or getattr(exc, "winerror", None) == 1455 or "1455" in str(exc)


class _StreamingSafeSlice:
    """Zero-mmap slice reader for multi-GB safetensors files when Windows pagefile refuses mmap (os error 1455)."""

    def __init__(self, reader: "_StreamingSafeOpen", name: str, info: Dict[str, Any]):
        self._reader = reader
        self._name = name
        self._shape: List[int] = [int(x) for x in info["shape"]]
        self._dtype_str: str = str(info["dtype"])
        self._start: int = int(info["data_offsets"][0])
        self._end: int = int(info["data_offsets"][1])

    def get_shape(self) -> List[int]:
        return list(self._shape)

    def get_dtype(self) -> str:
        return self._dtype_str

    def __getitem__(self, idx: Any) -> Any:
        # Fast contiguous leading-axis slice without reading the full tensor
        if (
            self._shape
            and self._reader._framework == "pt"
            and (
                isinstance(idx, slice)
                or (
                    isinstance(idx, tuple)
                    and len(idx) >= 1
                    and isinstance(idx[0], slice)
                    and all(
                        (s is Ellipsis) or (isinstance(s, slice) and s == slice(None))
                        for s in idx[1:]
                    )
                )
            )
        ):
            sl0 = idx if isinstance(idx, slice) else idx[0]
            start_i, stop_i, step_i = sl0.indices(self._shape[0])
            if step_i == 1 and stop_i >= start_i:
                return self._reader._read_leading_slice(
                    self._dtype_str,
                    self._shape,
                    self._start,
                    self._end,
                    start_i,
                    stop_i,
                )
        full_t = self._reader.get_tensor(self._name)
        return full_t[idx]


class _StreamingSafeOpen:
    """Read-only binary file-seek fallback for ``safetensors.safe_open`` (zero multi-GB mmap commit)."""

    def __init__(self, filename: Any, framework: str = "pt", device: Any = "cpu", **kwargs: Any):
        del kwargs
        self._filename = filename
        self._framework = framework
        self._device = _norm_st_device(device)
        self._fp = open(filename, "rb")
        try:
            hdr_len_bytes = self._fp.read(8)
            if len(hdr_len_bytes) < 8:
                raise ValueError(f"Invalid safetensors header in {filename}")
            hdr_len = struct.unpack("<Q", hdr_len_bytes)[0]
            raw_hdr = json.loads(self._fp.read(hdr_len).decode("utf-8"))
        except Exception:
            self._fp.close()
            raise
        self._data_base = 8 + hdr_len
        self._metadata: Optional[Dict[str, str]] = raw_hdr.pop("__metadata__", None)
        self._tensors: Dict[str, Dict[str, Any]] = raw_hdr

    def __enter__(self) -> "_StreamingSafeOpen":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        del exc_type, exc_val, exc_tb
        self.close()

    def close(self) -> None:
        fp = getattr(self, "_fp", None)
        if fp is not None and not fp.closed:
            fp.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def keys(self) -> List[str]:
        return list(self._tensors.keys())

    def offset_keys(self) -> List[str]:
        return [
            k
            for k, _ in sorted(
                self._tensors.items(),
                key=lambda kv: int(kv[1]["data_offsets"][0]),
            )
        ]

    def metadata(self) -> Optional[Dict[str, str]]:
        return dict(self._metadata) if self._metadata is not None else None

    def get_slice(self, name: str) -> _StreamingSafeSlice:
        if name not in self._tensors:
            raise KeyError(f"Tensor {name!r} not found in safetensors file")
        return _StreamingSafeSlice(self, name, self._tensors[name])

    @staticmethod
    def _torch_dtype_map() -> Dict[str, Any]:
        import torch

        m: Dict[str, Any] = {
            "F64": torch.float64,
            "F32": torch.float32,
            "F16": torch.float16,
            "BF16": torch.bfloat16,
            "I64": torch.int64,
            "I32": torch.int32,
            "I16": torch.int16,
            "I8": torch.int8,
            "U8": torch.uint8,
            "BOOL": torch.bool,
        }
        if hasattr(torch, "float8_e4m3fn"):
            m["F8_E4M3"] = torch.float8_e4m3fn
        if hasattr(torch, "float8_e5m2"):
            m["F8_E5M2"] = torch.float8_e5m2
        return m

    def _move_pt(self, t: Any) -> Any:
        if self._device is None or str(self._device) == "cpu":
            return t
        return t.to(self._device)

    def _read_leading_slice(
        self,
        dtype_str: str,
        shape: List[int],
        start: int,
        end: int,
        row_start: int,
        row_stop: int,
    ) -> Any:
        import torch

        dt = self._torch_dtype_map()[dtype_str]
        out_shape = [row_stop - row_start] + list(shape[1:])
        total_bytes = end - start
        if row_stop == row_start or total_bytes == 0 or shape[0] == 0:
            return self._move_pt(torch.empty(out_shape, dtype=dt))
        row_bytes = total_bytes // shape[0]
        byte_off = self._data_base + start + row_start * row_bytes
        nbytes = (row_stop - row_start) * row_bytes
        buf = bytearray(nbytes)
        self._fp.seek(byte_off)
        self._fp.readinto(buf)
        t = torch.frombuffer(buf, dtype=dt).reshape(out_shape)
        return self._move_pt(t)

    def get_tensor(self, name: str) -> Any:
        if name not in self._tensors:
            raise KeyError(f"Tensor {name!r} not found in safetensors file")
        info = self._tensors[name]
        shape = [int(x) for x in info["shape"]]
        dtype_str = str(info["dtype"])
        start, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        nbytes = end - start

        if self._framework in ("np", "numpy"):
            import numpy as np

            np_map = {
                "F64": np.float64,
                "F32": np.float32,
                "F16": np.float16,
                "I64": np.int64,
                "I32": np.int32,
                "I16": np.int16,
                "I8": np.int8,
                "U8": np.uint8,
                "BOOL": np.bool_,
            }
            if dtype_str not in np_map:
                raise ValueError(f"Unsupported numpy safetensors dtype {dtype_str}")
            if nbytes == 0:
                return np.empty(shape, dtype=np_map[dtype_str])
            buf = bytearray(nbytes)
            self._fp.seek(self._data_base + start)
            self._fp.readinto(buf)
            return np.frombuffer(buf, dtype=np_map[dtype_str]).reshape(shape).copy()

        import torch

        dt = self._torch_dtype_map()[dtype_str]
        if nbytes == 0:
            return self._move_pt(torch.empty(shape, dtype=dt))
        buf = bytearray(nbytes)
        self._fp.seek(self._data_base + start)
        self._fp.readinto(buf)
        t = torch.frombuffer(buf, dtype=dt).reshape(shape)
        return self._move_pt(t)


def _make_safe_open_wrapper(orig_safe_open: Callable[..., Any]) -> Callable[..., Any]:
    class _SafeOpenCtxProxy:
        def __init__(self, filename: Any, framework: str, device: Any = "cpu", **kwargs: Any):
            self._filename = filename
            self._framework = framework
            self._device = _norm_st_device(device)
            self._kwargs = kwargs
            self._streaming: Optional[_StreamingSafeOpen] = None
            self._orig_ctx: Any = None
            try:
                self._orig_ctx = orig_safe_open(filename, framework=framework, device=self._device, **kwargs)
            except OSError as exc:
                if _is_pagefile_os_error(exc):
                    self._streaming = _StreamingSafeOpen(
                        filename, framework=framework, device=self._device, **kwargs
                    )
                else:
                    raise

        def __enter__(self) -> Any:
            if self._streaming is not None:
                return self._streaming.__enter__()
            try:
                return self._orig_ctx.__enter__()
            except OSError as exc:
                if _is_pagefile_os_error(exc):
                    self._orig_ctx = None
                    self._streaming = _StreamingSafeOpen(
                        self._filename, framework=self._framework, device=self._device, **self._kwargs
                    )
                    return self._streaming.__enter__()
                raise

        def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> Any:
            if self._streaming is not None:
                return self._streaming.__exit__(exc_type, exc_val, exc_tb)
            if self._orig_ctx is not None:
                return self._orig_ctx.__exit__(exc_type, exc_val, exc_tb)
            return None

        def __getattr__(self, name: str) -> Any:
            target = self._streaming if self._streaming is not None else self._orig_ctx
            return getattr(target, name)

    @functools.wraps(orig_safe_open)
    def _wrapped_safe_open(filename: Any, framework: str, device: Any = "cpu", **kwargs: Any) -> Any:
        return _SafeOpenCtxProxy(filename, framework=framework, device=device, **kwargs)

    return _wrapped_safe_open


def _patch_safetensors_root(st_root: types.ModuleType) -> None:
    if _STATE.safetensors_root_patched:
        return
    if hasattr(st_root, "safe_open"):
        _save_and_set(st_root, "safe_open", _make_safe_open_wrapper(st_root.safe_open))
    _STATE.safetensors_root_patched = True
    _log("Patched safetensors.safe_open device normalization & streaming fallback.")


def _patch_safetensors_torch(st_mod: types.ModuleType) -> None:
    if _STATE.safetensors_patched:
        return
    if "safetensors" in sys.modules and not _STATE.safetensors_root_patched:
        _patch_safetensors_root(sys.modules["safetensors"])
    if hasattr(st_mod, "safe_open"):
        _save_and_set(st_mod, "safe_open", _make_safe_open_wrapper(st_mod.safe_open))
    if hasattr(st_mod, "load_file"):
        orig_load_file = st_mod.load_file

        @functools.wraps(orig_load_file)
        def _wrapped_load_file(filename: Any, device: Any = "cpu", **kwargs: Any) -> Any:
            norm_dev = _norm_st_device(device)
            try:
                return orig_load_file(filename, device=norm_dev, **kwargs)
            except OSError as exc:
                if _is_pagefile_os_error(exc):
                    with _StreamingSafeOpen(filename, framework="pt", device=norm_dev) as f:
                        return {k: f.get_tensor(k) for k in f.keys()}
                raise

        _save_and_set(st_mod, "load_file", _wrapped_load_file)
    _STATE.safetensors_patched = True
    _log("Patched safetensors.torch.load_file & safe_open device normalization + streaming fallback.")


def _clear_ecosystem_availability_caches() -> None:
    t_iu = sys.modules.get("transformers.utils.import_utils")
    if t_iu is not None:
        for fn_name in ("is_bitsandbytes_available", "is_flash_attn_2_available"):
            fn = getattr(t_iu, fn_name, None)
            if hasattr(fn, "cache_clear"):
                fn.cache_clear()
    p_iu = sys.modules.get("peft.import_utils")
    if p_iu is not None:
        for fn_name in ("is_bnb_available", "is_bnb_4bit_available"):
            fn = getattr(p_iu, fn_name, None)
            if hasattr(fn, "cache_clear"):
                fn.cache_clear()


def _patch_importlib_metadata() -> None:
    if _STATE.metadata_patched:
        return
    orig_version = importlib.metadata.version
    orig_pkgs_dists = importlib.metadata.packages_distributions

    @functools.wraps(orig_version)
    def _wrapped_version(distribution_name: str) -> str:
        try:
            return orig_version(distribution_name)
        except importlib.metadata.PackageNotFoundError:
            if _STATE.enabled and distribution_name:
                norm = distribution_name.lower().replace("_", "-")
                shim_v = _SHIM_DIST_VERSIONS.get(norm) or _SHIM_DIST_VERSIONS.get(distribution_name.lower())
                if shim_v is not None:
                    return shim_v
            raise

    @functools.wraps(orig_pkgs_dists)
    def _wrapped_pkgs_dists() -> Dict[str, List[str]]:
        mapping = dict(orig_pkgs_dists())
        if _STATE.enabled:
            for mod_name, dist_name in (
                ("bitsandbytes", "bitsandbytes"),
                ("flash_attn", "flash-attn"),
                ("xformers", "xformers"),
                ("pynvml", "pynvml"),
                ("sageattention", "sageattention"),
                ("spas_sage_attn", "spas-sage-attn"),
                ("flashinfer", "flashinfer-python"),
                ("transformer_engine", "transformer-engine"),
                ("causal_conv1d", "causal-conv1d"),
                ("mamba_ssm", "mamba-ssm"),
                ("fla", "flash-linear-attention"),
                ("liger_kernel", "liger-kernel"),
                ("apex", "apex"),
                ("nvdiffrast", "nvdiffrast"),
                ("gsplat", "gsplat"),
                ("torch_scatter", "torch-scatter"),
            ):
                if mod_name not in mapping:
                    mapping[mod_name] = [dist_name]
        return mapping

    _save_and_set(importlib.metadata, "version", _wrapped_version)
    _save_and_set(importlib.metadata, "packages_distributions", _wrapped_pkgs_dists)

    t_iu = sys.modules.get("transformers.utils.import_utils")
    if t_iu is not None and hasattr(t_iu, "PACKAGE_DISTRIBUTION_MAPPING"):
        pdm = getattr(t_iu, "PACKAGE_DISTRIBUTION_MAPPING")
        if isinstance(pdm, dict):
            for mod_name, dist_name in (
                ("bitsandbytes", "bitsandbytes"),
                ("flash_attn", "flash-attn"),
                ("xformers", "xformers"),
            ):
                if mod_name not in pdm:
                    pdm[mod_name] = [dist_name]
                    _STATE.saved_hf_dist_map_keys.append(mod_name)
    _clear_ecosystem_availability_caches()
    _STATE.metadata_patched = True


# ---------------------------------------------------------------------------
# Shim builders & sys.meta_path import interceptor
# ---------------------------------------------------------------------------
def _build_flash_attn_modules() -> Dict[str, types.ModuleType]:
    from .shims import flash_attn_shim

    return flash_attn_shim.build_flash_attn_modules()


def _build_flash_attn_3_modules() -> Dict[str, types.ModuleType]:
    from .shims import flash_attn_shim

    return flash_attn_shim.build_flash_attn_3_modules()


def _build_sageattention_modules() -> Dict[str, types.ModuleType]:
    from .shims import sage_attn_shim

    return sage_attn_shim.build_sageattention_modules()


def _build_spas_sage_attn_modules() -> Dict[str, types.ModuleType]:
    from .shims import sage_attn_shim

    return sage_attn_shim.build_spas_sage_attn_modules()


def _build_flashinfer_modules() -> Dict[str, types.ModuleType]:
    from .shims import flashinfer_shim

    return flashinfer_shim.build_flashinfer_modules()


def _build_transformer_engine_modules() -> Dict[str, types.ModuleType]:
    from .shims import fp8_ops

    return fp8_ops.build_transformer_engine_modules()


def _build_awq_ext_modules() -> Dict[str, types.ModuleType]:
    from .shims import quant_kernels_shim

    return quant_kernels_shim.build_awq_ext_modules()


def _build_gptq_modules() -> Dict[str, types.ModuleType]:
    from .shims import quant_kernels_shim

    return quant_kernels_shim.build_gptq_modules()


def _build_nunchaku_modules() -> Dict[str, types.ModuleType]:
    from .shims import quant_kernels_shim

    return quant_kernels_shim.build_nunchaku_modules()


def _build_causal_conv1d_modules() -> Dict[str, types.ModuleType]:
    from .shims import ssm_shim

    return ssm_shim.build_causal_conv1d_modules()


def _build_mamba_ssm_modules() -> Dict[str, types.ModuleType]:
    from .shims import ssm_shim

    return ssm_shim.build_mamba_ssm_modules()


def _build_fla_modules() -> Dict[str, types.ModuleType]:
    from .shims import ssm_shim

    return ssm_shim.build_fla_modules()


def _build_liger_kernel_modules() -> Dict[str, types.ModuleType]:
    from .shims import fused_kernels_shim

    return fused_kernels_shim.build_liger_kernel_modules()


def _build_apex_modules() -> Dict[str, types.ModuleType]:
    from .shims import fused_kernels_shim

    return fused_kernels_shim.build_apex_modules()


def _build_nvdiffrast_modules() -> Dict[str, types.ModuleType]:
    from .shims import vision3d_shim

    return vision3d_shim.build_nvdiffrast_modules()


def _build_gsplat_modules() -> Dict[str, types.ModuleType]:
    from .shims import vision3d_shim

    return vision3d_shim.build_gsplat_modules()


def _build_ms_deform_attn_modules() -> Dict[str, types.ModuleType]:
    from .shims import vision3d_shim

    return vision3d_shim.build_ms_deform_attn_modules()


def _build_torch_scatter_modules() -> Dict[str, types.ModuleType]:
    from .shims import vision3d_shim

    return vision3d_shim.build_torch_scatter_modules()


def _build_xformers_modules() -> Dict[str, types.ModuleType]:
    from .shims import xformers_shim

    xf = xformers_shim.build_xformers_module()
    xf._cuda_a770_shim = True
    xf.ops._cuda_a770_shim = True
    xf.ops.fmha._cuda_a770_shim = True
    xf.ops.fmha.attn_bias._cuda_a770_shim = True
    return {
        "xformers": xf,
        "xformers.ops": xf.ops,
        "xformers.ops.fmha": xf.ops.fmha,
        "xformers.ops.fmha.attn_bias": xf.ops.fmha.attn_bias,
    }


def _build_bnb_modules() -> Dict[str, types.ModuleType]:
    from .shims import bnb_shim

    return bnb_shim.build_bitsandbytes_modules()


def _build_nvml_module() -> types.ModuleType:
    from .shims import nvml_shim

    nvml_shim.configure(
        spoof_name=_STATE.spoof_name,
        compute_capability=_STATE.compute_capability if _STATE.compute_capability_explicit else None,
    )
    mod = types.ModuleType("pynvml")
    for name in dir(nvml_shim):
        if name.startswith("__") and name != "__version__":
            continue
        setattr(mod, name, getattr(nvml_shim, name))
    mod._cuda_a770_shim = True
    return mod


def _inject_module_group(modules: Dict[str, types.ModuleType]) -> None:
    for name, mod in modules.items():
        if name in sys.modules:
            if name not in _STATE.replaced_modules:
                _STATE.replaced_modules[name] = sys.modules[name]
        else:
            _STATE.injected_modules[name] = mod
        sys.modules[name] = mod


class _ShimLoader(importlib.abc.Loader):
    def __init__(self, fullname: str, builder: Callable[[], Dict[str, types.ModuleType]]):
        self._fullname = fullname
        self._builder = builder

    def create_module(self, spec: Any) -> Optional[types.ModuleType]:
        del spec
        mods = self._builder()
        _inject_module_group(mods)
        return mods[self._fullname]

    def exec_module(self, module: types.ModuleType) -> None:
        del module


class _PostImportLoader(importlib.abc.Loader):
    """Wraps a real module loader and runs ``callback(module)`` after exec_module."""

    def __init__(self, real_loader: Any, callback: Callable[[types.ModuleType], None]):
        self._real_loader = real_loader
        self._callback = callback

    def create_module(self, spec: Any) -> Any:
        if hasattr(self._real_loader, "create_module"):
            return self._real_loader.create_module(spec)
        return None

    def exec_module(self, module: types.ModuleType) -> None:
        self._real_loader.exec_module(module)
        self._callback(module)


class _CudaA770MetaPathFinder(importlib.abc.MetaPathFinder):
    _INTERCEPT_MAP: Dict[str, Callable[[], Dict[str, types.ModuleType]]] = {
        "flash_attn": _build_flash_attn_modules,
        "flash_attn.flash_attn_interface": _build_flash_attn_modules,
        "flash_attn.layers": _build_flash_attn_modules,
        "flash_attn.layers.rotary": _build_flash_attn_modules,
        "flash_attn.bert_padding": _build_flash_attn_modules,
        "flash_attn_interface": _build_flash_attn_3_modules,
        "sageattention": _build_sageattention_modules,
        "sageattention.core": _build_sageattention_modules,
        "spas_sage_attn": _build_spas_sage_attn_modules,
        "spas_sage_attn.core": _build_spas_sage_attn_modules,
        "flashinfer": _build_flashinfer_modules,
        "flashinfer.prefill": _build_flashinfer_modules,
        "flashinfer.decode": _build_flashinfer_modules,
        "flashinfer.norm": _build_flashinfer_modules,
        "flashinfer.rope": _build_flashinfer_modules,
        "flashinfer.activation": _build_flashinfer_modules,
        "flashinfer.sampling": _build_flashinfer_modules,
        "flashinfer.cascade": _build_flashinfer_modules,
        "transformer_engine": _build_transformer_engine_modules,
        "transformer_engine.common": _build_transformer_engine_modules,
        "transformer_engine.common.recipe": _build_transformer_engine_modules,
        "transformer_engine.pytorch": _build_transformer_engine_modules,
        "awq_ext": _build_awq_ext_modules,
        "gptq_marlin": _build_gptq_modules,
        "exllama_kernels": _build_gptq_modules,
        "nunchaku": _build_nunchaku_modules,
        "causal_conv1d": _build_causal_conv1d_modules,
        "causal_conv1d.causal_conv1d_interface": _build_causal_conv1d_modules,
        "mamba_ssm": _build_mamba_ssm_modules,
        "mamba_ssm.ops": _build_mamba_ssm_modules,
        "mamba_ssm.ops.selective_scan_interface": _build_mamba_ssm_modules,
        "mamba_ssm.ops.triton": _build_mamba_ssm_modules,
        "mamba_ssm.ops.triton.ssd_combined": _build_mamba_ssm_modules,
        "mamba_ssm.ops.triton.layernorm_gated": _build_mamba_ssm_modules,
        "fla": _build_fla_modules,
        "fla.ops": _build_fla_modules,
        "fla.ops.linear_attn": _build_fla_modules,
        "fla.ops.gla": _build_fla_modules,
        "fla.ops.gated_delta_rule": _build_fla_modules,
        "liger_kernel": _build_liger_kernel_modules,
        "liger_kernel.ops": _build_liger_kernel_modules,
        "liger_kernel.transformers": _build_liger_kernel_modules,
        "liger_kernel.transformers.rms_norm": _build_liger_kernel_modules,
        "liger_kernel.transformers.layer_norm": _build_liger_kernel_modules,
        "liger_kernel.transformers.swiglu": _build_liger_kernel_modules,
        "liger_kernel.transformers.geglu": _build_liger_kernel_modules,
        "liger_kernel.transformers.rope": _build_liger_kernel_modules,
        "liger_kernel.transformers.cross_entropy": _build_liger_kernel_modules,
        "liger_kernel.transformers.fused_linear_cross_entropy": _build_liger_kernel_modules,
        "apex": _build_apex_modules,
        "apex.normalization": _build_apex_modules,
        "apex.optimizers": _build_apex_modules,
        "apex.amp": _build_apex_modules,
        "nvdiffrast": _build_nvdiffrast_modules,
        "nvdiffrast.torch": _build_nvdiffrast_modules,
        "gsplat": _build_gsplat_modules,
        "gsplat.rendering": _build_gsplat_modules,
        "MultiScaleDeformableAttention": _build_ms_deform_attn_modules,
        "torch_scatter": _build_torch_scatter_modules,
        "xformers": _build_xformers_modules,
        "xformers.ops": _build_xformers_modules,
        "xformers.ops.fmha": _build_xformers_modules,
        "xformers.ops.fmha.attn_bias": _build_xformers_modules,
        "bitsandbytes": _build_bnb_modules,
        "bitsandbytes.nn": _build_bnb_modules,
        "bitsandbytes.functional": _build_bnb_modules,
        "bitsandbytes.optim": _build_bnb_modules,
        "bitsandbytes.research": _build_bnb_modules,
        "bitsandbytes.research.nn": _build_bnb_modules,
        "bitsandbytes.utils": _build_bnb_modules,
        "bitsandbytes.cextension": _build_bnb_modules,
        "bitsandbytes.autograd": _build_bnb_modules,
        "bitsandbytes.autograd._functions": _build_bnb_modules,
        "pynvml": lambda: {"pynvml": _build_nvml_module()},
    }

    _PKG_NAMES = frozenset({
        "flash_attn",
        "flash_attn.layers",
        "sageattention",
        "spas_sage_attn",
        "flashinfer",
        "transformer_engine",
        "transformer_engine.common",
        "causal_conv1d",
        "mamba_ssm",
        "mamba_ssm.ops",
        "mamba_ssm.ops.triton",
        "fla",
        "fla.ops",
        "liger_kernel",
        "liger_kernel.transformers",
        "apex",
        "nvdiffrast",
        "gsplat",
        "xformers",
        "xformers.ops",
        "bitsandbytes",
        "bitsandbytes.research",
        "bitsandbytes.autograd",
    })

    def __init__(self) -> None:
        self._busy: set[str] = set()

    def _find_real_spec(self, fullname: str, path: Any, target: Any) -> Any:
        for finder in sys.meta_path:
            if finder is self:
                continue
            if hasattr(finder, "find_spec"):
                spec = finder.find_spec(fullname, path, target)
                if spec is not None:
                    return spec
        return None

    def find_spec(self, fullname: str, path: Any, target: Any = None) -> Any:
        if not _STATE.enabled or fullname in self._busy:
            return None

        # 1. Intercept torch / safetensors.torch if imported AFTER enable()
        if fullname == "torch" and not _STATE.torch_patched:
            self._busy.add(fullname)
            try:
                spec = self._find_real_spec(fullname, path, target)
                if spec is not None and spec.loader is not None:
                    spec.loader = _PostImportLoader(spec.loader, _patch_torch)
                    return spec
            finally:
                self._busy.discard(fullname)
            return None

        if fullname == "safetensors" and not _STATE.safetensors_root_patched:
            self._busy.add(fullname)
            try:
                spec = self._find_real_spec(fullname, path, target)
                if spec is not None and spec.loader is not None:
                    spec.loader = _PostImportLoader(spec.loader, _patch_safetensors_root)
                    return spec
            finally:
                self._busy.discard(fullname)
            return None

        if fullname == "safetensors.torch" and not _STATE.safetensors_patched:
            self._busy.add(fullname)
            try:
                spec = self._find_real_spec(fullname, path, target)
                if spec is not None and spec.loader is not None:
                    spec.loader = _PostImportLoader(spec.loader, _patch_safetensors_torch)
                    return spec
            finally:
                self._busy.discard(fullname)
            return None

        # 2. Triton: wrap real pytorch-triton-xpu if installed, else provide safe shim
        if fullname == "triton":
            self._busy.add(fullname)
            try:
                real_spec = self._find_real_spec(fullname, path, target)
                from .shims import triton_shim

                if real_spec is not None and real_spec.loader is not None:
                    real_spec.loader = _PostImportLoader(real_spec.loader, triton_shim.patch_real_triton)
                    return real_spec

                def _build_triton() -> Dict[str, types.ModuleType]:
                    root = triton_shim.build_triton_shim_module()
                    return triton_shim.build_triton_submodules(root)

                return importlib.machinery.ModuleSpec(fullname, _ShimLoader(fullname, _build_triton), is_package=True)
            finally:
                self._busy.discard(fullname)

        # 3. Direct CUDA-only library shims
        builder = self._INTERCEPT_MAP.get(fullname)
        if builder is not None:
            return importlib.machinery.ModuleSpec(
                fullname,
                _ShimLoader(fullname, builder),
                is_package=(fullname in self._PKG_NAMES),
            )

        return None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def enable(
    spoof_name: Optional[str] = None,
    compute_capability: Optional[Tuple[int, int]] = None,
    verbose: bool = False,
    force_sdpa: bool = True,
    spoof_version: Optional[bool] = None,
) -> None:
    """Enable transparent CUDA -> Intel Arc A770 PyTorch XPU redirection.

    Idempotent and safe to call either before or after ``import torch``.
    """
    if spoof_version is None:
        env_v = os.environ.get("CUDA_A770_SPOOF_VERSION")
        spoof_version = True if env_v is None else (env_v != "0")

    _STATE.compute_capability_explicit = compute_capability is not None
    if compute_capability is None:
        compute_capability = _parse_compute_cap_env() or _default_compute_cap()

    _STATE.spoof_name = spoof_name
    _STATE.compute_capability = tuple(compute_capability)  # type: ignore[assignment]
    _STATE.verbose = bool(verbose) or (os.environ.get("CUDA_A770_VERBOSE") == "1")
    _STATE.force_sdpa = bool(force_sdpa)
    _STATE.spoof_version = bool(spoof_version)

    if _STATE.enabled:
        # Update dynamic settings (like spoof_name / compute_capability) cleanly
        if "pynvml" in sys.modules:
            from .shims import nvml_shim

            nvml_shim.configure(
                spoof_name=_effective_spoof_name(),
                compute_capability=_STATE.compute_capability if _STATE.compute_capability_explicit else None,
            )
        if "torch" in sys.modules and not _STATE.torch_patched:
            _patch_torch(sys.modules["torch"])
        if "safetensors" in sys.modules and not _STATE.safetensors_root_patched:
            _patch_safetensors_root(sys.modules["safetensors"])
        if "safetensors.torch" in sys.modules and not _STATE.safetensors_patched:
            _patch_safetensors_torch(sys.modules["safetensors.torch"])
        if not _STATE.metadata_patched:
            _patch_importlib_metadata()
        return

    _STATE.enabled = True

    # Guard against Windows WMI service hangs during `import torch` (`platform.machine() -> _wmi_query`)
    if sys.platform == "win32":
        try:
            import platform

            if hasattr(platform, "_wmi_query"):
                def _wmi_query_bypass(*_a: Any, **_kw: Any) -> Any:
                    raise OSError("WMI bypassed by cuda_a770")

                _save_and_set(platform, "_wmi_query", _wmi_query_bypass)
        except Exception:
            pass

    # Install meta_path interceptor at index 0
    finder = _CudaA770MetaPathFinder()
    _STATE.finder = finder
    sys.meta_path.insert(0, finder)

    # Patch importlib.metadata for ecosystem availability checks (transformers/peft/diffusers)
    _patch_importlib_metadata()

    # Patch already-imported modules immediately
    if "torch" in sys.modules:
        _patch_torch(sys.modules["torch"])
    if "safetensors" in sys.modules:
        _patch_safetensors_root(sys.modules["safetensors"])
    if "safetensors.torch" in sys.modules:
        _patch_safetensors_torch(sys.modules["safetensors.torch"])

    # Configure pynvml shim if already imported or replace lazily via meta_path
    if "pynvml" in sys.modules:
        _inject_module_group({"pynvml": _build_nvml_module()})
    if "triton" in sys.modules:
        from .shims import triton_shim

        tmod = sys.modules["triton"]
        if not getattr(tmod, "_cuda_a770_shim", False):
            triton_shim.patch_real_triton(tmod)

    _log("Layer B hook enabled.")


def disable() -> None:
    """Disable CUDA -> XPU redirection and restore patched attributes/modules."""
    if not _STATE.enabled:
        return

    _STATE.enabled = False

    if _STATE.finder is not None:
        try:
            sys.meta_path.remove(_STATE.finder)
        except ValueError:
            pass
        _STATE.finder = None

    _restore_all_attrs()

    if _STATE.registered_jit_ids:
        try:
            from torch.jit import _builtins as _jit_builtins

            tbl = _jit_builtins._builtin_table
            if isinstance(tbl, dict):
                for wid in _STATE.registered_jit_ids:
                    tbl.pop(wid, None)
        except Exception:
            pass
        _STATE.registered_jit_ids.clear()

    if _STATE.saved_hf_dist_map_keys:
        t_iu = sys.modules.get("transformers.utils.import_utils")
        pdm = getattr(t_iu, "PACKAGE_DISTRIBUTION_MAPPING", None) if t_iu is not None else None
        if isinstance(pdm, dict):
            for k in _STATE.saved_hf_dist_map_keys:
                pdm.pop(k, None)
        _STATE.saved_hf_dist_map_keys.clear()

    _clear_ecosystem_availability_caches()

    try:
        from .shims.triton_shim import restore_triton_env

        restore_triton_env()
    except Exception:
        pass

    for name in list(_STATE.injected_modules.keys()):
        sys.modules.pop(name, None)
    _STATE.injected_modules.clear()

    for name, orig_mod in _STATE.replaced_modules.items():
        sys.modules[name] = orig_mod
    _STATE.replaced_modules.clear()

    _STATE.torch_patched = False
    _STATE.safetensors_patched = False
    _STATE.safetensors_root_patched = False
    _STATE.metadata_patched = False
    _STATE.is_cuda_patched = False
    _STATE.spoof_name = None
    _STATE.compute_capability = _DEFAULT_COMPUTE_CAP
    _STATE.compute_capability_explicit = False
    try:
        from .shims import nvml_shim

        nvml_shim.configure()
    except Exception:
        pass
    _log("Layer B hook disabled and original state restored.")


def is_enabled() -> bool:
    return _STATE.enabled


def get_state() -> Dict[str, Any]:
    return {
        "enabled": _STATE.enabled,
        "torch_patched": _STATE.torch_patched,
        "safetensors_patched": _STATE.safetensors_patched,
        "spoof_name": _STATE.spoof_name,
        "compute_capability": _STATE.compute_capability,
        "force_sdpa": _STATE.force_sdpa,
        "spoof_version": _STATE.spoof_version,
        "is_cuda_patched": _STATE.is_cuda_patched,
    }
