"""ONNX Runtime CUDAExecutionProvider Frontier Benchmark & PE Compatibility Probe.

Inspects all CUDA-family DLL imports (standard + delay-load) of unmodified
`onnxruntime-gpu`'s `onnxruntime_providers_cuda.dll` against Layer A DLL exports
in `--bin-dir`, programmatically builds 3 real ONNX production models, and executes
them on `CUDAExecutionProvider` (strictly asserting no silent CPU fallback) vs
`CPUExecutionProvider`.

Usage (with %CUDA_A770_TESTBED%\\venvs\\ort-cuda-probe\\Scripts\\python.exe -X utf8):
  python -X utf8 tests\\frontier_suite\\scen_onnxruntime_cuda.py --json <out.json> --bin-dir <dir>
  python -X utf8 tests\\frontier_suite\\scen_onnxruntime_cuda.py --inspect-only --bin-dir <dir>
"""

from __future__ import annotations

import argparse
import ctypes
import datetime as dt
import json
import mmap
import os
import struct
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

DEFAULT_TESTBED = Path(os.environ.get("CUDA_A770_TESTBED", str(Path(__file__).resolve().parents[2] / ".testbed")))
DEFAULT_BIN_DIR = DEFAULT_TESTBED / "build" / "bin" / "Release"
DEFAULT_OUT_DIR = DEFAULT_TESTBED / "results" / "frontier_ort"
DEFAULT_MODELS_DIR = DEFAULT_OUT_DIR / "models"
DEFAULT_CACHE_DIR = DEFAULT_TESTBED / "cache" / "ptx_ort"
DEFAULT_JSON_OUT = DEFAULT_OUT_DIR / "scen_onnxruntime_cuda.json"
DEFAULT_ONEAPI_ROOT = Path(r"C:\Program Files (x86)\Intel\oneAPI")

CUDA_DLL_PREFIXES = (
    "nvcuda",
    "cudart",
    "cublas",
    "cudnn",
    "cufft",
    "curand",
    "cusparse",
    "cusolver",
    "nvrtc",
    "nvjitlink",
    "nccl",
    "nvtx",
    "nvml",
    "cufftw",
    "nvjpeg",
    "cupti",
)

# Pre-load order so dependent Layer A DLLs bind cleanly to our bin_dir.
PRELOAD_DLL_ORDER = (
    "cuda_a770_core.dll",
    "cuda_a770_ptx.dll",
    "nvcuda.dll",
    "cudart64_12.dll",
    "cudart64_120.dll",
    "nvrtc64_120_0.dll",
    "cublasLt64_12.dll",
    "cublas64_12.dll",
    "cufft64_11.dll",
    "curand64_10.dll",
    "cudnn64_9.dll",
    "cusparse64_12.dll",
    "cusolver64_11.dll",
    "nvJitLink_120_0.dll",
    "cufftw64_11.dll",
    "nvml.dll",
)

# Keep references alive so Python does not close DLL search dirs or handles.
_DLL_DIR_HANDLES: List[Any] = []
_PRELOADED_HANDLES: Dict[str, Any] = {}


def is_cuda_dll(name: str) -> bool:
    low = name.lower()
    return any(low.startswith(p) for p in CUDA_DLL_PREFIXES)


def get_oneapi_bin_dirs(oneapi_root: Path = DEFAULT_ONEAPI_ROOT) -> List[Path]:
    subdirs = (
        r"compiler\latest\bin",
        r"umf\latest\bin",
        r"tcm\latest\bin",
        r"mkl\latest\bin",
        r"dnnl\latest\bin",
        r"tbb\latest\bin",
        r"ocloc\latest\bin",
    )
    out: List[Path] = []
    for sub in subdirs:
        p = oneapi_root / sub
        if p.is_dir():
            out.append(p)
    return out


# ---------------------------------------------------------------------------
# Fast mmap-based PE import (standard + delay-load) and export parser
# ---------------------------------------------------------------------------

def _read_cstr(mm: mmap.mmap, pos: int) -> str:
    if pos < 0 or pos >= len(mm):
        return ""
    end = mm.find(b"\x00", pos)
    if end == -1:
        end = len(mm)
    return mm[pos:end].decode("ascii", errors="replace")


def _parse_pe_headers(mm: mmap.mmap) -> Tuple[int, int, List[Tuple[int, int, int, int]], List[Tuple[int, int]]]:
    """Return (is_pe32_plus, num_sections, sections[(va, vsz, raw_ptr, raw_sz)], data_dirs[(rva, sz)])."""
    if len(mm) < 0x40 or mm[:2] != b"MZ":
        raise ValueError("Not a valid MZ/PE binary")
    pe_off = struct.unpack_from("<I", mm, 0x3C)[0]
    if pe_off + 24 > len(mm) or mm[pe_off : pe_off + 4] != b"PE\x00\x00":
        raise ValueError("Missing PE signature")
    num_sections = struct.unpack_from("<H", mm, pe_off + 6)[0]
    opt_hdr_sz = struct.unpack_from("<H", mm, pe_off + 20)[0]
    opt_off = pe_off + 24
    magic = struct.unpack_from("<H", mm, opt_off)[0]
    if magic == 0x20B:  # PE32+
        is_pe64 = 1
        num_dd = struct.unpack_from("<I", mm, opt_off + 108)[0]
        dd_off = opt_off + 112
    elif magic == 0x10B:  # PE32
        is_pe64 = 0
        num_dd = struct.unpack_from("<I", mm, opt_off + 92)[0]
        dd_off = opt_off + 96
    else:
        raise ValueError(f"Unsupported PE optional header magic: {hex(magic)}")

    data_dirs: List[Tuple[int, int]] = []
    for i in range(min(num_dd, 16)):
        rva, sz = struct.unpack_from("<II", mm, dd_off + i * 8)
        data_dirs.append((rva, sz))

    sec_off = opt_off + opt_hdr_sz
    sections: List[Tuple[int, int, int, int]] = []
    for i in range(num_sections):
        base = sec_off + i * 40
        vsz, va, raw_sz, raw_ptr = struct.unpack_from("<IIII", mm, base + 8)
        sections.append((va, vsz, raw_ptr, raw_sz))

    return is_pe64, num_sections, sections, data_dirs


def _rva_to_off(rva: int, sections: Sequence[Tuple[int, int, int, int]]) -> int:
    if rva == 0:
        return -1
    for va, vsz, raw_ptr, raw_sz in sections:
        span = max(vsz, raw_sz)
        if va <= rva < va + span:
            delta = rva - va
            if delta < raw_sz:
                return raw_ptr + delta
            return -1
    return -1


def parse_pe_exports(dll_path: Path) -> Dict[str, Any]:
    """Return export names, ordinals, and forwarders for a PE DLL using mmap."""
    with dll_path.open("rb") as f:
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            _, _, sections, data_dirs = _parse_pe_headers(mm)
            if len(data_dirs) <= 0 or data_dirs[0][0] == 0:
                return {"dll": dll_path.name, "names": [], "ordinals": [], "forwarders": {}}
            exp_rva, exp_sz = data_dirs[0]
            exp_off = _rva_to_off(exp_rva, sections)
            if exp_off < 0:
                return {"dll": dll_path.name, "names": [], "ordinals": [], "forwarders": {}}
            (
                _,
                _,
                _,
                _,
                ord_base,
                num_funcs,
                num_names,
                addr_funcs_rva,
                addr_names_rva,
                addr_ords_rva,
            ) = struct.unpack_from("<IIIIIIIIII", mm, exp_off)
            funcs_off = _rva_to_off(addr_funcs_rva, sections)
            names_off = _rva_to_off(addr_names_rva, sections)
            ords_off = _rva_to_off(addr_ords_rva, sections)

            names: List[str] = []
            ordinals: List[int] = []
            forwarders: Dict[str, str] = {}
            if names_off >= 0 and ords_off >= 0:
                for i in range(num_names):
                    name_rva = struct.unpack_from("<I", mm, names_off + i * 4)[0]
                    name_off = _rva_to_off(name_rva, sections)
                    if name_off < 0:
                        continue
                    sym = _read_cstr(mm, name_off)
                    ord_idx = struct.unpack_from("<H", mm, ords_off + i * 2)[0]
                    names.append(sym)
                    ordinals.append(ord_base + ord_idx)
                    if funcs_off >= 0 and ord_idx < num_funcs:
                        fn_rva = struct.unpack_from("<I", mm, funcs_off + ord_idx * 4)[0]
                        if exp_rva <= fn_rva < exp_rva + exp_sz:
                            fwd_off = _rva_to_off(fn_rva, sections)
                            if fwd_off >= 0:
                                forwarders[sym] = _read_cstr(mm, fwd_off)
            return {
                "dll": dll_path.name,
                "names": sorted(set(names)),
                "ordinals": ordinals,
                "forwarders": forwarders,
                "num_functions": num_funcs,
            }


def _read_thunk_imports(
    mm: mmap.mmap,
    is_pe64: int,
    thunk_rva: int,
    sections: Sequence[Tuple[int, int, int, int]],
) -> List[str]:
    off = _rva_to_off(thunk_rva, sections)
    if off < 0:
        return []
    syms: List[str] = []
    if is_pe64:
        step = 8
        ord_flag = 1 << 63
        while off + 8 <= len(mm):
            val = struct.unpack_from("<Q", mm, off)[0]
            if val == 0:
                break
            if val & ord_flag:
                syms.append(f"ORDINAL:{val & 0xFFFF}")
            else:
                ibn_off = _rva_to_off(val & 0x7FFFFFFF, sections)
                if ibn_off >= 0:
                    syms.append(_read_cstr(mm, ibn_off + 2))
            off += step
    else:
        step = 4
        ord_flag = 1 << 31
        while off + 4 <= len(mm):
            val = struct.unpack_from("<I", mm, off)[0]
            if val == 0:
                break
            if val & ord_flag:
                syms.append(f"ORDINAL:{val & 0xFFFF}")
            else:
                ibn_off = _rva_to_off(val & 0x7FFFFFFF, sections)
                if ibn_off >= 0:
                    syms.append(_read_cstr(mm, ibn_off + 2))
            off += step
    return syms


def parse_pe_imports(dll_path: Path) -> Dict[str, Any]:
    """Return standard and delay-load imports {dll_name: [sym, ...]} using mmap."""
    standard: Dict[str, List[str]] = {}
    delay_load: Dict[str, List[str]] = {}

    with dll_path.open("rb") as f:
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            is_pe64, _, sections, data_dirs = _parse_pe_headers(mm)

            # Standard imports (data directory 1)
            if len(data_dirs) > 1 and data_dirs[1][0] != 0:
                imp_off = _rva_to_off(data_dirs[1][0], sections)
                if imp_off >= 0:
                    while imp_off + 20 <= len(mm):
                        orig_ft, _, _, name_rva, ft = struct.unpack_from("<IIIII", mm, imp_off)
                        if orig_ft == 0 and name_rva == 0 and ft == 0:
                            break
                        name_off = _rva_to_off(name_rva, sections)
                        mod_name = _read_cstr(mm, name_off) if name_off >= 0 else ""
                        thunk_rva = orig_ft if orig_ft != 0 else ft
                        syms = _read_thunk_imports(mm, is_pe64, thunk_rva, sections)
                        if mod_name:
                            standard.setdefault(mod_name, []).extend(syms)
                        imp_off += 20

            # Delay-load imports (data directory 13)
            if len(data_dirs) > 13 and data_dirs[13][0] != 0:
                d_off = _rva_to_off(data_dirs[13][0], sections)
                if d_off >= 0:
                    while d_off + 32 <= len(mm):
                        attrs, name_rva, _, _, int_rva, _, _, _ = struct.unpack_from("<IIIIIIII", mm, d_off)
                        if attrs == 0 and name_rva == 0 and int_rva == 0:
                            break
                        # Handle VA-based legacy delay import descriptors if attrs == 0
                        name_off = _rva_to_off(name_rva, sections) if (attrs & 1) else -1
                        mod_name = _read_cstr(mm, name_off) if name_off >= 0 else ""
                        syms = _read_thunk_imports(mm, is_pe64, int_rva, sections) if (attrs & 1) else []
                        if mod_name:
                            delay_load.setdefault(mod_name, []).extend(syms)
                        d_off += 32

    for d in (standard, delay_load):
        for k in list(d.keys()):
            d[k] = sorted(set(d[k]))

    return {
        "path": str(dll_path),
        "standard": standard,
        "delay_load": delay_load,
    }


def find_ort_cuda_dlls() -> Tuple[Optional[Path], List[Path]]:
    """Locate onnxruntime installation dir, capi CUDA provider DLL, and all capi DLLs."""
    import importlib.util

    spec = importlib.util.find_spec("onnxruntime")
    if spec is None or not spec.submodule_search_locations:
        return None, []
    ort_dir = Path(next(iter(spec.submodule_search_locations)))
    capi_dir = ort_dir / "capi"
    if not capi_dir.is_dir():
        return None, []
    cuda_dll = capi_dir / "onnxruntime_providers_cuda.dll"
    all_dlls = sorted(capi_dir.glob("*.dll"))
    return (cuda_dll if cuda_dll.is_file() else None), all_dlls


def inspect_ort_cuda_imports(bin_dir: Path) -> Dict[str, Any]:
    """Compare all CUDA DLL imports of ORT CUDA provider against Layer A DLL exports."""
    t0 = time.perf_counter()
    cuda_provider_dll, all_capi_dlls = find_ort_cuda_dlls()
    if cuda_provider_dll is None:
        return {
            "status": "FAIL",
            "error": "onnxruntime_providers_cuda.dll not found in installed onnxruntime package",
            "duration_s": round(time.perf_counter() - t0, 4),
        }

    # Index exports of all DLLs in bin_dir
    bin_exports: Dict[str, Set[str]] = {}
    bin_export_files: Dict[str, str] = {}
    for dll in sorted(bin_dir.glob("*.dll")):
        try:
            exp = parse_pe_exports(dll)
            bin_exports[dll.name.lower()] = set(exp["names"])
            bin_export_files[dll.name.lower()] = dll.name
        except Exception as exc:  # pragma: no cover
            bin_exports[dll.name.lower()] = set()
            bin_export_files[dll.name.lower()] = f"{dll.name} (ERROR: {exc})"

    # Inspect onnxruntime_providers_cuda.dll
    parsed = parse_pe_imports(cuda_provider_dll)

    # Also check bundled site-packages/nvidia DLLs if any (informational)
    site_pkgs = cuda_provider_dll.parents[2]
    bundled_nvidia_dlls: List[str] = []
    nvidia_dir = site_pkgs / "nvidia"
    if nvidia_dir.is_dir():
        bundled_nvidia_dlls = sorted(str(p.relative_to(site_pkgs)) for p in nvidia_dir.rglob("*.dll"))

    # Merge standard + delay-load CUDA imports
    cuda_deps: Dict[str, Dict[str, Any]] = {}
    total_imported = 0
    total_satisfied = 0
    total_missing = 0
    missing_dlls: List[str] = []

    all_mod_names = sorted(
        set(parsed["standard"].keys()) | set(parsed["delay_load"].keys()),
        key=lambda s: s.lower(),
    )
    for mod in all_mod_names:
        if not is_cuda_dll(mod):
            continue
        std_syms = parsed["standard"].get(mod, [])
        dly_syms = parsed["delay_load"].get(mod, [])
        syms = sorted(set(std_syms) | set(dly_syms))
        total_imported += len(syms)
        key = mod.lower()
        present = key in bin_exports
        if not present:
            missing_dlls.append(mod)
            missing_syms = syms
            satisfied_count = 0
        else:
            exp_set = bin_exports[key]
            missing_syms = [s for s in syms if s not in exp_set]
            satisfied_count = len(syms) - len(missing_syms)
        total_satisfied += satisfied_count
        total_missing += len(missing_syms)
        cuda_deps[mod] = {
            "dll_present_in_bin_dir": present,
            "matched_file": bin_export_files.get(key),
            "import_kind": (
                "both" if (std_syms and dly_syms) else ("delay_load" if dly_syms else "standard")
            ),
            "imported_count": len(syms),
            "satisfied_count": satisfied_count,
            "missing_count": len(missing_syms),
            "missing_symbols": missing_syms,
            "all_imported_symbols": syms,
        }

    # Check non-CUDA imports briefly (for completeness)
    non_cuda_deps = sorted(m for m in all_mod_names if not is_cuda_dll(m))

    # Also note CUDA imports in other capi DLLs (e.g. onnxruntime.dll / shared)
    other_capi_cuda_imports: Dict[str, List[str]] = {}
    for dll in all_capi_dlls:
        if dll == cuda_provider_dll:
            continue
        try:
            op = parse_pe_imports(dll)
            cmods = sorted(
                m
                for m in (set(op["standard"].keys()) | set(op["delay_load"].keys()))
                if is_cuda_dll(m)
            )
            if cmods:
                other_capi_cuda_imports[dll.name] = cmods
        except Exception:
            pass

    return {
        "status": "PASS" if total_missing == 0 else "MISSING_SYMBOLS",
        "cuda_provider_dll": str(cuda_provider_dll),
        "cuda_provider_size_bytes": cuda_provider_dll.stat().st_size,
        "bin_dir": str(bin_dir),
        "total_cuda_dlls": len(cuda_deps),
        "total_imported_symbols": total_imported,
        "total_satisfied_symbols": total_satisfied,
        "total_missing_symbols": total_missing,
        "missing_dlls": missing_dlls,
        "cuda_dependencies": cuda_deps,
        "non_cuda_dependencies": non_cuda_deps,
        "other_capi_cuda_imports": other_capi_cuda_imports,
        "bundled_nvidia_wheel_dlls": bundled_nvidia_dlls,
        "duration_s": round(time.perf_counter() - t0, 4),
    }


# ---------------------------------------------------------------------------
# Layer A DLL & Intel oneAPI runtime injection
# ---------------------------------------------------------------------------

def inject_layer_a_runtime(bin_dir: Path, cache_dir: Path, oneapi_root: Path = DEFAULT_ONEAPI_ROOT) -> Dict[str, Any]:
    """Prepend bin_dir + oneAPI dirs to PATH, call os.add_dll_directory, and preload DLLs."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    oneapi_dirs = get_oneapi_bin_dirs(oneapi_root)
    prepend_dirs = [bin_dir] + oneapi_dirs
    prepend_strs = [str(p) for p in prepend_dirs]

    os.environ["PATH"] = ";".join(prepend_strs) + ";" + os.environ.get("PATH", "")
    os.environ["CUDA_A770_BIN_DIR"] = str(bin_dir)
    os.environ["CUDA_A770_CACHE_DIR"] = str(cache_dir)
    os.environ["ZES_ENABLE_SYSMAN"] = "1"
    os.environ["UR_L0_USE_IMMEDIATE_COMMANDLISTS"] = "1"
    os.environ["PYTHONUTF8"] = "1"

    added_dirs: List[str] = []
    if hasattr(os, "add_dll_directory"):
        for d in prepend_dirs:
            try:
                _DLL_DIR_HANDLES.append(os.add_dll_directory(str(d)))
                added_dirs.append(str(d))
            except OSError:
                pass

    preloaded: Dict[str, str] = {}
    preload_errors: Dict[str, str] = {}
    for dll_name in PRELOAD_DLL_ORDER:
        p = bin_dir / dll_name
        if not p.is_file():
            continue
        try:
            _PRELOADED_HANDLES[dll_name] = ctypes.CDLL(str(p), winmode=0)
            preloaded[dll_name] = str(p)
        except Exception as exc:
            preload_errors[dll_name] = f"{type(exc).__name__}: {exc}"

    return {
        "bin_dir": str(bin_dir),
        "cache_dir": str(cache_dir),
        "oneapi_dirs": [str(p) for p in oneapi_dirs],
        "added_dll_directories": added_dirs,
        "preloaded_dlls": preloaded,
        "preload_errors": preload_errors,
    }


def query_loaded_cuda_modules() -> Dict[str, str]:
    """Query actual loaded filesystem path for CUDA-family DLLs via Win32 GetModuleHandleW."""
    if sys.platform != "win32":
        return {}
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]
    k32.GetModuleHandleW.restype = ctypes.c_void_p
    k32.GetModuleFileNameW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint32]
    k32.GetModuleFileNameW.restype = ctypes.c_uint32

    names = list(PRELOAD_DLL_ORDER) + [
        "cublas64_11.dll",
        "cublasLt64_11.dll",
        "cudnn64_8.dll",
        "cufft64_10.dll",
        "cudart64_110.dll",
        "nvrtc64_112_0.dll",
        "onnxruntime_providers_cuda.dll",
        "onnxruntime_providers_shared.dll",
        "onnxruntime.dll",
    ]
    out: Dict[str, str] = {}
    buf = ctypes.create_unicode_buffer(1024)
    for name in names:
        h = k32.GetModuleHandleW(name)
        if h:
            n = k32.GetModuleFileNameW(h, buf, len(buf))
            if n > 0:
                out[name] = buf.value
    return out


# ---------------------------------------------------------------------------
# Programmatic ONNX production model builders (opset 17)
# ---------------------------------------------------------------------------

def _init_conv_weight(rng: Any, out_c: int, in_c: int, kh: int, kw: int) -> Any:
    import numpy as np

    fan_in = in_c * kh * kw
    scale = float(np.sqrt(2.0 / max(fan_in, 1)))
    return (rng.standard_normal((out_c, in_c, kh, kw)) * scale).astype(np.float32)


def _init_linear_weight(rng: Any, in_f: int, out_f: int) -> Any:
    import numpy as np

    scale = float(np.sqrt(1.0 / max(in_f, 1)))
    return (rng.standard_normal((in_f, out_f)) * scale).astype(np.float32)


def build_vision_convnet_onnx(out_path: Path) -> Dict[str, Any]:
    """Build Vision ConvNet Classifier: [8, 3, 224, 224] -> (Conv+BN+ReLU+MaxPool)x3 -> GAP -> Gemm."""
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(20260401)
    in_shape = [8, 3, 224, 224]
    out_classes = 1000
    channels = [(3, 16), (16, 32), (32, 64)]

    nodes = []
    inits = []
    cur = "x"
    for idx, (ic, oc) in enumerate(channels):
        w_name = f"conv{idx}_w"
        b_name = f"conv{idx}_b"
        bn_s = f"bn{idx}_scale"
        bn_b = f"bn{idx}_bias"
        bn_m = f"bn{idx}_mean"
        bn_v = f"bn{idx}_var"

        inits.append(numpy_helper.from_array(_init_conv_weight(rng, oc, ic, 3, 3), name=w_name))
        inits.append(numpy_helper.from_array(np.zeros((oc,), dtype=np.float32), name=b_name))
        inits.append(
            numpy_helper.from_array(rng.uniform(0.75, 1.25, size=(oc,)).astype(np.float32), name=bn_s)
        )
        inits.append(
            numpy_helper.from_array(rng.normal(0.0, 0.1, size=(oc,)).astype(np.float32), name=bn_b)
        )
        inits.append(
            numpy_helper.from_array(rng.normal(0.0, 0.1, size=(oc,)).astype(np.float32), name=bn_m)
        )
        inits.append(
            numpy_helper.from_array(rng.uniform(0.8, 1.5, size=(oc,)).astype(np.float32), name=bn_v)
        )

        c_out = f"conv{idx}_out"
        bn_out = f"bn{idx}_out"
        relu_out = f"relu{idx}_out"
        pool_out = f"pool{idx}_out"

        nodes.append(
            helper.make_node("Conv", [cur, w_name, b_name], [c_out], kernel_shape=[3, 3], pads=[1, 1, 1, 1])
        )
        nodes.append(
            helper.make_node(
                "BatchNormalization", [c_out, bn_s, bn_b, bn_m, bn_v], [bn_out], epsilon=1e-5
            )
        )
        nodes.append(helper.make_node("Relu", [bn_out], [relu_out]))
        nodes.append(helper.make_node("MaxPool", [relu_out], [pool_out], kernel_shape=[2, 2], strides=[2, 2]))
        cur = pool_out

    nodes.append(helper.make_node("GlobalAveragePool", [cur], ["gap_out"]))
    nodes.append(helper.make_node("Flatten", ["gap_out"], ["flat_out"], axis=1))

    # Gemm with transB=1 expects weight shape [out_classes, 64]
    fc_w = _init_linear_weight(rng, 64, out_classes).T.copy()
    fc_b = rng.normal(0.0, 0.05, size=(out_classes,)).astype(np.float32)
    inits.append(numpy_helper.from_array(fc_w, name="fc_w"))
    inits.append(numpy_helper.from_array(fc_b, name="fc_b"))
    nodes.append(helper.make_node("Gemm", ["flat_out", "fc_w", "fc_b"], ["logits"], alpha=1.0, beta=1.0, transB=1))

    graph = helper.make_graph(
        nodes,
        "VisionConvNetClassifier",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, in_shape)],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [8, out_classes])],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(out_path))

    inp = rng.standard_normal(in_shape).astype(np.float32)
    return {
        "name": "vision_convnet_cls",
        "title": "Vision ConvNet Classifier",
        "path": str(out_path),
        "input_name": "x",
        "input_shape": in_shape,
        "output_name": "logits",
        "output_shape": [8, out_classes],
        "size_bytes": out_path.stat().st_size,
        "sample_input": inp,
    }


def build_transformer_encoder_onnx(out_path: Path) -> Dict[str, Any]:
    """Build Transformer Encoder Block: [4, 128, 256] (LN + QKV Attn + Residual + GeLU MLP)."""
    import math

    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(20260402)
    bsz, seq, dim = 4, 128, 256
    heads = 4
    dk = dim // heads
    mlp_dim = 1024
    in_shape = [bsz, seq, dim]

    nodes = []
    inits = [
        numpy_helper.from_array(np.ones((dim,), dtype=np.float32), name="ln1_g"),
        numpy_helper.from_array(np.zeros((dim,), dtype=np.float32), name="ln1_b"),
        numpy_helper.from_array(np.ones((dim,), dtype=np.float32), name="ln2_g"),
        numpy_helper.from_array(np.zeros((dim,), dtype=np.float32), name="ln2_b"),
        numpy_helper.from_array(_init_linear_weight(rng, dim, dim), name="wq"),
        numpy_helper.from_array(_init_linear_weight(rng, dim, dim), name="wk"),
        numpy_helper.from_array(_init_linear_weight(rng, dim, dim), name="wv"),
        numpy_helper.from_array(_init_linear_weight(rng, dim, dim), name="wo"),
        numpy_helper.from_array(rng.normal(0.0, 0.02, size=(dim,)).astype(np.float32), name="bo"),
        numpy_helper.from_array(_init_linear_weight(rng, dim, mlp_dim), name="w1"),
        numpy_helper.from_array(rng.normal(0.0, 0.02, size=(mlp_dim,)).astype(np.float32), name="b1"),
        numpy_helper.from_array(_init_linear_weight(rng, mlp_dim, dim), name="w2"),
        numpy_helper.from_array(rng.normal(0.0, 0.02, size=(dim,)).astype(np.float32), name="b2"),
        numpy_helper.from_array(np.array([bsz, seq, heads, dk], dtype=np.int64), name="shape_bshd"),
        numpy_helper.from_array(np.array([bsz, seq, dim], dtype=np.int64), name="shape_bsd"),
        numpy_helper.from_array(np.array(1.0 / math.sqrt(dk), dtype=np.float32), name="attn_scale"),
        numpy_helper.from_array(np.array(0.5, dtype=np.float32), name="c_half"),
        numpy_helper.from_array(np.array(1.0, dtype=np.float32), name="c_one"),
        numpy_helper.from_array(np.array(math.sqrt(2.0), dtype=np.float32), name="c_sqrt2"),
    ]

    # Pre-LN 1
    nodes.append(helper.make_node("LayerNormalization", ["hidden_states", "ln1_g", "ln1_b"], ["ln1_out"], axis=-1, epsilon=1e-5))

    # Q, K, V projections
    nodes.append(helper.make_node("MatMul", ["ln1_out", "wq"], ["q_lin"]))
    nodes.append(helper.make_node("MatMul", ["ln1_out", "wk"], ["k_lin"]))
    nodes.append(helper.make_node("MatMul", ["ln1_out", "wv"], ["v_lin"]))

    # Reshape & transpose to [B, H, S, d_k] (and K^T to [B, H, d_k, S])
    nodes.append(helper.make_node("Reshape", ["q_lin", "shape_bshd"], ["q_4d"]))
    nodes.append(helper.make_node("Reshape", ["k_lin", "shape_bshd"], ["k_4d"]))
    nodes.append(helper.make_node("Reshape", ["v_lin", "shape_bshd"], ["v_4d"]))
    nodes.append(helper.make_node("Transpose", ["q_4d"], ["q_h"], perm=[0, 2, 1, 3]))
    nodes.append(helper.make_node("Transpose", ["k_4d"], ["k_ht"], perm=[0, 2, 3, 1]))
    nodes.append(helper.make_node("Transpose", ["v_4d"], ["v_h"], perm=[0, 2, 1, 3]))

    # Scaled Dot-Product Attention
    nodes.append(helper.make_node("MatMul", ["q_h", "k_ht"], ["attn_raw"]))
    nodes.append(helper.make_node("Mul", ["attn_raw", "attn_scale"], ["attn_scaled"]))
    nodes.append(helper.make_node("Softmax", ["attn_scaled"], ["attn_probs"], axis=-1))
    nodes.append(helper.make_node("MatMul", ["attn_probs", "v_h"], ["ctx_h"]))

    # Merge heads + output projection + residual
    nodes.append(helper.make_node("Transpose", ["ctx_h"], ["ctx_4d"], perm=[0, 2, 1, 3]))
    nodes.append(helper.make_node("Reshape", ["ctx_4d", "shape_bsd"], ["ctx_flat"]))
    nodes.append(helper.make_node("MatMul", ["ctx_flat", "wo"], ["attn_proj"]))
    nodes.append(helper.make_node("Add", ["attn_proj", "bo"], ["attn_out"]))
    nodes.append(helper.make_node("Add", ["hidden_states", "attn_out"], ["res1"]))

    # Pre-LN 2 + MLP with exact opset-17 GeLU: 0.5 * x * (1 + Erf(x / sqrt(2)))
    nodes.append(helper.make_node("LayerNormalization", ["res1", "ln2_g", "ln2_b"], ["ln2_out"], axis=-1, epsilon=1e-5))
    nodes.append(helper.make_node("MatMul", ["ln2_out", "w1"], ["fc1_mm"]))
    nodes.append(helper.make_node("Add", ["fc1_mm", "b1"], ["fc1"]))
    nodes.append(helper.make_node("Div", ["fc1", "c_sqrt2"], ["gelu_div"]))
    nodes.append(helper.make_node("Erf", ["gelu_div"], ["gelu_erf"]))
    nodes.append(helper.make_node("Add", ["gelu_erf", "c_one"], ["gelu_add"]))
    nodes.append(helper.make_node("Mul", ["fc1", "gelu_add"], ["gelu_mul"]))
    nodes.append(helper.make_node("Mul", ["gelu_mul", "c_half"], ["gelu_out"]))
    nodes.append(helper.make_node("MatMul", ["gelu_out", "w2"], ["fc2_mm"]))
    nodes.append(helper.make_node("Add", ["fc2_mm", "b2"], ["mlp_out"]))
    nodes.append(helper.make_node("Add", ["res1", "mlp_out"], ["output"]))

    graph = helper.make_graph(
        nodes,
        "TransformerEncoderBlock",
        [helper.make_tensor_value_info("hidden_states", TensorProto.FLOAT, in_shape)],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, in_shape)],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(out_path))

    inp = rng.standard_normal(in_shape).astype(np.float32)
    return {
        "name": "transformer_encoder_block",
        "title": "Transformer Encoder Block",
        "path": str(out_path),
        "input_name": "hidden_states",
        "input_shape": in_shape,
        "output_name": "output",
        "output_shape": in_shape,
        "size_bytes": out_path.stat().st_size,
        "sample_input": inp,
    }


def build_super_resolution_2x_onnx(out_path: Path) -> Dict[str, Any]:
    """Build Super-Resolution 2x Upscaler: [1, 3, 256, 256] -> [1, 3, 512, 512] via DepthToSpace."""
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(20260403)
    in_shape = [1, 3, 256, 256]
    out_shape = [1, 3, 512, 512]
    layers = [(3, 32), (32, 64), (64, 32)]

    nodes = []
    inits = []
    cur = "lr_image"
    for idx, (ic, oc) in enumerate(layers):
        wn = f"sr_conv{idx}_w"
        bn = f"sr_conv{idx}_b"
        inits.append(numpy_helper.from_array(_init_conv_weight(rng, oc, ic, 3, 3), name=wn))
        inits.append(numpy_helper.from_array(np.zeros((oc,), dtype=np.float32), name=bn))
        co = f"sr_conv{idx}_out"
        ao = f"sr_lrelu{idx}_out"
        nodes.append(helper.make_node("Conv", [cur, wn, bn], [co], kernel_shape=[3, 3], pads=[1, 1, 1, 1]))
        nodes.append(helper.make_node("LeakyRelu", [co], [ao], alpha=0.2))
        cur = ao

    # Final conv -> 3 * (2*2) = 12 channels -> DepthToSpace(blocksize=2, CRD)
    inits.append(numpy_helper.from_array(_init_conv_weight(rng, 12, 32, 3, 3), name="sr_final_w"))
    inits.append(numpy_helper.from_array(np.zeros((12,), dtype=np.float32), name="sr_final_b"))
    nodes.append(
        helper.make_node("Conv", [cur, "sr_final_w", "sr_final_b"], ["sr_subpixel"], kernel_shape=[3, 3], pads=[1, 1, 1, 1])
    )
    nodes.append(
        helper.make_node("DepthToSpace", ["sr_subpixel"], ["hr_image"], blocksize=2, mode="CRD")
    )

    graph = helper.make_graph(
        nodes,
        "SuperResolution2xUpscaler",
        [helper.make_tensor_value_info("lr_image", TensorProto.FLOAT, in_shape)],
        [helper.make_tensor_value_info("hr_image", TensorProto.FLOAT, out_shape)],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(out_path))

    inp = rng.uniform(0.0, 1.0, size=in_shape).astype(np.float32)
    return {
        "name": "super_resolution_2x",
        "title": "Super-Resolution 2x Upscaler",
        "path": str(out_path),
        "input_name": "lr_image",
        "input_shape": in_shape,
        "output_name": "hr_image",
        "output_shape": out_shape,
        "size_bytes": out_path.stat().st_size,
        "sample_input": inp,
    }


# ---------------------------------------------------------------------------
# ONNX Runtime execution & CPU vs CUDA benchmark
# ---------------------------------------------------------------------------

def _bench_session(sess: Any, feed: Dict[str, Any], warmup: int, iters: int) -> Tuple[Any, Dict[str, float]]:
    import numpy as np

    out = None
    for _ in range(warmup):
        out = sess.run(None, feed)[0]
    times_ms: List[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = sess.run(None, feed)[0]
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times_ms, dtype=np.float64)
    stats = {
        "mean_ms": round(float(arr.mean()), 4),
        "median_ms": round(float(np.median(arr)), 4),
        "min_ms": round(float(arr.min()), 4),
        "max_ms": round(float(arr.max()), 4),
    }
    return out, stats


def run_single_model(spec: Dict[str, Any], warmup: int, iters: int) -> Dict[str, Any]:
    import numpy as np
    import onnxruntime as ort

    t0 = time.perf_counter()
    res: Dict[str, Any] = {
        "name": spec["name"],
        "title": spec["title"],
        "model_path": spec["path"],
        "model_size_bytes": spec["size_bytes"],
        "input_shape": spec["input_shape"],
        "output_shape": spec["output_shape"],
        "status": "FAIL",
    }

    feed = {spec["input_name"]: spec["sample_input"]}

    # 1. CPU reference
    try:
        cpu_opts = ort.SessionOptions()
        cpu_opts.log_severity_level = 3
        cpu_sess = ort.InferenceSession(spec["path"], sess_options=cpu_opts, providers=["CPUExecutionProvider"])
        cpu_out, cpu_stats = _bench_session(cpu_sess, feed, warmup=max(1, min(warmup, 2)), iters=max(3, min(iters, 5)))
        res["cpu_providers"] = cpu_sess.get_providers()
        res["cpu_latency"] = cpu_stats
    except Exception as exc:
        res["error"] = f"CPUExecutionProvider failed: {type(exc).__name__}: {exc}"
        res["traceback"] = traceback.format_exc()
        res["duration_s"] = round(time.perf_counter() - t0, 3)
        return res

    # 2. CUDAExecutionProvider (strictly NO silent CPU fallback!)
    try:
        gpu_opts = ort.SessionOptions()
        gpu_opts.log_severity_level = 3
        gpu_opts.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        cuda_provider_opts = {
            "device_id": 0,
            "cudnn_conv_algo_search": "DEFAULT",
            "do_copy_in_default_stream": 1,
        }
        gpu_sess = ort.InferenceSession(
            spec["path"],
            sess_options=gpu_opts,
            providers=[("CUDAExecutionProvider", cuda_provider_opts)],
        )
        active_providers = list(gpu_sess.get_providers())
        res["gpu_providers"] = active_providers
        if not active_providers or active_providers[0] != "CUDAExecutionProvider":
            res["error"] = (
                f"Silent CPU fallback detected! Expected providers[0]=='CUDAExecutionProvider', "
                f"got {active_providers}"
            )
            res["duration_s"] = round(time.perf_counter() - t0, 3)
            return res

        # Run a profiled single pass to verify EVERY executed node ran on CUDAExecutionProvider.
        prof_opts = ort.SessionOptions()
        prof_opts.log_severity_level = 3
        prof_opts.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        prof_opts.enable_profiling = True
        prof_opts.profile_file_prefix = str(Path(spec["path"]).parent.parent / f"prof_{spec['name']}")
        prof_sess = ort.InferenceSession(
            spec["path"],
            sess_options=prof_opts,
            providers=[("CUDAExecutionProvider", cuda_provider_opts)],
        )
        _ = prof_sess.run(None, feed)[0]
        prof_path = Path(prof_sess.end_profiling())
        try:
            prof_events = json.loads(prof_path.read_text(encoding="utf-8"))
        finally:
            try:
                prof_path.unlink(missing_ok=True)
            except OSError:
                pass
        node_providers: Dict[str, int] = {}
        op_counts: Dict[str, int] = {}
        for ev in prof_events:
            if ev.get("cat") == "Node":
                ev_args = ev.get("args", {})
                pr = ev_args.get("provider", "UNKNOWN")
                op = ev_args.get("op_name", "UNKNOWN")
                node_providers[pr] = node_providers.get(pr, 0) + 1
                op_key = f"{op}@{pr}"
                op_counts[op_key] = op_counts.get(op_key, 0) + 1
        cuda_nodes = node_providers.get("CUDAExecutionProvider", 0)
        cpu_nodes = node_providers.get("CPUExecutionProvider", 0)
        res["node_providers"] = node_providers
        res["cuda_node_count"] = cuda_nodes
        res["cpu_node_count"] = cpu_nodes
        res["op_provider_counts"] = dict(sorted(op_counts.items()))
        if cuda_nodes == 0 or cpu_nodes > 0:
            res["error"] = f"Unexpected node placement (no CPU nodes allowed): {node_providers}"
            res["duration_s"] = round(time.perf_counter() - t0, 3)
            return res

        gpu_out, gpu_stats = _bench_session(gpu_sess, feed, warmup=warmup, iters=iters)
        res["gpu_latency"] = gpu_stats

        diff = np.abs(gpu_out.astype(np.float64) - cpu_out.astype(np.float64))
        max_abs_err = float(diff.max())
        mean_abs_err = float(diff.mean())
        denom = np.maximum(np.abs(cpu_out.astype(np.float64)), 1e-6)
        max_rel_err = float((diff / denom).max())
        has_nan_inf = bool(not np.all(np.isfinite(gpu_out)))

        cpu_med = cpu_stats["median_ms"]
        gpu_med = gpu_stats["median_ms"]
        speedup = round(cpu_med / gpu_med, 3) if gpu_med > 0 else 0.0

        res.update(
            {
                "max_abs_err": max_abs_err,
                "mean_abs_err": mean_abs_err,
                "max_rel_err": max_rel_err,
                "has_nan_or_inf": has_nan_inf,
                "speedup_vs_cpu_median": speedup,
                "passed_accuracy": (not has_nan_inf) and (max_abs_err < 1e-3),
            }
        )
        if res["passed_accuracy"]:
            res["status"] = "PASS"
        else:
            res["error"] = (
                f"Accuracy check failed: max_abs_err={max_abs_err:.6e}, finite={not has_nan_inf} (threshold < 1e-3)"
            )
    except Exception as exc:
        res["error"] = f"CUDAExecutionProvider failed: {type(exc).__name__}: {exc}"
        res["traceback"] = traceback.format_exc()

    res["duration_s"] = round(time.perf_counter() - t0, 3)
    return res


def main() -> int:
    parser = argparse.ArgumentParser(description="ONNX Runtime CUDAExecutionProvider Frontier Suite")
    parser.add_argument("--json", type=Path, default=DEFAULT_JSON_OUT, help="Path to write JSON report")
    parser.add_argument("--bin-dir", type=Path, default=DEFAULT_BIN_DIR, help="Layer A CUDA DLL directory")
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR, help="Directory for generated ONNX models")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR, help="PTX cache directory")
    parser.add_argument("--warmup", type=int, default=3, help="Warmup iterations per model")
    parser.add_argument("--iters", type=int, default=10, help="Timed iterations per model")
    parser.add_argument("--inspect-only", action="store_true", help="Only inspect PE imports vs exports")
    args = parser.parse_args()

    t_start = time.perf_counter()
    report: Dict[str, Any] = {
        "scenario": "onnxruntime_cuda_ep",
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "python_executable": sys.executable,
        "python_version": sys.version,
        "bin_dir": str(args.bin_dir),
        "cache_dir": str(args.cache_dir),
        "status": "FAIL",
    }

    # Step 1: PE Import/Export audit (before loading ORT so we catch everything even on load error)
    print(f"[1/3] Inspecting CUDA DLL imports of onnxruntime_providers_cuda.dll vs {args.bin_dir} ...")
    pe_audit = inspect_ort_cuda_imports(args.bin_dir)
    report["pe_audit"] = pe_audit
    print(
        f"  -> {pe_audit.get('total_satisfied_symbols', 0)}/{pe_audit.get('total_imported_symbols', 0)} "
        f"symbols satisfied across {pe_audit.get('total_cuda_dlls', 0)} CUDA DLL(s) "
        f"({pe_audit.get('total_missing_symbols', -1)} missing) in {pe_audit.get('duration_s', 0):.3f}s"
    )
    for mod, info in pe_audit.get("cuda_dependencies", {}).items():
        if info["missing_count"] > 0:
            preview = ", ".join(info["missing_symbols"][:12])
            extra = f" ... (+{info['missing_count'] - 12} more)" if info["missing_count"] > 12 else ""
            print(f"  [MISSING] {mod} (present={info['dll_present_in_bin_dir']}, kind={info['import_kind']}): {info['missing_count']}/{info['imported_count']} missing -> {preview}{extra}")
        else:
            print(f"  [OK]      {mod} ({info['import_kind']}): {info['satisfied_count']}/{info['imported_count']} satisfied -> {info['matched_file']}")

    if pe_audit.get("bundled_nvidia_wheel_dlls"):
        print(f"  [INFO] Found {len(pe_audit['bundled_nvidia_wheel_dlls'])} bundled nvidia wheel DLL(s) in site-packages/nvidia")

    if args.inspect_only:
        report["status"] = pe_audit.get("status", "FAIL")
        report["total_duration_s"] = round(time.perf_counter() - t_start, 3)
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved inspection JSON to {args.json}")
        return 0 if report["status"] == "PASS" else 2

    # Step 2: Build 3 production ONNX models
    print(f"[2/3] Building 3 production ONNX models in {args.models_dir} ...")
    model_specs = [
        build_vision_convnet_onnx(args.models_dir / "vision_convnet_cls.onnx"),
        build_transformer_encoder_onnx(args.models_dir / "transformer_encoder_block.onnx"),
        build_super_resolution_2x_onnx(args.models_dir / "super_resolution_2x.onnx"),
    ]
    for ms in model_specs:
        print(f"  -> Built {ms['title']}: {ms['path']} ({ms['size_bytes'] / 1024:.1f} KiB, {ms['input_shape']} -> {ms['output_shape']})")

    # Step 3: Inject Layer A DLLs + oneAPI runtime dirs & execute via unmodified onnxruntime-gpu
    print("[3/3] Injecting Layer A DLLs + Intel oneAPI runtime dirs and running ONNX Runtime CUDAExecutionProvider ...")
    inj = inject_layer_a_runtime(args.bin_dir, args.cache_dir)
    report["dll_injection"] = inj
    if inj["preload_errors"]:
        print(f"  [WARN] Preload errors: {inj['preload_errors']}")

    try:
        import onnx
        import onnxruntime as ort

        report["onnx_version"] = onnx.__version__
        report["onnxruntime_version"] = ort.__version__
        report["onnxruntime_available_providers"] = ort.get_available_providers()
        print(f"  -> onnx={onnx.__version__}, onnxruntime={ort.__version__}, providers={report['onnxruntime_available_providers']}")
    except Exception as exc:
        report["error"] = f"Failed to import onnxruntime: {type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
        report["loaded_cuda_modules"] = query_loaded_cuda_modules()
        report["total_duration_s"] = round(time.perf_counter() - t_start, 3)
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return 1

    model_results: List[Dict[str, Any]] = []
    for ms in model_specs:
        print(f"  -> Running {ms['title']} ({ms['name']}) ...")
        mr = run_single_model(ms, warmup=args.warmup, iters=args.iters)
        model_results.append(mr)
        if mr["status"] == "PASS":
            print(
                f"     [PASS] providers={mr['gpu_providers']} nodes={mr.get('node_providers')} "
                f"gpu={mr['gpu_latency']['median_ms']:.2f}ms cpu={mr['cpu_latency']['median_ms']:.2f}ms "
                f"speedup={mr['speedup_vs_cpu_median']:.2f}x max_abs_err={mr['max_abs_err']:.3e}"
            )
        else:
            print(f"     [FAIL] {mr.get('error', 'unknown error')}")

    report["loaded_cuda_modules"] = query_loaded_cuda_modules()
    report["models"] = model_results
    passed = sum(1 for m in model_results if m["status"] == "PASS")
    report["passed_models"] = passed
    report["total_models"] = len(model_results)
    report["status"] = "PASS" if passed == len(model_results) else ("PARTIAL" if passed > 0 else "FAIL")
    report["total_duration_s"] = round(time.perf_counter() - t_start, 3)

    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSummary: {report['status']} ({passed}/{len(model_results)} models passed) in {report['total_duration_s']:.2f}s")
    print(f"Loaded CUDA modules: {report['loaded_cuda_modules']}")
    print(f"JSON report written to {args.json}")
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
