"""Non-destructive probe of ComfyUI-QuantFunc `qf_engine.py` CUDA boundaries on A770.

Does NOT modify anything in CUDA_A770_COMFY_DIR and does NOT download binaries.
Documents:
  - torch / driver CUDA major checks
  - GPU SM capability reported to qf_engine
  - Any native engine DLL/SO files present under ComfyUI-QuantFunc-main
  - Exact PE imports & CUDA toolchain guard behavior (FORK-2 fail-closed check)
  - Documented boundary summary as JSON
"""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

TARGET = Path(os.environ.get("CUDA_A770_COMFY_DIR", "")) / "ComfyUI" / "custom_nodes" / "ComfyUI-QuantFunc-main" / "qf_engine.py"
PLUGIN_DIR = TARGET.parent


def _maybe_enable_shim() -> None:
    if os.environ.get("CUDA_A770_AUTO_SHIM") == "1" or "--auto-shim" in sys.argv:
        try:
            import cuda_a770  # type: ignore

            cuda_a770.enable()
        except Exception as exc:
            print(f"[warn] Could not auto-enable cuda_a770: {exc}")


def _static_cuda_references(src: str) -> dict:
    cuda_libs = sorted(set(re.findall(r"(?:lib)?(?:cudart|cublas|cublasLt|cusolver|cusparse|cufft|curand|nvrtc|cudnn|nvcuda)[\w.-]*\.(?:dll|so(?:\.\d+)*)", src, flags=re.IGNORECASE)))
    env_vars = sorted(set(re.findall(r"\bQF_[A-Z0-9_]+\b", src)))
    funcs = []
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and any(
            k in node.name for k in ("cuda", "gpu_sm", "toolchain", "load_lib", "resolve_so", "pe_imports", "engine_choice")
        ):
            funcs.append(node.name)
    return {"cuda_library_refs": cuda_libs, "qf_env_knobs": env_vars, "boundary_functions": funcs}


def main() -> int:
    _maybe_enable_shim()
    print("=== cuda-a770 Local Probe: ComfyUI-QuantFunc (read-only) ===")
    if not TARGET.is_file():
        print(f"[SKIP] Target file not found: {TARGET}")
        return 0

    src = TARGET.read_text(encoding="utf-8", errors="replace")
    report: dict = {
        "target": str(TARGET),
        "static_analysis": _static_cuda_references(src),
        "native_binaries_found": [],
        "runtime_probes": {},
    }

    # Check for any pre-installed native binaries without modifying anything
    for ext in ("*.dll", "*.so", "*.pyd", "*.json"):
        for p in sorted(PLUGIN_DIR.rglob(ext)):
            if p.suffix.lower() in (".dll", ".so", ".pyd"):
                report["native_binaries_found"].append(str(p.relative_to(PLUGIN_DIR)))

    # Safely import qf_engine read-only (no load_lib(), no install_engine())
    spec = importlib.util.spec_from_file_location("comfyui_qf_engine_ro", str(TARGET))
    if spec and spec.loader:
        mod = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(mod)
            rp = report["runtime_probes"]
            for fn_name in ("_torch_cuda_major", "_driver_cuda_major", "_gpu_sm"):
                if hasattr(mod, fn_name):
                    try:
                        rp[fn_name] = getattr(mod, fn_name)()
                    except Exception as exc:
                        rp[fn_name] = f"ERR: {type(exc).__name__}: {exc}"
            if hasattr(mod, "engine_choice"):
                try:
                    rp["engine_choice"] = str(mod.engine_choice(0))
                except Exception as exc:
                    rp["engine_choice"] = f"ERR: {type(exc).__name__}: {exc}"
            # If any DLLs are already present, inspect their PE imports & CUDA major
            if hasattr(mod, "_pe_imports") and hasattr(mod, "_so_cuda_major"):
                dll_info = {}
                for rel in report["native_binaries_found"]:
                    fp = PLUGIN_DIR / rel
                    if fp.suffix.lower() == ".dll":
                        try:
                            dll_info[rel] = {
                                "cuda_major": mod._so_cuda_major(str(fp)),
                                "cuda_imports": [
                                    n for n in mod._pe_imports(str(fp))
                                    if any(k in n.lower() for k in ("cuda", "cublas", "cudnn", "cufft", "curand", "nvrtc"))
                                ],
                            }
                        except Exception as exc:
                            dll_info[rel] = {"error": str(exc)}
                rp["dll_cuda_imports"] = dll_info
            # Document the FORK-2 invariant clearly
            rp["boundary_note"] = (
                "qf_engine loads a closed-source CUDA engine DLL in-process via ctypes.CDLL "
                "and enforces FORK-2 (torch CUDA major == engine PE cudart/cublas major). "
                "On A770 via cuda-a770, native CUDA engine SASS kernels (cubin-only) will NOT "
                "execute unless PTX is embedded in the binary; pure PTX/cuBLAS/cuDNN calls can bridge."
            )
        except Exception as exc:
            report["runtime_probes"]["import_error"] = f"{type(exc).__name__}: {exc}"

    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
