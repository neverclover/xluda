"""Non-destructive test of ComfyUI-INT4-Fast's Triton kernels via cuda-a770.

IMPORTANT: Does NOT modify anything inside CUDA_A770_COMFY_DIR.
Imports `int8_fused_kernel.py` read-only via importlib and exercises its
rowwise INT8 quantization and INT8 fused dequant linear functions against a
pure-PyTorch reference.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import torch

TARGET = Path(os.environ.get("CUDA_A770_COMFY_DIR", "")) / "ComfyUI" / "custom_nodes" / "ComfyUI-INT4-Fast-main" / "int8_fused_kernel.py"


def _maybe_enable_shim() -> None:
    if os.environ.get("CUDA_A770_AUTO_SHIM") == "1" or "--auto-shim" in sys.argv:
        try:
            import cuda_a770  # type: ignore

            cuda_a770.enable()
        except Exception as exc:
            print(f"[warn] Could not auto-enable cuda_a770: {exc}")


def main() -> int:
    _maybe_enable_shim()
    print("=== cuda-a770 Local Test: ComfyUI-INT4-Fast (read-only) ===")
    if not TARGET.is_file():
        print(f"[SKIP] Target file not found: {TARGET}")
        return 0

    print(f"Target: {TARGET}")
    print(f"torch.cuda.is_available() = {torch.cuda.is_available()}")
    try:
        import triton  # type: ignore

        print(f"triton version            = {getattr(triton, '__version__', 'unknown')}")
    except Exception as exc:
        print(f"[SKIP] Triton not available in this Python environment: {exc}")
        return 0

    if not torch.cuda.is_available():
        print("[SKIP] CUDA shim not active")
        return 0

    spec = importlib.util.spec_from_file_location("comfyui_int8_fused_kernel_ro", str(TARGET))
    if spec is None or spec.loader is None:
        print("[FAIL] Could not create importlib spec")
        return 1

    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except Exception as exc:
        print(f"[FAIL] Module import failed on this backend: {type(exc).__name__}: {exc}")
        return 1

    failures = 0
    torch.manual_seed(42)
    M, K, N = 128, 256, 256
    x = torch.randn(M, K, device="cuda", dtype=torch.float16)
    try:
        q_x, s_x = mod.triton_quantize_rowwise(x)
        recon = q_x.to(torch.float32) * s_x
        ref_scale = (x.float().abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-30)
        ref_q = torch.clamp(torch.round(x.float() / ref_scale), -128, 127).to(torch.int8)
        diff_q = (q_x.int() - ref_q.int()).abs().max().item()
        mean_err = (recon - x.float()).abs().mean().item()
        assert diff_q <= 1 and mean_err < 1e-2, f"quantize mismatch diff_q={diff_q} mean_err={mean_err}"
        print(f"  [PASS] triton_quantize_rowwise: max_int_diff={diff_q} mean_recon_err={mean_err:.4e}")
    except Exception as exc:
        print(f"  [FAIL] triton_quantize_rowwise failed: {type(exc).__name__}: {exc}")
        return 1

    if not hasattr(mod, "triton_int8_linear") or not hasattr(mod, "triton_int8_linear_per_row"):
        print("[FAIL] Expected triton_int8_linear and triton_int8_linear_per_row in module")
        return 1

    # 2. triton_int8_linear uses a single scalar weight scale per call in its kernel (scale_b = tl.load(b_scale_ptr)).
    try:
        w_f = torch.randn(N, K, device="cuda", dtype=torch.float16)
        bias = torch.randn(N, device="cuda", dtype=torch.float16)
        ws_scalar = (w_f.float().abs().amax() / 127.0).clamp(min=1e-30)
        wq_scalar = torch.clamp(torch.round(w_f.float() / ws_scalar), -128, 127).to(torch.int8)
        out = mod.triton_int8_linear(x, wq_scalar, ws_scalar.reshape(1), bias=bias, compute_dtype=torch.float16)
        ref = (q_x.float() * s_x) @ (wq_scalar.float() * ws_scalar).t() + bias.float()
        rel = ((out.float() - ref).abs().mean() / (ref.abs().mean() + 1e-6)).item()
        assert rel < 1e-2, f"scalar linear rel err too high: {rel}"
        print(f"  [PASS] triton_int8_linear: mean_rel_err={rel:.4e}")
    except Exception as exc:
        print(f"  [FAIL] triton_int8_linear failed: {type(exc).__name__}: {exc}")
        failures += 1

    # 3. Per-row weight scales must use the per-row linear entry point.
    try:
        w_f = torch.randn(N, K, device="cuda", dtype=torch.float16)
        w_q, w_s = mod.triton_quantize_rowwise(w_f)
        out = mod.triton_int8_linear_per_row(x, w_q, w_s.squeeze(-1), bias=None, compute_dtype=torch.float16)
        ref = (q_x.float() * s_x) @ (w_q.float() * w_s).t()
        rel = ((out.float() - ref).abs().mean() / (ref.abs().mean() + 1e-6)).item()
        assert rel < 1e-2, f"per-row linear rel err too high: {rel}"
        print(f"  [PASS] triton_int8_linear_per_row: mean_rel_err={rel:.4e}")
    except Exception as exc:
        print(f"  [FAIL] triton_int8_linear_per_row failed: {type(exc).__name__}: {exc}")
        failures += 1

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
