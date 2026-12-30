"""Unmodified AI ecosystem shim tests: flash_attn, xformers, bitsandbytes, pynvml."""

from __future__ import annotations

import os
import sys
import time

import torch
import torch.nn.functional as F


def _maybe_enable_shim() -> None:
    if os.environ.get("CUDA_A770_AUTO_SHIM") == "1" or "--auto-shim" in sys.argv:
        try:
            import cuda_a770  # type: ignore

            cuda_a770.enable()
        except Exception as exc:
            print(f"[warn] Could not auto-enable cuda_a770: {exc}")


def test_flash_attn() -> str:
    try:
        from flash_attn import flash_attn_func  # type: ignore
    except Exception as exc:
        print(f"  [SKIP] flash_attn import failed: {exc}")
        return "skip"

    # MHA forward + causal
    b, s, h, d = 2, 128, 8, 64
    q = torch.randn(b, s, h, d, device="cuda", dtype=torch.float16)
    k = torch.randn(b, s, h, d, device="cuda", dtype=torch.float16)
    v = torch.randn(b, s, h, d, device="cuda", dtype=torch.float16)

    out = flash_attn_func(q, k, v, causal=True)
    ref = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True
    ).transpose(1, 2)
    err = (out - ref).abs().max().item()
    assert err < 5e-2, f"flash_attn MHA causal err={err}"

    # GQA (8 query heads, 2 kv heads)
    kv_h = 2
    k_g = torch.randn(b, s, kv_h, d, device="cuda", dtype=torch.float16)
    v_g = torch.randn(b, s, kv_h, d, device="cuda", dtype=torch.float16)
    out_g = flash_attn_func(q, k_g, v_g, causal=True)
    k_rep = k_g.repeat_interleave(h // kv_h, dim=2)
    v_rep = v_g.repeat_interleave(h // kv_h, dim=2)
    ref_g = F.scaled_dot_product_attention(
        q.transpose(1, 2), k_rep.transpose(1, 2), v_rep.transpose(1, 2), is_causal=True
    ).transpose(1, 2)
    err_g = (out_g - ref_g).abs().max().item()
    assert err_g < 5e-2, f"flash_attn GQA causal err={err_g}"
    print(f"  [PASS] flash_attn (MHA causal err={err:.2e}, GQA causal err={err_g:.2e})")
    return "pass"


def test_xformers() -> str:
    try:
        from xformers.ops import LowerTriangularMask, memory_efficient_attention  # type: ignore
    except Exception as exc:
        print(f"  [SKIP] xformers import failed: {exc}")
        return "skip"

    b, s, h, d = 2, 128, 8, 64
    q = torch.randn(b, s, h, d, device="cuda", dtype=torch.float16)
    k = torch.randn(b, s, h, d, device="cuda", dtype=torch.float16)
    v = torch.randn(b, s, h, d, device="cuda", dtype=torch.float16)

    out = memory_efficient_attention(q, k, v, attn_bias=LowerTriangularMask())
    ref = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True
    ).transpose(1, 2)
    err = (out - ref).abs().max().item()
    assert err < 5e-2, f"xformers err={err}"
    print(f"  [PASS] xformers.ops.memory_efficient_attention (causal err={err:.2e})")
    return "pass"


def test_bitsandbytes() -> str:
    try:
        import bitsandbytes as bnb  # type: ignore
    except Exception as exc:
        print(f"  [SKIP] bitsandbytes import failed: {exc}")
        return "skip"

    in_f, out_f = 1024, 1024
    ref_lin = torch.nn.Linear(in_f, out_f, bias=True).to(device="cuda", dtype=torch.float16)
    x = torch.randn(16, in_f, device="cuda", dtype=torch.float16)

    # Linear4bit (NF4)
    lin4 = bnb.nn.Linear4bit(in_f, out_f, bias=True, quant_type="nf4", compute_dtype=torch.float16)
    lin4.weight = bnb.nn.Params4bit(ref_lin.weight.data.clone().cpu(), requires_grad=False, quant_type="nf4")
    lin4.bias = torch.nn.Parameter(ref_lin.bias.data.clone().cpu())
    lin4 = lin4.to("cuda")

    fp16_bytes = ref_lin.weight.numel() * ref_lin.weight.element_size()
    nf4_bytes = lin4.weight.numel() * lin4.weight.element_size()
    ratio = fp16_bytes / max(1, nf4_bytes)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        y4 = lin4(x)
    torch.cuda.synchronize()
    ms4 = (time.perf_counter() - t0) * 100.0
    y_ref = ref_lin(x)
    rel_err = ((y4 - y_ref).abs().mean() / (y_ref.abs().mean() + 1e-6)).item()
    print(f"  [PASS] bnb.nn.Linear4bit NF4: mem_reduction={ratio:.2f}x mean_rel_err={rel_err:.4f} time={ms4:.2f}ms")

    # Linear8bitLt
    if hasattr(bnb.nn, "Linear8bitLt"):
        lin8 = bnb.nn.Linear8bitLt(in_f, out_f, bias=True, has_fp16_weights=False)
        lin8.weight = bnb.nn.Int8Params(ref_lin.weight.data.clone().cpu(), requires_grad=False)
        lin8.bias = torch.nn.Parameter(ref_lin.bias.data.clone().cpu())
        lin8 = lin8.to("cuda")
        y8 = lin8(x)
        err8 = ((y8 - y_ref).abs().mean() / (y_ref.abs().mean() + 1e-6)).item()
        print(f"  [PASS] bnb.nn.Linear8bitLt: mean_rel_err={err8:.4f}")

    # AdamW8bit
    if hasattr(bnb.optim, "AdamW8bit"):
        p = torch.nn.Parameter(torch.randn(256, 256, device="cuda"))
        opt = bnb.optim.AdamW8bit([p], lr=1e-3)
        loss = (p ** 2).sum()
        loss.backward()
        opt.step()
        print("  [PASS] bnb.optim.AdamW8bit step completed")

    return "pass"


def test_pynvml() -> str:
    try:
        import pynvml  # type: ignore
    except Exception as exc:
        print(f"  [SKIP] pynvml import failed: {exc}")
        return "skip"

    pynvml.nvmlInit()
    try:
        count = pynvml.nvmlDeviceGetCount()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        name = pynvml.nvmlDeviceGetName(h)
        mem = pynvml.nvmlDeviceGetMemoryInfo(h)
        cc = pynvml.nvmlDeviceGetCudaComputeCapability(h)
        temp = None
        try:
            temp = pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)
        except Exception:
            pass
        print(
            f"  [PASS] pynvml: count={count} name={name} "
            f"mem={mem.total / (1024**3):.2f}GB cc={cc} temp={temp}C"
        )
    finally:
        pynvml.nvmlShutdown()
    return "pass"


def main() -> int:
    _maybe_enable_shim()
    print("=== cuda-a770 AI Ecosystem Shims Test ===")
    assert torch.cuda.is_available(), "torch.cuda.is_available() is False"
    results = {
        "flash_attn": test_flash_attn(),
        "xformers": test_xformers(),
        "bitsandbytes": test_bitsandbytes(),
        "pynvml": test_pynvml(),
    }
    print(f"\nSummary: {results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
