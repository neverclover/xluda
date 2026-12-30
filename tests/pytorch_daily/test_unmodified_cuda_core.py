"""Unmodified PyTorch CUDA core API & throughput test for cuda-a770.

Tests standard `.cuda()`, `device="cuda"`, `torch.cuda.amp.autocast()`,
`torch.cuda.amp.GradScaler()`, `Stream`/`Event`, `torch.backends.cuda`,
`torch.backends.cudnn`, and memory stats, then compares wall-clock throughput
against native `torch.xpu`.
"""

from __future__ import annotations

import os
import sys
import time
from typing import Callable, Tuple

import torch
import torch.nn.functional as F


def _maybe_enable_shim() -> None:
    if os.environ.get("CUDA_A770_AUTO_SHIM") == "1" or "--auto-shim" in sys.argv:
        try:
            import cuda_a770  # type: ignore

            cuda_a770.enable()
        except Exception as exc:
            print(f"[warn] Could not auto-enable cuda_a770: {exc}")


def _sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elif device.startswith("xpu") and hasattr(torch, "xpu"):
        torch.xpu.synchronize()


def _bench(fn: Callable[[], None], device: str, warmup: int = 5, iters: int = 20) -> float:
    for _ in range(warmup):
        fn()
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    _sync(device)
    return (time.perf_counter() - t0) * 1000.0 / iters


def test_metadata_and_backends() -> None:
    print("\n--- Device Metadata & Backends ---")
    assert torch.cuda.is_available(), "torch.cuda.is_available() returned False"
    count = torch.cuda.device_count()
    name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    props = torch.cuda.get_device_properties(0)
    print(f"  device_count = {count}")
    print(f"  name         = {name}")
    print(f"  capability   = {cap}")
    print(f"  total_memory = {props.total_memory / (1024**3):.2f} GB")
    print(f"  cudnn.avail  = {torch.backends.cudnn.is_available()}")
    print(f"  cudnn.ver    = {torch.backends.cudnn.version()}")
    print(f"  sdp_flash    = {getattr(torch.backends.cuda, 'flash_sdp_enabled', lambda: 'N/A')()}")
    free_b, total_b = torch.cuda.mem_get_info(0)
    print(f"  mem_get_info = {free_b / (1024**3):.2f} GB free / {total_b / (1024**3):.2f} GB total")
    assert total_b > 12 * (1024**3), f"Expected >12GB VRAM, got {total_b}"
    print("  [PASS] metadata_and_backends")


def test_core_tensor_ops() -> None:
    print("\n--- Core Unmodified .cuda() / device='cuda' Ops ---")
    a = torch.randn(512, 512, dtype=torch.float32).cuda()
    b = torch.randn(512, 512, dtype=torch.float32, device="cuda")
    c = a @ b
    ref = a.cpu() @ b.cpu()
    err = (c.cpu() - ref).abs().max().item()
    assert err < 1e-2, f"FP32 matmul err too high: {err}"
    print(f"  [PASS] matmul FP32 (.cuda() + device='cuda') max_err={err:.2e}")

    # Elementwise, reduction, norm, softmax
    x = torch.randn(64, 256, device="cuda", dtype=torch.float32)
    y = F.softmax(F.gelu(x) + x.mean(dim=-1, keepdim=True), dim=-1)
    sums = y.sum(dim=-1)
    s_err = (sums - 1.0).abs().max().item()
    assert s_err < 1e-4, f"Softmax row sum err: {s_err}"
    print(f"  [PASS] gelu + reduce + softmax max_sum_err={s_err:.2e}")

    # Copy / slicing / indexing / dtype casts
    h = x.to(torch.float16).to(torch.float32)
    h_err = (h - x).abs().max().item()
    assert h_err < 1e-2
    print(f"  [PASS] fp16 roundtrip cast max_err={h_err:.2e}")


def test_amp_and_gradscaler() -> None:
    print("\n--- torch.cuda.amp.autocast() & GradScaler() ---")
    model = torch.nn.Sequential(
        torch.nn.Linear(256, 512),
        torch.nn.GELU(),
        torch.nn.Linear(512, 64),
    ).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scaler = torch.cuda.amp.GradScaler()

    x = torch.randn(32, 256, device="cuda")
    target = torch.randn(32, 64, device="cuda")
    losses = []
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(dtype=torch.float16):
            out = model(x)
            loss = F.mse_loss(out, target)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        losses.append(loss.item())

    assert losses[-1] < losses[0], f"Expected loss decrease, got {losses}"
    print(f"  [PASS] AMP autocast + GradScaler: loss {losses[0]:.4f} -> {losses[-1]:.4f}")


def test_streams_and_events() -> None:
    print("\n--- torch.cuda.Stream & torch.cuda.Event ---")
    s = torch.cuda.Stream()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    a = torch.randn(2048, 2048, device="cuda", dtype=torch.float16)
    b = torch.randn(2048, 2048, device="cuda", dtype=torch.float16)

    with torch.cuda.stream(s):
        ev0.record(s)
        c = a @ b
        ev1.record(s)
    ev1.synchronize()
    ms = ev0.elapsed_time(ev1)
    assert torch.isfinite(c).all().item()
    assert ms >= 0.0
    print(f"  [PASS] Stream + Event elapsed_time={ms:.3f} ms")


def _compare_pair(name: str, builder: Callable[[str], Callable[[], None]]) -> Tuple[float, float]:
    cuda_fn = builder("cuda")
    cuda_ms = _bench(cuda_fn, "cuda")
    xpu_ms = -1.0
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        xpu_fn = builder("xpu")
        xpu_ms = _bench(xpu_fn, "xpu")
        overhead = ((cuda_ms - xpu_ms) / xpu_ms) * 100.0 if xpu_ms > 0 else 0.0
        print(f"  {name:28s} | cuda={cuda_ms:7.3f} ms | xpu={xpu_ms:7.3f} ms | overhead={overhead:+6.2f}%")
    else:
        print(f"  {name:28s} | cuda={cuda_ms:7.3f} ms | xpu=N/A")
    return cuda_ms, xpu_ms


def test_throughput_vs_xpu() -> None:
    print("\n--- Throughput Comparison: cuda_a770 vs native torch.xpu ---")

    def make_gemm(dev: str, dtype: torch.dtype, n: int):
        a = torch.randn(n, n, device=dev, dtype=dtype)
        b = torch.randn(n, n, device=dev, dtype=dtype)
        return lambda: a @ b

    def make_sdpa(dev: str):
        q = torch.randn(8, 16, 256, 64, device=dev, dtype=torch.float16)
        k = torch.randn(8, 16, 256, 64, device=dev, dtype=torch.float16)
        v = torch.randn(8, 16, 256, 64, device=dev, dtype=torch.float16)
        return lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True)

    def make_conv(dev: str):
        x = torch.randn(16, 64, 56, 56, device=dev, dtype=torch.float16)
        w = torch.randn(64, 64, 3, 3, device=dev, dtype=torch.float16)
        return lambda: F.conv2d(x, w, padding=1)

    _compare_pair("FP32 GEMM 2048x2048", lambda d: make_gemm(d, torch.float32, 2048))
    _compare_pair("FP16 GEMM 2048x2048", lambda d: make_gemm(d, torch.float16, 2048))
    _compare_pair("FP16 GEMM 4096x4096", lambda d: make_gemm(d, torch.float16, 4096))
    _compare_pair("Causal SDPA (8,16,256,64)", make_sdpa)
    _compare_pair("Conv2d 3x3 FP16 (16,64,56)", make_conv)


def main() -> int:
    _maybe_enable_shim()
    print("=== cuda-a770 PyTorch Unmodified CUDA Core Suite ===")
    test_metadata_and_backends()
    test_core_tensor_ops()
    test_amp_and_gradscaler()
    test_streams_and_events()
    test_throughput_vs_xpu()
    print("\n=== ALL CORE CHECKS PASSED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
