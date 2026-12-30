"""Unmodified CUDA training workloads comparing cuda_a770 shim vs native torch.xpu.

Workloads:
  (a) ResNet-style ConvNet FP16 AMP training (Conv2d + BatchNorm2d + ReLU + Residual)
  (b) Mini-GPT Transformer training (AdamW + autocast + GradScaler + LayerNorm + Causal SDPA + backward)
"""

from __future__ import annotations

import contextlib
import os
import sys
import time
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


def _maybe_enable_shim() -> None:
    if os.environ.get("CUDA_A770_AUTO_SHIM") == "1" or "--auto-shim" in sys.argv:
        try:
            import cuda_a770  # type: ignore

            cuda_a770.enable()
        except Exception as exc:
            print(f"[warn] Could not auto-enable cuda_a770: {exc}")


class ResBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + x)


class MiniResNet(nn.Module):
    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
        )
        self.blocks = nn.Sequential(ResBlock(64), ResBlock(64), ResBlock(64))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.blocks(x)
        x = self.pool(x).flatten(1)
        return self.fc(x)


class GPTBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        qkv = self.qkv(self.ln1(x)).view(b, t, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).contiguous().view(b, t, c)
        x = x + self.proj(attn)
        x = x + self.mlp(self.ln2(x))
        return x


class MiniGPT(nn.Module):
    def __init__(self, vocab_size: int = 2048, seq_len: int = 128, d_model: int = 256, n_heads: int = 8, n_layers: int = 4) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(seq_len, d_model)
        self.blocks = nn.ModuleList([GPTBlock(d_model, n_heads) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        b, t = idx.shape
        pos = torch.arange(0, t, device=idx.device).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.ln_f(x))


def _sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "xpu" and hasattr(torch, "xpu"):
        torch.xpu.synchronize()


def _autocast(device: str):
    if device == "cuda":
        return torch.cuda.amp.autocast(dtype=torch.float16)
    if device == "xpu":
        return torch.amp.autocast("xpu", dtype=torch.float16)
    return contextlib.nullcontext()


def run_resnet_training(device: str, warmup: int = 3, steps: int = 12) -> Dict[str, float]:
    torch.manual_seed(0)
    batch, img = 32, 64
    model = MiniResNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scaler = torch.cuda.amp.GradScaler() if device == "cuda" else None

    x = torch.randn(batch, 3, img, img, device=device)
    y = torch.randint(0, 10, (batch,), device=device)

    def step() -> float:
        opt.zero_grad(set_to_none=True)
        with _autocast(device):
            loss = F.cross_entropy(model(x), y)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            opt.step()
        return loss.item()

    first_loss = step()
    for _ in range(warmup):
        step()
    _sync(device)

    t0 = time.perf_counter()
    last_loss = first_loss
    for _ in range(steps):
        last_loss = step()
    _sync(device)
    step_ms = (time.perf_counter() - t0) * 1000.0 / steps
    samples_s = batch / (step_ms / 1000.0)
    return {"step_ms": step_ms, "throughput": samples_s, "loss0": first_loss, "loss1": last_loss}


def run_minigpt_training(device: str, warmup: int = 3, steps: int = 12) -> Dict[str, float]:
    torch.manual_seed(0)
    batch, seq_len, vocab = 16, 128, 2048
    model = MiniGPT(vocab_size=vocab, seq_len=seq_len).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    scaler = torch.cuda.amp.GradScaler() if device == "cuda" else None

    idx = torch.randint(0, vocab, (batch, seq_len), device=device)
    tgt = torch.randint(0, vocab, (batch, seq_len), device=device)

    def step() -> float:
        opt.zero_grad(set_to_none=True)
        with _autocast(device):
            logits = model(idx)
            loss = F.cross_entropy(logits.view(-1, vocab), tgt.view(-1))
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            opt.step()
        return loss.item()

    first_loss = step()
    for _ in range(warmup):
        step()
    _sync(device)

    t0 = time.perf_counter()
    last_loss = first_loss
    for _ in range(steps):
        last_loss = step()
    _sync(device)
    step_ms = (time.perf_counter() - t0) * 1000.0 / steps
    tok_s = (batch * seq_len) / (step_ms / 1000.0)
    return {"step_ms": step_ms, "throughput": tok_s, "loss0": first_loss, "loss1": last_loss}


def main() -> int:
    _maybe_enable_shim()
    print("=== cuda-a770 Unmodified CUDA Training Workloads ===")
    assert torch.cuda.is_available(), "torch.cuda.is_available() is False"
    has_xpu = hasattr(torch, "xpu") and torch.xpu.is_available()

    print("\n(a) ResNet-style ConvNet FP16 AMP Training")
    rc = run_resnet_training("cuda")
    print(f"  cuda: {rc['step_ms']:7.2f} ms/step | {rc['throughput']:8.1f} img/s | loss {rc['loss0']:.3f} -> {rc['loss1']:.3f}")
    if has_xpu:
        rx = run_resnet_training("xpu")
        ov = ((rc["step_ms"] - rx["step_ms"]) / rx["step_ms"]) * 100.0
        print(f"  xpu : {rx['step_ms']:7.2f} ms/step | {rx['throughput']:8.1f} img/s | loss {rx['loss0']:.3f} -> {rx['loss1']:.3f} | overhead={ov:+.2f}%")
    assert rc["loss1"] < rc["loss0"], "ResNet CUDA loss did not decrease"

    print("\n(b) Mini-GPT Transformer FP16 AMP Training (Causal SDPA + AdamW)")
    gc = run_minigpt_training("cuda")
    print(f"  cuda: {gc['step_ms']:7.2f} ms/step | {gc['throughput']:8.1f} tok/s | loss {gc['loss0']:.3f} -> {gc['loss1']:.3f}")
    if has_xpu:
        gx = run_minigpt_training("xpu")
        ov = ((gc["step_ms"] - gx["step_ms"]) / gx["step_ms"]) * 100.0
        print(f"  xpu : {gx['step_ms']:7.2f} ms/step | {gx['throughput']:8.1f} tok/s | loss {gx['loss0']:.3f} -> {gx['loss1']:.3f} | overhead={ov:+.2f}%")
    assert gc["loss1"] < gc["loss0"], "Mini-GPT CUDA loss did not decrease"

    print("\n=== TRAINING WORKLOADS PASSED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
