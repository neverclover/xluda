"""Standalone verification & VRAM benchmark suite for Liger-Kernel and Apex shims.

Tests on Intel Arc A770 (PyTorch XPU) when available (falls back to CPU for
functional parity checks, marking VRAM benchmark skipped if XPU is absent).

Usage:
    python tests/ai_ops_suite/test_liger_apex.py --json results.json
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# Ensure repo's python/ directory is importable standalone.
_REPO_PYTHON = Path(__file__).resolve().parents[2] / "python"
if _REPO_PYTHON.is_dir() and str(_REPO_PYTHON) not in sys.path:
    sys.path.insert(0, str(_REPO_PYTHON))

from cuda_a770.shims.fused_kernels_shim import (  # noqa: E402
    build_apex_modules,
    build_liger_kernel_modules,
    get_last_rmsnorm_backend,
    get_triton_last_error,
)


def _sync(device: torch.device) -> None:
    if device.type == "xpu":
        torch.xpu.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def _max_abs_err(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.detach().float() - b.detach().float()).abs().max().item())


def _max_rel_err(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-6) -> float:
    af = a.detach().float()
    bf = b.detach().float()
    return float(((af - bf).abs() / (bf.abs().clamp_min(eps))).max().item())


def _assert_close(
    name: str,
    actual: torch.Tensor,
    expected: torch.Tensor,
    atol: float,
    rtol: float,
) -> Tuple[float, float]:
    abs_e = _max_abs_err(actual, expected)
    rel_e = _max_rel_err(actual, expected)
    if not torch.allclose(actual.float(), expected.float(), atol=atol, rtol=rtol):
        raise AssertionError(
            f"{name} mismatch: max_abs={abs_e:.6e}, max_rel={rel_e:.6e} "
            f"(atol={atol}, rtol={rtol})"
        )
    return abs_e, rel_e


def _ref_rmsnorm(x: torch.Tensor, weight: Optional[torch.Tensor], eps: float) -> torch.Tensor:
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    if weight is not None:
        y = y * weight.float()
    return y.to(x.dtype)


def _ref_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: Optional[torch.Tensor] = None,
    unsqueeze_dim: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    def _rot_half(t: torch.Tensor) -> torch.Tensor:
        h = t.shape[-1] // 2
        return torch.cat((-t[..., h:], t[..., :h]), dim=-1)

    if position_ids is not None:
        if cos.dim() == 2:
            cos = cos[position_ids]
            sin = sin[position_ids]
        elif cos.dim() == 3 and cos.shape[0] == 1:
            cos = cos.squeeze(0)[position_ids]
            sin = sin.squeeze(0)[position_ids]
    c = cos.unsqueeze(unsqueeze_dim).float()
    s = sin.unsqueeze(unsqueeze_dim).float()
    q_ref = (q.float() * c + _rot_half(q.float()) * s).to(q.dtype)
    k_ref = (k.float() * c + _rot_half(k.float()) * s).to(k.dtype)
    return q_ref, k_ref


def _ref_ce(
    logits: torch.Tensor,
    target: torch.Tensor,
    ignore_index: int = -100,
    label_smoothing: float = 0.0,
    reduction: str = "mean",
    softcap: Optional[float] = None,
    z_loss_weight: float = 0.0,
) -> torch.Tensor:
    lf = logits.float()
    if softcap is not None and softcap > 0.0:
        lf = softcap * torch.tanh(lf / softcap)
    tgt = target.long()
    ce = F.cross_entropy(
        lf,
        tgt,
        ignore_index=ignore_index,
        label_smoothing=label_smoothing,
        reduction=reduction,
    )
    if z_loss_weight != 0.0:
        valid = tgt != ignore_index
        lse = torch.logsumexp(lf, dim=-1)
        z = torch.where(valid, z_loss_weight * lse.square(), torch.zeros_like(lse))
        if reduction == "mean":
            z = z.sum() / valid.sum().float().clamp_min(1.0)
        elif reduction == "sum":
            z = z.sum()
        ce = ce + z
    return ce


def _check_liger_rmsnorm(liger_tf, device: torch.device, metrics: Dict[str, Any]) -> str:
    torch.manual_seed(0)
    details = []
    for dtype, tol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
        x1 = torch.randn(4, 128, 512, device=device, dtype=dtype, requires_grad=True)
        x2 = x1.detach().clone().requires_grad_(True)
        mod = liger_tf.LigerRMSNorm(512, eps=1e-6).to(device=device, dtype=dtype)
        w_ref = mod.weight.detach().clone().requires_grad_(True)

        y = mod(x1)
        y_ref = _ref_rmsnorm(x2, w_ref, eps=1e-6)
        dy = torch.randn_like(y)
        y.backward(dy)
        y_ref.backward(dy)

        _assert_close(f"rmsnorm.y[{dtype}]", y, y_ref, atol=tol, rtol=tol)
        _assert_close(f"rmsnorm.dx[{dtype}]", x1.grad, x2.grad, atol=tol, rtol=tol)
        _assert_close(f"rmsnorm.dw[{dtype}]", mod.weight.grad, w_ref.grad, atol=tol, rtol=tol)
        details.append(f"{str(dtype).replace('torch.', '')}:{mod.last_backend}")

    backend = get_last_rmsnorm_backend()
    err = get_triton_last_error()
    metrics["rmsnorm_backend"] = backend
    metrics["rmsnorm_triton_ran"] = backend == "triton_xpu"
    if err:
        metrics["rmsnorm_triton_error"] = err
    return f"backend={backend} ({', '.join(details)})" + (f" fallback_reason={err}" if err else "")


def _check_liger_ops_bundle(liger_tf, device: torch.device, metrics: Dict[str, Any]) -> str:
    torch.manual_seed(1)
    # 1. LigerLayerNorm
    for dtype, tol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
        ln = liger_tf.LigerLayerNorm(256, eps=1e-5).to(device=device, dtype=dtype)
        x1 = torch.randn(3, 32, 256, device=device, dtype=dtype, requires_grad=True)
        x2 = x1.detach().clone().requires_grad_(True)
        w_ref = ln.weight.detach().clone().requires_grad_(True)
        b_ref = ln.bias.detach().clone().requires_grad_(True)

        y = ln(x1)
        y_ref = F.layer_norm(x2.float(), (256,), w_ref.float(), b_ref.float(), 1e-5).to(dtype)
        dy = torch.randn_like(y)
        y.backward(dy)
        y_ref.backward(dy)
        _assert_close(f"layernorm.y[{dtype}]", y, y_ref, atol=tol, rtol=tol)
        _assert_close(f"layernorm.dx[{dtype}]", x1.grad, x2.grad, atol=tol, rtol=tol)
        _assert_close(f"layernorm.dw[{dtype}]", ln.weight.grad, w_ref.grad, atol=tol, rtol=tol)
        _assert_close(f"layernorm.db[{dtype}]", ln.bias.grad, b_ref.grad, atol=tol, rtol=tol)

    # 2. LigerSwiGLUMLP
    cfg = SimpleNamespace(hidden_size=128, intermediate_size=256, mlp_bias=False)
    swiglu = liger_tf.LigerSwiGLUMLP(cfg).to(device=device, dtype=torch.float32)
    x1 = torch.randn(2, 16, 128, device=device, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    y = swiglu(x1)
    y_ref = F.linear(
        F.silu(F.linear(x2, swiglu.gate_proj.weight.detach()))
        * F.linear(x2, swiglu.up_proj.weight.detach()),
        swiglu.down_proj.weight.detach(),
    )
    dy = torch.randn_like(y)
    y.backward(dy)
    y_ref.backward(dy)
    _assert_close("swiglu.y", y, y_ref, atol=1e-4, rtol=1e-4)
    _assert_close("swiglu.dx", x1.grad, x2.grad, atol=1e-4, rtol=1e-4)

    # 3. LigerGEGLUMLP
    geglu = liger_tf.LigerGEGLUMLP(hidden_size=128, intermediate_size=256).to(device=device)
    x1 = torch.randn(2, 16, 128, device=device, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    y = geglu(x1)
    y_ref = F.linear(
        F.gelu(F.linear(x2, geglu.gate_proj.weight.detach()), approximate="tanh")
        * F.linear(x2, geglu.up_proj.weight.detach()),
        geglu.down_proj.weight.detach(),
    )
    dy = torch.randn_like(y)
    y.backward(dy)
    y_ref.backward(dy)
    _assert_close("geglu.y", y, y_ref, atol=1e-4, rtol=1e-4)
    _assert_close("geglu.dx", x1.grad, x2.grad, atol=1e-4, rtol=1e-4)

    # 4. liger_rotary_pos_emb (with and without position_ids)
    bsz, n_heads, seqlen, dim = 2, 8, 32, 64
    q1 = torch.randn(bsz, n_heads, seqlen, dim, device=device, requires_grad=True)
    k1 = torch.randn(bsz, n_heads, seqlen, dim, device=device, requires_grad=True)
    q2 = q1.detach().clone().requires_grad_(True)
    k2 = k1.detach().clone().requires_grad_(True)
    cos = torch.cos(torch.randn(bsz, seqlen, dim, device=device))
    sin = torch.sin(torch.randn(bsz, seqlen, dim, device=device))
    qo, ko = liger_tf.liger_rotary_pos_emb(q1, k1, cos, sin, unsqueeze_dim=1)
    qr, kr = _ref_rope(q2, k2, cos, sin, unsqueeze_dim=1)
    gq, gk = torch.randn_like(qo), torch.randn_like(ko)
    (qo * gq).sum().backward()
    (ko * gk).sum().backward()
    (qr * gq).sum().backward()
    (kr * gk).sum().backward()
    _assert_close("rope.q", qo, qr, atol=1e-5, rtol=1e-5)
    _assert_close("rope.k", ko, kr, atol=1e-5, rtol=1e-5)
    _assert_close("rope.dq", q1.grad, q2.grad, atol=1e-5, rtol=1e-5)
    _assert_close("rope.dk", k1.grad, k2.grad, atol=1e-5, rtol=1e-5)

    # With position_ids and 2D cos/sin
    cos2 = torch.cos(torch.randn(64, dim, device=device))
    sin2 = torch.sin(torch.randn(64, dim, device=device))
    pos = torch.randint(0, 64, (bsz, seqlen), device=device)
    qo2, ko2 = liger_tf.liger_rotary_pos_emb(q1.detach(), k1.detach(), cos2, sin2, position_ids=pos)
    qr2, kr2 = _ref_rope(q2.detach(), k2.detach(), cos2, sin2, position_ids=pos)
    _assert_close("rope.pos.q", qo2, qr2, atol=1e-5, rtol=1e-5)
    _assert_close("rope.pos.k", ko2, kr2, atol=1e-5, rtol=1e-5)

    # 5. LigerCrossEntropyLoss
    ce_fn = liger_tf.LigerCrossEntropyLoss(
        ignore_index=-100,
        label_smoothing=0.1,
        reduction="mean",
        softcap=30.0,
        z_loss_weight=1e-4,
    )
    logits1 = torch.randn(64, 512, device=device, dtype=torch.bfloat16, requires_grad=True)
    logits2 = logits1.detach().clone().requires_grad_(True)
    target = torch.randint(0, 512, (64,), device=device)
    target[::7] = -100
    l1 = ce_fn(logits1, target)
    l2 = _ref_ce(
        logits2, target, ignore_index=-100, label_smoothing=0.1, reduction="mean", softcap=30.0, z_loss_weight=1e-4
    )
    l1.backward()
    l2.backward()
    _assert_close("ce.loss", l1, l2, atol=2e-2, rtol=2e-2)
    _assert_close("ce.grad", logits1.grad, logits2.grad, atol=2e-2, rtol=2e-2)

    metrics["liger_bundle_ops"] = ["LigerLayerNorm", "LigerSwiGLUMLP", "LigerGEGLUMLP", "liger_rotary_pos_emb", "LigerCrossEntropyLoss"]
    return "all 5 ops matched fwd+bwd reference"


def _check_fused_linear_ce_parity(liger_tf, device: torch.device, metrics: Dict[str, Any]) -> str:
    torch.manual_seed(42)
    cases = [
        dict(name="fp32_basic", n=256, h=128, v=512, dtype=torch.float32, chunk=64, smooth=0.0, softcap=None, z=0.0, bias=True, reduction="mean", tol=2e-4),
        dict(name="fp32_smooth_softcap", n=256, h=128, v=512, dtype=torch.float32, chunk=64, smooth=0.1, softcap=30.0, z=0.0, bias=True, reduction="mean", tol=2e-4),
        dict(name="fp32_zloss_none", n=192, h=96, v=384, dtype=torch.float32, chunk=64, smooth=0.1, softcap=30.0, z=1e-4, bias=True, reduction="none", tol=2e-4),
        dict(name="bf16_smooth_softcap", n=256, h=128, v=512, dtype=torch.bfloat16, chunk=64, smooth=0.1, softcap=30.0, z=0.0, bias=True, reduction="mean", tol=3e-2),
        dict(name="bf16_basic_zloss", n=256, h=128, v=512, dtype=torch.bfloat16, chunk=64, smooth=0.0, softcap=None, z=1e-4, bias=True, reduction="mean", tol=3e-2),
    ]
    summary = {}
    for c in cases:
        x1 = torch.randn(c["n"], c["h"], device=device, dtype=c["dtype"], requires_grad=True)
        w1 = (torch.randn(c["v"], c["h"], device=device, dtype=c["dtype"]) * 0.1).detach().requires_grad_(True)
        b1 = (torch.randn(c["v"], device=device, dtype=c["dtype"]) * 0.05).detach().requires_grad_(True) if c["bias"] else None
        y = torch.randint(0, c["v"], (c["n"],), device=device)
        y[::9] = -100

        x2 = x1.detach().clone().requires_grad_(True)
        w2 = w1.detach().clone().requires_grad_(True)
        b2 = b1.detach().clone().requires_grad_(True) if b1 is not None else None

        crit = liger_tf.LigerFusedLinearCrossEntropyLoss(
            ignore_index=-100,
            lse_square_scale=c["z"],
            label_smoothing=c["smooth"],
            reduction=c["reduction"],
            softcap=c["softcap"],
            return_z_loss=(c["z"] > 0.0),
            chunk_size=c["chunk"],
        )
        out = crit(w1, x1, y, bias=b1)
        loss1 = out[0] if isinstance(out, tuple) else out

        logits_ref = F.linear(x2, w2, b2)
        loss2 = _ref_ce(
            logits_ref,
            y,
            ignore_index=-100,
            label_smoothing=c["smooth"],
            reduction=c["reduction"],
            softcap=c["softcap"],
            z_loss_weight=c["z"],
        )

        if c["reduction"] == "none":
            g_out = torch.randn_like(loss1)
            loss1.backward(g_out)
            loss2.backward(g_out)
        else:
            loss1.backward()
            loss2.backward()

        tol = c["tol"]
        le, _ = _assert_close(f"{c['name']}.loss", loss1, loss2, atol=tol, rtol=tol)
        dxe, _ = _assert_close(f"{c['name']}.dx", x1.grad, x2.grad, atol=tol, rtol=tol)
        dwe, _ = _assert_close(f"{c['name']}.dW", w1.grad, w2.grad, atol=tol, rtol=tol)
        dbe = 0.0
        if b1 is not None and b2 is not None:
            dbe, _ = _assert_close(f"{c['name']}.db", b1.grad, b2.grad, atol=tol, rtol=tol)
        summary[c["name"]] = {"loss_err": le, "dx_err": dxe, "dW_err": dwe, "db_err": dbe}

    metrics["flce_parity"] = summary
    return f"{len(cases)} cases exact (fp32 max_err={max(summary['fp32_smooth_softcap'].values()):.2e}, bf16 max_err={max(summary['bf16_smooth_softcap'].values()):.2e})"


def _check_fused_linear_ce_vram(liger_tf, device: torch.device, metrics: Dict[str, Any]) -> str:
    if device.type != "xpu":
        metrics["flce_vram_skipped"] = True
        return "SKIPPED (not running on XPU)"

    n_tokens, hidden, vocab = 4096, 1024, 32768
    dtype = torch.bfloat16
    results: Dict[str, Dict[str, float]] = {}

    for label, dt in (("bf16", dtype), ("fp16", torch.float16)):
        x = torch.randn(n_tokens, hidden, device=device, dtype=dt, requires_grad=True)
        w = (torch.randn(vocab, hidden, device=device, dtype=dt) * 0.02).detach().requires_grad_(True)
        b = torch.zeros(vocab, device=device, dtype=dt, requires_grad=True)
        y = torch.randint(0, vocab, (n_tokens,), device=device)

        # Measure naive forward + backward peak VRAM.
        gc.collect()
        torch.xpu.empty_cache()
        _sync(device)
        torch.xpu.reset_peak_memory_stats()

        logits = F.linear(x, w, b)
        loss_naive = F.cross_entropy(logits, y, ignore_index=-100)
        loss_naive.backward()
        _sync(device)
        naive_peak_mb = torch.xpu.max_memory_allocated() / (1024.0 ** 2)

        del logits, loss_naive
        x.grad = None
        w.grad = None
        b.grad = None
        gc.collect()
        torch.xpu.empty_cache()
        _sync(device)
        torch.xpu.reset_peak_memory_stats()

        # Measure LigerFusedLinearCrossEntropyLoss forward + backward peak VRAM.
        crit = liger_tf.LigerFusedLinearCrossEntropyLoss(ignore_index=-100, chunk_size=1024)
        loss_fused = crit(w, x, y, bias=b)
        loss_fused.backward()
        _sync(device)
        fused_peak_mb = torch.xpu.max_memory_allocated() / (1024.0 ** 2)

        reduction_pct = (1.0 - fused_peak_mb / max(naive_peak_mb, 1e-6)) * 100.0
        results[label] = {
            "naive_peak_mb": round(naive_peak_mb, 2),
            "fused_peak_mb": round(fused_peak_mb, 2),
            "reduction_pct": round(reduction_pct, 2),
        }

        del loss_fused, x, w, b, y
        gc.collect()
        torch.xpu.empty_cache()
        _sync(device)

    metrics["flce_vram"] = results
    primary = results["bf16"]
    if primary["reduction_pct"] < 50.0:
        raise AssertionError(
            f"Peak VRAM reduction too low for bf16: {primary['reduction_pct']:.2f}% "
            f"(naive={primary['naive_peak_mb']:.1f} MB, fused={primary['fused_peak_mb']:.1f} MB, need >=50%)"
        )
    if results["fp16"]["reduction_pct"] < 50.0:
        raise AssertionError(
            f"Peak VRAM reduction too low for fp16: {results['fp16']['reduction_pct']:.2f}% "
            f"(naive={results['fp16']['naive_peak_mb']:.1f} MB, fused={results['fp16']['fused_peak_mb']:.1f} MB, need >=50%)"
        )
    return (
        f"bf16: {primary['naive_peak_mb']:.1f}MB -> {primary['fused_peak_mb']:.1f}MB (-{primary['reduction_pct']:.1f}%), "
        f"fp16: {results['fp16']['naive_peak_mb']:.1f}MB -> {results['fp16']['fused_peak_mb']:.1f}MB (-{results['fp16']['reduction_pct']:.1f}%)"
    )


def _check_apex(apex_mods: Dict[str, Any], device: torch.device, metrics: Dict[str, Any]) -> str:
    norm = apex_mods["apex.normalization"]
    opt = apex_mods["apex.optimizers"]
    amp = apex_mods["apex.amp"]

    torch.manual_seed(7)
    # 1. Normalization classes
    for cls in (norm.FusedRMSNorm, norm.MixedFusedRMSNorm):
        m = cls(256, eps=1e-6).to(device=device, dtype=torch.bfloat16)
        x1 = torch.randn(2, 32, 256, device=device, dtype=torch.bfloat16, requires_grad=True)
        x2 = x1.detach().clone().requires_grad_(True)
        w_ref = m.weight.detach().clone().requires_grad_(True)
        y = m(x1)
        y_ref = _ref_rmsnorm(x2, w_ref, eps=1e-6)
        dy = torch.randn_like(y)
        y.backward(dy)
        y_ref.backward(dy)
        _assert_close(f"{cls.__name__}.y", y, y_ref, atol=2e-2, rtol=2e-2)
        _assert_close(f"{cls.__name__}.dx", x1.grad, x2.grad, atol=2e-2, rtol=2e-2)

    for cls in (norm.FusedLayerNorm, norm.MixedFusedLayerNorm):
        m = cls(256, eps=1e-5).to(device=device, dtype=torch.bfloat16)
        x1 = torch.randn(2, 32, 256, device=device, dtype=torch.bfloat16, requires_grad=True)
        x2 = x1.detach().clone().requires_grad_(True)
        w_ref = m.weight.detach().clone().requires_grad_(True)
        b_ref = m.bias.detach().clone().requires_grad_(True)
        y = m(x1)
        y_ref = F.layer_norm(x2.float(), (256,), w_ref.float(), b_ref.float(), 1e-5).to(torch.bfloat16)
        dy = torch.randn_like(y)
        y.backward(dy)
        y_ref.backward(dy)
        _assert_close(f"{cls.__name__}.y", y, y_ref, atol=2e-2, rtol=2e-2)
        _assert_close(f"{cls.__name__}.dx", x1.grad, x2.grad, atol=2e-2, rtol=2e-2)

    # 2. FusedAdam (adam_w_mode=True) parity & convergence vs torch.optim.AdamW
    m1 = nn.Linear(64, 32, device=device)
    m2 = nn.Linear(64, 32, device=device)
    m2.load_state_dict(m1.state_dict())
    opt_apex = opt.FusedAdam(m1.parameters(), lr=1e-2, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01, adam_w_mode=True)
    opt_ref = torch.optim.AdamW(m2.parameters(), lr=1e-2, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01)

    m1, opt_apex = amp.initialize(m1, opt_apex, opt_level="O1")
    xs = torch.randn(32, 64, device=device)
    ys = torch.randn(32, 32, device=device)
    losses = []
    for _ in range(10):
        opt_apex.zero_grad()
        l1 = F.mse_loss(m1(xs), ys)
        with amp.scale_loss(l1, opt_apex) as scaled_l1:
            scaled_l1.backward()
        opt_apex.step()

        opt_ref.zero_grad()
        l2 = F.mse_loss(m2(xs), ys)
        l2.backward()
        opt_ref.step()
        losses.append(float(l1.item()))

    if losses[-1] >= losses[0]:
        raise AssertionError(f"FusedAdam did not converge: {losses[0]:.4f} -> {losses[-1]:.4f}")
    w_err, _ = _assert_close("FusedAdam.weight", m1.weight, m2.weight, atol=1e-5, rtol=1e-5)
    b_err, _ = _assert_close("FusedAdam.bias", m1.bias, m2.bias, atol=1e-5, rtol=1e-5)

    # 3. FusedAdam (adam_w_mode=False) parity vs torch.optim.Adam
    p1 = nn.Parameter(torch.randn(16, 16, device=device))
    p2 = nn.Parameter(p1.detach().clone())
    oa = opt.FusedAdam([p1], lr=5e-3, weight_decay=0.02, adam_w_mode=False)
    or_ = torch.optim.Adam([p2], lr=5e-3, weight_decay=0.02)
    for _ in range(5):
        g = torch.randn_like(p1)
        p1.grad = g.clone()
        p2.grad = g.clone()
        oa.step()
        or_.step()
    _assert_close("FusedAdam_L2", p1, p2, atol=1e-5, rtol=1e-5)

    # 4. FusedSGD (momentum + nesterov + weight_decay) parity vs torch.optim.SGD
    s1 = nn.Parameter(torch.randn(16, 16, device=device))
    s2 = nn.Parameter(s1.detach().clone())
    os_apex = opt.FusedSGD([s1], lr=1e-2, momentum=0.9, weight_decay=1e-2, nesterov=True)
    os_ref = torch.optim.SGD([s2], lr=1e-2, momentum=0.9, weight_decay=1e-2, nesterov=True)
    for _ in range(5):
        g = torch.randn_like(s1)
        s1.grad = g.clone()
        s2.grad = g.clone()
        os_apex.step()
        os_ref.step()
    sgd_err, _ = _assert_close("FusedSGD", s1, s2, atol=1e-5, rtol=1e-5)

    metrics["apex_adamw_loss_start"] = round(losses[0], 5)
    metrics["apex_adamw_loss_end"] = round(losses[-1], 5)
    metrics["apex_adamw_max_err"] = max(w_err, b_err)
    metrics["apex_sgd_max_err"] = sgd_err
    return f"norms ok, AdamW loss {losses[0]:.4f}->{losses[-1]:.4f} (err={max(w_err, b_err):.2e}), SGD err={sgd_err:.2e}"


def run_suite(json_path: Optional[str] = None) -> int:
    device = torch.device("xpu" if torch.xpu.is_available() else "cpu")
    liger_mods = build_liger_kernel_modules()
    apex_mods = build_apex_modules()
    liger_tf = liger_mods["liger_kernel.transformers"]

    metrics: Dict[str, Any] = {
        "device": str(device),
        "torch_version": torch.__version__,
        "liger_version": liger_mods["liger_kernel"].__version__,
        "apex_version": apex_mods["apex"].__version__,
        "liger_module_count": len(liger_mods),
        "apex_module_count": len(apex_mods),
    }

    tests: List[Tuple[str, Callable[[], str]]] = [
        ("liger_rmsnorm", lambda: _check_liger_rmsnorm(liger_tf, device, metrics)),
        ("liger_ops_bundle", lambda: _check_liger_ops_bundle(liger_tf, device, metrics)),
        ("liger_fused_linear_ce_parity", lambda: _check_fused_linear_ce_parity(liger_tf, device, metrics)),
        ("liger_fused_linear_ce_vram", lambda: _check_fused_linear_ce_vram(liger_tf, device, metrics)),
        ("apex_norm_and_optimizers", lambda: _check_apex(apex_mods, device, metrics)),
    ]

    checks: List[Dict[str, Any]] = []
    passed = 0
    for name, fn in tests:
        try:
            detail = fn()
            _sync(device)
            passed += 1
            checks.append({"name": name, "status": "PASS", "detail": detail})
            print(f"[PASS] {name}: {detail}")
        except Exception as exc:
            checks.append(
                {
                    "name": name,
                    "status": "FAIL",
                    "detail": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                }
            )
            print(f"[FAIL] {name}: {type(exc).__name__}: {exc}")

    total = len(tests)
    status = "PASS" if passed == total else "FAIL"
    report = {
        "suite": "liger_apex",
        "status": status,
        "passed": passed,
        "total": total,
        "checks": checks,
        "metrics": metrics,
    }

    if json_path:
        out_p = Path(json_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Wrote JSON report to {out_p}")

    print(f"Summary: {passed}/{total} passed ({status})")
    return 0 if status == "PASS" else 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Liger-Kernel & Apex shim test suite")
    parser.add_argument("--json", type=str, default=None, help="Output JSON report path")
    args = parser.parse_args()
    raise SystemExit(run_suite(json_path=args.json))


if __name__ == "__main__":
    main()
