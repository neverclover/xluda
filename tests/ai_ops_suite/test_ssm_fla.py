"""Standalone accuracy, autograd, and latency suite for ``ssm_shim``.

Verifies ``causal_conv1d``, ``mamba_ssm`` (Mamba-1 & Mamba-2 SSD + RMSNormGated),
and ``fla`` (``chunk_linear_attn``, ``chunk_gla``, ``chunk_gated_delta_rule``,
``fused_recurrent_gated_delta_rule``) against exact step-by-step CPU FP32
references on forward outputs, final states, and backward gradients.

Usage:
    python tests/ai_ops_suite/test_ssm_fla.py --json results.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import torch
import torch.nn.functional as F

# Allow standalone execution without pre-installing cuda_a770
_REPO_ROOT = Path(__file__).resolve().parents[2]
_PY_ROOT = _REPO_ROOT / "python"
if str(_PY_ROOT) not in sys.path:
    sys.path.insert(0, str(_PY_ROOT))

from cuda_a770.shims.ssm_shim import (
    RMSNormGated,
    build_causal_conv1d_modules,
    build_fla_modules,
    build_mamba_ssm_modules,
    causal_conv1d_fn,
    causal_conv1d_update,
    chunk_gated_delta_rule,
    chunk_gla,
    chunk_linear_attn,
    fused_recurrent_gated_delta_rule,
    mamba_chunk_scan_combined,
    selective_scan_fn,
)


def _sync(device: torch.device) -> None:
    if device.type == "xpu" and hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.synchronize()
    elif device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()


def _bench_ms(fn: Callable[[], Any], device: torch.device, warmup: int = 3, iters: int = 10) -> float:
    for _ in range(warmup):
        fn()
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    _sync(device)
    return (time.perf_counter() - t0) * 1000.0 / max(1, iters)


def _max_err(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.detach().to("cpu", torch.float64) - b.detach().to("cpu", torch.float64)).abs().max().item())


def _record(
    checks: List[Dict[str, Any]],
    name: str,
    ok: bool,
    details: Dict[str, Any],
) -> None:
    entry = {"name": name, "passed": bool(ok)}
    entry.update(details)
    checks.append(entry)


# =============================================================================
# Exact step-by-step CPU FP32 reference implementations
# =============================================================================

def _ref_causal_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    initial_states: torch.Tensor | None = None,
    activation: str | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    bsz, dim, seqlen = x.shape
    width = weight.shape[1]
    pad = width - 1
    if initial_states is not None:
        x_pad = torch.cat([initial_states[:, :, -pad:], x], dim=-1)
    else:
        x_pad = F.pad(x, (pad, 0))
    outs = []
    for t in range(seqlen):
        win = x_pad[:, :, t : t + width]
        y_t = (win * weight.unsqueeze(0)).sum(dim=-1)
        if bias is not None:
            y_t = y_t + bias.unsqueeze(0)
        outs.append(y_t)
    out = torch.stack(outs, dim=-1)
    if activation in ("silu", "swish"):
        out = F.silu(out)
    return out, x_pad[:, :, -pad:]


def _ref_selective_scan(
    u: torch.Tensor,
    delta: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor | None = None,
    z: torch.Tensor | None = None,
    delta_bias: torch.Tensor | None = None,
    delta_softplus: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    bsz, dim, seqlen = u.shape
    dstate = A.shape[1]
    dt = delta
    if delta_bias is not None:
        dt = dt + delta_bias.view(1, dim, 1)
    if delta_softplus:
        dt = F.softplus(dt)
    h = torch.zeros((bsz, dim, dstate), dtype=torch.float32, device=u.device)
    ys = []
    for t in range(seqlen):
        dt_t = dt[:, :, t].unsqueeze(-1)
        u_t = u[:, :, t].unsqueeze(-1)
        b_t = B.unsqueeze(0) if B.ndim == 2 else B[:, :, t].unsqueeze(1)
        c_t = C.unsqueeze(0) if C.ndim == 2 else C[:, :, t].unsqueeze(1)
        h = torch.exp(dt_t * A.unsqueeze(0)) * h + (dt_t * u_t) * b_t
        ys.append((h * c_t).sum(dim=-1))
    out = torch.stack(ys, dim=-1)
    if D is not None:
        out = out + u * D.view(1, dim, 1)
    if z is not None:
        out = out * F.silu(z)
    return out, h


def _ref_ssd(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor | None = None,
    z: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    initial_states: torch.Tensor | None = None,
    dt_softplus: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    bsz, seqlen, nheads, headdim = x.shape
    ngroups = B.shape[2]
    dstate = B.shape[3]
    rep = nheads // ngroups
    dt_w = dt
    if dt_bias is not None:
        dt_w = dt_w + dt_bias.view(1, 1, nheads)
    if dt_softplus:
        dt_w = F.softplus(dt_w)
    B_e = B.repeat_interleave(rep, dim=2)
    C_e = C.repeat_interleave(rep, dim=2)

    state = (
        initial_states.clone()
        if initial_states is not None
        else torch.zeros((bsz, nheads, headdim, dstate), dtype=torch.float32, device=x.device)
    )
    ys = []
    for t in range(seqlen):
        a_t = torch.exp(dt_w[:, t, :] * A.unsqueeze(0)).view(bsz, nheads, 1, 1)
        x_t = (x[:, t] * dt_w[:, t].unsqueeze(-1)).unsqueeze(-1)  # [B, H, P, 1]
        b_t = B_e[:, t].unsqueeze(-2)  # [B, H, 1, N]
        c_t = C_e[:, t].unsqueeze(-1)  # [B, H, N, 1]
        state = state * a_t + torch.matmul(x_t, b_t)
        ys.append(torch.matmul(state, c_t).squeeze(-1))
    out = torch.stack(ys, dim=1)
    if D is not None:
        out = out + x * D.view(1, 1, nheads, 1)
    if z is not None:
        out = out * F.silu(z)
    return out, state


def _ref_linear_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    bsz, nheads, seqlen, kdim = q.shape
    vdim = v.shape[-1]
    state = (
        initial_state.clone()
        if initial_state is not None
        else torch.zeros((bsz, nheads, kdim, vdim), dtype=torch.float32, device=q.device)
    )
    outs = []
    for t in range(seqlen):
        qt = q[:, :, t] * scale
        kt = k[:, :, t]
        vt = v[:, :, t]
        state = state + torch.matmul(kt.unsqueeze(-1), vt.unsqueeze(-2))
        outs.append(torch.matmul(qt.unsqueeze(-2), state).squeeze(-2))
    return torch.stack(outs, dim=2), state


def _ref_gla(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    bsz, nheads, seqlen, kdim = q.shape
    vdim = v.shape[-1]
    state = (
        initial_state.clone()
        if initial_state is not None
        else torch.zeros((bsz, nheads, kdim, vdim), dtype=torch.float32, device=q.device)
    )
    outs = []
    for t in range(seqlen):
        qt = q[:, :, t] * scale
        kt = k[:, :, t]
        vt = v[:, :, t]
        gt = torch.exp(g[:, :, t]).unsqueeze(-1)
        state = state * gt + torch.matmul(kt.unsqueeze(-1), vt.unsqueeze(-2))
        outs.append(torch.matmul(qt.unsqueeze(-2), state).squeeze(-2))
    return torch.stack(outs, dim=2), state


def _ref_gdr(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None = None,
    use_l2norm: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    # q, k, v: [B, T, H, D]; g, beta: [B, T, H]
    if use_l2norm:
        q = q / torch.sqrt((q * q).sum(dim=-1, keepdim=True) + 1e-6)
        k = k / torch.sqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)
    bsz, seqlen, nheads, kdim = q.shape
    vdim = v.shape[-1]
    state = (
        initial_state.clone()
        if initial_state is not None
        else torch.zeros((bsz, nheads, kdim, vdim), dtype=torch.float32, device=q.device)
    )
    outs = []
    for t in range(seqlen):
        qt = q[:, t] * scale
        kt = k[:, t]
        vt = v[:, t]
        gt = torch.exp(g[:, t])[..., None, None]
        bt = beta[:, t][..., None]
        state = state * gt
        v_pred = torch.matmul(kt.unsqueeze(-2), state).squeeze(-2)
        u_t = bt * (vt - v_pred)
        state = state + torch.matmul(kt.unsqueeze(-1), u_t.unsqueeze(-2))
        outs.append(torch.matmul(qt.unsqueeze(-2), state).squeeze(-2))
    return torch.stack(outs, dim=1), state


# =============================================================================
# Test runners
# =============================================================================

def run_suite() -> Dict[str, Any]:
    torch.manual_seed(42)
    device = torch.device("xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else "cpu")
    checks: List[Dict[str, Any]] = []
    metrics: Dict[str, Any] = {"device": str(device), "torch": torch.__version__}

    # Check module exports
    c1d_mods = build_causal_conv1d_modules()
    mamba_mods = build_mamba_ssm_modules()
    fla_mods = build_fla_modules()
    mods_ok = (
        all(getattr(m, "_cuda_a770_shim", False) for m in c1d_mods.values())
        and all(getattr(m, "_cuda_a770_shim", False) for m in mamba_mods.values())
        and all(getattr(m, "_cuda_a770_shim", False) for m in fla_mods.values())
        and "causal_conv1d.causal_conv1d_interface" in c1d_mods
        and "mamba_ssm.ops.triton.ssd_combined" in mamba_mods
        and "mamba_ssm.ops.triton.layernorm_gated" in mamba_mods
        and "fla.ops.gated_delta_rule" in fla_mods
    )
    _record(checks, "module_exports", mods_ok, {
        "causal_conv1d": sorted(c1d_mods.keys()),
        "mamba_ssm": sorted(mamba_mods.keys()),
        "fla": sorted(fla_mods.keys()),
    })

    # 1. causal_conv1d_fn + causal_conv1d_update
    B, D, L, W = 2, 32, 65, 4
    x_cpu = torch.randn(B, D, L, requires_grad=True)
    w_cpu = torch.randn(D, W, requires_grad=True)
    b_cpu = torch.randn(D, requires_grad=True)
    init_cpu = torch.randn(B, D, W - 1, requires_grad=True)
    y_ref, fs_ref = _ref_causal_conv1d(x_cpu, w_cpu, b_cpu, init_cpu, activation="silu")
    grad_out = torch.randn_like(y_ref)
    (y_ref * grad_out).sum().backward()

    x_dev = x_cpu.detach().to(device).requires_grad_(True)
    w_dev = w_cpu.detach().to(device).requires_grad_(True)
    b_dev = b_cpu.detach().to(device).requires_grad_(True)
    init_dev = init_cpu.detach().to(device).requires_grad_(True)
    y_dev, fs_dev = causal_conv1d_fn(
        x_dev, w_dev, bias=b_dev, initial_states=init_dev,
        return_final_states=True, activation="silu",
    )
    (y_dev * grad_out.to(device)).sum().backward()

    c1d_fwd = _max_err(y_dev, y_ref)
    c1d_fs = _max_err(fs_dev, fs_ref)
    c1d_gx = _max_err(x_dev.grad, x_cpu.grad)
    c1d_gw = _max_err(w_dev.grad, w_cpu.grad)
    c1d_gb = _max_err(b_dev.grad, b_cpu.grad)
    c1d_gi = _max_err(init_dev.grad, init_cpu.grad)
    c1d_ok = max(c1d_fwd, c1d_fs, c1d_gx, c1d_gw, c1d_gb, c1d_gi) < 1e-4
    _record(checks, "causal_conv1d_fn_fwd_bwd", c1d_ok, {
        "fwd_err": c1d_fwd, "final_state_err": c1d_fs,
        "grad_x_err": c1d_gx, "grad_w_err": c1d_gw,
        "grad_b_err": c1d_gb, "grad_init_err": c1d_gi,
    })

    # causal_conv1d_update (single-token streaming vs full fn)
    state_upd = init_cpu.detach().to(device).clone()
    toks = []
    for t in range(L):
        toks.append(causal_conv1d_update(
            x_dev.detach()[:, :, t], state_upd, w_dev.detach(),
            bias=b_dev.detach(), activation="silu",
        ))
    y_upd_1 = torch.stack(toks, dim=-1)
    upd1_err = _max_err(y_upd_1, y_ref)
    upd1_s_err = _max_err(state_upd, fs_ref)

    # causal_conv1d_update (multi-token)
    state_upd_m = init_cpu.detach().to(device).clone()
    y_upd_m = causal_conv1d_update(
        x_dev.detach(), state_upd_m, w_dev.detach(),
        bias=b_dev.detach(), activation="silu",
    )
    updm_err = _max_err(y_upd_m, y_ref)
    updm_s_err = _max_err(state_upd_m, fs_ref)
    _record(checks, "causal_conv1d_update", max(upd1_err, upd1_s_err, updm_err, updm_s_err) < 1e-4, {
        "single_token_err": upd1_err, "single_state_err": upd1_s_err,
        "multi_token_err": updm_err, "multi_state_err": updm_s_err,
    })
    metrics["causal_conv1d_fn_ms"] = _bench_ms(
        lambda: causal_conv1d_fn(x_dev.detach(), w_dev.detach(), b_dev.detach(), activation="silu"),
        device,
    )

    # 2. mamba_ssm.selective_scan_fn
    B, D, L, N = 2, 16, 48, 8
    u_c = torch.randn(B, D, L, requires_grad=True)
    dt_c = (torch.randn(B, D, L) * 0.5).requires_grad_(True)
    A_c = (-torch.rand(D, N) - 0.5).requires_grad_(True)
    Bm_c = (torch.randn(B, N, L) * 0.3).requires_grad_(True)
    Cm_c = (torch.randn(B, N, L) * 0.3).requires_grad_(True)
    Dm_c = torch.randn(D, requires_grad=True)
    zm_c = torch.randn(B, D, L, requires_grad=True)
    db_c = torch.randn(D, requires_grad=True)

    y_ref, st_ref = _ref_selective_scan(u_c, dt_c, A_c, Bm_c, Cm_c, Dm_c, zm_c, db_c, delta_softplus=True)
    go = torch.randn_like(y_ref)
    (y_ref * go).sum().backward()

    u_d = u_c.detach().to(device).requires_grad_(True)
    dt_d = dt_c.detach().to(device).requires_grad_(True)
    A_d = A_c.detach().to(device).requires_grad_(True)
    Bm_d = Bm_c.detach().to(device).requires_grad_(True)
    Cm_d = Cm_c.detach().to(device).requires_grad_(True)
    Dm_d = Dm_c.detach().to(device).requires_grad_(True)
    zm_d = zm_c.detach().to(device).requires_grad_(True)
    db_d = db_c.detach().to(device).requires_grad_(True)

    y_d, st_d = selective_scan_fn(u_d, dt_d, A_d, Bm_d, Cm_d, Dm_d, zm_d, db_d, delta_softplus=True, return_last_state=True)
    (y_d * go.to(device)).sum().backward()

    ss_errs = {
        "fwd_err": _max_err(y_d, y_ref),
        "state_err": _max_err(st_d, st_ref),
        "grad_u": _max_err(u_d.grad, u_c.grad),
        "grad_dt": _max_err(dt_d.grad, dt_c.grad),
        "grad_A": _max_err(A_d.grad, A_c.grad),
        "grad_B": _max_err(Bm_d.grad, Bm_c.grad),
        "grad_C": _max_err(Cm_d.grad, Cm_c.grad),
        "grad_D": _max_err(Dm_d.grad, Dm_c.grad),
        "grad_z": _max_err(zm_d.grad, zm_c.grad),
        "grad_delta_bias": _max_err(db_d.grad, db_c.grad),
    }
    _record(checks, "mamba1_selective_scan_fwd_bwd", max(ss_errs.values()) < 5e-4, ss_errs)
    metrics["selective_scan_fn_ms"] = _bench_ms(
        lambda: selective_scan_fn(u_d.detach(), dt_d.detach(), A_d.detach(), Bm_d.detach(), Cm_d.detach(), Dm_d.detach(), zm_d.detach(), db_d.detach(), delta_softplus=True),
        device,
    )

    # 3. mamba_ssm.mamba_chunk_scan_combined (Mamba-2 SSD)
    B, L, H, P, G, N, Q = 2, 70, 4, 16, 2, 8, 16
    xs_c = (torch.randn(B, L, H, P) * 0.5).requires_grad_(True)
    dts_c = (torch.randn(B, L, H) * 0.3 - 0.5).requires_grad_(True)
    As_c = (-torch.rand(H) - 0.2).requires_grad_(True)
    Bs_c = (torch.randn(B, L, G, N) * 0.3).requires_grad_(True)
    Cs_c = (torch.randn(B, L, G, N) * 0.3).requires_grad_(True)
    Ds_c = torch.randn(H, requires_grad=True)
    zs_c = torch.randn(B, L, H, P, requires_grad=True)
    dtb_c = (torch.randn(H) * 0.2).requires_grad_(True)
    inits_c = (torch.randn(B, H, P, N) * 0.2).requires_grad_(True)

    ys_ref, fs_ref = _ref_ssd(xs_c, dts_c, As_c, Bs_c, Cs_c, Ds_c, zs_c, dtb_c, inits_c, dt_softplus=True)
    go = torch.randn_like(ys_ref)
    gfs = torch.randn_like(fs_ref)
    ((ys_ref * go).sum() + (fs_ref * gfs).sum()).backward()

    xs_d = xs_c.detach().to(device).requires_grad_(True)
    dts_d = dts_c.detach().to(device).requires_grad_(True)
    As_d = As_c.detach().to(device).requires_grad_(True)
    Bs_d = Bs_c.detach().to(device).requires_grad_(True)
    Cs_d = Cs_c.detach().to(device).requires_grad_(True)
    Ds_d = Ds_c.detach().to(device).requires_grad_(True)
    zs_d = zs_c.detach().to(device).requires_grad_(True)
    dtb_d = dtb_c.detach().to(device).requires_grad_(True)
    inits_d = inits_c.detach().to(device).requires_grad_(True)

    ys_d, fs_d = mamba_chunk_scan_combined(
        xs_d, dts_d, As_d, Bs_d, Cs_d, chunk_size=Q,
        D=Ds_d, z=zs_d, dt_bias=dtb_d, initial_states=inits_d,
        dt_softplus=True, return_final_states=True,
    )
    ((ys_d * go.to(device)).sum() + (fs_d * gfs.to(device)).sum()).backward()

    ssd_errs = {
        "fwd_err": _max_err(ys_d, ys_ref),
        "final_state_err": _max_err(fs_d, fs_ref),
        "grad_x": _max_err(xs_d.grad, xs_c.grad),
        "grad_dt": _max_err(dts_d.grad, dts_c.grad),
        "grad_A": _max_err(As_d.grad, As_c.grad),
        "grad_B": _max_err(Bs_d.grad, Bs_c.grad),
        "grad_C": _max_err(Cs_d.grad, Cs_c.grad),
        "grad_D": _max_err(Ds_d.grad, Ds_c.grad),
        "grad_z": _max_err(zs_d.grad, zs_c.grad),
        "grad_dt_bias": _max_err(dtb_d.grad, dtb_c.grad),
        "grad_init": _max_err(inits_d.grad, inits_c.grad),
    }
    _record(checks, "mamba2_ssd_chunk_scan_fwd_bwd", max(ssd_errs.values()) < 5e-4, ssd_errs)
    metrics["mamba_chunk_scan_combined_ms"] = _bench_ms(
        lambda: mamba_chunk_scan_combined(
            xs_d.detach(), dts_d.detach(), As_d.detach(), Bs_d.detach(), Cs_d.detach(),
            chunk_size=Q, D=Ds_d.detach(), z=zs_d.detach(), dt_bias=dtb_d.detach(), dt_softplus=True,
        ),
        device,
    )

    # 4. mamba_ssm.RMSNormGated
    for nbg in (True, False):
        xn_c = torch.randn(2, 16, 64, requires_grad=True)
        zn_c = torch.randn(2, 16, 64, requires_grad=True)
        norm_c = RMSNormGated(64, eps=1e-5, norm_before_gate=nbg)
        with torch.no_grad():
            norm_c.weight.copy_(torch.randn(64))
        if nbg:
            yr = xn_c * torch.rsqrt((xn_c * xn_c).mean(-1, keepdim=True) + 1e-5) * norm_c.weight * F.silu(zn_c)
        else:
            xg = xn_c * F.silu(zn_c)
            yr = xg * torch.rsqrt((xg * xg).mean(-1, keepdim=True) + 1e-5) * norm_c.weight
        go = torch.randn_like(yr)
        (yr * go).sum().backward()

        xn_d = xn_c.detach().to(device).requires_grad_(True)
        zn_d = zn_c.detach().to(device).requires_grad_(True)
        norm_d = RMSNormGated(64, eps=1e-5, norm_before_gate=nbg).to(device)
        with torch.no_grad():
            norm_d.weight.copy_(norm_c.weight.to(device))
        yd = norm_d(xn_d, zn_d)
        (yd * go.to(device)).sum().backward()

        errs = {
            "fwd_err": _max_err(yd, yr),
            "grad_x": _max_err(xn_d.grad, xn_c.grad),
            "grad_z": _max_err(zn_d.grad, zn_c.grad),
            "grad_w": _max_err(norm_d.weight.grad, norm_c.weight.grad),
        }
        _record(checks, f"rms_norm_gated_nbg_{nbg}", max(errs.values()) < 1e-4, errs)

    # 5a. fla.chunk_linear_attn
    B, H, T, K, V = 2, 4, 73, 16, 20
    q_c = (torch.randn(B, H, T, K) * 0.3).requires_grad_(True)
    k_c = (torch.randn(B, H, T, K) * 0.3).requires_grad_(True)
    v_c = (torch.randn(B, H, T, V) * 0.3).requires_grad_(True)
    s0_c = (torch.randn(B, H, K, V) * 0.2).requires_grad_(True)
    scale = K ** -0.5

    o_ref, fs_ref = _ref_linear_attn(q_c, k_c, v_c, scale, s0_c)
    go = torch.randn_like(o_ref)
    gfs = torch.randn_like(fs_ref)
    ((o_ref * go).sum() + (fs_ref * gfs).sum()).backward()

    q_d = q_c.detach().to(device).requires_grad_(True)
    k_d = k_c.detach().to(device).requires_grad_(True)
    v_d = v_c.detach().to(device).requires_grad_(True)
    s0_d = s0_c.detach().to(device).requires_grad_(True)
    o_d, fs_d = chunk_linear_attn(q_d, k_d, v_d, scale=scale, initial_state=s0_d, output_final_state=True, head_first=True)
    ((o_d * go.to(device)).sum() + (fs_d * gfs.to(device)).sum()).backward()

    la_errs = {
        "fwd_err": _max_err(o_d, o_ref),
        "final_state_err": _max_err(fs_d, fs_ref),
        "grad_q": _max_err(q_d.grad, q_c.grad),
        "grad_k": _max_err(k_d.grad, k_c.grad),
        "grad_v": _max_err(v_d.grad, v_c.grad),
        "grad_init": _max_err(s0_d.grad, s0_c.grad),
    }
    _record(checks, "fla_chunk_linear_attn_fwd_bwd", max(la_errs.values()) < 5e-4, la_errs)
    metrics["chunk_linear_attn_ms"] = _bench_ms(
        lambda: chunk_linear_attn(q_d.detach(), k_d.detach(), v_d.detach(), scale=scale, head_first=True),
        device,
    )

    # 5b. fla.chunk_gla
    q_c = (torch.randn(B, H, T, K) * 0.3).requires_grad_(True)
    k_c = (torch.randn(B, H, T, K) * 0.3).requires_grad_(True)
    v_c = (torch.randn(B, H, T, V) * 0.3).requires_grad_(True)
    g_c = (-torch.rand(B, H, T, K) * 0.4).requires_grad_(True)
    s0_c = (torch.randn(B, H, K, V) * 0.2).requires_grad_(True)

    o_ref, fs_ref = _ref_gla(q_c, k_c, v_c, g_c, scale, s0_c)
    go = torch.randn_like(o_ref)
    gfs = torch.randn_like(fs_ref)
    ((o_ref * go).sum() + (fs_ref * gfs).sum()).backward()

    q_d = q_c.detach().to(device).requires_grad_(True)
    k_d = k_c.detach().to(device).requires_grad_(True)
    v_d = v_c.detach().to(device).requires_grad_(True)
    g_d = g_c.detach().to(device).requires_grad_(True)
    s0_d = s0_c.detach().to(device).requires_grad_(True)
    o_d, fs_d = chunk_gla(q_d, k_d, v_d, g_d, scale=scale, initial_state=s0_d, output_final_state=True, head_first=True)
    ((o_d * go.to(device)).sum() + (fs_d * gfs.to(device)).sum()).backward()

    gla_errs = {
        "fwd_err": _max_err(o_d, o_ref),
        "final_state_err": _max_err(fs_d, fs_ref),
        "grad_q": _max_err(q_d.grad, q_c.grad),
        "grad_k": _max_err(k_d.grad, k_c.grad),
        "grad_v": _max_err(v_d.grad, v_c.grad),
        "grad_g": _max_err(g_d.grad, g_c.grad),
        "grad_init": _max_err(s0_d.grad, s0_c.grad),
    }
    _record(checks, "fla_chunk_gla_fwd_bwd", max(gla_errs.values()) < 5e-4, gla_errs)
    metrics["chunk_gla_ms"] = _bench_ms(
        lambda: chunk_gla(q_d.detach(), k_d.detach(), v_d.detach(), g_d.detach(), scale=scale, head_first=True),
        device,
    )

    # 6. fla.chunk_gated_delta_rule vs fused_recurrent_gated_delta_rule vs CPU ref
    B, T, H, K, V = 2, 70, 4, 16, 20
    q_c = torch.randn(B, T, H, K, requires_grad=True)
    k_c = torch.randn(B, T, H, K, requires_grad=True)
    v_c = (torch.randn(B, T, H, V) * 0.5).requires_grad_(True)
    g_c = (-torch.rand(B, T, H) * 0.3).requires_grad_(True)
    beta_c = torch.sigmoid(torch.randn(B, T, H)).requires_grad_(True)
    s0_c = (torch.randn(B, H, K, V) * 0.2).requires_grad_(True)
    scale = K ** -0.5

    o_ref, fs_ref = _ref_gdr(q_c, k_c, v_c, g_c, beta_c, scale, s0_c, use_l2norm=True)
    go = torch.randn_like(o_ref)
    gfs = torch.randn_like(fs_ref)
    ((o_ref * go).sum() + (fs_ref * gfs).sum()).backward()

    def _run_gdr(fn):
        qd = q_c.detach().to(device).requires_grad_(True)
        kd = k_c.detach().to(device).requires_grad_(True)
        vd = v_c.detach().to(device).requires_grad_(True)
        gd = g_c.detach().to(device).requires_grad_(True)
        bd = beta_c.detach().to(device).requires_grad_(True)
        sd = s0_c.detach().to(device).requires_grad_(True)
        od, fsd = fn(
            qd, kd, vd, gd, bd,
            scale=scale, initial_state=sd, output_final_state=True,
            use_qk_l2norm_in_kernel=True, head_first=False,
        )
        ((od * go.to(device)).sum() + (fsd * gfs.to(device)).sum()).backward()
        return od, fsd, (qd.grad, kd.grad, vd.grad, gd.grad, bd.grad, sd.grad)

    oc, fsc, gc = _run_gdr(chunk_gated_delta_rule)
    or_, fsr, gr = _run_gdr(fused_recurrent_gated_delta_rule)

    gdr_chunk_errs = {
        "fwd_vs_ref": _max_err(oc, o_ref),
        "state_vs_ref": _max_err(fsc, fs_ref),
        "fwd_vs_recurrent": _max_err(oc, or_),
        "state_vs_recurrent": _max_err(fsc, fsr),
        "grad_q": _max_err(gc[0], q_c.grad),
        "grad_k": _max_err(gc[1], k_c.grad),
        "grad_v": _max_err(gc[2], v_c.grad),
        "grad_g": _max_err(gc[3], g_c.grad),
        "grad_beta": _max_err(gc[4], beta_c.grad),
        "grad_init": _max_err(gc[5], s0_c.grad),
    }
    _record(checks, "fla_chunk_gated_delta_rule_fwd_bwd", max(gdr_chunk_errs.values()) < 5e-4, gdr_chunk_errs)

    gdr_rec_errs = {
        "fwd_vs_ref": _max_err(or_, o_ref),
        "state_vs_ref": _max_err(fsr, fs_ref),
        "grad_q": _max_err(gr[0], q_c.grad),
        "grad_k": _max_err(gr[1], k_c.grad),
        "grad_v": _max_err(gr[2], v_c.grad),
        "grad_g": _max_err(gr[3], g_c.grad),
        "grad_beta": _max_err(gr[4], beta_c.grad),
        "grad_init": _max_err(gr[5], s0_c.grad),
    }
    _record(checks, "fla_recurrent_gated_delta_rule_fwd_bwd", max(gdr_rec_errs.values()) < 5e-4, gdr_rec_errs)

    q_bench = q_c.detach().to(device)
    k_bench = k_c.detach().to(device)
    v_bench = v_c.detach().to(device)
    g_bench = g_c.detach().to(device)
    b_bench = beta_c.detach().to(device)
    metrics["chunk_gated_delta_rule_ms"] = _bench_ms(
        lambda: chunk_gated_delta_rule(
            q_bench, k_bench, v_bench, g_bench, b_bench,
            scale=scale, use_qk_l2norm_in_kernel=True, head_first=False,
        ),
        device,
    )
    metrics["fused_recurrent_gated_delta_rule_ms"] = _bench_ms(
        lambda: fused_recurrent_gated_delta_rule(
            q_bench, k_bench, v_bench, g_bench, b_bench,
            scale=scale, use_qk_l2norm_in_kernel=True, head_first=False,
        ),
        device,
    )

    passed = sum(1 for c in checks if c["passed"])
    total = len(checks)
    return {
        "suite": "ssm_fla",
        "status": "pass" if passed == total else "fail",
        "passed": passed,
        "total": total,
        "checks": checks,
        "metrics": metrics,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify cuda-a770 SSM & FLA shims.")
    parser.add_argument("--json", type=str, default=None, help="Output JSON report path.")
    args = parser.parse_args()

    report = run_suite()
    text = json.dumps(report, indent=2)
    if args.json:
        out_path = Path(args.json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")
    print(text)
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
