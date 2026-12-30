"""Standalone XPU verification suite for 3D vision & detection shims.

Verifies forward accuracy, autograd backward gradients, parity against exact CPU FP32
references, module builder metadata, and short latency metrics for:
1. nvdiffrast / nvdiffrast.torch (0.3.3)
2. gsplat / gsplat.rendering (1.4.0)
3. MultiScaleDeformableAttention
4. torch_scatter (2.1.2)

Usage:
    python tests/ai_ops_suite/test_vision3d_ops.py --json results.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

# Ensure repository python/ package is importable when executed standalone.
_REPO_PYTHON = Path(__file__).resolve().parents[2] / "python"
if str(_REPO_PYTHON) not in sys.path:
    sys.path.insert(0, str(_REPO_PYTHON))

import torch
import torch.nn.functional as F

from cuda_a770.shims import vision3d_shim


def _pick_device() -> torch.device:
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _sync(device: torch.device) -> None:
    if device.type == "xpu" and hasattr(torch, "xpu"):
        torch.xpu.synchronize()
    elif device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()


def _bench_ms(fn: Callable[[], Any], device: torch.device, iters: int = 5) -> float:
    fn()
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    _sync(device)
    return (time.perf_counter() - t0) * 1000.0 / float(iters)


def _max_abs_err(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.detach().cpu().float() - b.detach().cpu().float()).abs().max().item())


def _cpu_ms_deform_attn_ref(
    value: torch.Tensor,
    spatial_shapes: torch.Tensor,
    sampling_locations: torch.Tensor,
    attention_weights: torch.Tensor,
) -> torch.Tensor:
    """Exact PyTorch FP32 CPU reference using ``F.grid_sample``."""
    n, _s, m, d = value.shape
    _, l_q, _, n_levels, n_points, _ = sampling_locations.shape
    shapes = spatial_shapes.tolist()
    value_list = value.split([int(h) * int(w) for h, w in shapes], dim=1)
    sampling_grids = 2.0 * sampling_locations - 1.0
    sampled = []
    for lid, (h_l, w_l) in enumerate(shapes):
        h_l, w_l = int(h_l), int(w_l)
        val_l = value_list[lid].flatten(2).transpose(1, 2).reshape(n * m, d, h_l, w_l)
        grid_l = sampling_grids[:, :, :, lid].transpose(1, 2).flatten(0, 1)
        sampled.append(
            F.grid_sample(val_l, grid_l, mode="bilinear", padding_mode="zeros", align_corners=False)
        )
    aw = attention_weights.transpose(1, 2).reshape(n * m, 1, l_q, n_levels * n_points)
    out = (torch.stack(sampled, dim=-2).flatten(-2) * aw).sum(-1).view(n, m * d, l_q)
    return out.transpose(1, 2).contiguous()


def _cpu_scatter_ref(
    src: torch.Tensor,
    index: torch.Tensor,
    dim_size: int,
    reduce: str,
) -> Tuple[torch.Tensor, torch.Tensor | None]:
    """Exact loop-based CPU FP32 reference for 2D ``dim=0`` scatter ops."""
    n, d = src.shape
    idx_list = index.tolist()
    if reduce in ("max", "min"):
        out = torch.zeros((dim_size, d), dtype=src.dtype)
        arg = torch.full((dim_size, d), n, dtype=torch.long)
        for k in range(dim_size):
            rows = [i for i, idx in enumerate(idx_list) if idx == k]
            if not rows:
                continue
            vals = src[rows]  # [R, D]
            if reduce == "max":
                best, pos = vals.max(dim=0)
            else:
                best, pos = vals.min(dim=0)
            out[k] = best
            row_t = torch.tensor(rows, dtype=torch.long)
            arg[k] = row_t[pos]
        return out, arg

    if reduce == "sum":
        out = torch.zeros((dim_size, d), dtype=src.dtype)
        for k in range(dim_size):
            rows = [i for i, idx in enumerate(idx_list) if idx == k]
            if rows:
                out[k] = src[rows].sum(dim=0)
        return out, None

    if reduce == "mean":
        out = torch.zeros((dim_size, d), dtype=src.dtype)
        for k in range(dim_size):
            rows = [i for i, idx in enumerate(idx_list) if idx == k]
            if rows:
                out[k] = src[rows].mean(dim=0)
        return out, None

    if reduce == "mul":
        out = torch.ones((dim_size, d), dtype=src.dtype)
        for k in range(dim_size):
            rows = [i for i, idx in enumerate(idx_list) if idx == k]
            if rows:
                out[k] = src[rows].prod(dim=0)
        return out, None

    raise ValueError(reduce)


def _record(
    checks: List[Dict[str, Any]],
    name: str,
    ok: bool,
    detail: Dict[str, Any],
) -> None:
    checks.append({"name": name, "passed": bool(ok), **detail})


def test_module_builders(checks: List[Dict[str, Any]]) -> None:
    nv = vision3d_shim.build_nvdiffrast_modules()
    gs = vision3d_shim.build_gsplat_modules()
    ms = vision3d_shim.build_ms_deform_attn_modules()
    ts = vision3d_shim.build_torch_scatter_modules()

    all_mods = {**nv, **gs, **ms, **ts}
    flags_ok = all(getattr(m, "_cuda_a770_shim", False) is True for m in all_mods.values())
    versions_ok = (
        nv["nvdiffrast"].__version__ == "0.3.3"
        and gs["gsplat"].__version__ == "1.4.0"
        and ts["torch_scatter"].__version__ == "2.1.2"
    )
    required_keys = {
        "nvdiffrast",
        "nvdiffrast.torch",
        "gsplat",
        "gsplat.rendering",
        "MultiScaleDeformableAttention",
        "torch_scatter",
    }
    keys_ok = required_keys.issubset(all_mods.keys())
    _record(
        checks,
        "module_builders_metadata",
        flags_ok and versions_ok and keys_ok,
        {"modules": sorted(all_mods.keys()), "flags_ok": flags_ok, "versions_ok": versions_ok},
    )


def test_nvdiffrast(device: torch.device, checks: List[Dict[str, Any]], metrics: Dict[str, float]) -> None:
    nv = vision3d_shim.build_nvdiffrast_modules()
    dr = nv["nvdiffrast.torch"]
    glctx = dr.RasterizeCudaContext(device=device)

    # Two overlapping triangles with different depths (tri 1 closer than tri 2 in overlap).
    pos_cpu = torch.tensor(
        [[
            [-0.7, -0.7, 0.2, 1.0],
            [0.7, -0.7, 0.4, 1.1],
            [0.0, 0.7, 0.3, 1.0],
            [-0.6, -0.5, 0.6, 1.0],
            [0.6, -0.5, 0.6, 1.0],
            [0.0, 0.95, 0.6, 1.0],
        ]],
        dtype=torch.float32,
    )
    tri_cpu = torch.tensor([[0, 1, 2], [3, 4, 5]], dtype=torch.int32)
    attr_cpu = torch.tensor(
        [[
            [1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0, 0.5, 1.0],
            [0.2, 0.8, 0.1, 0.0, 0.0],
            [0.8, 0.2, 0.5, 1.0, 0.0],
            [0.3, 0.4, 0.9, 0.5, 1.0],
        ]],
        dtype=torch.float32,
    )
    res = (32, 32)

    # CPU reference
    p_ref = pos_cpu.clone().requires_grad_(True)
    a_ref = attr_cpu.clone().requires_grad_(True)
    rast_ref, db_ref = dr.rasterize(None, p_ref, tri_cpu, res, grad_db=True)
    interp_ref, da_ref = dr.interpolate(a_ref, rast_ref, tri_cpu, rast_db=db_ref, diff_attrs=[3, 4])
    loss_ref = (rast_ref[..., :3] * 0.5).sum() + interp_ref.sum() + da_ref.sum() * 0.1
    loss_ref.backward()

    # XPU test
    p_dev = pos_cpu.to(device).clone().requires_grad_(True)
    tri_dev = tri_cpu.to(device)
    a_dev = attr_cpu.to(device).clone().requires_grad_(True)
    rast_dev, db_dev = dr.rasterize(glctx, p_dev, tri_dev, res, grad_db=True)
    interp_dev, da_dev = dr.interpolate(a_dev, rast_dev, tri_dev, rast_db=db_dev, diff_attrs=[3, 4])
    loss_dev = (rast_dev[..., :3] * 0.5).sum() + interp_dev.sum() + da_dev.sum() * 0.1
    loss_dev.backward()

    tid_ok = torch.equal(rast_dev[..., 3].cpu(), rast_ref[..., 3])
    has_tri1 = bool((rast_dev[..., 3] == 1.0).any().item())
    has_tri2 = bool((rast_dev[..., 3] == 2.0).any().item())
    rast_err = _max_abs_err(rast_dev[..., :3], rast_ref[..., :3])
    db_err = _max_abs_err(db_dev, db_ref)
    pos_grad_err = _max_abs_err(p_dev.grad, p_ref.grad)
    pos_grad_nz = bool(p_dev.grad is not None and torch.isfinite(p_dev.grad).all() and p_dev.grad.abs().sum() > 0)
    _record(
        checks,
        "nvdiffrast_rasterize_fwd_bwd",
        tid_ok and has_tri1 and has_tri2 and rast_err < 1e-4 and db_err < 1e-4 and pos_grad_err < 1e-4 and pos_grad_nz,
        {
            "tid_exact": tid_ok,
            "has_tri1": has_tri1,
            "has_tri2": has_tri2,
            "rast_max_err": rast_err,
            "db_max_err": db_err,
            "pos_grad_err": pos_grad_err,
            "pos_grad_nonzero": pos_grad_nz,
        },
    )

    interp_err = _max_abs_err(interp_dev, interp_ref)
    da_err = _max_abs_err(da_dev, da_ref)
    attr_grad_err = _max_abs_err(a_dev.grad, a_ref.grad)
    _record(
        checks,
        "nvdiffrast_interpolate_fwd_bwd",
        interp_err < 1e-4 and da_err < 1e-4 and attr_grad_err < 5e-4,
        {"interp_max_err": interp_err, "da_max_err": da_err, "attr_grad_err": attr_grad_err},
    )

    # Texture lookup across wrap / clamp / zero modes + gradients to tex & uv
    torch.manual_seed(42)
    tex_cpu = torch.rand(1, 16, 16, 3, dtype=torch.float32)
    uv_cpu = torch.rand(1, 24, 24, 2, dtype=torch.float32) * 1.6 - 0.3  # exercises out-of-range wrap/clamp/zero
    tex_ok = True
    tex_details: Dict[str, Any] = {}
    for bmode in ("wrap", "clamp", "zero"):
        t_r = tex_cpu.clone().requires_grad_(True)
        u_r = uv_cpu.clone().requires_grad_(True)
        out_r = dr.texture(t_r, u_r, filter_mode="linear", boundary_mode=bmode)
        out_r.sum().backward()

        t_d = tex_cpu.to(device).clone().requires_grad_(True)
        u_d = uv_cpu.to(device).clone().requires_grad_(True)
        out_d = dr.texture(t_d, u_d, filter_mode="linear", boundary_mode=bmode)
        out_d.sum().backward()

        fe = _max_abs_err(out_d, out_r)
        tg = _max_abs_err(t_d.grad, t_r.grad)
        ug = _max_abs_err(u_d.grad, u_r.grad)
        mode_ok = fe < 1e-4 and tg < 1e-4 and ug < 1e-4
        tex_ok = tex_ok and mode_ok
        tex_details[bmode] = {"fwd_err": fe, "tex_grad_err": tg, "uv_grad_err": ug}

    # Also verify clamp matches F.grid_sample(border) exactly
    gs_ref = F.grid_sample(
        tex_cpu.permute(0, 3, 1, 2),
        uv_cpu * 2.0 - 1.0,
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    ).permute(0, 2, 3, 1)
    dr_clamp = dr.texture(tex_cpu.to(device), uv_cpu.to(device), filter_mode="linear", boundary_mode="clamp")
    clamp_gs_err = _max_abs_err(dr_clamp, gs_ref)
    tex_details["clamp_vs_grid_sample_err"] = clamp_gs_err
    _record(checks, "nvdiffrast_texture_fwd_bwd", tex_ok and clamp_gs_err < 1e-4, tex_details)

    # Antialias forward & backward to both color and pos
    p_aa_r = pos_cpu.clone().requires_grad_(True)
    rast_aa_r, _ = dr.rasterize(None, p_aa_r, tri_cpu, res, grad_db=False)
    col_aa_r = interp_ref[..., :3].detach().clone().requires_grad_(True)
    aa_r = dr.antialias(col_aa_r, rast_aa_r, p_aa_r, tri_cpu)
    aa_r.square().sum().backward()

    p_aa_d = pos_cpu.to(device).clone().requires_grad_(True)
    rast_aa_d, _ = dr.rasterize(glctx, p_aa_d, tri_dev, res, grad_db=False)
    col_aa_d = interp_dev[..., :3].detach().clone().requires_grad_(True)
    aa_d = dr.antialias(col_aa_d, rast_aa_d, p_aa_d, tri_dev)
    aa_d.square().sum().backward()

    aa_err = _max_abs_err(aa_d, aa_r)
    aa_cg = _max_abs_err(col_aa_d.grad, col_aa_r.grad)
    aa_pg = _max_abs_err(p_aa_d.grad, p_aa_r.grad)
    aa_pg_nz = bool(p_aa_d.grad is not None and p_aa_d.grad.abs().sum() > 0)
    _record(
        checks,
        "nvdiffrast_antialias_fwd_bwd",
        aa_err < 1e-4 and aa_cg < 1e-4 and aa_pg < 1e-4 and aa_pg_nz,
        {"fwd_err": aa_err, "color_grad_err": aa_cg, "pos_grad_err": aa_pg, "pos_grad_nonzero": aa_pg_nz},
    )

    metrics["nvdiffrast_rasterize_ms"] = round(
        _bench_ms(lambda: dr.rasterize(glctx, p_dev.detach(), tri_dev, res, grad_db=True), device), 3
    )


def test_gsplat(device: torch.device, checks: List[Dict[str, Any]], metrics: Dict[str, float]) -> None:
    gs = vision3d_shim.build_gsplat_modules()["gsplat"]
    torch.manual_seed(7)
    num_g = 12
    means_cpu = torch.tensor(
        [
            [(i % 4 - 1.5) * 0.35, (i // 4 - 1.0) * 0.35, 3.0 + (i % 3) * 0.4]
            for i in range(num_g)
        ],
        dtype=torch.float32,
    )
    quats_cpu = F.normalize(torch.randn(num_g, 4, dtype=torch.float32), dim=-1)
    scales_cpu = torch.full((num_g, 3), 0.18, dtype=torch.float32) + torch.rand(num_g, 3) * 0.1
    opac_cpu = torch.full((num_g,), 0.65, dtype=torch.float32)
    colors_cpu = torch.rand(num_g, 3, dtype=torch.float32)
    viewmats_cpu = torch.eye(4, dtype=torch.float32).unsqueeze(0)
    ks_cpu = torch.tensor([[[40.0, 0.0, 16.0], [0.0, 40.0, 16.0], [0.0, 0.0, 1.0]]], dtype=torch.float32)
    bg_cpu = torch.tensor([[0.05, 0.05, 0.1]], dtype=torch.float32)

    def _run(dev: torch.device):
        m = means_cpu.to(dev).clone().requires_grad_(True)
        q = quats_cpu.to(dev).clone().requires_grad_(True)
        s = scales_cpu.to(dev).clone().requires_grad_(True)
        o = opac_cpu.to(dev).clone().requires_grad_(True)
        c = colors_cpu.to(dev).clone().requires_grad_(True)
        rgb, alpha, meta = gs.rasterization(
            m, q, s, o, c,
            viewmats_cpu.to(dev),
            ks_cpu.to(dev),
            width=32,
            height=32,
            backgrounds=bg_cpu.to(dev),
        )
        loss = rgb.square().mean() + 0.2 * alpha.mean()
        loss.backward()
        return rgb, alpha, meta, (m, q, s, o, c)

    rgb_r, alpha_r, _meta_r, params_r = _run(torch.device("cpu"))
    rgb_d, alpha_d, meta_d, params_d = _run(device)

    rgb_err = _max_abs_err(rgb_d, rgb_r)
    alpha_err = _max_abs_err(alpha_d, alpha_r)
    shape_ok = tuple(rgb_d.shape) == (1, 32, 32, 3) and tuple(alpha_d.shape) == (1, 32, 32, 1)

    names = ("means", "quats", "scales", "opacities", "colors")
    grad_errs: Dict[str, float] = {}
    grad_ok = True
    for name, pd, pr in zip(names, params_d, params_r):
        ge = _max_abs_err(pd.grad, pr.grad)
        nz = bool(pd.grad is not None and torch.isfinite(pd.grad).all() and pd.grad.abs().sum() > 0)
        grad_errs[name] = ge
        grad_ok = grad_ok and nz and ge < 1e-4

    _record(
        checks,
        "gsplat_rasterization_fwd_bwd",
        shape_ok and rgb_err < 1e-4 and alpha_err < 1e-4 and grad_ok and "means2d" in meta_d,
        {"shape_ok": shape_ok, "rgb_max_err": rgb_err, "alpha_max_err": alpha_err, "grad_errs": grad_errs},
    )

    metrics["gsplat_rasterization_ms"] = round(
        _bench_ms(
            lambda: gs.rasterization(
                means_cpu.to(device), quats_cpu.to(device), scales_cpu.to(device),
                opac_cpu.to(device), colors_cpu.to(device),
                viewmats_cpu.to(device), ks_cpu.to(device), 32, 32,
            ),
            device,
        ),
        3,
    )


def test_ms_deform_attn(device: torch.device, checks: List[Dict[str, Any]], metrics: Dict[str, float]) -> None:
    mod = vision3d_shim.build_ms_deform_attn_modules()["MultiScaleDeformableAttention"]
    torch.manual_seed(123)
    n, n_heads, d, l_q, n_points = 2, 4, 8, 16, 4
    shapes_cpu = torch.tensor([[8, 8], [4, 4]], dtype=torch.int64)
    level_start_cpu = torch.tensor([0, 64], dtype=torch.int64)
    s_total = 64 + 16

    value_cpu = torch.randn(n, s_total, n_heads, d, dtype=torch.float32)
    locs_cpu = torch.rand(n, l_q, n_heads, 2, n_points, 2, dtype=torch.float32) * 1.1 - 0.05
    weights_cpu = F.softmax(torch.randn(n, l_q, n_heads, 2 * n_points, dtype=torch.float32), dim=-1).view(
        n, l_q, n_heads, 2, n_points
    )

    # Exact CPU F.grid_sample reference
    v_r = value_cpu.clone().requires_grad_(True)
    sl_r = locs_cpu.clone().requires_grad_(True)
    aw_r = weights_cpu.clone().requires_grad_(True)
    out_r = _cpu_ms_deform_attn_ref(v_r, shapes_cpu, sl_r, aw_r)
    grad_out = torch.randn_like(out_r)
    out_r.backward(grad_out)

    # Direct forward API on XPU
    v_d = value_cpu.to(device).clone().requires_grad_(True)
    sl_d = locs_cpu.to(device).clone().requires_grad_(True)
    aw_d = weights_cpu.to(device).clone().requires_grad_(True)
    shapes_d = shapes_cpu.to(device)
    out_d = mod.ms_deform_attn_forward(v_d, shapes_d, sl_d, aw_d)
    out_d.backward(grad_out.to(device))

    fwd_err = _max_abs_err(out_d, out_r)
    gv_err = _max_abs_err(v_d.grad, v_r.grad)
    gsl_err = _max_abs_err(sl_d.grad, sl_r.grad)
    gaw_err = _max_abs_err(aw_d.grad, aw_r.grad)
    _record(
        checks,
        "ms_deform_attn_forward_api",
        fwd_err < 1e-4 and gv_err < 1e-4 and gsl_err < 1e-4 and gaw_err < 1e-4,
        {"fwd_max_err": fwd_err, "grad_v_err": gv_err, "grad_loc_err": gsl_err, "grad_w_err": gaw_err},
    )

    # Autograd Function 6-arg API on XPU
    v_f = value_cpu.to(device).clone().requires_grad_(True)
    sl_f = locs_cpu.to(device).clone().requires_grad_(True)
    aw_f = weights_cpu.to(device).clone().requires_grad_(True)
    out_f = mod.MSDeformAttnFunction.apply(v_f, shapes_d, level_start_cpu.to(device), sl_f, aw_f, 64)
    out_f.backward(grad_out.to(device))

    fn_fwd_err = _max_abs_err(out_f, out_r)
    fn_gv_err = _max_abs_err(v_f.grad, v_r.grad)
    fn_gsl_err = _max_abs_err(sl_f.grad, sl_r.grad)
    fn_gaw_err = _max_abs_err(aw_f.grad, aw_r.grad)
    _record(
        checks,
        "ms_deform_attn_autograd_fn",
        fn_fwd_err < 1e-4 and fn_gv_err < 1e-4 and fn_gsl_err < 1e-4 and fn_gaw_err < 1e-4,
        {"fwd_max_err": fn_fwd_err, "grad_v_err": fn_gv_err, "grad_loc_err": fn_gsl_err, "grad_w_err": fn_gaw_err},
    )

    metrics["ms_deform_attn_ms"] = round(
        _bench_ms(
            lambda: mod.ms_deform_attn_forward(
                value_cpu.to(device), shapes_d, locs_cpu.to(device), weights_cpu.to(device)
            ),
            device,
        ),
        3,
    )


def test_torch_scatter(device: torch.device, checks: List[Dict[str, Any]], metrics: Dict[str, float]) -> None:
    ts = vision3d_shim.build_torch_scatter_modules()["torch_scatter"]
    torch.manual_seed(99)
    n, d, dim_size = 24, 6, 8
    # Intentionally leave buckets 2 and 6 empty, and include zeros & negatives for scatter_mul!
    idx_cpu = torch.tensor([0, 1, 3, 4, 5, 7, 0, 1, 3, 4, 5, 7, 0, 3, 3, 4, 5, 5, 7, 0, 1, 4, 5, 7], dtype=torch.long)
    src_cpu = torch.randn(n, d, dtype=torch.float32)
    src_cpu[2, 0] = 0.0  # single zero in bucket 3 col 0
    src_cpu[8, 1] = 0.0  # double zero test
    src_cpu[13, 1] = 0.0
    grad_out_cpu = torch.randn(dim_size, d, dtype=torch.float32)

    for op_name in ("add", "mean", "mul", "max", "min"):
        s_r = src_cpu.clone().requires_grad_(True)
        out_r, arg_r = _cpu_scatter_ref(s_r, idx_cpu, dim_size, "sum" if op_name == "add" else op_name)
        out_r.backward(grad_out_cpu)

        s_d = src_cpu.to(device).clone().requires_grad_(True)
        i_d = idx_cpu.to(device)
        fn = getattr(ts, f"scatter_{op_name}")
        res_d = fn(s_d, i_d, dim=0, dim_size=dim_size)
        if op_name in ("max", "min"):
            out_d, arg_d = res_d
            arg_ok = torch.equal(arg_d.cpu(), arg_r)
        else:
            out_d = res_d
            arg_ok = True
        out_d.backward(grad_out_cpu.to(device))

        fe = _max_abs_err(out_d, out_r)
        ge = _max_abs_err(s_d.grad, s_r.grad)
        _record(
            checks,
            f"torch_scatter_{op_name}",
            arg_ok and fe < 1e-4 and ge < 1e-4,
            {"fwd_max_err": fe, "grad_max_err": ge, "arg_exact": arg_ok},
        )

    # CSR segment_csr & gather_csr (includes empty segment 1!)
    indptr_cpu = torch.tensor([0, 4, 4, 9, 15, 24], dtype=torch.long)
    seg_ref_idx = torch.tensor([0] * 4 + [2] * 5 + [3] * 6 + [4] * 9, dtype=torch.long)
    s_r = src_cpu.clone().requires_grad_(True)
    seg_r, _ = _cpu_scatter_ref(s_r, seg_ref_idx, 5, "mean")
    go_seg = torch.randn_like(seg_r)
    seg_r.backward(go_seg)

    s_d = src_cpu.to(device).clone().requires_grad_(True)
    seg_d = ts.segment_csr(s_d, indptr_cpu.to(device), reduce="mean")
    seg_d.backward(go_seg.to(device))
    seg_fe = _max_abs_err(seg_d, seg_r)
    seg_ge = _max_abs_err(s_d.grad, s_r.grad)
    _record(
        checks,
        "torch_scatter_segment_csr",
        seg_fe < 1e-4 and seg_ge < 1e-4,
        {"fwd_max_err": seg_fe, "grad_max_err": seg_ge},
    )

    g_src_cpu = torch.randn(5, d, dtype=torch.float32)
    g_r = g_src_cpu.clone().requires_grad_(True)
    g_out_r = g_r[seg_ref_idx]
    go_g = torch.randn_like(g_out_r)
    g_out_r.backward(go_g)

    g_d = g_src_cpu.to(device).clone().requires_grad_(True)
    g_out_d = ts.gather_csr(g_d, indptr_cpu.to(device))
    g_out_d.backward(go_g.to(device))
    g_fe = _max_abs_err(g_out_d, g_out_r)
    g_ge = _max_abs_err(g_d.grad, g_r.grad)
    _record(
        checks,
        "torch_scatter_gather_csr",
        g_fe < 1e-4 and g_ge < 1e-4,
        {"fwd_max_err": g_fe, "grad_max_err": g_ge},
    )

    metrics["torch_scatter_add_ms"] = round(
        _bench_ms(lambda: ts.scatter_add(src_cpu.to(device), idx_cpu.to(device), dim=0, dim_size=dim_size), device), 3
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify cuda-a770 3D vision & detection shims.")
    parser.add_argument("--json", type=str, default=None, help="Output JSON report path.")
    args = parser.parse_args()

    device = _pick_device()
    checks: List[Dict[str, Any]] = []
    metrics: Dict[str, float] = {}

    test_module_builders(checks)
    test_nvdiffrast(device, checks, metrics)
    test_gsplat(device, checks, metrics)
    test_ms_deform_attn(device, checks, metrics)
    test_torch_scatter(device, checks, metrics)

    passed = sum(1 for c in checks if c["passed"])
    total = len(checks)
    report: Dict[str, Any] = {
        "suite": "test_vision3d_ops",
        "device": str(device),
        "status": "PASS" if passed == total else "FAIL",
        "passed": passed,
        "total": total,
        "checks": checks,
        "metrics": metrics,
    }

    if args.json:
        out_path = Path(args.json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"[test_vision3d_ops] device={device} status={report['status']} ({passed}/{total})")
    for c in checks:
        mark = "OK" if c["passed"] else "FAIL"
        print(f"  - [{mark}] {c['name']}")
    if metrics:
        print(f"  metrics: {metrics}")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
