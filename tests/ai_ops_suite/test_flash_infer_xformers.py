"""Comprehensive correctness & benchmark suite for FlashAttn, xFormers, and FlashInfer shims.

Usage:
    python test_flash_infer_xformers.py [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time
import traceback
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

# Ensure standalone execution finds cuda_a770 even before hook installation
_REPO_PY = pathlib.Path(__file__).resolve().parents[2] / "python"
if str(_REPO_PY) not in sys.path:
    sys.path.insert(0, str(_REPO_PY))

from cuda_a770.shims import flash_attn_shim as fa_shim
from cuda_a770.shims import flashinfer_shim as fi_shim
from cuda_a770.shims import xformers_shim as xf_shim

_LOG2E = 1.4426950408889634


def _get_device() -> torch.device:
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    return torch.device("cpu")


def _sync(device: torch.device) -> None:
    if device.type == "xpu" and hasattr(torch, "xpu"):
        torch.xpu.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def _bench_ms(fn: Callable[[], Any], device: torch.device, warmup: int = 5, iters: int = 20) -> float:
    for _ in range(warmup):
        fn()
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    _sync(device)
    return (time.perf_counter() - t0) * 1000.0 / iters


# ---------------------------------------------------------------------------
# Exact CPU FP32 reference helpers
# ---------------------------------------------------------------------------


def _ref_attn_bhsd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool = False,
    scale: Optional[float] = None,
    window_left: int = -1,
    window_right: int = -1,
    softcap: float = 0.0,
    alibi_slopes: Optional[torch.Tensor] = None,
    valid_seqlens: Optional[torch.Tensor] = None,
    leftpad: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact CPU FP32 attention on [B, H, S, D], bottom-right aligned. Returns (out, lse_e)."""
    qf, kf, vf = q.detach().cpu().float(), k.detach().cpu().float(), v.detach().cpu().float()
    bsz, hq, sq, d = qf.shape
    hk, sk = kf.shape[1], kf.shape[2]
    if hk != hq:
        rep = hq // hk
        kf = kf.repeat_interleave(rep, dim=1)
        vf = vf.repeat_interleave(rep, dim=1)
    sc = scale if scale is not None else (d ** -0.5)
    scores = torch.matmul(qf, kf.transpose(-2, -1)) * sc
    if softcap > 0.0:
        scores = torch.tanh(scores / softcap) * softcap

    if valid_seqlens is None:
        sl = torch.full((bsz,), sk, dtype=torch.long)
    else:
        sl = valid_seqlens.detach().cpu().long()

    col = torch.arange(sk).view(1, 1, sk)
    row = torch.arange(sq).view(1, sq, 1)
    q_pos = (sl - sq).view(bsz, 1, 1) + row
    diff = col - q_pos

    if alibi_slopes is not None:
        slopes = alibi_slopes.detach().cpu().float()
        if slopes.dim() == 1:
            slopes = slopes.view(1, -1, 1, 1)
        else:
            slopes = slopes.view(bsz, -1, 1, 1)
        scores = scores - torch.abs(diff.float()).unsqueeze(1) * slopes

    valid = col < sl.view(bsz, 1, 1)
    if leftpad is not None:
        valid = valid & (col >= leftpad.detach().cpu().long().view(bsz, 1, 1))
    right = 0 if causal else window_right
    if window_left >= 0:
        valid = valid & (diff >= -window_left)
    if right >= 0:
        valid = valid & (diff <= right)

    scores = scores.masked_fill(~valid.unsqueeze(1), float("-inf"))
    lse = torch.logsumexp(scores, dim=-1)
    probs = torch.softmax(scores, dim=-1)
    probs = torch.nan_to_num(probs, nan=0.0)
    out = torch.matmul(probs, vf)
    return out, lse


def _ref_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    interleaved: bool,
) -> torch.Tensor:
    """Exact CPU FP32 RoPE for [..., H, D], cos/sin [..., rot_half]."""
    xf = x.detach().cpu().float()
    cf = cos.detach().cpu().float().unsqueeze(-2)
    sf = sin.detach().cpu().float().unsqueeze(-2)
    rot_dim = cf.shape[-1] * 2
    xr = xf[..., :rot_dim]
    if interleaved:
        x1, x2 = xr[..., 0::2], xr[..., 1::2]
        o1 = x1 * cf - x2 * sf
        o2 = x1 * sf + x2 * cf
        out_rot = torch.stack((o1, o2), dim=-1).flatten(-2)
    else:
        half = rot_dim // 2
        x1, x2 = xr[..., :half], xr[..., half:]
        o1 = x1 * cf - x2 * sf
        o2 = x1 * sf + x2 * cf
        out_rot = torch.cat((o1, o2), dim=-1)
    if rot_dim == xf.shape[-1]:
        return out_rot
    return torch.cat((out_rot, xf[..., rot_dim:]), dim=-1)


def _max_err(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.detach().cpu().float() - b.detach().cpu().float()).abs().max().item())


# ---------------------------------------------------------------------------
# Test runner
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", type=str, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    device = _get_device()
    dtype = torch.float16 if device.type == "xpu" else torch.float32
    atol = 5e-3 if dtype == torch.float16 else 1e-4

    checks: List[Dict[str, Any]] = []
    metrics: Dict[str, Any] = {"device": str(device), "dtype": str(dtype)}

    def run_check(name: str, fn: Callable[[], Dict[str, Any]]) -> None:
        try:
            detail = fn()
            checks.append({"name": name, "passed": True, "detail": detail})
        except Exception as exc:
            checks.append(
                {
                    "name": name,
                    "passed": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(limit=4),
                }
            )

    torch.manual_seed(42)

    # ------------------------------------------------------------------
    # 1. Module builders & FA3 alias
    # ------------------------------------------------------------------
    def test_module_builders() -> Dict[str, Any]:
        fa_mods = fa_shim.build_flash_attn_modules()
        expected_fa = {
            "flash_attn",
            "flash_attn.flash_attn_interface",
            "flash_attn.layers",
            "flash_attn.layers.rotary",
            "flash_attn.bert_padding",
        }
        assert expected_fa.issubset(fa_mods.keys()), f"Missing FA modules: {expected_fa - set(fa_mods.keys())}"
        for k, m in fa_mods.items():
            assert getattr(m, "_cuda_a770_shim", False) is True, f"{k} missing _cuda_a770_shim"
        assert hasattr(fa_mods["flash_attn.layers.rotary"], "apply_rotary_emb")
        assert hasattr(fa_mods["flash_attn.bert_padding"], "unpad_input")
        assert hasattr(fa_mods["flash_attn.bert_padding"], "pad_input")
        assert hasattr(fa_mods["flash_attn.bert_padding"], "index_first_axis")

        fa3_mods = fa_shim.build_flash_attn_3_modules()
        assert "flash_attn_interface" in fa3_mods
        fa3 = fa3_mods["flash_attn_interface"]
        assert getattr(fa3, "_cuda_a770_shim", False) is True
        for fn_name in (
            "flash_attn_func",
            "flash_attn_varlen_func",
            "flash_attn_with_kvcache",
            "flash_attn_qkvpacked_func",
            "flash_attn_kvpacked_func",
        ):
            assert callable(getattr(fa3, fn_name)), f"FA3 missing {fn_name}"

        fi_mods = fi_shim.build_flashinfer_modules()
        expected_fi = {
            "flashinfer",
            "flashinfer.prefill",
            "flashinfer.decode",
            "flashinfer.norm",
            "flashinfer.rope",
            "flashinfer.activation",
            "flashinfer.sampling",
            "flashinfer.cascade",
        }
        assert expected_fi.issubset(fi_mods.keys()), f"Missing FI modules: {expected_fi - set(fi_mods.keys())}"
        assert fi_mods["flashinfer"].__version__ == "0.2.3"
        for k, m in fi_mods.items():
            assert getattr(m, "_cuda_a770_shim", False) is True, f"{k} missing _cuda_a770_shim"

        xf = xf_shim.build_xformers_module()
        for sym in (
            "swiglu",
            "SwiGLU",
            "LocalAttentionFromBottomRightMask",
            "BlockDiagonalMask",
            "BlockDiagonalCausalWithOffsetPaddedKeysMask",
        ):
            assert hasattr(xf.ops, sym), f"xformers.ops missing {sym}"
        return {"fa_modules": len(fa_mods), "fa3_modules": len(fa3_mods), "fi_modules": len(fi_mods)}

    run_check("module_builders_and_fa3_alias", test_module_builders)

    # ------------------------------------------------------------------
    # 2. flash_attn.layers.rotary.apply_rotary_emb
    # ------------------------------------------------------------------
    def test_fa_rotary() -> Dict[str, Any]:
        bsz, seqlen, nheads, dim = 2, 17, 4, 64
        rot_half = 16  # partial rotary (32 of 64 dims)
        max_s = 64
        x = torch.randn(bsz, seqlen, nheads, dim, device=device, dtype=dtype)
        angles = torch.randn(max_s, rot_half, device=device, dtype=torch.float32)
        cos, sin = torch.cos(angles), torch.sin(angles)
        errs = {}

        for interleaved in (False, True):
            offs = torch.tensor([3, 11], device=device, dtype=torch.long)
            out = fa_shim.apply_rotary_emb(x, cos, sin, interleaved=interleaved, seqlen_offsets=offs)
            pos = offs.cpu().unsqueeze(1) + torch.arange(seqlen).unsqueeze(0)
            ref = _ref_rope(x, cos.cpu()[pos], sin.cpu()[pos], interleaved=interleaved)
            err = _max_err(out, ref)
            assert err < atol, f"4D interleaved={interleaved} err={err}"
            errs[f"4d_interleaved_{interleaved}"] = err

        # inplace test
        x_ip = x.clone()
        ret = fa_shim.apply_rotary_emb(x_ip, cos, sin, interleaved=True, inplace=True, seqlen_offsets=5)
        assert ret.data_ptr() == x_ip.data_ptr()
        ref_ip = _ref_rope(x, cos.cpu()[5 : 5 + seqlen].unsqueeze(0), sin.cpu()[5 : 5 + seqlen].unsqueeze(0), True)
        err_ip = _max_err(x_ip, ref_ip)
        assert err_ip < atol, f"inplace err={err_ip}"
        errs["inplace"] = err_ip

        # 3D packed cu_seqlens test
        cu = torch.tensor([0, 7, 19, 25], device=device, dtype=torch.int32)
        x3 = torch.randn(25, nheads, dim, device=device, dtype=dtype)
        offs3 = torch.tensor([2, 0, 9], device=device, dtype=torch.long)
        out3 = fa_shim.apply_rotary_emb(x3, cos, sin, interleaved=False, seqlen_offsets=offs3, cu_seqlens=cu)
        pos_list = []
        for i in range(3):
            ln = int((cu[i + 1] - cu[i]).item())
            pos_list.append(torch.arange(ln) + int(offs3[i].item()))
        pos3 = torch.cat(pos_list)
        ref3 = _ref_rope(x3, cos.cpu()[pos3], sin.cpu()[pos3], interleaved=False)
        err3 = _max_err(out3, ref3)
        assert err3 < atol, f"3D cu_seqlens err={err3}"
        errs["3d_cu_seqlens"] = err3
        return errs

    run_check("flash_attn_apply_rotary_emb", test_fa_rotary)

    # ------------------------------------------------------------------
    # 3. flash_attn.bert_padding roundtrip
    # ------------------------------------------------------------------
    def test_bert_padding() -> Dict[str, Any]:
        bsz, seqlen, dim = 4, 12, 32
        x = torch.randn(bsz, seqlen, dim, device=device, dtype=dtype)
        mask = torch.zeros(bsz, seqlen, device=device, dtype=torch.int32)
        lens = [12, 5, 8, 3]
        for i, ln in enumerate(lens):
            mask[i, :ln] = 1
        unpad, indices, cu, max_s, used = fa_shim.unpad_input(x, mask)
        assert unpad.shape == (sum(lens), dim)
        assert max_s == 12
        assert cu.tolist() == [0, 12, 17, 25, 28]
        assert used.tolist() == lens
        restored = fa_shim.pad_input(unpad, indices, bsz, seqlen)
        expected = x * mask.unsqueeze(-1).to(x.dtype)
        err = _max_err(restored, expected)
        assert err == 0.0, f"roundtrip err={err}"
        return {"max_err": err, "cu_seqlens": cu.tolist()}

    run_check("flash_attn_bert_padding_roundtrip", test_bert_padding)

    # ------------------------------------------------------------------
    # 4. flash_attn_with_kvcache (contiguous update + batch_idx + rotary + lse)
    # ------------------------------------------------------------------
    def test_fa_kvcache_contiguous() -> Dict[str, Any]:
        bsz, b_cache, max_seq, hq, hkv, d = 2, 4, 64, 8, 2, 64
        sq = 5
        k_cache = torch.randn(b_cache, max_seq, hkv, d, device=device, dtype=dtype)
        v_cache = torch.randn(b_cache, max_seq, hkv, d, device=device, dtype=dtype)
        k_cache_ref = k_cache.clone().cpu()
        v_cache_ref = v_cache.clone().cpu()

        q = torch.randn(bsz, sq, hq, d, device=device, dtype=dtype)
        k_new = torch.randn(bsz, sq, hkv, d, device=device, dtype=dtype)
        v_new = torch.randn(bsz, sq, hkv, d, device=device, dtype=dtype)
        cache_seqlens = torch.tensor([10, 21], device=device, dtype=torch.int32)
        cache_batch_idx = torch.tensor([3, 1], device=device, dtype=torch.int32)
        angles = torch.randn(max_seq, d // 2, device=device, dtype=torch.float32)
        cos, sin = torch.cos(angles), torch.sin(angles)

        # Interleaved=True + causal + softcap + alibi + return_softmax_lse
        slopes = torch.tensor([0.125 ** (i + 1) for i in range(hq)], device=device, dtype=torch.float32)
        out, lse = fa_shim.flash_attn_with_kvcache(
            q,
            k_cache,
            v_cache,
            k=k_new,
            v=v_new,
            rotary_cos=cos,
            rotary_sin=sin,
            cache_seqlens=cache_seqlens,
            cache_batch_idx=cache_batch_idx,
            causal=True,
            window_size=(8, -1),
            softcap=25.0,
            rotary_interleaved=True,
            alibi_slopes=slopes,
            return_softmax_lse=True,
        )
        assert lse.shape == (bsz, hq, sq) and lse.dtype == torch.float32

        pos = cache_seqlens.cpu().long().unsqueeze(1) + torch.arange(sq).unsqueeze(0)
        q_rot = _ref_rope(q, cos.cpu()[pos], sin.cpu()[pos], interleaved=True)
        k_rot = _ref_rope(k_new, cos.cpu()[pos], sin.cpu()[pos], interleaved=True)
        for bi in range(bsz):
            dst = int(cache_batch_idx[bi].item())
            s0 = int(cache_seqlens[bi].item())
            k_cache_ref[dst, s0 : s0 + sq] = k_rot[bi].to(dtype)
            v_cache_ref[dst, s0 : s0 + sq] = v_new[bi].cpu()

        # Verify in-place cache update
        upd_err_k = _max_err(k_cache, k_cache_ref)
        upd_err_v = _max_err(v_cache, v_cache_ref)
        assert upd_err_k < atol and upd_err_v == 0.0, f"cache update err k={upd_err_k} v={upd_err_v}"

        k_sel = k_cache_ref[cache_batch_idx.cpu().long()]
        v_sel = v_cache_ref[cache_batch_idx.cpu().long()]
        ref_out, ref_lse = _ref_attn_bhsd(
            q_rot.transpose(1, 2),
            k_sel.transpose(1, 2),
            v_sel.transpose(1, 2),
            causal=True,
            window_left=8,
            softcap=25.0,
            alibi_slopes=slopes,
            valid_seqlens=cache_seqlens + sq,
        )
        err_out = _max_err(out, ref_out.transpose(1, 2))
        err_lse = _max_err(lse, ref_lse)
        assert err_out < atol, f"out err={err_out}"
        assert err_lse < (2e-2 if dtype == torch.float16 else 1e-4), f"lse err={err_lse}"

        # Non-interleaved rotary scalar cache_seqlens decode (Sq=1)
        q1 = torch.randn(bsz, 1, hq, d, device=device, dtype=dtype)
        k1 = torch.randn(bsz, 1, hkv, d, device=device, dtype=dtype)
        v1 = torch.randn(bsz, 1, hkv, d, device=device, dtype=dtype)
        k_c2 = torch.randn(bsz, max_seq, hkv, d, device=device, dtype=dtype)
        v_c2 = torch.randn(bsz, max_seq, hkv, d, device=device, dtype=dtype)
        k_c2_ref, v_c2_ref = k_c2.clone().cpu(), v_c2.clone().cpu()
        out1 = fa_shim.flash_attn_with_kvcache(
            q1,
            k_c2,
            v_c2,
            k=k1,
            v=v1,
            rotary_cos=cos,
            rotary_sin=sin,
            cache_seqlens=12,
            causal=True,
            rotary_interleaved=False,
        )
        q1_rot = _ref_rope(q1, cos.cpu()[12:13].unsqueeze(0), sin.cpu()[12:13].unsqueeze(0), False)
        k1_rot = _ref_rope(k1, cos.cpu()[12:13].unsqueeze(0), sin.cpu()[12:13].unsqueeze(0), False)
        k_c2_ref[:, 12:13] = k1_rot.to(dtype)
        v_c2_ref[:, 12:13] = v1.cpu()
        ref1, _ = _ref_attn_bhsd(
            q1_rot.transpose(1, 2),
            k_c2_ref[:, :13].transpose(1, 2),
            v_c2_ref[:, :13].transpose(1, 2),
            causal=True,
        )
        err1 = _max_err(out1, ref1.transpose(1, 2))
        assert err1 < atol, f"non-interleaved decode err={err1}"
        return {"upd_k_err": upd_err_k, "out_err": err_out, "lse_err": err_lse, "decode_non_interleaved_err": err1}

    run_check("flash_attn_with_kvcache_contiguous", test_fa_kvcache_contiguous)

    # ------------------------------------------------------------------
    # 5. flash_attn_with_kvcache (PagedAttention block_table)
    # ------------------------------------------------------------------
    def test_fa_kvcache_paged() -> Dict[str, Any]:
        bsz, num_blocks, block_size, hq, hkv, d = 3, 20, 8, 8, 2, 64
        k_cache = torch.randn(num_blocks, block_size, hkv, d, device=device, dtype=dtype)
        v_cache = torch.randn(num_blocks, block_size, hkv, d, device=device, dtype=dtype)
        k_ref_cache, v_ref_cache = k_cache.clone().cpu(), v_cache.clone().cpu()
        block_table = torch.tensor(
            [
                [5, 2, 11, 0, -1],
                [7, 1, 9, 14, 3],
                [18, 4, -1, -1, -1],
            ],
            device=device,
            dtype=torch.int32,
        )
        seqlens = torch.tensor([20, 35, 11], device=device, dtype=torch.int32)
        q = torch.randn(bsz, 1, hq, d, device=device, dtype=dtype)
        k_new = torch.randn(bsz, 1, hkv, d, device=device, dtype=dtype)
        v_new = torch.randn(bsz, 1, hkv, d, device=device, dtype=dtype)

        out = fa_shim.flash_attn_with_kvcache(
            q,
            k_cache,
            v_cache,
            k=k_new,
            v=v_new,
            cache_seqlens=seqlens,
            block_table=block_table,
            causal=True,
        )
        max_sk = int((seqlens + 1).max().item())
        k_seq_ref = torch.zeros(bsz, max_sk, hkv, d)
        v_seq_ref = torch.zeros(bsz, max_sk, hkv, d)
        for bi in range(bsz):
            sl = int(seqlens[bi].item())
            pb = int(block_table[bi, sl // block_size].item())
            k_ref_cache[pb, sl % block_size] = k_new[bi, 0].cpu()
            v_ref_cache[pb, sl % block_size] = v_new[bi, 0].cpu()
            for t in range(sl + 1):
                blk = int(block_table[bi, t // block_size].item())
                k_seq_ref[bi, t] = k_ref_cache[blk, t % block_size]
                v_seq_ref[bi, t] = v_ref_cache[blk, t % block_size]
        ref, _ = _ref_attn_bhsd(
            q.transpose(1, 2),
            k_seq_ref.transpose(1, 2),
            v_seq_ref.transpose(1, 2),
            causal=True,
            valid_seqlens=seqlens + 1,
        )
        err = _max_err(out, ref.transpose(1, 2))
        upd_err = _max_err(k_cache, k_ref_cache)
        assert err < atol and upd_err == 0.0, f"paged err={err} upd={upd_err}"
        return {"out_err": err, "cache_update_err": upd_err}

    run_check("flash_attn_with_kvcache_paged", test_fa_kvcache_paged)

    # ------------------------------------------------------------------
    # 6. xformers: SwiGLU & new masks
    # ------------------------------------------------------------------
    def test_xformers_additions() -> Dict[str, Any]:
        # swiglu functional
        x = torch.randn(2, 8, 32, device=device, dtype=dtype)
        w1 = torch.randn(64, 32, device=device, dtype=dtype) * 0.2
        b1 = torch.randn(64, device=device, dtype=dtype) * 0.2
        w2 = torch.randn(64, 32, device=device, dtype=dtype) * 0.2
        b2 = torch.randn(64, device=device, dtype=dtype) * 0.2
        w3 = torch.randn(32, 64, device=device, dtype=dtype) * 0.2
        b3 = torch.randn(32, device=device, dtype=dtype) * 0.2
        out_fn = xf_shim.swiglu(x, w1, b1, w2, b2, w3, b3)
        ref_fn = F.linear(
            F.silu(F.linear(x.cpu().float(), w1.cpu().float(), b1.cpu().float()))
            * F.linear(x.cpu().float(), w2.cpu().float(), b2.cpu().float()),
            w3.cpu().float(),
            b3.cpu().float(),
        )
        err_fn = _max_err(out_fn, ref_fn)
        assert err_fn < (5e-2 if dtype == torch.float16 else 1e-4), f"swiglu fn err={err_fn}"

        # SwiGLU module (packed & unpacked)
        mod_p = xf_shim.SwiGLU(32, 64, bias=True, _pack_weights=True).to(device=device, dtype=dtype)
        mod_u = xf_shim.SwiGLU(32, 64, bias=True, _pack_weights=False).to(device=device, dtype=dtype)
        assert mod_p(x).shape == x.shape and mod_u(x).shape == x.shape

        # LocalAttentionFromBottomRightMask (windowed causal: window_left=3, window_right=0)
        q = torch.randn(2, 10, 4, 32, device=device, dtype=dtype)
        k = torch.randn(2, 12, 4, 32, device=device, dtype=dtype)
        v = torch.randn(2, 12, 4, 32, device=device, dtype=dtype)
        lmask = xf_shim.LocalAttentionFromBottomRightMask(window_left=3, window_right=0)
        out_loc = xf_shim.memory_efficient_attention(q, k, v, attn_bias=lmask)
        ref_loc, _ = _ref_attn_bhsd(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), causal=True, window_left=3
        )
        err_loc = _max_err(out_loc, ref_loc.transpose(1, 2))
        assert err_loc < atol, f"local mask err={err_loc}"

        # BlockDiagonalMask.make_causal()
        bd = xf_shim.BlockDiagonalMask.from_seqlens([4, 6])
        bdc = bd.make_causal()
        assert isinstance(bdc, xf_shim.BlockDiagonalCausalMask)
        qp = torch.randn(1, 10, 4, 32, device=device, dtype=dtype)
        kp = torch.randn(1, 10, 4, 32, device=device, dtype=dtype)
        vp = torch.randn(1, 10, 4, 32, device=device, dtype=dtype)
        out_bdc = xf_shim.memory_efficient_attention(qp, kp, vp, attn_bias=bdc)
        r0, _ = _ref_attn_bhsd(qp[:, :4].transpose(1, 2), kp[:, :4].transpose(1, 2), vp[:, :4].transpose(1, 2), causal=True)
        r1, _ = _ref_attn_bhsd(qp[:, 4:].transpose(1, 2), kp[:, 4:].transpose(1, 2), vp[:, 4:].transpose(1, 2), causal=True)
        err_bdc = _max_err(out_bdc, torch.cat([r0, r1], dim=2).transpose(1, 2))
        assert err_bdc < atol, f"BlockDiagonalCausalMask err={err_bdc}"

        # BlockDiagonalCausalWithOffsetPaddedKeysMask
        q_lens = [1, 3]
        kv_pad = 16
        kv_lens = [7, 11]
        off_mask = xf_shim.BlockDiagonalCausalWithOffsetPaddedKeysMask.from_seqlens(q_lens, kv_pad, kv_lens)
        qo = torch.randn(1, sum(q_lens), 4, 32, device=device, dtype=dtype)
        ko = torch.randn(1, 2 * kv_pad, 4, 32, device=device, dtype=dtype)
        vo = torch.randn(1, 2 * kv_pad, 4, 32, device=device, dtype=dtype)
        out_off = xf_shim.memory_efficient_attention(qo, ko, vo, attn_bias=off_mask)
        ro0, _ = _ref_attn_bhsd(qo[:, :1].transpose(1, 2), ko[:, :7].transpose(1, 2), vo[:, :7].transpose(1, 2), causal=True)
        ro1, _ = _ref_attn_bhsd(
            qo[:, 1:].transpose(1, 2), ko[:, kv_pad : kv_pad + 11].transpose(1, 2), vo[:, kv_pad : kv_pad + 11].transpose(1, 2), causal=True
        )
        err_off = _max_err(out_off, torch.cat([ro0, ro1], dim=2).transpose(1, 2))
        assert err_off < atol, f"offset padded mask err={err_off}"
        return {"swiglu_err": err_fn, "local_mask_err": err_loc, "bdc_err": err_bdc, "offset_padded_err": err_off}

    run_check("xformers_swiglu_and_masks", test_xformers_additions)

    # ------------------------------------------------------------------
    # 7. flashinfer: single prefill & decode (NHD & HND, GQA, window, LSE)
    # ------------------------------------------------------------------
    def test_fi_single() -> Dict[str, Any]:
        sq, sk, hq, hkv, d = 9, 17, 8, 2, 64
        errs = {}
        for layout in ("NHD", "HND"):
            q = torch.randn(sq, hq, d, device=device, dtype=dtype)
            k_nhd = torch.randn(sk, hkv, d, device=device, dtype=dtype)
            v_nhd = torch.randn(sk, hkv, d, device=device, dtype=dtype)
            k_in = k_nhd if layout == "NHD" else k_nhd.transpose(0, 1).contiguous()
            v_in = v_nhd if layout == "NHD" else v_nhd.transpose(0, 1).contiguous()
            scale = 0.1
            out, lse = fi_shim.single_prefill_with_kv_cache(
                q, k_in, v_in, causal=True, kv_layout=layout, sm_scale=scale, window_left=5, return_lse=True
            )
            ref, ref_lse_e = _ref_attn_bhsd(
                q.transpose(0, 1).unsqueeze(0),
                k_nhd.transpose(0, 1).unsqueeze(0),
                v_nhd.transpose(0, 1).unsqueeze(0),
                causal=True,
                scale=scale,
                window_left=5,
            )
            e_o = _max_err(out, ref.squeeze(0).transpose(0, 1))
            e_l = _max_err(lse, ref_lse_e.squeeze(0).transpose(0, 1) * _LOG2E)
            assert e_o < atol and e_l < (2e-2 if dtype == torch.float16 else 1e-4), f"prefill {layout}: {e_o}, {e_l}"
            errs[f"prefill_{layout}_out"] = e_o
            errs[f"prefill_{layout}_lse"] = e_l

            qd = torch.randn(hq, d, device=device, dtype=dtype)
            out_d, lse_d = fi_shim.single_decode_with_kv_cache(
                qd, k_in, v_in, kv_layout=layout, sm_scale=scale, window_left=6, return_lse=True
            )
            ref_d, ref_dlse_e = _ref_attn_bhsd(
                qd.unsqueeze(1).unsqueeze(0),
                k_nhd.transpose(0, 1).unsqueeze(0),
                v_nhd.transpose(0, 1).unsqueeze(0),
                causal=True,
                scale=scale,
                window_left=6,
            )
            ed_o = _max_err(out_d, ref_d.squeeze(0).squeeze(1))
            ed_l = _max_err(lse_d, ref_dlse_e.squeeze(0).squeeze(1) * _LOG2E)
            assert ed_o < atol and ed_l < (2e-2 if dtype == torch.float16 else 1e-4), f"decode {layout}: {ed_o}, {ed_l}"
            errs[f"decode_{layout}_out"] = ed_o
        return errs

    run_check("flashinfer_single_prefill_decode", test_fi_single)

    # ------------------------------------------------------------------
    # 8. flashinfer: batch ragged prefill, paged prefill, paged decode
    # ------------------------------------------------------------------
    def test_fi_wrappers() -> Dict[str, Any]:
        hq, hkv, d, page_size = 8, 2, 64, 4
        q_lens = [3, 5]
        kv_lens = [7, 10]
        qo_indptr = torch.tensor([0, 3, 8], device=device, dtype=torch.int32)
        kv_indptr = torch.tensor([0, 7, 17], device=device, dtype=torch.int32)
        q_cat = torch.randn(sum(q_lens), hq, d, device=device, dtype=dtype)
        k_cat = torch.randn(sum(kv_lens), hkv, d, device=device, dtype=dtype)
        v_cat = torch.randn(sum(kv_lens), hkv, d, device=device, dtype=dtype)
        ws = torch.empty(128 * 1024, device=device, dtype=torch.uint8)

        # Reference ragged
        r0, _ = _ref_attn_bhsd(
            q_cat[:3].transpose(0, 1).unsqueeze(0), k_cat[:7].transpose(0, 1).unsqueeze(0), v_cat[:7].transpose(0, 1).unsqueeze(0), causal=True
        )
        r1, _ = _ref_attn_bhsd(
            q_cat[3:].transpose(0, 1).unsqueeze(0), k_cat[7:].transpose(0, 1).unsqueeze(0), v_cat[7:].transpose(0, 1).unsqueeze(0), causal=True
        )
        ref_ragged = torch.cat([r0.squeeze(0).transpose(0, 1), r1.squeeze(0).transpose(0, 1)], dim=0)

        errs = {}
        for layout in ("NHD", "HND"):
            w_rag = fi_shim.BatchPrefillWithRaggedKVCacheWrapper(ws, kv_layout=layout)
            w_rag.reset_workspace_buffer(ws)
            w_rag.plan(qo_indptr, kv_indptr, hq, hkv, d, causal=True)
            k_in = k_cat if layout == "NHD" else k_cat.transpose(0, 1).contiguous()
            v_in = v_cat if layout == "NHD" else v_cat.transpose(0, 1).contiguous()
            out_rag = w_rag.run(q_cat, k_in, v_in)
            e_rag = _max_err(out_rag, ref_ragged)
            assert e_rag < atol, f"ragged {layout} err={e_rag}"
            errs[f"ragged_{layout}"] = e_rag

        # Paged cache built from k_cat/v_cat
        pages_per_req = [(ln + page_size - 1) // page_size for ln in kv_lens]  # [2, 3]
        total_pages = sum(pages_per_req) + 4
        perm = torch.tensor([6, 1, 4, 8, 2], device=device, dtype=torch.int32)
        paged_ip = torch.tensor([0, 2, 5], device=device, dtype=torch.int32)
        last_page_len = torch.tensor([((ln - 1) % page_size) + 1 for ln in kv_lens], device=device, dtype=torch.int32)

        for layout in ("NHD", "HND"):
            if layout == "NHD":
                kc = torch.zeros(total_pages, page_size, hkv, d, device=device, dtype=dtype)
                vc = torch.zeros(total_pages, page_size, hkv, d, device=device, dtype=dtype)
            else:
                kc = torch.zeros(total_pages, hkv, page_size, d, device=device, dtype=dtype)
                vc = torch.zeros(total_pages, hkv, page_size, d, device=device, dtype=dtype)

            offset = 0
            p_cursor = 0
            for ln, npg in zip(kv_lens, pages_per_req):
                for j in range(npg):
                    phys = int(perm[p_cursor + j].item())
                    t0 = offset + j * page_size
                    cnt = min(page_size, ln - j * page_size)
                    if layout == "NHD":
                        kc[phys, :cnt] = k_cat[t0 : t0 + cnt]
                        vc[phys, :cnt] = v_cat[t0 : t0 + cnt]
                    else:
                        kc[phys, :, :cnt] = k_cat[t0 : t0 + cnt].transpose(0, 1)
                        vc[phys, :, :cnt] = v_cat[t0 : t0 + cnt].transpose(0, 1)
                offset += ln
                p_cursor += npg

            # Paged prefill (test both tuple & 5D cache)
            w_pp = fi_shim.BatchPrefillWithPagedKVCacheWrapper(ws, kv_layout=layout)
            w_pp.reset_workspace_buffer(ws)
            w_pp.plan(qo_indptr, paged_ip, perm, last_page_len, hq, hkv, d, page_size, causal=True)
            kv_arg = (kc, vc) if layout == "NHD" else torch.stack((kc, vc), dim=1)
            out_pp = w_pp.run(q_cat, kv_arg)
            e_pp = _max_err(out_pp, ref_ragged)
            assert e_pp < atol, f"paged prefill {layout} err={e_pp}"
            errs[f"paged_prefill_{layout}"] = e_pp

            # Paged decode with window_left + return_lse
            qd = torch.randn(2, hq, d, device=device, dtype=dtype)
            w_pd = fi_shim.BatchDecodeWithPagedKVCacheWrapper(ws, kv_layout=layout)
            w_pd.reset_workspace_buffer(ws)
            w_pd.plan(paged_ip, perm, last_page_len, hq, hkv, d, page_size, window_left=5)
            out_pd, lse_pd = w_pd.run(qd, kv_arg, return_lse=True)
            rd0, ld0 = _ref_attn_bhsd(
                qd[0:1].transpose(0, 1).unsqueeze(0),
                k_cat[:7].transpose(0, 1).unsqueeze(0),
                v_cat[:7].transpose(0, 1).unsqueeze(0),
                causal=True,
                window_left=5,
            )
            rd1, ld1 = _ref_attn_bhsd(
                qd[1:2].transpose(0, 1).unsqueeze(0),
                k_cat[7:].transpose(0, 1).unsqueeze(0),
                v_cat[7:].transpose(0, 1).unsqueeze(0),
                causal=True,
                window_left=5,
            )
            ref_pd = torch.cat([rd0.squeeze(0).squeeze(1).unsqueeze(0), rd1.squeeze(0).squeeze(1).unsqueeze(0)], dim=0)
            ref_ld = torch.cat([ld0.squeeze(-1), ld1.squeeze(-1)], dim=0) * _LOG2E
            e_pd = _max_err(out_pd, ref_pd)
            e_ld = _max_err(lse_pd, ref_ld)
            assert e_pd < atol and e_ld < (2e-2 if dtype == torch.float16 else 1e-4), f"paged decode {layout}: {e_pd}, {e_ld}"
            errs[f"paged_decode_{layout}"] = e_pd
        return errs

    run_check("flashinfer_batch_wrappers", test_fi_wrappers)

    # ------------------------------------------------------------------
    # 9. flashinfer: norm, rope, llama31_rope, activation, sampling, merge_state
    # ------------------------------------------------------------------
    def test_fi_ops() -> Dict[str, Any]:
        errs: Dict[str, Any] = {}
        # rmsnorm
        x = torch.randn(4, 128, device=device, dtype=dtype)
        w = torch.randn(128, device=device, dtype=dtype)
        eps = 1e-6
        y = fi_shim.rmsnorm(x, w, eps=eps)
        xf = x.cpu().float()
        ref_rms = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w.cpu().float()
        e_rms = _max_err(y, ref_rms)
        assert e_rms < atol, f"rmsnorm err={e_rms}"
        errs["rmsnorm"] = e_rms

        # fused_add_rmsnorm (in-place)
        xi = x.clone()
        res = torch.randn_like(x)
        res_ref = res.cpu().float() + xf
        ref_fadd = res_ref * torch.rsqrt(res_ref.pow(2).mean(-1, keepdim=True) + eps) * w.cpu().float()
        ret = fi_shim.fused_add_rmsnorm(xi, res, w, eps=eps)
        assert ret is None
        e_res = _max_err(res, res_ref)
        e_xi = _max_err(xi, ref_fadd)
        assert e_res < atol and e_xi < atol, f"fused_add_rmsnorm err res={e_res} xi={e_xi}"
        errs["fused_add_rmsnorm"] = max(e_res, e_xi)

        # apply_rope & apply_llama31_rope
        hq, hkv, d = 4, 2, 64
        indptr = torch.tensor([0, 5, 11], device=device, dtype=torch.int32)
        offsets = torch.tensor([2, 100], device=device, dtype=torch.int32)
        qr = torch.randn(11, hq, d, device=device, dtype=dtype)
        kr = torch.randn(11, hkv, d, device=device, dtype=dtype)
        for interleave in (False, True):
            qo, ko = fi_shim.apply_rope(qr, kr, indptr, offsets, interleave=interleave, rope_scale=1.0, rope_theta=1e4)
            pos = torch.cat([torch.arange(5) + 2, torch.arange(6) + 100]).float()
            inv = 1.0 / (1e4 ** (torch.arange(0, d // 2, dtype=torch.float32) / (d // 2)))
            freqs = torch.outer(pos, inv)
            ref_q = _ref_rope(qr, torch.cos(freqs), torch.sin(freqs), interleave)
            ref_k = _ref_rope(kr, torch.cos(freqs), torch.sin(freqs), interleave)
            er = max(_max_err(qo, ref_q), _max_err(ko, ref_k))
            assert er < atol, f"apply_rope interleave={interleave} err={er}"
            errs[f"apply_rope_{interleave}"] = er

        q31, k31 = fi_shim.apply_llama31_rope(qr, kr, indptr, offsets, interleave=False, rope_scale=8.0, rope_theta=5e5)
        assert q31.shape == qr.shape and k31.shape == kr.shape and torch.isfinite(q31).all() and torch.isfinite(k31).all()
        # Verify exact llama31 formula on CPU
        inv31 = 1.0 / (5e5 ** (torch.arange(0, d // 2, dtype=torch.float32) / (d // 2)))
        wavelen = (2.0 * math.pi) / inv31
        low_wl, high_wl = 8192.0 / 1.0, 8192.0 / 4.0
        inv31_scaled = inv31 / 8.0
        smooth = (8192.0 / wavelen - 1.0) / 3.0
        inv31 = torch.where(wavelen < high_wl, inv31, (1.0 - smooth) * inv31_scaled + smooth * inv31)
        inv31 = torch.where(wavelen > low_wl, inv31_scaled, inv31)
        f31 = torch.outer(torch.cat([torch.arange(5) + 2, torch.arange(6) + 100]).float(), inv31)
        e31 = _max_err(q31, _ref_rope(qr, torch.cos(f31), torch.sin(f31), False))
        assert e31 < atol, f"apply_llama31_rope err={e31}"
        errs["apply_llama31_rope"] = e31

        # silu_and_mul & gelu_and_mul
        act_in = torch.randn(4, 128, device=device, dtype=dtype)
        s_out = fi_shim.silu_and_mul(act_in)
        g_out = fi_shim.gelu_and_mul(act_in)
        af = act_in.cpu().float()
        e_silu = _max_err(s_out, F.silu(af[..., :64]) * af[..., 64:])
        e_gelu = _max_err(g_out, F.gelu(af[..., :64], approximate="tanh") * af[..., 64:])
        assert e_silu < atol and e_gelu < atol, f"act err silu={e_silu} gelu={e_gelu}"
        errs["silu_and_mul"] = e_silu
        errs["gelu_and_mul"] = e_gelu

        # Sampling support checks
        probs = torch.tensor(
            [
                [0.50, 0.30, 0.15, 0.04, 0.01],
                [0.02, 0.60, 0.25, 0.10, 0.03],
            ],
            device=device,
            dtype=torch.float32,
        )
        # top_p=0.75 keeps {0,1} for row0 and {1,2} for row1
        for _ in range(20):
            sp = fi_shim.top_p_sampling_from_probs(probs, 0.75)
            assert sp.shape == (2,)
            assert int(sp[0].item()) in (0, 1)
            assert int(sp[1].item()) in (1, 2)
        # top_k=2, top_p=0.95 with top_k_first and joint
        for order in ("top_k_first", "joint"):
            skp = fi_shim.top_k_top_p_sampling_from_probs(
                probs, torch.tensor([1, 2], device=device), torch.tensor([0.9, 0.9], device=device), filter_apply_order=order
            )
            assert int(skp[0].item()) == 0
            assert int(skp[1].item()) in (1, 2)
        # 1D input check
        s1d = fi_shim.top_p_sampling_from_probs(probs[0], 0.4)
        assert s1d.dim() == 0 and int(s1d.item()) == 0
        errs["sampling_ok"] = True

        # merge_state online LSE merge equivalence to full attention
        sq, sk1, sk2, hq, hkv, d = 6, 13, 19, 8, 2, 64
        qm = torch.randn(sq, hq, d, device=device, dtype=dtype)
        km = torch.randn(sk1 + sk2, hkv, d, device=device, dtype=dtype)
        vm = torch.randn(sk1 + sk2, hkv, d, device=device, dtype=dtype)
        va, sa = fi_shim.single_prefill_with_kv_cache(qm, km[:sk1], vm[:sk1], causal=False, return_lse=True)
        vb, sb = fi_shim.single_prefill_with_kv_cache(qm, km[sk1:], vm[sk1:], causal=False, return_lse=True)
        v_merged, s_merged = fi_shim.merge_state(va, sa, vb, sb)
        v_full, s_full = fi_shim.single_prefill_with_kv_cache(qm, km, vm, causal=False, return_lse=True)
        e_mv = _max_err(v_merged, v_full)
        e_ms = _max_err(s_merged, s_full)
        assert e_mv < atol and e_ms < (2e-2 if dtype == torch.float16 else 1e-4), f"merge_state v={e_mv} s={e_ms}"
        # -inf guard check
        v_inf, s_inf = fi_shim.merge_state(
            va, torch.full_like(sa, float("-inf")), vb, torch.full_like(sb, float("-inf"))
        )
        assert torch.isfinite(v_inf).all() and torch.isneginf(s_inf).all()
        errs["merge_state_v"] = e_mv
        errs["merge_state_s"] = e_ms
        return errs

    run_check("flashinfer_norm_rope_act_sample_merge", test_fi_ops)

    # ------------------------------------------------------------------
    # 10. Latency benchmarks (paged decode & prefill)
    # ------------------------------------------------------------------
    def bench_paged_ops() -> Dict[str, Any]:
        bsz_d, hq, hkv, d, page_size, seq_len = 8, 32, 8, 128, 16, 1024
        pages_per_seq = seq_len // page_size
        total_pages = bsz_d * pages_per_seq
        kc = torch.randn(total_pages, page_size, hkv, d, device=device, dtype=dtype)
        vc = torch.randn(total_pages, page_size, hkv, d, device=device, dtype=dtype)
        indptr_d = torch.arange(0, (bsz_d + 1) * pages_per_seq, pages_per_seq, device=device, dtype=torch.int32)
        indices_d = torch.arange(total_pages, device=device, dtype=torch.int32)
        last_len_d = torch.full((bsz_d,), page_size, device=device, dtype=torch.int32)
        qd = torch.randn(bsz_d, hq, d, device=device, dtype=dtype)

        ws = torch.empty(1024 * 1024, device=device, dtype=torch.uint8)
        w_dec = fi_shim.BatchDecodeWithPagedKVCacheWrapper(ws, kv_layout="NHD")
        w_dec.plan(indptr_d, indices_d, last_len_d, hq, hkv, d, page_size)
        fi_decode_ms = _bench_ms(lambda: w_dec.run(qd, (kc, vc)), device)

        # Paged prefill benchmark (B=2, Sq=256, kv_len=512)
        bsz_p, sq_p, kv_p = 2, 256, 512
        pages_p = kv_p // page_size
        indptr_p = torch.arange(0, (bsz_p + 1) * pages_p, pages_p, device=device, dtype=torch.int32)
        indices_p = torch.arange(bsz_p * pages_p, device=device, dtype=torch.int32)
        last_len_p = torch.full((bsz_p,), page_size, device=device, dtype=torch.int32)
        qo_ip_p = torch.arange(0, (bsz_p + 1) * sq_p, sq_p, device=device, dtype=torch.int32)
        qp = torch.randn(bsz_p * sq_p, hq, d, device=device, dtype=dtype)
        w_pre = fi_shim.BatchPrefillWithPagedKVCacheWrapper(ws, kv_layout="NHD")
        w_pre.plan(qo_ip_p, indptr_p, indices_p, last_len_p, hq, hkv, d, page_size, causal=True)
        fi_prefill_ms = _bench_ms(lambda: w_pre.run(qp, (kc, vc)), device)

        # flash_attn_with_kvcache paged decode benchmark
        bt = indices_d.view(bsz_d, pages_per_seq)
        q_fa = qd.unsqueeze(1)
        k_new = torch.randn(bsz_d, 1, hkv, d, device=device, dtype=dtype)
        v_new = torch.randn(bsz_d, 1, hkv, d, device=device, dtype=dtype)
        seqlens_fa = torch.full((bsz_d,), seq_len - 1, device=device, dtype=torch.int32)
        fa_paged_ms = _bench_ms(
            lambda: fa_shim.flash_attn_with_kvcache(
                q_fa, kc, vc, k=k_new, v=v_new, cache_seqlens=seqlens_fa, block_table=bt, causal=True
            ),
            device,
        )

        bench = {
            "fi_paged_decode_b8_s1024_ms": round(fi_decode_ms, 3),
            "fi_paged_prefill_b2_q256_kv512_ms": round(fi_prefill_ms, 3),
            "fa_kvcache_paged_decode_b8_s1024_ms": round(fa_paged_ms, 3),
        }
        metrics.update(bench)
        return bench

    run_check("benchmarks_paged_decode_and_prefill", bench_paged_ops)

    passed = sum(1 for c in checks if c["passed"])
    total = len(checks)
    status = "pass" if passed == total else "fail"
    report = {
        "suite": "flash_infer_xformers",
        "status": status,
        "passed": passed,
        "total": total,
        "checks": checks,
        "metrics": metrics,
    }

    if args.json:
        out_path = pathlib.Path(args.json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps({"suite": report["suite"], "status": status, "passed": passed, "total": total, "metrics": metrics}))
    for c in checks:
        mark = "PASS" if c["passed"] else "FAIL"
        extra = "" if c["passed"] else f" -> {c.get('error')}"
        print(f"  [{mark}] {c['name']}{extra}")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
