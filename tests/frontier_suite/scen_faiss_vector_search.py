"""Frontier GPU Vector Search & COLMAP Feature Matching Suite on Intel Arc A770.

Runs 100% unmodified NVIDIA `'cuda'` PyTorch via `cuda-a770-python` (zero `xpu` or
`cuda_a770` imports inside workload logic):

  1. FAISS-Style Large-Scale GPU Vector Search (500,000 x 128-dim = 256 MB FP32 DB):
     - Exact Batched FlatL2 Top-K Search (1,024 simultaneous queries, FP32 & FP16 GEMM)
       -> Verifies Recall@10 = 100.0% vs exact CPU ground truth on sampled queries
       -> Reports QPS, effective DRAM GB/s, and GFLOP/s
     - GPU IVF-256 Inverted-File Search (k-means trained on GPU, CSR inverted lists,
       batched nprobe scan across 1,024 queries)
       -> Reports QPS, speedup vs FlatL2, and Recall@10 vs exact CPU ground truth

  2. COLMAP-Style GPU Descriptor Mutual Nearest-Neighbor Ratio-Test Matching:
     - 16,384 x 16,384 128-dim L2-normalized descriptors (268.44M pairs) via FP16 GEMM
       + Lowe's 0.8 ratio test + mutual nearest-neighbor consistency check on `'cuda'`
     - Verifies match overlap (Jaccard / agreement >= 99.5%) vs CPU exact reference
     - Reports pairs/sec (Gpairs/s) and end-to-end matching latency
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

DEFAULT_RESULTS_DIR = Path(os.environ.get("CUDA_A770_TESTBED", str(Path(__file__).resolve().parents[2] / ".testbed"))) / "results" / "frontier_3dgs_faiss"
DEFAULT_JSON_OUT = DEFAULT_RESULTS_DIR / "scen_faiss_vector_search.json"


def _sync() -> None:
    torch.cuda.synchronize()


def _build_clustered_database(
    num_db: int,
    num_queries: int,
    dim: int,
    num_clusters: int,
    device: torch.device,
    seed: int = 20261230,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate realistic clustered vectors on GPU (zero host memory bloat)."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    centroids_cpu = torch.randn(num_clusters, dim, generator=gen, dtype=torch.float32)
    centroids_cpu = torch.nn.functional.normalize(centroids_cpu, dim=1) * 4.5
    centroids = centroids_cpu.to(device)

    assign_cpu = torch.randint(0, num_clusters, (num_db,), generator=gen)
    assign = assign_cpu.to(device)
    noise = torch.randn(num_db, dim, device=device, dtype=torch.float32) * 0.45
    xb = centroids[assign] + noise

    q_assign = torch.randint(0, num_clusters, (num_queries,), generator=gen).to(device)
    # Mix near-DB queries (realistic retrieval) and cluster-perturbed queries
    q_noise = torch.randn(num_queries, dim, device=device, dtype=torch.float32) * 0.45
    xq = centroids[q_assign] + q_noise
    return xb, xq, centroids


def _flat_l2_batched(
    xb: torch.Tensor,
    half_x_norm2: torch.Tensor,
    xq: torch.Tensor,
    k: int = 10,
    chunk_size: int = 512,
    use_fp16_gemm: bool = False,
    xb_t_fp16: torch.Tensor | None = None,
    half_x_norm2_fp16: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched exact/FP16 FlatL2 Top-K search using FAISS identity argmax(q.x - 0.5*||x||^2)."""
    q_n = xq.shape[0]
    out_d = torch.empty((q_n, k), device=xb.device, dtype=torch.float32)
    out_i = torch.empty((q_n, k), device=xb.device, dtype=torch.int64)
    xb_t = xb_t_fp16 if use_fp16_gemm else xb.t()
    hx2 = (half_x_norm2_fp16 if half_x_norm2_fp16 is not None else half_x_norm2).unsqueeze(0)

    for s in range(0, q_n, chunk_size):
        e = min(q_n, s + chunk_size)
        qc = xq[s:e]
        q_norm2 = (qc * qc).sum(dim=1, keepdim=True)
        if use_fp16_gemm:
            scores = torch.matmul(qc.half(), xb_t).float() - half_x_norm2.unsqueeze(0)
        else:
            scores = torch.matmul(qc, xb_t) - hx2
        # 2-stage reduction over width 500K avoids slow monolithic radix topk on full 500K row
        n_db = scores.shape[1]
        tile = 10_000
        if n_db > tile * 2 and n_db % tile == 0:
            nt = n_db // tile
            s_view = scores.view(e - s, nt, tile)
            t_vals, t_idx = torch.topk(s_view, k=k, dim=2, largest=True, sorted=False)
            offsets = (torch.arange(nt, device=xb.device, dtype=torch.int64) * tile).view(1, nt, 1)
            flat_vals = t_vals.reshape(e - s, nt * k)
            flat_idx = (t_idx + offsets).reshape(e - s, nt * k)
            vals, pos = torch.topk(flat_vals, k=k, dim=1, largest=True, sorted=True)
            idxs = torch.gather(flat_idx, 1, pos)
        else:
            vals, idxs = torch.topk(scores, k=k, dim=1, largest=True, sorted=True)
        out_d[s:e] = (q_norm2 - 2.0 * vals.float()).clamp_(min=0.0)
        out_i[s:e] = idxs
    return out_d, out_i


def _compute_recall_at_k(gpu_idx: torch.Tensor, cpu_idx: torch.Tensor) -> float:
    """Fraction of exact CPU top-K neighbors recovered by GPU top-K."""
    hits = 0
    q_n, k = cpu_idx.shape
    g = gpu_idx.cpu().tolist()
    c = cpu_idx.cpu().tolist()
    for i in range(q_n):
        hits += len(set(g[i]).intersection(c[i]))
    return 100.0 * float(hits) / float(q_n * k)


def _gpu_kmeans_ivf(
    xb: torch.Tensor,
    num_lists: int = 256,
    iters: int = 12,
    sample_n: int = 65536,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
    """Train IVF centroids via batched GPU k-means and build contiguous sorted CSR inverted lists."""
    n, d = xb.shape
    device = xb.device
    sample_idx = torch.linspace(0, n - 1, sample_n, device=device).long()
    xs = xb.index_select(0, sample_idx)
    init_idx = torch.linspace(0, sample_n - 1, num_lists, device=device).long()
    centroids = xs.index_select(0, init_idx).clone()

    for _ in range(iters):
        c_norm2 = (centroids * centroids).sum(dim=1)
        x_norm2 = (xs * xs).sum(dim=1, keepdim=True)
        d2 = x_norm2 + c_norm2.unsqueeze(0) - 2.0 * torch.matmul(xs, centroids.t())
        assign = d2.argmin(dim=1)
        new_c = torch.zeros_like(centroids)
        counts = torch.bincount(assign, minlength=num_lists).float().clamp_(min=1.0).unsqueeze(1)
        new_c.index_add_(0, assign, xs)
        centroids = new_c / counts

    # Assign all N vectors in chunks
    c_norm2 = (centroids * centroids).sum(dim=1)
    all_assign = torch.empty((n,), device=device, dtype=torch.int64)
    chunk = 100000
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        xc = xb[s:e]
        xn2 = (xc * xc).sum(dim=1, keepdim=True)
        d2 = xn2 + c_norm2.unsqueeze(0) - 2.0 * torch.matmul(xc, centroids.t())
        all_assign[s:e] = d2.argmin(dim=1)

    order = torch.argsort(all_assign)
    sorted_labels = all_assign.index_select(0, order)
    list_counts = torch.bincount(sorted_labels, minlength=num_lists)
    offsets = torch.zeros((num_lists + 1,), device=device, dtype=torch.int64)
    offsets[1:] = torch.cumsum(list_counts, dim=0)
    off_cpu = offsets.cpu().tolist()

    xb_sorted_h = xb.index_select(0, order).half().contiguous()
    hx2_sorted_f = (0.5 * (xb_sorted_h.float() ** 2).sum(dim=1)).contiguous()
    return centroids, xb_sorted_h, hx2_sorted_f, order.contiguous(), offsets, off_cpu


def _ivf_search_batched(
    xb_sorted_h: torch.Tensor,
    hx2_sorted_h: torch.Tensor,
    orig_ids_sorted: torch.Tensor,
    off_cpu: list[int],
    centroids: torch.Tensor,
    c_half_n2: torch.Tensor,
    xq: torch.Tensor,
    nprobe: int = 1,
    k: int = 10,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-copy contiguous-slice GPU IVF search: sort queries by probe list, scan CSR slices."""
    q_n = xq.shape[0]
    device = xq.device
    num_lists = centroids.shape[0]
    coarse_scores = torch.matmul(xq, centroids.t()) - c_half_n2.unsqueeze(0)
    _, probe_lists = torch.topk(coarse_scores, k=nprobe, dim=1, largest=True, sorted=True)

    xq_h = xq.half().contiguous()
    # Flat (q_n * nprobe) probe pairs sorted by target list ID -> contiguous query batches
    if nprobe == 1:
        flat_lids = probe_lists[:, 0]
        q_order = torch.argsort(flat_lids)
        lids_sorted = flat_lids.index_select(0, q_order)
        q_sorted_h = xq_h.index_select(0, q_order)
        q_counts = torch.bincount(lids_sorted, minlength=num_lists)
        q_offs = torch.zeros((num_lists + 1,), device=device, dtype=torch.int64)
        q_offs[1:] = torch.cumsum(q_counts, dim=0)
        q_off_cpu = q_offs.cpu().tolist()

        out_s_sorted = torch.empty((q_n, k), device=device, dtype=torch.float16)
        out_i_sorted = torch.empty((q_n, k), device=device, dtype=torch.int64)

        for lid in range(num_lists):
            qs, qe = q_off_cpu[lid], q_off_cpu[lid + 1]
            if qe <= qs:
                continue
            b0, b1 = off_cpu[lid], off_cpu[lid + 1]
            if b1 <= b0:
                continue
            scores = torch.matmul(q_sorted_h[qs:qe], xb_sorted_h[b0:b1].t()) - hx2_sorted_h[b0:b1].unsqueeze(0)
            lk = min(k, b1 - b0)
            vals, rel = torch.topk(scores, k=lk, dim=1, largest=True, sorted=True)
            out_s_sorted[qs:qe, :lk] = vals
            out_i_sorted[qs:qe, :lk] = orig_ids_sorted[b0:b1][rel]
            if lk < k:
                out_s_sorted[qs:qe, lk:] = -1e4
                out_i_sorted[qs:qe, lk:] = 0

        best_s = torch.empty_like(out_s_sorted)
        best_i = torch.empty_like(out_i_sorted)
        best_s.index_copy_(0, q_order, out_s_sorted)
        best_i.index_copy_(0, q_order, out_i_sorted)
    else:
        # Multi-probe vectorized merge over sorted (query, probe_list) pairs
        pair_lids = probe_lists.reshape(-1)
        pair_qids = torch.arange(q_n, device=device, dtype=torch.int64).unsqueeze(1).expand(q_n, nprobe).reshape(-1)
        p_order = torch.argsort(pair_lids)
        lids_sorted = pair_lids.index_select(0, p_order)
        qids_sorted = pair_qids.index_select(0, p_order)
        q_sorted_h = xq_h.index_select(0, qids_sorted)
        q_counts = torch.bincount(lids_sorted, minlength=num_lists)
        q_offs = torch.zeros((num_lists + 1,), device=device, dtype=torch.int64)
        q_offs[1:] = torch.cumsum(q_counts, dim=0)
        q_off_cpu = q_offs.cpu().tolist()

        total_p = q_n * nprobe
        cand_s_sorted = torch.full((total_p, k), -1e9, device=device, dtype=torch.float32)
        cand_i_sorted = torch.zeros((total_p, k), device=device, dtype=torch.int64)

        for lid in range(num_lists):
            qs, qe = q_off_cpu[lid], q_off_cpu[lid + 1]
            if qe <= qs:
                continue
            b0, b1 = off_cpu[lid], off_cpu[lid + 1]
            if b1 <= b0:
                continue
            scores = torch.matmul(q_sorted_h[qs:qe], xb_sorted_h[b0:b1].t()).float() - hx2_sorted_h[b0:b1].unsqueeze(0)
            lk = min(k, b1 - b0)
            vals, rel = torch.topk(scores, k=lk, dim=1, largest=True, sorted=False)
            cand_s_sorted[qs:qe, :lk] = vals
            cand_i_sorted[qs:qe, :lk] = orig_ids_sorted[b0:b1][rel]

        # Scatter back to [q_n, nprobe * k] and reduce once on GPU
        cand_s = torch.empty_like(cand_s_sorted)
        cand_i = torch.empty_like(cand_i_sorted)
        cand_s.index_copy_(0, p_order, cand_s_sorted)
        cand_i.index_copy_(0, p_order, cand_i_sorted)
        cand_s = cand_s.view(q_n, nprobe * k)
        cand_i = cand_i.view(q_n, nprobe * k)
        best_s, top_pos = torch.topk(cand_s, k=k, dim=1, largest=True, sorted=True)
        best_i = torch.gather(cand_i, 1, top_pos)

    q_norm2 = (xq * xq).sum(dim=1, keepdim=True)
    return (q_norm2 - 2.0 * best_s.float()).clamp_(min=0.0), best_i


def run_faiss_benchmark(device: torch.device) -> Dict[str, Any]:
    num_db = 500_000
    num_queries = 1_024
    dim = 128
    top_k = 10
    num_clusters = 256
    verify_q = 32  # exact CPU reference slice across all 500,000 vectors

    db_bytes_fp32 = num_db * dim * 4
    db_bytes_fp16 = num_db * dim * 2

    print(f"[1/2] FAISS-Style Vector Search: {num_db:,} x {dim} ({db_bytes_fp32 / (1024**2):.0f} MB FP32 DB), Q={num_queries}")
    xb, xq, _ = _build_clustered_database(num_db, num_queries, dim, num_clusters, device)
    half_x_norm2 = 0.5 * (xb * xb).sum(dim=1)
    half_x_norm2_fp16 = half_x_norm2.half()
    xb_t_fp16 = xb.half().t().contiguous()
    _sync()

    # Exact CPU ground truth on sampled queries (using torch float32 on CPU across all 500K vectors)
    sample_idx = torch.linspace(0, num_queries - 1, verify_q).long()
    xb_cpu = xb.cpu()
    xq_cpu_s = xq.cpu().index_select(0, sample_idx)
    x_norm2_cpu = (xb_cpu * xb_cpu).sum(dim=1)
    t_cpu0 = time.perf_counter()
    q_norm2_cpu = (xq_cpu_s * xq_cpu_s).sum(dim=1, keepdim=True)
    d2_cpu = q_norm2_cpu + x_norm2_cpu.unsqueeze(0) - 2.0 * torch.matmul(xq_cpu_s, xb_cpu.t())
    _, cpu_gt_idx = torch.topk(d2_cpu, k=top_k, dim=1, largest=False, sorted=True)
    cpu_gt_ms = (time.perf_counter() - t_cpu0) * 1000.0

    # --- A. Exact FP32 FlatL2 Batched Search ---
    for _ in range(2):
        _flat_l2_batched(xb, half_x_norm2, xq, k=top_k, chunk_size=512, use_fp16_gemm=False)
    _sync()
    iters_fp32 = 10
    t0 = time.perf_counter()
    for _ in range(iters_fp32):
        _, fp32_idx = _flat_l2_batched(xb, half_x_norm2, xq, k=top_k, chunk_size=512, use_fp16_gemm=False)
    _sync()
    fp32_ms = (time.perf_counter() - t0) * 1000.0 / iters_fp32
    fp32_recall = _compute_recall_at_k(fp32_idx.index_select(0, sample_idx.to(device)), cpu_gt_idx)
    fp32_qps = num_queries / (fp32_ms / 1000.0)
    chunks = (num_queries + 511) // 512
    actual_bytes_fp32 = chunks * db_bytes_fp32 + (num_queries * num_db * 4 * 2) + num_queries * dim * 4
    fp32_eff_gbs = (actual_bytes_fp32 / (1024**3)) / (fp32_ms / 1000.0)
    fp32_tflops = (2.0 * num_queries * num_db * dim / 1e12) / (fp32_ms / 1000.0)

    # --- B. FP16-GEMM FlatL2 Batched Search ---
    for _ in range(2):
        _flat_l2_batched(
            xb, half_x_norm2, xq, k=top_k, chunk_size=512, use_fp16_gemm=True,
            xb_t_fp16=xb_t_fp16, half_x_norm2_fp16=half_x_norm2_fp16,
        )
    _sync()
    iters_fp16 = 15
    t0 = time.perf_counter()
    for _ in range(iters_fp16):
        _, fp16_idx = _flat_l2_batched(
            xb, half_x_norm2, xq, k=top_k, chunk_size=512, use_fp16_gemm=True,
            xb_t_fp16=xb_t_fp16, half_x_norm2_fp16=half_x_norm2_fp16,
        )
    _sync()
    fp16_ms = (time.perf_counter() - t0) * 1000.0 / iters_fp16
    fp16_recall = _compute_recall_at_k(fp16_idx.index_select(0, sample_idx.to(device)), cpu_gt_idx)
    fp16_qps = num_queries / (fp16_ms / 1000.0)
    actual_bytes_fp16 = chunks * db_bytes_fp16 + (num_queries * num_db * 2 * 2) + num_queries * dim * 2
    fp16_eff_gbs = (actual_bytes_fp16 / (1024**3)) / (fp16_ms / 1000.0)
    fp16_tflops = (2.0 * num_queries * num_db * dim / 1e12) / (fp16_ms / 1000.0)

    # --- C. IVF-256 Batched Search (nprobe=2, zero-copy CSR slices) ---
    t_build0 = time.perf_counter()
    centroids, xb_sorted_h, hx2_sorted_h, ivf_ids, _, off_cpu = _gpu_kmeans_ivf(xb, num_lists=num_clusters, iters=12)
    _sync()
    ivf_build_s = time.perf_counter() - t_build0
    c_half_n2 = 0.5 * (centroids * centroids).sum(dim=1)

    nprobe = 2
    _ivf_search_batched(xb_sorted_h, hx2_sorted_h, ivf_ids, off_cpu, centroids, c_half_n2, xq, nprobe=nprobe, k=top_k)
    _sync()
    iters_ivf = 15
    t0 = time.perf_counter()
    for _ in range(iters_ivf):
        _, ivf_idx = _ivf_search_batched(
            xb_sorted_h, hx2_sorted_h, ivf_ids, off_cpu, centroids, c_half_n2, xq, nprobe=nprobe, k=top_k
        )
    _sync()
    ivf_ms = (time.perf_counter() - t0) * 1000.0 / iters_ivf
    ivf_recall = _compute_recall_at_k(ivf_idx.index_select(0, sample_idx.to(device)), cpu_gt_idx)
    ivf_qps = num_queries / (ivf_ms / 1000.0)
    ivf_speedup = fp32_ms / ivf_ms

    # Cleanup large tensors before COLMAP test
    del xb, xb_t_fp16, xb_sorted_h, hx2_sorted_h, ivf_ids, half_x_norm2, half_x_norm2_fp16, xb_cpu
    torch.cuda.empty_cache()

    passed = (fp32_recall >= 100.0) and (fp16_recall >= 99.5) and (ivf_recall >= 95.0)
    print(f"  FlatL2 FP32: {fp32_ms:7.2f} ms | {fp32_qps:9.1f} QPS | {fp32_eff_gbs:6.1f} GB/s | {fp32_tflops:5.2f} TFLOP/s | Recall@10={fp32_recall:.2f}%")
    print(f"  FlatL2 FP16: {fp16_ms:7.2f} ms | {fp16_qps:9.1f} QPS | {fp16_eff_gbs:6.1f} GB/s | {fp16_tflops:5.2f} TFLOP/s | Recall@10={fp16_recall:.2f}%")
    print(f"  IVF-256 np={nprobe}: {ivf_ms:6.2f} ms | {ivf_qps:9.1f} QPS | {ivf_speedup:5.2f}x vs FP32 | Recall@10={ivf_recall:.2f}% (build={ivf_build_s:.2f}s)")

    return {
        "status": "PASS" if passed else "FAIL",
        "num_db": num_db,
        "dim": dim,
        "num_queries": num_queries,
        "top_k": top_k,
        "db_size_mb_fp32": round(db_bytes_fp32 / (1024**2), 2),
        "cpu_gt_ms_sampled": round(cpu_gt_ms, 2),
        "verify_queries": verify_q,
        "flat_l2_fp32": {
            "batch_ms": round(fp32_ms, 3),
            "qps": round(fp32_qps, 1),
            "effective_gb_s": round(fp32_eff_gbs, 2),
            "tflops": round(fp32_tflops, 3),
            "recall_at_10_pct": round(fp32_recall, 3),
        },
        "flat_l2_fp16_gemm": {
            "batch_ms": round(fp16_ms, 3),
            "qps": round(fp16_qps, 1),
            "effective_gb_s": round(fp16_eff_gbs, 2),
            "tflops": round(fp16_tflops, 3),
            "recall_at_10_pct": round(fp16_recall, 3),
        },
        "ivf_256": {
            "nprobe": nprobe,
            "build_s": round(ivf_build_s, 3),
            "batch_ms": round(ivf_ms, 3),
            "qps": round(ivf_qps, 1),
            "speedup_vs_flat_fp32": round(ivf_speedup, 2),
            "recall_at_10_pct": round(ivf_recall, 3),
        },
    }


def _colmap_match_gpu(desc_a_h: torch.Tensor, desc_b_h: torch.Tensor, ratio: float = 0.8) -> tuple[torch.Tensor, torch.Tensor]:
    """COLMAP-style FP16 GEMM + Lowe's ratio test + mutual consistency on CUDA."""
    sim = torch.matmul(desc_a_h, desc_b_h.t())  # [N_a, N_b] FP16
    # Top-2 highest cosine similarities per row (A -> B)
    top2_s, top2_i = torch.topk(sim, k=2, dim=1, largest=True, sorted=True)
    # Convert cosine sim of unit vectors to L2 distance: d = sqrt(max(0, 2 - 2*s))
    d1 = torch.sqrt((2.0 - 2.0 * top2_s[:, 0].float()).clamp_(min=0.0))
    d2 = torch.sqrt((2.0 - 2.0 * top2_s[:, 1].float()).clamp_(min=0.0))
    ratio_ok = d1 < (ratio * d2)
    b_match = top2_i[:, 0]

    # Mutual check (B -> A): argmax along dim=0
    a_best_for_b = sim.argmax(dim=0)
    arange_a = torch.arange(desc_a_h.shape[0], device=desc_a_h.device)
    mutual_ok = ratio_ok & (a_best_for_b[b_match] == arange_a)

    matched_a = arange_a[mutual_ok]
    matched_b = b_match[mutual_ok]
    return matched_a, matched_b


def run_colmap_benchmark(device: torch.device) -> Dict[str, Any]:
    n_desc = 16_384
    n_true = 4_096
    dim = 128
    ratio = 0.8
    total_pairs = n_desc * n_desc

    print(f"[2/2] COLMAP-Style Feature Matching: {n_desc:,} x {n_desc:,} x {dim}-dim ({total_pairs / 1e6:.2f}M pairs, ratio={ratio})")
    gen = torch.Generator(device="cpu").manual_seed(424242)
    desc_a_cpu = torch.nn.functional.normalize(torch.randn(n_desc, dim, generator=gen), dim=1)
    desc_b_cpu = torch.nn.functional.normalize(torch.randn(n_desc, dim, generator=gen), dim=1)
    # Inject 4,096 true correspondences with realistic descriptor noise + random permutation
    perm = torch.randperm(n_desc, generator=gen)
    true_b_idx = perm[:n_true]
    noise = torch.randn(n_true, dim, generator=gen) * 0.04
    desc_b_cpu[true_b_idx] = torch.nn.functional.normalize(desc_a_cpu[:n_true] + noise, dim=1)

    desc_a_h = desc_a_cpu.to(device).half().contiguous()
    desc_b_h = desc_b_cpu.to(device).half().contiguous()
    _sync()

    # Warmup
    for _ in range(3):
        _colmap_match_gpu(desc_a_h, desc_b_h, ratio=ratio)
    _sync()

    iters = 10
    t0 = time.perf_counter()
    for _ in range(iters):
        gpu_ma, gpu_mb = _colmap_match_gpu(desc_a_h, desc_b_h, ratio=ratio)
    _sync()
    match_ms = (time.perf_counter() - t0) * 1000.0 / iters
    gpairs_per_s = (total_pairs / 1e9) / (match_ms / 1000.0)
    pairs_per_s = total_pairs / (match_ms / 1000.0)

    # Exact CPU reference over all 16,384 x 16,384 descriptors (chunked for low RAM)
    t_cpu0 = time.perf_counter()
    sim_cpu = torch.matmul(desc_a_cpu, desc_b_cpu.t())
    top2_s, top2_i = torch.topk(sim_cpu, k=2, dim=1, largest=True, sorted=True)
    d1 = torch.sqrt((2.0 - 2.0 * top2_s[:, 0]).clamp_(min=0.0))
    d2 = torch.sqrt((2.0 - 2.0 * top2_s[:, 1]).clamp_(min=0.0))
    ratio_ok = d1 < (ratio * d2)
    b_match = top2_i[:, 0]
    a_best_for_b = sim_cpu.argmax(dim=0)
    arange_a = torch.arange(n_desc)
    mutual_ok = ratio_ok & (a_best_for_b[b_match] == arange_a)
    cpu_ma = arange_a[mutual_ok]
    cpu_mb = b_match[mutual_ok]
    cpu_ms = (time.perf_counter() - t_cpu0) * 1000.0

    gpu_pairs = set(zip(gpu_ma.cpu().tolist(), gpu_mb.cpu().tolist()))
    cpu_pairs = set(zip(cpu_ma.cpu().tolist(), cpu_mb.cpu().tolist()))
    inter = len(gpu_pairs & cpu_pairs)
    union = max(1, len(gpu_pairs | cpu_pairs))
    overlap_pct = 100.0 * float(inter) / float(union)

    true_set = set(zip(range(n_true), true_b_idx.tolist()))
    true_recovered = len(gpu_pairs & true_set)
    true_precision = 100.0 * float(true_recovered) / float(max(1, len(gpu_pairs)))

    passed = (overlap_pct >= 99.5) and (true_recovered >= int(0.99 * n_true))
    print(f"  GPU FP16 Match: {match_ms:6.2f} ms | {gpairs_per_s:6.2f} Gpairs/s ({pairs_per_s:,.0f} pairs/s)")
    print(f"  GPU vs CPU overlap: {overlap_pct:.4f}% ({inter}/{union}) | matches GPU={len(gpu_pairs)} CPU={len(cpu_pairs)} | CPU={cpu_ms:.0f} ms")
    print(f"  Injected ground-truth recovery: {true_recovered}/{n_true} (precision={true_precision:.2f}%)")

    return {
        "status": "PASS" if passed else "FAIL",
        "num_desc_a": n_desc,
        "num_desc_b": n_desc,
        "dim": dim,
        "lowe_ratio": ratio,
        "total_pairs": total_pairs,
        "gpu_match_ms": round(match_ms, 3),
        "gpairs_per_s": round(gpairs_per_s, 3),
        "pairs_per_s": int(round(pairs_per_s)),
        "cpu_ref_ms": round(cpu_ms, 1),
        "gpu_matches": len(gpu_pairs),
        "cpu_matches": len(cpu_pairs),
        "intersection_matches": inter,
        "union_matches": union,
        "overlap_pct": round(overlap_pct, 4),
        "injected_true_pairs": n_true,
        "true_pairs_recovered": true_recovered,
        "precision_pct": round(true_precision, 3),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="FAISS-style vector search & COLMAP matching on Intel Arc A770")
    parser.add_argument("--json", action="store_true", help="Emit JSON report to stdout")
    parser.add_argument("--out", type=Path, default=DEFAULT_JSON_OUT, help="JSON output file path")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("[FAIL] torch.cuda.is_available() is False", file=sys.stderr)
        return 1

    device = torch.device("cuda:0")
    dev_name = torch.cuda.get_device_name(0)
    torch.cuda.reset_peak_memory_stats()

    t_start = time.perf_counter()
    faiss_res = run_faiss_benchmark(device)
    colmap_res = run_colmap_benchmark(device)
    total_s = time.perf_counter() - t_start
    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024**2)

    all_pass = (faiss_res["status"] == "PASS") and (colmap_res["status"] == "PASS")
    report: Dict[str, Any] = {
        "suite": "scen_faiss_vector_search",
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "device": dev_name,
        "status": "PASS" if all_pass else "FAIL",
        "total_s": round(total_s, 3),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "faiss_vector_search": faiss_res,
        "colmap_feature_matching": colmap_res,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"=== scen_faiss_vector_search: {report['status']} ({total_s:.2f}s, peak VRAM {peak_vram_mb:.1f} MiB) ===")
        print(f"  JSON saved: {args.out}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
