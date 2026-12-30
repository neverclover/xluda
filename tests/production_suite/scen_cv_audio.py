"""Production Computer Vision, 1080p Kornia GPU Image Processing, Complex64 Audio DSP,
and Multimodal Whisper + CLIP Test Suite for cuda-a770.

Written in 100% unmodified NVIDIA `'cuda'` PyTorch (`device="cuda"`, `.cuda()`,
`torch.amp.autocast("cuda", ...)`, `torch.cuda.synchronize()`) and executed via
`cuda-a770-python tests\\production_suite\\scen_cv_audio.py`.

Workloads:
  1. Detection & Segmentation C++ Ops (`torchvision.ops` + `fasterrcnn_resnet50_fpn` 640x640 AMP eval & train)
  2. 1080p Differentiable GPU Vision Pipeline (`kornia` homography solve/warp, Canny, CLAHE, alignment `.backward()`)
  3. Complex64 GPU Audio DSP & Spectrogram Reconstruction (`torchaudio` + `torch.fft` + `stft`/`istft`, SNR >= 35 dB)
  4. Multimodal Whisper ASR (FP16 encoder + greedy/beam `.generate`) + CLIP ViT-B/32 InfoNCE contrastive `.backward()`
"""

from __future__ import annotations

import argparse
import ctypes
import datetime as dt
import gc
import json
import math
import os
import sys
import time
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn.functional as F

DEFAULT_RESULTS_DIR = Path(os.environ.get("CUDA_A770_TESTBED", str(Path(__file__).resolve().parents[2] / ".testbed"))) / "results" / "cv_audio_prod"
DEFAULT_JSON_OUT = DEFAULT_RESULTS_DIR / "scen_cv_audio.json"


@dataclass
class WorkloadResult:
    id: str
    title: str
    status: str  # "PASS" or "FAIL"
    duration_s: float
    detail: str
    metrics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["duration_s"] = round(float(self.duration_s), 3)
        return d


def _cuda_sync() -> None:
    torch.cuda.synchronize()


def _wait_for_commit_headroom(min_free_mib: float = 6200.0, max_wait_s: float = 120.0) -> None:
    """Wait briefly if concurrent multi-GB processes have momentarily exhausted Windows pagefile commit."""
    if sys.platform != "win32":
        return

    class _MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    deadline = time.perf_counter() + max_wait_s
    while time.perf_counter() < deadline:
        stat = _MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            avail_mib = stat.ullAvailPageFile / (1024.0 * 1024.0)
            if avail_mib >= min_free_mib:
                return
        gc.collect()
        time.sleep(3.0)


def run_workload_1_detection_ops() -> WorkloadResult:
    """1. Detection & Segmentation C++ Ops (`torchvision.models.detection` + `torchvision.ops`)."""
    t0 = time.perf_counter()
    import torchvision
    from torchvision.models.detection import fasterrcnn_resnet50_fpn
    from torchvision.ops import batched_nms, deform_conv2d, nms, roi_align

    torch.manual_seed(202601)

    # --- 1A. Direct C++ ops on 'cuda' tensors compared against CPU reference (< 1e-4) ---
    num_boxes = 128
    xy1 = torch.rand(num_boxes, 2, dtype=torch.float32) * 400.0
    wh = torch.rand(num_boxes, 2, dtype=torch.float32) * 120.0 + 12.0
    boxes_cpu = torch.cat([xy1, xy1 + wh], dim=1)
    # Strictly monotonic jittered scores avoid exact floating-point tie ambiguity between CPU & GPU sort
    perm = torch.randperm(num_boxes)
    scores_cpu = torch.linspace(0.99, 0.05, num_boxes, dtype=torch.float32)[perm]
    idxs_cpu = torch.randint(0, 4, (num_boxes,), dtype=torch.int64)

    keep_cpu = nms(boxes_cpu, scores_cpu, 0.5)
    keep_gpu = nms(boxes_cpu.cuda(), scores_cpu.cuda(), 0.5)
    assert keep_gpu.is_cuda, "nms output tensor is not on cuda"
    keep_gpu_cpu = keep_gpu.cpu()
    assert keep_cpu.shape == keep_gpu_cpu.shape, f"nms shape mismatch: {keep_cpu.shape} vs {keep_gpu_cpu.shape}"
    nms_max_err = float((keep_cpu - keep_gpu_cpu).abs().max().item())

    bkeep_cpu = batched_nms(boxes_cpu, scores_cpu, idxs_cpu, 0.5)
    bkeep_gpu = batched_nms(boxes_cpu.cuda(), scores_cpu.cuda(), idxs_cpu.cuda(), 0.5)
    assert bkeep_gpu.is_cuda, "batched_nms output tensor is not on cuda"
    bkeep_gpu_cpu = bkeep_gpu.cpu()
    assert bkeep_cpu.shape == bkeep_gpu_cpu.shape, (
        f"batched_nms shape mismatch: {bkeep_cpu.shape} vs {bkeep_gpu_cpu.shape}"
    )
    batched_nms_max_err = float((bkeep_cpu - bkeep_gpu_cpu).abs().max().item())

    # roi_align forward + backward vs CPU
    feat_cpu = torch.randn(4, 64, 80, 80, dtype=torch.float32, requires_grad=True)
    roi_batch_idx = torch.randint(0, 4, (32, 1), dtype=torch.float32)
    roi_xy1 = torch.rand(32, 2, dtype=torch.float32) * 180.0
    roi_xy2 = roi_xy1 + torch.rand(32, 2, dtype=torch.float32) * 100.0 + 16.0
    rois_cpu = torch.cat([roi_batch_idx, roi_xy1, roi_xy2], dim=1)

    ra_cpu = roi_align(feat_cpu, rois_cpu, output_size=(7, 7), spatial_scale=0.25, sampling_ratio=2, aligned=True)
    ra_cpu.sum().backward()
    ra_grad_cpu = feat_cpu.grad.detach().clone()

    feat_gpu = feat_cpu.detach().cuda().requires_grad_(True)
    ra_gpu = roi_align(
        feat_gpu, rois_cpu.cuda(), output_size=(7, 7), spatial_scale=0.25, sampling_ratio=2, aligned=True
    )
    ra_gpu.sum().backward()
    roi_align_max_err = float((ra_gpu.detach().cpu() - ra_cpu.detach()).abs().max().item())
    roi_align_grad_err = float((feat_gpu.grad.detach().cpu() - ra_grad_cpu).abs().max().item())

    # deform_conv2d forward + backward vs CPU
    d_in_cpu = torch.randn(4, 32, 32, 32, dtype=torch.float32, requires_grad=True)
    d_off_cpu = (torch.randn(4, 2 * 3 * 3, 32, 32, dtype=torch.float32) * 0.35).requires_grad_(True)
    d_msk_cpu = torch.sigmoid(torch.randn(4, 3 * 3, 32, 32, dtype=torch.float32)).requires_grad_(True)
    d_w_cpu = torch.randn(32, 32, 3, 3, dtype=torch.float32, requires_grad=True)
    d_b_cpu = torch.randn(32, dtype=torch.float32, requires_grad=True)

    dc_cpu = deform_conv2d(d_in_cpu, d_off_cpu, d_w_cpu, bias=d_b_cpu, stride=1, padding=1, mask=d_msk_cpu)
    dc_cpu.mean().backward()

    d_in_gpu = d_in_cpu.detach().cuda().requires_grad_(True)
    d_off_gpu = d_off_cpu.detach().cuda().requires_grad_(True)
    d_msk_gpu = d_msk_cpu.detach().cuda().requires_grad_(True)
    d_w_gpu = d_w_cpu.detach().cuda().requires_grad_(True)
    d_b_gpu = d_b_cpu.detach().cuda().requires_grad_(True)

    dc_gpu = deform_conv2d(d_in_gpu, d_off_gpu, d_w_gpu, bias=d_b_gpu, stride=1, padding=1, mask=d_msk_gpu)
    dc_gpu.mean().backward()
    deform_conv_max_err = float((dc_gpu.detach().cpu() - dc_cpu.detach()).abs().max().item())
    deform_conv_grad_err = float((d_in_gpu.grad.detach().cpu() - d_in_cpu.grad.detach()).abs().max().item())

    for op_name, err_val in [
        ("nms", nms_max_err),
        ("batched_nms", batched_nms_max_err),
        ("roi_align", roi_align_max_err),
        ("roi_align_grad", roi_align_grad_err),
        ("deform_conv2d", deform_conv_max_err),
        ("deform_conv2d_grad", deform_conv_grad_err),
    ]:
        assert err_val < 1e-4, f"{op_name} error {err_val:.3e} >= 1e-4 vs CPU reference"

    # --- 1B. Full Faster R-CNN ResNet50-FPN on batched 640x640 images with FP16 AMP ---
    batch_size = 4
    model = fasterrcnn_resnet50_fpn(
        weights=None,
        weights_backbone=None,
        min_size=640,
        max_size=640,
    ).to("cuda")

    # Structured 640x640 synthetic scenes with bright foreground objects
    images: List[torch.Tensor] = []
    targets: List[Dict[str, torch.Tensor]] = []
    for b in range(batch_size):
        canvas = torch.rand(3, 640, 640, device="cuda", dtype=torch.float32) * 0.15
        x0, y0 = 60 + 30 * b, 70 + 25 * b
        canvas[:, y0 : y0 + 160, x0 : x0 + 180] = 0.85
        canvas[0, 340:500, 320:520] = 0.92
        images.append(canvas)
        targets.append(
            {
                "boxes": torch.tensor(
                    [[float(x0), float(y0), float(x0 + 180), float(y0 + 160)], [320.0, 340.0, 520.0, 500.0]],
                    device="cuda",
                    dtype=torch.float32,
                ),
                "labels": torch.tensor([1, 4], device="cuda", dtype=torch.int64),
            }
        )

    # Eval benchmark under FP16 AMP
    model.eval()
    eval_warmup = 2
    eval_iters = 8
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        for _ in range(eval_warmup):
            preds = model(images)
        _cuda_sync()
        t_eval0 = time.perf_counter()
        for _ in range(eval_iters):
            preds = model(images)
        _cuda_sync()
        eval_elapsed = time.perf_counter() - t_eval0

    assert len(preds) == batch_size, f"Expected {batch_size} detection dicts, got {len(preds)}"
    for p in preds:
        assert torch.isfinite(p["boxes"]).all().item(), "NaN/Inf in Faster R-CNN boxes"
        assert torch.isfinite(p["scores"]).all().item(), "NaN/Inf in Faster R-CNN scores"
    eval_fps = (batch_size * eval_iters) / eval_elapsed

    # Training forward + loss + backward + AdamW step under FP16 AMP (batched 2x 640x640)
    train_batch = 2
    train_images = images[:train_batch]
    train_targets = targets[:train_batch]
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda")
    train_warmup = 1
    train_iters = 4
    train_losses: List[float] = []

    def _train_step() -> Dict[str, float]:
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            loss_dict = model(train_images, train_targets)
            total_loss = sum(loss_dict.values())
        scaler.scale(total_loss).backward()
        scaler.step(optimizer)
        scaler.update()
        return {k: float(v.detach().item()) for k, v in loss_dict.items()} | {
            "total": float(total_loss.detach().item())
        }

    for _ in range(train_warmup):
        _train_step()
    _cuda_sync()
    t_train0 = time.perf_counter()
    last_loss_breakdown: Dict[str, float] = {}
    for _ in range(train_iters):
        last_loss_breakdown = _train_step()
        train_losses.append(last_loss_breakdown["total"])
    _cuda_sync()
    train_elapsed = time.perf_counter() - t_train0
    train_fps = (train_batch * train_iters) / train_elapsed

    assert all(math.isfinite(v) for v in train_losses), f"Non-finite Faster R-CNN losses: {train_losses}"
    grad_norms = [float(p.grad.detach().float().norm().item()) for p in model.parameters() if p.grad is not None]
    assert len(grad_norms) > 0 and all(math.isfinite(g) for g in grad_norms), "Invalid gradients in Faster R-CNN"

    del model, optimizer, images, targets
    gc.collect()
    torch.cuda.empty_cache()

    dur = time.perf_counter() - t0
    metrics = {
        "torchvision_version": torchvision.__version__,
        "nms_kept": int(keep_gpu_cpu.numel()),
        "nms_max_err": nms_max_err,
        "batched_nms_kept": int(bkeep_gpu_cpu.numel()),
        "batched_nms_max_err": batched_nms_max_err,
        "roi_align_max_err": round(roi_align_max_err, 8),
        "roi_align_grad_max_err": round(roi_align_grad_err, 8),
        "deform_conv2d_max_err": round(deform_conv_max_err, 8),
        "deform_conv2d_grad_max_err": round(deform_conv_grad_err, 8),
        "fasterrcnn_batch_shape": [batch_size, 3, 640, 640],
        "fasterrcnn_eval_fps": round(eval_fps, 2),
        "fasterrcnn_train_fps": round(train_fps, 2),
        "fasterrcnn_train_loss_initial": round(train_losses[0], 4),
        "fasterrcnn_train_loss_final": round(train_losses[-1], 4),
        "fasterrcnn_loss_components": {k: round(v, 4) for k, v in last_loss_breakdown.items()},
    }
    detail = (
        f"nms/batched_nms err=0, roi_align={roi_align_max_err:.2e}, deform_conv2d={deform_conv_max_err:.2e}; "
        f"FasterRCNN 640x640 FP16 eval={eval_fps:.2f} FPS, train={train_fps:.2f} FPS (loss={train_losses[-1]:.3f})"
    )
    return WorkloadResult(
        id="torchvision_detection_ops",
        title="Detection & Segmentation C++ Ops + Faster R-CNN ResNet50-FPN (640x640 FP16 AMP)",
        status="PASS",
        duration_s=dur,
        detail=detail,
        metrics=metrics,
    )


def run_workload_2_kornia_1080p(results_dir: Path) -> WorkloadResult:
    """2. 1080p Differentiable GPU Vision Pipeline (`kornia`)."""
    t0 = time.perf_counter()
    import kornia
    from kornia.enhance import equalize_clahe
    from kornia.filters import canny
    from kornia.geometry.transform import get_perspective_transform, warp_perspective

    batch_size, channels, height, width = 4, 3, 1080, 1920
    yy = torch.linspace(0.0, 1.0, height, dtype=torch.float32).view(1, 1, height, 1)
    xx = torch.linspace(0.0, 1.0, width, dtype=torch.float32).view(1, 1, 1, width)

    # Rich smooth multi-frequency + geometric 1080p test scenes across 4 batch frames
    frames_cpu: List[torch.Tensor] = []
    for b in range(batch_size):
        freq_x = 10.0 + 2.0 * b
        freq_y = 8.0 + 1.5 * b
        r = 0.50 + 0.35 * torch.sin(freq_x * xx + 0.4 * b) * torch.cos(freq_y * yy)
        g = 0.45 + 0.35 * torch.cos((freq_x * 0.8) * xx - (freq_y * 1.1) * yy)
        bl = 0.50 + 0.30 * torch.sin(6.0 * ((xx - 0.5) ** 2 + (yy - 0.5) ** 2) * math.pi)
        rgb = torch.cat([r, g, bl], dim=1)  # [1, 3, 1080, 1920]
        frames_cpu.append(rgb.clamp(0.02, 0.98))
    imgs_cpu = torch.cat(frames_cpu, dim=0).contiguous()  # [4, 3, 1080, 1920]

    src_cpu = torch.tensor(
        [[[0.0, 0.0], [width - 1.0, 0.0], [width - 1.0, height - 1.0], [0.0, height - 1.0]]],
        dtype=torch.float32,
    ).repeat(batch_size, 1, 1)
    offsets_cpu = torch.tensor(
        [
            [[14.0, 10.0], [-18.0, 12.0], [-12.0, -16.0], [16.0, -10.0]],
            [[10.0, 15.0], [-14.0, 8.0], [-16.0, -12.0], [12.0, -14.0]],
            [[18.0, 6.0], [-12.0, 14.0], [-10.0, -18.0], [15.0, -8.0]],
            [[8.0, 12.0], [-16.0, 10.0], [-14.0, -10.0], [10.0, -12.0]],
        ],
        dtype=torch.float32,
    )
    dst_cpu = src_cpu + offsets_cpu

    imgs_gpu = imgs_cpu.cuda()
    src_gpu = src_cpu.cuda()
    dst_gpu = dst_cpu.cuda()

    # --- 2A. Verify all 4 Kornia 1080p ops on 'cuda' against CPU Kornia (< 1e-3) ---
    M_gpu = get_perspective_transform(src_gpu, dst_gpu)
    warped_gpu = warp_perspective(imgs_gpu, M_gpu, dsize=(height, width), align_corners=True)
    canny_mag_gpu, canny_edges_gpu = canny(imgs_gpu)
    clahe_gpu = equalize_clahe(imgs_gpu)
    _cuda_sync()

    M_cpu = get_perspective_transform(src_cpu, dst_cpu)
    warped_cpu = warp_perspective(imgs_cpu, M_cpu, dsize=(height, width), align_corners=True)
    # Compute CPU reference frame-by-frame across all 4 1080p frames to bound peak CPU unfold commit charge
    canny_mag_list: List[torch.Tensor] = []
    canny_edges_list: List[torch.Tensor] = []
    clahe_list: List[torch.Tensor] = []
    for b_idx in range(batch_size):
        cm_i, ce_i = canny(imgs_cpu[b_idx : b_idx + 1])
        canny_mag_list.append(cm_i)
        canny_edges_list.append(ce_i)
        clahe_list.append(equalize_clahe(imgs_cpu[b_idx : b_idx + 1]))
    canny_mag_cpu = torch.cat(canny_mag_list, dim=0)
    canny_edges_cpu = torch.cat(canny_edges_list, dim=0)
    clahe_cpu = torch.cat(clahe_list, dim=0)
    del canny_mag_list, canny_edges_list, clahe_list

    homography_err = float((M_gpu.cpu() - M_cpu).abs().max().item())
    warp_err = float((warped_gpu.cpu() - warped_cpu).abs().max().item())
    canny_mag_err = float((canny_mag_gpu.cpu() - canny_mag_cpu).abs().max().item())
    canny_edge_err = float((canny_edges_gpu.cpu() - canny_edges_cpu).abs().max().item())
    clahe_err = float((clahe_gpu.cpu() - clahe_cpu).abs().max().item())
    max_pipeline_err = max(homography_err, warp_err, canny_mag_err, canny_edge_err, clahe_err)

    assert max_pipeline_err < 1e-3, f"Kornia GPU vs CPU max_err {max_pipeline_err:.3e} >= 1e-3"

    # --- 2B. Differentiable Homography Alignment (.backward() + optimization steps on 'cuda') ---
    target_warped = warped_gpu.detach()
    learned_delta = torch.zeros(batch_size, 4, 2, device="cuda", dtype=torch.float32, requires_grad=True)
    align_opt = torch.optim.Adam([learned_delta], lr=2.5)
    align_losses: List[float] = []
    first_grad_norm = 0.0

    for step_idx in range(6):
        align_opt.zero_grad(set_to_none=True)
        M_pred = get_perspective_transform(src_gpu, src_gpu + learned_delta)
        pred_warped = warp_perspective(imgs_gpu, M_pred, dsize=(height, width), align_corners=True)
        align_loss = F.l1_loss(pred_warped, target_warped)
        align_loss.backward()
        if step_idx == 0:
            assert learned_delta.grad is not None and learned_delta.grad.is_cuda, "Homography grad missing or not cuda"
            first_grad_norm = float(learned_delta.grad.detach().norm().item())
        align_opt.step()
        align_losses.append(float(align_loss.detach().item()))
    _cuda_sync()

    assert first_grad_norm > 0.0 and math.isfinite(first_grad_norm), f"Invalid homography grad_norm={first_grad_norm}"
    assert align_losses[-1] < align_losses[0], (
        f"Differentiable homography alignment loss did not decrease: {align_losses[0]:.5f} -> {align_losses[-1]:.5f}"
    )

    # --- 2C. Measure 1080p GPU Pipeline Throughput (frames/sec) ---
    def _gpu_1080p_pipeline_pass() -> torch.Tensor:
        M = get_perspective_transform(src_gpu, dst_gpu)
        w = warp_perspective(imgs_gpu, M, dsize=(height, width), align_corners=True)
        mag, _ = canny(w)
        eq = equalize_clahe(w)
        return eq + mag

    bench_warmup = 2
    bench_iters = 6
    with torch.no_grad():
        for _ in range(bench_warmup):
            _ = _gpu_1080p_pipeline_pass()
        _cuda_sync()
        t_bench0 = time.perf_counter()
        for _ in range(bench_iters):
            out_1080p = _gpu_1080p_pipeline_pass()
        _cuda_sync()
        bench_elapsed = time.perf_counter() - t_bench0

    assert torch.isfinite(out_1080p).all().item(), "NaN/Inf in 1080p Kornia pipeline output"
    fps_1080p = (batch_size * bench_iters) / bench_elapsed

    # Also measure standalone 1080p perspective warp FPS
    with torch.no_grad():
        for _ in range(3):
            _ = warp_perspective(imgs_gpu, get_perspective_transform(src_gpu, dst_gpu), dsize=(height, width))
        _cuda_sync()
        t_w0 = time.perf_counter()
        warp_iters = 20
        for _ in range(warp_iters):
            _ = warp_perspective(imgs_gpu, get_perspective_transform(src_gpu, dst_gpu), dsize=(height, width))
        _cuda_sync()
        warp_1080p_fps = (batch_size * warp_iters) / (time.perf_counter() - t_w0)

    # Save a compact diagnostic preview image in results_dir
    preview_path = results_dir / "kornia_1080p_preview.png"
    try:
        from PIL import Image
        import numpy as np

        vis = (clahe_gpu[0].detach().clamp(0.0, 1.0).cpu().permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
        Image.fromarray(vis).save(preview_path)
    except Exception:
        pass

    del (
        imgs_cpu,
        warped_cpu,
        canny_mag_cpu,
        canny_edges_cpu,
        clahe_cpu,
        imgs_gpu,
        warped_gpu,
        canny_mag_gpu,
        canny_edges_gpu,
        clahe_gpu,
        target_warped,
    )
    gc.collect()
    torch.cuda.empty_cache()

    dur = time.perf_counter() - t0
    metrics = {
        "kornia_version": kornia.__version__,
        "input_shape": [batch_size, channels, height, width],
        "homography_max_err": round(homography_err, 8),
        "warp_perspective_max_err": round(warp_err, 8),
        "canny_magnitude_max_err": round(canny_mag_err, 8),
        "canny_edges_max_err": round(canny_edge_err, 8),
        "clahe_max_err": round(clahe_err, 8),
        "max_err_vs_cpu": round(max_pipeline_err, 8),
        "homography_backward_grad_norm": round(first_grad_norm, 6),
        "homography_align_loss_initial": round(align_losses[0], 6),
        "homography_align_loss_final": round(align_losses[-1], 6),
        "full_pipeline_1080p_fps": round(fps_1080p, 2),
        "warp_homography_1080p_fps": round(warp_1080p_fps, 2),
        "preview_png": str(preview_path) if preview_path.exists() else None,
    }
    detail = (
        f"1080p [4x3x1080x1920] max_err={max_pipeline_err:.2e} (<1e-3), "
        f"full pipeline={fps_1080p:.2f} FPS (warp={warp_1080p_fps:.1f} FPS), "
        f"align loss {align_losses[0]:.4f}->{align_losses[-1]:.4f}"
    )
    return WorkloadResult(
        id="kornia_1080p_pipeline",
        title="1080p Differentiable GPU Vision Pipeline (Kornia Homography + Canny + CLAHE + Backward)",
        status="PASS",
        duration_s=dur,
        detail=detail,
        metrics=metrics,
    )


def run_workload_3_audio_dsp() -> WorkloadResult:
    """3. Complex64 GPU Audio DSP & Spectrogram Reconstruction (`torchaudio` + `torch.fft`)."""
    t0 = time.perf_counter()
    import torchaudio

    sample_rate = 16000
    num_samples = 160000  # 10.0 seconds per stream
    batch_size = 8  # 80.0 seconds total audio per batch
    total_audio_sec = (batch_size * num_samples) / float(sample_rate)

    # Synthesize 8 x 160000 multi-harmonic + linear FM chirp audio directly on 'cuda'
    t = torch.linspace(0.0, num_samples / float(sample_rate), num_samples, device="cuda", dtype=torch.float32)
    t = t.unsqueeze(0)  # [1, 160000]
    f0 = torch.linspace(180.0, 530.0, batch_size, device="cuda", dtype=torch.float32).unsqueeze(1)  # [8, 1]
    chirp_rate = torch.linspace(120.0, 240.0, batch_size, device="cuda", dtype=torch.float32).unsqueeze(1)

    harmonics = (
        0.42 * torch.sin(2.0 * math.pi * f0 * t)
        + 0.24 * torch.sin(2.0 * math.pi * (2.0 * f0) * t + 0.3)
        + 0.14 * torch.sin(2.0 * math.pi * (3.0 * f0) * t + 0.7)
    )
    chirp = 0.20 * torch.sin(2.0 * math.pi * (260.0 * t + 0.5 * chirp_rate * (t**2)))
    waveform = (harmonics + chirp).contiguous()  # [8, 160000] on 'cuda'

    # Smooth 512-sample cosine edge taper so boundary frames are band-limited without discontinuity
    fade_len = 512
    fade = 0.5 * (1.0 - torch.cos(math.pi * torch.arange(fade_len, device="cuda", dtype=torch.float32) / fade_len))
    waveform[:, :fade_len] *= fade
    waveform[:, -fade_len:] *= fade.flip(0)

    n_fft = 1024
    hop_length = 256
    win_length = 1024
    window = torch.hann_window(win_length, device="cuda")
    assert window.is_cuda, "hann_window(device='cuda') did not allocate on cuda"

    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        n_mels=80,
    ).to("cuda")
    resample_transform = torchaudio.transforms.Resample(orig_freq=16000, new_freq=48000).to("cuda")

    def _run_dsp_pass(wav: torch.Tensor):
        spec_c64 = torch.stft(
            wav,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            window=window,
            center=True,
            return_complex=True,
        )
        mel = mel_transform(wav)
        wav_48k = resample_transform(wav)
        rfft_c64 = torch.fft.rfft(wav, dim=-1)
        irfft_wav = torch.fft.irfft(rfft_c64, n=num_samples, dim=-1)
        istft_wav = torch.istft(
            spec_c64,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            window=window,
            center=True,
            length=num_samples,
        )
        return spec_c64, mel, wav_48k, rfft_c64, irfft_wav, istft_wav

    # Correctness pass
    spec_c64, mel, wav_48k, rfft_c64, irfft_wav, istft_wav = _run_dsp_pass(waveform)
    _cuda_sync()

    assert spec_c64.is_cuda and spec_c64.dtype == torch.complex64, f"Expected cuda complex64 STFT, got {spec_c64.dtype}"
    assert rfft_c64.is_cuda and rfft_c64.dtype == torch.complex64, f"Expected cuda complex64 rfft, got {rfft_c64.dtype}"
    assert tuple(mel.shape) == (batch_size, 80, num_samples // hop_length + 1), f"Unexpected Mel shape: {mel.shape}"
    assert tuple(wav_48k.shape) == (batch_size, num_samples * 3), f"Unexpected 48kHz shape: {wav_48k.shape}"
    assert torch.isfinite(mel).all().item(), "NaN/Inf in MelSpectrogram"
    assert torch.isfinite(wav_48k).all().item(), "NaN/Inf in 48kHz resampled waveform"
    assert torch.isfinite(istft_wav).all().item(), "NaN/Inf in iSTFT reconstruction"

    rfft_max_err = float((waveform - irfft_wav).abs().max().item())
    assert rfft_max_err < 1e-4, f"rfft->irfft reconstruction max_err {rfft_max_err:.3e} >= 1e-4"

    sig_power = float(waveform.pow(2).mean().item())
    noise_power = float((waveform - istft_wav).pow(2).mean().item())
    snr_db = 10.0 * math.log10(sig_power / max(noise_power, 1e-20))
    assert snr_db >= 35.0, f"STFT->iSTFT reconstruction SNR {snr_db:.2f} dB < 35.0 dB"

    # Benchmark Audio Real-Time Factor (RTF_x = seconds of audio processed per wall-clock second)
    dsp_warmup = 3
    dsp_iters = 20
    with torch.no_grad():
        for _ in range(dsp_warmup):
            _ = _run_dsp_pass(waveform)
        _cuda_sync()
        t_dsp0 = time.perf_counter()
        for _ in range(dsp_iters):
            _ = _run_dsp_pass(waveform)
        _cuda_sync()
        dsp_elapsed = time.perf_counter() - t_dsp0

    processed_audio_s = total_audio_sec * dsp_iters
    rtf_x = processed_audio_s / dsp_elapsed

    del waveform, spec_c64, mel, wav_48k, rfft_c64, irfft_wav, istft_wav
    gc.collect()
    torch.cuda.empty_cache()

    dur = time.perf_counter() - t0
    metrics = {
        "torchaudio_version": torchaudio.__version__,
        "batch_waveform_shape": [batch_size, num_samples],
        "batch_audio_duration_s": total_audio_sec,
        "stft_shape": [batch_size, n_fft // 2 + 1, num_samples // hop_length + 1],
        "stft_dtype": "torch.complex64",
        "mel_shape": [batch_size, 80, num_samples // hop_length + 1],
        "resampled_48khz_shape": [batch_size, num_samples * 3],
        "rfft_irfft_max_err": round(rfft_max_err, 8),
        "istft_snr_db": round(snr_db, 2),
        "dsp_wall_ms_per_80s_batch": round((dsp_elapsed / dsp_iters) * 1000.0, 2),
        "rtf_x": round(rtf_x, 2),
    }
    detail = (
        f"80s 16kHz batch -> complex64 STFT/iSTFT SNR={snr_db:.2f} dB (>=35 dB), "
        f"rfft_err={rfft_max_err:.2e}, Mel+Resample48k+FFT RTF={rtf_x:.1f}x real-time"
    )
    return WorkloadResult(
        id="audio_dsp_complex64",
        title="Complex64 GPU Audio DSP & Spectrogram Reconstruction (STFT/iSTFT + Mel + 48kHz Resample + FFT)",
        status="PASS",
        duration_s=dur,
        detail=detail,
        metrics=metrics,
    )


def run_workload_4_multimodal() -> WorkloadResult:
    """4. Multimodal Whisper ASR + CLIP Vision-Language (`transformers`)."""
    t0 = time.perf_counter()
    import transformers
    from transformers import (
        CLIPConfig,
        CLIPModel,
        CLIPTextConfig,
        CLIPVisionConfig,
        GenerationConfig,
        WhisperConfig,
        WhisperForConditionalGeneration,
    )

    transformers.utils.logging.set_verbosity_error()
    torch.manual_seed(202604)

    # --- 4A. Whisper-Base (d_model=512, 6 enc + 6 dec layers) on 'cuda' FP16 ---
    whisper_cfg = WhisperConfig(
        d_model=512,
        encoder_layers=6,
        decoder_layers=6,
        encoder_attention_heads=8,
        decoder_attention_heads=8,
        encoder_ffn_dim=2048,
        decoder_ffn_dim=2048,
        num_mel_bins=80,
        max_source_positions=1500,
        max_target_positions=448,
        vocab_size=51865,
        pad_token_id=50256,
        bos_token_id=50257,
        eos_token_id=50257,
        decoder_start_token_id=50258,
    )
    whisper = WhisperForConditionalGeneration(whisper_cfg).to("cuda", dtype=torch.float16).eval()
    whisper.generation_config = GenerationConfig(
        decoder_start_token_id=50258,
        bos_token_id=50257,
        eos_token_id=50257,
        pad_token_id=50256,
    )

    whisper_bs = 4
    max_new_toks = 32
    mel_features = torch.randn(whisper_bs, 80, 3000, device="cuda", dtype=torch.float16) * 0.5

    with torch.no_grad():
        enc_out = whisper.get_encoder()(mel_features).last_hidden_state
        _cuda_sync()
        assert tuple(enc_out.shape) == (whisper_bs, 1500, 512), f"Unexpected encoder shape: {enc_out.shape}"
        assert int(torch.isnan(enc_out).sum().item()) == 0, "NaNs in Whisper FP16 encoder output"
        assert torch.isfinite(enc_out).all().item(), "Inf in Whisper FP16 encoder output"

        # Greedy decoding benchmark (verify 0 NaN across all 32 autoregressive scores steps)
        greedy_check = whisper.generate(
            mel_features,
            max_new_tokens=max_new_toks,
            min_new_tokens=max_new_toks,
            num_beams=1,
            do_sample=False,
            return_dict_in_generate=True,
            output_scores=True,
        )
        _cuda_sync()
        assert len(greedy_check.scores) == max_new_toks, (
            f"Expected {max_new_toks} autoregressive steps, got {len(greedy_check.scores)}"
        )
        nan_count_whisper = sum(int(torch.isnan(step_s).sum().item()) for step_s in greedy_check.scores)
        posinf_whisper = sum(int((step_s == float("inf")).sum().item()) for step_s in greedy_check.scores)
        # Note: MinNewTokensLengthLogitsProcessor intentionally masks eos_token_id to -inf for steps < min_new_tokens
        assert nan_count_whisper == 0 and posinf_whisper == 0, (
            f"NaN/+Inf in Whisper FP16 generation scores (nan={nan_count_whisper}, +inf={posinf_whisper})"
        )

        greedy_iters = 3
        t_g0 = time.perf_counter()
        for _ in range(greedy_iters):
            greedy_ids = whisper.generate(
                mel_features,
                max_new_tokens=max_new_toks,
                min_new_tokens=max_new_toks,
                num_beams=1,
                do_sample=False,
            )
        _cuda_sync()
        greedy_elapsed = time.perf_counter() - t_g0

        # Beam search (num_beams=2) decoding benchmark
        _ = whisper.generate(
            mel_features,
            max_new_tokens=max_new_toks,
            min_new_tokens=max_new_toks,
            num_beams=2,
            do_sample=False,
        )
        _cuda_sync()
        beam_iters = 2
        t_b0 = time.perf_counter()
        for _ in range(beam_iters):
            beam_ids = whisper.generate(
                mel_features,
                max_new_tokens=max_new_toks,
                min_new_tokens=max_new_toks,
                num_beams=2,
                do_sample=False,
            )
        _cuda_sync()
        beam_elapsed = time.perf_counter() - t_b0

    # transformers 5.x WhisperGenerationMixin strips decoder_start_token_id when return_dict_in_generate=False
    greedy_has_bos = int(greedy_ids[0, 0].item()) == whisper_cfg.decoder_start_token_id
    beam_has_bos = int(beam_ids[0, 0].item()) == whisper_cfg.decoder_start_token_id
    greedy_new_tokens = int(greedy_ids.shape[1] - (1 if greedy_has_bos else 0))
    beam_new_tokens = int(beam_ids.shape[1] - (1 if beam_has_bos else 0))
    assert greedy_new_tokens == max_new_toks, f"Expected {max_new_toks} new greedy tokens, got {greedy_new_tokens}"
    assert beam_new_tokens == max_new_toks, f"Expected {max_new_toks} new beam tokens, got {beam_new_tokens}"

    greedy_tok_s = (whisper_bs * greedy_new_tokens * greedy_iters) / greedy_elapsed
    beam_tok_s = (whisper_bs * beam_new_tokens * beam_iters) / beam_elapsed

    del whisper, mel_features, enc_out, greedy_check
    torch.cuda.empty_cache()

    # --- 4B. CLIP ViT-B/32 on 'cuda' FP16 ([16, 3, 224, 224] x [16, 77] + InfoNCE .backward()) ---
    vision_cfg = CLIPVisionConfig(
        hidden_size=768,
        intermediate_size=3072,
        num_hidden_layers=12,
        num_attention_heads=12,
        image_size=224,
        patch_size=32,
        projection_dim=512,
    )
    text_cfg = CLIPTextConfig(
        vocab_size=49408,
        hidden_size=512,
        intermediate_size=2048,
        num_hidden_layers=12,
        num_attention_heads=8,
        max_position_embeddings=77,
        projection_dim=512,
        bos_token_id=49406,
        eos_token_id=49407,
        pad_token_id=49407,
    )
    clip_cfg = CLIPConfig(
        text_config=text_cfg.to_dict(),
        vision_config=vision_cfg.to_dict(),
        projection_dim=512,
    )

    clip_model = CLIPModel(clip_cfg).to("cuda", dtype=torch.float16).train()
    clip_opt = torch.optim.AdamW(clip_model.parameters(), lr=1e-4)

    clip_bs = 16
    pixel_values = torch.randn(clip_bs, 3, 224, 224, device="cuda", dtype=torch.float16)
    input_ids = torch.randint(1, 20000, (clip_bs, 77), device="cuda", dtype=torch.int64)
    input_ids[:, 0] = text_cfg.bos_token_id
    eos_positions = torch.randint(16, 76, (clip_bs,), device="cuda")
    attention_mask = torch.zeros(clip_bs, 77, device="cuda", dtype=torch.int64)
    for i in range(clip_bs):
        ep = int(eos_positions[i].item())
        input_ids[i, ep] = text_cfg.eos_token_id
        input_ids[i, ep + 1 :] = text_cfg.pad_token_id
        attention_mask[i, : ep + 1] = 1

    # Single verified forward + contrastive InfoNCE loss + backward
    clip_opt.zero_grad(set_to_none=True)
    clip_out = clip_model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        pixel_values=pixel_values,
        return_loss=True,
    )
    logits_img = clip_out.logits_per_image  # [16, 16]
    logits_txt = clip_out.logits_per_text  # [16, 16]
    img_embeds = clip_out.image_embeds  # [16, 512], L2-normalized
    txt_embeds = clip_out.text_embeds  # [16, 512], L2-normalized
    infonce_loss = clip_out.loss

    assert tuple(logits_img.shape) == (clip_bs, clip_bs), f"Unexpected CLIP logits shape: {logits_img.shape}"
    assert torch.isfinite(logits_img).all().item() and torch.isfinite(infonce_loss).item(), "NaN/Inf in CLIP FP16"

    # Verify embeddings are unit L2-normalized and cosine similarity matrix is symmetric
    img_norm_err = float((img_embeds.float().norm(dim=-1) - 1.0).abs().max().item())
    txt_norm_err = float((txt_embeds.float().norm(dim=-1) - 1.0).abs().max().item())
    symmetry_err = float((logits_img.float() - logits_txt.float().t()).abs().max().item())
    assert img_norm_err < 5e-3 and txt_norm_err < 5e-3, f"CLIP embed L2 norm drift: {img_norm_err}, {txt_norm_err}"
    assert symmetry_err < 5e-3, f"CLIP logits symmetry drift: {symmetry_err}"

    infonce_loss.backward()
    clip_grad_tensors = [p.grad for p in clip_model.parameters() if p.grad is not None]
    assert len(clip_grad_tensors) > 0, "CLIP backward produced no gradients"
    clip_nan_grads = sum(int((~torch.isfinite(g)).sum().item()) for g in clip_grad_tensors)
    assert clip_nan_grads == 0, f"CLIP FP16 backward had {clip_nan_grads} non-finite gradient elements"

    # Benchmark CLIP FP16 forward + InfoNCE backward throughput (image-text pairs/sec)
    clip_iters = 8
    _cuda_sync()
    t_c0 = time.perf_counter()
    clip_losses: List[float] = [float(infonce_loss.detach().item())]
    for _ in range(clip_iters):
        clip_opt.zero_grad(set_to_none=True)
        co = clip_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            return_loss=True,
        )
        co.loss.backward()
        clip_losses.append(float(co.loss.detach().item()))
    _cuda_sync()
    clip_elapsed = time.perf_counter() - t_c0
    clip_pairs_per_s = (clip_bs * clip_iters) / clip_elapsed

    del clip_model, clip_opt, pixel_values, input_ids
    torch.cuda.empty_cache()

    dur = time.perf_counter() - t0
    metrics = {
        "transformers_version": transformers.__version__,
        "whisper_input_shape": [whisper_bs, 80, 3000],
        "whisper_encoder_shape": [whisper_bs, 1500, 512],
        "whisper_new_tokens_per_seq": max_new_toks,
        "whisper_greedy_tok_s": round(greedy_tok_s, 2),
        "whisper_beam2_tok_s": round(beam_tok_s, 2),
        "whisper_nan_count": nan_count_whisper,
        "clip_image_shape": [clip_bs, 3, 224, 224],
        "clip_text_shape": [clip_bs, 77],
        "clip_logits_shape": [clip_bs, clip_bs],
        "clip_embed_norm_max_err": round(max(img_norm_err, txt_norm_err), 6),
        "clip_logits_symmetry_err": round(symmetry_err, 6),
        "clip_infonce_loss": round(clip_losses[0], 4),
        "clip_train_pairs_per_s": round(clip_pairs_per_s, 2),
        "clip_nonfinite_grad_elems": clip_nan_grads,
    }
    detail = (
        f"Whisper-Base FP16 [4x80x3000] greedy={greedy_tok_s:.1f} tok/s, beam2={beam_tok_s:.1f} tok/s (0 NaN); "
        f"CLIP ViT-B/32 FP16 [16x16] InfoNCE loss={clip_losses[0]:.4f}, train={clip_pairs_per_s:.1f} pairs/s"
    )
    return WorkloadResult(
        id="multimodal_whisper_clip",
        title="Multimodal Whisper-Base FP16 ASR Generation + CLIP ViT-B/32 FP16 Contrastive Training",
        status="PASS",
        duration_s=dur,
        detail=detail,
        metrics=metrics,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Production CV, Kornia 1080p, Complex64 Audio DSP & Multimodal CUDA Suite for cuda-a770"
    )
    parser.add_argument(
        "--json",
        type=Path,
        default=DEFAULT_JSON_OUT,
        help=f"Output JSON report path (default: {DEFAULT_JSON_OUT})",
    )
    args = parser.parse_args()

    warnings.filterwarnings("ignore", message=".*Aten Op fallback from XPU to CPU.*")
    torch.set_num_threads(4)

    json_out: Path = args.json.resolve()
    results_dir = json_out.parent
    results_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 88)
    print("cuda-a770 Production CV, 1080p Kornia, Complex64 Audio DSP & Multimodal Suite")
    print("=" * 88)

    assert torch.cuda.is_available(), "torch.cuda.is_available() returned False!"
    dev_name = torch.cuda.get_device_name(0)
    dev_cap = torch.cuda.get_device_capability(0)
    free_b, total_b = torch.cuda.mem_get_info(0)
    torch.cuda.reset_peak_memory_stats()

    print(f"PyTorch     : {torch.__version__}")
    print(f"CUDA Device : {dev_name} (capability={dev_cap}, VRAM={total_b / (1024**3):.2f} GiB)")
    print(f"Results Dir : {results_dir}")
    print("-" * 88)

    suite_t0 = time.perf_counter()
    workloads: List[WorkloadResult] = []

    runners = [
        ("1/4", "torchvision_detection_ops", run_workload_1_detection_ops),
        ("2/4", "kornia_1080p_pipeline", lambda: run_workload_2_kornia_1080p(results_dir)),
        ("3/4", "audio_dsp_complex64", run_workload_3_audio_dsp),
        ("4/4", "multimodal_whisper_clip", run_workload_4_multimodal),
    ]

    for idx_str, wid, fn in runners:
        _wait_for_commit_headroom(min_free_mib=5500.0, max_wait_s=90.0)
        w_t0 = time.perf_counter()
        try:
            res = fn()
        except RuntimeError as exc:
            if "bad allocation" in str(exc).lower():
                gc.collect()
                torch.cuda.empty_cache()
                _wait_for_commit_headroom(min_free_mib=6500.0, max_wait_s=90.0)
                w_t0 = time.perf_counter()
                try:
                    res = fn()
                except Exception as retry_exc:
                    res = WorkloadResult(
                        id=wid,
                        title=wid,
                        status="FAIL",
                        duration_s=time.perf_counter() - w_t0,
                        detail=f"{type(retry_exc).__name__}: {retry_exc}",
                        metrics={"error": f"{type(retry_exc).__name__}: {retry_exc}"},
                    )
            else:
                res = WorkloadResult(
                    id=wid,
                    title=wid,
                    status="FAIL",
                    duration_s=time.perf_counter() - w_t0,
                    detail=f"{type(exc).__name__}: {exc}",
                    metrics={"error": f"{type(exc).__name__}: {exc}"},
                )
        except Exception as exc:
            res = WorkloadResult(
                id=wid,
                title=wid,
                status="FAIL",
                duration_s=time.perf_counter() - w_t0,
                detail=f"{type(exc).__name__}: {exc}",
                metrics={"error": f"{type(exc).__name__}: {exc}"},
            )
        workloads.append(res)
        print(f"[{res.status}] {idx_str} {res.id:<26} ({res.duration_s:6.2f}s) :: {res.detail}", flush=True)

    suite_elapsed = time.perf_counter() - suite_t0
    peak_vram_mib = round(torch.cuda.max_memory_allocated() / (1024.0**2), 2)
    passed_count = sum(1 for w in workloads if w.status == "PASS")
    total_count = len(workloads)
    overall_status = "PASS" if (passed_count == total_count and total_count == 4) else "FAIL"

    w_map = {w.id: w.metrics for w in workloads}
    headline_metrics: Dict[str, Any] = {
        "fasterrcnn_eval_fps": w_map.get("torchvision_detection_ops", {}).get("fasterrcnn_eval_fps"),
        "fasterrcnn_train_fps": w_map.get("torchvision_detection_ops", {}).get("fasterrcnn_train_fps"),
        "tv_ops_max_err": max(
            w_map.get("torchvision_detection_ops", {}).get("nms_max_err", 999.0),
            w_map.get("torchvision_detection_ops", {}).get("batched_nms_max_err", 999.0),
            w_map.get("torchvision_detection_ops", {}).get("roi_align_max_err", 999.0),
            w_map.get("torchvision_detection_ops", {}).get("deform_conv2d_max_err", 999.0),
        ),
        "kornia_1080p_fps": w_map.get("kornia_1080p_pipeline", {}).get("full_pipeline_1080p_fps"),
        "kornia_warp_1080p_fps": w_map.get("kornia_1080p_pipeline", {}).get("warp_homography_1080p_fps"),
        "kornia_max_err_vs_cpu": w_map.get("kornia_1080p_pipeline", {}).get("max_err_vs_cpu"),
        "audio_istft_snr_db": w_map.get("audio_dsp_complex64", {}).get("istft_snr_db"),
        "audio_rtf_x": w_map.get("audio_dsp_complex64", {}).get("rtf_x"),
        "whisper_greedy_tok_s": w_map.get("multimodal_whisper_clip", {}).get("whisper_greedy_tok_s"),
        "whisper_beam2_tok_s": w_map.get("multimodal_whisper_clip", {}).get("whisper_beam2_tok_s"),
        "clip_train_pairs_per_s": w_map.get("multimodal_whisper_clip", {}).get("clip_train_pairs_per_s"),
        "peak_vram_mib": peak_vram_mib,
    }

    report: Dict[str, Any] = {
        "scenario": "cv_audio_multimodal_production",
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "status": overall_status,
        "passed": passed_count,
        "total": total_count,
        "elapsed_s": round(suite_elapsed, 3),
        "device": {
            "torch_version": torch.__version__,
            "name": dev_name,
            "capability": list(dev_cap),
            "vram_total_gib": round(total_b / (1024.0**3), 2),
            "vram_free_start_gib": round(free_b / (1024.0**3), 2),
            "peak_allocated_mib": peak_vram_mib,
        },
        "headline_metrics": headline_metrics,
        "workloads": [w.to_dict() for w in workloads],
    }

    json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("-" * 88)
    print(
        f"OVERALL: {overall_status} ({passed_count}/{total_count} workloads) | elapsed={suite_elapsed:.2f}s | "
        f"peak_VRAM={peak_vram_mib:.1f} MiB\n"
        f"  FasterRCNN={headline_metrics['fasterrcnn_eval_fps']} FPS | "
        f"Kornia1080p={headline_metrics['kornia_1080p_fps']} FPS | "
        f"AudioSNR={headline_metrics['audio_istft_snr_db']} dB ({headline_metrics['audio_rtf_x']}x RTF) | "
        f"Whisper={headline_metrics['whisper_greedy_tok_s']} tok/s | "
        f"CLIP={headline_metrics['clip_train_pairs_per_s']} pairs/s"
    )
    print(f"Report : {json_out}")
    print("=" * 88)
    return 0 if overall_status == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
