"""Unmodified CUDA daily-driver workloads on Intel Arc A770 via Layer B (cuda_a770):
1. diffusers UNet2DModel + DDIMScheduler denoising loop (.cuda(), device="cuda")
2. timm ResNet50 / ViT-Base-Patch16-224 inference (.cuda())
3. Non-destructive read-only load & forward pass of local ComfyUI safetensors weights
   (%CUDA_A770_COMFY_MODELS_DIR%\\text_encoders\\qwen_3_06b_base.safetensors and
    vae\\qwen_image_vae.safetensors) via safetensors.torch.load_file(..., device="cuda").
"""
import os
import sys
import time
import json
import torch

os.environ.setdefault("CUDA_A770_BIN_DIR", os.path.join(os.environ.get("CUDA_A770_TESTBED", ".testbed"), "build", "bin", "Release"))
os.environ.setdefault("HF_HOME", os.path.join(os.environ.get("CUDA_A770_TESTBED", ".testbed"), "hf_cache"))

import cuda_a770
cuda_a770.enable(verbose=False)

RESULTS = {}

def sync():
    torch.cuda.synchronize()

def test_diffusers_unet():
    print("\n=== [1] diffusers UNet2DModel + DDIMScheduler (unmodified CUDA API) ===")
    try:
        from diffusers import UNet2DModel, DDIMScheduler
    except Exception as e:
        print(f"  [SKIP] diffusers import failed: {e}")
        RESULTS["diffusers_unet"] = {"status": "SKIP", "error": str(e)}
        return

    model = UNet2DModel(
        sample_size=64,
        in_channels=4,
        out_channels=4,
        layers_per_block=2,
        block_out_channels=(64, 128, 256),
        down_block_types=("DownBlock2D", "AttnDownBlock2D", "DownBlock2D"),
        up_block_types=("UpBlock2D", "AttnUpBlock2D", "UpBlock2D"),
    ).cuda().to(torch.float16).eval()
    sched = DDIMScheduler(num_train_timesteps=1000)
    sched.set_timesteps(10)

    x = torch.randn(2, 4, 64, 64, device="cuda", dtype=torch.float16)
    with torch.no_grad():
        for t in sched.timesteps[:2]:
            _ = model(x, t).sample
        sync()
        t0 = time.perf_counter()
        lat = x.clone()
        for t in sched.timesteps:
            noise_pred = model(lat, t).sample
            lat = sched.step(noise_pred, t, lat).prev_sample
        sync()
        dt = (time.perf_counter() - t0) * 1000.0
    assert torch.isfinite(lat).all(), "NaN/Inf in diffusers output!"
    print(f"  [PASS] 10-step DDIM (2x4x64x64 fp16): {dt:.1f} ms ({dt/10:.1f} ms/step)")
    RESULTS["diffusers_unet"] = {"status": "PASS", "total_ms": round(dt, 2), "ms_per_step": round(dt/10, 2)}

def test_timm_models():
    print("\n=== [2] timm ResNet50 & ViT-Base inference (unmodified CUDA API, random weights) ===")
    try:
        import timm
    except Exception as e:
        print(f"  [SKIP] timm import failed: {e}")
        RESULTS["timm"] = {"status": "SKIP", "error": str(e)}
        return

    res = {}
    for name in ("resnet50", "vit_base_patch16_224"):
        m = timm.create_model(name, pretrained=False).cuda().to(torch.float16).eval()
        x = torch.randn(8, 3, 224, 224, device="cuda", dtype=torch.float16)
        with torch.no_grad():
            for _ in range(3):
                y = m(x)
            sync()
            iters = 15
            t0 = time.perf_counter()
            for _ in range(iters):
                y = m(x)
            sync()
            dt = (time.perf_counter() - t0) * 1000.0 / iters
        assert torch.isfinite(y).all(), f"NaN/Inf in {name}"
        ips = 8.0 / (dt / 1000.0)
        print(f"  [PASS] {name:24s} bs=8 fp16: {dt:.2f} ms/batch ({ips:.1f} img/s)")
        res[name] = {"status": "PASS", "ms_per_batch": round(dt, 2), "img_per_s": round(ips, 1)}
    RESULTS["timm"] = res

def test_comfy_safetensors_readonly():
    print("\n=== [3] Local ComfyUI safetensors read-only load (device='cuda') ===")
    from safetensors.torch import load_file
    targets = [
        ("qwen_3_06b_base", os.path.join(os.environ.get("CUDA_A770_COMFY_MODELS_DIR", ""), "text_encoders", "qwen_3_06b_base.safetensors")),
        ("qwen_image_vae", os.path.join(os.environ.get("CUDA_A770_COMFY_MODELS_DIR", ""), "vae", "qwen_image_vae.safetensors")),
    ]
    res = {}
    for label, path in targets:
        if not os.path.exists(path):
            print(f"  [SKIP] missing {path}")
            res[label] = {"status": "SKIP"}
            continue
        t0 = time.perf_counter()
        sd = load_file(path, device="cuda")
        sync()
        load_ms = (time.perf_counter() - t0) * 1000.0
        total_bytes = sum(t.numel() * t.element_size() for t in sd.values())
        # Verify real device placement & compute a quick fp16 matmul / norm on loaded tensors
        first_2d = next((t for t in sd.values() if t.ndim == 2 and t.shape[0] <= 4096 and t.shape[1] <= 4096 and t.dtype in (torch.float16, torch.bfloat16)), None)
        if first_2d is not None:
            x = torch.randn(4, first_2d.shape[1], device="cuda", dtype=first_2d.dtype)
            t1 = time.perf_counter()
            y = x @ first_2d.t()
            sync()
            op_ms = (time.perf_counter() - t1) * 1000.0
            assert torch.isfinite(y).all()
            shape_str = f"{list(first_2d.shape)} {first_2d.dtype}"
        else:
            op_ms = 0.0
            shape_str = "no-2d"
        print(f"  [PASS] {label:18s}: {len(sd)} tensors, {total_bytes/1024**2:.1f} MiB -> CUDA/XPU in {load_ms:.1f} ms | probe matmul {shape_str} in {op_ms:.2f} ms")
        res[label] = {
            "status": "PASS",
            "tensors": len(sd),
            "mib": round(total_bytes / 1024**2, 1),
            "load_ms": round(load_ms, 1),
            "probe_matmul_ms": round(op_ms, 2),
        }
        del sd
        torch.cuda.empty_cache()
    RESULTS["comfy_safetensors_readonly"] = res

if __name__ == "__main__":
    print(f"cuda_a770 enabled | torch={torch.__version__} | device={torch.cuda.get_device_name(0)} | cap={torch.cuda.get_device_capability(0)}")
    test_diffusers_unet()
    test_timm_models()
    test_comfy_safetensors_readonly()
    out_path = os.path.join(os.environ.get("CUDA_A770_TESTBED", ".testbed"), "results", "diffusers_timm_comfy.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(RESULTS, f, indent=2)
    print(f"\nSaved {out_path}")
