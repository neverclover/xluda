"""Domain 7: Official NVIDIA PyTorch 2.5.1+cu124 binary drop-in probe on Arc A770.

Runs each stage in an isolated subprocess so a crash in a deeper stage
(e.g., an unsupported CUDA fatbin PTX instruction or dark_api hook inside
torch_cuda.dll) never obscures earlier verified stages.
"""
import json
import os
import subprocess
import sys

PY = sys.executable

STAGES = [
    ("stage1_device_query", """
import torch
print("torch:", torch.__version__, "cuda_build:", torch.version.cuda)
avail = torch.cuda.is_available()
print("is_available:", avail)
if avail:
    print("device_count:", torch.cuda.device_count())
    print("name:", torch.cuda.get_device_name(0))
    print("cap:", torch.cuda.get_device_capability(0))
    free_b, total_b = torch.cuda.mem_get_info(0)
    print(f"mem: {free_b/1024**3:.2f} / {total_b/1024**3:.2f} GB")
assert avail, "torch.cuda.is_available() is False"
print("STAGE_OK")
"""),
    ("stage2_alloc_copy", """
import torch
x_cpu = torch.arange(1024, dtype=torch.float32)
x_gpu = x_cpu.cuda()
y_cpu = x_gpu.cpu()
diff = (x_cpu - y_cpu).abs().max().item()
print(f"H2D->D2H max_diff={diff:.3e}")
assert diff == 0.0
z_gpu = torch.zeros(4096, dtype=torch.float32, device="cuda")
assert z_gpu.cpu().abs().max().item() == 0.0
print("STAGE_OK")
"""),
    ("stage3_cublas_matmul", """
import torch
torch.manual_seed(0)
a = torch.randn(256, 256, dtype=torch.float32)
b = torch.randn(256, 256, dtype=torch.float32)
ref = a @ b
got = (a.cuda() @ b.cuda()).cpu()
err32 = (got - ref).abs().max().item()
print(f"FP32 matmul 256x256 max_err={err32:.3e}")
assert err32 < 1e-2
ah, bh = a.half(), b.half()
ref16 = (ah.float() @ bh.float())
got16 = (ah.cuda() @ bh.cuda()).cpu().float()
err16 = (got16 - ref16).abs().max().item()
print(f"FP16 matmul 256x256 max_err={err16:.3e}")
print("STAGE_OK")
"""),
    ("stage4_cudnn_conv2d", """
import torch, torch.nn.functional as F
torch.manual_seed(0)
x = torch.randn(2, 16, 32, 32, dtype=torch.float32)
w = torch.randn(32, 16, 3, 3, dtype=torch.float32)
ref = F.conv2d(x, w, padding=1)
got = F.conv2d(x.cuda(), w.cuda(), padding=1).cpu()
err = (got - ref).abs().max().item()
print(f"FP32 conv2d max_err={err:.3e}")
assert err < 1e-2
print("STAGE_OK")
"""),
    ("stage5_ptx_elementwise", """
import torch
a = torch.linspace(-2.0, 2.0, 1024, dtype=torch.float32)
b = torch.linspace(0.5, 1.5, 1024, dtype=torch.float32)
ref = torch.softmax(torch.relu(a + b), dim=0)
got = torch.softmax(torch.relu(a.cuda() + b.cuda()), dim=0).cpu()
err = (got - ref).abs().max().item()
print(f"add+relu+softmax max_err={err:.3e}")
assert err < 1e-4
print("STAGE_OK")
"""),
]

def main():
    results = {}
    env = os.environ.copy()
    env.setdefault("PYTHONUTF8", "1")
    for name, code in STAGES:
        print(f"=== {name} ===")
        try:
            proc = subprocess.run(
                [PY, "-X", "utf8", "-c", code],
                env=env,
                capture_output=True,
                text=True,
                timeout=90,
            )
            out = (proc.stdout + "\n" + proc.stderr).strip()
            ok = (proc.returncode == 0 and "STAGE_OK" in proc.stdout)
            print(f"  EXIT={proc.returncode} STATUS={'PASS' if ok else 'FAIL'}")
            for line in out.splitlines()[-15:]:
                print(f"  | {line}")
            results[name] = {
                "status": "PASS" if ok else "FAIL",
                "exit_code": proc.returncode,
                "tail": out.splitlines()[-15:],
            }
        except subprocess.TimeoutExpired:
            print("  STATUS=TIMEOUT")
            results[name] = {"status": "TIMEOUT", "exit_code": -1, "tail": ["Timed out after 90s"]}
    out_path = os.path.join(os.environ.get("CUDA_A770_TESTBED", ".testbed"), "results", "cu12_binary_probe.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {out_path}")

if __name__ == "__main__":
    main()
