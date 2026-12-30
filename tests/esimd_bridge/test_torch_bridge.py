"""Layer B direct-to-torch-stream L0 bridge verification (runs with python -S, no .pth hooks)."""
import os
import pathlib
import sys
import time
import ctypes as C

SITE = r"G:\cuda-a770-testbed\venvs\xpu-daily\Lib\site-packages"
if SITE not in sys.path:
    sys.path.append(SITE)

os.environ["PYTHONNOUSERSITE"] = "1"
import torch  # noqa: E402

assert "cuda_a770" not in sys.modules, f"hook loaded unexpectedly: {[m for m in sys.modules if 'cuda_a770' in m]}"
print("torch version:", torch.__version__, "xpu available:", torch.xpu.is_available(), flush=True)

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
BIN = pathlib.Path(os.environ.get("BRIDGE_BIN_DIR", str(ROOT / "build" / "bin_aot" / "Release")))

for d in (
    str(BIN),
    r"C:\Program Files (x86)\Intel\oneAPI\compiler\latest\bin",
    r"C:\Program Files (x86)\Intel\oneAPI\umf\latest\bin",
    r"C:\Program Files (x86)\Intel\oneAPI\tcm\latest\bin",
):
    if os.path.isdir(d):
        os.add_dll_directory(d)

# Load core first from local dir so bridge binds to it, without calling a770_init (keeps torch context clean)
core = C.CDLL(str(BIN / "cuda_a770_core.dll"))
lib = C.CDLL(str(BIN / "cuda_a770_esimd.dll"))

lib.a770_esimd_torch_attach.argtypes = [C.c_uint64]
lib.a770_esimd_torch_attach.restype = C.c_int
lib.a770_esimd_torch_rmsnorm_bf16.argtypes = [C.c_uint64, C.c_void_p, C.c_void_p, C.c_void_p, C.c_int64, C.c_int64, C.c_float]
lib.a770_esimd_torch_rmsnorm_f16.argtypes = [C.c_uint64, C.c_void_p, C.c_void_p, C.c_void_p, C.c_int64, C.c_int64, C.c_float]
lib.a770_esimd_torch_softmax_bf16.argtypes = [C.c_uint64, C.c_void_p, C.c_void_p, C.c_int64, C.c_int64]
for fn in (lib.a770_esimd_torch_sdpa_decode_f16, lib.a770_esimd_torch_sdpa_decode_bf16):
    fn.argtypes = [C.c_uint64, C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p, C.c_int64, C.c_int, C.c_int, C.c_int, C.c_int, C.c_int, C.c_float]

passed = 0
failed = 0


def check(name, cond, detail=""):
    global passed, failed
    if cond:
        passed += 1
        print(f"[PASS] {name} {detail}", flush=True)
    else:
        failed += 1
        print(f"[FAIL] {name} {detail}", flush=True)


q = torch.xpu.current_stream().sycl_queue
print("current stream sycl_queue ptr:", hex(q), flush=True)
check("torch attach", lib.a770_esimd_torch_attach(q) == 0, f"q={hex(q)}")

# 1) RMSNorm bidirectional stream order with torch ops
rows, cols = 128, 4096
torch.manual_seed(0)
x = torch.randn(rows, cols, device="xpu", dtype=torch.float32).bfloat16()
w = torch.randn(cols, device="xpu", dtype=torch.float32).abs().bfloat16() + 0.5
out = torch.zeros_like(x)

x_expected = (x.float() + 0.5).bfloat16()
# Launch torch op then our L0 kernel then another torch op without any host sync in between
x.add_(0.5)
rc = lib.a770_esimd_torch_rmsnorm_bf16(q, x.data_ptr(), w.data_ptr(), out.data_ptr(), rows, cols, 1e-6)
out.mul_(2.0)
torch.xpu.synchronize()

xf = x_expected.float()
inv = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + 1e-6)
ref = ((xf * inv) * w.float()).bfloat16() * 2.0
max_err = (out.float() - ref.float()).abs().max().item()
cos = torch.nn.functional.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
check("rmsnorm_bf16 bidirectional stream sync with torch add_/mul_", rc == 0 and cos > 0.999, f"rc={rc} cos={cos:.6f} max_err={max_err:.4f}")

# 2) Non-default torch stream test
s = torch.xpu.Stream()
with torch.xpu.stream(s):
    qs = torch.xpu.current_stream().sycl_queue
    lib.a770_esimd_torch_attach(qs)
    x2 = torch.randn(rows, cols, device="xpu", dtype=torch.float16)
    w2 = torch.ones(cols, device="xpu", dtype=torch.float16)
    o2 = torch.zeros_like(x2)
    for _ in range(20):
        x2.add_(0.1)
        rc2 = lib.a770_esimd_torch_rmsnorm_f16(qs, x2.data_ptr(), w2.data_ptr(), o2.data_ptr(), rows, cols, 1e-5)
    torch.xpu.synchronize()
xf2 = x2.float() - 0.1 * 20 + 0.1 * 20  # approximate check via direct formula on x2
inv2 = torch.rsqrt((x2.float() ** 2).mean(dim=-1, keepdim=True) + 1e-5)
ref2 = x2.float() * inv2
err2 = (o2.float() - ref2).abs().max().item()
check("non-default torch stream rmsnorm_f16 20x interleaved", rc2 == 0 and err2 < 0.02, f"rc={rc2} max_err={err2:.5f}")

# 3) SDPA decode with invalid tail poisoned in KV cache (max_seq > seq_len)
B, Hq, Hkv, D, S, MSEQ = 8, 32, 8, 128, 1024, 1024
torch.manual_seed(7)
qkv_q = torch.randn(B, Hq, D, device="xpu", dtype=torch.float16)
k_cache = torch.randn(B, Hkv, MSEQ, D, device="xpu", dtype=torch.float16)
v_cache = torch.randn(B, Hkv, MSEQ, D, device="xpu", dtype=torch.float16)
o_sdpa = torch.zeros_like(qkv_q)
scale = 1.0 / (D ** 0.5)

# Reference via native SDPA with GQA (head dim 128)
q4 = qkv_q.unsqueeze(2)  # [B, Hq, 1, D]
k4 = k_cache.unsqueeze(2)  # [B, Hkv, 1, D] -- native decode with single query position
# Compute explicit FP32 reference for Q=1: scores over S keys, GQA grouping
kf = k_cache[:, :, :S, :].float()  # [B, Hkv, S, D]
vf = v_cache[:, :, :S, :].float()
qf = qkv_q.float()  # [B, Hq, D]
# expand K/V to Hq via repeat_interleave on dim 1
kf_exp = kf.repeat_interleave(Hq // Hkv, dim=1)  # [B, Hq, S, D]
vf_exp = vf.repeat_interleave(Hq // Hkv, dim=1)
scores = torch.einsum("bhd,bhsd->bhs", qf, kf_exp) * scale
probs = torch.softmax(scores, dim=-1)
ref_o = torch.einsum("bhs,bhsd->bhd", probs, vf_exp)

# Verify against torch F.scaled_dot_product_attention (standard decode shape [B, Hq, 1, D])
t_ref = torch.nn.functional.scaled_dot_product_attention(q4, k_cache[:, :, :S, :].unsqueeze(2).squeeze(2) if False else k_cache[:, :, :S, :], v_cache[:, :, :S, :], enable_gqa=True) if False else None

rc_s = lib.a770_esimd_torch_sdpa_decode_f16(q, qkv_q.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(), o_sdpa.data_ptr(), B, Hq, Hkv, D, S, MSEQ, 0.0)
torch.xpu.synchronize()
err_s = (o_sdpa.float() - ref_o).abs().max().item()
cos_s = torch.nn.functional.cosine_similarity(o_sdpa.float().flatten(), ref_o.flatten(), dim=0).item()
check("torch sdpa_decode_f16 matches FP32 reference (GQA 4:1)", rc_s == 0 and err_s < 0.005, f"rc={rc_s} max_err={err_s:.5f} cos={cos_s:.6f}")

# Check positions BEYOND seq_len are ignored (poison K/V tail on a fresh buffer of max_seq > S)
S2, MSEQ2 = 300, 512
k2 = torch.randn(B, Hkv, MSEQ2, D, device="xpu", dtype=torch.float16)
v2 = torch.randn(B, Hkv, MSEQ2, D, device="xpu", dtype=torch.float16)
q2 = torch.randn(B, Hq, D, device="xpu", dtype=torch.float16)
k2_clone = k2.clone()
v2_clone = v2.clone()
k2_clone[:, :, S2:, :] = 5000.0  # poison tail
v2_clone[:, :, S2:, :] = 5000.0
o_a = torch.zeros_like(q2)
o_b = torch.zeros_like(q2)
lib.a770_esimd_torch_sdpa_decode_f16(q, q2.data_ptr(), k2.data_ptr(), v2.data_ptr(), o_a.data_ptr(), B, Hq, Hkv, D, S2, MSEQ2, 0.0)
lib.a770_esimd_torch_sdpa_decode_f16(q, q2.data_ptr(), k2_clone.data_ptr(), v2_clone.data_ptr(), o_b.data_ptr(), B, Hq, Hkv, D, S2, MSEQ2, 0.0)
torch.xpu.synchronize()
diff_tail = (o_a - o_b).abs().max().item()
check("KV positions beyond seq_len ignored", diff_tail == 0.0, f"max_diff={diff_tail}")

# 4) Benchmark on torch stream: our L0 SDPA vs native torch SDPA on identical shapes
def bench_torch(fn, iters=200):
    for _ in range(20):
        fn()
    torch.xpu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.xpu.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6


def run_ours():
    rc_ = lib.a770_esimd_torch_sdpa_decode_f16(q, qkv_q.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(), o_sdpa.data_ptr(), B, Hq, Hkv, D, S, MSEQ, 0.0)
    assert rc_ == 0

# Native torch SDPA (broadcasting q to Hkv=Hq or enable_gqa) - test standard native decode path
q_native = q4.expand(B, Hq, 1, D)
try:
    t_native_sdpa = bench_torch(lambda: torch.nn.functional.scaled_dot_product_attention(q4, k_cache[:, :, :S, :], v_cache[:, :, :S, :], enable_gqa=True), 100)
except Exception as e:
    print("native SDPA GQA err:", e, flush=True)
    t_native_sdpa = float("nan")

t_ours_includes_flush = bench_torch(run_ours, 200)

# Measure pure launch cost of 200 back-to-back without per-call sync (same as bench_torch)
print(f"BENCH sdpa_decode_f16 B={B} Hq={Hq} Hkv={Hkv} D={D} S={S}: ours={t_ours_includes_flush:.2f} us vs native_torch_sdpa={t_native_sdpa:.2f} us", flush=True)

# Interleaved torch + ours chain timing (GEMV/RMSNorm pipeline style)
def chain_ours():
    lib.a770_esimd_torch_rmsnorm_f16(q, qkv_q.data_ptr(), qkv_q[:, :, 0].reshape(-1)[:D].data_ptr() if False else qkv_q.data_ptr(), o_sdpa.data_ptr(), B * Hq, D, 1e-6)

# Large vocab softmax compare
sm_rows, sm_cols = 64, 32768
sx = torch.randn(sm_rows, sm_cols, device="xpu", dtype=torch.bfloat16)
so = torch.empty_like(sx)
rc_sm = lib.a770_esimd_torch_softmax_bf16(q, sx.data_ptr(), so.data_ptr(), sm_rows, sm_cols)
torch.xpu.synchronize()
sm_ref = torch.softmax(sx.float(), dim=-1)
sm_err = (so.float() - sm_ref).abs().max().item()
check("torch softmax_bf16 matches torch reference", rc_sm == 0 and sm_err < 1e-2, f"rc={rc_sm} max_err={sm_err:.5f}")
t_sm_ours = bench_torch(lambda: lib.a770_esimd_torch_softmax_bf16(q, sx.data_ptr(), so.data_ptr(), sm_rows, sm_cols), 200)
t_sm_torch = bench_torch(lambda: torch.softmax(sx, dim=-1), 200)
print(f"BENCH softmax_bf16 {sm_rows}x{sm_cols}: ours={t_sm_ours:.2f} us vs torch.softmax={t_sm_torch:.2f} us", flush=True)

print(f"TORCH_BRIDGE_SUMMARY passed={passed} failed={failed}", flush=True)
sys.exit(1 if failed else 0)
