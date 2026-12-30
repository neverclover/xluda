/*
 * app_mha_graph_pipeline.cpp
 * Production Native C++ CUDA Application #3:
 *   4-Stream Async Pinned Pipeline + Batched FP16 Multi-Head Attention + CUDA Graph 100x Replay
 *
 * Shape: B = 4, H = 16, S = 256, D = 64 (total 64 attention heads)
 * Operations:
 *   - cudaMallocHost pinned memory async H2D / D2H across 4 concurrent cudaStream_ts
 *   - Live NVRTC CUDA C++ FP16 Rotary Positional Embedding (RoPE) kernel (<cuda_fp16.h>)
 *   - cublasGemmStridedBatchedEx FP16 Q_rot @ K_rot^T / sqrt(D) -> Scores [B*H, 256, 256]
 *   - Live NVRTC CUDA C++ FP16 Row-Wise Causal Softmax (__shfl_down_sync + __shared__) -> P
 *   - cublasGemmStridedBatchedEx FP16 P @ V -> Out [B*H, 256, 64]
 *   - Capture full MHA pipeline into cudaGraph_t (cudaStreamBeginCapture -> cudaStreamEndCapture
 *     -> cudaGraphInstantiate), clear output buffers, replay 100 iterations via cudaGraphLaunch,
 *     verify both 4-stream async output and 100x CUDA Graph output match CPU FP32 reference
 *     (max_abs_err < 3e-3), and report 4-stream ms/iter, eager ms/iter, CUDA Graph ms/iter & TFLOPS!
 */

#include "native_common.hpp"

namespace {

static const char* kMhaNvrtcSource = R"(
#include <cuda_fp16.h>

/* Apply Rotary Positional Embedding (RoPE) to [num_heads, S, D] FP16 tensor */
extern "C" __global__ void rope_fp16_kernel(
    const __half* __restrict__ in_tensor,
    __half* __restrict__ out_tensor,
    int num_heads,
    int seq_len,
    int head_dim)
{
    int half_d = head_dim >> 1;
    int total_pairs = num_heads * seq_len * half_d;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_pairs) return;

    int pair_idx = idx % half_d;
    int tmp      = idx / half_d;
    int pos      = tmp % seq_len;

    float freq_exp = -((float)(2 * pair_idx)) / (float)head_dim;
    float inv_freq = powf(10000.0f, freq_exp);
    float angle    = (float)pos * inv_freq;
    float c = cosf(angle);
    float s = sinf(angle);

    int base = (idx - pair_idx) * 2 + pair_idx * 2;
    float x0 = __half2float(in_tensor[base]);
    float x1 = __half2float(in_tensor[base + 1]);

    out_tensor[base]     = __float2half(x0 * c - x1 * s);
    out_tensor[base + 1] = __float2half(x0 * s + x1 * c);
}

/* Numerically stable row-wise causal Softmax over [num_rows = num_heads * S, S = 256] FP16 scores.
 * Launched with 1 block of 256 threads (8 warps) per row (head, query_pos).
 */
extern "C" __global__ void causal_softmax_fp16_256(
    const __half* __restrict__ scores,
    __half* __restrict__ probs,
    int seq_len)
{
    __shared__ float s_warp[8];
    __shared__ float s_row_max;
    __shared__ float s_row_inv_sum;

    int row = blockIdx.x;
    int q   = row % seq_len;
    int k   = threadIdx.x; /* 0..255 */
    int lane = k & 31;
    int wid  = k >> 5;

    float val = (k <= q) ? __half2float(scores[row * seq_len + k]) : -1.0e30f;

    /* 1. Row max reduction */
    float vmax = val;
    for (int offset = 16; offset > 0; offset >>= 1) {
        vmax = fmaxf(vmax, __shfl_down_sync(0xffffffffu, vmax, offset));
    }
    if (lane == 0) s_warp[wid] = vmax;
    __syncthreads();

    if (wid == 0) {
        float bmax = (k < 8) ? s_warp[k] : -1.0e30f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            bmax = fmaxf(bmax, __shfl_down_sync(0xffffffffu, bmax, offset));
        }
        if (k == 0) s_row_max = bmax;
    }
    __syncthreads();

    /* 2. Exponentiate & row sum reduction */
    float e = (k <= q) ? expf(val - s_row_max) : 0.0f;
    float vsum = e;
    for (int offset = 16; offset > 0; offset >>= 1) {
        vsum += __shfl_down_sync(0xffffffffu, vsum, offset);
    }
    if (lane == 0) s_warp[wid] = vsum;
    __syncthreads();

    if (wid == 0) {
        float bsum = (k < 8) ? s_warp[k] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            bsum += __shfl_down_sync(0xffffffffu, bsum, offset);
        }
        if (k == 0) s_row_inv_sum = 1.0f / fmaxf(bsum, 1.0e-20f);
    }
    __syncthreads();

    /* 3. Normalize & write FP16 probability */
    probs[row * seq_len + k] = __float2half(e * s_row_inv_sum);
}
)";

/* Exact CPU FP32 Multi-Head Attention Reference (matching quantized FP16 inputs) */
void cpu_mha_causal_rope_ref(
    const uint16_t* hQ, const uint16_t* hK, const uint16_t* hV,
    std::vector<float>& ref_out,
    int total_heads, int S, int D)
{
    using native_app::f16_to_f32;
    const int half_d = D / 2;
    const float scale = 1.0f / std::sqrt(float(D));

    std::vector<float> cos_tbl(size_t(S) * half_d), sin_tbl(size_t(S) * half_d);
    for (int pos = 0; pos < S; ++pos) {
        for (int p = 0; p < half_d; ++p) {
            float inv_freq = std::pow(10000.0f, -float(2 * p) / float(D));
            float ang = float(pos) * inv_freq;
            cos_tbl[size_t(pos) * half_d + p] = std::cos(ang);
            sin_tbl[size_t(pos) * half_d + p] = std::sin(ang);
        }
    }

    ref_out.assign(size_t(total_heads) * S * D, 0.0f);
    std::vector<float> q_rot(size_t(S) * D), k_rot(size_t(S) * D), v_f(size_t(S) * D);
    std::vector<float> probs(S);

    for (int h = 0; h < total_heads; ++h) {
        const size_t h_off = size_t(h) * S * D;
        for (int t = 0; t < S; ++t) {
            for (int p = 0; p < half_d; ++p) {
                float c = cos_tbl[size_t(t) * half_d + p];
                float s = sin_tbl[size_t(t) * half_d + p];

                float q0 = f16_to_f32(hQ[h_off + size_t(t) * D + 2 * p]);
                float q1 = f16_to_f32(hQ[h_off + size_t(t) * D + 2 * p + 1]);
                q_rot[size_t(t) * D + 2 * p]     = q0 * c - q1 * s;
                q_rot[size_t(t) * D + 2 * p + 1] = q0 * s + q1 * c;

                float k0 = f16_to_f32(hK[h_off + size_t(t) * D + 2 * p]);
                float k1 = f16_to_f32(hK[h_off + size_t(t) * D + 2 * p + 1]);
                k_rot[size_t(t) * D + 2 * p]     = k0 * c - k1 * s;
                k_rot[size_t(t) * D + 2 * p + 1] = k0 * s + k1 * c;

                v_f[size_t(t) * D + 2 * p]     = f16_to_f32(hV[h_off + size_t(t) * D + 2 * p]);
                v_f[size_t(t) * D + 2 * p + 1] = f16_to_f32(hV[h_off + size_t(t) * D + 2 * p + 1]);
            }
        }

        for (int q = 0; q < S; ++q) {
            float rmax = -1e30f;
            for (int k = 0; k <= q; ++k) {
                float dot = 0.0f;
                for (int d = 0; d < D; ++d) {
                    dot += q_rot[size_t(q) * D + d] * k_rot[size_t(k) * D + d];
                }
                probs[k] = dot * scale;
                rmax = std::max(rmax, probs[k]);
            }
            float rsum = 0.0f;
            for (int k = 0; k <= q; ++k) {
                probs[k] = std::exp(probs[k] - rmax);
                rsum += probs[k];
            }
            for (int k = 0; k <= q; ++k) {
                probs[k] /= rsum;
            }
            for (int d = 0; d < D; ++d) {
                float acc = 0.0f;
                for (int k = 0; k <= q; ++k) {
                    acc += probs[k] * v_f[size_t(k) * D + d];
                }
                ref_out[h_off + size_t(q) * D + d] = acc;
            }
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    using namespace native_app;

    const std::string json_out = get_arg(argc, argv, "--json");
    const std::string dev_name = init_cuda_device();

    constexpr int B = 4;
    constexpr int H = 16;
    constexpr int S = 256;
    constexpr int D = 64;
    constexpr int TOTAL_HEADS = B * H;           /* 64 */
    constexpr int NUM_STREAMS = 4;               /* 1 batch slice (16 heads) per stream */
    constexpr int HEADS_PER_STREAM = H;          /* 16 */
    constexpr size_t ELEMS_QKV = size_t(TOTAL_HEADS) * S * D;       /* 1,048,576 */
    constexpr size_t ELEMS_SLICE_QKV = size_t(HEADS_PER_STREAM) * S * D; /* 262,144 */
    constexpr size_t ELEMS_SCORES = size_t(TOTAL_HEADS) * S * S;    /* 4,194,304 */
    constexpr size_t ELEMS_SLICE_SCORES = size_t(HEADS_PER_STREAM) * S * S; /* 1,048,576 */

    std::printf("=== [App 3/5] 4-Stream Async Pinned FP16 MHA + CUDA Graph 100x Replay (B=%d,H=%d,S=%d,D=%d) ===\n",
                B, H, S, D);
    std::printf("  Device: %s\n", dev_name.c_str());

    /* 1. Compile live NVRTC FP16 RoPE & Causal Softmax kernels */
    double nvrtc_ms = 0.0;
    std::string ptx = compile_nvrtc_ptx(kMhaNvrtcSource, "app_mha_graph_pipeline.cu", &nvrtc_ms);
    CUmodule mod = nullptr;
    CUfunction fn_rope = nullptr, fn_softmax = nullptr;
    CHECK_CU(cuModuleLoadData(&mod, ptx.c_str()));
    CHECK_CU(cuModuleGetFunction(&fn_rope,    mod, "rope_fp16_kernel"));
    CHECK_CU(cuModuleGetFunction(&fn_softmax, mod, "causal_softmax_fp16_256"));

    /* 2. Allocate cudaMallocHost pinned buffers & initialize FP16 Q, K, V */
    uint16_t *h_Q = nullptr, *h_K = nullptr, *h_V = nullptr, *h_O_4stream = nullptr, *h_O_graph = nullptr;
    CHECK_CUDA(cudaMallocHost((void**)&h_Q,         ELEMS_QKV * sizeof(uint16_t)));
    CHECK_CUDA(cudaMallocHost((void**)&h_K,         ELEMS_QKV * sizeof(uint16_t)));
    CHECK_CUDA(cudaMallocHost((void**)&h_V,         ELEMS_QKV * sizeof(uint16_t)));
    CHECK_CUDA(cudaMallocHost((void**)&h_O_4stream, ELEMS_QKV * sizeof(uint16_t)));
    CHECK_CUDA(cudaMallocHost((void**)&h_O_graph,   ELEMS_QKV * sizeof(uint16_t)));

    std::mt19937 rng(314159u);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    for (size_t i = 0; i < ELEMS_QKV; ++i) {
        h_Q[i] = f32_to_f16(dist(rng));
        h_K[i] = f32_to_f16(dist(rng));
        h_V[i] = f32_to_f16(dist(rng));
        h_O_4stream[i] = 0;
        h_O_graph[i]   = 0;
    }

    /* Compute CPU FP32 reference */
    WallTimer cpu_timer;
    std::vector<float> ref_out;
    cpu_mha_causal_rope_ref(h_Q, h_K, h_V, ref_out, TOTAL_HEADS, S, D);
    double cpu_ref_ms = cpu_timer.elapsed_ms();

    /* 3. Allocate GPU buffers */
    uint16_t *d_Q = nullptr, *d_K = nullptr, *d_V = nullptr;
    uint16_t *d_Q_rot = nullptr, *d_K_rot = nullptr;
    uint16_t *d_Scores = nullptr, *d_Probs = nullptr, *d_O = nullptr;
    CHECK_CUDA(cudaMalloc((void**)&d_Q,      ELEMS_QKV * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc((void**)&d_K,      ELEMS_QKV * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc((void**)&d_V,      ELEMS_QKV * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc((void**)&d_Q_rot,  ELEMS_QKV * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc((void**)&d_K_rot,  ELEMS_QKV * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc((void**)&d_Scores, ELEMS_SCORES * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc((void**)&d_Probs,  ELEMS_SCORES * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc((void**)&d_O,      ELEMS_QKV * sizeof(uint16_t)));

    /* 4. Create 4 concurrent streams + 4 cuBLAS handles (plus dedicated capture stream) */
    cudaStream_t streams[NUM_STREAMS]{};
    cublasHandle_t blas_handles[NUM_STREAMS]{};
    for (int s = 0; s < NUM_STREAMS; ++s) {
        CHECK_CUDA(cudaStreamCreate(&streams[s]));
        CHECK_CUBLAS(cublasCreate_v2(&blas_handles[s]));
        CHECK_CUBLAS(cublasSetStream_v2(blas_handles[s], streams[s]));
    }

    const float scale_qk = 1.0f / std::sqrt(float(D));
    const float alpha_one = 1.0f;
    const float beta_zero = 0.0f;

    /* Helper to enqueue MHA pipeline on a given stream & slice [head_offset, num_heads) */
    auto enqueue_mha_slice = [&](cudaStream_t st, cublasHandle_t bh,
                                 int head_offset, int num_heads, uint16_t* h_out_base) {
        const size_t qkv_off = size_t(head_offset) * S * D;
        const size_t qkv_elems = size_t(num_heads) * S * D;
        const size_t qkv_bytes = qkv_elems * sizeof(uint16_t);
        const size_t sc_off  = size_t(head_offset) * S * S;

        uint16_t* dQ_s  = d_Q      + qkv_off;
        uint16_t* dK_s  = d_K      + qkv_off;
        uint16_t* dV_s  = d_V      + qkv_off;
        uint16_t* dQr_s = d_Q_rot  + qkv_off;
        uint16_t* dKr_s = d_K_rot  + qkv_off;
        uint16_t* dSc_s = d_Scores + sc_off;
        uint16_t* dPr_s = d_Probs  + sc_off;
        uint16_t* dO_s  = d_O      + qkv_off;

        /* Async pinned H2D */
        CHECK_CUDA(cudaMemcpyAsync(dQ_s, h_Q + qkv_off, qkv_bytes, cudaMemcpyHostToDevice, st));
        CHECK_CUDA(cudaMemcpyAsync(dK_s, h_K + qkv_off, qkv_bytes, cudaMemcpyHostToDevice, st));
        CHECK_CUDA(cudaMemcpyAsync(dV_s, h_V + qkv_off, qkv_bytes, cudaMemcpyHostToDevice, st));

        /* NVRTC RoPE on Q and K */
        int arg_nh = num_heads, arg_s = S, arg_d = D;
        unsigned rope_pairs = unsigned(num_heads * S * (D / 2));
        unsigned rope_bx = 256;
        unsigned rope_gx = (rope_pairs + rope_bx - 1) / rope_bx;
        void* rope_q_args[] = { &dQ_s, &dQr_s, &arg_nh, &arg_s, &arg_d };
        void* rope_k_args[] = { &dK_s, &dKr_s, &arg_nh, &arg_s, &arg_d };
        CHECK_CU(cuLaunchKernel(fn_rope, rope_gx, 1, 1, rope_bx, 1, 1, 0, st, rope_q_args, nullptr));
        CHECK_CU(cuLaunchKernel(fn_rope, rope_gx, 1, 1, rope_bx, 1, 1, 0, st, rope_k_args, nullptr));

        /* Row-major Scores[S, S] = (Q_rot[S, D] @ K_rot[S, D]^T) * scale
         * -> Column-major Scores_cm[S, S] = scale * (K_cm[D, S])^T @ Q_cm[D, S] */
        CHECK_CUBLAS(cublasGemmStridedBatchedEx(
            bh, CUBLAS_OP_T, CUBLAS_OP_N,
            S, S, D,
            &scale_qk,
            dKr_s, CUDA_R_16F, D, static_cast<long long>(S) * D,
            dQr_s, CUDA_R_16F, D, static_cast<long long>(S) * D,
            &beta_zero,
            dSc_s, CUDA_R_16F, S, static_cast<long long>(S) * S,
            num_heads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));

        /* NVRTC Row-Wise Causal Softmax */
        unsigned sm_rows = unsigned(num_heads * S);
        void* sm_args[] = { &dSc_s, &dPr_s, &arg_s };
        CHECK_CU(cuLaunchKernel(fn_softmax, sm_rows, 1, 1, 256, 1, 1, 0, st, sm_args, nullptr));

        /* Row-major O[S, D] = P[S, S] @ V[S, D]
         * -> Column-major O_cm[D, S] = V_cm[D, S] @ P_cm[S, S] */
        CHECK_CUBLAS(cublasGemmStridedBatchedEx(
            bh, CUBLAS_OP_N, CUBLAS_OP_N,
            D, S, S,
            &alpha_one,
            dV_s,  CUDA_R_16F, D, static_cast<long long>(S) * D,
            dPr_s, CUDA_R_16F, S, static_cast<long long>(S) * S,
            &beta_zero,
            dO_s,  CUDA_R_16F, D, static_cast<long long>(S) * D,
            num_heads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));

        /* Async pinned D2H */
        CHECK_CUDA(cudaMemcpyAsync(h_out_base + qkv_off, dO_s, qkv_bytes, cudaMemcpyDeviceToHost, st));
    };

    /* =====================================================================
     * Stage A: 4-Stream Concurrent Async Pinned MHA Pipeline
     * ===================================================================== */
    auto run_4stream_once = [&]() {
        for (int s = 0; s < NUM_STREAMS; ++s) {
            enqueue_mha_slice(streams[s], blas_handles[s],
                              s * HEADS_PER_STREAM, HEADS_PER_STREAM, h_O_4stream);
        }
        for (int s = 0; s < NUM_STREAMS; ++s) {
            CHECK_CUDA(cudaStreamSynchronize(streams[s]));
        }
    };

    /* Warmup 4-stream */
    for (int i = 0; i < 5; ++i) run_4stream_once();

    double max_err_4stream = 0.0;
    for (size_t i = 0; i < ELEMS_QKV; ++i) {
        double got = double(f16_to_f32(h_O_4stream[i]));
        max_err_4stream = std::max(max_err_4stream, std::fabs(got - double(ref_out[i])));
    }

    constexpr int kReplayIters = 100;
    WallTimer t_4stream;
    for (int i = 0; i < kReplayIters; ++i) {
        run_4stream_once();
    }
    double four_stream_ms_per_iter = t_4stream.elapsed_ms() / kReplayIters;

    /* =====================================================================
     * Stage B: Eager Full-Batch vs CUDA Graph Capture & 100x Replay
     * ===================================================================== */
    cudaStream_t cap_stream = streams[0];
    cublasHandle_t cap_blas = blas_handles[0];

    /* Warmup & time 100 eager iterations on cap_stream */
    for (int i = 0; i < 5; ++i) {
        enqueue_mha_slice(cap_stream, cap_blas, 0, TOTAL_HEADS, h_O_graph);
        CHECK_CUDA(cudaStreamSynchronize(cap_stream));
    }
    WallTimer t_eager;
    for (int i = 0; i < kReplayIters; ++i) {
        enqueue_mha_slice(cap_stream, cap_blas, 0, TOTAL_HEADS, h_O_graph);
    }
    CHECK_CUDA(cudaStreamSynchronize(cap_stream));
    double eager_ms_per_iter = t_eager.elapsed_ms() / kReplayIters;

    /* Clear device & pinned output buffers BEFORE capture so replay CANNOT pass on stale data! */
    CHECK_CUDA(cudaMemset(d_Scores, 0, ELEMS_SCORES * sizeof(uint16_t)));
    CHECK_CUDA(cudaMemset(d_Probs,  0, ELEMS_SCORES * sizeof(uint16_t)));
    CHECK_CUDA(cudaMemset(d_O,      0, ELEMS_QKV * sizeof(uint16_t)));
    std::memset(h_O_graph, 0, ELEMS_QKV * sizeof(uint16_t));
    CHECK_CUDA(cudaDeviceSynchronize());

    /* Capture full MHA pipeline into cudaGraph_t */
    cudaGraph_t mha_graph = nullptr;
    cudaGraphExec_t mha_graph_exec = nullptr;
    CHECK_CUDA(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeGlobal));
    enqueue_mha_slice(cap_stream, cap_blas, 0, TOTAL_HEADS, h_O_graph);
    CHECK_CUDA(cudaStreamEndCapture(cap_stream, &mha_graph));
    CHECK_CUDA(cudaGraphInstantiate(&mha_graph_exec, mha_graph, 0));

    /* Zero device & host output buffers AGAIN after capture to prove cudaGraphLaunch executes every op! */
    CHECK_CUDA(cudaMemset(d_O, 0, ELEMS_QKV * sizeof(uint16_t)));
    std::memset(h_O_graph, 0, ELEMS_QKV * sizeof(uint16_t));
    CHECK_CUDA(cudaDeviceSynchronize());

    /* Warmup 1 graph launch and verify numerical accuracy immediately */
    CHECK_CUDA(cudaGraphLaunch(mha_graph_exec, cap_stream));
    CHECK_CUDA(cudaStreamSynchronize(cap_stream));

    double max_err_graph = 0.0;
    for (size_t i = 0; i < ELEMS_QKV; ++i) {
        double got = double(f16_to_f32(h_O_graph[i]));
        max_err_graph = std::max(max_err_graph, std::fabs(got - double(ref_out[i])));
    }

    /* Replay 100 iterations via cudaGraphLaunch! */
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));

    WallTimer t_graph;
    CHECK_CUDA(cudaEventRecord(ev0, cap_stream));
    for (int i = 0; i < kReplayIters; ++i) {
        CHECK_CUDA(cudaGraphLaunch(mha_graph_exec, cap_stream));
    }
    CHECK_CUDA(cudaEventRecord(ev1, cap_stream));
    CHECK_CUDA(cudaEventSynchronize(ev1));
    CHECK_CUDA(cudaStreamSynchronize(cap_stream));
    double graph_wall_ms = t_graph.elapsed_ms() / kReplayIters;
    float graph_evt_ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&graph_evt_ms, ev0, ev1));
    double graph_ms_per_iter = (graph_evt_ms > 0.0f) ? (double(graph_evt_ms) / kReplayIters) : graph_wall_ms;

    /* Re-verify output after 100th CUDA Graph replay */
    double max_err_graph_100 = 0.0;
    for (size_t i = 0; i < ELEMS_QKV; ++i) {
        double got = double(f16_to_f32(h_O_graph[i]));
        max_err_graph_100 = std::max(max_err_graph_100, std::fabs(got - double(ref_out[i])));
    }
    max_err_graph = std::max(max_err_graph, max_err_graph_100);

    /* Total MHA FLOPs per iteration:
     *   Q @ K^T: 2 * B * H * S * S * D
     *   P @ V  : 2 * B * H * S * D * S
     *   RoPE + Softmax: 2 * B * H * S * (D/2) * 6 + B * H * S * S * 5
     */
    const double gemm_flops = 4.0 * double(TOTAL_HEADS) * double(S) * double(S) * double(D);
    const double total_mha_flops = gemm_flops +
                                   2.0 * double(TOTAL_HEADS) * double(S) * double(D / 2) * 6.0 +
                                   double(TOTAL_HEADS) * double(S) * double(S) * 5.0;
    const double best_ms = std::min({ four_stream_ms_per_iter, eager_ms_per_iter, graph_ms_per_iter });
    const double graph_effective_tflops = (total_mha_flops / (graph_ms_per_iter * 1e-3)) / 1e12;
    const double eager_effective_tflops = (total_mha_flops / (eager_ms_per_iter * 1e-3)) / 1e12;
    const double peak_effective_tflops  = (total_mha_flops / (best_ms * 1e-3)) / 1e12;
    const double graph_vs_eager_speedup = eager_ms_per_iter / std::max(graph_ms_per_iter, 1e-9);

    const bool pass = (max_err_4stream < 3e-3) && (max_err_graph < 3e-3) &&
                      std::isfinite(graph_ms_per_iter) && (graph_ms_per_iter > 0.0);

    std::printf("  NVRTC Compile       : %.2f ms\n", nvrtc_ms);
    std::printf("  4-Stream Async MHA  : %.4f ms/iter | max_abs_err=%.3e (< 3.00e-03)\n",
                four_stream_ms_per_iter, max_err_4stream);
    std::printf("  Eager Single-Stream : %.4f ms/iter | %.3f TFLOPS\n",
                eager_ms_per_iter, eager_effective_tflops);
    std::printf("  CUDA Graph (100x)   : %.4f ms/iter | %.3f TFLOPS (%.2fx vs eager) | max_abs_err=%.3e (< 3.00e-03)\n",
                graph_ms_per_iter, graph_effective_tflops, graph_vs_eager_speedup, max_err_graph);
    std::printf("  Result              : %s\n", pass ? "PASS" : "FAIL");

    std::ostringstream js;
    js << std::fixed << std::setprecision(4);
    js << "{\n"
       << "  \"app\": \"app_mha_graph_pipeline\",\n"
       << "  \"title\": \"4-Stream Async Pinned FP16 MHA + CUDA Graph 100x Replay\",\n"
       << "  \"status\": \"" << (pass ? "PASS" : "FAIL") << "\",\n"
       << "  \"device\": \"" << json_escape(dev_name) << "\",\n"
       << "  \"shape\": {\"B\": " << B << ", \"H\": " << H << ", \"S\": " << S << ", \"D\": " << D << "},\n"
       << "  \"graph_replay_iters\": " << kReplayIters << ",\n"
       << "  \"nvrtc_compile_ms\": " << nvrtc_ms << ",\n"
       << "  \"cpu_ref_ms\": " << cpu_ref_ms << ",\n"
       << "  \"four_stream_ms_per_iter\": " << four_stream_ms_per_iter << ",\n"
       << "  \"eager_ms_per_iter\": " << eager_ms_per_iter << ",\n"
       << "  \"graph_ms_per_iter\": " << graph_ms_per_iter << ",\n"
       << "  \"graph_wall_ms_per_iter\": " << graph_wall_ms << ",\n"
       << "  \"graph_vs_eager_speedup_x\": " << graph_vs_eager_speedup << ",\n"
       << "  \"eager_effective_tflops\": " << eager_effective_tflops << ",\n"
       << "  \"graph_effective_tflops\": " << graph_effective_tflops << ",\n"
       << "  \"peak_effective_tflops\": " << peak_effective_tflops << ",\n"
       << std::scientific << std::setprecision(6)
       << "  \"four_stream_max_abs_err\": " << max_err_4stream << ",\n"
       << "  \"graph_max_abs_err\": " << max_err_graph << ",\n"
       << "  \"max_abs_err\": " << std::max(max_err_4stream, max_err_graph) << "\n"
       << "}\n";
    if (!write_text_file(json_out, js.str())) return 2;

    CHECK_CUDA(cudaEventDestroy(ev0));
    CHECK_CUDA(cudaEventDestroy(ev1));
    CHECK_CUDA(cudaGraphExecDestroy(mha_graph_exec));
    CHECK_CUDA(cudaGraphDestroy(mha_graph));
    for (int s = 0; s < NUM_STREAMS; ++s) {
        CHECK_CUBLAS(cublasDestroy_v2(blas_handles[s]));
        CHECK_CUDA(cudaStreamDestroy(streams[s]));
    }
    for (void* p : { (void*)d_Q, (void*)d_K, (void*)d_V, (void*)d_Q_rot, (void*)d_K_rot,
                     (void*)d_Scores, (void*)d_Probs, (void*)d_O }) {
        if (p) CHECK_CUDA(cudaFree(p));
    }
    for (void* hp : { (void*)h_Q, (void*)h_K, (void*)h_V, (void*)h_O_4stream, (void*)h_O_graph }) {
        if (hp) CHECK_CUDA(cudaFreeHost(hp));
    }
    CHECK_CU(cuModuleUnload(mod));

    return pass ? 0 : 1;
}
