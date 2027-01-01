/*
 * Track 2C, DG2 FP32 recurrent gated delta rule, D_k = D_v = 64.
 * Launch once with gx = B * H, bx = 64 and T >= 1. Flat Level Zero ABI
 *     q, k, v, g, beta, h0, out, h_final, B, H, T, flags
 * All buffers are contiguous. Vectors have shape [B,H,T,64], scalar gates
 * [B,H,T] and states [B,H,64,64] in key-major order. Pass valid, separate
 * output buffers. Bit 0 selects h0 over zeros. Bit 1 enables h_final.
 *
 * Each group advances one head through time. Work-item lid owns column
 * S[:,lid] for the whole sequence. Two passes over that column first decay
 * S by exp(g) and predict v, then apply the rank-one correction and read
 * the result with q. Block loads fetch 16 adjacent key or query elements
 * at once. The state stays in SLM and needs no cross-thread reduction.
 * SLM holds 16 KiB of state and four 256-byte slots (last slot reserved).
 *
 * From the repository root, use xpu-daily under gpu_lock for the full suite
 *   python -B -X utf8 -m unittest discover -s tests/esimd_bridge -p test_gdn_recurrent_lab.py -v
 * Append -k test_stress_ to check scalar state traces, beta endpoints, 512
 * undecayed steps, ten sequence lengths on one handle and a 128-group grid.
 * Every case checks the 12-argument ABI, SLM size and zero spill. To prebuild
 * outside the lock, add tests/esimd_bridge to the Python search path and call
 * test_gdn_recurrent_lab.ensure_compiled(). Use the same GDN_LAB_BUILD_ROOT
 * for both commands to share an isolated cache of device build products.
 * Sample A770 run with B=4, H=8, T=256, flags=3 and one sync per timed batch
 *     20 native launches averaged 2346.50 us, 5 Python calls averaged
 *     303.771 ms (129.46x). Level Zero reported 17408 local bytes, zero spill.
 */
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>

namespace es = sycl::ext::intel::esimd;

struct GdnRecurrentF32LabKernel {
    static constexpr uint32_t BX = 64;
    static constexpr uint32_t TILE = 16;
    static_assert(BX % TILE == 0);
    static constexpr uint32_t ROW_BYTES = BX * sizeof(float);
    static constexpr uint32_t Q_BASE = BX * ROW_BYTES;
    static constexpr uint32_t K_BASE = Q_BASE + ROW_BYTES;
    static constexpr uint32_t V_BASE = K_BASE + ROW_BYTES;
    static constexpr uint32_t SLM_BYTES = Q_BASE + 4 * ROW_BYTES;
    static_assert(SLM_BYTES == 17408);

    const float* q;
    const float* k;
    const float* v;
    const float* g;
    const float* beta;
    const float* h0;
    float* out;
    float* h_final;
    int B;
    int H;
    int T;
    int flags;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<SLM_BYTES>();
        const int bh = static_cast<int>(it.get_group(0));
        const int b = bh / H;
        const int h_idx = bh % H;
        const uint32_t lid = it.get_local_id(0);
        const uint32_t col = lid * sizeof(float);
        const size_t first = (static_cast<size_t>(b) * H + h_idx) * T;
        const size_t state_col = static_cast<size_t>(bh) * BX * BX + lid;

        // Keep both dimensions live in the flat ABI without exiting a group.
        const bool load_h0 = (flags & 1) && b < B;
        for (uint32_t kk = 0; kk < BX; ++kk) {
            const float s = load_h0 ? h0[state_col + kk * BX] : 0.0f;
            es::slm_scalar_store<float>(kk * ROW_BYTES + col, s);
        }
        es::barrier();

        for (int t = 0; t < T; ++t) {
            const size_t step = first + t;
            const size_t index = step * BX + lid;
            es::slm_scalar_store<float>(Q_BASE + col, q[index]);
            es::slm_scalar_store<float>(K_BASE + col, k[index]);
            es::slm_scalar_store<float>(V_BASE + col, v[index]);
            es::barrier();

            const float gt = es::exp(g[step]);
            const float bt = beta[step];
            float vp = 0.0f;
            // Read contiguous keys in small blocks. State accesses and the
            // accumulation stay in ascending key order within this column.
            for (uint32_t kk = 0; kk < BX; kk += TILE) {
                const auto keys = es::slm_block_load<float, TILE>(K_BASE + kk * sizeof(float));
#pragma unroll
                for (uint32_t i = 0; i < TILE; ++i) {
                    const uint32_t pos = (kk + i) * ROW_BYTES + col;
                    const float s = es::slm_scalar_load<float>(pos) * gt;
                    es::slm_scalar_store<float>(pos, s);
                    vp += keys[i] * s;
                }
            }
            const float u = bt * (es::slm_scalar_load<float>(V_BASE + col) - vp);

            float acc = 0.0f;
            for (uint32_t kk = 0; kk < BX; kk += TILE) {
                const auto keys = es::slm_block_load<float, TILE>(K_BASE + kk * sizeof(float));
                const auto queries = es::slm_block_load<float, TILE>(Q_BASE + kk * sizeof(float));
#pragma unroll
                for (uint32_t i = 0; i < TILE; ++i) {
                    const uint32_t pos = (kk + i) * ROW_BYTES + col;
                    float s = es::slm_scalar_load<float>(pos);
                    s += keys[i] * u;
                    es::slm_scalar_store<float>(pos, s);
                    acc += queries[i] * s;
                }
            }
            out[index] = acc;
            // All readers must finish before any lane stages the next step.
            es::barrier();
        }

        if (flags & 2) {
            for (uint32_t kk = 0; kk < BX; ++kk) {
                h_final[state_col + kk * BX] = es::slm_scalar_load<float>(kk * ROW_BYTES + col);
            }
        }
    }
};

void host_launch_gdn_recurrent_lab(
    sycl::queue& queue, const float* q, const float* k, const float* v,
    const float* g, const float* beta, const float* h0, float* out,
    float* h_final, int B, int H, int T, int flags) {
    constexpr size_t bx = GdnRecurrentF32LabKernel::BX;
    const size_t gx = static_cast<size_t>(B) * H;
    queue.submit([&](sycl::handler& h) {
        h.parallel_for<GdnRecurrentF32LabKernel>(
            sycl::nd_range<1>(sycl::range<1>(gx * bx), sycl::range<1>(bx)),
            GdnRecurrentF32LabKernel{q, k, v, g, beta, h0, out, h_final, B, H, T, flags});
    });
}
