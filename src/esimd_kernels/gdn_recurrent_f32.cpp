/*
 * DG2 FP32 recurrent gated delta rule with runtime K_dim/V_dim in [1, 64].
 * Promoted and generalized from gdn_recurrent_lab.cpp (Wave N1 Track 2C lab).
 *
 * Flat Level Zero ABI (12 args, sig = "pppppppp" + "iiii"):
 *   0 const float* q       contiguous FP32 [B,H,T,K_dim] (already scaled/normalized by caller)
 *   1 const float* k       contiguous FP32 [B,H,T,K_dim]
 *   2 const float* v       contiguous FP32 [B,H,T,V_dim]
 *   3 const float* g       contiguous FP32 [B,H,T] log decay (gt = exp(g))
 *   4 const float* beta    contiguous FP32 [B,H,T]
 *   5 const float* h0      contiguous FP32 [B,H,K_dim,V_dim] (read only when flags & 1)
 *   6 float* out           contiguous FP32 [B,H,T,V_dim]
 *   7 float* h_final       contiguous FP32 [B,H,K_dim,V_dim] (written only when flags & 2)
 *   8 int T (>=1)   9 int K_dim (1..64)   10 int V_dim (1..64)   11 int flags
 * Launch geometry: bx = 64, gx = B * H (workgroup count computed by host caller).
 * Launch bx = 64, gx = B * H. One workgroup per (b, h) head; work-item lid exclusively
 * owns SLM state column S[:, lid] for all 64 SLM rows (row stride fixed at 64 floats),
 * so no cross-thread reduction on state is needed. Unconditional barriers sit outside
 * all lane guards: after vector staging, between Pass 1 state decay stores and Pass 2
 * state reload/update loads (prevents cross-loop SLM store-to-load reordering), and
 * after output stores before next-step vector staging.
 * SLM = 64*64*4 state (16384 B) + 4*256 B vector slots = 17408 B (17 KiB).
 */
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>

namespace es = sycl::ext::intel::esimd;

struct gdn_recurrent_f32 {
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
    int T;
    int K_dim;
    int V_dim;
    int flags;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<SLM_BYTES>();
        const int bh = static_cast<int>(it.get_group(0));
        const uint32_t lid = it.get_local_id(0);
        const uint32_t kdim = static_cast<uint32_t>(K_dim);
        const uint32_t vdim = static_cast<uint32_t>(V_dim);
        const bool col_active = lid < vdim;
        const bool load_h0 = (flags & 1) != 0;
        const uint32_t col_byte = lid * sizeof(float);
        const size_t first_step = static_cast<size_t>(bh) * static_cast<size_t>(T);
        const size_t state_head = static_cast<size_t>(bh) * kdim * vdim;

        // Deterministic full-column SLM init (all 64 rows initialized to 0 or h0).
        for (uint32_t kk = 0; kk < BX; ++kk) {
            float s = 0.0f;
            if (kk < kdim && col_active && load_h0) {
                s = h0[state_head + static_cast<size_t>(kk) * vdim + lid];
            }
            es::slm_scalar_store<float>(kk * ROW_BYTES + col_byte, s);
        }
        es::barrier();

        for (int t = 0; t < T; ++t) {
            const size_t step = first_step + static_cast<size_t>(t);
            const size_t qk_base = step * kdim;
            const size_t v_base = step * vdim;
            if (lid < kdim) {
                es::slm_scalar_store<float>(Q_BASE + col_byte, q[qk_base + lid]);
                es::slm_scalar_store<float>(K_BASE + col_byte, k[qk_base + lid]);
            }
            if (col_active) {
                es::slm_scalar_store<float>(V_BASE + col_byte, v[v_base + lid]);
            }
            es::barrier();

            float u = 0.0f;
            if (col_active) {
                const float gt = es::exp(g[step]);
                const float bt = beta[step];
                float vp = 0.0f;
#pragma clang loop unroll(disable)
                for (uint32_t kk = 0; kk < kdim; ++kk) {
                    const uint32_t pos = kk * ROW_BYTES + col_byte;
                    const float s = es::slm_scalar_load<float>(pos) * gt;
                    es::slm_scalar_store<float>(pos, s);
                    const float kv = es::slm_scalar_load<float>(K_BASE + kk * sizeof(float));
                    vp += kv * s;
                }
                u = bt * (es::slm_scalar_load<float>(V_BASE + col_byte) - vp);
            }
            // Explicit SLM memory fence + execution barrier separating Pass 1 stores from Pass 2 loads.
            es::barrier();

            if (col_active) {
                float acc = 0.0f;
#pragma clang loop unroll(disable)
                for (uint32_t kk = 0; kk < kdim; ++kk) {
                    const uint32_t pos = kk * ROW_BYTES + col_byte;
                    float s = es::slm_scalar_load<float>(pos);
                    const float kv = es::slm_scalar_load<float>(K_BASE + kk * sizeof(float));
                    s += kv * u;
                    es::slm_scalar_store<float>(pos, s);
                    const float qv = es::slm_scalar_load<float>(Q_BASE + kk * sizeof(float));
                    acc += qv * s;
                }
                out[v_base + lid] = acc;
            }
            es::barrier();
        }

        if ((flags & 2) && col_active) {
            for (uint32_t kk = 0; kk < kdim; ++kk) {
                h_final[state_head + static_cast<size_t>(kk) * vdim + lid] =
                    es::slm_scalar_load<float>(kk * ROW_BYTES + col_byte);
            }
        }
    }
};

void host_launch_gdn_recurrent_f32(
    sycl::queue& queue, const float* q, const float* k, const float* v,
    const float* g, const float* beta, const float* h0, float* out,
    float* h_final, int gx_workgroups, int T, int K_dim, int V_dim, int flags) {
    constexpr size_t bx = gdn_recurrent_f32::BX;
    const size_t gx = static_cast<size_t>(gx_workgroups);
    queue.submit([&](sycl::handler& h) {
        h.parallel_for<gdn_recurrent_f32>(
            sycl::nd_range<1>(sycl::range<1>(gx * bx), sycl::range<1>(bx)),
            gdn_recurrent_f32{q, k, v, g, beta, h0, out, h_final, T, K_dim, V_dim, flags});
    });
}
