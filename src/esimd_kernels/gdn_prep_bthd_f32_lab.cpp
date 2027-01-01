/*
 * GDN prep BTHD -> head-first FP32 fused preprocessing lab (one ESIMD launch).
 *
 * Replaces ssm_shim._gdr_prep_inputs chain (5 transpose-contiguous copies +
 * two 5-op L2 normalize chains + scale multiply + final layout copy) with one
 * kernel launch producing all five head-first FP32 buffers directly.
 *
 * Inputs (contiguous):
 *   q, k : FP32 BTHD [B, T, H_q, K]   (H_q == H_k)
 *   v    : FP32 BTHD [B, T, H_v, V]   (H_v % H_q == 0 for GQA head repeat)
 *   g,b  : FP32 [B, T, H_g]           (H_v % H_g == 0; H_g is H_q or H_v)
 * Outputs (contiguous, head-first):
 *   qh, kh : FP32 [B, H_v, T, K]
 *   vh     : FP32 [B, H_v, T, V]
 *   gh, bh : FP32 [B, H_v, T]
 *
 * Math matches ssm_shim._gdr_prep_inputs + _align_gqa_heads:
 *   head map for output h in [0, H_v): h_src = h / (H_v / H_src_heads)
 *   (repeat_interleave semantics); L2 flag bit0: qh uses rsqrt(sum(x*x)+1e-6)
 *   then * scale; kh uses rsqrt(sum(x*x)+1e-6) without scale; when bit0 is 0
 *   qh is raw q * scale and kh is raw k.
 *
 * Flat Level Zero ABI (19 args): sig = "p"*10 + "i"*7 + "fi"
 *   p: q, k, v, g, beta, qh_out, kh_out, vh_out, gh_out, bh_out (10)
 *   i: B, T, H_q, H_v, H_g, K, V (7)
 *   f: scale (1)
 *   i: flags (1)
 * Geometry: gx = B * H_v * T workgroups, bx = 32 items/workgroup.
 * SLM = 256 B (32 q partial sums + 32 k partial sums); spill = 0 target.
 */
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>

namespace es = sycl::ext::intel::esimd;

struct GdnPrepBthdF32LabKernel {
    static constexpr int BX = 32;
    const float* q;
    const float* k;
    const float* v;
    const float* g;
    const float* beta;
    float* qh_out;
    float* kh_out;
    float* vh_out;
    float* gh_out;
    float* bh_out;
    int B;
    int T;
    int H_q;
    int H_v;
    int H_g;
    int K;
    int V;
    float scale;
    int flags;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<256>();
        const int gid = static_cast<int>(it.get_group(0));
        const int lid = static_cast<int>(it.get_local_id(0));
        const int hvt = H_v * T;
        const int b = gid / hvt;
        const int rem = gid - b * hvt;
        const int h_out = rem / T;
        const int t = rem - h_out * T;
        const bool valid = (b < B) && (t < T) && (h_out < H_v);
        if (valid) {
            const int h_q = h_out / (H_v / H_q);
            const int h_g = h_out / (H_v / H_g);
            const size_t qk_src_row = (static_cast<size_t>(b) * static_cast<size_t>(T) + static_cast<size_t>(t))
                                      * static_cast<size_t>(H_q) + static_cast<size_t>(h_q);
            const size_t qk_src_base = qk_src_row * static_cast<size_t>(K);
            const int c0 = lid;
            const int c1 = lid + 32;
            const bool c0ok = c0 < K;
            const bool c1ok = c1 < K;

            float q0 = 0.0f, q1 = 0.0f, k0 = 0.0f, k1 = 0.0f;
            if (c0ok) { q0 = q[qk_src_base + c0]; k0 = k[qk_src_base + c0]; }
            if (c1ok) { q1 = q[qk_src_base + c1]; k1 = k[qk_src_base + c1]; }

            const float sq0 = c0ok ? q0 * q0 : 0.0f;
            const float sq1 = c1ok ? q1 * q1 : 0.0f;
            const float sk0 = c0ok ? k0 * k0 : 0.0f;
            const float sk1 = c1ok ? k1 * k1 : 0.0f;
            es::slm_scalar_store<float>(lid * sizeof(float), sq0 + sq1);
            es::slm_scalar_store<float>((32 + lid) * sizeof(float), sk0 + sk1);
            es::barrier();

            float sumq = 0.0f;
            float sumk = 0.0f;
            #pragma clang loop unroll(disable)
            for (int j = 0; j < 32; ++j) {
                sumq += es::slm_scalar_load<float>(j * sizeof(float));
                sumk += es::slm_scalar_load<float>((32 + j) * sizeof(float));
            }

            float inv_q = 1.0f;
            float inv_k = 1.0f;
            if (flags & 1) {
                inv_q = es::rsqrt(sumq + 1e-6f);
                inv_k = es::rsqrt(sumk + 1e-6f);
            }

            const size_t hf_row = (static_cast<size_t>(b) * static_cast<size_t>(H_v) + static_cast<size_t>(h_out))
                                  * static_cast<size_t>(T) + static_cast<size_t>(t);
            const size_t qk_dst_base = hf_row * static_cast<size_t>(K);
            if (c0ok) {
                qh_out[qk_dst_base + c0] = (q0 * inv_q) * scale;
                kh_out[qk_dst_base + c0] = k0 * inv_k;
            }
            if (c1ok) {
                qh_out[qk_dst_base + c1] = (q1 * inv_q) * scale;
                kh_out[qk_dst_base + c1] = k1 * inv_k;
            }

            const size_t v_src_base = (static_cast<size_t>(b) * static_cast<size_t>(T) + static_cast<size_t>(t))
                                      * static_cast<size_t>(H_v) * static_cast<size_t>(V)
                                      + static_cast<size_t>(h_out) * static_cast<size_t>(V);
            const size_t v_dst_base = hf_row * static_cast<size_t>(V);
            #pragma clang loop unroll(disable)
            for (int c = lid; c < V; c += BX) {
                vh_out[v_dst_base + c] = v[v_src_base + c];
            }

            if (lid == 0) {
                const size_t g_src_idx = (static_cast<size_t>(b) * static_cast<size_t>(T) + static_cast<size_t>(t))
                                         * static_cast<size_t>(H_g) + static_cast<size_t>(h_g);
                gh_out[hf_row] = g[g_src_idx];
                bh_out[hf_row] = beta[g_src_idx];
            }
        }
    }
};

void host_launch_gdn_prep_bthd_f32_lab(
    sycl::queue& q,
    const float* qp, const float* kp, const float* vp, const float* gp, const float* bp,
    float* qo, float* ko, float* vo, float* go, float* bo,
    int B, int T, int H_q, int H_v, int H_g, int K, int V, float scale, int flags) {
    constexpr size_t BX = GdnPrepBthdF32LabKernel::BX;
    const size_t gx = static_cast<size_t>(B) * static_cast<size_t>(H_v) * static_cast<size_t>(T);
    q.submit([&](sycl::handler& h) {
        h.parallel_for<GdnPrepBthdF32LabKernel>(
            sycl::nd_range<1>(sycl::range<1>(gx * BX), sycl::range<1>(BX)),
            GdnPrepBthdF32LabKernel{qp, kp, vp, gp, bp, qo, ko, vo, go, bo,
                                    B, T, H_q, H_v, H_g, K, V, scale, flags});
    });
}
