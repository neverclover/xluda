/*
 * GDN prep BTHD/BHTD -> head-first FP32 fused preprocessing kernel (production).
 *
 * One ESIMD launch replacing the eager transpose/contiguous + two 5-op L2 norm chains
 * + scale multiply chain in ssm_shim._gdr_prep_inputs for eligible FP32 inputs.
 *
 * Inputs (FP32, contiguous, K,V in [1,64]):
 *   q, k : [B, T, H_q, K] when (flags & 2)==0 (BTHD), or [B, H_q, T, K] when (flags & 2)!=0 (head-first)
 *   v    : [B, T, H_v, V] or [B, H_v, T, V] likewise
 *   g,b  : [B, T, H_g] or [B, H_g, T] likewise (caller squeezes trailing singleton dim)
 * Outputs (always FP32 head-first contiguous):
 *   qh, kh : [B, H_v, T, K]  (qh L2-normed + scaled by scale when flags&1; kh L2-normed only, no scale)
 *   vh     : [B, H_v, T, V]
 *   gh, bh : [B, H_v, T]
 *
 * Source head mapping: s = h_out / (H_v / H_src), matching repeat_interleave.
 * Flat Level Zero ABI (19 args): sig = "p"*10 + "i"*7 + "fi"
 *   p: q, k, v, g, beta, qh_out, kh_out, vh_out, gh_out, bh_out (10)
 *   i: B, T, H_q, H_v, H_g, K, V (7)
 *   f: scale (1)
 *   i: flags (1)  bit0 = L2 normalize q/k; bit1 = input is head-first (BHTD); other bits 0
 * Geometry: gx = B * H_v * T workgroups, bx = 32 items/workgroup.
 */
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstddef>
#include <cstdint>

namespace es = sycl::ext::intel::esimd;

struct GdnPrepBthdF32Kernel {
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
        const bool valid = (b < B) && (h_out < H_v) && (t < T);
        if (valid) {
            const bool hf = (flags & 2) != 0;
            const int h_q = h_out / (H_v / H_q);
            const int h_g = h_out / (H_v / H_g);
            const size_t bz = static_cast<size_t>(b);
            const size_t tz = static_cast<size_t>(t);
            const size_t Tz = static_cast<size_t>(T);
            const size_t Hqz = static_cast<size_t>(H_q);
            const size_t Hvz = static_cast<size_t>(H_v);
            const size_t Hgz = static_cast<size_t>(H_g);
            const size_t Kz = static_cast<size_t>(K);
            const size_t Vz = static_cast<size_t>(V);
            const size_t hqz = static_cast<size_t>(h_q);
            const size_t hgz = static_cast<size_t>(h_g);

            const size_t qk_src_row = hf ? ((bz * Hqz + hqz) * Tz + tz) : ((bz * Tz + tz) * Hqz + hqz);
            const size_t v_src_row = hf ? ((bz * Hvz + static_cast<size_t>(h_out)) * Tz + tz)
                                        : ((bz * Tz + tz) * Hvz + static_cast<size_t>(h_out));
            const size_t g_src_row = hf ? ((bz * Hgz + hgz) * Tz + tz) : ((bz * Tz + tz) * Hgz + hgz);
            const size_t qk_src_base = qk_src_row * Kz;
            const size_t v_src_base = v_src_row * Vz;

            const int c0 = lid;
            const int c1 = lid + 32;
            const bool c0ok = c0 < K;
            const bool c1ok = c1 < K;

            float q0 = 0.0f, q1 = 0.0f, k0 = 0.0f, k1 = 0.0f;
            if (c0ok) { q0 = q[qk_src_base + static_cast<size_t>(c0)]; k0 = k[qk_src_base + static_cast<size_t>(c0)]; }
            if (c1ok) { q1 = q[qk_src_base + static_cast<size_t>(c1)]; k1 = k[qk_src_base + static_cast<size_t>(c1)]; }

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

            const size_t hf_row = (bz * Hvz + static_cast<size_t>(h_out)) * Tz + tz;
            const size_t qk_dst_base = hf_row * Kz;
            if (c0ok) {
                qh_out[qk_dst_base + static_cast<size_t>(c0)] = (q0 * inv_q) * scale;
                kh_out[qk_dst_base + static_cast<size_t>(c0)] = k0 * inv_k;
            }
            if (c1ok) {
                qh_out[qk_dst_base + static_cast<size_t>(c1)] = (q1 * inv_q) * scale;
                kh_out[qk_dst_base + static_cast<size_t>(c1)] = k1 * inv_k;
            }

            const size_t v_dst_base = hf_row * Vz;
            #pragma clang loop unroll(disable)
            for (int c = lid; c < V; c += BX) {
                vh_out[v_dst_base + static_cast<size_t>(c)] = v[v_src_base + static_cast<size_t>(c)];
            }

            if (lid == 0) {
                gh_out[hf_row] = g[g_src_row];
                bh_out[hf_row] = beta[g_src_row];
            }
        }
    }
};

void host_launch_gdn_prep_bthd_f32(
    sycl::queue& q,
    const float* qp, const float* kp, const float* vp, const float* gp, const float* bp,
    float* qo, float* ko, float* vo, float* go, float* bo,
    int B, int T, int H_q, int H_v, int H_g, int K, int V, float scale, int flags) {
    constexpr size_t BX = GdnPrepBthdF32Kernel::BX;
    const size_t gx = static_cast<size_t>(B) * static_cast<size_t>(H_v) * static_cast<size_t>(T);
    q.submit([&](sycl::handler& h) {
        h.parallel_for<GdnPrepBthdF32Kernel>(
            sycl::nd_range<1>(sycl::range<1>(gx * BX), sycl::range<1>(BX)),
            GdnPrepBthdF32Kernel{qp, kp, vp, gp, bp, qo, ko, vo, go, bo,
                                 B, T, H_q, H_v, H_g, K, V, scale, flags});
    });
}
