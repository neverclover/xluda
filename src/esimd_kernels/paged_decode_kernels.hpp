#pragma once

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>
#include <limits>

namespace es = sycl::ext::intel::esimd;

// Shared ESIMD paged decode SDPA implementation.
// Launch mapping (pure Level Zero):
//   zeKernelSetGroupSize(zk, BX, 1, 1) with BX = 64 (fixed).
//   zeCommandListAppendLaunchKernel(..., gx = B * num_heads_q, gy = 1, gz = 1).
//   Work-group `grp` computes Q head (b = grp / Hq, h = grp % Hq) and writes O[grp, :].
//
// Parallel decomposition:
//   Each of the BX work-items (1 ESIMD thread each) owns tokens
//     t = lid, lid + BX, lid + 2*BX, ...
//   and the full head_dim D in thread-local SIMD registers (D/32 vectors of 32 floats).
//   Online softmax (m, l, acc) runs independently per thread with zero barriers inside
//   the KV scan loop. Paged K/V rows are fetched via seq_lens/indptr/indices on device.
//
// Final cross-thread merge (4 work-group barriers, all group-uniform):
//   1) Store per-thread m_j and l_j to SLM; compute M_all = max_j m_j,
//      w_j = exp(m_j - M_all), L_all = sum_j w_j * l_j, and per-thread w_own = exp(m - M_all).
//      Rescale local acc by w_own, store rescaled acc_j[0..D) to SLM.
//   2) Each thread sums NCHUNK (=D/32) strided contributors for one 32-wide
//      output chunk (chunk_id = lid / NGROUP, group_j = lid % NGROUP, NGROUP = BX/NCHUNK)
//      of the already-weighted acc_j vectors, then stores its 32-float partial vector to SLM.
//   3) Threads lid < NCHUNK sum the NGROUP partial vectors for chunk `lid`, divide by
//      L_all, convert to FP16 and store 32 contiguous halves to O.
//
// SLM byte layout (BX = 64):
//   [0,     256) : m_j   (M_OFF = 0)
//   [256,   512) : l_j   (L_OFF = BX*4)
//   [512,  1024) : reserved padding (keeps ACC_OFF 1024-byte aligned)
//   [1024,  1024 + BX*D*4) : rescaled acc_j / reduction partials (ACC_OFF = 1024)
//   Total SLM = 33792 B for D=128 (33 KiB), 17408 B for D=64 (17 KiB).

template <int HEAD_DIM>
struct PagedDecodeF16Kernel {
    const sycl::half* q_ptr;        /* arg 0 */
    const sycl::half* k_cache_ptr;  /* arg 1 */
    const sycl::half* v_cache_ptr;  /* arg 2 */
    sycl::half* out_ptr;            /* arg 3 */
    const int* seq_lens_ptr;        /* arg 4 */
    const int* indptr_ptr;          /* arg 5 */
    const int* indices_ptr;         /* arg 6 */
    int page_size;                  /* arg 7 */
    int layout_is_hnd;              /* arg 8 */
    int num_heads_q;                /* arg 9 */
    int num_heads_kv;               /* arg 10 */
    float scale;                    /* arg 11 */

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int D = HEAD_DIM;
        constexpr int BX = 64;
        constexpr int NCHUNK = D / 32;
        constexpr int NGROUP = BX / NCHUNK;
        constexpr uint32_t M_OFF = 0;
        constexpr uint32_t L_OFF = BX * 4;
        constexpr uint32_t ACC_OFF = 1024;
        constexpr uint32_t SLM_BYTES = ACC_OFF + BX * D * 4;
        static_assert(BX % NCHUNK == 0, "BX must be divisible by NCHUNK");
        static_assert(SLM_BYTES <= 65536, "SLM budget exceeded");
        es::slm_init<SLM_BYTES>();

        const uint32_t lid = (uint32_t)it.get_local_id(0);
        const uint32_t grp = (uint32_t)it.get_group(0);
        const int b = (int)(grp / (uint32_t)num_heads_q);
        const int h = (int)(grp % (uint32_t)num_heads_q);
        const float sc = scale > 0.0f
            ? scale
            : (D == 128 ? 0.08838834764831845f : 0.125f);
        const int sk = seq_lens_ptr[b];
        const int ps_i = page_size;
        sycl::half* out_row = out_ptr + (size_t)grp * D;

        if (sk <= 0 || ps_i <= 0) {
            if (lid < (uint32_t)NCHUNK) {
                es::simd<sycl::half, 32> z((sycl::half)0.0f);
                es::block_store<sycl::half, 32>(
                    out_row + lid * 32u, z, es::properties{es::alignment<64>});
            }
            return;
        }

        const size_t ps = (size_t)ps_i;
        const size_t Hkv_s = (size_t)num_heads_kv;
        const size_t hkv = (size_t)(h / (num_heads_q / num_heads_kv));
        const int ip0 = indptr_ptr[b];

        es::simd<float, 32> qv[NCHUNK];
        es::simd<float, 32> acc[NCHUNK];
        const sycl::half* qrow = q_ptr + (size_t)grp * D;
        constexpr es::properties kLoadProps{es::alignment<64>};
        #pragma unroll
        for (int c = 0; c < NCHUNK; ++c) {
            qv[c] = es::convert<float>(
                es::block_load<sycl::half, 32>(qrow + c * 32, kLoadProps));
            acc[c] = es::simd<float, 32>(0.0f);
        }

        const float kInf = std::numeric_limits<float>::infinity();
        float m = -kInf;
        float l = 0.0f;

        for (int t = (int)lid; t < sk; t += BX) {
            const int lp = t / ps_i;
            const int off = t - lp * ps_i;
            const size_t phys = (size_t)indices_ptr[ip0 + lp];
            size_t row_off;
            if (layout_is_hnd != 0) {
                row_off = ((phys * Hkv_s + hkv) * ps + (size_t)off) * (size_t)D;
            } else {
                row_off = ((phys * ps + (size_t)off) * Hkv_s + hkv) * (size_t)D;
            }
            const sycl::half* krow = k_cache_ptr + row_off;
            const sycl::half* vrow = v_cache_ptr + row_off;

            float dot = 0.0f;
            #pragma unroll
            for (int c = 0; c < NCHUNK; ++c) {
                es::simd<sycl::half, 32> kh =
                    es::block_load<sycl::half, 32>(krow + c * 32, kLoadProps);
                dot += es::reduce<float>(es::convert<float>(kh) * qv[c], std::plus<>{});
            }
            dot *= sc;
            const float m_new = (dot > m) ? dot : m;
            const float alpha = (m > -kInf) ? es::exp(m - m_new) : 0.0f;
            const float p = es::exp(dot - m_new);
            l = l * alpha + p;
            #pragma unroll
            for (int c = 0; c < NCHUNK; ++c) {
                es::simd<sycl::half, 32> vh =
                    es::block_load<sycl::half, 32>(vrow + c * 32, kLoadProps);
                acc[c] = acc[c] * alpha + es::convert<float>(vh) * p;
            }
            m = m_new;
        }

        es::slm_scalar_store<float>(M_OFF + lid * 4u, m);
        es::slm_scalar_store<float>(L_OFF + lid * 4u, l);
        es::barrier();

        es::simd<float, 32> m0 = es::slm_block_load<float, 32>(M_OFF);
        es::simd<float, 32> m1 = es::slm_block_load<float, 32>(M_OFF + 128u);
        es::simd<float, 32> l0 = es::slm_block_load<float, 32>(L_OFF);
        es::simd<float, 32> l1 = es::slm_block_load<float, 32>(L_OFF + 128u);
        float m_a = es::hmax<float>(m0);
        float m_b = es::hmax<float>(m1);
        const float m_all = (m_a > m_b) ? m_a : m_b;
        es::simd<float, 32> w0 = es::exp(m0 - m_all);
        es::simd<float, 32> w1 = es::exp(m1 - m_all);
        const float l_all = es::reduce<float>(w0 * l0, std::plus<>{})
                          + es::reduce<float>(w1 * l1, std::plus<>{});
        // acc_j is rescaled once by w_own = exp(m_j - M_all) here and stored to SLM;
        // the second stage therefore performs a pure sum over contributors (no extra wj).
        const float w_own = (m > -kInf) ? es::exp(m - m_all) : 0.0f;
        #pragma unroll
        for (int c = 0; c < NCHUNK; ++c) {
            es::slm_block_store<float, 32>(
                ACC_OFF + (lid * (uint32_t)D + (uint32_t)(c * 32)) * 4u, acc[c] * w_own);
        }
        es::barrier();

        const uint32_t chunk_id = lid / (uint32_t)NGROUP;
        const uint32_t group_j = lid % (uint32_t)NGROUP;
        es::simd<float, 32> out_acc(0.0f);
        #pragma unroll
        for (int k = 0; k < NCHUNK; ++k) {
            const uint32_t j = group_j + (uint32_t)(k * NGROUP);
            const uint32_t off_b = ACC_OFF + (j * (uint32_t)D + chunk_id * 32u) * 4u;
            out_acc += es::slm_block_load<float, 32>(off_b);
        }
        es::barrier();

        es::slm_block_store<float, 32>(ACC_OFF + lid * 128u, out_acc);
        es::barrier();

        if (lid < (uint32_t)NCHUNK) {
            es::simd<float, 32> total(0.0f);
            #pragma unroll
            for (int g = 0; g < NGROUP; ++g) {
                total += es::slm_block_load<float, 32>(
                    ACC_OFF + (lid * (uint32_t)NGROUP + (uint32_t)g) * 128u);
            }
            total = total * (1.0f / l_all);
            es::simd<sycl::half, 32> oh = es::convert<sycl::half>(total);
            es::block_store<sycl::half, 32>(
                out_row + lid * 32u, oh, es::properties{es::alignment<64>});
        }
    }
};
