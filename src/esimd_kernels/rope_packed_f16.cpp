#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>

namespace es = sycl::ext::intel::esimd;

/*
 * Fused packed RoPE over Q and K in one L0 launch.
 * q_ptr/k_ptr: [total_tokens, Hq/Hk, D] FP16 contiguous (row-major per token).
 * inv_freq_ptr: precomputed float32[half_rot] on device (= base_inv_freq / rope_scale or Llama-3.1 scaled).
 * offsets_mode: 0 -> scalar offset_val; 1 -> offsets_ptr[b] (stride batch_size elements per index, i.e. int32 [B]);
 *               2 -> offsets_ptr[0] (scalar int32 tensor on device).
 * No SLM, no barriers: early return on out-of-range linear thread id is safe.
 */
struct RopePackedF16Kernel {
    const sycl::half* q_ptr;        /* arg 0 */
    const sycl::half* k_ptr;        /* arg 1 */
    sycl::half* oq_ptr;             /* arg 2 */
    sycl::half* ok_ptr;             /* arg 3 */
    const int* indptr_ptr;          /* arg 4 */
    const int* offsets_ptr;         /* arg 5 */
    const float* inv_freq_ptr;      /* arg 6 */
    int total_tokens;               /* arg 7 */
    int num_heads_q;                /* arg 8 */
    int num_heads_kv;               /* arg 9 */
    int head_dim;                   /* arg 10 */
    int d_rot;                      /* arg 11 */
    int interleave;                 /* arg 12 */
    int offset_val;                 /* arg 13 */
    int offsets_mode;               /* arg 14 */
    int batch_size;                 /* arg 15 */

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int tid = (int)it.get_global_id(0);
        const int hq = num_heads_q;
        const int hk = num_heads_kv;
        const int heads_sum = hq + hk;
        const int total_rows = total_tokens * heads_sum;
        if (tid >= total_rows || heads_sum <= 0) {
            return;
        }

        const int tok = tid / heads_sum;
        const int hcol = tid % heads_sum;
        const sycl::half* src = q_ptr;
        sycl::half* dst = oq_ptr;
        size_t row_off = 0;
        if (hcol < hq) {
            src = q_ptr;
            dst = oq_ptr;
            row_off = ((size_t)tok * (size_t)hq + (size_t)hcol) * (size_t)head_dim;
        } else if (hk > 0) {
            src = k_ptr;
            dst = ok_ptr;
            row_off = ((size_t)tok * (size_t)hk + (size_t)(hcol - hq)) * (size_t)head_dim;
        }
        const sycl::half* in_row = src + row_off;
        sycl::half* out_row = dst + row_off;

        const int half_rot = d_rot / 2;
        float pos_f = 0.0f;
        if (offsets_mode == 3) {
            /* Decode rope: token index equals batch index; pos = max(seq_lens[tok] - 1, 0). */
            const int sq = offsets_ptr[tok] - 1;
            pos_f = (float)(sq > 0 ? sq : 0);
        } else {
            // Binary search largest b in [0, batch_size-1] with indptr[b] <= tok (handles empty batches).
            int lo = 0;
            int hi = batch_size - 1;
            while (lo < hi) {
                const int mid = (lo + hi + 1) >> 1;
                if (indptr_ptr[mid] <= tok) {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            const int b = lo;
            const int start = indptr_ptr[b];
            int off = offset_val;
            if (offsets_mode == 1) {
                off = offsets_ptr[b];
            } else if (offsets_mode == 2) {
                off = offsets_ptr[0];
            }
            pos_f = (float)(tok - start + off);
        }

        constexpr es::properties kHalfProps{es::alignment<2>};
        constexpr int VL = 16;
        const int nfull = half_rot / VL;

        for (int blk = 0; blk < nfull; ++blk) {
            const int i0 = blk * VL;
            es::simd<float, VL> ivf = es::block_load<float, VL>(inv_freq_ptr + i0);
            es::simd<float, VL> angle = ivf * pos_f;
            es::simd<float, VL> cv = es::cos(angle);
            es::simd<float, VL> sv = es::sin(angle);

            if (interleave == 0) {
                es::simd<float, VL> x1 = es::convert<float>(es::block_load<sycl::half, VL>(in_row + i0, kHalfProps));
                es::simd<float, VL> x2 = es::convert<float>(es::block_load<sycl::half, VL>(in_row + half_rot + i0, kHalfProps));
                es::simd<float, VL> o1 = x1 * cv - x2 * sv;
                es::simd<float, VL> o2 = x1 * sv + x2 * cv;
                es::block_store<sycl::half, VL>(out_row + i0, es::convert<sycl::half>(o1), kHalfProps);
                es::block_store<sycl::half, VL>(out_row + half_rot + i0, es::convert<sycl::half>(o2), kHalfProps);
            } else {
                // Load 32 contiguous halves covering the 16 interleaved pairs, deinterleave via lane index
                es::simd<sycl::half, 32> raw = es::block_load<sycl::half, 32>(in_row + 2 * i0, kHalfProps);
                es::simd<float, 32> xf = es::convert<float>(raw);
                es::simd<float, VL> x1;
                es::simd<float, VL> x2;
                #pragma unroll
                for (int l = 0; l < VL; ++l) {
                    x1[l] = xf[2 * l];
                    x2[l] = xf[2 * l + 1];
                }
                es::simd<float, VL> o1 = x1 * cv - x2 * sv;
                es::simd<float, VL> o2 = x1 * sv + x2 * cv;
                // Interleave results back into 32-half contiguous store
                es::simd<sycl::half, 32> out_h;
                #pragma unroll
                for (int l = 0; l < VL; ++l) {
                    out_h[2 * l] = (sycl::half)(o1[l]);
                    out_h[2 * l + 1] = (sycl::half)(o2[l]);
                }
                es::block_store<sycl::half, 32>(out_row + 2 * i0, out_h, kHalfProps);
            }
        }

        // Tail for half_rot % 16 != 0 using vector math on broadcast lane (ESIMD-safe, no scalar sycl::cos dependency)
        for (int i = nfull * VL; i < half_rot; ++i) {
            es::simd<float, VL> iv = es::simd<float, VL>(pos_f * inv_freq_ptr[i]);
            float c = es::cos(iv)[0];
            float s = es::sin(iv)[0];
            if (interleave == 0) {
                float x1 = (float)in_row[i];
                float x2 = (float)in_row[half_rot + i];
                out_row[i] = (sycl::half)(x1 * c - x2 * s);
                out_row[half_rot + i] = (sycl::half)(x1 * s + x2 * c);
            } else {
                float x1 = (float)in_row[2 * i];
                float x2 = (float)in_row[2 * i + 1];
                out_row[2 * i] = (sycl::half)(x1 * c - x2 * s);
                out_row[2 * i + 1] = (sycl::half)(x1 * s + x2 * c);
            }
        }

        // Partial rotary: passthrough tail columns [d_rot, head_dim)
        for (int j = d_rot; j < head_dim; ++j) {
            out_row[j] = in_row[j];
        }
    }
};

void host_launch_rope_packed_f16(
    sycl::queue& q, const sycl::half* q_ptr, const sycl::half* k_ptr, sycl::half* oq_ptr, sycl::half* ok_ptr,
    const int* indptr_ptr, const int* offsets_ptr, const float* inv_freq_ptr,
    int total_tokens, int num_heads_q, int num_heads_kv, int head_dim, int d_rot,
    int interleave, int offset_val, int offsets_mode, int batch_size, int gx) {
    q.submit([&](sycl::handler& h) {
        h.parallel_for<RopePackedF16Kernel>(
            sycl::nd_range<1>(sycl::range<1>((size_t)gx * 64u), sycl::range<1>(64u)),
            RopePackedF16Kernel{q_ptr, k_ptr, oq_ptr, ok_ptr, indptr_ptr, offsets_ptr, inv_freq_ptr,
                                total_tokens, num_heads_q, num_heads_kv, head_dim, d_rot,
                                interleave, offset_val, offsets_mode, batch_size});
    });
}
