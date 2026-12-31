/**
 * DG2 ESIMD lab. On the A770 host run
 *   cmd.exe /c G:\xluda-esimd\tmp\T2B03_ESIMD_GEMV_LN_OPT\run_test.bat
 * This runs test_gemv_ln_opt_lab.py under gpu_lock.py in xpu-daily, builds
 * both device-only kernels outside the checkout and compares the median of
 * five batches of 200 native launches, with one final sync per batch.
 * Append -k test_1 to run just the boundary and stress tests. These check
 * partial row groups at 16-byte alignment, K through 8192, zero and scaled
 * inputs, elementwise agreement with stock zebins, alternating input replay
 * and constant rows with partially filled LayerNorm workgroups.
 * The host submissions below expose separate scalar arguments in field order.
 * All buffers are contiguous, with 16-byte aligned input and affine vectors.
 *
 * gemv_bf16_t2b_opt(W, X, Y, int M, int K), B=1. W[M,K] and X[K] hold
 * BF16 bits in uint16_t, Y[M] is BF16. M,K > 0, K divisible by 16.
 * gx=ceil(M/4), bx=32. 16 work-items split K for each pair of rows.
 * A 128-byte X block feeds both rows. For each packed pair of BF16 values,
 * shift the low half and mask the high half to form two FP32 vectors
 * without a strided gather or a per-element conversion loop.
 * The DG2 ocloc dump shows three load.ugm.d64x16t.a64 sends per main
 * iteration (the two W loads have .uc.ca), followed by eight SIMD16 mad
 * instructions. The 16-value tail uses load.ugm.d64x4t.a64.
 *
 * layernorm_f16_t2b_opt(X, weight, bias, Y, int cols, float eps).
 * X,Y[rows,cols], weight,bias[cols] are FP16. cols=32..4096, step 32.
 * gx=rows, bx=round_up(cols/32,16). Keep one 32-element tile per item
 * across a single barrier. Each item uses its own local mean as origin,
 * already in a register. Let d = tile_mean - origin for every tile. Merge
 * centered FP32 moments in one SLM pass using the variance identity
 *   var = mean(tile_M2 / 32 + d*d) - mean(d)^2.
 * Subtract the same origin from X before normalizing. On constant rows d
 * is exactly zero even when 1/cols has a rounding error. The DG2 dump has
 * two load.slm.d64x8t sites in the merge loop and math.rsqt. Each kernel
 * has one sync.bar.
 */
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>

namespace es = sycl::ext::intel::esimd;
using bf16 = sycl::ext::oneapi::bfloat16;
using half_t = sycl::half;
constexpr es::properties aligned{es::alignment<16>};

template <int N>
SYCL_ESIMD_FUNCTION inline es::simd<float, N> as_float(es::simd<uint32_t, N> bits) {
    return bits.template bit_cast_view<float>();
}

struct gemv_bf16_t2b_opt {
    static constexpr int split = 16;
    static constexpr int rows = 4;
    static constexpr int bx = rows / 2 * split;

    const uint16_t *w;
    const uint16_t *x;
    bf16 *y;
    int m;
    int k;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<rows * split * sizeof(float)>();
        const int lid = it.get_local_id(0);
        const int lane = lid % split;
        const int pair = 2 * (lid / split);
        const int row = it.get_group(0) * rows + pair;
        if (row < m) {
            const uint16_t *a = w + size_t(row) * k;
            const uint16_t *b = row + 1 < m ? a + k : a;
            es::simd<float, 32> acc0(0.0f), acc1(0.0f);
            // The 32-bit K offsets are nonnegative. Avoid sign extension
            // when forming the three 64-bit block addresses in the hot loop.
            const uint32_t cols = static_cast<uint32_t>(k);
            const uint32_t full = cols & ~63u;
            // At K=4096 XOR permutes four 1024-element slices by row pair,
            // preserving every offset within a slice.
            const uint32_t slice = (static_cast<uint32_t>(row) >> 1) & 3u;
            const uint32_t mask = cols == 4096 ? slice * 1024u : 0u;
            // Bypass L1 for single-use weights to leave room for the shared X.
            constexpr es::properties weights{es::alignment<16>,
                es::cache_hint_L1<es::cache_hint::uncached>,
                es::cache_hint_L2<es::cache_hint::cached>};
            for (uint32_t tile = lane * 64; tile < full; tile += split * 64) {
                const uint32_t j = tile ^ mask;
                auto xb = es::block_load<uint16_t, 64>(x + j, aligned);
                auto ab = es::block_load<uint16_t, 64>(a + j, weights);
                auto bb = es::block_load<uint16_t, 64>(b + j, weights);
                es::simd<uint32_t, 32> xp = xb.bit_cast_view<uint32_t>();
                es::simd<uint32_t, 32> ap = ab.bit_cast_view<uint32_t>();
                es::simd<uint32_t, 32> bp = bb.bit_cast_view<uint32_t>();
                auto xe = as_float(xp << 16);
                auto xo = as_float(xp & 0xffff0000u);
                acc0 += xe * as_float(ap << 16);
                acc1 += xe * as_float(bp << 16);
                acc0 += xo * as_float(ap & 0xffff0000u);
                acc1 += xo * as_float(bp & 0xffff0000u);
            }
            float s0 = es::reduce<float>(acc0, std::plus<>{});
            float s1 = es::reduce<float>(acc1, std::plus<>{});
            // At most three 16-element blocks remain. Give each its own item.
            const uint32_t tail = full + lane * 16;
            if (tail < cols) {
                auto xv = es::block_load<uint16_t, 16>(x + tail, aligned);
                auto av = es::block_load<uint16_t, 16>(a + tail, aligned);
                auto bv = es::block_load<uint16_t, 16>(b + tail, aligned);
                auto xf = as_float(es::convert<uint32_t>(xv) << 16);
                auto af = as_float(es::convert<uint32_t>(av) << 16);
                auto bf = as_float(es::convert<uint32_t>(bv) << 16);
                s0 += es::reduce<float>(xf * af, std::plus<>{});
                s1 += es::reduce<float>(xf * bf, std::plus<>{});
            }
            es::slm_scalar_store<float>((pair * split + lane) * 4, s0);
            es::slm_scalar_store<float>(((pair + 1) * split + lane) * 4, s1);
        }
        es::barrier();
        if (lane < 2 && row + lane < m) {
            auto sums = es::slm_block_load<float, split>((pair + lane) * split * 4);
            y[row + lane] = static_cast<bf16>(es::reduce<float>(sums, std::plus<>{}));
        }
    }
};

struct layernorm_f16_t2b_opt {
    const half_t *x;
    const half_t *weight;
    const half_t *bias;
    half_t *y;
    int cols;
    float eps;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int width = 32;
        constexpr int plane = 128 * sizeof(float);
        es::slm_init<2 * plane>();
        const int lid = it.get_local_id(0);
        const int col = lid * width;
        const size_t offset = it.get_group(0) * cols + col;
        es::simd<float, width> values(0.0f);
        if (col < cols)
            values = es::convert<float>(es::block_load<half_t, width>(x + offset, aligned));
        const float local_mean = es::reduce<float>(values, std::plus<>{}) / width;
        auto centered = values - local_mean;
        const float m2 = es::reduce<float>(centered * centered, std::plus<>{});
        es::slm_scalar_store<float>(lid * 4, local_mean);
        es::slm_scalar_store<float>(plane + lid * 4, m2);
        es::barrier();
        if (col >= cols)
            return;

        const int tiles = cols / width;
        // A rounded reciprocal times the raw sum can perturb even a constant
        // row (e.g. 41 tiles), then rsqrt(eps) magnifies that error.
        es::simd<float, 16> sums(0.0f), squares(0.0f);
        for (int i = 0; i < tiles; i += 16) {
            auto diff = es::slm_block_load<float, 16>(i * 4) - local_mean;
            diff.merge(0.0f, es::simd<int, 16>(i, 1) >= tiles);
            sums += diff;
            auto within = es::slm_block_load<float, 16>(plane + i * 4);
            squares += within + (diff * width) * diff;
        }
        const float inv_n = es::inv(float(cols));
        const float mean = es::reduce<float>(sums, std::plus<>{}) * (width * inv_n);
        const float var = es::reduce<float>(squares, std::plus<>{}) * inv_n - mean * mean;
        const float scale = es::rsqrt(var + eps);
        auto w = es::convert<float>(es::block_load<half_t, width>(weight + col, aligned));
        auto b = es::convert<float>(es::block_load<half_t, width>(bias + col, aligned));
        auto result = (centered - mean) * scale * w + b;
        es::block_store<half_t, width>(y + offset, es::convert<half_t>(result), aligned);
    }
};

void submit_gemv(sycl::queue &q, const uint16_t *w, const uint16_t *x, bf16 *y, int m, int k) {
    constexpr int rows = gemv_bf16_t2b_opt::rows;
    constexpr int bx = gemv_bf16_t2b_opt::bx;
    const size_t gx = (size_t(m) + rows - 1) / rows;
    q.submit([&](sycl::handler &h) {
        h.parallel_for<gemv_bf16_t2b_opt>(
            sycl::nd_range<1>(sycl::range<1>(gx * bx), sycl::range<1>(bx)),
            gemv_bf16_t2b_opt{w, x, y, m, k});
    });
}

void submit_layernorm(sycl::queue &q, const half_t *x, const half_t *w, const half_t *b,
                      half_t *y, int cols, float eps, int rows) {
    const size_t bx = ((cols / 32 + 15) / 16) * 16;
    q.submit([&](sycl::handler &h) {
        h.parallel_for<layernorm_f16_t2b_opt>(
            sycl::nd_range<1>(sycl::range<1>(rows * bx), sycl::range<1>(bx)),
            layernorm_f16_t2b_opt{x, w, b, y, cols, eps});
    });
}
