/**
 * Production DG2 ESIMD FP16 LayerNorm with weight+bias, promoted from gemv_ln_opt_lab.cpp (T2B03).
 *
 * Kernel ABI (flat 6 args, sig="ppppif" — identical to layernorm_f16_wb):
 *   (X, weight, bias, Y, int cols, float eps). X,Y[rows,cols], weight,bias[cols] FP16.
 *   Constraints: 32 <= cols <= 4096, cols % 32 == 0; X, weight, bias, Y pointers 16-byte aligned.
 *   Launch geometry: bx = 128 local threads per workgroup, gx = rows workgroups (1 per row).
 *   With bx=128 all 128 SLM slots per plane are written before the single barrier (idle lanes
 *   write mean=0, m2=0), SLM is 2*128*4 = 1024 bytes, merge loop masks i >= cols/32.
 * submit_layernorm instantiates parallel_for<layernorm_f16_t2b_opt> for kernel metadata.
 *
 * Numerics: one 32-element tile per item across a single barrier; each item uses its local tile
 * mean as origin (in register), merging centered moments via variance identity
 *   var = mean(tile_M2/32 + d*d) - mean(d)^2, d = tile_mean - origin.
 * Origin subtraction avoids reciprocal rounding drift on constant rows. DG2 dump: two
 * load.slm.d64x8t sites and math.rsqt, one sync.bar.
 */
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>

namespace es = sycl::ext::intel::esimd;
using half_t = sycl::half;
constexpr es::properties aligned{es::alignment<16>};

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

void submit_layernorm(sycl::queue &q, const half_t *x, const half_t *w, const half_t *b,
                      half_t *y, int cols, float eps, int rows) {
    const size_t bx = ((cols / 32 + 15) / 16) * 16;
    q.submit([&](sycl::handler &h) {
        h.parallel_for<layernorm_f16_t2b_opt>(
            sycl::nd_range<1>(sycl::range<1>(rows * bx), sycl::range<1>(bx)),
            layernorm_f16_t2b_opt{x, w, b, y, cols, eps});
    });
}
