/*
 * DG2 causal softmax on contiguous row-major FP16 [rows, cols].
 * Device ABI in order (ppii)
 *   0 const sycl::half *x    finite scores on the visible prefix
 *   1 sycl::half *out        disjoint output of the same shape
 *   2 int cols               1..INT_MAX, no divisibility constraint
 *   3 int causal_offset      signed diagonal shift, including negative shifts
 * Only natural half alignment is required. Launch gx = rows, bx = 16,
 * gy = gz = by = bz = 1. The host's rows argument only sizes the grid.
 *
 * Row r includes c <= r + causal_offset. Use 0 for the lower triangle
 * or cols - rows for bottom-right alignment. An empty prefix produces
 * an all-zero row. Hidden scores are never read. Each group reduces
 * FP32 maxima and sums in separate SLM regions, then rounds once to FP16.
 * Full vectors use byte offsets to permit odd row strides. One scalar per
 * work-item covers each tail, including the end of the masked suffix.
 *
 * For a [7, 128] decode block use gx = 7, bx = 16, cols = 128 and
 * causal_offset = 121. Row 0 sees keys 0..121 and row 6 sees all 128.
 * A limit beyond the last key also gives an ordinary full-row softmax.
 * To process a sub-block starting at row s, advance both pointers by
 * s * cols elements and use gx = block_rows. Its local row 0 needs
 * causal_offset + s. Compute this sum in 64 bits and clamp to INT_MAX
 * before passing the signed 32-bit argument.
 *
 * From the repo root, call ensure_compiled() in the lab module outside
 * the GPU lock. Under gpu_lock.py run xpu-daily Python with
 *   -B -X utf8 -m unittest discover -s tests/esimd_bridge
 *   -p "test_w32_softmax_causal_f16_lab.py" -v
 * Append -k test_stress_ for offset and buffer reuse tests or
 * -k test_boundary_ for query sub-blocks, wide rows around multiples of
 * 256 columns, diagonal changes and alternating output addresses.
 * Omit the filter for the full suite, including both sets of 50 shapes.
 */
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>
#include <functional>

namespace es = sycl::ext::intel::esimd;

namespace {
constexpr unsigned BX = 16;
constexpr unsigned VL = 16;
constexpr unsigned STEP = BX * VL;
constexpr unsigned SUM_BASE = BX * sizeof(float);

SYCL_ESIMD_FUNCTION inline es::simd<float, VL> load_scores(const sycl::half* p) {
    es::simd<uint32_t, VL> offsets(0, sizeof(sycl::half));
    return es::convert<float>(es::gather<sycl::half, VL>(p, offsets));
}
} // namespace

class W32SoftmaxCausalF16;

void host_launch_w32_softmax_causal_f16(sycl::queue& q, const sycl::half* x,
                                        sycl::half* out, int cols,
                                        int causal_offset, int rows) {
    q.parallel_for<W32SoftmaxCausalF16>(
        sycl::nd_range<1>(sycl::range<1>(size_t(rows) * BX), sycl::range<1>(BX)),
        [x, out, cols, causal_offset](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            es::slm_init<2 * SUM_BASE>();
            const unsigned lid = it.get_local_id(0);
            const size_t row = it.get_group(0);
            const auto* src = x + row * cols;
            auto* dst = out + row * cols;
            // Widen before adding so even INT_MIN and INT_MAX offsets work.
            const int64_t end = int64_t(row) + causal_offset + 1;
            const unsigned visible = end <= 0 ? 0 : (end >= cols ? cols : int(end));
            es::simd<uint32_t, VL> offsets(0, sizeof(sycl::half));

            // This condition is uniform across the group, including both barriers.
            if (visible != 0) {
                const unsigned full = visible / VL * VL;
                const unsigned tail = full + lid;
                es::simd<float, VL> maxima(-65504.0f);
                for (unsigned c = lid * VL; c < full; c += STEP) {
                    auto v = load_scores(src + c);
                    maxima.merge(v, v > maxima);
                }
                float peak = es::hmax<float>(maxima);
                float last = 0.0f;
                if (tail < visible) {
                    last = float(src[tail]);
                    peak = last > peak ? last : peak;
                }
                es::slm_scalar_store<float>(lid * sizeof(float), peak);
                es::barrier();
                const float row_max = es::hmax<float>(es::slm_block_load<float, BX>(0));

                es::simd<float, VL> sums(0.0f);
                for (unsigned c = lid * VL; c < full; c += STEP)
                    sums += es::exp(load_scores(src + c) - row_max);
                float sum = es::reduce<float>(sums, std::plus<>{});
                if (tail < visible) {
                    last = es::exp(last - row_max);
                    sum += last;
                }
                es::slm_scalar_store<float>(SUM_BASE + lid * sizeof(float), sum);
                es::barrier();
                auto parts = es::slm_block_load<float, BX>(SUM_BASE);
                const float inv = 1.0f / es::reduce<float>(parts, std::plus<>{});

                for (unsigned c = lid * VL; c < full; c += STEP) {
                    auto p = es::exp(load_scores(src + c) - row_max) * inv;
                    es::scatter<sycl::half, VL>(dst + c, offsets, es::convert<sycl::half>(p));
                }
                if (tail < visible)
                    dst[tail] = sycl::half(last * inv);
            }

            const unsigned stop = visible + (unsigned(cols) - visible) / VL * VL;
            es::simd<sycl::half, VL> zeros(sycl::half(0.0f));
            for (unsigned c = visible + lid * VL; c < stop; c += STEP)
                es::scatter<sycl::half, VL>(dst + c, offsets, zeros);
            if (stop + lid < unsigned(cols))
                dst[stop + lid] = sycl::half(0.0f);
        });
}
