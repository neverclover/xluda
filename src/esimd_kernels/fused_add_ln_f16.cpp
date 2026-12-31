/*
 * DG2 ESIMD residual add + affine LayerNorm, one group of 64 per row.
 * Contiguous FP16 matrices, 16-byte aligned, 16 <= cols <= 4096 in steps of 16.
 * The device entry takes x, res, w, b, out, cols, eps. Only the grid uses rows.
 * Shift FP32 sums by the first value and cache the differences in SLM.
 * Compute both the variance and output in these coordinates. Adding the
 * origin back to a tiny mean difference would round away low bits.
 *
 * Lab usage: launch_fused_add_ln(x, res, w, b, eps, runner=runner, out=out)
 * accepts [rows, cols] matrices and [cols] vectors, including cols = 48.
 * Omit out to allocate a new tensor. A supplied output must be disjoint
 * from all inputs. Unsupported layouts or shapes return None before launch.
 * The synchronous L0 list waits for producers on the current XPU stream.
 * Establish dependencies between streams with wait_stream before calling.
 *
 * Build and test under gpu_lock.py with xpu-daily Python from the repo root:
 *   -B -X utf8 -m unittest discover -s tests/esimd_bridge
 *     -p "test_fused_add_ln_lab.py" -v
 * Append -k test_wrapper for guard, affine stress and alternating-stream tests.
 * See the test module for the full command and environment setup.
 */
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <functional>

namespace es = sycl::ext::intel::esimd;

namespace {
constexpr int BX = 64;
constexpr int VL = 16;
constexpr int MAX_COLS = 4096;
constexpr int SUM_OFF = MAX_COLS * sizeof(float);
constexpr int VAR_OFF = SUM_OFF + BX * sizeof(float);

// Each reduction has its own slots so no thread can overwrite a partial
// that another thread is still reading. Even inactive lanes contribute zero.
SYCL_ESIMD_FUNCTION inline float group_sum(int offset, int lid, float partial) {
    es::slm_scalar_store<float>(offset + lid * sizeof(float), partial);
    es::barrier();
    auto lo = es::slm_block_load<float, BX / 2>(offset);
    auto hi = es::slm_block_load<float, BX / 2>(offset + BX / 2 * sizeof(float));
    return es::reduce<float>(lo + hi, std::plus<>{});
}
} // namespace

class FusedAddLayerNormF16;

void host_launch_fused_add_ln_f16(
    sycl::queue& q, const sycl::half* x_ptr, const sycl::half* res_ptr,
    const sycl::half* w_ptr, const sycl::half* b_ptr, sycl::half* out_ptr,
    int cols, float eps, int rows) {
    q.parallel_for<FusedAddLayerNormF16>(
        sycl::nd_range<1>(sycl::range<1>(size_t(rows) * BX), sycl::range<1>(BX)),
        [x_ptr, res_ptr, w_ptr, b_ptr, out_ptr, cols, eps](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            es::slm_init<VAR_OFF + BX * sizeof(float)>();
            const int lid = it.get_local_id(0);
            const size_t row = it.get_group(0) * size_t(cols);
            // Summing the deviations gives exactly zero on a constant row,
            // even when accumulating the unshifted values would lose bits.
            const float origin = float(x_ptr[row]) + float(res_ptr[row]);
            float delta_sum = 0.0f;
            for (int c = lid; c < cols; c += BX) {
                const float v = float(x_ptr[row + c]) + float(res_ptr[row + c]);
                const float delta = v - origin;
                es::slm_scalar_store<float>(c * sizeof(float), delta);
                delta_sum += delta;
            }
            const float mean_delta = group_sum(SUM_OFF, lid, delta_sum) / float(cols);
            float sum_sq = 0.0f;
            for (int c = lid; c < cols; c += BX) {
                const float d = es::slm_scalar_load<float>(c * sizeof(float)) - mean_delta;
                sum_sq += d * d;
            }
            const float var = group_sum(VAR_OFF, lid, sum_sq) / float(cols);
            const float inv_std = es::rsqrt(var + eps);

            // Both barriers are uniform. Now read the cached row in contiguous
            // blocks, including a final partial wave of threads for short rows.
            constexpr es::properties aligned{es::alignment<16>};
            for (int c = lid * VL; c < cols; c += BX * VL) {
                auto delta = es::slm_block_load<float, VL>(c * sizeof(float));
                auto w = es::convert<float>(es::block_load<sycl::half, VL>(w_ptr + c, aligned));
                auto b = es::convert<float>(es::block_load<sycl::half, VL>(b_ptr + c, aligned));
                auto y = (delta - mean_delta) * inv_std * w + b;
                es::block_store<sycl::half, VL>(out_ptr + row + c, es::convert<sycl::half>(y), aligned);
            }
        });
}
