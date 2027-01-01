/*
 * DG2 ESIMD last-dimension LogSumExp. Level Zero arguments in order (ppii)
 *   0  const sycl::half* x       contiguous FP16 [rows, cols], 2-byte aligned
 *   1  float* out_lse            separate contiguous FP32 [rows], 4-byte aligned
 *   2  int cols                  positive, no divisibility or padding requirement
 *   3  int rows                  positive number of input rows
 * Launch bx = 32, gx = rows. One group reduces one row in two FP32 passes.
 * Each work-item handles strided blocks of 32 halves and at most one tail
 * element. Separate SLM slots keep the maximum live until all readers finish.
 * A row of only -inf returns -inf before subtraction. A +inf maximum likewise
 * returns +inf. Finite maxima, including -60000, always take the log-sum path.
 * From the repository root, use xpu-daily with tests/esimd_bridge on sys.path
 * to call test_w32_logsumexp_f16_lab.ensure_compiled() outside gpu_lock.
 * Then run the following under gpu_lock with the same interpreter
 *   python -B -m unittest discover -s tests/esimd_bridge -p test_w32_logsumexp_f16_lab.py -v
 * Append -k test_stress_ for signed infinities, masked rows, extreme exponents
 * and odd-sized batches with input/output guards. Tests compare the native
 * output with FP32 torch.logsumexp and require zero spill.
 */
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>
#include <functional>
#include <limits>

namespace es = sycl::ext::intel::esimd;

struct W32LogSumExpF16Kernel {
    static constexpr uint32_t BX = 32;
    const sycl::half* x;
    float* out_lse;
    int cols;
    int rows;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr uint32_t VL = 32;
        constexpr uint32_t sum_base = BX * sizeof(float);
        constexpr float inf = std::numeric_limits<float>::infinity();
        constexpr es::properties props{es::alignment<2>};
        es::slm_init<2 * sum_base>();

        const size_t r = it.get_group(0);
        if (r >= static_cast<size_t>(rows)) return;
        const uint32_t lid = it.get_local_id(0);
        const uint32_t n = static_cast<uint32_t>(cols);
        const sycl::half* row = x + r * n;
        const uint32_t full = n / VL * VL;
        const uint32_t tail = full + lid;
        const float last = tail < n ? static_cast<float>(row[tail]) : -inf;

        es::simd<float, VL> maxima(-inf);
        for (uint32_t j = lid * VL; j < full; j += BX * VL) {
            auto v = es::block_load<sycl::half, VL>(row + j, props);
            maxima = es::max(maxima, es::convert<float>(v));
        }
        const float local_max = es::hmax<float>(maxima);
        es::slm_scalar_store<float>(lid * sizeof(float), last > local_max ? last : local_max);
        es::barrier();
        const float m = es::hmax<float>(es::slm_block_load<float, BX>(0));
        if (m == -inf || m == inf) {
            if (lid == 0) out_lse[r] = m;
            return;
        }

        // Limit FP32 rounding drift for very wide rows. At most 1024 additions
        // per vector lane and 2048 chunk totals per work-item for int32 cols.
        constexpr uint32_t chunk = 1024 * BX * VL;
        float local_sum = 0.0f;
        for (uint32_t start = lid * VL; start < full; start += chunk) {
            const uint32_t end = start + chunk < full ? start + chunk : full;
            es::simd<float, VL> sums(0.0f);
            for (uint32_t j = start; j < end; j += BX * VL) {
                auto v = es::block_load<sycl::half, VL>(row + j, props);
                sums += es::exp(es::convert<float>(v) - m);
            }
            local_sum += es::reduce<float>(sums, std::plus<>{});
        }
        if (tail < n) local_sum += es::exp(last - m);
        es::slm_scalar_store<float>(sum_base + lid * sizeof(float), local_sum);
        es::barrier();
        if (lid == 0) {
            auto partials = es::slm_block_load<float, BX>(sum_base);
            const float s = es::reduce<float>(partials, std::plus<>{});
            out_lse[r] = m + es::log(s);
        }
    }
};

void host_launch_w32_logsumexp_f16(
    sycl::queue& q, const sycl::half* x, float* out_lse, int cols, int rows) {
    constexpr size_t bx = W32LogSumExpF16Kernel::BX;
    q.submit([&](sycl::handler& h) {
        h.parallel_for<W32LogSumExpF16Kernel>(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows) * bx), sycl::range<1>(bx)),
            W32LogSumExpF16Kernel{x, out_lse, cols, rows});
    });
}
