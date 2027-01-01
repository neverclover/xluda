/*
 * DG2 ESIMD fused bias + GELU, one entry W32BiasGeluF16.
 * Level Zero arguments in order (separate arguments, signature "pppii"):
 *   0 const sycl::half* x     contiguous [rows, cols]
 *   1 const sycl::half* bias  contiguous [cols], shared by every row
 *                             (no [rows, cols] bias)
 *   2 sycl::half* out         distinct contiguous [rows, cols]
 *   3 int cols                positive, any width, no multiple required
 *   4 int rows                positive row count
 * Use bx = 32, gx = rows. Each work-item visits 16 columns at a time,
 * stepping by 512. Only the last partial vector uses masked memory ops.
 * For z = float(x[r,c]) + float(bias[c]), compute the default F.gelu
 * formula 0.5*z*(1 + erf(z/sqrt(2))) in FP32 via A&S 7.1.26. Round once
 * to FP16 on store. No global workspace.
 *
 * Lab usage from the worktree root with xpu-daily and the deployed launcher:
 * import test_w32_bias_gelu_f16_lab from tests/esimd_bridge and call its
 * ensure_compiled() outside gpu_lock. Under gpu_lock run
 *   python -B -m unittest discover -s tests/esimd_bridge
 *       -p test_w32_bias_gelu_f16_lab.py -v
 * Append -k test_stress_ to select the five stress tests. They cover guarded
 * odd strides and row counts, zero and extreme biases, 30 queued launches
 * sharing a handle, and throughput with a masked tail versus PyTorch.
 */
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>

namespace es = sycl::ext::intel::esimd;

namespace {
constexpr int VL = 16;
constexpr uint32_t BX = 32;
using FloatVec = es::simd<float, VL>;
using HalfVec = es::simd<sycl::half, VL>;

SYCL_ESIMD_FUNCTION inline HalfVec bias_gelu(HalfVec x, HalfVec bias) {
    const FloatVec z = es::convert<float>(x) + es::convert<float>(bias);
    const FloatVec u = es::abs(z) * 0.7071067811865475f;
    // Abramowitz & Stegun 7.1.26, max absolute erf approximation error
    // 1.5e-7. Evaluate erfc(u) directly to avoid cancellation for z < 0.
    const FloatVec t = 1.0f / (1.0f + 0.3275911f * u);
    FloatVec p = 1.061405429f * t - 1.453152027f;
    p = p * t + 1.421413741f;
    p = p * t - 0.284496736f;
    p = p * t + 0.254829592f;
    const FloatVec tail = (0.5f * t * p) * es::exp(-u * u);
    FloatVec cdf = 1.0f - tail;
    cdf.merge(tail, z < 0.0f);
    return es::convert<sycl::half>(z * cdf);
}
} // namespace

struct W32BiasGeluF16 {
    const sycl::half* x;
    const sycl::half* bias;
    sycl::half* out;
    int cols;
    int rows;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const size_t row = it.get_group(0);
        if (row >= static_cast<size_t>(rows)) return;
        const uint32_t width = static_cast<uint32_t>(cols);
        const size_t base = row * width;
        // An odd width can leave even a full block only half-aligned.
        constexpr es::properties props{es::alignment<2>};
        uint32_t col = static_cast<uint32_t>(it.get_local_id(0)) * VL;
        for (; col + VL <= width; col += BX * VL) {
            HalfVec a = es::block_load<sycl::half, VL>(x + base + col, props);
            HalfVec b = es::block_load<sycl::half, VL>(bias + col, props);
            es::block_store<sycl::half, VL>(out + base + col, bias_gelu(a, b), props);
        }
        if (col < width) {
            const es::simd<uint32_t, VL> lane(0, 1);
            const es::simd_mask<VL> valid = lane < (width - col);
            const es::simd<uint32_t, VL> bytes = lane * 2u;
            const HalfVec zero(0.0f);
            HalfVec a = es::gather(x + base + col, bytes, valid, zero);
            HalfVec b = es::gather(bias + col, bytes, valid, zero);
            es::scatter(out + base + col, bytes, bias_gelu(a, b), valid);
        }
    }
};

void host_launch_w32_bias_gelu_f16(sycl::queue& q, const sycl::half* x,
                                   const sycl::half* bias, sycl::half* out,
                                   int cols, int rows) {
    q.submit([&](sycl::handler& h) {
        h.parallel_for<W32BiasGeluF16>(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows) * BX),
                              sycl::range<1>(BX)),
            W32BiasGeluF16{x, bias, out, cols, rows});
    });
}
