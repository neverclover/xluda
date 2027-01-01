// DG2 residual blend. One ESIMD entry with six separate arguments (pppffi):
//   0 const sycl::half* x    first contiguous input, n elements
//   1 const sycl::half* y    second contiguous input, n elements
//   2 sycl::half* out        contiguous result, n elements
//   3 float alpha            FP32 coefficient of x
//   4 float beta             FP32 coefficient of y
//   5 int n                  1..INT_MAX, no divisibility constraint
// All three pointers need only 2-byte alignment. Launch bx = 32 work-items,
// gx = ceil(n / (32 * 32)) groups. Each work-item covers 32 consecutive halves.
// First call test_w32_axpy_residual_f16_lab.ensure_compiled() outside the GPU
// lock with tests/esimd_bridge on sys.path. Under gpu_lock.py run unittest
// discover -s tests/esimd_bridge -p test_w32_axpy_residual_f16_lab.py -v.
// Add -k test_stress_ for the 1..4097 sweep, shared redzones, offset views,
// FP32 cancellation, FP16 overflow and two-op PyTorch throughput comparison.

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>

namespace es = sycl::ext::intel::esimd;
class W32AxpyResidualF16Kernel;

void host_launch_w32_axpy_residual_f16(sycl::queue& q, const sycl::half* x,
                                      const sycl::half* y, sycl::half* out,
                                      float alpha, float beta, int n) {
    constexpr uint32_t BX = 32;
    constexpr int VL = 32;
    constexpr uint32_t tile = BX * VL;
    const uint32_t gx = (static_cast<uint32_t>(n) + tile - 1) / tile;
    q.submit([&](sycl::handler& h) {
        h.parallel_for<W32AxpyResidualF16Kernel>(
            sycl::nd_range<1>(sycl::range<1>(gx * BX), sycl::range<1>(BX)),
            [x, y, out, alpha, beta, n](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                const uint32_t first = static_cast<uint32_t>(it.get_global_id(0)) * VL;
                if (first >= static_cast<uint32_t>(n))
                    return;

                // Advance the pointers in elements. Only the within-vector offsets
                // are in bytes, so even the last tile of an INT_MAX input fits.
                const es::simd<uint32_t, VL> lanes(0, 1);
                const es::simd_mask<VL> active = lanes < (static_cast<uint32_t>(n) - first);
                const es::simd<uint32_t, VL> offsets = lanes * sizeof(sycl::half);
                const auto xh = es::gather<sycl::half, VL>(x + first, offsets, active);
                const auto yh = es::gather<sycl::half, VL>(y + first, offsets, active);
                const es::simd<float, VL> xf = es::convert<float>(xh);
                const es::simd<float, VL> yf = es::convert<float>(yh);
                // Mask the products separately: inactive gathers are undefined,
                // and each product must round to FP32 before the sum. Contracting
                // either multiply into MAD can leave a residual on cancellation.
                es::simd<float, VL> ax = xf * alpha;
                es::simd<float, VL> by = yf * beta;
                ax.merge(0.0f, !active);
                by.merge(0.0f, !active);
                const es::simd<float, VL> result = ax + by;
                es::scatter<sycl::half, VL>(out + first, offsets,
                                            es::convert<sycl::half>(result), active);
            });
    });
}
