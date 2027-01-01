/*
 * DG2 W8A16 GEMV, a single ESIMD entry with flat L0 signature "ppppiii".
 * All arrays are contiguous and row-major. Arguments in launch order are
 *   0  const int8_t*     w           signed weights [M, K]
 *   1  const float*      scales      FP32 [M, K / group_size]
 *   2  const sycl::half* x           FP16 activations [K]
 *   3  float*            y           FP32 output [M]
 *   4  int               M           number of rows, M >= 1
 *   5  int               K           K > 0, K % group_size == 0
 *   6  int               group_size  32, 64 or 128 consecutive weights
 *
 * Launch bx = 16, gx = ceil(M / 16). Each ESIMD work-item owns one row.
 * It scales signed weights in FP32 registers and accumulates 32 independent
 * partial sums along K. One horizontal sum finishes y[m] without a temporary
 * matrix, shared memory or atomics. The last workgroup may be partial.
 * From tests/esimd_bridge, import test_w32_w8a16_gemv_f16_lab and call its
 * ensure_compiled() on the CPU before taking the GPU lock. Under the lock run
 * python -B -m unittest -v test_w32_w8a16_gemv_f16_lab
 * Append -k test_stress_ for the five stress tests. They include 50 launches
 * with alternating group sizes and guarded output slices, signed extremes,
 * mixed scales, cancellation and a timed comparison with Torch XPU. The
 * memory comparison measures peak additional Torch XPU tensor allocations
 * with inputs and both FP32 outputs already resident.
 *
 * On an A770, 120 calls at M=1001, K=4096, group_size=64 averaged 152.36 us
 * per call here and 481.46 us for Torch XPU dequantization plus FP32 matmul.
 */
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>
#include <functional>

namespace es = sycl::ext::intel::esimd;

constexpr size_t BX = 16;

struct W32W8A16GemvF16Kernel {
    const int8_t* w;
    const float* scales;
    const sycl::half* x;
    float* y;
    int M;
    int K;
    int group_size;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const size_t m = it.get_global_id(0);
        if (m >= static_cast<size_t>(M))
            return;

        constexpr int VL = 32;
        constexpr es::properties weight_props{es::alignment<1>};
        constexpr es::properties activation_props{es::alignment<2>};
        const int8_t* row = w + m * K;
        const int groups = K / group_size;
        const float* row_scales = scales + m * groups;
        es::simd<float, VL> acc = 0.0f;
        for (int g = 0; g < groups; ++g) {
            const float scale = row_scales[g];
            // Each legal group consists of exactly one, two or four blocks.
            for (int j = 0; j < group_size; j += VL) {
                const int k = g * group_size + j;
                const auto q = es::block_load<int8_t, VL>(row + k, weight_props);
                const auto a = es::block_load<sycl::half, VL>(x + k, activation_props);
                acc += (es::convert<float>(q) * scale) * es::convert<float>(a);
            }
        }
        y[m] = es::reduce<float>(acc, std::plus<>{});
    }
};

void host_launch_w32_w8a16_gemv_f16(sycl::queue& q, const int8_t* w,
                                    const float* scales, const sycl::half* x,
                                    float* y, int M, int K, int group_size) {
    const size_t gx = (static_cast<size_t>(M) + BX - 1) / BX;
    q.submit([&](sycl::handler& h) {
        h.parallel_for<W32W8A16GemvF16Kernel>(
            sycl::nd_range<1>(sycl::range<1>(gx * BX), sycl::range<1>(BX)),
            W32W8A16GemvF16Kernel{w, scales, x, y, M, K, group_size});
    });
}
