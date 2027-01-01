/*
 * DG2 ESIMD W4A16 GEMV, one work-item per output row, one device entry.
 * Level Zero arguments in order (ppppiii), all arrays contiguous
 *   0  const uint8_t*    packed  [M, K/2], row stride K/2 bytes
 *   1  const float*      scales  [M, K/group_size], one FP32 scale per group
 *   2  const sycl::half* x       [K] FP16 activations shared by all rows
 *   3  float*            y       [M] FP32 results, disjoint from the inputs
 *   4  int M > 0, 5 int K > 0, 6 int group_size in {32, 64, 128}
 * K % group_size == 0. Launch bx = 16, gx = (M + 15) / 16 rounded down.
 *
 * Little-nibble-first. Byte j holds u[2*j] in bits 0..3 and u[2*j+1]
 * in bits 4..7. For row m, sum (float(u[k]) - 8) * scales[m,k/group_size]
 * times float(x[k]) over k. No extra zero point or FP16 intermediate.
 * Each 32-column tile stays within one group. Keep the two dot products
 * in registers until the final row reduction.
 *
 * Use tests/esimd_bridge/test_w32_w4a16_gemv_f16_lab.py with xpu-daily.
 * Call ensure_compiled() outside gpu_lock after editing this file. Then
 * run unittest discovery under gpu_lock with the lab filename as pattern.
 * Add -k test_stress_ for the five boundary and throughput tests covering
 * nibble order, constant rows, guarded tails, group edges and 50 matrices.
 */
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>
#include <functional>

namespace es = sycl::ext::intel::esimd;

struct W32W4A16GemvF16Kernel {
    const uint8_t* packed;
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

        const int groups = K / group_size;
        const uint8_t* row = packed + m * (K / 2);
        const float* row_scales = scales + m * groups;
        es::simd<float, 16> even_sum = 0.0f;
        es::simd<float, 16> odd_sum = 0.0f;
        for (int g = 0; g < groups; ++g) {
            const float scale = row_scales[g];
            for (int j = 0; j < group_size; j += 32) {
                const int k = g * group_size + j;
                auto bytes = es::block_load<uint8_t, 16>(
                    row + k / 2, es::properties{es::alignment<1>});
                es::simd<uint32_t, 16> b = es::convert<uint32_t>(bytes);
                auto lo = es::convert<float>(b & 0x0fu) - 8.0f;
                auto hi = es::convert<float>((b >> 4u) & 0x0fu) - 8.0f;
                auto a = es::block_load<sycl::half, 32>(
                    x + k, es::properties{es::alignment<2>});
                es::simd<sycl::half, 16> even = a.select<16, 2>(0);
                es::simd<sycl::half, 16> odd = a.select<16, 2>(1);
                even_sum += (lo * scale) * es::convert<float>(even);
                odd_sum += (hi * scale) * es::convert<float>(odd);
            }
        }
        y[m] = es::reduce<float>(even_sum + odd_sum, std::plus<>{});
    }
};

void host_launch_w32_w4a16_gemv_f16(sycl::queue& q, const uint8_t* packed,
                                   const float* scales, const sycl::half* x,
                                   float* y, int M, int K, int group_size) {
    constexpr size_t bx = 16;
    const size_t gx = (static_cast<size_t>(M) + bx - 1) / bx;
    q.submit([&](sycl::handler& h) {
        h.parallel_for<W32W4A16GemvF16Kernel>(
            sycl::nd_range<1>(sycl::range<1>(gx * bx), sycl::range<1>(bx)),
            W32W4A16GemvF16Kernel{packed, scales, x, y, M, K, group_size});
    });
}
