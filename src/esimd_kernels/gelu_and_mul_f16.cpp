#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>

namespace es = sycl::ext::intel::esimd;

SYCL_ESIMD_FUNCTION inline es::simd<float, 16> gelu_tanh_v16(es::simd<float, 16> g) {
    constexpr float kAlpha = 0.7978845608028654f;
    es::simd<float, 16> v = kAlpha * (g + 0.044715f * g * g * g);
    es::simd<float, 16> av = es::abs(v);
    es::simd<float, 16> e = es::exp(-2.0f * av);
    es::simd<float, 16> mag = (1.0f - e) / (1.0f + e);
    mag.merge(-mag, v < 0.0f);
    return 0.5f * g * (1.0f + mag);
}

struct GeluAndMulF16Kernel {
    const sycl::half* x_ptr;   /* arg 0: packed [rows, x_row_stride], gelu input at [r, 0..cols) */
    sycl::half* out_ptr;       /* arg 1: contiguous [rows, cols] */
    int cols;                  /* arg 2: output width */
    int x_row_stride;          /* arg 3: input row stride in elements */

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int VL = 16;
        constexpr uint32_t BX = 64;
        const int lid = (int)it.get_local_id(0);
        const int r = (int)it.get_group(0);
        const sycl::half* row_in = x_ptr + (size_t)r * (size_t)x_row_stride;
        sycl::half* row_out = out_ptr + (size_t)r * (size_t)cols;
        constexpr es::properties kProps{es::alignment<2>};

        const int nfull = (cols / VL) * VL;
        for (int j = lid * VL; j < nfull; j += (int)BX * VL) {
            es::simd<sycl::half, VL> gh = es::block_load<sycl::half, VL>(row_in + j, kProps);
            es::simd<sycl::half, VL> uh = es::block_load<sycl::half, VL>(row_in + cols + j, kProps);
            es::simd<float, VL> g = es::convert<float>(gh);
            es::simd<float, VL> u = es::convert<float>(uh);
            es::simd<float, VL> act = gelu_tanh_v16(g);
            es::block_store<sycl::half, VL>(row_out + j, es::convert<sycl::half>(act * u), kProps);
        }
        for (int j = nfull + lid; j < cols; j += (int)BX) {
            float g = (float)row_in[j];
            float u = (float)row_in[cols + j];
            es::simd<float, 16> res = gelu_tanh_v16(es::simd<float, 16>(g));
            row_out[j] = (sycl::half)(res[0] * u);
        }
    }
};

void host_launch_gelu_mul_f16(
    sycl::queue& q, const sycl::half* x_ptr, sycl::half* out_ptr, int cols, int x_row_stride, int rows) {
    q.submit([&](sycl::handler& h) {
        h.parallel_for<GeluAndMulF16Kernel>(
            sycl::nd_range<1>(sycl::range<1>((size_t)rows * 64u), sycl::range<1>(64u)),
            GeluAndMulF16Kernel{x_ptr, out_ptr, cols, x_row_stride});
    });
}
