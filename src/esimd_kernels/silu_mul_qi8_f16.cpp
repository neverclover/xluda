/**
 * DG2 lab kernel for SwiGLU with static, symmetric per-tensor INT8 output.
 * Launch rows groups of 64 with six separate arguments in this order
 *     x, out, rows, cols, x_row_stride, inv_scale.
 * As in silu_and_mul_f16.cpp, each FP16 row holds gate[cols] followed by
 * value[cols]. x_row_stride counts half elements including optional padding.
 * Output is dense INT8 with row stride cols. cols >= 16 and cols % 16 == 0.
 *
 * All arithmetic before conversion is FP32. For z = SiLU(gate)*value*inv_scale
 * round half away from zero using floor(z+0.5) or ceil(z-0.5) for negative z,
 * expressed as a single floor on the magnitude. Preserve zero for |z| < 0.5
 * even if adding 0.5 would round up to 1 in FP32. Clamp to [-127, 127].
 * Run test_silu_mul_qi8_lab.py via unittest under gpu_lock for the isolated
 * build and exact torch.equal comparisons against an independent FP32 oracle.
 */
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>

namespace es = sycl::ext::intel::esimd;
constexpr int BX = 64;

struct SiluMulQi8F16Kernel {
    const sycl::half* x_ptr;
    int8_t* out_ptr;
    int rows;
    int cols;
    int x_row_stride;
    float inv_scale;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int VL = 16;
        constexpr es::properties input_props{es::alignment<2>};
        constexpr es::properties output_props{es::alignment<1>};
        const int r = static_cast<int>(it.get_group(0));
        if (r >= rows)
            return;

        const auto* row = x_ptr + static_cast<size_t>(r) * x_row_stride;
        auto* out = out_ptr + static_cast<size_t>(r) * cols;
        for (int c = static_cast<int>(it.get_local_id(0)) * VL; c < cols; c += BX * VL) {
            const auto g = es::convert<float>(es::block_load<sycl::half, VL>(row + c, input_props));
            const auto v = es::convert<float>(es::block_load<sycl::half, VL>(row + cols + c, input_props));
            const auto act = (g / (1.0f + es::exp(-g))) * v;
            const auto z = act * inv_scale;
            const auto magnitude = es::abs(z);
            auto q = es::floor<float>(magnitude + 0.5f);
            q.merge(0.0f, magnitude < 0.5f);
            q.merge(127.0f, q > 127.0f);
            q.merge(-q, z < 0.0f);
            es::block_store<int8_t, VL>(out + c, es::convert<int8_t>(q), output_props);
        }
    }
};

void host_launch_silu_mul_qi8_f16(sycl::queue& queue, const sycl::half* x_ptr,
                                 int8_t* out_ptr, int rows, int cols,
                                 int x_row_stride, float inv_scale) {
    queue.submit([&](sycl::handler& h) {
        h.parallel_for<SiluMulQi8F16Kernel>(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows) * BX), sycl::range<1>(BX)),
            SiluMulQi8F16Kernel{x_ptr, out_ptr, rows, cols, x_row_stride, inv_scale});
    });
}
