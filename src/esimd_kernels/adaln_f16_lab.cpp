/*
 * Track 2E Diffusion AdaLN FP16 ESIMD laboratory kernel for DG2/A770.
 *
 * ABI is sig="ppppfii": x, scale, shift, out (contiguous FP16 [rows, cols]),
 * eps (FP32), cols (int), and rows (int).  One 32-lane work-group handles one
 * row, and gx is exactly rows.  The kernel computes population LayerNorm in
 * FP32, then applies y=((x-mean)*rsqrt(var+eps))*(1+scale)+shift in one launch.
 * Two 32-float SLM slot ranges hold the partial sum and squared-deviation
 * reductions.  This keeps shared storage at 256 bytes and avoids private row
 * arrays, so the intended build has zero private-memory spill.
 *
 * Compile and launch this module with tests/esimd_bridge/test_adaln_f16_lab.py.
 * That test owns the standalone icpx/ocloc cache under kernels_lab and checks
 * numerical results, metadata, stream ordering, and a decomposed PyTorch
 * LayerNorm plus modulation timing comparison.
 * A770 measurement from the queued 200-call test was 75.71 us versus 385.10 us
 * (5.09x) at (rows=64, cols=1024), and 140.85 us versus 482.62 us (3.43x) at
 * (rows=128, cols=4096), where the second number is the decomposed PyTorch
 * F.layer_norm + mul(1+scale) + add(shift) chain.
 * The test suite also exercises 513-row grids, SLM/SIMD boundary widths,
 * extreme input amplitudes, repeated eps-slot updates, and 500 queued launches
 * with an output guard.  Kernel metadata checks require seven arguments, zero
 * spill, and no more than 4096 bytes of local SLM.
 */
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>

namespace es = sycl::ext::intel::esimd;

struct AdalnF16LabKernel {
    static constexpr uint32_t BX = 32;
    const sycl::half* x;
    const sycl::half* scale;
    const sycl::half* shift;
    sycl::half* out;
    float eps;
    int cols;
    int rows;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr uint32_t sum_slots = BX * sizeof(float);
        constexpr uint32_t var_base = sum_slots;
        constexpr size_t row_stride_slm = 2 * sum_slots;
        es::slm_init<256>();

        const int row = static_cast<int>(it.get_group(0));
        const int lid = static_cast<int>(it.get_local_id(0));
        if (row >= rows) return;
        const size_t row_offset = static_cast<size_t>(row) * static_cast<size_t>(cols);
        const sycl::half* x_row = x + row_offset;
        const sycl::half* scale_row = scale + row_offset;
        const sycl::half* shift_row = shift + row_offset;
        sycl::half* out_row = out + row_offset;

        float partial_sum = 0.0f;
        for (int c = lid; c < cols; c += static_cast<int>(BX))
            partial_sum += static_cast<float>(x_row[c]);
        es::slm_scalar_store<float>(static_cast<uint32_t>(lid * sizeof(float)), partial_sum);
        es::barrier();

        float total_sum = 0.0f;
        for (int i = 0; i < static_cast<int>(BX); ++i)
            total_sum += es::slm_scalar_load<float>(static_cast<uint32_t>(i * sizeof(float)));
        const float mean = total_sum / static_cast<float>(cols);

        float partial_var = 0.0f;
        for (int c = lid; c < cols; c += static_cast<int>(BX)) {
            const float d = static_cast<float>(x_row[c]) - mean;
            partial_var += d * d;
        }
        es::slm_scalar_store<float>(var_base + static_cast<uint32_t>(lid * sizeof(float)), partial_var);
        es::barrier();

        float total_var = 0.0f;
        for (int i = 0; i < static_cast<int>(BX); ++i)
            total_var += es::slm_scalar_load<float>(var_base + static_cast<uint32_t>(i * sizeof(float)));
        const float variance = total_var / static_cast<float>(cols);
        const float inv_std = es::rsqrt(variance + eps);

        for (int c = lid; c < cols; c += static_cast<int>(BX)) {
            const float xf = static_cast<float>(x_row[c]);
            const float sf = static_cast<float>(scale_row[c]);
            const float sh = static_cast<float>(shift_row[c]);
            const float value = ((xf - mean) * inv_std) * (1.0f + sf) + sh;
            out_row[c] = sycl::half(value);
        }
    }
};

void host_launch_adaln_f16_lab(
    sycl::queue& q, const sycl::half* x, const sycl::half* scale,
    const sycl::half* shift, sycl::half* out, float eps, int cols, int rows) {
    constexpr size_t bx = AdalnF16LabKernel::BX;
    q.submit([&](sycl::handler& h) {
        h.parallel_for<AdalnF16LabKernel>(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows) * bx), sycl::range<1>(bx)),
            AdalnF16LabKernel{x, scale, shift, out, eps, cols, rows});
    });
}
