// Production ESIMD kernel candidate promoted from w32_row_absmax_f16.cpp (staged wave32 lab).
// Production stem: row_absmax_f16_opt, sig="ppii" (4 flat args), bx=32 fixed on native handle.
// Original kernel math and launch geometry below unchanged from lab prototype.
/*
 * DG2 row absmax for per-token quantization. Level Zero arguments (ppii)
 *   0  const sycl::half* x    contiguous [rows, cols], element aligned
 *   1  float* out             distinct contiguous [rows], pure FP32 absmax
 *   2  int cols               positive, no divisibility requirement
 *   3  int rows               positive, no divisibility requirement
 * bx = 32, gx = ceil(rows / bx). One ESIMD work-item owns one row.
 * Signed zeros yield +0, infinities yield +inf, any NaN propagates.
 * Scale calculation and epsilon clamping belong to the caller.
 *
 * Call host_launch_w32_row_absmax_f16(q, x, out, cols, rows) with USM
 * buffers that stay alive until q completes. When reusing a Level Zero
 * handle, bind all four arguments before each submission on a queue
 * belonging to the same context. Use distinct outputs for in-flight rows.
 *
 * From tests/esimd_bridge/test_w32_row_absmax_f16_lab.py, run
 * ensure_compiled() outside the GPU lock. Under gpu_lock.py run
 * python -B -m unittest discover -s tests/esimd_bridge
 *     -p test_w32_row_absmax_f16_lab.py -v
 * Add -k test_stress_ for signed zeros, negative rows, special values,
 * 100 sampled widths and interleaved submissions on two XPU streams.
 */
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>

namespace es = sycl::ext::intel::esimd;

struct W32RowAbsmaxF16Kernel {
    const sycl::half* x;
    float* out;
    int cols;
    int rows;

    static constexpr size_t BX = 32;
    static constexpr int VL = 32;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const size_t r = it.get_group(0) * BX + it.get_local_id(0);
        if (r >= static_cast<size_t>(rows))
            return;

        const sycl::half* row = x + r * cols;
        es::simd<uint16_t, VL> peak = 0;
        // Positive binary16 encodings are ordered by magnitude. All NaNs
        // sort above infinity, even if floating-point fast math is enabled.
        auto fold = [&](es::simd<sycl::half, VL> v) SYCL_ESIMD_FUNCTION {
            es::simd<uint16_t, VL> mag = v.bit_cast_view<uint16_t>().read();
            mag &= uint16_t{0x7fff};
            peak.merge(mag, mag > peak);
        };

        // Peel one half if needed so odd strides and sliced inputs can use
        // the same dword-aligned block loads as the common even-width case.
        const int first = (reinterpret_cast<uintptr_t>(row) & 2u) ? 1 : 0;
        if (first)
            peak[0] = sycl::bit_cast<uint16_t>(row[0]) & 0x7fffu;
        constexpr es::properties props{es::alignment<4>};
        const int full = cols - (cols - first) % VL;
#pragma unroll 4
        for (int j = first; j < full; j += VL)
            fold(es::block_load<sycl::half, VL>(row + j, props));

        if (full != cols) {
            es::simd<uint32_t, VL> offsets(0, sizeof(sycl::half));
            es::simd_mask<VL> valid = offsets < (cols - full) * 2u;
            es::simd<sycl::half, VL> zero = sycl::half(0.0f);
            fold(es::gather<sycl::half, VL>(row + full, offsets, valid, zero));
        }
        const uint16_t bits = es::hmax<uint16_t>(peak);
        out[r] = static_cast<float>(sycl::bit_cast<sycl::half>(bits));
    }
};

void host_launch_w32_row_absmax_f16(sycl::queue& q, const sycl::half* x,
                                    float* out, int cols, int rows) {
    constexpr size_t bx = W32RowAbsmaxF16Kernel::BX;
    const size_t gx = (static_cast<size_t>(rows) + bx - 1) / bx;
    q.submit([&](sycl::handler& h) {
        h.parallel_for<W32RowAbsmaxF16Kernel>(
            sycl::nd_range<1>(sycl::range<1>(gx * bx), sycl::range<1>(bx)),
            W32RowAbsmaxF16Kernel{x, out, cols, rows});
    });
}
