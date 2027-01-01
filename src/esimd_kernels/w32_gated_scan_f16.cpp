/*
 * DG2 linear gated scan. The single ESIMD entry takes five flat arguments
 * (pppii), in order, with all matrices contiguous and row-major [T, C].
 *   0  const sycl::half* a   per-channel gates
 *   1  const sycl::half* x   additive inputs
 *   2  sycl::half* out       separate output storage
 *   3  int seq_len           T > 0
 *   4  int channels          C > 0, no divisibility requirement
 * Launch with bx = 1 and gx = ceil(C / 16) = 1 + (C - 1) / 16.
 * Each group owns 16 independent columns. Starting at h[-1] = 0, keep
 * h[t] = a[t] * h[t-1] + x[t] in FP32 registers across the entire sequence.
 * Only the stores round to FP16. No barrier or inter-group state is needed.
 * Build and run via tests/esimd_bridge/test_w32_gated_scan_f16_lab.py.
 * Call ensure_compiled() outside the GPU lock, then run unittest discovery
 * under gpu_lock.py. Add -k test_scan_ for the zero and unit gate checks,
 * impulse decay, all partial-vector widths and 30 distinct 50-step scans
 * queued on one handle. Omit the filter to run the entire lab suite.
 */
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>

namespace es = sycl::ext::intel::esimd;

constexpr int kScanWidth = 16;

struct W32GatedScanF16Kernel {
    const sycl::half* a;
    const sycl::half* x;
    sycl::half* out;
    int seq_len;
    int channels;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int VL = kScanWidth;
        const size_t ch = it.get_group(0) * VL;
        size_t offset = ch;
        es::simd<float, VL> h = 0.0f;

        if (ch + VL <= channels) {
            // Odd row strides and sliced inputs guarantee only half alignment.
            constexpr es::properties props{es::alignment<2>};
            for (int t = 0; t < seq_len; ++t, offset += channels) {
                auto gate = es::block_load<sycl::half, VL>(a + offset, props);
                auto input = es::block_load<sycl::half, VL>(x + offset, props);
                h = es::convert<float>(gate) * h + es::convert<float>(input);
                es::block_store<sycl::half, VL>(out + offset, es::convert<sycl::half>(h), props);
            }
        } else {
            // Predicate both loads and the store, including on intermediate rows.
            es::simd<uint32_t, VL> lane(0, 1);
            es::simd_mask<VL> valid = lane < static_cast<uint32_t>(channels - ch);
            es::simd<uint32_t, VL> bytes = lane * sizeof(sycl::half);
            for (int t = 0; t < seq_len; ++t, offset += channels) {
                auto gate = es::gather<sycl::half, VL>(a + offset, bytes, valid);
                auto input = es::gather<sycl::half, VL>(x + offset, bytes, valid);
                h = es::convert<float>(gate) * h + es::convert<float>(input);
                es::scatter<sycl::half, VL>(out + offset, bytes, es::convert<sycl::half>(h), valid);
            }
        }
    }
};

void host_launch_w32_gated_scan_f16(sycl::queue& q, const sycl::half* a, const sycl::half* x,
                                    sycl::half* out, int seq_len, int channels) {
    const size_t gx = 1 + (channels - 1) / kScanWidth;
    q.submit([&](sycl::handler& handler) {
        handler.parallel_for<W32GatedScanF16Kernel>(
            sycl::nd_range<1>(sycl::range<1>(gx), sycl::range<1>(1)),
            W32GatedScanF16Kernel{a, x, out, seq_len, channels});
    });
}
