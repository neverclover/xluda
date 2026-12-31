/**
 * DG2 ESIMD lab for the unpack stage of weight-only GEMV.
 * Call host_launch_dequant_u4_f16(queue, packed, scales, out, n, group_size)
 * with positive int32 counts and n divisible by group_size. Launch ceil(n / 512)
 * groups of 64 work-items. The three USM buffers contain ceil(n / 2) bytes,
 * n / group_size FP32 scales and n FP16 outputs in row-major order.
 *
 * Byte j holds unsigned q[2*j] in bits 0..3 and q[2*j+1] in bits 4..7.
 * Multiply by scales[i / group_size] in FP32 and round once to half. The raw
 * pointers carry no tensor view flags. Materialize lazy negation on inputs
 * with resolve_neg() and supply a separate, directly writable output buffer.
 *
 * Run the full lab from the worktree root with the xpu-daily environment.
 * Append -k test_stress for random shapes, extreme scales, invalid buffers
 * and repeated launches through the same Level Zero kernel handle.
 *
 * python -B G:\xluda-esimd\gpu_lock.py --wait-timeout 1800 --cmd-timeout 600 -- ^
 *   G:\cuda-a770-testbed\venvs\xpu-daily\Scripts\python.exe -B -X utf8 -m unittest ^
 *   discover -s tests/esimd_bridge -p "test_dequant_u4_lab.py" -v
 */
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>

namespace es = sycl::ext::intel::esimd;
constexpr int BX = 64;
constexpr int EPT = 8;

struct DequantU4F16Kernel {
    const uint8_t* packed_ptr;
    const float* scales_ptr;
    sycl::half* out_ptr;
    int n;
    int group_size;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int gid = int(it.get_group(0)) * BX + int(it.get_local_id(0));
        const int first = gid * EPT;
        if (first >= n) {
            return;
        }

        // An aligned group contains whole vectors, so one scale covers all lanes.
        if (group_size % EPT == 0 && n - first >= EPT) {
            constexpr es::properties byte_props{es::alignment<1>};
            constexpr es::properties half_props{es::alignment<2>};
            auto bytes = es::block_load<uint8_t, EPT / 2>(packed_ptr + (first >> 1), byte_props);
            es::simd<int, EPT> codes;
            codes.select<EPT / 2, 2>(0) = bytes & 15;
            codes.select<EPT / 2, 2>(1) = bytes >> 4;
            auto values = es::convert<float>(codes) * scales_ptr[first / group_size];
            es::block_store<sycl::half, EPT>(out_ptr + first, es::convert<sycl::half>(values), half_props);
            return;
        }

        // A group can end between two nibbles of the same byte.
        for (int lane = 0; lane < EPT; ++lane) {
            const int idx = first + lane;
            if (idx < n) {
                const int byte_idx = idx >> 1;
                const int shift = (idx & 1) * 4;
                const int q = (packed_ptr[byte_idx] >> shift) & 15;
                out_ptr[idx] = sycl::half(float(q) * scales_ptr[idx / group_size]);
            }
        }
    }
};

void host_launch_dequant_u4_f16(
    sycl::queue& queue, const uint8_t* packed_ptr, const float* scales_ptr,
    sycl::half* out_ptr, int n, int group_size) {
    if (n <= 0 || group_size <= 0 || n % group_size != 0) {
        return;
    }
    const size_t gx = 1 + (n - 1) / (BX * EPT);
    queue.submit([&](sycl::handler& h) {
        h.parallel_for<DequantU4F16Kernel>(
            sycl::nd_range<1>(sycl::range<1>(gx * BX), sycl::range<1>(BX)),
            DequantU4F16Kernel{packed_ptr, scales_ptr, out_ptr, n, group_size});
    });
}
