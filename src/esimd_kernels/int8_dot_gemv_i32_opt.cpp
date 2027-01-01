// Production ESIMD kernel candidate promoted from w32_int8_dot_gemv_i32.cpp (staged wave32 lab).
// Production stem: int8_dot_gemv_i32_opt, sig="pppii" (5 flat args), bx=8 fixed on native handle.
// Original kernel math and launch geometry below unchanged from lab prototype.
/*
 * Exact signed INT8 GEMV for DG2. Level Zero arguments in order (pppii)
 *   0  const int8_t*  w    contiguous row-major [M, K], byte aligned
 *   1  const int8_t*  x    contiguous [K], byte aligned
 *   2  int32_t*       y    contiguous [M], 4-byte aligned, disjoint from w and x
 *   3  int            M    positive row count
 *   4  int            K    1..65536, lab tests use K <= 32768
 * No divisibility or padding requirements. Launch bx = 8, gx = ceil(M / 8).
 * Each ESIMD work-item writes one row. Every partial sum is bounded in
 * magnitude by K * 128 * 128 <= 2^30, including the final horizontal sum.
 * In tests/esimd_bridge/test_w32_int8_dot_gemv_i32_lab.py, call
 * ensure_compiled() outside gpu_lock to cache the DG2 zebin. Under the lock,
 * run unittest discovery for that file. Add -k test_extended to select the
 * signed extremes, unit impulses, odd sizes, 100 queued argument changes
 * and FP16 throughput comparison. CPU INT64 is the exact reference.
 */
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>
#include <functional>

namespace es = sycl::ext::intel::esimd;
constexpr size_t RowsPerGroup = 8;

struct W32Int8DotGemvI32Kernel {
    const int8_t* w;
    const int8_t* x;
    int32_t* y;
    int M;
    int K;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const size_t m = it.get_global_id(0);
        if (m >= static_cast<size_t>(M))
            return;
        const int8_t* row = w + m * K;
        constexpr int VL = 16;
        constexpr int Block = 4 * VL;
        constexpr es::properties byte_aligned{es::alignment<1>};
        es::simd<int32_t, VL> acc = 0;
        int k = 0;
        for (; k + Block <= K; k += Block) {
            // A signed dword operand encodes four signed bytes for DP4A.
            auto wb = es::block_load<int8_t, Block>(row + k, byte_aligned);
            auto xb = es::block_load<int8_t, Block>(x + k, byte_aligned);
            es::simd<int32_t, VL> wp = wb.bit_cast_view<int32_t>();
            es::simd<int32_t, VL> xp = xb.bit_cast_view<int32_t>();
            acc = es::dp4a<int32_t>(acc, wp, xp);
        }

        // Mask both reads, including the last row and an unpadded vector.
        const es::simd<int, VL> lane(0, 1);
        const es::simd<int8_t, VL> zero = 0;
        for (; k < K; k += VL) {
            const es::simd_mask<VL> valid = lane < (K - k);
            auto wt = es::gather<int8_t, VL, 1>(row + k, lane, valid, zero);
            auto xt = es::gather<int8_t, VL, 1>(x + k, lane, valid, zero);
            acc += es::convert<int32_t>(wt) * es::convert<int32_t>(xt);
        }
        y[m] = es::reduce<int32_t>(acc, std::plus<>{});
    }
};

void host_launch_w32_int8_dot_gemv_i32(sycl::queue& q, const int8_t* w,
                                       const int8_t* x, int32_t* y, int M, int K) {
    const size_t gx = (M + RowsPerGroup - 1) / RowsPerGroup;
    q.submit([&](sycl::handler& h) {
        h.parallel_for<W32Int8DotGemvI32Kernel>(
            sycl::nd_range<1>(sycl::range<1>(gx * RowsPerGroup), sycl::range<1>(RowsPerGroup)),
            W32Int8DotGemvI32Kernel{w, x, y, M, K});
    });
}
