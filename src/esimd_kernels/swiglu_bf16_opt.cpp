// Production ESIMD kernel candidate promoted from w32_silu_mul_bf16.cpp (staged wave32 lab).
// Production stem: swiglu_bf16_opt, sig="ppii" (4 flat args), bx=32 fixed on native handle.
// Original kernel math and launch geometry below unchanged from lab prototype.
/*
 * DG2 ESIMD packed BF16 SwiGLU. The sole entry W32SiluMulBF16 takes
 * four individual Level Zero arguments in the following order.
 *   0  const bf16* x    contiguous [rows, 2*cols], gate then value per row
 *   1  bf16* out        contiguous [rows, cols], separate from x
 *   2  int cols         positive, divisible by 8
 *   3  int rows         positive
 * Both base addresses must be 16-byte aligned. Strides are in elements.
 * bx = 32, gx = rows * ceil(cols / 512) groups (must fit uint32_t).
 * Each group covers one 512-column tile within a row. An 8-element
 * final block keeps the loads and store inside that row without padding.
 * Compute gate * sigmoid(gate) * value in FP32 and round once to BF16.
 *
 * Use ensure_compiled() in test_w32_silu_mul_bf16_lab.py outside the GPU
 * lock. Under gpu_lock.py run unittest discover -s tests/esimd_bridge
 * -p test_w32_silu_mul_bf16_lab.py for all 15 cases. Add -k test_stress_
 * for the five cases covering widths up to 32768, gates in [-20, 20],
 * zeros and signs, 1024 tagged rows and 20 buffer pairs on one handle.
 * In one A770 run with 150 iterations at [256, 11008], the mean time
 * was 106.42 us here and 133.98 us for torch BF16 SiLU followed by mul.
 * Rotating the 20 pairs over 120 iterations at [64, 4104] averaged
 * 53.50 us vs 131.86 us, including pointer updates and one final sync.
 */
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>

namespace es = sycl::ext::intel::esimd;
using bf16 = sycl::ext::oneapi::bfloat16;

namespace {
constexpr uint32_t BX = 32;
constexpr uint32_t VL = 16;
constexpr uint32_t TILE = BX * VL;

template <int N>
SYCL_ESIMD_FUNCTION inline void swiglu_block(const bf16* gate, const bf16* value, bf16* dst) {
    constexpr es::properties aligned{es::alignment<16>};
    const auto g = es::convert<float>(es::block_load<bf16, N>(gate, aligned));
    const auto v = es::convert<float>(es::block_load<bf16, N>(value, aligned));
    const es::simd<float, N> sigmoid = 1.0f / (1.0f + es::exp(-g));
    es::block_store<bf16, N>(dst, es::convert<bf16>(g * sigmoid * v), aligned);
}
} // namespace

class W32SiluMulBF16;

void host_launch_w32_silu_mul_bf16(sycl::queue& q, const bf16* x, bf16* out, int cols, int rows) {
    const size_t groups = size_t(rows) * ((size_t(cols) + TILE - 1) / TILE);
    q.submit([&](sycl::handler& h) {
        h.parallel_for<W32SiluMulBF16>(
            sycl::nd_range<1>(sycl::range<1>(groups * BX), sycl::range<1>(BX)),
            [x, out, cols, rows](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                const uint32_t tiles = (uint32_t(cols) + TILE - 1) / TILE;
                const uint32_t group = it.get_group(0);
                const uint32_t row = group / tiles;
                const uint32_t col = (group - row * tiles) * TILE + it.get_local_id(0) * VL;
                if (row >= uint32_t(rows) || col >= uint32_t(cols))
                    return;

                const size_t offset = size_t(row) * cols;
                const bf16* gate = x + 2 * offset + col;
                bf16* dst = out + offset + col;
                if (col + VL <= uint32_t(cols))
                    swiglu_block<VL>(gate, gate + cols, dst);
                else
                    swiglu_block<8>(gate, gate + cols, dst);
            });
    });
}
