/*
 * DG2 packed BF16 GeGLU. Level Zero arguments in capture order:
 *   0  const sycl::ext::oneapi::bfloat16 *x    [rows, 2*cols], gate then value
 *   1  sycl::ext::oneapi::bfloat16 *out        [rows, cols], disjoint from x
 *   2  int cols                                positive multiple of 8
 * Both matrices are contiguous and need only BF16 alignment. Launch gx = rows
 * (rows > 0), bx = 32. Work-item lid starts at 16*lid and advances by
 * bx*16 = 512 columns. Only the owner of a final half block processes 8 lanes.
 *
 * FP32 GELU(g) = 0.5*g*(1+tanh(sqrt(2/pi)*(g+0.044715*g^3))).
 * Multiply by value in FP32 and round once to BF16. For zero results the
 * sign is the XOR of the gate and value signs, including saturated gates.
 *
 * From the worktree, use xpu-daily with tests/esimd_bridge on sys.path.
 * Call test_w32_gelu_mul_bf16_lab.ensure_compiled() outside gpu_lock first.
 * Run the following under gpu_lock with the same interpreter and DLL path:
 *   python -B -X utf8 -m unittest discover -s tests\esimd_bridge
 *       -p "test_w32_gelu_mul_bf16_lab.py" -v
 * Add -k test_stress_ for the inflection, saturation, signed zero, row and
 * guard checks, and the 127 x 8200 benchmark against a torch FP32 chain.
 * Both benchmarks time 128 queued calls with one sync at the batch end.
 */
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>

namespace es = sycl::ext::intel::esimd;
using bf16 = sycl::ext::oneapi::bfloat16;
constexpr unsigned BX = 32;

template <int N>
SYCL_ESIMD_FUNCTION inline void geglu_block(const bf16 *gate, const bf16 *value,
                                           bf16 *out) {
    constexpr es::properties props{es::alignment<2>};
    const auto g = es::convert<float>(es::block_load<bf16, N>(gate, props));
    const auto v = es::convert<float>(es::block_load<bf16, N>(value, props));

    // tanh already rounds to +/-1 in FP32 here. Bound the cubic only, keeping
    // the original gate as the multiplier even for very large finite inputs.
    es::simd<float, N> a = es::abs(g);
    a.merge(8.0f, a > 8.0f);
    const auto z = 0.7978845608028654f * (a + 0.044715f * a * a * a);
    const auto e = es::exp(-2.0f * z);
    es::simd<float, N> t = 1.0f - (2.0f * e) / (1.0f + e);
    t.merge(-t, g < 0.0f);
    const auto result = (0.5f * g * (1.0f + t)) * v;
    es::block_store<bf16, N>(out, es::convert<bf16>(result), props);
}

class W32GeluMulBF16Kernel;

void host_launch_w32_gelu_mul_bf16(sycl::queue &q, const bf16 *x, bf16 *out,
                                    int cols, int rows) {
    q.parallel_for<W32GeluMulBF16Kernel>(
        sycl::nd_range<1>(sycl::range<1>(size_t(rows) * BX), sycl::range<1>(BX)),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const bf16 *packed = x;
            bf16 *dst = out;
            const unsigned width = cols;
            const size_t offset = it.get_group(0) * size_t(width);
            const bf16 *gate = packed + 2 * offset;
            unsigned j = 16 * it.get_local_id(0);
            for (; j + 16 <= width; j += BX * 16)
                geglu_block<16>(gate + j, gate + width + j, dst + offset + j);
            if (j < width)
                geglu_block<8>(gate + j, gate + width + j, dst + offset + j);
        });
}
