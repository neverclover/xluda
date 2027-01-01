/*
 * DG2 MoE router, single ESIMD entry. All matrices are contiguous row-major
 * USM buffers, mutually disjoint and aligned to at least 4 bytes. L0 ABI:
 *   0  const float *logits       [tokens, num_experts], finite FP32
 *   1  float       *out_weights  [tokens, top_k], softmax of selected logits
 *   2  int         *out_indices  [tokens, top_k], original int32 columns
 *   3  int num_experts           1..256, no divisibility requirement
 *   4  int top_k                 1..min(8, num_experts)
 *   5  int tokens                positive row count
 * bx = 32, gx = ceil(tokens / 32), y = z = 1. One ESIMD work-item per row.
 * The SYCL functor captures become six separate L0 arguments (pppiii).
 * Select in descending logit order, breaking ties by smaller column first.
 * Each 32-column tile contributes a maximum. Only the winning tile needs a
 * new maximum after removing one lane. No shared memory or barriers.
 * From the worktree root, put tests/esimd_bridge on the Python import path
 * and call test_w32_topk_moe_f32_lab.ensure_compiled() outside gpu_lock.
 * Under gpu_lock use xpu-daily Python with -B -m unittest discover
 * -s tests/esimd_bridge -p test_w32_topk_moe_f32_lab.py -v. Add
 * -k test_stress_ for 200 seeded shapes, ties, large negatives, odd row
 * counts and a 500-run replay with guard regions around all three buffers.
 */
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>
#include <functional>

namespace es = sycl::ext::intel::esimd;

struct W32TopKMoeF32Kernel {
    const float *logits;
    float *out_weights;
    int *out_indices;
    int num_experts;
    int top_k;
    int tokens;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const size_t row = it.get_global_id(0);
        if (row >= static_cast<size_t>(tokens))
            return;

        constexpr uint32_t sign = 0x80000000u;
        constexpr es::properties props{es::alignment<4>};
        const float *src = logits + row * num_experts;
        es::simd<uint32_t, 256> ranks(0u);
        es::simd<uint32_t, 8> maxima(0u);
        const es::simd<int, 32> lanes(0, 1);
        const es::simd<uint32_t, 32> offsets(0, sizeof(float));

#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const int start = b * 32;
            if (start < num_experts) {
                es::simd<float, 32> x;
                if (start + 32 <= num_experts) {
                    x = es::block_load<float, 32>(src + start, props);
                } else {
                    x = es::gather<float, 32>(src + start, offsets,
                        lanes < num_experts - start, es::simd<float, 32>(0.0f));
                }

                // Map FP32 to unsigned order without rounding even subnormals.
                // Fold -0 into +0, invert negatives and flip the sign of positives.
                // Rank zero is strictly below every finite input, including -FLT_MAX.
                es::simd<uint32_t, 32> bits = x.bit_cast_view<uint32_t>().read();
                bits.merge(0u, bits == sign);
                es::simd<uint32_t, 32> tile = bits ^ sign;
                tile.merge(~bits, bits >= sign);
                tile.merge(0u, lanes >= num_experts - start);
                ranks.select<32, 1>(start) = tile;
                maxima[b] = es::hmax<uint32_t>(tile);
            }
        }

        es::simd<int, 8> indices(0);
        es::simd<uint32_t, 8> winners(0u);
        for (int k = 0; k < top_k; ++k) {
            const uint32_t best = es::hmax<uint32_t>(maxima);
            // First matching tile, then first matching lane within that tile.
            const uint32_t b = es::fbl(es::pack_mask(maxima == best));
            es::simd<uint32_t, 32> tile = ranks.select<32, 1>(b * 32).read();
            const uint32_t lane = es::fbl(es::pack_mask(tile == best));
            indices[k] = b * 32 + lane;
            winners[k] = best;
            tile[lane] = 0u;
            ranks.select<32, 1>(b * 32) = tile;
            maxima[b] = es::hmax<uint32_t>(tile);
        }

        // Reverse the ordering transform before FP32 max-shifted softmax.
        const es::simd<int, 8> slots(0, 1);
        es::simd<uint32_t, 8> raw = winners ^ sign;
        raw.merge(~winners, winners < sign);
        es::simd<float, 8> chosen = raw.bit_cast_view<float>().read();
        const float peak = chosen[0];
        chosen.merge(peak, slots >= top_k);
        es::simd<float, 8> weights = es::exp(chosen - peak);
        weights.merge(0.0f, slots >= top_k);
        const float denom = es::reduce<float>(weights, std::plus<>{});
        weights /= denom;

        const size_t dst = row * top_k;
        const es::simd<uint32_t, 8> bytes(0, sizeof(float));
        es::scatter<float, 8>(out_weights + dst, bytes, weights, slots < top_k);
        es::scatter<int, 8>(out_indices + dst, bytes, indices, slots < top_k);
    }
};

void host_launch_w32_topk_moe_f32(sycl::queue &q, const float *logits,
                                   float *weights, int *indices,
                                   int num_experts, int top_k, int tokens) {
    const size_t groups = (static_cast<size_t>(tokens) + 31) / 32;
    q.submit([&](sycl::handler &h) {
        h.parallel_for<W32TopKMoeF32Kernel>(
            sycl::nd_range<1>(sycl::range<1>(groups * 32), sycl::range<1>(32)),
            W32TopKMoeF32Kernel{logits, weights, indices, num_experts, top_k, tokens});
    });
}
