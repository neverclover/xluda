/*
 * Direct paged QK^T scores for one query per (batch, query head) on DG2.
 * Launch gx = B * Hq, bx = 64. The twelve fields below are the flat ABI.
 * Q is contiguous FP16 [B, Hq, D], K is FP16 [pages, page_size, Hkv, D]
 * in NHD order, and scores are FP32 [B, Hq, max_kv_slots]. Hkv divides
 * Hq, 1 <= D <= 128, page_size >= 1. The caller supplies scale (usually
 * 1/sqrt(D)) and int32 CSR offsets [B+1], page IDs and last lengths [B].
 *
 * Each group stages its Q in 512 bytes of SLM. After one barrier, each
 * work-item owns every 64th score and reads its K row directly from the
 * physical page. Page IDs can repeat, so logical length is computed in 64
 * bits before clipping to max_kv_slots. Empty sequences and padding retain
 * the caller's values. This scoring step needs no contiguous K buffer,
 * cross-thread sum, softmax or V input.
 *
 * From the checkout root, run xpu-daily under gpu_lock.py with
 *   -B -X utf8 -m unittest discover -s tests/esimd_bridge
 *   -p test_paged_qk_direct_lab.py -v
 * Append -k test_stress_ to run the six stress tests alone. They cover
 * page sizes 1 and 32, 300 pages sampled from 4096, per-head GQA mapping,
 * full and one-short rows with 64-float guards, 20 fresh sets of device
 * pointers on one handle, and clipped lengths straddling 2^31 slots.
 * All 17 tests require 12 kernel arguments and zero register spill.
 * The test builds the standalone device module in kernels_lab on a source
 * hash change and submits it through the installed native Level Zero bridge.
 *
 * A770 sample, B=8, Hq=32, Hkv=8, D=128, page_size=16, length=1024,
 * shuffled pages, 10 warmups then 50 submissions with one final sync.
 * Mean wall time was 253.49 us for direct scoring into preallocated output
 * and 696.54 us for PyTorch gather, FP32 K conversion, grouped matmul
 * and scaling including allocations (2.748x baseline/direct).
 */
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <algorithm>
#include <cstdint>
#include <functional>

namespace es = sycl::ext::intel::esimd;

struct PagedQkDirectLabKernel {
    static constexpr int BX = 64;
    const sycl::half* q;
    const sycl::half* k_cache;
    float* scores_out;
    const int* kv_indptr;
    const int* kv_indices;
    const int* last_page_len;
    int page_size;
    int max_kv_slots;
    int num_heads_q;
    int num_heads_kv;
    int head_dim;
    float scale;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<512>();
        const int bh = static_cast<int>(it.get_group(0));
        const int b = bh / num_heads_q;
        const int hq = bh % num_heads_q;
        const int lid = static_cast<int>(it.get_local_id(0));
        const int group_sz = num_heads_q / num_heads_kv;
        const int hkv = hq / group_sz;
        const size_t q_base = static_cast<size_t>(bh) * head_dim;
        for (int d = lid; d < head_dim; d += BX) {
            es::slm_scalar_store<float>(d * sizeof(float), static_cast<float>(q[q_base + d]));
        }
        es::barrier();

        const int first = kv_indptr[b];
        const int npg = kv_indptr[b + 1] - first;
        int64_t kv_len = 0;
        if (npg > 0) {
            kv_len = static_cast<int64_t>(npg - 1) * page_size + last_page_len[b];
        }
        const uint32_t limit = static_cast<uint32_t>(std::min<int64_t>(kv_len, max_kv_slots));

        constexpr int VL = 16;
        constexpr es::properties props{es::alignment<2>};
        const size_t out_base = static_cast<size_t>(bh) * max_kv_slots;
        // The last stride can pass INT_MAX even though every written index fits.
        for (uint32_t s = lid; s < limit; s += BX) {
            const int lpg = s / page_size;
            const int slot = s - lpg * page_size;
            const size_t phys = static_cast<size_t>(kv_indices[first + lpg]);
            const size_t row = (phys * page_size + slot) * num_heads_kv + hkv;
            const sycl::half* krow = k_cache + row * head_dim;

            es::simd<float, VL> partial(0.0f);
            int d = 0;
            for (; d + VL <= head_dim; d += VL) {
                auto qv = es::slm_block_load<float, VL>(d * sizeof(float));
                auto kv = es::block_load<sycl::half, VL>(krow + d, props);
                partial += qv * es::convert<float>(kv);
            }
            float acc = es::reduce<float>(partial, std::plus<>{});
            for (; d < head_dim; ++d) {
                acc += es::slm_scalar_load<float>(d * sizeof(float)) * static_cast<float>(krow[d]);
            }
            scores_out[out_base + s] = acc * scale;
        }
    }
};

void host_launch_paged_qk_direct_lab(
    sycl::queue& queue, const sycl::half* q, const sycl::half* k_cache, float* scores_out,
    const int* kv_indptr, const int* kv_indices, const int* last_page_len,
    int page_size, int max_kv_slots, int num_heads_q, int num_heads_kv, int head_dim,
    float scale, int batch_size) {
    constexpr size_t BX = PagedQkDirectLabKernel::BX;
    const size_t gx = static_cast<size_t>(batch_size) * num_heads_q;
    queue.submit([&](sycl::handler& h) {
        h.parallel_for<PagedQkDirectLabKernel>(
            sycl::nd_range<1>(sycl::range<1>(gx * BX), sycl::range<1>(BX)),
            PagedQkDirectLabKernel{q, k_cache, scores_out, kv_indptr, kv_indices,
                                   last_page_len, page_size, max_kv_slots, num_heads_q,
                                   num_heads_kv, head_dim, scale});
    });
}
