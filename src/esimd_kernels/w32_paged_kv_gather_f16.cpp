/*
 * DG2 ESIMD paged KV gather. All arrays are contiguous, row-major and
 * non-overlapping. The flat ABI, in order (ppppppiiii), is
 *
 *   0 const sycl::half* k_cache    [num_physical_pages, page_size, h_kv, d_head]
 *   1 const sycl::half* v_cache    same NHD layout as k_cache
 *   2 const int*        block_table [batch, max_blocks_per_seq] physical page IDs
 *   3 const int*        seq_lens   [batch] valid token counts in [0, max_seq]
 *   4 sycl::half*       out_k      [batch, max_seq, h_kv, d_head]
 *   5 sycl::half*       out_v      same layout as out_k
 *   6 int page_size                8, 16 or 32 tokens
 *   7 int h_kv                     positive KV head count
 *   8 int d_head                   64 or 128 channels (multiple of 16)
 *   9 int max_blocks_per_seq       positive block table row width
 *
 * max_seq = page_size * max_blocks_per_seq must fit int32. For t < seq_lens[b]
 * read page block_table[b, t / page_size] in [0, num_physical_pages) at
 * slot t % page_size. Pages may be shared. Padding writes positive FP16
 * zeros without looking up a page, so unused table entries may be invalid.
 *
 * Launch bx = 32, gx = batch * (max_seq / 8) * h_kv (positive uint32).
 * Each group covers eight tokens of one head. Four ESIMD work-items per
 * token copy 16 adjacent channels each, twice for d_head = 128. Every
 * tile fits within a page since page_size % 8 == 0. Batch is implicit.
 *
 * From the checkout root, use xpu-daily to import the test module from
 * tests/esimd_bridge and call ensure_compiled() outside the GPU lock.
 * Run xpu-daily under gpu_lock.py with the following arguments
 *   -B -m unittest discover -s tests/esimd_bridge
 *      -p test_w32_paged_kv_gather_f16_lab.py -v
 * Add -k test_stress_ to select the five stress cases. These exercise
 * NaN-filled unused pages, empty and full rows, 65 heads, 50 consecutive
 * pointer changes on one handle, and a 128-sequence throughput comparison.
 * Keep all submitted buffers alive until the stream completes. Each call
 * stages six current device addresses followed by the four int32 scalars.
 * No deployment is needed.
 *
 * A770 sample for [4, 128, 8, 128] with 16-token pages, 128 submissions
 * and one final sync per timed batch, in microseconds per K/V pair
 *   ESIMD 63.48, torch FP16 index_select + masked_fill_ 258.51.
 * The lab test documents the lengths and precomputed baseline inputs.
 */
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>

namespace es = sycl::ext::intel::esimd;

struct W32PagedKVGatherF16Kernel {
    const sycl::half* k_cache;
    const sycl::half* v_cache;
    const int* block_table;
    const int* seq_lens;
    sycl::half* out_k;
    sycl::half* out_v;
    int page_size;
    int h_kv;
    int d_head;
    int max_blocks_per_seq;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int VL = 16;
        constexpr es::properties props{es::alignment<2>};
        const uint32_t group = it.get_group(0);
        const int lid = it.get_local_id(0);
        const uint32_t head = group % h_kv;
        const uint32_t tile = group / h_kv;
        const uint32_t tiles_per_seq = (page_size / 8) * max_blocks_per_seq;
        const uint32_t b = tile / tiles_per_seq;
        const int t = (tile % tiles_per_seq) * 8 + lid / 4;
        const size_t row = static_cast<size_t>(tile) * 8 + lid / 4;
        const size_t dst = (row * h_kv + head) * d_head;

        const bool valid = t < seq_lens[b];
        size_t src = 0;
        if (valid) {
            const size_t block = static_cast<size_t>(b) * max_blocks_per_seq + t / page_size;
            const size_t page = block_table[block];
            src = ((page * page_size + t % page_size) * h_kv + head) * d_head;
        }

        for (int c = (lid % 4) * VL; c < d_head; c += 4 * VL) {
            es::simd<sycl::half, VL> k = 0;
            es::simd<sycl::half, VL> v = 0;
            if (valid) {
                k = es::block_load<sycl::half, VL>(k_cache + src + c, props);
                v = es::block_load<sycl::half, VL>(v_cache + src + c, props);
            }
            es::block_store<sycl::half, VL>(out_k + dst + c, k, props);
            es::block_store<sycl::half, VL>(out_v + dst + c, v, props);
        }
    }
};

void host_launch_w32_paged_kv_gather_f16(
    sycl::queue& q, const sycl::half* k_cache, const sycl::half* v_cache,
    const int* block_table, const int* seq_lens, sycl::half* out_k, sycl::half* out_v,
    int page_size, int h_kv, int d_head, int max_blocks_per_seq, int batch) {
    const size_t gx = static_cast<size_t>(batch) * (page_size / 8) * max_blocks_per_seq * h_kv;
    q.submit([&](sycl::handler& h) {
        h.parallel_for<W32PagedKVGatherF16Kernel>(
            sycl::nd_range<1>(sycl::range<1>(gx * 32), sycl::range<1>(32)),
            W32PagedKVGatherF16Kernel{k_cache, v_cache, block_table, seq_lens, out_k, out_v,
                                      page_size, h_kv, d_head, max_blocks_per_seq});
    });
}
