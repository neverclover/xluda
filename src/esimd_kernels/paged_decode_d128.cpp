#include "paged_decode_kernels.hpp"

void host_launch_paged_d128(
    sycl::queue& q,
    const sycl::half* q_ptr, const sycl::half* k_cache_ptr, const sycl::half* v_cache_ptr,
    sycl::half* out_ptr, const int* seq_lens_ptr, const int* indptr_ptr, const int* indices_ptr,
    int page_size, int layout_is_hnd, int num_heads_q, int num_heads_kv, float scale, int gx) {
    q.submit([&](sycl::handler& h) {
        h.parallel_for<PagedDecodeF16Kernel<128>>(
            sycl::nd_range<1>(sycl::range<1>((size_t)gx * 64u), sycl::range<1>(64u)),
            PagedDecodeF16Kernel<128>{q_ptr, k_cache_ptr, v_cache_ptr, out_ptr, seq_lens_ptr,
                               indptr_ptr, indices_ptr, page_size, layout_is_hnd,
                               num_heads_q, num_heads_kv, scale});
    });
}
