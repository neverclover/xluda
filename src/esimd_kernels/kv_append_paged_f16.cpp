#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>

struct KvAppendPagedF16Kernel {
    sycl::half* k_cache_ptr;        /* arg 0 */
    sycl::half* v_cache_ptr;        /* arg 1 */
    const sycl::half* k_new_ptr;    /* arg 2 */
    const sycl::half* v_new_ptr;    /* arg 3 */
    const void* bt_ptr;             /* arg 4 */
    const void* seq_ptr;            /* arg 5 */
    int* seq_after_ptr;             /* arg 6 */
    int page_size;                  /* arg 7 */
    int num_heads_kv;               /* arg 8 */
    int head_dim;                   /* arg 9 */
    int sk_new;                     /* arg 10 */
    int kcs0;                       /* arg 11 */
    int kcs1;                       /* arg 12 */
    int kcs2;                       /* arg 13 */
    int kcs3;                       /* arg 14 */
    int bt_s0;                      /* arg 15 */
    int seq_s0;                     /* arg 16 */
    int bt_cols;                    /* arg 17 */
    int max_phys_pages;             /* arg 18 */
    int bt_is_i64;                  /* arg 19 */
    int seq_is_i64;                 /* arg 20 */

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        if (num_heads_kv <= 0 || sk_new <= 0 || page_size <= 0) return;
        const int grp = (int)it.get_group(0);
        const int lid = (int)it.get_local_id(0);
        const int h = grp % num_heads_kv;
        const int t = grp / num_heads_kv;
        const int s = t % sk_new;
        const int b = t / sk_new;

        long long seq_b = 0;
        if (seq_is_i64 != 0) {
            seq_b = reinterpret_cast<const long long*>(seq_ptr)[(size_t)b * (size_t)seq_s0];
        } else {
            seq_b = (long long)reinterpret_cast<const int*>(seq_ptr)[(size_t)b * (size_t)seq_s0];
        }
        if (lid == 0 && s == 0 && h == 0 && seq_after_ptr != nullptr) {
            seq_after_ptr[b] = (int)(seq_b + (long long)sk_new);
        }

        const long long pos = seq_b + (long long)s;
        if (pos < 0) return;
        const long long lp = pos / (long long)page_size;
        const long long off = pos % (long long)page_size;
        if (lp < 0 || lp >= (long long)bt_cols) return;

        long long phys = -1;
        if (bt_is_i64 != 0) {
            phys = reinterpret_cast<const long long*>(bt_ptr)[(size_t)b * (size_t)bt_s0 + (size_t)lp];
        } else {
            phys = (long long)reinterpret_cast<const int*>(bt_ptr)[(size_t)b * (size_t)bt_s0 + (size_t)lp];
        }
        if (phys < 0 || phys >= (long long)max_phys_pages) return;

        const size_t base_c = (size_t)phys * (size_t)kcs0
                            + (size_t)off * (size_t)kcs1
                            + (size_t)h * (size_t)kcs2;
        const size_t base_n = (((size_t)b * (size_t)sk_new + (size_t)s) * (size_t)num_heads_kv
                              + (size_t)h) * (size_t)head_dim;
        for (int e = lid; e < head_dim; e += 64) {
            const size_t co = base_c + (size_t)e * (size_t)kcs3;
            const size_t no = base_n + (size_t)e;
            k_cache_ptr[co] = k_new_ptr[no];
            v_cache_ptr[co] = v_new_ptr[no];
        }
    }
};

void host_launch_kv_append_f16(
    sycl::queue& q,
    sycl::half* k_cache_ptr, sycl::half* v_cache_ptr,
    const sycl::half* k_new_ptr, const sycl::half* v_new_ptr,
    const void* bt_ptr, const void* seq_ptr, int* seq_after_ptr,
    int page_size, int num_heads_kv, int head_dim, int sk_new,
    int kcs0, int kcs1, int kcs2, int kcs3,
    int bt_s0, int seq_s0, int bt_cols, int max_phys_pages,
    int bt_is_i64, int seq_is_i64, int gx) {
    q.submit([&](sycl::handler& h) {
        h.parallel_for<KvAppendPagedF16Kernel>(
            sycl::nd_range<1>(sycl::range<1>((size_t)gx * 64u), sycl::range<1>(64u)),
            KvAppendPagedF16Kernel{
                k_cache_ptr, v_cache_ptr, k_new_ptr, v_new_ptr, bt_ptr, seq_ptr, seq_after_ptr,
                page_size, num_heads_kv, head_dim, sk_new,
                kcs0, kcs1, kcs2, kcs3, bt_s0, seq_s0, bt_cols, max_phys_pages,
                bt_is_i64, seq_is_i64});
    });
}
