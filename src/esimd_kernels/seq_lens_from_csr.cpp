#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>

namespace es = sycl::ext::intel::esimd;

struct SeqLensFromCsrKernel {
    const int* indptr;         /* arg 0: int32[B+1] */
    const int* last_page_len;  /* arg 1: int32[B] */
    int* seq_lens;             /* arg 2: int32[B] */
    int page_size;             /* arg 3: page_size in tokens */
    int num_b;                 /* arg 4: batch size B */

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int b = (int)it.get_group(0) * 64 + (int)it.get_local_id(0);
        if (b >= num_b) {
            return;
        }
        const int npg = indptr[b + 1] - indptr[b];
        int sk = 0;
        if (npg > 0) {
            sk = (npg - 1) * page_size + last_page_len[b];
        }
        seq_lens[b] = sk;
    }
};

void host_launch_seq_lens_from_csr(
    sycl::queue& q, const int* indptr, const int* last_page_len, int* seq_lens,
    int page_size, int num_b) {
    const int gx = (num_b + 63) / 64;
    q.submit([&](sycl::handler& h) {
        h.parallel_for<SeqLensFromCsrKernel>(
            sycl::nd_range<1>(sycl::range<1>((size_t)gx * 64u), sycl::range<1>(64u)),
            SeqLensFromCsrKernel{indptr, last_page_len, seq_lens, page_size, num_b});
    });
}
