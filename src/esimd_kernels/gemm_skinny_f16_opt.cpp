// Production ESIMD kernel candidate promoted from w32_gemm_skinny_f16.cpp (staged wave32 lab).
// Production stem: gemm_skinny_f16_opt, sig="pppiii" (6 flat args), bx=16 fixed on native handle.
// Original kernel math and launch geometry below unchanged from lab prototype.
/**
 * DG2 skinny GEMM. Exactly one ESIMD entry, with six separate arguments:
 *   0 const sycl::half *A  contiguous row-major [M,K]
 *   1 const sycl::half *B  contiguous row-major [K,N], no prepacking
 *   2       sycl::half *C  contiguous row-major [M,N], separate output
 *   3 int M in {1,4,16,32}
 *   4 int N > 0, N % 16 == 0
 *   5 int K > 0, K % 16 == 0
 * Launch bx=16, gx=(M / R) * (N / 16), R=min(M,8). The N tile varies
 * fastest. Each group computes R x 16 outputs of C = A @ B. Local ids
 * stripe the K/16 chunks to expose parallelism even for a single row.
 * Two SIMD8 FP16 DPAS operations reuse each A tile. Both the DPAS chains
 * and their cross-thread sum use FP32. Only the final store rounds to FP16.
 *
 * Lab usage from the worktree with xpu-daily and the deployed Layer B DLL:
 *   1. Outside gpu_lock.py, add tests/esimd_bridge to sys.path and call
 *      test_w32_gemm_skinny_f16_lab.ensure_compiled() to cache the DG2 ELF.
 *   2. Under gpu_lock.py run python -B -m unittest discover
 *      -s tests/esimd_bridge -p test_w32_gemm_skinny_f16_lab.py -v
 *      Append -k test_stress_ for the five additional boundary and load tests.
 * These check GEMV via FP32 torch.mv, irregular multiples of 16 up to K=4096,
 * exact zero tiles and rows, C tail guards, 50 queued input rebindings on one
 * handle and throughput against bias-free FP16 F.linear. Its contiguous [N,K]
 * weight is prepared from B before timing. F.linear allocates its result,
 * while the native kernel and torch.mm reuse preallocated output buffers.
 *
 * A770 sample, N=1024, K=2048, M=(1,4,16,32), 128 queued calls, us/call:
 *   DPAS     (114.01, 116.35, 115.12, 118.08)
 *   torch.mm (148.64, 232.88, 160.49, 182.93)
 * Separate F.linear run at the same sizes after eight warmups, us/call:
 *   DPAS     (116.69, 114.13, 113.96, 106.18)
 *   F.linear (170.39, 181.99, 156.54, 160.86)
 * These host timings include submission and one final sync per batch.
 */
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <cstdint>

namespace es = sycl::ext::intel::esimd;
using sycl::half;

struct W32GemmSkinnyF16 {
    const half *A;
    const half *B;
    half *C;
    int M, N, K;

    static constexpr int BX = 16;

    template <int R, int Align>
    SYCL_ESIMD_FUNCTION inline void tile(size_t group, int lid) const {
        constexpr es::properties mem{es::alignment<Align>};
        const size_t row = group / (N / 16) * R;
        const size_t col = group % (N / 16) * 16;
        es::simd<float, R * 8> left(0.0f), right(0.0f);

        for (size_t k = lid * 16; k < size_t(K); k += BX * 16) {
            es::simd<half, R * 16> a;
#pragma unroll
            for (int r = 0; r < R; ++r)
                a.template select<16, 1>(16 * r) =
                    es::block_load<half, 16>(A + (row + r) * K + k, mem);

            // DG2 src1 is eight rows of eight dwords. Each dword holds
            // B[k+2*p,n] in its low half and B[k+2*p+1,n] in its high half.
            es::simd<half, 128> b0, b1;
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                const half *b = B + (k + 2 * p) * N + col;
                es::simd<half, 16> even = es::block_load<half, 16>(b, mem);
                es::simd<half, 16> odd = es::block_load<half, 16>(b + N, mem);
                b0.select<8, 2>(16 * p)     = even.select<8, 1>(0);
                b0.select<8, 2>(16 * p + 1) = odd.select<8, 1>(0);
                b1.select<8, 2>(16 * p)     = even.select<8, 1>(8);
                b1.select<8, 2>(16 * p + 1) = odd.select<8, 1>(8);
            }
            left  = es::xmx::dpas<8, R, float>(left, b0, a);
            right = es::xmx::dpas<8, R, float>(right, b1, a);
        }

        // SLM is [worker, half-tile, row, column-within-8]. Workers with
        // no K chunk still publish zeros and participate in the barrier.
        constexpr int stride = 2 * R * 8 * sizeof(float);
        es::slm_block_store<float, R * 8>(lid * stride, left);
        es::slm_block_store<float, R * 8>(lid * stride + stride / 2, right);
        es::barrier();
        if (lid < 2 * R) {
            es::simd<float, 8> sum(0.0f);
#pragma unroll
            for (int t = 0; t < BX; ++t)
                sum += es::slm_block_load<float, 8>(t * stride + lid * 8 * sizeof(float));
            half *out = C + (row + lid % R) * N + col + (lid / R) * 8;
            es::block_store<half, 8>(out, es::convert<half>(sum), mem);
        }
    }

    template <int Align>
    SYCL_ESIMD_FUNCTION inline void dispatch(size_t group, int lid) const {
        if (M == 1)
            tile<1, Align>(group, lid);
        else if (M == 4)
            tile<4, Align>(group, lid);
        else
            tile<8, Align>(group, lid);
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<BX * 8 * 16 * sizeof(float)>();
        const size_t group = it.get_group(0);
        const int lid = int(it.get_local_id(0));
        // Row strides and tile offsets preserve 16-byte alignment. Select
        // block messages once per group, retaining support for sliced tensors.
        const auto bits = reinterpret_cast<uintptr_t>(A) |
                          reinterpret_cast<uintptr_t>(B) |
                          reinterpret_cast<uintptr_t>(C);
        if ((bits & 15) == 0)
            dispatch<16>(group, lid);
        else
            dispatch<2>(group, lid);
    }
};

void host_launch_w32_gemm_skinny_f16(sycl::queue &q, const half *A, const half *B,
                                     half *C, int M, int N, int K) {
    constexpr size_t bx = W32GemmSkinnyF16::BX;
    const size_t gx = size_t(M <= 8 ? 1 : M / 8) * (N / 16);
    q.submit([&](sycl::handler &h) {
        h.parallel_for<W32GemmSkinnyF16>(
            sycl::nd_range<1>(sycl::range<1>(gx * bx), sycl::range<1>(bx)),
            W32GemmSkinnyF16{A, B, C, M, N, K});
    });
}
