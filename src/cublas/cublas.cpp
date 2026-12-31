#include "cublas_common.hpp"
#include "../cufft/cu_shared_uvm_compat.h"
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <memory>

using namespace a770_cublas;

namespace {

struct cublasContext {
    void* stream = nullptr;
    int pointer_mode = CUBLAS_POINTER_MODE_HOST;
    int math_mode = CUBLAS_DEFAULT_MATH;
    int atomics_mode = 0;
    void* workspace = nullptr;
    size_t workspace_size = 0;
};

using cublasHandle_t = cublasContext*;

/* Log-once flags */
std::atomic<bool> g_warned_fp64_dgemm{false};
std::atomic<bool> g_warned_fp64_zgemm{false};

/* Convert host/device pointer-to-pointer array into a host std::vector<T*> */
template <typename T>
std::vector<T*> read_ptr_array(sycl::queue& q, const T* const* arr, int count) {
    std::vector<T*> out(static_cast<size_t>(count), nullptr);
    if (!arr || count <= 0) return out;
    if (is_usm_accessible(arr)) {
        a770_ptr_info_t info{};
        a770_query_pointer(arr, &info);
        if (info.kind == A770_MEM_DEVICE) {
            q.memcpy(out.data(), arr, static_cast<size_t>(count) * sizeof(T*)).wait();
            return out;
        }
    }
    std::memcpy(out.data(), arr, static_cast<size_t>(count) * sizeof(T*));
    return out;
}

/* Safe FP32/FP64 host scalar extraction for Level 1 results */
template <typename T>
void write_result_scalar(sycl::queue& q, T* user_result, T val) {
    if (!user_result) return;
    a770_ptr_info_t info{};
    if (a770_query_pointer(user_result, &info) == 0 && info.kind == A770_MEM_DEVICE) {
        q.memcpy(user_result, &val, sizeof(T)).wait();
    } else {
        *user_result = val;
    }
}

/* Helper to execute oneMKL Level 1 scalar-returning ops safely in BOTH HOST and DEVICE pointer modes */
template <typename T, typename LaunchFn>
cublasStatus_t run_scalar_result_op(sycl::queue& q, int pointer_mode, T* result, LaunchFn&& launch) {
    if (!result) return CUBLAS_STATUS_INVALID_VALUE;
    if (pointer_mode == CUBLAS_POINTER_MODE_DEVICE) {
        launch(result);
        return CUBLAS_STATUS_SUCCESS;
    }
    /* Check if result happens to be USM accessible (some callers pass managed memory in HOST mode) */
    a770_ptr_info_t info{};
    if (a770_query_pointer(result, &info) == 0 &&
        (info.kind == A770_MEM_DEVICE || info.kind == A770_MEM_SHARED || info.kind == A770_MEM_HOST)) {
        launch(result).wait();
        return CUBLAS_STATUS_SUCCESS;
    }
    T* dev_res = sycl::malloc_device<T>(1, q);
    if (!dev_res) return CUBLAS_STATUS_ALLOC_FAILED;
    try {
        sycl::event ev = launch(dev_res);
        q.memcpy(result, dev_res, sizeof(T), ev).wait();
        sycl::free(dev_res, q);
        return CUBLAS_STATUS_SUCCESS;
    } catch (...) {
        q.wait();
        sycl::free(dev_res, q);
        throw;
    }
}

/* Exact CPU IEEE-754 double GEMM fallback (used on DG2/A770 where has_fp64 == 0) */
void cpu_dgemm_col_major(
    int transa, int transb, int m, int n, int k,
    double alpha, const double* A, int lda,
    const double* B, int ldb,
    double beta, double* C, int ldc)
{
    auto getA = [=](int i, int p) -> double {
        return (transa == CUBLAS_OP_N) ? A[static_cast<size_t>(p) * lda + i]
                                       : A[static_cast<size_t>(i) * lda + p];
    };
    auto getB = [=](int p, int j) -> double {
        return (transb == CUBLAS_OP_N) ? B[static_cast<size_t>(j) * ldb + p]
                                       : B[static_cast<size_t>(p) * ldb + j];
    };

    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < m; ++i) {
            double cval = (beta == 0.0) ? 0.0 : beta * C[static_cast<size_t>(j) * ldc + i];
            C[static_cast<size_t>(j) * ldc + i] = cval;
        }
        if (alpha == 0.0 || k == 0) continue;
        for (int p = 0; p < k; ++p) {
            double bpj = alpha * getB(p, j);
            for (int i = 0; i < m; ++i) {
                C[static_cast<size_t>(j) * ldc + i] += getA(i, p) * bpj;
            }
        }
    }
}

/* Exact CPU IEEE-754 double-complex GEMM fallback */
void cpu_zgemm_col_major(
    int transa, int transb, int m, int n, int k,
    std::complex<double> alpha, const std::complex<double>* A, int lda,
    const std::complex<double>* B, int ldb,
    std::complex<double> beta, std::complex<double>* C, int ldc)
{
    auto getA = [=](int i, int p) -> std::complex<double> {
        if (transa == CUBLAS_OP_N) return A[static_cast<size_t>(p) * lda + i];
        auto v = A[static_cast<size_t>(i) * lda + p];
        return (transa == CUBLAS_OP_C) ? std::conj(v) : v;
    };
    auto getB = [=](int p, int j) -> std::complex<double> {
        if (transb == CUBLAS_OP_N) return B[static_cast<size_t>(j) * ldb + p];
        auto v = B[static_cast<size_t>(p) * ldb + j];
        return (transb == CUBLAS_OP_C) ? std::conj(v) : v;
    };

    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < m; ++i) {
            C[static_cast<size_t>(j) * ldc + i] =
                (beta.real() == 0.0 && beta.imag() == 0.0)
                    ? std::complex<double>(0.0, 0.0)
                    : beta * C[static_cast<size_t>(j) * ldc + i];
        }
        if ((alpha.real() == 0.0 && alpha.imag() == 0.0) || k == 0) continue;
        for (int p = 0; p < k; ++p) {
            auto bpj = alpha * getB(p, j);
            for (int i = 0; i < m; ++i) {
                C[static_cast<size_t>(j) * ldc + i] += getA(i, p) * bpj;
            }
        }
    }
}

/* Convert FP64 matrix buffer <-> FP32 on GPU (for CUDA_A770_FP64_MODE=fp32) */
void dgemm_fp32_fast_fallback(
    sycl::queue& q, int transa, int transb, int m, int n, int k,
    double alpha, const double* A, int lda,
    const double* B, int ldb,
    double beta, double* C, int ldc)
{
    int a_rows = (transa == CUBLAS_OP_N) ? m : k;
    int a_cols = (transa == CUBLAS_OP_N) ? k : m;
    int b_rows = (transb == CUBLAS_OP_N) ? k : n;
    int b_cols = (transb == CUBLAS_OP_N) ? n : k;

    size_t nA = static_cast<size_t>(a_rows) * a_cols;
    size_t nB = static_cast<size_t>(b_rows) * b_cols;
    size_t nC = static_cast<size_t>(m) * n;

    float* fA = sycl::malloc_device<float>(nA, q);
    float* fB = sycl::malloc_device<float>(nB, q);
    float* fC = sycl::malloc_device<float>(nC, q);
    if (!fA || !fB || !fC) {
        if (fA) sycl::free(fA, q);
        if (fB) sycl::free(fB, q);
        if (fC) sycl::free(fC, q);
        throw std::runtime_error("Out of device memory in FP64->FP32 GEMM fallback");
    }

    auto eA = q.parallel_for(sycl::range<2>(a_cols, a_rows), [=](sycl::id<2> idx) {
        int64_t col = idx[0], row = idx[1];
        fA[col * a_rows + row] = static_cast<float>(A[col * lda + row]);
    });
    auto eB = q.parallel_for(sycl::range<2>(b_cols, b_rows), [=](sycl::id<2> idx) {
        int64_t col = idx[0], row = idx[1];
        fB[col * b_rows + row] = static_cast<float>(B[col * ldb + row]);
    });
    sycl::event eC;
    if (beta != 0.0) {
        eC = q.parallel_for(sycl::range<2>(n, m), [=](sycl::id<2> idx) {
            int64_t col = idx[0], row = idx[1];
            fC[col * m + row] = static_cast<float>(C[col * ldc + row]);
        });
    } else {
        eC = q.memset(fC, 0, nC * sizeof(float));
    }

    auto eG = oneapi::mkl::blas::column_major::gemm(
        q, to_mkl_trans(transa), to_mkl_trans(transb),
        m, n, k,
        static_cast<float>(alpha), fA, a_rows,
        fB, b_rows,
        static_cast<float>(beta), fC, m,
        {eA, eB, eC});

    q.parallel_for(sycl::range<2>(n, m), eG, [=](sycl::id<2> idx) {
        int64_t col = idx[0], row = idx[1];
        C[col * ldc + row] = static_cast<double>(fC[col * m + row]);
    }).wait();

    sycl::free(fA, q);
    sycl::free(fB, q);
    sycl::free(fC, q);
}

void dgemm_cpu_host_fallback(
    sycl::queue& q, int transa, int transb, int m, int n, int k,
    double alpha, const double* A, int lda,
    const double* B, int ldb,
    double beta, double* C, int ldc)
{
    int a_rows = (transa == CUBLAS_OP_N) ? m : k;
    int a_cols = (transa == CUBLAS_OP_N) ? k : m;
    int b_rows = (transb == CUBLAS_OP_N) ? k : n;
    int b_cols = (transb == CUBLAS_OP_N) ? n : k;

    std::vector<double> hA(static_cast<size_t>(a_rows) * a_cols);
    std::vector<double> hB(static_cast<size_t>(b_rows) * b_cols);
    std::vector<double> hC(static_cast<size_t>(m) * n, 0.0);

    for (int col = 0; col < a_cols; ++col) {
        q.memcpy(hA.data() + static_cast<size_t>(col) * a_rows,
                 A + static_cast<size_t>(col) * lda,
                 static_cast<size_t>(a_rows) * sizeof(double));
    }
    for (int col = 0; col < b_cols; ++col) {
        q.memcpy(hB.data() + static_cast<size_t>(col) * b_rows,
                 B + static_cast<size_t>(col) * ldb,
                 static_cast<size_t>(b_rows) * sizeof(double));
    }
    if (beta != 0.0) {
        for (int col = 0; col < n; ++col) {
            q.memcpy(hC.data() + static_cast<size_t>(col) * m,
                     C + static_cast<size_t>(col) * ldc,
                     static_cast<size_t>(m) * sizeof(double));
        }
    }
    q.wait();

    cpu_dgemm_col_major(transa, transb, m, n, k,
                        alpha, hA.data(), a_rows,
                        hB.data(), b_rows,
                        beta, hC.data(), m);

    for (int col = 0; col < n; ++col) {
        q.memcpy(C + static_cast<size_t>(col) * ldc,
                 hC.data() + static_cast<size_t>(col) * m,
                 static_cast<size_t>(m) * sizeof(double));
    }
    q.wait();
}

void zgemm_cpu_host_fallback(
    sycl::queue& q, int transa, int transb, int m, int n, int k,
    std::complex<double> alpha, const std::complex<double>* A, int lda,
    const std::complex<double>* B, int ldb,
    std::complex<double> beta, std::complex<double>* C, int ldc)
{
    int a_rows = (transa == CUBLAS_OP_N) ? m : k;
    int a_cols = (transa == CUBLAS_OP_N) ? k : m;
    int b_rows = (transb == CUBLAS_OP_N) ? k : n;
    int b_cols = (transb == CUBLAS_OP_N) ? n : k;

    std::vector<std::complex<double>> hA(static_cast<size_t>(a_rows) * a_cols);
    std::vector<std::complex<double>> hB(static_cast<size_t>(b_rows) * b_cols);
    std::vector<std::complex<double>> hC(static_cast<size_t>(m) * n);

    for (int col = 0; col < a_cols; ++col) {
        q.memcpy(hA.data() + static_cast<size_t>(col) * a_rows,
                 A + static_cast<size_t>(col) * lda,
                 static_cast<size_t>(a_rows) * sizeof(std::complex<double>));
    }
    for (int col = 0; col < b_cols; ++col) {
        q.memcpy(hB.data() + static_cast<size_t>(col) * b_rows,
                 B + static_cast<size_t>(col) * ldb,
                 static_cast<size_t>(b_rows) * sizeof(std::complex<double>));
    }
    if (beta.real() != 0.0 || beta.imag() != 0.0) {
        for (int col = 0; col < n; ++col) {
            q.memcpy(hC.data() + static_cast<size_t>(col) * m,
                     C + static_cast<size_t>(col) * ldc,
                     static_cast<size_t>(m) * sizeof(std::complex<double>));
        }
    }
    q.wait();

    cpu_zgemm_col_major(transa, transb, m, n, k,
                        alpha, hA.data(), a_rows,
                        hB.data(), b_rows,
                        beta, hC.data(), m);

    for (int col = 0; col < n; ++col) {
        q.memcpy(C + static_cast<size_t>(col) * ldc,
                 hC.data() + static_cast<size_t>(col) * m,
                 static_cast<size_t>(m) * sizeof(std::complex<double>));
    }
    q.wait();
}

cublasStatus_t dispatch_gemm_ex(
    sycl::queue& q, int pointer_mode,
    int transa, int transb, int m, int n, int k,
    const void* alpha_ptr,
    const void* A, int Atype, int lda,
    const void* B, int Btype, int ldb,
    const void* beta_ptr,
    void* C, int Ctype, int ldc,
    int computeType)
{
    if (m < 0 || n < 0 || k < 0) return CUBLAS_STATUS_INVALID_VALUE;
    if (!is_valid_op(transa) || !is_valid_op(transb)) return CUBLAS_STATUS_INVALID_VALUE;
    if (m == 0 || n == 0) return CUBLAS_STATUS_SUCCESS;

    int scale_dt = CUDA_R_32F;
    if (is_effective_compute_fp16(computeType))       scale_dt = CUDA_R_16F;
    else if (is_effective_compute_fp64(computeType))  scale_dt = CUDA_R_64F;
    else if (is_effective_compute_int32(computeType)) scale_dt = CUDA_R_32I;
    else                                              scale_dt = CUDA_R_32F;

    float alpha_f = read_scalar_as_f32(q, alpha_ptr, scale_dt, pointer_mode);
    float beta_f  = read_scalar_as_f32(q, beta_ptr, scale_dt, pointer_mode);

    if (k == 0 || alpha_f == 0.0f) {
        scale_matrix_untyped(q, C, Ctype, m, n, ldc, false, beta_f);
        return CUBLAS_STATUS_SUCCESS;
    }

    auto ta = to_mkl_trans(transa);
    auto tb = to_mkl_trans(transb);

    /* FP32 x FP32 -> FP32 */
    if (Atype == CUDA_R_32F && Btype == CUDA_R_32F && Ctype == CUDA_R_32F) {
        oneapi::mkl::blas::column_major::gemm(
            q, ta, tb, m, n, k,
            alpha_f, static_cast<const float*>(A), lda,
            static_cast<const float*>(B), ldb,
            beta_f, static_cast<float*>(C), ldc);
        return CUBLAS_STATUS_SUCCESS;
    }

    /* FP16 x FP16 -> FP16 (oneDNN XMX ~104-115 TFLOPS for large/512+ shapes; oneMKL for small shapes) */
    if (Atype == CUDA_R_16F && Btype == CUDA_R_16F && Ctype == CUDA_R_16F) {
        if (computeType == CUBLAS_COMPUTE_32F_PEDANTIC || prefer_dnnl_half_gemm(m, n, k)) {
            try {
                DnnlEngineCache::instance().execute_matmul(
                    q, m, n, k,
                    CUDA_R_16F, A, lda, transa != CUBLAS_OP_N, 0,
                    CUDA_R_16F, B, ldb, transb != CUBLAS_OP_N, 0,
                    CUDA_R_16F, C, ldc, 0,
                    1, 0, 0, 0,
                    alpha_f, beta_f);
                return CUBLAS_STATUS_SUCCESS;
            } catch (const std::exception&) {
                /* Fall through to oneMKL */
            }
        }
        sycl::half ah = static_cast<sycl::half>(alpha_f);
        sycl::half bh = static_cast<sycl::half>(beta_f);
        oneapi::mkl::blas::column_major::gemm(
            q, ta, tb, m, n, k,
            ah, static_cast<const sycl::half*>(A), lda,
            static_cast<const sycl::half*>(B), ldb,
            bh, static_cast<sycl::half*>(C), ldc);
        return CUBLAS_STATUS_SUCCESS;
    }

    /* FP16 x FP16 -> FP32 (oneDNN XMX for large/512+ shapes; oneMKL mixed precision fallback) */
    if (Atype == CUDA_R_16F && Btype == CUDA_R_16F && Ctype == CUDA_R_32F) {
        if (prefer_dnnl_half_gemm(m, n, k)) {
            try {
                DnnlEngineCache::instance().execute_matmul(
                    q, m, n, k,
                    CUDA_R_16F, A, lda, transa != CUBLAS_OP_N, 0,
                    CUDA_R_16F, B, ldb, transb != CUBLAS_OP_N, 0,
                    CUDA_R_32F, C, ldc, 0,
                    1, 0, 0, 0,
                    alpha_f, beta_f);
                return CUBLAS_STATUS_SUCCESS;
            } catch (const std::exception&) {
                /* Fall through to oneMKL */
            }
        }
        try {
            oneapi::mkl::blas::column_major::gemm(
                q, ta, tb, m, n, k,
                alpha_f, static_cast<const sycl::half*>(A), lda,
                static_cast<const sycl::half*>(B), ldb,
                beta_f, static_cast<float*>(C), ldc);
        } catch (const std::exception&) {
            DnnlEngineCache::instance().execute_matmul(
                q, m, n, k,
                CUDA_R_16F, A, lda, transa != CUBLAS_OP_N, 0,
                CUDA_R_16F, B, ldb, transb != CUBLAS_OP_N, 0,
                CUDA_R_32F, C, ldc, 0,
                1, 0, 0, 0,
                alpha_f, beta_f);
        }
        return CUBLAS_STATUS_SUCCESS;
    }

    /* BF16 x BF16 -> BF16 */
    if (Atype == CUDA_R_16BF && Btype == CUDA_R_16BF && Ctype == CUDA_R_16BF) {
        if (prefer_dnnl_half_gemm(m, n, k)) {
            try {
                DnnlEngineCache::instance().execute_matmul(
                    q, m, n, k,
                    CUDA_R_16BF, A, lda, transa != CUBLAS_OP_N, 0,
                    CUDA_R_16BF, B, ldb, transb != CUBLAS_OP_N, 0,
                    CUDA_R_16BF, C, ldc, 0,
                    1, 0, 0, 0,
                    alpha_f, beta_f);
                return CUBLAS_STATUS_SUCCESS;
            } catch (const std::exception&) {
                /* Fall through to oneMKL */
            }
        }
        try {
            oneapi::mkl::blas::column_major::gemm(
                q, ta, tb, m, n, k,
                alpha_f, static_cast<const oneapi::mkl::bfloat16*>(A), lda,
                static_cast<const oneapi::mkl::bfloat16*>(B), ldb,
                beta_f, static_cast<oneapi::mkl::bfloat16*>(C), ldc);
        } catch (const std::exception&) {
            DnnlEngineCache::instance().execute_matmul(
                q, m, n, k,
                CUDA_R_16BF, A, lda, transa != CUBLAS_OP_N, 0,
                CUDA_R_16BF, B, ldb, transb != CUBLAS_OP_N, 0,
                CUDA_R_16BF, C, ldc, 0,
                1, 0, 0, 0,
                alpha_f, beta_f);
        }
        return CUBLAS_STATUS_SUCCESS;
    }

    /* BF16 x BF16 -> FP32 */
    if (Atype == CUDA_R_16BF && Btype == CUDA_R_16BF && Ctype == CUDA_R_32F) {
        if (prefer_dnnl_half_gemm(m, n, k)) {
            try {
                DnnlEngineCache::instance().execute_matmul(
                    q, m, n, k,
                    CUDA_R_16BF, A, lda, transa != CUBLAS_OP_N, 0,
                    CUDA_R_16BF, B, ldb, transb != CUBLAS_OP_N, 0,
                    CUDA_R_32F, C, ldc, 0,
                    1, 0, 0, 0,
                    alpha_f, beta_f);
                return CUBLAS_STATUS_SUCCESS;
            } catch (const std::exception&) {
                /* Fall through to oneMKL */
            }
        }
        try {
            oneapi::mkl::blas::column_major::gemm(
                q, ta, tb, m, n, k,
                alpha_f, static_cast<const oneapi::mkl::bfloat16*>(A), lda,
                static_cast<const oneapi::mkl::bfloat16*>(B), ldb,
                beta_f, static_cast<float*>(C), ldc);
        } catch (const std::exception&) {
            DnnlEngineCache::instance().execute_matmul(
                q, m, n, k,
                CUDA_R_16BF, A, lda, transa != CUBLAS_OP_N, 0,
                CUDA_R_16BF, B, ldb, transb != CUBLAS_OP_N, 0,
                CUDA_R_32F, C, ldc, 0,
                1, 0, 0, 0,
                alpha_f, beta_f);
        }
        return CUBLAS_STATUS_SUCCESS;
    }

    /* INT8 x INT8 -> INT32 */
    if (Atype == CUDA_R_8I && Btype == CUDA_R_8I && Ctype == CUDA_R_32I) {
        try {
            oneapi::mkl::blas::column_major::gemm(
                q, ta, tb, m, n, k,
                alpha_f, static_cast<const int8_t*>(A), lda,
                static_cast<const int8_t*>(B), ldb,
                beta_f, static_cast<int32_t*>(C), ldc);
        } catch (const std::exception&) {
            DnnlEngineCache::instance().execute_matmul(
                q, m, n, k,
                CUDA_R_8I, A, lda, transa != CUBLAS_OP_N, 0,
                CUDA_R_8I, B, ldb, transb != CUBLAS_OP_N, 0,
                CUDA_R_32I, C, ldc, 0,
                1, 0, 0, 0,
                alpha_f, beta_f);
        }
        return CUBLAS_STATUS_SUCCESS;
    }

    /* INT8 x INT8 -> FP32 */
    if (Atype == CUDA_R_8I && Btype == CUDA_R_8I && Ctype == CUDA_R_32F) {
        try {
            oneapi::mkl::blas::column_major::gemm(
                q, ta, tb, m, n, k,
                alpha_f, static_cast<const int8_t*>(A), lda,
                static_cast<const int8_t*>(B), ldb,
                beta_f, static_cast<float*>(C), ldc);
        } catch (const std::exception&) {
            DnnlEngineCache::instance().execute_matmul(
                q, m, n, k,
                CUDA_R_8I, A, lda, transa != CUBLAS_OP_N, 0,
                CUDA_R_8I, B, ldb, transb != CUBLAS_OP_N, 0,
                CUDA_R_32F, C, ldc, 0,
                1, 0, 0, 0,
                alpha_f, beta_f);
        }
        return CUBLAS_STATUS_SUCCESS;
    }

    /* FP64 x FP64 -> FP64 (safe A770 fallback!) */
    if (Atype == CUDA_R_64F && Btype == CUDA_R_64F && Ctype == CUDA_R_64F) {
        double ad = (scale_dt == CUDA_R_64F) ? read_scalar<double>(q, static_cast<const double*>(alpha_ptr), pointer_mode) : static_cast<double>(alpha_f);
        double bd = (scale_dt == CUDA_R_64F) ? read_scalar<double>(q, static_cast<const double*>(beta_ptr), pointer_mode) : static_cast<double>(beta_f);
        if (device_has_fp64()) {
            oneapi::mkl::blas::column_major::gemm(
                q, ta, tb, m, n, k,
                ad, static_cast<const double*>(A), lda,
                static_cast<const double*>(B), ldb,
                bd, static_cast<double*>(C), ldc);
        } else {
            if (!g_warned_fp64_dgemm.exchange(true)) {
                A770_WARN("GPU has no native FP64; using %s fallback for DGEMM/GemmEx(64F)",
                          a770::fp64_fast_mode() ? "FP32" : "CPU IEEE-754 FP64");
            }
            if (a770::fp64_fast_mode()) {
                dgemm_fp32_fast_fallback(q, transa, transb, m, n, k, ad,
                    static_cast<const double*>(A), lda, static_cast<const double*>(B), ldb,
                    bd, static_cast<double*>(C), ldc);
            } else {
                dgemm_cpu_host_fallback(q, transa, transb, m, n, k, ad,
                    static_cast<const double*>(A), lda, static_cast<const double*>(B), ldb,
                    bd, static_cast<double*>(C), ldc);
            }
        }
        return CUBLAS_STATUS_SUCCESS;
    }

    /* Complex FP32 */
    if (Atype == CUDA_C_32F && Btype == CUDA_C_32F && Ctype == CUDA_C_32F) {
        auto ac = read_scalar<std::complex<float>>(q, static_cast<const std::complex<float>*>(alpha_ptr), pointer_mode);
        auto bc = read_scalar<std::complex<float>>(q, static_cast<const std::complex<float>*>(beta_ptr), pointer_mode);
        oneapi::mkl::blas::column_major::gemm(
            q, ta, tb, m, n, k,
            ac, static_cast<const std::complex<float>*>(A), lda,
            static_cast<const std::complex<float>*>(B), ldb,
            bc, static_cast<std::complex<float>*>(C), ldc);
        return CUBLAS_STATUS_SUCCESS;
    }

    /* General mixed-type fallback via oneDNN LRU cache (e.g. FP32xFP16, U8xS8, etc.) */
    if (to_dnnl_dt(Atype) != dnnl::memory::data_type::undef &&
        to_dnnl_dt(Btype) != dnnl::memory::data_type::undef &&
        to_dnnl_dt(Ctype) != dnnl::memory::data_type::undef) {
        DnnlEngineCache::instance().execute_matmul(
            q, m, n, k,
            Atype, A, lda, transa != CUBLAS_OP_N, 0,
            Btype, B, ldb, transb != CUBLAS_OP_N, 0,
            Ctype, C, ldc, 0,
            1, 0, 0, 0,
            alpha_f, beta_f);
        return CUBLAS_STATUS_SUCCESS;
    }

    A770_WARN("cublasGemmEx unsupported types: A=%d B=%d C=%d compute=%d", Atype, Btype, Ctype, computeType);
    return CUBLAS_STATUS_NOT_SUPPORTED;
}

cublasStatus_t dispatch_gemm_strided_batched_ex(
    sycl::queue& q, int pointer_mode,
    int transa, int transb, int m, int n, int k,
    const void* alpha_ptr,
    const void* A, int Atype, int lda, long long strideA,
    const void* B, int Btype, int ldb, long long strideB,
    const void* beta_ptr,
    void* C, int Ctype, int ldc, long long strideC,
    int batchCount, int computeType)
{
    if (m < 0 || n < 0 || k < 0 || batchCount < 0) return CUBLAS_STATUS_INVALID_VALUE;
    if (!is_valid_op(transa) || !is_valid_op(transb)) return CUBLAS_STATUS_INVALID_VALUE;
    if (m == 0 || n == 0 || batchCount == 0) return CUBLAS_STATUS_SUCCESS;

    int scale_dt = CUDA_R_32F;
    if (is_effective_compute_fp16(computeType))       scale_dt = CUDA_R_16F;
    else if (is_effective_compute_fp64(computeType))  scale_dt = CUDA_R_64F;
    else if (is_effective_compute_int32(computeType)) scale_dt = CUDA_R_32I;

    float alpha_f = read_scalar_as_f32(q, alpha_ptr, scale_dt, pointer_mode);
    float beta_f  = read_scalar_as_f32(q, beta_ptr, scale_dt, pointer_mode);

    auto ta = to_mkl_trans(transa);
    auto tb = to_mkl_trans(transb);

    /* Single GPU submission via oneapi::mkl::blas::column_major::gemm_batch (strided) */
    if (Atype == CUDA_R_32F && Btype == CUDA_R_32F && Ctype == CUDA_R_32F) {
        oneapi::mkl::blas::column_major::gemm_batch(
            q, ta, tb, m, n, k,
            alpha_f, static_cast<const float*>(A), lda, strideA,
            static_cast<const float*>(B), ldb, strideB,
            beta_f, static_cast<float*>(C), ldc, strideC,
            batchCount);
        return CUBLAS_STATUS_SUCCESS;
    }

    if (Atype == CUDA_R_16F && Btype == CUDA_R_16F && Ctype == CUDA_R_16F) {
        if (prefer_dnnl_half_gemm(m, n, k)) {
            try {
                DnnlEngineCache::instance().execute_matmul(
                    q, m, n, k,
                    CUDA_R_16F, A, lda, transa != CUBLAS_OP_N, 0,
                    CUDA_R_16F, B, ldb, transb != CUBLAS_OP_N, 0,
                    CUDA_R_16F, C, ldc, 0,
                    batchCount, strideA, strideB, strideC,
                    alpha_f, beta_f);
                return CUBLAS_STATUS_SUCCESS;
            } catch (const std::exception&) {}
        }
        sycl::half ah = static_cast<sycl::half>(alpha_f);
        sycl::half bh = static_cast<sycl::half>(beta_f);
        oneapi::mkl::blas::column_major::gemm_batch(
            q, ta, tb, m, n, k,
            ah, static_cast<const sycl::half*>(A), lda, strideA,
            static_cast<const sycl::half*>(B), ldb, strideB,
            bh, static_cast<sycl::half*>(C), ldc, strideC,
            batchCount);
        return CUBLAS_STATUS_SUCCESS;
    }

    if (Atype == CUDA_R_16F && Btype == CUDA_R_16F && Ctype == CUDA_R_32F) {
        if (prefer_dnnl_half_gemm(m, n, k)) {
            try {
                DnnlEngineCache::instance().execute_matmul(
                    q, m, n, k,
                    CUDA_R_16F, A, lda, transa != CUBLAS_OP_N, 0,
                    CUDA_R_16F, B, ldb, transb != CUBLAS_OP_N, 0,
                    CUDA_R_32F, C, ldc, 0,
                    batchCount, strideA, strideB, strideC,
                    alpha_f, beta_f);
                return CUBLAS_STATUS_SUCCESS;
            } catch (const std::exception&) {}
        }
        oneapi::mkl::blas::column_major::gemm_batch(
            q, ta, tb, m, n, k,
            alpha_f, static_cast<const sycl::half*>(A), lda, strideA,
            static_cast<const sycl::half*>(B), ldb, strideB,
            beta_f, static_cast<float*>(C), ldc, strideC,
            batchCount);
        return CUBLAS_STATUS_SUCCESS;
    }

    if (Atype == CUDA_R_16BF && Btype == CUDA_R_16BF && Ctype == CUDA_R_16BF) {
        if (prefer_dnnl_half_gemm(m, n, k)) {
            try {
                DnnlEngineCache::instance().execute_matmul(
                    q, m, n, k,
                    CUDA_R_16BF, A, lda, transa != CUBLAS_OP_N, 0,
                    CUDA_R_16BF, B, ldb, transb != CUBLAS_OP_N, 0,
                    CUDA_R_16BF, C, ldc, 0,
                    batchCount, strideA, strideB, strideC,
                    alpha_f, beta_f);
                return CUBLAS_STATUS_SUCCESS;
            } catch (const std::exception&) {}
        }
        oneapi::mkl::blas::column_major::gemm_batch(
            q, ta, tb, m, n, k,
            alpha_f, static_cast<const oneapi::mkl::bfloat16*>(A), lda, strideA,
            static_cast<const oneapi::mkl::bfloat16*>(B), ldb, strideB,
            beta_f, static_cast<oneapi::mkl::bfloat16*>(C), ldc, strideC,
            batchCount);
        return CUBLAS_STATUS_SUCCESS;
    }

    if (Atype == CUDA_R_16BF && Btype == CUDA_R_16BF && Ctype == CUDA_R_32F) {
        if (prefer_dnnl_half_gemm(m, n, k)) {
            try {
                DnnlEngineCache::instance().execute_matmul(
                    q, m, n, k,
                    CUDA_R_16BF, A, lda, transa != CUBLAS_OP_N, 0,
                    CUDA_R_16BF, B, ldb, transb != CUBLAS_OP_N, 0,
                    CUDA_R_32F, C, ldc, 0,
                    batchCount, strideA, strideB, strideC,
                    alpha_f, beta_f);
                return CUBLAS_STATUS_SUCCESS;
            } catch (const std::exception&) {}
        }
        oneapi::mkl::blas::column_major::gemm_batch(
            q, ta, tb, m, n, k,
            alpha_f, static_cast<const oneapi::mkl::bfloat16*>(A), lda, strideA,
            static_cast<const oneapi::mkl::bfloat16*>(B), ldb, strideB,
            beta_f, static_cast<float*>(C), ldc, strideC,
            batchCount);
        return CUBLAS_STATUS_SUCCESS;
    }

    if (Atype == CUDA_R_8I && Btype == CUDA_R_8I && Ctype == CUDA_R_32I) {
        oneapi::mkl::blas::column_major::gemm_batch(
            q, ta, tb, m, n, k,
            alpha_f, static_cast<const int8_t*>(A), lda, strideA,
            static_cast<const int8_t*>(B), ldb, strideB,
            beta_f, static_cast<int32_t*>(C), ldc, strideC,
            batchCount);
        return CUBLAS_STATUS_SUCCESS;
    }

    if (Atype == CUDA_R_8I && Btype == CUDA_R_8I && Ctype == CUDA_R_32F) {
        oneapi::mkl::blas::column_major::gemm_batch(
            q, ta, tb, m, n, k,
            alpha_f, static_cast<const int8_t*>(A), lda, strideA,
            static_cast<const int8_t*>(B), ldb, strideB,
            beta_f, static_cast<float*>(C), ldc, strideC,
            batchCount);
        return CUBLAS_STATUS_SUCCESS;
    }

    if (Atype == CUDA_R_64F && Btype == CUDA_R_64F && Ctype == CUDA_R_64F && device_has_fp64()) {
        double ad = (scale_dt == CUDA_R_64F) ? read_scalar<double>(q, static_cast<const double*>(alpha_ptr), pointer_mode) : static_cast<double>(alpha_f);
        double bd = (scale_dt == CUDA_R_64F) ? read_scalar<double>(q, static_cast<const double*>(beta_ptr), pointer_mode) : static_cast<double>(beta_f);
        oneapi::mkl::blas::column_major::gemm_batch(
            q, ta, tb, m, n, k,
            ad, static_cast<const double*>(A), lda, strideA,
            static_cast<const double*>(B), ldb, strideB,
            bd, static_cast<double*>(C), ldc, strideC,
            batchCount);
        return CUBLAS_STATUS_SUCCESS;
    }

    /* Fallback per-slice loop (e.g. FP64 on A770 or mixed exotic types) */
    size_t szA = cuda_data_type_size(Atype);
    size_t szB = cuda_data_type_size(Btype);
    size_t szC = cuda_data_type_size(Ctype);
    if (szA == 0 || szB == 0 || szC == 0) return CUBLAS_STATUS_NOT_SUPPORTED;
    for (int i = 0; i < batchCount; ++i) {
        const void* Ai = static_cast<const uint8_t*>(A) + static_cast<ptrdiff_t>(i) * strideA * static_cast<ptrdiff_t>(szA);
        const void* Bi = static_cast<const uint8_t*>(B) + static_cast<ptrdiff_t>(i) * strideB * static_cast<ptrdiff_t>(szB);
        void* Ci       = static_cast<uint8_t*>(C)       + static_cast<ptrdiff_t>(i) * strideC * static_cast<ptrdiff_t>(szC);
        cublasStatus_t st = dispatch_gemm_ex(q, pointer_mode, transa, transb, m, n, k,
                                             alpha_ptr, Ai, Atype, lda, Bi, Btype, ldb,
                                             beta_ptr, Ci, Ctype, ldc, computeType);
        if (st != CUBLAS_STATUS_SUCCESS) return st;
    }
    return CUBLAS_STATUS_SUCCESS;
}

template <typename Ta, typename Tb, typename Tc, typename Ts>
void dispatch_group_gemm_batch(
    sycl::queue& q, int transa, int transb, int m, int n, int k,
    Ts alpha, const void* const* Aarray, int lda,
    const void* const* Barray, int ldb,
    Ts beta, void* const* Carray, int ldc, int batchCount)
{
    auto hA = read_ptr_array<const Ta>(q, reinterpret_cast<const Ta* const*>(Aarray), batchCount);
    auto hB = read_ptr_array<const Tb>(q, reinterpret_cast<const Tb* const*>(Barray), batchCount);
    auto hC = read_ptr_array<Tc>(q, reinterpret_cast<Tc* const*>(Carray), batchCount);

    auto ta = to_mkl_trans(transa);
    auto tb = to_mkl_trans(transb);
    for (int i = 0; i < batchCount; ++i) {
        if constexpr (std::is_same_v<Ta, Tb> && std::is_same_v<Ta, Tc> && std::is_same_v<Ta, Ts>) {
            oneapi::mkl::blas::column_major::gemm(
                q, ta, tb, m, n, k, alpha, hA[i], lda, hB[i], ldb, beta, hC[i], ldc);
        } else {
            int64_t mm = m, nn = n, kk = k, ldaa = lda, ldbb = ldb, ldcc = ldc, gs = 1;
            Ts al = alpha, be = beta;
            const Ta* ap = hA[i];
            const Tb* bp = hB[i];
            Tc* cp = hC[i];
            oneapi::mkl::blas::column_major::gemm_batch(
                q, &ta, &tb, &mm, &nn, &kk, &al, &ap, &ldaa, &bp, &ldbb, &be, &cp, &ldcc, 1, &gs).wait();
        }
    }
}

#define CUBLAS_TRY try {
#define CUBLAS_CATCH(fn) \
    } catch (const sycl::exception& e) { \
        A770_WARN(fn " sycl::exception: %s", e.what()); \
        return CUBLAS_STATUS_EXECUTION_FAILED; \
    } catch (const dnnl::error& e) { \
        A770_WARN(fn " dnnl::error (%d): %s", (int)e.status, e.what()); \
        return CUBLAS_STATUS_EXECUTION_FAILED; \
    } catch (const std::exception& e) { \
        A770_WARN(fn " exception: %s", e.what()); \
        return CUBLAS_STATUS_INTERNAL_ERROR; \
    } catch (...) { \
        A770_WARN(fn " unknown exception"); \
        return CUBLAS_STATUS_INTERNAL_ERROR; \
    }

/* =========================================================================
 * CUDA Graph Stream Capture Hook (via nvcuda.dll cuStreamIsCapturing / cuLaunchHostFunc)
 * ========================================================================= */
using FnCuStreamIsCapturing = int (*)(void* hStream, int* captureStatus);
using FnCuLaunchHostFunc = int (*)(void* hStream, void (*fn)(void*), void* userData);

struct NvcudaCaptureApi {
    FnCuStreamIsCapturing is_capturing = nullptr;
    FnCuLaunchHostFunc launch_host_func = nullptr;
};

const NvcudaCaptureApi& get_nvcuda_capture_api() {
    static NvcudaCaptureApi api{};
    static std::atomic<bool> resolved{false};
    static std::mutex mu;
    if (resolved.load(std::memory_order_acquire)) return api;
    std::lock_guard<std::mutex> lk(mu);
    if (resolved.load(std::memory_order_relaxed)) return api;
    HMODULE hmod = GetModuleHandleA("nvcuda.dll");
    if (!hmod) return api;
    api.is_capturing = reinterpret_cast<FnCuStreamIsCapturing>(
        GetProcAddress(hmod, "cuStreamIsCapturing"));
    api.launch_host_func = reinterpret_cast<FnCuLaunchHostFunc>(
        GetProcAddress(hmod, "cuLaunchHostFunc"));
    resolved.store(true, std::memory_order_release);
    return api;
}

bool stream_is_capturing(void* stream) {
    const auto& api = get_nvcuda_capture_api();
    if (!api.is_capturing) return false;
    int status = 0;
    return (api.is_capturing(stream, &status) == 0 && status == 1);
}

enum class CapturedGemmKind {
    GemmEx,
    GemmStridedBatchedEx,
    Sgemm,
    Hgemm,
    Dgemm,
    Cgemm,
    Zgemm,
};

struct CapturedGemmOp {
    CapturedGemmKind kind = CapturedGemmKind::GemmEx;
    int device_index = 0;
    int pointer_mode = CUBLAS_POINTER_MODE_HOST;
    int transa = 0, transb = 0;
    int m = 0, n = 0, k = 0;
    alignas(16) uint8_t alpha_val[16]{};
    alignas(16) uint8_t beta_val[16]{};
    const void* alpha_dev = nullptr;
    const void* beta_dev = nullptr;
    const void* A = nullptr; int Atype = 0; int lda = 0; long long strideA = 0;
    const void* B = nullptr; int Btype = 0; int ldb = 0; long long strideB = 0;
    void* C = nullptr;       int Ctype = 0; int ldc = 0; long long strideC = 0;
    int batchCount = 1;
    int computeType = 0;
};

std::mutex g_captured_gemms_mtx;
std::vector<std::unique_ptr<CapturedGemmOp>> g_captured_gemms;

size_t scale_scalar_bytes_for_gemm(int computeType, int Atype) {
    if (Atype == CUDA_C_64F) return 16;
    if (Atype == CUDA_C_32F) return 8;
    if (is_effective_compute_fp64(computeType)) return 8;
    if (is_effective_compute_fp16(computeType)) return 2;
    return 4;
}

void save_scalar_param(
    int pointer_mode, const void* ptr, size_t nbytes,
    uint8_t out_val[16], const void*& out_dev) {
    if (pointer_mode == CUBLAS_POINTER_MODE_DEVICE) {
        out_dev = ptr;
    } else if (ptr && nbytes > 0 && nbytes <= 16) {
        std::memcpy(out_val, ptr, nbytes);
    }
}

void replay_captured_gemm(void* userData) {
    auto* op = static_cast<CapturedGemmOp*>(userData);
    if (!op) return;
    a770_stream_t def_stream = a770_get_default_stream(op->device_index);
    sycl::queue* q = static_cast<sycl::queue*>(a770_get_sycl_queue(def_stream));
    if (!q) return;
    const void* aptr = (op->pointer_mode == CUBLAS_POINTER_MODE_DEVICE) ? op->alpha_dev : op->alpha_val;
    const void* bptr = (op->pointer_mode == CUBLAS_POINTER_MODE_DEVICE) ? op->beta_dev : op->beta_val;
    try {
        switch (op->kind) {
        case CapturedGemmKind::GemmEx:
            dispatch_gemm_ex(*q, op->pointer_mode, op->transa, op->transb, op->m, op->n, op->k,
                             aptr, op->A, op->Atype, op->lda,
                             op->B, op->Btype, op->ldb,
                             bptr, op->C, op->Ctype, op->ldc,
                             op->computeType);
            break;
        case CapturedGemmKind::GemmStridedBatchedEx:
            dispatch_gemm_strided_batched_ex(*q, op->pointer_mode, op->transa, op->transb, op->m, op->n, op->k,
                                             aptr, op->A, op->Atype, op->lda, op->strideA,
                                             op->B, op->Btype, op->ldb, op->strideB,
                                             bptr, op->C, op->Ctype, op->ldc, op->strideC,
                                             op->batchCount, op->computeType);
            break;
        case CapturedGemmKind::Sgemm: {
            float a = read_scalar<float>(*q, static_cast<const float*>(aptr), op->pointer_mode);
            float b = read_scalar<float>(*q, static_cast<const float*>(bptr), op->pointer_mode);
            if (op->k == 0 || a == 0.0f) {
                scale_matrix_kernel(*q, static_cast<float*>(op->C), op->m, op->n, op->ldc, false, b);
            } else {
                oneapi::mkl::blas::column_major::gemm(
                    *q, to_mkl_trans(op->transa), to_mkl_trans(op->transb),
                    op->m, op->n, op->k, a,
                    static_cast<const float*>(op->A), op->lda,
                    static_cast<const float*>(op->B), op->ldb,
                    b, static_cast<float*>(op->C), op->ldc);
            }
            break;
        }
        case CapturedGemmKind::Hgemm: {
            sycl::half a = read_scalar<sycl::half>(*q, static_cast<const sycl::half*>(aptr), op->pointer_mode);
            sycl::half b = read_scalar<sycl::half>(*q, static_cast<const sycl::half*>(bptr), op->pointer_mode);
            if (op->k == 0 || static_cast<float>(a) == 0.0f) {
                scale_matrix_kernel(*q, static_cast<sycl::half*>(op->C), op->m, op->n, op->ldc, false, static_cast<float>(b));
            } else {
                bool ran_dnnl = false;
                if (prefer_dnnl_half_gemm(op->m, op->n, op->k)) {
                    try {
                        DnnlEngineCache::instance().execute_matmul(
                            *q, op->m, op->n, op->k,
                            CUDA_R_16F, op->A, op->lda, op->transa != CUBLAS_OP_N, 0,
                            CUDA_R_16F, op->B, op->ldb, op->transb != CUBLAS_OP_N, 0,
                            CUDA_R_16F, op->C, op->ldc, 0,
                            1, 0, 0, 0,
                            static_cast<float>(a), static_cast<float>(b));
                        ran_dnnl = true;
                    } catch (const std::exception&) {}
                }
                if (!ran_dnnl) {
                    oneapi::mkl::blas::column_major::gemm(
                        *q, to_mkl_trans(op->transa), to_mkl_trans(op->transb),
                        op->m, op->n, op->k, a,
                        static_cast<const sycl::half*>(op->A), op->lda,
                        static_cast<const sycl::half*>(op->B), op->ldb,
                        b, static_cast<sycl::half*>(op->C), op->ldc);
                }
            }
            break;
        }
        case CapturedGemmKind::Dgemm: {
            double a = read_scalar<double>(*q, static_cast<const double*>(aptr), op->pointer_mode);
            double b = read_scalar<double>(*q, static_cast<const double*>(bptr), op->pointer_mode);
            if (device_has_fp64()) {
                oneapi::mkl::blas::column_major::gemm(
                    *q, to_mkl_trans(op->transa), to_mkl_trans(op->transb),
                    op->m, op->n, op->k, a,
                    static_cast<const double*>(op->A), op->lda,
                    static_cast<const double*>(op->B), op->ldb,
                    b, static_cast<double*>(op->C), op->ldc);
            } else if (a770::fp64_fast_mode()) {
                dgemm_fp32_fast_fallback(*q, op->transa, op->transb, op->m, op->n, op->k, a,
                    static_cast<const double*>(op->A), op->lda,
                    static_cast<const double*>(op->B), op->ldb,
                    b, static_cast<double*>(op->C), op->ldc);
            } else {
                dgemm_cpu_host_fallback(*q, op->transa, op->transb, op->m, op->n, op->k, a,
                    static_cast<const double*>(op->A), op->lda,
                    static_cast<const double*>(op->B), op->ldb,
                    b, static_cast<double*>(op->C), op->ldc);
            }
            break;
        }
        case CapturedGemmKind::Cgemm: {
            auto a = read_scalar<std::complex<float>>(*q, static_cast<const std::complex<float>*>(aptr), op->pointer_mode);
            auto b = read_scalar<std::complex<float>>(*q, static_cast<const std::complex<float>*>(bptr), op->pointer_mode);
            oneapi::mkl::blas::column_major::gemm(
                *q, to_mkl_trans(op->transa), to_mkl_trans(op->transb),
                op->m, op->n, op->k, a,
                static_cast<const std::complex<float>*>(op->A), op->lda,
                static_cast<const std::complex<float>*>(op->B), op->ldb,
                b, static_cast<std::complex<float>*>(op->C), op->ldc);
            break;
        }
        case CapturedGemmKind::Zgemm: {
            auto a = read_scalar<std::complex<double>>(*q, static_cast<const std::complex<double>*>(aptr), op->pointer_mode);
            auto b = read_scalar<std::complex<double>>(*q, static_cast<const std::complex<double>*>(bptr), op->pointer_mode);
            if (device_has_fp64()) {
                oneapi::mkl::blas::column_major::gemm(
                    *q, to_mkl_trans(op->transa), to_mkl_trans(op->transb),
                    op->m, op->n, op->k, a,
                    static_cast<const std::complex<double>*>(op->A), op->lda,
                    static_cast<const std::complex<double>*>(op->B), op->ldb,
                    b, static_cast<std::complex<double>*>(op->C), op->ldc);
            } else {
                zgemm_cpu_host_fallback(*q, op->transa, op->transb, op->m, op->n, op->k, a,
                    static_cast<const std::complex<double>*>(op->A), op->lda,
                    static_cast<const std::complex<double>*>(op->B), op->ldb,
                    b, static_cast<std::complex<double>*>(op->C), op->ldc);
            }
            break;
        }
        }
        q->wait();
    } catch (const std::exception& e) {
        A770_WARN("replay_captured_gemm exception: %s", e.what());
    }
}

bool try_capture_gemm(void* stream, std::unique_ptr<CapturedGemmOp> op) {
    const auto& api = get_nvcuda_capture_api();
    if (!api.launch_host_func) return false;
    CapturedGemmOp* raw = op.get();
    int rc = api.launch_host_func(stream, &replay_captured_gemm, raw);
    if (rc == 0) {
        std::lock_guard<std::mutex> lk(g_captured_gemms_mtx);
        g_captured_gemms.push_back(std::move(op));
        return true;
    }
    return false;
}

int current_device_index() {
    int dev = a770_get_current_device();
    return (dev >= 0) ? dev : 0;
}

/* =========================================================================
 * Generic Scalar/Complex & Host-Fallback Helpers (FP64/Complex128/LAPACK)
 * ========================================================================= */
template <typename T> struct scalar_traits {
    using real_t = T;
    static T conj(T x) { return x; }
    static real_t real_part(T x) { return x; }
    static real_t abs(T x) { return std::abs(x); }
    static real_t abs1(T x) { return std::abs(x); }
    static bool is_zero(T x) { return x == T(0); }
    static T from_real(real_t r) { return r; }
};
template <typename R> struct scalar_traits<std::complex<R>> {
    using real_t = R;
    static std::complex<R> conj(std::complex<R> x) { return std::conj(x); }
    static R real_part(std::complex<R> x) { return x.real(); }
    static R abs(std::complex<R> x) { return std::abs(x); }
    static R abs1(std::complex<R> x) { return std::abs(x.real()) + std::abs(x.imag()); }
    static bool is_zero(std::complex<R> x) { return x.real() == R(0) && x.imag() == R(0); }
    static std::complex<R> from_real(R r) { return std::complex<R>(r, R(0)); }
};

template <typename T>
std::vector<T> fetch_vec(sycl::queue& q, const T* x, int n, int incx) {
    if (n <= 0) return {};
    std::vector<T> out(static_cast<size_t>(n));
    if (incx == 1) {
        q.memcpy(out.data(), x, static_cast<size_t>(n) * sizeof(T)).wait();
        return out;
    }
    int64_t step = std::abs(incx);
    size_t span = static_cast<size_t>(n - 1) * static_cast<size_t>(step) + 1;
    std::vector<T> raw(span);
    q.memcpy(raw.data(), x, span * sizeof(T)).wait();
    for (int i = 0; i < n; ++i) {
        size_t idx = (incx > 0) ? static_cast<size_t>(i) * step
                                : static_cast<size_t>(n - 1 - i) * step;
        out[static_cast<size_t>(i)] = raw[idx];
    }
    return out;
}

template <typename T>
void store_vec(sycl::queue& q, T* y, int n, int incy, const std::vector<T>& v) {
    if (n <= 0) return;
    if (incy == 1) {
        q.memcpy(y, v.data(), static_cast<size_t>(n) * sizeof(T)).wait();
        return;
    }
    int64_t step = std::abs(incy);
    size_t span = static_cast<size_t>(n - 1) * static_cast<size_t>(step) + 1;
    std::vector<T> raw(span);
    q.memcpy(raw.data(), y, span * sizeof(T)).wait();
    for (int i = 0; i < n; ++i) {
        size_t idx = (incy > 0) ? static_cast<size_t>(i) * step
                                : static_cast<size_t>(n - 1 - i) * step;
        raw[idx] = v[static_cast<size_t>(i)];
    }
    q.memcpy(y, raw.data(), span * sizeof(T)).wait();
}

template <typename T>
std::vector<T> fetch_mat(sycl::queue& q, const T* A, int rows, int cols, int lda) {
    std::vector<T> out(static_cast<size_t>(rows) * static_cast<size_t>(cols));
    if (rows <= 0 || cols <= 0) return out;
    if (lda == rows) {
        q.memcpy(out.data(), A, out.size() * sizeof(T)).wait();
        return out;
    }
    for (int j = 0; j < cols; ++j) {
        q.memcpy(out.data() + static_cast<size_t>(j) * rows,
                 A + static_cast<size_t>(j) * lda,
                 static_cast<size_t>(rows) * sizeof(T));
    }
    q.wait();
    return out;
}

template <typename T>
void store_mat(sycl::queue& q, T* A, int rows, int cols, int lda, const std::vector<T>& h) {
    if (rows <= 0 || cols <= 0) return;
    if (lda == rows) {
        q.memcpy(A, h.data(), static_cast<size_t>(rows) * static_cast<size_t>(cols) * sizeof(T)).wait();
        return;
    }
    for (int j = 0; j < cols; ++j) {
        q.memcpy(A + static_cast<size_t>(j) * lda,
                 h.data() + static_cast<size_t>(j) * rows,
                 static_cast<size_t>(rows) * sizeof(T));
    }
    q.wait();
}

template <typename T>
std::vector<T> fetch_array_any(sycl::queue& q, const T* ptr, size_t count) {
    std::vector<T> out(count);
    if (!ptr || count == 0) return out;
    a770_ptr_info_t info{};
    if (a770_query_pointer(ptr, &info) == 0 && info.kind == A770_MEM_DEVICE) {
        q.memcpy(out.data(), ptr, count * sizeof(T)).wait();
    } else {
        std::memcpy(out.data(), ptr, count * sizeof(T));
    }
    return out;
}

template <typename T>
void store_array_any(sycl::queue& q, T* ptr, const std::vector<T>& data) {
    if (!ptr || data.empty()) return;
    a770_ptr_info_t info{};
    if (a770_query_pointer(ptr, &info) == 0 && info.kind == A770_MEM_DEVICE) {
        q.memcpy(ptr, data.data(), data.size() * sizeof(T)).wait();
    } else {
        std::memcpy(ptr, data.data(), data.size() * sizeof(T));
    }
}

template <typename T>
T read_scalar_raw(sycl::queue& q, const void* ptr, int pointer_mode) {
    return read_scalar<T>(q, static_cast<const T*>(ptr), pointer_mode);
}

/* Host Level 2: GEMV */
template <typename T>
void host_gemv_col_major(
    int trans, int m, int n, T alpha,
    const T* A, int lda, const T* x, const T* y_in, T beta, T* y_out)
{
    using Tr = scalar_traits<T>;
    int len_y = (trans == CUBLAS_OP_N) ? m : n;
    int len_x = (trans == CUBLAS_OP_N) ? n : m;
    for (int i = 0; i < len_y; ++i) {
        y_out[i] = Tr::is_zero(beta) ? T(0) : beta * y_in[i];
    }
    if (Tr::is_zero(alpha) || m == 0 || n == 0) return;
    if (trans == CUBLAS_OP_N) {
        for (int j = 0; j < n; ++j) {
            T ax = alpha * x[j];
            for (int i = 0; i < m; ++i) {
                y_out[i] += A[static_cast<size_t>(j) * lda + i] * ax;
            }
        }
    } else {
        bool conj = (trans == CUBLAS_OP_C);
        for (int j = 0; j < n; ++j) {
            T sum = T(0);
            for (int i = 0; i < m; ++i) {
                T aij = A[static_cast<size_t>(j) * lda + i];
                sum += (conj ? Tr::conj(aij) : aij) * x[i];
            }
            y_out[j] += alpha * sum;
        }
    }
    (void)len_x;
}

/* Host Level 2: HEMV (Hermitian matrix-vector) */
template <typename T>
void host_hemv_col_major(
    int uplo, int n, T alpha, const T* A, int lda,
    const T* x, T beta, T* y)
{
    using Tr = scalar_traits<T>;
    for (int i = 0; i < n; ++i) {
        y[i] = Tr::is_zero(beta) ? T(0) : beta * y[i];
    }
    if (Tr::is_zero(alpha) || n == 0) return;
    for (int j = 0; j < n; ++j) {
        T temp1 = alpha * x[j];
        T temp2 = T(0);
        if (uplo == 1) { /* UPPER */
            for (int i = 0; i < j; ++i) {
                T aij = A[static_cast<size_t>(j) * lda + i];
                y[i] += temp1 * aij;
                temp2 += Tr::conj(aij) * x[i];
            }
            y[j] += temp1 * Tr::from_real(Tr::real_part(A[static_cast<size_t>(j) * lda + j])) + alpha * temp2;
        } else { /* LOWER */
            y[j] += temp1 * Tr::from_real(Tr::real_part(A[static_cast<size_t>(j) * lda + j]));
            for (int i = j + 1; i < n; ++i) {
                T aij = A[static_cast<size_t>(j) * lda + i];
                y[i] += temp1 * aij;
                temp2 += Tr::conj(aij) * x[i];
            }
            y[j] += alpha * temp2;
        }
    }
}

/* Host Level 2: TRSV */
template <typename T>
void host_trsv_col_major(
    int uplo, int trans, int diag, int n, const T* A, int lda, T* x)
{
    using Tr = scalar_traits<T>;
    bool is_upper = (uplo == 1);
    bool is_unit = (diag == 1);
    bool conj = (trans == CUBLAS_OP_C);
    if (trans == CUBLAS_OP_N) {
        if (is_upper) {
            for (int j = n - 1; j >= 0; --j) {
                if (!is_unit) x[j] /= A[static_cast<size_t>(j) * lda + j];
                T temp = x[j];
                for (int i = j - 1; i >= 0; --i) {
                    x[i] -= temp * A[static_cast<size_t>(j) * lda + i];
                }
            }
        } else {
            for (int j = 0; j < n; ++j) {
                if (!is_unit) x[j] /= A[static_cast<size_t>(j) * lda + j];
                T temp = x[j];
                for (int i = j + 1; i < n; ++i) {
                    x[i] -= temp * A[static_cast<size_t>(j) * lda + i];
                }
            }
        }
    } else {
        if (is_upper) {
            for (int j = 0; j < n; ++j) {
                T temp = x[j];
                for (int i = 0; i < j; ++i) {
                    T aij = A[static_cast<size_t>(j) * lda + i];
                    temp -= (conj ? Tr::conj(aij) : aij) * x[i];
                }
                if (!is_unit) {
                    T ajj = A[static_cast<size_t>(j) * lda + j];
                    temp /= (conj ? Tr::conj(ajj) : ajj);
                }
                x[j] = temp;
            }
        } else {
            for (int j = n - 1; j >= 0; --j) {
                T temp = x[j];
                for (int i = n - 1; i > j; --i) {
                    T aij = A[static_cast<size_t>(j) * lda + i];
                    temp -= (conj ? Tr::conj(aij) : aij) * x[i];
                }
                if (!is_unit) {
                    T ajj = A[static_cast<size_t>(j) * lda + j];
                    temp /= (conj ? Tr::conj(ajj) : ajj);
                }
                x[j] = temp;
            }
        }
    }
}

/* Host Level 3: SYRK / SYR2K / HERK / HER2K */
template <typename T>
void host_syrk_cm(int uplo, int trans, int n, int k, T alpha, const T* A, int lda, T beta, T* C, int ldc) {
    using Tr = scalar_traits<T>;
    bool upper = (uplo == 1);
    for (int j = 0; j < n; ++j) {
        int i0 = upper ? 0 : j;
        int i1 = upper ? j + 1 : n;
        for (int i = i0; i < i1; ++i) {
            C[static_cast<size_t>(j) * ldc + i] = Tr::is_zero(beta) ? T(0) : beta * C[static_cast<size_t>(j) * ldc + i];
        }
        if (Tr::is_zero(alpha) || k == 0) continue;
        for (int p = 0; p < k; ++p) {
            T bp = (trans == CUBLAS_OP_N) ? A[static_cast<size_t>(p) * lda + j]
                                          : A[static_cast<size_t>(j) * lda + p];
            T temp = alpha * bp;
            for (int i = i0; i < i1; ++i) {
                T ap = (trans == CUBLAS_OP_N) ? A[static_cast<size_t>(p) * lda + i]
                                              : A[static_cast<size_t>(i) * lda + p];
                C[static_cast<size_t>(j) * ldc + i] += temp * ap;
            }
        }
    }
}

template <typename T>
void host_syr2k_cm(int uplo, int trans, int n, int k, T alpha, const T* A, int lda, const T* B, int ldb, T beta, T* C, int ldc) {
    using Tr = scalar_traits<T>;
    bool upper = (uplo == 1);
    for (int j = 0; j < n; ++j) {
        int i0 = upper ? 0 : j;
        int i1 = upper ? j + 1 : n;
        for (int i = i0; i < i1; ++i) {
            C[static_cast<size_t>(j) * ldc + i] = Tr::is_zero(beta) ? T(0) : beta * C[static_cast<size_t>(j) * ldc + i];
        }
        if (Tr::is_zero(alpha) || k == 0) continue;
        for (int p = 0; p < k; ++p) {
            T bjp = (trans == CUBLAS_OP_N) ? B[static_cast<size_t>(p) * ldb + j] : B[static_cast<size_t>(j) * ldb + p];
            T ajp = (trans == CUBLAS_OP_N) ? A[static_cast<size_t>(p) * lda + j] : A[static_cast<size_t>(j) * lda + p];
            T t1 = alpha * bjp;
            T t2 = alpha * ajp;
            for (int i = i0; i < i1; ++i) {
                T aip = (trans == CUBLAS_OP_N) ? A[static_cast<size_t>(p) * lda + i] : A[static_cast<size_t>(i) * lda + p];
                T bip = (trans == CUBLAS_OP_N) ? B[static_cast<size_t>(p) * ldb + i] : B[static_cast<size_t>(i) * ldb + p];
                C[static_cast<size_t>(j) * ldc + i] += aip * t1 + bip * t2;
            }
        }
    }
}

template <typename T, typename R>
void host_herk_cm(int uplo, int trans, int n, int k, R alpha, const T* A, int lda, R beta, T* C, int ldc) {
    using Tr = scalar_traits<T>;
    bool upper = (uplo == 1);
    for (int j = 0; j < n; ++j) {
        int i0 = upper ? 0 : j;
        int i1 = upper ? j + 1 : n;
        for (int i = i0; i < i1; ++i) {
            if (i == j) {
                R r = (beta == R(0)) ? R(0) : beta * Tr::real_part(C[static_cast<size_t>(j) * ldc + j]);
                C[static_cast<size_t>(j) * ldc + j] = T(r, R(0));
            } else {
                C[static_cast<size_t>(j) * ldc + i] = (beta == R(0)) ? T(0) : beta * C[static_cast<size_t>(j) * ldc + i];
            }
        }
        if (alpha == R(0) || k == 0) continue;
        for (int i = i0; i < i1; ++i) {
            T acc = T(0);
            for (int p = 0; p < k; ++p) {
                T aip = (trans == CUBLAS_OP_N) ? A[static_cast<size_t>(p) * lda + i]
                                               : Tr::conj(A[static_cast<size_t>(i) * lda + p]);
                T ajp = (trans == CUBLAS_OP_N) ? Tr::conj(A[static_cast<size_t>(p) * lda + j])
                                               : A[static_cast<size_t>(j) * lda + p];
                acc += aip * ajp;
            }
            if (i == j) {
                R r = Tr::real_part(C[static_cast<size_t>(j) * ldc + j]) + alpha * Tr::real_part(acc);
                C[static_cast<size_t>(j) * ldc + j] = T(r, R(0));
            } else {
                C[static_cast<size_t>(j) * ldc + i] += alpha * acc;
            }
        }
    }
}

template <typename T, typename R>
void host_her2k_cm(int uplo, int trans, int n, int k, T alpha, const T* A, int lda, const T* B, int ldb, R beta, T* C, int ldc) {
    using Tr = scalar_traits<T>;
    bool upper = (uplo == 1);
    for (int j = 0; j < n; ++j) {
        int i0 = upper ? 0 : j;
        int i1 = upper ? j + 1 : n;
        for (int i = i0; i < i1; ++i) {
            if (i == j) {
                R r = (beta == R(0)) ? R(0) : beta * Tr::real_part(C[static_cast<size_t>(j) * ldc + j]);
                C[static_cast<size_t>(j) * ldc + j] = T(r, R(0));
            } else {
                C[static_cast<size_t>(j) * ldc + i] = (beta == R(0)) ? T(0) : beta * C[static_cast<size_t>(j) * ldc + i];
            }
        }
        if (Tr::is_zero(alpha) || k == 0) continue;
        for (int i = i0; i < i1; ++i) {
            T t1 = T(0), t2 = T(0);
            for (int p = 0; p < k; ++p) {
                if (trans == CUBLAS_OP_N) {
                    t1 += A[static_cast<size_t>(p) * lda + i] * Tr::conj(B[static_cast<size_t>(p) * ldb + j]);
                    t2 += B[static_cast<size_t>(p) * ldb + i] * Tr::conj(A[static_cast<size_t>(p) * lda + j]);
                } else {
                    t1 += Tr::conj(A[static_cast<size_t>(i) * lda + p]) * B[static_cast<size_t>(j) * ldb + p];
                    t2 += Tr::conj(B[static_cast<size_t>(i) * ldb + p]) * A[static_cast<size_t>(j) * lda + p];
                }
            }
            if (i == j) {
                R r = Tr::real_part(C[static_cast<size_t>(j) * ldc + j]) + Tr::real_part(alpha * t1 + Tr::conj(alpha) * t2);
                C[static_cast<size_t>(j) * ldc + j] = T(r, R(0));
            } else {
                C[static_cast<size_t>(j) * ldc + i] += alpha * t1 + Tr::conj(alpha) * t2;
            }
        }
    }
}

/* Host Level 3: TRMM (out-of-place: C = alpha * op(A) * B or B * op(A)) */
template <typename T>
void host_trmm_cm(int side, int uplo, int trans, int diag, int m, int n,
                  T alpha, const T* A, int lda, const T* B, int ldb, T* C, int ldc)
{
    using Tr = scalar_traits<T>;
    bool left = (side == 0);
    bool upper = (uplo == 1);
    bool unit = (diag == 1);
    bool conj = (trans == CUBLAS_OP_C);
    bool no_tr = (trans == CUBLAS_OP_N);
    auto getA = [&](int r, int c) -> T {
        if (upper ? (r > c) : (r < c)) return T(0);
        if (unit && r == c) return T(1);
        return A[static_cast<size_t>(c) * lda + r];
    };
    auto opA = [&](int r, int c) -> T {
        if (no_tr) return getA(r, c);
        T v = getA(c, r);
        return conj ? Tr::conj(v) : v;
    };
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < m; ++i) {
            if (Tr::is_zero(alpha)) {
                C[static_cast<size_t>(j) * ldc + i] = T(0);
                continue;
            }
            T sum = T(0);
            if (left) {
                for (int k = 0; k < m; ++k) sum += opA(i, k) * B[static_cast<size_t>(j) * ldb + k];
            } else {
                for (int k = 0; k < n; ++k) sum += B[static_cast<size_t>(k) * ldb + i] * opA(k, j);
            }
            C[static_cast<size_t>(j) * ldc + i] = alpha * sum;
        }
    }
}

/* Host Level 3: TRSM (in-place on B) */
template <typename T>
void host_trsm_cm(int side, int uplo, int trans, int diag, int m, int n,
                  T alpha, const T* A, int lda, T* B, int ldb)
{
    using Tr = scalar_traits<T>;
    bool left = (side == 0);
    if (left) {
        std::vector<T> col(static_cast<size_t>(m));
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < m; ++i) col[static_cast<size_t>(i)] = alpha * B[static_cast<size_t>(j) * ldb + i];
            host_trsv_col_major<T>(uplo, trans, diag, m, A, lda, col.data());
            for (int i = 0; i < m; ++i) B[static_cast<size_t>(j) * ldb + i] = col[static_cast<size_t>(i)];
        }
    } else {
        /* X * op(A) = alpha * B <=> op(A)^T * X^T = alpha * B^T */
        bool upper = (uplo == 1);
        bool unit = (diag == 1);
        bool conj = (trans == CUBLAS_OP_C);
        bool no_tr = (trans == CUBLAS_OP_N);
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < m; ++i) B[static_cast<size_t>(j) * ldb + i] *= alpha;
        }
        if (no_tr) {
            if (upper) {
                for (int j = 0; j < n; ++j) {
                    if (!unit) {
                        T inv = T(1) / A[static_cast<size_t>(j) * lda + j];
                        for (int i = 0; i < m; ++i) B[static_cast<size_t>(j) * ldb + i] *= inv;
                    }
                    for (int k = j + 1; k < n; ++k) {
                        T a = A[static_cast<size_t>(k) * lda + j];
                        for (int i = 0; i < m; ++i) B[static_cast<size_t>(k) * ldb + i] -= a * B[static_cast<size_t>(j) * ldb + i];
                    }
                }
            } else {
                for (int j = n - 1; j >= 0; --j) {
                    if (!unit) {
                        T inv = T(1) / A[static_cast<size_t>(j) * lda + j];
                        for (int i = 0; i < m; ++i) B[static_cast<size_t>(j) * ldb + i] *= inv;
                    }
                    for (int k = 0; k < j; ++k) {
                        T a = A[static_cast<size_t>(k) * lda + j];
                        for (int i = 0; i < m; ++i) B[static_cast<size_t>(k) * ldb + i] -= a * B[static_cast<size_t>(j) * ldb + i];
                    }
                }
            }
        } else {
            if (upper) {
                for (int k = n - 1; k >= 0; --k) {
                    if (!unit) {
                        T akk = A[static_cast<size_t>(k) * lda + k];
                        T inv = T(1) / (conj ? Tr::conj(akk) : akk);
                        for (int i = 0; i < m; ++i) B[static_cast<size_t>(k) * ldb + i] *= inv;
                    }
                    for (int j = 0; j < k; ++j) {
                        T ajk = A[static_cast<size_t>(k) * lda + j];
                        T a = conj ? Tr::conj(ajk) : ajk;
                        for (int i = 0; i < m; ++i) B[static_cast<size_t>(j) * ldb + i] -= a * B[static_cast<size_t>(k) * ldb + i];
                    }
                }
            } else {
                for (int k = 0; k < n; ++k) {
                    if (!unit) {
                        T akk = A[static_cast<size_t>(k) * lda + k];
                        T inv = T(1) / (conj ? Tr::conj(akk) : akk);
                        for (int i = 0; i < m; ++i) B[static_cast<size_t>(k) * ldb + i] *= inv;
                    }
                    for (int j = k + 1; j < n; ++j) {
                        T ajk = A[static_cast<size_t>(k) * lda + j];
                        T a = conj ? Tr::conj(ajk) : ajk;
                        for (int i = 0; i < m; ++i) B[static_cast<size_t>(j) * ldb + i] -= a * B[static_cast<size_t>(k) * ldb + i];
                    }
                }
            }
        }
    }
}

/* Host LAPACK: GETRF (LU with optional partial pivoting, 1-based ipiv) */
template <typename T>
int host_getrf(int n, T* A, int lda, int* ipiv) {
    using Tr = scalar_traits<T>;
    int info = 0;
    for (int k = 0; k < n; ++k) {
        int piv = k;
        if (ipiv) {
            typename Tr::real_t max_v = Tr::abs1(A[static_cast<size_t>(k) * lda + k]);
            for (int i = k + 1; i < n; ++i) {
                auto v = Tr::abs1(A[static_cast<size_t>(k) * lda + i]);
                if (v > max_v) { max_v = v; piv = i; }
            }
            ipiv[k] = piv + 1;
            if (piv != k) {
                for (int j = 0; j < n; ++j) {
                    std::swap(A[static_cast<size_t>(j) * lda + k], A[static_cast<size_t>(j) * lda + piv]);
                }
            }
        }
        T diag = A[static_cast<size_t>(k) * lda + k];
        if (Tr::is_zero(diag)) {
            if (info == 0) info = k + 1;
            continue;
        }
        for (int i = k + 1; i < n; ++i) {
            A[static_cast<size_t>(k) * lda + i] /= diag;
        }
        for (int j = k + 1; j < n; ++j) {
            T ukj = A[static_cast<size_t>(j) * lda + k];
            for (int i = k + 1; i < n; ++i) {
                A[static_cast<size_t>(j) * lda + i] -= A[static_cast<size_t>(k) * lda + i] * ukj;
            }
        }
    }
    return info;
}

/* Host LAPACK: GETRS */
template <typename T>
void host_getrs(int trans, int n, int nrhs, const T* A, int lda, const int* ipiv, T* B, int ldb) {
    if (trans == CUBLAS_OP_N) {
        if (ipiv) {
            for (int k = 0; k < n; ++k) {
                int p = ipiv[k] - 1;
                if (p >= 0 && p < n && p != k) {
                    for (int j = 0; j < nrhs; ++j) {
                        std::swap(B[static_cast<size_t>(j) * ldb + k], B[static_cast<size_t>(j) * ldb + p]);
                    }
                }
            }
        }
        host_trsm_cm<T>(0, 0, CUBLAS_OP_N, 1, n, nrhs, T(1), A, lda, B, ldb);
        host_trsm_cm<T>(0, 1, CUBLAS_OP_N, 0, n, nrhs, T(1), A, lda, B, ldb);
    } else {
        host_trsm_cm<T>(0, 1, trans, 0, n, nrhs, T(1), A, lda, B, ldb);
        host_trsm_cm<T>(0, 0, trans, 1, n, nrhs, T(1), A, lda, B, ldb);
        if (ipiv) {
            for (int k = n - 1; k >= 0; --k) {
                int p = ipiv[k] - 1;
                if (p >= 0 && p < n && p != k) {
                    for (int j = 0; j < nrhs; ++j) {
                        std::swap(B[static_cast<size_t>(j) * ldb + k], B[static_cast<size_t>(j) * ldb + p]);
                    }
                }
            }
        }
    }
}

/* Host LAPACK: GEQRF (Householder QR) */
template <typename T>
void host_geqrf(int m, int n, T* A, int lda, T* tau) {
    using Tr = scalar_traits<T>;
    using R = typename Tr::real_t;
    int kmax = std::min(m, n);
    for (int k = 0; k < kmax; ++k) {
        T alpha = A[static_cast<size_t>(k) * lda + k];
        R xnorm2 = R(0);
        for (int i = k + 1; i < m; ++i) {
            R a = Tr::abs(A[static_cast<size_t>(k) * lda + i]);
            xnorm2 += a * a;
        }
        if (xnorm2 == R(0) && (Tr::real_part(alpha) == R(0) || Tr::conj(alpha) == alpha)) {
            if (xnorm2 == R(0) && Tr::conj(alpha) == alpha) {
                tau[k] = T(0);
                continue;
            }
        }
        R norm = std::sqrt(Tr::abs(alpha) * Tr::abs(alpha) + xnorm2);
        if (norm == R(0)) { tau[k] = T(0); continue; }
        R ar = Tr::real_part(alpha);
        R beta = (ar >= R(0)) ? -norm : norm;
        T beta_t = Tr::from_real(beta);
        tau[k] = (beta_t - alpha) / beta_t;
        T denom = alpha - beta_t;
        A[static_cast<size_t>(k) * lda + k] = beta_t;
        for (int i = k + 1; i < m; ++i) {
            A[static_cast<size_t>(k) * lda + i] /= denom;
        }
        T conj_tau = Tr::conj(tau[k]);
        for (int j = k + 1; j < n; ++j) {
            T dot = A[static_cast<size_t>(j) * lda + k];
            for (int i = k + 1; i < m; ++i) {
                dot += Tr::conj(A[static_cast<size_t>(k) * lda + i]) * A[static_cast<size_t>(j) * lda + i];
            }
            T w = conj_tau * dot;
            A[static_cast<size_t>(j) * lda + k] -= w;
            for (int i = k + 1; i < m; ++i) {
                A[static_cast<size_t>(j) * lda + i] -= A[static_cast<size_t>(k) * lda + i] * w;
            }
        }
    }
}

/* Host LAPACK: GELS (least-squares via Householder QR) */
template <typename T>
int host_gels(int trans, int m, int n, int nrhs, T* A, int lda, T* C, int ldc) {
    using Tr = scalar_traits<T>;
    if (m >= n && trans == CUBLAS_OP_N) {
        std::vector<T> tau(static_cast<size_t>(n), T(0));
        host_geqrf<T>(m, n, A, lda, tau.data());
        /* Apply Q^H to C */
        for (int k = 0; k < n; ++k) {
            T conj_tau = Tr::conj(tau[static_cast<size_t>(k)]);
            if (Tr::is_zero(conj_tau)) continue;
            for (int j = 0; j < nrhs; ++j) {
                T dot = C[static_cast<size_t>(j) * ldc + k];
                for (int i = k + 1; i < m; ++i) {
                    dot += Tr::conj(A[static_cast<size_t>(k) * lda + i]) * C[static_cast<size_t>(j) * ldc + i];
                }
                T w = conj_tau * dot;
                C[static_cast<size_t>(j) * ldc + k] -= w;
                for (int i = k + 1; i < m; ++i) {
                    C[static_cast<size_t>(j) * ldc + i] -= A[static_cast<size_t>(k) * lda + i] * w;
                }
            }
        }
        /* Check singularity */
        for (int k = 0; k < n; ++k) {
            if (Tr::is_zero(A[static_cast<size_t>(k) * lda + k])) return k + 1;
        }
        host_trsm_cm<T>(0, 1, CUBLAS_OP_N, 0, n, nrhs, T(1), A, lda, C, ldc);
        return 0;
    }
    /* General fallback: form normal equations / QR on A^T or A^H for trans!=N or m<n */
    if (m >= n && trans != CUBLAS_OP_N) {
        std::vector<T> tau(static_cast<size_t>(n), T(0));
        host_geqrf<T>(m, n, A, lda, tau.data());
        for (int k = 0; k < n; ++k) {
            if (Tr::is_zero(A[static_cast<size_t>(k) * lda + k])) return k + 1;
        }
        host_trsm_cm<T>(0, 1, trans, 0, n, nrhs, T(1), A, lda, C, ldc);
        for (int j = 0; j < nrhs; ++j) {
            for (int i = n; i < m; ++i) C[static_cast<size_t>(j) * ldc + i] = T(0);
        }
        for (int k = n - 1; k >= 0; --k) {
            T tk = tau[static_cast<size_t>(k)];
            if (Tr::is_zero(tk)) continue;
            for (int j = 0; j < nrhs; ++j) {
                T dot = C[static_cast<size_t>(j) * ldc + k];
                for (int i = k + 1; i < m; ++i) {
                    dot += Tr::conj(A[static_cast<size_t>(k) * lda + i]) * C[static_cast<size_t>(j) * ldc + i];
                }
                T w = tk * dot;
                C[static_cast<size_t>(j) * ldc + k] -= w;
                for (int i = k + 1; i < m; ++i) {
                    C[static_cast<size_t>(j) * ldc + i] -= A[static_cast<size_t>(k) * lda + i] * w;
                }
            }
        }
        return 0;
    }
    return -1;
}

template <typename T>
cublasStatus_t do_getrf_batched(cublasHandle_t handle, int n, T* const Aarray[], int lda,
                                int* PivotArray, int* infoArray, int batchSize)
{
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (n < 0 || lda < std::max(1, n) || batchSize < 0) return CUBLAS_STATUS_INVALID_VALUE;
    if (batchSize == 0 || n == 0) return CUBLAS_STATUS_SUCCESS;
    if (!Aarray) return CUBLAS_STATUS_INVALID_VALUE;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    auto hA = read_ptr_array<T>(*q, Aarray, batchSize);
    std::vector<int> hIpiv(PivotArray ? static_cast<size_t>(n) * batchSize : 0);
    std::vector<int> hInfo(static_cast<size_t>(batchSize), 0);
    for (int b = 0; b < batchSize; ++b) {
        auto mat = fetch_mat<T>(*q, hA[b], n, n, lda);
        int* piv_ptr = PivotArray ? (hIpiv.data() + static_cast<size_t>(b) * n) : nullptr;
        hInfo[static_cast<size_t>(b)] = host_getrf<T>(n, mat.data(), n, piv_ptr);
        store_mat<T>(*q, hA[b], n, n, lda, mat);
    }
    if (PivotArray) store_array_any<int>(*q, PivotArray, hIpiv);
    if (infoArray) store_array_any<int>(*q, infoArray, hInfo);
    return CUBLAS_STATUS_SUCCESS;
}

template <typename T>
cublasStatus_t do_getrs_batched(cublasHandle_t handle, int trans, int n, int nrhs,
                                const T* const Aarray[], int lda, const int* devIpiv,
                                T* const Barray[], int ldb, int* info, int batchSize)
{
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (info) *info = 0;
    if (!is_valid_op(trans) || n < 0 || nrhs < 0 || batchSize < 0) return CUBLAS_STATUS_INVALID_VALUE;
    if (batchSize == 0 || n == 0 || nrhs == 0) return CUBLAS_STATUS_SUCCESS;
    if (!Aarray || !Barray) return CUBLAS_STATUS_INVALID_VALUE;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    auto hA = read_ptr_array<const T>(*q, Aarray, batchSize);
    auto hB = read_ptr_array<T>(*q, Barray, batchSize);
    std::vector<int> hIpiv = devIpiv ? fetch_array_any<int>(*q, devIpiv, static_cast<size_t>(n) * batchSize)
                                     : std::vector<int>{};
    for (int b = 0; b < batchSize; ++b) {
        auto matA = fetch_mat<T>(*q, hA[b], n, n, lda);
        auto matB = fetch_mat<T>(*q, hB[b], n, nrhs, ldb);
        const int* piv_ptr = devIpiv ? (hIpiv.data() + static_cast<size_t>(b) * n) : nullptr;
        host_getrs<T>(trans, n, nrhs, matA.data(), n, piv_ptr, matB.data(), n);
        store_mat<T>(*q, hB[b], n, nrhs, ldb, matB);
    }
    return CUBLAS_STATUS_SUCCESS;
}

template <typename T>
cublasStatus_t do_geqrf_batched(cublasHandle_t handle, int m, int n,
                                T* const Aarray[], int lda, T* const TauArray[],
                                int* info, int batchSize)
{
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (info) *info = 0;
    if (m < 0 || n < 0 || batchSize < 0) return CUBLAS_STATUS_INVALID_VALUE;
    if (batchSize == 0 || m == 0 || n == 0) return CUBLAS_STATUS_SUCCESS;
    if (!Aarray || !TauArray) return CUBLAS_STATUS_INVALID_VALUE;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    auto hA = read_ptr_array<T>(*q, Aarray, batchSize);
    auto hTau = read_ptr_array<T>(*q, TauArray, batchSize);
    int kmax = std::min(m, n);
    for (int b = 0; b < batchSize; ++b) {
        auto matA = fetch_mat<T>(*q, hA[b], m, n, lda);
        std::vector<T> tau(static_cast<size_t>(kmax), T(0));
        host_geqrf<T>(m, n, matA.data(), m, tau.data());
        store_mat<T>(*q, hA[b], m, n, lda, matA);
        q->memcpy(hTau[b], tau.data(), static_cast<size_t>(kmax) * sizeof(T)).wait();
    }
    return CUBLAS_STATUS_SUCCESS;
}

template <typename T>
cublasStatus_t do_gels_batched(cublasHandle_t handle, int trans, int m, int n, int nrhs,
                               T* const Aarray[], int lda, T* const Carray[], int ldc,
                               int* info, int* devInfoArray, int batchSize)
{
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (info) *info = 0;
    if (!is_valid_op(trans) || m < 0 || n < 0 || nrhs < 0 || batchSize < 0) return CUBLAS_STATUS_INVALID_VALUE;
    if (batchSize == 0 || m == 0 || n == 0 || nrhs == 0) return CUBLAS_STATUS_SUCCESS;
    if (!Aarray || !Carray) return CUBLAS_STATUS_INVALID_VALUE;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    auto hA = read_ptr_array<T>(*q, Aarray, batchSize);
    auto hC = read_ptr_array<T>(*q, Carray, batchSize);
    int c_rows = std::max(m, n);
    std::vector<int> hInfo(static_cast<size_t>(batchSize), 0);
    for (int b = 0; b < batchSize; ++b) {
        auto matA = fetch_mat<T>(*q, hA[b], m, n, lda);
        auto matC = fetch_mat<T>(*q, hC[b], c_rows, nrhs, ldc);
        int rc = host_gels<T>(trans, m, n, nrhs, matA.data(), m, matC.data(), c_rows);
        if (rc < 0) return CUBLAS_STATUS_NOT_SUPPORTED;
        hInfo[static_cast<size_t>(b)] = rc;
        store_mat<T>(*q, hA[b], m, n, lda, matA);
        store_mat<T>(*q, hC[b], c_rows, nrhs, ldc, matC);
    }
    if (devInfoArray) store_array_any<int>(*q, devInfoArray, hInfo);
    return CUBLAS_STATUS_SUCCESS;
}

template <typename T>
cublasStatus_t do_strided_batched_gemm_host(
    sycl::queue& q, int transa, int transb, int m, int n, int k,
    T alpha, const T* A, int lda, long long strideA,
    const T* B, int ldb, long long strideB,
    T beta, T* C, int ldc, long long strideC, int batchCount)
{
    int a_rows = (transa == CUBLAS_OP_N) ? m : k;
    int a_cols = (transa == CUBLAS_OP_N) ? k : m;
    int b_rows = (transb == CUBLAS_OP_N) ? k : n;
    int b_cols = (transb == CUBLAS_OP_N) ? n : k;
    for (int b = 0; b < batchCount; ++b) {
        const T* Ab = A + static_cast<ptrdiff_t>(b) * strideA;
        const T* Bb = B + static_cast<ptrdiff_t>(b) * strideB;
        T* Cb = C + static_cast<ptrdiff_t>(b) * strideC;
        auto hA = fetch_mat<T>(q, Ab, a_rows, a_cols, lda);
        auto hB = fetch_mat<T>(q, Bb, b_rows, b_cols, ldb);
        std::vector<T> hC = scalar_traits<T>::is_zero(beta)
            ? std::vector<T>(static_cast<size_t>(m) * n, T(0))
            : fetch_mat<T>(q, Cb, m, n, ldc);
        if constexpr (std::is_same_v<T, double>) {
            cpu_dgemm_col_major(transa, transb, m, n, k, alpha, hA.data(), a_rows, hB.data(), b_rows, beta, hC.data(), m);
        } else {
            cpu_zgemm_col_major(transa, transb, m, n, k, alpha, hA.data(), a_rows, hB.data(), b_rows, beta, hC.data(), m);
        }
        store_mat<T>(q, Cb, m, n, ldc, hC);
    }
    return CUBLAS_STATUS_SUCCESS;
}

template <typename T>
cublasStatus_t do_batched_gemm_host(
    sycl::queue& q, int transa, int transb, int m, int n, int k,
    T alpha, const T* const Aarray[], int lda,
    const T* const Barray[], int ldb,
    T beta, T* const Carray[], int ldc, int batchCount)
{
    auto hAp = read_ptr_array<const T>(q, Aarray, batchCount);
    auto hBp = read_ptr_array<const T>(q, Barray, batchCount);
    auto hCp = read_ptr_array<T>(q, Carray, batchCount);
    int a_rows = (transa == CUBLAS_OP_N) ? m : k;
    int a_cols = (transa == CUBLAS_OP_N) ? k : m;
    int b_rows = (transb == CUBLAS_OP_N) ? k : n;
    int b_cols = (transb == CUBLAS_OP_N) ? n : k;
    for (int b = 0; b < batchCount; ++b) {
        auto hA = fetch_mat<T>(q, hAp[b], a_rows, a_cols, lda);
        auto hB = fetch_mat<T>(q, hBp[b], b_rows, b_cols, ldb);
        std::vector<T> hC = scalar_traits<T>::is_zero(beta)
            ? std::vector<T>(static_cast<size_t>(m) * n, T(0))
            : fetch_mat<T>(q, hCp[b], m, n, ldc);
        if constexpr (std::is_same_v<T, double>) {
            cpu_dgemm_col_major(transa, transb, m, n, k, alpha, hA.data(), a_rows, hB.data(), b_rows, beta, hC.data(), m);
        } else {
            cpu_zgemm_col_major(transa, transb, m, n, k, alpha, hA.data(), a_rows, hB.data(), b_rows, beta, hC.data(), m);
        }
        store_mat<T>(q, hCp[b], m, n, ldc, hC);
    }
    return CUBLAS_STATUS_SUCCESS;
}

template <typename T>
double read_elem_as_double(const void* buf, size_t idx, int dt) {
    switch (dt) {
        case CUDA_R_32F: return static_cast<double>(static_cast<const float*>(buf)[idx]);
        case CUDA_R_64F: return static_cast<const double*>(buf)[idx];
        case CUDA_R_16F: return static_cast<double>(static_cast<const sycl::half*>(buf)[idx]);
        case CUDA_R_16BF: {
            uint16_t bits = static_cast<const uint16_t*>(buf)[idx];
            uint32_t fbits = static_cast<uint32_t>(bits) << 16;
            float f = 0.0f;
            std::memcpy(&f, &fbits, sizeof(f));
            return static_cast<double>(f);
        }
        case CUDA_R_8I: return static_cast<double>(static_cast<const int8_t*>(buf)[idx]);
        case CUDA_R_8U: return static_cast<double>(static_cast<const uint8_t*>(buf)[idx]);
        case CUDA_R_32I: return static_cast<double>(static_cast<const int32_t*>(buf)[idx]);
        default: return 0.0;
    }
}

void write_scalar_from_double(void* out, int dt, double val) {
    switch (dt) {
        case CUDA_R_32F: *static_cast<float*>(out) = static_cast<float>(val); break;
        case CUDA_R_64F: *static_cast<double*>(out) = val; break;
        case CUDA_R_16F: *static_cast<sycl::half*>(out) = static_cast<sycl::half>(static_cast<float>(val)); break;
        case CUDA_R_16BF: {
            float f = static_cast<float>(val);
            uint32_t fbits = 0;
            std::memcpy(&fbits, &f, sizeof(f));
            uint16_t b = static_cast<uint16_t>((fbits + 0x7FFFu + ((fbits >> 16) & 1u)) >> 16);
            *static_cast<uint16_t*>(out) = b;
            break;
        }
        case CUDA_R_32I: *static_cast<int32_t*>(out) = static_cast<int32_t>(std::llround(val)); break;
        default: break;
    }
}

template <typename T>
void strided_copy_bytes(sycl::queue& q, int n, int elemSize, const void* x, int incx, void* y, int incy) {
    if (n <= 0 || elemSize <= 0) return;
    if (incx == 1 && incy == 1) {
        q.memcpy(y, x, static_cast<size_t>(n) * static_cast<size_t>(elemSize));
        return;
    }
    int64_t sx = std::abs(incx), sy = std::abs(incy);
    size_t span_x = (static_cast<size_t>(n - 1) * sx + 1) * elemSize;
    size_t span_y = (static_cast<size_t>(n - 1) * sy + 1) * elemSize;
    std::vector<uint8_t> hx(span_x);
    std::vector<uint8_t> hy(span_y);
    q.memcpy(hx.data(), x, span_x).wait();
    if (sy > 1) q.memcpy(hy.data(), y, span_y).wait();
    for (int i = 0; i < n; ++i) {
        size_t ox = (incx > 0 ? static_cast<size_t>(i) : static_cast<size_t>(n - 1 - i)) * sx * elemSize;
        size_t oy = (incy > 0 ? static_cast<size_t>(i) : static_cast<size_t>(n - 1 - i)) * sy * elemSize;
        std::memcpy(hy.data() + oy, hx.data() + ox, static_cast<size_t>(elemSize));
    }
    q.memcpy(y, hy.data(), span_y).wait();
    (void)sizeof(T);
}

template <typename T>
static cublasStatus_t do_getri_batched(
    cublasHandle_t handle, int n, const T* const Aarray[], int lda,
    const int* PivotArray, T* const Carray[], int ldc, int* infoArray, int batchSize)
{
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (n < 0 || lda < std::max(1, n) || ldc < std::max(1, n) || batchSize < 0)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (batchSize == 0 || n == 0) return CUBLAS_STATUS_SUCCESS;
    if (!Aarray || !Carray) return CUBLAS_STATUS_INVALID_VALUE;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    auto hA = read_ptr_array<const T>(*q, Aarray, batchSize);
    auto hC = read_ptr_array<T>(*q, Carray, batchSize);
    std::vector<int> hIpiv = PivotArray ? fetch_array_any<int>(*q, PivotArray, static_cast<size_t>(n) * batchSize)
                                        : std::vector<int>{};
    std::vector<int> hInfo(static_cast<size_t>(batchSize), 0);
    for (int b = 0; b < batchSize; ++b) {
        auto matA = fetch_mat<T>(*q, hA[b], n, n, lda);
        int sing = 0;
        for (int k = 0; k < n; ++k) {
            if (scalar_traits<T>::is_zero(matA[static_cast<size_t>(k) * n + k])) { sing = k + 1; break; }
        }
        hInfo[static_cast<size_t>(b)] = sing;
        if (sing != 0) continue;
        std::vector<T> inv(static_cast<size_t>(n) * n, T(0));
        for (int i = 0; i < n; ++i) inv[static_cast<size_t>(i) * n + i] = T(1);
        const int* piv_ptr = PivotArray ? (hIpiv.data() + static_cast<size_t>(b) * n) : nullptr;
        host_getrs<T>(CUBLAS_OP_N, n, n, matA.data(), n, piv_ptr, inv.data(), n);
        store_mat<T>(*q, hC[b], n, n, ldc, inv);
    }
    if (infoArray) store_array_any<int>(*q, infoArray, hInfo);
    return CUBLAS_STATUS_SUCCESS;
}

template <typename T>
cublasStatus_t do_scal_complex_impl(cublasHandle_t handle, int n, const void* alpha, void* x, int incx) {
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || !x) return CUBLAS_STATUS_INVALID_VALUE;
    if (incx == 0) return CUBLAS_STATUS_INVALID_VALUE;
    if (n <= 0) return CUBLAS_STATUS_SUCCESS;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    T a = read_scalar<T>(*q, static_cast<const T*>(alpha), handle->pointer_mode);
    auto vx = fetch_vec<T>(*q, static_cast<const T*>(x), n, incx);
    for (int i = 0; i < n; ++i) vx[static_cast<size_t>(i)] = a * vx[static_cast<size_t>(i)];
    store_vec<T>(*q, static_cast<T*>(x), n, incx, vx);
    return CUBLAS_STATUS_SUCCESS;
}

template <typename T, typename R>
cublasStatus_t do_asum_impl(cublasHandle_t handle, int n, const void* x, int incx, R* result) {
    if (!handle || !result) return CUBLAS_STATUS_INVALID_VALUE;
    if (n < 0 || incx == 0) return CUBLAS_STATUS_INVALID_VALUE;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (n == 0) {
        write_result_scalar<R>(*q, result, R(0));
        return CUBLAS_STATUS_SUCCESS;
    }
    auto vx = fetch_vec<T>(*q, static_cast<const T*>(x), n, incx);
    R sum = R(0);
    for (int i = 0; i < n; ++i) sum += static_cast<R>(scalar_traits<T>::abs1(vx[static_cast<size_t>(i)]));
    write_result_scalar<R>(*q, result, sum);
    return CUBLAS_STATUS_SUCCESS;
}

template <typename T, typename R>
cublasStatus_t do_nrm2_impl(cublasHandle_t handle, int n, const void* x, int incx, R* result) {
    if (!handle || !result) return CUBLAS_STATUS_INVALID_VALUE;
    if (n < 0 || incx == 0) return CUBLAS_STATUS_INVALID_VALUE;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (n == 0) {
        write_result_scalar<R>(*q, result, R(0));
        return CUBLAS_STATUS_SUCCESS;
    }
    auto vx = fetch_vec<T>(*q, static_cast<const T*>(x), n, incx);
    R sum = R(0);
    for (int i = 0; i < n; ++i) {
        auto v = vx[static_cast<size_t>(i)];
        R re = static_cast<R>(scalar_traits<T>::real_part(v));
        if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>) {
            sum += re * re;
        } else {
            R im = static_cast<R>(v.imag());
            sum += re * re + im * im;
        }
    }
    write_result_scalar<R>(*q, result, std::sqrt(sum));
    return CUBLAS_STATUS_SUCCESS;
}

template <typename T>
cublasStatus_t do_amin_impl(cublasHandle_t handle, int n, const void* x, int incx, int* result) {
    if (!handle || !result) return CUBLAS_STATUS_INVALID_VALUE;
    if (n < 0 || incx == 0) return CUBLAS_STATUS_INVALID_VALUE;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (n == 0) {
        write_result_scalar<int>(*q, result, 0);
        return CUBLAS_STATUS_SUCCESS;
    }
    auto vx = fetch_vec<T>(*q, static_cast<const T*>(x), n, incx);
    int best = 0;
    auto best_val = scalar_traits<T>::abs1(vx[0]);
    for (int i = 1; i < n; ++i) {
        auto v = scalar_traits<T>::abs1(vx[static_cast<size_t>(i)]);
        if (v < best_val) { best_val = v; best = i; }
    }
    write_result_scalar<int>(*q, result, best + 1);
    return CUBLAS_STATUS_SUCCESS;
}

template <typename T>
cublasStatus_t do_ger_impl(cublasHandle_t handle, int m, int n, const void* alpha,
                           const void* x, int incx, const void* y, int incy, void* A, int lda,
                           bool conjugate_y) {
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || !x || !y || !A) return CUBLAS_STATUS_INVALID_VALUE;
    if (m < 0 || n < 0 || incx == 0 || incy == 0 || lda < std::max(1, m)) return CUBLAS_STATUS_INVALID_VALUE;
    if (m == 0 || n == 0) return CUBLAS_STATUS_SUCCESS;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    T a = read_scalar<T>(*q, static_cast<const T*>(alpha), handle->pointer_mode);
    auto vx = fetch_vec<T>(*q, static_cast<const T*>(x), m, incx);
    auto vy = fetch_vec<T>(*q, static_cast<const T*>(y), n, incy);
    auto hA = fetch_mat<T>(*q, static_cast<const T*>(A), m, n, lda);
    for (int j = 0; j < n; ++j) {
        T yj = conjugate_y ? scalar_traits<T>::conj(vy[static_cast<size_t>(j)]) : vy[static_cast<size_t>(j)];
        for (int i = 0; i < m; ++i) {
            hA[static_cast<size_t>(j) * m + i] += a * vx[static_cast<size_t>(i)] * yj;
        }
    }
    store_mat<T>(*q, static_cast<T*>(A), m, n, lda, hA);
    return CUBLAS_STATUS_SUCCESS;
}

template <typename T>
cublasStatus_t do_dgmm_impl(cublasHandle_t handle, int mode, int m, int n, const void* A, int lda,
                            const void* x, int incx, void* C, int ldc) {
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!A || !x || !C) return CUBLAS_STATUS_INVALID_VALUE;
    if ((mode != 0 && mode != 1) || m < 0 || n < 0 || incx == 0 || lda < std::max(1, m) || ldc < std::max(1, m))
        return CUBLAS_STATUS_INVALID_VALUE;
    if (m == 0 || n == 0) return CUBLAS_STATUS_SUCCESS;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    int xlen = (mode == 0) ? m : n;
    auto vx = fetch_vec<T>(*q, static_cast<const T*>(x), xlen, incx);
    auto hA = fetch_mat<T>(*q, static_cast<const T*>(A), m, n, lda);
    std::vector<T> hC(static_cast<size_t>(m) * n, T(0));
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < m; ++i) {
            T xv = (mode == 0) ? vx[static_cast<size_t>(i)] : vx[static_cast<size_t>(j)];
            hC[static_cast<size_t>(j) * m + i] = xv * hA[static_cast<size_t>(j) * m + i];
        }
    }
    store_mat<T>(*q, static_cast<T*>(C), m, n, ldc, hC);
    return CUBLAS_STATUS_SUCCESS;
}

template <typename T>
cublasStatus_t do_syrk_complex_impl(cublasHandle_t handle, int uplo, int trans, int n, int k,
                                    const void* alpha, const void* A, int lda,
                                    const void* beta, void* C, int ldc) {
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || !beta || !A || !C) return CUBLAS_STATUS_INVALID_VALUE;
    if ((uplo != 0 && uplo != 1) || (trans != CUBLAS_OP_N && trans != CUBLAS_OP_T) || n < 0 || k < 0)
        return CUBLAS_STATUS_INVALID_VALUE;
    int lda_min = (trans == CUBLAS_OP_N) ? std::max(1, n) : std::max(1, k);
    if (lda < lda_min || ldc < std::max(1, n)) return CUBLAS_STATUS_INVALID_VALUE;
    if (n == 0) return CUBLAS_STATUS_SUCCESS;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    T a = read_scalar<T>(*q, static_cast<const T*>(alpha), handle->pointer_mode);
    T b = read_scalar<T>(*q, static_cast<const T*>(beta), handle->pointer_mode);
    auto hA = (trans == CUBLAS_OP_N) ? fetch_mat<T>(*q, static_cast<const T*>(A), n, k, lda)
                                     : fetch_mat<T>(*q, static_cast<const T*>(A), k, n, lda);
    auto hC = fetch_mat<T>(*q, static_cast<const T*>(C), n, n, ldc);
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            if ((uplo == 0 && i < j) || (uplo == 1 && i > j)) continue;
            T s(0);
            for (int kk = 0; kk < k; ++kk) {
                T a1 = (trans == CUBLAS_OP_N) ? hA[static_cast<size_t>(kk) * n + i] : hA[static_cast<size_t>(i) * k + kk];
                T a2 = (trans == CUBLAS_OP_N) ? hA[static_cast<size_t>(kk) * n + j] : hA[static_cast<size_t>(j) * k + kk];
                s += a1 * a2;
            }
            size_t idx = static_cast<size_t>(j) * n + i;
            hC[idx] = a * s + b * hC[idx];
        }
    }
    store_mat<T>(*q, static_cast<T*>(C), n, n, ldc, hC);
    return CUBLAS_STATUS_SUCCESS;
}

template <typename T>
cublasStatus_t do_sbmv_impl(cublasHandle_t handle, int uplo, int n, int k,
                            const T* alpha, const T* A, int lda, const T* x, int incx,
                            const T* beta, T* y, int incy) {
    if (!handle || !alpha || !A || !x || !beta || !y) return CUBLAS_STATUS_INVALID_VALUE;
    if ((uplo != 0 && uplo != 1) || n < 0 || k < 0 || lda < k + 1 || incx == 0 || incy == 0)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (n == 0) return CUBLAS_STATUS_SUCCESS;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    T a = read_scalar<T>(*q, alpha, handle->pointer_mode);
    T b = read_scalar<T>(*q, beta, handle->pointer_mode);
    auto hAb = fetch_mat<T>(*q, A, lda, n, lda);
    auto vx = fetch_vec<T>(*q, x, n, incx);
    auto vy = fetch_vec<T>(*q, y, n, incy);
    auto elem = [&](int r, int c) -> T {
        if (uplo == 0) {
            return (r >= c) ? hAb[static_cast<size_t>(r - c) + static_cast<size_t>(c) * lda]
                            : hAb[static_cast<size_t>(c - r) + static_cast<size_t>(r) * lda];
        }
        return (r <= c) ? hAb[static_cast<size_t>(r - c + k) + static_cast<size_t>(c) * lda]
                        : hAb[static_cast<size_t>(c - r + k) + static_cast<size_t>(r) * lda];
    };
    std::vector<T> out_y(static_cast<size_t>(n), T(0));
    for (int i = 0; i < n; ++i) {
        T acc(0);
        int j0 = std::max(0, i - k), j1 = std::min(n - 1, i + k);
        for (int j = j0; j <= j1; ++j) acc += elem(i, j) * vx[static_cast<size_t>(j)];
        out_y[static_cast<size_t>(i)] = a * acc + b * vy[static_cast<size_t>(i)];
    }
    store_vec<T>(*q, y, n, incy, out_y);
    return CUBLAS_STATUS_SUCCESS;
}

template <typename T>
cublasStatus_t do_tpttr_impl(cublasHandle_t handle, int uplo, int n, const T* AP, T* A, int lda) {
    if (!handle || !AP || !A) return CUBLAS_STATUS_INVALID_VALUE;
    if ((uplo != 0 && uplo != 1) || n < 0 || lda < std::max(1, n)) return CUBLAS_STATUS_INVALID_VALUE;
    if (n == 0) return CUBLAS_STATUS_SUCCESS;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    size_t np = static_cast<size_t>(n) * (static_cast<size_t>(n) + 1) / 2;
    auto hAP = fetch_array_any<T>(*q, AP, np);
    std::vector<T> hA(static_cast<size_t>(n) * n, T(0));
    size_t idx = 0;
    if (uplo == 0) {
        for (int j = 0; j < n; ++j)
            for (int i = j; i < n; ++i) hA[static_cast<size_t>(j) * n + i] = hAP[idx++];
    } else {
        for (int j = 0; j < n; ++j)
            for (int i = 0; i <= j; ++i) hA[static_cast<size_t>(j) * n + i] = hAP[idx++];
    }
    store_mat<T>(*q, A, n, n, lda, hA);
    return CUBLAS_STATUS_SUCCESS;
}

template <typename T>
cublasStatus_t do_trttp_impl(cublasHandle_t handle, int uplo, int n, const T* A, int lda, T* AP) {
    if (!handle || !A || !AP) return CUBLAS_STATUS_INVALID_VALUE;
    if ((uplo != 0 && uplo != 1) || n < 0 || lda < std::max(1, n)) return CUBLAS_STATUS_INVALID_VALUE;
    if (n == 0) return CUBLAS_STATUS_SUCCESS;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    auto hA = fetch_mat<T>(*q, A, n, n, lda);
    size_t np = static_cast<size_t>(n) * (static_cast<size_t>(n) + 1) / 2;
    std::vector<T> hAP(np, T(0));
    size_t idx = 0;
    if (uplo == 0) {
        for (int j = 0; j < n; ++j)
            for (int i = j; i < n; ++i) hAP[idx++] = hA[static_cast<size_t>(j) * n + i];
    } else {
        for (int j = 0; j < n; ++j)
            for (int i = 0; i <= j; ++i) hAP[idx++] = hA[static_cast<size_t>(j) * n + i];
    }
    store_array_any<T>(*q, AP, hAP);
    return CUBLAS_STATUS_SUCCESS;
}

} // anonymous namespace

extern "C" {

/* =========================================================================
 * Handle Lifecycle & Utility
 * ========================================================================= */
cublasStatus_t cublasCreate_v2(cublasHandle_t* handle) {
    CUBLAS_TRY
    a770_cu_uvm_compat::ensure_cupy_runtime_uvm_compat();
    if (!handle) return CUBLAS_STATUS_INVALID_VALUE;
    if (a770_init() != 0) return CUBLAS_STATUS_NOT_INITIALIZED;
    auto* ctx = new (std::nothrow) cublasContext();
    if (!ctx) return CUBLAS_STATUS_ALLOC_FAILED;
    *handle = ctx;
    A770_TRACE("cublasCreate_v2 -> %p", static_cast<void*>(ctx));
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasCreate_v2")
}

cublasStatus_t cublasDestroy_v2(cublasHandle_t handle) {
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    A770_TRACE("cublasDestroy_v2(%p)", static_cast<void*>(handle));
    delete handle;
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasDestroy_v2")
}

cublasStatus_t cublasGetVersion_v2(cublasHandle_t /*handle*/, int* version) {
    if (!version) return CUBLAS_STATUS_INVALID_VALUE;
    *version = CUBLAS_VERSION_VALUE;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasGetProperty(int type, int* value) {
    if (!value) return CUBLAS_STATUS_INVALID_VALUE;
    switch (type) {
        case MAJOR_VERSION: *value = 12; return CUBLAS_STATUS_SUCCESS;
        case MINOR_VERSION: *value = 4;  return CUBLAS_STATUS_SUCCESS;
        case PATCH_LEVEL:   *value = 0;  return CUBLAS_STATUS_SUCCESS;
        default:            return CUBLAS_STATUS_INVALID_VALUE;
    }
}

const char* cublasGetStatusName(cublasStatus_t status) {
    return status_to_name(status);
}

const char* cublasGetStatusString(cublasStatus_t status) {
    return status_to_string(status);
}

cublasStatus_t cublasSetStream_v2(cublasHandle_t handle, void* streamId) {
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    handle->stream = streamId;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasGetStream_v2(cublasHandle_t handle, void** streamId) {
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!streamId) return CUBLAS_STATUS_INVALID_VALUE;
    *streamId = handle->stream;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasSetPointerMode_v2(cublasHandle_t handle, int mode) {
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (mode != CUBLAS_POINTER_MODE_HOST && mode != CUBLAS_POINTER_MODE_DEVICE)
        return CUBLAS_STATUS_INVALID_VALUE;
    handle->pointer_mode = mode;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasGetPointerMode_v2(cublasHandle_t handle, int* mode) {
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!mode) return CUBLAS_STATUS_INVALID_VALUE;
    *mode = handle->pointer_mode;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasSetMathMode(cublasHandle_t handle, int mode) {
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    handle->math_mode = mode;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasGetMathMode(cublasHandle_t handle, int* mode) {
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!mode) return CUBLAS_STATUS_INVALID_VALUE;
    *mode = handle->math_mode;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasSetWorkspace_v2(cublasHandle_t handle, void* workspace, size_t workspaceSizeInBytes) {
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    handle->workspace = workspace;
    handle->workspace_size = workspaceSizeInBytes;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLoggerConfigure(int /*logIsOn*/, int /*logToStdOut*/, int /*logToStdErr*/, const char* /*logFileName*/) {
    return CUBLAS_STATUS_SUCCESS;
}

/* =========================================================================
 * Level 3 GEMM
 * ========================================================================= */
cublasStatus_t cublasSgemm_v2(
    cublasHandle_t handle, int transa, int transb,
    int m, int n, int k,
    const float* alpha, const float* A, int lda,
    const float* B, int ldb,
    const float* beta, float* C, int ldc)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || !beta) return CUBLAS_STATUS_INVALID_VALUE;
    if (m < 0 || n < 0 || k < 0 || !is_valid_op(transa) || !is_valid_op(transb))
        return CUBLAS_STATUS_INVALID_VALUE;
    if (m == 0 || n == 0) return CUBLAS_STATUS_SUCCESS;
    if (stream_is_capturing(handle->stream)) {
        auto op = std::make_unique<CapturedGemmOp>();
        op->kind = CapturedGemmKind::Sgemm;
        op->device_index = current_device_index();
        op->pointer_mode = handle->pointer_mode;
        op->transa = transa; op->transb = transb;
        op->m = m; op->n = n; op->k = k;
        save_scalar_param(handle->pointer_mode, alpha, sizeof(float), op->alpha_val, op->alpha_dev);
        save_scalar_param(handle->pointer_mode, beta,  sizeof(float), op->beta_val,  op->beta_dev);
        op->A = A; op->lda = lda;
        op->B = B; op->ldb = ldb;
        op->C = C; op->ldc = ldc;
        if (try_capture_gemm(handle->stream, std::move(op))) return CUBLAS_STATUS_SUCCESS;
    }
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    float a = read_scalar<float>(*q, alpha, handle->pointer_mode);
    float b = read_scalar<float>(*q, beta, handle->pointer_mode);
    if (k == 0 || a == 0.0f) {
        scale_matrix_kernel(*q, C, m, n, ldc, false, b);
        return CUBLAS_STATUS_SUCCESS;
    }
    oneapi::mkl::blas::column_major::gemm(
        *q, to_mkl_trans(transa), to_mkl_trans(transb),
        m, n, k, a, A, lda, B, ldb, b, C, ldc);
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasSgemm_v2")
}

cublasStatus_t cublasHgemm(
    cublasHandle_t handle, int transa, int transb,
    int m, int n, int k,
    const sycl::half* alpha, const sycl::half* A, int lda,
    const sycl::half* B, int ldb,
    const sycl::half* beta, sycl::half* C, int ldc)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || !beta) return CUBLAS_STATUS_INVALID_VALUE;
    if (m < 0 || n < 0 || k < 0 || !is_valid_op(transa) || !is_valid_op(transb))
        return CUBLAS_STATUS_INVALID_VALUE;
    if (m == 0 || n == 0) return CUBLAS_STATUS_SUCCESS;
    if (stream_is_capturing(handle->stream)) {
        auto op = std::make_unique<CapturedGemmOp>();
        op->kind = CapturedGemmKind::Hgemm;
        op->device_index = current_device_index();
        op->pointer_mode = handle->pointer_mode;
        op->transa = transa; op->transb = transb;
        op->m = m; op->n = n; op->k = k;
        save_scalar_param(handle->pointer_mode, alpha, sizeof(sycl::half), op->alpha_val, op->alpha_dev);
        save_scalar_param(handle->pointer_mode, beta,  sizeof(sycl::half), op->beta_val,  op->beta_dev);
        op->A = A; op->lda = lda;
        op->B = B; op->ldb = ldb;
        op->C = C; op->ldc = ldc;
        if (try_capture_gemm(handle->stream, std::move(op))) return CUBLAS_STATUS_SUCCESS;
    }
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    sycl::half a = read_scalar<sycl::half>(*q, alpha, handle->pointer_mode);
    sycl::half b = read_scalar<sycl::half>(*q, beta, handle->pointer_mode);
    if (k == 0 || static_cast<float>(a) == 0.0f) {
        scale_matrix_kernel(*q, C, m, n, ldc, false, static_cast<float>(b));
        return CUBLAS_STATUS_SUCCESS;
    }
    if (prefer_dnnl_half_gemm(m, n, k)) {
        try {
            DnnlEngineCache::instance().execute_matmul(
                *q, m, n, k,
                CUDA_R_16F, A, lda, transa != CUBLAS_OP_N, 0,
                CUDA_R_16F, B, ldb, transb != CUBLAS_OP_N, 0,
                CUDA_R_16F, C, ldc, 0,
                1, 0, 0, 0,
                static_cast<float>(a), static_cast<float>(b));
            return CUBLAS_STATUS_SUCCESS;
        } catch (const std::exception&) {}
    }
    oneapi::mkl::blas::column_major::gemm(
        *q, to_mkl_trans(transa), to_mkl_trans(transb),
        m, n, k, a, A, lda, B, ldb, b, C, ldc);
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasHgemm")
}

cublasStatus_t cublasDgemm_v2(
    cublasHandle_t handle, int transa, int transb,
    int m, int n, int k,
    const double* alpha, const double* A, int lda,
    const double* B, int ldb,
    const double* beta, double* C, int ldc)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || !beta) return CUBLAS_STATUS_INVALID_VALUE;
    if (m < 0 || n < 0 || k < 0 || !is_valid_op(transa) || !is_valid_op(transb))
        return CUBLAS_STATUS_INVALID_VALUE;
    if (m == 0 || n == 0) return CUBLAS_STATUS_SUCCESS;
    if (stream_is_capturing(handle->stream)) {
        auto op = std::make_unique<CapturedGemmOp>();
        op->kind = CapturedGemmKind::Dgemm;
        op->device_index = current_device_index();
        op->pointer_mode = handle->pointer_mode;
        op->transa = transa; op->transb = transb;
        op->m = m; op->n = n; op->k = k;
        save_scalar_param(handle->pointer_mode, alpha, sizeof(double), op->alpha_val, op->alpha_dev);
        save_scalar_param(handle->pointer_mode, beta,  sizeof(double), op->beta_val,  op->beta_dev);
        op->A = A; op->lda = lda;
        op->B = B; op->ldb = ldb;
        op->C = C; op->ldc = ldc;
        if (try_capture_gemm(handle->stream, std::move(op))) return CUBLAS_STATUS_SUCCESS;
    }
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    double a = read_scalar<double>(*q, alpha, handle->pointer_mode);
    double b = read_scalar<double>(*q, beta, handle->pointer_mode);
    if (device_has_fp64()) {
        oneapi::mkl::blas::column_major::gemm(
            *q, to_mkl_trans(transa), to_mkl_trans(transb),
            m, n, k, a, A, lda, B, ldb, b, C, ldc);
    } else {
        if (!g_warned_fp64_dgemm.exchange(true)) {
            A770_WARN("GPU has no native FP64; using %s fallback for cublasDgemm_v2",
                      a770::fp64_fast_mode() ? "FP32" : "CPU IEEE-754 FP64");
        }
        if (a770::fp64_fast_mode()) {
            dgemm_fp32_fast_fallback(*q, transa, transb, m, n, k, a, A, lda, B, ldb, b, C, ldc);
        } else {
            dgemm_cpu_host_fallback(*q, transa, transb, m, n, k, a, A, lda, B, ldb, b, C, ldc);
        }
    }
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasDgemm_v2")
}

cublasStatus_t cublasCgemm_v2(
    cublasHandle_t handle, int transa, int transb,
    int m, int n, int k,
    const cuFloatComplex* alpha, const cuFloatComplex* A, int lda,
    const cuFloatComplex* B, int ldb,
    const cuFloatComplex* beta, cuFloatComplex* C, int ldc)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || !beta) return CUBLAS_STATUS_INVALID_VALUE;
    if (m < 0 || n < 0 || k < 0 || !is_valid_op(transa) || !is_valid_op(transb))
        return CUBLAS_STATUS_INVALID_VALUE;
    if (m == 0 || n == 0) return CUBLAS_STATUS_SUCCESS;
    if (stream_is_capturing(handle->stream)) {
        auto op = std::make_unique<CapturedGemmOp>();
        op->kind = CapturedGemmKind::Cgemm;
        op->device_index = current_device_index();
        op->pointer_mode = handle->pointer_mode;
        op->transa = transa; op->transb = transb;
        op->m = m; op->n = n; op->k = k;
        save_scalar_param(handle->pointer_mode, alpha, sizeof(cuFloatComplex), op->alpha_val, op->alpha_dev);
        save_scalar_param(handle->pointer_mode, beta,  sizeof(cuFloatComplex), op->beta_val,  op->beta_dev);
        op->A = A; op->lda = lda;
        op->B = B; op->ldb = ldb;
        op->C = C; op->ldc = ldc;
        if (try_capture_gemm(handle->stream, std::move(op))) return CUBLAS_STATUS_SUCCESS;
    }
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    auto a = read_scalar<std::complex<float>>(*q, reinterpret_cast<const std::complex<float>*>(alpha), handle->pointer_mode);
    auto b = read_scalar<std::complex<float>>(*q, reinterpret_cast<const std::complex<float>*>(beta), handle->pointer_mode);
    oneapi::mkl::blas::column_major::gemm(
        *q, to_mkl_trans(transa), to_mkl_trans(transb),
        m, n, k, a,
        reinterpret_cast<const std::complex<float>*>(A), lda,
        reinterpret_cast<const std::complex<float>*>(B), ldb,
        b, reinterpret_cast<std::complex<float>*>(C), ldc);
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasCgemm_v2")
}

cublasStatus_t cublasZgemm_v2(
    cublasHandle_t handle, int transa, int transb,
    int m, int n, int k,
    const cuDoubleComplex* alpha, const cuDoubleComplex* A, int lda,
    const cuDoubleComplex* B, int ldb,
    const cuDoubleComplex* beta, cuDoubleComplex* C, int ldc)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || !beta) return CUBLAS_STATUS_INVALID_VALUE;
    if (m < 0 || n < 0 || k < 0 || !is_valid_op(transa) || !is_valid_op(transb))
        return CUBLAS_STATUS_INVALID_VALUE;
    if (m == 0 || n == 0) return CUBLAS_STATUS_SUCCESS;
    if (stream_is_capturing(handle->stream)) {
        auto op = std::make_unique<CapturedGemmOp>();
        op->kind = CapturedGemmKind::Zgemm;
        op->device_index = current_device_index();
        op->pointer_mode = handle->pointer_mode;
        op->transa = transa; op->transb = transb;
        op->m = m; op->n = n; op->k = k;
        save_scalar_param(handle->pointer_mode, alpha, sizeof(cuDoubleComplex), op->alpha_val, op->alpha_dev);
        save_scalar_param(handle->pointer_mode, beta,  sizeof(cuDoubleComplex), op->beta_val,  op->beta_dev);
        op->A = A; op->lda = lda;
        op->B = B; op->ldb = ldb;
        op->C = C; op->ldc = ldc;
        if (try_capture_gemm(handle->stream, std::move(op))) return CUBLAS_STATUS_SUCCESS;
    }
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    auto a = read_scalar<std::complex<double>>(*q, reinterpret_cast<const std::complex<double>*>(alpha), handle->pointer_mode);
    auto b = read_scalar<std::complex<double>>(*q, reinterpret_cast<const std::complex<double>*>(beta), handle->pointer_mode);
    if (device_has_fp64()) {
        oneapi::mkl::blas::column_major::gemm(
            *q, to_mkl_trans(transa), to_mkl_trans(transb),
            m, n, k, a,
            reinterpret_cast<const std::complex<double>*>(A), lda,
            reinterpret_cast<const std::complex<double>*>(B), ldb,
            b, reinterpret_cast<std::complex<double>*>(C), ldc);
    } else {
        if (!g_warned_fp64_zgemm.exchange(true)) {
            A770_WARN("GPU has no native FP64; using CPU IEEE-754 fallback for cublasZgemm_v2");
        }
        zgemm_cpu_host_fallback(
            *q, transa, transb, m, n, k, a,
            reinterpret_cast<const std::complex<double>*>(A), lda,
            reinterpret_cast<const std::complex<double>*>(B), ldb,
            b, reinterpret_cast<std::complex<double>*>(C), ldc);
    }
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasZgemm_v2")
}

cublasStatus_t cublasSgemmBatched(
    cublasHandle_t handle, int transa, int transb,
    int m, int n, int k,
    const float* alpha, const float* const Aarray[], int lda,
    const float* const Barray[], int ldb,
    const float* beta, float* const Carray[], int ldc,
    int batchCount)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || !beta) return CUBLAS_STATUS_INVALID_VALUE;
    if (m <= 0 || n <= 0 || batchCount <= 0) return CUBLAS_STATUS_SUCCESS;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    float a = read_scalar<float>(*q, alpha, handle->pointer_mode);
    float b = read_scalar<float>(*q, beta, handle->pointer_mode);
    dispatch_group_gemm_batch<float, float, float, float>(
        *q, transa, transb, m, n, k, a,
        reinterpret_cast<const void* const*>(Aarray), lda,
        reinterpret_cast<const void* const*>(Barray), ldb,
        b, reinterpret_cast<void* const*>(Carray), ldc, batchCount);
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasSgemmBatched")
}

cublasStatus_t cublasHgemmBatched(
    cublasHandle_t handle, int transa, int transb,
    int m, int n, int k,
    const sycl::half* alpha, const sycl::half* const Aarray[], int lda,
    const sycl::half* const Barray[], int ldb,
    const sycl::half* beta, sycl::half* const Carray[], int ldc,
    int batchCount)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || !beta) return CUBLAS_STATUS_INVALID_VALUE;
    if (m <= 0 || n <= 0 || batchCount <= 0) return CUBLAS_STATUS_SUCCESS;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    sycl::half a = read_scalar<sycl::half>(*q, alpha, handle->pointer_mode);
    sycl::half b = read_scalar<sycl::half>(*q, beta, handle->pointer_mode);
    dispatch_group_gemm_batch<sycl::half, sycl::half, sycl::half, sycl::half>(
        *q, transa, transb, m, n, k, a,
        reinterpret_cast<const void* const*>(Aarray), lda,
        reinterpret_cast<const void* const*>(Barray), ldb,
        b, reinterpret_cast<void* const*>(Carray), ldc, batchCount);
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasHgemmBatched")
}

cublasStatus_t cublasSgemmStridedBatched(
    cublasHandle_t handle, int transa, int transb,
    int m, int n, int k,
    const float* alpha, const float* A, int lda, long long strideA,
    const float* B, int ldb, long long strideB,
    const float* beta, float* C, int ldc, long long strideC,
    int batchCount)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || !beta) return CUBLAS_STATUS_INVALID_VALUE;
    if (m < 0 || n < 0 || k < 0 || batchCount < 0) return CUBLAS_STATUS_INVALID_VALUE;
    if (!is_valid_op(transa) || !is_valid_op(transb)) return CUBLAS_STATUS_INVALID_VALUE;
    if (m == 0 || n == 0 || batchCount == 0) return CUBLAS_STATUS_SUCCESS;
    if (stream_is_capturing(handle->stream)) {
        auto op = std::make_unique<CapturedGemmOp>();
        op->kind = CapturedGemmKind::GemmStridedBatchedEx;
        op->device_index = current_device_index();
        op->pointer_mode = handle->pointer_mode;
        op->transa = transa; op->transb = transb;
        op->m = m; op->n = n; op->k = k;
        save_scalar_param(handle->pointer_mode, alpha, sizeof(float), op->alpha_val, op->alpha_dev);
        save_scalar_param(handle->pointer_mode, beta,  sizeof(float), op->beta_val,  op->beta_dev);
        op->A = A; op->Atype = CUDA_R_32F; op->lda = lda; op->strideA = strideA;
        op->B = B; op->Btype = CUDA_R_32F; op->ldb = ldb; op->strideB = strideB;
        op->C = C; op->Ctype = CUDA_R_32F; op->ldc = ldc; op->strideC = strideC;
        op->batchCount = batchCount;
        op->computeType = CUBLAS_COMPUTE_32F;
        if (try_capture_gemm(handle->stream, std::move(op))) return CUBLAS_STATUS_SUCCESS;
    }
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    return dispatch_gemm_strided_batched_ex(
        *q, handle->pointer_mode, transa, transb, m, n, k,
        alpha, A, CUDA_R_32F, lda, strideA,
        B, CUDA_R_32F, ldb, strideB,
        beta, C, CUDA_R_32F, ldc, strideC,
        batchCount, CUBLAS_COMPUTE_32F);
    CUBLAS_CATCH("cublasSgemmStridedBatched")
}

cublasStatus_t cublasHgemmStridedBatched(
    cublasHandle_t handle, int transa, int transb,
    int m, int n, int k,
    const sycl::half* alpha, const sycl::half* A, int lda, long long strideA,
    const sycl::half* B, int ldb, long long strideB,
    const sycl::half* beta, sycl::half* C, int ldc, long long strideC,
    int batchCount)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || !beta) return CUBLAS_STATUS_INVALID_VALUE;
    if (m < 0 || n < 0 || k < 0 || batchCount < 0) return CUBLAS_STATUS_INVALID_VALUE;
    if (!is_valid_op(transa) || !is_valid_op(transb)) return CUBLAS_STATUS_INVALID_VALUE;
    if (m == 0 || n == 0 || batchCount == 0) return CUBLAS_STATUS_SUCCESS;
    if (stream_is_capturing(handle->stream)) {
        auto op = std::make_unique<CapturedGemmOp>();
        op->kind = CapturedGemmKind::GemmStridedBatchedEx;
        op->device_index = current_device_index();
        op->pointer_mode = handle->pointer_mode;
        op->transa = transa; op->transb = transb;
        op->m = m; op->n = n; op->k = k;
        save_scalar_param(handle->pointer_mode, alpha, sizeof(sycl::half), op->alpha_val, op->alpha_dev);
        save_scalar_param(handle->pointer_mode, beta,  sizeof(sycl::half), op->beta_val,  op->beta_dev);
        op->A = A; op->Atype = CUDA_R_16F; op->lda = lda; op->strideA = strideA;
        op->B = B; op->Btype = CUDA_R_16F; op->ldb = ldb; op->strideB = strideB;
        op->C = C; op->Ctype = CUDA_R_16F; op->ldc = ldc; op->strideC = strideC;
        op->batchCount = batchCount;
        op->computeType = CUBLAS_COMPUTE_16F;
        if (try_capture_gemm(handle->stream, std::move(op))) return CUBLAS_STATUS_SUCCESS;
    }
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    return dispatch_gemm_strided_batched_ex(
        *q, handle->pointer_mode, transa, transb, m, n, k,
        alpha, A, CUDA_R_16F, lda, strideA,
        B, CUDA_R_16F, ldb, strideB,
        beta, C, CUDA_R_16F, ldc, strideC,
        batchCount, CUBLAS_COMPUTE_16F);
    CUBLAS_CATCH("cublasHgemmStridedBatched")
}

cublasStatus_t cublasGemmBatchedEx(
    cublasHandle_t handle, int transa, int transb,
    int m, int n, int k,
    const void* alpha, const void* const Aarray[], int Atype, int lda,
    const void* const Barray[], int Btype, int ldb,
    const void* beta, void* const Carray[], int Ctype, int ldc,
    int batchCount, int computeType, int /*algo*/)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || !beta) return CUBLAS_STATUS_INVALID_VALUE;
    if (m <= 0 || n <= 0 || batchCount <= 0) return CUBLAS_STATUS_SUCCESS;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;

    int scale_dt = is_effective_compute_fp16(computeType) ? CUDA_R_16F
                 : is_effective_compute_fp64(computeType) ? CUDA_R_64F
                 : is_effective_compute_int32(computeType) ? CUDA_R_32I
                 : CUDA_R_32F;
    float af = read_scalar_as_f32(*q, alpha, scale_dt, handle->pointer_mode);
    float bf = read_scalar_as_f32(*q, beta, scale_dt, handle->pointer_mode);

    if (Atype == CUDA_R_32F && Btype == CUDA_R_32F && Ctype == CUDA_R_32F) {
        dispatch_group_gemm_batch<float, float, float, float>(*q, transa, transb, m, n, k, af, Aarray, lda, Barray, ldb, bf, Carray, ldc, batchCount);
        return CUBLAS_STATUS_SUCCESS;
    }
    if (Atype == CUDA_R_16F && Btype == CUDA_R_16F && Ctype == CUDA_R_16F) {
        dispatch_group_gemm_batch<sycl::half, sycl::half, sycl::half, sycl::half>(*q, transa, transb, m, n, k, static_cast<sycl::half>(af), Aarray, lda, Barray, ldb, static_cast<sycl::half>(bf), Carray, ldc, batchCount);
        return CUBLAS_STATUS_SUCCESS;
    }
    if (Atype == CUDA_R_16F && Btype == CUDA_R_16F && Ctype == CUDA_R_32F) {
        dispatch_group_gemm_batch<sycl::half, sycl::half, float, float>(*q, transa, transb, m, n, k, af, Aarray, lda, Barray, ldb, bf, Carray, ldc, batchCount);
        return CUBLAS_STATUS_SUCCESS;
    }
    if (Atype == CUDA_R_16BF && Btype == CUDA_R_16BF && Ctype == CUDA_R_16BF) {
        dispatch_group_gemm_batch<oneapi::mkl::bfloat16, oneapi::mkl::bfloat16, oneapi::mkl::bfloat16, float>(*q, transa, transb, m, n, k, af, Aarray, lda, Barray, ldb, bf, Carray, ldc, batchCount);
        return CUBLAS_STATUS_SUCCESS;
    }
    if (Atype == CUDA_R_16BF && Btype == CUDA_R_16BF && Ctype == CUDA_R_32F) {
        dispatch_group_gemm_batch<oneapi::mkl::bfloat16, oneapi::mkl::bfloat16, float, float>(*q, transa, transb, m, n, k, af, Aarray, lda, Barray, ldb, bf, Carray, ldc, batchCount);
        return CUBLAS_STATUS_SUCCESS;
    }
    if (Atype == CUDA_R_8I && Btype == CUDA_R_8I && Ctype == CUDA_R_32I) {
        dispatch_group_gemm_batch<int8_t, int8_t, int32_t, float>(*q, transa, transb, m, n, k, af, Aarray, lda, Barray, ldb, bf, Carray, ldc, batchCount);
        return CUBLAS_STATUS_SUCCESS;
    }
    if (Atype == CUDA_R_8I && Btype == CUDA_R_8I && Ctype == CUDA_R_32F) {
        dispatch_group_gemm_batch<int8_t, int8_t, float, float>(*q, transa, transb, m, n, k, af, Aarray, lda, Barray, ldb, bf, Carray, ldc, batchCount);
        return CUBLAS_STATUS_SUCCESS;
    }

    /* General fallback loop */
    auto hA = read_ptr_array<const void>(*q, Aarray, batchCount);
    auto hB = read_ptr_array<const void>(*q, Barray, batchCount);
    auto hC = read_ptr_array<void>(*q, Carray, batchCount);
    for (int i = 0; i < batchCount; ++i) {
        cublasStatus_t st = dispatch_gemm_ex(*q, handle->pointer_mode, transa, transb, m, n, k,
                                             alpha, hA[i], Atype, lda, hB[i], Btype, ldb,
                                             beta, hC[i], Ctype, ldc, computeType);
        if (st != CUBLAS_STATUS_SUCCESS) return st;
    }
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasGemmBatchedEx")
}

cublasStatus_t cublasGemmStridedBatchedEx(
    cublasHandle_t handle, int transa, int transb,
    int m, int n, int k,
    const void* alpha, const void* A, int Atype, int lda, long long strideA,
    const void* B, int Btype, int ldb, long long strideB,
    const void* beta, void* C, int Ctype, int ldc, long long strideC,
    int batchCount, int computeType, int /*algo*/)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || !beta) return CUBLAS_STATUS_INVALID_VALUE;
    if (m < 0 || n < 0 || k < 0 || batchCount < 0) return CUBLAS_STATUS_INVALID_VALUE;
    if (!is_valid_op(transa) || !is_valid_op(transb)) return CUBLAS_STATUS_INVALID_VALUE;
    if (m == 0 || n == 0 || batchCount == 0) return CUBLAS_STATUS_SUCCESS;
    if (stream_is_capturing(handle->stream)) {
        auto op = std::make_unique<CapturedGemmOp>();
        op->kind = CapturedGemmKind::GemmStridedBatchedEx;
        op->device_index = current_device_index();
        op->pointer_mode = handle->pointer_mode;
        op->transa = transa; op->transb = transb;
        op->m = m; op->n = n; op->k = k;
        size_t ssz = scale_scalar_bytes_for_gemm(computeType, Atype);
        save_scalar_param(handle->pointer_mode, alpha, ssz, op->alpha_val, op->alpha_dev);
        save_scalar_param(handle->pointer_mode, beta,  ssz, op->beta_val,  op->beta_dev);
        op->A = A; op->Atype = Atype; op->lda = lda; op->strideA = strideA;
        op->B = B; op->Btype = Btype; op->ldb = ldb; op->strideB = strideB;
        op->C = C; op->Ctype = Ctype; op->ldc = ldc; op->strideC = strideC;
        op->batchCount = batchCount;
        op->computeType = computeType;
        if (try_capture_gemm(handle->stream, std::move(op))) return CUBLAS_STATUS_SUCCESS;
    }
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    return dispatch_gemm_strided_batched_ex(
        *q, handle->pointer_mode, transa, transb, m, n, k,
        alpha, A, Atype, lda, strideA,
        B, Btype, ldb, strideB,
        beta, C, Ctype, ldc, strideC,
        batchCount, computeType);
    CUBLAS_CATCH("cublasGemmStridedBatchedEx")
}

cublasStatus_t cublasGemmEx(
    cublasHandle_t handle, int transa, int transb,
    int m, int n, int k,
    const void* alpha, const void* A, int Atype, int lda,
    const void* B, int Btype, int ldb,
    const void* beta, void* C, int Ctype, int ldc,
    int computeType, int /*algo*/)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || !beta) return CUBLAS_STATUS_INVALID_VALUE;
    if (m < 0 || n < 0 || k < 0) return CUBLAS_STATUS_INVALID_VALUE;
    if (!is_valid_op(transa) || !is_valid_op(transb)) return CUBLAS_STATUS_INVALID_VALUE;
    if (m == 0 || n == 0) return CUBLAS_STATUS_SUCCESS;
    if (stream_is_capturing(handle->stream)) {
        auto op = std::make_unique<CapturedGemmOp>();
        op->kind = CapturedGemmKind::GemmEx;
        op->device_index = current_device_index();
        op->pointer_mode = handle->pointer_mode;
        op->transa = transa; op->transb = transb;
        op->m = m; op->n = n; op->k = k;
        size_t ssz = scale_scalar_bytes_for_gemm(computeType, Atype);
        save_scalar_param(handle->pointer_mode, alpha, ssz, op->alpha_val, op->alpha_dev);
        save_scalar_param(handle->pointer_mode, beta,  ssz, op->beta_val,  op->beta_dev);
        op->A = A; op->Atype = Atype; op->lda = lda;
        op->B = B; op->Btype = Btype; op->ldb = ldb;
        op->C = C; op->Ctype = Ctype; op->ldc = ldc;
        op->computeType = computeType;
        if (try_capture_gemm(handle->stream, std::move(op))) return CUBLAS_STATUS_SUCCESS;
    }
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    return dispatch_gemm_ex(
        *q, handle->pointer_mode, transa, transb, m, n, k,
        alpha, A, Atype, lda, B, Btype, ldb, beta, C, Ctype, ldc, computeType);
    CUBLAS_CATCH("cublasGemmEx")
}

cublasStatus_t cublasStrsmBatched(
    cublasHandle_t handle,
    int side, int uplo, int trans, int diag,
    int m, int n,
    const float* alpha,
    const float* const A[], int lda,
    float* const B[], int ldb,
    int batchCount)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || !A || !B) return CUBLAS_STATUS_INVALID_VALUE;
    if (m < 0 || n < 0 || batchCount < 0) return CUBLAS_STATUS_INVALID_VALUE;
    if ((side != 0 && side != 1) || (uplo != 0 && uplo != 1) ||
        !is_valid_op(trans) || (diag != 0 && diag != 1)) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (m == 0 || n == 0 || batchCount == 0) return CUBLAS_STATUS_SUCCESS;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;

    float al = read_scalar<float>(*q, alpha, handle->pointer_mode);
    auto hA = read_ptr_array<const float>(*q, A, batchCount);
    auto hB = read_ptr_array<float>(*q, B, batchCount);

    auto sd = (side == 0) ? oneapi::mkl::side::left : oneapi::mkl::side::right;
    auto ul = (uplo == 0) ? oneapi::mkl::uplo::lower : oneapi::mkl::uplo::upper;
    auto tr = to_mkl_trans(trans);
    auto dg = (diag == 0) ? oneapi::mkl::diag::nonunit : oneapi::mkl::diag::unit;
    for (int i = 0; i < batchCount; ++i) {
        oneapi::mkl::blas::column_major::trsm(
            *q, sd, ul, tr, dg, m, n, al, hA[i], lda, hB[i], ldb);
    }
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasStrsmBatched")
}

/* =========================================================================
 * Level 2 & Level 1 & BLAS-like
 * ========================================================================= */
cublasStatus_t cublasSgemv_v2(
    cublasHandle_t handle, int trans,
    int m, int n, const float* alpha, const float* A, int lda,
    const float* x, int incx, const float* beta, float* y, int incy)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || !beta) return CUBLAS_STATUS_INVALID_VALUE;
    if (m < 0 || n < 0 || !is_valid_op(trans)) return CUBLAS_STATUS_INVALID_VALUE;
    if (m == 0 || n == 0) return CUBLAS_STATUS_SUCCESS;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    float a = read_scalar<float>(*q, alpha, handle->pointer_mode);
    float b = read_scalar<float>(*q, beta, handle->pointer_mode);
    oneapi::mkl::blas::column_major::gemv(
        *q, to_mkl_trans(trans), m, n, a, A, lda, x, incx, b, y, incy);
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasSgemv_v2")
}

cublasStatus_t cublasSaxpy_v2(
    cublasHandle_t handle, int n, const float* alpha,
    const float* x, int incx, float* y, int incy)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha) return CUBLAS_STATUS_INVALID_VALUE;
    if (n <= 0) return CUBLAS_STATUS_SUCCESS;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    float a = read_scalar<float>(*q, alpha, handle->pointer_mode);
    oneapi::mkl::blas::column_major::axpy(*q, n, a, x, incx, y, incy);
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasSaxpy_v2")
}

cublasStatus_t cublasScopy_v2(
    cublasHandle_t handle, int n, const float* x, int incx, float* y, int incy)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (n <= 0) return CUBLAS_STATUS_SUCCESS;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    oneapi::mkl::blas::column_major::copy(*q, n, x, incx, y, incy);
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasScopy_v2")
}

cublasStatus_t cublasSscal_v2(
    cublasHandle_t handle, int n, const float* alpha, float* x, int incx)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha) return CUBLAS_STATUS_INVALID_VALUE;
    if (n <= 0) return CUBLAS_STATUS_SUCCESS;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    float a = read_scalar<float>(*q, alpha, handle->pointer_mode);
    oneapi::mkl::blas::column_major::scal(*q, n, a, x, incx);
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasSscal_v2")
}

cublasStatus_t cublasSdot_v2(
    cublasHandle_t handle, int n,
    const float* x, int incx, const float* y, int incy, float* result)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!result) return CUBLAS_STATUS_INVALID_VALUE;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (n <= 0) {
        write_result_scalar<float>(*q, result, 0.0f);
        return CUBLAS_STATUS_SUCCESS;
    }
    return run_scalar_result_op<float>(*q, handle->pointer_mode, result, [&](float* res) {
        return oneapi::mkl::blas::column_major::dot(*q, n, x, incx, y, incy, res);
    });
    CUBLAS_CATCH("cublasSdot_v2")
}

cublasStatus_t cublasSnrm2_v2(
    cublasHandle_t handle, int n, const float* x, int incx, float* result)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!result) return CUBLAS_STATUS_INVALID_VALUE;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (n <= 0 || incx <= 0) {
        write_result_scalar<float>(*q, result, 0.0f);
        return CUBLAS_STATUS_SUCCESS;
    }
    return run_scalar_result_op<float>(*q, handle->pointer_mode, result, [&](float* res) {
        return oneapi::mkl::blas::column_major::nrm2(*q, n, x, incx, res);
    });
    CUBLAS_CATCH("cublasSnrm2_v2")
}

cublasStatus_t cublasSasum_v2(
    cublasHandle_t handle, int n, const float* x, int incx, float* result)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!result) return CUBLAS_STATUS_INVALID_VALUE;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (n <= 0 || incx <= 0) {
        write_result_scalar<float>(*q, result, 0.0f);
        return CUBLAS_STATUS_SUCCESS;
    }
    return run_scalar_result_op<float>(*q, handle->pointer_mode, result, [&](float* res) {
        return oneapi::mkl::blas::column_major::asum(*q, n, x, incx, res);
    });
    CUBLAS_CATCH("cublasSasum_v2")
}

cublasStatus_t cublasIsamax_v2(
    cublasHandle_t handle, int n, const float* x, int incx, int* result)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!result) return CUBLAS_STATUS_INVALID_VALUE;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (n <= 0 || incx <= 0) {
        write_result_scalar<int>(*q, result, 0);
        return CUBLAS_STATUS_SUCCESS;
    }
    return run_scalar_result_op<std::int32_t>(*q, handle->pointer_mode, result, [&](std::int32_t* res) {
        return oneapi::mkl::blas::column_major::iamax(
            *q, n, x, incx, res, oneapi::mkl::index_base::one);
    });
    CUBLAS_CATCH("cublasIsamax_v2")
}

cublasStatus_t cublasSgeam(
    cublasHandle_t handle, int transa, int transb,
    int m, int n,
    const float* alpha, const float* A, int lda,
    const float* beta, const float* B, int ldb,
    float* C, int ldc)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || !beta || !C) return CUBLAS_STATUS_INVALID_VALUE;
    if (m < 0 || n < 0 || !is_valid_op(transa) || !is_valid_op(transb))
        return CUBLAS_STATUS_INVALID_VALUE;
    if (m == 0 || n == 0) return CUBLAS_STATUS_SUCCESS;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    float a = read_scalar<float>(*q, alpha, handle->pointer_mode);
    float b = read_scalar<float>(*q, beta, handle->pointer_mode);

    if (a == 0.0f && b == 0.0f) {
        scale_matrix_kernel(*q, C, m, n, ldc, false, 0.0f);
        return CUBLAS_STATUS_SUCCESS;
    }
    if (a != 0.0f && b != 0.0f && A && B) {
        oneapi::mkl::blas::column_major::omatadd(
            *q, to_mkl_trans(transa), to_mkl_trans(transb),
            m, n, a, A, lda, b, B, ldb, C, ldc);
        return CUBLAS_STATUS_SUCCESS;
    }
    bool ta = (transa != CUBLAS_OP_N);
    bool tb = (transb != CUBLAS_OP_N);
    q->parallel_for(sycl::range<2>(static_cast<size_t>(n), static_cast<size_t>(m)),
                    [=](sycl::id<2> idx) {
                        int64_t j = idx[0], i = idx[1];
                        float val = 0.0f;
                        if (a != 0.0f && A) {
                            val += a * (ta ? A[i * lda + j] : A[j * lda + i]);
                        }
                        if (b != 0.0f && B) {
                            val += b * (tb ? B[i * ldb + j] : B[j * ldb + i]);
                        }
                        C[j * ldc + i] = val;
                    });
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasSgeam")
}

cublasStatus_t cublasHgeam(
    cublasHandle_t handle, int transa, int transb,
    int m, int n,
    const sycl::half* alpha, const sycl::half* A, int lda,
    const sycl::half* beta, const sycl::half* B, int ldb,
    sycl::half* C, int ldc)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || !beta || !C) return CUBLAS_STATUS_INVALID_VALUE;
    if (m < 0 || n < 0 || !is_valid_op(transa) || !is_valid_op(transb))
        return CUBLAS_STATUS_INVALID_VALUE;
    if (m == 0 || n == 0) return CUBLAS_STATUS_SUCCESS;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    float a = static_cast<float>(read_scalar<sycl::half>(*q, alpha, handle->pointer_mode));
    float b = static_cast<float>(read_scalar<sycl::half>(*q, beta, handle->pointer_mode));

    if (a == 0.0f && b == 0.0f) {
        scale_matrix_kernel(*q, C, m, n, ldc, false, 0.0f);
        return CUBLAS_STATUS_SUCCESS;
    }
    bool ta = (transa != CUBLAS_OP_N);
    bool tb = (transb != CUBLAS_OP_N);
    q->parallel_for(sycl::range<2>(static_cast<size_t>(n), static_cast<size_t>(m)),
                    [=](sycl::id<2> idx) {
                        int64_t j = idx[0], i = idx[1];
                        float val = 0.0f;
                        if (a != 0.0f && A) {
                            val += a * static_cast<float>(ta ? A[i * lda + j] : A[j * lda + i]);
                        }
                        if (b != 0.0f && B) {
                            val += b * static_cast<float>(tb ? B[i * ldb + j] : B[j * ldb + i]);
                        }
                        C[j * ldc + i] = static_cast<sycl::half>(val);
                    });
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasHgeam")
}

/* =========================================================================
 * Async Vector / Matrix Helpers
 * ========================================================================= */
cublasStatus_t cublasSetVectorAsync(
    int n, int elemSize, const void* x, int incx, void* y, int incy, void* stream)
{
    CUBLAS_TRY
    if (n < 0 || elemSize <= 0 || incx == 0 || incy == 0) return CUBLAS_STATUS_INVALID_VALUE;
    if (n == 0) return CUBLAS_STATUS_SUCCESS;
    if (!x || !y) return CUBLAS_STATUS_INVALID_VALUE;
    sycl::queue* q = get_sycl_queue_for_stream(stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    strided_copy_bytes<uint8_t>(*q, n, elemSize, x, incx, y, incy);
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasSetVectorAsync")
}

cublasStatus_t cublasGetVectorAsync(
    int n, int elemSize, const void* x, int incx, void* y, int incy, void* stream)
{
    CUBLAS_TRY
    if (n < 0 || elemSize <= 0 || incx == 0 || incy == 0) return CUBLAS_STATUS_INVALID_VALUE;
    if (n == 0) return CUBLAS_STATUS_SUCCESS;
    if (!x || !y) return CUBLAS_STATUS_INVALID_VALUE;
    sycl::queue* q = get_sycl_queue_for_stream(stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    strided_copy_bytes<uint8_t>(*q, n, elemSize, x, incx, y, incy);
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasGetVectorAsync")
}

cublasStatus_t cublasSetMatrixAsync(
    int rows, int cols, int elemSize, const void* A, int lda, void* B, int ldb, void* stream)
{
    CUBLAS_TRY
    if (rows < 0 || cols < 0 || elemSize <= 0 || lda < std::max(1, rows) || ldb < std::max(1, rows))
        return CUBLAS_STATUS_INVALID_VALUE;
    if (rows == 0 || cols == 0) return CUBLAS_STATUS_SUCCESS;
    if (!A || !B) return CUBLAS_STATUS_INVALID_VALUE;
    sycl::queue* q = get_sycl_queue_for_stream(stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    size_t col_bytes = static_cast<size_t>(rows) * elemSize;
    if (lda == rows && ldb == rows) {
        q->memcpy(B, A, col_bytes * static_cast<size_t>(cols));
    } else {
        for (int j = 0; j < cols; ++j) {
            q->memcpy(static_cast<uint8_t*>(B) + static_cast<size_t>(j) * ldb * elemSize,
                      static_cast<const uint8_t*>(A) + static_cast<size_t>(j) * lda * elemSize,
                      col_bytes);
        }
    }
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasSetMatrixAsync")
}

cublasStatus_t cublasGetMatrixAsync(
    int rows, int cols, int elemSize, const void* A, int lda, void* B, int ldb, void* stream)
{
    return cublasSetMatrixAsync(rows, cols, elemSize, A, lda, B, ldb, stream);
}

/* =========================================================================
 * Additional Level 1 BLAS (D / C / Z / Ex)
 * ========================================================================= */
cublasStatus_t cublasDcopy_v2(
    cublasHandle_t handle, int n, const double* x, int incx, double* y, int incy)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (n <= 0) return CUBLAS_STATUS_SUCCESS;
    if (!x || !y) return CUBLAS_STATUS_INVALID_VALUE;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    strided_copy_bytes<uint64_t>(*q, n, sizeof(double), x, incx, y, incy);
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasDcopy_v2")
}

cublasStatus_t cublasCcopy_v2(
    cublasHandle_t handle, int n, const void* x, int incx, void* y, int incy)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (n <= 0) return CUBLAS_STATUS_SUCCESS;
    if (!x || !y) return CUBLAS_STATUS_INVALID_VALUE;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    oneapi::mkl::blas::column_major::copy(
        *q, n, static_cast<const std::complex<float>*>(x), incx,
        static_cast<std::complex<float>*>(y), incy);
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasCcopy_v2")
}

cublasStatus_t cublasZcopy_v2(
    cublasHandle_t handle, int n, const void* x, int incx, void* y, int incy)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (n <= 0) return CUBLAS_STATUS_SUCCESS;
    if (!x || !y) return CUBLAS_STATUS_INVALID_VALUE;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    strided_copy_bytes<uint8_t>(*q, n, sizeof(std::complex<double>), x, incx, y, incy);
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasZcopy_v2")
}

cublasStatus_t cublasDscal_v2(
    cublasHandle_t handle, int n, const double* alpha, double* x, int incx)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha) return CUBLAS_STATUS_INVALID_VALUE;
    if (n <= 0 || incx <= 0) return CUBLAS_STATUS_SUCCESS;
    if (!x) return CUBLAS_STATUS_INVALID_VALUE;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    double a = read_scalar<double>(*q, alpha, handle->pointer_mode);
    if (device_has_fp64()) {
        oneapi::mkl::blas::column_major::scal(*q, n, a, x, incx);
    } else {
        auto hx = fetch_vec<double>(*q, x, n, incx);
        for (int i = 0; i < n; ++i) hx[static_cast<size_t>(i)] *= a;
        store_vec<double>(*q, x, n, incx, hx);
    }
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasDscal_v2")
}

cublasStatus_t cublasCsscal_v2(
    cublasHandle_t handle, int n, const float* alpha, void* x, int incx)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha) return CUBLAS_STATUS_INVALID_VALUE;
    if (n <= 0 || incx <= 0) return CUBLAS_STATUS_SUCCESS;
    if (!x) return CUBLAS_STATUS_INVALID_VALUE;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    float a = read_scalar<float>(*q, alpha, handle->pointer_mode);
    oneapi::mkl::blas::column_major::scal(*q, n, a, static_cast<std::complex<float>*>(x), incx);
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasCsscal_v2")
}

cublasStatus_t cublasZdscal_v2(
    cublasHandle_t handle, int n, const double* alpha, void* x, int incx)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha) return CUBLAS_STATUS_INVALID_VALUE;
    if (n <= 0 || incx <= 0) return CUBLAS_STATUS_SUCCESS;
    if (!x) return CUBLAS_STATUS_INVALID_VALUE;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    double a = read_scalar<double>(*q, alpha, handle->pointer_mode);
    auto* zx = static_cast<std::complex<double>*>(x);
    if (device_has_fp64()) {
        oneapi::mkl::blas::column_major::scal(*q, n, a, zx, incx);
    } else {
        auto hx = fetch_vec<std::complex<double>>(*q, zx, n, incx);
        for (int i = 0; i < n; ++i) hx[static_cast<size_t>(i)] *= a;
        store_vec<std::complex<double>>(*q, zx, n, incx, hx);
    }
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasZdscal_v2")
}

cublasStatus_t cublasDdot_v2(
    cublasHandle_t handle, int n, const double* x, int incx, const double* y, int incy, double* result)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!result) return CUBLAS_STATUS_INVALID_VALUE;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (n <= 0) {
        write_result_scalar<double>(*q, result, 0.0);
        return CUBLAS_STATUS_SUCCESS;
    }
    if (device_has_fp64()) {
        return run_scalar_result_op<double>(*q, handle->pointer_mode, result, [&](double* res) {
            return oneapi::mkl::blas::column_major::dot(*q, n, x, incx, y, incy, res);
        });
    }
    auto hx = fetch_vec<double>(*q, x, n, incx);
    auto hy = fetch_vec<double>(*q, y, n, incy);
    double acc = 0.0;
    for (int i = 0; i < n; ++i) acc += hx[static_cast<size_t>(i)] * hy[static_cast<size_t>(i)];
    write_result_scalar<double>(*q, result, acc);
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasDdot_v2")
}

cublasStatus_t cublasCdotu_v2(
    cublasHandle_t handle, int n, const void* x, int incx, const void* y, int incy, void* result)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!result) return CUBLAS_STATUS_INVALID_VALUE;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    auto* r = static_cast<std::complex<float>*>(result);
    if (n <= 0) {
        write_result_scalar<std::complex<float>>(*q, r, {0.0f, 0.0f});
        return CUBLAS_STATUS_SUCCESS;
    }
    return run_scalar_result_op<std::complex<float>>(*q, handle->pointer_mode, r, [&](std::complex<float>* res) {
        return oneapi::mkl::blas::column_major::dotu(
            *q, n, static_cast<const std::complex<float>*>(x), incx,
            static_cast<const std::complex<float>*>(y), incy, res);
    });
    CUBLAS_CATCH("cublasCdotu_v2")
}

cublasStatus_t cublasCdotc_v2(
    cublasHandle_t handle, int n, const void* x, int incx, const void* y, int incy, void* result)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!result) return CUBLAS_STATUS_INVALID_VALUE;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    auto* r = static_cast<std::complex<float>*>(result);
    if (n <= 0) {
        write_result_scalar<std::complex<float>>(*q, r, {0.0f, 0.0f});
        return CUBLAS_STATUS_SUCCESS;
    }
    return run_scalar_result_op<std::complex<float>>(*q, handle->pointer_mode, r, [&](std::complex<float>* res) {
        return oneapi::mkl::blas::column_major::dotc(
            *q, n, static_cast<const std::complex<float>*>(x), incx,
            static_cast<const std::complex<float>*>(y), incy, res);
    });
    CUBLAS_CATCH("cublasCdotc_v2")
}

cublasStatus_t cublasZdotu_v2(
    cublasHandle_t handle, int n, const void* x, int incx, const void* y, int incy, void* result)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!result) return CUBLAS_STATUS_INVALID_VALUE;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    auto* r = static_cast<std::complex<double>*>(result);
    if (n <= 0) {
        write_result_scalar<std::complex<double>>(*q, r, {0.0, 0.0});
        return CUBLAS_STATUS_SUCCESS;
    }
    if (device_has_fp64()) {
        return run_scalar_result_op<std::complex<double>>(*q, handle->pointer_mode, r, [&](std::complex<double>* res) {
            return oneapi::mkl::blas::column_major::dotu(
                *q, n, static_cast<const std::complex<double>*>(x), incx,
                static_cast<const std::complex<double>*>(y), incy, res);
        });
    }
    auto hx = fetch_vec<std::complex<double>>(*q, static_cast<const std::complex<double>*>(x), n, incx);
    auto hy = fetch_vec<std::complex<double>>(*q, static_cast<const std::complex<double>*>(y), n, incy);
    std::complex<double> acc(0.0, 0.0);
    for (int i = 0; i < n; ++i) acc += hx[static_cast<size_t>(i)] * hy[static_cast<size_t>(i)];
    write_result_scalar<std::complex<double>>(*q, r, acc);
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasZdotu_v2")
}

cublasStatus_t cublasZdotc_v2(
    cublasHandle_t handle, int n, const void* x, int incx, const void* y, int incy, void* result)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!result) return CUBLAS_STATUS_INVALID_VALUE;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    auto* r = static_cast<std::complex<double>*>(result);
    if (n <= 0) {
        write_result_scalar<std::complex<double>>(*q, r, {0.0, 0.0});
        return CUBLAS_STATUS_SUCCESS;
    }
    if (device_has_fp64()) {
        return run_scalar_result_op<std::complex<double>>(*q, handle->pointer_mode, r, [&](std::complex<double>* res) {
            return oneapi::mkl::blas::column_major::dotc(
                *q, n, static_cast<const std::complex<double>*>(x), incx,
                static_cast<const std::complex<double>*>(y), incy, res);
        });
    }
    auto hx = fetch_vec<std::complex<double>>(*q, static_cast<const std::complex<double>*>(x), n, incx);
    auto hy = fetch_vec<std::complex<double>>(*q, static_cast<const std::complex<double>*>(y), n, incy);
    std::complex<double> acc(0.0, 0.0);
    for (int i = 0; i < n; ++i) acc += std::conj(hx[static_cast<size_t>(i)]) * hy[static_cast<size_t>(i)];
    write_result_scalar<std::complex<double>>(*q, r, acc);
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasZdotc_v2")
}

cublasStatus_t cublasDotEx(
    cublasHandle_t handle, int n,
    const void* x, int xType, int incx,
    const void* y, int yType, int incy,
    void* result, int resultType, int executionType)
{
    (void)executionType;
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!result) return CUBLAS_STATUS_INVALID_VALUE;
    if (xType == CUDA_R_32F && yType == CUDA_R_32F && resultType == CUDA_R_32F) {
        return cublasSdot_v2(handle, n, static_cast<const float*>(x), incx,
                             static_cast<const float*>(y), incy, static_cast<float*>(result));
    }
    if (xType == CUDA_R_64F && yType == CUDA_R_64F && resultType == CUDA_R_64F) {
        return cublasDdot_v2(handle, n, static_cast<const double*>(x), incx,
                             static_cast<const double*>(y), incy, static_cast<double*>(result));
    }
    if (xType == CUDA_C_32F && yType == CUDA_C_32F && resultType == CUDA_C_32F) {
        return cublasCdotu_v2(handle, n, x, incx, y, incy, result);
    }
    if (xType == CUDA_C_64F && yType == CUDA_C_64F && resultType == CUDA_C_64F) {
        return cublasZdotu_v2(handle, n, x, incx, y, incy, result);
    }
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    size_t rsz = cuda_data_type_size(resultType);
    if (rsz == 0) return CUBLAS_STATUS_NOT_SUPPORTED;
    if (n <= 0) {
        alignas(16) uint8_t zero[16]{};
        a770_ptr_info_t info{};
        if (a770_query_pointer(result, &info) == 0 && info.kind == A770_MEM_DEVICE) {
            q->memcpy(result, zero, rsz).wait();
        } else {
            std::memcpy(result, zero, rsz);
        }
        return CUBLAS_STATUS_SUCCESS;
    }
    size_t xsz = cuda_data_type_size(xType);
    size_t ysz = cuda_data_type_size(yType);
    if (xsz == 0 || ysz == 0) return CUBLAS_STATUS_NOT_SUPPORTED;
    int64_t sx = std::abs(incx), sy = std::abs(incy);
    size_t xspan = (static_cast<size_t>(n - 1) * sx + 1) * xsz;
    size_t yspan = (static_cast<size_t>(n - 1) * sy + 1) * ysz;
    std::vector<uint8_t> hx(xspan), hy(yspan);
    q->memcpy(hx.data(), x, xspan);
    q->memcpy(hy.data(), y, yspan);
    q->wait();
    double acc = 0.0;
    for (int i = 0; i < n; ++i) {
        size_t ix = (incx > 0 ? static_cast<size_t>(i) : static_cast<size_t>(n - 1 - i)) * sx;
        size_t iy = (incy > 0 ? static_cast<size_t>(i) : static_cast<size_t>(n - 1 - i)) * sy;
        acc += read_elem_as_double<uint8_t>(hx.data(), ix, xType) *
               read_elem_as_double<uint8_t>(hy.data(), iy, yType);
    }
    alignas(16) uint8_t out_buf[16]{};
    write_scalar_from_double(out_buf, resultType, acc);
    a770_ptr_info_t info{};
    if (a770_query_pointer(result, &info) == 0 && info.kind == A770_MEM_DEVICE) {
        q->memcpy(result, out_buf, rsz).wait();
    } else {
        std::memcpy(result, out_buf, rsz);
    }
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasDotEx")
}

cublasStatus_t cublasIdamax_v2(
    cublasHandle_t handle, int n, const double* x, int incx, int* result)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!result) return CUBLAS_STATUS_INVALID_VALUE;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (n <= 0 || incx <= 0) {
        write_result_scalar<int>(*q, result, 0);
        return CUBLAS_STATUS_SUCCESS;
    }
    if (device_has_fp64()) {
        return run_scalar_result_op<std::int32_t>(*q, handle->pointer_mode, result, [&](std::int32_t* res) {
            return oneapi::mkl::blas::column_major::iamax(*q, n, x, incx, res, oneapi::mkl::index_base::one);
        });
    }
    auto hx = fetch_vec<double>(*q, x, n, incx);
    int best = 0;
    double best_v = std::abs(hx[0]);
    for (int i = 1; i < n; ++i) {
        double v = std::abs(hx[static_cast<size_t>(i)]);
        if (v > best_v) { best_v = v; best = i; }
    }
    write_result_scalar<int>(*q, result, best + 1);
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasIdamax_v2")
}

cublasStatus_t cublasIcamax_v2(
    cublasHandle_t handle, int n, const void* x, int incx, int* result)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!result) return CUBLAS_STATUS_INVALID_VALUE;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (n <= 0 || incx <= 0) {
        write_result_scalar<int>(*q, result, 0);
        return CUBLAS_STATUS_SUCCESS;
    }
    return run_scalar_result_op<std::int32_t>(*q, handle->pointer_mode, result, [&](std::int32_t* res) {
        return oneapi::mkl::blas::column_major::iamax(
            *q, n, static_cast<const std::complex<float>*>(x), incx, res, oneapi::mkl::index_base::one);
    });
    CUBLAS_CATCH("cublasIcamax_v2")
}

cublasStatus_t cublasIzamax_v2(
    cublasHandle_t handle, int n, const void* x, int incx, int* result)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!result) return CUBLAS_STATUS_INVALID_VALUE;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (n <= 0 || incx <= 0) {
        write_result_scalar<int>(*q, result, 0);
        return CUBLAS_STATUS_SUCCESS;
    }
    auto* zx = static_cast<const std::complex<double>*>(x);
    if (device_has_fp64()) {
        return run_scalar_result_op<std::int32_t>(*q, handle->pointer_mode, result, [&](std::int32_t* res) {
            return oneapi::mkl::blas::column_major::iamax(*q, n, zx, incx, res, oneapi::mkl::index_base::one);
        });
    }
    auto hx = fetch_vec<std::complex<double>>(*q, zx, n, incx);
    int best = 0;
    double best_v = scalar_traits<std::complex<double>>::abs1(hx[0]);
    for (int i = 1; i < n; ++i) {
        double v = scalar_traits<std::complex<double>>::abs1(hx[static_cast<size_t>(i)]);
        if (v > best_v) { best_v = v; best = i; }
    }
    write_result_scalar<int>(*q, result, best + 1);
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasIzamax_v2")
}

/* =========================================================================
 * Additional Level 2 BLAS
 * ========================================================================= */
cublasStatus_t cublasDgemv_v2(
    cublasHandle_t handle, int trans, int m, int n,
    const double* alpha, const double* A, int lda,
    const double* x, int incx, const double* beta, double* y, int incy)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || !beta || !is_valid_op(trans) || m < 0 || n < 0) return CUBLAS_STATUS_INVALID_VALUE;
    if (m == 0 || n == 0) return CUBLAS_STATUS_SUCCESS;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    double a = read_scalar<double>(*q, alpha, handle->pointer_mode);
    double b = read_scalar<double>(*q, beta, handle->pointer_mode);
    if (device_has_fp64()) {
        oneapi::mkl::blas::column_major::gemv(*q, to_mkl_trans(trans), m, n, a, A, lda, x, incx, b, y, incy);
    } else {
        int len_x = (trans == CUBLAS_OP_N) ? n : m;
        int len_y = (trans == CUBLAS_OP_N) ? m : n;
        auto hA = fetch_mat<double>(*q, A, m, n, lda);
        auto hx = fetch_vec<double>(*q, x, len_x, incx);
        auto hy = (b == 0.0) ? std::vector<double>(static_cast<size_t>(len_y), 0.0)
                             : fetch_vec<double>(*q, y, len_y, incy);
        std::vector<double> out(static_cast<size_t>(len_y), 0.0);
        host_gemv_col_major<double>(trans, m, n, a, hA.data(), m, hx.data(), hy.data(), b, out.data());
        store_vec<double>(*q, y, len_y, incy, out);
    }
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasDgemv_v2")
}

cublasStatus_t cublasCgemv_v2(
    cublasHandle_t handle, int trans, int m, int n,
    const void* alpha, const void* A, int lda,
    const void* x, int incx, const void* beta, void* y, int incy)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || !beta || !is_valid_op(trans) || m < 0 || n < 0) return CUBLAS_STATUS_INVALID_VALUE;
    if (m == 0 || n == 0) return CUBLAS_STATUS_SUCCESS;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    auto a = read_scalar_raw<std::complex<float>>(*q, alpha, handle->pointer_mode);
    auto b = read_scalar_raw<std::complex<float>>(*q, beta, handle->pointer_mode);
    oneapi::mkl::blas::column_major::gemv(
        *q, to_mkl_trans(trans), m, n, a,
        static_cast<const std::complex<float>*>(A), lda,
        static_cast<const std::complex<float>*>(x), incx, b,
        static_cast<std::complex<float>*>(y), incy);
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasCgemv_v2")
}

cublasStatus_t cublasZgemv_v2(
    cublasHandle_t handle, int trans, int m, int n,
    const void* alpha, const void* A, int lda,
    const void* x, int incx, const void* beta, void* y, int incy)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || !beta || !is_valid_op(trans) || m < 0 || n < 0) return CUBLAS_STATUS_INVALID_VALUE;
    if (m == 0 || n == 0) return CUBLAS_STATUS_SUCCESS;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    auto a = read_scalar_raw<std::complex<double>>(*q, alpha, handle->pointer_mode);
    auto b = read_scalar_raw<std::complex<double>>(*q, beta, handle->pointer_mode);
    auto* zA = static_cast<const std::complex<double>*>(A);
    auto* zx = static_cast<const std::complex<double>*>(x);
    auto* zy = static_cast<std::complex<double>*>(y);
    if (device_has_fp64()) {
        oneapi::mkl::blas::column_major::gemv(*q, to_mkl_trans(trans), m, n, a, zA, lda, zx, incx, b, zy, incy);
    } else {
        int len_x = (trans == CUBLAS_OP_N) ? n : m;
        int len_y = (trans == CUBLAS_OP_N) ? m : n;
        auto hA = fetch_mat<std::complex<double>>(*q, zA, m, n, lda);
        auto hx = fetch_vec<std::complex<double>>(*q, zx, len_x, incx);
        auto hy = scalar_traits<std::complex<double>>::is_zero(b)
            ? std::vector<std::complex<double>>(static_cast<size_t>(len_y), {0.0, 0.0})
            : fetch_vec<std::complex<double>>(*q, zy, len_y, incy);
        std::vector<std::complex<double>> out(static_cast<size_t>(len_y), {0.0, 0.0});
        host_gemv_col_major<std::complex<double>>(trans, m, n, a, hA.data(), m, hx.data(), hy.data(), b, out.data());
        store_vec<std::complex<double>>(*q, zy, len_y, incy, out);
    }
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasZgemv_v2")
}

cublasStatus_t cublasZhemv_v2(
    cublasHandle_t handle, int uplo, int n,
    const void* alpha, const void* A, int lda,
    const void* x, int incx, const void* beta, void* y, int incy)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || !beta || (uplo != 0 && uplo != 1) || n < 0) return CUBLAS_STATUS_INVALID_VALUE;
    if (n == 0) return CUBLAS_STATUS_SUCCESS;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    auto a = read_scalar_raw<std::complex<double>>(*q, alpha, handle->pointer_mode);
    auto b = read_scalar_raw<std::complex<double>>(*q, beta, handle->pointer_mode);
    auto* zA = static_cast<const std::complex<double>*>(A);
    auto* zx = static_cast<const std::complex<double>*>(x);
    auto* zy = static_cast<std::complex<double>*>(y);
    if (device_has_fp64()) {
        auto ul = (uplo == 0) ? oneapi::mkl::uplo::lower : oneapi::mkl::uplo::upper;
        oneapi::mkl::blas::column_major::hemv(*q, ul, n, a, zA, lda, zx, incx, b, zy, incy);
    } else {
        auto hA = fetch_mat<std::complex<double>>(*q, zA, n, n, lda);
        auto hx = fetch_vec<std::complex<double>>(*q, zx, n, incx);
        auto hy = scalar_traits<std::complex<double>>::is_zero(b)
            ? std::vector<std::complex<double>>(static_cast<size_t>(n), {0.0, 0.0})
            : fetch_vec<std::complex<double>>(*q, zy, n, incy);
        host_hemv_col_major<std::complex<double>>(uplo, n, a, hA.data(), n, hx.data(), b, hy.data());
        store_vec<std::complex<double>>(*q, zy, n, incy, hy);
    }
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasZhemv_v2")
}

cublasStatus_t cublasStrsv_v2(
    cublasHandle_t handle, int uplo, int trans, int diag, int n,
    const float* A, int lda, float* x, int incx)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if ((uplo != 0 && uplo != 1) || !is_valid_op(trans) || (diag != 0 && diag != 1) || n < 0)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (n == 0) return CUBLAS_STATUS_SUCCESS;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    oneapi::mkl::blas::column_major::trsv(
        *q, (uplo == 0) ? oneapi::mkl::uplo::lower : oneapi::mkl::uplo::upper,
        to_mkl_trans(trans), (diag == 0) ? oneapi::mkl::diag::nonunit : oneapi::mkl::diag::unit,
        n, A, lda, x, incx);
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasStrsv_v2")
}

cublasStatus_t cublasDtrsv_v2(
    cublasHandle_t handle, int uplo, int trans, int diag, int n,
    const double* A, int lda, double* x, int incx)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if ((uplo != 0 && uplo != 1) || !is_valid_op(trans) || (diag != 0 && diag != 1) || n < 0)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (n == 0) return CUBLAS_STATUS_SUCCESS;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (device_has_fp64()) {
        oneapi::mkl::blas::column_major::trsv(
            *q, (uplo == 0) ? oneapi::mkl::uplo::lower : oneapi::mkl::uplo::upper,
            to_mkl_trans(trans), (diag == 0) ? oneapi::mkl::diag::nonunit : oneapi::mkl::diag::unit,
            n, A, lda, x, incx);
    } else {
        auto hA = fetch_mat<double>(*q, A, n, n, lda);
        auto hx = fetch_vec<double>(*q, x, n, incx);
        host_trsv_col_major<double>(uplo, trans, diag, n, hA.data(), n, hx.data());
        store_vec<double>(*q, x, n, incx, hx);
    }
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasDtrsv_v2")
}

cublasStatus_t cublasCtrsv_v2(
    cublasHandle_t handle, int uplo, int trans, int diag, int n,
    const void* A, int lda, void* x, int incx)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if ((uplo != 0 && uplo != 1) || !is_valid_op(trans) || (diag != 0 && diag != 1) || n < 0)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (n == 0) return CUBLAS_STATUS_SUCCESS;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    oneapi::mkl::blas::column_major::trsv(
        *q, (uplo == 0) ? oneapi::mkl::uplo::lower : oneapi::mkl::uplo::upper,
        to_mkl_trans(trans), (diag == 0) ? oneapi::mkl::diag::nonunit : oneapi::mkl::diag::unit,
        n, static_cast<const std::complex<float>*>(A), lda,
        static_cast<std::complex<float>*>(x), incx);
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasCtrsv_v2")
}

cublasStatus_t cublasZtrsv_v2(
    cublasHandle_t handle, int uplo, int trans, int diag, int n,
    const void* A, int lda, void* x, int incx)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if ((uplo != 0 && uplo != 1) || !is_valid_op(trans) || (diag != 0 && diag != 1) || n < 0)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (n == 0) return CUBLAS_STATUS_SUCCESS;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    auto* zA = static_cast<const std::complex<double>*>(A);
    auto* zx = static_cast<std::complex<double>*>(x);
    if (device_has_fp64()) {
        oneapi::mkl::blas::column_major::trsv(
            *q, (uplo == 0) ? oneapi::mkl::uplo::lower : oneapi::mkl::uplo::upper,
            to_mkl_trans(trans), (diag == 0) ? oneapi::mkl::diag::nonunit : oneapi::mkl::diag::unit,
            n, zA, lda, zx, incx);
    } else {
        auto hA = fetch_mat<std::complex<double>>(*q, zA, n, n, lda);
        auto hx = fetch_vec<std::complex<double>>(*q, zx, n, incx);
        host_trsv_col_major<std::complex<double>>(uplo, trans, diag, n, hA.data(), n, hx.data());
        store_vec<std::complex<double>>(*q, zx, n, incx, hx);
    }
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasZtrsv_v2")
}

/* =========================================================================
 * Additional Level 3 BLAS (GEMM Ex / Batched / Strided / SYRK / HERK / TRMM / TRSM)
 * ========================================================================= */
cublasStatus_t cublasSgemmEx(
    cublasHandle_t handle, int transa, int transb, int m, int n, int k,
    const float* alpha, const void* A, int Atype, int lda,
    const void* B, int Btype, int ldb,
    const float* beta, void* C, int Ctype, int ldc)
{
    return cublasGemmEx(handle, transa, transb, m, n, k,
                        alpha, A, Atype, lda, B, Btype, ldb,
                        beta, C, Ctype, ldc, CUBLAS_COMPUTE_32F, -1);
}

cublasStatus_t cublasCgemmBatched(
    cublasHandle_t handle, int transa, int transb, int m, int n, int k,
    const void* alpha, const void* const Aarray[], int lda,
    const void* const Barray[], int ldb,
    const void* beta, void* const Carray[], int ldc, int batchCount)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || !beta || m < 0 || n < 0 || k < 0 || batchCount < 0) return CUBLAS_STATUS_INVALID_VALUE;
    if (m == 0 || n == 0 || batchCount == 0) return CUBLAS_STATUS_SUCCESS;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    auto a = read_scalar_raw<std::complex<float>>(*q, alpha, handle->pointer_mode);
    auto b = read_scalar_raw<std::complex<float>>(*q, beta, handle->pointer_mode);
    dispatch_group_gemm_batch<std::complex<float>, std::complex<float>, std::complex<float>, std::complex<float>>(
        *q, transa, transb, m, n, k, a, Aarray, lda, Barray, ldb, b, Carray, ldc, batchCount);
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasCgemmBatched")
}

cublasStatus_t cublasDgemmBatched(
    cublasHandle_t handle, int transa, int transb, int m, int n, int k,
    const double* alpha, const double* const Aarray[], int lda,
    const double* const Barray[], int ldb,
    const double* beta, double* const Carray[], int ldc, int batchCount)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || !beta || m < 0 || n < 0 || k < 0 || batchCount < 0) return CUBLAS_STATUS_INVALID_VALUE;
    if (m == 0 || n == 0 || batchCount == 0) return CUBLAS_STATUS_SUCCESS;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    double a = read_scalar<double>(*q, alpha, handle->pointer_mode);
    double b = read_scalar<double>(*q, beta, handle->pointer_mode);
    if (device_has_fp64()) {
        dispatch_group_gemm_batch<double, double, double, double>(
            *q, transa, transb, m, n, k, a,
            reinterpret_cast<const void* const*>(Aarray), lda,
            reinterpret_cast<const void* const*>(Barray), ldb, b,
            reinterpret_cast<void* const*>(Carray), ldc, batchCount);
        return CUBLAS_STATUS_SUCCESS;
    }
    return do_batched_gemm_host<double>(*q, transa, transb, m, n, k, a, Aarray, lda, Barray, ldb, b, Carray, ldc, batchCount);
    CUBLAS_CATCH("cublasDgemmBatched")
}

cublasStatus_t cublasZgemmBatched(
    cublasHandle_t handle, int transa, int transb, int m, int n, int k,
    const void* alpha, const void* const Aarray[], int lda,
    const void* const Barray[], int ldb,
    const void* beta, void* const Carray[], int ldc, int batchCount)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || !beta || m < 0 || n < 0 || k < 0 || batchCount < 0) return CUBLAS_STATUS_INVALID_VALUE;
    if (m == 0 || n == 0 || batchCount == 0) return CUBLAS_STATUS_SUCCESS;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    auto a = read_scalar_raw<std::complex<double>>(*q, alpha, handle->pointer_mode);
    auto b = read_scalar_raw<std::complex<double>>(*q, beta, handle->pointer_mode);
    if (device_has_fp64()) {
        dispatch_group_gemm_batch<std::complex<double>, std::complex<double>, std::complex<double>, std::complex<double>>(
            *q, transa, transb, m, n, k, a, Aarray, lda, Barray, ldb, b, Carray, ldc, batchCount);
        return CUBLAS_STATUS_SUCCESS;
    }
    return do_batched_gemm_host<std::complex<double>>(
        *q, transa, transb, m, n, k, a,
        reinterpret_cast<const std::complex<double>* const*>(Aarray), lda,
        reinterpret_cast<const std::complex<double>* const*>(Barray), ldb, b,
        reinterpret_cast<std::complex<double>* const*>(Carray), ldc, batchCount);
    CUBLAS_CATCH("cublasZgemmBatched")
}

cublasStatus_t cublasCgemmStridedBatched(
    cublasHandle_t handle, int transa, int transb, int m, int n, int k,
    const void* alpha, const void* A, int lda, long long strideA,
    const void* B, int ldb, long long strideB,
    const void* beta, void* C, int ldc, long long strideC, int batchCount)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || !beta || m < 0 || n < 0 || k < 0 || batchCount < 0) return CUBLAS_STATUS_INVALID_VALUE;
    if (m == 0 || n == 0 || batchCount == 0) return CUBLAS_STATUS_SUCCESS;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    auto a = read_scalar_raw<std::complex<float>>(*q, alpha, handle->pointer_mode);
    auto b = read_scalar_raw<std::complex<float>>(*q, beta, handle->pointer_mode);
    oneapi::mkl::blas::column_major::gemm_batch(
        *q, to_mkl_trans(transa), to_mkl_trans(transb),
        m, n, k, a,
        static_cast<const std::complex<float>*>(A), lda, strideA,
        static_cast<const std::complex<float>*>(B), ldb, strideB, b,
        static_cast<std::complex<float>*>(C), ldc, strideC, batchCount);
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasCgemmStridedBatched")
}

cublasStatus_t cublasDgemmStridedBatched(
    cublasHandle_t handle, int transa, int transb, int m, int n, int k,
    const double* alpha, const double* A, int lda, long long strideA,
    const double* B, int ldb, long long strideB,
    const double* beta, double* C, int ldc, long long strideC, int batchCount)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || !beta || m < 0 || n < 0 || k < 0 || batchCount < 0) return CUBLAS_STATUS_INVALID_VALUE;
    if (m == 0 || n == 0 || batchCount == 0) return CUBLAS_STATUS_SUCCESS;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    double a = read_scalar<double>(*q, alpha, handle->pointer_mode);
    double b = read_scalar<double>(*q, beta, handle->pointer_mode);
    if (device_has_fp64()) {
        oneapi::mkl::blas::column_major::gemm_batch(
            *q, to_mkl_trans(transa), to_mkl_trans(transb),
            m, n, k, a, A, lda, strideA, B, ldb, strideB, b, C, ldc, strideC, batchCount);
        return CUBLAS_STATUS_SUCCESS;
    }
    return do_strided_batched_gemm_host<double>(*q, transa, transb, m, n, k, a, A, lda, strideA, B, ldb, strideB, b, C, ldc, strideC, batchCount);
    CUBLAS_CATCH("cublasDgemmStridedBatched")
}

cublasStatus_t cublasZgemmStridedBatched(
    cublasHandle_t handle, int transa, int transb, int m, int n, int k,
    const void* alpha, const void* A, int lda, long long strideA,
    const void* B, int ldb, long long strideB,
    const void* beta, void* C, int ldc, long long strideC, int batchCount)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || !beta || m < 0 || n < 0 || k < 0 || batchCount < 0) return CUBLAS_STATUS_INVALID_VALUE;
    if (m == 0 || n == 0 || batchCount == 0) return CUBLAS_STATUS_SUCCESS;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    auto a = read_scalar_raw<std::complex<double>>(*q, alpha, handle->pointer_mode);
    auto b = read_scalar_raw<std::complex<double>>(*q, beta, handle->pointer_mode);
    auto* zA = static_cast<const std::complex<double>*>(A);
    auto* zB = static_cast<const std::complex<double>*>(B);
    auto* zC = static_cast<std::complex<double>*>(C);
    if (device_has_fp64()) {
        oneapi::mkl::blas::column_major::gemm_batch(
            *q, to_mkl_trans(transa), to_mkl_trans(transb),
            m, n, k, a, zA, lda, strideA, zB, ldb, strideB, b, zC, ldc, strideC, batchCount);
        return CUBLAS_STATUS_SUCCESS;
    }
    return do_strided_batched_gemm_host<std::complex<double>>(*q, transa, transb, m, n, k, a, zA, lda, strideA, zB, ldb, strideB, b, zC, ldc, strideC, batchCount);
    CUBLAS_CATCH("cublasZgemmStridedBatched")
}

cublasStatus_t cublasSsyrk_v2(
    cublasHandle_t handle, int uplo, int trans, int n, int k,
    const float* alpha, const float* A, int lda, const float* beta, float* C, int ldc)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || !beta || (uplo != 0 && uplo != 1) || !is_valid_op(trans) || n < 0 || k < 0)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (n == 0) return CUBLAS_STATUS_SUCCESS;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    float a = read_scalar<float>(*q, alpha, handle->pointer_mode);
    float b = read_scalar<float>(*q, beta, handle->pointer_mode);
    oneapi::mkl::blas::column_major::syrk(
        *q, (uplo == 0) ? oneapi::mkl::uplo::lower : oneapi::mkl::uplo::upper,
        to_mkl_trans(trans), n, k, a, A, lda, b, C, ldc);
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasSsyrk_v2")
}

cublasStatus_t cublasDsyrk_v2(
    cublasHandle_t handle, int uplo, int trans, int n, int k,
    const double* alpha, const double* A, int lda, const double* beta, double* C, int ldc)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || !beta || (uplo != 0 && uplo != 1) || !is_valid_op(trans) || n < 0 || k < 0)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (n == 0) return CUBLAS_STATUS_SUCCESS;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    double a = read_scalar<double>(*q, alpha, handle->pointer_mode);
    double b = read_scalar<double>(*q, beta, handle->pointer_mode);
    if (device_has_fp64()) {
        oneapi::mkl::blas::column_major::syrk(
            *q, (uplo == 0) ? oneapi::mkl::uplo::lower : oneapi::mkl::uplo::upper,
            to_mkl_trans(trans), n, k, a, A, lda, b, C, ldc);
    } else {
        int ar = (trans == CUBLAS_OP_N) ? n : k;
        int ac = (trans == CUBLAS_OP_N) ? k : n;
        auto hA = fetch_mat<double>(*q, A, ar, ac, lda);
        auto hC = (b == 0.0) ? std::vector<double>(static_cast<size_t>(n) * n, 0.0) : fetch_mat<double>(*q, C, n, n, ldc);
        host_syrk_cm<double>(uplo, trans, n, k, a, hA.data(), ar, b, hC.data(), n);
        store_mat<double>(*q, C, n, n, ldc, hC);
    }
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasDsyrk_v2")
}

cublasStatus_t cublasSsyr2k_v2(
    cublasHandle_t handle, int uplo, int trans, int n, int k,
    const float* alpha, const float* A, int lda, const float* B, int ldb,
    const float* beta, float* C, int ldc)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || !beta || (uplo != 0 && uplo != 1) || !is_valid_op(trans) || n < 0 || k < 0)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (n == 0) return CUBLAS_STATUS_SUCCESS;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    float a = read_scalar<float>(*q, alpha, handle->pointer_mode);
    float b = read_scalar<float>(*q, beta, handle->pointer_mode);
    oneapi::mkl::blas::column_major::syr2k(
        *q, (uplo == 0) ? oneapi::mkl::uplo::lower : oneapi::mkl::uplo::upper,
        to_mkl_trans(trans), n, k, a, A, lda, B, ldb, b, C, ldc);
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasSsyr2k_v2")
}

cublasStatus_t cublasDsyr2k_v2(
    cublasHandle_t handle, int uplo, int trans, int n, int k,
    const double* alpha, const double* A, int lda, const double* B, int ldb,
    const double* beta, double* C, int ldc)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || !beta || (uplo != 0 && uplo != 1) || !is_valid_op(trans) || n < 0 || k < 0)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (n == 0) return CUBLAS_STATUS_SUCCESS;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    double a = read_scalar<double>(*q, alpha, handle->pointer_mode);
    double b = read_scalar<double>(*q, beta, handle->pointer_mode);
    if (device_has_fp64()) {
        oneapi::mkl::blas::column_major::syr2k(
            *q, (uplo == 0) ? oneapi::mkl::uplo::lower : oneapi::mkl::uplo::upper,
            to_mkl_trans(trans), n, k, a, A, lda, B, ldb, b, C, ldc);
    } else {
        int ar = (trans == CUBLAS_OP_N) ? n : k;
        int ac = (trans == CUBLAS_OP_N) ? k : n;
        auto hA = fetch_mat<double>(*q, A, ar, ac, lda);
        auto hB = fetch_mat<double>(*q, B, ar, ac, ldb);
        auto hC = (b == 0.0) ? std::vector<double>(static_cast<size_t>(n) * n, 0.0) : fetch_mat<double>(*q, C, n, n, ldc);
        host_syr2k_cm<double>(uplo, trans, n, k, a, hA.data(), ar, hB.data(), ar, b, hC.data(), n);
        store_mat<double>(*q, C, n, n, ldc, hC);
    }
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasDsyr2k_v2")
}

cublasStatus_t cublasCherk_v2(
    cublasHandle_t handle, int uplo, int trans, int n, int k,
    const float* alpha, const void* A, int lda, const float* beta, void* C, int ldc)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || !beta || (uplo != 0 && uplo != 1) || !is_valid_op(trans) || n < 0 || k < 0)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (n == 0) return CUBLAS_STATUS_SUCCESS;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    float a = read_scalar<float>(*q, alpha, handle->pointer_mode);
    float b = read_scalar<float>(*q, beta, handle->pointer_mode);
    oneapi::mkl::blas::column_major::herk(
        *q, (uplo == 0) ? oneapi::mkl::uplo::lower : oneapi::mkl::uplo::upper,
        to_mkl_trans(trans), n, k, a,
        static_cast<const std::complex<float>*>(A), lda, b,
        static_cast<std::complex<float>*>(C), ldc);
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasCherk_v2")
}

cublasStatus_t cublasZherk_v2(
    cublasHandle_t handle, int uplo, int trans, int n, int k,
    const double* alpha, const void* A, int lda, const double* beta, void* C, int ldc)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || !beta || (uplo != 0 && uplo != 1) || !is_valid_op(trans) || n < 0 || k < 0)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (n == 0) return CUBLAS_STATUS_SUCCESS;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    double a = read_scalar<double>(*q, alpha, handle->pointer_mode);
    double b = read_scalar<double>(*q, beta, handle->pointer_mode);
    auto* zA = static_cast<const std::complex<double>*>(A);
    auto* zC = static_cast<std::complex<double>*>(C);
    if (device_has_fp64()) {
        oneapi::mkl::blas::column_major::herk(
            *q, (uplo == 0) ? oneapi::mkl::uplo::lower : oneapi::mkl::uplo::upper,
            to_mkl_trans(trans), n, k, a, zA, lda, b, zC, ldc);
    } else {
        int ar = (trans == CUBLAS_OP_N) ? n : k;
        int ac = (trans == CUBLAS_OP_N) ? k : n;
        auto hA = fetch_mat<std::complex<double>>(*q, zA, ar, ac, lda);
        auto hC = (b == 0.0) ? std::vector<std::complex<double>>(static_cast<size_t>(n) * n, {0.0, 0.0})
                             : fetch_mat<std::complex<double>>(*q, zC, n, n, ldc);
        host_herk_cm<std::complex<double>, double>(uplo, trans, n, k, a, hA.data(), ar, b, hC.data(), n);
        store_mat<std::complex<double>>(*q, zC, n, n, ldc, hC);
    }
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasZherk_v2")
}

cublasStatus_t cublasCher2k_v2(
    cublasHandle_t handle, int uplo, int trans, int n, int k,
    const void* alpha, const void* A, int lda, const void* B, int ldb,
    const float* beta, void* C, int ldc)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || !beta || (uplo != 0 && uplo != 1) || !is_valid_op(trans) || n < 0 || k < 0)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (n == 0) return CUBLAS_STATUS_SUCCESS;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    auto a = read_scalar_raw<std::complex<float>>(*q, alpha, handle->pointer_mode);
    float b = read_scalar<float>(*q, beta, handle->pointer_mode);
    oneapi::mkl::blas::column_major::her2k(
        *q, (uplo == 0) ? oneapi::mkl::uplo::lower : oneapi::mkl::uplo::upper,
        to_mkl_trans(trans), n, k, a,
        static_cast<const std::complex<float>*>(A), lda,
        static_cast<const std::complex<float>*>(B), ldb, b,
        static_cast<std::complex<float>*>(C), ldc);
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasCher2k_v2")
}

cublasStatus_t cublasZher2k_v2(
    cublasHandle_t handle, int uplo, int trans, int n, int k,
    const void* alpha, const void* A, int lda, const void* B, int ldb,
    const double* beta, void* C, int ldc)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || !beta || (uplo != 0 && uplo != 1) || !is_valid_op(trans) || n < 0 || k < 0)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (n == 0) return CUBLAS_STATUS_SUCCESS;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    auto a = read_scalar_raw<std::complex<double>>(*q, alpha, handle->pointer_mode);
    double b = read_scalar<double>(*q, beta, handle->pointer_mode);
    auto* zA = static_cast<const std::complex<double>*>(A);
    auto* zB = static_cast<const std::complex<double>*>(B);
    auto* zC = static_cast<std::complex<double>*>(C);
    if (device_has_fp64()) {
        oneapi::mkl::blas::column_major::her2k(
            *q, (uplo == 0) ? oneapi::mkl::uplo::lower : oneapi::mkl::uplo::upper,
            to_mkl_trans(trans), n, k, a, zA, lda, zB, ldb, b, zC, ldc);
    } else {
        int ar = (trans == CUBLAS_OP_N) ? n : k;
        int ac = (trans == CUBLAS_OP_N) ? k : n;
        auto hA = fetch_mat<std::complex<double>>(*q, zA, ar, ac, lda);
        auto hB = fetch_mat<std::complex<double>>(*q, zB, ar, ac, ldb);
        auto hC = (b == 0.0) ? std::vector<std::complex<double>>(static_cast<size_t>(n) * n, {0.0, 0.0})
                             : fetch_mat<std::complex<double>>(*q, zC, n, n, ldc);
        host_her2k_cm<std::complex<double>, double>(uplo, trans, n, k, a, hA.data(), ar, hB.data(), ar, b, hC.data(), n);
        store_mat<std::complex<double>>(*q, zC, n, n, ldc, hC);
    }
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasZher2k_v2")
}

cublasStatus_t cublasStrmm_v2(
    cublasHandle_t handle, int side, int uplo, int trans, int diag,
    int m, int n, const float* alpha, const float* A, int lda,
    const float* B, int ldb, float* C, int ldc)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || (side != 0 && side != 1) || (uplo != 0 && uplo != 1) ||
        !is_valid_op(trans) || (diag != 0 && diag != 1) || m < 0 || n < 0)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (m == 0 || n == 0) return CUBLAS_STATUS_SUCCESS;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    float a = read_scalar<float>(*q, alpha, handle->pointer_mode);
    if (C != B) copy_matrix_2d(*q, C, ldc, B, ldb, m, n, false, sizeof(float));
    oneapi::mkl::blas::column_major::trmm(
        *q, (side == 0) ? oneapi::mkl::side::left : oneapi::mkl::side::right,
        (uplo == 0) ? oneapi::mkl::uplo::lower : oneapi::mkl::uplo::upper,
        to_mkl_trans(trans), (diag == 0) ? oneapi::mkl::diag::nonunit : oneapi::mkl::diag::unit,
        m, n, a, A, lda, C, ldc);
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasStrmm_v2")
}

cublasStatus_t cublasDtrmm_v2(
    cublasHandle_t handle, int side, int uplo, int trans, int diag,
    int m, int n, const double* alpha, const double* A, int lda,
    const double* B, int ldb, double* C, int ldc)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || (side != 0 && side != 1) || (uplo != 0 && uplo != 1) ||
        !is_valid_op(trans) || (diag != 0 && diag != 1) || m < 0 || n < 0)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (m == 0 || n == 0) return CUBLAS_STATUS_SUCCESS;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    double a = read_scalar<double>(*q, alpha, handle->pointer_mode);
    if (device_has_fp64()) {
        if (C != B) copy_matrix_2d(*q, C, ldc, B, ldb, m, n, false, sizeof(double));
        oneapi::mkl::blas::column_major::trmm(
            *q, (side == 0) ? oneapi::mkl::side::left : oneapi::mkl::side::right,
            (uplo == 0) ? oneapi::mkl::uplo::lower : oneapi::mkl::uplo::upper,
            to_mkl_trans(trans), (diag == 0) ? oneapi::mkl::diag::nonunit : oneapi::mkl::diag::unit,
            m, n, a, A, lda, C, ldc);
    } else {
        int ka = (side == 0) ? m : n;
        auto hA = fetch_mat<double>(*q, A, ka, ka, lda);
        auto hB = fetch_mat<double>(*q, B, m, n, ldb);
        std::vector<double> hC(static_cast<size_t>(m) * n, 0.0);
        host_trmm_cm<double>(side, uplo, trans, diag, m, n, a, hA.data(), ka, hB.data(), m, hC.data(), m);
        store_mat<double>(*q, C, m, n, ldc, hC);
    }
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasDtrmm_v2")
}

cublasStatus_t cublasCtrmm_v2(
    cublasHandle_t handle, int side, int uplo, int trans, int diag,
    int m, int n, const void* alpha, const void* A, int lda,
    const void* B, int ldb, void* C, int ldc)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || (side != 0 && side != 1) || (uplo != 0 && uplo != 1) ||
        !is_valid_op(trans) || (diag != 0 && diag != 1) || m < 0 || n < 0)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (m == 0 || n == 0) return CUBLAS_STATUS_SUCCESS;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    auto a = read_scalar_raw<std::complex<float>>(*q, alpha, handle->pointer_mode);
    if (C != B) copy_matrix_2d(*q, C, ldc, B, ldb, m, n, false, sizeof(std::complex<float>));
    oneapi::mkl::blas::column_major::trmm(
        *q, (side == 0) ? oneapi::mkl::side::left : oneapi::mkl::side::right,
        (uplo == 0) ? oneapi::mkl::uplo::lower : oneapi::mkl::uplo::upper,
        to_mkl_trans(trans), (diag == 0) ? oneapi::mkl::diag::nonunit : oneapi::mkl::diag::unit,
        m, n, a, static_cast<const std::complex<float>*>(A), lda,
        static_cast<std::complex<float>*>(C), ldc);
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasCtrmm_v2")
}

cublasStatus_t cublasZtrmm_v2(
    cublasHandle_t handle, int side, int uplo, int trans, int diag,
    int m, int n, const void* alpha, const void* A, int lda,
    const void* B, int ldb, void* C, int ldc)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || (side != 0 && side != 1) || (uplo != 0 && uplo != 1) ||
        !is_valid_op(trans) || (diag != 0 && diag != 1) || m < 0 || n < 0)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (m == 0 || n == 0) return CUBLAS_STATUS_SUCCESS;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    auto a = read_scalar_raw<std::complex<double>>(*q, alpha, handle->pointer_mode);
    auto* zA = static_cast<const std::complex<double>*>(A);
    auto* zB = static_cast<const std::complex<double>*>(B);
    auto* zC = static_cast<std::complex<double>*>(C);
    if (device_has_fp64()) {
        if (C != B) copy_matrix_2d(*q, C, ldc, B, ldb, m, n, false, sizeof(std::complex<double>));
        oneapi::mkl::blas::column_major::trmm(
            *q, (side == 0) ? oneapi::mkl::side::left : oneapi::mkl::side::right,
            (uplo == 0) ? oneapi::mkl::uplo::lower : oneapi::mkl::uplo::upper,
            to_mkl_trans(trans), (diag == 0) ? oneapi::mkl::diag::nonunit : oneapi::mkl::diag::unit,
            m, n, a, zA, lda, zC, ldc);
    } else {
        int ka = (side == 0) ? m : n;
        auto hA = fetch_mat<std::complex<double>>(*q, zA, ka, ka, lda);
        auto hB = fetch_mat<std::complex<double>>(*q, zB, m, n, ldb);
        std::vector<std::complex<double>> hC(static_cast<size_t>(m) * n, {0.0, 0.0});
        host_trmm_cm<std::complex<double>>(side, uplo, trans, diag, m, n, a, hA.data(), ka, hB.data(), m, hC.data(), m);
        store_mat<std::complex<double>>(*q, zC, m, n, ldc, hC);
    }
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasZtrmm_v2")
}

cublasStatus_t cublasStrsm_v2(
    cublasHandle_t handle, int side, int uplo, int trans, int diag,
    int m, int n, const float* alpha, const float* A, int lda, float* B, int ldb)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || (side != 0 && side != 1) || (uplo != 0 && uplo != 1) ||
        !is_valid_op(trans) || (diag != 0 && diag != 1) || m < 0 || n < 0)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (m == 0 || n == 0) return CUBLAS_STATUS_SUCCESS;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    float a = read_scalar<float>(*q, alpha, handle->pointer_mode);
    oneapi::mkl::blas::column_major::trsm(
        *q, (side == 0) ? oneapi::mkl::side::left : oneapi::mkl::side::right,
        (uplo == 0) ? oneapi::mkl::uplo::lower : oneapi::mkl::uplo::upper,
        to_mkl_trans(trans), (diag == 0) ? oneapi::mkl::diag::nonunit : oneapi::mkl::diag::unit,
        m, n, a, A, lda, B, ldb);
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasStrsm_v2")
}

cublasStatus_t cublasDtrsm_v2(
    cublasHandle_t handle, int side, int uplo, int trans, int diag,
    int m, int n, const double* alpha, const double* A, int lda, double* B, int ldb)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || (side != 0 && side != 1) || (uplo != 0 && uplo != 1) ||
        !is_valid_op(trans) || (diag != 0 && diag != 1) || m < 0 || n < 0)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (m == 0 || n == 0) return CUBLAS_STATUS_SUCCESS;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    double a = read_scalar<double>(*q, alpha, handle->pointer_mode);
    if (device_has_fp64()) {
        oneapi::mkl::blas::column_major::trsm(
            *q, (side == 0) ? oneapi::mkl::side::left : oneapi::mkl::side::right,
            (uplo == 0) ? oneapi::mkl::uplo::lower : oneapi::mkl::uplo::upper,
            to_mkl_trans(trans), (diag == 0) ? oneapi::mkl::diag::nonunit : oneapi::mkl::diag::unit,
            m, n, a, A, lda, B, ldb);
    } else {
        int ka = (side == 0) ? m : n;
        auto hA = fetch_mat<double>(*q, A, ka, ka, lda);
        auto hB = fetch_mat<double>(*q, B, m, n, ldb);
        host_trsm_cm<double>(side, uplo, trans, diag, m, n, a, hA.data(), ka, hB.data(), m);
        store_mat<double>(*q, B, m, n, ldb, hB);
    }
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasDtrsm_v2")
}

cublasStatus_t cublasCtrsm_v2(
    cublasHandle_t handle, int side, int uplo, int trans, int diag,
    int m, int n, const void* alpha, const void* A, int lda, void* B, int ldb)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || (side != 0 && side != 1) || (uplo != 0 && uplo != 1) ||
        !is_valid_op(trans) || (diag != 0 && diag != 1) || m < 0 || n < 0)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (m == 0 || n == 0) return CUBLAS_STATUS_SUCCESS;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    auto a = read_scalar_raw<std::complex<float>>(*q, alpha, handle->pointer_mode);
    oneapi::mkl::blas::column_major::trsm(
        *q, (side == 0) ? oneapi::mkl::side::left : oneapi::mkl::side::right,
        (uplo == 0) ? oneapi::mkl::uplo::lower : oneapi::mkl::uplo::upper,
        to_mkl_trans(trans), (diag == 0) ? oneapi::mkl::diag::nonunit : oneapi::mkl::diag::unit,
        m, n, a, static_cast<const std::complex<float>*>(A), lda,
        static_cast<std::complex<float>*>(B), ldb);
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasCtrsm_v2")
}

cublasStatus_t cublasZtrsm_v2(
    cublasHandle_t handle, int side, int uplo, int trans, int diag,
    int m, int n, const void* alpha, const void* A, int lda, void* B, int ldb)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || (side != 0 && side != 1) || (uplo != 0 && uplo != 1) ||
        !is_valid_op(trans) || (diag != 0 && diag != 1) || m < 0 || n < 0)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (m == 0 || n == 0) return CUBLAS_STATUS_SUCCESS;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    auto a = read_scalar_raw<std::complex<double>>(*q, alpha, handle->pointer_mode);
    auto* zA = static_cast<const std::complex<double>*>(A);
    auto* zB = static_cast<std::complex<double>*>(B);
    if (device_has_fp64()) {
        oneapi::mkl::blas::column_major::trsm(
            *q, (side == 0) ? oneapi::mkl::side::left : oneapi::mkl::side::right,
            (uplo == 0) ? oneapi::mkl::uplo::lower : oneapi::mkl::uplo::upper,
            to_mkl_trans(trans), (diag == 0) ? oneapi::mkl::diag::nonunit : oneapi::mkl::diag::unit,
            m, n, a, zA, lda, zB, ldb);
    } else {
        int ka = (side == 0) ? m : n;
        auto hA = fetch_mat<std::complex<double>>(*q, zA, ka, ka, lda);
        auto hB = fetch_mat<std::complex<double>>(*q, zB, m, n, ldb);
        host_trsm_cm<std::complex<double>>(side, uplo, trans, diag, m, n, a, hA.data(), ka, hB.data(), m);
        store_mat<std::complex<double>>(*q, zB, m, n, ldb, hB);
    }
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasZtrsm_v2")
}

cublasStatus_t cublasCtrsmBatched(
    cublasHandle_t handle, int side, int uplo, int trans, int diag,
    int m, int n, const void* alpha, const void* const A[], int lda,
    void* const B[], int ldb, int batchCount)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || !A || !B || m < 0 || n < 0 || batchCount < 0) return CUBLAS_STATUS_INVALID_VALUE;
    if (m == 0 || n == 0 || batchCount == 0) return CUBLAS_STATUS_SUCCESS;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    auto al = read_scalar_raw<std::complex<float>>(*q, alpha, handle->pointer_mode);
    auto hA = read_ptr_array<const std::complex<float>>(*q, reinterpret_cast<const std::complex<float>* const*>(A), batchCount);
    auto hB = read_ptr_array<std::complex<float>>(*q, reinterpret_cast<std::complex<float>* const*>(B), batchCount);
    auto sd = (side == 0) ? oneapi::mkl::side::left : oneapi::mkl::side::right;
    auto ul = (uplo == 0) ? oneapi::mkl::uplo::lower : oneapi::mkl::uplo::upper;
    auto tr = to_mkl_trans(trans);
    auto dg = (diag == 0) ? oneapi::mkl::diag::nonunit : oneapi::mkl::diag::unit;
    for (int i = 0; i < batchCount; ++i) {
        oneapi::mkl::blas::column_major::trsm(
            *q, sd, ul, tr, dg, m, n, al, hA[i], lda, hB[i], ldb);
    }
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasCtrsmBatched")
}

cublasStatus_t cublasDtrsmBatched(
    cublasHandle_t handle, int side, int uplo, int trans, int diag,
    int m, int n, const double* alpha, const double* const A[], int lda,
    double* const B[], int ldb, int batchCount)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || !A || !B || m < 0 || n < 0 || batchCount < 0) return CUBLAS_STATUS_INVALID_VALUE;
    if (m == 0 || n == 0 || batchCount == 0) return CUBLAS_STATUS_SUCCESS;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    double al = read_scalar<double>(*q, alpha, handle->pointer_mode);
    auto hA = read_ptr_array<const double>(*q, A, batchCount);
    auto hB = read_ptr_array<double>(*q, B, batchCount);
    if (device_has_fp64()) {
        auto sd = (side == 0) ? oneapi::mkl::side::left : oneapi::mkl::side::right;
        auto ul = (uplo == 0) ? oneapi::mkl::uplo::lower : oneapi::mkl::uplo::upper;
        auto tr = to_mkl_trans(trans);
        auto dg = (diag == 0) ? oneapi::mkl::diag::nonunit : oneapi::mkl::diag::unit;
        int64_t mm = m, nn = n, ldaa = lda, ldbb = ldb, gs = batchCount;
        oneapi::mkl::blas::column_major::trsm_batch(
            *q, &sd, &ul, &tr, &dg, &mm, &nn, &al, hA.data(), &ldaa, hB.data(), &ldbb, 1, &gs);
    } else {
        int ka = (side == 0) ? m : n;
        for (int b = 0; b < batchCount; ++b) {
            auto matA = fetch_mat<double>(*q, hA[b], ka, ka, lda);
            auto matB = fetch_mat<double>(*q, hB[b], m, n, ldb);
            host_trsm_cm<double>(side, uplo, trans, diag, m, n, al, matA.data(), ka, matB.data(), m);
            store_mat<double>(*q, hB[b], m, n, ldb, matB);
        }
    }
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasDtrsmBatched")
}

cublasStatus_t cublasZtrsmBatched(
    cublasHandle_t handle, int side, int uplo, int trans, int diag,
    int m, int n, const void* alpha, const void* const A[], int lda,
    void* const B[], int ldb, int batchCount)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || !A || !B || m < 0 || n < 0 || batchCount < 0) return CUBLAS_STATUS_INVALID_VALUE;
    if (m == 0 || n == 0 || batchCount == 0) return CUBLAS_STATUS_SUCCESS;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    auto al = read_scalar_raw<std::complex<double>>(*q, alpha, handle->pointer_mode);
    auto hA = read_ptr_array<const std::complex<double>>(*q, reinterpret_cast<const std::complex<double>* const*>(A), batchCount);
    auto hB = read_ptr_array<std::complex<double>>(*q, reinterpret_cast<std::complex<double>* const*>(B), batchCount);
    if (device_has_fp64()) {
        auto sd = (side == 0) ? oneapi::mkl::side::left : oneapi::mkl::side::right;
        auto ul = (uplo == 0) ? oneapi::mkl::uplo::lower : oneapi::mkl::uplo::upper;
        auto tr = to_mkl_trans(trans);
        auto dg = (diag == 0) ? oneapi::mkl::diag::nonunit : oneapi::mkl::diag::unit;
        int64_t mm = m, nn = n, ldaa = lda, ldbb = ldb, gs = batchCount;
        oneapi::mkl::blas::column_major::trsm_batch(
            *q, &sd, &ul, &tr, &dg, &mm, &nn, &al, hA.data(), &ldaa, hB.data(), &ldbb, 1, &gs);
    } else {
        int ka = (side == 0) ? m : n;
        for (int b = 0; b < batchCount; ++b) {
            auto matA = fetch_mat<std::complex<double>>(*q, hA[b], ka, ka, lda);
            auto matB = fetch_mat<std::complex<double>>(*q, hB[b], m, n, ldb);
            host_trsm_cm<std::complex<double>>(side, uplo, trans, diag, m, n, al, matA.data(), ka, matB.data(), m);
            store_mat<std::complex<double>>(*q, hB[b], m, n, ldb, matB);
        }
    }
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasZtrsmBatched")
}

/* =========================================================================
 * LAPACK-Style Batched Solvers (GETRF / GETRS / GEQRF / GELS)
 * ========================================================================= */
cublasStatus_t cublasSgetrfBatched(cublasHandle_t handle, int n, float* const Aarray[], int lda, int* PivotArray, int* infoArray, int batchSize) {
    CUBLAS_TRY return do_getrf_batched<float>(handle, n, Aarray, lda, PivotArray, infoArray, batchSize); CUBLAS_CATCH("cublasSgetrfBatched")
}
cublasStatus_t cublasDgetrfBatched(cublasHandle_t handle, int n, double* const Aarray[], int lda, int* PivotArray, int* infoArray, int batchSize) {
    CUBLAS_TRY return do_getrf_batched<double>(handle, n, Aarray, lda, PivotArray, infoArray, batchSize); CUBLAS_CATCH("cublasDgetrfBatched")
}
cublasStatus_t cublasCgetrfBatched(cublasHandle_t handle, int n, void* const Aarray[], int lda, int* PivotArray, int* infoArray, int batchSize) {
    CUBLAS_TRY return do_getrf_batched<std::complex<float>>(handle, n, reinterpret_cast<std::complex<float>* const*>(Aarray), lda, PivotArray, infoArray, batchSize); CUBLAS_CATCH("cublasCgetrfBatched")
}
cublasStatus_t cublasZgetrfBatched(cublasHandle_t handle, int n, void* const Aarray[], int lda, int* PivotArray, int* infoArray, int batchSize) {
    CUBLAS_TRY return do_getrf_batched<std::complex<double>>(handle, n, reinterpret_cast<std::complex<double>* const*>(Aarray), lda, PivotArray, infoArray, batchSize); CUBLAS_CATCH("cublasZgetrfBatched")
}

cublasStatus_t cublasSgetrsBatched(cublasHandle_t handle, int trans, int n, int nrhs, const float* const Aarray[], int lda, const int* devIpiv, float* const Barray[], int ldb, int* info, int batchSize) {
    CUBLAS_TRY return do_getrs_batched<float>(handle, trans, n, nrhs, Aarray, lda, devIpiv, Barray, ldb, info, batchSize); CUBLAS_CATCH("cublasSgetrsBatched")
}
cublasStatus_t cublasDgetrsBatched(cublasHandle_t handle, int trans, int n, int nrhs, const double* const Aarray[], int lda, const int* devIpiv, double* const Barray[], int ldb, int* info, int batchSize) {
    CUBLAS_TRY return do_getrs_batched<double>(handle, trans, n, nrhs, Aarray, lda, devIpiv, Barray, ldb, info, batchSize); CUBLAS_CATCH("cublasDgetrsBatched")
}
cublasStatus_t cublasCgetrsBatched(cublasHandle_t handle, int trans, int n, int nrhs, const void* const Aarray[], int lda, const int* devIpiv, void* const Barray[], int ldb, int* info, int batchSize) {
    CUBLAS_TRY return do_getrs_batched<std::complex<float>>(handle, trans, n, nrhs, reinterpret_cast<const std::complex<float>* const*>(Aarray), lda, devIpiv, reinterpret_cast<std::complex<float>* const*>(Barray), ldb, info, batchSize); CUBLAS_CATCH("cublasCgetrsBatched")
}
cublasStatus_t cublasZgetrsBatched(cublasHandle_t handle, int trans, int n, int nrhs, const void* const Aarray[], int lda, const int* devIpiv, void* const Barray[], int ldb, int* info, int batchSize) {
    CUBLAS_TRY return do_getrs_batched<std::complex<double>>(handle, trans, n, nrhs, reinterpret_cast<const std::complex<double>* const*>(Aarray), lda, devIpiv, reinterpret_cast<std::complex<double>* const*>(Barray), ldb, info, batchSize); CUBLAS_CATCH("cublasZgetrsBatched")
}

cublasStatus_t cublasSgeqrfBatched(cublasHandle_t handle, int m, int n, float* const Aarray[], int lda, float* const TauArray[], int* info, int batchSize) {
    CUBLAS_TRY return do_geqrf_batched<float>(handle, m, n, Aarray, lda, TauArray, info, batchSize); CUBLAS_CATCH("cublasSgeqrfBatched")
}
cublasStatus_t cublasDgeqrfBatched(cublasHandle_t handle, int m, int n, double* const Aarray[], int lda, double* const TauArray[], int* info, int batchSize) {
    CUBLAS_TRY return do_geqrf_batched<double>(handle, m, n, Aarray, lda, TauArray, info, batchSize); CUBLAS_CATCH("cublasDgeqrfBatched")
}
cublasStatus_t cublasCgeqrfBatched(cublasHandle_t handle, int m, int n, void* const Aarray[], int lda, void* const TauArray[], int* info, int batchSize) {
    CUBLAS_TRY return do_geqrf_batched<std::complex<float>>(handle, m, n, reinterpret_cast<std::complex<float>* const*>(Aarray), lda, reinterpret_cast<std::complex<float>* const*>(TauArray), info, batchSize); CUBLAS_CATCH("cublasCgeqrfBatched")
}
cublasStatus_t cublasZgeqrfBatched(cublasHandle_t handle, int m, int n, void* const Aarray[], int lda, void* const TauArray[], int* info, int batchSize) {
    CUBLAS_TRY return do_geqrf_batched<std::complex<double>>(handle, m, n, reinterpret_cast<std::complex<double>* const*>(Aarray), lda, reinterpret_cast<std::complex<double>* const*>(TauArray), info, batchSize); CUBLAS_CATCH("cublasZgeqrfBatched")
}

cublasStatus_t cublasSgelsBatched(cublasHandle_t handle, int trans, int m, int n, int nrhs, float* const Aarray[], int lda, float* const Carray[], int ldc, int* info, int* devInfoArray, int batchSize) {
    CUBLAS_TRY return do_gels_batched<float>(handle, trans, m, n, nrhs, Aarray, lda, Carray, ldc, info, devInfoArray, batchSize); CUBLAS_CATCH("cublasSgelsBatched")
}
cublasStatus_t cublasDgelsBatched(cublasHandle_t handle, int trans, int m, int n, int nrhs, double* const Aarray[], int lda, double* const Carray[], int ldc, int* info, int* devInfoArray, int batchSize) {
    CUBLAS_TRY return do_gels_batched<double>(handle, trans, m, n, nrhs, Aarray, lda, Carray, ldc, info, devInfoArray, batchSize); CUBLAS_CATCH("cublasDgelsBatched")
}
cublasStatus_t cublasCgelsBatched(cublasHandle_t handle, int trans, int m, int n, int nrhs, void* const Aarray[], int lda, void* const Carray[], int ldc, int* info, int* devInfoArray, int batchSize) {
    CUBLAS_TRY return do_gels_batched<std::complex<float>>(handle, trans, m, n, nrhs, reinterpret_cast<std::complex<float>* const*>(Aarray), lda, reinterpret_cast<std::complex<float>* const*>(Carray), ldc, info, devInfoArray, batchSize); CUBLAS_CATCH("cublasCgelsBatched")
}
cublasStatus_t cublasZgelsBatched(cublasHandle_t handle, int trans, int m, int n, int nrhs, void* const Aarray[], int lda, void* const Carray[], int ldc, int* info, int* devInfoArray, int batchSize) {
    CUBLAS_TRY return do_gels_batched<std::complex<double>>(handle, trans, m, n, nrhs, reinterpret_cast<std::complex<double>* const*>(Aarray), lda, reinterpret_cast<std::complex<double>* const*>(Carray), ldc, info, devInfoArray, batchSize); CUBLAS_CATCH("cublasZgelsBatched")
}

/* =========================================================================
 * Extra ORT / CUDA 13 Parity Exports (cublasDgeam, cublas{S,D}getriBatched)
 * ========================================================================= */
cublasStatus_t cublasDgeam(
    cublasHandle_t handle, int transa, int transb,
    int m, int n,
    const double* alpha, const double* A, int lda,
    const double* beta, const double* B, int ldb,
    double* C, int ldc)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || !beta || !C) return CUBLAS_STATUS_INVALID_VALUE;
    if (m < 0 || n < 0 || !is_valid_op(transa) || !is_valid_op(transb))
        return CUBLAS_STATUS_INVALID_VALUE;
    if (m == 0 || n == 0) return CUBLAS_STATUS_SUCCESS;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    double a = read_scalar<double>(*q, alpha, handle->pointer_mode);
    double b = read_scalar<double>(*q, beta, handle->pointer_mode);
    if (device_has_fp64() && a != 0.0 && b != 0.0 && A && B) {
        oneapi::mkl::blas::column_major::omatadd(
            *q, to_mkl_trans(transa), to_mkl_trans(transb),
            m, n, a, A, lda, b, B, ldb, C, ldc);
        return CUBLAS_STATUS_SUCCESS;
    }
    std::vector<double> hA, hB;
    if (a != 0.0 && A) {
        int ar = (transa == CUBLAS_OP_N) ? m : n;
        int ac = (transa == CUBLAS_OP_N) ? n : m;
        hA = fetch_mat<double>(*q, A, ar, ac, lda);
    }
    if (b != 0.0 && B) {
        int br = (transb == CUBLAS_OP_N) ? m : n;
        int bc = (transb == CUBLAS_OP_N) ? n : m;
        hB = fetch_mat<double>(*q, B, br, bc, ldb);
    }
    std::vector<double> hC(static_cast<size_t>(m) * n, 0.0);
    int ar = (transa == CUBLAS_OP_N) ? m : n;
    int br = (transb == CUBLAS_OP_N) ? m : n;
    bool ta = (transa != CUBLAS_OP_N);
    bool tb = (transb != CUBLAS_OP_N);
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < m; ++i) {
            double v = 0.0;
            if (!hA.empty()) v += a * hA[ta ? static_cast<size_t>(i) * ar + j : static_cast<size_t>(j) * ar + i];
            if (!hB.empty()) v += b * hB[tb ? static_cast<size_t>(i) * br + j : static_cast<size_t>(j) * br + i];
            hC[static_cast<size_t>(j) * m + i] = v;
        }
    }
    store_mat<double>(*q, C, m, n, ldc, hC);
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasDgeam")
}

cublasStatus_t cublasSgetriBatched(
    cublasHandle_t handle, int n, const float* const Aarray[], int lda,
    const int* PivotArray, float* const Carray[], int ldc, int* infoArray, int batchSize)
{
    CUBLAS_TRY return do_getri_batched<float>(handle, n, Aarray, lda, PivotArray, Carray, ldc, infoArray, batchSize);
    CUBLAS_CATCH("cublasSgetriBatched")
}

cublasStatus_t cublasDgetriBatched(
    cublasHandle_t handle, int n, const double* const Aarray[], int lda,
    const int* PivotArray, double* const Carray[], int ldc, int* infoArray, int batchSize)
{
    CUBLAS_TRY return do_getri_batched<double>(handle, n, Aarray, lda, PivotArray, Carray, ldc, infoArray, batchSize);
    CUBLAS_CATCH("cublasDgetriBatched")
}

/* =========================================================================
 * Extra torch 2.5.1+cu124 / cusolverMg64_11 Parity Exports (#104)
 * ========================================================================= */
cublasStatus_t cublasSetAtomicsMode(cublasHandle_t handle, int mode) {
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    handle->atomics_mode = mode;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasDaxpy_v2(
    cublasHandle_t handle, int n, const double* alpha,
    const double* x, int incx, double* y, int incy)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha) return CUBLAS_STATUS_INVALID_VALUE;
    if (n <= 0) return CUBLAS_STATUS_SUCCESS;
    if (!x || !y) return CUBLAS_STATUS_INVALID_VALUE;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    double a = read_scalar<double>(*q, alpha, handle->pointer_mode);
    if (a == 0.0) return CUBLAS_STATUS_SUCCESS;
    if (device_has_fp64()) {
        oneapi::mkl::blas::column_major::axpy(*q, n, a, x, incx, y, incy);
    } else {
        auto hx = fetch_vec<double>(*q, x, n, incx);
        auto hy = fetch_vec<double>(*q, y, n, incy);
        for (int i = 0; i < n; ++i) hy[static_cast<size_t>(i)] += a * hx[static_cast<size_t>(i)];
        store_vec<double>(*q, y, n, incy, hy);
    }
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasDaxpy_v2")
}

cublasStatus_t cublasCaxpy_v2(
    cublasHandle_t handle, int n, const void* alpha,
    const void* x, int incx, void* y, int incy)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha) return CUBLAS_STATUS_INVALID_VALUE;
    if (n <= 0) return CUBLAS_STATUS_SUCCESS;
    if (!x || !y) return CUBLAS_STATUS_INVALID_VALUE;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    auto a = read_scalar_raw<std::complex<float>>(*q, alpha, handle->pointer_mode);
    oneapi::mkl::blas::column_major::axpy(
        *q, n, a, static_cast<const std::complex<float>*>(x), incx,
        static_cast<std::complex<float>*>(y), incy);
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasCaxpy_v2")
}

cublasStatus_t cublasZaxpy_v2(
    cublasHandle_t handle, int n, const void* alpha,
    const void* x, int incx, void* y, int incy)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha) return CUBLAS_STATUS_INVALID_VALUE;
    if (n <= 0) return CUBLAS_STATUS_SUCCESS;
    if (!x || !y) return CUBLAS_STATUS_INVALID_VALUE;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    auto a = read_scalar_raw<std::complex<double>>(*q, alpha, handle->pointer_mode);
    if (scalar_traits<std::complex<double>>::is_zero(a)) return CUBLAS_STATUS_SUCCESS;
    auto* zx = static_cast<const std::complex<double>*>(x);
    auto* zy = static_cast<std::complex<double>*>(y);
    if (device_has_fp64()) {
        oneapi::mkl::blas::column_major::axpy(*q, n, a, zx, incx, zy, incy);
    } else {
        auto hx = fetch_vec<std::complex<double>>(*q, zx, n, incx);
        auto hy = fetch_vec<std::complex<double>>(*q, zy, n, incy);
        for (int i = 0; i < n; ++i) hy[static_cast<size_t>(i)] += a * hx[static_cast<size_t>(i)];
        store_vec<std::complex<double>>(*q, zy, n, incy, hy);
    }
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasZaxpy_v2")
}

cublasStatus_t cublasCgeam(
    cublasHandle_t handle, int transa, int transb,
    int m, int n,
    const void* alpha, const void* A, int lda,
    const void* beta, const void* B, int ldb,
    void* C, int ldc)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || !beta || !C) return CUBLAS_STATUS_INVALID_VALUE;
    if (m < 0 || n < 0 || !is_valid_op(transa) || !is_valid_op(transb))
        return CUBLAS_STATUS_INVALID_VALUE;
    if (m == 0 || n == 0) return CUBLAS_STATUS_SUCCESS;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    auto a = read_scalar_raw<std::complex<float>>(*q, alpha, handle->pointer_mode);
    auto b = read_scalar_raw<std::complex<float>>(*q, beta, handle->pointer_mode);
    bool az = scalar_traits<std::complex<float>>::is_zero(a);
    bool bz = scalar_traits<std::complex<float>>::is_zero(b);
    auto* cA = static_cast<const std::complex<float>*>(A);
    auto* cB = static_cast<const std::complex<float>*>(B);
    auto* cC = static_cast<std::complex<float>*>(C);
    if (!az && !bz && cA && cB) {
        oneapi::mkl::blas::column_major::omatadd(
            *q, to_mkl_trans(transa), to_mkl_trans(transb),
            m, n, a, cA, lda, b, cB, ldb, cC, ldc);
        return CUBLAS_STATUS_SUCCESS;
    }
    auto hA = (!az && cA) ? fetch_mat<std::complex<float>>(*q, cA, (transa == CUBLAS_OP_N) ? m : n, (transa == CUBLAS_OP_N) ? n : m, lda) : std::vector<std::complex<float>>{};
    auto hB = (!bz && cB) ? fetch_mat<std::complex<float>>(*q, cB, (transb == CUBLAS_OP_N) ? m : n, (transb == CUBLAS_OP_N) ? n : m, ldb) : std::vector<std::complex<float>>{};
    std::vector<std::complex<float>> hC(static_cast<size_t>(m) * n, {0.f, 0.f});
    int ar = (transa == CUBLAS_OP_N) ? m : n;
    int br = (transb == CUBLAS_OP_N) ? m : n;
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < m; ++i) {
            std::complex<float> v(0.f, 0.f);
            if (!hA.empty()) {
                auto av = (transa == CUBLAS_OP_N) ? hA[static_cast<size_t>(j) * ar + i] : hA[static_cast<size_t>(i) * ar + j];
                if (transa == CUBLAS_OP_C) av = std::conj(av);
                v += a * av;
            }
            if (!hB.empty()) {
                auto bv = (transb == CUBLAS_OP_N) ? hB[static_cast<size_t>(j) * br + i] : hB[static_cast<size_t>(i) * br + j];
                if (transb == CUBLAS_OP_C) bv = std::conj(bv);
                v += b * bv;
            }
            hC[static_cast<size_t>(j) * m + i] = v;
        }
    }
    store_mat<std::complex<float>>(*q, cC, m, n, ldc, hC);
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasCgeam")
}

cublasStatus_t cublasZgeam(
    cublasHandle_t handle, int transa, int transb,
    int m, int n,
    const void* alpha, const void* A, int lda,
    const void* beta, const void* B, int ldb,
    void* C, int ldc)
{
    CUBLAS_TRY
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || !beta || !C) return CUBLAS_STATUS_INVALID_VALUE;
    if (m < 0 || n < 0 || !is_valid_op(transa) || !is_valid_op(transb))
        return CUBLAS_STATUS_INVALID_VALUE;
    if (m == 0 || n == 0) return CUBLAS_STATUS_SUCCESS;
    sycl::queue* q = get_sycl_queue_for_stream(handle->stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;
    auto a = read_scalar_raw<std::complex<double>>(*q, alpha, handle->pointer_mode);
    auto b = read_scalar_raw<std::complex<double>>(*q, beta, handle->pointer_mode);
    bool az = scalar_traits<std::complex<double>>::is_zero(a);
    bool bz = scalar_traits<std::complex<double>>::is_zero(b);
    auto* zA = static_cast<const std::complex<double>*>(A);
    auto* zB = static_cast<const std::complex<double>*>(B);
    auto* zC = static_cast<std::complex<double>*>(C);
    if (device_has_fp64() && !az && !bz && zA && zB) {
        oneapi::mkl::blas::column_major::omatadd(
            *q, to_mkl_trans(transa), to_mkl_trans(transb),
            m, n, a, zA, lda, b, zB, ldb, zC, ldc);
        return CUBLAS_STATUS_SUCCESS;
    }
    auto hA = (!az && zA) ? fetch_mat<std::complex<double>>(*q, zA, (transa == CUBLAS_OP_N) ? m : n, (transa == CUBLAS_OP_N) ? n : m, lda) : std::vector<std::complex<double>>{};
    auto hB = (!bz && zB) ? fetch_mat<std::complex<double>>(*q, zB, (transb == CUBLAS_OP_N) ? m : n, (transb == CUBLAS_OP_N) ? n : m, ldb) : std::vector<std::complex<double>>{};
    std::vector<std::complex<double>> hC(static_cast<size_t>(m) * n, {0.0, 0.0});
    int ar = (transa == CUBLAS_OP_N) ? m : n;
    int br = (transb == CUBLAS_OP_N) ? m : n;
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < m; ++i) {
            std::complex<double> v(0.0, 0.0);
            if (!hA.empty()) {
                auto av = (transa == CUBLAS_OP_N) ? hA[static_cast<size_t>(j) * ar + i] : hA[static_cast<size_t>(i) * ar + j];
                if (transa == CUBLAS_OP_C) av = std::conj(av);
                v += a * av;
            }
            if (!hB.empty()) {
                auto bv = (transb == CUBLAS_OP_N) ? hB[static_cast<size_t>(j) * br + i] : hB[static_cast<size_t>(i) * br + j];
                if (transb == CUBLAS_OP_C) bv = std::conj(bv);
                v += b * bv;
            }
            hC[static_cast<size_t>(j) * m + i] = v;
        }
    }
    store_mat<std::complex<double>>(*q, zC, m, n, ldc, hC);
    return CUBLAS_STATUS_SUCCESS;
    CUBLAS_CATCH("cublasZgeam")
}

cublasStatus_t cublasSdgmm(cublasHandle_t handle, int mode, int m, int n, const float* A, int lda, const float* x, int incx, float* C, int ldc) {
    CUBLAS_TRY return do_dgmm_impl<float>(handle, mode, m, n, A, lda, x, incx, C, ldc); CUBLAS_CATCH("cublasSdgmm")
}
cublasStatus_t cublasDdgmm(cublasHandle_t handle, int mode, int m, int n, const double* A, int lda, const double* x, int incx, double* C, int ldc) {
    CUBLAS_TRY return do_dgmm_impl<double>(handle, mode, m, n, A, lda, x, incx, C, ldc); CUBLAS_CATCH("cublasDdgmm")
}
cublasStatus_t cublasCdgmm(cublasHandle_t handle, int mode, int m, int n, const void* A, int lda, const void* x, int incx, void* C, int ldc) {
    CUBLAS_TRY return do_dgmm_impl<std::complex<float>>(handle, mode, m, n, A, lda, x, incx, C, ldc); CUBLAS_CATCH("cublasCdgmm")
}
cublasStatus_t cublasZdgmm(cublasHandle_t handle, int mode, int m, int n, const void* A, int lda, const void* x, int incx, void* C, int ldc) {
    CUBLAS_TRY return do_dgmm_impl<std::complex<double>>(handle, mode, m, n, A, lda, x, incx, C, ldc); CUBLAS_CATCH("cublasZdgmm")
}
cublasStatus_t cublasSger_v2(cublasHandle_t handle, int m, int n, const float* alpha, const float* x, int incx, const float* y, int incy, float* A, int lda) {
    CUBLAS_TRY return do_ger_impl<float>(handle, m, n, alpha, x, incx, y, incy, A, lda, false); CUBLAS_CATCH("cublasSger_v2")
}
cublasStatus_t cublasDger_v2(cublasHandle_t handle, int m, int n, const double* alpha, const double* x, int incx, const double* y, int incy, double* A, int lda) {
    CUBLAS_TRY return do_ger_impl<double>(handle, m, n, alpha, x, incx, y, incy, A, lda, false); CUBLAS_CATCH("cublasDger_v2")
}
cublasStatus_t cublasCgeru_v2(cublasHandle_t handle, int m, int n, const void* alpha, const void* x, int incx, const void* y, int incy, void* A, int lda) {
    CUBLAS_TRY return do_ger_impl<std::complex<float>>(handle, m, n, alpha, x, incx, y, incy, A, lda, false); CUBLAS_CATCH("cublasCgeru_v2")
}
cublasStatus_t cublasCgerc_v2(cublasHandle_t handle, int m, int n, const void* alpha, const void* x, int incx, const void* y, int incy, void* A, int lda) {
    CUBLAS_TRY return do_ger_impl<std::complex<float>>(handle, m, n, alpha, x, incx, y, incy, A, lda, true); CUBLAS_CATCH("cublasCgerc_v2")
}
cublasStatus_t cublasZgeru_v2(cublasHandle_t handle, int m, int n, const void* alpha, const void* x, int incx, const void* y, int incy, void* A, int lda) {
    CUBLAS_TRY return do_ger_impl<std::complex<double>>(handle, m, n, alpha, x, incx, y, incy, A, lda, false); CUBLAS_CATCH("cublasZgeru_v2")
}
cublasStatus_t cublasZgerc_v2(cublasHandle_t handle, int m, int n, const void* alpha, const void* x, int incx, const void* y, int incy, void* A, int lda) {
    CUBLAS_TRY return do_ger_impl<std::complex<double>>(handle, m, n, alpha, x, incx, y, incy, A, lda, true); CUBLAS_CATCH("cublasZgerc_v2")
}
cublasStatus_t cublasCscal_v2(cublasHandle_t handle, int n, const void* alpha, void* x, int incx) {
    CUBLAS_TRY return do_scal_complex_impl<std::complex<float>>(handle, n, alpha, x, incx); CUBLAS_CATCH("cublasCscal_v2")
}
cublasStatus_t cublasZscal_v2(cublasHandle_t handle, int n, const void* alpha, void* x, int incx) {
    CUBLAS_TRY return do_scal_complex_impl<std::complex<double>>(handle, n, alpha, x, incx); CUBLAS_CATCH("cublasZscal_v2")
}
cublasStatus_t cublasCsyrk_v2(cublasHandle_t handle, int uplo, int trans, int n, int k, const void* alpha, const void* A, int lda, const void* beta, void* C, int ldc) {
    CUBLAS_TRY return do_syrk_complex_impl<std::complex<float>>(handle, uplo, trans, n, k, alpha, A, lda, beta, C, ldc); CUBLAS_CATCH("cublasCsyrk_v2")
}
cublasStatus_t cublasZsyrk_v2(cublasHandle_t handle, int uplo, int trans, int n, int k, const void* alpha, const void* A, int lda, const void* beta, void* C, int ldc) {
    CUBLAS_TRY return do_syrk_complex_impl<std::complex<double>>(handle, uplo, trans, n, k, alpha, A, lda, beta, C, ldc); CUBLAS_CATCH("cublasZsyrk_v2")
}
cublasStatus_t cublasDasum_v2(cublasHandle_t handle, int n, const double* x, int incx, double* result) {
    CUBLAS_TRY return do_asum_impl<double, double>(handle, n, x, incx, result); CUBLAS_CATCH("cublasDasum_v2")
}
cublasStatus_t cublasScasum_v2(cublasHandle_t handle, int n, const void* x, int incx, float* result) {
    CUBLAS_TRY return do_asum_impl<std::complex<float>, float>(handle, n, x, incx, result); CUBLAS_CATCH("cublasScasum_v2")
}
cublasStatus_t cublasDzasum_v2(cublasHandle_t handle, int n, const void* x, int incx, double* result) {
    CUBLAS_TRY return do_asum_impl<std::complex<double>, double>(handle, n, x, incx, result); CUBLAS_CATCH("cublasDzasum_v2")
}
cublasStatus_t cublasDnrm2_v2(cublasHandle_t handle, int n, const double* x, int incx, double* result) {
    CUBLAS_TRY return do_nrm2_impl<double, double>(handle, n, x, incx, result); CUBLAS_CATCH("cublasDnrm2_v2")
}
cublasStatus_t cublasScnrm2_v2(cublasHandle_t handle, int n, const void* x, int incx, float* result) {
    CUBLAS_TRY return do_nrm2_impl<std::complex<float>, float>(handle, n, x, incx, result); CUBLAS_CATCH("cublasScnrm2_v2")
}
cublasStatus_t cublasDznrm2_v2(cublasHandle_t handle, int n, const void* x, int incx, double* result) {
    CUBLAS_TRY return do_nrm2_impl<std::complex<double>, double>(handle, n, x, incx, result); CUBLAS_CATCH("cublasDznrm2_v2")
}
cublasStatus_t cublasIsamin_v2(cublasHandle_t handle, int n, const float* x, int incx, int* result) {
    CUBLAS_TRY return do_amin_impl<float>(handle, n, x, incx, result); CUBLAS_CATCH("cublasIsamin_v2")
}
cublasStatus_t cublasIdamin_v2(cublasHandle_t handle, int n, const double* x, int incx, int* result) {
    CUBLAS_TRY return do_amin_impl<double>(handle, n, x, incx, result); CUBLAS_CATCH("cublasIdamin_v2")
}
cublasStatus_t cublasIcamin_v2(cublasHandle_t handle, int n, const void* x, int incx, int* result) {
    CUBLAS_TRY return do_amin_impl<std::complex<float>>(handle, n, x, incx, result); CUBLAS_CATCH("cublasIcamin_v2")
}
cublasStatus_t cublasIzamin_v2(cublasHandle_t handle, int n, const void* x, int incx, int* result) {
    CUBLAS_TRY return do_amin_impl<std::complex<double>>(handle, n, x, incx, result); CUBLAS_CATCH("cublasIzamin_v2")
}
cublasStatus_t cublasSsbmv_v2(cublasHandle_t handle, int uplo, int n, int k, const float* alpha, const float* A, int lda, const float* x, int incx, const float* beta, float* y, int incy) {
    CUBLAS_TRY return do_sbmv_impl<float>(handle, uplo, n, k, alpha, A, lda, x, incx, beta, y, incy); CUBLAS_CATCH("cublasSsbmv_v2")
}
cublasStatus_t cublasDsbmv_v2(cublasHandle_t handle, int uplo, int n, int k, const double* alpha, const double* A, int lda, const double* x, int incx, const double* beta, double* y, int incy) {
    CUBLAS_TRY return do_sbmv_impl<double>(handle, uplo, n, k, alpha, A, lda, x, incx, beta, y, incy); CUBLAS_CATCH("cublasDsbmv_v2")
}
cublasStatus_t cublasStpttr(cublasHandle_t handle, int uplo, int n, const float* AP, float* A, int lda) {
    CUBLAS_TRY return do_tpttr_impl<float>(handle, uplo, n, AP, A, lda); CUBLAS_CATCH("cublasStpttr")
}
cublasStatus_t cublasDtpttr(cublasHandle_t handle, int uplo, int n, const double* AP, double* A, int lda) {
    CUBLAS_TRY return do_tpttr_impl<double>(handle, uplo, n, AP, A, lda); CUBLAS_CATCH("cublasDtpttr")
}
cublasStatus_t cublasStrttp(cublasHandle_t handle, int uplo, int n, const float* A, int lda, float* AP) {
    CUBLAS_TRY return do_trttp_impl<float>(handle, uplo, n, A, lda, AP); CUBLAS_CATCH("cublasStrttp")
}
cublasStatus_t cublasDtrttp(cublasHandle_t handle, int uplo, int n, const double* A, int lda, double* AP) {
    CUBLAS_TRY return do_trttp_impl<double>(handle, uplo, n, A, lda, AP); CUBLAS_CATCH("cublasDtrttp")
}
cublasStatus_t cublasCgetriBatched(cublasHandle_t handle, int n, const void* const Aarray[], int lda, const int* PivotArray, void* const Carray[], int ldc, int* infoArray, int batchSize) {
    CUBLAS_TRY return do_getri_batched<std::complex<float>>(handle, n, reinterpret_cast<const std::complex<float>* const*>(Aarray), lda, PivotArray, reinterpret_cast<std::complex<float>* const*>(Carray), ldc, infoArray, batchSize); CUBLAS_CATCH("cublasCgetriBatched")
}
cublasStatus_t cublasZgetriBatched(cublasHandle_t handle, int n, const void* const Aarray[], int lda, const int* PivotArray, void* const Carray[], int ldc, int* infoArray, int batchSize) {
    CUBLAS_TRY return do_getri_batched<std::complex<double>>(handle, n, reinterpret_cast<const std::complex<double>* const*>(Aarray), lda, PivotArray, reinterpret_cast<std::complex<double>* const*>(Carray), ldc, infoArray, batchSize); CUBLAS_CATCH("cublasZgetriBatched")
}

} // extern "C"
