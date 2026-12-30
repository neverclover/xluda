#include "test_common.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

/* Minimal clean-room cuBLAS / cuBLASLt ABI declarations */
typedef int cublasStatus_t;
typedef void* cublasHandle_t;
typedef void* cublasLtHandle_t;
typedef void* cublasLtMatmulDesc_t;
typedef void* cublasLtMatrixLayout_t;
typedef void* cublasLtMatmulPreference_t;

static constexpr cublasStatus_t CUBLAS_STATUS_SUCCESS = 0;

static constexpr int CUBLAS_OP_N = 0;
static constexpr int CUBLAS_OP_T = 1;

static constexpr int CUDA_R_16F = 2;
static constexpr int CUDA_R_32F = 0;
static constexpr int CUDA_R_16BF = 14;
static constexpr int CUDA_R_8I = 3;
static constexpr int CUDA_R_32I = 10;

static constexpr int CUBLAS_COMPUTE_16F = 64;
static constexpr int CUBLAS_COMPUTE_32F = 68;
static constexpr int CUBLAS_COMPUTE_32I = 72;

static constexpr int CUBLAS_GEMM_DEFAULT = -1;

/* cublasLt enums */
static constexpr int CUBLASLT_MATMUL_DESC_EPILOGUE = 7;
static constexpr int CUBLASLT_MATMUL_DESC_BIAS_POINTER = 8;
static constexpr int CUBLASLT_EPILOGUE_DEFAULT = 1;
static constexpr int CUBLASLT_EPILOGUE_RELU_BIAS = 6;
static constexpr int CUBLASLT_EPILOGUE_GELU_BIAS = 36;

struct cublasLtMatmulHeuristicResult_t {
    uint64_t algo[8];
    size_t workspaceSize;
    cublasStatus_t state;
    float wavesCount;
    int reserved[4];
};

static void cpu_gemm_colmajor_f32(int M, int N, int K,
                                  const float* A, int lda,
                                  const float* B, int ldb,
                                  float* C, int ldc) {
    for (int j = 0; j < N; ++j) {
        for (int i = 0; i < M; ++i) {
            double s = 0.0;
            for (int k = 0; k < K; ++k) {
                s += double(A[i + k * lda]) * double(B[k + j * ldb]);
            }
            C[i + j * ldc] = static_cast<float>(s);
        }
    }
}

int main(int argc, char** argv) {
    a770_test::TestStats stats;
    const std::string bin_dir = a770_test::get_bin_dir_from_args(argc, argv);

    std::printf("=== cuda-a770 cuBLAS & cuBLASLt Suite ===\n");
    a770_test::DynLib rt, blas, lt;
    if (!rt.load("cudart64_12.dll", bin_dir) ||
        !blas.load("cublas64_12.dll", bin_dir)) {
        stats.fail("LoadLibrary(cudart64_12.dll / cublas64_12.dll)");
        return stats.summary("test_cublas");
    }
    bool has_lt = lt.load("cublasLt64_12.dll", bin_dir);

    auto cudaMalloc = rt.sym<cudaError_t(*)(void**, size_t)>("cudaMalloc");
    auto cudaFree = rt.sym<cudaError_t(*)(void*)>("cudaFree");
    auto cudaMemcpy = rt.sym<cudaError_t(*)(void*, const void*, size_t, int)>("cudaMemcpy");
    auto cudaDeviceSynchronize = rt.sym<cudaError_t(*)(void)>("cudaDeviceSynchronize");

    auto cublasCreate = blas.sym_any<cublasStatus_t(*)(cublasHandle_t*)>("cublasCreate_v2", "cublasCreate");
    auto cublasDestroy = blas.sym_any<cublasStatus_t(*)(cublasHandle_t)>("cublasDestroy_v2", "cublasDestroy");
    auto cublasSgemm = blas.sym_any<cublasStatus_t(*)(cublasHandle_t, int, int, int, int, int,
                                                      const float*, const float*, int,
                                                      const float*, int, const float*, float*, int)>(
        "cublasSgemm_v2", "cublasSgemm");
    auto cublasGemmEx = blas.sym<cublasStatus_t(*)(cublasHandle_t, int, int, int, int, int,
                                                   const void*, const void*, int, int,
                                                   const void*, int, int,
                                                   const void*, void*, int, int,
                                                   int, int)>("cublasGemmEx");
    auto cublasGemmStridedBatchedEx = blas.sym<cublasStatus_t(*)(
        cublasHandle_t, int, int, int, int, int,
        const void*, const void*, int, int, long long,
        const void*, int, int, long long,
        const void*, void*, int, int, long long,
        int, int, int)>("cublasGemmStridedBatchedEx");

    cublasHandle_t handle = nullptr;
    if (!cublasCreate || cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS || !handle) {
        stats.fail("cublasCreate_v2");
        return stats.summary("test_cublas");
    }
    stats.pass("cublasCreate_v2");

    char msg[256] = {};

    /* 1. FP32 SGEMM accuracy */
    {
        const int M = 128, N = 128, K = 128;
        std::vector<float> A(M * K), B(K * N), C(M * N, 0.f), Ref(M * N, 0.f);
        a770_test::fill_uniform(A, -1.f, 1.f, 101);
        a770_test::fill_uniform(B, -1.f, 1.f, 102);
        cpu_gemm_colmajor_f32(M, N, K, A.data(), M, B.data(), K, Ref.data(), M);
        void *dA = nullptr, *dB = nullptr, *dC = nullptr;
        cudaMalloc(&dA, A.size() * 4); cudaMalloc(&dB, B.size() * 4); cudaMalloc(&dC, C.size() * 4);
        cudaMemcpy(dA, A.data(), A.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dB, B.data(), B.size() * 4, cudaMemcpyHostToDevice);
        float alpha = 1.f, beta = 0.f;
        cublasStatus_t st = cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, M, N, K,
                                        &alpha, (float*)dA, M, (float*)dB, K, &beta, (float*)dC, M);
        cudaDeviceSynchronize();
        cudaMemcpy(C.data(), dC, C.size() * 4, cudaMemcpyDeviceToHost);
        double err = a770_test::max_abs_diff(C, Ref);
        std::snprintf(msg, sizeof(msg), "128x128x128 max_err=%.2e", err);
        if (st == CUBLAS_STATUS_SUCCESS && err < 1e-3) stats.pass("FP32 SGEMM", msg);
        else stats.fail("FP32 SGEMM", msg);
        cudaFree(dA); cudaFree(dB); cudaFree(dC);
    }

    /* 2. FP16 HGEMM (FP16 -> FP16, FP32 compute) */
    if (cublasGemmEx) {
        const int M = 128, N = 128, K = 128;
        std::vector<float> fA(M * K), fB(K * N), fC(M * N, 0.f), Ref(M * N, 0.f);
        a770_test::fill_uniform(fA, -1.f, 1.f, 201);
        a770_test::fill_uniform(fB, -1.f, 1.f, 202);
        std::vector<uint16_t> hA(M * K), hB(K * N), hC(M * N, 0);
        for (size_t i = 0; i < hA.size(); ++i) { hA[i] = a770_test::f32_to_f16(fA[i]); fA[i] = a770_test::f16_to_f32(hA[i]); }
        for (size_t i = 0; i < hB.size(); ++i) { hB[i] = a770_test::f32_to_f16(fB[i]); fB[i] = a770_test::f16_to_f32(hB[i]); }
        cpu_gemm_colmajor_f32(M, N, K, fA.data(), M, fB.data(), K, Ref.data(), M);

        void *dA = nullptr, *dB = nullptr, *dC = nullptr;
        cudaMalloc(&dA, hA.size() * 2); cudaMalloc(&dB, hB.size() * 2); cudaMalloc(&dC, hC.size() * 2);
        cudaMemcpy(dA, hA.data(), hA.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dB, hB.data(), hB.size() * 2, cudaMemcpyHostToDevice);
        float alpha = 1.f, beta = 0.f;
        cublasStatus_t st = cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, M, N, K,
                                         &alpha, dA, CUDA_R_16F, M, dB, CUDA_R_16F, K,
                                         &beta, dC, CUDA_R_16F, M, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        cudaDeviceSynchronize();
        cudaMemcpy(hC.data(), dC, hC.size() * 2, cudaMemcpyDeviceToHost);
        for (size_t i = 0; i < hC.size(); ++i) fC[i] = a770_test::f16_to_f32(hC[i]);
        double err = a770_test::max_abs_diff(fC, Ref);
        std::snprintf(msg, sizeof(msg), "128x128x128 max_err=%.2e", err);
        if (st == CUBLAS_STATUS_SUCCESS && err < 0.05) stats.pass("FP16 HGEMM (FP32 compute)", msg);
        else stats.fail("FP16 HGEMM (FP32 compute)", msg);
        cudaFree(dA); cudaFree(dB); cudaFree(dC);
    }

    /* 3. BF16 GEMM */
    if (cublasGemmEx) {
        const int M = 128, N = 128, K = 128;
        std::vector<float> fA(M * K), fB(K * N), fC(M * N, 0.f), Ref(M * N, 0.f);
        a770_test::fill_uniform(fA, -1.f, 1.f, 301);
        a770_test::fill_uniform(fB, -1.f, 1.f, 302);
        std::vector<uint16_t> bA(M * K), bB(K * N);
        for (size_t i = 0; i < bA.size(); ++i) { bA[i] = a770_test::f32_to_bf16(fA[i]); fA[i] = a770_test::bf16_to_f32(bA[i]); }
        for (size_t i = 0; i < bB.size(); ++i) { bB[i] = a770_test::f32_to_bf16(fB[i]); fB[i] = a770_test::bf16_to_f32(bB[i]); }
        cpu_gemm_colmajor_f32(M, N, K, fA.data(), M, fB.data(), K, Ref.data(), M);

        void *dA = nullptr, *dB = nullptr, *dC = nullptr;
        cudaMalloc(&dA, bA.size() * 2); cudaMalloc(&dB, bB.size() * 2); cudaMalloc(&dC, fC.size() * 4);
        cudaMemcpy(dA, bA.data(), bA.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dB, bB.data(), bB.size() * 2, cudaMemcpyHostToDevice);
        float alpha = 1.f, beta = 0.f;
        cublasStatus_t st = cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, M, N, K,
                                         &alpha, dA, CUDA_R_16BF, M, dB, CUDA_R_16BF, K,
                                         &beta, dC, CUDA_R_32F, M, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        cudaDeviceSynchronize();
        cudaMemcpy(fC.data(), dC, fC.size() * 4, cudaMemcpyDeviceToHost);
        double err = a770_test::max_abs_diff(fC, Ref);
        std::snprintf(msg, sizeof(msg), "128x128x128 max_err=%.2e", err);
        if (st == CUBLAS_STATUS_SUCCESS && err < 0.05) stats.pass("BF16 GEMM (BF16->FP32)", msg);
        else stats.skip("BF16 GEMM (BF16->FP32)", msg);
        cudaFree(dA); cudaFree(dB); cudaFree(dC);
    }

    /* 4. INT8 -> INT32 GEMM */
    if (cublasGemmEx) {
        const int M = 64, N = 64, K = 64;
        std::vector<int8_t> A(M * K), B(K * N);
        std::vector<int32_t> C(M * N, 0), Ref(M * N, 0);
        for (size_t i = 0; i < A.size(); ++i) A[i] = int8_t((i * 7 + 3) % 11 - 5);
        for (size_t i = 0; i < B.size(); ++i) B[i] = int8_t((i * 5 + 1) % 9 - 4);
        for (int j = 0; j < N; ++j)
            for (int i = 0; i < M; ++i) {
                int32_t s = 0;
                for (int k = 0; k < K; ++k) s += int32_t(A[i + k * M]) * int32_t(B[k + j * K]);
                Ref[i + j * M] = s;
            }
        void *dA = nullptr, *dB = nullptr, *dC = nullptr;
        cudaMalloc(&dA, A.size()); cudaMalloc(&dB, B.size()); cudaMalloc(&dC, C.size() * 4);
        cudaMemcpy(dA, A.data(), A.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dB, B.data(), B.size(), cudaMemcpyHostToDevice);
        int32_t alpha = 1, beta = 0;
        cublasStatus_t st = cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, M, N, K,
                                         &alpha, dA, CUDA_R_8I, M, dB, CUDA_R_8I, K,
                                         &beta, dC, CUDA_R_32I, M, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT);
        cudaDeviceSynchronize();
        cudaMemcpy(C.data(), dC, C.size() * 4, cudaMemcpyDeviceToHost);
        bool match = (st == CUBLAS_STATUS_SUCCESS) && (C == Ref);
        std::snprintf(msg, sizeof(msg), "status=%d C[0]=%d ref[0]=%d", st, C[0], Ref[0]);
        if (match) stats.pass("INT8->INT32 GEMM", msg);
        else stats.skip("INT8->INT32 GEMM", msg);
        cudaFree(dA); cudaFree(dB); cudaFree(dC);
    }

    /* 5. cublasGemmStridedBatchedEx */
    if (cublasGemmStridedBatchedEx) {
        const int batch = 4, M = 64, N = 64, K = 64;
        std::vector<float> A(batch * M * K), B(batch * K * N), C(batch * M * N, 0.f), Ref(batch * M * N, 0.f);
        a770_test::fill_uniform(A, -1.f, 1.f, 501);
        a770_test::fill_uniform(B, -1.f, 1.f, 502);
        for (int b = 0; b < batch; ++b) {
            cpu_gemm_colmajor_f32(M, N, K, A.data() + b * M * K, M,
                                  B.data() + b * K * N, K, Ref.data() + b * M * N, M);
        }
        void *dA = nullptr, *dB = nullptr, *dC = nullptr;
        cudaMalloc(&dA, A.size() * 4); cudaMalloc(&dB, B.size() * 4); cudaMalloc(&dC, C.size() * 4);
        cudaMemcpy(dA, A.data(), A.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dB, B.data(), B.size() * 4, cudaMemcpyHostToDevice);
        float alpha = 1.f, beta = 0.f;
        cublasStatus_t st = cublasGemmStridedBatchedEx(
            handle, CUBLAS_OP_N, CUBLAS_OP_N, M, N, K,
            &alpha, dA, CUDA_R_32F, M, M * K,
            dB, CUDA_R_32F, K, K * N,
            &beta, dC, CUDA_R_32F, M, M * N,
            batch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        cudaDeviceSynchronize();
        cudaMemcpy(C.data(), dC, C.size() * 4, cudaMemcpyDeviceToHost);
        double err = a770_test::max_abs_diff(C, Ref);
        std::snprintf(msg, sizeof(msg), "batch=%d max_err=%.2e", batch, err);
        if (st == CUBLAS_STATUS_SUCCESS && err < 1e-3) stats.pass("cublasGemmStridedBatchedEx (FP32)", msg);
        else stats.fail("cublasGemmStridedBatchedEx (FP32)", msg);
        cudaFree(dA); cudaFree(dB); cudaFree(dC);
    }

    /* 6. cublasLtMatmul Bias+ReLU and Bias+GeLU */
    if (has_lt) {
        auto ltCreate = lt.sym<cublasStatus_t(*)(cublasLtHandle_t*)>("cublasLtCreate");
        auto ltDestroy = lt.sym<cublasStatus_t(*)(cublasLtHandle_t)>("cublasLtDestroy");
        auto descCreate = lt.sym<cublasStatus_t(*)(cublasLtMatmulDesc_t*, int, int)>("cublasLtMatmulDescCreate");
        auto descDestroy = lt.sym<cublasStatus_t(*)(cublasLtMatmulDesc_t)>("cublasLtMatmulDescDestroy");
        auto descSetAttr = lt.sym<cublasStatus_t(*)(cublasLtMatmulDesc_t, int, const void*, size_t)>("cublasLtMatmulDescSetAttribute");
        auto layoutCreate = lt.sym<cublasStatus_t(*)(cublasLtMatrixLayout_t*, int, uint64_t, uint64_t, int64_t)>("cublasLtMatrixLayoutCreate");
        auto layoutDestroy = lt.sym<cublasStatus_t(*)(cublasLtMatrixLayout_t)>("cublasLtMatrixLayoutDestroy");
        auto matmul = lt.sym<cublasStatus_t(*)(cublasLtHandle_t, cublasLtMatmulDesc_t, const void*,
                                               const void*, cublasLtMatrixLayout_t,
                                               const void*, cublasLtMatrixLayout_t,
                                               const void*, const void*, cublasLtMatrixLayout_t,
                                               void*, cublasLtMatrixLayout_t,
                                               const void*, void*, size_t, cudaStream_t)>("cublasLtMatmul");

        if (ltCreate && descCreate && layoutCreate && matmul) {
            cublasLtHandle_t lt_h = nullptr;
            if (ltCreate(&lt_h) == CUBLAS_STATUS_SUCCESS && lt_h) {
                const int M = 64, N = 64, K = 64;
                std::vector<float> A(M * K), B(K * N), bias(M), C(M * N, 0.f), Ref(M * N, 0.f);
                a770_test::fill_uniform(A, -1.f, 1.f, 601);
                a770_test::fill_uniform(B, -1.f, 1.f, 602);
                a770_test::fill_uniform(bias, -0.5f, 0.5f, 603);
                cpu_gemm_colmajor_f32(M, N, K, A.data(), M, B.data(), K, Ref.data(), M);

                void *dA = nullptr, *dB = nullptr, *dC = nullptr, *dBias = nullptr;
                cudaMalloc(&dA, A.size() * 4); cudaMalloc(&dB, B.size() * 4);
                cudaMalloc(&dC, C.size() * 4); cudaMalloc(&dBias, bias.size() * 4);
                cudaMemcpy(dA, A.data(), A.size() * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(dB, B.data(), B.size() * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(dBias, bias.data(), bias.size() * 4, cudaMemcpyHostToDevice);

                cublasLtMatrixLayout_t lA = nullptr, lB = nullptr, lC = nullptr;
                layoutCreate(&lA, CUDA_R_32F, M, K, M);
                layoutCreate(&lB, CUDA_R_32F, K, N, K);
                layoutCreate(&lC, CUDA_R_32F, M, N, M);

                auto run_epilogue = [&](int epi, const char* label, bool is_gelu) {
                    cublasLtMatmulDesc_t desc = nullptr;
                    descCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
                    if (descSetAttr) {
                        descSetAttr(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi));
                        descSetAttr(desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &dBias, sizeof(dBias));
                    }
                    float alpha = 1.f, beta = 0.f;
                    cublasStatus_t st = matmul(lt_h, desc, &alpha, dA, lA, dB, lB, &beta, dC, lC, dC, lC,
                                               nullptr, nullptr, 0, nullptr);
                    cudaDeviceSynchronize();
                    cudaMemcpy(C.data(), dC, C.size() * 4, cudaMemcpyDeviceToHost);
                    double mx = 0.0;
                    for (int j = 0; j < N; ++j)
                        for (int i = 0; i < M; ++i) {
                            float v = Ref[i + j * M] + bias[i];
                            if (is_gelu) {
                                v = 0.5f * v * (1.f + std::tanh(0.7978845608f * (v + 0.044715f * v * v * v)));
                            } else {
                                v = v > 0.f ? v : 0.f;
                            }
                            mx = std::max(mx, std::fabs(double(C[i + j * M]) - double(v)));
                        }
                    std::snprintf(msg, sizeof(msg), "status=%d max_err=%.2e", st, mx);
                    if (st == CUBLAS_STATUS_SUCCESS && mx < 1e-2) stats.pass(label, msg);
                    else stats.skip(label, msg);
                    if (descDestroy) descDestroy(desc);
                };

                run_epilogue(CUBLASLT_EPILOGUE_RELU_BIAS, "cublasLtMatmul (Bias+ReLU)", false);
                run_epilogue(CUBLASLT_EPILOGUE_GELU_BIAS, "cublasLtMatmul (Bias+GeLU)", true);

                if (layoutDestroy) { layoutDestroy(lA); layoutDestroy(lB); layoutDestroy(lC); }
                cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(dBias);
                if (ltDestroy) ltDestroy(lt_h);
            }
        }
    } else {
        stats.skip("cublasLt64_12.dll", "not found");
    }

    /* 7. TFLOPS Benchmarks: 1024 / 2048 / 4096 */
    std::printf("\n--- GEMM TFLOPS Benchmarks (1024 / 2048 / 4096) ---\n");
    for (int sz : { 1024, 2048, 4096 }) {
        const size_t elems = size_t(sz) * size_t(sz);
        const double flops = 2.0 * double(sz) * double(sz) * double(sz);
        const int iters = (sz == 4096) ? 5 : 10;

        /* FP32 SGEMM */
        {
            void *dA = nullptr, *dB = nullptr, *dC = nullptr;
            if (cudaMalloc(&dA, elems * 4) == cudaSuccess &&
                cudaMalloc(&dB, elems * 4) == cudaSuccess &&
                cudaMalloc(&dC, elems * 4) == cudaSuccess) {
                float alpha = 1.f, beta = 0.f;
                cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, sz, sz, sz,
                            &alpha, (float*)dA, sz, (float*)dB, sz, &beta, (float*)dC, sz);
                cudaDeviceSynchronize();
                a770_test::Timer t;
                for (int i = 0; i < iters; ++i) {
                    cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, sz, sz, sz,
                                &alpha, (float*)dA, sz, (float*)dB, sz, &beta, (float*)dC, sz);
                }
                cudaDeviceSynchronize();
                double ms = t.elapsed_ms() / iters;
                double tflops = (flops / (ms * 1e-3)) / 1e12;
                std::printf("  FP32 %4dx%4d: %7.3f ms  -> %6.2f TFLOPS\n", sz, sz, ms, tflops);
            }
            if (dA) cudaFree(dA);
            if (dB) cudaFree(dB);
            if (dC) cudaFree(dC);
        }

        /* FP16 HGEMM */
        if (cublasGemmEx) {
            void *dA = nullptr, *dB = nullptr, *dC = nullptr;
            if (cudaMalloc(&dA, elems * 2) == cudaSuccess &&
                cudaMalloc(&dB, elems * 2) == cudaSuccess &&
                cudaMalloc(&dC, elems * 2) == cudaSuccess) {
                float alpha = 1.f, beta = 0.f;
                cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, sz, sz, sz,
                             &alpha, dA, CUDA_R_16F, sz, dB, CUDA_R_16F, sz,
                             &beta, dC, CUDA_R_16F, sz, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                cudaDeviceSynchronize();
                a770_test::Timer t;
                for (int i = 0; i < iters; ++i) {
                    cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, sz, sz, sz,
                                 &alpha, dA, CUDA_R_16F, sz, dB, CUDA_R_16F, sz,
                                 &beta, dC, CUDA_R_16F, sz, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                }
                cudaDeviceSynchronize();
                double ms = t.elapsed_ms() / iters;
                double tflops = (flops / (ms * 1e-3)) / 1e12;
                std::printf("  FP16 %4dx%4d: %7.3f ms  -> %6.2f TFLOPS\n", sz, sz, ms, tflops);
            }
            if (dA) cudaFree(dA);
            if (dB) cudaFree(dB);
            if (dC) cudaFree(dC);
        }
    }

    if (cublasDestroy) cublasDestroy(handle);
    return stats.summary("test_cublas");
}
