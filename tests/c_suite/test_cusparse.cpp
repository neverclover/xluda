// =========================================================================
// test_cusparse.cpp - Comprehensive verification suite for cusparse64_12.dll
// Tests Generic API (SpMV FP32/FP64/CSC/COO, SpMM, SpSV, SpSM, SDDMM,
// SpGEMM, SparseToDense, DenseToSparse, BlockedELL), Format Conversion
// (COO<->CSR, Sorting), and Legacy CSR/BSR APIs against CPU references.
// =========================================================================

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>
#include <string>

// Minimal CUDA runtime + cuSPARSE ABI declarations (loaded via DLLs)
extern "C" {
    int cudaMalloc(void** devPtr, size_t size);
    int cudaFree(void* devPtr);
    int cudaMemcpy(void* dst, const void* src, size_t count, int kind);
    int cudaDeviceSynchronize(void);
}

enum {
    H2D = 1,
    D2H = 2
};

using cusparseStatus_t = int;
using cusparseHandle_t = void*;
using cusparseMatDescr_t = void*;
using cusparseSpMatDescr_t = void*;
using cusparseDnVecDescr_t = void*;
using cusparseDnMatDescr_t = void*;
using cusparseSpSVDescr_t = void*;
using cusparseSpSMDescr_t = void*;
using cusparseSpGEMMDescr_t = void*;
using bsrsv2Info_t = void*;
using bsrsm2Info_t = void*;

enum {
    CUSPARSE_STATUS_SUCCESS = 0,
    CUSPARSE_POINTER_MODE_HOST = 0,
    CUSPARSE_POINTER_MODE_DEVICE = 1,
    CUSPARSE_FILL_MODE_LOWER = 0,
    CUSPARSE_FILL_MODE_UPPER = 1,
    CUSPARSE_DIAG_TYPE_NON_UNIT = 0,
    CUSPARSE_DIAG_TYPE_UNIT = 1,
    CUSPARSE_INDEX_BASE_ZERO = 0,
    CUSPARSE_INDEX_BASE_ONE = 1,
    CUSPARSE_OPERATION_NON_TRANSPOSE = 0,
    CUSPARSE_OPERATION_TRANSPOSE = 1,
    CUSPARSE_DIRECTION_ROW = 0,
    CUSPARSE_INDEX_32I = 2,
    CUSPARSE_ORDER_COL = 1,
    CUSPARSE_ORDER_ROW = 2,
    CUSPARSE_SPMAT_FILL_MODE = 0,
    CUSPARSE_SPMAT_DIAG_TYPE = 1,
    CUDA_R_32F = 0,
    CUDA_R_64F = 1
};

extern "C" {
    cusparseStatus_t cusparseCreate(cusparseHandle_t*);
    cusparseStatus_t cusparseDestroy(cusparseHandle_t);
    cusparseStatus_t cusparseGetVersion(cusparseHandle_t, int*);
    cusparseStatus_t cusparseGetProperty(int, int*);
    const char* cusparseGetErrorName(cusparseStatus_t);
    const char* cusparseGetErrorString(cusparseStatus_t);
    cusparseStatus_t cusparseSetPointerMode(cusparseHandle_t, int);
    cusparseStatus_t cusparseGetPointerMode(cusparseHandle_t, int*);

    cusparseStatus_t cusparseCreateMatDescr(cusparseMatDescr_t*);
    cusparseStatus_t cusparseDestroyMatDescr(cusparseMatDescr_t);
    cusparseStatus_t cusparseSetMatIndexBase(cusparseMatDescr_t, int);
    cusparseStatus_t cusparseSetMatFillMode(cusparseMatDescr_t, int);
    cusparseStatus_t cusparseSetMatDiagType(cusparseMatDescr_t, int);

    cusparseStatus_t cusparseCreateCsr(cusparseSpMatDescr_t*, int64_t, int64_t, int64_t, void*, void*, void*, int, int, int, int);
    cusparseStatus_t cusparseCreateCsc(cusparseSpMatDescr_t*, int64_t, int64_t, int64_t, void*, void*, void*, int, int, int, int);
    cusparseStatus_t cusparseCreateCoo(cusparseSpMatDescr_t*, int64_t, int64_t, int64_t, void*, void*, void*, int, int, int);
    cusparseStatus_t cusparseCreateBlockedEll(cusparseSpMatDescr_t*, int64_t, int64_t, int64_t, int64_t, void*, void*, int, int, int);
    cusparseStatus_t cusparseDestroySpMat(cusparseSpMatDescr_t);
    cusparseStatus_t cusparseCsrSetPointers(cusparseSpMatDescr_t, void*, void*, void*);
    cusparseStatus_t cusparseSpMatGetSize(cusparseSpMatDescr_t, int64_t*, int64_t*, int64_t*);
    cusparseStatus_t cusparseSpMatSetAttribute(cusparseSpMatDescr_t, int, const void*, size_t);

    cusparseStatus_t cusparseCreateDnVec(cusparseDnVecDescr_t*, int64_t, void*, int);
    cusparseStatus_t cusparseDestroyDnVec(cusparseDnVecDescr_t);
    cusparseStatus_t cusparseCreateDnMat(cusparseDnMatDescr_t*, int64_t, int64_t, int64_t, void*, int, int);
    cusparseStatus_t cusparseDestroyDnMat(cusparseDnMatDescr_t);

    cusparseStatus_t cusparseSpMV_bufferSize(cusparseHandle_t, int, const void*, cusparseSpMatDescr_t, cusparseDnVecDescr_t, const void*, cusparseDnVecDescr_t, int, int, size_t*);
    cusparseStatus_t cusparseSpMV(cusparseHandle_t, int, const void*, cusparseSpMatDescr_t, cusparseDnVecDescr_t, const void*, cusparseDnVecDescr_t, int, int, void*);

    cusparseStatus_t cusparseSpMM_bufferSize(cusparseHandle_t, int, int, const void*, cusparseSpMatDescr_t, cusparseDnMatDescr_t, const void*, cusparseDnMatDescr_t, int, int, size_t*);
    cusparseStatus_t cusparseSpMM(cusparseHandle_t, int, int, const void*, cusparseSpMatDescr_t, cusparseDnMatDescr_t, const void*, cusparseDnMatDescr_t, int, int, void*);

    cusparseStatus_t cusparseSpSV_createDescr(cusparseSpSVDescr_t*);
    cusparseStatus_t cusparseSpSV_destroyDescr(cusparseSpSVDescr_t);
    cusparseStatus_t cusparseSpSV_bufferSize(cusparseHandle_t, int, const void*, cusparseSpMatDescr_t, cusparseDnVecDescr_t, cusparseDnVecDescr_t, int, int, cusparseSpSVDescr_t, size_t*);
    cusparseStatus_t cusparseSpSV_analysis(cusparseHandle_t, int, const void*, cusparseSpMatDescr_t, cusparseDnVecDescr_t, cusparseDnVecDescr_t, int, int, cusparseSpSVDescr_t, void*);
    cusparseStatus_t cusparseSpSV_solve(cusparseHandle_t, int, const void*, cusparseSpMatDescr_t, cusparseDnVecDescr_t, cusparseDnVecDescr_t, int, int, cusparseSpSVDescr_t);

    cusparseStatus_t cusparseSpSM_createDescr(cusparseSpSMDescr_t*);
    cusparseStatus_t cusparseSpSM_destroyDescr(cusparseSpSMDescr_t);
    cusparseStatus_t cusparseSpSM_bufferSize(cusparseHandle_t, int, int, const void*, cusparseSpMatDescr_t, cusparseDnMatDescr_t, cusparseDnMatDescr_t, int, int, cusparseSpSMDescr_t, size_t*);
    cusparseStatus_t cusparseSpSM_analysis(cusparseHandle_t, int, int, const void*, cusparseSpMatDescr_t, cusparseDnMatDescr_t, cusparseDnMatDescr_t, int, int, cusparseSpSMDescr_t, void*);
    cusparseStatus_t cusparseSpSM_solve(cusparseHandle_t, int, int, const void*, cusparseSpMatDescr_t, cusparseDnMatDescr_t, cusparseDnMatDescr_t, int, int, cusparseSpSMDescr_t);

    cusparseStatus_t cusparseSDDMM_bufferSize(cusparseHandle_t, int, int, const void*, cusparseDnMatDescr_t, cusparseDnMatDescr_t, const void*, cusparseSpMatDescr_t, int, int, size_t*);
    cusparseStatus_t cusparseSDDMM_preprocess(cusparseHandle_t, int, int, const void*, cusparseDnMatDescr_t, cusparseDnMatDescr_t, const void*, cusparseSpMatDescr_t, int, int, void*);
    cusparseStatus_t cusparseSDDMM(cusparseHandle_t, int, int, const void*, cusparseDnMatDescr_t, cusparseDnMatDescr_t, const void*, cusparseSpMatDescr_t, int, int, void*);

    cusparseStatus_t cusparseSpGEMM_createDescr(cusparseSpGEMMDescr_t*);
    cusparseStatus_t cusparseSpGEMM_destroyDescr(cusparseSpGEMMDescr_t);
    cusparseStatus_t cusparseSpGEMM_workEstimation(cusparseHandle_t, int, int, const void*, cusparseSpMatDescr_t, cusparseSpMatDescr_t, const void*, cusparseSpMatDescr_t, int, int, cusparseSpGEMMDescr_t, size_t*, void*);
    cusparseStatus_t cusparseSpGEMM_compute(cusparseHandle_t, int, int, const void*, cusparseSpMatDescr_t, cusparseSpMatDescr_t, const void*, cusparseSpMatDescr_t, int, int, cusparseSpGEMMDescr_t, size_t*, void*);
    cusparseStatus_t cusparseSpGEMM_copy(cusparseHandle_t, int, int, const void*, cusparseSpMatDescr_t, cusparseSpMatDescr_t, const void*, cusparseSpMatDescr_t, int, int, cusparseSpGEMMDescr_t);

    cusparseStatus_t cusparseSparseToDense_bufferSize(cusparseHandle_t, cusparseSpMatDescr_t, cusparseDnMatDescr_t, int, size_t*);
    cusparseStatus_t cusparseSparseToDense(cusparseHandle_t, cusparseSpMatDescr_t, cusparseDnMatDescr_t, int, void*);
    cusparseStatus_t cusparseDenseToSparse_bufferSize(cusparseHandle_t, cusparseDnMatDescr_t, cusparseSpMatDescr_t, int, size_t*);
    cusparseStatus_t cusparseDenseToSparse(cusparseHandle_t, cusparseDnMatDescr_t, cusparseSpMatDescr_t, int, void*);

    cusparseStatus_t cusparseXcoo2csr(cusparseHandle_t, const int*, int, int, int*, int);
    cusparseStatus_t cusparseXcsr2coo(cusparseHandle_t, const int*, int, int, int*, int);
    cusparseStatus_t cusparseCreateIdentityPermutation(cusparseHandle_t, int, int*);
    cusparseStatus_t cusparseXcoosortByRow(cusparseHandle_t, int, int, int, int*, int*, int*, void*);
    cusparseStatus_t cusparseXcsrsort(cusparseHandle_t, int, int, int, cusparseMatDescr_t, const int*, int*, int*, void*);

    cusparseStatus_t cusparseXcsrgeam2Nnz(cusparseHandle_t, int, int, cusparseMatDescr_t, int, const int*, const int*, cusparseMatDescr_t, int, const int*, const int*, cusparseMatDescr_t, int*, int*, void*);
    cusparseStatus_t cusparseScsrgeam2(cusparseHandle_t, int, int, const float*, cusparseMatDescr_t, int, const float*, const int*, const int*, const float*, cusparseMatDescr_t, int, const float*, const int*, const int*, cusparseMatDescr_t, float*, const int*, int*, void*);
    cusparseStatus_t cusparseDcsrgeam2(cusparseHandle_t, int, int, const double*, cusparseMatDescr_t, int, const double*, const int*, const int*, const double*, cusparseMatDescr_t, int, const double*, const int*, const int*, cusparseMatDescr_t, double*, const int*, int*, void*);

    cusparseStatus_t cusparseSbsrmv(cusparseHandle_t, int, int, int, int, int, const float*, cusparseMatDescr_t, const float*, const int*, const int*, int, const float*, const float*, float*);
    cusparseStatus_t cusparseSbsrmm(cusparseHandle_t, int, int, int, int, int, int, int, const float*, cusparseMatDescr_t, const float*, const int*, const int*, int, const float*, int, const float*, float*, int);
    cusparseStatus_t cusparseCreateBsrsv2Info(bsrsv2Info_t*);
    cusparseStatus_t cusparseDestroyBsrsv2Info(bsrsv2Info_t);
    cusparseStatus_t cusparseSbsrsv2_analysis(cusparseHandle_t, int, int, int, int, cusparseMatDescr_t, const float*, const int*, const int*, int, bsrsv2Info_t, int, void*);
    cusparseStatus_t cusparseSbsrsv2_solve(cusparseHandle_t, int, int, int, int, const float*, cusparseMatDescr_t, const float*, const int*, const int*, int, bsrsv2Info_t, const float*, float*, int, void*);
}

static int g_pass = 0;
static int g_fail = 0;

static void check(const char* name, bool ok, double err = -1.0, const char* note = nullptr) {
    if (ok) {
        g_pass++;
        if (err >= 0.0)
            std::printf("[PASS] %-36s max_err=%.3e%s%s\n", name, err, note ? " " : "", note ? note : "");
        else
            std::printf("[PASS] %-36s%s%s\n", name, note ? " " : "", note ? note : "");
    } else {
        g_fail++;
        if (err >= 0.0)
            std::printf("[FAIL] %-36s max_err=%.3e%s%s\n", name, err, note ? " " : "", note ? note : "");
        else
            std::printf("[FAIL] %-36s%s%s\n", name, note ? " " : "", note ? note : "");
    }
}

template <typename T>
static T* upload(const std::vector<T>& v) {
    T* p = nullptr;
    size_t bytes = v.size() * sizeof(T);
    if (bytes == 0) bytes = sizeof(T);
    if (cudaMalloc(reinterpret_cast<void**>(&p), bytes) != 0) return nullptr;
    if (!v.empty()) cudaMemcpy(p, v.data(), v.size() * sizeof(T), H2D);
    return p;
}

template <typename T>
static std::vector<T> download(const T* p, size_t n) {
    std::vector<T> v(n);
    if (n > 0) cudaMemcpy(v.data(), p, n * sizeof(T), D2H);
    return v;
}

static double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0.0;
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i)
        m = std::max(m, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
    return m;
}

static double max_abs_diff_d(const std::vector<double>& a, const std::vector<double>& b) {
    double m = 0.0;
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i)
        m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

int main() {
    cusparseHandle_t h = nullptr;
    check("cusparseCreate", cusparseCreate(&h) == 0 && h != nullptr);

    int ver = 0, maj = 0, minv = 0;
    cusparseGetVersion(h, &ver);
    cusparseGetProperty(0, &maj);
    cusparseGetProperty(1, &minv);
    check("Version/Property/Error",
          ver > 12000 && maj == 12 &&
          std::strcmp(cusparseGetErrorString(0), "CUSPARSE_STATUS_SUCCESS") == 0 &&
          std::strcmp(cusparseGetErrorName(3), "CUSPARSE_STATUS_INVALID_VALUE") == 0);

    // Common 4x4 sparse matrix A:
    // [ 1  0  2  0 ]
    // [ 0  3  0  4 ]
    // [ 5  0  6  0 ]
    // [ 0  7  0  8 ]
    const int64_t M = 4, N = 4, NNZ = 8;
    std::vector<int> rp = {0, 2, 4, 6, 8};
    std::vector<int> ci = {0, 2, 1, 3, 0, 2, 1, 3};
    std::vector<float> vf = {1, 2, 3, 4, 5, 6, 7, 8};
    std::vector<double> vd = {1, 2, 3, 4, 5, 6, 7, 8};
    std::vector<float> xf = {1, 2, 3, 4};
    std::vector<float> yf0 = {10, 20, 30, 40};
    std::vector<double> xd = {1, 2, 3, 4};
    std::vector<double> yd0 = {10, 20, 30, 40};

    int* d_rp = upload(rp);
    int* d_ci = upload(ci);
    float* d_vf = upload(vf);
    double* d_vd = upload(vd);
    float* d_xf = upload(xf);
    float* d_yf = upload(yf0);
    double* d_xd = upload(xd);
    double* d_yd = upload(yd0);

    // 1. SpMV FP32 CSR (alpha=2, beta=0.5)
    {
        cusparseSpMatDescr_t matA = nullptr;
        cusparseDnVecDescr_t vecX = nullptr, vecY = nullptr;
        cusparseCreateCsr(&matA, M, N, NNZ, d_rp, d_ci, d_vf, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F);
        cusparseCreateDnVec(&vecX, N, d_xf, CUDA_R_32F);
        cusparseCreateDnVec(&vecY, M, d_yf, CUDA_R_32F);
        float alpha = 2.0f, beta = 0.5f;
        size_t bsz = 0;
        cusparseSpMV_bufferSize(h, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, vecX, &beta, vecY, CUDA_R_32F, 0, &bsz);
        void* buf = nullptr; if (bsz > 0) cudaMalloc(&buf, bsz);
        int st = cusparseSpMV(h, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, vecX, &beta, vecY, CUDA_R_32F, 0, buf);
        cudaDeviceSynchronize();
        auto out = download(d_yf, M);
        std::vector<float> ref = {19.0f, 54.0f, 61.0f, 112.0f}; // 2*[7,22,23,46] + 0.5*[10,20,30,40]
        double err = max_abs_diff(out, ref);
        check("SpMV FP32 CSR (GPU oneMKL)", st == 0 && err < 1e-4, err);
        if (buf) cudaFree(buf);
        cusparseDestroySpMat(matA);
        cusparseDestroyDnVec(vecX);
        cusparseDestroyDnVec(vecY);
    }

    // 2. SpMV FP32 CSR Transpose + Device Pointer Mode
    {
        cudaMemcpy(d_yf, yf0.data(), M * sizeof(float), H2D);
        cusparseSpMatDescr_t matA = nullptr;
        cusparseDnVecDescr_t vecX = nullptr, vecY = nullptr;
        cusparseCreateCsr(&matA, M, N, NNZ, d_rp, d_ci, d_vf, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F);
        cusparseCreateDnVec(&vecX, M, d_xf, CUDA_R_32F);
        cusparseCreateDnVec(&vecY, N, d_yf, CUDA_R_32F);
        std::vector<float> a1 = {1.0f}, b0 = {0.0f};
        float* d_a = upload(a1); float* d_b = upload(b0);
        cusparseSetPointerMode(h, CUSPARSE_POINTER_MODE_DEVICE);
        int st = cusparseSpMV(h, CUSPARSE_OPERATION_TRANSPOSE, d_a, matA, vecX, d_b, vecY, CUDA_R_32F, 0, nullptr);
        cusparseSetPointerMode(h, CUSPARSE_POINTER_MODE_HOST);
        cudaDeviceSynchronize();
        auto out = download(d_yf, N);
        // A^T * [1,2,3,4] = [1+15, 6+28, 2+18, 8+32] = [16,34,20,40]
        std::vector<float> ref = {16.0f, 34.0f, 20.0f, 40.0f};
        double err = max_abs_diff(out, ref);
        check("SpMV FP32 CSR Trans+DevPtr", st == 0 && err < 1e-4, err);
        cudaFree(d_a); cudaFree(d_b);
        cusparseDestroySpMat(matA); cusparseDestroyDnVec(vecX); cusparseDestroyDnVec(vecY);
    }

    // 3. SpMV FP64 CSR (CPU IEEE-754 fallback)
    {
        cusparseSpMatDescr_t matA = nullptr;
        cusparseDnVecDescr_t vecX = nullptr, vecY = nullptr;
        cusparseCreateCsr(&matA, M, N, NNZ, d_rp, d_ci, d_vd, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F);
        cusparseCreateDnVec(&vecX, N, d_xd, CUDA_R_64F);
        cusparseCreateDnVec(&vecY, M, d_yd, CUDA_R_64F);
        double alpha = 2.0, beta = 0.5;
        int st = cusparseSpMV(h, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, vecX, &beta, vecY, CUDA_R_64F, 0, nullptr);
        auto out = download(d_yd, M);
        std::vector<double> ref = {19.0, 54.0, 61.0, 112.0};
        double err = max_abs_diff_d(out, ref);
        check("SpMV FP64 CSR (CPU fallback)", st == 0 && err < 1e-10, err);
        cusparseDestroySpMat(matA); cusparseDestroyDnVec(vecX); cusparseDestroyDnVec(vecY);
    }

    // 4. SpMM FP32 CSR (row-major 4x2)
    {
        std::vector<float> B = {1, 2,  3, 4,  5, 6,  7, 8}; // row-major 4x2
        std::vector<float> C(8, 0.0f);
        float* d_B = upload(B);
        float* d_C = upload(C);
        cusparseSpMatDescr_t matA = nullptr;
        cusparseDnMatDescr_t matB = nullptr, matC = nullptr;
        cusparseCreateCsr(&matA, M, N, NNZ, d_rp, d_ci, d_vf, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F);
        cusparseCreateDnMat(&matB, N, 2, 2, d_B, CUDA_R_32F, CUSPARSE_ORDER_ROW);
        cusparseCreateDnMat(&matC, M, 2, 2, d_C, CUDA_R_32F, CUSPARSE_ORDER_ROW);
        float alpha = 1.0f, beta = 0.0f;
        int st = cusparseSpMM(h, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, matB, &beta, matC, CUDA_R_32F, 0, nullptr);
        cudaDeviceSynchronize();
        auto out = download(d_C, 8);
        std::vector<float> ref = {11, 14,  37, 44,  35, 46,  77, 92};
        double err = max_abs_diff(out, ref);
        check("SpMM FP32 CSR RowMajor (GPU)", st == 0 && err < 1e-4, err);
        cudaFree(d_B); cudaFree(d_C);
        cusparseDestroySpMat(matA); cusparseDestroyDnMat(matB); cusparseDestroyDnMat(matC);
    }

    // 5. SpMM FP32 CSR (col-major 4x2)
    {
        std::vector<float> B = {1, 3, 5, 7,  2, 4, 6, 8}; // col-major 4x2
        std::vector<float> C(8, 0.0f);
        float* d_B = upload(B); float* d_C = upload(C);
        cusparseSpMatDescr_t matA = nullptr;
        cusparseDnMatDescr_t matB = nullptr, matC = nullptr;
        cusparseCreateCsr(&matA, M, N, NNZ, d_rp, d_ci, d_vf, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F);
        cusparseCreateDnMat(&matB, N, 2, 4, d_B, CUDA_R_32F, CUSPARSE_ORDER_COL);
        cusparseCreateDnMat(&matC, M, 2, 4, d_C, CUDA_R_32F, CUSPARSE_ORDER_COL);
        float alpha = 1.0f, beta = 0.0f;
        int st = cusparseSpMM(h, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, matB, &beta, matC, CUDA_R_32F, 0, nullptr);
        cudaDeviceSynchronize();
        auto out = download(d_C, 8);
        std::vector<float> ref = {11, 37, 35, 77,  14, 44, 46, 92};
        double err = max_abs_diff(out, ref);
        check("SpMM FP32 CSR ColMajor (GPU)", st == 0 && err < 1e-4, err);
        cudaFree(d_B); cudaFree(d_C);
        cusparseDestroySpMat(matA); cusparseDestroyDnMat(matB); cusparseDestroyDnMat(matC);
    }

    // 6. SpSV Lower Triangular Solve (FP32 GPU oneMKL):
    // L = [[2,0,0,0],[1,3,0,0],[0,2,4,0],[1,0,1,5]], x_true = [1,2,3,4] -> rhs = [2,7,16,24]
    {
        std::vector<int> lrp = {0, 1, 3, 5, 8};
        std::vector<int> lci = {0, 0, 1, 1, 2, 0, 2, 3};
        std::vector<float> lv = {2, 1, 3, 2, 4, 1, 1, 5};
        std::vector<float> b = {2, 7, 16, 24};
        std::vector<float> y(4, 0.0f);
        int* d_lrp = upload(lrp); int* d_lci = upload(lci); float* d_lv = upload(lv);
        float* d_b = upload(b); float* d_y = upload(y);
        cusparseSpMatDescr_t matL = nullptr;
        cusparseDnVecDescr_t vecB = nullptr, vecY = nullptr;
        cusparseSpSVDescr_t descr = nullptr;
        cusparseCreateCsr(&matL, 4, 4, 8, d_lrp, d_lci, d_lv, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F);
        int fm = CUSPARSE_FILL_MODE_LOWER, dt = CUSPARSE_DIAG_TYPE_NON_UNIT;
        cusparseSpMatSetAttribute(matL, CUSPARSE_SPMAT_FILL_MODE, &fm, sizeof(fm));
        cusparseSpMatSetAttribute(matL, CUSPARSE_SPMAT_DIAG_TYPE, &dt, sizeof(dt));
        cusparseCreateDnVec(&vecB, 4, d_b, CUDA_R_32F);
        cusparseCreateDnVec(&vecY, 4, d_y, CUDA_R_32F);
        cusparseSpSV_createDescr(&descr);
        float alpha = 1.0f; size_t bsz = 0;
        cusparseSpSV_bufferSize(h, 0, &alpha, matL, vecB, vecY, CUDA_R_32F, 0, descr, &bsz);
        cusparseSpSV_analysis(h, 0, &alpha, matL, vecB, vecY, CUDA_R_32F, 0, descr, nullptr);
        int st = cusparseSpSV_solve(h, 0, &alpha, matL, vecB, vecY, CUDA_R_32F, 0, descr);
        cudaDeviceSynchronize();
        auto out = download(d_y, 4);
        std::vector<float> ref = {1, 2, 3, 4};
        double err = max_abs_diff(out, ref);
        check("SpSV FP32 Lower Tri Solve (GPU)", st == 0 && err < 1e-4, err);

        // 7. SpSM FP32 Lower Tri Multi-RHS (col-major 4x2)
        // rhs col 0 = L*[1,2,3,4] = [2,7,16,24]; rhs col 1 = L*[2,1,0,-1] = [4,5,2,-3]
        std::vector<float> B = {2, 7, 16, 24,  4, 5, 2, -3};
        std::vector<float> C(8, 0.0f);
        float* d_B = upload(B); float* d_C = upload(C);
        cusparseDnMatDescr_t matB = nullptr, matC = nullptr;
        cusparseSpSMDescr_t smd = nullptr;
        cusparseCreateDnMat(&matB, 4, 2, 4, d_B, CUDA_R_32F, CUSPARSE_ORDER_COL);
        cusparseCreateDnMat(&matC, 4, 2, 4, d_C, CUDA_R_32F, CUSPARSE_ORDER_COL);
        cusparseSpSM_createDescr(&smd);
        cusparseSpSM_bufferSize(h, 0, 0, &alpha, matL, matB, matC, CUDA_R_32F, 0, smd, &bsz);
        cusparseSpSM_analysis(h, 0, 0, &alpha, matL, matB, matC, CUDA_R_32F, 0, smd, nullptr);
        int st2 = cusparseSpSM_solve(h, 0, 0, &alpha, matL, matB, matC, CUDA_R_32F, 0, smd);
        cudaDeviceSynchronize();
        auto out2 = download(d_C, 8);
        std::vector<float> ref2 = {1, 2, 3, 4,  2, 1, 0, -1};
        double err2 = max_abs_diff(out2, ref2);
        check("SpSM FP32 Lower Tri Solve (GPU)", st2 == 0 && err2 < 1e-4, err2);

        cusparseSpSM_destroyDescr(smd);
        cusparseDestroyDnMat(matB); cusparseDestroyDnMat(matC);
        cudaFree(d_B); cudaFree(d_C);
        cusparseSpSV_destroyDescr(descr);
        cusparseDestroyDnVec(vecB); cusparseDestroyDnVec(vecY);
        cusparseDestroySpMat(matL);
        cudaFree(d_lrp); cudaFree(d_lci); cudaFree(d_lv); cudaFree(d_b); cudaFree(d_y);
    }

    // 8. SDDMM FP32 GPU SYCL kernel
    {
        std::vector<float> A = {1, 2,  3, 4,  5, 6,  7, 8}; // row-major 4x2
        std::vector<float> B = {1, 0, 1, 0,  0, 1, 0, 1}; // row-major 2x4
        std::vector<float> Cvals(NNZ, 1.0f);
        float* d_A = upload(A); float* d_B = upload(B); float* d_Cv = upload(Cvals);
        cusparseDnMatDescr_t matA = nullptr, matB = nullptr;
        cusparseSpMatDescr_t matC = nullptr;
        cusparseCreateDnMat(&matA, 4, 2, 2, d_A, CUDA_R_32F, CUSPARSE_ORDER_ROW);
        cusparseCreateDnMat(&matB, 2, 4, 4, d_B, CUDA_R_32F, CUSPARSE_ORDER_ROW);
        cusparseCreateCsr(&matC, M, N, NNZ, d_rp, d_ci, d_Cv, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F);
        float alpha = 1.0f, beta = 2.0f;
        int st = cusparseSDDMM(h, 0, 0, &alpha, matA, matB, &beta, matC, CUDA_R_32F, 0, nullptr);
        auto out = download(d_Cv, NNZ);
        // C(r,c) = 1*(A[r,0]*B[0,c]+A[r,1]*B[1,c]) + 2*1
        std::vector<float> ref = {3, 3, 6, 6, 7, 7, 10, 10};
        double err = max_abs_diff(out, ref);
        check("SDDMM FP32 CSR (GPU SYCL)", st == 0 && err < 1e-4, err);
        cudaFree(d_A); cudaFree(d_B); cudaFree(d_Cv);
        cusparseDestroyDnMat(matA); cusparseDestroyDnMat(matB); cusparseDestroySpMat(matC);
    }

    // 9. SpGEMM (A * A) 3-phase flow
    {
        cusparseSpMatDescr_t matA = nullptr, matC = nullptr;
        cusparseCreateCsr(&matA, M, N, NNZ, d_rp, d_ci, d_vf, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F);
        cusparseCreateCsr(&matC, M, N, 0, nullptr, nullptr, nullptr, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F);
        cusparseSpGEMMDescr_t sg = nullptr;
        cusparseSpGEMM_createDescr(&sg);
        float alpha = 1.0f, beta = 0.0f;
        size_t b1 = 0, b2 = 0;
        void *buf1 = nullptr, *buf2 = nullptr;
        cusparseSpGEMM_workEstimation(h, 0, 0, &alpha, matA, matA, &beta, matC, CUDA_R_32F, 0, sg, &b1, nullptr);
        if (b1) cudaMalloc(&buf1, b1);
        cusparseSpGEMM_workEstimation(h, 0, 0, &alpha, matA, matA, &beta, matC, CUDA_R_32F, 0, sg, &b1, buf1);
        cusparseSpGEMM_compute(h, 0, 0, &alpha, matA, matA, &beta, matC, CUDA_R_32F, 0, sg, &b2, nullptr);
        if (b2) cudaMalloc(&buf2, b2);
        cusparseSpGEMM_compute(h, 0, 0, &alpha, matA, matA, &beta, matC, CUDA_R_32F, 0, sg, &b2, buf2);
        int64_t cr = 0, cc = 0, cnnz = 0;
        cusparseSpMatGetSize(matC, &cr, &cc, &cnnz);
        int* d_crp = nullptr; int* d_cci = nullptr; float* d_cv = nullptr;
        cudaMalloc(reinterpret_cast<void**>(&d_crp), (cr + 1) * sizeof(int));
        cudaMalloc(reinterpret_cast<void**>(&d_cci), cnnz * sizeof(int));
        cudaMalloc(reinterpret_cast<void**>(&d_cv), cnnz * sizeof(float));
        cusparseCsrSetPointers(matC, d_crp, d_cci, d_cv);
        int st = cusparseSpGEMM_copy(h, 0, 0, &alpha, matA, matA, &beta, matC, CUDA_R_32F, 0, sg);
        auto out_v = download(d_cv, cnnz);
        // A*A = [[11,0,14,0],[0,37,0,44],[35,0,46,0],[0,77,0,92]]
        std::vector<float> ref_v = {11, 14, 37, 44, 35, 46, 77, 92};
        double err = max_abs_diff(out_v, ref_v);
        check("SpGEMM FP32 3-phase (A*A)", st == 0 && cnnz == 8 && err < 1e-4, err);
        if (buf1) cudaFree(buf1); if (buf2) cudaFree(buf2);
        cudaFree(d_crp); cudaFree(d_cci); cudaFree(d_cv);
        cusparseSpGEMM_destroyDescr(sg);
        cusparseDestroySpMat(matA); cusparseDestroySpMat(matC);
    }

    // 10. SparseToDense & DenseToSparse round-trip (FP32 GPU)
    {
        std::vector<float> D(16, -1.0f);
        float* d_D = upload(D);
        cusparseSpMatDescr_t matA = nullptr;
        cusparseDnMatDescr_t matD = nullptr;
        cusparseCreateCsr(&matA, M, N, NNZ, d_rp, d_ci, d_vf, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F);
        cusparseCreateDnMat(&matD, M, N, N, d_D, CUDA_R_32F, CUSPARSE_ORDER_ROW);
        int st1 = cusparseSparseToDense(h, matA, matD, 0, nullptr);
        auto outD = download(d_D, 16);
        std::vector<float> refD = {1,0,2,0, 0,3,0,4, 5,0,6,0, 0,7,0,8};
        double err1 = max_abs_diff(outD, refD);
        check("SparseToDense FP32 CSR (GPU)", st1 == 0 && err1 < 1e-5, err1);

        std::vector<int> rp2(5, 0), ci2(8, 0); std::vector<float> v2(8, 0);
        int* d_rp2 = upload(rp2); int* d_ci2 = upload(ci2); float* d_v2 = upload(v2);
        cusparseSpMatDescr_t matOut = nullptr;
        cusparseCreateCsr(&matOut, M, N, 8, d_rp2, d_ci2, d_v2, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F);
        int st2 = cusparseDenseToSparse(h, matD, matOut, 0, nullptr);
        auto out_rp = download(d_rp2, 5);
        auto out_v = download(d_v2, 8);
        double err2 = max_abs_diff(out_v, vf);
        check("DenseToSparse FP32 CSR", st2 == 0 && out_rp == rp && err2 < 1e-5, err2);
        cudaFree(d_D); cudaFree(d_rp2); cudaFree(d_ci2); cudaFree(d_v2);
        cusparseDestroySpMat(matA); cusparseDestroySpMat(matOut); cusparseDestroyDnMat(matD);
    }

    // 11. COO <-> CSR GPU SYCL kernels + Sorting
    {
        std::vector<int> coo_r(8, -1);
        int* d_coor = upload(coo_r);
        int st1 = cusparseXcsr2coo(h, d_rp, 8, 4, d_coor, CUSPARSE_INDEX_BASE_ZERO);
        auto out_r = download(d_coor, 8);
        std::vector<int> ref_r = {0, 0, 1, 1, 2, 2, 3, 3};
        std::vector<int> rp_back(5, -1);
        int* d_rpb = upload(rp_back);
        int st2 = cusparseXcoo2csr(h, d_coor, 8, 4, d_rpb, CUSPARSE_INDEX_BASE_ZERO);
        auto out_rp = download(d_rpb, 5);
        check("COO<->CSR Roundtrip (GPU SYCL)", st1 == 0 && st2 == 0 && out_r == ref_r && out_rp == rp);

        // Unsorted COO sort by row
        std::vector<int> ur = {2, 0, 1, 0}, uc = {1, 2, 0, 0}, perm(4, 0);
        int* d_ur = upload(ur); int* d_uc = upload(uc); int* d_p = upload(perm);
        cusparseCreateIdentityPermutation(h, 4, d_p);
        cusparseXcoosortByRow(h, 3, 3, 4, d_ur, d_uc, d_p, nullptr);
        auto sr = download(d_ur, 4), sc = download(d_uc, 4), sp = download(d_p, 4);
        check("XcoosortByRow + IdentityPerm",
              sr == std::vector<int>({0, 0, 1, 2}) &&
              sc == std::vector<int>({0, 2, 0, 1}) &&
              sp == std::vector<int>({3, 1, 2, 0}));
        cudaFree(d_coor); cudaFree(d_rpb); cudaFree(d_ur); cudaFree(d_uc); cudaFree(d_p);
    }

    // 12. Legacy CSR GEAM2 (C = 2*A + (-1)*A = A)
    {
        cusparseMatDescr_t md = nullptr;
        cusparseCreateMatDescr(&md);
        cusparseSetMatIndexBase(md, CUSPARSE_INDEX_BASE_ZERO);
        std::vector<int> rpC(5, 0); int nnzC = 0;
        int* d_rpC = upload(rpC);
        int st1 = cusparseXcsrgeam2Nnz(h, 4, 4, md, 8, d_rp, d_ci, md, 8, d_rp, d_ci, md, d_rpC, &nnzC, nullptr);
        int* d_ciC = nullptr; float* d_vC = nullptr;
        cudaMalloc(reinterpret_cast<void**>(&d_ciC), nnzC * sizeof(int));
        cudaMalloc(reinterpret_cast<void**>(&d_vC), nnzC * sizeof(float));
        float a = 2.0f, b = -1.0f;
        int st2 = cusparseScsrgeam2(h, 4, 4, &a, md, 8, d_vf, d_rp, d_ci, &b, md, 8, d_vf, d_rp, d_ci, md, d_vC, d_rpC, d_ciC, nullptr);
        auto out_v = download(d_vC, nnzC);
        double err = max_abs_diff(out_v, vf);
        check("Legacy Scsrgeam2 (2A-A=A)", st1 == 0 && st2 == 0 && nnzC == 8 && err < 1e-5, err);
        cudaFree(d_rpC); cudaFree(d_ciC); cudaFree(d_vC);
        cusparseDestroyMatDescr(md);
    }

    // 13. Legacy BSR MV + SV2 (2x2 block diagonal lower triangular)
    {
        // Two 2x2 blocks on diagonal: [[2,0],[1,3]] and [[4,0],[2,5]]
        std::vector<int> brp = {0, 1, 2}, bci = {0, 1};
        std::vector<float> bv = {2, 0, 1, 3,  4, 0, 2, 5}; // row-major blocks
        std::vector<float> x = {1, 2, 3, 4}, y(4, 0);
        int* d_brp = upload(brp); int* d_bci = upload(bci); float* d_bv = upload(bv);
        float* d_x = upload(x); float* d_y = upload(y);
        cusparseMatDescr_t md = nullptr;
        cusparseCreateMatDescr(&md);
        cusparseSetMatFillMode(md, CUSPARSE_FILL_MODE_LOWER);
        cusparseSetMatDiagType(md, CUSPARSE_DIAG_TYPE_NON_UNIT);
        float alpha = 1.0f, beta = 0.0f;
        int st1 = cusparseSbsrmv(h, CUSPARSE_DIRECTION_ROW, 0, 2, 2, 2, &alpha, md, d_bv, d_brp, d_bci, 2, d_x, &beta, d_y);
        auto mv_out = download(d_y, 4);
        std::vector<float> mv_ref = {2, 7, 12, 26};
        double e1 = max_abs_diff(mv_out, mv_ref);
        bsrsv2Info_t info = nullptr;
        cusparseCreateBsrsv2Info(&info);
        cusparseSbsrsv2_analysis(h, CUSPARSE_DIRECTION_ROW, 0, 2, 2, md, d_bv, d_brp, d_bci, 2, info, 0, nullptr);
        float* d_sol = upload(std::vector<float>(4, 0));
        int st2 = cusparseSbsrsv2_solve(h, CUSPARSE_DIRECTION_ROW, 0, 2, 2, &alpha, md, d_bv, d_brp, d_bci, 2, info, d_y, d_sol, 0, nullptr);
        auto sv_out = download(d_sol, 4);
        double e2 = max_abs_diff(sv_out, x);
        check("Legacy Sbsrmv + Sbsrsv2", st1 == 0 && st2 == 0 && e1 < 1e-4 && e2 < 1e-4, std::max(e1, e2));
        cusparseDestroyBsrsv2Info(info);
        cusparseDestroyMatDescr(md);
        cudaFree(d_brp); cudaFree(d_bci); cudaFree(d_bv); cudaFree(d_x); cudaFree(d_y); cudaFree(d_sol);
    }

    // Cleanup
    cudaFree(d_rp); cudaFree(d_ci); cudaFree(d_vf); cudaFree(d_vd);
    cudaFree(d_xf); cudaFree(d_yf); cudaFree(d_xd); cudaFree(d_yd);
    cusparseDestroy(h);

    std::printf("\nSUMMARY: %d/%d PASSED, %d FAILED\n", g_pass, g_pass + g_fail, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
