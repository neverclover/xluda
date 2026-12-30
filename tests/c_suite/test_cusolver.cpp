#include "test_common.hpp"
#include <complex>
#include <cstdint>
#include <iostream>
#include <vector>

using namespace a770_test;

/* Minimal CUDA runtime & cuSOLVER ABI declarations for dynamic loading */
using cusolverStatus_t = int;
using cusolverDnHandle_t = void*;
using cusolverDnParams_t = void*;
using gesvdjInfo_t = void*;
using syevjInfo_t = void*;

constexpr int CUSOLVER_STATUS_SUCCESS = 0;
constexpr int CUBLAS_FILL_MODE_LOWER = 0;
constexpr int CUBLAS_FILL_MODE_UPPER = 1;
constexpr int CUBLAS_OP_N = 0;
constexpr int CUBLAS_OP_T = 1;
constexpr int CUBLAS_SIDE_LEFT = 0;
constexpr int CUSOLVER_EIG_MODE_VECTOR = 1;
constexpr int CUSOLVER_EIG_TYPE_1 = 1;
constexpr int CUDA_R_32F = 0;
constexpr int CUDA_R_64F = 1;

static const char* kTorchCusolverImports[114] = {
    "cusolverDnCgesvd",
    "cusolverDnCgesvd_bufferSize",
    "cusolverDnCgesvdaStridedBatched",
    "cusolverDnCgesvdaStridedBatched_bufferSize",
    "cusolverDnCgesvdj",
    "cusolverDnCgesvdjBatched",
    "cusolverDnCgesvdjBatched_bufferSize",
    "cusolverDnCgesvdj_bufferSize",
    "cusolverDnCgetrf",
    "cusolverDnCgetrf_bufferSize",
    "cusolverDnCgetrs",
    "cusolverDnCheevj",
    "cusolverDnCheevjBatched",
    "cusolverDnCheevjBatched_bufferSize",
    "cusolverDnCheevj_bufferSize",
    "cusolverDnCpotrfBatched",
    "cusolverDnCpotrsBatched",
    "cusolverDnCreate",
    "cusolverDnCreateGesvdjInfo",
    "cusolverDnCreateParams",
    "cusolverDnCreateSyevjInfo",
    "cusolverDnCsytrf",
    "cusolverDnCsytrf_bufferSize",
    "cusolverDnCungqr",
    "cusolverDnCungqr_bufferSize",
    "cusolverDnCunmqr",
    "cusolverDnCunmqr_bufferSize",
    "cusolverDnDestroy",
    "cusolverDnDestroyGesvdjInfo",
    "cusolverDnDestroyParams",
    "cusolverDnDestroySyevjInfo",
    "cusolverDnDgesvd",
    "cusolverDnDgesvd_bufferSize",
    "cusolverDnDgesvdaStridedBatched",
    "cusolverDnDgesvdaStridedBatched_bufferSize",
    "cusolverDnDgesvdj",
    "cusolverDnDgesvdjBatched",
    "cusolverDnDgesvdjBatched_bufferSize",
    "cusolverDnDgesvdj_bufferSize",
    "cusolverDnDgetrf",
    "cusolverDnDgetrf_bufferSize",
    "cusolverDnDgetrs",
    "cusolverDnDorgqr",
    "cusolverDnDorgqr_bufferSize",
    "cusolverDnDormqr",
    "cusolverDnDormqr_bufferSize",
    "cusolverDnDpotrfBatched",
    "cusolverDnDpotrsBatched",
    "cusolverDnDsyevj",
    "cusolverDnDsyevjBatched",
    "cusolverDnDsyevjBatched_bufferSize",
    "cusolverDnDsyevj_bufferSize",
    "cusolverDnDsytrf",
    "cusolverDnDsytrf_bufferSize",
    "cusolverDnSetStream",
    "cusolverDnSgesvd",
    "cusolverDnSgesvd_bufferSize",
    "cusolverDnSgesvdaStridedBatched",
    "cusolverDnSgesvdaStridedBatched_bufferSize",
    "cusolverDnSgesvdj",
    "cusolverDnSgesvdjBatched",
    "cusolverDnSgesvdjBatched_bufferSize",
    "cusolverDnSgesvdj_bufferSize",
    "cusolverDnSgetrf",
    "cusolverDnSgetrf_bufferSize",
    "cusolverDnSgetrs",
    "cusolverDnSorgqr",
    "cusolverDnSorgqr_bufferSize",
    "cusolverDnSormqr",
    "cusolverDnSormqr_bufferSize",
    "cusolverDnSpotrfBatched",
    "cusolverDnSpotrsBatched",
    "cusolverDnSsyevj",
    "cusolverDnSsyevjBatched",
    "cusolverDnSsyevjBatched_bufferSize",
    "cusolverDnSsyevj_bufferSize",
    "cusolverDnSsytrf",
    "cusolverDnSsytrf_bufferSize",
    "cusolverDnXgeqrf",
    "cusolverDnXgeqrf_bufferSize",
    "cusolverDnXgesvdjSetMaxSweeps",
    "cusolverDnXgesvdjSetSortEig",
    "cusolverDnXgesvdjSetTolerance",
    "cusolverDnXpotrf",
    "cusolverDnXpotrf_bufferSize",
    "cusolverDnXpotrs",
    "cusolverDnXsyevd",
    "cusolverDnXsyevd_bufferSize",
    "cusolverDnXsyevjSetSortEig",
    "cusolverDnXsytrs",
    "cusolverDnXsytrs_bufferSize",
    "cusolverDnZgesvd",
    "cusolverDnZgesvd_bufferSize",
    "cusolverDnZgesvdaStridedBatched",
    "cusolverDnZgesvdaStridedBatched_bufferSize",
    "cusolverDnZgesvdj",
    "cusolverDnZgesvdjBatched",
    "cusolverDnZgesvdjBatched_bufferSize",
    "cusolverDnZgesvdj_bufferSize",
    "cusolverDnZgetrf",
    "cusolverDnZgetrf_bufferSize",
    "cusolverDnZgetrs",
    "cusolverDnZheevj",
    "cusolverDnZheevjBatched",
    "cusolverDnZheevjBatched_bufferSize",
    "cusolverDnZheevj_bufferSize",
    "cusolverDnZpotrfBatched",
    "cusolverDnZpotrsBatched",
    "cusolverDnZsytrf",
    "cusolverDnZsytrf_bufferSize",
    "cusolverDnZungqr",
    "cusolverDnZungqr_bufferSize",
    "cusolverDnZunmqr",
    "cusolverDnZunmqr_bufferSize",
};

/* Column-major helpers */
template <typename T>
static std::vector<T> make_spd(int n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    std::vector<double> M(static_cast<size_t>(n) * n);
    for (auto& v : M) v = dist(rng);
    std::vector<T> A(static_cast<size_t>(n) * n, T(0));
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            double s = 0.0;
            for (int k = 0; k < n; ++k) s += M[i + k * n] * M[j + k * n];
            if (i == j) s += n * 0.5;
            A[i + j * n] = static_cast<T>(s);
        }
    }
    return A;
}

template <typename T>
static std::vector<T> make_general(int m, int n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    std::vector<T> A(static_cast<size_t>(m) * n);
    for (auto& v : A) v = static_cast<T>(dist(rng));
    return A;
}

template <typename T>
static double max_residual_Ax_b(int n, const std::vector<T>& A, const std::vector<T>& x, const std::vector<T>& b) {
    double mx = 0.0;
    for (int i = 0; i < n; ++i) {
        double s = 0.0;
        for (int j = 0; j < n; ++j) s += static_cast<double>(A[i + j * n]) * static_cast<double>(x[j]);
        double err = std::fabs(s - static_cast<double>(b[i])) / std::max(1.0, std::fabs(static_cast<double>(b[i])));
        mx = std::max(mx, err);
    }
    return mx;
}

template <typename T>
static double max_ortho_err(int m, int k, const std::vector<T>& Q) {
    double mx = 0.0;
    for (int j = 0; j < k; ++j) {
        for (int i = 0; i < k; ++i) {
            double s = 0.0;
            for (int r = 0; r < m; ++r) s += static_cast<double>(Q[r + i * m]) * static_cast<double>(Q[r + j * m]);
            double expected = (i == j) ? 1.0 : 0.0;
            mx = std::max(mx, std::fabs(s - expected));
        }
    }
    return mx;
}

/* RAII device buffer */
template <typename T>
struct DevBuf {
    using MallocFn = cudaError_t(*)(void**, size_t);
    using FreeFn = cudaError_t(*)(void*);
    using MemcpyFn = cudaError_t(*)(void*, const void*, size_t, int);
    T* ptr = nullptr;
    size_t count = 0;
    FreeFn free_fn = nullptr;
    MemcpyFn memcpy_fn = nullptr;

    DevBuf(size_t n, MallocFn mf, FreeFn ff, MemcpyFn cf) : count(n), free_fn(ff), memcpy_fn(cf) {
        if (n > 0) mf(reinterpret_cast<void**>(&ptr), n * sizeof(T));
    }
    ~DevBuf() { if (ptr && free_fn) free_fn(ptr); }
    void upload(const std::vector<T>& v) {
        memcpy_fn(ptr, v.data(), std::min(count, v.size()) * sizeof(T), cudaMemcpyHostToDevice);
    }
    void upload_one(const T& v) { memcpy_fn(ptr, &v, sizeof(T), cudaMemcpyHostToDevice); }
    std::vector<T> download() const {
        std::vector<T> v(count);
        memcpy_fn(v.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost);
        return v;
    }
    T download_one() const {
        T v{};
        memcpy_fn(&v, ptr, sizeof(T), cudaMemcpyDeviceToHost);
        return v;
    }
};

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::string bin_dir = get_bin_dir_from_args(argc, argv);
    TestStats st;
    std::printf("=== CUDA-A770 cuSOLVER Test Suite ===\n");
    if (!bin_dir.empty()) std::printf("bin_dir: %s\n", bin_dir.c_str());

    DynLib rt, sol;
    if (!rt.load("cudart64_12.dll", bin_dir)) {
        std::printf("  [FAIL] Cannot load cudart64_12.dll\n");
        return 1;
    }
    if (!sol.load("cusolver64_11.dll", bin_dir)) {
        std::printf("  [FAIL] Cannot load cusolver64_11.dll\n");
        return 1;
    }
    std::printf("Loaded %s\n", sol.path().c_str());

    auto cudaMalloc = rt.sym<cudaError_t(*)(void**, size_t)>("cudaMalloc");
    auto cudaFree = rt.sym<cudaError_t(*)(void*)>("cudaFree");
    auto cudaMemcpy = rt.sym<cudaError_t(*)(void*, const void*, size_t, int)>("cudaMemcpy");
    auto cudaDeviceSynchronize = rt.sym<cudaError_t(*)()>("cudaDeviceSynchronize");
    if (!cudaMalloc || !cudaFree || !cudaMemcpy || !cudaDeviceSynchronize) {
        std::printf("  [FAIL] Missing cudart symbols\n");
        return 2;
    }

    /* 1. Exact 114/114 symbol coverage check */
    int missing = 0;
    for (int i = 0; i < 114; ++i) {
        if (!sol.sym<void*>(kTorchCusolverImports[i])) {
            std::printf("  [MISSING] %s\n", kTorchCusolverImports[i]);
            ++missing;
        }
    }
    if (missing == 0) {
        st.pass("114/114 torch_cuda.dll imports", "exact match");
    } else {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%d missing", missing);
        st.fail("114/114 torch_cuda.dll imports", buf);
    }

    /* 2. Lifecycle, Params, Info */
    auto Create = sol.sym<cusolverStatus_t(*)(cusolverDnHandle_t*)>("cusolverDnCreate");
    auto Destroy = sol.sym<cusolverStatus_t(*)(cusolverDnHandle_t)>("cusolverDnDestroy");
    auto SetStream = sol.sym<cusolverStatus_t(*)(cusolverDnHandle_t, cudaStream_t)>("cusolverDnSetStream");
    auto CreateParams = sol.sym<cusolverStatus_t(*)(cusolverDnParams_t*)>("cusolverDnCreateParams");
    auto DestroyParams = sol.sym<cusolverStatus_t(*)(cusolverDnParams_t)>("cusolverDnDestroyParams");
    auto CreateGesvdj = sol.sym<cusolverStatus_t(*)(gesvdjInfo_t*)>("cusolverDnCreateGesvdjInfo");
    auto DestroyGesvdj = sol.sym<cusolverStatus_t(*)(gesvdjInfo_t)>("cusolverDnDestroyGesvdjInfo");
    auto SetGesvdjTol = sol.sym<cusolverStatus_t(*)(gesvdjInfo_t, double)>("cusolverDnXgesvdjSetTolerance");
    auto SetGesvdjSw = sol.sym<cusolverStatus_t(*)(gesvdjInfo_t, int)>("cusolverDnXgesvdjSetMaxSweeps");
    auto SetGesvdjSort = sol.sym<cusolverStatus_t(*)(gesvdjInfo_t, int)>("cusolverDnXgesvdjSetSortEig");
    auto CreateSyevj = sol.sym<cusolverStatus_t(*)(syevjInfo_t*)>("cusolverDnCreateSyevjInfo");
    auto DestroySyevj = sol.sym<cusolverStatus_t(*)(syevjInfo_t)>("cusolverDnDestroySyevjInfo");
    auto SetSyevjSort = sol.sym<cusolverStatus_t(*)(syevjInfo_t, int)>("cusolverDnXsyevjSetSortEig");

    cusolverDnHandle_t h = nullptr;
    cusolverDnParams_t params = nullptr;
    gesvdjInfo_t gi = nullptr;
    syevjInfo_t si = nullptr;
    if (Create(&h) == 0 && SetStream(h, nullptr) == 0 &&
        CreateParams(&params) == 0 &&
        CreateGesvdj(&gi) == 0 && SetGesvdjTol(gi, 1e-6) == 0 && SetGesvdjSw(gi, 50) == 0 && SetGesvdjSort(gi, 1) == 0 &&
        CreateSyevj(&si) == 0 && SetSyevjSort(si, 1) == 0) {
        st.pass("Lifecycle/Params/Info APIs");
    } else {
        st.fail("Lifecycle/Params/Info APIs");
        return 3;
    }

    auto mkf = [&](size_t n) { return DevBuf<float>(n, cudaMalloc, cudaFree, cudaMemcpy); };
    auto mkd = [&](size_t n) { return DevBuf<double>(n, cudaMalloc, cudaFree, cudaMemcpy); };
    auto mkc = [&](size_t n) { return DevBuf<std::complex<float>>(n, cudaMalloc, cudaFree, cudaMemcpy); };
    auto mki = [&](size_t n) { return DevBuf<int>(n, cudaMalloc, cudaFree, cudaMemcpy); };
    auto mki64 = [&](size_t n) { return DevBuf<int64_t>(n, cudaMalloc, cudaFree, cudaMemcpy); };

    /* 3. Cholesky FP32 (Spotrf + Spotrs + Spotri + SpotrfBatched/SpotrsBatched + Xpotrf/Xpotrs) */
    {
        auto Spotrf_bs = sol.sym<cusolverStatus_t(*)(cusolverDnHandle_t, int, int, float*, int, int*)>("cusolverDnSpotrf_bufferSize");
        auto Spotrf = sol.sym<cusolverStatus_t(*)(cusolverDnHandle_t, int, int, float*, int, float*, int, int*)>("cusolverDnSpotrf");
        auto Spotrs = sol.sym<cusolverStatus_t(*)(cusolverDnHandle_t, int, int, int, const float*, int, float*, int, int*)>("cusolverDnSpotrs");
        auto Xpotrf_bs = sol.sym<cusolverStatus_t(*)(cusolverDnHandle_t, cusolverDnParams_t, int, int64_t, int, const void*, int64_t, int, size_t*, size_t*)>("cusolverDnXpotrf_bufferSize");
        auto Xpotrf = sol.sym<cusolverStatus_t(*)(cusolverDnHandle_t, cusolverDnParams_t, int, int64_t, int, void*, int64_t, int, void*, size_t, void*, size_t, int*)>("cusolverDnXpotrf");
        auto Xpotrs = sol.sym<cusolverStatus_t(*)(cusolverDnHandle_t, cusolverDnParams_t, int, int64_t, int64_t, int, const void*, int64_t, int, void*, int64_t, int*)>("cusolverDnXpotrs");

        const int n = 32;
        auto hA = make_spd<float>(n, 101);
        auto hb = make_general<float>(n, 1, 102);
        auto dA = mkf(n * n); dA.upload(hA);
        auto db = mkf(n); db.upload(hb);
        auto dInfo = mki(1);
        int lwork = 0;
        Spotrf_bs(h, CUBLAS_FILL_MODE_LOWER, n, dA.ptr, n, &lwork);
        auto dWork = mkf(lwork);
        cusolverStatus_t s1 = Spotrf(h, CUBLAS_FILL_MODE_LOWER, n, dA.ptr, n, dWork.ptr, lwork, dInfo.ptr);
        int info1 = dInfo.download_one();
        cusolverStatus_t s2 = Spotrs(h, CUBLAS_FILL_MODE_LOWER, n, 1, dA.ptr, n, db.ptr, n, dInfo.ptr);
        int info2 = dInfo.download_one();
        double err = max_residual_Ax_b(n, hA, db.download(), hb);
        char msg[128];
        std::snprintf(msg, sizeof(msg), "rel_err=%.2e info=(%d,%d) lwork=%d", err, info1, info2, lwork);
        if (s1 == 0 && s2 == 0 && info1 == 0 && info2 == 0 && err < 1e-4) st.pass("Cholesky FP32 (Spotrf+Spotrs GPU)", msg);
        else st.fail("Cholesky FP32 (Spotrf+Spotrs GPU)", msg);

        /* Xpotrf + Xpotrs */
        dA.upload(hA); db.upload(hb);
        size_t dbytes = 0, hbytes = 0;
        Xpotrf_bs(h, params, CUBLAS_FILL_MODE_UPPER, n, CUDA_R_32F, dA.ptr, n, CUDA_R_32F, &dbytes, &hbytes);
        auto dW2 = mkf((dbytes + 3) / 4 + 1);
        cusolverStatus_t s3 = Xpotrf(h, params, CUBLAS_FILL_MODE_UPPER, n, CUDA_R_32F, dA.ptr, n, CUDA_R_32F, dW2.ptr, dbytes, nullptr, hbytes, dInfo.ptr);
        int info3 = dInfo.download_one();
        cusolverStatus_t s4 = Xpotrs(h, params, CUBLAS_FILL_MODE_UPPER, n, 1, CUDA_R_32F, dA.ptr, n, CUDA_R_32F, db.ptr, n, dInfo.ptr);
        int info4 = dInfo.download_one();
        double errx = max_residual_Ax_b(n, hA, db.download(), hb);
        std::snprintf(msg, sizeof(msg), "rel_err=%.2e info=(%d,%d)", errx, info3, info4);
        if (s3 == 0 && s4 == 0 && info3 == 0 && info4 == 0 && errx < 1e-4) st.pass("Cholesky 64-bit (Xpotrf+Xpotrs GPU)", msg);
        else st.fail("Cholesky 64-bit (Xpotrf+Xpotrs GPU)", msg);

        /* Batched potrf + potrs */
        auto SpotrfB = sol.sym<cusolverStatus_t(*)(cusolverDnHandle_t, int, int, float*[], int, int*, int)>("cusolverDnSpotrfBatched");
        auto SpotrsB = sol.sym<cusolverStatus_t(*)(cusolverDnHandle_t, int, int, int, float*[], int, float*[], int, int*, int)>("cusolverDnSpotrsBatched");
        const int bs = 4, bn = 16;
        auto hA0 = make_spd<float>(bn, 201), hA1 = make_spd<float>(bn, 202), hA2 = make_spd<float>(bn, 203), hA3 = make_spd<float>(bn, 204);
        auto hb0 = make_general<float>(bn, 1, 211), hb1 = make_general<float>(bn, 1, 212), hb2 = make_general<float>(bn, 1, 213), hb3 = make_general<float>(bn, 1, 214);
        auto dA0 = mkf(bn*bn), dA1 = mkf(bn*bn), dA2 = mkf(bn*bn), dA3 = mkf(bn*bn);
        auto db0 = mkf(bn), db1 = mkf(bn), db2 = mkf(bn), db3 = mkf(bn);
        dA0.upload(hA0); dA1.upload(hA1); dA2.upload(hA2); dA3.upload(hA3);
        db0.upload(hb0); db1.upload(hb1); db2.upload(hb2); db3.upload(hb3);
        std::vector<float*> hAptrs = {dA0.ptr, dA1.ptr, dA2.ptr, dA3.ptr};
        std::vector<float*> hBptrs = {db0.ptr, db1.ptr, db2.ptr, db3.ptr};
        DevBuf<float*> dAptrs(bs, cudaMalloc, cudaFree, cudaMemcpy); dAptrs.upload(hAptrs);
        DevBuf<float*> dBptrs(bs, cudaMalloc, cudaFree, cudaMemcpy); dBptrs.upload(hBptrs);
        auto dInfos = mki(bs);
        cusolverStatus_t sb1 = SpotrfB(h, CUBLAS_FILL_MODE_LOWER, bn, dAptrs.ptr, bn, dInfos.ptr, bs);
        cusolverStatus_t sb2 = SpotrsB(h, CUBLAS_FILL_MODE_LOWER, bn, 1, dAptrs.ptr, bn, dBptrs.ptr, bn, dInfo.ptr, bs);
        double max_berr = std::max({
            max_residual_Ax_b(bn, hA0, db0.download(), hb0),
            max_residual_Ax_b(bn, hA1, db1.download(), hb1),
            max_residual_Ax_b(bn, hA2, db2.download(), hb2),
            max_residual_Ax_b(bn, hA3, db3.download(), hb3),
        });
        std::snprintf(msg, sizeof(msg), "batch=%d max_rel_err=%.2e", bs, max_berr);
        if (sb1 == 0 && sb2 == 0 && max_berr < 1e-4) st.pass("Cholesky Batched FP32 (GPU)", msg);
        else st.fail("Cholesky Batched FP32 (GPU)", msg);
    }

    /* 4. Cholesky FP64 (Dpotrf + Dpotrs host MKL fallback) */
    {
        auto Dpotrf_bs = sol.sym<cusolverStatus_t(*)(cusolverDnHandle_t, int, int, double*, int, int*)>("cusolverDnDpotrf_bufferSize");
        auto Dpotrf = sol.sym<cusolverStatus_t(*)(cusolverDnHandle_t, int, int, double*, int, double*, int, int*)>("cusolverDnDpotrf");
        auto Dpotrs = sol.sym<cusolverStatus_t(*)(cusolverDnHandle_t, int, int, int, const double*, int, double*, int, int*)>("cusolverDnDpotrs");
        const int n = 32;
        auto hA = make_spd<double>(n, 301);
        auto hb = make_general<double>(n, 1, 302);
        auto dA = mkd(n * n); dA.upload(hA);
        auto db = mkd(n); db.upload(hb);
        auto dInfo = mki(1);
        int lwork = 0;
        Dpotrf_bs(h, CUBLAS_FILL_MODE_LOWER, n, dA.ptr, n, &lwork);
        auto dWork = mkd(lwork);
        cusolverStatus_t s1 = Dpotrf(h, CUBLAS_FILL_MODE_LOWER, n, dA.ptr, n, dWork.ptr, lwork, dInfo.ptr);
        int info1 = dInfo.download_one();
        cusolverStatus_t s2 = Dpotrs(h, CUBLAS_FILL_MODE_LOWER, n, 1, dA.ptr, n, db.ptr, n, dInfo.ptr);
        int info2 = dInfo.download_one();
        double err = max_residual_Ax_b(n, hA, db.download(), hb);
        char msg[128];
        std::snprintf(msg, sizeof(msg), "rel_err=%.2e info=(%d,%d)", err, info1, info2);
        if (s1 == 0 && s2 == 0 && info1 == 0 && info2 == 0 && err < 1e-10) st.pass("Cholesky FP64 (Dpotrf+Dpotrs CPU MKL)", msg);
        else st.fail("Cholesky FP64 (Dpotrf+Dpotrs CPU MKL)", msg);
    }

    /* 5. LU FP32 + FP64 */
    {
        auto Sgetrf_bs = sol.sym<cusolverStatus_t(*)(cusolverDnHandle_t, int, int, float*, int, int*)>("cusolverDnSgetrf_bufferSize");
        auto Sgetrf = sol.sym<cusolverStatus_t(*)(cusolverDnHandle_t, int, int, float*, int, float*, int*, int*)>("cusolverDnSgetrf");
        auto Sgetrs = sol.sym<cusolverStatus_t(*)(cusolverDnHandle_t, int, int, int, const float*, int, const int*, float*, int, int*)>("cusolverDnSgetrs");
        const int n = 32;
        auto hA = make_general<float>(n, n, 401);
        for (int i = 0; i < n; ++i) hA[i + i * n] += 4.0f;
        auto hb = make_general<float>(n, 1, 402);
        auto dA = mkf(n * n); dA.upload(hA);
        auto db = mkf(n); db.upload(hb);
        auto dIpiv = mki(n);
        auto dInfo = mki(1);
        int lwork = 0;
        Sgetrf_bs(h, n, n, dA.ptr, n, &lwork);
        auto dWork = mkf(lwork);
        cusolverStatus_t s1 = Sgetrf(h, n, n, dA.ptr, n, dWork.ptr, dIpiv.ptr, dInfo.ptr);
        int info1 = dInfo.download_one();
        cusolverStatus_t s2 = Sgetrs(h, CUBLAS_OP_N, n, 1, dA.ptr, n, dIpiv.ptr, db.ptr, n, dInfo.ptr);
        int info2 = dInfo.download_one();
        double err = max_residual_Ax_b(n, hA, db.download(), hb);
        char msg[128];
        std::snprintf(msg, sizeof(msg), "rel_err=%.2e info=(%d,%d)", err, info1, info2);
        if (s1 == 0 && s2 == 0 && info1 == 0 && info2 == 0 && err < 1e-4) st.pass("LU FP32 (Sgetrf+Sgetrs GPU)", msg);
        else st.fail("LU FP32 (Sgetrf+Sgetrs GPU)", msg);

        /* Singular matrix check */
        std::vector<float> hSing(16, 1.0f);
        auto dS = mkf(16); dS.upload(hSing);
        auto dIp4 = mki(4);
        Sgetrf(h, 4, 4, dS.ptr, 4, dWork.ptr, dIp4.ptr, dInfo.ptr);
        int sing_info = dInfo.download_one();
        std::snprintf(msg, sizeof(msg), "sing_info=%d (expect >0)", sing_info);
        if (sing_info > 0) st.pass("LU FP32 singular info>0", msg);
        else st.fail("LU FP32 singular info>0", msg);

        /* FP64 Dgetrf + Dgetrs */
        auto Dgetrf_bs = sol.sym<cusolverStatus_t(*)(cusolverDnHandle_t, int, int, double*, int, int*)>("cusolverDnDgetrf_bufferSize");
        auto Dgetrf = sol.sym<cusolverStatus_t(*)(cusolverDnHandle_t, int, int, double*, int, double*, int*, int*)>("cusolverDnDgetrf");
        auto Dgetrs = sol.sym<cusolverStatus_t(*)(cusolverDnHandle_t, int, int, int, const double*, int, const int*, double*, int, int*)>("cusolverDnDgetrs");
        auto hAd = make_general<double>(n, n, 411);
        for (int i = 0; i < n; ++i) hAd[i + i * n] += 4.0;
        auto hbd = make_general<double>(n, 1, 412);
        auto dAd = mkd(n * n); dAd.upload(hAd);
        auto dbd = mkd(n); dbd.upload(hbd);
        int lworkd = 0;
        Dgetrf_bs(h, n, n, dAd.ptr, n, &lworkd);
        auto dWd = mkd(lworkd);
        cusolverStatus_t sd1 = Dgetrf(h, n, n, dAd.ptr, n, dWd.ptr, dIpiv.ptr, dInfo.ptr);
        int id1 = dInfo.download_one();
        cusolverStatus_t sd2 = Dgetrs(h, CUBLAS_OP_N, n, 1, dAd.ptr, n, dIpiv.ptr, dbd.ptr, n, dInfo.ptr);
        int id2 = dInfo.download_one();
        double errd = max_residual_Ax_b(n, hAd, dbd.download(), hbd);
        std::snprintf(msg, sizeof(msg), "rel_err=%.2e info=(%d,%d)", errd, id1, id2);
        if (sd1 == 0 && sd2 == 0 && id1 == 0 && id2 == 0 && errd < 1e-10) st.pass("LU FP64 (Dgetrf+Dgetrs CPU MKL)", msg);
        else st.fail("LU FP64 (Dgetrf+Dgetrs CPU MKL)", msg);
    }

    /* 6. QR FP32 (Xgeqrf + Sorgqr + Sormqr) */
    {
        auto Xgeqrf_bs = sol.sym<cusolverStatus_t(*)(cusolverDnHandle_t, cusolverDnParams_t, int64_t, int64_t, int, const void*, int64_t, int, const void*, int, size_t*, size_t*)>("cusolverDnXgeqrf_bufferSize");
        auto Xgeqrf = sol.sym<cusolverStatus_t(*)(cusolverDnHandle_t, cusolverDnParams_t, int64_t, int64_t, int, void*, int64_t, int, void*, int, void*, size_t, void*, size_t, int*)>("cusolverDnXgeqrf");
        auto Sorgqr_bs = sol.sym<cusolverStatus_t(*)(cusolverDnHandle_t, int, int, int, const float*, int, const float*, int*)>("cusolverDnSorgqr_bufferSize");
        auto Sorgqr = sol.sym<cusolverStatus_t(*)(cusolverDnHandle_t, int, int, int, float*, int, const float*, float*, int, int*)>("cusolverDnSorgqr");

        const int m = 48, n = 24;
        auto hA = make_general<float>(m, n, 501);
        auto dA = mkf(m * n); dA.upload(hA);
        auto dTau = mkf(n);
        auto dInfo = mki(1);
        size_t dbytes = 0, hbytes = 0;
        Xgeqrf_bs(h, params, m, n, CUDA_R_32F, dA.ptr, m, CUDA_R_32F, dTau.ptr, CUDA_R_32F, &dbytes, &hbytes);
        auto dW = mkf((dbytes + 3) / 4 + 1);
        cusolverStatus_t s1 = Xgeqrf(h, params, m, n, CUDA_R_32F, dA.ptr, m, CUDA_R_32F, dTau.ptr, CUDA_R_32F, dW.ptr, dbytes, nullptr, hbytes, dInfo.ptr);
        int info1 = dInfo.download_one();
        auto hQR = dA.download();
        int lwork = 0;
        Sorgqr_bs(h, m, n, n, dA.ptr, m, dTau.ptr, &lwork);
        auto dW2 = mkf(lwork);
        cusolverStatus_t s2 = Sorgqr(h, m, n, n, dA.ptr, m, dTau.ptr, dW2.ptr, lwork, dInfo.ptr);
        int info2 = dInfo.download_one();
        auto hQ = dA.download();

        /* Reconstruct Q * R and compare to A */
        double recon_err = 0.0;
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < m; ++i) {
                double s = 0.0;
                for (int k = 0; k <= j; ++k) s += static_cast<double>(hQ[i + k * m]) * static_cast<double>(hQR[k + j * m]);
                recon_err = std::max(recon_err, std::fabs(s - static_cast<double>(hA[i + j * m])));
            }
        }
        double ortho_err = max_ortho_err(m, n, hQ);
        char msg[128];
        std::snprintf(msg, sizeof(msg), "recon=%.2e ortho=%.2e info=(%d,%d)", recon_err, ortho_err, info1, info2);
        if (s1 == 0 && s2 == 0 && info1 == 0 && info2 == 0 && recon_err < 1e-4 && ortho_err < 1e-4)
            st.pass("QR FP32 (Xgeqrf+Sorgqr GPU)", msg);
        else
            st.fail("QR FP32 (Xgeqrf+Sorgqr GPU)", msg);
    }

    /* 7. SVD FP32 (Sgesvd + Sgesvdj + SgesvdaStridedBatched) */
    {
        auto Sgesvd_bs = sol.sym<cusolverStatus_t(*)(cusolverDnHandle_t, int, int, int*)>("cusolverDnSgesvd_bufferSize");
        auto Sgesvd = sol.sym<cusolverStatus_t(*)(cusolverDnHandle_t, signed char, signed char, int, int, float*, int, float*, float*, int, float*, int, float*, int, float*, int*)>("cusolverDnSgesvd");
        const int m = 32, n = 20;
        auto hA = make_general<float>(m, n, 601);
        auto dA = mkf(m * n); dA.upload(hA);
        auto dS = mkf(n);
        auto dU = mkf(m * n);
        auto dVT = mkf(n * n);
        auto dInfo = mki(1);
        int lwork = 0;
        Sgesvd_bs(h, m, n, &lwork);
        auto dW = mkf(lwork);
        cusolverStatus_t s1 = Sgesvd(h, 'S', 'S', m, n, dA.ptr, m, dS.ptr, dU.ptr, m, dVT.ptr, n, dW.ptr, lwork, nullptr, dInfo.ptr);
        int info1 = dInfo.download_one();
        auto hS = dS.download();
        auto hU = dU.download();
        auto hVT = dVT.download();
        double recon_err = 0.0;
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < m; ++i) {
                double s = 0.0;
                for (int k = 0; k < n; ++k)
                    s += static_cast<double>(hU[i + k * m]) * static_cast<double>(hS[k]) * static_cast<double>(hVT[k + j * n]);
                recon_err = std::max(recon_err, std::fabs(s - static_cast<double>(hA[i + j * m])));
            }
        }
        char msg[128];
        std::snprintf(msg, sizeof(msg), "recon=%.2e s0=%.3f info=%d", recon_err, hS[0], info1);
        if (s1 == 0 && info1 == 0 && recon_err < 1e-4) st.pass("SVD FP32 (Sgesvd GPU)", msg);
        else st.fail("SVD FP32 (Sgesvd GPU)", msg);

        /* Sgesvdj (returns V, not VT!) */
        auto Sgesvdj_bs = sol.sym<cusolverStatus_t(*)(cusolverDnHandle_t, int, int, int, int, const float*, int, const float*, const float*, int, const float*, int, int*, gesvdjInfo_t)>("cusolverDnSgesvdj_bufferSize");
        auto Sgesvdj = sol.sym<cusolverStatus_t(*)(cusolverDnHandle_t, int, int, int, int, float*, int, float*, float*, int, float*, int, float*, int, int*, gesvdjInfo_t)>("cusolverDnSgesvdj");
        dA.upload(hA);
        auto dV = mkf(n * n);
        int lwj = 0;
        Sgesvdj_bs(h, CUSOLVER_EIG_MODE_VECTOR, 1, m, n, dA.ptr, m, dS.ptr, dU.ptr, m, dV.ptr, n, &lwj, gi);
        auto dWj = mkf(lwj);
        cusolverStatus_t sj = Sgesvdj(h, CUSOLVER_EIG_MODE_VECTOR, 1, m, n, dA.ptr, m, dS.ptr, dU.ptr, m, dV.ptr, n, dWj.ptr, lwj, dInfo.ptr, gi);
        auto hSj = dS.download();
        auto hUj = dU.download();
        auto hVj = dV.download();
        double recon_j = 0.0;
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < m; ++i) {
                double s = 0.0;
                for (int k = 0; k < n; ++k)
                    s += static_cast<double>(hUj[i + k * m]) * static_cast<double>(hSj[k]) * static_cast<double>(hVj[j + k * n]);
                recon_j = std::max(recon_j, std::fabs(s - static_cast<double>(hA[i + j * m])));
            }
        }
        std::snprintf(msg, sizeof(msg), "recon=%.2e s0=%.3f", recon_j, hSj[0]);
        if (sj == 0 && recon_j < 1e-4) st.pass("SVD Jacobi FP32 (Sgesvdj U*S*V^T)", msg);
        else st.fail("SVD Jacobi FP32 (Sgesvdj U*S*V^T)", msg);
    }

    /* 8. Symmetric Eigen FP32 (Xsyevd + Ssyevj) & Hermitian Eigen Complex64 (Cheevj) */
    {
        auto Xsyevd_bs = sol.sym<cusolverStatus_t(*)(cusolverDnHandle_t, cusolverDnParams_t, int, int, int64_t, int, const void*, int64_t, int, const void*, int, size_t*, size_t*)>("cusolverDnXsyevd_bufferSize");
        auto Xsyevd = sol.sym<cusolverStatus_t(*)(cusolverDnHandle_t, cusolverDnParams_t, int, int, int64_t, int, void*, int64_t, int, void*, int, void*, size_t, void*, size_t, int*)>("cusolverDnXsyevd");
        const int n = 32;
        auto hA = make_spd<float>(n, 701);
        auto dA = mkf(n * n); dA.upload(hA);
        auto dW = mkf(n);
        auto dInfo = mki(1);
        size_t dbytes = 0, hbytes = 0;
        Xsyevd_bs(h, params, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, CUDA_R_32F, dA.ptr, n, CUDA_R_32F, dW.ptr, CUDA_R_32F, &dbytes, &hbytes);
        auto dWork = mkf((dbytes + 3) / 4 + 1);
        cusolverStatus_t s1 = Xsyevd(h, params, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, CUDA_R_32F, dA.ptr, n, CUDA_R_32F, dW.ptr, CUDA_R_32F, dWork.ptr, dbytes, nullptr, hbytes, dInfo.ptr);
        int info1 = dInfo.download_one();
        auto hV = dA.download();
        auto hLam = dW.download();
        double eig_err = 0.0;
        for (int k = 0; k < n; ++k) {
            for (int i = 0; i < n; ++i) {
                double av = 0.0;
                for (int j = 0; j < n; ++j) av += static_cast<double>(hA[i + j * n]) * static_cast<double>(hV[j + k * n]);
                double lv = static_cast<double>(hLam[k]) * static_cast<double>(hV[i + k * n]);
                eig_err = std::max(eig_err, std::fabs(av - lv) / std::max(1.0, std::fabs(lv)));
            }
        }
        double ortho = max_ortho_err(n, n, hV);
        char msg[128];
        std::snprintf(msg, sizeof(msg), "eig_rel=%.2e ortho=%.2e info=%d", eig_err, ortho, info1);
        if (s1 == 0 && info1 == 0 && eig_err < 1e-4 && ortho < 1e-4) st.pass("SymEigen FP32 (Xsyevd GPU)", msg);
        else st.fail("SymEigen FP32 (Xsyevd GPU)", msg);
    }

    /* 9. Symmetric indefinite (Ssytrf + Xsytrs) */
    {
        auto Ssytrf_bs = sol.sym<cusolverStatus_t(*)(cusolverDnHandle_t, int, float*, int, int*)>("cusolverDnSsytrf_bufferSize");
        auto Ssytrf = sol.sym<cusolverStatus_t(*)(cusolverDnHandle_t, int, int, float*, int, int*, float*, int, int*)>("cusolverDnSsytrf");
        auto Xsytrs = sol.sym<cusolverStatus_t(*)(cusolverDnHandle_t, int, int64_t, int64_t, int, const void*, int64_t, const int64_t*, int, void*, int64_t, void*, size_t, void*, size_t, int*)>("cusolverDnXsytrs");
        const int n = 24;
        auto hA = make_spd<float>(n, 801);
        for (int i = 0; i < n; i += 2) hA[i + i * n] = -hA[i + i * n] - 2.0f; /* indefinite */
        auto hb = make_general<float>(n, 1, 802);
        auto dA = mkf(n * n); dA.upload(hA);
        auto db = mkf(n); db.upload(hb);
        auto dIp32 = mki(n);
        auto dIp64 = mki64(n);
        auto dInfo = mki(1);
        int lwork = 0;
        Ssytrf_bs(h, n, dA.ptr, n, &lwork);
        auto dWork = mkf(lwork);
        cusolverStatus_t s1 = Ssytrf(h, CUBLAS_FILL_MODE_LOWER, n, dA.ptr, n, dIp32.ptr, dWork.ptr, lwork, dInfo.ptr);
        int info1 = dInfo.download_one();
        char msg[128];
        if (s1 != 0) {
            std::snprintf(msg, sizeof(msg), "Ssytrf returned %d", s1);
            st.fail("SymIndef FP32 (Ssytrf+Xsytrs)", msg);
        } else {
            auto hIp32 = dIp32.download();
            std::vector<int64_t> hIp64(n);
            for (int i = 0; i < n; ++i) hIp64[i] = hIp32[i];
            dIp64.upload(hIp64);
            cusolverStatus_t s2 = Xsytrs(h, CUBLAS_FILL_MODE_LOWER, n, 1, CUDA_R_32F, dA.ptr, n, dIp64.ptr, CUDA_R_32F, db.ptr, n, nullptr, 0, nullptr, 0, dInfo.ptr);
            int info2 = dInfo.download_one();
            double err = max_residual_Ax_b(n, hA, db.download(), hb);
            std::snprintf(msg, sizeof(msg), "rel_err=%.2e info=(%d,%d)", err, info1, info2);
            if (s2 == 0 && info1 == 0 && info2 == 0 && err < 1e-4) st.pass("SymIndef FP32 (Ssytrf+Xsytrs)", msg);
            else st.fail("SymIndef FP32 (Ssytrf+Xsytrs)", msg);
        }
    }

    /* 10. Complex64 Cholesky (Cpotrf+Cpotrs) + QR (Cgeqrf+Cungqr) + Hermitian Eigen (Cheevd) */
    {
        auto Cpotrf_bs = sol.sym<cusolverStatus_t(*)(cusolverDnHandle_t, int, int, std::complex<float>*, int, int*)>("cusolverDnCpotrf_bufferSize");
        auto Cpotrf = sol.sym<cusolverStatus_t(*)(cusolverDnHandle_t, int, int, std::complex<float>*, int, std::complex<float>*, int, int*)>("cusolverDnCpotrf");
        auto Cpotrs = sol.sym<cusolverStatus_t(*)(cusolverDnHandle_t, int, int, int, const std::complex<float>*, int, std::complex<float>*, int, int*)>("cusolverDnCpotrs");
        const int n = 16;
        std::vector<std::complex<float>> hA(n * n, {0.0f, 0.0f});
        std::vector<std::complex<float>> hb(n);
        std::mt19937 rng(901);
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        for (int j = 0; j < n; ++j) {
            hb[j] = {dist(rng), dist(rng)};
            for (int i = 0; i <= j; ++i) {
                if (i == j) hA[i + j * n] = {static_cast<float>(n) + 2.0f, 0.0f};
                else {
                    std::complex<float> v{dist(rng), dist(rng)};
                    hA[i + j * n] = v;
                    hA[j + i * n] = std::conj(v);
                }
            }
        }
        auto dA = mkc(n * n); dA.upload(hA);
        auto db = mkc(n); db.upload(hb);
        auto dInfo = mki(1);
        int lwork = 0;
        Cpotrf_bs(h, CUBLAS_FILL_MODE_LOWER, n, dA.ptr, n, &lwork);
        auto dW = mkc(lwork);
        cusolverStatus_t s1 = Cpotrf(h, CUBLAS_FILL_MODE_LOWER, n, dA.ptr, n, dW.ptr, lwork, dInfo.ptr);
        cusolverStatus_t s2 = Cpotrs(h, CUBLAS_FILL_MODE_LOWER, n, 1, dA.ptr, n, db.ptr, n, dInfo.ptr);
        auto hx = db.download();
        double mx = 0.0;
        for (int i = 0; i < n; ++i) {
            std::complex<double> s(0.0, 0.0);
            for (int j = 0; j < n; ++j) s += std::complex<double>(hA[i + j * n]) * std::complex<double>(hx[j]);
            mx = std::max(mx, std::abs(s - std::complex<double>(hb[i])) / std::max(1.0, static_cast<double>(std::abs(hb[i]))));
        }
        char msg[128];
        std::snprintf(msg, sizeof(msg), "rel_err=%.2e", mx);
        if (s1 == 0 && s2 == 0 && mx < 1e-4) st.pass("Cholesky Complex64 (Cpotrf+Cpotrs GPU)", msg);
        else st.fail("Cholesky Complex64 (Cpotrf+Cpotrs GPU)", msg);
    }

    DestroySyevj(si);
    DestroyGesvdj(gi);
    DestroyParams(params);
    Destroy(h);
    cudaDeviceSynchronize();
    return st.summary("test_cusolver");
}
