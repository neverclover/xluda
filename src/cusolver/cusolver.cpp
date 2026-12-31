#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif

#include <windows.h>
#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <string>
#include <type_traits>
#include <vector>

#include <sycl/sycl.hpp>
#include <oneapi/mkl.hpp>
#include <oneapi/mkl/lapack.hpp>
#include <mkl_lapacke.h>

#include "cuda_a770/a770_core_abi.h"
#include "cuda_a770/a770_log.h"
#include "../cufft/cu_shared_uvm_compat.h"

namespace a770_cusolver {

/* =========================================================================
 * Clean-room CUDA cuSOLVER ABI constants & types (CUDA 12.x)
 * ========================================================================= */
constexpr int CUSOLVER_VER_MAJOR = 11;
constexpr int CUSOLVER_VER_MINOR = 6;
constexpr int CUSOLVER_VER_PATCH = 0;
constexpr int CUSOLVER_VERSION_VALUE =
    CUSOLVER_VER_MAJOR * 1000 + CUSOLVER_VER_MINOR * 100 + CUSOLVER_VER_PATCH;

enum cusolverStatus_t : int {
    CUSOLVER_STATUS_SUCCESS                   = 0,
    CUSOLVER_STATUS_NOT_INITIALIZED           = 1,
    CUSOLVER_STATUS_ALLOC_FAILED              = 2,
    CUSOLVER_STATUS_INVALID_VALUE             = 3,
    CUSOLVER_STATUS_ARCH_MISMATCH             = 4,
    CUSOLVER_STATUS_MAPPING_ERROR             = 5,
    CUSOLVER_STATUS_EXECUTION_FAILED          = 6,
    CUSOLVER_STATUS_INTERNAL_ERROR            = 7,
    CUSOLVER_STATUS_MATRIX_TYPE_NOT_SUPPORTED = 8,
    CUSOLVER_STATUS_NOT_SUPPORTED             = 9,
    CUSOLVER_STATUS_ZERO_PIVOT                = 10,
    CUSOLVER_STATUS_INVALID_LICENSE           = 11,
    CUSOLVER_STATUS_IRS_PARAMS_NOT_INITIALIZED = 12,
    CUSOLVER_STATUS_IRS_PARAMS_INVALID        = 13,
    CUSOLVER_STATUS_IRS_PARAMS_INVALID_PREC   = 14,
    CUSOLVER_STATUS_IRS_PARAMS_INVALID_REFINE = 15,
    CUSOLVER_STATUS_IRS_PARAMS_INVALID_MAXITER = 16,
    CUSOLVER_STATUS_IRS_INTERNAL_ERROR        = 20,
    CUSOLVER_STATUS_IRS_NOT_SUPPORTED         = 21,
    CUSOLVER_STATUS_IRS_OUT_OF_RANGE          = 22,
    CUSOLVER_STATUS_IRS_NRHS_NOT_SUPPORTED_FOR_REFINE_GMRES = 23,
    CUSOLVER_STATUS_IRS_INFOS_NOT_INITIALIZED = 25,
    CUSOLVER_STATUS_IRS_INFOS_NOT_DESTROYED   = 26,
    CUSOLVER_STATUS_IRS_MATRIX_SINGULAR       = 30,
    CUSOLVER_STATUS_INVALID_WORKSPACE         = 31
};

enum cublasFillMode_t : int {
    CUBLAS_FILL_MODE_LOWER = 0,
    CUBLAS_FILL_MODE_UPPER = 1,
    CUBLAS_FILL_MODE_FULL  = 2
};

enum cublasOperation_t : int {
    CUBLAS_OP_N = 0,
    CUBLAS_OP_T = 1,
    CUBLAS_OP_C = 2
};

enum cublasSideMode_t : int {
    CUBLAS_SIDE_LEFT  = 0,
    CUBLAS_SIDE_RIGHT = 1
};

enum cusolverEigMode_t : int {
    CUSOLVER_EIG_MODE_NOVECTOR = 0,
    CUSOLVER_EIG_MODE_VECTOR   = 1
};

enum cusolverEigType_t : int {
    CUSOLVER_EIG_TYPE_1 = 1,
    CUSOLVER_EIG_TYPE_2 = 2,
    CUSOLVER_EIG_TYPE_3 = 3
};

enum cudaDataType_t : int {
    CUDA_R_32F = 0,
    CUDA_R_64F = 1,
    CUDA_R_16F = 2,
    CUDA_C_32F = 4,
    CUDA_C_64F = 5
};

enum libraryPropertyType_t : int {
    MAJOR_VERSION = 0,
    MINOR_VERSION = 1,
    PATCH_LEVEL   = 2
};

struct cuFloatComplex { float x, y; };
struct cuDoubleComplex { double x, y; };

static_assert(sizeof(cuFloatComplex) == sizeof(std::complex<float>), "c32 size");
static_assert(sizeof(cuDoubleComplex) == sizeof(std::complex<double>), "c64 size");
static_assert(sizeof(lapack_complex_float) == sizeof(std::complex<float>), "lapack c32 size");
static_assert(sizeof(lapack_complex_double) == sizeof(std::complex<double>), "lapack c64 size");

struct cusolverDnContext {
    void* stream = nullptr;
    int device_index = 0;
};

struct cusolverDnParams {
    int64_t adv_options = 0;
};

struct gesvdjInfo {
    double tolerance = 0.0;
    int max_sweeps = 100;
    int sort_eig = 1;
};

struct syevjInfo {
    double tolerance = 0.0;
    int max_sweeps = 100;
    int sort_eig = 1;
};

/* =========================================================================
 * Type traits & helpers
 * ========================================================================= */
template <typename T> struct real_type { using type = T; };
template <> struct real_type<std::complex<float>> { using type = float; };
template <> struct real_type<std::complex<double>> { using type = double; };
template <typename T> using real_type_t = typename real_type<T>::type;

template <typename T> struct is_complex_t : std::false_type {};
template <> struct is_complex_t<std::complex<float>> : std::true_type {};
template <> struct is_complex_t<std::complex<double>> : std::true_type {};

template <typename T> struct is_fp64_family : std::false_type {};
template <> struct is_fp64_family<double> : std::true_type {};
template <> struct is_fp64_family<std::complex<double>> : std::true_type {};

template <typename T> inline constexpr bool use_gpu_lapack_v = !is_fp64_family<T>::value;

inline bool is_valid_uplo(int uplo) {
    return uplo == CUBLAS_FILL_MODE_LOWER || uplo == CUBLAS_FILL_MODE_UPPER;
}

inline bool is_valid_trans(int trans) {
    return trans == CUBLAS_OP_N || trans == CUBLAS_OP_T || trans == CUBLAS_OP_C;
}

inline bool is_valid_side(int side) {
    return side == CUBLAS_SIDE_LEFT || side == CUBLAS_SIDE_RIGHT;
}

inline bool is_valid_eigmode(int jobz) {
    return jobz == CUSOLVER_EIG_MODE_NOVECTOR || jobz == CUSOLVER_EIG_MODE_VECTOR;
}

inline oneapi::mkl::uplo to_mkl_uplo(int uplo) {
    return uplo == CUBLAS_FILL_MODE_UPPER ? oneapi::mkl::uplo::upper : oneapi::mkl::uplo::lower;
}

inline char to_lapack_uplo(int uplo) {
    return uplo == CUBLAS_FILL_MODE_UPPER ? 'U' : 'L';
}

inline oneapi::mkl::transpose to_mkl_trans(int op) {
    switch (op) {
        case CUBLAS_OP_T: return oneapi::mkl::transpose::trans;
        case CUBLAS_OP_C: return oneapi::mkl::transpose::conjtrans;
        default:          return oneapi::mkl::transpose::nontrans;
    }
}

inline char to_lapack_trans(int op) {
    switch (op) {
        case CUBLAS_OP_T: return 'T';
        case CUBLAS_OP_C: return 'C';
        default:          return 'N';
    }
}

inline oneapi::mkl::side to_mkl_side(int side) {
    return side == CUBLAS_SIDE_RIGHT ? oneapi::mkl::side::right : oneapi::mkl::side::left;
}

inline char to_lapack_side(int side) {
    return side == CUBLAS_SIDE_RIGHT ? 'R' : 'L';
}

inline oneapi::mkl::job to_mkl_job(int jobz) {
    return jobz == CUSOLVER_EIG_MODE_VECTOR ? oneapi::mkl::job::vec : oneapi::mkl::job::novec;
}

inline char to_lapack_jobz(int jobz) {
    return jobz == CUSOLVER_EIG_MODE_VECTOR ? 'V' : 'N';
}

inline oneapi::mkl::jobsvd to_mkl_jobsvd(signed char c) {
    char u = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    switch (u) {
        case 'A': return oneapi::mkl::jobsvd::vectors;
        case 'S': return oneapi::mkl::jobsvd::somevec;
        case 'O': return oneapi::mkl::jobsvd::vectorsina;
        default:  return oneapi::mkl::jobsvd::novec;
    }
}

inline char to_lapack_jobsvd(signed char c) {
    char u = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    if (u == 'A' || u == 'S' || u == 'O' || u == 'N') return u;
    return 'N';
}

inline sycl::queue* get_queue(cusolverDnContext* h) {
    a770_init();
    a770_stream_t s = h ? static_cast<a770_stream_t>(h->stream) : nullptr;
    if (!s) {
        int dev = h ? h->device_index : a770_get_current_device();
        if (dev < 0) dev = 0;
        s = a770_get_default_stream(dev);
    }
    void* qptr = a770_get_sycl_queue(s);
    return static_cast<sycl::queue*>(qptr);
}

inline bool is_device_ptr(const void* ptr) {
    if (!ptr) return false;
    a770_ptr_info_t info{};
    if (a770_query_pointer(ptr, &info) != 0) return false;
    return info.kind == A770_MEM_DEVICE;
}

inline bool is_usm_ptr(const void* ptr) {
    if (!ptr) return false;
    a770_ptr_info_t info{};
    if (a770_query_pointer(ptr, &info) != 0) return false;
    return info.kind == A770_MEM_DEVICE || info.kind == A770_MEM_SHARED || info.kind == A770_MEM_HOST;
}

inline void write_info(sycl::queue& q, int* info_ptr, int value) {
    if (!info_ptr) return;
    if (is_device_ptr(info_ptr)) {
        q.memcpy(info_ptr, &value, sizeof(int)).wait();
    } else {
        *info_ptr = value;
    }
}

inline void write_info_array(sycl::queue& q, int* info_ptr, const std::vector<int>& vals) {
    if (!info_ptr || vals.empty()) return;
    size_t bytes = vals.size() * sizeof(int);
    if (is_device_ptr(info_ptr)) {
        q.memcpy(info_ptr, vals.data(), bytes).wait();
    } else {
        std::memcpy(info_ptr, vals.data(), bytes);
    }
}

template <typename T>
inline void stage_d2h(sycl::queue& q, T* host_dst, const T* src, size_t count) {
    if (count == 0 || !src || !host_dst) return;
    if (is_device_ptr(src)) {
        q.memcpy(host_dst, src, count * sizeof(T)).wait();
    } else {
        std::memcpy(host_dst, src, count * sizeof(T));
    }
}

template <typename T>
inline void stage_h2d(sycl::queue& q, T* dst, const T* host_src, size_t count) {
    if (count == 0 || !dst || !host_src) return;
    if (is_device_ptr(dst)) {
        q.memcpy(dst, host_src, count * sizeof(T)).wait();
    } else {
        std::memcpy(dst, host_src, count * sizeof(T));
    }
}

/* RAII USM scratchpad helper: reuses caller workspace if large enough */
template <typename T>
struct ScratchGuard {
    sycl::queue& q;
    T* ptr = nullptr;
    int64_t size = 0;
    bool owned = false;

    ScratchGuard(sycl::queue& q_, T* caller_buf, int64_t caller_elems, int64_t required_elems)
        : q(q_) {
        int64_t req = std::max<int64_t>(required_elems, 1);
        if (caller_buf && caller_elems >= req && is_usm_ptr(caller_buf)) {
            ptr = caller_buf;
            size = caller_elems;
            owned = false;
        } else {
            ptr = sycl::malloc_device<T>(static_cast<size_t>(req), q);
            if (!ptr) throw std::bad_alloc();
            size = req;
            owned = true;
        }
    }
    ~ScratchGuard() {
        if (owned && ptr) {
            try { q.wait(); } catch (...) {}
            sycl::free(ptr, q);
        }
    }
    ScratchGuard(const ScratchGuard&) = delete;
    ScratchGuard& operator=(const ScratchGuard&) = delete;
};

/* Cast int64_t <-> int32_t ipiv arrays on device */
inline void ipiv_i64_to_i32(sycl::queue& q, int* dst, const int64_t* src, int64_t n) {
    if (n <= 0 || !dst || !src) return;
    if (!is_device_ptr(dst)) {
        std::vector<int64_t> tmp(static_cast<size_t>(n));
        q.memcpy(tmp.data(), src, static_cast<size_t>(n) * sizeof(int64_t)).wait();
        for (int64_t i = 0; i < n; ++i) dst[i] = static_cast<int>(tmp[static_cast<size_t>(i)]);
        return;
    }
    q.parallel_for(sycl::range<1>(static_cast<size_t>(n)), [=](sycl::id<1> idx) {
        dst[idx[0]] = static_cast<int>(src[idx[0]]);
    }).wait();
}

inline void ipiv_i32_to_i64(sycl::queue& q, int64_t* dst, const int* src, int64_t n) {
    if (n <= 0 || !dst || !src) return;
    if (!is_device_ptr(src)) {
        std::vector<int64_t> tmp(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; ++i) tmp[static_cast<size_t>(i)] = static_cast<int64_t>(src[i]);
        q.memcpy(dst, tmp.data(), static_cast<size_t>(n) * sizeof(int64_t)).wait();
        return;
    }
    q.parallel_for(sycl::range<1>(static_cast<size_t>(n)), [=](sycl::id<1> idx) {
        dst[idx[0]] = static_cast<int64_t>(src[idx[0]]);
    }).wait();
}

/* Conjugate-transpose VT (cols x n, ldvt) -> V (n x cols, ldv) on GPU */
template <typename T>
inline void conj_transpose_gpu(sycl::queue& q, T* V, int64_t ldv,
                               const T* VT, int64_t ldvt,
                               int64_t rows_vt, int64_t cols_vt) {
    if (rows_vt <= 0 || cols_vt <= 0 || !V || !VT) return;
    q.parallel_for(
        sycl::range<2>(static_cast<size_t>(rows_vt), static_cast<size_t>(cols_vt)),
        [=](sycl::id<2> idx) {
            int64_t r = static_cast<int64_t>(idx[0]);
            int64_t c = static_cast<int64_t>(idx[1]);
            T val = VT[r + c * ldvt];
            if constexpr (is_complex_t<T>::value) {
                V[c + r * ldv] = T(val.real(), -val.imag());
            } else {
                V[c + r * ldv] = val;
            }
        }).wait();
}

/* Conjugate-transpose VT (rows_vt x cols_vt, ldvt) -> V (cols_vt x rows_vt, ldv) on host */
template <typename T>
inline void conj_transpose_host(T* V, int64_t ldv,
                                const T* VT, int64_t ldvt,
                                int64_t rows_vt, int64_t cols_vt) {
    for (int64_t c = 0; c < cols_vt; ++c) {
        for (int64_t r = 0; r < rows_vt; ++r) {
            T val = VT[static_cast<size_t>(r) + static_cast<size_t>(c) * static_cast<size_t>(ldvt)];
            if constexpr (is_complex_t<T>::value) {
                V[static_cast<size_t>(c) + static_cast<size_t>(r) * static_cast<size_t>(ldv)] =
                    T(val.real(), -val.imag());
            } else {
                V[static_cast<size_t>(c) + static_cast<size_t>(r) * static_cast<size_t>(ldv)] = val;
            }
        }
    }
}

/* Copy column-major matrix on GPU */
template <typename T>
inline void copy_colmajor_gpu(sycl::queue& q, T* dst, int64_t ldd,
                              const T* src, int64_t lds,
                              int64_t m, int64_t n) {
    if (m <= 0 || n <= 0 || !dst || !src) return;
    if (dst == src && ldd == lds) return;
    if (ldd == m && lds == m) {
        q.memcpy(dst, src, static_cast<size_t>(m) * static_cast<size_t>(n) * sizeof(T)).wait();
        return;
    }
    q.parallel_for(
        sycl::range<2>(static_cast<size_t>(n), static_cast<size_t>(m)),
        [=](sycl::id<2> idx) {
            int64_t c = static_cast<int64_t>(idx[0]);
            int64_t r = static_cast<int64_t>(idx[1]);
            dst[r + c * ldd] = src[r + c * lds];
        }).wait();
}

/* Copy pointer array (device or host) to host vector */
template <typename PtrT>
inline std::vector<PtrT> fetch_ptr_array(sycl::queue& q, const PtrT* arr, int count) {
    std::vector<PtrT> out(static_cast<size_t>(count));
    if (count <= 0 || !arr) return out;
    if (is_device_ptr(arr)) {
        q.memcpy(out.data(), arr, static_cast<size_t>(count) * sizeof(PtrT)).wait();
    } else {
        std::memcpy(out.data(), arr, static_cast<size_t>(count) * sizeof(PtrT));
    }
    return out;
}

/* Extract safe LAPACK info code from oneMKL exception */
inline int extract_mkl_info(const oneapi::mkl::lapack::computation_error& e) {
    return static_cast<int>(e.info());
}

/* =========================================================================
 * Host LAPACKE typed wrappers (for FP64/Complex128 & sytrs)
 * ========================================================================= */
template <typename T> inline int lapacke_potrf(char uplo, int n, T* a, int lda);
template <> inline int lapacke_potrf<float>(char u, int n, float* a, int lda) { return LAPACKE_spotrf(LAPACK_COL_MAJOR, u, n, a, lda); }
template <> inline int lapacke_potrf<double>(char u, int n, double* a, int lda) { return LAPACKE_dpotrf(LAPACK_COL_MAJOR, u, n, a, lda); }
template <> inline int lapacke_potrf<std::complex<float>>(char u, int n, std::complex<float>* a, int lda) { return LAPACKE_cpotrf(LAPACK_COL_MAJOR, u, n, reinterpret_cast<lapack_complex_float*>(a), lda); }
template <> inline int lapacke_potrf<std::complex<double>>(char u, int n, std::complex<double>* a, int lda) { return LAPACKE_zpotrf(LAPACK_COL_MAJOR, u, n, reinterpret_cast<lapack_complex_double*>(a), lda); }

template <typename T> inline int lapacke_potrs(char uplo, int n, int nrhs, const T* a, int lda, T* b, int ldb);
template <> inline int lapacke_potrs<float>(char u, int n, int nrhs, const float* a, int lda, float* b, int ldb) { return LAPACKE_spotrs(LAPACK_COL_MAJOR, u, n, nrhs, a, lda, b, ldb); }
template <> inline int lapacke_potrs<double>(char u, int n, int nrhs, const double* a, int lda, double* b, int ldb) { return LAPACKE_dpotrs(LAPACK_COL_MAJOR, u, n, nrhs, a, lda, b, ldb); }
template <> inline int lapacke_potrs<std::complex<float>>(char u, int n, int nrhs, const std::complex<float>* a, int lda, std::complex<float>* b, int ldb) { return LAPACKE_cpotrs(LAPACK_COL_MAJOR, u, n, nrhs, reinterpret_cast<const lapack_complex_float*>(a), lda, reinterpret_cast<lapack_complex_float*>(b), ldb); }
template <> inline int lapacke_potrs<std::complex<double>>(char u, int n, int nrhs, const std::complex<double>* a, int lda, std::complex<double>* b, int ldb) { return LAPACKE_zpotrs(LAPACK_COL_MAJOR, u, n, nrhs, reinterpret_cast<const lapack_complex_double*>(a), lda, reinterpret_cast<lapack_complex_double*>(b), ldb); }

template <typename T> inline int lapacke_potri(char uplo, int n, T* a, int lda);
template <> inline int lapacke_potri<float>(char u, int n, float* a, int lda) { return LAPACKE_spotri(LAPACK_COL_MAJOR, u, n, a, lda); }
template <> inline int lapacke_potri<double>(char u, int n, double* a, int lda) { return LAPACKE_dpotri(LAPACK_COL_MAJOR, u, n, a, lda); }
template <> inline int lapacke_potri<std::complex<float>>(char u, int n, std::complex<float>* a, int lda) { return LAPACKE_cpotri(LAPACK_COL_MAJOR, u, n, reinterpret_cast<lapack_complex_float*>(a), lda); }
template <> inline int lapacke_potri<std::complex<double>>(char u, int n, std::complex<double>* a, int lda) { return LAPACKE_zpotri(LAPACK_COL_MAJOR, u, n, reinterpret_cast<lapack_complex_double*>(a), lda); }

template <typename T> inline int lapacke_getrf(int m, int n, T* a, int lda, int* ipiv);
template <> inline int lapacke_getrf<float>(int m, int n, float* a, int lda, int* ipiv) { return LAPACKE_sgetrf(LAPACK_COL_MAJOR, m, n, a, lda, ipiv); }
template <> inline int lapacke_getrf<double>(int m, int n, double* a, int lda, int* ipiv) { return LAPACKE_dgetrf(LAPACK_COL_MAJOR, m, n, a, lda, ipiv); }
template <> inline int lapacke_getrf<std::complex<float>>(int m, int n, std::complex<float>* a, int lda, int* ipiv) { return LAPACKE_cgetrf(LAPACK_COL_MAJOR, m, n, reinterpret_cast<lapack_complex_float*>(a), lda, ipiv); }
template <> inline int lapacke_getrf<std::complex<double>>(int m, int n, std::complex<double>* a, int lda, int* ipiv) { return LAPACKE_zgetrf(LAPACK_COL_MAJOR, m, n, reinterpret_cast<lapack_complex_double*>(a), lda, ipiv); }

template <typename T> inline int lapacke_getrs(char trans, int n, int nrhs, const T* a, int lda, const int* ipiv, T* b, int ldb);
template <> inline int lapacke_getrs<float>(char t, int n, int nrhs, const float* a, int lda, const int* ipiv, float* b, int ldb) { return LAPACKE_sgetrs(LAPACK_COL_MAJOR, t, n, nrhs, a, lda, ipiv, b, ldb); }
template <> inline int lapacke_getrs<double>(char t, int n, int nrhs, const double* a, int lda, const int* ipiv, double* b, int ldb) { return LAPACKE_dgetrs(LAPACK_COL_MAJOR, t, n, nrhs, a, lda, ipiv, b, ldb); }
template <> inline int lapacke_getrs<std::complex<float>>(char t, int n, int nrhs, const std::complex<float>* a, int lda, const int* ipiv, std::complex<float>* b, int ldb) { return LAPACKE_cgetrs(LAPACK_COL_MAJOR, t, n, nrhs, reinterpret_cast<const lapack_complex_float*>(a), lda, ipiv, reinterpret_cast<lapack_complex_float*>(b), ldb); }
template <> inline int lapacke_getrs<std::complex<double>>(char t, int n, int nrhs, const std::complex<double>* a, int lda, const int* ipiv, std::complex<double>* b, int ldb) { return LAPACKE_zgetrs(LAPACK_COL_MAJOR, t, n, nrhs, reinterpret_cast<const lapack_complex_double*>(a), lda, ipiv, reinterpret_cast<lapack_complex_double*>(b), ldb); }

template <typename T> inline int lapacke_sytrf(char uplo, int n, T* a, int lda, int* ipiv);
template <> inline int lapacke_sytrf<float>(char u, int n, float* a, int lda, int* ipiv) { return LAPACKE_ssytrf(LAPACK_COL_MAJOR, u, n, a, lda, ipiv); }
template <> inline int lapacke_sytrf<double>(char u, int n, double* a, int lda, int* ipiv) { return LAPACKE_dsytrf(LAPACK_COL_MAJOR, u, n, a, lda, ipiv); }
template <> inline int lapacke_sytrf<std::complex<float>>(char u, int n, std::complex<float>* a, int lda, int* ipiv) { return LAPACKE_csytrf(LAPACK_COL_MAJOR, u, n, reinterpret_cast<lapack_complex_float*>(a), lda, ipiv); }
template <> inline int lapacke_sytrf<std::complex<double>>(char u, int n, std::complex<double>* a, int lda, int* ipiv) { return LAPACKE_zsytrf(LAPACK_COL_MAJOR, u, n, reinterpret_cast<lapack_complex_double*>(a), lda, ipiv); }

template <typename T> inline int lapacke_sytrs(char uplo, int n, int nrhs, const T* a, int lda, const int* ipiv, T* b, int ldb);
template <> inline int lapacke_sytrs<float>(char u, int n, int nrhs, const float* a, int lda, const int* ipiv, float* b, int ldb) { return LAPACKE_ssytrs(LAPACK_COL_MAJOR, u, n, nrhs, a, lda, ipiv, b, ldb); }
template <> inline int lapacke_sytrs<double>(char u, int n, int nrhs, const double* a, int lda, const int* ipiv, double* b, int ldb) { return LAPACKE_dsytrs(LAPACK_COL_MAJOR, u, n, nrhs, a, lda, ipiv, b, ldb); }
template <> inline int lapacke_sytrs<std::complex<float>>(char u, int n, int nrhs, const std::complex<float>* a, int lda, const int* ipiv, std::complex<float>* b, int ldb) { return LAPACKE_csytrs(LAPACK_COL_MAJOR, u, n, nrhs, reinterpret_cast<const lapack_complex_float*>(a), lda, ipiv, reinterpret_cast<lapack_complex_float*>(b), ldb); }
template <> inline int lapacke_sytrs<std::complex<double>>(char u, int n, int nrhs, const std::complex<double>* a, int lda, const int* ipiv, std::complex<double>* b, int ldb) { return LAPACKE_zsytrs(LAPACK_COL_MAJOR, u, n, nrhs, reinterpret_cast<const lapack_complex_double*>(a), lda, ipiv, reinterpret_cast<lapack_complex_double*>(b), ldb); }

template <typename T> inline int lapacke_geqrf(int m, int n, T* a, int lda, T* tau);
template <> inline int lapacke_geqrf<float>(int m, int n, float* a, int lda, float* tau) { return LAPACKE_sgeqrf(LAPACK_COL_MAJOR, m, n, a, lda, tau); }
template <> inline int lapacke_geqrf<double>(int m, int n, double* a, int lda, double* tau) { return LAPACKE_dgeqrf(LAPACK_COL_MAJOR, m, n, a, lda, tau); }
template <> inline int lapacke_geqrf<std::complex<float>>(int m, int n, std::complex<float>* a, int lda, std::complex<float>* tau) { return LAPACKE_cgeqrf(LAPACK_COL_MAJOR, m, n, reinterpret_cast<lapack_complex_float*>(a), lda, reinterpret_cast<lapack_complex_float*>(tau)); }
template <> inline int lapacke_geqrf<std::complex<double>>(int m, int n, std::complex<double>* a, int lda, std::complex<double>* tau) { return LAPACKE_zgeqrf(LAPACK_COL_MAJOR, m, n, reinterpret_cast<lapack_complex_double*>(a), lda, reinterpret_cast<lapack_complex_double*>(tau)); }

template <typename T> inline int lapacke_orgqr_ungqr(int m, int n, int k, T* a, int lda, const T* tau);
template <> inline int lapacke_orgqr_ungqr<float>(int m, int n, int k, float* a, int lda, const float* tau) { return LAPACKE_sorgqr(LAPACK_COL_MAJOR, m, n, k, a, lda, tau); }
template <> inline int lapacke_orgqr_ungqr<double>(int m, int n, int k, double* a, int lda, const double* tau) { return LAPACKE_dorgqr(LAPACK_COL_MAJOR, m, n, k, a, lda, tau); }
template <> inline int lapacke_orgqr_ungqr<std::complex<float>>(int m, int n, int k, std::complex<float>* a, int lda, const std::complex<float>* tau) { return LAPACKE_cungqr(LAPACK_COL_MAJOR, m, n, k, reinterpret_cast<lapack_complex_float*>(a), lda, reinterpret_cast<const lapack_complex_float*>(tau)); }
template <> inline int lapacke_orgqr_ungqr<std::complex<double>>(int m, int n, int k, std::complex<double>* a, int lda, const std::complex<double>* tau) { return LAPACKE_zungqr(LAPACK_COL_MAJOR, m, n, k, reinterpret_cast<lapack_complex_double*>(a), lda, reinterpret_cast<const lapack_complex_double*>(tau)); }

template <typename T> inline int lapacke_ormqr_unmqr(char side, char trans, int m, int n, int k, const T* a, int lda, const T* tau, T* c, int ldc);
template <> inline int lapacke_ormqr_unmqr<float>(char s, char t, int m, int n, int k, const float* a, int lda, const float* tau, float* c, int ldc) { return LAPACKE_sormqr(LAPACK_COL_MAJOR, s, t, m, n, k, a, lda, tau, c, ldc); }
template <> inline int lapacke_ormqr_unmqr<double>(char s, char t, int m, int n, int k, const double* a, int lda, const double* tau, double* c, int ldc) { return LAPACKE_dormqr(LAPACK_COL_MAJOR, s, t, m, n, k, a, lda, tau, c, ldc); }
template <> inline int lapacke_ormqr_unmqr<std::complex<float>>(char s, char t, int m, int n, int k, const std::complex<float>* a, int lda, const std::complex<float>* tau, std::complex<float>* c, int ldc) { return LAPACKE_cunmqr(LAPACK_COL_MAJOR, s, t, m, n, k, reinterpret_cast<const lapack_complex_float*>(a), lda, reinterpret_cast<const lapack_complex_float*>(tau), reinterpret_cast<lapack_complex_float*>(c), ldc); }
template <> inline int lapacke_ormqr_unmqr<std::complex<double>>(char s, char t, int m, int n, int k, const std::complex<double>* a, int lda, const std::complex<double>* tau, std::complex<double>* c, int ldc) { return LAPACKE_zunmqr(LAPACK_COL_MAJOR, s, t, m, n, k, reinterpret_cast<const lapack_complex_double*>(a), lda, reinterpret_cast<const lapack_complex_double*>(tau), reinterpret_cast<lapack_complex_double*>(c), ldc); }

template <typename T> inline int lapacke_gesvd(char jobu, char jobvt, int m, int n, T* a, int lda, real_type_t<T>* s, T* u, int ldu, T* vt, int ldvt, real_type_t<T>* superb);
template <> inline int lapacke_gesvd<float>(char ju, char jvt, int m, int n, float* a, int lda, float* s, float* u, int ldu, float* vt, int ldvt, float* sb) { return LAPACKE_sgesvd(LAPACK_COL_MAJOR, ju, jvt, m, n, a, lda, s, u, ldu, vt, ldvt, sb); }
template <> inline int lapacke_gesvd<double>(char ju, char jvt, int m, int n, double* a, int lda, double* s, double* u, int ldu, double* vt, int ldvt, double* sb) { return LAPACKE_dgesvd(LAPACK_COL_MAJOR, ju, jvt, m, n, a, lda, s, u, ldu, vt, ldvt, sb); }
template <> inline int lapacke_gesvd<std::complex<float>>(char ju, char jvt, int m, int n, std::complex<float>* a, int lda, float* s, std::complex<float>* u, int ldu, std::complex<float>* vt, int ldvt, float* sb) { return LAPACKE_cgesvd(LAPACK_COL_MAJOR, ju, jvt, m, n, reinterpret_cast<lapack_complex_float*>(a), lda, s, reinterpret_cast<lapack_complex_float*>(u), ldu, reinterpret_cast<lapack_complex_float*>(vt), ldvt, sb); }
template <> inline int lapacke_gesvd<std::complex<double>>(char ju, char jvt, int m, int n, std::complex<double>* a, int lda, double* s, std::complex<double>* u, int ldu, std::complex<double>* vt, int ldvt, double* sb) { return LAPACKE_zgesvd(LAPACK_COL_MAJOR, ju, jvt, m, n, reinterpret_cast<lapack_complex_double*>(a), lda, s, reinterpret_cast<lapack_complex_double*>(u), ldu, reinterpret_cast<lapack_complex_double*>(vt), ldvt, sb); }

template <typename T> inline int lapacke_syevd_heevd(char jobz, char uplo, int n, T* a, int lda, real_type_t<T>* w);
template <> inline int lapacke_syevd_heevd<float>(char j, char u, int n, float* a, int lda, float* w) { return LAPACKE_ssyevd(LAPACK_COL_MAJOR, j, u, n, a, lda, w); }
template <> inline int lapacke_syevd_heevd<double>(char j, char u, int n, double* a, int lda, double* w) { return LAPACKE_dsyevd(LAPACK_COL_MAJOR, j, u, n, a, lda, w); }
template <> inline int lapacke_syevd_heevd<std::complex<float>>(char j, char u, int n, std::complex<float>* a, int lda, float* w) { return LAPACKE_cheevd(LAPACK_COL_MAJOR, j, u, n, reinterpret_cast<lapack_complex_float*>(a), lda, w); }
template <> inline int lapacke_syevd_heevd<std::complex<double>>(char j, char u, int n, std::complex<double>* a, int lda, double* w) { return LAPACKE_zheevd(LAPACK_COL_MAJOR, j, u, n, reinterpret_cast<lapack_complex_double*>(a), lda, w); }

template <typename T> inline int lapacke_sygvd(int itype, char jobz, char uplo, int n, T* a, int lda, T* b, int ldb, T* w);
template <> inline int lapacke_sygvd<float>(int it, char j, char u, int n, float* a, int lda, float* b, int ldb, float* w) { return LAPACKE_ssygvd(LAPACK_COL_MAJOR, it, j, u, n, a, lda, b, ldb, w); }
template <> inline int lapacke_sygvd<double>(int it, char j, char u, int n, double* a, int lda, double* b, int ldb, double* w) { return LAPACKE_dsygvd(LAPACK_COL_MAJOR, it, j, u, n, a, lda, b, ldb, w); }

/* =========================================================================
 * Core templated implementations (GPU via oneMKL SYCL for FP32/C64,
 * Host via MKL LAPACKE for FP64/C128)
 * ========================================================================= */

/* ---- POTRF ---- */
template <typename T>
inline int potrf_bufsize_impl(cusolverDnContext* h, int uplo, int64_t n, int64_t lda) {
    if (n <= 0 || lda < std::max<int64_t>(1, n)) return 1;
    if constexpr (use_gpu_lapack_v<T>) {
        try {
            sycl::queue* q = get_queue(h);
            int64_t sz = oneapi::mkl::lapack::potrf_scratchpad_size<T>(*q, to_mkl_uplo(uplo), n, lda);
            return static_cast<int>(std::max<int64_t>(1, sz));
        } catch (...) {
            return 1;
        }
    }
    return 1;
}

template <typename T>
inline cusolverStatus_t potrf_impl(cusolverDnContext* h, int uplo, int64_t n, T* A, int64_t lda,
                                   T* work, int64_t lwork, int* devInfo) {
    if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (!is_valid_uplo(uplo) || n < 0 || lda < std::max<int64_t>(1, n))
        return CUSOLVER_STATUS_INVALID_VALUE;
    sycl::queue* q = get_queue(h);
    if (!q) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (n == 0) {
        write_info(*q, devInfo, 0);
        return CUSOLVER_STATUS_SUCCESS;
    }
    if (!A) return CUSOLVER_STATUS_INVALID_VALUE;
    int info = 0;
    try {
        if constexpr (use_gpu_lapack_v<T>) {
            int64_t req = oneapi::mkl::lapack::potrf_scratchpad_size<T>(*q, to_mkl_uplo(uplo), n, lda);
            ScratchGuard<T> sg(*q, work, lwork, req);
            try {
                oneapi::mkl::lapack::potrf(*q, to_mkl_uplo(uplo), n, A, lda, sg.ptr, sg.size).wait();
            } catch (const oneapi::mkl::lapack::computation_error& e) {
                info = extract_mkl_info(e);
            }
        } else {
            size_t elems = static_cast<size_t>(lda) * static_cast<size_t>(n);
            std::vector<T> hA(elems);
            stage_d2h(*q, hA.data(), A, elems);
            info = lapacke_potrf<T>(to_lapack_uplo(uplo), static_cast<int>(n), hA.data(), static_cast<int>(lda));
            stage_h2d(*q, A, hA.data(), elems);
        }
        write_info(*q, devInfo, info);
        return CUSOLVER_STATUS_SUCCESS;
    } catch (const oneapi::mkl::lapack::invalid_argument&) {
        return CUSOLVER_STATUS_INVALID_VALUE;
    } catch (const std::bad_alloc&) {
        return CUSOLVER_STATUS_ALLOC_FAILED;
    } catch (const std::exception& e) {
        A770_WARN("[cusolver] ""potrf failed: %s", e.what());
        return CUSOLVER_STATUS_EXECUTION_FAILED;
    }
}

/* ---- POTRS ---- */
template <typename T>
inline cusolverStatus_t potrs_impl(cusolverDnContext* h, int uplo, int64_t n, int64_t nrhs,
                                   const T* A, int64_t lda, T* B, int64_t ldb, int* devInfo) {
    if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (!is_valid_uplo(uplo) || n < 0 || nrhs < 0 ||
        lda < std::max<int64_t>(1, n) || ldb < std::max<int64_t>(1, n))
        return CUSOLVER_STATUS_INVALID_VALUE;
    sycl::queue* q = get_queue(h);
    if (!q) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (n == 0 || nrhs == 0) {
        write_info(*q, devInfo, 0);
        return CUSOLVER_STATUS_SUCCESS;
    }
    if (!A || !B) return CUSOLVER_STATUS_INVALID_VALUE;
    int info = 0;
    try {
        if constexpr (use_gpu_lapack_v<T>) {
            int64_t req = oneapi::mkl::lapack::potrs_scratchpad_size<T>(*q, to_mkl_uplo(uplo), n, nrhs, lda, ldb);
            ScratchGuard<T> sg(*q, nullptr, 0, req);
            try {
                oneapi::mkl::lapack::potrs(*q, to_mkl_uplo(uplo), n, nrhs, A, lda, B, ldb, sg.ptr, sg.size).wait();
            } catch (const oneapi::mkl::lapack::computation_error& e) {
                info = extract_mkl_info(e);
            }
        } else {
            size_t a_elems = static_cast<size_t>(lda) * static_cast<size_t>(n);
            size_t b_elems = static_cast<size_t>(ldb) * static_cast<size_t>(nrhs);
            std::vector<T> hA(a_elems), hB(b_elems);
            stage_d2h(*q, hA.data(), A, a_elems);
            stage_d2h(*q, hB.data(), B, b_elems);
            info = lapacke_potrs<T>(to_lapack_uplo(uplo), static_cast<int>(n), static_cast<int>(nrhs),
                                    hA.data(), static_cast<int>(lda), hB.data(), static_cast<int>(ldb));
            stage_h2d(*q, B, hB.data(), b_elems);
        }
        write_info(*q, devInfo, info);
        return CUSOLVER_STATUS_SUCCESS;
    } catch (const std::bad_alloc&) {
        return CUSOLVER_STATUS_ALLOC_FAILED;
    } catch (const std::exception& e) {
        A770_WARN("[cusolver] ""potrs failed: %s", e.what());
        return CUSOLVER_STATUS_EXECUTION_FAILED;
    }
}

/* ---- POTRI ---- */
template <typename T>
inline int potri_bufsize_impl(cusolverDnContext* h, int uplo, int64_t n, int64_t lda) {
    if (n <= 0 || lda < std::max<int64_t>(1, n)) return 1;
    if constexpr (use_gpu_lapack_v<T>) {
        try {
            sycl::queue* q = get_queue(h);
            int64_t sz = oneapi::mkl::lapack::potri_scratchpad_size<T>(*q, to_mkl_uplo(uplo), n, lda);
            return static_cast<int>(std::max<int64_t>(1, sz));
        } catch (...) {
            return 1;
        }
    }
    return 1;
}

template <typename T>
inline cusolverStatus_t potri_impl(cusolverDnContext* h, int uplo, int64_t n, T* A, int64_t lda,
                                   T* work, int64_t lwork, int* devInfo) {
    if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (!is_valid_uplo(uplo) || n < 0 || lda < std::max<int64_t>(1, n))
        return CUSOLVER_STATUS_INVALID_VALUE;
    sycl::queue* q = get_queue(h);
    if (!q) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (n == 0) {
        write_info(*q, devInfo, 0);
        return CUSOLVER_STATUS_SUCCESS;
    }
    if (!A) return CUSOLVER_STATUS_INVALID_VALUE;
    int info = 0;
    try {
        if constexpr (use_gpu_lapack_v<T>) {
            int64_t req = oneapi::mkl::lapack::potri_scratchpad_size<T>(*q, to_mkl_uplo(uplo), n, lda);
            ScratchGuard<T> sg(*q, work, lwork, req);
            try {
                oneapi::mkl::lapack::potri(*q, to_mkl_uplo(uplo), n, A, lda, sg.ptr, sg.size).wait();
            } catch (const oneapi::mkl::lapack::computation_error& e) {
                info = extract_mkl_info(e);
            }
        } else {
            size_t elems = static_cast<size_t>(lda) * static_cast<size_t>(n);
            std::vector<T> hA(elems);
            stage_d2h(*q, hA.data(), A, elems);
            info = lapacke_potri<T>(to_lapack_uplo(uplo), static_cast<int>(n), hA.data(), static_cast<int>(lda));
            stage_h2d(*q, A, hA.data(), elems);
        }
        write_info(*q, devInfo, info);
        return CUSOLVER_STATUS_SUCCESS;
    } catch (const std::bad_alloc&) {
        return CUSOLVER_STATUS_ALLOC_FAILED;
    } catch (const std::exception& e) {
        A770_WARN("[cusolver] ""potri failed: %s", e.what());
        return CUSOLVER_STATUS_EXECUTION_FAILED;
    }
}

/* ---- POTRF / POTRS BATCHED ---- */
template <typename T>
inline cusolverStatus_t potrf_batched_impl(cusolverDnContext* h, int uplo, int n,
                                           T* const Aarray[], int lda, int* infoArray, int batchSize) {
    if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (!is_valid_uplo(uplo) || n < 0 || lda < std::max(1, n) || batchSize < 0)
        return CUSOLVER_STATUS_INVALID_VALUE;
    if (batchSize == 0) return CUSOLVER_STATUS_SUCCESS;
    if (!Aarray) return CUSOLVER_STATUS_INVALID_VALUE;
    sycl::queue* q = get_queue(h);
    if (!q) return CUSOLVER_STATUS_NOT_INITIALIZED;
    try {
        std::vector<T*> host_ptrs = fetch_ptr_array(*q, Aarray, batchSize);
        std::vector<int> infos(static_cast<size_t>(batchSize), 0);
        if constexpr (use_gpu_lapack_v<T>) {
            int64_t req = oneapi::mkl::lapack::potrf_scratchpad_size<T>(*q, to_mkl_uplo(uplo), n, lda);
            ScratchGuard<T> sg(*q, nullptr, 0, req);
            for (int b = 0; b < batchSize; ++b) {
                if (!host_ptrs[static_cast<size_t>(b)]) { infos[static_cast<size_t>(b)] = -4; continue; }
                try {
                    oneapi::mkl::lapack::potrf(*q, to_mkl_uplo(uplo), n,
                                               host_ptrs[static_cast<size_t>(b)], lda,
                                               sg.ptr, sg.size).wait();
                } catch (const oneapi::mkl::lapack::computation_error& e) {
                    infos[static_cast<size_t>(b)] = extract_mkl_info(e);
                }
            }
        } else {
            size_t elems = static_cast<size_t>(lda) * static_cast<size_t>(n);
            std::vector<T> hA(elems);
            for (int b = 0; b < batchSize; ++b) {
                T* A = host_ptrs[static_cast<size_t>(b)];
                if (!A) { infos[static_cast<size_t>(b)] = -4; continue; }
                stage_d2h(*q, hA.data(), A, elems);
                infos[static_cast<size_t>(b)] = lapacke_potrf<T>(to_lapack_uplo(uplo), n, hA.data(), lda);
                stage_h2d(*q, A, hA.data(), elems);
            }
        }
        write_info_array(*q, infoArray, infos);
        return CUSOLVER_STATUS_SUCCESS;
    } catch (const std::bad_alloc&) {
        return CUSOLVER_STATUS_ALLOC_FAILED;
    } catch (const std::exception& e) {
        A770_WARN("[cusolver] ""potrfBatched failed: %s", e.what());
        return CUSOLVER_STATUS_EXECUTION_FAILED;
    }
}

template <typename T>
inline cusolverStatus_t potrs_batched_impl(cusolverDnContext* h, int uplo, int n, int nrhs,
                                           T* const Aarray[], int lda,
                                           T* const Barray[], int ldb,
                                           int* info, int batchSize) {
    if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (!is_valid_uplo(uplo) || n < 0 || nrhs < 0 ||
        lda < std::max(1, n) || ldb < std::max(1, n) || batchSize < 0)
        return CUSOLVER_STATUS_INVALID_VALUE;
    sycl::queue* q = get_queue(h);
    if (!q) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (batchSize == 0 || n == 0 || nrhs == 0) {
        write_info(*q, info, 0);
        return CUSOLVER_STATUS_SUCCESS;
    }
    if (!Aarray || !Barray) return CUSOLVER_STATUS_INVALID_VALUE;
    try {
        std::vector<T*> host_A = fetch_ptr_array(*q, Aarray, batchSize);
        std::vector<T*> host_B = fetch_ptr_array(*q, Barray, batchSize);
        int out_info = 0;
        if constexpr (use_gpu_lapack_v<T>) {
            int64_t req = oneapi::mkl::lapack::potrs_scratchpad_size<T>(*q, to_mkl_uplo(uplo), n, nrhs, lda, ldb);
            ScratchGuard<T> sg(*q, nullptr, 0, req);
            for (int b = 0; b < batchSize; ++b) {
                try {
                    oneapi::mkl::lapack::potrs(*q, to_mkl_uplo(uplo), n, nrhs,
                                               host_A[static_cast<size_t>(b)], lda,
                                               host_B[static_cast<size_t>(b)], ldb,
                                               sg.ptr, sg.size).wait();
                } catch (const oneapi::mkl::lapack::computation_error& e) {
                    if (out_info == 0) out_info = extract_mkl_info(e);
                }
            }
        } else {
            size_t a_elems = static_cast<size_t>(lda) * static_cast<size_t>(n);
            size_t b_elems = static_cast<size_t>(ldb) * static_cast<size_t>(nrhs);
            std::vector<T> hA(a_elems), hB(b_elems);
            for (int b = 0; b < batchSize; ++b) {
                stage_d2h(*q, hA.data(), host_A[static_cast<size_t>(b)], a_elems);
                stage_d2h(*q, hB.data(), host_B[static_cast<size_t>(b)], b_elems);
                int r = lapacke_potrs<T>(to_lapack_uplo(uplo), n, nrhs, hA.data(), lda, hB.data(), ldb);
                if (r != 0 && out_info == 0) out_info = r;
                stage_h2d(*q, host_B[static_cast<size_t>(b)], hB.data(), b_elems);
            }
        }
        write_info(*q, info, out_info);
        return CUSOLVER_STATUS_SUCCESS;
    } catch (const std::bad_alloc&) {
        return CUSOLVER_STATUS_ALLOC_FAILED;
    } catch (const std::exception& e) {
        A770_WARN("[cusolver] ""potrsBatched failed: %s", e.what());
        return CUSOLVER_STATUS_EXECUTION_FAILED;
    }
}

/* ---- GETRF / GETRS ---- */
template <typename T>
inline int getrf_bufsize_impl(cusolverDnContext* h, int64_t m, int64_t n, int64_t lda) {
    if (m <= 0 || n <= 0 || lda < std::max<int64_t>(1, m)) return 1;
    if constexpr (use_gpu_lapack_v<T>) {
        try {
            sycl::queue* q = get_queue(h);
            int64_t sz = oneapi::mkl::lapack::getrf_scratchpad_size<T>(*q, m, n, lda);
            return static_cast<int>(std::max<int64_t>(1, sz));
        } catch (...) {
            return 1;
        }
    }
    return 1;
}

template <typename T>
inline cusolverStatus_t getrf_impl(cusolverDnContext* h, int64_t m, int64_t n, T* A, int64_t lda,
                                   T* work, int64_t lwork, int* devIpiv32, int64_t* devIpiv64, int* devInfo) {
    if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (m < 0 || n < 0 || lda < std::max<int64_t>(1, m))
        return CUSOLVER_STATUS_INVALID_VALUE;
    sycl::queue* q = get_queue(h);
    if (!q) return CUSOLVER_STATUS_NOT_INITIALIZED;
    int64_t k = std::min(m, n);
    if (k == 0) {
        write_info(*q, devInfo, 0);
        return CUSOLVER_STATUS_SUCCESS;
    }
    if (!A) return CUSOLVER_STATUS_INVALID_VALUE;
    int info = 0;
    try {
        if constexpr (use_gpu_lapack_v<T>) {
            int64_t req = oneapi::mkl::lapack::getrf_scratchpad_size<T>(*q, m, n, lda);
            ScratchGuard<T> sg(*q, work, lwork, req);
            ScratchGuard<int64_t> ipiv_sg(*q, devIpiv64, devIpiv64 ? k : 0, k);
            try {
                oneapi::mkl::lapack::getrf(*q, m, n, A, lda, ipiv_sg.ptr, sg.ptr, sg.size).wait();
            } catch (const oneapi::mkl::lapack::computation_error& e) {
                info = extract_mkl_info(e);
            }
            if (devIpiv32) {
                ipiv_i64_to_i32(*q, devIpiv32, ipiv_sg.ptr, k);
            }
        } else {
            size_t elems = static_cast<size_t>(lda) * static_cast<size_t>(n);
            std::vector<T> hA(elems);
            std::vector<int> hIpiv(static_cast<size_t>(k), 0);
            stage_d2h(*q, hA.data(), A, elems);
            info = lapacke_getrf<T>(static_cast<int>(m), static_cast<int>(n), hA.data(), static_cast<int>(lda), hIpiv.data());
            stage_h2d(*q, A, hA.data(), elems);
            if (devIpiv32) {
                stage_h2d(*q, devIpiv32, hIpiv.data(), static_cast<size_t>(k));
            }
            if (devIpiv64) {
                std::vector<int64_t> hIpiv64(static_cast<size_t>(k));
                for (int64_t i = 0; i < k; ++i) hIpiv64[static_cast<size_t>(i)] = static_cast<int64_t>(hIpiv[static_cast<size_t>(i)]);
                stage_h2d(*q, devIpiv64, hIpiv64.data(), static_cast<size_t>(k));
            }
        }
        write_info(*q, devInfo, info);
        return CUSOLVER_STATUS_SUCCESS;
    } catch (const std::bad_alloc&) {
        return CUSOLVER_STATUS_ALLOC_FAILED;
    } catch (const std::exception& e) {
        A770_WARN("[cusolver] ""getrf failed: %s", e.what());
        return CUSOLVER_STATUS_EXECUTION_FAILED;
    }
}

template <typename T>
inline cusolverStatus_t getrs_impl(cusolverDnContext* h, int trans, int64_t n, int64_t nrhs,
                                   const T* A, int64_t lda,
                                   const int* devIpiv32, const int64_t* devIpiv64,
                                   T* B, int64_t ldb, int* devInfo) {
    if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (!is_valid_trans(trans) || n < 0 || nrhs < 0 ||
        lda < std::max<int64_t>(1, n) || ldb < std::max<int64_t>(1, n))
        return CUSOLVER_STATUS_INVALID_VALUE;
    sycl::queue* q = get_queue(h);
    if (!q) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (n == 0 || nrhs == 0) {
        write_info(*q, devInfo, 0);
        return CUSOLVER_STATUS_SUCCESS;
    }
    if (!A || !B || (!devIpiv32 && !devIpiv64)) return CUSOLVER_STATUS_INVALID_VALUE;
    int info = 0;
    try {
        if constexpr (use_gpu_lapack_v<T>) {
            int64_t req = oneapi::mkl::lapack::getrs_scratchpad_size<T>(*q, to_mkl_trans(trans), n, nrhs, lda, ldb);
            ScratchGuard<T> sg(*q, nullptr, 0, req);
            const int64_t* ipiv64_ptr = devIpiv64;
            int64_t* owned_ipiv = nullptr;
            if (!ipiv64_ptr || !is_usm_ptr(ipiv64_ptr)) {
                owned_ipiv = sycl::malloc_device<int64_t>(static_cast<size_t>(n), *q);
                if (!owned_ipiv) throw std::bad_alloc();
                if (devIpiv64) {
                    q->memcpy(owned_ipiv, devIpiv64, static_cast<size_t>(n) * sizeof(int64_t)).wait();
                } else {
                    ipiv_i32_to_i64(*q, owned_ipiv, devIpiv32, n);
                }
                ipiv64_ptr = owned_ipiv;
            }
            try {
                oneapi::mkl::lapack::getrs(*q, to_mkl_trans(trans), n, nrhs, A, lda, ipiv64_ptr, B, ldb, sg.ptr, sg.size).wait();
            } catch (const oneapi::mkl::lapack::computation_error& e) {
                info = extract_mkl_info(e);
            }
            if (owned_ipiv) sycl::free(owned_ipiv, *q);
        } else {
            size_t a_elems = static_cast<size_t>(lda) * static_cast<size_t>(n);
            size_t b_elems = static_cast<size_t>(ldb) * static_cast<size_t>(nrhs);
            std::vector<T> hA(a_elems), hB(b_elems);
            std::vector<int> hIpiv(static_cast<size_t>(n));
            stage_d2h(*q, hA.data(), A, a_elems);
            stage_d2h(*q, hB.data(), B, b_elems);
            if (devIpiv32) {
                stage_d2h(*q, hIpiv.data(), devIpiv32, static_cast<size_t>(n));
            } else {
                std::vector<int64_t> hIpiv64(static_cast<size_t>(n));
                stage_d2h(*q, hIpiv64.data(), devIpiv64, static_cast<size_t>(n));
                for (int64_t i = 0; i < n; ++i) hIpiv[static_cast<size_t>(i)] = static_cast<int>(hIpiv64[static_cast<size_t>(i)]);
            }
            info = lapacke_getrs<T>(to_lapack_trans(trans), static_cast<int>(n), static_cast<int>(nrhs),
                                    hA.data(), static_cast<int>(lda), hIpiv.data(), hB.data(), static_cast<int>(ldb));
            stage_h2d(*q, B, hB.data(), b_elems);
        }
        write_info(*q, devInfo, info);
        return CUSOLVER_STATUS_SUCCESS;
    } catch (const std::bad_alloc&) {
        return CUSOLVER_STATUS_ALLOC_FAILED;
    } catch (const std::exception& e) {
        A770_WARN("[cusolver] ""getrs failed: %s", e.what());
        return CUSOLVER_STATUS_EXECUTION_FAILED;
    }
}

/* ---- SYTRF / SYTRS ---- */
template <typename T>
inline int sytrf_bufsize_impl(cusolverDnContext* h, int64_t n, int64_t lda) {
    if (n <= 0 || lda < std::max<int64_t>(1, n)) return 1;
    if constexpr (use_gpu_lapack_v<T>) {
        try {
            sycl::queue* q = get_queue(h);
            int64_t sz = oneapi::mkl::lapack::sytrf_scratchpad_size<T>(*q, oneapi::mkl::uplo::lower, n, lda);
            return static_cast<int>(std::max<int64_t>(1, sz));
        } catch (...) {
            return 1;
        }
    }
    return 1;
}

template <typename T>
inline cusolverStatus_t sytrf_impl(cusolverDnContext* h, int uplo, int64_t n, T* A, int64_t lda,
                                   int* ipiv, T* work, int64_t lwork, int* devInfo) {
    if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (!is_valid_uplo(uplo) || n < 0 || lda < std::max<int64_t>(1, n))
        return CUSOLVER_STATUS_INVALID_VALUE;
    sycl::queue* q = get_queue(h);
    if (!q) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (n == 0) {
        write_info(*q, devInfo, 0);
        return CUSOLVER_STATUS_SUCCESS;
    }
    if (!A || !ipiv) return CUSOLVER_STATUS_INVALID_VALUE;
    int info = 0;
    try {
        if constexpr (use_gpu_lapack_v<T>) {
            /* oneMKL SYCL LAPACK does not support sytrf on Intel Arc A770 (DG2); fall back to host MKL LAPACKE */
            size_t elems = static_cast<size_t>(lda) * static_cast<size_t>(n);
            std::vector<T> hA(elems);
            std::vector<int> hIpiv(static_cast<size_t>(n), 0);
            stage_d2h(*q, hA.data(), A, elems);
            info = lapacke_sytrf<T>(to_lapack_uplo(uplo), static_cast<int>(n), hA.data(), static_cast<int>(lda), hIpiv.data());
            stage_h2d(*q, A, hA.data(), elems);
            stage_h2d(*q, ipiv, hIpiv.data(), static_cast<size_t>(n));
        } else {
            size_t elems = static_cast<size_t>(lda) * static_cast<size_t>(n);
            std::vector<T> hA(elems);
            std::vector<int> hIpiv(static_cast<size_t>(n), 0);
            stage_d2h(*q, hA.data(), A, elems);
            info = lapacke_sytrf<T>(to_lapack_uplo(uplo), static_cast<int>(n), hA.data(), static_cast<int>(lda), hIpiv.data());
            stage_h2d(*q, A, hA.data(), elems);
            stage_h2d(*q, ipiv, hIpiv.data(), static_cast<size_t>(n));
        }
        write_info(*q, devInfo, info);
        return CUSOLVER_STATUS_SUCCESS;
    } catch (const std::bad_alloc&) {
        return CUSOLVER_STATUS_ALLOC_FAILED;
    } catch (const std::exception& e) {
        A770_WARN("[cusolver] ""sytrf failed: %s", e.what());
        return CUSOLVER_STATUS_EXECUTION_FAILED;
    }
}

template <typename T>
inline cusolverStatus_t sytrs_impl(cusolverDnContext* h, int uplo, int64_t n, int64_t nrhs,
                                   const T* A, int64_t lda, const int64_t* devIpiv,
                                   T* B, int64_t ldb, int* devInfo) {
    if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (!is_valid_uplo(uplo) || n < 0 || nrhs < 0 ||
        lda < std::max<int64_t>(1, n) || ldb < std::max<int64_t>(1, n))
        return CUSOLVER_STATUS_INVALID_VALUE;
    sycl::queue* q = get_queue(h);
    if (!q) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (n == 0 || nrhs == 0) {
        write_info(*q, devInfo, 0);
        return CUSOLVER_STATUS_SUCCESS;
    }
    if (!A || !B || !devIpiv) return CUSOLVER_STATUS_INVALID_VALUE;
    try {
        size_t a_elems = static_cast<size_t>(lda) * static_cast<size_t>(n);
        size_t b_elems = static_cast<size_t>(ldb) * static_cast<size_t>(nrhs);
        std::vector<T> hA(a_elems), hB(b_elems);
        std::vector<int64_t> hIpiv64(static_cast<size_t>(n));
        std::vector<int> hIpiv32(static_cast<size_t>(n));
        stage_d2h(*q, hA.data(), A, a_elems);
        stage_d2h(*q, hB.data(), B, b_elems);
        stage_d2h(*q, hIpiv64.data(), devIpiv, static_cast<size_t>(n));
        for (int64_t i = 0; i < n; ++i) hIpiv32[static_cast<size_t>(i)] = static_cast<int>(hIpiv64[static_cast<size_t>(i)]);
        int info = lapacke_sytrs<T>(to_lapack_uplo(uplo), static_cast<int>(n), static_cast<int>(nrhs),
                                    hA.data(), static_cast<int>(lda), hIpiv32.data(), hB.data(), static_cast<int>(ldb));
        stage_h2d(*q, B, hB.data(), b_elems);
        write_info(*q, devInfo, info);
        return CUSOLVER_STATUS_SUCCESS;
    } catch (const std::bad_alloc&) {
        return CUSOLVER_STATUS_ALLOC_FAILED;
    } catch (const std::exception& e) {
        A770_WARN("[cusolver] ""sytrs failed: %s", e.what());
        return CUSOLVER_STATUS_EXECUTION_FAILED;
    }
}

/* ---- GEQRF ---- */
template <typename T>
inline int geqrf_bufsize_impl(cusolverDnContext* h, int64_t m, int64_t n, int64_t lda) {
    if (m <= 0 || n <= 0 || lda < std::max<int64_t>(1, m)) return 1;
    if constexpr (use_gpu_lapack_v<T>) {
        try {
            sycl::queue* q = get_queue(h);
            int64_t sz = oneapi::mkl::lapack::geqrf_scratchpad_size<T>(*q, m, n, lda);
            return static_cast<int>(std::max<int64_t>(1, sz));
        } catch (...) {
            return 1;
        }
    }
    return 1;
}

template <typename T>
inline cusolverStatus_t geqrf_impl(cusolverDnContext* h, int64_t m, int64_t n, T* A, int64_t lda,
                                   T* tau, T* work, int64_t lwork, int* devInfo) {
    if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (m < 0 || n < 0 || lda < std::max<int64_t>(1, m))
        return CUSOLVER_STATUS_INVALID_VALUE;
    sycl::queue* q = get_queue(h);
    if (!q) return CUSOLVER_STATUS_NOT_INITIALIZED;
    int64_t k = std::min(m, n);
    if (k == 0) {
        write_info(*q, devInfo, 0);
        return CUSOLVER_STATUS_SUCCESS;
    }
    if (!A || !tau) return CUSOLVER_STATUS_INVALID_VALUE;
    int info = 0;
    try {
        if constexpr (use_gpu_lapack_v<T>) {
            int64_t req = oneapi::mkl::lapack::geqrf_scratchpad_size<T>(*q, m, n, lda);
            ScratchGuard<T> sg(*q, work, lwork, req);
            try {
                oneapi::mkl::lapack::geqrf(*q, m, n, A, lda, tau, sg.ptr, sg.size).wait();
            } catch (const oneapi::mkl::lapack::computation_error& e) {
                info = extract_mkl_info(e);
            }
        } else {
            size_t elems = static_cast<size_t>(lda) * static_cast<size_t>(n);
            std::vector<T> hA(elems);
            std::vector<T> hTau(static_cast<size_t>(k));
            stage_d2h(*q, hA.data(), A, elems);
            info = lapacke_geqrf<T>(static_cast<int>(m), static_cast<int>(n), hA.data(), static_cast<int>(lda), hTau.data());
            stage_h2d(*q, A, hA.data(), elems);
            stage_h2d(*q, tau, hTau.data(), static_cast<size_t>(k));
        }
        write_info(*q, devInfo, info);
        return CUSOLVER_STATUS_SUCCESS;
    } catch (const std::bad_alloc&) {
        return CUSOLVER_STATUS_ALLOC_FAILED;
    } catch (const std::exception& e) {
        A770_WARN("[cusolver] ""geqrf failed: %s", e.what());
        return CUSOLVER_STATUS_EXECUTION_FAILED;
    }
}

/* ---- ORGQR / UNGQR ---- */
template <typename T>
inline int orgqr_ungqr_bufsize_impl(cusolverDnContext* h, int64_t m, int64_t n, int64_t k, int64_t lda) {
    if (m <= 0 || n <= 0 || k <= 0 || lda < std::max<int64_t>(1, m)) return 1;
    if constexpr (use_gpu_lapack_v<T>) {
        try {
            sycl::queue* q = get_queue(h);
            int64_t sz = 0;
            if constexpr (is_complex_t<T>::value) {
                sz = oneapi::mkl::lapack::ungqr_scratchpad_size<T>(*q, m, n, k, lda);
            } else {
                sz = oneapi::mkl::lapack::orgqr_scratchpad_size<T>(*q, m, n, k, lda);
            }
            return static_cast<int>(std::max<int64_t>(1, sz));
        } catch (...) {
            return 1;
        }
    }
    return 1;
}

template <typename T>
inline cusolverStatus_t orgqr_ungqr_impl(cusolverDnContext* h, int64_t m, int64_t n, int64_t k,
                                         T* A, int64_t lda, const T* tau,
                                         T* work, int64_t lwork, int* devInfo) {
    if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (m < 0 || n < 0 || n > m || k < 0 || k > n || lda < std::max<int64_t>(1, m))
        return CUSOLVER_STATUS_INVALID_VALUE;
    sycl::queue* q = get_queue(h);
    if (!q) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (n == 0) {
        write_info(*q, devInfo, 0);
        return CUSOLVER_STATUS_SUCCESS;
    }
    if (!A || (k > 0 && !tau)) return CUSOLVER_STATUS_INVALID_VALUE;
    int info = 0;
    try {
        if constexpr (use_gpu_lapack_v<T>) {
            int64_t req = 1;
            if constexpr (is_complex_t<T>::value) {
                req = oneapi::mkl::lapack::ungqr_scratchpad_size<T>(*q, m, n, k, lda);
            } else {
                req = oneapi::mkl::lapack::orgqr_scratchpad_size<T>(*q, m, n, k, lda);
            }
            ScratchGuard<T> sg(*q, work, lwork, req);
            try {
                if constexpr (is_complex_t<T>::value) {
                    oneapi::mkl::lapack::ungqr(*q, m, n, k, A, lda, tau, sg.ptr, sg.size).wait();
                } else {
                    oneapi::mkl::lapack::orgqr(*q, m, n, k, A, lda, tau, sg.ptr, sg.size).wait();
                }
            } catch (const oneapi::mkl::lapack::computation_error& e) {
                info = extract_mkl_info(e);
            }
        } else {
            size_t elems = static_cast<size_t>(lda) * static_cast<size_t>(n);
            std::vector<T> hA(elems);
            std::vector<T> hTau(static_cast<size_t>(std::max<int64_t>(1, k)));
            stage_d2h(*q, hA.data(), A, elems);
            if (k > 0) stage_d2h(*q, hTau.data(), tau, static_cast<size_t>(k));
            info = lapacke_orgqr_ungqr<T>(static_cast<int>(m), static_cast<int>(n), static_cast<int>(k),
                                          hA.data(), static_cast<int>(lda), hTau.data());
            stage_h2d(*q, A, hA.data(), elems);
        }
        write_info(*q, devInfo, info);
        return CUSOLVER_STATUS_SUCCESS;
    } catch (const std::bad_alloc&) {
        return CUSOLVER_STATUS_ALLOC_FAILED;
    } catch (const std::exception& e) {
        A770_WARN("[cusolver] ""orgqr/ungqr failed: %s", e.what());
        return CUSOLVER_STATUS_EXECUTION_FAILED;
    }
}

/* ---- ORMQR / UNMQR ---- */
template <typename T>
inline int ormqr_unmqr_bufsize_impl(cusolverDnContext* h, int side, int trans,
                                    int64_t m, int64_t n, int64_t k, int64_t lda, int64_t ldc) {
    if (m <= 0 || n <= 0 || k <= 0) return 1;
    if constexpr (use_gpu_lapack_v<T>) {
        try {
            sycl::queue* q = get_queue(h);
            int64_t sz = 0;
            if constexpr (is_complex_t<T>::value) {
                sz = oneapi::mkl::lapack::unmqr_scratchpad_size<T>(
                    *q, to_mkl_side(side), to_mkl_trans(trans), m, n, k, lda, ldc);
            } else {
                sz = oneapi::mkl::lapack::ormqr_scratchpad_size<T>(
                    *q, to_mkl_side(side), to_mkl_trans(trans), m, n, k, lda, ldc);
            }
            return static_cast<int>(std::max<int64_t>(1, sz));
        } catch (...) {
            return 1;
        }
    }
    return 1;
}

template <typename T>
inline cusolverStatus_t ormqr_unmqr_impl(cusolverDnContext* h, int side, int trans,
                                         int64_t m, int64_t n, int64_t k,
                                         const T* A, int64_t lda, const T* tau,
                                         T* C, int64_t ldc, T* work, int64_t lwork, int* devInfo) {
    if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (!is_valid_side(side) || !is_valid_trans(trans) || m < 0 || n < 0 || k < 0)
        return CUSOLVER_STATUS_INVALID_VALUE;
    sycl::queue* q = get_queue(h);
    if (!q) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (m == 0 || n == 0 || k == 0) {
        write_info(*q, devInfo, 0);
        return CUSOLVER_STATUS_SUCCESS;
    }
    if (!A || !tau || !C) return CUSOLVER_STATUS_INVALID_VALUE;
    int info = 0;
    try {
        if constexpr (use_gpu_lapack_v<T>) {
            int64_t req = 1;
            if constexpr (is_complex_t<T>::value) {
                req = oneapi::mkl::lapack::unmqr_scratchpad_size<T>(
                    *q, to_mkl_side(side), to_mkl_trans(trans), m, n, k, lda, ldc);
            } else {
                req = oneapi::mkl::lapack::ormqr_scratchpad_size<T>(
                    *q, to_mkl_side(side), to_mkl_trans(trans), m, n, k, lda, ldc);
            }
            ScratchGuard<T> sg(*q, work, lwork, req);
            try {
                if constexpr (is_complex_t<T>::value) {
                    oneapi::mkl::lapack::unmqr(*q, to_mkl_side(side), to_mkl_trans(trans),
                                               m, n, k, A, lda, tau, C, ldc, sg.ptr, sg.size).wait();
                } else {
                    oneapi::mkl::lapack::ormqr(*q, to_mkl_side(side), to_mkl_trans(trans),
                                               m, n, k, A, lda, tau, C, ldc, sg.ptr, sg.size).wait();
                }
            } catch (const oneapi::mkl::lapack::computation_error& e) {
                info = extract_mkl_info(e);
            }
        } else {
            size_t a_elems = static_cast<size_t>(lda) * static_cast<size_t>(k);
            size_t c_elems = static_cast<size_t>(ldc) * static_cast<size_t>(n);
            std::vector<T> hA(a_elems), hTau(static_cast<size_t>(k)), hC(c_elems);
            stage_d2h(*q, hA.data(), A, a_elems);
            stage_d2h(*q, hTau.data(), tau, static_cast<size_t>(k));
            stage_d2h(*q, hC.data(), C, c_elems);
            info = lapacke_ormqr_unmqr<T>(to_lapack_side(side), to_lapack_trans(trans),
                                          static_cast<int>(m), static_cast<int>(n), static_cast<int>(k),
                                          hA.data(), static_cast<int>(lda), hTau.data(),
                                          hC.data(), static_cast<int>(ldc));
            stage_h2d(*q, C, hC.data(), c_elems);
        }
        write_info(*q, devInfo, info);
        return CUSOLVER_STATUS_SUCCESS;
    } catch (const std::bad_alloc&) {
        return CUSOLVER_STATUS_ALLOC_FAILED;
    } catch (const std::exception& e) {
        A770_WARN("[cusolver] ""ormqr/unmqr failed: %s", e.what());
        return CUSOLVER_STATUS_EXECUTION_FAILED;
    }
}

/* ---- GESVD ---- */
template <typename T>
inline int gesvd_bufsize_impl(cusolverDnContext* h, int64_t m, int64_t n) {
    if (m <= 0 || n <= 0) return 1;
    if constexpr (use_gpu_lapack_v<T>) {
        try {
            sycl::queue* q = get_queue(h);
            int64_t ldu = std::max<int64_t>(1, m);
            int64_t ldvt = std::max<int64_t>(1, n);
            int64_t sz = oneapi::mkl::lapack::gesvd_scratchpad_size<T>(
                *q, oneapi::mkl::jobsvd::vectors, oneapi::mkl::jobsvd::vectors, m, n, m, ldu, ldvt);
            return static_cast<int>(std::max<int64_t>(1, sz));
        } catch (...) {
            return 1;
        }
    }
    return 1;
}

template <typename T>
inline cusolverStatus_t gesvd_impl(cusolverDnContext* h,
                                   signed char jobu, signed char jobvt,
                                   int64_t m, int64_t n, T* A, int64_t lda,
                                   real_type_t<T>* S, T* U, int64_t ldu,
                                   T* VT, int64_t ldvt,
                                   T* work, int64_t lwork,
                                   real_type_t<T>* rwork, int* devInfo) {
    if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (m < 0 || n < 0 || lda < std::max<int64_t>(1, m))
        return CUSOLVER_STATUS_INVALID_VALUE;
    sycl::queue* q = get_queue(h);
    if (!q) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (m == 0 || n == 0) {
        write_info(*q, devInfo, 0);
        return CUSOLVER_STATUS_SUCCESS;
    }
    if (!A || !S) return CUSOLVER_STATUS_INVALID_VALUE;
    char ju = to_lapack_jobsvd(jobu);
    char jvt = to_lapack_jobsvd(jobvt);
    int64_t safe_ldu = (ju == 'A' || ju == 'S') ? std::max<int64_t>(1, ldu) : std::max<int64_t>(1, ldu);
    int64_t safe_ldvt = (jvt == 'A' || jvt == 'S') ? std::max<int64_t>(1, ldvt) : std::max<int64_t>(1, ldvt);
    int64_t min_mn = std::min(m, n);
    int info = 0;
    try {
        if constexpr (use_gpu_lapack_v<T>) {
            auto mkl_ju = to_mkl_jobsvd(static_cast<signed char>(ju));
            auto mkl_jvt = to_mkl_jobsvd(static_cast<signed char>(jvt));
            int64_t req = oneapi::mkl::lapack::gesvd_scratchpad_size<T>(
                *q, mkl_ju, mkl_jvt, m, n, lda, safe_ldu, safe_ldvt);
            ScratchGuard<T> sg(*q, work, lwork, req);
            try {
                oneapi::mkl::lapack::gesvd(*q, mkl_ju, mkl_jvt, m, n, A, lda, S,
                                           U, safe_ldu, VT, safe_ldvt, sg.ptr, sg.size).wait();
            } catch (const oneapi::mkl::lapack::computation_error& e) {
                info = extract_mkl_info(e);
            }
            (void)rwork;
        } else {
            using R = real_type_t<T>;
            size_t a_elems = static_cast<size_t>(lda) * static_cast<size_t>(n);
            std::vector<T> hA(a_elems);
            std::vector<R> hS(static_cast<size_t>(min_mn), R(0));
            std::vector<R> hSuperb(static_cast<size_t>(std::max<int64_t>(1, min_mn - 1)), R(0));
            int64_t u_cols = (ju == 'A') ? m : (ju == 'S' ? min_mn : 0);
            int64_t vt_cols = (jvt == 'A' || jvt == 'S') ? n : 0;
            std::vector<T> hU(u_cols > 0 ? static_cast<size_t>(safe_ldu) * static_cast<size_t>(u_cols) : 1);
            std::vector<T> hVT(vt_cols > 0 ? static_cast<size_t>(safe_ldvt) * static_cast<size_t>(vt_cols) : 1);
            stage_d2h(*q, hA.data(), A, a_elems);
            info = lapacke_gesvd<T>(ju, jvt, static_cast<int>(m), static_cast<int>(n),
                                    hA.data(), static_cast<int>(lda), hS.data(),
                                    (u_cols > 0) ? hU.data() : nullptr, static_cast<int>(safe_ldu),
                                    (vt_cols > 0) ? hVT.data() : nullptr, static_cast<int>(safe_ldvt),
                                    hSuperb.data());
            stage_h2d(*q, A, hA.data(), a_elems);
            stage_h2d(*q, S, hS.data(), static_cast<size_t>(min_mn));
            if (u_cols > 0 && U) stage_h2d(*q, U, hU.data(), static_cast<size_t>(safe_ldu) * static_cast<size_t>(u_cols));
            if (vt_cols > 0 && VT) stage_h2d(*q, VT, hVT.data(), static_cast<size_t>(safe_ldvt) * static_cast<size_t>(vt_cols));
            if (rwork && min_mn > 1) stage_h2d(*q, rwork, hSuperb.data(), static_cast<size_t>(min_mn - 1));
        }
        write_info(*q, devInfo, info);
        return CUSOLVER_STATUS_SUCCESS;
    } catch (const std::bad_alloc&) {
        return CUSOLVER_STATUS_ALLOC_FAILED;
    } catch (const std::exception& e) {
        A770_WARN("[cusolver] ""gesvd failed: %s", e.what());
        return CUSOLVER_STATUS_EXECUTION_FAILED;
    }
}

/* ---- GESVDJ / GESVDJ BATCHED (backed by gesvd + conj-transpose VT->V) ---- */
template <typename T>
inline int gesvdj_bufsize_impl(cusolverDnContext* h, int m, int n, int econ, int batchSize) {
    (void)batchSize;
    int64_t k = std::min(m, n);
    int64_t vt_cols = econ ? k : n;
    int64_t extra = static_cast<int64_t>(vt_cols) * static_cast<int64_t>(n);
    return gesvd_bufsize_impl<T>(h, m, n) + static_cast<int>(std::min<int64_t>(extra, 16 * 1024 * 1024));
}

template <typename T>
inline cusolverStatus_t gesvdj_single_impl(cusolverDnContext* h, int jobz, int econ,
                                           int m, int n, T* A, int lda,
                                           real_type_t<T>* S, T* U, int ldu,
                                           T* V, int ldv,
                                           T* work, int lwork, int* devInfo,
                                           const gesvdjInfo* params) {
    (void)params;
    if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (!is_valid_eigmode(jobz) || m < 0 || n < 0 || lda < std::max(1, m))
        return CUSOLVER_STATUS_INVALID_VALUE;
    sycl::queue* q = get_queue(h);
    if (!q) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (m == 0 || n == 0) {
        write_info(*q, devInfo, 0);
        return CUSOLVER_STATUS_SUCCESS;
    }
    if (!A || !S) return CUSOLVER_STATUS_INVALID_VALUE;
    bool need_vec = (jobz == CUSOLVER_EIG_MODE_VECTOR);
    int64_t min_mn = std::min(m, n);
    int64_t vt_rows = need_vec ? (econ ? min_mn : n) : 0;
    signed char ju = need_vec ? (econ ? 'S' : 'A') : 'N';
    signed char jvt = need_vec ? (econ ? 'S' : 'A') : 'N';
    int info = 0;
    try {
        if constexpr (use_gpu_lapack_v<T>) {
            int64_t ldvt = std::max<int64_t>(1, vt_rows);
            T* vt_dev = nullptr;
            if (need_vec) {
                vt_dev = sycl::malloc_device<T>(static_cast<size_t>(ldvt) * static_cast<size_t>(n), *q);
                if (!vt_dev) throw std::bad_alloc();
            }
            auto mkl_ju = to_mkl_jobsvd(ju);
            auto mkl_jvt = to_mkl_jobsvd(jvt);
            int64_t req = oneapi::mkl::lapack::gesvd_scratchpad_size<T>(
                *q, mkl_ju, mkl_jvt, m, n, lda, std::max(1, ldu), ldvt);
            ScratchGuard<T> sg(*q, work, lwork, req);
            try {
                oneapi::mkl::lapack::gesvd(*q, mkl_ju, mkl_jvt, m, n, A, lda, S,
                                           need_vec ? U : nullptr, std::max(1, ldu),
                                           need_vec ? vt_dev : nullptr, ldvt,
                                           sg.ptr, sg.size).wait();
            } catch (const oneapi::mkl::lapack::computation_error& e) {
                info = extract_mkl_info(e);
            }
            if (need_vec && vt_dev) {
                if (V) conj_transpose_gpu(*q, V, ldv, vt_dev, ldvt, vt_rows, n);
                sycl::free(vt_dev, *q);
            }
        } else {
            using R = real_type_t<T>;
            size_t a_elems = static_cast<size_t>(lda) * static_cast<size_t>(n);
            std::vector<T> hA(a_elems);
            std::vector<R> hS(static_cast<size_t>(min_mn), R(0));
            std::vector<R> hSuperb(static_cast<size_t>(std::max<int64_t>(1, min_mn - 1)), R(0));
            int64_t u_cols = need_vec ? (econ ? min_mn : m) : 0;
            int64_t ldvt = std::max<int64_t>(1, vt_rows);
            std::vector<T> hU(u_cols > 0 ? static_cast<size_t>(std::max(1, ldu)) * static_cast<size_t>(u_cols) : 1);
            std::vector<T> hVT(vt_rows > 0 ? static_cast<size_t>(ldvt) * static_cast<size_t>(n) : 1);
            std::vector<T> hV(vt_rows > 0 ? static_cast<size_t>(std::max(1, ldv)) * static_cast<size_t>(vt_rows) : 1);
            stage_d2h(*q, hA.data(), A, a_elems);
            info = lapacke_gesvd<T>(static_cast<char>(ju), static_cast<char>(jvt), m, n,
                                    hA.data(), lda, hS.data(),
                                    u_cols > 0 ? hU.data() : nullptr, std::max(1, ldu),
                                    vt_rows > 0 ? hVT.data() : nullptr, static_cast<int>(ldvt),
                                    hSuperb.data());
            stage_h2d(*q, S, hS.data(), static_cast<size_t>(min_mn));
            if (need_vec && U && u_cols > 0) stage_h2d(*q, U, hU.data(), static_cast<size_t>(std::max(1, ldu)) * static_cast<size_t>(u_cols));
            if (need_vec && V && vt_rows > 0) {
                conj_transpose_host(hV.data(), ldv, hVT.data(), ldvt, vt_rows, n);
                stage_h2d(*q, V, hV.data(), static_cast<size_t>(std::max(1, ldv)) * static_cast<size_t>(vt_rows));
            }
        }
        write_info(*q, devInfo, info);
        return CUSOLVER_STATUS_SUCCESS;
    } catch (const std::bad_alloc&) {
        return CUSOLVER_STATUS_ALLOC_FAILED;
    } catch (const std::exception& e) {
        A770_WARN("[cusolver] ""gesvdj failed: %s", e.what());
        return CUSOLVER_STATUS_EXECUTION_FAILED;
    }
}

template <typename T>
inline cusolverStatus_t gesvdj_batched_impl(cusolverDnContext* h, int jobz,
                                            int m, int n, T* A, int lda,
                                            real_type_t<T>* S, T* U, int ldu,
                                            T* V, int ldv,
                                            T* work, int lwork, int* devInfo,
                                            const gesvdjInfo* params, int batchSize) {
    if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (batchSize < 0) return CUSOLVER_STATUS_INVALID_VALUE;
    if (batchSize == 0) return CUSOLVER_STATUS_SUCCESS;
    sycl::queue* q = get_queue(h);
    if (!q) return CUSOLVER_STATUS_NOT_INITIALIZED;
    int64_t strideA = static_cast<int64_t>(lda) * static_cast<int64_t>(n);
    int64_t strideS = std::min(m, n);
    int64_t strideU = static_cast<int64_t>(ldu) * static_cast<int64_t>(m);
    int64_t strideV = static_cast<int64_t>(ldv) * static_cast<int64_t>(n);
    std::vector<int> infos(static_cast<size_t>(batchSize), 0);
    for (int b = 0; b < batchSize; ++b) {
        int binfo = 0;
        cusolverStatus_t st = gesvdj_single_impl<T>(
            h, jobz, 0, m, n,
            A + b * strideA, lda,
            S + b * strideS,
            U ? (U + b * strideU) : nullptr, ldu,
            V ? (V + b * strideV) : nullptr, ldv,
            work, lwork, &binfo, params);
        if (st != CUSOLVER_STATUS_SUCCESS) return st;
        infos[static_cast<size_t>(b)] = binfo;
    }
    write_info_array(*q, devInfo, infos);
    return CUSOLVER_STATUS_SUCCESS;
}

/* ---- GESVDA STRIDED BATCHED ---- */
template <typename T>
inline cusolverStatus_t gesvda_strided_batched_impl(cusolverDnContext* h, int jobz, int rank,
                                                    int m, int n,
                                                    const T* A, int lda, long long strideA,
                                                    real_type_t<T>* S, long long strideS,
                                                    T* U, int ldu, long long strideU,
                                                    T* V, int ldv, long long strideV,
                                                    T* work, int lwork, int* devInfo, int batchSize) {
    if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (!is_valid_eigmode(jobz) || m < 0 || n < 0 || rank < 0 || batchSize < 0)
        return CUSOLVER_STATUS_INVALID_VALUE;
    if (batchSize == 0) return CUSOLVER_STATUS_SUCCESS;
    sycl::queue* q = get_queue(h);
    if (!q) return CUSOLVER_STATUS_NOT_INITIALIZED;
    bool need_vec = (jobz == CUSOLVER_EIG_MODE_VECTOR);
    int64_t min_mn = std::min(m, n);
    int64_t out_rank = std::min<int64_t>(std::max<int>(1, rank), min_mn);
    std::vector<int> infos(static_cast<size_t>(batchSize), 0);
    try {
        T* tmpA_dev = nullptr;
        T* tmpU_dev = nullptr;
        T* tmpV_dev = nullptr;
        real_type_t<T>* tmpS_dev = nullptr;
        size_t a_elems = static_cast<size_t>(lda) * static_cast<size_t>(n);
        if constexpr (use_gpu_lapack_v<T>) {
            tmpA_dev = sycl::malloc_device<T>(a_elems, *q);
            tmpS_dev = sycl::malloc_device<real_type_t<T>>(static_cast<size_t>(min_mn), *q);
            if (need_vec) {
                tmpU_dev = sycl::malloc_device<T>(static_cast<size_t>(m) * static_cast<size_t>(min_mn), *q);
                tmpV_dev = sycl::malloc_device<T>(static_cast<size_t>(n) * static_cast<size_t>(min_mn), *q);
            }
        }
        for (int b = 0; b < batchSize; ++b) {
            int binfo = 0;
            const T* Ab = A + static_cast<int64_t>(b) * strideA;
            real_type_t<T>* Sb = S + static_cast<int64_t>(b) * strideS;
            T* Ub = U ? (U + static_cast<int64_t>(b) * strideU) : nullptr;
            T* Vb = V ? (V + static_cast<int64_t>(b) * strideV) : nullptr;
            if constexpr (use_gpu_lapack_v<T>) {
                q->memcpy(tmpA_dev, Ab, a_elems * sizeof(T)).wait();
                cusolverStatus_t st = gesvdj_single_impl<T>(
                    h, jobz, 1, m, n, tmpA_dev, lda, tmpS_dev,
                    tmpU_dev, m, tmpV_dev, n, work, lwork, &binfo, nullptr);
                if (st != CUSOLVER_STATUS_SUCCESS) {
                    if (tmpA_dev) sycl::free(tmpA_dev, *q);
                    if (tmpS_dev) sycl::free(tmpS_dev, *q);
                    if (tmpU_dev) sycl::free(tmpU_dev, *q);
                    if (tmpV_dev) sycl::free(tmpV_dev, *q);
                    return st;
                }
                q->memcpy(Sb, tmpS_dev, static_cast<size_t>(out_rank) * sizeof(real_type_t<T>)).wait();
                if (need_vec && Ub) copy_colmajor_gpu(*q, Ub, ldu, tmpU_dev, m, m, out_rank);
                if (need_vec && Vb) copy_colmajor_gpu(*q, Vb, ldv, tmpV_dev, n, n, out_rank);
            } else {
                std::vector<T> hA(a_elems);
                std::vector<real_type_t<T>> hS(static_cast<size_t>(min_mn), real_type_t<T>(0));
                std::vector<T> hU(need_vec ? static_cast<size_t>(m) * static_cast<size_t>(min_mn) : 1);
                std::vector<T> hV(need_vec ? static_cast<size_t>(n) * static_cast<size_t>(min_mn) : 1);
                stage_d2h(*q, hA.data(), Ab, a_elems);
                cusolverStatus_t st = gesvdj_single_impl<T>(
                    h, jobz, 1, m, n, hA.data(), lda, hS.data(),
                    need_vec ? hU.data() : nullptr, m,
                    need_vec ? hV.data() : nullptr, n,
                    nullptr, 0, &binfo, nullptr);
                if (st != CUSOLVER_STATUS_SUCCESS) return st;
                stage_h2d(*q, Sb, hS.data(), static_cast<size_t>(out_rank));
                if (need_vec && Ub) {
                    for (int64_t c = 0; c < out_rank; ++c)
                        stage_h2d(*q, Ub + c * ldu, hU.data() + c * m, static_cast<size_t>(m));
                }
                if (need_vec && Vb) {
                    for (int64_t c = 0; c < out_rank; ++c)
                        stage_h2d(*q, Vb + c * ldv, hV.data() + c * n, static_cast<size_t>(n));
                }
            }
            infos[static_cast<size_t>(b)] = binfo;
        }
        if (tmpA_dev) sycl::free(tmpA_dev, *q);
        if (tmpS_dev) sycl::free(tmpS_dev, *q);
        if (tmpU_dev) sycl::free(tmpU_dev, *q);
        if (tmpV_dev) sycl::free(tmpV_dev, *q);
        write_info_array(*q, devInfo, infos);
        return CUSOLVER_STATUS_SUCCESS;
    } catch (const std::bad_alloc&) {
        return CUSOLVER_STATUS_ALLOC_FAILED;
    } catch (const std::exception& e) {
        A770_WARN("[cusolver] ""gesvdaStridedBatched failed: %s", e.what());
        return CUSOLVER_STATUS_EXECUTION_FAILED;
    }
}

/* ---- SYEVD / HEEVD (+ SYEVJ / HEEVJ) ---- */
template <typename T>
inline int syevd_heevd_bufsize_impl(cusolverDnContext* h, int jobz, int uplo, int64_t n, int64_t lda) {
    if (n <= 0 || lda < std::max<int64_t>(1, n)) return 1;
    if constexpr (use_gpu_lapack_v<T>) {
        try {
            sycl::queue* q = get_queue(h);
            int64_t sz = 0;
            if constexpr (is_complex_t<T>::value) {
                sz = oneapi::mkl::lapack::heevd_scratchpad_size<T>(*q, to_mkl_job(jobz), to_mkl_uplo(uplo), n, lda);
            } else {
                sz = oneapi::mkl::lapack::syevd_scratchpad_size<T>(*q, to_mkl_job(jobz), to_mkl_uplo(uplo), n, lda);
            }
            return static_cast<int>(std::max<int64_t>(1, sz));
        } catch (...) {
            return 1;
        }
    }
    return 1;
}

template <typename T>
inline cusolverStatus_t syevd_heevd_impl(cusolverDnContext* h, int jobz, int uplo, int64_t n,
                                         T* A, int64_t lda, real_type_t<T>* W,
                                         T* work, int64_t lwork, int* devInfo) {
    if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (!is_valid_eigmode(jobz) || !is_valid_uplo(uplo) || n < 0 || lda < std::max<int64_t>(1, n))
        return CUSOLVER_STATUS_INVALID_VALUE;
    sycl::queue* q = get_queue(h);
    if (!q) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (n == 0) {
        write_info(*q, devInfo, 0);
        return CUSOLVER_STATUS_SUCCESS;
    }
    if (!A || !W) return CUSOLVER_STATUS_INVALID_VALUE;
    int info = 0;
    try {
        if constexpr (use_gpu_lapack_v<T>) {
            int64_t req = 1;
            if constexpr (is_complex_t<T>::value) {
                req = oneapi::mkl::lapack::heevd_scratchpad_size<T>(*q, to_mkl_job(jobz), to_mkl_uplo(uplo), n, lda);
            } else {
                req = oneapi::mkl::lapack::syevd_scratchpad_size<T>(*q, to_mkl_job(jobz), to_mkl_uplo(uplo), n, lda);
            }
            ScratchGuard<T> sg(*q, work, lwork, req);
            try {
                if constexpr (is_complex_t<T>::value) {
                    oneapi::mkl::lapack::heevd(*q, to_mkl_job(jobz), to_mkl_uplo(uplo), n, A, lda, W, sg.ptr, sg.size).wait();
                } else {
                    oneapi::mkl::lapack::syevd(*q, to_mkl_job(jobz), to_mkl_uplo(uplo), n, A, lda, W, sg.ptr, sg.size).wait();
                }
            } catch (const oneapi::mkl::lapack::computation_error& e) {
                info = extract_mkl_info(e);
            }
        } else {
            size_t elems = static_cast<size_t>(lda) * static_cast<size_t>(n);
            std::vector<T> hA(elems);
            std::vector<real_type_t<T>> hW(static_cast<size_t>(n), real_type_t<T>(0));
            stage_d2h(*q, hA.data(), A, elems);
            info = lapacke_syevd_heevd<T>(to_lapack_jobz(jobz), to_lapack_uplo(uplo),
                                          static_cast<int>(n), hA.data(), static_cast<int>(lda), hW.data());
            stage_h2d(*q, A, hA.data(), elems);
            stage_h2d(*q, W, hW.data(), static_cast<size_t>(n));
        }
        write_info(*q, devInfo, info);
        return CUSOLVER_STATUS_SUCCESS;
    } catch (const std::bad_alloc&) {
        return CUSOLVER_STATUS_ALLOC_FAILED;
    } catch (const std::exception& e) {
        A770_WARN("[cusolver] ""syevd/heevd failed: %s", e.what());
        return CUSOLVER_STATUS_EXECUTION_FAILED;
    }
}

template <typename T>
inline cusolverStatus_t syevj_heevj_batched_impl(cusolverDnContext* h, int jobz, int uplo, int n,
                                                 T* A, int lda, real_type_t<T>* W,
                                                 T* work, int lwork, int* info,
                                                 const syevjInfo* params, int batchSize) {
    (void)params;
    if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (batchSize < 0) return CUSOLVER_STATUS_INVALID_VALUE;
    if (batchSize == 0) return CUSOLVER_STATUS_SUCCESS;
    sycl::queue* q = get_queue(h);
    if (!q) return CUSOLVER_STATUS_NOT_INITIALIZED;
    int64_t strideA = static_cast<int64_t>(lda) * static_cast<int64_t>(n);
    std::vector<int> infos(static_cast<size_t>(batchSize), 0);
    for (int b = 0; b < batchSize; ++b) {
        int binfo = 0;
        cusolverStatus_t st = syevd_heevd_impl<T>(
            h, jobz, uplo, n, A + b * strideA, lda, W + b * n, work, lwork, &binfo);
        if (st != CUSOLVER_STATUS_SUCCESS) return st;
        infos[static_cast<size_t>(b)] = binfo;
    }
    write_info_array(*q, info, infos);
    return CUSOLVER_STATUS_SUCCESS;
}

/* ---- SYGVD ---- */
template <typename T>
inline int sygvd_bufsize_impl(cusolverDnContext* h, int itype, int jobz, int uplo, int n, int lda, int ldb) {
    if (n <= 0) return 1;
    if constexpr (use_gpu_lapack_v<T>) {
        try {
            sycl::queue* q = get_queue(h);
            int64_t sz = oneapi::mkl::lapack::sygvd_scratchpad_size<T>(
                *q, itype, to_mkl_job(jobz), to_mkl_uplo(uplo), n, lda, ldb);
            return static_cast<int>(std::max<int64_t>(1, sz));
        } catch (...) {
            return 1;
        }
    }
    return 1;
}

template <typename T>
inline cusolverStatus_t sygvd_impl(cusolverDnContext* h, int itype, int jobz, int uplo, int n,
                                   T* A, int lda, T* B, int ldb, T* W,
                                   T* work, int lwork, int* devInfo) {
    if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (itype < 1 || itype > 3 || !is_valid_eigmode(jobz) || !is_valid_uplo(uplo) ||
        n < 0 || lda < std::max(1, n) || ldb < std::max(1, n))
        return CUSOLVER_STATUS_INVALID_VALUE;
    sycl::queue* q = get_queue(h);
    if (!q) return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (n == 0) {
        write_info(*q, devInfo, 0);
        return CUSOLVER_STATUS_SUCCESS;
    }
    if (!A || !B || !W) return CUSOLVER_STATUS_INVALID_VALUE;
    int info = 0;
    try {
        if constexpr (use_gpu_lapack_v<T>) {
            int64_t req = oneapi::mkl::lapack::sygvd_scratchpad_size<T>(
                *q, itype, to_mkl_job(jobz), to_mkl_uplo(uplo), n, lda, ldb);
            ScratchGuard<T> sg(*q, work, lwork, req);
            try {
                oneapi::mkl::lapack::sygvd(*q, itype, to_mkl_job(jobz), to_mkl_uplo(uplo),
                                           n, A, lda, B, ldb, W, sg.ptr, sg.size).wait();
            } catch (const oneapi::mkl::lapack::computation_error& e) {
                info = extract_mkl_info(e);
            }
        } else {
            size_t a_elems = static_cast<size_t>(lda) * static_cast<size_t>(n);
            size_t b_elems = static_cast<size_t>(ldb) * static_cast<size_t>(n);
            std::vector<T> hA(a_elems), hB(b_elems), hW(static_cast<size_t>(n), T(0));
            stage_d2h(*q, hA.data(), A, a_elems);
            stage_d2h(*q, hB.data(), B, b_elems);
            info = lapacke_sygvd<T>(itype, to_lapack_jobz(jobz), to_lapack_uplo(uplo),
                                    n, hA.data(), lda, hB.data(), ldb, hW.data());
            stage_h2d(*q, A, hA.data(), a_elems);
            stage_h2d(*q, B, hB.data(), b_elems);
            stage_h2d(*q, W, hW.data(), static_cast<size_t>(n));
        }
        write_info(*q, devInfo, info);
        return CUSOLVER_STATUS_SUCCESS;
    } catch (const std::bad_alloc&) {
        return CUSOLVER_STATUS_ALLOC_FAILED;
    } catch (const std::exception& e) {
        A770_WARN("[cusolver] ""sygvd failed: %s", e.what());
        return CUSOLVER_STATUS_EXECUTION_FAILED;
    }
}

inline size_t dtype_bytes(int dt) {
    switch (dt) {
        case CUDA_R_32F: return 4;
        case CUDA_R_64F: return 8;
        case CUDA_C_32F: return 8;
        case CUDA_C_64F: return 16;
        default:         return 0;
    }
}

} // namespace a770_cusolver

using namespace a770_cusolver;

extern "C" {

/* =========================================================================
 * Lifecycle, Stream, Params, Info
 * ========================================================================= */
int cusolverGetVersion(int* version) {
    if (!version) return CUSOLVER_STATUS_INVALID_VALUE;
    *version = CUSOLVER_VERSION_VALUE;
    return CUSOLVER_STATUS_SUCCESS;
}

int cusolverGetProperty(int type, int* value) {
    if (!value) return CUSOLVER_STATUS_INVALID_VALUE;
    switch (type) {
        case MAJOR_VERSION: *value = CUSOLVER_VER_MAJOR; return CUSOLVER_STATUS_SUCCESS;
        case MINOR_VERSION: *value = CUSOLVER_VER_MINOR; return CUSOLVER_STATUS_SUCCESS;
        case PATCH_LEVEL:   *value = CUSOLVER_VER_PATCH; return CUSOLVER_STATUS_SUCCESS;
        default:            return CUSOLVER_STATUS_INVALID_VALUE;
    }
}

int cusolverDnCreate(cusolverDnContext** handle) {
    a770_cu_uvm_compat::ensure_cupy_runtime_uvm_compat();
    if (!handle) return CUSOLVER_STATUS_INVALID_VALUE;
    a770_init();
    auto* ctx = new (std::nothrow) cusolverDnContext();
    if (!ctx) return CUSOLVER_STATUS_ALLOC_FAILED;
    int dev = a770_get_current_device();
    ctx->device_index = dev >= 0 ? dev : 0;
    ctx->stream = nullptr;
    *handle = ctx;
    return CUSOLVER_STATUS_SUCCESS;
}

int cusolverDnDestroy(cusolverDnContext* handle) {
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    delete handle;
    return CUSOLVER_STATUS_SUCCESS;
}

int cusolverDnSetStream(cusolverDnContext* handle, void* streamId) {
    if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
    handle->stream = streamId;
    return CUSOLVER_STATUS_SUCCESS;
}

int cusolverDnGetStream(cusolverDnContext* handle, void** streamId) {
    if (!handle || !streamId) return CUSOLVER_STATUS_INVALID_VALUE;
    *streamId = handle->stream;
    return CUSOLVER_STATUS_SUCCESS;
}

int cusolverDnCreateParams(cusolverDnParams** params) {
    if (!params) return CUSOLVER_STATUS_INVALID_VALUE;
    auto* p = new (std::nothrow) cusolverDnParams();
    if (!p) return CUSOLVER_STATUS_ALLOC_FAILED;
    *params = p;
    return CUSOLVER_STATUS_SUCCESS;
}

int cusolverDnDestroyParams(cusolverDnParams* params) {
    delete params;
    return CUSOLVER_STATUS_SUCCESS;
}

int cusolverDnCreateGesvdjInfo(gesvdjInfo** info) {
    if (!info) return CUSOLVER_STATUS_INVALID_VALUE;
    auto* p = new (std::nothrow) gesvdjInfo();
    if (!p) return CUSOLVER_STATUS_ALLOC_FAILED;
    *info = p;
    return CUSOLVER_STATUS_SUCCESS;
}

int cusolverDnDestroyGesvdjInfo(gesvdjInfo* info) {
    delete info;
    return CUSOLVER_STATUS_SUCCESS;
}

int cusolverDnXgesvdjSetTolerance(gesvdjInfo* info, double tolerance) {
    if (!info) return CUSOLVER_STATUS_INVALID_VALUE;
    info->tolerance = tolerance;
    return CUSOLVER_STATUS_SUCCESS;
}

int cusolverDnXgesvdjSetMaxSweeps(gesvdjInfo* info, int max_sweeps) {
    if (!info) return CUSOLVER_STATUS_INVALID_VALUE;
    info->max_sweeps = max_sweeps;
    return CUSOLVER_STATUS_SUCCESS;
}

int cusolverDnXgesvdjSetSortEig(gesvdjInfo* info, int sort_svd) {
    if (!info) return CUSOLVER_STATUS_INVALID_VALUE;
    info->sort_eig = sort_svd;
    return CUSOLVER_STATUS_SUCCESS;
}

int cusolverDnCreateSyevjInfo(syevjInfo** info) {
    if (!info) return CUSOLVER_STATUS_INVALID_VALUE;
    auto* p = new (std::nothrow) syevjInfo();
    if (!p) return CUSOLVER_STATUS_ALLOC_FAILED;
    *info = p;
    return CUSOLVER_STATUS_SUCCESS;
}

int cusolverDnDestroySyevjInfo(syevjInfo* info) {
    delete info;
    return CUSOLVER_STATUS_SUCCESS;
}

int cusolverDnXsyevjSetTolerance(syevjInfo* info, double tolerance) {
    if (!info) return CUSOLVER_STATUS_INVALID_VALUE;
    info->tolerance = tolerance;
    return CUSOLVER_STATUS_SUCCESS;
}

int cusolverDnXsyevjSetMaxSweeps(syevjInfo* info, int max_sweeps) {
    if (!info) return CUSOLVER_STATUS_INVALID_VALUE;
    info->max_sweeps = max_sweeps;
    return CUSOLVER_STATUS_SUCCESS;
}

int cusolverDnXsyevjSetSortEig(syevjInfo* info, int sort_eig) {
    if (!info) return CUSOLVER_STATUS_INVALID_VALUE;
    info->sort_eig = sort_eig;
    return CUSOLVER_STATUS_SUCCESS;
}

/* =========================================================================
 * Legacy POTRF / POTRS / POTRI (S/D/C/Z)
 * ========================================================================= */
int cusolverDnSpotrf_bufferSize(cusolverDnContext* h, int u, int n, float* A, int lda, int* lwork) { (void)A; if (!h || !lwork) return CUSOLVER_STATUS_INVALID_VALUE; *lwork = potrf_bufsize_impl<float>(h, u, n, lda); return CUSOLVER_STATUS_SUCCESS; }
int cusolverDnDpotrf_bufferSize(cusolverDnContext* h, int u, int n, double* A, int lda, int* lwork) { (void)A; if (!h || !lwork) return CUSOLVER_STATUS_INVALID_VALUE; *lwork = potrf_bufsize_impl<double>(h, u, n, lda); return CUSOLVER_STATUS_SUCCESS; }
int cusolverDnCpotrf_bufferSize(cusolverDnContext* h, int u, int n, cuFloatComplex* A, int lda, int* lwork) { (void)A; if (!h || !lwork) return CUSOLVER_STATUS_INVALID_VALUE; *lwork = potrf_bufsize_impl<std::complex<float>>(h, u, n, lda); return CUSOLVER_STATUS_SUCCESS; }
int cusolverDnZpotrf_bufferSize(cusolverDnContext* h, int u, int n, cuDoubleComplex* A, int lda, int* lwork) { (void)A; if (!h || !lwork) return CUSOLVER_STATUS_INVALID_VALUE; *lwork = potrf_bufsize_impl<std::complex<double>>(h, u, n, lda); return CUSOLVER_STATUS_SUCCESS; }

int cusolverDnSpotrf(cusolverDnContext* h, int u, int n, float* A, int lda, float* work, int lwork, int* info) { return potrf_impl<float>(h, u, n, A, lda, work, lwork, info); }
int cusolverDnDpotrf(cusolverDnContext* h, int u, int n, double* A, int lda, double* work, int lwork, int* info) { return potrf_impl<double>(h, u, n, A, lda, work, lwork, info); }
int cusolverDnCpotrf(cusolverDnContext* h, int u, int n, cuFloatComplex* A, int lda, cuFloatComplex* work, int lwork, int* info) { return potrf_impl<std::complex<float>>(h, u, n, reinterpret_cast<std::complex<float>*>(A), lda, reinterpret_cast<std::complex<float>*>(work), lwork, info); }
int cusolverDnZpotrf(cusolverDnContext* h, int u, int n, cuDoubleComplex* A, int lda, cuDoubleComplex* work, int lwork, int* info) { return potrf_impl<std::complex<double>>(h, u, n, reinterpret_cast<std::complex<double>*>(A), lda, reinterpret_cast<std::complex<double>*>(work), lwork, info); }

int cusolverDnSpotrs(cusolverDnContext* h, int u, int n, int nrhs, const float* A, int lda, float* B, int ldb, int* info) { return potrs_impl<float>(h, u, n, nrhs, A, lda, B, ldb, info); }
int cusolverDnDpotrs(cusolverDnContext* h, int u, int n, int nrhs, const double* A, int lda, double* B, int ldb, int* info) { return potrs_impl<double>(h, u, n, nrhs, A, lda, B, ldb, info); }
int cusolverDnCpotrs(cusolverDnContext* h, int u, int n, int nrhs, const cuFloatComplex* A, int lda, cuFloatComplex* B, int ldb, int* info) { return potrs_impl<std::complex<float>>(h, u, n, nrhs, reinterpret_cast<const std::complex<float>*>(A), lda, reinterpret_cast<std::complex<float>*>(B), ldb, info); }
int cusolverDnZpotrs(cusolverDnContext* h, int u, int n, int nrhs, const cuDoubleComplex* A, int lda, cuDoubleComplex* B, int ldb, int* info) { return potrs_impl<std::complex<double>>(h, u, n, nrhs, reinterpret_cast<const std::complex<double>*>(A), lda, reinterpret_cast<std::complex<double>*>(B), ldb, info); }

int cusolverDnSpotri_bufferSize(cusolverDnContext* h, int u, int n, float* A, int lda, int* lwork) { (void)A; if (!h || !lwork) return CUSOLVER_STATUS_INVALID_VALUE; *lwork = potri_bufsize_impl<float>(h, u, n, lda); return CUSOLVER_STATUS_SUCCESS; }
int cusolverDnDpotri_bufferSize(cusolverDnContext* h, int u, int n, double* A, int lda, int* lwork) { (void)A; if (!h || !lwork) return CUSOLVER_STATUS_INVALID_VALUE; *lwork = potri_bufsize_impl<double>(h, u, n, lda); return CUSOLVER_STATUS_SUCCESS; }
int cusolverDnCpotri_bufferSize(cusolverDnContext* h, int u, int n, cuFloatComplex* A, int lda, int* lwork) { (void)A; if (!h || !lwork) return CUSOLVER_STATUS_INVALID_VALUE; *lwork = potri_bufsize_impl<std::complex<float>>(h, u, n, lda); return CUSOLVER_STATUS_SUCCESS; }
int cusolverDnZpotri_bufferSize(cusolverDnContext* h, int u, int n, cuDoubleComplex* A, int lda, int* lwork) { (void)A; if (!h || !lwork) return CUSOLVER_STATUS_INVALID_VALUE; *lwork = potri_bufsize_impl<std::complex<double>>(h, u, n, lda); return CUSOLVER_STATUS_SUCCESS; }

int cusolverDnSpotri(cusolverDnContext* h, int u, int n, float* A, int lda, float* work, int lwork, int* info) { return potri_impl<float>(h, u, n, A, lda, work, lwork, info); }
int cusolverDnDpotri(cusolverDnContext* h, int u, int n, double* A, int lda, double* work, int lwork, int* info) { return potri_impl<double>(h, u, n, A, lda, work, lwork, info); }
int cusolverDnCpotri(cusolverDnContext* h, int u, int n, cuFloatComplex* A, int lda, cuFloatComplex* work, int lwork, int* info) { return potri_impl<std::complex<float>>(h, u, n, reinterpret_cast<std::complex<float>*>(A), lda, reinterpret_cast<std::complex<float>*>(work), lwork, info); }
int cusolverDnZpotri(cusolverDnContext* h, int u, int n, cuDoubleComplex* A, int lda, cuDoubleComplex* work, int lwork, int* info) { return potri_impl<std::complex<double>>(h, u, n, reinterpret_cast<std::complex<double>*>(A), lda, reinterpret_cast<std::complex<double>*>(work), lwork, info); }

/* =========================================================================
 * Batched POTRF / POTRS (S/D/C/Z) — torch_cuda.dll imports
 * ========================================================================= */
int cusolverDnSpotrfBatched(cusolverDnContext* h, int u, int n, float* Aarray[], int lda, int* infoArray, int batchSize) { return potrf_batched_impl<float>(h, u, n, Aarray, lda, infoArray, batchSize); }
int cusolverDnDpotrfBatched(cusolverDnContext* h, int u, int n, double* Aarray[], int lda, int* infoArray, int batchSize) { return potrf_batched_impl<double>(h, u, n, Aarray, lda, infoArray, batchSize); }
int cusolverDnCpotrfBatched(cusolverDnContext* h, int u, int n, cuFloatComplex* Aarray[], int lda, int* infoArray, int batchSize) { return potrf_batched_impl<std::complex<float>>(h, u, n, reinterpret_cast<std::complex<float>* const*>(Aarray), lda, infoArray, batchSize); }
int cusolverDnZpotrfBatched(cusolverDnContext* h, int u, int n, cuDoubleComplex* Aarray[], int lda, int* infoArray, int batchSize) { return potrf_batched_impl<std::complex<double>>(h, u, n, reinterpret_cast<std::complex<double>* const*>(Aarray), lda, infoArray, batchSize); }

int cusolverDnSpotrsBatched(cusolverDnContext* h, int u, int n, int nrhs, float* Aarray[], int lda, float* Barray[], int ldb, int* info, int batchSize) { return potrs_batched_impl<float>(h, u, n, nrhs, Aarray, lda, Barray, ldb, info, batchSize); }
int cusolverDnDpotrsBatched(cusolverDnContext* h, int u, int n, int nrhs, double* Aarray[], int lda, double* Barray[], int ldb, int* info, int batchSize) { return potrs_batched_impl<double>(h, u, n, nrhs, Aarray, lda, Barray, ldb, info, batchSize); }
int cusolverDnCpotrsBatched(cusolverDnContext* h, int u, int n, int nrhs, cuFloatComplex* Aarray[], int lda, cuFloatComplex* Barray[], int ldb, int* info, int batchSize) { return potrs_batched_impl<std::complex<float>>(h, u, n, nrhs, reinterpret_cast<std::complex<float>* const*>(Aarray), lda, reinterpret_cast<std::complex<float>* const*>(Barray), ldb, info, batchSize); }
int cusolverDnZpotrsBatched(cusolverDnContext* h, int u, int n, int nrhs, cuDoubleComplex* Aarray[], int lda, cuDoubleComplex* Barray[], int ldb, int* info, int batchSize) { return potrs_batched_impl<std::complex<double>>(h, u, n, nrhs, reinterpret_cast<std::complex<double>* const*>(Aarray), lda, reinterpret_cast<std::complex<double>* const*>(Barray), ldb, info, batchSize); }

/* =========================================================================
 * GETRF / GETRS (S/D/C/Z) — torch_cuda.dll imports
 * ========================================================================= */
int cusolverDnSgetrf_bufferSize(cusolverDnContext* h, int m, int n, float* A, int lda, int* lwork) { (void)A; if (!h || !lwork) return CUSOLVER_STATUS_INVALID_VALUE; *lwork = getrf_bufsize_impl<float>(h, m, n, lda); return CUSOLVER_STATUS_SUCCESS; }
int cusolverDnDgetrf_bufferSize(cusolverDnContext* h, int m, int n, double* A, int lda, int* lwork) { (void)A; if (!h || !lwork) return CUSOLVER_STATUS_INVALID_VALUE; *lwork = getrf_bufsize_impl<double>(h, m, n, lda); return CUSOLVER_STATUS_SUCCESS; }
int cusolverDnCgetrf_bufferSize(cusolverDnContext* h, int m, int n, cuFloatComplex* A, int lda, int* lwork) { (void)A; if (!h || !lwork) return CUSOLVER_STATUS_INVALID_VALUE; *lwork = getrf_bufsize_impl<std::complex<float>>(h, m, n, lda); return CUSOLVER_STATUS_SUCCESS; }
int cusolverDnZgetrf_bufferSize(cusolverDnContext* h, int m, int n, cuDoubleComplex* A, int lda, int* lwork) { (void)A; if (!h || !lwork) return CUSOLVER_STATUS_INVALID_VALUE; *lwork = getrf_bufsize_impl<std::complex<double>>(h, m, n, lda); return CUSOLVER_STATUS_SUCCESS; }

/* Note: legacy cusolverDn*getrf has NO lwork parameter! We query scratchpad automatically. */
int cusolverDnSgetrf(cusolverDnContext* h, int m, int n, float* A, int lda, float* work, int* ipiv, int* info) {
    int64_t lw = work ? getrf_bufsize_impl<float>(h, m, n, lda) : 0;
    return getrf_impl<float>(h, m, n, A, lda, work, lw, ipiv, nullptr, info);
}
int cusolverDnDgetrf(cusolverDnContext* h, int m, int n, double* A, int lda, double* work, int* ipiv, int* info) {
    return getrf_impl<double>(h, m, n, A, lda, work, 0, ipiv, nullptr, info);
}
int cusolverDnCgetrf(cusolverDnContext* h, int m, int n, cuFloatComplex* A, int lda, cuFloatComplex* work, int* ipiv, int* info) {
    int64_t lw = work ? getrf_bufsize_impl<std::complex<float>>(h, m, n, lda) : 0;
    return getrf_impl<std::complex<float>>(h, m, n, reinterpret_cast<std::complex<float>*>(A), lda, reinterpret_cast<std::complex<float>*>(work), lw, ipiv, nullptr, info);
}
int cusolverDnZgetrf(cusolverDnContext* h, int m, int n, cuDoubleComplex* A, int lda, cuDoubleComplex* work, int* ipiv, int* info) {
    return getrf_impl<std::complex<double>>(h, m, n, reinterpret_cast<std::complex<double>*>(A), lda, reinterpret_cast<std::complex<double>*>(work), 0, ipiv, nullptr, info);
}

int cusolverDnSgetrs(cusolverDnContext* h, int trans, int n, int nrhs, const float* A, int lda, const int* ipiv, float* B, int ldb, int* info) { return getrs_impl<float>(h, trans, n, nrhs, A, lda, ipiv, nullptr, B, ldb, info); }
int cusolverDnDgetrs(cusolverDnContext* h, int trans, int n, int nrhs, const double* A, int lda, const int* ipiv, double* B, int ldb, int* info) { return getrs_impl<double>(h, trans, n, nrhs, A, lda, ipiv, nullptr, B, ldb, info); }
int cusolverDnCgetrs(cusolverDnContext* h, int trans, int n, int nrhs, const cuFloatComplex* A, int lda, const int* ipiv, cuFloatComplex* B, int ldb, int* info) { return getrs_impl<std::complex<float>>(h, trans, n, nrhs, reinterpret_cast<const std::complex<float>*>(A), lda, ipiv, nullptr, reinterpret_cast<std::complex<float>*>(B), ldb, info); }
int cusolverDnZgetrs(cusolverDnContext* h, int trans, int n, int nrhs, const cuDoubleComplex* A, int lda, const int* ipiv, cuDoubleComplex* B, int ldb, int* info) { return getrs_impl<std::complex<double>>(h, trans, n, nrhs, reinterpret_cast<const std::complex<double>*>(A), lda, ipiv, nullptr, reinterpret_cast<std::complex<double>*>(B), ldb, info); }

/* =========================================================================
 * SYTRF (S/D/C/Z) — torch_cuda.dll imports
 * ========================================================================= */
int cusolverDnSsytrf_bufferSize(cusolverDnContext* h, int n, float* A, int lda, int* lwork) { (void)A; if (!h || !lwork) return CUSOLVER_STATUS_INVALID_VALUE; *lwork = sytrf_bufsize_impl<float>(h, n, lda); return CUSOLVER_STATUS_SUCCESS; }
int cusolverDnDsytrf_bufferSize(cusolverDnContext* h, int n, double* A, int lda, int* lwork) { (void)A; if (!h || !lwork) return CUSOLVER_STATUS_INVALID_VALUE; *lwork = sytrf_bufsize_impl<double>(h, n, lda); return CUSOLVER_STATUS_SUCCESS; }
int cusolverDnCsytrf_bufferSize(cusolverDnContext* h, int n, cuFloatComplex* A, int lda, int* lwork) { (void)A; if (!h || !lwork) return CUSOLVER_STATUS_INVALID_VALUE; *lwork = sytrf_bufsize_impl<std::complex<float>>(h, n, lda); return CUSOLVER_STATUS_SUCCESS; }
int cusolverDnZsytrf_bufferSize(cusolverDnContext* h, int n, cuDoubleComplex* A, int lda, int* lwork) { (void)A; if (!h || !lwork) return CUSOLVER_STATUS_INVALID_VALUE; *lwork = sytrf_bufsize_impl<std::complex<double>>(h, n, lda); return CUSOLVER_STATUS_SUCCESS; }

int cusolverDnSsytrf(cusolverDnContext* h, int u, int n, float* A, int lda, int* ipiv, float* work, int lwork, int* info) { return sytrf_impl<float>(h, u, n, A, lda, ipiv, work, lwork, info); }
int cusolverDnDsytrf(cusolverDnContext* h, int u, int n, double* A, int lda, int* ipiv, double* work, int lwork, int* info) { return sytrf_impl<double>(h, u, n, A, lda, ipiv, work, lwork, info); }
int cusolverDnCsytrf(cusolverDnContext* h, int u, int n, cuFloatComplex* A, int lda, int* ipiv, cuFloatComplex* work, int lwork, int* info) { return sytrf_impl<std::complex<float>>(h, u, n, reinterpret_cast<std::complex<float>*>(A), lda, ipiv, reinterpret_cast<std::complex<float>*>(work), lwork, info); }
int cusolverDnZsytrf(cusolverDnContext* h, int u, int n, cuDoubleComplex* A, int lda, int* ipiv, cuDoubleComplex* work, int lwork, int* info) { return sytrf_impl<std::complex<double>>(h, u, n, reinterpret_cast<std::complex<double>*>(A), lda, ipiv, reinterpret_cast<std::complex<double>*>(work), lwork, info); }

/* =========================================================================
 * GEQRF / ORGQR / UNGQR / ORMQR / UNMQR (S/D/C/Z)
 * ========================================================================= */
int cusolverDnSgeqrf_bufferSize(cusolverDnContext* h, int m, int n, float* A, int lda, int* lwork) { (void)A; if (!h || !lwork) return CUSOLVER_STATUS_INVALID_VALUE; *lwork = geqrf_bufsize_impl<float>(h, m, n, lda); return CUSOLVER_STATUS_SUCCESS; }
int cusolverDnDgeqrf_bufferSize(cusolverDnContext* h, int m, int n, double* A, int lda, int* lwork) { (void)A; if (!h || !lwork) return CUSOLVER_STATUS_INVALID_VALUE; *lwork = geqrf_bufsize_impl<double>(h, m, n, lda); return CUSOLVER_STATUS_SUCCESS; }
int cusolverDnCgeqrf_bufferSize(cusolverDnContext* h, int m, int n, cuFloatComplex* A, int lda, int* lwork) { (void)A; if (!h || !lwork) return CUSOLVER_STATUS_INVALID_VALUE; *lwork = geqrf_bufsize_impl<std::complex<float>>(h, m, n, lda); return CUSOLVER_STATUS_SUCCESS; }
int cusolverDnZgeqrf_bufferSize(cusolverDnContext* h, int m, int n, cuDoubleComplex* A, int lda, int* lwork) { (void)A; if (!h || !lwork) return CUSOLVER_STATUS_INVALID_VALUE; *lwork = geqrf_bufsize_impl<std::complex<double>>(h, m, n, lda); return CUSOLVER_STATUS_SUCCESS; }

int cusolverDnSgeqrf(cusolverDnContext* h, int m, int n, float* A, int lda, float* tau, float* work, int lwork, int* info) { return geqrf_impl<float>(h, m, n, A, lda, tau, work, lwork, info); }
int cusolverDnDgeqrf(cusolverDnContext* h, int m, int n, double* A, int lda, double* tau, double* work, int lwork, int* info) { return geqrf_impl<double>(h, m, n, A, lda, tau, work, lwork, info); }
int cusolverDnCgeqrf(cusolverDnContext* h, int m, int n, cuFloatComplex* A, int lda, cuFloatComplex* tau, cuFloatComplex* work, int lwork, int* info) { return geqrf_impl<std::complex<float>>(h, m, n, reinterpret_cast<std::complex<float>*>(A), lda, reinterpret_cast<std::complex<float>*>(tau), reinterpret_cast<std::complex<float>*>(work), lwork, info); }
int cusolverDnZgeqrf(cusolverDnContext* h, int m, int n, cuDoubleComplex* A, int lda, cuDoubleComplex* tau, cuDoubleComplex* work, int lwork, int* info) { return geqrf_impl<std::complex<double>>(h, m, n, reinterpret_cast<std::complex<double>*>(A), lda, reinterpret_cast<std::complex<double>*>(tau), reinterpret_cast<std::complex<double>*>(work), lwork, info); }

int cusolverDnSorgqr_bufferSize(cusolverDnContext* h, int m, int n, int k, const float* A, int lda, const float* tau, int* lwork) { (void)A; (void)tau; if (!h || !lwork) return CUSOLVER_STATUS_INVALID_VALUE; *lwork = orgqr_ungqr_bufsize_impl<float>(h, m, n, k, lda); return CUSOLVER_STATUS_SUCCESS; }
int cusolverDnDorgqr_bufferSize(cusolverDnContext* h, int m, int n, int k, const double* A, int lda, const double* tau, int* lwork) { (void)A; (void)tau; if (!h || !lwork) return CUSOLVER_STATUS_INVALID_VALUE; *lwork = orgqr_ungqr_bufsize_impl<double>(h, m, n, k, lda); return CUSOLVER_STATUS_SUCCESS; }
int cusolverDnCungqr_bufferSize(cusolverDnContext* h, int m, int n, int k, const cuFloatComplex* A, int lda, const cuFloatComplex* tau, int* lwork) { (void)A; (void)tau; if (!h || !lwork) return CUSOLVER_STATUS_INVALID_VALUE; *lwork = orgqr_ungqr_bufsize_impl<std::complex<float>>(h, m, n, k, lda); return CUSOLVER_STATUS_SUCCESS; }
int cusolverDnZungqr_bufferSize(cusolverDnContext* h, int m, int n, int k, const cuDoubleComplex* A, int lda, const cuDoubleComplex* tau, int* lwork) { (void)A; (void)tau; if (!h || !lwork) return CUSOLVER_STATUS_INVALID_VALUE; *lwork = orgqr_ungqr_bufsize_impl<std::complex<double>>(h, m, n, k, lda); return CUSOLVER_STATUS_SUCCESS; }

int cusolverDnSorgqr(cusolverDnContext* h, int m, int n, int k, float* A, int lda, const float* tau, float* work, int lwork, int* info) { return orgqr_ungqr_impl<float>(h, m, n, k, A, lda, tau, work, lwork, info); }
int cusolverDnDorgqr(cusolverDnContext* h, int m, int n, int k, double* A, int lda, const double* tau, double* work, int lwork, int* info) { return orgqr_ungqr_impl<double>(h, m, n, k, A, lda, tau, work, lwork, info); }
int cusolverDnCungqr(cusolverDnContext* h, int m, int n, int k, cuFloatComplex* A, int lda, const cuFloatComplex* tau, cuFloatComplex* work, int lwork, int* info) { return orgqr_ungqr_impl<std::complex<float>>(h, m, n, k, reinterpret_cast<std::complex<float>*>(A), lda, reinterpret_cast<const std::complex<float>*>(tau), reinterpret_cast<std::complex<float>*>(work), lwork, info); }
int cusolverDnZungqr(cusolverDnContext* h, int m, int n, int k, cuDoubleComplex* A, int lda, const cuDoubleComplex* tau, cuDoubleComplex* work, int lwork, int* info) { return orgqr_ungqr_impl<std::complex<double>>(h, m, n, k, reinterpret_cast<std::complex<double>*>(A), lda, reinterpret_cast<const std::complex<double>*>(tau), reinterpret_cast<std::complex<double>*>(work), lwork, info); }

int cusolverDnSormqr_bufferSize(cusolverDnContext* h, int side, int trans, int m, int n, int k, const float* A, int lda, const float* tau, const float* C, int ldc, int* lwork) { (void)A; (void)tau; (void)C; if (!h || !lwork) return CUSOLVER_STATUS_INVALID_VALUE; *lwork = ormqr_unmqr_bufsize_impl<float>(h, side, trans, m, n, k, lda, ldc); return CUSOLVER_STATUS_SUCCESS; }
int cusolverDnDormqr_bufferSize(cusolverDnContext* h, int side, int trans, int m, int n, int k, const double* A, int lda, const double* tau, const double* C, int ldc, int* lwork) { (void)A; (void)tau; (void)C; if (!h || !lwork) return CUSOLVER_STATUS_INVALID_VALUE; *lwork = ormqr_unmqr_bufsize_impl<double>(h, side, trans, m, n, k, lda, ldc); return CUSOLVER_STATUS_SUCCESS; }
int cusolverDnCunmqr_bufferSize(cusolverDnContext* h, int side, int trans, int m, int n, int k, const cuFloatComplex* A, int lda, const cuFloatComplex* tau, const cuFloatComplex* C, int ldc, int* lwork) { (void)A; (void)tau; (void)C; if (!h || !lwork) return CUSOLVER_STATUS_INVALID_VALUE; *lwork = ormqr_unmqr_bufsize_impl<std::complex<float>>(h, side, trans, m, n, k, lda, ldc); return CUSOLVER_STATUS_SUCCESS; }
int cusolverDnZunmqr_bufferSize(cusolverDnContext* h, int side, int trans, int m, int n, int k, const cuDoubleComplex* A, int lda, const cuDoubleComplex* tau, const cuDoubleComplex* C, int ldc, int* lwork) { (void)A; (void)tau; (void)C; if (!h || !lwork) return CUSOLVER_STATUS_INVALID_VALUE; *lwork = ormqr_unmqr_bufsize_impl<std::complex<double>>(h, side, trans, m, n, k, lda, ldc); return CUSOLVER_STATUS_SUCCESS; }

int cusolverDnSormqr(cusolverDnContext* h, int side, int trans, int m, int n, int k, const float* A, int lda, const float* tau, float* C, int ldc, float* work, int lwork, int* info) { return ormqr_unmqr_impl<float>(h, side, trans, m, n, k, A, lda, tau, C, ldc, work, lwork, info); }
int cusolverDnDormqr(cusolverDnContext* h, int side, int trans, int m, int n, int k, const double* A, int lda, const double* tau, double* C, int ldc, double* work, int lwork, int* info) { return ormqr_unmqr_impl<double>(h, side, trans, m, n, k, A, lda, tau, C, ldc, work, lwork, info); }
int cusolverDnCunmqr(cusolverDnContext* h, int side, int trans, int m, int n, int k, const cuFloatComplex* A, int lda, const cuFloatComplex* tau, cuFloatComplex* C, int ldc, cuFloatComplex* work, int lwork, int* info) { return ormqr_unmqr_impl<std::complex<float>>(h, side, trans, m, n, k, reinterpret_cast<const std::complex<float>*>(A), lda, reinterpret_cast<const std::complex<float>*>(tau), reinterpret_cast<std::complex<float>*>(C), ldc, reinterpret_cast<std::complex<float>*>(work), lwork, info); }
int cusolverDnZunmqr(cusolverDnContext* h, int side, int trans, int m, int n, int k, const cuDoubleComplex* A, int lda, const cuDoubleComplex* tau, cuDoubleComplex* C, int ldc, cuDoubleComplex* work, int lwork, int* info) { return ormqr_unmqr_impl<std::complex<double>>(h, side, trans, m, n, k, reinterpret_cast<const std::complex<double>*>(A), lda, reinterpret_cast<const std::complex<double>*>(tau), reinterpret_cast<std::complex<double>*>(C), ldc, reinterpret_cast<std::complex<double>*>(work), lwork, info); }

/* =========================================================================
 * GESVD (S/D/C/Z) — torch_cuda.dll imports
 * ========================================================================= */
int cusolverDnSgesvd_bufferSize(cusolverDnContext* h, int m, int n, int* lwork) { if (!h || !lwork) return CUSOLVER_STATUS_INVALID_VALUE; *lwork = gesvd_bufsize_impl<float>(h, m, n); return CUSOLVER_STATUS_SUCCESS; }
int cusolverDnDgesvd_bufferSize(cusolverDnContext* h, int m, int n, int* lwork) { if (!h || !lwork) return CUSOLVER_STATUS_INVALID_VALUE; *lwork = gesvd_bufsize_impl<double>(h, m, n); return CUSOLVER_STATUS_SUCCESS; }
int cusolverDnCgesvd_bufferSize(cusolverDnContext* h, int m, int n, int* lwork) { if (!h || !lwork) return CUSOLVER_STATUS_INVALID_VALUE; *lwork = gesvd_bufsize_impl<std::complex<float>>(h, m, n); return CUSOLVER_STATUS_SUCCESS; }
int cusolverDnZgesvd_bufferSize(cusolverDnContext* h, int m, int n, int* lwork) { if (!h || !lwork) return CUSOLVER_STATUS_INVALID_VALUE; *lwork = gesvd_bufsize_impl<std::complex<double>>(h, m, n); return CUSOLVER_STATUS_SUCCESS; }

int cusolverDnSgesvd(cusolverDnContext* h, signed char ju, signed char jvt, int m, int n, float* A, int lda, float* S, float* U, int ldu, float* VT, int ldvt, float* work, int lwork, float* rwork, int* info) { return gesvd_impl<float>(h, ju, jvt, m, n, A, lda, S, U, ldu, VT, ldvt, work, lwork, rwork, info); }
int cusolverDnDgesvd(cusolverDnContext* h, signed char ju, signed char jvt, int m, int n, double* A, int lda, double* S, double* U, int ldu, double* VT, int ldvt, double* work, int lwork, double* rwork, int* info) { return gesvd_impl<double>(h, ju, jvt, m, n, A, lda, S, U, ldu, VT, ldvt, work, lwork, rwork, info); }
int cusolverDnCgesvd(cusolverDnContext* h, signed char ju, signed char jvt, int m, int n, cuFloatComplex* A, int lda, float* S, cuFloatComplex* U, int ldu, cuFloatComplex* VT, int ldvt, cuFloatComplex* work, int lwork, float* rwork, int* info) { return gesvd_impl<std::complex<float>>(h, ju, jvt, m, n, reinterpret_cast<std::complex<float>*>(A), lda, S, reinterpret_cast<std::complex<float>*>(U), ldu, reinterpret_cast<std::complex<float>*>(VT), ldvt, reinterpret_cast<std::complex<float>*>(work), lwork, rwork, info); }
int cusolverDnZgesvd(cusolverDnContext* h, signed char ju, signed char jvt, int m, int n, cuDoubleComplex* A, int lda, double* S, cuDoubleComplex* U, int ldu, cuDoubleComplex* VT, int ldvt, cuDoubleComplex* work, int lwork, double* rwork, int* info) { return gesvd_impl<std::complex<double>>(h, ju, jvt, m, n, reinterpret_cast<std::complex<double>*>(A), lda, S, reinterpret_cast<std::complex<double>*>(U), ldu, reinterpret_cast<std::complex<double>*>(VT), ldvt, reinterpret_cast<std::complex<double>*>(work), lwork, rwork, info); }

/* =========================================================================
 * GESVDJ / GESVDJ BATCHED (S/D/C/Z) — torch_cuda.dll imports
 * ========================================================================= */
int cusolverDnSgesvdj_bufferSize(cusolverDnContext* h, int jobz, int econ, int m, int n, const float* A, int lda, const float* S, const float* U, int ldu, const float* V, int ldv, int* lwork, gesvdjInfo* params) { (void)jobz;(void)A;(void)lda;(void)S;(void)U;(void)ldu;(void)V;(void)ldv;(void)params; if (!h || !lwork) return CUSOLVER_STATUS_INVALID_VALUE; *lwork = gesvdj_bufsize_impl<float>(h, m, n, econ, 1); return CUSOLVER_STATUS_SUCCESS; }
int cusolverDnDgesvdj_bufferSize(cusolverDnContext* h, int jobz, int econ, int m, int n, const double* A, int lda, const double* S, const double* U, int ldu, const double* V, int ldv, int* lwork, gesvdjInfo* params) { (void)jobz;(void)A;(void)lda;(void)S;(void)U;(void)ldu;(void)V;(void)ldv;(void)params; if (!h || !lwork) return CUSOLVER_STATUS_INVALID_VALUE; *lwork = gesvdj_bufsize_impl<double>(h, m, n, econ, 1); return CUSOLVER_STATUS_SUCCESS; }
int cusolverDnCgesvdj_bufferSize(cusolverDnContext* h, int jobz, int econ, int m, int n, const cuFloatComplex* A, int lda, const float* S, const cuFloatComplex* U, int ldu, const cuFloatComplex* V, int ldv, int* lwork, gesvdjInfo* params) { (void)jobz;(void)A;(void)lda;(void)S;(void)U;(void)ldu;(void)V;(void)ldv;(void)params; if (!h || !lwork) return CUSOLVER_STATUS_INVALID_VALUE; *lwork = gesvdj_bufsize_impl<std::complex<float>>(h, m, n, econ, 1); return CUSOLVER_STATUS_SUCCESS; }
int cusolverDnZgesvdj_bufferSize(cusolverDnContext* h, int jobz, int econ, int m, int n, const cuDoubleComplex* A, int lda, const double* S, const cuDoubleComplex* U, int ldu, const cuDoubleComplex* V, int ldv, int* lwork, gesvdjInfo* params) { (void)jobz;(void)A;(void)lda;(void)S;(void)U;(void)ldu;(void)V;(void)ldv;(void)params; if (!h || !lwork) return CUSOLVER_STATUS_INVALID_VALUE; *lwork = gesvdj_bufsize_impl<std::complex<double>>(h, m, n, econ, 1); return CUSOLVER_STATUS_SUCCESS; }

int cusolverDnSgesvdj(cusolverDnContext* h, int jobz, int econ, int m, int n, float* A, int lda, float* S, float* U, int ldu, float* V, int ldv, float* work, int lwork, int* info, gesvdjInfo* params) { return gesvdj_single_impl<float>(h, jobz, econ, m, n, A, lda, S, U, ldu, V, ldv, work, lwork, info, params); }
int cusolverDnDgesvdj(cusolverDnContext* h, int jobz, int econ, int m, int n, double* A, int lda, double* S, double* U, int ldu, double* V, int ldv, double* work, int lwork, int* info, gesvdjInfo* params) { return gesvdj_single_impl<double>(h, jobz, econ, m, n, A, lda, S, U, ldu, V, ldv, work, lwork, info, params); }
int cusolverDnCgesvdj(cusolverDnContext* h, int jobz, int econ, int m, int n, cuFloatComplex* A, int lda, float* S, cuFloatComplex* U, int ldu, cuFloatComplex* V, int ldv, cuFloatComplex* work, int lwork, int* info, gesvdjInfo* params) { return gesvdj_single_impl<std::complex<float>>(h, jobz, econ, m, n, reinterpret_cast<std::complex<float>*>(A), lda, S, reinterpret_cast<std::complex<float>*>(U), ldu, reinterpret_cast<std::complex<float>*>(V), ldv, reinterpret_cast<std::complex<float>*>(work), lwork, info, params); }
int cusolverDnZgesvdj(cusolverDnContext* h, int jobz, int econ, int m, int n, cuDoubleComplex* A, int lda, double* S, cuDoubleComplex* U, int ldu, cuDoubleComplex* V, int ldv, cuDoubleComplex* work, int lwork, int* info, gesvdjInfo* params) { return gesvdj_single_impl<std::complex<double>>(h, jobz, econ, m, n, reinterpret_cast<std::complex<double>*>(A), lda, S, reinterpret_cast<std::complex<double>*>(U), ldu, reinterpret_cast<std::complex<double>*>(V), ldv, reinterpret_cast<std::complex<double>*>(work), lwork, info, params); }

int cusolverDnSgesvdjBatched_bufferSize(cusolverDnContext* h, int jobz, int m, int n, const float* A, int lda, const float* S, const float* U, int ldu, const float* V, int ldv, int* lwork, gesvdjInfo* params, int batchSize) { (void)jobz;(void)A;(void)lda;(void)S;(void)U;(void)ldu;(void)V;(void)ldv;(void)params; if (!h || !lwork) return CUSOLVER_STATUS_INVALID_VALUE; *lwork = gesvdj_bufsize_impl<float>(h, m, n, 0, batchSize); return CUSOLVER_STATUS_SUCCESS; }
int cusolverDnDgesvdjBatched_bufferSize(cusolverDnContext* h, int jobz, int m, int n, const double* A, int lda, const double* S, const double* U, int ldu, const double* V, int ldv, int* lwork, gesvdjInfo* params, int batchSize) { (void)jobz;(void)A;(void)lda;(void)S;(void)U;(void)ldu;(void)V;(void)ldv;(void)params; if (!h || !lwork) return CUSOLVER_STATUS_INVALID_VALUE; *lwork = gesvdj_bufsize_impl<double>(h, m, n, 0, batchSize); return CUSOLVER_STATUS_SUCCESS; }
int cusolverDnCgesvdjBatched_bufferSize(cusolverDnContext* h, int jobz, int m, int n, const cuFloatComplex* A, int lda, const float* S, const cuFloatComplex* U, int ldu, const cuFloatComplex* V, int ldv, int* lwork, gesvdjInfo* params, int batchSize) { (void)jobz;(void)A;(void)lda;(void)S;(void)U;(void)ldu;(void)V;(void)ldv;(void)params; if (!h || !lwork) return CUSOLVER_STATUS_INVALID_VALUE; *lwork = gesvdj_bufsize_impl<std::complex<float>>(h, m, n, 0, batchSize); return CUSOLVER_STATUS_SUCCESS; }
int cusolverDnZgesvdjBatched_bufferSize(cusolverDnContext* h, int jobz, int m, int n, const cuDoubleComplex* A, int lda, const double* S, const cuDoubleComplex* U, int ldu, const cuDoubleComplex* V, int ldv, int* lwork, gesvdjInfo* params, int batchSize) { (void)jobz;(void)A;(void)lda;(void)S;(void)U;(void)ldu;(void)V;(void)ldv;(void)params; if (!h || !lwork) return CUSOLVER_STATUS_INVALID_VALUE; *lwork = gesvdj_bufsize_impl<std::complex<double>>(h, m, n, 0, batchSize); return CUSOLVER_STATUS_SUCCESS; }

int cusolverDnSgesvdjBatched(cusolverDnContext* h, int jobz, int m, int n, float* A, int lda, float* S, float* U, int ldu, float* V, int ldv, float* work, int lwork, int* info, gesvdjInfo* params, int batchSize) { return gesvdj_batched_impl<float>(h, jobz, m, n, A, lda, S, U, ldu, V, ldv, work, lwork, info, params, batchSize); }
int cusolverDnDgesvdjBatched(cusolverDnContext* h, int jobz, int m, int n, double* A, int lda, double* S, double* U, int ldu, double* V, int ldv, double* work, int lwork, int* info, gesvdjInfo* params, int batchSize) { return gesvdj_batched_impl<double>(h, jobz, m, n, A, lda, S, U, ldu, V, ldv, work, lwork, info, params, batchSize); }
int cusolverDnCgesvdjBatched(cusolverDnContext* h, int jobz, int m, int n, cuFloatComplex* A, int lda, float* S, cuFloatComplex* U, int ldu, cuFloatComplex* V, int ldv, cuFloatComplex* work, int lwork, int* info, gesvdjInfo* params, int batchSize) { return gesvdj_batched_impl<std::complex<float>>(h, jobz, m, n, reinterpret_cast<std::complex<float>*>(A), lda, S, reinterpret_cast<std::complex<float>*>(U), ldu, reinterpret_cast<std::complex<float>*>(V), ldv, reinterpret_cast<std::complex<float>*>(work), lwork, info, params, batchSize); }
int cusolverDnZgesvdjBatched(cusolverDnContext* h, int jobz, int m, int n, cuDoubleComplex* A, int lda, double* S, cuDoubleComplex* U, int ldu, cuDoubleComplex* V, int ldv, cuDoubleComplex* work, int lwork, int* info, gesvdjInfo* params, int batchSize) { return gesvdj_batched_impl<std::complex<double>>(h, jobz, m, n, reinterpret_cast<std::complex<double>*>(A), lda, S, reinterpret_cast<std::complex<double>*>(U), ldu, reinterpret_cast<std::complex<double>*>(V), ldv, reinterpret_cast<std::complex<double>*>(work), lwork, info, params, batchSize); }

/* =========================================================================
 * GESVDA STRIDED BATCHED (S/D/C/Z) — torch_cuda.dll imports
 * ========================================================================= */
int cusolverDnSgesvdaStridedBatched_bufferSize(cusolverDnContext* h, int jobz, int rank, int m, int n, const float* A, int lda, long long sA, const float* S, long long sS, const float* U, int ldu, long long sU, const float* V, int ldv, long long sV, int* lwork, int batchSize) { (void)jobz;(void)rank;(void)A;(void)lda;(void)sA;(void)S;(void)sS;(void)U;(void)ldu;(void)sU;(void)V;(void)ldv;(void)sV; if (!h || !lwork) return CUSOLVER_STATUS_INVALID_VALUE; *lwork = gesvdj_bufsize_impl<float>(h, m, n, 1, batchSize); return CUSOLVER_STATUS_SUCCESS; }
int cusolverDnDgesvdaStridedBatched_bufferSize(cusolverDnContext* h, int jobz, int rank, int m, int n, const double* A, int lda, long long sA, const double* S, long long sS, const double* U, int ldu, long long sU, const double* V, int ldv, long long sV, int* lwork, int batchSize) { (void)jobz;(void)rank;(void)A;(void)lda;(void)sA;(void)S;(void)sS;(void)U;(void)ldu;(void)sU;(void)V;(void)ldv;(void)sV; if (!h || !lwork) return CUSOLVER_STATUS_INVALID_VALUE; *lwork = gesvdj_bufsize_impl<double>(h, m, n, 1, batchSize); return CUSOLVER_STATUS_SUCCESS; }
int cusolverDnCgesvdaStridedBatched_bufferSize(cusolverDnContext* h, int jobz, int rank, int m, int n, const cuFloatComplex* A, int lda, long long sA, const float* S, long long sS, const cuFloatComplex* U, int ldu, long long sU, const cuFloatComplex* V, int ldv, long long sV, int* lwork, int batchSize) { (void)jobz;(void)rank;(void)A;(void)lda;(void)sA;(void)S;(void)sS;(void)U;(void)ldu;(void)sU;(void)V;(void)ldv;(void)sV; if (!h || !lwork) return CUSOLVER_STATUS_INVALID_VALUE; *lwork = gesvdj_bufsize_impl<std::complex<float>>(h, m, n, 1, batchSize); return CUSOLVER_STATUS_SUCCESS; }
int cusolverDnZgesvdaStridedBatched_bufferSize(cusolverDnContext* h, int jobz, int rank, int m, int n, const cuDoubleComplex* A, int lda, long long sA, const double* S, long long sS, const cuDoubleComplex* U, int ldu, long long sU, const cuDoubleComplex* V, int ldv, long long sV, int* lwork, int batchSize) { (void)jobz;(void)rank;(void)A;(void)lda;(void)sA;(void)S;(void)sS;(void)U;(void)ldu;(void)sU;(void)V;(void)ldv;(void)sV; if (!h || !lwork) return CUSOLVER_STATUS_INVALID_VALUE; *lwork = gesvdj_bufsize_impl<std::complex<double>>(h, m, n, 1, batchSize); return CUSOLVER_STATUS_SUCCESS; }

int cusolverDnSgesvdaStridedBatched(cusolverDnContext* h, int jobz, int rank, int m, int n, const float* A, int lda, long long sA, float* S, long long sS, float* U, int ldu, long long sU, float* V, int ldv, long long sV, float* work, int lwork, int* info, int batchSize) { return gesvda_strided_batched_impl<float>(h, jobz, rank, m, n, A, lda, sA, S, sS, U, ldu, sU, V, ldv, sV, work, lwork, info, batchSize); }
int cusolverDnDgesvdaStridedBatched(cusolverDnContext* h, int jobz, int rank, int m, int n, const double* A, int lda, long long sA, double* S, long long sS, double* U, int ldu, long long sU, double* V, int ldv, long long sV, double* work, int lwork, int* info, int batchSize) { return gesvda_strided_batched_impl<double>(h, jobz, rank, m, n, A, lda, sA, S, sS, U, ldu, sU, V, ldv, sV, work, lwork, info, batchSize); }
int cusolverDnCgesvdaStridedBatched(cusolverDnContext* h, int jobz, int rank, int m, int n, const cuFloatComplex* A, int lda, long long sA, float* S, long long sS, cuFloatComplex* U, int ldu, long long sU, cuFloatComplex* V, int ldv, long long sV, cuFloatComplex* work, int lwork, int* info, int batchSize) { return gesvda_strided_batched_impl<std::complex<float>>(h, jobz, rank, m, n, reinterpret_cast<const std::complex<float>*>(A), lda, sA, S, sS, reinterpret_cast<std::complex<float>*>(U), ldu, sU, reinterpret_cast<std::complex<float>*>(V), ldv, sV, reinterpret_cast<std::complex<float>*>(work), lwork, info, batchSize); }
int cusolverDnZgesvdaStridedBatched(cusolverDnContext* h, int jobz, int rank, int m, int n, const cuDoubleComplex* A, int lda, long long sA, double* S, long long sS, cuDoubleComplex* U, int ldu, long long sU, cuDoubleComplex* V, int ldv, long long sV, cuDoubleComplex* work, int lwork, int* info, int batchSize) { return gesvda_strided_batched_impl<std::complex<double>>(h, jobz, rank, m, n, reinterpret_cast<const std::complex<double>*>(A), lda, sA, S, sS, reinterpret_cast<std::complex<double>*>(U), ldu, sU, reinterpret_cast<std::complex<double>*>(V), ldv, sV, reinterpret_cast<std::complex<double>*>(work), lwork, info, batchSize); }

/* =========================================================================
 * SYEVD / HEEVD / SYGVD (S/D/C/Z)
 * ========================================================================= */
int cusolverDnSsyevd_bufferSize(cusolverDnContext* h, int jobz, int uplo, int n, const float* A, int lda, const float* W, int* lwork) { (void)A;(void)W; if (!h || !lwork) return CUSOLVER_STATUS_INVALID_VALUE; *lwork = syevd_heevd_bufsize_impl<float>(h, jobz, uplo, n, lda); return CUSOLVER_STATUS_SUCCESS; }
int cusolverDnDsyevd_bufferSize(cusolverDnContext* h, int jobz, int uplo, int n, const double* A, int lda, const double* W, int* lwork) { (void)A;(void)W; if (!h || !lwork) return CUSOLVER_STATUS_INVALID_VALUE; *lwork = syevd_heevd_bufsize_impl<double>(h, jobz, uplo, n, lda); return CUSOLVER_STATUS_SUCCESS; }
int cusolverDnCheevd_bufferSize(cusolverDnContext* h, int jobz, int uplo, int n, const cuFloatComplex* A, int lda, const float* W, int* lwork) { (void)A;(void)W; if (!h || !lwork) return CUSOLVER_STATUS_INVALID_VALUE; *lwork = syevd_heevd_bufsize_impl<std::complex<float>>(h, jobz, uplo, n, lda); return CUSOLVER_STATUS_SUCCESS; }
int cusolverDnZheevd_bufferSize(cusolverDnContext* h, int jobz, int uplo, int n, const cuDoubleComplex* A, int lda, const double* W, int* lwork) { (void)A;(void)W; if (!h || !lwork) return CUSOLVER_STATUS_INVALID_VALUE; *lwork = syevd_heevd_bufsize_impl<std::complex<double>>(h, jobz, uplo, n, lda); return CUSOLVER_STATUS_SUCCESS; }

int cusolverDnSsyevd(cusolverDnContext* h, int jobz, int uplo, int n, float* A, int lda, float* W, float* work, int lwork, int* info) { return syevd_heevd_impl<float>(h, jobz, uplo, n, A, lda, W, work, lwork, info); }
int cusolverDnDsyevd(cusolverDnContext* h, int jobz, int uplo, int n, double* A, int lda, double* W, double* work, int lwork, int* info) { return syevd_heevd_impl<double>(h, jobz, uplo, n, A, lda, W, work, lwork, info); }
int cusolverDnCheevd(cusolverDnContext* h, int jobz, int uplo, int n, cuFloatComplex* A, int lda, float* W, cuFloatComplex* work, int lwork, int* info) { return syevd_heevd_impl<std::complex<float>>(h, jobz, uplo, n, reinterpret_cast<std::complex<float>*>(A), lda, W, reinterpret_cast<std::complex<float>*>(work), lwork, info); }
int cusolverDnZheevd(cusolverDnContext* h, int jobz, int uplo, int n, cuDoubleComplex* A, int lda, double* W, cuDoubleComplex* work, int lwork, int* info) { return syevd_heevd_impl<std::complex<double>>(h, jobz, uplo, n, reinterpret_cast<std::complex<double>*>(A), lda, W, reinterpret_cast<std::complex<double>*>(work), lwork, info); }

int cusolverDnSsygvd_bufferSize(cusolverDnContext* h, int itype, int jobz, int uplo, int n, const float* A, int lda, const float* B, int ldb, const float* W, int* lwork) { (void)A;(void)B;(void)W; if (!h || !lwork) return CUSOLVER_STATUS_INVALID_VALUE; *lwork = sygvd_bufsize_impl<float>(h, itype, jobz, uplo, n, lda, ldb); return CUSOLVER_STATUS_SUCCESS; }
int cusolverDnDsygvd_bufferSize(cusolverDnContext* h, int itype, int jobz, int uplo, int n, const double* A, int lda, const double* B, int ldb, const double* W, int* lwork) { (void)A;(void)B;(void)W; if (!h || !lwork) return CUSOLVER_STATUS_INVALID_VALUE; *lwork = sygvd_bufsize_impl<double>(h, itype, jobz, uplo, n, lda, ldb); return CUSOLVER_STATUS_SUCCESS; }
int cusolverDnSsygvd(cusolverDnContext* h, int itype, int jobz, int uplo, int n, float* A, int lda, float* B, int ldb, float* W, float* work, int lwork, int* info) { return sygvd_impl<float>(h, itype, jobz, uplo, n, A, lda, B, ldb, W, work, lwork, info); }
int cusolverDnDsygvd(cusolverDnContext* h, int itype, int jobz, int uplo, int n, double* A, int lda, double* B, int ldb, double* W, double* work, int lwork, int* info) { return sygvd_impl<double>(h, itype, jobz, uplo, n, A, lda, B, ldb, W, work, lwork, info); }

/* =========================================================================
 * SYEVJ / HEEVJ & BATCHED (S/D/C/Z) — torch_cuda.dll imports
 * ========================================================================= */
int cusolverDnSsyevj_bufferSize(cusolverDnContext* h, int jobz, int uplo, int n, const float* A, int lda, const float* W, int* lwork, syevjInfo* params) { (void)A;(void)W;(void)params; if (!h || !lwork) return CUSOLVER_STATUS_INVALID_VALUE; *lwork = syevd_heevd_bufsize_impl<float>(h, jobz, uplo, n, lda); return CUSOLVER_STATUS_SUCCESS; }
int cusolverDnDsyevj_bufferSize(cusolverDnContext* h, int jobz, int uplo, int n, const double* A, int lda, const double* W, int* lwork, syevjInfo* params) { (void)A;(void)W;(void)params; if (!h || !lwork) return CUSOLVER_STATUS_INVALID_VALUE; *lwork = syevd_heevd_bufsize_impl<double>(h, jobz, uplo, n, lda); return CUSOLVER_STATUS_SUCCESS; }
int cusolverDnCheevj_bufferSize(cusolverDnContext* h, int jobz, int uplo, int n, const cuFloatComplex* A, int lda, const float* W, int* lwork, syevjInfo* params) { (void)A;(void)W;(void)params; if (!h || !lwork) return CUSOLVER_STATUS_INVALID_VALUE; *lwork = syevd_heevd_bufsize_impl<std::complex<float>>(h, jobz, uplo, n, lda); return CUSOLVER_STATUS_SUCCESS; }
int cusolverDnZheevj_bufferSize(cusolverDnContext* h, int jobz, int uplo, int n, const cuDoubleComplex* A, int lda, const double* W, int* lwork, syevjInfo* params) { (void)A;(void)W;(void)params; if (!h || !lwork) return CUSOLVER_STATUS_INVALID_VALUE; *lwork = syevd_heevd_bufsize_impl<std::complex<double>>(h, jobz, uplo, n, lda); return CUSOLVER_STATUS_SUCCESS; }

int cusolverDnSsyevj(cusolverDnContext* h, int jobz, int uplo, int n, float* A, int lda, float* W, float* work, int lwork, int* info, syevjInfo* params) { (void)params; return syevd_heevd_impl<float>(h, jobz, uplo, n, A, lda, W, work, lwork, info); }
int cusolverDnDsyevj(cusolverDnContext* h, int jobz, int uplo, int n, double* A, int lda, double* W, double* work, int lwork, int* info, syevjInfo* params) { (void)params; return syevd_heevd_impl<double>(h, jobz, uplo, n, A, lda, W, work, lwork, info); }
int cusolverDnCheevj(cusolverDnContext* h, int jobz, int uplo, int n, cuFloatComplex* A, int lda, float* W, cuFloatComplex* work, int lwork, int* info, syevjInfo* params) { (void)params; return syevd_heevd_impl<std::complex<float>>(h, jobz, uplo, n, reinterpret_cast<std::complex<float>*>(A), lda, W, reinterpret_cast<std::complex<float>*>(work), lwork, info); }
int cusolverDnZheevj(cusolverDnContext* h, int jobz, int uplo, int n, cuDoubleComplex* A, int lda, double* W, cuDoubleComplex* work, int lwork, int* info, syevjInfo* params) { (void)params; return syevd_heevd_impl<std::complex<double>>(h, jobz, uplo, n, reinterpret_cast<std::complex<double>*>(A), lda, W, reinterpret_cast<std::complex<double>*>(work), lwork, info); }

int cusolverDnSsyevjBatched_bufferSize(cusolverDnContext* h, int jobz, int uplo, int n, const float* A, int lda, const float* W, int* lwork, syevjInfo* params, int batchSize) { (void)A;(void)W;(void)params;(void)batchSize; if (!h || !lwork) return CUSOLVER_STATUS_INVALID_VALUE; *lwork = syevd_heevd_bufsize_impl<float>(h, jobz, uplo, n, lda); return CUSOLVER_STATUS_SUCCESS; }
int cusolverDnDsyevjBatched_bufferSize(cusolverDnContext* h, int jobz, int uplo, int n, const double* A, int lda, const double* W, int* lwork, syevjInfo* params, int batchSize) { (void)A;(void)W;(void)params;(void)batchSize; if (!h || !lwork) return CUSOLVER_STATUS_INVALID_VALUE; *lwork = syevd_heevd_bufsize_impl<double>(h, jobz, uplo, n, lda); return CUSOLVER_STATUS_SUCCESS; }
int cusolverDnCheevjBatched_bufferSize(cusolverDnContext* h, int jobz, int uplo, int n, const cuFloatComplex* A, int lda, const float* W, int* lwork, syevjInfo* params, int batchSize) { (void)A;(void)W;(void)params;(void)batchSize; if (!h || !lwork) return CUSOLVER_STATUS_INVALID_VALUE; *lwork = syevd_heevd_bufsize_impl<std::complex<float>>(h, jobz, uplo, n, lda); return CUSOLVER_STATUS_SUCCESS; }
int cusolverDnZheevjBatched_bufferSize(cusolverDnContext* h, int jobz, int uplo, int n, const cuDoubleComplex* A, int lda, const double* W, int* lwork, syevjInfo* params, int batchSize) { (void)A;(void)W;(void)params;(void)batchSize; if (!h || !lwork) return CUSOLVER_STATUS_INVALID_VALUE; *lwork = syevd_heevd_bufsize_impl<std::complex<double>>(h, jobz, uplo, n, lda); return CUSOLVER_STATUS_SUCCESS; }

int cusolverDnSsyevjBatched(cusolverDnContext* h, int jobz, int uplo, int n, float* A, int lda, float* W, float* work, int lwork, int* info, syevjInfo* params, int batchSize) { return syevj_heevj_batched_impl<float>(h, jobz, uplo, n, A, lda, W, work, lwork, info, params, batchSize); }
int cusolverDnDsyevjBatched(cusolverDnContext* h, int jobz, int uplo, int n, double* A, int lda, double* W, double* work, int lwork, int* info, syevjInfo* params, int batchSize) { return syevj_heevj_batched_impl<double>(h, jobz, uplo, n, A, lda, W, work, lwork, info, params, batchSize); }
int cusolverDnCheevjBatched(cusolverDnContext* h, int jobz, int uplo, int n, cuFloatComplex* A, int lda, float* W, cuFloatComplex* work, int lwork, int* info, syevjInfo* params, int batchSize) { return syevj_heevj_batched_impl<std::complex<float>>(h, jobz, uplo, n, reinterpret_cast<std::complex<float>*>(A), lda, W, reinterpret_cast<std::complex<float>*>(work), lwork, info, params, batchSize); }
int cusolverDnZheevjBatched(cusolverDnContext* h, int jobz, int uplo, int n, cuDoubleComplex* A, int lda, double* W, cuDoubleComplex* work, int lwork, int* info, syevjInfo* params, int batchSize) { return syevj_heevj_batched_impl<std::complex<double>>(h, jobz, uplo, n, reinterpret_cast<std::complex<double>*>(A), lda, W, reinterpret_cast<std::complex<double>*>(work), lwork, info, params, batchSize); }

/* =========================================================================
 * 64-bit Generic X* APIs (Xpotrf, Xpotrs, Xgeqrf, Xsyevd, Xsytrs, Xgetrf, Xgetrs)
 * ========================================================================= */
int cusolverDnXpotrf_bufferSize(cusolverDnContext* h, cusolverDnParams* params, int uplo, int64_t n,
                                int dataTypeA, const void* A, int64_t lda, int computeType,
                                size_t* workspaceInBytesOnDevice, size_t* workspaceInBytesOnHost) {
    (void)params; (void)A; (void)computeType;
    if (!h || !workspaceInBytesOnDevice || !workspaceInBytesOnHost) return CUSOLVER_STATUS_INVALID_VALUE;
    *workspaceInBytesOnHost = 0;
    size_t elem = dtype_bytes(dataTypeA);
    if (!elem) return CUSOLVER_STATUS_NOT_SUPPORTED;
    int64_t elems = 1;
    switch (dataTypeA) {
        case CUDA_R_32F: elems = potrf_bufsize_impl<float>(h, uplo, n, lda); break;
        case CUDA_R_64F: elems = potrf_bufsize_impl<double>(h, uplo, n, lda); break;
        case CUDA_C_32F: elems = potrf_bufsize_impl<std::complex<float>>(h, uplo, n, lda); break;
        case CUDA_C_64F: elems = potrf_bufsize_impl<std::complex<double>>(h, uplo, n, lda); break;
        default: return CUSOLVER_STATUS_NOT_SUPPORTED;
    }
    *workspaceInBytesOnDevice = static_cast<size_t>(elems) * elem;
    return CUSOLVER_STATUS_SUCCESS;
}

int cusolverDnXpotrf(cusolverDnContext* h, cusolverDnParams* params, int uplo, int64_t n,
                     int dataTypeA, void* A, int64_t lda, int computeType,
                     void* bufferOnDevice, size_t devBytes,
                     void* bufferOnHost, size_t hostBytes, int* info) {
    (void)params; (void)computeType; (void)bufferOnHost; (void)hostBytes;
    size_t elem = dtype_bytes(dataTypeA);
    if (!elem) return CUSOLVER_STATUS_NOT_SUPPORTED;
    int64_t lwork = static_cast<int64_t>(devBytes / elem);
    switch (dataTypeA) {
        case CUDA_R_32F: return potrf_impl<float>(h, uplo, n, static_cast<float*>(A), lda, static_cast<float*>(bufferOnDevice), lwork, info);
        case CUDA_R_64F: return potrf_impl<double>(h, uplo, n, static_cast<double*>(A), lda, static_cast<double*>(bufferOnDevice), lwork, info);
        case CUDA_C_32F: return potrf_impl<std::complex<float>>(h, uplo, n, static_cast<std::complex<float>*>(A), lda, static_cast<std::complex<float>*>(bufferOnDevice), lwork, info);
        case CUDA_C_64F: return potrf_impl<std::complex<double>>(h, uplo, n, static_cast<std::complex<double>*>(A), lda, static_cast<std::complex<double>*>(bufferOnDevice), lwork, info);
        default: return CUSOLVER_STATUS_NOT_SUPPORTED;
    }
}

int cusolverDnXpotrs(cusolverDnContext* h, cusolverDnParams* params, int uplo, int64_t n, int64_t nrhs,
                     int dataTypeA, const void* A, int64_t lda,
                     int dataTypeB, void* B, int64_t ldb, int* info) {
    (void)params;
    if (dataTypeA != dataTypeB) return CUSOLVER_STATUS_NOT_SUPPORTED;
    switch (dataTypeA) {
        case CUDA_R_32F: return potrs_impl<float>(h, uplo, n, nrhs, static_cast<const float*>(A), lda, static_cast<float*>(B), ldb, info);
        case CUDA_R_64F: return potrs_impl<double>(h, uplo, n, nrhs, static_cast<const double*>(A), lda, static_cast<double*>(B), ldb, info);
        case CUDA_C_32F: return potrs_impl<std::complex<float>>(h, uplo, n, nrhs, static_cast<const std::complex<float>*>(A), lda, static_cast<std::complex<float>*>(B), ldb, info);
        case CUDA_C_64F: return potrs_impl<std::complex<double>>(h, uplo, n, nrhs, static_cast<const std::complex<double>*>(A), lda, static_cast<std::complex<double>*>(B), ldb, info);
        default: return CUSOLVER_STATUS_NOT_SUPPORTED;
    }
}

int cusolverDnXgeqrf_bufferSize(cusolverDnContext* h, cusolverDnParams* params, int64_t m, int64_t n,
                                int dataTypeA, const void* A, int64_t lda,
                                int dataTypeTau, const void* tau, int computeType,
                                size_t* workspaceInBytesOnDevice, size_t* workspaceInBytesOnHost) {
    (void)params; (void)A; (void)dataTypeTau; (void)tau; (void)computeType;
    if (!h || !workspaceInBytesOnDevice || !workspaceInBytesOnHost) return CUSOLVER_STATUS_INVALID_VALUE;
    *workspaceInBytesOnHost = 0;
    size_t elem = dtype_bytes(dataTypeA);
    if (!elem) return CUSOLVER_STATUS_NOT_SUPPORTED;
    int64_t elems = 1;
    switch (dataTypeA) {
        case CUDA_R_32F: elems = geqrf_bufsize_impl<float>(h, m, n, lda); break;
        case CUDA_R_64F: elems = geqrf_bufsize_impl<double>(h, m, n, lda); break;
        case CUDA_C_32F: elems = geqrf_bufsize_impl<std::complex<float>>(h, m, n, lda); break;
        case CUDA_C_64F: elems = geqrf_bufsize_impl<std::complex<double>>(h, m, n, lda); break;
        default: return CUSOLVER_STATUS_NOT_SUPPORTED;
    }
    *workspaceInBytesOnDevice = static_cast<size_t>(elems) * elem;
    return CUSOLVER_STATUS_SUCCESS;
}

int cusolverDnXgeqrf(cusolverDnContext* h, cusolverDnParams* params, int64_t m, int64_t n,
                     int dataTypeA, void* A, int64_t lda,
                     int dataTypeTau, void* tau, int computeType,
                     void* bufferOnDevice, size_t devBytes,
                     void* bufferOnHost, size_t hostBytes, int* info) {
    (void)params; (void)computeType; (void)bufferOnHost; (void)hostBytes;
    if (dataTypeA != dataTypeTau) return CUSOLVER_STATUS_NOT_SUPPORTED;
    size_t elem = dtype_bytes(dataTypeA);
    if (!elem) return CUSOLVER_STATUS_NOT_SUPPORTED;
    int64_t lwork = static_cast<int64_t>(devBytes / elem);
    switch (dataTypeA) {
        case CUDA_R_32F: return geqrf_impl<float>(h, m, n, static_cast<float*>(A), lda, static_cast<float*>(tau), static_cast<float*>(bufferOnDevice), lwork, info);
        case CUDA_R_64F: return geqrf_impl<double>(h, m, n, static_cast<double*>(A), lda, static_cast<double*>(tau), static_cast<double*>(bufferOnDevice), lwork, info);
        case CUDA_C_32F: return geqrf_impl<std::complex<float>>(h, m, n, static_cast<std::complex<float>*>(A), lda, static_cast<std::complex<float>*>(tau), static_cast<std::complex<float>*>(bufferOnDevice), lwork, info);
        case CUDA_C_64F: return geqrf_impl<std::complex<double>>(h, m, n, static_cast<std::complex<double>*>(A), lda, static_cast<std::complex<double>*>(tau), static_cast<std::complex<double>*>(bufferOnDevice), lwork, info);
        default: return CUSOLVER_STATUS_NOT_SUPPORTED;
    }
}

int cusolverDnXsyevd_bufferSize(cusolverDnContext* h, cusolverDnParams* params, int jobz, int uplo, int64_t n,
                                int dataTypeA, const void* A, int64_t lda,
                                int dataTypeW, const void* W, int computeType,
                                size_t* workspaceInBytesOnDevice, size_t* workspaceInBytesOnHost) {
    (void)params; (void)A; (void)dataTypeW; (void)W; (void)computeType;
    if (!h || !workspaceInBytesOnDevice || !workspaceInBytesOnHost) return CUSOLVER_STATUS_INVALID_VALUE;
    *workspaceInBytesOnHost = 0;
    size_t elem = dtype_bytes(dataTypeA);
    if (!elem) return CUSOLVER_STATUS_NOT_SUPPORTED;
    int64_t elems = 1;
    switch (dataTypeA) {
        case CUDA_R_32F: elems = syevd_heevd_bufsize_impl<float>(h, jobz, uplo, n, lda); break;
        case CUDA_R_64F: elems = syevd_heevd_bufsize_impl<double>(h, jobz, uplo, n, lda); break;
        case CUDA_C_32F: elems = syevd_heevd_bufsize_impl<std::complex<float>>(h, jobz, uplo, n, lda); break;
        case CUDA_C_64F: elems = syevd_heevd_bufsize_impl<std::complex<double>>(h, jobz, uplo, n, lda); break;
        default: return CUSOLVER_STATUS_NOT_SUPPORTED;
    }
    *workspaceInBytesOnDevice = static_cast<size_t>(elems) * elem;
    return CUSOLVER_STATUS_SUCCESS;
}

int cusolverDnXsyevd(cusolverDnContext* h, cusolverDnParams* params, int jobz, int uplo, int64_t n,
                     int dataTypeA, void* A, int64_t lda,
                     int dataTypeW, void* W, int computeType,
                     void* bufferOnDevice, size_t devBytes,
                     void* bufferOnHost, size_t hostBytes, int* info) {
    (void)params; (void)dataTypeW; (void)computeType; (void)bufferOnHost; (void)hostBytes;
    size_t elem = dtype_bytes(dataTypeA);
    if (!elem) return CUSOLVER_STATUS_NOT_SUPPORTED;
    int64_t lwork = static_cast<int64_t>(devBytes / elem);
    switch (dataTypeA) {
        case CUDA_R_32F: return syevd_heevd_impl<float>(h, jobz, uplo, n, static_cast<float*>(A), lda, static_cast<float*>(W), static_cast<float*>(bufferOnDevice), lwork, info);
        case CUDA_R_64F: return syevd_heevd_impl<double>(h, jobz, uplo, n, static_cast<double*>(A), lda, static_cast<double*>(W), static_cast<double*>(bufferOnDevice), lwork, info);
        case CUDA_C_32F: return syevd_heevd_impl<std::complex<float>>(h, jobz, uplo, n, static_cast<std::complex<float>*>(A), lda, static_cast<float*>(W), static_cast<std::complex<float>*>(bufferOnDevice), lwork, info);
        case CUDA_C_64F: return syevd_heevd_impl<std::complex<double>>(h, jobz, uplo, n, static_cast<std::complex<double>*>(A), lda, static_cast<double*>(W), static_cast<std::complex<double>*>(bufferOnDevice), lwork, info);
        default: return CUSOLVER_STATUS_NOT_SUPPORTED;
    }
}

int cusolverDnXsytrs_bufferSize(cusolverDnContext* h, int uplo, int64_t n, int64_t nrhs,
                                int dataTypeA, const void* A, int64_t lda, const int64_t* devIpiv,
                                int dataTypeB, void* B, int64_t ldb,
                                size_t* workspaceInBytesOnDevice, size_t* workspaceInBytesOnHost) {
    (void)uplo; (void)n; (void)nrhs; (void)dataTypeA; (void)A; (void)lda; (void)devIpiv; (void)dataTypeB; (void)B; (void)ldb;
    if (!h || !workspaceInBytesOnDevice || !workspaceInBytesOnHost) return CUSOLVER_STATUS_INVALID_VALUE;
    *workspaceInBytesOnDevice = 0;
    *workspaceInBytesOnHost = 0;
    return CUSOLVER_STATUS_SUCCESS;
}

int cusolverDnXsytrs(cusolverDnContext* h, int uplo, int64_t n, int64_t nrhs,
                     int dataTypeA, const void* A, int64_t lda, const int64_t* devIpiv,
                     int dataTypeB, void* B, int64_t ldb,
                     void* bufferOnDevice, size_t devBytes,
                     void* bufferOnHost, size_t hostBytes, int* devInfo) {
    (void)bufferOnDevice; (void)devBytes; (void)bufferOnHost; (void)hostBytes;
    if (dataTypeA != dataTypeB) return CUSOLVER_STATUS_NOT_SUPPORTED;
    switch (dataTypeA) {
        case CUDA_R_32F: return sytrs_impl<float>(h, uplo, n, nrhs, static_cast<const float*>(A), lda, devIpiv, static_cast<float*>(B), ldb, devInfo);
        case CUDA_R_64F: return sytrs_impl<double>(h, uplo, n, nrhs, static_cast<const double*>(A), lda, devIpiv, static_cast<double*>(B), ldb, devInfo);
        case CUDA_C_32F: return sytrs_impl<std::complex<float>>(h, uplo, n, nrhs, static_cast<const std::complex<float>*>(A), lda, devIpiv, static_cast<std::complex<float>*>(B), ldb, devInfo);
        case CUDA_C_64F: return sytrs_impl<std::complex<double>>(h, uplo, n, nrhs, static_cast<const std::complex<double>*>(A), lda, devIpiv, static_cast<std::complex<double>*>(B), ldb, devInfo);
        default: return CUSOLVER_STATUS_NOT_SUPPORTED;
    }
}

int cusolverDnXgetrf_bufferSize(cusolverDnContext* h, cusolverDnParams* params, int64_t m, int64_t n,
                                int dataTypeA, const void* A, int64_t lda, int computeType,
                                size_t* workspaceInBytesOnDevice, size_t* workspaceInBytesOnHost) {
    (void)params; (void)A; (void)computeType;
    if (!h || !workspaceInBytesOnDevice || !workspaceInBytesOnHost) return CUSOLVER_STATUS_INVALID_VALUE;
    *workspaceInBytesOnHost = 0;
    size_t elem = dtype_bytes(dataTypeA);
    if (!elem) return CUSOLVER_STATUS_NOT_SUPPORTED;
    int64_t elems = 1;
    switch (dataTypeA) {
        case CUDA_R_32F: elems = getrf_bufsize_impl<float>(h, m, n, lda); break;
        case CUDA_R_64F: elems = getrf_bufsize_impl<double>(h, m, n, lda); break;
        case CUDA_C_32F: elems = getrf_bufsize_impl<std::complex<float>>(h, m, n, lda); break;
        case CUDA_C_64F: elems = getrf_bufsize_impl<std::complex<double>>(h, m, n, lda); break;
        default: return CUSOLVER_STATUS_NOT_SUPPORTED;
    }
    *workspaceInBytesOnDevice = static_cast<size_t>(elems) * elem;
    return CUSOLVER_STATUS_SUCCESS;
}

int cusolverDnXgetrf(cusolverDnContext* h, cusolverDnParams* params, int64_t m, int64_t n,
                     int dataTypeA, void* A, int64_t lda, int64_t* ipiv, int computeType,
                     void* bufferOnDevice, size_t devBytes,
                     void* bufferOnHost, size_t hostBytes, int* info) {
    (void)params; (void)computeType; (void)bufferOnHost; (void)hostBytes;
    size_t elem = dtype_bytes(dataTypeA);
    if (!elem) return CUSOLVER_STATUS_NOT_SUPPORTED;
    int64_t lwork = static_cast<int64_t>(devBytes / elem);
    switch (dataTypeA) {
        case CUDA_R_32F: return getrf_impl<float>(h, m, n, static_cast<float*>(A), lda, static_cast<float*>(bufferOnDevice), lwork, nullptr, ipiv, info);
        case CUDA_R_64F: return getrf_impl<double>(h, m, n, static_cast<double*>(A), lda, static_cast<double*>(bufferOnDevice), lwork, nullptr, ipiv, info);
        case CUDA_C_32F: return getrf_impl<std::complex<float>>(h, m, n, static_cast<std::complex<float>*>(A), lda, static_cast<std::complex<float>*>(bufferOnDevice), lwork, nullptr, ipiv, info);
        case CUDA_C_64F: return getrf_impl<std::complex<double>>(h, m, n, static_cast<std::complex<double>*>(A), lda, static_cast<std::complex<double>*>(bufferOnDevice), lwork, nullptr, ipiv, info);
        default: return CUSOLVER_STATUS_NOT_SUPPORTED;
    }
}

int cusolverDnXgetrs(cusolverDnContext* h, cusolverDnParams* params, int trans, int64_t n, int64_t nrhs,
                     int dataTypeA, const void* A, int64_t lda, const int64_t* ipiv,
                     int dataTypeB, void* B, int64_t ldb, int* info) {
    (void)params;
    if (dataTypeA != dataTypeB) return CUSOLVER_STATUS_NOT_SUPPORTED;
    switch (dataTypeA) {
        case CUDA_R_32F: return getrs_impl<float>(h, trans, n, nrhs, static_cast<const float*>(A), lda, nullptr, ipiv, static_cast<float*>(B), ldb, info);
        case CUDA_R_64F: return getrs_impl<double>(h, trans, n, nrhs, static_cast<const double*>(A), lda, nullptr, ipiv, static_cast<double*>(B), ldb, info);
        case CUDA_C_32F: return getrs_impl<std::complex<float>>(h, trans, n, nrhs, static_cast<const std::complex<float>*>(A), lda, nullptr, ipiv, static_cast<std::complex<float>*>(B), ldb, info);
        case CUDA_C_64F: return getrs_impl<std::complex<double>>(h, trans, n, nrhs, static_cast<const std::complex<double>*>(A), lda, nullptr, ipiv, static_cast<std::complex<double>*>(B), ldb, info);
        default: return CUSOLVER_STATUS_NOT_SUPPORTED;
    }
}

int cusolverDnXgesvd_bufferSize(cusolverDnContext* h, cusolverDnParams* params,
                                signed char jobu, signed char jobvt, int64_t m, int64_t n,
                                int dataTypeA, const void* A, int64_t lda,
                                int dataTypeS, const void* S,
                                int dataTypeU, const void* U, int64_t ldu,
                                int dataTypeVT, const void* VT, int64_t ldvt,
                                int computeType,
                                size_t* workspaceInBytesOnDevice, size_t* workspaceInBytesOnHost) {
    (void)params;(void)jobu;(void)jobvt;(void)A;(void)lda;(void)dataTypeS;(void)S;
    (void)dataTypeU;(void)U;(void)ldu;(void)dataTypeVT;(void)VT;(void)ldvt;(void)computeType;
    if (!h || !workspaceInBytesOnDevice || !workspaceInBytesOnHost) return CUSOLVER_STATUS_INVALID_VALUE;
    *workspaceInBytesOnHost = 0;
    size_t elem = dtype_bytes(dataTypeA);
    if (!elem) return CUSOLVER_STATUS_NOT_SUPPORTED;
    int64_t elems = 1;
    switch (dataTypeA) {
        case CUDA_R_32F: elems = gesvd_bufsize_impl<float>(h, m, n); break;
        case CUDA_R_64F: elems = gesvd_bufsize_impl<double>(h, m, n); break;
        case CUDA_C_32F: elems = gesvd_bufsize_impl<std::complex<float>>(h, m, n); break;
        case CUDA_C_64F: elems = gesvd_bufsize_impl<std::complex<double>>(h, m, n); break;
        default: return CUSOLVER_STATUS_NOT_SUPPORTED;
    }
    *workspaceInBytesOnDevice = static_cast<size_t>(elems) * elem;
    return CUSOLVER_STATUS_SUCCESS;
}

int cusolverDnXgesvd(cusolverDnContext* h, cusolverDnParams* params,
                     signed char jobu, signed char jobvt, int64_t m, int64_t n,
                     int dataTypeA, void* A, int64_t lda,
                     int dataTypeS, void* S,
                     int dataTypeU, void* U, int64_t ldu,
                     int dataTypeVT, void* VT, int64_t ldvt,
                     int computeType,
                     void* bufferOnDevice, size_t devBytes,
                     void* bufferOnHost, size_t hostBytes, int* info) {
    (void)params;(void)dataTypeS;(void)dataTypeU;(void)dataTypeVT;(void)computeType;(void)bufferOnHost;(void)hostBytes;
    size_t elem = dtype_bytes(dataTypeA);
    if (!elem) return CUSOLVER_STATUS_NOT_SUPPORTED;
    int64_t lwork = static_cast<int64_t>(devBytes / elem);
    switch (dataTypeA) {
        case CUDA_R_32F: return gesvd_impl<float>(h, jobu, jobvt, m, n, static_cast<float*>(A), lda, static_cast<float*>(S), static_cast<float*>(U), ldu, static_cast<float*>(VT), ldvt, static_cast<float*>(bufferOnDevice), lwork, nullptr, info);
        case CUDA_R_64F: return gesvd_impl<double>(h, jobu, jobvt, m, n, static_cast<double*>(A), lda, static_cast<double*>(S), static_cast<double*>(U), ldu, static_cast<double*>(VT), ldvt, static_cast<double*>(bufferOnDevice), lwork, nullptr, info);
        case CUDA_C_32F: return gesvd_impl<std::complex<float>>(h, jobu, jobvt, m, n, static_cast<std::complex<float>*>(A), lda, static_cast<float*>(S), static_cast<std::complex<float>*>(U), ldu, static_cast<std::complex<float>*>(VT), ldvt, static_cast<std::complex<float>*>(bufferOnDevice), lwork, nullptr, info);
        case CUDA_C_64F: return gesvd_impl<std::complex<double>>(h, jobu, jobvt, m, n, static_cast<std::complex<double>*>(A), lda, static_cast<double*>(S), static_cast<std::complex<double>*>(U), ldu, static_cast<std::complex<double>*>(VT), ldvt, static_cast<std::complex<double>*>(bufferOnDevice), lwork, nullptr, info);
        default: return CUSOLVER_STATUS_NOT_SUPPORTED;
    }
}

int cusolverSpCreate(void* handle) {
    a770_cu_uvm_compat::ensure_cupy_runtime_uvm_compat();
    if (!handle) return CUSOLVER_STATUS_INVALID_VALUE;
    return cusolverDnCreate(reinterpret_cast<cusolverDnContext**>(handle));
}

int cusolverSpDestroy(void* handle) {
    return cusolverDnDestroy(static_cast<cusolverDnContext*>(handle));
}

int cusolverSpSetStream(void* handle, void* streamId) {
    return cusolverDnSetStream(static_cast<cusolverDnContext*>(handle), streamId);
}

int cusolverSpGetStream(void* handle, void* streamId) {
    return cusolverDnGetStream(static_cast<cusolverDnContext*>(handle), static_cast<void**>(streamId));
}

int cusolverDnCCgels(void*, int, int, int, void*, int, void*, int, void*, int, void*, size_t, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnCCgels_bufferSize(void*, int, int, int, void*, int, void*, int, void*, int, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnCCgesv(void*, int, int, void*, int, void*, void*, int, void*, int, void*, size_t, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnCCgesv_bufferSize(void*, int, int, void*, int, void*, void*, int, void*, int, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnCKgels(void*, int, int, int, void*, int, void*, int, void*, int, void*, size_t, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnCKgels_bufferSize(void*, int, int, int, void*, int, void*, int, void*, int, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnCKgesv(void*, int, int, void*, int, void*, void*, int, void*, int, void*, size_t, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnCKgesv_bufferSize(void*, int, int, void*, int, void*, void*, int, void*, int, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnCYgels(void*, int, int, int, void*, int, void*, int, void*, int, void*, size_t, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnCYgels_bufferSize(void*, int, int, int, void*, int, void*, int, void*, int, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnCYgesv(void*, int, int, void*, int, void*, void*, int, void*, int, void*, size_t, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnCYgesv_bufferSize(void*, int, int, void*, int, void*, void*, int, void*, int, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnCgebrd(void*, int, int, void*, int, void*, void*, void*, void*, void*, int, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnCgebrd_bufferSize(void*, int, int, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnDDgels(void*, int, int, int, void*, int, void*, int, void*, int, void*, size_t, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnDDgels_bufferSize(void*, int, int, int, void*, int, void*, int, void*, int, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnDDgesv(void*, int, int, void*, int, void*, void*, int, void*, int, void*, size_t, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnDDgesv_bufferSize(void*, int, int, void*, int, void*, void*, int, void*, int, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnDHgels(void*, int, int, int, void*, int, void*, int, void*, int, void*, size_t, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnDHgels_bufferSize(void*, int, int, int, void*, int, void*, int, void*, int, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnDHgesv(void*, int, int, void*, int, void*, void*, int, void*, int, void*, size_t, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnDHgesv_bufferSize(void*, int, int, void*, int, void*, void*, int, void*, int, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnDSgels(void*, int, int, int, void*, int, void*, int, void*, int, void*, size_t, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnDSgels_bufferSize(void*, int, int, int, void*, int, void*, int, void*, int, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnDSgesv(void*, int, int, void*, int, void*, void*, int, void*, int, void*, size_t, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnDSgesv_bufferSize(void*, int, int, void*, int, void*, void*, int, void*, int, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnDXgels(void*, int, int, int, void*, int, void*, int, void*, int, void*, size_t, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnDXgels_bufferSize(void*, int, int, int, void*, int, void*, int, void*, int, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnDXgesv(void*, int, int, void*, int, void*, void*, int, void*, int, void*, size_t, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnDXgesv_bufferSize(void*, int, int, void*, int, void*, void*, int, void*, int, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnDgebrd(void*, int, int, void*, int, void*, void*, void*, void*, void*, int, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnDgebrd_bufferSize(void*, int, int, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnSHgels(void*, int, int, int, void*, int, void*, int, void*, int, void*, size_t, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnSHgels_bufferSize(void*, int, int, int, void*, int, void*, int, void*, int, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnSHgesv(void*, int, int, void*, int, void*, void*, int, void*, int, void*, size_t, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnSHgesv_bufferSize(void*, int, int, void*, int, void*, void*, int, void*, int, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnSSgels(void*, int, int, int, void*, int, void*, int, void*, int, void*, size_t, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnSSgels_bufferSize(void*, int, int, int, void*, int, void*, int, void*, int, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnSSgesv(void*, int, int, void*, int, void*, void*, int, void*, int, void*, size_t, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnSSgesv_bufferSize(void*, int, int, void*, int, void*, void*, int, void*, int, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnSXgels(void*, int, int, int, void*, int, void*, int, void*, int, void*, size_t, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnSXgels_bufferSize(void*, int, int, int, void*, int, void*, int, void*, int, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnSXgesv(void*, int, int, void*, int, void*, void*, int, void*, int, void*, size_t, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnSXgesv_bufferSize(void*, int, int, void*, int, void*, void*, int, void*, int, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnSgebrd(void*, int, int, void*, int, void*, void*, void*, void*, void*, int, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnSgebrd_bufferSize(void*, int, int, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnXgesvdjGetResidual(void*, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnXgesvdjGetSweeps(void*, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnXsyevjGetResidual(void*, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnXsyevjGetSweeps(void*, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnZCgels(void*, int, int, int, void*, int, void*, int, void*, int, void*, size_t, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnZCgels_bufferSize(void*, int, int, int, void*, int, void*, int, void*, int, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnZCgesv(void*, int, int, void*, int, void*, void*, int, void*, int, void*, size_t, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnZCgesv_bufferSize(void*, int, int, void*, int, void*, void*, int, void*, int, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnZKgels(void*, int, int, int, void*, int, void*, int, void*, int, void*, size_t, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnZKgels_bufferSize(void*, int, int, int, void*, int, void*, int, void*, int, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnZKgesv(void*, int, int, void*, int, void*, void*, int, void*, int, void*, size_t, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnZKgesv_bufferSize(void*, int, int, void*, int, void*, void*, int, void*, int, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnZYgels(void*, int, int, int, void*, int, void*, int, void*, int, void*, size_t, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnZYgels_bufferSize(void*, int, int, int, void*, int, void*, int, void*, int, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnZYgesv(void*, int, int, void*, int, void*, void*, int, void*, int, void*, size_t, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnZYgesv_bufferSize(void*, int, int, void*, int, void*, void*, int, void*, int, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnZZgels(void*, int, int, int, void*, int, void*, int, void*, int, void*, size_t, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnZZgels_bufferSize(void*, int, int, int, void*, int, void*, int, void*, int, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnZZgesv(void*, int, int, void*, int, void*, void*, int, void*, int, void*, size_t, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnZZgesv_bufferSize(void*, int, int, void*, int, void*, void*, int, void*, int, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnZgebrd(void*, int, int, void*, int, void*, void*, void*, void*, void*, int, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverDnZgebrd_bufferSize(void*, int, int, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverSpCcsreigvsi(void*, int, int, void*, void*, void*, void*, uint64_t, void*, int, float, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverSpCcsrlsvchol(void*, int, int, void*, void*, void*, void*, void*, float, int, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverSpCcsrlsvqr(void*, int, int, void*, void*, void*, void*, void*, float, int, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverSpDcsreigvsi(void*, int, int, void*, void*, void*, void*, double, void*, int, double, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverSpDcsrlsvchol(void*, int, int, void*, void*, void*, void*, void*, double, int, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverSpDcsrlsvqr(void*, int, int, void*, void*, void*, void*, void*, double, int, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverSpScsreigvsi(void*, int, int, void*, void*, void*, void*, float, void*, int, float, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverSpScsrlsvchol(void*, int, int, void*, void*, void*, void*, void*, float, int, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverSpScsrlsvqr(void*, int, int, void*, void*, void*, void*, void*, float, int, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverSpZcsreigvsi(void*, int, int, void*, void*, void*, void*, void*, void*, int, double, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverSpZcsrlsvchol(void*, int, int, void*, void*, void*, void*, void*, double, int, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }
int cusolverSpZcsrlsvqr(void*, int, int, void*, void*, void*, void*, void*, double, int, void*, void*) { return CUSOLVER_STATUS_NOT_SUPPORTED; }

} // extern "C"
