// =========================================================================
// cuda-a770 cuSPARSE 12.x Shim (cusparse64_12.dll / cusparse64_11.dll)
// GPU execution via Intel oneAPI MKL SYCL SpBLAS (oneapi::mkl::sparse) +
// SYCL kernels for format conversion/SDDMM/dense conversion, with exact
// IEEE-754 host/CPU fallback for FP64/Complex128 (A770 has_fp64=0) and
// full 98/98 torch_cuda.dll import coverage.
// =========================================================================

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <sycl/sycl.hpp>
#include <oneapi/mkl.hpp>
#include <oneapi/mkl/spblas.hpp>
#include <oneapi/mkl/bfloat16.hpp>
#include <oneapi/mkl/exceptions.hpp>

#include "cuda_a770/a770_core_abi.h"
#include "cuda_a770/a770_log.h"
#include "../cufft/cu_shared_uvm_compat.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <unordered_map>
#include <vector>

namespace {

// =========================================================================
// Clean-room CUDA 12.x / cuSPARSE 12.x ABI Types & Constants
// =========================================================================

using cusparseStatus_t = int;
using cusparsePointerMode_t = int;
using cusparseMatrixType_t = int;
using cusparseFillMode_t = int;
using cusparseDiagType_t = int;
using cusparseIndexBase_t = int;
using cusparseOperation_t = int;
using cusparseDirection_t = int;
using cusparseSolvePolicy_t = int;
using cusparseIndexType_t = int;
using cusparseFormat_t = int;
using cusparseOrder_t = int;
using cusparseSpMatAttribute_t = int;
using cusparseSpMVAlg_t = int;
using cusparseSpMMAlg_t = int;
using cusparseSpSVAlg_t = int;
using cusparseSpSMAlg_t = int;
using cusparseSDDMMAlg_t = int;
using cusparseSpGEMMAlg_t = int;
using cusparseSparseToDenseAlg_t = int;
using cusparseDenseToSparseAlg_t = int;
using cudaDataType = int;
using libraryPropertyType = int;
using cudaStream_t = void*;

struct cuComplex { float x, y; };
struct cuDoubleComplex { double x, y; };

constexpr int kCusparseMajor = 12;
constexpr int kCusparseMinor = 3;
constexpr int kCusparsePatch = 1;
constexpr int kCusparseVersion = 12301;

enum : cusparseStatus_t {
    CUSPARSE_STATUS_SUCCESS                   = 0,
    CUSPARSE_STATUS_NOT_INITIALIZED           = 1,
    CUSPARSE_STATUS_ALLOC_FAILED              = 2,
    CUSPARSE_STATUS_INVALID_VALUE             = 3,
    CUSPARSE_STATUS_ARCH_MISMATCH             = 4,
    CUSPARSE_STATUS_MAPPING_ERROR             = 5,
    CUSPARSE_STATUS_EXECUTION_FAILED          = 6,
    CUSPARSE_STATUS_INTERNAL_ERROR            = 7,
    CUSPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED = 8,
    CUSPARSE_STATUS_ZERO_PIVOT                = 9,
    CUSPARSE_STATUS_NOT_SUPPORTED             = 10,
    CUSPARSE_STATUS_INSUFFICIENT_RESOURCES    = 11
};

enum : cusparsePointerMode_t {
    CUSPARSE_POINTER_MODE_HOST   = 0,
    CUSPARSE_POINTER_MODE_DEVICE = 1
};

enum : cusparseMatrixType_t {
    CUSPARSE_MATRIX_TYPE_GENERAL    = 0,
    CUSPARSE_MATRIX_TYPE_SYMMETRIC  = 1,
    CUSPARSE_MATRIX_TYPE_HERMITIAN  = 2,
    CUSPARSE_MATRIX_TYPE_TRIANGULAR = 3
};

enum : cusparseFillMode_t {
    CUSPARSE_FILL_MODE_LOWER = 0,
    CUSPARSE_FILL_MODE_UPPER = 1
};

enum : cusparseDiagType_t {
    CUSPARSE_DIAG_TYPE_NON_UNIT = 0,
    CUSPARSE_DIAG_TYPE_UNIT     = 1
};

enum : cusparseIndexBase_t {
    CUSPARSE_INDEX_BASE_ZERO = 0,
    CUSPARSE_INDEX_BASE_ONE  = 1
};

enum : cusparseOperation_t {
    CUSPARSE_OPERATION_NON_TRANSPOSE       = 0,
    CUSPARSE_OPERATION_TRANSPOSE           = 1,
    CUSPARSE_OPERATION_CONJUGATE_TRANSPOSE = 2
};

enum : cusparseDirection_t {
    CUSPARSE_DIRECTION_ROW    = 0,
    CUSPARSE_DIRECTION_COLUMN = 1
};

enum : cusparseIndexType_t {
    CUSPARSE_INDEX_16U = 1,
    CUSPARSE_INDEX_32I = 2,
    CUSPARSE_INDEX_64I = 3
};

enum : cusparseFormat_t {
    CUSPARSE_FORMAT_CSR         = 1,
    CUSPARSE_FORMAT_CSC         = 2,
    CUSPARSE_FORMAT_COO         = 3,
    CUSPARSE_FORMAT_COO_AOS     = 4,
    CUSPARSE_FORMAT_BLOCKED_ELL = 5,
    CUSPARSE_FORMAT_BSR         = 6
};

enum : cusparseOrder_t {
    CUSPARSE_ORDER_COL = 1,
    CUSPARSE_ORDER_ROW = 2
};

enum : cusparseSpMatAttribute_t {
    CUSPARSE_SPMAT_FILL_MODE = 0,
    CUSPARSE_SPMAT_DIAG_TYPE = 1
};

enum : cudaDataType {
    CUDA_R_32F  = 0,
    CUDA_R_64F  = 1,
    CUDA_R_16F  = 2,
    CUDA_R_8I   = 3,
    CUDA_C_32F  = 4,
    CUDA_C_64F  = 5,
    CUDA_C_16F  = 6,
    CUDA_C_8I   = 7,
    CUDA_R_8U   = 8,
    CUDA_C_8U   = 9,
    CUDA_R_32I  = 10,
    CUDA_C_32I  = 11,
    CUDA_R_32U  = 12,
    CUDA_C_32U  = 13,
    CUDA_R_16BF = 14,
    CUDA_C_16BF = 15
};

enum : libraryPropertyType {
    A770_MAJOR_VERSION = 0,
    A770_MINOR_VERSION = 1,
    A770_PATCH_LEVEL   = 2
};

// =========================================================================
// Internal Structs
// =========================================================================

struct cusparseContext {
    cudaStream_t stream = nullptr;
    cusparsePointerMode_t pointer_mode = CUSPARSE_POINTER_MODE_HOST;
};

struct cusparseMatDescr {
    cusparseMatrixType_t type = CUSPARSE_MATRIX_TYPE_GENERAL;
    cusparseFillMode_t fill_mode = CUSPARSE_FILL_MODE_LOWER;
    cusparseDiagType_t diag_type = CUSPARSE_DIAG_TYPE_NON_UNIT;
    cusparseIndexBase_t index_base = CUSPARSE_INDEX_BASE_ZERO;
};

struct cusparseSpMatDescr {
    cusparseFormat_t format = CUSPARSE_FORMAT_CSR;
    int64_t rows = 0;
    int64_t cols = 0;
    int64_t nnz = 0;
    cusparseIndexType_t row_idx_type = CUSPARSE_INDEX_32I; // CSR offsets / CSC offsets / COO rowInd
    cusparseIndexType_t col_idx_type = CUSPARSE_INDEX_32I; // CSR colInd / CSC rowInd / COO colInd
    cusparseIndexBase_t index_base = CUSPARSE_INDEX_BASE_ZERO;
    cudaDataType value_type = CUDA_R_32F;

    // Raw user pointers (device USM or host)
    void* ptr1 = nullptr; // CSR rowOffsets | CSC colOffsets | COO rowInd | BlockedELL ellColInd
    void* ptr2 = nullptr; // CSR colInd     | CSC rowInd     | COO colInd | BlockedELL ellValue
    void* values = nullptr;

    // BlockedELL extras
    int64_t ell_block_size = 0;
    int64_t ell_cols = 0;

    // Attributes
    cusparseFillMode_t fill_mode = CUSPARSE_FILL_MODE_LOWER;
    cusparseDiagType_t diag_type = CUSPARSE_DIAG_TYPE_NON_UNIT;

    // Strided batch
    int batch_count = 1;
    int64_t offsets_batch_stride = 0;
    int64_t col_val_batch_stride = 0;
};

struct cusparseDnVecDescr {
    int64_t size = 0;
    void* values = nullptr;
    cudaDataType value_type = CUDA_R_32F;
};

struct cusparseDnMatDescr {
    int64_t rows = 0;
    int64_t cols = 0;
    int64_t ld = 0;
    void* values = nullptr;
    cudaDataType value_type = CUDA_R_32F;
    cusparseOrder_t order = CUSPARSE_ORDER_COL;
    int batch_count = 1;
    int64_t batch_stride = 0;
};

struct cusparseSpSVDescr {
    cusparseOperation_t opA = CUSPARSE_OPERATION_NON_TRANSPOSE;
    cusparseFillMode_t fill_mode = CUSPARSE_FILL_MODE_LOWER;
    cusparseDiagType_t diag_type = CUSPARSE_DIAG_TYPE_NON_UNIT;
    bool analyzed = false;
    std::vector<int64_t> cached_row_ptr;
    std::vector<int64_t> cached_col_ind;
    std::vector<double> cached_vals_r;
    std::vector<std::complex<double>> cached_vals_c;
};

struct cusparseSpSMDescr {
    cusparseOperation_t opA = CUSPARSE_OPERATION_NON_TRANSPOSE;
    cusparseOperation_t opB = CUSPARSE_OPERATION_NON_TRANSPOSE;
    cusparseFillMode_t fill_mode = CUSPARSE_FILL_MODE_LOWER;
    cusparseDiagType_t diag_type = CUSPARSE_DIAG_TYPE_NON_UNIT;
    bool analyzed = false;
};

struct cusparseSpGEMMDescr {
    bool computed = false;
    int64_t rows = 0;
    int64_t cols = 0;
    int64_t nnz = 0;
    cudaDataType value_type = CUDA_R_32F;
    cusparseIndexType_t row_idx_type = CUSPARSE_INDEX_32I;
    cusparseIndexType_t col_idx_type = CUSPARSE_INDEX_32I;
    cusparseIndexBase_t index_base = CUSPARSE_INDEX_BASE_ZERO;
    std::vector<int64_t> row_ptr;
    std::vector<int64_t> col_ind;
    std::vector<double> vals_r;
    std::vector<std::complex<double>> vals_c;
};

struct bsrsv2Info {
    int zero_pivot = -1;
    bool analyzed = false;
};

struct bsrsm2Info {
    int zero_pivot = -1;
    bool analyzed = false;
};

using cusparseHandle_t = cusparseContext*;
using cusparseMatDescr_t = cusparseMatDescr*;
using cusparseSpMatDescr_t = cusparseSpMatDescr*;
using cusparseConstSpMatDescr_t = const cusparseSpMatDescr*;
using cusparseDnVecDescr_t = cusparseDnVecDescr*;
using cusparseConstDnVecDescr_t = const cusparseDnVecDescr*;
using cusparseDnMatDescr_t = cusparseDnMatDescr*;
using cusparseConstDnMatDescr_t = const cusparseDnMatDescr*;
using cusparseSpSVDescr_t = cusparseSpSVDescr*;
using cusparseSpSMDescr_t = cusparseSpSMDescr*;
using cusparseSpGEMMDescr_t = cusparseSpGEMMDescr*;
using bsrsv2Info_t = bsrsv2Info*;
using bsrsm2Info_t = bsrsm2Info*;

// =========================================================================
// Core / SYCL Interop Helpers
// =========================================================================

sycl::queue* get_queue(cusparseHandle_t handle) {
    a770_init();
    a770_stream_t s = handle ? reinterpret_cast<a770_stream_t>(handle->stream) : nullptr;
    if (!s) {
        int dev = a770_get_current_device();
        if (dev < 0) dev = 0;
        s = a770_get_default_stream(dev);
    }
    return reinterpret_cast<sycl::queue*>(a770_get_sycl_queue(s));
}

bool device_has_fp64() {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v >= 0) return v != 0;
    a770_init();
    int dev = a770_get_current_device();
    if (dev < 0) dev = 0;
    a770_device_info_t info{};
    v = (a770_get_device_info(dev, &info) == 0 && info.has_fp64) ? 1 : 0;
    cached.store(v, std::memory_order_relaxed);
    return v != 0;
}

bool is_device_ptr(const void* ptr) {
    if (!ptr) return false;
    a770_ptr_info_t info{};
    if (a770_query_pointer(ptr, &info) != 0) return false;
    return info.kind == A770_MEM_DEVICE;
}

bool is_usm_ptr(const void* ptr) {
    if (!ptr) return false;
    a770_ptr_info_t info{};
    if (a770_query_pointer(ptr, &info) != 0) return false;
    return info.kind == A770_MEM_DEVICE || info.kind == A770_MEM_SHARED || info.kind == A770_MEM_HOST;
}

size_t data_type_size(cudaDataType dt) {
    switch (dt) {
        case CUDA_R_8I: case CUDA_R_8U: return 1;
        case CUDA_R_16F: case CUDA_R_16BF: return 2;
        case CUDA_R_32F: case CUDA_R_32I: case CUDA_R_32U:
        case CUDA_C_16F: case CUDA_C_16BF: return 4;
        case CUDA_R_64F: case CUDA_C_32F: case CUDA_C_32I: case CUDA_C_32U: return 8;
        case CUDA_C_64F: return 16;
        default: return 0;
    }
}

size_t index_type_size(cusparseIndexType_t it) {
    switch (it) {
        case CUSPARSE_INDEX_16U: return 2;
        case CUSPARSE_INDEX_32I: return 4;
        case CUSPARSE_INDEX_64I: return 8;
        default: return 0;
    }
}

bool is_complex_dt(cudaDataType dt) {
    return dt == CUDA_C_32F || dt == CUDA_C_64F || dt == CUDA_C_16F || dt == CUDA_C_16BF;
}

bool is_double_dt(cudaDataType dt) {
    return dt == CUDA_R_64F || dt == CUDA_C_64F;
}

oneapi::mkl::transpose to_mkl_trans(cusparseOperation_t op) {
    switch (op) {
        case CUSPARSE_OPERATION_TRANSPOSE: return oneapi::mkl::transpose::trans;
        case CUSPARSE_OPERATION_CONJUGATE_TRANSPOSE: return oneapi::mkl::transpose::conjtrans;
        default: return oneapi::mkl::transpose::nontrans;
    }
}

oneapi::mkl::index_base to_mkl_base(cusparseIndexBase_t b) {
    return (b == CUSPARSE_INDEX_BASE_ONE) ? oneapi::mkl::index_base::one : oneapi::mkl::index_base::zero;
}

oneapi::mkl::uplo to_mkl_uplo(cusparseFillMode_t f) {
    return (f == CUSPARSE_FILL_MODE_UPPER) ? oneapi::mkl::uplo::upper : oneapi::mkl::uplo::lower;
}

oneapi::mkl::diag to_mkl_diag(cusparseDiagType_t d) {
    return (d == CUSPARSE_DIAG_TYPE_UNIT) ? oneapi::mkl::diag::unit : oneapi::mkl::diag::nonunit;
}

oneapi::mkl::layout to_mkl_layout(cusparseOrder_t o) {
    return (o == CUSPARSE_ORDER_ROW) ? oneapi::mkl::layout::row_major : oneapi::mkl::layout::col_major;
}

// Host <-> Device copy helpers that gracefully handle host, shared, or device pointers
template <typename T>
void read_array(sycl::queue& q, const T* src, size_t n, std::vector<T>& dst) {
    dst.resize(n);
    if (n == 0 || !src) return;
    if (is_device_ptr(src)) {
        q.memcpy(dst.data(), src, n * sizeof(T)).wait();
    } else {
        std::memcpy(dst.data(), src, n * sizeof(T));
    }
}

template <typename T>
void write_array(sycl::queue& q, T* dst, const T* src, size_t n) {
    if (n == 0 || !dst || !src) return;
    if (is_device_ptr(dst)) {
        q.memcpy(dst, src, n * sizeof(T)).wait();
    } else {
        std::memcpy(dst, src, n * sizeof(T));
    }
}

void read_indices_as_i64(sycl::queue& q, const void* src, size_t n, cusparseIndexType_t it, std::vector<int64_t>& out) {
    out.resize(n);
    if (n == 0 || !src) return;
    if (it == CUSPARSE_INDEX_16U) {
        std::vector<uint16_t> tmp;
        read_array(q, static_cast<const uint16_t*>(src), n, tmp);
        for (size_t i = 0; i < n; ++i) out[i] = static_cast<int64_t>(tmp[i]);
    } else if (it == CUSPARSE_INDEX_32I) {
        std::vector<int32_t> tmp;
        read_array(q, static_cast<const int32_t*>(src), n, tmp);
        for (size_t i = 0; i < n; ++i) out[i] = static_cast<int64_t>(tmp[i]);
    } else {
        read_array(q, static_cast<const int64_t*>(src), n, out);
    }
}

void write_indices_from_i64(sycl::queue& q, void* dst, const std::vector<int64_t>& src, cusparseIndexType_t it) {
    const size_t n = src.size();
    if (n == 0 || !dst) return;
    if (it == CUSPARSE_INDEX_16U) {
        std::vector<uint16_t> tmp(n);
        for (size_t i = 0; i < n; ++i) tmp[i] = static_cast<uint16_t>(src[i]);
        write_array(q, static_cast<uint16_t*>(dst), tmp.data(), n);
    } else if (it == CUSPARSE_INDEX_32I) {
        std::vector<int32_t> tmp(n);
        for (size_t i = 0; i < n; ++i) tmp[i] = static_cast<int32_t>(src[i]);
        write_array(q, static_cast<int32_t*>(dst), tmp.data(), n);
    } else {
        write_array(q, static_cast<int64_t*>(dst), src.data(), n);
    }
}

template <typename T>
T read_scalar_ptr(sycl::queue& q, const T* p, cusparsePointerMode_t mode) {
    T val{};
    if (!p) return val;
    if (mode == CUSPARSE_POINTER_MODE_DEVICE || is_device_ptr(p)) {
        q.memcpy(&val, p, sizeof(T)).wait();
    } else {
        std::memcpy(&val, p, sizeof(T));
    }
    return val;
}

std::complex<double> read_scalar_as_cd(sycl::queue& q, const void* p, cudaDataType dt, cusparsePointerMode_t mode) {
    if (!p) return {0.0, 0.0};
    switch (dt) {
        case CUDA_R_32F: return {static_cast<double>(read_scalar_ptr<float>(q, static_cast<const float*>(p), mode)), 0.0};
        case CUDA_R_64F: return {read_scalar_ptr<double>(q, static_cast<const double*>(p), mode), 0.0};
        case CUDA_R_16F: return {static_cast<double>(static_cast<float>(read_scalar_ptr<sycl::half>(q, static_cast<const sycl::half*>(p), mode))), 0.0};
        case CUDA_R_16BF: return {static_cast<double>(static_cast<float>(read_scalar_ptr<oneapi::mkl::bfloat16>(q, static_cast<const oneapi::mkl::bfloat16*>(p), mode))), 0.0};
        case CUDA_C_32F: {
            auto v = read_scalar_ptr<cuComplex>(q, static_cast<const cuComplex*>(p), mode);
            return {static_cast<double>(v.x), static_cast<double>(v.y)};
        }
        case CUDA_C_64F: {
            auto v = read_scalar_ptr<cuDoubleComplex>(q, static_cast<const cuDoubleComplex*>(p), mode);
            return {v.x, v.y};
        }
        default: return {static_cast<double>(read_scalar_ptr<float>(q, static_cast<const float*>(p), mode)), 0.0};
    }
}

void read_values_as_cd(sycl::queue& q, const void* src, size_t n, cudaDataType dt, std::vector<std::complex<double>>& out) {
    out.resize(n);
    if (n == 0 || !src) return;
    if (dt == CUDA_R_32F) {
        std::vector<float> tmp;
        read_array(q, static_cast<const float*>(src), n, tmp);
        for (size_t i = 0; i < n; ++i) out[i] = {static_cast<double>(tmp[i]), 0.0};
    } else if (dt == CUDA_R_64F) {
        std::vector<double> tmp;
        read_array(q, static_cast<const double*>(src), n, tmp);
        for (size_t i = 0; i < n; ++i) out[i] = {tmp[i], 0.0};
    } else if (dt == CUDA_R_16F) {
        std::vector<sycl::half> tmp;
        read_array(q, static_cast<const sycl::half*>(src), n, tmp);
        for (size_t i = 0; i < n; ++i) out[i] = {static_cast<double>(static_cast<float>(tmp[i])), 0.0};
    } else if (dt == CUDA_R_16BF) {
        std::vector<oneapi::mkl::bfloat16> tmp;
        read_array(q, static_cast<const oneapi::mkl::bfloat16*>(src), n, tmp);
        for (size_t i = 0; i < n; ++i) out[i] = {static_cast<double>(static_cast<float>(tmp[i])), 0.0};
    } else if (dt == CUDA_C_32F) {
        std::vector<cuComplex> tmp;
        read_array(q, static_cast<const cuComplex*>(src), n, tmp);
        for (size_t i = 0; i < n; ++i) out[i] = {static_cast<double>(tmp[i].x), static_cast<double>(tmp[i].y)};
    } else if (dt == CUDA_C_64F) {
        std::vector<cuDoubleComplex> tmp;
        read_array(q, static_cast<const cuDoubleComplex*>(src), n, tmp);
        for (size_t i = 0; i < n; ++i) out[i] = {tmp[i].x, tmp[i].y};
    }
}

void write_values_from_cd(sycl::queue& q, void* dst, const std::vector<std::complex<double>>& src, cudaDataType dt) {
    const size_t n = src.size();
    if (n == 0 || !dst) return;
    if (dt == CUDA_R_32F) {
        std::vector<float> tmp(n);
        for (size_t i = 0; i < n; ++i) tmp[i] = static_cast<float>(src[i].real());
        write_array(q, static_cast<float*>(dst), tmp.data(), n);
    } else if (dt == CUDA_R_64F) {
        std::vector<double> tmp(n);
        for (size_t i = 0; i < n; ++i) tmp[i] = src[i].real();
        write_array(q, static_cast<double*>(dst), tmp.data(), n);
    } else if (dt == CUDA_R_16F) {
        std::vector<sycl::half> tmp(n);
        for (size_t i = 0; i < n; ++i) tmp[i] = sycl::half(static_cast<float>(src[i].real()));
        write_array(q, static_cast<sycl::half*>(dst), tmp.data(), n);
    } else if (dt == CUDA_R_16BF) {
        std::vector<oneapi::mkl::bfloat16> tmp(n);
        for (size_t i = 0; i < n; ++i) tmp[i] = oneapi::mkl::bfloat16(static_cast<float>(src[i].real()));
        write_array(q, static_cast<oneapi::mkl::bfloat16*>(dst), tmp.data(), n);
    } else if (dt == CUDA_C_32F) {
        std::vector<cuComplex> tmp(n);
        for (size_t i = 0; i < n; ++i) tmp[i] = {static_cast<float>(src[i].real()), static_cast<float>(src[i].imag())};
        write_array(q, static_cast<cuComplex*>(dst), tmp.data(), n);
    } else if (dt == CUDA_C_64F) {
        std::vector<cuDoubleComplex> tmp(n);
        for (size_t i = 0; i < n; ++i) tmp[i] = {src[i].real(), src[i].imag()};
        write_array(q, static_cast<cuDoubleComplex*>(dst), tmp.data(), n);
    }
}

// Convert any supported sparse matrix (CSR / CSC / COO / BlockedELL) into host 0-based CSR
struct HostCsr {
    int64_t rows = 0;
    int64_t cols = 0;
    std::vector<int64_t> row_ptr;
    std::vector<int64_t> col_ind;
    std::vector<std::complex<double>> vals;
};

bool load_spmat_as_host_csr(sycl::queue& q, const cusparseSpMatDescr* mat, int batch_idx, HostCsr& out) {
    if (!mat || mat->rows < 0 || mat->cols < 0) return false;
    out.rows = mat->rows;
    out.cols = mat->cols;
    out.row_ptr.assign(static_cast<size_t>(mat->rows) + 1, 0);
    out.col_ind.clear();
    out.vals.clear();
    const int64_t base = (mat->index_base == CUSPARSE_INDEX_BASE_ONE) ? 1 : 0;

    if (mat->format == CUSPARSE_FORMAT_CSR) {
        const size_t off_stride = static_cast<size_t>(mat->offsets_batch_stride) * index_type_size(mat->row_idx_type);
        const size_t col_stride = static_cast<size_t>(mat->col_val_batch_stride) * index_type_size(mat->col_idx_type);
        const size_t val_stride = static_cast<size_t>(mat->col_val_batch_stride) * data_type_size(mat->value_type);
        const void* rp = mat->ptr1 ? static_cast<const uint8_t*>(mat->ptr1) + batch_idx * off_stride : nullptr;
        const void* ci = mat->ptr2 ? static_cast<const uint8_t*>(mat->ptr2) + batch_idx * col_stride : nullptr;
        const void* vv = mat->values ? static_cast<const uint8_t*>(mat->values) + batch_idx * val_stride : nullptr;
        if (!rp) return false;
        read_indices_as_i64(q, rp, static_cast<size_t>(mat->rows) + 1, mat->row_idx_type, out.row_ptr);
        for (auto& r : out.row_ptr) r -= base;
        if (mat->nnz > 0) {
            if (!ci || !vv) return false;
            read_indices_as_i64(q, ci, static_cast<size_t>(mat->nnz), mat->col_idx_type, out.col_ind);
            for (auto& c : out.col_ind) c -= base;
            read_values_as_cd(q, vv, static_cast<size_t>(mat->nnz), mat->value_type, out.vals);
        }
        return true;
    }

    if (mat->format == CUSPARSE_FORMAT_CSC) {
        std::vector<int64_t> col_ptr, row_ind;
        std::vector<std::complex<double>> vals;
        if (!mat->ptr1) return false;
        read_indices_as_i64(q, mat->ptr1, static_cast<size_t>(mat->cols) + 1, mat->row_idx_type, col_ptr);
        for (auto& p : col_ptr) p -= base;
        if (mat->nnz > 0) {
            if (!mat->ptr2 || !mat->values) return false;
            read_indices_as_i64(q, mat->ptr2, static_cast<size_t>(mat->nnz), mat->col_idx_type, row_ind);
            for (auto& r : row_ind) r -= base;
            read_values_as_cd(q, mat->values, static_cast<size_t>(mat->nnz), mat->value_type, vals);
        }
        std::vector<int64_t> counts(static_cast<size_t>(mat->rows), 0);
        for (int64_t r : row_ind) {
            if (r >= 0 && r < mat->rows) counts[static_cast<size_t>(r)]++;
        }
        for (int64_t i = 0; i < mat->rows; ++i) {
            out.row_ptr[static_cast<size_t>(i) + 1] = out.row_ptr[static_cast<size_t>(i)] + counts[static_cast<size_t>(i)];
        }
        const size_t total = static_cast<size_t>(out.row_ptr.back());
        out.col_ind.resize(total);
        out.vals.resize(total);
        std::vector<int64_t> cursor = out.row_ptr;
        for (int64_t c = 0; c < mat->cols; ++c) {
            for (int64_t k = col_ptr[static_cast<size_t>(c)]; k < col_ptr[static_cast<size_t>(c) + 1]; ++k) {
                int64_t r = row_ind[static_cast<size_t>(k)];
                if (r < 0 || r >= mat->rows) continue;
                int64_t pos = cursor[static_cast<size_t>(r)]++;
                out.col_ind[static_cast<size_t>(pos)] = c;
                out.vals[static_cast<size_t>(pos)] = vals[static_cast<size_t>(k)];
            }
        }
        return true;
    }

    if (mat->format == CUSPARSE_FORMAT_COO) {
        if (mat->nnz == 0) return true;
        if (!mat->ptr1 || !mat->ptr2 || !mat->values) return false;
        std::vector<int64_t> rows, cols;
        std::vector<std::complex<double>> vals;
        read_indices_as_i64(q, mat->ptr1, static_cast<size_t>(mat->nnz), mat->row_idx_type, rows);
        read_indices_as_i64(q, mat->ptr2, static_cast<size_t>(mat->nnz), mat->col_idx_type, cols);
        read_values_as_cd(q, mat->values, static_cast<size_t>(mat->nnz), mat->value_type, vals);
        for (auto& r : rows) r -= base;
        for (auto& c : cols) c -= base;
        std::vector<int64_t> counts(static_cast<size_t>(mat->rows), 0);
        for (int64_t r : rows) {
            if (r >= 0 && r < mat->rows) counts[static_cast<size_t>(r)]++;
        }
        for (int64_t i = 0; i < mat->rows; ++i) {
            out.row_ptr[static_cast<size_t>(i) + 1] = out.row_ptr[static_cast<size_t>(i)] + counts[static_cast<size_t>(i)];
        }
        const size_t total = static_cast<size_t>(out.row_ptr.back());
        out.col_ind.resize(total);
        out.vals.resize(total);
        std::vector<int64_t> cursor = out.row_ptr;
        for (size_t k = 0; k < static_cast<size_t>(mat->nnz); ++k) {
            if (rows[k] < 0 || rows[k] >= mat->rows) continue;
            int64_t pos = cursor[static_cast<size_t>(rows[k])]++;
            out.col_ind[static_cast<size_t>(pos)] = cols[k];
            out.vals[static_cast<size_t>(pos)] = vals[k];
        }
        return true;
    }

    if (mat->format == CUSPARSE_FORMAT_BLOCKED_ELL) {
        const int64_t bs = mat->ell_block_size;
        const int64_t ec = mat->ell_cols;
        if (bs <= 0 || ec < 0) return false;
        const int64_t mb = mat->rows / bs;
        const int64_t nb_ell = ec / bs;
        if (mb == 0 || nb_ell == 0) return true;
        if (!mat->ptr1 || !mat->ptr2) return false;
        std::vector<int64_t> ell_col_ind;
        std::vector<std::complex<double>> ell_vals;
        read_indices_as_i64(q, mat->ptr1, static_cast<size_t>(mb * nb_ell), mat->row_idx_type, ell_col_ind);
        read_values_as_cd(q, mat->ptr2, static_cast<size_t>(mat->rows * ec), mat->value_type, ell_vals);
        for (int64_t r = 0; r < mat->rows; ++r) {
            out.row_ptr[static_cast<size_t>(r)] = static_cast<int64_t>(out.col_ind.size());
            const int64_t br = r / bs;
            for (int64_t bc_slot = 0; bc_slot < nb_ell; ++bc_slot) {
                int64_t bc = ell_col_ind[static_cast<size_t>(br * nb_ell + bc_slot)];
                if (bc < 0) continue;
                for (int64_t lc = 0; lc < bs; ++lc) {
                    int64_t c = bc * bs + lc;
                    if (c >= mat->cols) continue;
                    std::complex<double> v = ell_vals[static_cast<size_t>(r * ec + bc_slot * bs + lc)];
                    if (v != std::complex<double>(0.0, 0.0)) {
                        out.col_ind.push_back(c);
                        out.vals.push_back(v);
                    }
                }
            }
        }
        out.row_ptr[static_cast<size_t>(mat->rows)] = static_cast<int64_t>(out.col_ind.size());
        return true;
    }

    return false;
}

std::complex<double> maybe_conj(std::complex<double> v, cusparseOperation_t op) {
    return (op == CUSPARSE_OPERATION_CONJUGATE_TRANSPOSE) ? std::conj(v) : v;
}

// Host exact SpMV reference / fallback
void host_csr_spmv(
    const HostCsr& A, cusparseOperation_t opA,
    std::complex<double> alpha, const std::vector<std::complex<double>>& x,
    std::complex<double> beta, std::vector<std::complex<double>>& y)
{
    const bool tr = (opA != CUSPARSE_OPERATION_NON_TRANSPOSE);
    for (auto& yi : y) {
        yi = (beta == std::complex<double>(0.0, 0.0)) ? std::complex<double>(0.0, 0.0) : beta * yi;
    }
    if (alpha == std::complex<double>(0.0, 0.0)) return;
    for (int64_t r = 0; r < A.rows; ++r) {
        for (int64_t k = A.row_ptr[static_cast<size_t>(r)]; k < A.row_ptr[static_cast<size_t>(r) + 1]; ++k) {
            int64_t c = A.col_ind[static_cast<size_t>(k)];
            std::complex<double> a = alpha * maybe_conj(A.vals[static_cast<size_t>(k)], opA);
            if (!tr) {
                if (c >= 0 && c < static_cast<int64_t>(x.size()) && r < static_cast<int64_t>(y.size()))
                    y[static_cast<size_t>(r)] += a * x[static_cast<size_t>(c)];
            } else {
                if (r < static_cast<int64_t>(x.size()) && c >= 0 && c < static_cast<int64_t>(y.size()))
                    y[static_cast<size_t>(c)] += a * x[static_cast<size_t>(r)];
            }
        }
    }
}

// Helper: index dense matrix (row, col) respecting order & ld
inline size_t dn_idx(int64_t r, int64_t c, int64_t ld, cusparseOrder_t order) {
    return (order == CUSPARSE_ORDER_ROW)
        ? static_cast<size_t>(r * ld + c)
        : static_cast<size_t>(c * ld + r);
}

// Host exact SpMM reference / fallback
void host_csr_spmm(
    const HostCsr& A, cusparseOperation_t opA,
    cusparseOperation_t opB,
    std::complex<double> alpha,
    const std::vector<std::complex<double>>& B, int64_t ldb, cusparseOrder_t orderB,
    std::complex<double> beta,
    std::vector<std::complex<double>>& C, int64_t ldc, cusparseOrder_t orderC,
    int64_t c_rows, int64_t c_cols)
{
    for (int64_t i = 0; i < c_rows; ++i) {
        for (int64_t j = 0; j < c_cols; ++j) {
            auto& cv = C[dn_idx(i, j, ldc, orderC)];
            cv = (beta == std::complex<double>(0.0, 0.0)) ? std::complex<double>(0.0, 0.0) : beta * cv;
        }
    }
    if (alpha == std::complex<double>(0.0, 0.0)) return;
    const bool trA = (opA != CUSPARSE_OPERATION_NON_TRANSPOSE);
    const bool trB = (opB != CUSPARSE_OPERATION_NON_TRANSPOSE);
    for (int64_t r = 0; r < A.rows; ++r) {
        for (int64_t k = A.row_ptr[static_cast<size_t>(r)]; k < A.row_ptr[static_cast<size_t>(r) + 1]; ++k) {
            int64_t c = A.col_ind[static_cast<size_t>(k)];
            int64_t out_r = trA ? c : r;
            int64_t inner = trA ? r : c;
            if (out_r < 0 || out_r >= c_rows) continue;
            std::complex<double> a = alpha * maybe_conj(A.vals[static_cast<size_t>(k)], opA);
            for (int64_t j = 0; j < c_cols; ++j) {
                std::complex<double> b = trB
                    ? maybe_conj(B[dn_idx(j, inner, ldb, orderB)], opB)
                    : B[dn_idx(inner, j, ldb, orderB)];
                C[dn_idx(out_r, j, ldc, orderC)] += a * b;
            }
        }
    }
}

// Host exact triangular solve for a single RHS vector: op(T) * y = alpha * x
bool host_csr_trsv(
    const HostCsr& A, cusparseOperation_t opA,
    cusparseFillMode_t fill, cusparseDiagType_t diag,
    std::complex<double> alpha,
    const std::vector<std::complex<double>>& x,
    std::vector<std::complex<double>>& y)
{
    const int64_t n = A.rows;
    if (n != A.cols || static_cast<int64_t>(x.size()) < n) return false;
    y.assign(static_cast<size_t>(n), {0.0, 0.0});

    // Build filtered triangular CSR for op(A)
    const bool tr = (opA != CUSPARSE_OPERATION_NON_TRANSPOSE);
    const bool upper_eff = tr ? (fill == CUSPARSE_FILL_MODE_LOWER) : (fill == CUSPARSE_FILL_MODE_UPPER);
    std::vector<std::vector<std::pair<int64_t, std::complex<double>>>> rows(static_cast<size_t>(n));
    for (int64_t r = 0; r < n; ++r) {
        for (int64_t k = A.row_ptr[static_cast<size_t>(r)]; k < A.row_ptr[static_cast<size_t>(r) + 1]; ++k) {
            int64_t c = A.col_ind[static_cast<size_t>(k)];
            bool keep = (fill == CUSPARSE_FILL_MODE_LOWER) ? (c <= r) : (c >= r);
            if (!keep) continue;
            if (diag == CUSPARSE_DIAG_TYPE_UNIT && r == c) continue;
            std::complex<double> v = maybe_conj(A.vals[static_cast<size_t>(k)], opA);
            if (!tr) rows[static_cast<size_t>(r)].emplace_back(c, v);
            else rows[static_cast<size_t>(c)].emplace_back(r, v);
        }
    }

    if (!upper_eff) {
        // Forward substitution
        for (int64_t i = 0; i < n; ++i) {
            std::complex<double> sum = alpha * x[static_cast<size_t>(i)];
            std::complex<double> d = (diag == CUSPARSE_DIAG_TYPE_UNIT) ? std::complex<double>(1.0, 0.0) : std::complex<double>(0.0, 0.0);
            for (const auto& [c, v] : rows[static_cast<size_t>(i)]) {
                if (c < i) sum -= v * y[static_cast<size_t>(c)];
                else if (c == i && diag == CUSPARSE_DIAG_TYPE_NON_UNIT) d += v;
            }
            if (diag == CUSPARSE_DIAG_TYPE_NON_UNIT) {
                if (std::abs(d) == 0.0) return false;
                y[static_cast<size_t>(i)] = sum / d;
            } else {
                y[static_cast<size_t>(i)] = sum;
            }
        }
    } else {
        // Backward substitution
        for (int64_t i = n; i-- > 0;) {
            std::complex<double> sum = alpha * x[static_cast<size_t>(i)];
            std::complex<double> d = (diag == CUSPARSE_DIAG_TYPE_UNIT) ? std::complex<double>(1.0, 0.0) : std::complex<double>(0.0, 0.0);
            for (const auto& [c, v] : rows[static_cast<size_t>(i)]) {
                if (c > i) sum -= v * y[static_cast<size_t>(c)];
                else if (c == i && diag == CUSPARSE_DIAG_TYPE_NON_UNIT) d += v;
            }
            if (diag == CUSPARSE_DIAG_TYPE_NON_UNIT) {
                if (std::abs(d) == 0.0) return false;
                y[static_cast<size_t>(i)] = sum / d;
            } else {
                y[static_cast<size_t>(i)] = sum;
            }
        }
    }
    return true;
}

// Helper: bind CSR/CSC/COO matrix data to a oneAPI MKL sparse handle (returns false on unsupported combo)
template <typename IntT, typename FpT>
bool bind_mkl_spmat_typed(
    sycl::queue& q, oneapi::mkl::sparse::matrix_handle_t mh,
    const cusparseSpMatDescr* mat)
{
    auto base = to_mkl_base(mat->index_base);
    if (mat->format == CUSPARSE_FORMAT_CSR) {
        oneapi::mkl::sparse::set_csr_data(
            q, mh, mat->rows, mat->cols, mat->nnz, base,
            static_cast<IntT*>(mat->ptr1),
            static_cast<IntT*>(mat->ptr2),
            static_cast<FpT*>(mat->values));
        return true;
    }
    if (mat->format == CUSPARSE_FORMAT_CSC) {
        oneapi::mkl::sparse::set_csc_data(
            q, mh, mat->rows, mat->cols, mat->nnz, base,
            static_cast<IntT*>(mat->ptr1),
            static_cast<IntT*>(mat->ptr2),
            static_cast<FpT*>(mat->values));
        return true;
    }
    if (mat->format == CUSPARSE_FORMAT_COO) {
        oneapi::mkl::sparse::set_coo_data(
            q, mh, mat->rows, mat->cols, mat->nnz, base,
            static_cast<IntT*>(mat->ptr1),
            static_cast<IntT*>(mat->ptr2),
            static_cast<FpT*>(mat->values));
        return true;
    }
    return false;
}

template <typename FpT>
bool can_use_mkl_gpu_spmat(const cusparseSpMatDescr* mat) {
    if (!mat) return false;
    if (mat->batch_count != 1) return false;
    if (mat->format != CUSPARSE_FORMAT_CSR && mat->format != CUSPARSE_FORMAT_CSC && mat->format != CUSPARSE_FORMAT_COO) return false;
    if (mat->row_idx_type != mat->col_idx_type) return false;
    if (mat->row_idx_type != CUSPARSE_INDEX_32I && mat->row_idx_type != CUSPARSE_INDEX_64I) return false;
    if (!is_usm_ptr(mat->ptr1)) return false;
    if (mat->nnz > 0 && (!is_usm_ptr(mat->ptr2) || !is_usm_ptr(mat->values))) return false;
    if constexpr (std::is_same_v<FpT, float>) {
        return mat->value_type == CUDA_R_32F;
    } else if constexpr (std::is_same_v<FpT, std::complex<float>>) {
        return mat->value_type == CUDA_C_32F;
    }
    return false;
}

template <typename FpT>
bool bind_mkl_spmat(sycl::queue& q, oneapi::mkl::sparse::matrix_handle_t mh, const cusparseSpMatDescr* mat) {
    if (mat->row_idx_type == CUSPARSE_INDEX_32I) {
        return bind_mkl_spmat_typed<std::int32_t, FpT>(q, mh, mat);
    }
    if (mat->row_idx_type == CUSPARSE_INDEX_64I) {
        return bind_mkl_spmat_typed<std::int64_t, FpT>(q, mh, mat);
    }
    return false;
}

template <typename FpT>
bool try_mkl_gpu_spmv(
    sycl::queue& q, cusparseOperation_t opA,
    FpT alpha, const cusparseSpMatDescr* matA,
    const FpT* x, FpT beta, FpT* y)
{
    if (!can_use_mkl_gpu_spmat<FpT>(matA)) return false;
    if (!is_usm_ptr(x) || !is_usm_ptr(y)) return false;
    oneapi::mkl::sparse::matrix_handle_t mh = nullptr;
    try {
        oneapi::mkl::sparse::init_matrix_handle(&mh);
        if (!bind_mkl_spmat<FpT>(q, mh, matA)) {
            oneapi::mkl::sparse::release_matrix_handle(q, &mh).wait();
            return false;
        }
        auto ev = oneapi::mkl::sparse::gemv(q, to_mkl_trans(opA), alpha, mh, x, beta, y);
        oneapi::mkl::sparse::release_matrix_handle(q, &mh, {ev});
        return true;
    } catch (...) {
        if (mh) {
            try { oneapi::mkl::sparse::release_matrix_handle(q, &mh).wait(); } catch (...) {}
        }
        return false;
    }
}

template <typename FpT>
bool try_mkl_gpu_spmm(
    sycl::queue& q, cusparseOperation_t opA, cusparseOperation_t opB,
    FpT alpha, const cusparseSpMatDescr* matA,
    const cusparseDnMatDescr* matB, FpT beta, cusparseDnMatDescr* matC)
{
    if (!can_use_mkl_gpu_spmat<FpT>(matA)) return false;
    if (matB->order != matC->order) return false;
    if (matB->batch_count != 1 || matC->batch_count != 1) return false;
    if (!is_usm_ptr(matB->values) || !is_usm_ptr(matC->values)) return false;
    oneapi::mkl::sparse::matrix_handle_t mh = nullptr;
    try {
        oneapi::mkl::sparse::init_matrix_handle(&mh);
        if (!bind_mkl_spmat<FpT>(q, mh, matA)) {
            oneapi::mkl::sparse::release_matrix_handle(q, &mh).wait();
            return false;
        }
        auto ev = oneapi::mkl::sparse::gemm(
            q, to_mkl_layout(matC->order),
            to_mkl_trans(opA), to_mkl_trans(opB),
            alpha, mh,
            static_cast<const FpT*>(matB->values),
            matC->cols, matB->ld,
            beta,
            static_cast<FpT*>(matC->values),
            matC->ld);
        oneapi::mkl::sparse::release_matrix_handle(q, &mh, {ev});
        return true;
    } catch (...) {
        if (mh) {
            try { oneapi::mkl::sparse::release_matrix_handle(q, &mh).wait(); } catch (...) {}
        }
        return false;
    }
}

template <typename FpT>
bool try_mkl_gpu_trsv(
    sycl::queue& q, cusparseOperation_t opA,
    FpT alpha, const cusparseSpMatDescr* matA,
    const FpT* x, FpT* y)
{
    if (!can_use_mkl_gpu_spmat<FpT>(matA)) return false;
    if (matA->format != CUSPARSE_FORMAT_CSR) return false;
    if (!is_usm_ptr(x) || !is_usm_ptr(y)) return false;
    oneapi::mkl::sparse::matrix_handle_t mh = nullptr;
    try {
        oneapi::mkl::sparse::init_matrix_handle(&mh);
        if (!bind_mkl_spmat<FpT>(q, mh, matA)) {
            oneapi::mkl::sparse::release_matrix_handle(q, &mh).wait();
            return false;
        }
        auto ev = oneapi::mkl::sparse::trsv(
            q, to_mkl_uplo(matA->fill_mode), to_mkl_trans(opA),
            to_mkl_diag(matA->diag_type), alpha, mh, x, y);
        oneapi::mkl::sparse::release_matrix_handle(q, &mh, {ev});
        return true;
    } catch (...) {
        if (mh) {
            try { oneapi::mkl::sparse::release_matrix_handle(q, &mh).wait(); } catch (...) {}
        }
        return false;
    }
}

template <typename FpT>
bool try_mkl_gpu_trsm(
    sycl::queue& q, cusparseOperation_t opA, cusparseOperation_t opB,
    FpT alpha, const cusparseSpMatDescr* matA,
    const cusparseDnMatDescr* matB, cusparseDnMatDescr* matC)
{
    if (!can_use_mkl_gpu_spmat<FpT>(matA)) return false;
    if (matA->format != CUSPARSE_FORMAT_CSR) return false;
    if (matB->order != matC->order) return false;
    if (matB->batch_count != 1 || matC->batch_count != 1) return false;
    if (!is_usm_ptr(matB->values) || !is_usm_ptr(matC->values)) return false;
    oneapi::mkl::sparse::matrix_handle_t mh = nullptr;
    try {
        oneapi::mkl::sparse::init_matrix_handle(&mh);
        if (!bind_mkl_spmat<FpT>(q, mh, matA)) {
            oneapi::mkl::sparse::release_matrix_handle(q, &mh).wait();
            return false;
        }
        auto ev = oneapi::mkl::sparse::trsm(
            q, to_mkl_layout(matC->order),
            to_mkl_trans(opA), to_mkl_trans(opB),
            to_mkl_uplo(matA->fill_mode), to_mkl_diag(matA->diag_type),
            alpha, mh,
            static_cast<const FpT*>(matB->values),
            matC->cols, matB->ld,
            static_cast<FpT*>(matC->values),
            matC->ld);
        oneapi::mkl::sparse::release_matrix_handle(q, &mh, {ev});
        return true;
    } catch (...) {
        if (mh) {
            try { oneapi::mkl::sparse::release_matrix_handle(q, &mh).wait(); } catch (...) {}
        }
        return false;
    }
}

// Generic host CSR GEAM2: C = alpha * A + beta * B
cusparseStatus_t host_csrgeam2_nnz(
    sycl::queue& q, int m, int n,
    cusparseIndexBase_t baseA, int nnzA, const int* rowPtrA, const int* colIndA,
    cusparseIndexBase_t baseB, int nnzB, const int* rowPtrB, const int* colIndB,
    cusparseIndexBase_t baseC, int* rowPtrC, int* nnzTotalDevHostPtr,
    cusparsePointerMode_t ptr_mode)
{
    if (m < 0 || n < 0 || !rowPtrA || !rowPtrB || !rowPtrC || !nnzTotalDevHostPtr)
        return CUSPARSE_STATUS_INVALID_VALUE;
    const int bA = (baseA == CUSPARSE_INDEX_BASE_ONE) ? 1 : 0;
    const int bB = (baseB == CUSPARSE_INDEX_BASE_ONE) ? 1 : 0;
    const int bC = (baseC == CUSPARSE_INDEX_BASE_ONE) ? 1 : 0;
    std::vector<int> rA, cA, rB, cB;
    read_array(q, rowPtrA, static_cast<size_t>(m) + 1, rA);
    read_array(q, colIndA, static_cast<size_t>(nnzA), cA);
    read_array(q, rowPtrB, static_cast<size_t>(m) + 1, rB);
    read_array(q, colIndB, static_cast<size_t>(nnzB), cB);

    std::vector<int> rC(static_cast<size_t>(m) + 1, bC);
    int total = 0;
    for (int i = 0; i < m; ++i) {
        std::vector<int> cols;
        for (int k = rA[static_cast<size_t>(i)] - bA; k < rA[static_cast<size_t>(i) + 1] - bA; ++k)
            cols.push_back(cA[static_cast<size_t>(k)] - bA);
        for (int k = rB[static_cast<size_t>(i)] - bB; k < rB[static_cast<size_t>(i) + 1] - bB; ++k)
            cols.push_back(cB[static_cast<size_t>(k)] - bB);
        std::sort(cols.begin(), cols.end());
        cols.erase(std::unique(cols.begin(), cols.end()), cols.end());
        total += static_cast<int>(cols.size());
        rC[static_cast<size_t>(i) + 1] = total + bC;
    }
    write_array(q, rowPtrC, rC.data(), rC.size());
    if (ptr_mode == CUSPARSE_POINTER_MODE_DEVICE || is_device_ptr(nnzTotalDevHostPtr)) {
        q.memcpy(nnzTotalDevHostPtr, &total, sizeof(int)).wait();
    } else {
        *nnzTotalDevHostPtr = total;
    }
    return CUSPARSE_STATUS_SUCCESS;
}

template <typename T>
std::complex<double> to_cd(T v) { return {static_cast<double>(v), 0.0}; }
template <>
std::complex<double> to_cd<cuComplex>(cuComplex v) { return {static_cast<double>(v.x), static_cast<double>(v.y)}; }
template <>
std::complex<double> to_cd<cuDoubleComplex>(cuDoubleComplex v) { return {v.x, v.y}; }

template <typename T>
T from_cd(std::complex<double> v) { return static_cast<T>(v.real()); }
template <>
cuComplex from_cd<cuComplex>(std::complex<double> v) { return {static_cast<float>(v.real()), static_cast<float>(v.imag())}; }
template <>
cuDoubleComplex from_cd<cuDoubleComplex>(std::complex<double> v) { return {v.real(), v.imag()}; }

template <typename T>
cusparseStatus_t host_csrgeam2_exec(
    cusparseHandle_t handle, int m, int n,
    const T* alpha_p, cusparseMatDescr_t descrA, int nnzA, const T* valA_p, const int* rowPtrA_p, const int* colIndA_p,
    const T* beta_p, cusparseMatDescr_t descrB, int nnzB, const T* valB_p, const int* rowPtrB_p, const int* colIndB_p,
    cusparseMatDescr_t descrC, T* valC_p, const int* rowPtrC_p, int* colIndC_p)
{
    if (!handle || !descrA || !descrB || !descrC || !alpha_p || !beta_p ||
        !rowPtrA_p || !rowPtrB_p || !rowPtrC_p)
        return CUSPARSE_STATUS_INVALID_VALUE;
    auto* q = get_queue(handle);
    if (!q) return CUSPARSE_STATUS_NOT_INITIALIZED;
    const auto alpha = to_cd(read_scalar_ptr(*q, alpha_p, handle->pointer_mode));
    const auto beta = to_cd(read_scalar_ptr(*q, beta_p, handle->pointer_mode));
    const int bA = (descrA->index_base == CUSPARSE_INDEX_BASE_ONE) ? 1 : 0;
    const int bB = (descrB->index_base == CUSPARSE_INDEX_BASE_ONE) ? 1 : 0;
    const int bC = (descrC->index_base == CUSPARSE_INDEX_BASE_ONE) ? 1 : 0;
    std::vector<int> rA, cA, rB, cB, rC;
    std::vector<T> vA, vB;
    read_array(*q, rowPtrA_p, static_cast<size_t>(m) + 1, rA);
    read_array(*q, colIndA_p, static_cast<size_t>(nnzA), cA);
    read_array(*q, valA_p, static_cast<size_t>(nnzA), vA);
    read_array(*q, rowPtrB_p, static_cast<size_t>(m) + 1, rB);
    read_array(*q, colIndB_p, static_cast<size_t>(nnzB), cB);
    read_array(*q, valB_p, static_cast<size_t>(nnzB), vB);
    read_array(*q, rowPtrC_p, static_cast<size_t>(m) + 1, rC);
    const size_t nnzC = (m > 0) ? static_cast<size_t>(rC[static_cast<size_t>(m)] - bC) : 0;
    std::vector<int> cC(nnzC, 0);
    std::vector<T> vC(nnzC, T{});
    size_t out_pos = 0;
    for (int i = 0; i < m; ++i) {
        std::map<int, std::complex<double>> acc;
        for (int k = rA[static_cast<size_t>(i)] - bA; k < rA[static_cast<size_t>(i) + 1] - bA; ++k)
            acc[cA[static_cast<size_t>(k)] - bA] += alpha * to_cd(vA[static_cast<size_t>(k)]);
        for (int k = rB[static_cast<size_t>(i)] - bB; k < rB[static_cast<size_t>(i) + 1] - bB; ++k)
            acc[cB[static_cast<size_t>(k)] - bB] += beta * to_cd(vB[static_cast<size_t>(k)]);
        for (const auto& [col, val] : acc) {
            if (out_pos < nnzC) {
                cC[out_pos] = col + bC;
                vC[out_pos] = from_cd<T>(val);
                out_pos++;
            }
        }
    }
    if (colIndC_p && !cC.empty()) write_array(*q, colIndC_p, cC.data(), cC.size());
    if (valC_p && !vC.empty()) write_array(*q, valC_p, vC.data(), vC.size());
    return CUSPARSE_STATUS_SUCCESS;
}

// Legacy BSR -> HostCsr expansion helper
template <typename T>
HostCsr expand_bsr_to_csr(
    sycl::queue& q, cusparseDirection_t dirA, int mb, int nb, int nnzb, int blockDim,
    cusparseIndexBase_t base, const T* val, const int* rowPtr, const int* colInd)
{
    HostCsr out;
    out.rows = static_cast<int64_t>(mb) * blockDim;
    out.cols = static_cast<int64_t>(nb) * blockDim;
    out.row_ptr.assign(static_cast<size_t>(out.rows) + 1, 0);
    if (mb <= 0 || blockDim <= 0) return out;
    const int b = (base == CUSPARSE_INDEX_BASE_ONE) ? 1 : 0;
    std::vector<int> rp, ci;
    std::vector<T> vv;
    read_array(q, rowPtr, static_cast<size_t>(mb) + 1, rp);
    read_array(q, colInd, static_cast<size_t>(nnzb), ci);
    read_array(q, val, static_cast<size_t>(nnzb) * blockDim * blockDim, vv);
    const size_t bs2 = static_cast<size_t>(blockDim) * blockDim;
    for (int br = 0; br < mb; ++br) {
        const int k0 = rp[static_cast<size_t>(br)] - b;
        const int k1 = rp[static_cast<size_t>(br) + 1] - b;
        for (int lr = 0; lr < blockDim; ++lr) {
            const int64_t r = static_cast<int64_t>(br) * blockDim + lr;
            out.row_ptr[static_cast<size_t>(r)] = static_cast<int64_t>(out.col_ind.size());
            for (int k = k0; k < k1; ++k) {
                const int bc = ci[static_cast<size_t>(k)] - b;
                for (int lc = 0; lc < blockDim; ++lc) {
                    const size_t boff = (dirA == CUSPARSE_DIRECTION_ROW)
                        ? static_cast<size_t>(lr * blockDim + lc)
                        : static_cast<size_t>(lc * blockDim + lr);
                    out.col_ind.push_back(static_cast<int64_t>(bc) * blockDim + lc);
                    out.vals.push_back(to_cd(vv[static_cast<size_t>(k) * bs2 + boff]));
                }
            }
        }
    }
    out.row_ptr[static_cast<size_t>(out.rows)] = static_cast<int64_t>(out.col_ind.size());
    return out;
}

template <typename T>
cusparseStatus_t impl_bsrmv(
    cusparseHandle_t handle, cusparseDirection_t dirA, cusparseOperation_t transA,
    int mb, int nb, int nnzb, const T* alpha_p, const cusparseMatDescr_t descrA,
    const T* bsrValA, const int* bsrRowPtrA, const int* bsrColIndA, int blockDim,
    const T* x_p, const T* beta_p, T* y_p)
{
    if (!handle || !descrA || !alpha_p || !beta_p || !x_p || !y_p || blockDim <= 0)
        return CUSPARSE_STATUS_INVALID_VALUE;
    auto* q = get_queue(handle);
    if (!q) return CUSPARSE_STATUS_NOT_INITIALIZED;
    HostCsr A = expand_bsr_to_csr(*q, dirA, mb, nb, nnzb, blockDim, descrA->index_base, bsrValA, bsrRowPtrA, bsrColIndA);
    const size_t xlen = (transA == CUSPARSE_OPERATION_NON_TRANSPOSE) ? static_cast<size_t>(A.cols) : static_cast<size_t>(A.rows);
    const size_t ylen = (transA == CUSPARSE_OPERATION_NON_TRANSPOSE) ? static_cast<size_t>(A.rows) : static_cast<size_t>(A.cols);
    std::vector<T> x_raw, y_raw;
    read_array(*q, x_p, xlen, x_raw);
    read_array(*q, y_p, ylen, y_raw);
    std::vector<std::complex<double>> x(xlen), y(ylen);
    for (size_t i = 0; i < xlen; ++i) x[i] = to_cd(x_raw[i]);
    for (size_t i = 0; i < ylen; ++i) y[i] = to_cd(y_raw[i]);
    auto alpha = to_cd(read_scalar_ptr(*q, alpha_p, handle->pointer_mode));
    auto beta = to_cd(read_scalar_ptr(*q, beta_p, handle->pointer_mode));
    host_csr_spmv(A, transA, alpha, x, beta, y);
    for (size_t i = 0; i < ylen; ++i) y_raw[i] = from_cd<T>(y[i]);
    write_array(*q, y_p, y_raw.data(), ylen);
    return CUSPARSE_STATUS_SUCCESS;
}

template <typename T>
cusparseStatus_t impl_bsrmm(
    cusparseHandle_t handle, cusparseDirection_t dirA, cusparseOperation_t transA, cusparseOperation_t transB,
    int mb, int n, int kb, int nnzb, const T* alpha_p, const cusparseMatDescr_t descrA,
    const T* bsrValA, const int* bsrRowPtrA, const int* bsrColIndA, int blockDim,
    const T* B_p, int ldb, const T* beta_p, T* C_p, int ldc)
{
    if (!handle || !descrA || !alpha_p || !beta_p || !B_p || !C_p || blockDim <= 0)
        return CUSPARSE_STATUS_INVALID_VALUE;
    auto* q = get_queue(handle);
    if (!q) return CUSPARSE_STATUS_NOT_INITIALIZED;
    HostCsr A = expand_bsr_to_csr(*q, dirA, mb, kb, nnzb, blockDim, descrA->index_base, bsrValA, bsrRowPtrA, bsrColIndA);
    const int64_t m = (transA == CUSPARSE_OPERATION_NON_TRANSPOSE) ? A.rows : A.cols;
    const int64_t k = (transA == CUSPARSE_OPERATION_NON_TRANSPOSE) ? A.cols : A.rows;
    const size_t b_cols = (transB == CUSPARSE_OPERATION_NON_TRANSPOSE) ? static_cast<size_t>(n) : static_cast<size_t>(k);
    const size_t b_sz = static_cast<size_t>(ldb) * b_cols;
    const size_t c_sz = static_cast<size_t>(ldc) * static_cast<size_t>(n);
    std::vector<T> B_raw, C_raw;
    read_array(*q, B_p, b_sz, B_raw);
    read_array(*q, C_p, c_sz, C_raw);
    std::vector<std::complex<double>> B(b_sz), C(c_sz);
    for (size_t i = 0; i < b_sz; ++i) B[i] = to_cd(B_raw[i]);
    for (size_t i = 0; i < c_sz; ++i) C[i] = to_cd(C_raw[i]);
    auto alpha = to_cd(read_scalar_ptr(*q, alpha_p, handle->pointer_mode));
    auto beta = to_cd(read_scalar_ptr(*q, beta_p, handle->pointer_mode));
    host_csr_spmm(A, transA, transB, alpha, B, ldb, CUSPARSE_ORDER_COL, beta, C, ldc, CUSPARSE_ORDER_COL, m, n);
    for (size_t i = 0; i < c_sz; ++i) C_raw[i] = from_cd<T>(C[i]);
    write_array(*q, C_p, C_raw.data(), c_sz);
    return CUSPARSE_STATUS_SUCCESS;
}

template <typename T>
cusparseStatus_t impl_bsrsv2_solve(
    cusparseHandle_t handle, cusparseDirection_t dirA, cusparseOperation_t transA,
    int mb, int nnzb, const T* alpha_p, const cusparseMatDescr_t descrA,
    const T* bsrValA, const int* bsrRowPtrA, const int* bsrColIndA, int blockDim,
    bsrsv2Info_t info, const T* f_p, T* x_p)
{
    if (!handle || !descrA || !alpha_p || !f_p || !x_p || blockDim <= 0)
        return CUSPARSE_STATUS_INVALID_VALUE;
    auto* q = get_queue(handle);
    if (!q) return CUSPARSE_STATUS_NOT_INITIALIZED;
    HostCsr A = expand_bsr_to_csr(*q, dirA, mb, mb, nnzb, blockDim, descrA->index_base, bsrValA, bsrRowPtrA, bsrColIndA);
    const size_t n = static_cast<size_t>(A.rows);
    std::vector<T> f_raw, x_raw(n);
    read_array(*q, f_p, n, f_raw);
    std::vector<std::complex<double>> f(n), x(n);
    for (size_t i = 0; i < n; ++i) f[i] = to_cd(f_raw[i]);
    auto alpha = to_cd(read_scalar_ptr(*q, alpha_p, handle->pointer_mode));
    bool ok = host_csr_trsv(A, transA, descrA->fill_mode, descrA->diag_type, alpha, f, x);
    if (!ok) {
        if (info) info->zero_pivot = 0;
        return CUSPARSE_STATUS_ZERO_PIVOT;
    }
    if (info) info->zero_pivot = -1;
    for (size_t i = 0; i < n; ++i) x_raw[i] = from_cd<T>(x[i]);
    write_array(*q, x_p, x_raw.data(), n);
    return CUSPARSE_STATUS_SUCCESS;
}

template <typename T>
cusparseStatus_t impl_bsrsm2_solve(
    cusparseHandle_t handle, cusparseDirection_t dirA, cusparseOperation_t transA, cusparseOperation_t transX,
    int mb, int nrhs, int nnzb, const T* alpha_p, const cusparseMatDescr_t descrA,
    const T* bsrValA, const int* bsrRowPtrA, const int* bsrColIndA, int blockDim,
    bsrsm2Info_t info, const T* B_p, int ldb, T* X_p, int ldx)
{
    if (!handle || !descrA || !alpha_p || !B_p || !X_p || blockDim <= 0)
        return CUSPARSE_STATUS_INVALID_VALUE;
    auto* q = get_queue(handle);
    if (!q) return CUSPARSE_STATUS_NOT_INITIALIZED;
    HostCsr A = expand_bsr_to_csr(*q, dirA, mb, mb, nnzb, blockDim, descrA->index_base, bsrValA, bsrRowPtrA, bsrColIndA);
    const int64_t n = A.rows;
    const size_t b_cols = (transX == CUSPARSE_OPERATION_NON_TRANSPOSE) ? static_cast<size_t>(nrhs) : static_cast<size_t>(n);
    std::vector<T> B_raw, X_raw;
    read_array(*q, B_p, static_cast<size_t>(ldb) * b_cols, B_raw);
    read_array(*q, X_p, static_cast<size_t>(ldx) * static_cast<size_t>(nrhs), X_raw);
    auto alpha = to_cd(read_scalar_ptr(*q, alpha_p, handle->pointer_mode));
    std::vector<std::complex<double>> rhs(static_cast<size_t>(n)), sol(static_cast<size_t>(n));
    for (int j = 0; j < nrhs; ++j) {
        for (int64_t i = 0; i < n; ++i) {
            rhs[static_cast<size_t>(i)] = (transX == CUSPARSE_OPERATION_NON_TRANSPOSE)
                ? to_cd(B_raw[static_cast<size_t>(j) * ldb + i])
                : maybe_conj(to_cd(B_raw[static_cast<size_t>(i) * ldb + j]), transX);
        }
        if (!host_csr_trsv(A, transA, descrA->fill_mode, descrA->diag_type, alpha, rhs, sol)) {
            if (info) info->zero_pivot = 0;
            return CUSPARSE_STATUS_ZERO_PIVOT;
        }
        for (int64_t i = 0; i < n; ++i) {
            X_raw[static_cast<size_t>(j) * ldx + i] = from_cd<T>(sol[static_cast<size_t>(i)]);
        }
    }
    if (info) info->zero_pivot = -1;
    write_array(*q, X_p, X_raw.data(), X_raw.size());
    return CUSPARSE_STATUS_SUCCESS;
}

struct cusparseSpVecCompat {
    int64_t size = 0;
    int64_t nnz = 0;
    void* indices = nullptr;
    void* values = nullptr;
    int idx_type = CUSPARSE_INDEX_32I;
    int idx_base = CUSPARSE_INDEX_BASE_ZERO;
    int value_type = CUDA_R_32F;
};

template <typename T> void put_val(void* dst, T v) { if (dst) *static_cast<T*>(dst) = v; }

} // namespace

// =========================================================================
// Exported C API (cuSPARSE 12.x)
// =========================================================================

extern "C" {

// --- Context / Stream / Version / Error / PointerMode ---

cusparseStatus_t cusparseCreate(cusparseHandle_t* handle) {
    a770_cu_uvm_compat::ensure_cupy_runtime_uvm_compat();
    if (!handle) return CUSPARSE_STATUS_INVALID_VALUE;
    if (a770_init() != 0) return CUSPARSE_STATUS_NOT_INITIALIZED;
    *handle = new (std::nothrow) cusparseContext();
    if (!*handle) return CUSPARSE_STATUS_ALLOC_FAILED;
    A770_TRACE("cusparseCreate -> %p", *handle);
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseDestroy(cusparseHandle_t handle) {
    if (!handle) return CUSPARSE_STATUS_INVALID_VALUE;
    delete handle;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseSetStream(cusparseHandle_t handle, cudaStream_t streamId) {
    if (!handle) return CUSPARSE_STATUS_INVALID_VALUE;
    handle->stream = streamId;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseGetStream(cusparseHandle_t handle, cudaStream_t* streamId) {
    if (!handle || !streamId) return CUSPARSE_STATUS_INVALID_VALUE;
    *streamId = handle->stream;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseGetVersion(cusparseHandle_t handle, int* version) {
    (void)handle;
    if (!version) return CUSPARSE_STATUS_INVALID_VALUE;
    *version = kCusparseVersion;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseGetProperty(libraryPropertyType type, int* value) {
    if (!value) return CUSPARSE_STATUS_INVALID_VALUE;
    switch (type) {
        case A770_MAJOR_VERSION: *value = kCusparseMajor; return CUSPARSE_STATUS_SUCCESS;
        case A770_MINOR_VERSION: *value = kCusparseMinor; return CUSPARSE_STATUS_SUCCESS;
        case A770_PATCH_LEVEL:   *value = kCusparsePatch; return CUSPARSE_STATUS_SUCCESS;
        default: return CUSPARSE_STATUS_INVALID_VALUE;
    }
}

const char* cusparseGetErrorName(cusparseStatus_t status) {
    switch (status) {
        case CUSPARSE_STATUS_SUCCESS:                   return "CUSPARSE_STATUS_SUCCESS";
        case CUSPARSE_STATUS_NOT_INITIALIZED:           return "CUSPARSE_STATUS_NOT_INITIALIZED";
        case CUSPARSE_STATUS_ALLOC_FAILED:              return "CUSPARSE_STATUS_ALLOC_FAILED";
        case CUSPARSE_STATUS_INVALID_VALUE:             return "CUSPARSE_STATUS_INVALID_VALUE";
        case CUSPARSE_STATUS_ARCH_MISMATCH:             return "CUSPARSE_STATUS_ARCH_MISMATCH";
        case CUSPARSE_STATUS_MAPPING_ERROR:             return "CUSPARSE_STATUS_MAPPING_ERROR";
        case CUSPARSE_STATUS_EXECUTION_FAILED:          return "CUSPARSE_STATUS_EXECUTION_FAILED";
        case CUSPARSE_STATUS_INTERNAL_ERROR:            return "CUSPARSE_STATUS_INTERNAL_ERROR";
        case CUSPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED: return "CUSPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED";
        case CUSPARSE_STATUS_ZERO_PIVOT:                return "CUSPARSE_STATUS_ZERO_PIVOT";
        case CUSPARSE_STATUS_NOT_SUPPORTED:             return "CUSPARSE_STATUS_NOT_SUPPORTED";
        case CUSPARSE_STATUS_INSUFFICIENT_RESOURCES:    return "CUSPARSE_STATUS_INSUFFICIENT_RESOURCES";
        default:                                        return "CUSPARSE_STATUS_UNKNOWN";
    }
}

const char* cusparseGetErrorString(cusparseStatus_t status) {
    return cusparseGetErrorName(status);
}

cusparseStatus_t cusparseSetPointerMode(cusparseHandle_t handle, cusparsePointerMode_t mode) {
    if (!handle) return CUSPARSE_STATUS_INVALID_VALUE;
    handle->pointer_mode = mode;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseGetPointerMode(cusparseHandle_t handle, cusparsePointerMode_t* mode) {
    if (!handle || !mode) return CUSPARSE_STATUS_INVALID_VALUE;
    *mode = handle->pointer_mode;
    return CUSPARSE_STATUS_SUCCESS;
}

// --- Legacy Matrix Descriptor ---

cusparseStatus_t cusparseCreateMatDescr(cusparseMatDescr_t* descrA) {
    if (!descrA) return CUSPARSE_STATUS_INVALID_VALUE;
    *descrA = new (std::nothrow) cusparseMatDescr();
    return *descrA ? CUSPARSE_STATUS_SUCCESS : CUSPARSE_STATUS_ALLOC_FAILED;
}

cusparseStatus_t cusparseDestroyMatDescr(cusparseMatDescr_t descrA) {
    if (!descrA) return CUSPARSE_STATUS_INVALID_VALUE;
    delete descrA;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseSetMatType(cusparseMatDescr_t descrA, cusparseMatrixType_t type) {
    if (!descrA) return CUSPARSE_STATUS_INVALID_VALUE;
    descrA->type = type;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseMatrixType_t cusparseGetMatType(const cusparseMatDescr_t descrA) {
    return descrA ? descrA->type : CUSPARSE_MATRIX_TYPE_GENERAL;
}

cusparseStatus_t cusparseSetMatFillMode(cusparseMatDescr_t descrA, cusparseFillMode_t fillMode) {
    if (!descrA) return CUSPARSE_STATUS_INVALID_VALUE;
    descrA->fill_mode = fillMode;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseFillMode_t cusparseGetMatFillMode(const cusparseMatDescr_t descrA) {
    return descrA ? descrA->fill_mode : CUSPARSE_FILL_MODE_LOWER;
}

cusparseStatus_t cusparseSetMatDiagType(cusparseMatDescr_t descrA, cusparseDiagType_t diagType) {
    if (!descrA) return CUSPARSE_STATUS_INVALID_VALUE;
    descrA->diag_type = diagType;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseDiagType_t cusparseGetMatDiagType(const cusparseMatDescr_t descrA) {
    return descrA ? descrA->diag_type : CUSPARSE_DIAG_TYPE_NON_UNIT;
}

cusparseStatus_t cusparseSetMatIndexBase(cusparseMatDescr_t descrA, cusparseIndexBase_t base) {
    if (!descrA) return CUSPARSE_STATUS_INVALID_VALUE;
    descrA->index_base = base;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseIndexBase_t cusparseGetMatIndexBase(const cusparseMatDescr_t descrA) {
    return descrA ? descrA->index_base : CUSPARSE_INDEX_BASE_ZERO;
}

// --- Generic Sparse & Dense Descriptors ---

cusparseStatus_t cusparseCreateCsr(
    cusparseSpMatDescr_t* spMatDescr, int64_t rows, int64_t cols, int64_t nnz,
    void* csrRowOffsets, void* csrColInd, void* csrValues,
    cusparseIndexType_t csrRowOffsetsType, cusparseIndexType_t csrColIndType,
    cusparseIndexBase_t idxBase, cudaDataType valueType)
{
    if (!spMatDescr || rows < 0 || cols < 0 || nnz < 0) return CUSPARSE_STATUS_INVALID_VALUE;
    auto* d = new (std::nothrow) cusparseSpMatDescr();
    if (!d) return CUSPARSE_STATUS_ALLOC_FAILED;
    d->format = CUSPARSE_FORMAT_CSR;
    d->rows = rows; d->cols = cols; d->nnz = nnz;
    d->ptr1 = csrRowOffsets; d->ptr2 = csrColInd; d->values = csrValues;
    d->row_idx_type = csrRowOffsetsType; d->col_idx_type = csrColIndType;
    d->index_base = idxBase; d->value_type = valueType;
    *spMatDescr = d;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseCreateCsc(
    cusparseSpMatDescr_t* spMatDescr, int64_t rows, int64_t cols, int64_t nnz,
    void* cscColOffsets, void* cscRowInd, void* cscValues,
    cusparseIndexType_t cscColOffsetsType, cusparseIndexType_t cscRowIndType,
    cusparseIndexBase_t idxBase, cudaDataType valueType)
{
    if (!spMatDescr || rows < 0 || cols < 0 || nnz < 0) return CUSPARSE_STATUS_INVALID_VALUE;
    auto* d = new (std::nothrow) cusparseSpMatDescr();
    if (!d) return CUSPARSE_STATUS_ALLOC_FAILED;
    d->format = CUSPARSE_FORMAT_CSC;
    d->rows = rows; d->cols = cols; d->nnz = nnz;
    d->ptr1 = cscColOffsets; d->ptr2 = cscRowInd; d->values = cscValues;
    d->row_idx_type = cscColOffsetsType; d->col_idx_type = cscRowIndType;
    d->index_base = idxBase; d->value_type = valueType;
    *spMatDescr = d;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseCreateCoo(
    cusparseSpMatDescr_t* spMatDescr, int64_t rows, int64_t cols, int64_t nnz,
    void* cooRowInd, void* cooColInd, void* cooValues,
    cusparseIndexType_t cooIdxType, cusparseIndexBase_t idxBase, cudaDataType valueType)
{
    if (!spMatDescr || rows < 0 || cols < 0 || nnz < 0) return CUSPARSE_STATUS_INVALID_VALUE;
    auto* d = new (std::nothrow) cusparseSpMatDescr();
    if (!d) return CUSPARSE_STATUS_ALLOC_FAILED;
    d->format = CUSPARSE_FORMAT_COO;
    d->rows = rows; d->cols = cols; d->nnz = nnz;
    d->ptr1 = cooRowInd; d->ptr2 = cooColInd; d->values = cooValues;
    d->row_idx_type = cooIdxType; d->col_idx_type = cooIdxType;
    d->index_base = idxBase; d->value_type = valueType;
    *spMatDescr = d;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseCreateBlockedEll(
    cusparseSpMatDescr_t* spMatDescr, int64_t rows, int64_t cols,
    int64_t ellBlockSize, int64_t ellCols,
    void* ellColInd, void* ellValue,
    cusparseIndexType_t ellIdxType, cusparseIndexBase_t idxBase, cudaDataType valueType)
{
    if (!spMatDescr || rows < 0 || cols < 0 || ellBlockSize <= 0 || ellCols < 0)
        return CUSPARSE_STATUS_INVALID_VALUE;
    auto* d = new (std::nothrow) cusparseSpMatDescr();
    if (!d) return CUSPARSE_STATUS_ALLOC_FAILED;
    d->format = CUSPARSE_FORMAT_BLOCKED_ELL;
    d->rows = rows; d->cols = cols; d->nnz = 0;
    d->ell_block_size = ellBlockSize; d->ell_cols = ellCols;
    d->ptr1 = ellColInd; d->ptr2 = ellValue; d->values = ellValue;
    d->row_idx_type = ellIdxType; d->col_idx_type = ellIdxType;
    d->index_base = idxBase; d->value_type = valueType;
    *spMatDescr = d;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseDestroySpMat(cusparseConstSpMatDescr_t spMatDescr) {
    if (!spMatDescr) return CUSPARSE_STATUS_INVALID_VALUE;
    delete spMatDescr;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseCsrSetPointers(
    cusparseSpMatDescr_t spMatDescr, void* csrRowOffsets, void* csrColInd, void* csrValues)
{
    if (!spMatDescr) return CUSPARSE_STATUS_INVALID_VALUE;
    spMatDescr->ptr1 = csrRowOffsets;
    spMatDescr->ptr2 = csrColInd;
    spMatDescr->values = csrValues;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseCsrSetStridedBatch(
    cusparseSpMatDescr_t spMatDescr, int batchCount, int64_t offsetsBatchStride, int64_t columnsValuesBatchStride)
{
    if (!spMatDescr || batchCount <= 0) return CUSPARSE_STATUS_INVALID_VALUE;
    spMatDescr->batch_count = batchCount;
    spMatDescr->offsets_batch_stride = offsetsBatchStride;
    spMatDescr->col_val_batch_stride = columnsValuesBatchStride;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseSpMatGetSize(
    cusparseConstSpMatDescr_t spMatDescr, int64_t* rows, int64_t* cols, int64_t* nnz)
{
    if (!spMatDescr || !rows || !cols || !nnz) return CUSPARSE_STATUS_INVALID_VALUE;
    *rows = spMatDescr->rows;
    *cols = spMatDescr->cols;
    *nnz = spMatDescr->nnz;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseSpMatGetFormat(
    cusparseConstSpMatDescr_t spMatDescr, cusparseFormat_t* format)
{
    if (!spMatDescr || !format) return CUSPARSE_STATUS_INVALID_VALUE;
    *format = spMatDescr->format;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseSpMatSetAttribute(
    cusparseSpMatDescr_t spMatDescr, cusparseSpMatAttribute_t attribute, const void* data, size_t dataSize)
{
    if (!spMatDescr || !data || dataSize < sizeof(int)) return CUSPARSE_STATUS_INVALID_VALUE;
    int v = 0;
    std::memcpy(&v, data, sizeof(int));
    if (attribute == CUSPARSE_SPMAT_FILL_MODE) { spMatDescr->fill_mode = v; return CUSPARSE_STATUS_SUCCESS; }
    if (attribute == CUSPARSE_SPMAT_DIAG_TYPE) { spMatDescr->diag_type = v; return CUSPARSE_STATUS_SUCCESS; }
    return CUSPARSE_STATUS_NOT_SUPPORTED;
}

cusparseStatus_t cusparseSpMatGetAttribute(
    cusparseConstSpMatDescr_t spMatDescr, cusparseSpMatAttribute_t attribute, void* data, size_t dataSize)
{
    if (!spMatDescr || !data || dataSize < sizeof(int)) return CUSPARSE_STATUS_INVALID_VALUE;
    int v = 0;
    if (attribute == CUSPARSE_SPMAT_FILL_MODE) v = spMatDescr->fill_mode;
    else if (attribute == CUSPARSE_SPMAT_DIAG_TYPE) v = spMatDescr->diag_type;
    else return CUSPARSE_STATUS_NOT_SUPPORTED;
    std::memcpy(data, &v, sizeof(int));
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseCreateDnVec(
    cusparseDnVecDescr_t* dnVecDescr, int64_t size, void* values, cudaDataType valueType)
{
    if (!dnVecDescr || size < 0) return CUSPARSE_STATUS_INVALID_VALUE;
    auto* d = new (std::nothrow) cusparseDnVecDescr();
    if (!d) return CUSPARSE_STATUS_ALLOC_FAILED;
    d->size = size; d->values = values; d->value_type = valueType;
    *dnVecDescr = d;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseDestroyDnVec(cusparseConstDnVecDescr_t dnVecDescr) {
    if (!dnVecDescr) return CUSPARSE_STATUS_INVALID_VALUE;
    delete dnVecDescr;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseDnVecGetValues(cusparseConstDnVecDescr_t dnVecDescr, void** values) {
    if (!dnVecDescr || !values) return CUSPARSE_STATUS_INVALID_VALUE;
    *values = dnVecDescr->values;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseDnVecSetValues(cusparseDnVecDescr_t dnVecDescr, void* values) {
    if (!dnVecDescr) return CUSPARSE_STATUS_INVALID_VALUE;
    dnVecDescr->values = values;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseCreateDnMat(
    cusparseDnMatDescr_t* dnMatDescr, int64_t rows, int64_t cols, int64_t ld,
    void* values, cudaDataType valueType, cusparseOrder_t order)
{
    if (!dnMatDescr || rows < 0 || cols < 0 || ld < 0) return CUSPARSE_STATUS_INVALID_VALUE;
    auto* d = new (std::nothrow) cusparseDnMatDescr();
    if (!d) return CUSPARSE_STATUS_ALLOC_FAILED;
    d->rows = rows; d->cols = cols; d->ld = ld;
    d->values = values; d->value_type = valueType; d->order = order;
    *dnMatDescr = d;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseDestroyDnMat(cusparseConstDnMatDescr_t dnMatDescr) {
    if (!dnMatDescr) return CUSPARSE_STATUS_INVALID_VALUE;
    delete dnMatDescr;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseDnMatSetStridedBatch(
    cusparseDnMatDescr_t dnMatDescr, int batchCount, int64_t batchStride)
{
    if (!dnMatDescr || batchCount <= 0) return CUSPARSE_STATUS_INVALID_VALUE;
    dnMatDescr->batch_count = batchCount;
    dnMatDescr->batch_stride = batchStride;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseDnMatGetValues(cusparseConstDnMatDescr_t dnMatDescr, void** values) {
    if (!dnMatDescr || !values) return CUSPARSE_STATUS_INVALID_VALUE;
    *values = dnMatDescr->values;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseDnMatSetValues(cusparseDnMatDescr_t dnMatDescr, void* values) {
    if (!dnMatDescr) return CUSPARSE_STATUS_INVALID_VALUE;
    dnMatDescr->values = values;
    return CUSPARSE_STATUS_SUCCESS;
}

// --- Generic SpMV ---

cusparseStatus_t cusparseSpMV_bufferSize(
    cusparseHandle_t handle, cusparseOperation_t opA,
    const void* alpha, cusparseConstSpMatDescr_t matA, cusparseConstDnVecDescr_t vecX,
    const void* beta, cusparseDnVecDescr_t vecY,
    cudaDataType computeType, cusparseSpMVAlg_t alg, size_t* bufferSize)
{
    (void)opA; (void)alpha; (void)matA; (void)vecX; (void)beta; (void)vecY; (void)computeType; (void)alg;
    if (!handle || !bufferSize) return CUSPARSE_STATUS_INVALID_VALUE;
    *bufferSize = 0;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseSpMV(
    cusparseHandle_t handle, cusparseOperation_t opA,
    const void* alpha_p, cusparseConstSpMatDescr_t matA, cusparseConstDnVecDescr_t vecX,
    const void* beta_p, cusparseDnVecDescr_t vecY,
    cudaDataType computeType, cusparseSpMVAlg_t alg, void* externalBuffer)
{
    (void)alg; (void)externalBuffer;
    if (!handle || !alpha_p || !beta_p || !matA || !vecX || !vecY) return CUSPARSE_STATUS_INVALID_VALUE;
    auto* q = get_queue(handle);
    if (!q) return CUSPARSE_STATUS_NOT_INITIALIZED;

    auto alpha_cd = read_scalar_as_cd(*q, alpha_p, computeType, handle->pointer_mode);
    auto beta_cd = read_scalar_as_cd(*q, beta_p, computeType, handle->pointer_mode);

    // GPU fast path via oneAPI MKL SYCL SpBLAS for FP32 / Complex64
    if (matA->value_type == CUDA_R_32F && vecX->value_type == CUDA_R_32F && vecY->value_type == CUDA_R_32F &&
        computeType == CUDA_R_32F) {
        if (try_mkl_gpu_spmv<float>(*q, opA,
                static_cast<float>(alpha_cd.real()), matA,
                static_cast<const float*>(vecX->values),
                static_cast<float>(beta_cd.real()),
                static_cast<float*>(vecY->values))) {
            return CUSPARSE_STATUS_SUCCESS;
        }
    } else if (matA->value_type == CUDA_C_32F && vecX->value_type == CUDA_C_32F && vecY->value_type == CUDA_C_32F &&
               computeType == CUDA_C_32F) {
        std::complex<float> af(static_cast<float>(alpha_cd.real()), static_cast<float>(alpha_cd.imag()));
        std::complex<float> bf(static_cast<float>(beta_cd.real()), static_cast<float>(beta_cd.imag()));
        if (try_mkl_gpu_spmv<std::complex<float>>(*q, opA, af, matA,
                static_cast<const std::complex<float>*>(vecX->values), bf,
                static_cast<std::complex<float>*>(vecY->values))) {
            return CUSPARSE_STATUS_SUCCESS;
        }
    }

    // Exact IEEE-754 host fallback (FP64/Complex128 on A770 where has_fp64=0, or unsupported layouts)
    HostCsr A;
    if (!load_spmat_as_host_csr(*q, matA, 0, A)) return CUSPARSE_STATUS_NOT_SUPPORTED;
    std::vector<std::complex<double>> x, y;
    read_values_as_cd(*q, vecX->values, static_cast<size_t>(vecX->size), vecX->value_type, x);
    read_values_as_cd(*q, vecY->values, static_cast<size_t>(vecY->size), vecY->value_type, y);
    host_csr_spmv(A, opA, alpha_cd, x, beta_cd, y);
    write_values_from_cd(*q, vecY->values, y, vecY->value_type);
    return CUSPARSE_STATUS_SUCCESS;
}

// --- Generic SpMM ---

cusparseStatus_t cusparseSpMM_bufferSize(
    cusparseHandle_t handle, cusparseOperation_t opA, cusparseOperation_t opB,
    const void* alpha, cusparseConstSpMatDescr_t matA, cusparseConstDnMatDescr_t matB,
    const void* beta, cusparseDnMatDescr_t matC,
    cudaDataType computeType, cusparseSpMMAlg_t alg, size_t* bufferSize)
{
    (void)opA; (void)opB; (void)alpha; (void)matA; (void)matB; (void)beta; (void)matC; (void)computeType; (void)alg;
    if (!handle || !bufferSize) return CUSPARSE_STATUS_INVALID_VALUE;
    *bufferSize = 0;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseSpMM(
    cusparseHandle_t handle, cusparseOperation_t opA, cusparseOperation_t opB,
    const void* alpha_p, cusparseConstSpMatDescr_t matA, cusparseConstDnMatDescr_t matB,
    const void* beta_p, cusparseDnMatDescr_t matC,
    cudaDataType computeType, cusparseSpMMAlg_t alg, void* externalBuffer)
{
    (void)alg; (void)externalBuffer;
    if (!handle || !alpha_p || !beta_p || !matA || !matB || !matC) return CUSPARSE_STATUS_INVALID_VALUE;
    auto* q = get_queue(handle);
    if (!q) return CUSPARSE_STATUS_NOT_INITIALIZED;

    auto alpha_cd = read_scalar_as_cd(*q, alpha_p, computeType, handle->pointer_mode);
    auto beta_cd = read_scalar_as_cd(*q, beta_p, computeType, handle->pointer_mode);

    // GPU fast path via oneAPI MKL SYCL SpBLAS for FP32 / Complex64
    if (matA->value_type == CUDA_R_32F && matB->value_type == CUDA_R_32F && matC->value_type == CUDA_R_32F &&
        computeType == CUDA_R_32F) {
        if (try_mkl_gpu_spmm<float>(*q, opA, opB,
                static_cast<float>(alpha_cd.real()), matA, matB,
                static_cast<float>(beta_cd.real()), matC)) {
            return CUSPARSE_STATUS_SUCCESS;
        }
    } else if (matA->value_type == CUDA_C_32F && matB->value_type == CUDA_C_32F && matC->value_type == CUDA_C_32F &&
               computeType == CUDA_C_32F) {
        std::complex<float> af(static_cast<float>(alpha_cd.real()), static_cast<float>(alpha_cd.imag()));
        std::complex<float> bf(static_cast<float>(beta_cd.real()), static_cast<float>(beta_cd.imag()));
        if (try_mkl_gpu_spmm<std::complex<float>>(*q, opA, opB, af, matA, matB, bf, matC)) {
            return CUSPARSE_STATUS_SUCCESS;
        }
    }

    // Exact IEEE-754 host fallback (handles batching, FP64, mixed orders, BlockedELL)
    const int batches = std::max(matA->batch_count, std::max(matB->batch_count, matC->batch_count));
    const size_t b_elem = data_type_size(matB->value_type);
    const size_t c_elem = data_type_size(matC->value_type);
    const int64_t b_span = (matB->order == CUSPARSE_ORDER_ROW) ? (matB->rows * matB->ld) : (matB->cols * matB->ld);
    const int64_t c_span = (matC->order == CUSPARSE_ORDER_ROW) ? (matC->rows * matC->ld) : (matC->cols * matC->ld);

    for (int b = 0; b < batches; ++b) {
        const int ba = (matA->batch_count > 1) ? b : 0;
        const int bb = (matB->batch_count > 1) ? b : 0;
        const int bc = (matC->batch_count > 1) ? b : 0;
        HostCsr A;
        if (!load_spmat_as_host_csr(*q, matA, ba, A)) return CUSPARSE_STATUS_NOT_SUPPORTED;
        const void* bptr = static_cast<const uint8_t*>(matB->values) + static_cast<size_t>(bb * matB->batch_stride) * b_elem;
        void* cptr = static_cast<uint8_t*>(matC->values) + static_cast<size_t>(bc * matC->batch_stride) * c_elem;
        std::vector<std::complex<double>> B, C;
        read_values_as_cd(*q, bptr, static_cast<size_t>(b_span), matB->value_type, B);
        read_values_as_cd(*q, cptr, static_cast<size_t>(c_span), matC->value_type, C);
        host_csr_spmm(A, opA, opB, alpha_cd, B, matB->ld, matB->order, beta_cd, C, matC->ld, matC->order, matC->rows, matC->cols);
        write_values_from_cd(*q, cptr, C, matC->value_type);
    }
    return CUSPARSE_STATUS_SUCCESS;
}

// --- Generic SpSV ---

cusparseStatus_t cusparseSpSV_createDescr(cusparseSpSVDescr_t* spsvDescr) {
    if (!spsvDescr) return CUSPARSE_STATUS_INVALID_VALUE;
    *spsvDescr = new (std::nothrow) cusparseSpSVDescr();
    return *spsvDescr ? CUSPARSE_STATUS_SUCCESS : CUSPARSE_STATUS_ALLOC_FAILED;
}

cusparseStatus_t cusparseSpSV_destroyDescr(cusparseSpSVDescr_t spsvDescr) {
    if (!spsvDescr) return CUSPARSE_STATUS_INVALID_VALUE;
    delete spsvDescr;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseSpSV_bufferSize(
    cusparseHandle_t handle, cusparseOperation_t opA, const void* alpha,
    cusparseConstSpMatDescr_t matA, cusparseConstDnVecDescr_t vecX, cusparseDnVecDescr_t vecY,
    cudaDataType computeType, cusparseSpSVAlg_t alg, cusparseSpSVDescr_t spsvDescr, size_t* bufferSize)
{
    (void)opA; (void)alpha; (void)matA; (void)vecX; (void)vecY; (void)computeType; (void)alg; (void)spsvDescr;
    if (!handle || !bufferSize) return CUSPARSE_STATUS_INVALID_VALUE;
    *bufferSize = 0;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseSpSV_analysis(
    cusparseHandle_t handle, cusparseOperation_t opA, const void* alpha,
    cusparseConstSpMatDescr_t matA, cusparseConstDnVecDescr_t vecX, cusparseDnVecDescr_t vecY,
    cudaDataType computeType, cusparseSpSVAlg_t alg, cusparseSpSVDescr_t spsvDescr, void* externalBuffer)
{
    (void)alpha; (void)vecX; (void)vecY; (void)computeType; (void)alg; (void)externalBuffer;
    if (!handle || !matA || !spsvDescr) return CUSPARSE_STATUS_INVALID_VALUE;
    spsvDescr->opA = opA;
    spsvDescr->fill_mode = matA->fill_mode;
    spsvDescr->diag_type = matA->diag_type;
    spsvDescr->analyzed = true;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseSpSV_solve(
    cusparseHandle_t handle, cusparseOperation_t opA, const void* alpha_p,
    cusparseConstSpMatDescr_t matA, cusparseConstDnVecDescr_t vecX, cusparseDnVecDescr_t vecY,
    cudaDataType computeType, cusparseSpSVAlg_t alg, cusparseSpSVDescr_t spsvDescr)
{
    (void)alg; (void)spsvDescr;
    if (!handle || !alpha_p || !matA || !vecX || !vecY) return CUSPARSE_STATUS_INVALID_VALUE;
    auto* q = get_queue(handle);
    if (!q) return CUSPARSE_STATUS_NOT_INITIALIZED;

    auto alpha_cd = read_scalar_as_cd(*q, alpha_p, computeType, handle->pointer_mode);
    if (matA->value_type == CUDA_R_32F && vecX->value_type == CUDA_R_32F && vecY->value_type == CUDA_R_32F &&
        computeType == CUDA_R_32F) {
        if (try_mkl_gpu_trsv<float>(*q, opA, static_cast<float>(alpha_cd.real()), matA,
                static_cast<const float*>(vecX->values), static_cast<float*>(vecY->values))) {
            return CUSPARSE_STATUS_SUCCESS;
        }
    } else if (matA->value_type == CUDA_C_32F && vecX->value_type == CUDA_C_32F && vecY->value_type == CUDA_C_32F &&
               computeType == CUDA_C_32F) {
        std::complex<float> af(static_cast<float>(alpha_cd.real()), static_cast<float>(alpha_cd.imag()));
        if (try_mkl_gpu_trsv<std::complex<float>>(*q, opA, af, matA,
                static_cast<const std::complex<float>*>(vecX->values), static_cast<std::complex<float>*>(vecY->values))) {
            return CUSPARSE_STATUS_SUCCESS;
        }
    }

    HostCsr A;
    if (!load_spmat_as_host_csr(*q, matA, 0, A)) return CUSPARSE_STATUS_NOT_SUPPORTED;
    std::vector<std::complex<double>> x, y;
    read_values_as_cd(*q, vecX->values, static_cast<size_t>(vecX->size), vecX->value_type, x);
    if (!host_csr_trsv(A, opA, matA->fill_mode, matA->diag_type, alpha_cd, x, y)) {
        return CUSPARSE_STATUS_ZERO_PIVOT;
    }
    write_values_from_cd(*q, vecY->values, y, vecY->value_type);
    return CUSPARSE_STATUS_SUCCESS;
}

// --- Generic SpSM ---

cusparseStatus_t cusparseSpSM_createDescr(cusparseSpSMDescr_t* spsmDescr) {
    if (!spsmDescr) return CUSPARSE_STATUS_INVALID_VALUE;
    *spsmDescr = new (std::nothrow) cusparseSpSMDescr();
    return *spsmDescr ? CUSPARSE_STATUS_SUCCESS : CUSPARSE_STATUS_ALLOC_FAILED;
}

cusparseStatus_t cusparseSpSM_destroyDescr(cusparseSpSMDescr_t spsmDescr) {
    if (!spsmDescr) return CUSPARSE_STATUS_INVALID_VALUE;
    delete spsmDescr;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseSpSM_bufferSize(
    cusparseHandle_t handle, cusparseOperation_t opA, cusparseOperation_t opB, const void* alpha,
    cusparseConstSpMatDescr_t matA, cusparseConstDnMatDescr_t matB, cusparseDnMatDescr_t matC,
    cudaDataType computeType, cusparseSpSMAlg_t alg, cusparseSpSMDescr_t spsmDescr, size_t* bufferSize)
{
    (void)opA; (void)opB; (void)alpha; (void)matA; (void)matB; (void)matC; (void)computeType; (void)alg; (void)spsmDescr;
    if (!handle || !bufferSize) return CUSPARSE_STATUS_INVALID_VALUE;
    *bufferSize = 0;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseSpSM_analysis(
    cusparseHandle_t handle, cusparseOperation_t opA, cusparseOperation_t opB, const void* alpha,
    cusparseConstSpMatDescr_t matA, cusparseConstDnMatDescr_t matB, cusparseDnMatDescr_t matC,
    cudaDataType computeType, cusparseSpSMAlg_t alg, cusparseSpSMDescr_t spsmDescr, void* externalBuffer)
{
    (void)alpha; (void)matB; (void)matC; (void)computeType; (void)alg; (void)externalBuffer;
    if (!handle || !matA || !spsmDescr) return CUSPARSE_STATUS_INVALID_VALUE;
    spsmDescr->opA = opA;
    spsmDescr->opB = opB;
    spsmDescr->fill_mode = matA->fill_mode;
    spsmDescr->diag_type = matA->diag_type;
    spsmDescr->analyzed = true;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseSpSM_solve(
    cusparseHandle_t handle, cusparseOperation_t opA, cusparseOperation_t opB, const void* alpha_p,
    cusparseConstSpMatDescr_t matA, cusparseConstDnMatDescr_t matB, cusparseDnMatDescr_t matC,
    cudaDataType computeType, cusparseSpSMAlg_t alg, cusparseSpSMDescr_t spsmDescr)
{
    (void)alg; (void)spsmDescr;
    if (!handle || !alpha_p || !matA || !matB || !matC) return CUSPARSE_STATUS_INVALID_VALUE;
    auto* q = get_queue(handle);
    if (!q) return CUSPARSE_STATUS_NOT_INITIALIZED;

    auto alpha_cd = read_scalar_as_cd(*q, alpha_p, computeType, handle->pointer_mode);
    if (matA->value_type == CUDA_R_32F && matB->value_type == CUDA_R_32F && matC->value_type == CUDA_R_32F &&
        computeType == CUDA_R_32F) {
        if (try_mkl_gpu_trsm<float>(*q, opA, opB, static_cast<float>(alpha_cd.real()), matA, matB, matC)) {
            return CUSPARSE_STATUS_SUCCESS;
        }
    } else if (matA->value_type == CUDA_C_32F && matB->value_type == CUDA_C_32F && matC->value_type == CUDA_C_32F &&
               computeType == CUDA_C_32F) {
        std::complex<float> af(static_cast<float>(alpha_cd.real()), static_cast<float>(alpha_cd.imag()));
        if (try_mkl_gpu_trsm<std::complex<float>>(*q, opA, opB, af, matA, matB, matC)) {
            return CUSPARSE_STATUS_SUCCESS;
        }
    }

    HostCsr A;
    if (!load_spmat_as_host_csr(*q, matA, 0, A)) return CUSPARSE_STATUS_NOT_SUPPORTED;
    const int64_t n = A.rows;
    const int64_t nrhs = matC->cols;
    const int64_t b_span = (matB->order == CUSPARSE_ORDER_ROW) ? (matB->rows * matB->ld) : (matB->cols * matB->ld);
    const int64_t c_span = (matC->order == CUSPARSE_ORDER_ROW) ? (matC->rows * matC->ld) : (matC->cols * matC->ld);
    std::vector<std::complex<double>> B, C(static_cast<size_t>(c_span), {0.0, 0.0});
    read_values_as_cd(*q, matB->values, static_cast<size_t>(b_span), matB->value_type, B);
    std::vector<std::complex<double>> rhs(static_cast<size_t>(n)), sol(static_cast<size_t>(n));
    for (int64_t j = 0; j < nrhs; ++j) {
        for (int64_t i = 0; i < n; ++i) {
            rhs[static_cast<size_t>(i)] = (opB == CUSPARSE_OPERATION_NON_TRANSPOSE)
                ? B[dn_idx(i, j, matB->ld, matB->order)]
                : maybe_conj(B[dn_idx(j, i, matB->ld, matB->order)], opB);
        }
        if (!host_csr_trsv(A, opA, matA->fill_mode, matA->diag_type, alpha_cd, rhs, sol)) {
            return CUSPARSE_STATUS_ZERO_PIVOT;
        }
        for (int64_t i = 0; i < n; ++i) {
            C[dn_idx(i, j, matC->ld, matC->order)] = sol[static_cast<size_t>(i)];
        }
    }
    write_values_from_cd(*q, matC->values, C, matC->value_type);
    return CUSPARSE_STATUS_SUCCESS;
}

// --- Generic SDDMM: C = alpha * (op(A) * op(B)) .* spy(C) + beta * C ---

cusparseStatus_t cusparseSDDMM_bufferSize(
    cusparseHandle_t handle, cusparseOperation_t opA, cusparseOperation_t opB,
    const void* alpha, cusparseConstDnMatDescr_t matA, cusparseConstDnMatDescr_t matB,
    const void* beta, cusparseSpMatDescr_t matC,
    cudaDataType computeType, cusparseSDDMMAlg_t alg, size_t* bufferSize)
{
    (void)opA; (void)opB; (void)alpha; (void)matA; (void)matB; (void)beta; (void)matC; (void)computeType; (void)alg;
    if (!handle || !bufferSize) return CUSPARSE_STATUS_INVALID_VALUE;
    *bufferSize = 0;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseSDDMM_preprocess(
    cusparseHandle_t handle, cusparseOperation_t opA, cusparseOperation_t opB,
    const void* alpha, cusparseConstDnMatDescr_t matA, cusparseConstDnMatDescr_t matB,
    const void* beta, cusparseSpMatDescr_t matC,
    cudaDataType computeType, cusparseSDDMMAlg_t alg, void* externalBuffer)
{
    (void)opA; (void)opB; (void)alpha; (void)matA; (void)matB; (void)beta; (void)matC; (void)computeType; (void)alg; (void)externalBuffer;
    if (!handle || !matA || !matB || !matC) return CUSPARSE_STATUS_INVALID_VALUE;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseSDDMM(
    cusparseHandle_t handle, cusparseOperation_t opA, cusparseOperation_t opB,
    const void* alpha_p, cusparseConstDnMatDescr_t matA, cusparseConstDnMatDescr_t matB,
    const void* beta_p, cusparseSpMatDescr_t matC,
    cudaDataType computeType, cusparseSDDMMAlg_t alg, void* externalBuffer)
{
    (void)alg; (void)externalBuffer;
    if (!handle || !alpha_p || !beta_p || !matA || !matB || !matC) return CUSPARSE_STATUS_INVALID_VALUE;
    auto* q = get_queue(handle);
    if (!q) return CUSPARSE_STATUS_NOT_INITIALIZED;

    auto alpha_cd = read_scalar_as_cd(*q, alpha_p, computeType, handle->pointer_mode);
    auto beta_cd = read_scalar_as_cd(*q, beta_p, computeType, handle->pointer_mode);
    const int64_t m = matC->rows;
    const int64_t n = matC->cols;
    const int64_t k_dim = (opA == CUSPARSE_OPERATION_NON_TRANSPOSE) ? matA->cols : matA->rows;
    const int64_t base = (matC->index_base == CUSPARSE_INDEX_BASE_ONE) ? 1 : 0;

    // GPU SYCL kernel fast path for FP32 CSR 32-bit indices
    if (matA->value_type == CUDA_R_32F && matB->value_type == CUDA_R_32F && matC->value_type == CUDA_R_32F &&
        computeType == CUDA_R_32F && matC->format == CUSPARSE_FORMAT_CSR &&
        matC->row_idx_type == CUSPARSE_INDEX_32I && matC->col_idx_type == CUSPARSE_INDEX_32I &&
        is_usm_ptr(matA->values) && is_usm_ptr(matB->values) && is_usm_ptr(matC->ptr1) &&
        (matC->nnz == 0 || (is_usm_ptr(matC->ptr2) && is_usm_ptr(matC->values)))) {
        const float* A = static_cast<const float*>(matA->values);
        const float* B = static_cast<const float*>(matB->values);
        const int32_t* rp = static_cast<const int32_t*>(matC->ptr1);
        const int32_t* ci = static_cast<const int32_t*>(matC->ptr2);
        float* Cval = static_cast<float*>(matC->values);
        const int64_t lda = matA->ld, ldb = matB->ld;
        const bool a_row = (matA->order == CUSPARSE_ORDER_ROW);
        const bool b_row = (matB->order == CUSPARSE_ORDER_ROW);
        const bool a_tr = (opA != CUSPARSE_OPERATION_NON_TRANSPOSE);
        const bool b_tr = (opB != CUSPARSE_OPERATION_NON_TRANSPOSE);
        const float alpha = static_cast<float>(alpha_cd.real());
        const float beta = static_cast<float>(beta_cd.real());
        const int32_t b0 = static_cast<int32_t>(base);
        q->parallel_for(sycl::range<1>(static_cast<size_t>(m)), [=](sycl::id<1> idx) {
            const int64_t r = static_cast<int64_t>(idx[0]);
            const int32_t k0 = rp[r] - b0;
            const int32_t k1 = rp[r + 1] - b0;
            for (int32_t p = k0; p < k1; ++p) {
                const int64_t c = static_cast<int64_t>(ci[p] - b0);
                float dot = 0.0f;
                for (int64_t kk = 0; kk < k_dim; ++kk) {
                    const int64_t ar = a_tr ? kk : r;
                    const int64_t ac = a_tr ? r : kk;
                    const int64_t br = b_tr ? c : kk;
                    const int64_t bc = b_tr ? kk : c;
                    const float av = a_row ? A[ar * lda + ac] : A[ac * lda + ar];
                    const float bv = b_row ? B[br * ldb + bc] : B[bc * ldb + br];
                    dot += av * bv;
                }
                Cval[p] = alpha * dot + ((beta == 0.0f) ? 0.0f : beta * Cval[p]);
            }
        }).wait();
        return CUSPARSE_STATUS_SUCCESS;
    }

    // Host fallback for FP64 / Complex / COO / CSC
    const int64_t a_span = (matA->order == CUSPARSE_ORDER_ROW) ? (matA->rows * matA->ld) : (matA->cols * matA->ld);
    const int64_t b_span = (matB->order == CUSPARSE_ORDER_ROW) ? (matB->rows * matB->ld) : (matB->cols * matB->ld);
    std::vector<std::complex<double>> A, B, Cvals;
    read_values_as_cd(*q, matA->values, static_cast<size_t>(a_span), matA->value_type, A);
    read_values_as_cd(*q, matB->values, static_cast<size_t>(b_span), matB->value_type, B);
    read_values_as_cd(*q, matC->values, static_cast<size_t>(matC->nnz), matC->value_type, Cvals);

    auto dot_rc = [&](int64_t r, int64_t c) -> std::complex<double> {
        std::complex<double> acc{0.0, 0.0};
        for (int64_t kk = 0; kk < k_dim; ++kk) {
            auto av = (opA == CUSPARSE_OPERATION_NON_TRANSPOSE)
                ? A[dn_idx(r, kk, matA->ld, matA->order)]
                : maybe_conj(A[dn_idx(kk, r, matA->ld, matA->order)], opA);
            auto bv = (opB == CUSPARSE_OPERATION_NON_TRANSPOSE)
                ? B[dn_idx(kk, c, matB->ld, matB->order)]
                : maybe_conj(B[dn_idx(c, kk, matB->ld, matB->order)], opB);
            acc += av * bv;
        }
        return acc;
    };

    if (matC->format == CUSPARSE_FORMAT_CSR) {
        std::vector<int64_t> rp, ci;
        read_indices_as_i64(*q, matC->ptr1, static_cast<size_t>(m) + 1, matC->row_idx_type, rp);
        read_indices_as_i64(*q, matC->ptr2, static_cast<size_t>(matC->nnz), matC->col_idx_type, ci);
        for (int64_t r = 0; r < m; ++r) {
            for (int64_t p = rp[static_cast<size_t>(r)] - base; p < rp[static_cast<size_t>(r) + 1] - base; ++p) {
                int64_t c = ci[static_cast<size_t>(p)] - base;
                Cvals[static_cast<size_t>(p)] = alpha_cd * dot_rc(r, c) +
                    ((beta_cd == std::complex<double>(0.0, 0.0)) ? std::complex<double>(0.0, 0.0) : beta_cd * Cvals[static_cast<size_t>(p)]);
            }
        }
    } else if (matC->format == CUSPARSE_FORMAT_COO) {
        std::vector<int64_t> ri, ci;
        read_indices_as_i64(*q, matC->ptr1, static_cast<size_t>(matC->nnz), matC->row_idx_type, ri);
        read_indices_as_i64(*q, matC->ptr2, static_cast<size_t>(matC->nnz), matC->col_idx_type, ci);
        for (int64_t p = 0; p < matC->nnz; ++p) {
            int64_t r = ri[static_cast<size_t>(p)] - base;
            int64_t c = ci[static_cast<size_t>(p)] - base;
            if (r >= 0 && r < m && c >= 0 && c < n) {
                Cvals[static_cast<size_t>(p)] = alpha_cd * dot_rc(r, c) +
                    ((beta_cd == std::complex<double>(0.0, 0.0)) ? std::complex<double>(0.0, 0.0) : beta_cd * Cvals[static_cast<size_t>(p)]);
            }
        }
    } else {
        return CUSPARSE_STATUS_NOT_SUPPORTED;
    }
    write_values_from_cd(*q, matC->values, Cvals, matC->value_type);
    return CUSPARSE_STATUS_SUCCESS;
}

// --- Generic SpGEMM ---

cusparseStatus_t cusparseSpGEMM_createDescr(cusparseSpGEMMDescr_t* descr) {
    if (!descr) return CUSPARSE_STATUS_INVALID_VALUE;
    *descr = new (std::nothrow) cusparseSpGEMMDescr();
    return *descr ? CUSPARSE_STATUS_SUCCESS : CUSPARSE_STATUS_ALLOC_FAILED;
}

cusparseStatus_t cusparseSpGEMM_destroyDescr(cusparseSpGEMMDescr_t descr) {
    if (!descr) return CUSPARSE_STATUS_INVALID_VALUE;
    delete descr;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseSpGEMM_workEstimation(
    cusparseHandle_t handle, cusparseOperation_t opA, cusparseOperation_t opB,
    const void* alpha, cusparseConstSpMatDescr_t matA, cusparseConstSpMatDescr_t matB,
    const void* beta, cusparseSpMatDescr_t matC,
    cudaDataType computeType, cusparseSpGEMMAlg_t alg, cusparseSpGEMMDescr_t spgemmDescr,
    size_t* bufferSize1, void* externalBuffer1)
{
    (void)opA; (void)opB; (void)alpha; (void)matA; (void)matB; (void)beta; (void)matC;
    (void)computeType; (void)alg; (void)spgemmDescr; (void)externalBuffer1;
    if (!handle || !bufferSize1) return CUSPARSE_STATUS_INVALID_VALUE;
    *bufferSize1 = 0;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseSpGEMM_compute(
    cusparseHandle_t handle, cusparseOperation_t opA, cusparseOperation_t opB,
    const void* alpha_p, cusparseConstSpMatDescr_t matA, cusparseConstSpMatDescr_t matB,
    const void* beta_p, cusparseSpMatDescr_t matC,
    cudaDataType computeType, cusparseSpGEMMAlg_t alg, cusparseSpGEMMDescr_t spgemmDescr,
    size_t* bufferSize2, void* externalBuffer2)
{
    (void)alg;
    if (!handle || !bufferSize2 || !matA || !matB || !matC || !spgemmDescr || !alpha_p || !beta_p)
        return CUSPARSE_STATUS_INVALID_VALUE;
    if (!externalBuffer2) {
        *bufferSize2 = 64; // nominal non-zero scratch request per cuSPARSE contract
        return CUSPARSE_STATUS_SUCCESS;
    }
    auto* q = get_queue(handle);
    if (!q) return CUSPARSE_STATUS_NOT_INITIALIZED;

    HostCsr A, B;
    if (!load_spmat_as_host_csr(*q, matA, 0, A) || !load_spmat_as_host_csr(*q, matB, 0, B))
        return CUSPARSE_STATUS_NOT_SUPPORTED;
    auto alpha = read_scalar_as_cd(*q, alpha_p, computeType, handle->pointer_mode);
    (void)beta_p;

    const int64_t m = matC->rows;
    const int64_t baseC = (matC->index_base == CUSPARSE_INDEX_BASE_ONE) ? 1 : 0;

    // Build transposed B if opB != N
    HostCsr Beff = B;
    if (opB != CUSPARSE_OPERATION_NON_TRANSPOSE) {
        Beff.rows = B.cols; Beff.cols = B.rows;
        Beff.row_ptr.assign(static_cast<size_t>(Beff.rows) + 1, 0);
        Beff.col_ind.clear(); Beff.vals.clear();
        std::vector<std::vector<std::pair<int64_t, std::complex<double>>>> tmp(static_cast<size_t>(Beff.rows));
        for (int64_t r = 0; r < B.rows; ++r) {
            for (int64_t k = B.row_ptr[static_cast<size_t>(r)]; k < B.row_ptr[static_cast<size_t>(r) + 1]; ++k) {
                tmp[static_cast<size_t>(B.col_ind[static_cast<size_t>(k)])].emplace_back(r, maybe_conj(B.vals[static_cast<size_t>(k)], opB));
            }
        }
        for (int64_t r = 0; r < Beff.rows; ++r) {
            Beff.row_ptr[static_cast<size_t>(r)] = static_cast<int64_t>(Beff.col_ind.size());
            for (const auto& [c, v] : tmp[static_cast<size_t>(r)]) {
                Beff.col_ind.push_back(c);
                Beff.vals.push_back(v);
            }
        }
        Beff.row_ptr[static_cast<size_t>(Beff.rows)] = static_cast<int64_t>(Beff.col_ind.size());
    }
    HostCsr Aeff = A;
    if (opA != CUSPARSE_OPERATION_NON_TRANSPOSE) {
        Aeff.rows = A.cols; Aeff.cols = A.rows;
        Aeff.row_ptr.assign(static_cast<size_t>(Aeff.rows) + 1, 0);
        Aeff.col_ind.clear(); Aeff.vals.clear();
        std::vector<std::vector<std::pair<int64_t, std::complex<double>>>> tmp(static_cast<size_t>(Aeff.rows));
        for (int64_t r = 0; r < A.rows; ++r) {
            for (int64_t k = A.row_ptr[static_cast<size_t>(r)]; k < A.row_ptr[static_cast<size_t>(r) + 1]; ++k) {
                tmp[static_cast<size_t>(A.col_ind[static_cast<size_t>(k)])].emplace_back(r, maybe_conj(A.vals[static_cast<size_t>(k)], opA));
            }
        }
        for (int64_t r = 0; r < Aeff.rows; ++r) {
            Aeff.row_ptr[static_cast<size_t>(r)] = static_cast<int64_t>(Aeff.col_ind.size());
            for (const auto& [c, v] : tmp[static_cast<size_t>(r)]) {
                Aeff.col_ind.push_back(c);
                Aeff.vals.push_back(v);
            }
        }
        Aeff.row_ptr[static_cast<size_t>(Aeff.rows)] = static_cast<int64_t>(Aeff.col_ind.size());
    }

    spgemmDescr->rows = m;
    spgemmDescr->cols = matC->cols;
    spgemmDescr->row_ptr.assign(static_cast<size_t>(m) + 1, baseC);
    spgemmDescr->col_ind.clear();
    spgemmDescr->vals_r.clear();
    spgemmDescr->vals_c.clear();
    const bool cplx = is_complex_dt(matC->value_type);

    for (int64_t r = 0; r < m; ++r) {
        std::map<int64_t, std::complex<double>> acc;
        for (int64_t ka = Aeff.row_ptr[static_cast<size_t>(r)]; ka < Aeff.row_ptr[static_cast<size_t>(r) + 1]; ++ka) {
            int64_t kcol = Aeff.col_ind[static_cast<size_t>(ka)];
            if (kcol < 0 || kcol >= Beff.rows) continue;
            auto av = alpha * Aeff.vals[static_cast<size_t>(ka)];
            for (int64_t kb = Beff.row_ptr[static_cast<size_t>(kcol)]; kb < Beff.row_ptr[static_cast<size_t>(kcol) + 1]; ++kb) {
                acc[Beff.col_ind[static_cast<size_t>(kb)]] += av * Beff.vals[static_cast<size_t>(kb)];
            }
        }
        for (const auto& [c, v] : acc) {
            spgemmDescr->col_ind.push_back(c + baseC);
            if (cplx) spgemmDescr->vals_c.push_back(v);
            else spgemmDescr->vals_r.push_back(v.real());
        }
        spgemmDescr->row_ptr[static_cast<size_t>(r) + 1] = static_cast<int64_t>(spgemmDescr->col_ind.size()) + baseC;
    }
    spgemmDescr->nnz = static_cast<int64_t>(spgemmDescr->col_ind.size());
    spgemmDescr->computed = true;
    matC->nnz = spgemmDescr->nnz;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseSpGEMM_copy(
    cusparseHandle_t handle, cusparseOperation_t opA, cusparseOperation_t opB,
    const void* alpha, cusparseConstSpMatDescr_t matA, cusparseConstSpMatDescr_t matB,
    const void* beta, cusparseSpMatDescr_t matC,
    cudaDataType computeType, cusparseSpGEMMAlg_t alg, cusparseSpGEMMDescr_t spgemmDescr)
{
    (void)opA; (void)opB; (void)alpha; (void)matA; (void)matB; (void)beta; (void)computeType; (void)alg;
    if (!handle || !matC || !spgemmDescr || !spgemmDescr->computed) return CUSPARSE_STATUS_INVALID_VALUE;
    auto* q = get_queue(handle);
    if (!q) return CUSPARSE_STATUS_NOT_INITIALIZED;
    write_indices_from_i64(*q, matC->ptr1, spgemmDescr->row_ptr, matC->row_idx_type);
    if (spgemmDescr->nnz > 0) {
        write_indices_from_i64(*q, matC->ptr2, spgemmDescr->col_ind, matC->col_idx_type);
        const bool cplx = is_complex_dt(matC->value_type);
        std::vector<std::complex<double>> out(static_cast<size_t>(spgemmDescr->nnz));
        for (size_t i = 0; i < out.size(); ++i) {
            out[i] = cplx ? spgemmDescr->vals_c[i] : std::complex<double>(spgemmDescr->vals_r[i], 0.0);
        }
        write_values_from_cd(*q, matC->values, out, matC->value_type);
    }
    return CUSPARSE_STATUS_SUCCESS;
}

// --- Sparse <-> Dense Conversions ---

cusparseStatus_t cusparseSparseToDense_bufferSize(
    cusparseHandle_t handle, cusparseConstSpMatDescr_t matA, cusparseDnMatDescr_t matB,
    cusparseSparseToDenseAlg_t alg, size_t* bufferSize)
{
    (void)matA; (void)matB; (void)alg;
    if (!handle || !bufferSize) return CUSPARSE_STATUS_INVALID_VALUE;
    *bufferSize = 0;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseSparseToDense(
    cusparseHandle_t handle, cusparseConstSpMatDescr_t matA, cusparseDnMatDescr_t matB,
    cusparseSparseToDenseAlg_t alg, void* externalBuffer)
{
    (void)alg; (void)externalBuffer;
    if (!handle || !matA || !matB) return CUSPARSE_STATUS_INVALID_VALUE;
    auto* q = get_queue(handle);
    if (!q) return CUSPARSE_STATUS_NOT_INITIALIZED;

    // GPU SYCL path for FP32 CSR 32-bit
    if (matA->format == CUSPARSE_FORMAT_CSR && matA->value_type == CUDA_R_32F && matB->value_type == CUDA_R_32F &&
        matA->row_idx_type == CUSPARSE_INDEX_32I && matA->col_idx_type == CUSPARSE_INDEX_32I &&
        is_usm_ptr(matA->ptr1) && is_usm_ptr(matB->values) &&
        (matA->nnz == 0 || (is_usm_ptr(matA->ptr2) && is_usm_ptr(matA->values)))) {
        const int64_t m = matA->rows, ld = matB->ld;
        const int64_t b_span = (matB->order == CUSPARSE_ORDER_ROW) ? (matB->rows * ld) : (matB->cols * ld);
        float* B = static_cast<float*>(matB->values);
        auto ev0 = q->fill<float>(B, 0.0f, static_cast<size_t>(b_span));
        if (matA->nnz > 0) {
            const int32_t* rp = static_cast<const int32_t*>(matA->ptr1);
            const int32_t* ci = static_cast<const int32_t*>(matA->ptr2);
            const float* vv = static_cast<const float*>(matA->values);
            const int32_t b0 = (matA->index_base == CUSPARSE_INDEX_BASE_ONE) ? 1 : 0;
            const bool row_maj = (matB->order == CUSPARSE_ORDER_ROW);
            q->parallel_for(sycl::range<1>(static_cast<size_t>(m)), ev0, [=](sycl::id<1> idx) {
                const int64_t r = static_cast<int64_t>(idx[0]);
                for (int32_t k = rp[r] - b0; k < rp[r + 1] - b0; ++k) {
                    const int64_t c = static_cast<int64_t>(ci[k] - b0);
                    B[row_maj ? (r * ld + c) : (c * ld + r)] = vv[k];
                }
            }).wait();
        } else {
            ev0.wait();
        }
        return CUSPARSE_STATUS_SUCCESS;
    }

    HostCsr A;
    if (!load_spmat_as_host_csr(*q, matA, 0, A)) return CUSPARSE_STATUS_NOT_SUPPORTED;
    const int64_t span = (matB->order == CUSPARSE_ORDER_ROW) ? (matB->rows * matB->ld) : (matB->cols * matB->ld);
    std::vector<std::complex<double>> B(static_cast<size_t>(span), {0.0, 0.0});
    for (int64_t r = 0; r < A.rows; ++r) {
        for (int64_t k = A.row_ptr[static_cast<size_t>(r)]; k < A.row_ptr[static_cast<size_t>(r) + 1]; ++k) {
            int64_t c = A.col_ind[static_cast<size_t>(k)];
            if (r >= 0 && r < matB->rows && c >= 0 && c < matB->cols) {
                B[dn_idx(r, c, matB->ld, matB->order)] = A.vals[static_cast<size_t>(k)];
            }
        }
    }
    write_values_from_cd(*q, matB->values, B, matB->value_type);
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseDenseToSparse_bufferSize(
    cusparseHandle_t handle, cusparseConstDnMatDescr_t matA, cusparseSpMatDescr_t matB,
    cusparseDenseToSparseAlg_t alg, size_t* bufferSize)
{
    (void)matA; (void)matB; (void)alg;
    if (!handle || !bufferSize) return CUSPARSE_STATUS_INVALID_VALUE;
    *bufferSize = 0;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseDenseToSparse(
    cusparseHandle_t handle, cusparseConstDnMatDescr_t matA, cusparseSpMatDescr_t matB,
    cusparseDenseToSparseAlg_t alg, void* externalBuffer)
{
    (void)alg; (void)externalBuffer;
    if (!handle || !matA || !matB) return CUSPARSE_STATUS_INVALID_VALUE;
    auto* q = get_queue(handle);
    if (!q) return CUSPARSE_STATUS_NOT_INITIALIZED;
    const int64_t span = (matA->order == CUSPARSE_ORDER_ROW) ? (matA->rows * matA->ld) : (matA->cols * matA->ld);
    std::vector<std::complex<double>> A;
    read_values_as_cd(*q, matA->values, static_cast<size_t>(span), matA->value_type, A);
    const int64_t base = (matB->index_base == CUSPARSE_INDEX_BASE_ONE) ? 1 : 0;

    if (matB->format == CUSPARSE_FORMAT_CSR) {
        std::vector<int64_t> rp(static_cast<size_t>(matA->rows) + 1, base), ci;
        std::vector<std::complex<double>> vv;
        for (int64_t r = 0; r < matA->rows; ++r) {
            for (int64_t c = 0; c < matA->cols; ++c) {
                auto v = A[dn_idx(r, c, matA->ld, matA->order)];
                if (v != std::complex<double>(0.0, 0.0)) {
                    ci.push_back(c + base);
                    vv.push_back(v);
                }
            }
            rp[static_cast<size_t>(r) + 1] = static_cast<int64_t>(ci.size()) + base;
        }
        matB->nnz = static_cast<int64_t>(ci.size());
        if (matB->ptr1) write_indices_from_i64(*q, matB->ptr1, rp, matB->row_idx_type);
        if (matB->ptr2 && !ci.empty()) write_indices_from_i64(*q, matB->ptr2, ci, matB->col_idx_type);
        if (matB->values && !vv.empty()) write_values_from_cd(*q, matB->values, vv, matB->value_type);
        return CUSPARSE_STATUS_SUCCESS;
    }
    if (matB->format == CUSPARSE_FORMAT_COO) {
        std::vector<int64_t> ri, ci;
        std::vector<std::complex<double>> vv;
        for (int64_t r = 0; r < matA->rows; ++r) {
            for (int64_t c = 0; c < matA->cols; ++c) {
                auto v = A[dn_idx(r, c, matA->ld, matA->order)];
                if (v != std::complex<double>(0.0, 0.0)) {
                    ri.push_back(r + base);
                    ci.push_back(c + base);
                    vv.push_back(v);
                }
            }
        }
        matB->nnz = static_cast<int64_t>(ci.size());
        if (matB->ptr1 && !ri.empty()) write_indices_from_i64(*q, matB->ptr1, ri, matB->row_idx_type);
        if (matB->ptr2 && !ci.empty()) write_indices_from_i64(*q, matB->ptr2, ci, matB->col_idx_type);
        if (matB->values && !vv.empty()) write_values_from_cd(*q, matB->values, vv, matB->value_type);
        return CUSPARSE_STATUS_SUCCESS;
    }
    return CUSPARSE_STATUS_NOT_SUPPORTED;
}

// --- Format Conversion & Sorting ---

cusparseStatus_t cusparseXcoo2csr(
    cusparseHandle_t handle, const int* cooRowInd, int nnz, int m, int* csrRowPtr, cusparseIndexBase_t idxBase)
{
    if (!handle || !csrRowPtr || m < 0 || nnz < 0) return CUSPARSE_STATUS_INVALID_VALUE;
    if (nnz > 0 && !cooRowInd) return CUSPARSE_STATUS_INVALID_VALUE;
    auto* q = get_queue(handle);
    if (!q) return CUSPARSE_STATUS_NOT_INITIALIZED;
    const int base = (idxBase == CUSPARSE_INDEX_BASE_ONE) ? 1 : 0;

    if (is_usm_ptr(csrRowPtr) && (nnz == 0 || is_usm_ptr(cooRowInd))) {
        auto ev0 = q->fill<int>(csrRowPtr, 0, static_cast<size_t>(m) + 1);
        if (nnz > 0) {
            auto ev1 = q->parallel_for(sycl::range<1>(static_cast<size_t>(nnz)), ev0, [=](sycl::id<1> idx) {
                const int r = cooRowInd[idx[0]] - base;
                if (r >= 0 && r < m) {
                    sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                     sycl::access::address_space::global_space> a(csrRowPtr[r + 1]);
                    a.fetch_add(1);
                }
            });
            q->single_task(ev1, [=]() {
                csrRowPtr[0] = base;
                for (int i = 0; i < m; ++i) {
                    csrRowPtr[i + 1] += csrRowPtr[i];
                }
            }).wait();
        } else {
            q->fill<int>(csrRowPtr, base, static_cast<size_t>(m) + 1, ev0).wait();
        }
        return CUSPARSE_STATUS_SUCCESS;
    }

    std::vector<int> rows;
    read_array(*q, cooRowInd, static_cast<size_t>(nnz), rows);
    std::vector<int> rp(static_cast<size_t>(m) + 1, base);
    for (int i = 0; i < nnz; ++i) {
        int r = rows[static_cast<size_t>(i)] - base;
        if (r >= 0 && r < m) rp[static_cast<size_t>(r) + 1]++;
    }
    for (int i = 0; i < m; ++i) rp[static_cast<size_t>(i) + 1] += rp[static_cast<size_t>(i)] - base;
    write_array(*q, csrRowPtr, rp.data(), rp.size());
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseXcsr2coo(
    cusparseHandle_t handle, const int* csrRowPtr, int nnz, int m, int* cooRowInd, cusparseIndexBase_t idxBase)
{
    if (!handle || !csrRowPtr || m < 0 || nnz < 0) return CUSPARSE_STATUS_INVALID_VALUE;
    if (nnz > 0 && !cooRowInd) return CUSPARSE_STATUS_INVALID_VALUE;
    auto* q = get_queue(handle);
    if (!q) return CUSPARSE_STATUS_NOT_INITIALIZED;
    const int base = (idxBase == CUSPARSE_INDEX_BASE_ONE) ? 1 : 0;

    if (nnz == 0) return CUSPARSE_STATUS_SUCCESS;
    if (is_usm_ptr(csrRowPtr) && is_usm_ptr(cooRowInd)) {
        q->parallel_for(sycl::range<1>(static_cast<size_t>(m)), [=](sycl::id<1> idx) {
            const int r = static_cast<int>(idx[0]);
            const int start = csrRowPtr[r] - base;
            const int end = csrRowPtr[r + 1] - base;
            for (int k = start; k < end; ++k) {
                cooRowInd[k] = r + base;
            }
        }).wait();
        return CUSPARSE_STATUS_SUCCESS;
    }

    std::vector<int> rp;
    read_array(*q, csrRowPtr, static_cast<size_t>(m) + 1, rp);
    std::vector<int> rows(static_cast<size_t>(nnz), base);
    for (int r = 0; r < m; ++r) {
        for (int k = rp[static_cast<size_t>(r)] - base; k < rp[static_cast<size_t>(r) + 1] - base; ++k) {
            if (k >= 0 && k < nnz) rows[static_cast<size_t>(k)] = r + base;
        }
    }
    write_array(*q, cooRowInd, rows.data(), rows.size());
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseCreateIdentityPermutation(cusparseHandle_t handle, int n, int* p) {
    if (!handle || n < 0 || (n > 0 && !p)) return CUSPARSE_STATUS_INVALID_VALUE;
    if (n == 0) return CUSPARSE_STATUS_SUCCESS;
    auto* q = get_queue(handle);
    if (!q) return CUSPARSE_STATUS_NOT_INITIALIZED;
    if (is_usm_ptr(p)) {
        q->parallel_for(sycl::range<1>(static_cast<size_t>(n)), [=](sycl::id<1> idx) {
            p[idx[0]] = static_cast<int>(idx[0]);
        }).wait();
        return CUSPARSE_STATUS_SUCCESS;
    }
    std::vector<int> tmp(static_cast<size_t>(n));
    std::iota(tmp.begin(), tmp.end(), 0);
    write_array(*q, p, tmp.data(), tmp.size());
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseXcoosort_bufferSizeExt(
    cusparseHandle_t handle, int m, int n, int nnz, const int* cooRows, const int* cooCols, size_t* pBufferSizeInBytes)
{
    (void)m; (void)n; (void)nnz; (void)cooRows; (void)cooCols;
    if (!handle || !pBufferSizeInBytes) return CUSPARSE_STATUS_INVALID_VALUE;
    *pBufferSizeInBytes = 0;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseXcoosortByRow(
    cusparseHandle_t handle, int m, int n, int nnz, int* cooRows, int* cooCols, int* P, void* pBuffer)
{
    (void)m; (void)n; (void)pBuffer;
    if (!handle || nnz < 0) return CUSPARSE_STATUS_INVALID_VALUE;
    if (nnz == 0) return CUSPARSE_STATUS_SUCCESS;
    if (!cooRows || !cooCols) return CUSPARSE_STATUS_INVALID_VALUE;
    auto* q = get_queue(handle);
    if (!q) return CUSPARSE_STATUS_NOT_INITIALIZED;
    std::vector<int> r, c, p;
    read_array(*q, cooRows, static_cast<size_t>(nnz), r);
    read_array(*q, cooCols, static_cast<size_t>(nnz), c);
    if (P) read_array(*q, P, static_cast<size_t>(nnz), p);
    std::vector<size_t> order(static_cast<size_t>(nnz));
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return (r[a] != r[b]) ? (r[a] < r[b]) : (c[a] < c[b]);
    });
    std::vector<int> r2(order.size()), c2(order.size()), p2(P ? order.size() : 0);
    for (size_t i = 0; i < order.size(); ++i) {
        r2[i] = r[order[i]];
        c2[i] = c[order[i]];
        if (P) p2[i] = p[order[i]];
    }
    write_array(*q, cooRows, r2.data(), r2.size());
    write_array(*q, cooCols, c2.data(), c2.size());
    if (P) write_array(*q, P, p2.data(), p2.size());
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseXcsrsort_bufferSizeExt(
    cusparseHandle_t handle, int m, int n, int nnz, const int* csrRowPtr, const int* csrColInd, size_t* pBufferSizeInBytes)
{
    (void)m; (void)n; (void)nnz; (void)csrRowPtr; (void)csrColInd;
    if (!handle || !pBufferSizeInBytes) return CUSPARSE_STATUS_INVALID_VALUE;
    *pBufferSizeInBytes = 0;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseXcsrsort(
    cusparseHandle_t handle, int m, int n, int nnz, const cusparseMatDescr_t descrA,
    const int* csrRowPtr, int* csrColInd, int* P, void* pBuffer)
{
    (void)n; (void)pBuffer;
    if (!handle || !descrA || m < 0 || nnz < 0) return CUSPARSE_STATUS_INVALID_VALUE;
    if (nnz == 0) return CUSPARSE_STATUS_SUCCESS;
    if (!csrRowPtr || !csrColInd) return CUSPARSE_STATUS_INVALID_VALUE;
    auto* q = get_queue(handle);
    if (!q) return CUSPARSE_STATUS_NOT_INITIALIZED;
    const int b = (descrA->index_base == CUSPARSE_INDEX_BASE_ONE) ? 1 : 0;
    std::vector<int> rp, ci, p;
    read_array(*q, csrRowPtr, static_cast<size_t>(m) + 1, rp);
    read_array(*q, csrColInd, static_cast<size_t>(nnz), ci);
    if (P) read_array(*q, P, static_cast<size_t>(nnz), p);
    for (int i = 0; i < m; ++i) {
        int s = rp[static_cast<size_t>(i)] - b;
        int e = rp[static_cast<size_t>(i) + 1] - b;
        if (s < 0 || e <= s || e > nnz) continue;
        std::vector<size_t> ord(static_cast<size_t>(e - s));
        std::iota(ord.begin(), ord.end(), static_cast<size_t>(s));
        std::stable_sort(ord.begin(), ord.end(), [&](size_t x, size_t y) { return ci[x] < ci[y]; });
        std::vector<int> ct(ord.size()), pt(P ? ord.size() : 0);
        for (size_t k = 0; k < ord.size(); ++k) {
            ct[k] = ci[ord[k]];
            if (P) pt[k] = p[ord[k]];
        }
        std::copy(ct.begin(), ct.end(), ci.begin() + s);
        if (P) std::copy(pt.begin(), pt.end(), p.begin() + s);
    }
    write_array(*q, csrColInd, ci.data(), ci.size());
    if (P) write_array(*q, P, p.data(), p.size());
    return CUSPARSE_STATUS_SUCCESS;
}

// --- Legacy CSR GEAM2 ---

cusparseStatus_t cusparseXcsrgeam2Nnz(
    cusparseHandle_t handle, int m, int n,
    const cusparseMatDescr_t descrA, int nnzA, const int* csrSortedRowPtrA, const int* csrSortedColIndA,
    const cusparseMatDescr_t descrB, int nnzB, const int* csrSortedRowPtrB, const int* csrSortedColIndB,
    const cusparseMatDescr_t descrC, int* csrSortedRowPtrC, int* nnzTotalDevHostPtr, void* pBuffer)
{
    (void)pBuffer;
    if (!handle || !descrA || !descrB || !descrC) return CUSPARSE_STATUS_INVALID_VALUE;
    auto* q = get_queue(handle);
    if (!q) return CUSPARSE_STATUS_NOT_INITIALIZED;
    return host_csrgeam2_nnz(*q, m, n,
        descrA->index_base, nnzA, csrSortedRowPtrA, csrSortedColIndA,
        descrB->index_base, nnzB, csrSortedRowPtrB, csrSortedColIndB,
        descrC->index_base, csrSortedRowPtrC, nnzTotalDevHostPtr, handle->pointer_mode);
}

#define DEFINE_CSRGEAM2(Prefix, Type) \
cusparseStatus_t cusparse##Prefix##csrgeam2_bufferSizeExt( \
    cusparseHandle_t handle, int m, int n, const Type* alpha, \
    const cusparseMatDescr_t descrA, int nnzA, const Type* valA, const int* rowPtrA, const int* colIndA, \
    const Type* beta, const cusparseMatDescr_t descrB, int nnzB, const Type* valB, const int* rowPtrB, const int* colIndB, \
    const cusparseMatDescr_t descrC, const Type* valC, const int* rowPtrC, const int* colIndC, size_t* pBufferSizeInBytes) { \
    (void)m; (void)n; (void)alpha; (void)descrA; (void)nnzA; (void)valA; (void)rowPtrA; (void)colIndA; \
    (void)beta; (void)descrB; (void)nnzB; (void)valB; (void)rowPtrB; (void)colIndB; \
    (void)descrC; (void)valC; (void)rowPtrC; (void)colIndC; \
    if (!handle || !pBufferSizeInBytes) return CUSPARSE_STATUS_INVALID_VALUE; \
    *pBufferSizeInBytes = 0; \
    return CUSPARSE_STATUS_SUCCESS; \
} \
cusparseStatus_t cusparse##Prefix##csrgeam2( \
    cusparseHandle_t handle, int m, int n, const Type* alpha, \
    const cusparseMatDescr_t descrA, int nnzA, const Type* valA, const int* rowPtrA, const int* colIndA, \
    const Type* beta, const cusparseMatDescr_t descrB, int nnzB, const Type* valB, const int* rowPtrB, const int* colIndB, \
    const cusparseMatDescr_t descrC, Type* valC, const int* rowPtrC, int* colIndC, void* pBuffer) { \
    (void)pBuffer; \
    return host_csrgeam2_exec<Type>(handle, m, n, alpha, descrA, nnzA, valA, rowPtrA, colIndA, \
                                    beta, descrB, nnzB, valB, rowPtrB, colIndB, descrC, valC, rowPtrC, colIndC); \
}

DEFINE_CSRGEAM2(S, float)
DEFINE_CSRGEAM2(D, double)
DEFINE_CSRGEAM2(C, cuComplex)
DEFINE_CSRGEAM2(Z, cuDoubleComplex)

// --- Legacy BSR MV / MM ---

#define DEFINE_BSR_MV_MM(Prefix, Type) \
cusparseStatus_t cusparse##Prefix##bsrmv( \
    cusparseHandle_t handle, cusparseDirection_t dirA, cusparseOperation_t transA, \
    int mb, int nb, int nnzb, const Type* alpha, const cusparseMatDescr_t descrA, \
    const Type* bsrValA, const int* bsrRowPtrA, const int* bsrColIndA, int blockDim, \
    const Type* x, const Type* beta, Type* y) { \
    return impl_bsrmv<Type>(handle, dirA, transA, mb, nb, nnzb, alpha, descrA, bsrValA, bsrRowPtrA, bsrColIndA, blockDim, x, beta, y); \
} \
cusparseStatus_t cusparse##Prefix##bsrmm( \
    cusparseHandle_t handle, cusparseDirection_t dirA, cusparseOperation_t transA, cusparseOperation_t transB, \
    int mb, int n, int kb, int nnzb, const Type* alpha, const cusparseMatDescr_t descrA, \
    const Type* bsrValA, const int* bsrRowPtrA, const int* bsrColIndA, int blockDim, \
    const Type* B, int ldb, const Type* beta, Type* C, int ldc) { \
    return impl_bsrmm<Type>(handle, dirA, transA, transB, mb, n, kb, nnzb, alpha, descrA, bsrValA, bsrRowPtrA, bsrColIndA, blockDim, B, ldb, beta, C, ldc); \
}

DEFINE_BSR_MV_MM(S, float)
DEFINE_BSR_MV_MM(D, double)
DEFINE_BSR_MV_MM(C, cuComplex)
DEFINE_BSR_MV_MM(Z, cuDoubleComplex)

// --- Legacy BSR SV2 ---

cusparseStatus_t cusparseCreateBsrsv2Info(bsrsv2Info_t* info) {
    if (!info) return CUSPARSE_STATUS_INVALID_VALUE;
    *info = new (std::nothrow) bsrsv2Info();
    return *info ? CUSPARSE_STATUS_SUCCESS : CUSPARSE_STATUS_ALLOC_FAILED;
}

cusparseStatus_t cusparseDestroyBsrsv2Info(bsrsv2Info_t info) {
    if (!info) return CUSPARSE_STATUS_INVALID_VALUE;
    delete info;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseXbsrsv2_zeroPivot(cusparseHandle_t handle, bsrsv2Info_t info, int* position) {
    if (!handle || !info || !position) return CUSPARSE_STATUS_INVALID_VALUE;
    auto* q = get_queue(handle);
    if (!q) return CUSPARSE_STATUS_NOT_INITIALIZED;
    int zp = info->zero_pivot;
    if (handle->pointer_mode == CUSPARSE_POINTER_MODE_DEVICE || is_device_ptr(position)) {
        q->memcpy(position, &zp, sizeof(int)).wait();
    } else {
        *position = zp;
    }
    return (zp >= 0) ? CUSPARSE_STATUS_ZERO_PIVOT : CUSPARSE_STATUS_SUCCESS;
}

#define DEFINE_BSRSV2(Prefix, Type) \
cusparseStatus_t cusparse##Prefix##bsrsv2_bufferSize( \
    cusparseHandle_t handle, cusparseDirection_t dirA, cusparseOperation_t transA, \
    int mb, int nnzb, cusparseMatDescr_t descrA, Type* bsrValA, const int* bsrRowPtrA, const int* bsrColIndA, \
    int blockDim, bsrsv2Info_t info, int* pBufferSize) { \
    (void)dirA; (void)transA; (void)mb; (void)nnzb; (void)descrA; (void)bsrValA; (void)bsrRowPtrA; (void)bsrColIndA; \
    (void)blockDim; (void)info; \
    if (!handle || !pBufferSize) return CUSPARSE_STATUS_INVALID_VALUE; \
    *pBufferSize = 0; \
    return CUSPARSE_STATUS_SUCCESS; \
} \
cusparseStatus_t cusparse##Prefix##bsrsv2_analysis( \
    cusparseHandle_t handle, cusparseDirection_t dirA, cusparseOperation_t transA, \
    int mb, int nnzb, const cusparseMatDescr_t descrA, const Type* bsrValA, const int* bsrRowPtrA, const int* bsrColIndA, \
    int blockDim, bsrsv2Info_t info, cusparseSolvePolicy_t policy, void* pBuffer) { \
    (void)dirA; (void)transA; (void)mb; (void)nnzb; (void)descrA; (void)bsrValA; (void)bsrRowPtrA; (void)bsrColIndA; \
    (void)blockDim; (void)policy; (void)pBuffer; \
    if (!handle || !info) return CUSPARSE_STATUS_INVALID_VALUE; \
    info->analyzed = true; info->zero_pivot = -1; \
    return CUSPARSE_STATUS_SUCCESS; \
} \
cusparseStatus_t cusparse##Prefix##bsrsv2_solve( \
    cusparseHandle_t handle, cusparseDirection_t dirA, cusparseOperation_t transA, \
    int mb, int nnzb, const Type* alpha, const cusparseMatDescr_t descrA, const Type* bsrValA, const int* bsrRowPtrA, const int* bsrColIndA, \
    int blockDim, bsrsv2Info_t info, const Type* f, Type* x, cusparseSolvePolicy_t policy, void* pBuffer) { \
    (void)policy; (void)pBuffer; \
    return impl_bsrsv2_solve<Type>(handle, dirA, transA, mb, nnzb, alpha, descrA, bsrValA, bsrRowPtrA, bsrColIndA, blockDim, info, f, x); \
}

DEFINE_BSRSV2(S, float)
DEFINE_BSRSV2(D, double)
DEFINE_BSRSV2(C, cuComplex)
DEFINE_BSRSV2(Z, cuDoubleComplex)

// --- Legacy BSR SM2 ---

cusparseStatus_t cusparseCreateBsrsm2Info(bsrsm2Info_t* info) {
    if (!info) return CUSPARSE_STATUS_INVALID_VALUE;
    *info = new (std::nothrow) bsrsm2Info();
    return *info ? CUSPARSE_STATUS_SUCCESS : CUSPARSE_STATUS_ALLOC_FAILED;
}

cusparseStatus_t cusparseDestroyBsrsm2Info(bsrsm2Info_t info) {
    if (!info) return CUSPARSE_STATUS_INVALID_VALUE;
    delete info;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseXbsrsm2_zeroPivot(cusparseHandle_t handle, bsrsm2Info_t info, int* position) {
    if (!handle || !info || !position) return CUSPARSE_STATUS_INVALID_VALUE;
    auto* q = get_queue(handle);
    if (!q) return CUSPARSE_STATUS_NOT_INITIALIZED;
    int zp = info->zero_pivot;
    if (handle->pointer_mode == CUSPARSE_POINTER_MODE_DEVICE || is_device_ptr(position)) {
        q->memcpy(position, &zp, sizeof(int)).wait();
    } else {
        *position = zp;
    }
    return (zp >= 0) ? CUSPARSE_STATUS_ZERO_PIVOT : CUSPARSE_STATUS_SUCCESS;
}

#define DEFINE_BSRSM2(Prefix, Type) \
cusparseStatus_t cusparse##Prefix##bsrsm2_bufferSize( \
    cusparseHandle_t handle, cusparseDirection_t dirA, cusparseOperation_t transA, cusparseOperation_t transX, \
    int mb, int nrhs, int nnzb, const cusparseMatDescr_t descrA, Type* bsrValA, const int* bsrRowPtrA, const int* bsrColIndA, \
    int blockDim, bsrsm2Info_t info, int* pBufferSize) { \
    (void)dirA; (void)transA; (void)transX; (void)mb; (void)nrhs; (void)nnzb; (void)descrA; (void)bsrValA; (void)bsrRowPtrA; (void)bsrColIndA; \
    (void)blockDim; (void)info; \
    if (!handle || !pBufferSize) return CUSPARSE_STATUS_INVALID_VALUE; \
    *pBufferSize = 0; \
    return CUSPARSE_STATUS_SUCCESS; \
} \
cusparseStatus_t cusparse##Prefix##bsrsm2_analysis( \
    cusparseHandle_t handle, cusparseDirection_t dirA, cusparseOperation_t transA, cusparseOperation_t transX, \
    int mb, int nrhs, int nnzb, const cusparseMatDescr_t descrA, const Type* bsrValA, const int* bsrRowPtrA, const int* bsrColIndA, \
    int blockDim, bsrsm2Info_t info, cusparseSolvePolicy_t policy, void* pBuffer) { \
    (void)dirA; (void)transA; (void)transX; (void)mb; (void)nrhs; (void)nnzb; (void)descrA; (void)bsrValA; (void)bsrRowPtrA; (void)bsrColIndA; \
    (void)blockDim; (void)policy; (void)pBuffer; \
    if (!handle || !info) return CUSPARSE_STATUS_INVALID_VALUE; \
    info->analyzed = true; info->zero_pivot = -1; \
    return CUSPARSE_STATUS_SUCCESS; \
} \
cusparseStatus_t cusparse##Prefix##bsrsm2_solve( \
    cusparseHandle_t handle, cusparseDirection_t dirA, cusparseOperation_t transA, cusparseOperation_t transX, \
    int mb, int nrhs, int nnzb, const Type* alpha, const cusparseMatDescr_t descrA, const Type* bsrValA, const int* bsrRowPtrA, const int* bsrColIndA, \
    int blockDim, bsrsm2Info_t info, const Type* B, int ldb, Type* X, int ldx, cusparseSolvePolicy_t policy, void* pBuffer) { \
    (void)policy; (void)pBuffer; \
    return impl_bsrsm2_solve<Type>(handle, dirA, transA, transX, mb, nrhs, nnzb, alpha, descrA, bsrValA, bsrRowPtrA, bsrColIndA, blockDim, info, B, ldb, X, ldx); \
}

DEFINE_BSRSM2(S, float)
DEFINE_BSRSM2(D, double)
DEFINE_BSRSM2(C, cuComplex)
DEFINE_BSRSM2(Z, cuDoubleComplex)

cusparseStatus_t cusparseCsrGet(void* d, void* rows, void* cols, void* nnz, void* rowOff, void* colInd, void* vals, void* rowType, void* colType, void* idxBase, void* valType) {
    auto* s = static_cast<cusparseSpMatDescr_t>(d);
    if (!s || !rows || !cols || !nnz || !rowOff || !colInd || !vals || !rowType || !colType || !idxBase || !valType)
        return CUSPARSE_STATUS_INVALID_VALUE;
    put_val<int64_t>(rows, s->rows); put_val<int64_t>(cols, s->cols); put_val<int64_t>(nnz, s->nnz);
    put_val<void*>(rowOff, s->ptr1); put_val<void*>(colInd, s->ptr2); put_val<void*>(vals, s->values);
    put_val<int>(rowType, s->row_idx_type); put_val<int>(colType, s->col_idx_type);
    put_val<int>(idxBase, s->index_base); put_val<int>(valType, s->value_type);
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseCooGet(void* d, void* rows, void* cols, void* nnz, void* rowInd, void* colInd, void* vals, void* idxType, void* idxBase, void* valType) {
    auto* s = static_cast<cusparseSpMatDescr_t>(d);
    if (!s || !rows || !cols || !nnz || !rowInd || !colInd || !vals || !idxType || !idxBase || !valType)
        return CUSPARSE_STATUS_INVALID_VALUE;
    put_val<int64_t>(rows, s->rows); put_val<int64_t>(cols, s->cols); put_val<int64_t>(nnz, s->nnz);
    put_val<void*>(rowInd, s->ptr1); put_val<void*>(colInd, s->ptr2); put_val<void*>(vals, s->values);
    put_val<int>(idxType, s->row_idx_type); put_val<int>(idxBase, s->index_base); put_val<int>(valType, s->value_type);
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseDnVecGet(void* d, void* size, void* values, void* valueType) {
    auto* s = static_cast<cusparseDnVecDescr_t>(d);
    if (!s || !size || !values || !valueType) return CUSPARSE_STATUS_INVALID_VALUE;
    put_val<int64_t>(size, s->size); put_val<void*>(values, s->values); put_val<int>(valueType, s->value_type);
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseDnMatGet(void* d, void* rows, void* cols, void* ld, void* values, void* valueType, void* order) {
    auto* s = static_cast<cusparseDnMatDescr_t>(d);
    if (!s || !rows || !cols || !ld || !values || !valueType || !order) return CUSPARSE_STATUS_INVALID_VALUE;
    put_val<int64_t>(rows, s->rows); put_val<int64_t>(cols, s->cols); put_val<int64_t>(ld, s->ld);
    put_val<void*>(values, s->values); put_val<int>(valueType, s->value_type); put_val<int>(order, s->order);
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseDnMatGetStridedBatch(void* d, int* batchCount, void* batchStride) {
    auto* s = static_cast<cusparseDnMatDescr_t>(d);
    if (!s || !batchCount || !batchStride) return CUSPARSE_STATUS_INVALID_VALUE;
    *batchCount = s->batch_count; put_val<int64_t>(batchStride, s->batch_stride);
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseSpMatGetIndexBase(void* d, void* idxBase) {
    if (!d || !idxBase) return CUSPARSE_STATUS_INVALID_VALUE;
    put_val<int>(idxBase, static_cast<cusparseSpMatDescr_t>(d)->index_base);
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseSpMatGetStridedBatch(void* d, int* batchCount) {
    if (!d || !batchCount) return CUSPARSE_STATUS_INVALID_VALUE;
    *batchCount = static_cast<cusparseSpMatDescr_t>(d)->batch_count;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseSpMatGetValues(void* d, void* values) {
    if (!d || !values) return CUSPARSE_STATUS_INVALID_VALUE;
    put_val<void*>(values, static_cast<cusparseSpMatDescr_t>(d)->values);
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseSpMatSetValues(void* d, void* values) {
    if (!d) return CUSPARSE_STATUS_INVALID_VALUE;
    static_cast<cusparseSpMatDescr_t>(d)->values = values;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseCreateSpVec(void* out_ptr, int64_t size, int64_t nnz, void* indices, void* values, int idxType, int idxBase, int valueType) {
    if (!out_ptr || size < 0 || nnz < 0 || nnz > size) return CUSPARSE_STATUS_INVALID_VALUE;
    auto* s = new (std::nothrow) cusparseSpVecCompat();
    if (!s) return CUSPARSE_STATUS_ALLOC_FAILED;
    s->size = size; s->nnz = nnz; s->indices = indices; s->values = values;
    s->idx_type = idxType; s->idx_base = idxBase; s->value_type = valueType;
    *static_cast<cusparseSpVecCompat**>(out_ptr) = s;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseDestroySpVec(void* d) {
    if (!d) return CUSPARSE_STATUS_INVALID_VALUE;
    delete static_cast<cusparseSpVecCompat*>(d);
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseSpVecGet(void* d, void* size, void* nnz, void* indices, void* values, void* idxType, void* idxBase, void* valueType) {
    auto* s = static_cast<cusparseSpVecCompat*>(d);
    if (!s || !size || !nnz || !indices || !values || !idxType || !idxBase || !valueType)
        return CUSPARSE_STATUS_INVALID_VALUE;
    put_val<int64_t>(size, s->size); put_val<int64_t>(nnz, s->nnz);
    put_val<void*>(indices, s->indices); put_val<void*>(values, s->values);
    put_val<int>(idxType, s->idx_type); put_val<int>(idxBase, s->idx_base);
    put_val<int>(valueType, s->value_type);
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseSpVecGetIndexBase(void* d, void* idxBase) {
    if (!d || !idxBase) return CUSPARSE_STATUS_INVALID_VALUE;
    put_val<int>(idxBase, static_cast<cusparseSpVecCompat*>(d)->idx_base);
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseSpVecGetValues(void* d, void* values) {
    if (!d || !values) return CUSPARSE_STATUS_INVALID_VALUE;
    put_val<void*>(values, static_cast<cusparseSpVecCompat*>(d)->values);
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseSpVecSetValues(void* d, void* values) {
    if (!d) return CUSPARSE_STATUS_INVALID_VALUE;
    static_cast<cusparseSpVecCompat*>(d)->values = values;
    return CUSPARSE_STATUS_SUCCESS;
}

cusparseStatus_t cusparseCbsric02(void*, int, int, int, void*, void*, void*, void*, int, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseCbsric02_analysis(void*, int, int, int, void*, void*, void*, void*, int, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseCbsric02_bufferSize(void*, int, int, int, void*, void*, void*, void*, int, void*, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseCbsrilu02(void*, int, int, int, void*, void*, void*, void*, int, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseCbsrilu02_analysis(void*, int, int, int, void*, void*, void*, void*, int, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseCbsrilu02_bufferSize(void*, int, int, int, void*, void*, void*, void*, int, void*, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseCbsrilu02_numericBoost(void*, void*, int, void*, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseCcsr2csr_compress(void*, int, int, void*, void*, void*, void*, int, void*, void*, void*, void*, uint64_t) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseCcsric02(void*, int, int, void*, void*, void*, void*, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseCcsric02_analysis(void*, int, int, void*, void*, void*, void*, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseCcsric02_bufferSize(void*, int, int, void*, void*, void*, void*, void*, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseCcsrilu02(void*, int, int, void*, void*, void*, void*, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseCcsrilu02_analysis(void*, int, int, void*, void*, void*, void*, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseCcsrilu02_bufferSize(void*, int, int, void*, void*, void*, void*, void*, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseCcsrilu02_numericBoost(void*, void*, int, void*, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseCgpsvInterleavedBatch(void*, int, int, void*, void*, void*, void*, void*, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseCgpsvInterleavedBatch_bufferSizeExt(void*, int, int, void*, void*, void*, void*, void*, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseCgtsv2(void*, int, int, void*, void*, void*, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseCgtsv2StridedBatch(void*, int, void*, void*, void*, void*, int, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseCgtsv2StridedBatch_bufferSizeExt(void*, int, void*, void*, void*, void*, int, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseCgtsv2_bufferSizeExt(void*, int, int, void*, void*, void*, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseCgtsv2_nopivot(void*, int, int, void*, void*, void*, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseCgtsv2_nopivot_bufferSizeExt(void*, int, int, void*, void*, void*, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseCgtsvInterleavedBatch(void*, int, int, void*, void*, void*, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseCgtsvInterleavedBatch_bufferSizeExt(void*, int, int, void*, void*, void*, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseCnnz(void*, int, int, int, void*, void*, int, void*, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseCnnz_compress(void*, int, void*, void*, void*, void*, void*, uint64_t) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseCreateBsric02Info(void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseCreateBsrilu02Info(void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseCreateCsric02Info(void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseCreateCsrilu02Info(void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseCsr2cscEx2(void*, int, int, int, void*, void*, void*, void*, void*, void*, int, int, int, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseCsr2cscEx2_bufferSize(void*, int, int, int, void*, void*, void*, void*, void*, void*, int, int, int, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseDbsric02(void*, int, int, int, void*, void*, void*, void*, int, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseDbsric02_analysis(void*, int, int, int, void*, void*, void*, void*, int, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseDbsric02_bufferSize(void*, int, int, int, void*, void*, void*, void*, int, void*, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseDbsrilu02(void*, int, int, int, void*, void*, void*, void*, int, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseDbsrilu02_analysis(void*, int, int, int, void*, void*, void*, void*, int, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseDbsrilu02_bufferSize(void*, int, int, int, void*, void*, void*, void*, int, void*, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseDbsrilu02_numericBoost(void*, void*, int, void*, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseDcsr2csr_compress(void*, int, int, void*, void*, void*, void*, int, void*, void*, void*, void*, double) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseDcsric02(void*, int, int, void*, void*, void*, void*, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseDcsric02_analysis(void*, int, int, void*, void*, void*, void*, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseDcsric02_bufferSize(void*, int, int, void*, void*, void*, void*, void*, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseDcsrilu02(void*, int, int, void*, void*, void*, void*, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseDcsrilu02_analysis(void*, int, int, void*, void*, void*, void*, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseDcsrilu02_bufferSize(void*, int, int, void*, void*, void*, void*, void*, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseDcsrilu02_numericBoost(void*, void*, int, void*, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseDestroyBsric02Info(void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseDestroyBsrilu02Info(void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseDestroyCsric02Info(void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseDestroyCsrilu02Info(void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseDgpsvInterleavedBatch(void*, int, int, void*, void*, void*, void*, void*, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseDgpsvInterleavedBatch_bufferSizeExt(void*, int, int, void*, void*, void*, void*, void*, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseDgtsv2(void*, int, int, void*, void*, void*, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseDgtsv2StridedBatch(void*, int, void*, void*, void*, void*, int, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseDgtsv2StridedBatch_bufferSizeExt(void*, int, void*, void*, void*, void*, int, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseDgtsv2_bufferSizeExt(void*, int, int, void*, void*, void*, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseDgtsv2_nopivot(void*, int, int, void*, void*, void*, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseDgtsv2_nopivot_bufferSizeExt(void*, int, int, void*, void*, void*, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseDgtsvInterleavedBatch(void*, int, int, void*, void*, void*, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseDgtsvInterleavedBatch_bufferSizeExt(void*, int, int, void*, void*, void*, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseDnnz(void*, int, int, int, void*, void*, int, void*, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseDnnz_compress(void*, int, void*, void*, void*, void*, void*, double) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseGather(void*, void*, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseSbsric02(void*, int, int, int, void*, void*, void*, void*, int, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseSbsric02_analysis(void*, int, int, int, void*, void*, void*, void*, int, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseSbsric02_bufferSize(void*, int, int, int, void*, void*, void*, void*, int, void*, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseSbsrilu02(void*, int, int, int, void*, void*, void*, void*, int, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseSbsrilu02_analysis(void*, int, int, int, void*, void*, void*, void*, int, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseSbsrilu02_bufferSize(void*, int, int, int, void*, void*, void*, void*, int, void*, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseSbsrilu02_numericBoost(void*, void*, int, void*, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseScsr2csr_compress(void*, int, int, void*, void*, void*, void*, int, void*, void*, void*, void*, float) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseScsric02(void*, int, int, void*, void*, void*, void*, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseScsric02_analysis(void*, int, int, void*, void*, void*, void*, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseScsric02_bufferSize(void*, int, int, void*, void*, void*, void*, void*, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseScsrilu02(void*, int, int, void*, void*, void*, void*, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseScsrilu02_analysis(void*, int, int, void*, void*, void*, void*, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseScsrilu02_bufferSize(void*, int, int, void*, void*, void*, void*, void*, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseScsrilu02_numericBoost(void*, void*, int, void*, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseSgpsvInterleavedBatch(void*, int, int, void*, void*, void*, void*, void*, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseSgpsvInterleavedBatch_bufferSizeExt(void*, int, int, void*, void*, void*, void*, void*, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseSgtsv2(void*, int, int, void*, void*, void*, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseSgtsv2StridedBatch(void*, int, void*, void*, void*, void*, int, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseSgtsv2StridedBatch_bufferSizeExt(void*, int, void*, void*, void*, void*, int, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseSgtsv2_bufferSizeExt(void*, int, int, void*, void*, void*, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseSgtsv2_nopivot(void*, int, int, void*, void*, void*, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseSgtsv2_nopivot_bufferSizeExt(void*, int, int, void*, void*, void*, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseSgtsvInterleavedBatch(void*, int, int, void*, void*, void*, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseSgtsvInterleavedBatch_bufferSizeExt(void*, int, int, void*, void*, void*, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseSnnz(void*, int, int, int, void*, void*, int, void*, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseSnnz_compress(void*, int, void*, void*, void*, void*, void*, float) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseSpVV(void*, int, void*, void*, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseSpVV_bufferSize(void*, int, void*, void*, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseXbsric02_zeroPivot(void*, void*, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseXbsrilu02_zeroPivot(void*, void*, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseXcoosortByColumn(void*, int, int, int, void*, void*, void*, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseXcscsort(void*, int, int, int, void*, void*, void*, void*, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseXcscsort_bufferSizeExt(void*, int, int, int, void*, void*, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseXcsric02_zeroPivot(void*, void*, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseXcsrilu02_zeroPivot(void*, void*, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseZbsric02(void*, int, int, int, void*, void*, void*, void*, int, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseZbsric02_analysis(void*, int, int, int, void*, void*, void*, void*, int, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseZbsric02_bufferSize(void*, int, int, int, void*, void*, void*, void*, int, void*, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseZbsrilu02(void*, int, int, int, void*, void*, void*, void*, int, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseZbsrilu02_analysis(void*, int, int, int, void*, void*, void*, void*, int, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseZbsrilu02_bufferSize(void*, int, int, int, void*, void*, void*, void*, int, void*, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseZbsrilu02_numericBoost(void*, void*, int, void*, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseZcsr2csr_compress(void*, int, int, void*, void*, void*, void*, int, void*, void*, void*, void*, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseZcsric02(void*, int, int, void*, void*, void*, void*, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseZcsric02_analysis(void*, int, int, void*, void*, void*, void*, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseZcsric02_bufferSize(void*, int, int, void*, void*, void*, void*, void*, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseZcsrilu02(void*, int, int, void*, void*, void*, void*, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseZcsrilu02_analysis(void*, int, int, void*, void*, void*, void*, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseZcsrilu02_bufferSize(void*, int, int, void*, void*, void*, void*, void*, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseZcsrilu02_numericBoost(void*, void*, int, void*, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseZgpsvInterleavedBatch(void*, int, int, void*, void*, void*, void*, void*, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseZgpsvInterleavedBatch_bufferSizeExt(void*, int, int, void*, void*, void*, void*, void*, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseZgtsv2(void*, int, int, void*, void*, void*, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseZgtsv2StridedBatch(void*, int, void*, void*, void*, void*, int, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseZgtsv2StridedBatch_bufferSizeExt(void*, int, void*, void*, void*, void*, int, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseZgtsv2_bufferSizeExt(void*, int, int, void*, void*, void*, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseZgtsv2_nopivot(void*, int, int, void*, void*, void*, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseZgtsv2_nopivot_bufferSizeExt(void*, int, int, void*, void*, void*, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseZgtsvInterleavedBatch(void*, int, int, void*, void*, void*, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseZgtsvInterleavedBatch_bufferSizeExt(void*, int, int, void*, void*, void*, void*, int, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseZnnz(void*, int, int, int, void*, void*, int, void*, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }
cusparseStatus_t cusparseZnnz_compress(void*, int, void*, void*, void*, void*, void*, void*) { return CUSPARSE_STATUS_NOT_SUPPORTED; }

} // extern "C"
