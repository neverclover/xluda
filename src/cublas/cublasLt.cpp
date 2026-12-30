#include "cublas_common.hpp"
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <memory>

using namespace a770_cublas;

namespace {

/* =========================================================================
 * Clean-room CUDA 12.x cuBLASLt ABI structures & attribute enums
 * ========================================================================= */
enum cublasLtMatmulDescAttributes_t : int {
    CUBLASLT_MATMUL_DESC_COMPUTE_TYPE                  = 0,
    CUBLASLT_MATMUL_DESC_SCALE_TYPE                    = 1,
    CUBLASLT_MATMUL_DESC_POINTER_MODE                  = 2,
    CUBLASLT_MATMUL_DESC_TRANSA                        = 3,
    CUBLASLT_MATMUL_DESC_TRANSB                        = 4,
    CUBLASLT_MATMUL_DESC_TRANSC                        = 5,
    CUBLASLT_MATMUL_DESC_FILL_MODE                     = 6,
    CUBLASLT_MATMUL_DESC_EPILOGUE                      = 7,
    CUBLASLT_MATMUL_DESC_BIAS_POINTER                  = 8,
    CUBLASLT_MATMUL_DESC_BIAS_BATCH_STRIDE             = 10,
    CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER          = 11,
    CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD               = 12,
    CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_BATCH_STRIDE     = 13,
    CUBLASLT_MATMUL_DESC_ALPHA_VECTOR_BATCH_STRIDE     = 14,
    CUBLASLT_MATMUL_DESC_SM_COUNT_TARGET               = 15,
    CUBLASLT_MATMUL_DESC_A_SCALE_POINTER               = 17,
    CUBLASLT_MATMUL_DESC_B_SCALE_POINTER               = 18,
    CUBLASLT_MATMUL_DESC_C_SCALE_POINTER               = 19,
    CUBLASLT_MATMUL_DESC_D_SCALE_POINTER               = 20,
    CUBLASLT_MATMUL_DESC_AMAX_D_POINTER                = 21,
    CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_DATA_TYPE        = 22,
    CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_SCALE_POINTER    = 23,
    CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE                = 25
};

enum cublasLtMatrixLayoutAttribute_t : int {
    CUBLASLT_MATRIX_LAYOUT_TYPE                 = 0,
    CUBLASLT_MATRIX_LAYOUT_ORDER                = 1,
    CUBLASLT_MATRIX_LAYOUT_ROWS                 = 2,
    CUBLASLT_MATRIX_LAYOUT_COLS                 = 3,
    CUBLASLT_MATRIX_LAYOUT_LD                   = 4,
    CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT          = 5,
    CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET = 6,
    CUBLASLT_MATRIX_LAYOUT_PLANE_OFFSET         = 7
};

enum cublasLtMatmulPreferenceAttributes_t : int {
    CUBLASLT_MATMUL_PREF_SEARCH_MODE            = 0,
    CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES    = 1,
    CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK  = 3,
    CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES  = 5,
    CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES  = 6,
    CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES  = 7,
    CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES  = 8,
    CUBLASLT_MATMUL_PREF_MAX_WAVES_COUNT        = 9
};

enum cublasLtMatrixTransformDescAttributes_t : int {
    CUBLASLT_MATRIX_TRANSFORM_DESC_SCALE_TYPE   = 0,
    CUBLASLT_MATRIX_TRANSFORM_DESC_POINTER_MODE = 1,
    CUBLASLT_MATRIX_TRANSFORM_DESC_TRANSA       = 2,
    CUBLASLT_MATRIX_TRANSFORM_DESC_TRANSB       = 3
};

struct cublasLtContext {
    int reserved = 0;
};

struct cublasLtMatmulDescStruct {
    int compute_type = CUBLAS_COMPUTE_32F;
    int scale_type = CUDA_R_32F;
    int pointer_mode = CUBLAS_POINTER_MODE_HOST;
    int trans_a = CUBLAS_OP_N;
    int trans_b = CUBLAS_OP_N;
    int trans_c = CUBLAS_OP_N;
    int fill_mode = 0;
    uint32_t epilogue = CUBLASLT_EPILOGUE_DEFAULT;
    const void* bias_ptr = nullptr;
    int64_t bias_batch_stride = 0;
    int bias_data_type = CUDA_R_32F;
    bool bias_data_type_set = false;
    void* epilogue_aux_ptr = nullptr;
    int64_t epilogue_aux_ld = 0;
    int64_t epilogue_aux_batch_stride = 0;
    int epilogue_aux_data_type = CUDA_R_32F;
    bool epilogue_aux_data_type_set = false;
    const void* a_scale_ptr = nullptr;
    const void* b_scale_ptr = nullptr;
    const void* c_scale_ptr = nullptr;
    const void* d_scale_ptr = nullptr;
    void* amax_d_ptr = nullptr;
    const void* aux_scale_ptr = nullptr;
    int64_t alpha_vector_batch_stride = 0;
    int sm_count_target = 0;
};

struct cublasLtMatrixLayoutStruct {
    int type = CUDA_R_32F;
    int order = CUBLASLT_ORDER_COL;
    uint64_t rows = 0;
    uint64_t cols = 0;
    int64_t ld = 0;
    int batch_count = 1;
    int64_t strided_batch_offset = 0;
    int64_t plane_offset = 0;
};

struct cublasLtMatmulPreferenceStruct {
    uint32_t search_mode = 0;
    size_t max_workspace_bytes = 0;
    uint32_t reduction_scheme_mask = 0xFFFFFFFFu;
    uint32_t min_align_a = 1;
    uint32_t min_align_b = 1;
    uint32_t min_align_c = 1;
    uint32_t min_align_d = 1;
    float max_waves_count = 0.0f;
};

struct cublasLtMatrixTransformDescStruct {
    int scale_type = CUDA_R_32F;
    int pointer_mode = CUBLAS_POINTER_MODE_HOST;
    int trans_a = CUBLAS_OP_N;
    int trans_b = CUBLAS_OP_N;
};

struct cublasLtMatmulAlgo_t {
    uint64_t data[8];
};

struct cublasLtMatmulHeuristicResult_t {
    cublasLtMatmulAlgo_t algo;
    size_t workspaceSize;
    int state;
    float wavesCount;
    int reserved[4];
};

using cublasLtHandle_t = cublasLtContext*;
using cublasLtMatmulDesc_t = cublasLtMatmulDescStruct*;
using cublasLtMatrixLayout_t = cublasLtMatrixLayoutStruct*;
using cublasLtMatmulPreference_t = cublasLtMatmulPreferenceStruct*;
using cublasLtMatrixTransformDesc_t = cublasLtMatrixTransformDescStruct*;

constexpr uint64_t kAlgoMagicOneMkl = 0xA770000100000001ULL;
constexpr uint64_t kAlgoMagicOneDnn = 0xA770000200000001ULL;

/* Helper: copy attribute bytes safely */
template <typename T>
cublasStatus_t read_attr_val(const void* buf, size_t sizeInBytes, T& dst) {
    if (!buf || sizeInBytes < sizeof(T)) return CUBLAS_STATUS_INVALID_VALUE;
    std::memcpy(&dst, buf, sizeof(T));
    return CUBLAS_STATUS_SUCCESS;
}

template <typename T>
cublasStatus_t write_attr_val(void* buf, size_t sizeInBytes, size_t* sizeWritten, const T& src) {
    if (sizeWritten) *sizeWritten = sizeof(T);
    if (!buf) return CUBLAS_STATUS_SUCCESS;
    if (sizeInBytes < sizeof(T)) return CUBLAS_STATUS_INVALID_VALUE;
    std::memcpy(buf, &src, sizeof(T));
    return CUBLAS_STATUS_SUCCESS;
}

template <typename T>
void matrix_transform_kernel(
    sycl::queue& q,
    int rows, int cols,
    float alpha, const T* A, int64_t lda, bool a_row, bool ta,
    float beta,  const T* B, int64_t ldb, bool b_row, bool tb,
    T* C, int64_t ldc, bool c_row)
{
    if (rows <= 0 || cols <= 0) return;
    q.parallel_for(sycl::range<2>(static_cast<size_t>(rows), static_cast<size_t>(cols)),
                   [=](sycl::id<2> idx) {
                       int64_t r = static_cast<int64_t>(idx[0]);
                       int64_t c = static_cast<int64_t>(idx[1]);
                       float val = 0.0f;
                       if (alpha != 0.0f && A) {
                           int64_t ar = ta ? c : r;
                           int64_t ac = ta ? r : c;
                           int64_t aidx = a_row ? (ar * lda + ac) : (ac * lda + ar);
                           val += alpha * static_cast<float>(A[aidx]);
                       }
                       if (beta != 0.0f && B) {
                           int64_t br = tb ? c : r;
                           int64_t bc = tb ? r : c;
                           int64_t bidx = b_row ? (br * ldb + bc) : (bc * ldb + br);
                           val += beta * static_cast<float>(B[bidx]);
                       }
                       int64_t cidx = c_row ? (r * ldc + c) : (c * ldc + r);
                       C[cidx] = static_cast<T>(val);
                   });
}

#define LT_TRY try {
#define LT_CATCH(fn) \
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
using FnCuStreamIsCapturingLt = int (*)(void* hStream, int* captureStatus);
using FnCuLaunchHostFuncLt = int (*)(void* hStream, void (*fn)(void*), void* userData);

struct NvcudaCaptureApiLt {
    FnCuStreamIsCapturingLt is_capturing = nullptr;
    FnCuLaunchHostFuncLt launch_host_func = nullptr;
};

const NvcudaCaptureApiLt& get_nvcuda_capture_api_lt() {
    static NvcudaCaptureApiLt api{};
    static std::atomic<bool> resolved{false};
    static std::mutex mu;
    if (resolved.load(std::memory_order_acquire)) return api;
    std::lock_guard<std::mutex> lk(mu);
    if (resolved.load(std::memory_order_relaxed)) return api;
    HMODULE hmod = GetModuleHandleA("nvcuda.dll");
    if (!hmod) return api;
    api.is_capturing = reinterpret_cast<FnCuStreamIsCapturingLt>(
        GetProcAddress(hmod, "cuStreamIsCapturing"));
    api.launch_host_func = reinterpret_cast<FnCuLaunchHostFuncLt>(
        GetProcAddress(hmod, "cuLaunchHostFunc"));
    resolved.store(true, std::memory_order_release);
    return api;
}

bool stream_is_capturing_lt(void* stream) {
    const auto& api = get_nvcuda_capture_api_lt();
    if (!api.is_capturing) return false;
    int status = 0;
    return (api.is_capturing(stream, &status) == 0 && status == 1);
}

struct CapturedLtMatmulOp {
    int device_index = 0;
    cublasLtMatmulDescStruct compute_desc;
    cublasLtMatrixLayoutStruct a_desc;
    cublasLtMatrixLayoutStruct b_desc;
    cublasLtMatrixLayoutStruct c_desc;
    cublasLtMatrixLayoutStruct d_desc;
    alignas(16) uint8_t alpha_val[16]{};
    alignas(16) uint8_t beta_val[16]{};
    const void* alpha_dev = nullptr;
    const void* beta_dev = nullptr;
    const void* A = nullptr;
    const void* B = nullptr;
    const void* C = nullptr;
    void* D = nullptr;
};

std::mutex g_captured_lt_ops_mtx;
std::vector<std::unique_ptr<CapturedLtMatmulOp>> g_captured_lt_ops;

cublasStatus_t execute_lt_matmul(
    sycl::queue& q,
    const cublasLtMatmulDescStruct& computeDesc,
    const void* alpha,
    const void* A, const cublasLtMatrixLayoutStruct& Adesc,
    const void* B, const cublasLtMatrixLayoutStruct& Bdesc,
    const void* beta,
    const void* C, const cublasLtMatrixLayoutStruct& Cdesc,
    void* D, const cublasLtMatrixLayoutStruct& Ddesc)
{
    int transA = computeDesc.trans_a;
    int transB = computeDesc.trans_b;
    uint32_t epilogue = computeDesc.epilogue;
    const void* bias_ptr = computeDesc.bias_ptr;
    int bias_dt = computeDesc.bias_data_type_set ? computeDesc.bias_data_type : Ddesc.type;

    int64_t m = static_cast<int64_t>(Ddesc.rows);
    int64_t n = static_cast<int64_t>(Ddesc.cols);
    int64_t k = (transA == CUBLAS_OP_N) ? static_cast<int64_t>(Adesc.cols)
                                        : static_cast<int64_t>(Adesc.rows);

    int64_t batch = (std::max)({1, Adesc.batch_count, Bdesc.batch_count, Cdesc.batch_count, Ddesc.batch_count});
    int64_t strideA = Adesc.strided_batch_offset;
    int64_t strideB = Bdesc.strided_batch_offset;
    int64_t strideC = Cdesc.strided_batch_offset;
    int64_t strideD = Ddesc.strided_batch_offset;

    float alpha_f = read_scalar_as_f32(q, alpha, computeDesc.scale_type, computeDesc.pointer_mode);
    float beta_f  = read_scalar_as_f32(q, beta,  computeDesc.scale_type, computeDesc.pointer_mode);

    bool a_row = (Adesc.order == CUBLASLT_ORDER_ROW);
    bool b_row = (Bdesc.order == CUBLASLT_ORDER_ROW);
    bool c_row = (Cdesc.order == CUBLASLT_ORDER_ROW);
    bool d_row = (Ddesc.order == CUBLASLT_ORDER_ROW);

    if (m <= 0 || n <= 0) return CUBLAS_STATUS_SUCCESS;

    /* Copy C -> D when separate output buffer and beta != 0 */
    if (D != C && C != nullptr && beta_f != 0.0f) {
        size_t elem_sz = cuda_data_type_size(Ddesc.type);
        if (Cdesc.type == Ddesc.type && c_row == d_row && elem_sz > 0) {
            for (int64_t b = 0; b < batch; ++b) {
                auto* dst_b = static_cast<uint8_t*>(D) + b * strideD * static_cast<int64_t>(elem_sz);
                auto* src_b = static_cast<const uint8_t*>(C) + b * strideC * static_cast<int64_t>(elem_sz);
                copy_matrix_2d(q, dst_b, Ddesc.ld, src_b, Cdesc.ld, m, n, d_row, elem_sz);
            }
        }
    }

    /* Handle k == 0 or alpha == 0 cleanly */
    if (k == 0 || alpha_f == 0.0f) {
        if (epilogue == CUBLASLT_EPILOGUE_DEFAULT && bias_ptr == nullptr) {
            size_t elem_sz = cuda_data_type_size(Ddesc.type);
            for (int64_t b = 0; b < batch; ++b) {
                void* dst_b = static_cast<uint8_t*>(D) + b * strideD * static_cast<int64_t>(elem_sz);
                scale_matrix_untyped(q, dst_b, Ddesc.type, m, n, Ddesc.ld, d_row, beta_f);
            }
            return CUBLAS_STATUS_SUCCESS;
        }
    }

    bool same_order = (a_row == b_row) && (b_row == d_row) && (c_row == d_row);
    bool is_default_epilogue = (epilogue == CUBLASLT_EPILOGUE_DEFAULT) && (bias_ptr == nullptr);
    bool matching_onemkl_types =
        (Adesc.type == Bdesc.type && Bdesc.type == Ddesc.type && Cdesc.type == Ddesc.type) &&
        (Adesc.type == CUDA_R_32F || Adesc.type == CUDA_R_16F || Adesc.type == CUDA_R_16BF);

    bool is_half_or_bf16 = (Ddesc.type == CUDA_R_16F || Ddesc.type == CUDA_R_16BF);
    bool use_onemkl_fast = is_default_epilogue && same_order && matching_onemkl_types &&
                           computeDesc.compute_type != CUBLAS_COMPUTE_32F_PEDANTIC &&
                           !(is_half_or_bf16 && prefer_dnnl_half_gemm(m, n, k));

    if (use_onemkl_fast) {
        int64_t gm = d_row ? n : m;
        int64_t gn = d_row ? m : n;
        int64_t gk = k;
        auto ta = to_mkl_trans(d_row ? transB : transA);
        auto tb = to_mkl_trans(d_row ? transA : transB);
        const void* gA = d_row ? B : A;
        const void* gB = d_row ? A : B;
        int64_t glda = d_row ? Bdesc.ld : Adesc.ld;
        int64_t gldb = d_row ? Adesc.ld : Bdesc.ld;
        int64_t gldd = Ddesc.ld;
        int64_t gsA = d_row ? strideB : strideA;
        int64_t gsB = d_row ? strideA : strideB;
        int64_t gsD = strideD;

        if (batch == 1) {
            if (Ddesc.type == CUDA_R_32F) {
                oneapi::mkl::blas::column_major::gemm(
                    q, ta, tb, gm, gn, gk,
                    alpha_f, static_cast<const float*>(gA), glda,
                    static_cast<const float*>(gB), gldb,
                    beta_f, static_cast<float*>(D), gldd);
                return CUBLAS_STATUS_SUCCESS;
            }
            if (Ddesc.type == CUDA_R_16F) {
                oneapi::mkl::blas::column_major::gemm(
                    q, ta, tb, gm, gn, gk,
                    static_cast<sycl::half>(alpha_f), static_cast<const sycl::half*>(gA), glda,
                    static_cast<const sycl::half*>(gB), gldb,
                    static_cast<sycl::half>(beta_f), static_cast<sycl::half*>(D), gldd);
                return CUBLAS_STATUS_SUCCESS;
            }
            if (Ddesc.type == CUDA_R_16BF) {
                oneapi::mkl::blas::column_major::gemm(
                    q, ta, tb, gm, gn, gk,
                    alpha_f, static_cast<const oneapi::mkl::bfloat16*>(gA), glda,
                    static_cast<const oneapi::mkl::bfloat16*>(gB), gldb,
                    beta_f, static_cast<oneapi::mkl::bfloat16*>(D), gldd);
                return CUBLAS_STATUS_SUCCESS;
            }
        } else {
            if (Ddesc.type == CUDA_R_32F) {
                oneapi::mkl::blas::column_major::gemm_batch(
                    q, ta, tb, gm, gn, gk,
                    alpha_f, static_cast<const float*>(gA), glda, gsA,
                    static_cast<const float*>(gB), gldb, gsB,
                    beta_f, static_cast<float*>(D), gldd, gsD, batch);
                return CUBLAS_STATUS_SUCCESS;
            }
            if (Ddesc.type == CUDA_R_16F) {
                oneapi::mkl::blas::column_major::gemm_batch(
                    q, ta, tb, gm, gn, gk,
                    static_cast<sycl::half>(alpha_f), static_cast<const sycl::half*>(gA), glda, gsA,
                    static_cast<const sycl::half*>(gB), gldb, gsB,
                    static_cast<sycl::half>(beta_f), static_cast<sycl::half*>(D), gldd, gsD, batch);
                return CUBLAS_STATUS_SUCCESS;
            }
            if (Ddesc.type == CUDA_R_16BF) {
                oneapi::mkl::blas::column_major::gemm_batch(
                    q, ta, tb, gm, gn, gk,
                    alpha_f, static_cast<const oneapi::mkl::bfloat16*>(gA), glda, gsA,
                    static_cast<const oneapi::mkl::bfloat16*>(gB), gldb, gsB,
                    beta_f, static_cast<oneapi::mkl::bfloat16*>(D), gldd, gsD, batch);
                return CUBLAS_STATUS_SUCCESS;
            }
        }
    }

    DnnlEngineCache::instance().execute_matmul(
        q, m, n, k,
        Adesc.type, A, Adesc.ld, transA != CUBLAS_OP_N, a_row ? 1 : 0,
        Bdesc.type, B, Bdesc.ld, transB != CUBLAS_OP_N, b_row ? 1 : 0,
        Ddesc.type, D, Ddesc.ld, d_row ? 1 : 0,
        batch, strideA, strideB, strideD,
        alpha_f, beta_f,
        bias_ptr, bias_dt, epilogue);

    bool wants_aux = (epilogue == CUBLASLT_EPILOGUE_GELU_AUX ||
                      epilogue == CUBLASLT_EPILOGUE_GELU_AUX_BIAS ||
                      epilogue == CUBLASLT_EPILOGUE_RELU_AUX ||
                      epilogue == CUBLASLT_EPILOGUE_RELU_AUX_BIAS);
    if (wants_aux && computeDesc.epilogue_aux_ptr != nullptr) {
        int aux_dt = computeDesc.epilogue_aux_data_type_set
            ? computeDesc.epilogue_aux_data_type
            : Ddesc.type;
        int64_t aux_ld = (computeDesc.epilogue_aux_ld > 0)
            ? computeDesc.epilogue_aux_ld
            : Ddesc.ld;
        compute_gelu_aux_kernel(q, computeDesc.epilogue_aux_ptr, aux_dt, aux_ld,
                                D, Ddesc.type, Ddesc.ld, m, n, d_row);
    }

    return CUBLAS_STATUS_SUCCESS;
}

void replay_captured_lt_matmul(void* userData) {
    auto* op = static_cast<CapturedLtMatmulOp*>(userData);
    if (!op) return;
    a770_stream_t def_stream = a770_get_default_stream(op->device_index);
    sycl::queue* q = static_cast<sycl::queue*>(a770_get_sycl_queue(def_stream));
    if (!q) return;
    const void* aptr = (op->compute_desc.pointer_mode == CUBLAS_POINTER_MODE_DEVICE) ? op->alpha_dev : op->alpha_val;
    const void* bptr = (op->compute_desc.pointer_mode == CUBLAS_POINTER_MODE_DEVICE) ? op->beta_dev : op->beta_val;
    try {
        execute_lt_matmul(*q, op->compute_desc, aptr,
                          op->A, op->a_desc, op->B, op->b_desc,
                          bptr, op->C, op->c_desc, op->D, op->d_desc);
        q->wait();
    } catch (const std::exception& e) {
        A770_WARN("replay_captured_lt_matmul exception: %s", e.what());
    }
}

} // anonymous namespace

extern "C" {

/* =========================================================================
 * Handle & Version
 * ========================================================================= */
cublasStatus_t cublasLtCreate(cublasLtHandle_t* lightHandle) {
    LT_TRY
    if (!lightHandle) return CUBLAS_STATUS_INVALID_VALUE;
    if (a770_init() != 0) return CUBLAS_STATUS_NOT_INITIALIZED;
    auto* h = new (std::nothrow) cublasLtContext();
    if (!h) return CUBLAS_STATUS_ALLOC_FAILED;
    *lightHandle = h;
    A770_TRACE("cublasLtCreate -> %p", static_cast<void*>(h));
    return CUBLAS_STATUS_SUCCESS;
    LT_CATCH("cublasLtCreate")
}

cublasStatus_t cublasLtDestroy(cublasLtHandle_t lightHandle) {
    LT_TRY
    if (!lightHandle) return CUBLAS_STATUS_INVALID_VALUE;
    delete lightHandle;
    return CUBLAS_STATUS_SUCCESS;
    LT_CATCH("cublasLtDestroy")
}

size_t cublasLtGetVersion(void) {
    return static_cast<size_t>(CUBLAS_VERSION_VALUE);
}

cublasStatus_t cublasLtGetProperty(int type, int* value) {
    if (!value) return CUBLAS_STATUS_INVALID_VALUE;
    switch (type) {
        case MAJOR_VERSION: *value = 12; return CUBLAS_STATUS_SUCCESS;
        case MINOR_VERSION: *value = 4;  return CUBLAS_STATUS_SUCCESS;
        case PATCH_LEVEL:   *value = 0;  return CUBLAS_STATUS_SUCCESS;
        default:            return CUBLAS_STATUS_INVALID_VALUE;
    }
}

/* =========================================================================
 * Matmul Descriptor
 * ========================================================================= */
cublasStatus_t cublasLtMatmulDescCreate(
    cublasLtMatmulDesc_t* matmulDesc, int computeType, int scaleType)
{
    if (!matmulDesc) return CUBLAS_STATUS_INVALID_VALUE;
    auto* d = new (std::nothrow) cublasLtMatmulDescStruct();
    if (!d) return CUBLAS_STATUS_ALLOC_FAILED;
    d->compute_type = computeType;
    d->scale_type = scaleType;
    *matmulDesc = d;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulDescDestroy(cublasLtMatmulDesc_t matmulDesc) {
    if (!matmulDesc) return CUBLAS_STATUS_INVALID_VALUE;
    delete matmulDesc;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulDescSetAttribute(
    cublasLtMatmulDesc_t matmulDesc, int attr,
    const void* buf, size_t sizeInBytes)
{
    if (!matmulDesc) return CUBLAS_STATUS_INVALID_VALUE;
    switch (attr) {
        case CUBLASLT_MATMUL_DESC_COMPUTE_TYPE: return read_attr_val(buf, sizeInBytes, matmulDesc->compute_type);
        case CUBLASLT_MATMUL_DESC_SCALE_TYPE:   return read_attr_val(buf, sizeInBytes, matmulDesc->scale_type);
        case CUBLASLT_MATMUL_DESC_POINTER_MODE: return read_attr_val(buf, sizeInBytes, matmulDesc->pointer_mode);
        case CUBLASLT_MATMUL_DESC_TRANSA:
        case CUBLASLT_MATMUL_DESC_TRANSB:
        case CUBLASLT_MATMUL_DESC_TRANSC: {
            int op = 0;
            auto st = read_attr_val(buf, sizeInBytes, op);
            if (st != CUBLAS_STATUS_SUCCESS) return st;
            if (!is_valid_op(op)) return CUBLAS_STATUS_INVALID_VALUE;
            if (attr == CUBLASLT_MATMUL_DESC_TRANSA)      matmulDesc->trans_a = op;
            else if (attr == CUBLASLT_MATMUL_DESC_TRANSB) matmulDesc->trans_b = op;
            else                                          matmulDesc->trans_c = op;
            return CUBLAS_STATUS_SUCCESS;
        }
        case CUBLASLT_MATMUL_DESC_FILL_MODE:    return read_attr_val(buf, sizeInBytes, matmulDesc->fill_mode);
        case CUBLASLT_MATMUL_DESC_EPILOGUE:     return read_attr_val(buf, sizeInBytes, matmulDesc->epilogue);
        case CUBLASLT_MATMUL_DESC_BIAS_POINTER: return read_attr_val(buf, sizeInBytes, matmulDesc->bias_ptr);
        case CUBLASLT_MATMUL_DESC_BIAS_BATCH_STRIDE: return read_attr_val(buf, sizeInBytes, matmulDesc->bias_batch_stride);
        case CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE: {
            auto st = read_attr_val(buf, sizeInBytes, matmulDesc->bias_data_type);
            if (st == CUBLAS_STATUS_SUCCESS) matmulDesc->bias_data_type_set = true;
            return st;
        }
        case CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER: return read_attr_val(buf, sizeInBytes, matmulDesc->epilogue_aux_ptr);
        case CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD:      return read_attr_val(buf, sizeInBytes, matmulDesc->epilogue_aux_ld);
        case CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_BATCH_STRIDE: return read_attr_val(buf, sizeInBytes, matmulDesc->epilogue_aux_batch_stride);
        case CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_DATA_TYPE: {
            auto st = read_attr_val(buf, sizeInBytes, matmulDesc->epilogue_aux_data_type);
            if (st == CUBLAS_STATUS_SUCCESS) matmulDesc->epilogue_aux_data_type_set = true;
            return st;
        }
        case CUBLASLT_MATMUL_DESC_ALPHA_VECTOR_BATCH_STRIDE: return read_attr_val(buf, sizeInBytes, matmulDesc->alpha_vector_batch_stride);
        case CUBLASLT_MATMUL_DESC_SM_COUNT_TARGET:      return read_attr_val(buf, sizeInBytes, matmulDesc->sm_count_target);
        case CUBLASLT_MATMUL_DESC_A_SCALE_POINTER:      return read_attr_val(buf, sizeInBytes, matmulDesc->a_scale_ptr);
        case CUBLASLT_MATMUL_DESC_B_SCALE_POINTER:      return read_attr_val(buf, sizeInBytes, matmulDesc->b_scale_ptr);
        case CUBLASLT_MATMUL_DESC_C_SCALE_POINTER:      return read_attr_val(buf, sizeInBytes, matmulDesc->c_scale_ptr);
        case CUBLASLT_MATMUL_DESC_D_SCALE_POINTER:      return read_attr_val(buf, sizeInBytes, matmulDesc->d_scale_ptr);
        case CUBLASLT_MATMUL_DESC_AMAX_D_POINTER:       return read_attr_val(buf, sizeInBytes, matmulDesc->amax_d_ptr);
        case CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_SCALE_POINTER: return read_attr_val(buf, sizeInBytes, matmulDesc->aux_scale_ptr);
        default: return CUBLAS_STATUS_INVALID_VALUE;
    }
}

cublasStatus_t cublasLtMatmulDescGetAttribute(
    cublasLtMatmulDesc_t matmulDesc, int attr,
    void* buf, size_t sizeInBytes, size_t* sizeWritten)
{
    if (!matmulDesc) return CUBLAS_STATUS_INVALID_VALUE;
    switch (attr) {
        case CUBLASLT_MATMUL_DESC_COMPUTE_TYPE: return write_attr_val(buf, sizeInBytes, sizeWritten, matmulDesc->compute_type);
        case CUBLASLT_MATMUL_DESC_SCALE_TYPE:   return write_attr_val(buf, sizeInBytes, sizeWritten, matmulDesc->scale_type);
        case CUBLASLT_MATMUL_DESC_POINTER_MODE: return write_attr_val(buf, sizeInBytes, sizeWritten, matmulDesc->pointer_mode);
        case CUBLASLT_MATMUL_DESC_TRANSA:       return write_attr_val(buf, sizeInBytes, sizeWritten, matmulDesc->trans_a);
        case CUBLASLT_MATMUL_DESC_TRANSB:       return write_attr_val(buf, sizeInBytes, sizeWritten, matmulDesc->trans_b);
        case CUBLASLT_MATMUL_DESC_TRANSC:       return write_attr_val(buf, sizeInBytes, sizeWritten, matmulDesc->trans_c);
        case CUBLASLT_MATMUL_DESC_FILL_MODE:    return write_attr_val(buf, sizeInBytes, sizeWritten, matmulDesc->fill_mode);
        case CUBLASLT_MATMUL_DESC_EPILOGUE:     return write_attr_val(buf, sizeInBytes, sizeWritten, matmulDesc->epilogue);
        case CUBLASLT_MATMUL_DESC_BIAS_POINTER: return write_attr_val(buf, sizeInBytes, sizeWritten, matmulDesc->bias_ptr);
        case CUBLASLT_MATMUL_DESC_BIAS_BATCH_STRIDE: return write_attr_val(buf, sizeInBytes, sizeWritten, matmulDesc->bias_batch_stride);
        case CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE:    return write_attr_val(buf, sizeInBytes, sizeWritten, matmulDesc->bias_data_type);
        case CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER: return write_attr_val(buf, sizeInBytes, sizeWritten, matmulDesc->epilogue_aux_ptr);
        case CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD:      return write_attr_val(buf, sizeInBytes, sizeWritten, matmulDesc->epilogue_aux_ld);
        case CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_BATCH_STRIDE: return write_attr_val(buf, sizeInBytes, sizeWritten, matmulDesc->epilogue_aux_batch_stride);
        case CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_DATA_TYPE:    return write_attr_val(buf, sizeInBytes, sizeWritten, matmulDesc->epilogue_aux_data_type);
        case CUBLASLT_MATMUL_DESC_SM_COUNT_TARGET:      return write_attr_val(buf, sizeInBytes, sizeWritten, matmulDesc->sm_count_target);
        case CUBLASLT_MATMUL_DESC_A_SCALE_POINTER:      return write_attr_val(buf, sizeInBytes, sizeWritten, matmulDesc->a_scale_ptr);
        case CUBLASLT_MATMUL_DESC_B_SCALE_POINTER:      return write_attr_val(buf, sizeInBytes, sizeWritten, matmulDesc->b_scale_ptr);
        case CUBLASLT_MATMUL_DESC_C_SCALE_POINTER:      return write_attr_val(buf, sizeInBytes, sizeWritten, matmulDesc->c_scale_ptr);
        case CUBLASLT_MATMUL_DESC_D_SCALE_POINTER:      return write_attr_val(buf, sizeInBytes, sizeWritten, matmulDesc->d_scale_ptr);
        case CUBLASLT_MATMUL_DESC_AMAX_D_POINTER:       return write_attr_val(buf, sizeInBytes, sizeWritten, matmulDesc->amax_d_ptr);
        default: return CUBLAS_STATUS_INVALID_VALUE;
    }
}

/* =========================================================================
 * Matrix Layout
 * ========================================================================= */
cublasStatus_t cublasLtMatrixLayoutCreate(
    cublasLtMatrixLayout_t* matLayout, int type,
    uint64_t rows, uint64_t cols, int64_t ld)
{
    if (!matLayout) return CUBLAS_STATUS_INVALID_VALUE;
    auto* l = new (std::nothrow) cublasLtMatrixLayoutStruct();
    if (!l) return CUBLAS_STATUS_ALLOC_FAILED;
    l->type = type;
    l->rows = rows;
    l->cols = cols;
    l->ld = ld;
    l->order = CUBLASLT_ORDER_COL;
    l->batch_count = 1;
    l->strided_batch_offset = 0;
    *matLayout = l;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatrixLayoutDestroy(cublasLtMatrixLayout_t matLayout) {
    if (!matLayout) return CUBLAS_STATUS_INVALID_VALUE;
    delete matLayout;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatrixLayoutSetAttribute(
    cublasLtMatrixLayout_t matLayout, int attr,
    const void* buf, size_t sizeInBytes)
{
    if (!matLayout) return CUBLAS_STATUS_INVALID_VALUE;
    switch (attr) {
        case CUBLASLT_MATRIX_LAYOUT_TYPE:  return read_attr_val(buf, sizeInBytes, matLayout->type);
        case CUBLASLT_MATRIX_LAYOUT_ORDER: {
            int ord = 0;
            auto st = read_attr_val(buf, sizeInBytes, ord);
            if (st != CUBLAS_STATUS_SUCCESS) return st;
            if (ord != CUBLASLT_ORDER_COL && ord != CUBLASLT_ORDER_ROW)
                return CUBLAS_STATUS_NOT_SUPPORTED;
            matLayout->order = ord;
            return CUBLAS_STATUS_SUCCESS;
        }
        case CUBLASLT_MATRIX_LAYOUT_ROWS:  return read_attr_val(buf, sizeInBytes, matLayout->rows);
        case CUBLASLT_MATRIX_LAYOUT_COLS:  return read_attr_val(buf, sizeInBytes, matLayout->cols);
        case CUBLASLT_MATRIX_LAYOUT_LD:    return read_attr_val(buf, sizeInBytes, matLayout->ld);
        case CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT: return read_attr_val(buf, sizeInBytes, matLayout->batch_count);
        case CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET: return read_attr_val(buf, sizeInBytes, matLayout->strided_batch_offset);
        case CUBLASLT_MATRIX_LAYOUT_PLANE_OFFSET: return read_attr_val(buf, sizeInBytes, matLayout->plane_offset);
        default: return CUBLAS_STATUS_INVALID_VALUE;
    }
}

cublasStatus_t cublasLtMatrixLayoutGetAttribute(
    cublasLtMatrixLayout_t matLayout, int attr,
    void* buf, size_t sizeInBytes, size_t* sizeWritten)
{
    if (!matLayout) return CUBLAS_STATUS_INVALID_VALUE;
    switch (attr) {
        case CUBLASLT_MATRIX_LAYOUT_TYPE:  return write_attr_val(buf, sizeInBytes, sizeWritten, matLayout->type);
        case CUBLASLT_MATRIX_LAYOUT_ORDER: return write_attr_val(buf, sizeInBytes, sizeWritten, matLayout->order);
        case CUBLASLT_MATRIX_LAYOUT_ROWS:  return write_attr_val(buf, sizeInBytes, sizeWritten, matLayout->rows);
        case CUBLASLT_MATRIX_LAYOUT_COLS:  return write_attr_val(buf, sizeInBytes, sizeWritten, matLayout->cols);
        case CUBLASLT_MATRIX_LAYOUT_LD:    return write_attr_val(buf, sizeInBytes, sizeWritten, matLayout->ld);
        case CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT: return write_attr_val(buf, sizeInBytes, sizeWritten, matLayout->batch_count);
        case CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET: return write_attr_val(buf, sizeInBytes, sizeWritten, matLayout->strided_batch_offset);
        case CUBLASLT_MATRIX_LAYOUT_PLANE_OFFSET: return write_attr_val(buf, sizeInBytes, sizeWritten, matLayout->plane_offset);
        default: return CUBLAS_STATUS_INVALID_VALUE;
    }
}

/* =========================================================================
 * Matmul Preference & Heuristics
 * ========================================================================= */
cublasStatus_t cublasLtMatmulPreferenceCreate(cublasLtMatmulPreference_t* pref) {
    if (!pref) return CUBLAS_STATUS_INVALID_VALUE;
    auto* p = new (std::nothrow) cublasLtMatmulPreferenceStruct();
    if (!p) return CUBLAS_STATUS_ALLOC_FAILED;
    *pref = p;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulPreferenceDestroy(cublasLtMatmulPreference_t pref) {
    if (!pref) return CUBLAS_STATUS_INVALID_VALUE;
    delete pref;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulPreferenceSetAttribute(
    cublasLtMatmulPreference_t pref, int attr,
    const void* buf, size_t sizeInBytes)
{
    if (!pref) return CUBLAS_STATUS_INVALID_VALUE;
    switch (attr) {
        case CUBLASLT_MATMUL_PREF_SEARCH_MODE:           return read_attr_val(buf, sizeInBytes, pref->search_mode);
        case CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES:   return read_attr_val(buf, sizeInBytes, pref->max_workspace_bytes);
        case CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK: return read_attr_val(buf, sizeInBytes, pref->reduction_scheme_mask);
        case CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES: return read_attr_val(buf, sizeInBytes, pref->min_align_a);
        case CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES: return read_attr_val(buf, sizeInBytes, pref->min_align_b);
        case CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES: return read_attr_val(buf, sizeInBytes, pref->min_align_c);
        case CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES: return read_attr_val(buf, sizeInBytes, pref->min_align_d);
        case CUBLASLT_MATMUL_PREF_MAX_WAVES_COUNT:       return read_attr_val(buf, sizeInBytes, pref->max_waves_count);
        default: return CUBLAS_STATUS_INVALID_VALUE;
    }
}

cublasStatus_t cublasLtMatmulPreferenceGetAttribute(
    cublasLtMatmulPreference_t pref, int attr,
    void* buf, size_t sizeInBytes, size_t* sizeWritten)
{
    if (!pref) return CUBLAS_STATUS_INVALID_VALUE;
    switch (attr) {
        case CUBLASLT_MATMUL_PREF_SEARCH_MODE:           return write_attr_val(buf, sizeInBytes, sizeWritten, pref->search_mode);
        case CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES:   return write_attr_val(buf, sizeInBytes, sizeWritten, pref->max_workspace_bytes);
        case CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK: return write_attr_val(buf, sizeInBytes, sizeWritten, pref->reduction_scheme_mask);
        case CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES: return write_attr_val(buf, sizeInBytes, sizeWritten, pref->min_align_a);
        case CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES: return write_attr_val(buf, sizeInBytes, sizeWritten, pref->min_align_b);
        case CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES: return write_attr_val(buf, sizeInBytes, sizeWritten, pref->min_align_c);
        case CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES: return write_attr_val(buf, sizeInBytes, sizeWritten, pref->min_align_d);
        case CUBLASLT_MATMUL_PREF_MAX_WAVES_COUNT:       return write_attr_val(buf, sizeInBytes, sizeWritten, pref->max_waves_count);
        default: return CUBLAS_STATUS_INVALID_VALUE;
    }
}

cublasStatus_t cublasLtMatmulAlgoGetHeuristic(
    cublasLtHandle_t lightHandle,
    cublasLtMatmulDesc_t operationDesc,
    cublasLtMatrixLayout_t Adesc,
    cublasLtMatrixLayout_t Bdesc,
    cublasLtMatrixLayout_t Cdesc,
    cublasLtMatrixLayout_t Ddesc,
    cublasLtMatmulPreference_t /*preference*/,
    int requestedAlgoCount,
    cublasLtMatmulHeuristicResult_t heuristicResultsArray[],
    int* returnAlgoCount)
{
    if (!lightHandle || !operationDesc || !Adesc || !Bdesc || !Cdesc || !Ddesc ||
        !returnAlgoCount || requestedAlgoCount <= 0 || !heuristicResultsArray) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    bool same_order = (Adesc->order == Bdesc->order && Bdesc->order == Cdesc->order && Cdesc->order == Ddesc->order);
    bool matching_pure = (Adesc->type == Bdesc->type && Bdesc->type == Cdesc->type && Cdesc->type == Ddesc->type) &&
                         (Adesc->type == CUDA_R_32F || Adesc->type == CUDA_R_16F || Adesc->type == CUDA_R_16BF);
    int64_t hm = static_cast<int64_t>(Ddesc->rows);
    int64_t hn = static_cast<int64_t>(Ddesc->cols);
    int64_t hk = (operationDesc->trans_a == CUBLAS_OP_N) ? static_cast<int64_t>(Adesc->cols)
                                                         : static_cast<int64_t>(Adesc->rows);
    bool is_half_or_bf16 = (Ddesc->type == CUDA_R_16F || Ddesc->type == CUDA_R_16BF);
    bool use_onemkl = (operationDesc->epilogue == CUBLASLT_EPILOGUE_DEFAULT) &&
                      (operationDesc->bias_ptr == nullptr) &&
                      same_order && matching_pure &&
                      !(is_half_or_bf16 && prefer_dnnl_half_gemm(hm, hn, hk));

    std::memset(&heuristicResultsArray[0], 0, sizeof(cublasLtMatmulHeuristicResult_t));
    heuristicResultsArray[0].algo.data[0] = use_onemkl ? kAlgoMagicOneMkl : kAlgoMagicOneDnn;
    heuristicResultsArray[0].workspaceSize = 0;
    heuristicResultsArray[0].state = CUBLAS_STATUS_SUCCESS;
    heuristicResultsArray[0].wavesCount = 1.0f;
    *returnAlgoCount = 1;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulAlgoCheck(
    cublasLtHandle_t lightHandle,
    cublasLtMatmulDesc_t operationDesc,
    cublasLtMatrixLayout_t Adesc,
    cublasLtMatrixLayout_t Bdesc,
    cublasLtMatrixLayout_t Cdesc,
    cublasLtMatrixLayout_t Ddesc,
    const cublasLtMatmulAlgo_t* /*algo*/,
    cublasLtMatmulHeuristicResult_t* result)
{
    if (!lightHandle || !operationDesc || !Adesc || !Bdesc || !Cdesc || !Ddesc || !result)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (to_dnnl_dt(Adesc->type) == dnnl::memory::data_type::undef ||
        to_dnnl_dt(Bdesc->type) == dnnl::memory::data_type::undef ||
        to_dnnl_dt(Ddesc->type) == dnnl::memory::data_type::undef) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    std::memset(result, 0, sizeof(*result));
    result->workspaceSize = 0;
    result->state = CUBLAS_STATUS_SUCCESS;
    result->wavesCount = 1.0f;
    return CUBLAS_STATUS_SUCCESS;
}

/* =========================================================================
 * Matrix Transform
 * ========================================================================= */
cublasStatus_t cublasLtMatrixTransformDescCreate(
    cublasLtMatrixTransformDesc_t* transformDesc, int scaleType)
{
    if (!transformDesc) return CUBLAS_STATUS_INVALID_VALUE;
    auto* d = new (std::nothrow) cublasLtMatrixTransformDescStruct();
    if (!d) return CUBLAS_STATUS_ALLOC_FAILED;
    d->scale_type = scaleType;
    *transformDesc = d;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatrixTransformDescDestroy(cublasLtMatrixTransformDesc_t transformDesc) {
    if (!transformDesc) return CUBLAS_STATUS_INVALID_VALUE;
    delete transformDesc;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatrixTransformDescSetAttribute(
    cublasLtMatrixTransformDesc_t transformDesc, int attr,
    const void* buf, size_t sizeInBytes)
{
    if (!transformDesc) return CUBLAS_STATUS_INVALID_VALUE;
    switch (attr) {
        case CUBLASLT_MATRIX_TRANSFORM_DESC_SCALE_TYPE:   return read_attr_val(buf, sizeInBytes, transformDesc->scale_type);
        case CUBLASLT_MATRIX_TRANSFORM_DESC_POINTER_MODE: return read_attr_val(buf, sizeInBytes, transformDesc->pointer_mode);
        case CUBLASLT_MATRIX_TRANSFORM_DESC_TRANSA:       return read_attr_val(buf, sizeInBytes, transformDesc->trans_a);
        case CUBLASLT_MATRIX_TRANSFORM_DESC_TRANSB:       return read_attr_val(buf, sizeInBytes, transformDesc->trans_b);
        default: return CUBLAS_STATUS_INVALID_VALUE;
    }
}

cublasStatus_t cublasLtMatrixTransform(
    cublasLtHandle_t lightHandle,
    cublasLtMatrixTransformDesc_t transformDesc,
    const void* alpha,
    const void* A, cublasLtMatrixLayout_t Adesc,
    const void* beta,
    const void* B, cublasLtMatrixLayout_t Bdesc,
    void* C, cublasLtMatrixLayout_t Cdesc,
    void* stream)
{
    LT_TRY
    if (!lightHandle || !transformDesc || !C || !Cdesc) return CUBLAS_STATUS_INVALID_VALUE;
    sycl::queue* q = get_sycl_queue_for_stream(stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;

    float a = alpha ? read_scalar_as_f32(*q, alpha, transformDesc->scale_type, transformDesc->pointer_mode) : 0.0f;
    float b = beta  ? read_scalar_as_f32(*q, beta,  transformDesc->scale_type, transformDesc->pointer_mode) : 0.0f;

    int rows = static_cast<int>(Cdesc->rows);
    int cols = static_cast<int>(Cdesc->cols);
    int64_t lda = Adesc ? Adesc->ld : 0;
    int64_t ldb = Bdesc ? Bdesc->ld : 0;
    int64_t ldc = Cdesc->ld;
    bool a_row = Adesc && (Adesc->order == CUBLASLT_ORDER_ROW);
    bool b_row = Bdesc && (Bdesc->order == CUBLASLT_ORDER_ROW);
    bool c_row = (Cdesc->order == CUBLASLT_ORDER_ROW);
    bool ta = (transformDesc->trans_a != CUBLAS_OP_N);
    bool tb = (transformDesc->trans_b != CUBLAS_OP_N);

    if (Cdesc->type == CUDA_R_32F) {
        if (A && B && !a_row && !b_row && !c_row && a != 0.0f && b != 0.0f) {
            oneapi::mkl::blas::column_major::omatadd(
                *q, to_mkl_trans(transformDesc->trans_a), to_mkl_trans(transformDesc->trans_b),
                rows, cols, a, static_cast<const float*>(A), lda,
                b, static_cast<const float*>(B), ldb,
                static_cast<float*>(C), ldc);
            return CUBLAS_STATUS_SUCCESS;
        }
        matrix_transform_kernel(*q, rows, cols,
            a, static_cast<const float*>(A), lda, a_row, ta,
            b, static_cast<const float*>(B), ldb, b_row, tb,
            static_cast<float*>(C), ldc, c_row);
        return CUBLAS_STATUS_SUCCESS;
    }
    if (Cdesc->type == CUDA_R_16F) {
        matrix_transform_kernel(*q, rows, cols,
            a, static_cast<const sycl::half*>(A), lda, a_row, ta,
            b, static_cast<const sycl::half*>(B), ldb, b_row, tb,
            static_cast<sycl::half*>(C), ldc, c_row);
        return CUBLAS_STATUS_SUCCESS;
    }
    if (Cdesc->type == CUDA_R_16BF) {
        matrix_transform_kernel(*q, rows, cols,
            a, static_cast<const oneapi::mkl::bfloat16*>(A), lda, a_row, ta,
            b, static_cast<const oneapi::mkl::bfloat16*>(B), ldb, b_row, tb,
            static_cast<oneapi::mkl::bfloat16*>(C), ldc, c_row);
        return CUBLAS_STATUS_SUCCESS;
    }
    return CUBLAS_STATUS_NOT_SUPPORTED;
    LT_CATCH("cublasLtMatrixTransform")
}

/* =========================================================================
 * cublasLtMatmul: Dual-engine router
 *   - Fast path  -> oneMKL SYCL BLAS (XMX peak TFLOPS, col & row major!)
 *   - Fusion path -> oneDNN SYCL matmul + post-ops (LRU primitive cache!)
 * ========================================================================= */
cublasStatus_t cublasLtMatmul(
    cublasLtHandle_t lightHandle,
    cublasLtMatmulDesc_t computeDesc,
    const void* alpha,
    const void* A, cublasLtMatrixLayout_t Adesc,
    const void* B, cublasLtMatrixLayout_t Bdesc,
    const void* beta,
    const void* C, cublasLtMatrixLayout_t Cdesc,
    void* D, cublasLtMatrixLayout_t Ddesc,
    const cublasLtMatmulAlgo_t* /*algo*/,
    void* /*workspace*/, size_t /*workspaceSizeInBytes*/,
    void* stream)
{
    LT_TRY
    if (!lightHandle || !computeDesc || !Adesc || !Bdesc || !Cdesc || !Ddesc ||
        !alpha || !beta || !A || !B || !D) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }

    if (stream_is_capturing_lt(stream)) {
        const auto& api = get_nvcuda_capture_api_lt();
        if (api.launch_host_func) {
            auto op = std::make_unique<CapturedLtMatmulOp>();
            int dev = a770_get_current_device();
            op->device_index = (dev >= 0) ? dev : 0;
            op->compute_desc = *computeDesc;
            op->a_desc = *Adesc;
            op->b_desc = *Bdesc;
            op->c_desc = *Cdesc;
            op->d_desc = *Ddesc;
            op->A = A; op->B = B; op->C = C; op->D = D;
            if (computeDesc->pointer_mode == CUBLAS_POINTER_MODE_DEVICE) {
                op->alpha_dev = alpha;
                op->beta_dev = beta;
            } else {
                size_t ssz = cuda_data_type_size(computeDesc->scale_type);
                if (ssz == 0 || ssz > 16) ssz = sizeof(float);
                std::memcpy(op->alpha_val, alpha, ssz);
                std::memcpy(op->beta_val, beta, ssz);
            }
            CapturedLtMatmulOp* raw = op.get();
            if (api.launch_host_func(stream, &replay_captured_lt_matmul, raw) == 0) {
                std::lock_guard<std::mutex> lk(g_captured_lt_ops_mtx);
                g_captured_lt_ops.push_back(std::move(op));
                return CUBLAS_STATUS_SUCCESS;
            }
        }
    }

    sycl::queue* q = get_sycl_queue_for_stream(stream);
    if (!q) return CUBLAS_STATUS_NOT_INITIALIZED;

    return execute_lt_matmul(*q, *computeDesc, alpha, A, *Adesc, B, *Bdesc, beta, C, *Cdesc, D, *Ddesc);
    LT_CATCH("cublasLtMatmul")
}

struct A770LtMatmulAlgo {
    uint64_t data[8];
};

cublasStatus_t cublasLtMatmulAlgoInit(
    cublasLtHandle_t lightHandle,
    int computeType,
    int scaleType,
    int Atype,
    int Btype,
    int Ctype,
    int Dtype,
    int algoId,
    A770LtMatmulAlgo* algo)
{
    LT_TRY
    if (!lightHandle || !algo) return CUBLAS_STATUS_INVALID_VALUE;
    std::memset(algo, 0, sizeof(*algo));
    algo->data[0] = static_cast<uint64_t>(algoId);
    algo->data[1] = static_cast<uint64_t>(computeType) | (static_cast<uint64_t>(scaleType) << 32);
    algo->data[2] = static_cast<uint64_t>(Atype) | (static_cast<uint64_t>(Btype) << 32);
    algo->data[3] = static_cast<uint64_t>(Ctype) | (static_cast<uint64_t>(Dtype) << 32);
    return CUBLAS_STATUS_SUCCESS;
    LT_CATCH("cublasLtMatmulAlgoInit")
}

cublasStatus_t cublasLtMatmulAlgoConfigSetAttribute(
    A770LtMatmulAlgo* algo,
    int attr,
    const void* buf,
    size_t sizeInBytes)
{
    LT_TRY
    if (!algo || (sizeInBytes > 0 && !buf)) return CUBLAS_STATUS_INVALID_VALUE;
    if (attr < 0 || attr > 16) return CUBLAS_STATUS_INVALID_VALUE;
    if (sizeInBytes == 4) {
        uint32_t v = 0;
        std::memcpy(&v, buf, 4);
        if (attr < 4) algo->data[4 + (attr / 2)] = (attr % 2 == 0)
            ? ((algo->data[4 + (attr / 2)] & 0xFFFFFFFF00000000ULL) | v)
            : ((algo->data[4 + (attr / 2)] & 0x00000000FFFFFFFFULL) | (static_cast<uint64_t>(v) << 32));
        else if (attr < 8) algo->data[6 + ((attr - 4) / 2)] = (attr % 2 == 0)
            ? ((algo->data[6 + ((attr - 4) / 2)] & 0xFFFFFFFF00000000ULL) | v)
            : ((algo->data[6 + ((attr - 4) / 2)] & 0x00000000FFFFFFFFULL) | (static_cast<uint64_t>(v) << 32));
    }
    return CUBLAS_STATUS_SUCCESS;
    LT_CATCH("cublasLtMatmulAlgoConfigSetAttribute")
}

} // extern "C"
