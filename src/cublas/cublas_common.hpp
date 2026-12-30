#pragma once
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <cmath>
#include <complex>
#include <list>
#include <unordered_map>
#include <mutex>
#include <vector>
#include <algorithm>
#include <limits>
#include <atomic>
#include <type_traits>

#include <sycl/sycl.hpp>
#include <oneapi/mkl.hpp>
#include <oneapi/mkl/blas.hpp>
#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_sycl.hpp>

#include "cuda_a770/a770_core_abi.h"
#include "cuda_a770/a770_log.h"

namespace a770_cublas {

/* =========================================================================
 * Clean-room CUDA cuBLAS / cuBLASLt ABI Constants (CUDA 12.4)
 * ========================================================================= */
constexpr int CUBLAS_VERSION_VALUE = 120400;

/* cublasStatus_t */
enum cublasStatus_t : int {
    CUBLAS_STATUS_SUCCESS          = 0,
    CUBLAS_STATUS_NOT_INITIALIZED  = 1,
    CUBLAS_STATUS_ALLOC_FAILED     = 3,
    CUBLAS_STATUS_INVALID_VALUE    = 7,
    CUBLAS_STATUS_ARCH_MISMATCH    = 8,
    CUBLAS_STATUS_MAPPING_ERROR    = 11,
    CUBLAS_STATUS_EXECUTION_FAILED = 13,
    CUBLAS_STATUS_INTERNAL_ERROR   = 14,
    CUBLAS_STATUS_NOT_SUPPORTED    = 15,
    CUBLAS_STATUS_LICENSE_ERROR    = 16
};

/* cublasOperation_t */
enum cublasOperation_t : int {
    CUBLAS_OP_N = 0,
    CUBLAS_OP_T = 1,
    CUBLAS_OP_C = 2,
    CUBLAS_OP_HERMITAN = 2,
    CUBLAS_OP_CONJG = 3
};

/* cublasPointerMode_t */
enum cublasPointerMode_t : int {
    CUBLAS_POINTER_MODE_HOST   = 0,
    CUBLAS_POINTER_MODE_DEVICE = 1
};

/* cublasMath_t */
enum cublasMath_t : int {
    CUBLAS_DEFAULT_MATH                    = 0,
    CUBLAS_TENSOR_OP_MATH                  = 1,
    CUBLAS_PEDANTIC_MATH                   = 2,
    CUBLAS_TF32_TENSOR_OP_MATH             = 3,
    CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION = 16
};

/* libraryPropertyType_t */
enum libraryPropertyType_t : int {
    MAJOR_VERSION = 0,
    MINOR_VERSION = 1,
    PATCH_LEVEL   = 2
};

/* cudaDataType_t */
enum cudaDataType_t : int {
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
    CUDA_C_16BF = 15,
    CUDA_R_4I   = 16,
    CUDA_R_8F_E4M3 = 28,
    CUDA_R_8F_E5M2 = 29
};

/* cublasComputeType_t */
enum cublasComputeType_t : int {
    CUBLAS_COMPUTE_16F           = 64,
    CUBLAS_COMPUTE_16F_PEDANTIC  = 65,
    CUBLAS_COMPUTE_32F           = 68,
    CUBLAS_COMPUTE_32F_PEDANTIC  = 69,
    CUBLAS_COMPUTE_32F_FAST_16F  = 74,
    CUBLAS_COMPUTE_32F_FAST_16BF = 75,
    CUBLAS_COMPUTE_32F_FAST_TF32 = 77,
    CUBLAS_COMPUTE_64F           = 70,
    CUBLAS_COMPUTE_64F_PEDANTIC  = 71,
    CUBLAS_COMPUTE_32I           = 72,
    CUBLAS_COMPUTE_32I_PEDANTIC  = 73
};

/* cuBLASLt enums */
enum cublasLtOrder_t : int {
    CUBLASLT_ORDER_COL     = 0,
    CUBLASLT_ORDER_ROW     = 1,
    CUBLASLT_ORDER_COL32   = 2,
    CUBLASLT_ORDER_COL4_4R2_8C = 3,
    CUBLASLT_ORDER_COL32_2R_4R4 = 4
};

enum cublasLtEpilogue_t : uint32_t {
    CUBLASLT_EPILOGUE_DEFAULT       = 1,
    CUBLASLT_EPILOGUE_RELU          = 2,
    CUBLASLT_EPILOGUE_RELU_AUX      = (CUBLASLT_EPILOGUE_RELU | 128),
    CUBLASLT_EPILOGUE_BIAS          = 4,
    CUBLASLT_EPILOGUE_RELU_BIAS     = (CUBLASLT_EPILOGUE_RELU | CUBLASLT_EPILOGUE_BIAS),
    CUBLASLT_EPILOGUE_RELU_AUX_BIAS = (CUBLASLT_EPILOGUE_RELU_AUX | CUBLASLT_EPILOGUE_BIAS),
    CUBLASLT_EPILOGUE_DRELU         = (8 | 128),
    CUBLASLT_EPILOGUE_DRELU_BGRAD   = (8 | 128 | 16),
    CUBLASLT_EPILOGUE_GELU          = 32,
    CUBLASLT_EPILOGUE_GELU_AUX      = (CUBLASLT_EPILOGUE_GELU | 128),
    CUBLASLT_EPILOGUE_GELU_BIAS     = (CUBLASLT_EPILOGUE_GELU | CUBLASLT_EPILOGUE_BIAS),
    CUBLASLT_EPILOGUE_GELU_AUX_BIAS = (CUBLASLT_EPILOGUE_GELU_AUX | CUBLASLT_EPILOGUE_BIAS),
    CUBLASLT_EPILOGUE_DGELU         = (64 | 128),
    CUBLASLT_EPILOGUE_DGELU_BGRAD   = (64 | 128 | 16),
    CUBLASLT_EPILOGUE_BGRADA        = 256,
    CUBLASLT_EPILOGUE_BGRADB        = 512
};

/* Raw float2 / double2 ABI structs */
struct cuFloatComplex { float x, y; };
struct cuDoubleComplex { double x, y; };

/* =========================================================================
 * Helper conversions
 * ========================================================================= */
inline bool is_valid_op(int op) {
    return op == CUBLAS_OP_N || op == CUBLAS_OP_T || op == CUBLAS_OP_C;
}

inline oneapi::mkl::transpose to_mkl_trans(int op) {
    switch (op) {
        case CUBLAS_OP_T: return oneapi::mkl::transpose::trans;
        case CUBLAS_OP_C: return oneapi::mkl::transpose::conjtrans;
        default:          return oneapi::mkl::transpose::nontrans;
    }
}

inline int swap_if_conj(int op) { return op; }

inline size_t cuda_data_type_size(int dt) {
    switch (dt) {
        case CUDA_R_8I:
        case CUDA_R_8U:
        case CUDA_R_8F_E4M3:
        case CUDA_R_8F_E5M2: return 1;
        case CUDA_R_16F:
        case CUDA_R_16BF:    return 2;
        case CUDA_R_32F:
        case CUDA_R_32I:
        case CUDA_R_32U:
        case CUDA_C_16F:
        case CUDA_C_16BF:    return 4;
        case CUDA_R_64F:
        case CUDA_C_32F:
        case CUDA_C_32I:
        case CUDA_C_32U:     return 8;
        case CUDA_C_64F:     return 16;
        default:             return 0;
    }
}

inline dnnl::memory::data_type to_dnnl_dt(int cuda_dt) {
    switch (cuda_dt) {
        case CUDA_R_32F:  return dnnl::memory::data_type::f32;
        case CUDA_R_16F:  return dnnl::memory::data_type::f16;
        case CUDA_R_16BF: return dnnl::memory::data_type::bf16;
        case CUDA_R_8I:   return dnnl::memory::data_type::s8;
        case CUDA_R_8U:   return dnnl::memory::data_type::u8;
        case CUDA_R_32I:  return dnnl::memory::data_type::s32;
        default:          return dnnl::memory::data_type::undef;
    }
}

inline bool is_effective_compute_fp16(int compute_type) {
    return compute_type == CUBLAS_COMPUTE_16F ||
           compute_type == CUBLAS_COMPUTE_16F_PEDANTIC ||
           compute_type == CUDA_R_16F;
}

inline bool is_effective_compute_fp32(int compute_type) {
    return compute_type == CUBLAS_COMPUTE_32F ||
           compute_type == CUBLAS_COMPUTE_32F_PEDANTIC ||
           compute_type == CUBLAS_COMPUTE_32F_FAST_16F ||
           compute_type == CUBLAS_COMPUTE_32F_FAST_16BF ||
           compute_type == CUBLAS_COMPUTE_32F_FAST_TF32 ||
           compute_type == CUDA_R_32F;
}

inline bool is_effective_compute_fp64(int compute_type) {
    return compute_type == CUBLAS_COMPUTE_64F ||
           compute_type == CUBLAS_COMPUTE_64F_PEDANTIC ||
           compute_type == CUDA_R_64F;
}

inline bool is_effective_compute_int32(int compute_type) {
    return compute_type == CUBLAS_COMPUTE_32I ||
           compute_type == CUBLAS_COMPUTE_32I_PEDANTIC ||
           compute_type == CUDA_R_32I;
}

/* On Intel Arc A770 (DG2), oneMKL's SYCL FP16/BF16 GEMM dispatcher falls off
   its XMX kernel path for large matrices (m/n/k > 2048: e.g. 4096^3 drops to
   ~8 TFLOPS while cached oneDNN matmul sustains ~104-115 TFLOPS) and also
   regresses at 1024^3 (~2.2 vs ~28 TFLOPS). Route these shapes to oneDNN. */
inline bool prefer_dnnl_half_gemm(int64_t m, int64_t n, int64_t k) {
    if (m <= 0 || n <= 0 || k <= 0) return false;
    if (m > 2048 || n > 2048 || k > 2048) return true;
    return (m >= 512 && n >= 512 && k >= 512);
}

inline bool device_has_fp64() {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v >= 0) return v != 0;
    a770_init();
    int dev = a770_get_current_device();
    if (dev < 0) dev = 0;
    a770_device_info_t info{};
    if (a770_get_device_info(dev, &info) == 0) {
        v = info.has_fp64 ? 1 : 0;
    } else {
        v = 0;
    }
    cached.store(v, std::memory_order_relaxed);
    return v != 0;
}

inline sycl::queue* get_sycl_queue_for_stream(void* stream) {
    a770_init();
    a770_stream_t s = static_cast<a770_stream_t>(stream);
    if (!s) {
        int dev = a770_get_current_device();
        if (dev < 0) dev = 0;
        s = a770_get_default_stream(dev);
    }
    void* qptr = a770_get_sycl_queue(s);
    return static_cast<sycl::queue*>(qptr);
}

/* Safely read scalar alpha/beta from either host or device USM pointer */
template <typename T>
inline T read_scalar(sycl::queue& q, const T* ptr, int pointer_mode) {
    T val{};
    if (!ptr) return val;
    if (pointer_mode == CUBLAS_POINTER_MODE_DEVICE) {
        q.memcpy(&val, ptr, sizeof(T)).wait();
    } else {
        std::memcpy(&val, ptr, sizeof(T));
    }
    return val;
}

inline float read_scalar_as_f32(sycl::queue& q, const void* ptr, int scale_dt, int pointer_mode) {
    if (!ptr) return 0.0f;
    if (scale_dt == CUDA_R_16F) {
        sycl::half h = read_scalar<sycl::half>(q, static_cast<const sycl::half*>(ptr), pointer_mode);
        return static_cast<float>(h);
    } else if (scale_dt == CUDA_R_16BF) {
        oneapi::mkl::bfloat16 b = read_scalar<oneapi::mkl::bfloat16>(q, static_cast<const oneapi::mkl::bfloat16*>(ptr), pointer_mode);
        return static_cast<float>(b);
    } else if (scale_dt == CUDA_R_64F) {
        return static_cast<float>(read_scalar<double>(q, static_cast<const double*>(ptr), pointer_mode));
    } else if (scale_dt == CUDA_R_32I) {
        return static_cast<float>(read_scalar<int32_t>(q, static_cast<const int32_t*>(ptr), pointer_mode));
    } else {
        return read_scalar<float>(q, static_cast<const float*>(ptr), pointer_mode);
    }
}

/* Check whether a pointer is device/shared USM or plain host pointer */
inline bool is_usm_accessible(const void* ptr) {
    if (!ptr) return false;
    a770_ptr_info_t info{};
    if (a770_query_pointer(ptr, &info) != 0) return false;
    return info.kind == A770_MEM_DEVICE || info.kind == A770_MEM_SHARED || info.kind == A770_MEM_HOST;
}

inline const char* status_to_name(int status) {
    switch (status) {
        case CUBLAS_STATUS_SUCCESS:          return "CUBLAS_STATUS_SUCCESS";
        case CUBLAS_STATUS_NOT_INITIALIZED:  return "CUBLAS_STATUS_NOT_INITIALIZED";
        case CUBLAS_STATUS_ALLOC_FAILED:     return "CUBLAS_STATUS_ALLOC_FAILED";
        case CUBLAS_STATUS_INVALID_VALUE:    return "CUBLAS_STATUS_INVALID_VALUE";
        case CUBLAS_STATUS_ARCH_MISMATCH:    return "CUBLAS_STATUS_ARCH_MISMATCH";
        case CUBLAS_STATUS_MAPPING_ERROR:    return "CUBLAS_STATUS_MAPPING_ERROR";
        case CUBLAS_STATUS_EXECUTION_FAILED: return "CUBLAS_STATUS_EXECUTION_FAILED";
        case CUBLAS_STATUS_INTERNAL_ERROR:   return "CUBLAS_STATUS_INTERNAL_ERROR";
        case CUBLAS_STATUS_NOT_SUPPORTED:    return "CUBLAS_STATUS_NOT_SUPPORTED";
        case CUBLAS_STATUS_LICENSE_ERROR:    return "CUBLAS_STATUS_LICENSE_ERROR";
        default:                             return "CUBLAS_STATUS_UNKNOWN";
    }
}

inline const char* status_to_string(int status) {
    switch (status) {
        case CUBLAS_STATUS_SUCCESS:          return "Success";
        case CUBLAS_STATUS_NOT_INITIALIZED:  return "cuBLAS library not initialized";
        case CUBLAS_STATUS_ALLOC_FAILED:     return "Resource allocation failed";
        case CUBLAS_STATUS_INVALID_VALUE:    return "An invalid value was passed as a parameter";
        case CUBLAS_STATUS_ARCH_MISMATCH:    return "Architecture mismatch";
        case CUBLAS_STATUS_MAPPING_ERROR:    return "Access to GPU memory space failed";
        case CUBLAS_STATUS_EXECUTION_FAILED: return "GPU program failed to execute";
        case CUBLAS_STATUS_INTERNAL_ERROR:   return "An internal cuBLAS operation failed";
        case CUBLAS_STATUS_NOT_SUPPORTED:    return "The functionality requested is not supported";
        case CUBLAS_STATUS_LICENSE_ERROR:    return "License error";
        default:                             return "Unknown cuBLAS status";
    }
}

/* =========================================================================
 * Thread-safe oneDNN SYCL Engine + LRU Matmul Primitive Cache
 * ========================================================================= */
struct DnnlMatmulKey {
    int64_t m = 0, n = 0, k = 0;
    int64_t lda = 0, ldb = 0, ldc = 0;
    int64_t batch = 1;
    int64_t stride_a = 0, stride_b = 0, stride_c = 0;
    int a_type = 0, b_type = 0, c_type = 0, bias_type = 0;
    uint8_t trans_a = 0, trans_b = 0;
    uint8_t order_a = 0, order_b = 0, order_c = 0; /* 0 = col, 1 = row */
    uint8_t has_bias = 0;
    uint8_t has_alpha_scale = 0;
    uint8_t has_sum = 0;
    uint32_t epilogue = CUBLASLT_EPILOGUE_DEFAULT;
    int32_t beta_bits = 0; /* IEEE-754 float bits of beta when has_sum=1 */
    uint64_t context_id = 0;

    bool operator==(const DnnlMatmulKey& o) const noexcept {
        return m == o.m && n == o.n && k == o.k &&
               lda == o.lda && ldb == o.ldb && ldc == o.ldc &&
               batch == o.batch &&
               stride_a == o.stride_a && stride_b == o.stride_b && stride_c == o.stride_c &&
               a_type == o.a_type && b_type == o.b_type && c_type == o.c_type && bias_type == o.bias_type &&
               trans_a == o.trans_a && trans_b == o.trans_b &&
               order_a == o.order_a && order_b == o.order_b && order_c == o.order_c &&
               has_bias == o.has_bias && has_alpha_scale == o.has_alpha_scale && has_sum == o.has_sum &&
               epilogue == o.epilogue && beta_bits == o.beta_bits && context_id == o.context_id;
    }
};

struct DnnlMatmulKeyHash {
    size_t operator()(const DnnlMatmulKey& key) const noexcept {
        auto mix = [](size_t& h, uint64_t v) {
            v ^= v >> 30;
            v *= 0xbf58476d1ce4e5b9ULL;
            v ^= v >> 27;
            v *= 0x94d049bb133111ebULL;
            v ^= v >> 31;
            h ^= static_cast<size_t>(v) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        };
        size_t h = 0;
        mix(h, static_cast<uint64_t>(key.m));
        mix(h, static_cast<uint64_t>(key.n));
        mix(h, static_cast<uint64_t>(key.k));
        mix(h, static_cast<uint64_t>(key.lda));
        mix(h, static_cast<uint64_t>(key.ldb));
        mix(h, static_cast<uint64_t>(key.ldc));
        mix(h, static_cast<uint64_t>(key.batch));
        mix(h, static_cast<uint64_t>(key.stride_a));
        mix(h, static_cast<uint64_t>(key.stride_b));
        mix(h, static_cast<uint64_t>(key.stride_c));
        mix(h, (static_cast<uint64_t>(key.a_type) << 48) |
               (static_cast<uint64_t>(key.b_type) << 32) |
               (static_cast<uint64_t>(key.c_type) << 16) |
                static_cast<uint64_t>(key.bias_type));
        mix(h, (static_cast<uint64_t>(key.trans_a) << 0) |
               (static_cast<uint64_t>(key.trans_b) << 2) |
               (static_cast<uint64_t>(key.order_a) << 4) |
               (static_cast<uint64_t>(key.order_b) << 6) |
               (static_cast<uint64_t>(key.order_c) << 8) |
               (static_cast<uint64_t>(key.has_bias) << 10) |
               (static_cast<uint64_t>(key.has_alpha_scale) << 11) |
               (static_cast<uint64_t>(key.has_sum) << 12) |
               (static_cast<uint64_t>(key.epilogue) << 16));
        mix(h, static_cast<uint32_t>(key.beta_bits));
        mix(h, key.context_id);
        return h;
    }
};

struct CachedMatmulEntry {
    dnnl::matmul prim;
    dnnl::memory::desc src_md;
    dnnl::memory::desc wei_md;
    dnnl::memory::desc dst_md;
    dnnl::memory::desc bias_md;
    bool has_bias = false;
    bool has_alpha_scale = false;
};

class DnnlEngineCache {
public:
    static constexpr size_t kMaxCacheEntries = 512;

    static DnnlEngineCache& instance() {
        static DnnlEngineCache inst;
        return inst;
    }

    dnnl::engine get_engine(sycl::queue& q) {
        std::lock_guard<std::mutex> lock(eng_mu_);
        uint64_t ctx_key = context_key(q);
        auto it = engines_.find(ctx_key);
        if (it != engines_.end()) return it->second;
        dnnl::engine eng = dnnl::sycl_interop::make_engine(q.get_device(), q.get_context());
        engines_.emplace(ctx_key, eng);
        return eng;
    }

    uint64_t context_key(sycl::queue& q) {
        return static_cast<uint64_t>(std::hash<sycl::context>{}(q.get_context())) ^
               (static_cast<uint64_t>(std::hash<sycl::device>{}(q.get_device())) << 1);
    }

    CachedMatmulEntry get_or_create_matmul(const DnnlMatmulKey& key, sycl::queue& q, float beta_val) {
        {
            std::lock_guard<std::mutex> lock(lru_mu_);
            auto it = map_.find(key);
            if (it != map_.end()) {
                lru_.splice(lru_.begin(), lru_, it->second.lru_it);
                return it->second.entry;
            }
        }

        dnnl::engine eng = get_engine(q);
        auto src_dt  = to_dnnl_dt(key.a_type);
        auto wei_dt  = to_dnnl_dt(key.b_type);
        auto dst_dt  = to_dnnl_dt(key.c_type);
        auto bias_dt = key.has_bias ? to_dnnl_dt(key.bias_type) : dnnl::memory::data_type::undef;

        if (src_dt == dnnl::memory::data_type::undef ||
            wei_dt == dnnl::memory::data_type::undef ||
            dst_dt == dnnl::memory::data_type::undef) {
            throw std::runtime_error("Unsupported data type for oneDNN matmul");
        }
        if (key.has_bias && bias_dt == dnnl::memory::data_type::undef) {
            bias_dt = dst_dt;
        }

        auto make_strides_2d = [](bool is_row_major, bool is_trans, int64_t ld, int64_t& sr, int64_t& sc) {
            /* Base storage: col-major -> {1, ld}; row-major -> {ld, 1} */
            int64_t s0 = is_row_major ? ld : 1;
            int64_t s1 = is_row_major ? 1  : ld;
            if (is_trans) { sr = s1; sc = s0; }
            else          { sr = s0; sc = s1; }
        };

        int64_t sa_r, sa_c, sb_r, sb_c, sc_r, sc_c;
        make_strides_2d(key.order_a != 0, key.trans_a != 0, key.lda, sa_r, sa_c);
        make_strides_2d(key.order_b != 0, key.trans_b != 0, key.ldb, sb_r, sb_c);
        make_strides_2d(key.order_c != 0, false,            key.ldc, sc_r, sc_c);

        dnnl::memory::desc src_md, wei_md, dst_md, bias_md;
        if (key.batch > 1) {
            src_md = dnnl::memory::desc({key.batch, key.m, key.k}, src_dt, {key.stride_a, sa_r, sa_c});
            wei_md = dnnl::memory::desc({key.batch, key.k, key.n}, wei_dt, {key.stride_b, sb_r, sb_c});
            dst_md = dnnl::memory::desc({key.batch, key.m, key.n}, dst_dt, {key.stride_c, sc_r, sc_c});
            if (key.has_bias) {
                bias_md = dnnl::memory::desc({1, key.m, 1}, bias_dt, {key.m, 1, 1});
            }
        } else {
            src_md = dnnl::memory::desc({key.m, key.k}, src_dt, {sa_r, sa_c});
            wei_md = dnnl::memory::desc({key.k, key.n}, wei_dt, {sb_r, sb_c});
            dst_md = dnnl::memory::desc({key.m, key.n}, dst_dt, {sc_r, sc_c});
            if (key.has_bias) {
                bias_md = dnnl::memory::desc({key.m, 1}, bias_dt, {1, 1});
            }
        }

        dnnl::primitive_attr attr;
        if (key.has_alpha_scale) {
            attr.set_scales_mask(DNNL_ARG_SRC, 0);
        }

        dnnl::post_ops ops;
        if (key.has_sum) {
            ops.append_sum(beta_val);
        }
        bool do_relu = (key.epilogue == CUBLASLT_EPILOGUE_RELU ||
                        key.epilogue == CUBLASLT_EPILOGUE_RELU_BIAS ||
                        key.epilogue == CUBLASLT_EPILOGUE_RELU_AUX ||
                        key.epilogue == CUBLASLT_EPILOGUE_RELU_AUX_BIAS);
        bool do_gelu = (key.epilogue == CUBLASLT_EPILOGUE_GELU ||
                        key.epilogue == CUBLASLT_EPILOGUE_GELU_BIAS ||
                        key.epilogue == CUBLASLT_EPILOGUE_GELU_AUX ||
                        key.epilogue == CUBLASLT_EPILOGUE_GELU_AUX_BIAS);
        if (do_relu) {
            ops.append_eltwise(dnnl::algorithm::eltwise_relu, 0.0f, 0.0f);
        } else if (do_gelu) {
            ops.append_eltwise(dnnl::algorithm::eltwise_gelu_tanh, 0.0f, 0.0f);
        }
        if (key.has_sum || do_relu || do_gelu) {
            attr.set_post_ops(ops);
        }

        dnnl::matmul::primitive_desc pd = key.has_bias
            ? dnnl::matmul::primitive_desc(eng, src_md, wei_md, bias_md, dst_md, attr)
            : dnnl::matmul::primitive_desc(eng, src_md, wei_md, dst_md, attr);

        CachedMatmulEntry entry;
        entry.prim = dnnl::matmul(pd);
        entry.src_md = src_md;
        entry.wei_md = wei_md;
        entry.dst_md = dst_md;
        entry.bias_md = bias_md;
        entry.has_bias = key.has_bias != 0;
        entry.has_alpha_scale = key.has_alpha_scale != 0;

        {
            std::lock_guard<std::mutex> lock(lru_mu_);
            auto existing = map_.find(key);
            if (existing != map_.end()) {
                lru_.splice(lru_.begin(), lru_, existing->second.lru_it);
                return existing->second.entry;
            }
            if (map_.size() >= kMaxCacheEntries) {
                const DnnlMatmulKey& oldest = lru_.back();
                map_.erase(oldest);
                lru_.pop_back();
            }
            lru_.push_front(key);
            map_.emplace(key, MapNode{entry, lru_.begin()});
        }
        return entry;
    }

    /* Execute a cached oneDNN matmul directly on shared Level Zero USM pointers.
       If alpha != 1.0f, uploads alpha to a small device scalar and waits cleanly
       so the buffer is never freed before GPU completion. */
    void execute_matmul(
        sycl::queue& q,
        int64_t m, int64_t n, int64_t k,
        int a_type, const void* A, int64_t lda, bool trans_a, uint8_t order_a,
        int b_type, const void* B, int64_t ldb, bool trans_b, uint8_t order_b,
        int c_type, void* C, int64_t ldc, uint8_t order_c,
        int64_t batch, int64_t stride_a, int64_t stride_b, int64_t stride_c,
        float alpha, float beta,
        const void* bias = nullptr, int bias_type = CUDA_R_32F,
        uint32_t epilogue = CUBLASLT_EPILOGUE_DEFAULT)
    {
        if (m <= 0 || n <= 0) return;

        bool has_alpha_scale = (std::fabs(alpha - 1.0f) > 0.0f);
        bool has_sum = (std::fabs(beta) > 0.0f);
        bool has_bias = (bias != nullptr) &&
                        ((epilogue & CUBLASLT_EPILOGUE_BIAS) != 0);

        int32_t beta_bits = 0;
        if (has_sum) std::memcpy(&beta_bits, &beta, sizeof(float));

        DnnlMatmulKey key;
        key.m = m; key.n = n; key.k = k;
        key.lda = lda; key.ldb = ldb; key.ldc = ldc;
        key.batch = (batch > 1) ? batch : 1;
        key.stride_a = (batch > 1) ? stride_a : 0;
        key.stride_b = (batch > 1) ? stride_b : 0;
        key.stride_c = (batch > 1) ? stride_c : 0;
        key.a_type = a_type;
        key.b_type = b_type;
        key.c_type = c_type;
        key.bias_type = has_bias ? bias_type : 0;
        key.trans_a = trans_a ? 1 : 0;
        key.trans_b = trans_b ? 1 : 0;
        key.order_a = order_a;
        key.order_b = order_b;
        key.order_c = order_c;
        key.has_bias = has_bias ? 1 : 0;
        key.has_alpha_scale = has_alpha_scale ? 1 : 0;
        key.has_sum = has_sum ? 1 : 0;
        key.epilogue = epilogue;
        key.beta_bits = beta_bits;
        key.context_id = context_key(q);

        CachedMatmulEntry entry = get_or_create_matmul(key, q, beta);
        dnnl::engine eng = get_engine(q);
        dnnl::stream strm = dnnl::sycl_interop::make_stream(eng, q);

        auto src_mem = dnnl::sycl_interop::make_memory(
            entry.src_md, eng, dnnl::sycl_interop::memory_kind::usm, const_cast<void*>(A));
        auto wei_mem = dnnl::sycl_interop::make_memory(
            entry.wei_md, eng, dnnl::sycl_interop::memory_kind::usm, const_cast<void*>(B));
        auto dst_mem = dnnl::sycl_interop::make_memory(
            entry.dst_md, eng, dnnl::sycl_interop::memory_kind::usm, C);

        std::unordered_map<int, dnnl::memory> args;
        args.emplace(DNNL_ARG_SRC, src_mem);
        args.emplace(DNNL_ARG_WEIGHTS, wei_mem);
        args.emplace(DNNL_ARG_DST, dst_mem);

        if (entry.has_bias) {
            auto bias_mem = dnnl::sycl_interop::make_memory(
                entry.bias_md, eng, dnnl::sycl_interop::memory_kind::usm, const_cast<void*>(bias));
            args.emplace(DNNL_ARG_BIAS, bias_mem);
        }

        float* alpha_dev = nullptr;
        std::vector<sycl::event> deps;
        if (entry.has_alpha_scale) {
            alpha_dev = sycl::malloc_device<float>(1, q);
            if (!alpha_dev) throw std::runtime_error("Failed to allocate device scalar for alpha");
            deps.push_back(q.memcpy(alpha_dev, &alpha, sizeof(float)));
            dnnl::memory::desc scale_md({1}, dnnl::memory::data_type::f32, {1});
            auto scale_mem = dnnl::sycl_interop::make_memory(
                scale_md, eng, dnnl::sycl_interop::memory_kind::usm, alpha_dev);
            args.emplace(DNNL_ARG_ATTR_SCALES | DNNL_ARG_SRC, scale_mem);
        }

        try {
            sycl::event ev = dnnl::sycl_interop::execute(entry.prim, strm, args, deps);
            if (alpha_dev) {
                ev.wait();
                sycl::free(alpha_dev, q);
            }
        } catch (...) {
            if (alpha_dev) {
                q.wait();
                sycl::free(alpha_dev, q);
            }
            throw;
        }
    }

private:
    struct MapNode {
        CachedMatmulEntry entry;
        std::list<DnnlMatmulKey>::iterator lru_it;
    };

    std::mutex eng_mu_;
    std::unordered_map<uint64_t, dnnl::engine> engines_;

    std::mutex lru_mu_;
    std::list<DnnlMatmulKey> lru_;
    std::unordered_map<DnnlMatmulKey, MapNode, DnnlMatmulKeyHash> map_;
};

/* Helper: copy 2D matrix C -> D on SYCL queue (col-major or row-major) */
inline void copy_matrix_2d(
    sycl::queue& q,
    void* dst, int64_t ldd,
    const void* src, int64_t ldc,
    int64_t rows, int64_t cols,
    bool is_row_major, size_t elem_size)
{
    if (dst == src && ldd == ldc) return;
    int64_t inner = is_row_major ? cols : rows;
    int64_t outer = is_row_major ? rows : cols;
    size_t row_bytes = static_cast<size_t>(inner) * elem_size;
    if (ldd == inner && ldc == inner) {
        q.memcpy(dst, src, row_bytes * static_cast<size_t>(outer));
        return;
    }
    auto* d = static_cast<uint8_t*>(dst);
    auto* s = static_cast<const uint8_t*>(src);
    size_t d_pitch = static_cast<size_t>(ldd) * elem_size;
    size_t s_pitch = static_cast<size_t>(ldc) * elem_size;
    for (int64_t i = 0; i < outer; ++i) {
        q.memcpy(d + static_cast<size_t>(i) * d_pitch,
                 s + static_cast<size_t>(i) * s_pitch,
                 row_bytes);
    }
}

/* Helper: scale/zero matrix C in-place on GPU when k == 0 or alpha == 0 */
template <typename T>
inline void scale_matrix_kernel(
    sycl::queue& q, T* c, int64_t rows, int64_t cols, int64_t ldc,
    bool is_row_major, float beta)
{
    int64_t inner = is_row_major ? cols : rows;
    int64_t outer = is_row_major ? rows : cols;
    if (inner <= 0 || outer <= 0) return;
    if (beta == 1.0f) return;
    if (beta == 0.0f) {
        if (ldc == inner) {
            q.memset(c, 0, static_cast<size_t>(inner) * static_cast<size_t>(outer) * sizeof(T));
        } else {
            q.parallel_for(sycl::range<2>(static_cast<size_t>(outer), static_cast<size_t>(inner)),
                           [=](sycl::id<2> idx) {
                               c[static_cast<int64_t>(idx[0]) * ldc + static_cast<int64_t>(idx[1])] = T(0);
                           });
        }
        return;
    }
    q.parallel_for(sycl::range<2>(static_cast<size_t>(outer), static_cast<size_t>(inner)),
                   [=](sycl::id<2> idx) {
                       auto& v = c[static_cast<int64_t>(idx[0]) * ldc + static_cast<int64_t>(idx[1])];
                       v = static_cast<T>(static_cast<float>(v) * beta);
                   });
}

inline void scale_matrix_untyped(
    sycl::queue& q, void* c, int dt, int64_t rows, int64_t cols, int64_t ldc,
    bool is_row_major, float beta)
{
    switch (dt) {
        case CUDA_R_32F:  scale_matrix_kernel(q, static_cast<float*>(c), rows, cols, ldc, is_row_major, beta); break;
        case CUDA_R_16F:  scale_matrix_kernel(q, static_cast<sycl::half*>(c), rows, cols, ldc, is_row_major, beta); break;
        case CUDA_R_16BF: scale_matrix_kernel(q, static_cast<oneapi::mkl::bfloat16*>(c), rows, cols, ldc, is_row_major, beta); break;
        case CUDA_R_32I:  scale_matrix_kernel(q, static_cast<int32_t*>(c), rows, cols, ldc, is_row_major, beta); break;
        default: break;
    }
}

/* Optional auxiliary GELU derivative helper kernel (written on GPU when GELU_AUX epilogue is requested) */
inline void compute_gelu_aux_kernel(
    sycl::queue& q,
    void* aux, int aux_dt, int64_t aux_ld,
    const void* pre_act, int pre_dt, int64_t pre_ld,
    int64_t rows, int64_t cols, bool is_row_major)
{
    /* Wait — oneDNN applies GELU directly to D, so if caller explicitly requests
       GELU_AUX and passes aux workspace, copying D to aux keeps the buffer valid. */
    size_t sz_aux = cuda_data_type_size(aux_dt);
    size_t sz_pre = cuda_data_type_size(pre_dt);
    if (sz_aux == sz_pre && sz_aux > 0) {
        copy_matrix_2d(q, aux, aux_ld, pre_act, pre_ld, rows, cols, is_row_major, sz_aux);
    }
}

} // namespace a770_cublas
