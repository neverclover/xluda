// cudnn64_9.dll (and cudnn64_8.dll shim) backed by Intel oneDNN SYCL
// Zero-copy shared Level Zero USM interop via cuda_a770_core + thread-safe 512-entry LRU primitive cache.

#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <sycl/sycl.hpp>
#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_sycl.hpp>

#include "cuda_a770/a770_core_abi.h"
#include "cuda_a770/cuda_types.h"
#include "cuda_a770/a770_log.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#ifndef CUDNN_VERSION
#define CUDNN_VERSION 90100
#endif

#ifndef CUDNN_MAJOR
#define CUDNN_MAJOR 9
#define CUDNN_MINOR 1
#define CUDNN_PATCHLEVEL 0
#endif

#ifndef CUDNNWINAPI
#ifdef _WIN32
#define CUDNNWINAPI __stdcall
#else
#define CUDNNWINAPI
#endif
#endif

#define CUDNN_EXPORT extern "C"

// =========================================================================
// cuDNN ABI Types & Enumerations
// =========================================================================

using cudnnStatus_t = int;
using cudnnDataType_t = int;
using cudnnTensorFormat_t = int;
using cudnnConvolutionMode_t = int;
using cudnnMathType_t = int;
using cudnnConvolutionFwdAlgo_t = int;
using cudnnConvolutionBwdDataAlgo_t = int;
using cudnnConvolutionBwdFilterAlgo_t = int;
using cudnnActivationMode_t = int;
using cudnnNanPropagation_t = int;
using cudnnPoolingMode_t = int;
using cudnnSoftmaxAlgorithm_t = int;
using cudnnSoftmaxMode_t = int;
using cudnnBatchNormMode_t = int;
using cudnnBatchNormOps_t = int;
using cudnnOpTensorOp_t = int;
using cudnnDeterminism_t = int;
using cudnnReorderType_t = int;
using libraryPropertyType = int;
using cudnnBackendDescriptorType_t = int;
using cudnnBackendAttributeName_t = int;
using cudnnBackendAttributeType_t = int;

enum {
    CUDNN_STATUS_SUCCESS = 0,
    CUDNN_STATUS_NOT_INITIALIZED = 1,
    CUDNN_STATUS_ALLOC_FAILED = 2,
    CUDNN_STATUS_BAD_PARAM = 3,
    CUDNN_STATUS_INTERNAL_ERROR = 4,
    CUDNN_STATUS_INVALID_VALUE = 5,
    CUDNN_STATUS_ARCH_MISMATCH = 6,
    CUDNN_STATUS_MAPPING_ERROR = 7,
    CUDNN_STATUS_EXECUTION_FAILED = 8,
    CUDNN_STATUS_NOT_SUPPORTED = 9,
    CUDNN_STATUS_LICENSE_ERROR = 10,
    CUDNN_STATUS_RUNTIME_PREREQUISITE_MISSING = 11,
    CUDNN_STATUS_RUNTIME_IN_PROGRESS = 12,
    CUDNN_STATUS_RUNTIME_FP_OVERFLOW = 13,
    CUDNN_STATUS_VERSION_MISMATCH = 14
};

enum {
    CUDNN_DATA_FLOAT = 0,
    CUDNN_DATA_DOUBLE = 1,
    CUDNN_DATA_HALF = 2,
    CUDNN_DATA_INT8 = 3,
    CUDNN_DATA_INT32 = 4,
    CUDNN_DATA_INT8x4 = 5,
    CUDNN_DATA_UINT8 = 6,
    CUDNN_DATA_UINT8x4 = 7,
    CUDNN_DATA_INT8x32 = 8,
    CUDNN_DATA_BFLOAT16_STD = 9,
    CUDNN_DATA_INT64 = 10,
    CUDNN_DATA_BFLOAT16 = 11 // Task ABI specifies BF16=11; we also accept 9 (cuDNN 8/9 standard).
};

enum {
    CUDNN_TENSOR_NCHW = 0,
    CUDNN_TENSOR_NHWC = 1,
    CUDNN_TENSOR_NCHW_VECT_C = 2
};

enum {
    CUDNN_ACTIVATION_SIGMOID = 0,
    CUDNN_ACTIVATION_RELU = 1,
    CUDNN_ACTIVATION_TANH = 2,
    CUDNN_ACTIVATION_CLIPPED_RELU = 3,
    CUDNN_ACTIVATION_ELU = 4,
    CUDNN_ACTIVATION_IDENTITY = 5,
    CUDNN_ACTIVATION_SWISH = 6
};

enum {
    CUDNN_POOLING_MAX = 0,
    CUDNN_POOLING_AVERAGE_COUNT_INCLUDE_PADDING = 1,
    CUDNN_POOLING_AVERAGE_COUNT_EXCLUDE_PADDING = 2,
    CUDNN_POOLING_MAX_DETERMINISTIC = 3
};

enum {
    CUDNN_SOFTMAX_FAST = 0,
    CUDNN_SOFTMAX_ACCURATE = 1,
    CUDNN_SOFTMAX_LOG = 2
};

enum {
    CUDNN_SOFTMAX_MODE_INSTANCE = 0,
    CUDNN_SOFTMAX_MODE_CHANNEL = 1
};

enum {
    CUDNN_BATCHNORM_PER_ACTIVATION = 0,
    CUDNN_BATCHNORM_SPATIAL = 1,
    CUDNN_BATCHNORM_SPATIAL_PERSISTENT = 2
};

enum {
    CUDNN_OP_TENSOR_ADD = 0,
    CUDNN_OP_TENSOR_MUL = 1,
    CUDNN_OP_TENSOR_MIN = 2,
    CUDNN_OP_TENSOR_MAX = 3,
    CUDNN_OP_TENSOR_SQRT = 4,
    CUDNN_OP_TENSOR_NOT = 5
};

enum {
    CUDNN_CONVOLUTION = 0,
    CUDNN_CROSS_CORRELATION = 1
};

enum {
    CUDNN_DEFAULT_MATH = 0,
    CUDNN_TENSOR_OP_MATH = 1,
    CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION = 2,
    CUDNN_FMA_MATH = 3
};

enum {
    CUDNN_NON_DETERMINISTIC = 0,
    CUDNN_DETERMINISTIC = 1
};

enum {
    CUDNN_MAJOR_VERSION = 0,
    CUDNN_MINOR_VERSION = 1,
    CUDNN_PATCH_LEVEL = 2
};

enum {
    CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM = 0,
    CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM = 1,
    CUDNN_CONVOLUTION_FWD_ALGO_GEMM = 2,
    CUDNN_CONVOLUTION_FWD_ALGO_DIRECT = 3,
    CUDNN_CONVOLUTION_FWD_ALGO_FFT = 4,
    CUDNN_CONVOLUTION_FWD_ALGO_FFT_TILING = 5,
    CUDNN_CONVOLUTION_FWD_ALGO_WINOGRAD = 6,
    CUDNN_CONVOLUTION_FWD_ALGO_WINOGRAD_NONFUSED = 7,
    CUDNN_CONVOLUTION_FWD_ALGO_COUNT = 8
};

enum {
    CUDNN_CONVOLUTION_BWD_DATA_ALGO_0 = 0,
    CUDNN_CONVOLUTION_BWD_DATA_ALGO_1 = 1,
    CUDNN_CONVOLUTION_BWD_DATA_ALGO_FFT = 2,
    CUDNN_CONVOLUTION_BWD_DATA_ALGO_FFT_TILING = 3,
    CUDNN_CONVOLUTION_BWD_DATA_ALGO_WINOGRAD = 4,
    CUDNN_CONVOLUTION_BWD_DATA_ALGO_WINOGRAD_NONFUSED = 5,
    CUDNN_CONVOLUTION_BWD_DATA_ALGO_COUNT = 6
};

enum {
    CUDNN_CONVOLUTION_BWD_FILTER_ALGO_0 = 0,
    CUDNN_CONVOLUTION_BWD_FILTER_ALGO_1 = 1,
    CUDNN_CONVOLUTION_BWD_FILTER_ALGO_FFT = 2,
    CUDNN_CONVOLUTION_BWD_FILTER_ALGO_3 = 3,
    CUDNN_CONVOLUTION_BWD_FILTER_ALGO_WINOGRAD = 4,
    CUDNN_CONVOLUTION_BWD_FILTER_ALGO_WINOGRAD_NONFUSED = 5,
    CUDNN_CONVOLUTION_BWD_FILTER_ALGO_FFT_TILING = 6,
    CUDNN_CONVOLUTION_BWD_FILTER_ALGO_COUNT = 7
};

struct cudnnConvolutionFwdAlgoPerf_t {
    cudnnConvolutionFwdAlgo_t algo;
    cudnnStatus_t status;
    float time;
    size_t memory;
    cudnnDeterminism_t determinism;
    cudnnMathType_t mathType;
    int reserved[3];
};

struct cudnnConvolutionBwdDataAlgoPerf_t {
    cudnnConvolutionBwdDataAlgo_t algo;
    cudnnStatus_t status;
    float time;
    size_t memory;
    cudnnDeterminism_t determinism;
    cudnnMathType_t mathType;
    int reserved[3];
};

struct cudnnConvolutionBwdFilterAlgoPerf_t {
    cudnnConvolutionBwdFilterAlgo_t algo;
    cudnnStatus_t status;
    float time;
    size_t memory;
    cudnnDeterminism_t determinism;
    cudnnMathType_t mathType;
    int reserved[3];
};

// =========================================================================
// Internal Descriptor Definitions
// =========================================================================

static constexpr int CUDNN_DIM_MAX = 8;

struct cudnnContext {
    int device_index = 0;
    a770_stream_t stream = nullptr;
    std::shared_ptr<dnnl::engine> engine;
    std::shared_ptr<dnnl::stream> dstream;
    void* user_callback = nullptr;
    unsigned int callback_mask = 0;
};

struct cudnnTensorStruct {
    cudnnDataType_t data_type = CUDNN_DATA_FLOAT;
    cudnnTensorFormat_t format = CUDNN_TENSOR_NCHW;
    int nb_dims = 4;
    int dims[CUDNN_DIM_MAX] = {1, 1, 1, 1, 1, 1, 1, 1};
    int strides[CUDNN_DIM_MAX] = {1, 1, 1, 1, 1, 1, 1, 1};
    bool has_explicit_strides = false;
};

struct cudnnFilterStruct {
    cudnnDataType_t data_type = CUDNN_DATA_FLOAT;
    cudnnTensorFormat_t format = CUDNN_TENSOR_NCHW;
    int nb_dims = 4;
    int dims[CUDNN_DIM_MAX] = {1, 1, 1, 1, 1, 1, 1, 1};
};

struct cudnnConvolutionStruct {
    int array_length = 2;
    int pad[CUDNN_DIM_MAX] = {};
    int stride[CUDNN_DIM_MAX] = {1, 1, 1, 1, 1, 1, 1, 1};
    int dilation[CUDNN_DIM_MAX] = {1, 1, 1, 1, 1, 1, 1, 1};
    cudnnConvolutionMode_t mode = CUDNN_CROSS_CORRELATION;
    cudnnDataType_t compute_type = CUDNN_DATA_FLOAT;
    int group_count = 1;
    cudnnMathType_t math_type = CUDNN_DEFAULT_MATH;
    cudnnReorderType_t reorder_type = 0;
};

struct cudnnActivationStruct {
    cudnnActivationMode_t mode = CUDNN_ACTIVATION_IDENTITY;
    cudnnNanPropagation_t nan_opt = 0;
    double coef = 0.0;
};

struct cudnnPoolingStruct {
    cudnnPoolingMode_t mode = CUDNN_POOLING_MAX;
    cudnnNanPropagation_t nan_opt = 0;
    int nb_dims = 2;
    int window_dim[CUDNN_DIM_MAX] = {1, 1, 1, 1, 1, 1, 1, 1};
    int padding[CUDNN_DIM_MAX] = {};
    int stride[CUDNN_DIM_MAX] = {1, 1, 1, 1, 1, 1, 1, 1};
};

struct cudnnOpTensorStruct {
    cudnnOpTensorOp_t op = CUDNN_OP_TENSOR_ADD;
    cudnnDataType_t comp_type = CUDNN_DATA_FLOAT;
    cudnnNanPropagation_t nan_opt = 0;
};

struct cudnnReduceTensorStruct {
    int op = 0;
    cudnnDataType_t comp_type = CUDNN_DATA_FLOAT;
    cudnnNanPropagation_t nan_opt = 0;
    int reduce_indices = 0;
    int indices_type = 0;
};

struct cudnnDropoutStruct {
    float dropout = 0.0f;
    void* states = nullptr;
    size_t state_size = 0;
    unsigned long long seed = 0;
};

struct cudnnLRNStruct {
    unsigned lrnN = 5;
    double lrnAlpha = 1e-4;
    double lrnBeta = 0.75;
    double lrnK = 2.0;
};

struct cudnnSpatialTransformerStruct {
    int sampler_type = 0;
    cudnnDataType_t data_type = CUDNN_DATA_FLOAT;
    int nb_dims = 4;
    int dims[CUDNN_DIM_MAX] = {};
};

struct cudnnRNNStruct {
    int algo = 0;
    int cell_mode = 0;
    int bias_mode = 0;
    int dir_mode = 0;
    int input_mode = 0;
    cudnnDataType_t data_type = CUDNN_DATA_FLOAT;
    cudnnDataType_t math_prec = CUDNN_DATA_FLOAT;
    cudnnMathType_t math_type = CUDNN_DEFAULT_MATH;
    int32_t input_size = 0;
    int32_t hidden_size = 0;
    int32_t proj_size = 0;
    int32_t num_layers = 1;
    double aux_flags = 0.0;
};

struct cudnnRNNDataStruct {
    cudnnDataType_t data_type = CUDNN_DATA_FLOAT;
    int layout = 0;
    int max_seq_length = 0;
    int batch_size = 0;
    int vector_size = 0;
};

struct cudnnCTCLossStruct {
    cudnnDataType_t comp_type = CUDNN_DATA_FLOAT;
    int norm_mode = 1; /* CUDNN_LOSS_NORMALIZATION_SOFTMAX */
    cudnnNanPropagation_t grad_mode = 0;
    int max_label_length = 0;
};
using cudnnCTCLossDescriptor_t = cudnnCTCLossStruct*;

struct cudnnTensorTransformStruct {
    uint32_t nb_dims = 4;
    int dest_format = CUDNN_TENSOR_NCHW;
    int32_t pad_before[CUDNN_DIM_MAX] = {};
    int32_t pad_after[CUDNN_DIM_MAX] = {};
    uint32_t fold[CUDNN_DIM_MAX] = {};
    int direction = 0;
};

struct cudnnFusedOpsConstParamStruct { int dummy = 0; };
struct cudnnFusedOpsVariantParamStruct { int dummy = 0; };
struct cudnnFusedOpsPlanStruct { int dummy = 0; };

struct cudnnBackendDescriptorStruct {
    cudnnBackendDescriptorType_t type = 0;
    bool finalized = false;
    std::unordered_map<cudnnBackendAttributeName_t, std::vector<uint8_t>> attrs;
    std::unordered_map<cudnnBackendAttributeName_t, std::vector<std::shared_ptr<cudnnBackendDescriptorStruct>>> desc_refs;
};

using cudnnHandle_t = cudnnContext*;
using cudnnTensorDescriptor_t = cudnnTensorStruct*;
using cudnnFilterDescriptor_t = cudnnFilterStruct*;
using cudnnConvolutionDescriptor_t = cudnnConvolutionStruct*;
using cudnnActivationDescriptor_t = cudnnActivationStruct*;
using cudnnPoolingDescriptor_t = cudnnPoolingStruct*;
using cudnnOpTensorDescriptor_t = cudnnOpTensorStruct*;
using cudnnReduceTensorDescriptor_t = cudnnReduceTensorStruct*;
using cudnnDropoutDescriptor_t = cudnnDropoutStruct*;
using cudnnLRNDescriptor_t = cudnnLRNStruct*;
using cudnnSpatialTransformerDescriptor_t = cudnnSpatialTransformerStruct*;
using cudnnRNNDescriptor_t = cudnnRNNStruct*;
using cudnnRNNDataDescriptor_t = cudnnRNNDataStruct*;
using cudnnTensorTransformDescriptor_t = cudnnTensorTransformStruct*;
using cudnnFusedOpsConstParamPack_t = cudnnFusedOpsConstParamStruct*;
using cudnnFusedOpsVariantParamPack_t = cudnnFusedOpsVariantParamStruct*;
using cudnnFusedOpsPlan_t = cudnnFusedOpsPlanStruct*;
using cudnnBackendDescriptor_t = cudnnBackendDescriptorStruct*;

// =========================================================================
// Internal Runtime, Error Handling & SYCL / oneDNN Interop Helpers
// =========================================================================

namespace {

thread_local std::string g_last_error;

inline void set_last_error(const char* msg) {
    g_last_error = msg ? msg : "";
}

inline cudnnStatus_t translate_exception(const char* api_name) {
    try {
        throw;
    } catch (const dnnl::error& e) {
        A770_WARN("cudnn[%s] oneDNN error (status=%d): %s", api_name, static_cast<int>(e.status), e.what());
        set_last_error(e.what());
        if (e.status == dnnl_out_of_memory) return CUDNN_STATUS_ALLOC_FAILED;
        if (e.status == dnnl_invalid_arguments) return CUDNN_STATUS_BAD_PARAM;
        if (e.status == dnnl_unimplemented) return CUDNN_STATUS_NOT_SUPPORTED;
        return CUDNN_STATUS_EXECUTION_FAILED;
    } catch (const sycl::exception& e) {
        A770_WARN("cudnn[%s] SYCL error: %s", api_name, e.what());
        set_last_error(e.what());
        return CUDNN_STATUS_EXECUTION_FAILED;
    } catch (const std::bad_alloc& e) {
        A770_WARN("cudnn[%s] bad_alloc: %s", api_name, e.what());
        set_last_error(e.what());
        return CUDNN_STATUS_ALLOC_FAILED;
    } catch (const std::exception& e) {
        A770_WARN("cudnn[%s] exception: %s", api_name, e.what());
        set_last_error(e.what());
        return CUDNN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        A770_WARN("cudnn[%s] unknown exception", api_name);
        set_last_error("unknown exception");
        return CUDNN_STATUS_INTERNAL_ERROR;
    }
}

#define CUDNN_TRY try {
#define CUDNN_CATCH(name) } catch (...) { return translate_exception(name); }

inline size_t dtype_size(cudnnDataType_t dt) {
    switch (dt) {
        case CUDNN_DATA_FLOAT: return 4;
        case CUDNN_DATA_DOUBLE: return 8;
        case CUDNN_DATA_HALF: return 2;
        case CUDNN_DATA_BFLOAT16:
        case CUDNN_DATA_BFLOAT16_STD: return 2;
        case CUDNN_DATA_INT8:
        case CUDNN_DATA_UINT8: return 1;
        case CUDNN_DATA_INT32: return 4;
        case CUDNN_DATA_INT64: return 8;
        default: return 0;
    }
}

inline dnnl::memory::data_type to_dnnl_dt(cudnnDataType_t dt) {
    switch (dt) {
        case CUDNN_DATA_FLOAT: return dnnl::memory::data_type::f32;
        case CUDNN_DATA_DOUBLE: return dnnl::memory::data_type::f64;
        case CUDNN_DATA_HALF: return dnnl::memory::data_type::f16;
        case CUDNN_DATA_BFLOAT16:
        case CUDNN_DATA_BFLOAT16_STD: return dnnl::memory::data_type::bf16;
        case CUDNN_DATA_INT8: return dnnl::memory::data_type::s8;
        case CUDNN_DATA_UINT8: return dnnl::memory::data_type::u8;
        case CUDNN_DATA_INT32: return dnnl::memory::data_type::s32;
        default: return dnnl::memory::data_type::undef;
    }
}

inline float read_scalar_f32(const void* ptr, cudnnDataType_t dt) {
    if (!ptr) return 0.0f;
    if (dt == CUDNN_DATA_DOUBLE) return static_cast<float>(*static_cast<const double*>(ptr));
    return *static_cast<const float*>(ptr);
}

inline uint32_t float_bits(float v) {
    uint32_t b = 0;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}

// =========================================================================
// Cached oneDNN Engine / Stream Manager (zero-copy over core SYCL objects)
// =========================================================================

struct EngineStreamRegistry {
    std::mutex mu;
    std::unordered_map<int, std::shared_ptr<dnnl::engine>> engines;
    std::unordered_map<a770_stream_t, std::shared_ptr<dnnl::stream>> streams;

    std::shared_ptr<dnnl::engine> get_engine(int device_index) {
        std::lock_guard<std::mutex> lock(mu);
        auto it = engines.find(device_index);
        if (it != engines.end()) return it->second;

        void* raw_dev = a770_get_sycl_device(device_index);
        void* raw_ctx = a770_get_sycl_context(device_index);
        if (!raw_dev || !raw_ctx) {
            throw std::runtime_error("a770_get_sycl_device/context returned null");
        }
        auto* sdev = static_cast<sycl::device*>(raw_dev);
        auto* sctx = static_cast<sycl::context*>(raw_ctx);
        auto eng = std::make_shared<dnnl::engine>(dnnl::sycl_interop::make_engine(*sdev, *sctx));
        engines.emplace(device_index, eng);
        return eng;
    }

    std::shared_ptr<dnnl::stream> get_stream(int device_index, a770_stream_t s, const std::shared_ptr<dnnl::engine>& eng) {
        if (!s) s = a770_get_default_stream(device_index);
        if (!s) {
            throw std::runtime_error("a770_get_default_stream returned null");
        }
        std::lock_guard<std::mutex> lock(mu);
        auto it = streams.find(s);
        if (it != streams.end()) return it->second;

        void* raw_q = a770_get_sycl_queue(s);
        if (!raw_q) {
            throw std::runtime_error("a770_get_sycl_queue returned null");
        }
        auto* sq = static_cast<sycl::queue*>(raw_q);
        auto dstr = std::make_shared<dnnl::stream>(dnnl::sycl_interop::make_stream(*eng, *sq));
        streams.emplace(s, dstr);
        return dstr;
    }

    void reset() {
        std::lock_guard<std::mutex> lock(mu);
        streams.clear();
        engines.clear();
    }
};

EngineStreamRegistry& registry() {
    static EngineStreamRegistry reg;
    return reg;
}

inline sycl::queue* get_sycl_queue(cudnnHandle_t handle) {
    a770_stream_t s = handle->stream ? handle->stream : a770_get_default_stream(handle->device_index);
    return static_cast<sycl::queue*>(a770_get_sycl_queue(s));
}

inline std::shared_ptr<dnnl::stream> ensure_dstream(cudnnHandle_t handle) {
    if (!handle->engine) {
        handle->engine = registry().get_engine(handle->device_index);
    }
    if (!handle->dstream) {
        handle->dstream = registry().get_stream(handle->device_index, handle->stream, handle->engine);
    }
    return handle->dstream;
}

// RAII USM temp buffer owned via cuda_a770_core (zero host staging)
struct ScopedUsm {
    void* ptr = nullptr;
    size_t bytes = 0;
    sycl::queue* q = nullptr;

    ScopedUsm() = default;
    ScopedUsm(int dev, size_t nbytes, sycl::queue* queue) : bytes(nbytes), q(queue) {
        if (nbytes > 0) {
            int rc = a770_malloc_device(dev, nbytes, &ptr);
            if (rc != 0 || !ptr) {
                throw std::bad_alloc();
            }
        }
    }
    ScopedUsm(const ScopedUsm&) = delete;
    ScopedUsm& operator=(const ScopedUsm&) = delete;
    ScopedUsm(ScopedUsm&& o) noexcept : ptr(o.ptr), bytes(o.bytes), q(o.q) {
        o.ptr = nullptr;
        o.bytes = 0;
        o.q = nullptr;
    }
    ScopedUsm& operator=(ScopedUsm&& o) noexcept {
        if (this != &o) {
            release();
            ptr = o.ptr;
            bytes = o.bytes;
            q = o.q;
            o.ptr = nullptr;
            o.bytes = 0;
            o.q = nullptr;
        }
        return *this;
    }
    void release() {
        if (ptr) {
            if (q) {
                try { q->wait(); } catch (...) {}
            }
            a770_free(ptr);
            ptr = nullptr;
            bytes = 0;
        }
    }
    ~ScopedUsm() { release(); }
};

// Zero-copy USM memory wrapper
inline dnnl::memory wrap_usm(const dnnl::memory::desc& md, const dnnl::engine& eng, const void* ptr) {
    return dnnl::sycl_interop::make_memory(md, eng, dnnl::sycl_interop::memory_kind::usm, const_cast<void*>(ptr));
}

// =========================================================================
// Thread-Safe LRU Primitive Cache (capacity = 512)
// =========================================================================

enum class PrimKind : int {
    ConvFwd = 1,
    ConvBwdData = 2,
    ConvBwdWeights = 3,
    PoolFwd = 4,
    PoolBwd = 5,
    BatchNormFwd = 6,
    BatchNormBwd = 7,
    EltwiseFwd = 8,
    EltwiseBwd = 9,
    SoftmaxFwd = 10,
    SoftmaxBwd = 11,
    Binary = 12,
    Reorder = 13
};

struct PrimCacheKey {
    PrimKind kind = PrimKind::ConvFwd;
    int device_index = 0;
    int prop_kind = 0;
    int algo = 0;
    int flags = 0;
    int groups = 1;
    int ndims = 0;
    int post_op_kind = 0;
    int post_op_algo = 0;
    int dtype[4] = {};
    int fmt[4] = {};
    int64_t dims[4][6] = {};
    int64_t spatial_stride[3] = {};
    int64_t spatial_kernel[3] = {};
    int64_t pad_l[3] = {};
    int64_t pad_r[3] = {};
    int64_t dilates[3] = {};
    int64_t tensor_strides[4][5] = {};
    uint32_t fparam[4] = {};

    PrimCacheKey() { std::memset(this, 0, sizeof(*this)); }

    bool operator==(const PrimCacheKey& o) const {
        return std::memcmp(this, &o, sizeof(*this)) == 0;
    }
};

struct PrimCacheKeyHash {
    size_t operator()(const PrimCacheKey& k) const noexcept {
        const auto* bytes = reinterpret_cast<const uint8_t*>(&k);
        uint64_t h = 14695981039346656037ULL;
        const size_t n = sizeof(PrimCacheKey);
        for (size_t i = 0; i < n; ++i) {
            h ^= bytes[i];
            h *= 1099511628211ULL;
        }
        return static_cast<size_t>(h);
    }
};

struct CachedPrimitive {
    dnnl::primitive prim;
    dnnl::memory::desc src_md;
    dnnl::memory::desc weights_md;
    dnnl::memory::desc bias_md;
    dnnl::memory::desc dst_md;
    dnnl::memory::desc ws_md;
    size_t scratchpad_size = 0;
    bool needs_src_reorder = false;
    bool needs_weights_reorder = false;
    bool needs_dst_reorder = false;
    dnnl::memory::desc user_src_md;
    dnnl::memory::desc user_weights_md;
    dnnl::memory::desc user_dst_md;
};

class LruPrimitiveCache {
public:
    static constexpr size_t kCapacity = 512;

    std::shared_ptr<CachedPrimitive> get(const PrimCacheKey& key) {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = map_.find(key);
        if (it == map_.end()) return nullptr;
        list_.splice(list_.begin(), list_, it->second);
        return it->second->second;
    }

    void put(const PrimCacheKey& key, const std::shared_ptr<CachedPrimitive>& val) {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = map_.find(key);
        if (it != map_.end()) {
            it->second->second = val;
            list_.splice(list_.begin(), list_, it->second);
            return;
        }
        if (list_.size() >= kCapacity) {
            auto& back = list_.back();
            map_.erase(back.first);
            list_.pop_back();
        }
        list_.emplace_front(key, val);
        map_.emplace(key, list_.begin());
    }

    void clear() {
        std::lock_guard<std::mutex> lock(mu_);
        map_.clear();
        list_.clear();
    }

private:
    using Entry = std::pair<PrimCacheKey, std::shared_ptr<CachedPrimitive>>;
    std::mutex mu_;
    std::list<Entry> list_;
    std::unordered_map<PrimCacheKey, std::list<Entry>::iterator, PrimCacheKeyHash> map_;
};

LruPrimitiveCache& prim_cache() {
    static LruPrimitiveCache cache;
    return cache;
}

// =========================================================================
// Memory Descriptor Helpers
// =========================================================================

inline dnnl::memory::format_tag tensor_format_tag(cudnnTensorFormat_t fmt, int ndims) {
    if (fmt == CUDNN_TENSOR_NHWC) {
        if (ndims == 3) return dnnl::memory::format_tag::nwc;
        if (ndims == 4) return dnnl::memory::format_tag::nhwc;
        if (ndims == 5) return dnnl::memory::format_tag::ndhwc;
    } else {
        if (ndims == 1) return dnnl::memory::format_tag::a;
        if (ndims == 2) return dnnl::memory::format_tag::nc;
        if (ndims == 3) return dnnl::memory::format_tag::ncw;
        if (ndims == 4) return dnnl::memory::format_tag::nchw;
        if (ndims == 5) return dnnl::memory::format_tag::ncdhw;
    }
    return dnnl::memory::format_tag::undef;
}

inline dnnl::memory::format_tag filter_format_tag(cudnnTensorFormat_t fmt, int spatial_dims, int groups) {
    const bool grouped = (groups > 1);
    if (fmt == CUDNN_TENSOR_NHWC) {
        if (!grouped) {
            if (spatial_dims == 1) return dnnl::memory::format_tag::owi;
            if (spatial_dims == 2) return dnnl::memory::format_tag::ohwi;
            if (spatial_dims == 3) return dnnl::memory::format_tag::odhwi;
        } else {
            if (spatial_dims == 1) return dnnl::memory::format_tag::gowi;
            if (spatial_dims == 2) return dnnl::memory::format_tag::gohwi;
            if (spatial_dims == 3) return dnnl::memory::format_tag::godhwi;
        }
    } else {
        if (!grouped) {
            if (spatial_dims == 1) return dnnl::memory::format_tag::oiw;
            if (spatial_dims == 2) return dnnl::memory::format_tag::oihw;
            if (spatial_dims == 3) return dnnl::memory::format_tag::oidhw;
        } else {
            if (spatial_dims == 1) return dnnl::memory::format_tag::goiw;
            if (spatial_dims == 2) return dnnl::memory::format_tag::goihw;
            if (spatial_dims == 3) return dnnl::memory::format_tag::goidhw;
        }
    }
    return dnnl::memory::format_tag::undef;
}

inline void compute_default_strides(cudnnTensorFormat_t fmt, int nb_dims, const int* dims, int* strides) {
    if (nb_dims <= 0) return;
    if (fmt == CUDNN_TENSOR_NHWC && nb_dims >= 3) {
        // Logical dims are [N, C, D1, ..., Dk]; memory order is [N, D1, ..., Dk, C]
        strides[1] = 1; // C
        int acc = dims[1];
        for (int i = nb_dims - 1; i >= 2; --i) {
            strides[i] = acc;
            acc *= dims[i];
        }
        strides[0] = acc; // N
    } else {
        int acc = 1;
        for (int i = nb_dims - 1; i >= 0; --i) {
            strides[i] = acc;
            acc *= dims[i];
        }
    }
}

inline int64_t tensor_numel(const cudnnTensorStruct* t) {
    int64_t total = 1;
    for (int i = 0; i < t->nb_dims; ++i) total *= t->dims[i];
    return total;
}

inline bool is_tensor_packed(const cudnnTensorStruct* t) {
    int expected[CUDNN_DIM_MAX] = {};
    compute_default_strides(t->format, t->nb_dims, t->dims, expected);
    for (int i = 0; i < t->nb_dims; ++i) {
        if (t->dims[i] > 1 && t->strides[i] != expected[i]) return false;
    }
    return true;
}

inline size_t tensor_span_bytes(const cudnnTensorStruct* t) {
    if (!t || t->nb_dims <= 0) return 0;
    int64_t max_off = 0;
    for (int i = 0; i < t->nb_dims; ++i) {
        if (t->dims[i] <= 0) return 0;
        max_off += static_cast<int64_t>(t->dims[i] - 1) * static_cast<int64_t>(t->strides[i]);
    }
    return static_cast<size_t>(max_off + 1) * dtype_size(t->data_type);
}

inline dnnl::memory::desc make_tensor_md(const cudnnTensorStruct* t) {
    dnnl::memory::data_type dt = to_dnnl_dt(t->data_type);
    if (dt == dnnl::memory::data_type::undef) {
        throw dnnl::error(dnnl_invalid_arguments, "unsupported tensor data type");
    }
    dnnl::memory::dims dims(t->nb_dims);
    for (int i = 0; i < t->nb_dims; ++i) dims[i] = t->dims[i];

    if (t->has_explicit_strides) {
        dnnl::memory::dims st(t->nb_dims);
        for (int i = 0; i < t->nb_dims; ++i) st[i] = t->strides[i];
        return dnnl::memory::desc(dims, dt, st);
    }
    auto tag = tensor_format_tag(t->format, t->nb_dims);
    if (tag != dnnl::memory::format_tag::undef) {
        return dnnl::memory::desc(dims, dt, tag);
    }
    dnnl::memory::dims st(t->nb_dims);
    for (int i = 0; i < t->nb_dims; ++i) st[i] = t->strides[i];
    return dnnl::memory::desc(dims, dt, st);
}

inline dnnl::memory::desc make_filter_md(const cudnnFilterStruct* w, int groups, bool any_tag = false) {
    dnnl::memory::data_type dt = to_dnnl_dt(w->data_type);
    if (dt == dnnl::memory::data_type::undef) {
        throw dnnl::error(dnnl_invalid_arguments, "unsupported filter data type");
    }
    const int spatial_dims = w->nb_dims - 2;
    if (groups > 1) {
        dnnl::memory::dims dims(w->nb_dims + 1);
        dims[0] = groups;
        dims[1] = w->dims[0] / groups;
        for (int i = 1; i < w->nb_dims; ++i) dims[i + 1] = w->dims[i];
        if (any_tag) return dnnl::memory::desc(dims, dt, dnnl::memory::format_tag::any);
        return dnnl::memory::desc(dims, dt, filter_format_tag(w->format, spatial_dims, groups));
    }
    dnnl::memory::dims dims(w->nb_dims);
    for (int i = 0; i < w->nb_dims; ++i) dims[i] = w->dims[i];
    if (any_tag) return dnnl::memory::desc(dims, dt, dnnl::memory::format_tag::any);
    return dnnl::memory::desc(dims, dt, filter_format_tag(w->format, spatial_dims, 1));
}

inline void key_store_tensor_md(PrimCacheKey& key, int slot, const cudnnTensorStruct* t) {
    key.dtype[slot] = t->data_type;
    key.fmt[slot] = t->has_explicit_strides ? (100 + t->format) : t->format;
    for (int i = 0; i < std::min(t->nb_dims, 6); ++i) key.dims[slot][i] = t->dims[i];
    if (t->has_explicit_strides && slot < 4) {
        for (int i = 0; i < std::min(t->nb_dims, 5); ++i) key.tensor_strides[slot][i] = t->strides[i];
    }
}

inline void key_store_md(PrimCacheKey& key, int slot, const dnnl::memory::desc& md) {
    key.dtype[slot] = static_cast<int>(md.get_data_type());
    const auto d = md.get_dims();
    for (size_t i = 0; i < std::min<size_t>(d.size(), 6); ++i) key.dims[slot][i] = d[i];
    const auto st = md.get_strides();
    if (slot < 4) {
        for (size_t i = 0; i < std::min<size_t>(st.size(), 5); ++i) key.tensor_strides[slot][i] = st[i];
    }
}

// =========================================================================
// Cached Basic Primitive Helpers (Reorder / Eltwise / Binary / Alpha-Beta)
// =========================================================================

inline std::shared_ptr<CachedPrimitive> get_reorder_prim(
    int dev, const dnnl::engine& eng,
    const dnnl::memory::desc& src_md,
    const dnnl::memory::desc& dst_md)
{
    PrimCacheKey key;
    key.kind = PrimKind::Reorder;
    key.device_index = dev;
    key.ndims = src_md.get_ndims();
    key_store_md(key, 0, src_md);
    key_store_md(key, 1, dst_md);

    if (auto hit = prim_cache().get(key)) return hit;

    dnnl::reorder::primitive_desc pd(eng, src_md, eng, dst_md);
    auto entry = std::make_shared<CachedPrimitive>();
    entry->prim = dnnl::reorder(pd);
    entry->src_md = src_md;
    entry->dst_md = dst_md;
    entry->scratchpad_size = pd.scratchpad_desc().get_size();
    prim_cache().put(key, entry);
    return entry;
}

inline sycl::event exec_with_optional_scratch(
    const CachedPrimitive& cp,
    const dnnl::engine& eng,
    const dnnl::stream& dstr,
    int dev,
    sycl::queue* q,
    std::unordered_map<int, dnnl::memory>& args,
    void* user_ws = nullptr,
    size_t user_ws_bytes = 0)
{
    ScopedUsm tmp_scratch;
    if (cp.scratchpad_size > 0) {
        void* sp_ptr = nullptr;
        if (user_ws && user_ws_bytes >= cp.scratchpad_size) {
            sp_ptr = user_ws;
        } else {
            tmp_scratch = ScopedUsm(dev, cp.scratchpad_size, q);
            sp_ptr = tmp_scratch.ptr;
        }
        dnnl::memory::desc sp_md({static_cast<dnnl::memory::dim>(cp.scratchpad_size)}, dnnl::memory::data_type::u8, dnnl::memory::format_tag::a);
        args[DNNL_ARG_SCRATCHPAD] = wrap_usm(sp_md, eng, sp_ptr);
    }
    sycl::event ev = dnnl::sycl_interop::execute(cp.prim, dstr, args);
    if (tmp_scratch.ptr) ev.wait();
    return ev;
}

inline void exec_reorder(
    int dev, const dnnl::engine& eng, const dnnl::stream& dstr, sycl::queue* q,
    const dnnl::memory::desc& src_md, const void* src_ptr,
    const dnnl::memory::desc& dst_md, void* dst_ptr)
{
    auto cp = get_reorder_prim(dev, eng, src_md, dst_md);
    std::unordered_map<int, dnnl::memory> args;
    args[DNNL_ARG_SRC] = wrap_usm(src_md, eng, src_ptr);
    args[DNNL_ARG_DST] = wrap_usm(dst_md, eng, dst_ptr);
    exec_with_optional_scratch(*cp, eng, dstr, dev, q, args);
}

inline std::shared_ptr<CachedPrimitive> get_eltwise_fwd_prim(
    int dev, const dnnl::engine& eng,
    dnnl::algorithm algo,
    const dnnl::memory::desc& md,
    float alpha, float beta)
{
    PrimCacheKey key;
    key.kind = PrimKind::EltwiseFwd;
    key.device_index = dev;
    key.prop_kind = static_cast<int>(dnnl::prop_kind::forward_inference);
    key.algo = static_cast<int>(algo);
    key.ndims = md.get_ndims();
    key_store_md(key, 0, md);
    key.fparam[0] = float_bits(alpha);
    key.fparam[1] = float_bits(beta);

    if (auto hit = prim_cache().get(key)) return hit;

    dnnl::eltwise_forward::primitive_desc pd(eng, dnnl::prop_kind::forward_inference, algo, md, md, alpha, beta);
    auto entry = std::make_shared<CachedPrimitive>();
    entry->prim = dnnl::eltwise_forward(pd);
    entry->src_md = md;
    entry->dst_md = md;
    entry->scratchpad_size = pd.scratchpad_desc().get_size();
    prim_cache().put(key, entry);
    return entry;
}

inline std::shared_ptr<CachedPrimitive> get_binary_prim(
    int dev, const dnnl::engine& eng,
    dnnl::algorithm algo,
    const dnnl::memory::desc& src0_md,
    const dnnl::memory::desc& src1_md,
    const dnnl::memory::desc& dst_md)
{
    PrimCacheKey key;
    key.kind = PrimKind::Binary;
    key.device_index = dev;
    key.algo = static_cast<int>(algo);
    key.ndims = dst_md.get_ndims();
    key_store_md(key, 0, src0_md);
    key_store_md(key, 1, src1_md);
    key_store_md(key, 2, dst_md);

    if (auto hit = prim_cache().get(key)) return hit;

    dnnl::binary::primitive_desc pd(eng, algo, src0_md, src1_md, dst_md);
    auto entry = std::make_shared<CachedPrimitive>();
    entry->prim = dnnl::binary(pd);
    entry->src_md = src0_md;
    entry->weights_md = src1_md;
    entry->dst_md = dst_md;
    entry->scratchpad_size = pd.scratchpad_desc().get_size();
    prim_cache().put(key, entry);
    return entry;
}

inline void scale_tensor_inplace(
    int dev, const dnnl::engine& eng, const dnnl::stream& dstr, sycl::queue* q,
    const dnnl::memory::desc& md, void* ptr, float factor)
{
    if (factor == 1.0f) return;
    auto cp = get_eltwise_fwd_prim(dev, eng, dnnl::algorithm::eltwise_linear, md, factor, 0.0f);
    std::unordered_map<int, dnnl::memory> args;
    auto m = wrap_usm(md, eng, ptr);
    args[DNNL_ARG_SRC] = m;
    args[DNNL_ARG_DST] = m;
    exec_with_optional_scratch(*cp, eng, dstr, dev, q, args);
}

inline void add_scaled_into(
    int dev, const dnnl::engine& eng, const dnnl::stream& dstr, sycl::queue* q,
    const dnnl::memory::desc& md, const void* src_tmp, void* dst, float alpha, float beta)
{
    if (alpha != 1.0f) {
        scale_tensor_inplace(dev, eng, dstr, q, md, const_cast<void*>(src_tmp), alpha);
    }
    if (beta == 0.0f) {
        exec_reorder(dev, eng, dstr, q, md, src_tmp, md, dst);
        return;
    }
    if (beta != 1.0f) {
        scale_tensor_inplace(dev, eng, dstr, q, md, dst, beta);
    }
    auto cp = get_binary_prim(dev, eng, dnnl::algorithm::binary_add, md, md, md);
    std::unordered_map<int, dnnl::memory> args;
    auto mdst = wrap_usm(md, eng, dst);
    args[DNNL_ARG_SRC_0] = mdst;
    args[DNNL_ARG_SRC_1] = wrap_usm(md, eng, src_tmp);
    args[DNNL_ARG_DST] = mdst;
    exec_with_optional_scratch(*cp, eng, dstr, dev, q, args);
}

// Handles arbitrary (alpha, beta) for any oneDNN primitive producing an output tensor matching out_md.
// Zero extra allocation on the hot path (alpha == 1 && beta == 0).
template <typename RunnerFn>
inline void run_with_alpha_beta(
    int dev, const dnnl::engine& eng, const dnnl::stream& dstr, sycl::queue* q,
    const dnnl::memory::desc& out_md, void* out_ptr,
    float alpha, float beta,
    RunnerFn&& runner)
{
    if (alpha == 0.0f) {
        if (beta == 0.0f) {
            scale_tensor_inplace(dev, eng, dstr, q, out_md, out_ptr, 0.0f);
        } else if (beta != 1.0f) {
            scale_tensor_inplace(dev, eng, dstr, q, out_md, out_ptr, beta);
        }
        return;
    }
    if (alpha == 1.0f && beta == 0.0f) {
        runner(out_ptr);
        return;
    }
    ScopedUsm tmp(dev, out_md.get_size(), q);
    runner(tmp.ptr);
    add_scaled_into(dev, eng, dstr, q, out_md, tmp.ptr, out_ptr, alpha, beta);
    q->wait();
}

inline bool activation_to_dnnl(const cudnnActivationStruct* act, dnnl::algorithm& out_algo, float& out_alpha, float& out_beta) {
    out_alpha = 0.0f;
    out_beta = 0.0f;
    if (!act) {
        out_algo = dnnl::algorithm::eltwise_linear;
        out_alpha = 1.0f;
        return true;
    }
    switch (act->mode) {
        case CUDNN_ACTIVATION_SIGMOID:
            out_algo = dnnl::algorithm::eltwise_logistic;
            return true;
        case CUDNN_ACTIVATION_RELU:
            out_algo = dnnl::algorithm::eltwise_relu;
            out_alpha = 0.0f;
            return true;
        case CUDNN_ACTIVATION_TANH:
            out_algo = dnnl::algorithm::eltwise_tanh;
            return true;
        case CUDNN_ACTIVATION_CLIPPED_RELU:
            out_algo = dnnl::algorithm::eltwise_clip;
            out_alpha = 0.0f;
            out_beta = static_cast<float>(act->coef);
            return true;
        case CUDNN_ACTIVATION_ELU:
            out_algo = dnnl::algorithm::eltwise_elu;
            out_alpha = static_cast<float>(act->coef);
            return true;
        case CUDNN_ACTIVATION_IDENTITY:
            out_algo = dnnl::algorithm::eltwise_linear;
            out_alpha = 1.0f;
            out_beta = 0.0f;
            return true;
        case CUDNN_ACTIVATION_SWISH:
            out_algo = dnnl::algorithm::eltwise_swish;
            out_alpha = (act->coef > 0.0) ? static_cast<float>(act->coef) : 1.0f;
            return true;
        default:
            return false;
    }
}

inline bool pooling_to_dnnl(cudnnPoolingMode_t mode, dnnl::algorithm& out_algo) {
    switch (mode) {
        case CUDNN_POOLING_MAX:
        case CUDNN_POOLING_MAX_DETERMINISTIC:
            out_algo = dnnl::algorithm::pooling_max;
            return true;
        case CUDNN_POOLING_AVERAGE_COUNT_INCLUDE_PADDING:
            out_algo = dnnl::algorithm::pooling_avg_include_padding;
            return true;
        case CUDNN_POOLING_AVERAGE_COUNT_EXCLUDE_PADDING:
            out_algo = dnnl::algorithm::pooling_avg_exclude_padding;
            return true;
        default:
            return false;
    }
}

inline void build_conv_spatial_params(
    const cudnnConvolutionStruct* conv,
    const cudnnTensorStruct* x,
    const cudnnFilterStruct* w,
    const cudnnTensorStruct* y,
    dnnl::memory::dims& strides,
    dnnl::memory::dims& dilates,
    dnnl::memory::dims& pad_l,
    dnnl::memory::dims& pad_r)
{
    const int sp = x->nb_dims - 2;
    strides.resize(sp);
    dilates.resize(sp);
    pad_l.resize(sp);
    pad_r.resize(sp);
    for (int i = 0; i < sp; ++i) {
        const int s = (i < conv->array_length && conv->stride[i] > 0) ? conv->stride[i] : 1;
        const int d = (i < conv->array_length && conv->dilation[i] > 0) ? conv->dilation[i] : 1;
        const int p = (i < conv->array_length) ? conv->pad[i] : 0;
        strides[i] = s;
        dilates[i] = d - 1; // oneDNN dilation is 0-based (0 == dilation 1)
        pad_l[i] = p;
        const int eff_k = (w->dims[i + 2] - 1) * d + 1;
        pad_r[i] = (y->dims[i + 2] - 1) * s + eff_k - x->dims[i + 2] - p;
    }
}

// =========================================================================
// Convolution Primitive Builders (with LRU Caching + format fallback)
// =========================================================================

inline std::shared_ptr<CachedPrimitive> get_conv_fwd_prim(
    int dev, const dnnl::engine& eng,
    const cudnnTensorStruct* x,
    const cudnnFilterStruct* w,
    const cudnnConvolutionStruct* conv,
    const cudnnTensorStruct* y,
    const cudnnTensorStruct* bias = nullptr,
    const cudnnActivationStruct* act = nullptr,
    float sum_scale = 0.0f)
{
    const int groups = std::max(1, conv->group_count);
    PrimCacheKey key;
    key.kind = PrimKind::ConvFwd;
    key.device_index = dev;
    key.prop_kind = static_cast<int>(dnnl::prop_kind::forward_inference);
    key.algo = static_cast<int>(dnnl::algorithm::convolution_direct);
    key.groups = groups;
    key.ndims = x->nb_dims;
    key_store_tensor_md(key, 0, x);
    key.dtype[1] = w->data_type;
    key.fmt[1] = w->format;
    for (int i = 0; i < std::min(w->nb_dims, 6); ++i) key.dims[1][i] = w->dims[i];
    key_store_tensor_md(key, 2, y);
    if (bias) key_store_tensor_md(key, 3, bias);
    const int sp = x->nb_dims - 2;
    for (int i = 0; i < std::min(sp, 3); ++i) {
        key.spatial_stride[i] = conv->stride[i];
        key.dilates[i] = conv->dilation[i];
        key.pad_l[i] = conv->pad[i];
    }
    dnnl::algorithm act_algo = dnnl::algorithm::eltwise_linear;
    float act_alpha = 1.0f, act_beta = 0.0f;
    const bool has_act = (act != nullptr && act->mode != CUDNN_ACTIVATION_IDENTITY);
    if (has_act) {
        if (!activation_to_dnnl(act, act_algo, act_alpha, act_beta)) {
            throw dnnl::error(dnnl_unimplemented, "unsupported activation post-op");
        }
        key.post_op_kind |= 1;
        key.post_op_algo = static_cast<int>(act_algo);
        key.fparam[0] = float_bits(act_alpha);
        key.fparam[1] = float_bits(act_beta);
    }
    if (sum_scale != 0.0f) {
        key.post_op_kind |= 2;
        key.fparam[2] = float_bits(sum_scale);
    }

    if (auto hit = prim_cache().get(key)) return hit;

    auto user_src_md = make_tensor_md(x);
    auto user_w_md = make_filter_md(w, groups, false);
    auto user_dst_md = make_tensor_md(y);
    dnnl::memory::desc bias_md;
    if (bias) {
        bias_md = dnnl::memory::desc({y->dims[1]}, to_dnnl_dt(bias->data_type), dnnl::memory::format_tag::a);
    }

    dnnl::memory::dims strides, dilates, pad_l, pad_r;
    build_conv_spatial_params(conv, x, w, y, strides, dilates, pad_l, pad_r);

    dnnl::primitive_attr attr;
    if (sum_scale != 0.0f || has_act) {
        dnnl::post_ops ops;
        if (sum_scale != 0.0f) ops.append_sum(sum_scale);
        if (has_act) ops.append_eltwise(act_algo, act_alpha, act_beta);
        attr.set_post_ops(ops);
    }

    dnnl::convolution_forward::primitive_desc pd;
    auto entry = std::make_shared<CachedPrimitive>();
    entry->user_src_md = user_src_md;
    entry->user_weights_md = user_w_md;
    entry->user_dst_md = user_dst_md;
    entry->bias_md = bias_md;

    // Try exact user layout first (zero reorder allocs, fully async); fallback to format_tag::any
    try {
        if (bias) {
            pd = dnnl::convolution_forward::primitive_desc(
                eng, dnnl::prop_kind::forward_inference, dnnl::algorithm::convolution_direct,
                user_src_md, user_w_md, bias_md, user_dst_md, strides, dilates, pad_l, pad_r, attr);
        } else {
            pd = dnnl::convolution_forward::primitive_desc(
                eng, dnnl::prop_kind::forward_inference, dnnl::algorithm::convolution_direct,
                user_src_md, user_w_md, user_dst_md, strides, dilates, pad_l, pad_r, attr);
        }
    } catch (const dnnl::error&) {
        auto any_src = dnnl::memory::desc(user_src_md.get_dims(), user_src_md.get_data_type(), dnnl::memory::format_tag::any);
        auto any_w = make_filter_md(w, groups, true);
        auto any_dst = dnnl::memory::desc(user_dst_md.get_dims(), user_dst_md.get_data_type(), dnnl::memory::format_tag::any);
        if (bias) {
            pd = dnnl::convolution_forward::primitive_desc(
                eng, dnnl::prop_kind::forward_inference, dnnl::algorithm::convolution_direct,
                any_src, any_w, bias_md, any_dst, strides, dilates, pad_l, pad_r, attr);
        } else {
            pd = dnnl::convolution_forward::primitive_desc(
                eng, dnnl::prop_kind::forward_inference, dnnl::algorithm::convolution_direct,
                any_src, any_w, any_dst, strides, dilates, pad_l, pad_r, attr);
        }
    }

    entry->src_md = pd.src_desc();
    entry->weights_md = pd.weights_desc();
    entry->dst_md = pd.dst_desc();
    entry->needs_src_reorder = (entry->src_md != user_src_md);
    entry->needs_weights_reorder = (entry->weights_md != user_w_md);
    entry->needs_dst_reorder = (entry->dst_md != user_dst_md);
    entry->scratchpad_size = pd.scratchpad_desc().get_size();
    entry->prim = dnnl::convolution_forward(pd);

    prim_cache().put(key, entry);
    return entry;
}

inline std::shared_ptr<CachedPrimitive> get_conv_bwd_data_prim(
    int dev, const dnnl::engine& eng,
    const cudnnTensorStruct* dx,
    const cudnnFilterStruct* w,
    const cudnnConvolutionStruct* conv,
    const cudnnTensorStruct* dy)
{
    const int groups = std::max(1, conv->group_count);
    PrimCacheKey key;
    key.kind = PrimKind::ConvBwdData;
    key.device_index = dev;
    key.algo = static_cast<int>(dnnl::algorithm::convolution_direct);
    key.groups = groups;
    key.ndims = dx->nb_dims;
    key_store_tensor_md(key, 0, dx);
    key.dtype[1] = w->data_type;
    key.fmt[1] = w->format;
    for (int i = 0; i < std::min(w->nb_dims, 6); ++i) key.dims[1][i] = w->dims[i];
    key_store_tensor_md(key, 2, dy);
    const int sp = dx->nb_dims - 2;
    for (int i = 0; i < std::min(sp, 3); ++i) {
        key.spatial_stride[i] = conv->stride[i];
        key.dilates[i] = conv->dilation[i];
        key.pad_l[i] = conv->pad[i];
    }

    if (auto hit = prim_cache().get(key)) return hit;

    auto user_dx_md = make_tensor_md(dx);
    auto user_w_md = make_filter_md(w, groups, false);
    auto user_dy_md = make_tensor_md(dy);
    dnnl::memory::dims strides, dilates, pad_l, pad_r;
    build_conv_spatial_params(conv, dx, w, dy, strides, dilates, pad_l, pad_r);

    dnnl::convolution_forward::primitive_desc fwd_hint;
    dnnl::convolution_backward_data::primitive_desc pd;
    try {
        fwd_hint = dnnl::convolution_forward::primitive_desc(
            eng, dnnl::prop_kind::forward_training, dnnl::algorithm::convolution_direct,
            user_dx_md, user_w_md, user_dy_md, strides, dilates, pad_l, pad_r);
        pd = dnnl::convolution_backward_data::primitive_desc(
            eng, dnnl::algorithm::convolution_direct,
            user_dx_md, user_w_md, user_dy_md, strides, dilates, pad_l, pad_r, fwd_hint);
    } catch (const dnnl::error&) {
        auto any_dx = dnnl::memory::desc(user_dx_md.get_dims(), user_dx_md.get_data_type(), dnnl::memory::format_tag::any);
        auto any_w = make_filter_md(w, groups, true);
        auto any_dy = dnnl::memory::desc(user_dy_md.get_dims(), user_dy_md.get_data_type(), dnnl::memory::format_tag::any);
        fwd_hint = dnnl::convolution_forward::primitive_desc(
            eng, dnnl::prop_kind::forward_training, dnnl::algorithm::convolution_direct,
            any_dx, any_w, any_dy, strides, dilates, pad_l, pad_r);
        pd = dnnl::convolution_backward_data::primitive_desc(
            eng, dnnl::algorithm::convolution_direct,
            any_dx, any_w, any_dy, strides, dilates, pad_l, pad_r, fwd_hint);
    }

    auto entry = std::make_shared<CachedPrimitive>();
    entry->user_src_md = user_dx_md;
    entry->user_weights_md = user_w_md;
    entry->user_dst_md = user_dy_md;
    entry->src_md = pd.diff_src_desc();
    entry->weights_md = pd.weights_desc();
    entry->dst_md = pd.diff_dst_desc();
    entry->needs_src_reorder = (entry->src_md != user_dx_md);
    entry->needs_weights_reorder = (entry->weights_md != user_w_md);
    entry->needs_dst_reorder = (entry->dst_md != user_dy_md);
    entry->scratchpad_size = pd.scratchpad_desc().get_size();
    entry->prim = dnnl::convolution_backward_data(pd);
    prim_cache().put(key, entry);
    return entry;
}

inline std::shared_ptr<CachedPrimitive> get_conv_bwd_weights_prim(
    int dev, const dnnl::engine& eng,
    const cudnnTensorStruct* x,
    const cudnnFilterStruct* dw,
    const cudnnConvolutionStruct* conv,
    const cudnnTensorStruct* dy)
{
    const int groups = std::max(1, conv->group_count);
    PrimCacheKey key;
    key.kind = PrimKind::ConvBwdWeights;
    key.device_index = dev;
    key.algo = static_cast<int>(dnnl::algorithm::convolution_direct);
    key.groups = groups;
    key.ndims = x->nb_dims;
    key_store_tensor_md(key, 0, x);
    key.dtype[1] = dw->data_type;
    key.fmt[1] = dw->format;
    for (int i = 0; i < std::min(dw->nb_dims, 6); ++i) key.dims[1][i] = dw->dims[i];
    key_store_tensor_md(key, 2, dy);
    const int sp = x->nb_dims - 2;
    for (int i = 0; i < std::min(sp, 3); ++i) {
        key.spatial_stride[i] = conv->stride[i];
        key.dilates[i] = conv->dilation[i];
        key.pad_l[i] = conv->pad[i];
    }

    if (auto hit = prim_cache().get(key)) return hit;

    auto user_x_md = make_tensor_md(x);
    auto user_dw_md = make_filter_md(dw, groups, false);
    auto user_dy_md = make_tensor_md(dy);
    dnnl::memory::dims strides, dilates, pad_l, pad_r;
    build_conv_spatial_params(conv, x, dw, dy, strides, dilates, pad_l, pad_r);

    dnnl::convolution_forward::primitive_desc fwd_hint;
    dnnl::convolution_backward_weights::primitive_desc pd;
    try {
        fwd_hint = dnnl::convolution_forward::primitive_desc(
            eng, dnnl::prop_kind::forward_training, dnnl::algorithm::convolution_direct,
            user_x_md, user_dw_md, user_dy_md, strides, dilates, pad_l, pad_r);
        pd = dnnl::convolution_backward_weights::primitive_desc(
            eng, dnnl::algorithm::convolution_direct,
            user_x_md, user_dw_md, user_dy_md, strides, dilates, pad_l, pad_r, fwd_hint);
    } catch (const dnnl::error&) {
        auto any_x = dnnl::memory::desc(user_x_md.get_dims(), user_x_md.get_data_type(), dnnl::memory::format_tag::any);
        auto any_dw = make_filter_md(dw, groups, true);
        auto any_dy = dnnl::memory::desc(user_dy_md.get_dims(), user_dy_md.get_data_type(), dnnl::memory::format_tag::any);
        fwd_hint = dnnl::convolution_forward::primitive_desc(
            eng, dnnl::prop_kind::forward_training, dnnl::algorithm::convolution_direct,
            any_x, any_dw, any_dy, strides, dilates, pad_l, pad_r);
        pd = dnnl::convolution_backward_weights::primitive_desc(
            eng, dnnl::algorithm::convolution_direct,
            any_x, any_dw, any_dy, strides, dilates, pad_l, pad_r, fwd_hint);
    }

    auto entry = std::make_shared<CachedPrimitive>();
    entry->user_src_md = user_x_md;
    entry->user_weights_md = user_dw_md;
    entry->user_dst_md = user_dy_md;
    entry->src_md = pd.src_desc();
    entry->weights_md = pd.diff_weights_desc();
    entry->dst_md = pd.diff_dst_desc();
    entry->needs_src_reorder = (entry->src_md != user_x_md);
    entry->needs_weights_reorder = (entry->weights_md != user_dw_md);
    entry->needs_dst_reorder = (entry->dst_md != user_dy_md);
    entry->scratchpad_size = pd.scratchpad_desc().get_size();
    entry->prim = dnnl::convolution_backward_weights(pd);
    prim_cache().put(key, entry);
    return entry;
}

// =========================================================================
// Direct SYCL Helpers (for BatchNorm invVar / running stats & cudnnSetTensor)
// =========================================================================

template <typename T>
inline void sycl_fill_typed(sycl::queue* q, void* dst, size_t n, T val) {
    auto* p = static_cast<T*>(dst);
    q->parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
        p[i] = val;
    }).wait();
}

inline void sycl_var_to_invstd(sycl::queue* q, const float* var_in, float* inv_out, int C, float eps) {
    q->parallel_for(sycl::range<1>(static_cast<size_t>(C)), [=](sycl::id<1> i) {
        const float v = var_in[i];
        inv_out[i] = 1.0f / sycl::sqrt(v + eps);
    }).wait();
}

inline void sycl_invstd_to_var(sycl::queue* q, const float* inv_in, float* var_out, int C, float eps) {
    q->parallel_for(sycl::range<1>(static_cast<size_t>(C)), [=](sycl::id<1> i) {
        const float iv = inv_in[i];
        const float v = (iv > 0.0f) ? (1.0f / (iv * iv) - eps) : 0.0f;
        var_out[i] = v > 0.0f ? v : 0.0f;
    }).wait();
}

inline void sycl_bn_update_running(
    sycl::queue* q,
    float* running_mean, float* running_var,
    const float* batch_mean, const float* batch_var,
    int C, float factor, float var_scale)
{
    const float keep = 1.0f - factor;
    q->parallel_for(sycl::range<1>(static_cast<size_t>(C)), [=](sycl::id<1> i) {
        if (running_mean && batch_mean) {
            running_mean[i] = keep * running_mean[i] + factor * batch_mean[i];
        }
        if (running_var && batch_var) {
            running_var[i] = keep * running_var[i] + factor * (batch_var[i] * var_scale);
        }
    }).wait();
}

} // anonymous namespace

// =========================================================================
// Lifecycle, Version & Error APIs
// =========================================================================

CUDNN_EXPORT size_t CUDNNWINAPI cudnnGetVersion(void) {
    return CUDNN_VERSION;
}

CUDNN_EXPORT size_t CUDNNWINAPI cudnnGetMaxDeviceVersion(void) {
    return CUDNN_VERSION;
}

CUDNN_EXPORT size_t CUDNNWINAPI cudnnGetCudartVersion(void) {
    return CUDA_A770_RUNTIME_VERSION;
}

CUDNN_EXPORT const char* CUDNNWINAPI cudnnGetErrorString(cudnnStatus_t status) {
    switch (status) {
        case CUDNN_STATUS_SUCCESS: return "CUDNN_STATUS_SUCCESS";
        case CUDNN_STATUS_NOT_INITIALIZED: return "CUDNN_STATUS_NOT_INITIALIZED";
        case CUDNN_STATUS_ALLOC_FAILED: return "CUDNN_STATUS_ALLOC_FAILED";
        case CUDNN_STATUS_BAD_PARAM: return "CUDNN_STATUS_BAD_PARAM";
        case CUDNN_STATUS_INTERNAL_ERROR: return "CUDNN_STATUS_INTERNAL_ERROR";
        case CUDNN_STATUS_INVALID_VALUE: return "CUDNN_STATUS_INVALID_VALUE";
        case CUDNN_STATUS_ARCH_MISMATCH: return "CUDNN_STATUS_ARCH_MISMATCH";
        case CUDNN_STATUS_MAPPING_ERROR: return "CUDNN_STATUS_MAPPING_ERROR";
        case CUDNN_STATUS_EXECUTION_FAILED: return "CUDNN_STATUS_EXECUTION_FAILED";
        case CUDNN_STATUS_NOT_SUPPORTED: return "CUDNN_STATUS_NOT_SUPPORTED";
        case CUDNN_STATUS_LICENSE_ERROR: return "CUDNN_STATUS_LICENSE_ERROR";
        case CUDNN_STATUS_RUNTIME_PREREQUISITE_MISSING: return "CUDNN_STATUS_RUNTIME_PREREQUISITE_MISSING";
        case CUDNN_STATUS_RUNTIME_IN_PROGRESS: return "CUDNN_STATUS_RUNTIME_IN_PROGRESS";
        case CUDNN_STATUS_RUNTIME_FP_OVERFLOW: return "CUDNN_STATUS_RUNTIME_FP_OVERFLOW";
        case CUDNN_STATUS_VERSION_MISMATCH: return "CUDNN_STATUS_VERSION_MISMATCH";
        default: return "CUDNN_STATUS_UNKNOWN";
    }
}

CUDNN_EXPORT void CUDNNWINAPI cudnnGetLastErrorString(char* message, size_t max_size) {
    if (!message || max_size == 0) return;
    std::strncpy(message, g_last_error.c_str(), max_size - 1);
    message[max_size - 1] = '\0';
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnGetProperty(libraryPropertyType type, int* value) {
    if (!value) return CUDNN_STATUS_BAD_PARAM;
    switch (type) {
        case CUDNN_MAJOR_VERSION: *value = CUDNN_MAJOR; return CUDNN_STATUS_SUCCESS;
        case CUDNN_MINOR_VERSION: *value = CUDNN_MINOR; return CUDNN_STATUS_SUCCESS;
        case CUDNN_PATCH_LEVEL: *value = CUDNN_PATCHLEVEL; return CUDNN_STATUS_SUCCESS;
        default: return CUDNN_STATUS_BAD_PARAM;
    }
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnOpsInferVersionCheck(void) {
    return CUDNN_STATUS_SUCCESS;
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnCreate(cudnnHandle_t* handle) {
    if (!handle) return CUDNN_STATUS_BAD_PARAM;
    CUDNN_TRY
        if (a770_init() != 0) {
            set_last_error("a770_init failed");
            return CUDNN_STATUS_NOT_INITIALIZED;
        }
        int dev = a770_get_current_device();
        if (dev < 0) dev = 0;

        auto ctx = std::make_unique<cudnnContext>();
        ctx->device_index = dev;
        ctx->stream = a770_get_default_stream(dev);
        ctx->engine = registry().get_engine(dev);
        ctx->dstream = registry().get_stream(dev, ctx->stream, ctx->engine);

        *handle = ctx.release();
        A770_TRACE("cudnnCreate handle=%p dev=%d", static_cast<void*>(*handle), dev);
        return CUDNN_STATUS_SUCCESS;
    CUDNN_CATCH("cudnnCreate")
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnDestroy(cudnnHandle_t handle) {
    if (!handle) return CUDNN_STATUS_BAD_PARAM;
    CUDNN_TRY
        delete handle;
        return CUDNN_STATUS_SUCCESS;
    CUDNN_CATCH("cudnnDestroy")
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnSetStream(cudnnHandle_t handle, cudaStream_t streamId) {
    if (!handle) return CUDNN_STATUS_BAD_PARAM;
    CUDNN_TRY
        auto s = reinterpret_cast<a770_stream_t>(streamId);
        if (!s) s = a770_get_default_stream(handle->device_index);
        handle->stream = s;
        if (!handle->engine) handle->engine = registry().get_engine(handle->device_index);
        handle->dstream = registry().get_stream(handle->device_index, s, handle->engine);
        return CUDNN_STATUS_SUCCESS;
    CUDNN_CATCH("cudnnSetStream")
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnGetStream(cudnnHandle_t handle, cudaStream_t* streamId) {
    if (!handle || !streamId) return CUDNN_STATUS_BAD_PARAM;
    *streamId = reinterpret_cast<cudaStream_t>(handle->stream);
    return CUDNN_STATUS_SUCCESS;
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnSetCallback(unsigned mask, void* udata, void* fptr) {
    (void)mask; (void)udata; (void)fptr;
    return CUDNN_STATUS_SUCCESS;
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnGetCallback(unsigned* mask, void** udata, void** fptr) {
    if (mask) *mask = 0;
    if (udata) *udata = nullptr;
    if (fptr) *fptr = nullptr;
    return CUDNN_STATUS_SUCCESS;
}

// =========================================================================
// Tensor Descriptor APIs
// =========================================================================

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnCreateTensorDescriptor(cudnnTensorDescriptor_t* tensorDesc) {
    if (!tensorDesc) return CUDNN_STATUS_BAD_PARAM;
    CUDNN_TRY
        *tensorDesc = new cudnnTensorStruct();
        return CUDNN_STATUS_SUCCESS;
    CUDNN_CATCH("cudnnCreateTensorDescriptor")
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnDestroyTensorDescriptor(cudnnTensorDescriptor_t tensorDesc) {
    if (!tensorDesc) return CUDNN_STATUS_BAD_PARAM;
    delete tensorDesc;
    return CUDNN_STATUS_SUCCESS;
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnSetTensor4dDescriptor(
    cudnnTensorDescriptor_t tensorDesc,
    cudnnTensorFormat_t format,
    cudnnDataType_t dataType,
    int n, int c, int h, int w)
{
    if (!tensorDesc || n <= 0 || c <= 0 || h <= 0 || w <= 0) return CUDNN_STATUS_BAD_PARAM;
    if (dtype_size(dataType) == 0) return CUDNN_STATUS_BAD_PARAM;
    tensorDesc->data_type = dataType;
    tensorDesc->format = format;
    tensorDesc->nb_dims = 4;
    tensorDesc->dims[0] = n;
    tensorDesc->dims[1] = c;
    tensorDesc->dims[2] = h;
    tensorDesc->dims[3] = w;
    compute_default_strides(format, 4, tensorDesc->dims, tensorDesc->strides);
    tensorDesc->has_explicit_strides = false;
    return CUDNN_STATUS_SUCCESS;
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnSetTensor4dDescriptorEx(
    cudnnTensorDescriptor_t tensorDesc,
    cudnnDataType_t dataType,
    int n, int c, int h, int w,
    int nStride, int cStride, int hStride, int wStride)
{
    if (!tensorDesc || n <= 0 || c <= 0 || h <= 0 || w <= 0) return CUDNN_STATUS_BAD_PARAM;
    if (dtype_size(dataType) == 0) return CUDNN_STATUS_BAD_PARAM;
    tensorDesc->data_type = dataType;
    tensorDesc->nb_dims = 4;
    tensorDesc->dims[0] = n;
    tensorDesc->dims[1] = c;
    tensorDesc->dims[2] = h;
    tensorDesc->dims[3] = w;
    tensorDesc->strides[0] = nStride;
    tensorDesc->strides[1] = cStride;
    tensorDesc->strides[2] = hStride;
    tensorDesc->strides[3] = wStride;

    // Detect canonical NCHW / NHWC layout to hit optimal oneDNN tags
    int nchw_st[4] = {}, nhwc_st[4] = {};
    compute_default_strides(CUDNN_TENSOR_NCHW, 4, tensorDesc->dims, nchw_st);
    compute_default_strides(CUDNN_TENSOR_NHWC, 4, tensorDesc->dims, nhwc_st);
    bool is_nchw = true, is_nhwc = true;
    for (int i = 0; i < 4; ++i) {
        if (tensorDesc->dims[i] > 1) {
            if (tensorDesc->strides[i] != nchw_st[i]) is_nchw = false;
            if (tensorDesc->strides[i] != nhwc_st[i]) is_nhwc = false;
        }
    }
    if (is_nchw) {
        tensorDesc->format = CUDNN_TENSOR_NCHW;
        tensorDesc->has_explicit_strides = false;
    } else if (is_nhwc) {
        tensorDesc->format = CUDNN_TENSOR_NHWC;
        tensorDesc->has_explicit_strides = false;
    } else {
        tensorDesc->format = CUDNN_TENSOR_NCHW;
        tensorDesc->has_explicit_strides = true;
    }
    return CUDNN_STATUS_SUCCESS;
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnSetTensorNdDescriptor(
    cudnnTensorDescriptor_t tensorDesc,
    cudnnDataType_t dataType,
    int nbDims,
    const int dimA[],
    const int strideA[])
{
    if (!tensorDesc || !dimA || !strideA || nbDims < 1 || nbDims > CUDNN_DIM_MAX) return CUDNN_STATUS_BAD_PARAM;
    if (dtype_size(dataType) == 0) return CUDNN_STATUS_BAD_PARAM;
    tensorDesc->data_type = dataType;
    tensorDesc->nb_dims = nbDims;
    for (int i = 0; i < nbDims; ++i) {
        tensorDesc->dims[i] = dimA[i];
        tensorDesc->strides[i] = strideA[i];
    }
    int nchw_st[CUDNN_DIM_MAX] = {}, nhwc_st[CUDNN_DIM_MAX] = {};
    compute_default_strides(CUDNN_TENSOR_NCHW, nbDims, tensorDesc->dims, nchw_st);
    compute_default_strides(CUDNN_TENSOR_NHWC, nbDims, tensorDesc->dims, nhwc_st);
    bool is_nchw = true, is_nhwc = (nbDims >= 3);
    for (int i = 0; i < nbDims; ++i) {
        if (tensorDesc->dims[i] > 1) {
            if (tensorDesc->strides[i] != nchw_st[i]) is_nchw = false;
            if (is_nhwc && tensorDesc->strides[i] != nhwc_st[i]) is_nhwc = false;
        }
    }
    if (is_nchw) {
        tensorDesc->format = CUDNN_TENSOR_NCHW;
        tensorDesc->has_explicit_strides = false;
    } else if (is_nhwc) {
        tensorDesc->format = CUDNN_TENSOR_NHWC;
        tensorDesc->has_explicit_strides = false;
    } else {
        tensorDesc->format = CUDNN_TENSOR_NCHW;
        tensorDesc->has_explicit_strides = true;
    }
    return CUDNN_STATUS_SUCCESS;
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnSetTensorNdDescriptorEx(
    cudnnTensorDescriptor_t tensorDesc,
    cudnnTensorFormat_t format,
    cudnnDataType_t dataType,
    int nbDims,
    const int dimA[])
{
    if (!tensorDesc || !dimA || nbDims < 1 || nbDims > CUDNN_DIM_MAX) return CUDNN_STATUS_BAD_PARAM;
    if (dtype_size(dataType) == 0) return CUDNN_STATUS_BAD_PARAM;
    tensorDesc->data_type = dataType;
    tensorDesc->format = format;
    tensorDesc->nb_dims = nbDims;
    for (int i = 0; i < nbDims; ++i) tensorDesc->dims[i] = dimA[i];
    compute_default_strides(format, nbDims, tensorDesc->dims, tensorDesc->strides);
    tensorDesc->has_explicit_strides = false;
    return CUDNN_STATUS_SUCCESS;
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnGetTensor4dDescriptor(
    const cudnnTensorDescriptor_t tensorDesc,
    cudnnDataType_t* dataType,
    int* n, int* c, int* h, int* w,
    int* nStride, int* cStride, int* hStride, int* wStride)
{
    if (!tensorDesc) return CUDNN_STATUS_BAD_PARAM;
    if (dataType) *dataType = tensorDesc->data_type;
    if (n) *n = tensorDesc->dims[0];
    if (c) *c = (tensorDesc->nb_dims > 1) ? tensorDesc->dims[1] : 1;
    if (h) *h = (tensorDesc->nb_dims > 2) ? tensorDesc->dims[2] : 1;
    if (w) *w = (tensorDesc->nb_dims > 3) ? tensorDesc->dims[3] : 1;
    if (nStride) *nStride = tensorDesc->strides[0];
    if (cStride) *cStride = (tensorDesc->nb_dims > 1) ? tensorDesc->strides[1] : 1;
    if (hStride) *hStride = (tensorDesc->nb_dims > 2) ? tensorDesc->strides[2] : 1;
    if (wStride) *wStride = (tensorDesc->nb_dims > 3) ? tensorDesc->strides[3] : 1;
    return CUDNN_STATUS_SUCCESS;
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnGetTensorNdDescriptor(
    const cudnnTensorDescriptor_t tensorDesc,
    int nbDimsRequested,
    cudnnDataType_t* dataType,
    int* nbDims,
    int dimA[],
    int strideA[])
{
    if (!tensorDesc) return CUDNN_STATUS_BAD_PARAM;
    if (dataType) *dataType = tensorDesc->data_type;
    if (nbDims) *nbDims = tensorDesc->nb_dims;
    int count = std::min(nbDimsRequested, tensorDesc->nb_dims);
    if (dimA) {
        for (int i = 0; i < count; ++i) dimA[i] = tensorDesc->dims[i];
    }
    if (strideA) {
        for (int i = 0; i < count; ++i) strideA[i] = tensorDesc->strides[i];
    }
    return CUDNN_STATUS_SUCCESS;
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnGetTensorSizeInBytes(
    const cudnnTensorDescriptor_t tensorDesc,
    size_t* size)
{
    if (!tensorDesc || !size) return CUDNN_STATUS_BAD_PARAM;
    *size = tensor_span_bytes(tensorDesc);
    return CUDNN_STATUS_SUCCESS;
}

// =========================================================================
// Filter Descriptor APIs
// =========================================================================

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnCreateFilterDescriptor(cudnnFilterDescriptor_t* filterDesc) {
    if (!filterDesc) return CUDNN_STATUS_BAD_PARAM;
    CUDNN_TRY
        *filterDesc = new cudnnFilterStruct();
        return CUDNN_STATUS_SUCCESS;
    CUDNN_CATCH("cudnnCreateFilterDescriptor")
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnDestroyFilterDescriptor(cudnnFilterDescriptor_t filterDesc) {
    if (!filterDesc) return CUDNN_STATUS_BAD_PARAM;
    delete filterDesc;
    return CUDNN_STATUS_SUCCESS;
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnSetFilter4dDescriptor(
    cudnnFilterDescriptor_t filterDesc,
    cudnnDataType_t dataType,
    cudnnTensorFormat_t format,
    int k, int c, int h, int w)
{
    if (!filterDesc || k <= 0 || c <= 0 || h <= 0 || w <= 0) return CUDNN_STATUS_BAD_PARAM;
    if (dtype_size(dataType) == 0) return CUDNN_STATUS_BAD_PARAM;
    filterDesc->data_type = dataType;
    filterDesc->format = format;
    filterDesc->nb_dims = 4;
    filterDesc->dims[0] = k;
    filterDesc->dims[1] = c;
    filterDesc->dims[2] = h;
    filterDesc->dims[3] = w;
    return CUDNN_STATUS_SUCCESS;
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnSetFilterNdDescriptor(
    cudnnFilterDescriptor_t filterDesc,
    cudnnDataType_t dataType,
    cudnnTensorFormat_t format,
    int nbDims,
    const int filterDimA[])
{
    if (!filterDesc || !filterDimA || nbDims < 3 || nbDims > CUDNN_DIM_MAX) return CUDNN_STATUS_BAD_PARAM;
    if (dtype_size(dataType) == 0) return CUDNN_STATUS_BAD_PARAM;
    filterDesc->data_type = dataType;
    filterDesc->format = format;
    filterDesc->nb_dims = nbDims;
    for (int i = 0; i < nbDims; ++i) filterDesc->dims[i] = filterDimA[i];
    return CUDNN_STATUS_SUCCESS;
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnGetFilter4dDescriptor(
    const cudnnFilterDescriptor_t filterDesc,
    cudnnDataType_t* dataType,
    cudnnTensorFormat_t* format,
    int* k, int* c, int* h, int* w)
{
    if (!filterDesc) return CUDNN_STATUS_BAD_PARAM;
    if (dataType) *dataType = filterDesc->data_type;
    if (format) *format = filterDesc->format;
    if (k) *k = filterDesc->dims[0];
    if (c) *c = (filterDesc->nb_dims > 1) ? filterDesc->dims[1] : 1;
    if (h) *h = (filterDesc->nb_dims > 2) ? filterDesc->dims[2] : 1;
    if (w) *w = (filterDesc->nb_dims > 3) ? filterDesc->dims[3] : 1;
    return CUDNN_STATUS_SUCCESS;
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnGetFilterNdDescriptor(
    const cudnnFilterDescriptor_t filterDesc,
    int nbDimsRequested,
    cudnnDataType_t* dataType,
    cudnnTensorFormat_t* format,
    int* nbDims,
    int filterDimA[])
{
    if (!filterDesc) return CUDNN_STATUS_BAD_PARAM;
    if (dataType) *dataType = filterDesc->data_type;
    if (format) *format = filterDesc->format;
    if (nbDims) *nbDims = filterDesc->nb_dims;
    int count = std::min(nbDimsRequested, filterDesc->nb_dims);
    if (filterDimA) {
        for (int i = 0; i < count; ++i) filterDimA[i] = filterDesc->dims[i];
    }
    return CUDNN_STATUS_SUCCESS;
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnGetFilterSizeInBytes(
    const cudnnFilterDescriptor_t filterDesc,
    size_t* size)
{
    if (!filterDesc || !size) return CUDNN_STATUS_BAD_PARAM;
    size_t n = 1;
    for (int i = 0; i < filterDesc->nb_dims; ++i) n *= static_cast<size_t>(filterDesc->dims[i]);
    *size = n * dtype_size(filterDesc->data_type);
    return CUDNN_STATUS_SUCCESS;
}

// =========================================================================
// Convolution Descriptor APIs
// =========================================================================

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnCreateConvolutionDescriptor(cudnnConvolutionDescriptor_t* convDesc) {
    if (!convDesc) return CUDNN_STATUS_BAD_PARAM;
    CUDNN_TRY
        *convDesc = new cudnnConvolutionStruct();
        return CUDNN_STATUS_SUCCESS;
    CUDNN_CATCH("cudnnCreateConvolutionDescriptor")
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnDestroyConvolutionDescriptor(cudnnConvolutionDescriptor_t convDesc) {
    if (!convDesc) return CUDNN_STATUS_BAD_PARAM;
    delete convDesc;
    return CUDNN_STATUS_SUCCESS;
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnSetConvolution2dDescriptor(
    cudnnConvolutionDescriptor_t convDesc,
    int pad_h, int pad_w,
    int u, int v,
    int dilation_h, int dilation_w,
    cudnnConvolutionMode_t mode,
    cudnnDataType_t computeType)
{
    if (!convDesc || u <= 0 || v <= 0 || dilation_h <= 0 || dilation_w <= 0) return CUDNN_STATUS_BAD_PARAM;
    convDesc->array_length = 2;
    convDesc->pad[0] = pad_h;
    convDesc->pad[1] = pad_w;
    convDesc->stride[0] = u;
    convDesc->stride[1] = v;
    convDesc->dilation[0] = dilation_h;
    convDesc->dilation[1] = dilation_w;
    convDesc->mode = mode;
    convDesc->compute_type = computeType;
    return CUDNN_STATUS_SUCCESS;
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnGetConvolution2dDescriptor(
    const cudnnConvolutionDescriptor_t convDesc,
    int* pad_h, int* pad_w,
    int* u, int* v,
    int* dilation_h, int* dilation_w,
    cudnnConvolutionMode_t* mode,
    cudnnDataType_t* computeType)
{
    if (!convDesc) return CUDNN_STATUS_BAD_PARAM;
    if (pad_h) *pad_h = convDesc->pad[0];
    if (pad_w) *pad_w = convDesc->pad[1];
    if (u) *u = convDesc->stride[0];
    if (v) *v = convDesc->stride[1];
    if (dilation_h) *dilation_h = convDesc->dilation[0];
    if (dilation_w) *dilation_w = convDesc->dilation[1];
    if (mode) *mode = convDesc->mode;
    if (computeType) *computeType = convDesc->compute_type;
    return CUDNN_STATUS_SUCCESS;
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnSetConvolutionNdDescriptor(
    cudnnConvolutionDescriptor_t convDesc,
    int arrayLength,
    const int padA[],
    const int filterStrideA[],
    const int dilationA[],
    cudnnConvolutionMode_t mode,
    cudnnDataType_t computeType)
{
    if (!convDesc || !padA || !filterStrideA || !dilationA || arrayLength < 1 || arrayLength > CUDNN_DIM_MAX - 2) {
        return CUDNN_STATUS_BAD_PARAM;
    }
    convDesc->array_length = arrayLength;
    for (int i = 0; i < arrayLength; ++i) {
        convDesc->pad[i] = padA[i];
        convDesc->stride[i] = filterStrideA[i];
        convDesc->dilation[i] = dilationA[i];
    }
    convDesc->mode = mode;
    convDesc->compute_type = computeType;
    return CUDNN_STATUS_SUCCESS;
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnGetConvolutionNdDescriptor(
    const cudnnConvolutionDescriptor_t convDesc,
    int arrayLengthRequested,
    int* arrayLength,
    int padA[],
    int strideA[],
    int dilationA[],
    cudnnConvolutionMode_t* mode,
    cudnnDataType_t* computeType)
{
    if (!convDesc) return CUDNN_STATUS_BAD_PARAM;
    if (arrayLength) *arrayLength = convDesc->array_length;
    int count = std::min(arrayLengthRequested, convDesc->array_length);
    for (int i = 0; i < count; ++i) {
        if (padA) padA[i] = convDesc->pad[i];
        if (strideA) strideA[i] = convDesc->stride[i];
        if (dilationA) dilationA[i] = convDesc->dilation[i];
    }
    if (mode) *mode = convDesc->mode;
    if (computeType) *computeType = convDesc->compute_type;
    return CUDNN_STATUS_SUCCESS;
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnSetConvolutionGroupCount(cudnnConvolutionDescriptor_t convDesc, int groupCount) {
    if (!convDesc || groupCount < 1) return CUDNN_STATUS_BAD_PARAM;
    convDesc->group_count = groupCount;
    return CUDNN_STATUS_SUCCESS;
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnGetConvolutionGroupCount(cudnnConvolutionDescriptor_t convDesc, int* groupCount) {
    if (!convDesc || !groupCount) return CUDNN_STATUS_BAD_PARAM;
    *groupCount = convDesc->group_count;
    return CUDNN_STATUS_SUCCESS;
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnSetConvolutionMathType(cudnnConvolutionDescriptor_t convDesc, cudnnMathType_t mathType) {
    if (!convDesc) return CUDNN_STATUS_BAD_PARAM;
    convDesc->math_type = mathType;
    return CUDNN_STATUS_SUCCESS;
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnGetConvolutionMathType(cudnnConvolutionDescriptor_t convDesc, cudnnMathType_t* mathType) {
    if (!convDesc || !mathType) return CUDNN_STATUS_BAD_PARAM;
    *mathType = convDesc->math_type;
    return CUDNN_STATUS_SUCCESS;
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnSetConvolutionReorderType(cudnnConvolutionDescriptor_t convDesc, cudnnReorderType_t reorderType) {
    if (!convDesc) return CUDNN_STATUS_BAD_PARAM;
    convDesc->reorder_type = reorderType;
    return CUDNN_STATUS_SUCCESS;
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnGetConvolutionReorderType(cudnnConvolutionDescriptor_t convDesc, cudnnReorderType_t* reorderType) {
    if (!convDesc || !reorderType) return CUDNN_STATUS_BAD_PARAM;
    *reorderType = convDesc->reorder_type;
    return CUDNN_STATUS_SUCCESS;
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnGetConvolution2dForwardOutputDim(
    const cudnnConvolutionDescriptor_t convDesc,
    const cudnnTensorDescriptor_t inputTensorDesc,
    const cudnnFilterDescriptor_t filterDesc,
    int* n, int* c, int* h, int* w)
{
    if (!convDesc || !inputTensorDesc || !filterDesc || !n || !c || !h || !w) return CUDNN_STATUS_BAD_PARAM;
    *n = inputTensorDesc->dims[0];
    *c = filterDesc->dims[0];
    const int eff_kh = (filterDesc->dims[2] - 1) * convDesc->dilation[0] + 1;
    const int eff_kw = (filterDesc->dims[3] - 1) * convDesc->dilation[1] + 1;
    *h = 1 + (inputTensorDesc->dims[2] + 2 * convDesc->pad[0] - eff_kh) / convDesc->stride[0];
    *w = 1 + (inputTensorDesc->dims[3] + 2 * convDesc->pad[1] - eff_kw) / convDesc->stride[1];
    return CUDNN_STATUS_SUCCESS;
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnGetConvolutionNdForwardOutputDim(
    const cudnnConvolutionDescriptor_t convDesc,
    const cudnnTensorDescriptor_t inputTensorDesc,
    const cudnnFilterDescriptor_t filterDesc,
    int nbDims,
    int tensorOuputDimA[])
{
    if (!convDesc || !inputTensorDesc || !filterDesc || !tensorOuputDimA || nbDims < 3) return CUDNN_STATUS_BAD_PARAM;
    tensorOuputDimA[0] = inputTensorDesc->dims[0];
    tensorOuputDimA[1] = filterDesc->dims[0];
    for (int i = 2; i < nbDims; ++i) {
        int idx = i - 2;
        int eff_k = (filterDesc->dims[i] - 1) * convDesc->dilation[idx] + 1;
        tensorOuputDimA[i] = 1 + (inputTensorDesc->dims[i] + 2 * convDesc->pad[idx] - eff_k) / convDesc->stride[idx];
    }
    return CUDNN_STATUS_SUCCESS;
}

// =========================================================================
// Activation Descriptor APIs
// =========================================================================

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnCreateActivationDescriptor(cudnnActivationDescriptor_t* activationDesc) {
    if (!activationDesc) return CUDNN_STATUS_BAD_PARAM;
    CUDNN_TRY
        *activationDesc = new cudnnActivationStruct();
        return CUDNN_STATUS_SUCCESS;
    CUDNN_CATCH("cudnnCreateActivationDescriptor")
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnDestroyActivationDescriptor(cudnnActivationDescriptor_t activationDesc) {
    if (!activationDesc) return CUDNN_STATUS_BAD_PARAM;
    delete activationDesc;
    return CUDNN_STATUS_SUCCESS;
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnSetActivationDescriptor(
    cudnnActivationDescriptor_t activationDesc,
    cudnnActivationMode_t mode,
    cudnnNanPropagation_t reluNanOpt,
    double coef)
{
    if (!activationDesc) return CUDNN_STATUS_BAD_PARAM;
    activationDesc->mode = mode;
    activationDesc->nan_opt = reluNanOpt;
    activationDesc->coef = coef;
    return CUDNN_STATUS_SUCCESS;
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnGetActivationDescriptor(
    const cudnnActivationDescriptor_t activationDesc,
    cudnnActivationMode_t* mode,
    cudnnNanPropagation_t* reluNanOpt,
    double* coef)
{
    if (!activationDesc) return CUDNN_STATUS_BAD_PARAM;
    if (mode) *mode = activationDesc->mode;
    if (reluNanOpt) *reluNanOpt = activationDesc->nan_opt;
    if (coef) *coef = activationDesc->coef;
    return CUDNN_STATUS_SUCCESS;
}

// =========================================================================
// Pooling Descriptor APIs
// =========================================================================

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnCreatePoolingDescriptor(cudnnPoolingDescriptor_t* poolingDesc) {
    if (!poolingDesc) return CUDNN_STATUS_BAD_PARAM;
    CUDNN_TRY
        *poolingDesc = new cudnnPoolingStruct();
        return CUDNN_STATUS_SUCCESS;
    CUDNN_CATCH("cudnnCreatePoolingDescriptor")
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnDestroyPoolingDescriptor(cudnnPoolingDescriptor_t poolingDesc) {
    if (!poolingDesc) return CUDNN_STATUS_BAD_PARAM;
    delete poolingDesc;
    return CUDNN_STATUS_SUCCESS;
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnSetPooling2dDescriptor(
    cudnnPoolingDescriptor_t poolingDesc,
    cudnnPoolingMode_t mode,
    cudnnNanPropagation_t maxpoolingNanOpt,
    int windowHeight, int windowWidth,
    int verticalPadding, int horizontalPadding,
    int verticalStride, int horizontalStride)
{
    if (!poolingDesc || windowHeight <= 0 || windowWidth <= 0 || verticalStride <= 0 || horizontalStride <= 0) {
        return CUDNN_STATUS_BAD_PARAM;
    }
    poolingDesc->mode = mode;
    poolingDesc->nan_opt = maxpoolingNanOpt;
    poolingDesc->nb_dims = 2;
    poolingDesc->window_dim[0] = windowHeight;
    poolingDesc->window_dim[1] = windowWidth;
    poolingDesc->padding[0] = verticalPadding;
    poolingDesc->padding[1] = horizontalPadding;
    poolingDesc->stride[0] = verticalStride;
    poolingDesc->stride[1] = horizontalStride;
    return CUDNN_STATUS_SUCCESS;
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnGetPooling2dDescriptor(
    const cudnnPoolingDescriptor_t poolingDesc,
    cudnnPoolingMode_t* mode,
    cudnnNanPropagation_t* maxpoolingNanOpt,
    int* windowHeight, int* windowWidth,
    int* verticalPadding, int* horizontalPadding,
    int* verticalStride, int* horizontalStride)
{
    if (!poolingDesc) return CUDNN_STATUS_BAD_PARAM;
    if (mode) *mode = poolingDesc->mode;
    if (maxpoolingNanOpt) *maxpoolingNanOpt = poolingDesc->nan_opt;
    if (windowHeight) *windowHeight = poolingDesc->window_dim[0];
    if (windowWidth) *windowWidth = poolingDesc->window_dim[1];
    if (verticalPadding) *verticalPadding = poolingDesc->padding[0];
    if (horizontalPadding) *horizontalPadding = poolingDesc->padding[1];
    if (verticalStride) *verticalStride = poolingDesc->stride[0];
    if (horizontalStride) *horizontalStride = poolingDesc->stride[1];
    return CUDNN_STATUS_SUCCESS;
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnSetPoolingNdDescriptor(
    cudnnPoolingDescriptor_t poolingDesc,
    const cudnnPoolingMode_t mode,
    const cudnnNanPropagation_t maxpoolingNanOpt,
    int nbDims,
    const int windowDimA[],
    const int paddingA[],
    const int strideA[])
{
    if (!poolingDesc || !windowDimA || !paddingA || !strideA || nbDims < 1 || nbDims > CUDNN_DIM_MAX - 2) {
        return CUDNN_STATUS_BAD_PARAM;
    }
    poolingDesc->mode = mode;
    poolingDesc->nan_opt = maxpoolingNanOpt;
    poolingDesc->nb_dims = nbDims;
    for (int i = 0; i < nbDims; ++i) {
        poolingDesc->window_dim[i] = windowDimA[i];
        poolingDesc->padding[i] = paddingA[i];
        poolingDesc->stride[i] = strideA[i];
    }
    return CUDNN_STATUS_SUCCESS;
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnGetPoolingNdDescriptor(
    const cudnnPoolingDescriptor_t poolingDesc,
    int nbDimsRequested,
    cudnnPoolingMode_t* mode,
    cudnnNanPropagation_t* maxpoolingNanOpt,
    int* nbDims,
    int windowDimA[],
    int paddingA[],
    int strideA[])
{
    if (!poolingDesc) return CUDNN_STATUS_BAD_PARAM;
    if (mode) *mode = poolingDesc->mode;
    if (maxpoolingNanOpt) *maxpoolingNanOpt = poolingDesc->nan_opt;
    if (nbDims) *nbDims = poolingDesc->nb_dims;
    int count = std::min(nbDimsRequested, poolingDesc->nb_dims);
    for (int i = 0; i < count; ++i) {
        if (windowDimA) windowDimA[i] = poolingDesc->window_dim[i];
        if (paddingA) paddingA[i] = poolingDesc->padding[i];
        if (strideA) strideA[i] = poolingDesc->stride[i];
    }
    return CUDNN_STATUS_SUCCESS;
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnGetPooling2dForwardOutputDim(
    const cudnnPoolingDescriptor_t poolingDesc,
    const cudnnTensorDescriptor_t inputTensorDesc,
    int* n, int* c, int* h, int* w)
{
    if (!poolingDesc || !inputTensorDesc || !n || !c || !h || !w) return CUDNN_STATUS_BAD_PARAM;
    *n = inputTensorDesc->dims[0];
    *c = inputTensorDesc->dims[1];
    *h = 1 + (inputTensorDesc->dims[2] + 2 * poolingDesc->padding[0] - poolingDesc->window_dim[0]) / poolingDesc->stride[0];
    *w = 1 + (inputTensorDesc->dims[3] + 2 * poolingDesc->padding[1] - poolingDesc->window_dim[1]) / poolingDesc->stride[1];
    return CUDNN_STATUS_SUCCESS;
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnGetPoolingNdForwardOutputDim(
    const cudnnPoolingDescriptor_t poolingDesc,
    const cudnnTensorDescriptor_t inputTensorDesc,
    int nbDims,
    int outputTensorDimA[])
{
    if (!poolingDesc || !inputTensorDesc || !outputTensorDimA || nbDims < 3) return CUDNN_STATUS_BAD_PARAM;
    outputTensorDimA[0] = inputTensorDesc->dims[0];
    outputTensorDimA[1] = inputTensorDesc->dims[1];
    for (int i = 2; i < nbDims; ++i) {
        int idx = i - 2;
        outputTensorDimA[i] = 1 + (inputTensorDesc->dims[i] + 2 * poolingDesc->padding[idx] - poolingDesc->window_dim[idx]) / poolingDesc->stride[idx];
    }
    return CUDNN_STATUS_SUCCESS;
}

// =========================================================================
// Convolution Algorithm Query & Workspace APIs
// =========================================================================

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnGetConvolutionForwardAlgorithmMaxCount(cudnnHandle_t handle, int* count) {
    (void)handle;
    if (!count) return CUDNN_STATUS_BAD_PARAM;
    *count = 1;
    return CUDNN_STATUS_SUCCESS;
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnGetConvolutionBackwardDataAlgorithmMaxCount(cudnnHandle_t handle, int* count) {
    (void)handle;
    if (!count) return CUDNN_STATUS_BAD_PARAM;
    *count = 1;
    return CUDNN_STATUS_SUCCESS;
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnGetConvolutionBackwardFilterAlgorithmMaxCount(cudnnHandle_t handle, int* count) {
    (void)handle;
    if (!count) return CUDNN_STATUS_BAD_PARAM;
    *count = 1;
    return CUDNN_STATUS_SUCCESS;
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnGetConvolutionForwardWorkspaceSize(
    cudnnHandle_t handle,
    const cudnnTensorDescriptor_t xDesc,
    const cudnnFilterDescriptor_t wDesc,
    const cudnnConvolutionDescriptor_t convDesc,
    const cudnnTensorDescriptor_t yDesc,
    cudnnConvolutionFwdAlgo_t algo,
    size_t* sizeInBytes)
{
    (void)algo;
    if (!handle || !xDesc || !wDesc || !convDesc || !yDesc || !sizeInBytes) return CUDNN_STATUS_BAD_PARAM;
    CUDNN_TRY
        auto eng = handle->engine ? handle->engine : registry().get_engine(handle->device_index);
        auto cp = get_conv_fwd_prim(handle->device_index, *eng, xDesc, wDesc, convDesc, yDesc);
        *sizeInBytes = cp->scratchpad_size;
        return CUDNN_STATUS_SUCCESS;
    CUDNN_CATCH("cudnnGetConvolutionForwardWorkspaceSize")
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnGetConvolutionForwardAlgorithm_v7(
    cudnnHandle_t handle,
    const cudnnTensorDescriptor_t xDesc,
    const cudnnFilterDescriptor_t wDesc,
    const cudnnConvolutionDescriptor_t convDesc,
    const cudnnTensorDescriptor_t yDesc,
    const int requestedAlgoCount,
    int* returnedAlgoCount,
    cudnnConvolutionFwdAlgoPerf_t* perfResults)
{
    if (!handle || !xDesc || !wDesc || !convDesc || !yDesc || !returnedAlgoCount || !perfResults || requestedAlgoCount <= 0) {
        return CUDNN_STATUS_BAD_PARAM;
    }
    size_t ws = 0;
    cudnnStatus_t st = cudnnGetConvolutionForwardWorkspaceSize(handle, xDesc, wDesc, convDesc, yDesc, CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM, &ws);
    if (st != CUDNN_STATUS_SUCCESS) return st;

    std::memset(&perfResults[0], 0, sizeof(perfResults[0]));
    perfResults[0].algo = CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM;
    perfResults[0].status = CUDNN_STATUS_SUCCESS;
    perfResults[0].time = 0.0f;
    perfResults[0].memory = ws;
    perfResults[0].determinism = CUDNN_DETERMINISTIC;
    perfResults[0].mathType = convDesc->math_type;
    *returnedAlgoCount = 1;
    return CUDNN_STATUS_SUCCESS;
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnFindConvolutionForwardAlgorithm(
    cudnnHandle_t handle,
    const cudnnTensorDescriptor_t xDesc,
    const cudnnFilterDescriptor_t wDesc,
    const cudnnConvolutionDescriptor_t convDesc,
    const cudnnTensorDescriptor_t yDesc,
    const int requestedAlgoCount,
    int* returnedAlgoCount,
    cudnnConvolutionFwdAlgoPerf_t* perfResults)
{
    return cudnnGetConvolutionForwardAlgorithm_v7(handle, xDesc, wDesc, convDesc, yDesc, requestedAlgoCount, returnedAlgoCount, perfResults);
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnFindConvolutionForwardAlgorithmEx(
    cudnnHandle_t handle,
    const cudnnTensorDescriptor_t xDesc, const void* x,
    const cudnnFilterDescriptor_t wDesc, const void* w,
    const cudnnConvolutionDescriptor_t convDesc,
    const cudnnTensorDescriptor_t yDesc, void* y,
    const int requestedAlgoCount,
    int* returnedAlgoCount,
    cudnnConvolutionFwdAlgoPerf_t* perfResults,
    void* workSpace, size_t workSpaceSizeInBytes)
{
    (void)x; (void)w; (void)y; (void)workSpace; (void)workSpaceSizeInBytes;
    return cudnnGetConvolutionForwardAlgorithm_v7(handle, xDesc, wDesc, convDesc, yDesc, requestedAlgoCount, returnedAlgoCount, perfResults);
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnGetConvolutionBackwardDataWorkspaceSize(
    cudnnHandle_t handle,
    const cudnnFilterDescriptor_t wDesc,
    const cudnnTensorDescriptor_t dyDesc,
    const cudnnConvolutionDescriptor_t convDesc,
    const cudnnTensorDescriptor_t dxDesc,
    cudnnConvolutionBwdDataAlgo_t algo,
    size_t* sizeInBytes)
{
    (void)algo;
    if (!handle || !wDesc || !dyDesc || !convDesc || !dxDesc || !sizeInBytes) return CUDNN_STATUS_BAD_PARAM;
    CUDNN_TRY
        auto eng = handle->engine ? handle->engine : registry().get_engine(handle->device_index);
        auto cp = get_conv_bwd_data_prim(handle->device_index, *eng, dxDesc, wDesc, convDesc, dyDesc);
        *sizeInBytes = cp->scratchpad_size;
        return CUDNN_STATUS_SUCCESS;
    CUDNN_CATCH("cudnnGetConvolutionBackwardDataWorkspaceSize")
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnGetConvolutionBackwardDataAlgorithm_v7(
    cudnnHandle_t handle,
    const cudnnFilterDescriptor_t wDesc,
    const cudnnTensorDescriptor_t dyDesc,
    const cudnnConvolutionDescriptor_t convDesc,
    const cudnnTensorDescriptor_t dxDesc,
    const int requestedAlgoCount,
    int* returnedAlgoCount,
    cudnnConvolutionBwdDataAlgoPerf_t* perfResults)
{
    if (!handle || !wDesc || !dyDesc || !convDesc || !dxDesc || !returnedAlgoCount || !perfResults || requestedAlgoCount <= 0) {
        return CUDNN_STATUS_BAD_PARAM;
    }
    size_t ws = 0;
    cudnnStatus_t st = cudnnGetConvolutionBackwardDataWorkspaceSize(handle, wDesc, dyDesc, convDesc, dxDesc, CUDNN_CONVOLUTION_BWD_DATA_ALGO_1, &ws);
    if (st != CUDNN_STATUS_SUCCESS) return st;

    std::memset(&perfResults[0], 0, sizeof(perfResults[0]));
    perfResults[0].algo = CUDNN_CONVOLUTION_BWD_DATA_ALGO_1;
    perfResults[0].status = CUDNN_STATUS_SUCCESS;
    perfResults[0].time = 0.0f;
    perfResults[0].memory = ws;
    perfResults[0].determinism = CUDNN_DETERMINISTIC;
    perfResults[0].mathType = convDesc->math_type;
    *returnedAlgoCount = 1;
    return CUDNN_STATUS_SUCCESS;
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnFindConvolutionBackwardDataAlgorithm(
    cudnnHandle_t handle,
    const cudnnFilterDescriptor_t wDesc,
    const cudnnTensorDescriptor_t dyDesc,
    const cudnnConvolutionDescriptor_t convDesc,
    const cudnnTensorDescriptor_t dxDesc,
    const int requestedAlgoCount,
    int* returnedAlgoCount,
    cudnnConvolutionBwdDataAlgoPerf_t* perfResults)
{
    return cudnnGetConvolutionBackwardDataAlgorithm_v7(handle, wDesc, dyDesc, convDesc, dxDesc, requestedAlgoCount, returnedAlgoCount, perfResults);
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnFindConvolutionBackwardDataAlgorithmEx(
    cudnnHandle_t handle,
    const cudnnFilterDescriptor_t wDesc, const void* w,
    const cudnnTensorDescriptor_t dyDesc, const void* dy,
    const cudnnConvolutionDescriptor_t convDesc,
    const cudnnTensorDescriptor_t dxDesc, void* dx,
    const int requestedAlgoCount,
    int* returnedAlgoCount,
    cudnnConvolutionBwdDataAlgoPerf_t* perfResults,
    void* workSpace, size_t workSpaceSizeInBytes)
{
    (void)w; (void)dy; (void)dx; (void)workSpace; (void)workSpaceSizeInBytes;
    return cudnnGetConvolutionBackwardDataAlgorithm_v7(handle, wDesc, dyDesc, convDesc, dxDesc, requestedAlgoCount, returnedAlgoCount, perfResults);
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnGetConvolutionBackwardFilterWorkspaceSize(
    cudnnHandle_t handle,
    const cudnnTensorDescriptor_t xDesc,
    const cudnnTensorDescriptor_t dyDesc,
    const cudnnConvolutionDescriptor_t convDesc,
    const cudnnFilterDescriptor_t dwDesc,
    cudnnConvolutionBwdFilterAlgo_t algo,
    size_t* sizeInBytes)
{
    (void)algo;
    if (!handle || !xDesc || !dyDesc || !convDesc || !dwDesc || !sizeInBytes) return CUDNN_STATUS_BAD_PARAM;
    CUDNN_TRY
        auto eng = handle->engine ? handle->engine : registry().get_engine(handle->device_index);
        auto cp = get_conv_bwd_weights_prim(handle->device_index, *eng, xDesc, dwDesc, convDesc, dyDesc);
        *sizeInBytes = cp->scratchpad_size;
        return CUDNN_STATUS_SUCCESS;
    CUDNN_CATCH("cudnnGetConvolutionBackwardFilterWorkspaceSize")
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnGetConvolutionBackwardFilterAlgorithm_v7(
    cudnnHandle_t handle,
    const cudnnTensorDescriptor_t xDesc,
    const cudnnTensorDescriptor_t dyDesc,
    const cudnnConvolutionDescriptor_t convDesc,
    const cudnnFilterDescriptor_t dwDesc,
    const int requestedAlgoCount,
    int* returnedAlgoCount,
    cudnnConvolutionBwdFilterAlgoPerf_t* perfResults)
{
    if (!handle || !xDesc || !dyDesc || !convDesc || !dwDesc || !returnedAlgoCount || !perfResults || requestedAlgoCount <= 0) {
        return CUDNN_STATUS_BAD_PARAM;
    }
    size_t ws = 0;
    cudnnStatus_t st = cudnnGetConvolutionBackwardFilterWorkspaceSize(handle, xDesc, dyDesc, convDesc, dwDesc, CUDNN_CONVOLUTION_BWD_FILTER_ALGO_1, &ws);
    if (st != CUDNN_STATUS_SUCCESS) return st;

    std::memset(&perfResults[0], 0, sizeof(perfResults[0]));
    perfResults[0].algo = CUDNN_CONVOLUTION_BWD_FILTER_ALGO_1;
    perfResults[0].status = CUDNN_STATUS_SUCCESS;
    perfResults[0].time = 0.0f;
    perfResults[0].memory = ws;
    perfResults[0].determinism = CUDNN_DETERMINISTIC;
    perfResults[0].mathType = convDesc->math_type;
    *returnedAlgoCount = 1;
    return CUDNN_STATUS_SUCCESS;
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnFindConvolutionBackwardFilterAlgorithm(
    cudnnHandle_t handle,
    const cudnnTensorDescriptor_t xDesc,
    const cudnnTensorDescriptor_t dyDesc,
    const cudnnConvolutionDescriptor_t convDesc,
    const cudnnFilterDescriptor_t dwDesc,
    const int requestedAlgoCount,
    int* returnedAlgoCount,
    cudnnConvolutionBwdFilterAlgoPerf_t* perfResults)
{
    return cudnnGetConvolutionBackwardFilterAlgorithm_v7(handle, xDesc, dyDesc, convDesc, dwDesc, requestedAlgoCount, returnedAlgoCount, perfResults);
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnFindConvolutionBackwardFilterAlgorithmEx(
    cudnnHandle_t handle,
    const cudnnTensorDescriptor_t xDesc, const void* x,
    const cudnnTensorDescriptor_t dyDesc, const void* dy,
    const cudnnConvolutionDescriptor_t convDesc,
    const cudnnFilterDescriptor_t dwDesc, void* dw,
    const int requestedAlgoCount,
    int* returnedAlgoCount,
    cudnnConvolutionBwdFilterAlgoPerf_t* perfResults,
    void* workSpace, size_t workSpaceSizeInBytes)
{
    (void)x; (void)dy; (void)dw; (void)workSpace; (void)workSpaceSizeInBytes;
    return cudnnGetConvolutionBackwardFilterAlgorithm_v7(handle, xDesc, dyDesc, convDesc, dwDesc, requestedAlgoCount, returnedAlgoCount, perfResults);
}

// =========================================================================
// Real GPU Execution: Convolution Forward / Bias+Act / Backward Data / Weights
// =========================================================================

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnConvolutionForward(
    cudnnHandle_t handle,
    const void* alpha,
    const cudnnTensorDescriptor_t xDesc, const void* x,
    const cudnnFilterDescriptor_t wDesc, const void* w,
    const cudnnConvolutionDescriptor_t convDesc,
    cudnnConvolutionFwdAlgo_t algo,
    void* workSpace, size_t workSpaceSizeInBytes,
    const void* beta,
    const cudnnTensorDescriptor_t yDesc, void* y)
{
    (void)algo;
    if (!handle || !alpha || !beta || !xDesc || !x || !wDesc || !w || !convDesc || !yDesc || !y) {
        return CUDNN_STATUS_BAD_PARAM;
    }
    CUDNN_TRY
        const float a = read_scalar_f32(alpha, yDesc->data_type);
        const float b = read_scalar_f32(beta, yDesc->data_type);
        auto dstr = ensure_dstream(handle);
        auto& eng = *handle->engine;
        sycl::queue* q = get_sycl_queue(handle);
        const int dev = handle->device_index;

        // Fast path: fused sum post-op when alpha == 1, beta != 0, no output reorder
        const bool try_sum_post_op = (a == 1.0f && b != 0.0f);
        auto cp = get_conv_fwd_prim(dev, eng, xDesc, wDesc, convDesc, yDesc, nullptr, nullptr, try_sum_post_op ? b : 0.0f);

        if (try_sum_post_op && cp->needs_dst_reorder) {
            cp = get_conv_fwd_prim(dev, eng, xDesc, wDesc, convDesc, yDesc, nullptr, nullptr, 0.0f);
        }

        auto exec_once = [&](void* target_y, bool did_fused_sum) {
            ScopedUsm r_src, r_w, r_dst;
            const void* src_ptr = x;
            const void* w_ptr = w;
            void* dst_ptr = target_y;

            if (cp->needs_src_reorder) {
                r_src = ScopedUsm(dev, cp->src_md.get_size(), q);
                exec_reorder(dev, eng, *dstr, q, cp->user_src_md, x, cp->src_md, r_src.ptr);
                src_ptr = r_src.ptr;
            }
            if (cp->needs_weights_reorder) {
                r_w = ScopedUsm(dev, cp->weights_md.get_size(), q);
                exec_reorder(dev, eng, *dstr, q, cp->user_weights_md, w, cp->weights_md, r_w.ptr);
                w_ptr = r_w.ptr;
            }
            if (cp->needs_dst_reorder) {
                r_dst = ScopedUsm(dev, cp->dst_md.get_size(), q);
                dst_ptr = r_dst.ptr;
            }

            std::unordered_map<int, dnnl::memory> args;
            args[DNNL_ARG_SRC] = wrap_usm(cp->src_md, eng, src_ptr);
            args[DNNL_ARG_WEIGHTS] = wrap_usm(cp->weights_md, eng, w_ptr);
            args[DNNL_ARG_DST] = wrap_usm(cp->dst_md, eng, dst_ptr);
            sycl::event ev = exec_with_optional_scratch(*cp, eng, *dstr, dev, q, args, workSpace, workSpaceSizeInBytes);

            if (cp->needs_dst_reorder) {
                exec_reorder(dev, eng, *dstr, q, cp->dst_md, dst_ptr, cp->user_dst_md, target_y);
            }
            if (r_src.ptr || r_w.ptr || r_dst.ptr) q->wait();
            (void)did_fused_sum;
            (void)ev;
        };

        if (a == 1.0f && b != 0.0f && !cp->needs_dst_reorder) {
            exec_once(y, true);
        } else {
            run_with_alpha_beta(dev, eng, *dstr, q, cp->user_dst_md, y, a, b, [&](void* out_p) {
                exec_once(out_p, false);
            });
        }
        return CUDNN_STATUS_SUCCESS;
    CUDNN_CATCH("cudnnConvolutionForward")
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnConvolutionBiasActivationForward(
    cudnnHandle_t handle,
    const void* alpha1,
    const cudnnTensorDescriptor_t xDesc, const void* x,
    const cudnnFilterDescriptor_t wDesc, const void* w,
    const cudnnConvolutionDescriptor_t convDesc,
    cudnnConvolutionFwdAlgo_t algo,
    void* workSpace, size_t workSpaceSizeInBytes,
    const void* alpha2,
    const cudnnTensorDescriptor_t zDesc, const void* z,
    const cudnnTensorDescriptor_t biasDesc, const void* bias,
    const cudnnActivationDescriptor_t activationDesc,
    const cudnnTensorDescriptor_t yDesc, void* y)
{
    (void)algo;
    if (!handle || !alpha1 || !alpha2 || !xDesc || !x || !wDesc || !w || !convDesc || !biasDesc || !bias || !yDesc || !y) {
        return CUDNN_STATUS_BAD_PARAM;
    }
    CUDNN_TRY
        const float a1 = read_scalar_f32(alpha1, yDesc->data_type);
        const float a2 = read_scalar_f32(alpha2, yDesc->data_type);
        auto dstr = ensure_dstream(handle);
        auto& eng = *handle->engine;
        sycl::queue* q = get_sycl_queue(handle);
        const int dev = handle->device_index;

        const bool has_z = (a2 != 0.0f && z != nullptr && zDesc != nullptr);
        const bool can_fuse_all = (a1 == 1.0f && (!has_z || z == y));

        if (can_fuse_all) {
            auto cp = get_conv_fwd_prim(dev, eng, xDesc, wDesc, convDesc, yDesc, biasDesc, activationDesc, has_z ? a2 : 0.0f);
            if (!cp->needs_dst_reorder) {
                ScopedUsm r_src, r_w;
                const void* src_ptr = x;
                const void* w_ptr = w;
                if (cp->needs_src_reorder) {
                    r_src = ScopedUsm(dev, cp->src_md.get_size(), q);
                    exec_reorder(dev, eng, *dstr, q, cp->user_src_md, x, cp->src_md, r_src.ptr);
                    src_ptr = r_src.ptr;
                }
                if (cp->needs_weights_reorder) {
                    r_w = ScopedUsm(dev, cp->weights_md.get_size(), q);
                    exec_reorder(dev, eng, *dstr, q, cp->user_weights_md, w, cp->weights_md, r_w.ptr);
                    w_ptr = r_w.ptr;
                }
                std::unordered_map<int, dnnl::memory> args;
                args[DNNL_ARG_SRC] = wrap_usm(cp->src_md, eng, src_ptr);
                args[DNNL_ARG_WEIGHTS] = wrap_usm(cp->weights_md, eng, w_ptr);
                args[DNNL_ARG_BIAS] = wrap_usm(cp->bias_md, eng, bias);
                args[DNNL_ARG_DST] = wrap_usm(cp->dst_md, eng, y);
                exec_with_optional_scratch(*cp, eng, *dstr, dev, q, args, workSpace, workSpaceSizeInBytes);
                if (r_src.ptr || r_w.ptr) q->wait();
                return CUDNN_STATUS_SUCCESS;
            }
        }

        // General exact path: y = act(a1 * conv(x, w) + a2 * z + bias)
        auto cp = get_conv_fwd_prim(dev, eng, xDesc, wDesc, convDesc, yDesc, nullptr, nullptr, 0.0f);
        auto out_md = cp->user_dst_md;
        ScopedUsm tmp_conv(dev, out_md.get_size(), q);
        {
            ScopedUsm r_src, r_w, r_dst;
            const void* src_ptr = x;
            const void* w_ptr = w;
            void* dst_ptr = tmp_conv.ptr;
            if (cp->needs_src_reorder) {
                r_src = ScopedUsm(dev, cp->src_md.get_size(), q);
                exec_reorder(dev, eng, *dstr, q, cp->user_src_md, x, cp->src_md, r_src.ptr);
                src_ptr = r_src.ptr;
            }
            if (cp->needs_weights_reorder) {
                r_w = ScopedUsm(dev, cp->weights_md.get_size(), q);
                exec_reorder(dev, eng, *dstr, q, cp->user_weights_md, w, cp->weights_md, r_w.ptr);
                w_ptr = r_w.ptr;
            }
            if (cp->needs_dst_reorder) {
                r_dst = ScopedUsm(dev, cp->dst_md.get_size(), q);
                dst_ptr = r_dst.ptr;
            }
            std::unordered_map<int, dnnl::memory> args;
            args[DNNL_ARG_SRC] = wrap_usm(cp->src_md, eng, src_ptr);
            args[DNNL_ARG_WEIGHTS] = wrap_usm(cp->weights_md, eng, w_ptr);
            args[DNNL_ARG_DST] = wrap_usm(cp->dst_md, eng, dst_ptr);
            exec_with_optional_scratch(*cp, eng, *dstr, dev, q, args, workSpace, workSpaceSizeInBytes);
            if (cp->needs_dst_reorder) {
                exec_reorder(dev, eng, *dstr, q, cp->dst_md, dst_ptr, out_md, tmp_conv.ptr);
            }
            if (r_src.ptr || r_w.ptr || r_dst.ptr) q->wait();
        }
        if (a1 != 1.0f) {
            scale_tensor_inplace(dev, eng, *dstr, q, out_md, tmp_conv.ptr, a1);
        }
        if (has_z) {
            auto z_md = make_tensor_md(zDesc);
            ScopedUsm tmp_z(dev, out_md.get_size(), q);
            exec_reorder(dev, eng, *dstr, q, z_md, z, out_md, tmp_z.ptr);
            add_scaled_into(dev, eng, *dstr, q, out_md, tmp_z.ptr, tmp_conv.ptr, a2, 1.0f);
            q->wait();
        }
        // Add bias (normalize 1D [C] or ND bias to match out_md rank for oneDNN binary_add)
        {
            dnnl::memory::desc bias_md;
            if (biasDesc->nb_dims == yDesc->nb_dims) {
                bias_md = make_tensor_md(biasDesc);
            } else {
                dnnl::memory::dims bdims(yDesc->nb_dims, 1);
                if (yDesc->nb_dims > 1) bdims[1] = yDesc->dims[1];
                bias_md = dnnl::memory::desc(bdims, to_dnnl_dt(biasDesc->data_type), tensor_format_tag(yDesc->format, yDesc->nb_dims));
            }
            auto badd = get_binary_prim(dev, eng, dnnl::algorithm::binary_add, out_md, bias_md, out_md);
            std::unordered_map<int, dnnl::memory> args;
            auto mtmp = wrap_usm(out_md, eng, tmp_conv.ptr);
            args[DNNL_ARG_SRC_0] = mtmp;
            args[DNNL_ARG_SRC_1] = wrap_usm(bias_md, eng, bias);
            args[DNNL_ARG_DST] = mtmp;
            exec_with_optional_scratch(*badd, eng, *dstr, dev, q, args);
        }
        // Activation
        if (activationDesc && activationDesc->mode != CUDNN_ACTIVATION_IDENTITY) {
            dnnl::algorithm act_algo;
            float act_a = 0.0f, act_b = 0.0f;
            if (!activation_to_dnnl(activationDesc, act_algo, act_a, act_b)) {
                return CUDNN_STATUS_NOT_SUPPORTED;
            }
            auto act_cp = get_eltwise_fwd_prim(dev, eng, act_algo, out_md, act_a, act_b);
            std::unordered_map<int, dnnl::memory> args;
            args[DNNL_ARG_SRC] = wrap_usm(out_md, eng, tmp_conv.ptr);
            args[DNNL_ARG_DST] = wrap_usm(out_md, eng, y);
            exec_with_optional_scratch(*act_cp, eng, *dstr, dev, q, args);
        } else {
            exec_reorder(dev, eng, *dstr, q, out_md, tmp_conv.ptr, out_md, y);
        }
        q->wait();
        return CUDNN_STATUS_SUCCESS;
    CUDNN_CATCH("cudnnConvolutionBiasActivationForward")
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnConvolutionBackwardData(
    cudnnHandle_t handle,
    const void* alpha,
    const cudnnFilterDescriptor_t wDesc, const void* w,
    const cudnnTensorDescriptor_t dyDesc, const void* dy,
    const cudnnConvolutionDescriptor_t convDesc,
    cudnnConvolutionBwdDataAlgo_t algo,
    void* workSpace, size_t workSpaceSizeInBytes,
    const void* beta,
    const cudnnTensorDescriptor_t dxDesc, void* dx)
{
    (void)algo;
    if (!handle || !alpha || !beta || !wDesc || !w || !dyDesc || !dy || !convDesc || !dxDesc || !dx) {
        return CUDNN_STATUS_BAD_PARAM;
    }
    CUDNN_TRY
        const float a = read_scalar_f32(alpha, dxDesc->data_type);
        const float b = read_scalar_f32(beta, dxDesc->data_type);
        auto dstr = ensure_dstream(handle);
        auto& eng = *handle->engine;
        sycl::queue* q = get_sycl_queue(handle);
        const int dev = handle->device_index;

        auto cp = get_conv_bwd_data_prim(dev, eng, dxDesc, wDesc, convDesc, dyDesc);
        run_with_alpha_beta(dev, eng, *dstr, q, cp->user_src_md, dx, a, b, [&](void* target_dx) {
            ScopedUsm r_dy, r_w, r_dx;
            const void* dy_ptr = dy;
            const void* w_ptr = w;
            void* dx_ptr = target_dx;
            if (cp->needs_dst_reorder) {
                r_dy = ScopedUsm(dev, cp->dst_md.get_size(), q);
                exec_reorder(dev, eng, *dstr, q, cp->user_dst_md, dy, cp->dst_md, r_dy.ptr);
                dy_ptr = r_dy.ptr;
            }
            if (cp->needs_weights_reorder) {
                r_w = ScopedUsm(dev, cp->weights_md.get_size(), q);
                exec_reorder(dev, eng, *dstr, q, cp->user_weights_md, w, cp->weights_md, r_w.ptr);
                w_ptr = r_w.ptr;
            }
            if (cp->needs_src_reorder) {
                r_dx = ScopedUsm(dev, cp->src_md.get_size(), q);
                dx_ptr = r_dx.ptr;
            }
            std::unordered_map<int, dnnl::memory> args;
            args[DNNL_ARG_DIFF_DST] = wrap_usm(cp->dst_md, eng, dy_ptr);
            args[DNNL_ARG_WEIGHTS] = wrap_usm(cp->weights_md, eng, w_ptr);
            args[DNNL_ARG_DIFF_SRC] = wrap_usm(cp->src_md, eng, dx_ptr);
            exec_with_optional_scratch(*cp, eng, *dstr, dev, q, args, workSpace, workSpaceSizeInBytes);
            if (cp->needs_src_reorder) {
                exec_reorder(dev, eng, *dstr, q, cp->src_md, dx_ptr, cp->user_src_md, target_dx);
            }
            if (r_dy.ptr || r_w.ptr || r_dx.ptr) q->wait();
        });
        return CUDNN_STATUS_SUCCESS;
    CUDNN_CATCH("cudnnConvolutionBackwardData")
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnConvolutionBackwardFilter(
    cudnnHandle_t handle,
    const void* alpha,
    const cudnnTensorDescriptor_t xDesc, const void* x,
    const cudnnTensorDescriptor_t dyDesc, const void* dy,
    const cudnnConvolutionDescriptor_t convDesc,
    cudnnConvolutionBwdFilterAlgo_t algo,
    void* workSpace, size_t workSpaceSizeInBytes,
    const void* beta,
    const cudnnFilterDescriptor_t dwDesc, void* dw)
{
    (void)algo;
    if (!handle || !alpha || !beta || !xDesc || !x || !dyDesc || !dy || !convDesc || !dwDesc || !dw) {
        return CUDNN_STATUS_BAD_PARAM;
    }
    CUDNN_TRY
        const float a = read_scalar_f32(alpha, dwDesc->data_type);
        const float b = read_scalar_f32(beta, dwDesc->data_type);
        auto dstr = ensure_dstream(handle);
        auto& eng = *handle->engine;
        sycl::queue* q = get_sycl_queue(handle);
        const int dev = handle->device_index;

        auto cp = get_conv_bwd_weights_prim(dev, eng, xDesc, dwDesc, convDesc, dyDesc);
        run_with_alpha_beta(dev, eng, *dstr, q, cp->user_weights_md, dw, a, b, [&](void* target_dw) {
            ScopedUsm r_x, r_dy, r_dw;
            const void* x_ptr = x;
            const void* dy_ptr = dy;
            void* dw_ptr = target_dw;
            if (cp->needs_src_reorder) {
                r_x = ScopedUsm(dev, cp->src_md.get_size(), q);
                exec_reorder(dev, eng, *dstr, q, cp->user_src_md, x, cp->src_md, r_x.ptr);
                x_ptr = r_x.ptr;
            }
            if (cp->needs_dst_reorder) {
                r_dy = ScopedUsm(dev, cp->dst_md.get_size(), q);
                exec_reorder(dev, eng, *dstr, q, cp->user_dst_md, dy, cp->dst_md, r_dy.ptr);
                dy_ptr = r_dy.ptr;
            }
            if (cp->needs_weights_reorder) {
                r_dw = ScopedUsm(dev, cp->weights_md.get_size(), q);
                dw_ptr = r_dw.ptr;
            }
            std::unordered_map<int, dnnl::memory> args;
            args[DNNL_ARG_SRC] = wrap_usm(cp->src_md, eng, x_ptr);
            args[DNNL_ARG_DIFF_DST] = wrap_usm(cp->dst_md, eng, dy_ptr);
            args[DNNL_ARG_DIFF_WEIGHTS] = wrap_usm(cp->weights_md, eng, dw_ptr);
            exec_with_optional_scratch(*cp, eng, *dstr, dev, q, args, workSpace, workSpaceSizeInBytes);
            if (cp->needs_weights_reorder) {
                exec_reorder(dev, eng, *dstr, q, cp->weights_md, dw_ptr, cp->user_weights_md, target_dw);
            }
            if (r_x.ptr || r_dy.ptr || r_dw.ptr) q->wait();
        });
        return CUDNN_STATUS_SUCCESS;
    CUDNN_CATCH("cudnnConvolutionBackwardFilter")
}

// =========================================================================
// Real GPU Execution: Batch Normalization (Inference / Training / Backward)
// =========================================================================

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnDeriveBNTensorDescriptor(
    cudnnTensorDescriptor_t derivedBnDesc,
    const cudnnTensorDescriptor_t xDesc,
    cudnnBatchNormMode_t mode)
{
    if (!derivedBnDesc || !xDesc) return CUDNN_STATUS_BAD_PARAM;
    cudnnDataType_t bn_dt = (xDesc->data_type == CUDNN_DATA_HALF || xDesc->data_type == CUDNN_DATA_BFLOAT16 || xDesc->data_type == CUDNN_DATA_BFLOAT16_STD)
        ? CUDNN_DATA_FLOAT : xDesc->data_type;
    if (mode == CUDNN_BATCHNORM_PER_ACTIVATION) {
        return cudnnSetTensor4dDescriptor(derivedBnDesc, CUDNN_TENSOR_NCHW, bn_dt, 1, xDesc->dims[1], xDesc->dims[2], xDesc->dims[3]);
    }
    return cudnnSetTensor4dDescriptor(derivedBnDesc, CUDNN_TENSOR_NCHW, bn_dt, 1, xDesc->dims[1], 1, 1);
}

static std::shared_ptr<CachedPrimitive> get_bn_fwd_prim(
    int dev, const dnnl::engine& eng,
    dnnl::prop_kind pk,
    const cudnnTensorStruct* x,
    const cudnnTensorStruct* y,
    float eps,
    dnnl::normalization_flags flags)
{
    PrimCacheKey key;
    key.kind = PrimKind::BatchNormFwd;
    key.device_index = dev;
    key.prop_kind = static_cast<int>(pk);
    key.flags = static_cast<int>(flags);
    key.ndims = x->nb_dims;
    key_store_tensor_md(key, 0, x);
    key_store_tensor_md(key, 1, y);
    key.fparam[0] = float_bits(eps);

    if (auto hit = prim_cache().get(key)) return hit;

    auto src_md = make_tensor_md(x);
    auto dst_md = make_tensor_md(y);
    dnnl::batch_normalization_forward::primitive_desc pd(eng, pk, src_md, dst_md, eps, flags);
    auto entry = std::make_shared<CachedPrimitive>();
    entry->prim = dnnl::batch_normalization_forward(pd);
    entry->src_md = src_md;
    entry->dst_md = dst_md;
    entry->scratchpad_size = pd.scratchpad_desc().get_size();
    prim_cache().put(key, entry);
    return entry;
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnBatchNormalizationForwardInference(
    cudnnHandle_t handle,
    cudnnBatchNormMode_t mode,
    const void* alpha, const void* beta,
    const cudnnTensorDescriptor_t xDesc, const void* x,
    const cudnnTensorDescriptor_t yDesc, void* y,
    const cudnnTensorDescriptor_t bnScaleBiasMeanVarDesc,
    const void* bnScale, const void* bnBias,
    const void* estimatedMean, const void* estimatedVariance,
    double epsilon)
{
    (void)mode;
    if (!handle || !alpha || !beta || !xDesc || !x || !yDesc || !y || !bnScaleBiasMeanVarDesc ||
        !bnScale || !bnBias || !estimatedMean || !estimatedVariance) {
        return CUDNN_STATUS_BAD_PARAM;
    }
    CUDNN_TRY
        const float a = read_scalar_f32(alpha, yDesc->data_type);
        const float b = read_scalar_f32(beta, yDesc->data_type);
        auto dstr = ensure_dstream(handle);
        auto& eng = *handle->engine;
        sycl::queue* q = get_sycl_queue(handle);
        const int dev = handle->device_index;
        const int C = xDesc->dims[1];
        const float eps = static_cast<float>(epsilon);

        auto flags = dnnl::normalization_flags::use_global_stats |
                     dnnl::normalization_flags::use_scale |
                     dnnl::normalization_flags::use_shift;
        auto cp = get_bn_fwd_prim(dev, eng, dnnl::prop_kind::forward_inference, xDesc, yDesc, eps, flags);
        dnnl::memory::desc param_md({C}, dnnl::memory::data_type::f32, dnnl::memory::format_tag::a);

        run_with_alpha_beta(dev, eng, *dstr, q, cp->dst_md, y, a, b, [&](void* target_y) {
            std::unordered_map<int, dnnl::memory> args;
            args[DNNL_ARG_SRC] = wrap_usm(cp->src_md, eng, x);
            args[DNNL_ARG_DST] = wrap_usm(cp->dst_md, eng, target_y);
            args[DNNL_ARG_SCALE] = wrap_usm(param_md, eng, bnScale);
            args[DNNL_ARG_SHIFT] = wrap_usm(param_md, eng, bnBias);
            args[DNNL_ARG_MEAN] = wrap_usm(param_md, eng, estimatedMean);
            args[DNNL_ARG_VARIANCE] = wrap_usm(param_md, eng, estimatedVariance);
            exec_with_optional_scratch(*cp, eng, *dstr, dev, q, args);
        });
        return CUDNN_STATUS_SUCCESS;
    CUDNN_CATCH("cudnnBatchNormalizationForwardInference")
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnBatchNormalizationForwardTraining(
    cudnnHandle_t handle,
    cudnnBatchNormMode_t mode,
    const void* alpha, const void* beta,
    const cudnnTensorDescriptor_t xDesc, const void* x,
    const cudnnTensorDescriptor_t yDesc, void* y,
    const cudnnTensorDescriptor_t bnScaleBiasMeanVarDesc,
    const void* bnScale, const void* bnBias,
    double exponentialAverageFactor,
    void* resultRunningMean, void* resultRunningVariance,
    double epsilon,
    void* resultSaveMean, void* resultSaveInvVariance)
{
    (void)mode;
    if (!handle || !alpha || !beta || !xDesc || !x || !yDesc || !y || !bnScaleBiasMeanVarDesc || !bnScale || !bnBias) {
        return CUDNN_STATUS_BAD_PARAM;
    }
    CUDNN_TRY
        const float a = read_scalar_f32(alpha, yDesc->data_type);
        const float b = read_scalar_f32(beta, yDesc->data_type);
        auto dstr = ensure_dstream(handle);
        auto& eng = *handle->engine;
        sycl::queue* q = get_sycl_queue(handle);
        const int dev = handle->device_index;
        const int C = xDesc->dims[1];
        const float eps = static_cast<float>(epsilon);

        auto flags = dnnl::normalization_flags::use_scale | dnnl::normalization_flags::use_shift;
        auto cp = get_bn_fwd_prim(dev, eng, dnnl::prop_kind::forward_training, xDesc, yDesc, eps, flags);
        dnnl::memory::desc param_md({C}, dnnl::memory::data_type::f32, dnnl::memory::format_tag::a);

        ScopedUsm tmp_mean, tmp_var;
        void* mean_ptr = resultSaveMean;
        if (!mean_ptr) {
            tmp_mean = ScopedUsm(dev, static_cast<size_t>(C) * sizeof(float), q);
            mean_ptr = tmp_mean.ptr;
        }
        tmp_var = ScopedUsm(dev, static_cast<size_t>(C) * sizeof(float), q);
        void* var_ptr = tmp_var.ptr;

        run_with_alpha_beta(dev, eng, *dstr, q, cp->dst_md, y, a, b, [&](void* target_y) {
            std::unordered_map<int, dnnl::memory> args;
            args[DNNL_ARG_SRC] = wrap_usm(cp->src_md, eng, x);
            args[DNNL_ARG_DST] = wrap_usm(cp->dst_md, eng, target_y);
            args[DNNL_ARG_SCALE] = wrap_usm(param_md, eng, bnScale);
            args[DNNL_ARG_SHIFT] = wrap_usm(param_md, eng, bnBias);
            args[DNNL_ARG_MEAN] = wrap_usm(param_md, eng, mean_ptr);
            args[DNNL_ARG_VARIANCE] = wrap_usm(param_md, eng, var_ptr);
            exec_with_optional_scratch(*cp, eng, *dstr, dev, q, args);
        });

        // Wait for BN stats before running post-processing kernels on them
        q->wait();

        if (resultRunningMean || resultRunningVariance) {
            const int64_t nhw = tensor_numel(xDesc) / std::max(1, C);
            const float var_scale = (nhw > 1) ? static_cast<float>(nhw) / static_cast<float>(nhw - 1) : 1.0f;
            sycl_bn_update_running(
                q,
                static_cast<float*>(resultRunningMean),
                static_cast<float*>(resultRunningVariance),
                static_cast<const float*>(mean_ptr),
                static_cast<const float*>(var_ptr),
                C, static_cast<float>(exponentialAverageFactor), var_scale);
        }
        if (resultSaveInvVariance) {
            sycl_var_to_invstd(q, static_cast<const float*>(var_ptr), static_cast<float*>(resultSaveInvVariance), C, eps);
        }
        return CUDNN_STATUS_SUCCESS;
    CUDNN_CATCH("cudnnBatchNormalizationForwardTraining")
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnBatchNormalizationBackward(
    cudnnHandle_t handle,
    cudnnBatchNormMode_t mode,
    const void* alphaDataDiff, const void* betaDataDiff,
    const void* alphaParamDiff, const void* betaParamDiff,
    const cudnnTensorDescriptor_t xDesc, const void* x,
    const cudnnTensorDescriptor_t dyDesc, const void* dy,
    const cudnnTensorDescriptor_t dxDesc, void* dx,
    const cudnnTensorDescriptor_t bnScaleBiasDiffDesc,
    const void* bnScale,
    void* resultBnScaleDiff, void* resultBnBiasDiff,
    double epsilon,
    const void* savedMean, const void* savedInvVariance)
{
    (void)mode;
    if (!handle || !alphaDataDiff || !betaDataDiff || !alphaParamDiff || !betaParamDiff ||
        !xDesc || !x || !dyDesc || !dy || !dxDesc || !dx || !bnScaleBiasDiffDesc || !bnScale ||
        !resultBnScaleDiff || !resultBnBiasDiff) {
        return CUDNN_STATUS_BAD_PARAM;
    }
    CUDNN_TRY
        const float a_data = read_scalar_f32(alphaDataDiff, dxDesc->data_type);
        const float b_data = read_scalar_f32(betaDataDiff, dxDesc->data_type);
        const float a_param = read_scalar_f32(alphaParamDiff, CUDNN_DATA_FLOAT);
        const float b_param = read_scalar_f32(betaParamDiff, CUDNN_DATA_FLOAT);
        auto dstr = ensure_dstream(handle);
        auto& eng = *handle->engine;
        sycl::queue* q = get_sycl_queue(handle);
        const int dev = handle->device_index;
        const int C = xDesc->dims[1];
        const float eps = static_cast<float>(epsilon);

        auto x_md = make_tensor_md(xDesc);
        auto dy_md = make_tensor_md(dyDesc);
        auto dx_md = make_tensor_md(dxDesc);
        dnnl::memory::desc param_md({C}, dnnl::memory::data_type::f32, dnnl::memory::format_tag::a);

        auto flags = dnnl::normalization_flags::use_scale | dnnl::normalization_flags::use_shift;
        const bool has_saved = (savedMean != nullptr && savedInvVariance != nullptr);
        if (has_saved) flags |= dnnl::normalization_flags::use_global_stats;

        // If user provided saved invVariance, convert to variance for oneDNN
        ScopedUsm tmp_mean, tmp_var;
        const void* mean_ptr = savedMean;
        const void* var_ptr = nullptr;
        if (has_saved) {
            tmp_var = ScopedUsm(dev, static_cast<size_t>(C) * sizeof(float), q);
            sycl_invstd_to_var(q, static_cast<const float*>(savedInvVariance), static_cast<float*>(tmp_var.ptr), C, eps);
            var_ptr = tmp_var.ptr;
        } else {
            // Compute batch mean/var via BN forward training on the fly
            tmp_mean = ScopedUsm(dev, static_cast<size_t>(C) * sizeof(float), q);
            tmp_var = ScopedUsm(dev, static_cast<size_t>(C) * sizeof(float), q);
            ScopedUsm tmp_y(dev, x_md.get_size(), q);
            auto fwd_cp = get_bn_fwd_prim(dev, eng, dnnl::prop_kind::forward_training, xDesc, xDesc, eps,
                                          dnnl::normalization_flags::use_scale | dnnl::normalization_flags::use_shift);
            std::unordered_map<int, dnnl::memory> fargs;
            fargs[DNNL_ARG_SRC] = wrap_usm(x_md, eng, x);
            fargs[DNNL_ARG_DST] = wrap_usm(x_md, eng, tmp_y.ptr);
            fargs[DNNL_ARG_SCALE] = wrap_usm(param_md, eng, bnScale);
            fargs[DNNL_ARG_SHIFT] = wrap_usm(param_md, eng, bnScale); // dummy; ignored for stats
            fargs[DNNL_ARG_MEAN] = wrap_usm(param_md, eng, tmp_mean.ptr);
            fargs[DNNL_ARG_VARIANCE] = wrap_usm(param_md, eng, tmp_var.ptr);
            exec_with_optional_scratch(*fwd_cp, eng, *dstr, dev, q, fargs);
            q->wait();
            mean_ptr = tmp_mean.ptr;
            var_ptr = tmp_var.ptr;
        }

        // Backward primitive (reuses hint_fwd_pd)
        dnnl::normalization_flags bwd_flags =
            dnnl::normalization_flags::use_scale |
            dnnl::normalization_flags::use_shift |
            dnnl::normalization_flags::use_global_stats;
        dnnl::batch_normalization_forward::primitive_desc fwd_hint(
            eng, dnnl::prop_kind::forward_training, x_md, dy_md, eps, bwd_flags);
        dnnl::batch_normalization_backward::primitive_desc bwd_pd(
            eng, dnnl::prop_kind::backward, dx_md, dy_md, x_md, eps, bwd_flags, fwd_hint);
        dnnl::batch_normalization_backward bwd_prim(bwd_pd);

        ScopedUsm tmp_dx, tmp_ds, tmp_db;
        void* out_dx = dx;
        void* out_ds = resultBnScaleDiff;
        void* out_db = resultBnBiasDiff;
        const bool need_dx_tmp = (a_data != 1.0f || b_data != 0.0f);
        const bool need_p_tmp = (a_param != 1.0f || b_param != 0.0f);
        if (need_dx_tmp) { tmp_dx = ScopedUsm(dev, dx_md.get_size(), q); out_dx = tmp_dx.ptr; }
        if (need_p_tmp) {
            tmp_ds = ScopedUsm(dev, static_cast<size_t>(C) * sizeof(float), q);
            tmp_db = ScopedUsm(dev, static_cast<size_t>(C) * sizeof(float), q);
            out_ds = tmp_ds.ptr;
            out_db = tmp_db.ptr;
        }

        std::unordered_map<int, dnnl::memory> args;
        args[DNNL_ARG_SRC] = wrap_usm(x_md, eng, x);
        args[DNNL_ARG_DIFF_DST] = wrap_usm(dy_md, eng, dy);
        args[DNNL_ARG_DIFF_SRC] = wrap_usm(dx_md, eng, out_dx);
        args[DNNL_ARG_SCALE] = wrap_usm(param_md, eng, bnScale);
        args[DNNL_ARG_DIFF_SCALE] = wrap_usm(param_md, eng, out_ds);
        args[DNNL_ARG_DIFF_SHIFT] = wrap_usm(param_md, eng, out_db);
        args[DNNL_ARG_MEAN] = wrap_usm(param_md, eng, mean_ptr);
        args[DNNL_ARG_VARIANCE] = wrap_usm(param_md, eng, var_ptr);

        size_t sp_sz = bwd_pd.scratchpad_desc().get_size();
        ScopedUsm sp;
        if (sp_sz > 0) {
            sp = ScopedUsm(dev, sp_sz, q);
            dnnl::memory::desc sp_md({static_cast<dnnl::memory::dim>(sp_sz)}, dnnl::memory::data_type::u8, dnnl::memory::format_tag::a);
            args[DNNL_ARG_SCRATCHPAD] = wrap_usm(sp_md, eng, sp.ptr);
        }
        dnnl::sycl_interop::execute(bwd_prim, *dstr, args).wait();

        if (need_dx_tmp) add_scaled_into(dev, eng, *dstr, q, dx_md, tmp_dx.ptr, dx, a_data, b_data);
        if (need_p_tmp) {
            add_scaled_into(dev, eng, *dstr, q, param_md, tmp_ds.ptr, resultBnScaleDiff, a_param, b_param);
            add_scaled_into(dev, eng, *dstr, q, param_md, tmp_db.ptr, resultBnBiasDiff, a_param, b_param);
        }
        if (need_dx_tmp || need_p_tmp) q->wait();
        return CUDNN_STATUS_SUCCESS;
    CUDNN_CATCH("cudnnBatchNormalizationBackward")
}

// =========================================================================
// Real GPU Execution: Activation Forward / Backward
// =========================================================================

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnActivationForward(
    cudnnHandle_t handle,
    cudnnActivationDescriptor_t activationDesc,
    const void* alpha,
    const cudnnTensorDescriptor_t xDesc, const void* x,
    const void* beta,
    const cudnnTensorDescriptor_t yDesc, void* y)
{
    if (!handle || !activationDesc || !alpha || !beta || !xDesc || !x || !yDesc || !y) {
        return CUDNN_STATUS_BAD_PARAM;
    }
    CUDNN_TRY
        dnnl::algorithm algo;
        float act_a = 0.0f, act_b = 0.0f;
        if (!activation_to_dnnl(activationDesc, algo, act_a, act_b)) return CUDNN_STATUS_NOT_SUPPORTED;

        const float a = read_scalar_f32(alpha, yDesc->data_type);
        const float b = read_scalar_f32(beta, yDesc->data_type);
        auto dstr = ensure_dstream(handle);
        auto& eng = *handle->engine;
        sycl::queue* q = get_sycl_queue(handle);
        const int dev = handle->device_index;

        auto x_md = make_tensor_md(xDesc);
        auto y_md = make_tensor_md(yDesc);
        auto cp = get_eltwise_fwd_prim(dev, eng, algo, x_md, act_a, act_b);

        run_with_alpha_beta(dev, eng, *dstr, q, y_md, y, a, b, [&](void* target_y) {
            std::unordered_map<int, dnnl::memory> args;
            args[DNNL_ARG_SRC] = wrap_usm(x_md, eng, x);
            args[DNNL_ARG_DST] = wrap_usm(y_md, eng, target_y);
            exec_with_optional_scratch(*cp, eng, *dstr, dev, q, args);
        });
        return CUDNN_STATUS_SUCCESS;
    CUDNN_CATCH("cudnnActivationForward")
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnActivationBackward(
    cudnnHandle_t handle,
    cudnnActivationDescriptor_t activationDesc,
    const void* alpha,
    const cudnnTensorDescriptor_t yDesc, const void* y,
    const cudnnTensorDescriptor_t dyDesc, const void* dy,
    const cudnnTensorDescriptor_t xDesc, const void* x,
    const void* beta,
    const cudnnTensorDescriptor_t dxDesc, void* dx)
{
    if (!handle || !activationDesc || !alpha || !beta || !dyDesc || !dy || !dxDesc || !dx) {
        return CUDNN_STATUS_BAD_PARAM;
    }
    CUDNN_TRY
        dnnl::algorithm algo;
        float act_a = 0.0f, act_b = 0.0f;
        if (!activation_to_dnnl(activationDesc, algo, act_a, act_b)) return CUDNN_STATUS_NOT_SUPPORTED;

        const float a = read_scalar_f32(alpha, dxDesc->data_type);
        const float b = read_scalar_f32(beta, dxDesc->data_type);
        auto dstr = ensure_dstream(handle);
        auto& eng = *handle->engine;
        sycl::queue* q = get_sycl_queue(handle);
        const int dev = handle->device_index;

        auto dy_md = make_tensor_md(dyDesc);
        auto dx_md = make_tensor_md(dxDesc);
        const bool use_dst_for_relu = (!x && y && algo == dnnl::algorithm::eltwise_relu);
        auto data_md = use_dst_for_relu ? make_tensor_md(yDesc) : (xDesc ? make_tensor_md(xDesc) : dx_md);
        dnnl::algorithm bwd_algo = use_dst_for_relu ? dnnl::algorithm::eltwise_relu_use_dst_for_bwd : algo;

        dnnl::eltwise_forward::primitive_desc fwd_hint(eng, dnnl::prop_kind::forward_training, algo, data_md, data_md, act_a, act_b);
        dnnl::eltwise_backward::primitive_desc bwd_pd(eng, bwd_algo, dx_md, dy_md, data_md, act_a, act_b, fwd_hint);
        dnnl::eltwise_backward bwd_prim(bwd_pd);

        run_with_alpha_beta(dev, eng, *dstr, q, dx_md, dx, a, b, [&](void* target_dx) {
            std::unordered_map<int, dnnl::memory> args;
            if (use_dst_for_relu) {
                args[DNNL_ARG_DST] = wrap_usm(data_md, eng, y);
            } else {
                args[DNNL_ARG_SRC] = wrap_usm(data_md, eng, x);
            }
            args[DNNL_ARG_DIFF_DST] = wrap_usm(dy_md, eng, dy);
            args[DNNL_ARG_DIFF_SRC] = wrap_usm(dx_md, eng, target_dx);
            size_t sp_sz = bwd_pd.scratchpad_desc().get_size();
            ScopedUsm sp;
            if (sp_sz > 0) {
                sp = ScopedUsm(dev, sp_sz, q);
                dnnl::memory::desc sp_md({static_cast<dnnl::memory::dim>(sp_sz)}, dnnl::memory::data_type::u8, dnnl::memory::format_tag::a);
                args[DNNL_ARG_SCRATCHPAD] = wrap_usm(sp_md, eng, sp.ptr);
            }
            auto ev = dnnl::sycl_interop::execute(bwd_prim, *dstr, args);
            if (sp.ptr) ev.wait();
        });
        return CUDNN_STATUS_SUCCESS;
    CUDNN_CATCH("cudnnActivationBackward")
}

// =========================================================================
// Real GPU Execution: Pooling Forward / Backward
// =========================================================================

static void build_pool_params(
    const cudnnPoolingStruct* pool,
    const cudnnTensorStruct* x,
    const cudnnTensorStruct* y,
    dnnl::memory::dims& kernel,
    dnnl::memory::dims& strides,
    dnnl::memory::dims& dilation,
    dnnl::memory::dims& pad_l,
    dnnl::memory::dims& pad_r)
{
    const int sp = x->nb_dims - 2;
    kernel.resize(sp);
    strides.resize(sp);
    dilation.resize(sp);
    pad_l.resize(sp);
    pad_r.resize(sp);
    for (int i = 0; i < sp; ++i) {
        const int k = pool->window_dim[i];
        const int s = pool->stride[i];
        const int p = pool->padding[i];
        kernel[i] = k;
        strides[i] = s;
        dilation[i] = 0;
        pad_l[i] = p;
        pad_r[i] = (y->dims[i + 2] - 1) * s + k - x->dims[i + 2] - p;
    }
}

static std::shared_ptr<CachedPrimitive> get_pool_fwd_prim(
    int dev, const dnnl::engine& eng,
    dnnl::prop_kind pk,
    dnnl::algorithm algo,
    const cudnnPoolingStruct* pool,
    const cudnnTensorStruct* x,
    const cudnnTensorStruct* y)
{
    PrimCacheKey key;
    key.kind = PrimKind::PoolFwd;
    key.device_index = dev;
    key.prop_kind = static_cast<int>(pk);
    key.algo = static_cast<int>(algo);
    key.ndims = x->nb_dims;
    key_store_tensor_md(key, 0, x);
    key_store_tensor_md(key, 1, y);
    const int sp = x->nb_dims - 2;
    for (int i = 0; i < std::min(sp, 3); ++i) {
        key.spatial_kernel[i] = pool->window_dim[i];
        key.spatial_stride[i] = pool->stride[i];
        key.pad_l[i] = pool->padding[i];
    }

    if (auto hit = prim_cache().get(key)) return hit;

    auto src_md = make_tensor_md(x);
    auto dst_md = make_tensor_md(y);
    dnnl::memory::dims kernel, strides, dilation, pad_l, pad_r;
    build_pool_params(pool, x, y, kernel, strides, dilation, pad_l, pad_r);

    dnnl::pooling_forward::primitive_desc pd(eng, pk, algo, src_md, dst_md, strides, kernel, dilation, pad_l, pad_r);
    auto entry = std::make_shared<CachedPrimitive>();
    entry->prim = dnnl::pooling_forward(pd);
    entry->src_md = src_md;
    entry->dst_md = dst_md;
    entry->ws_md = pd.workspace_desc();
    entry->scratchpad_size = pd.scratchpad_desc().get_size();
    prim_cache().put(key, entry);
    return entry;
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnPoolingForward(
    cudnnHandle_t handle,
    const cudnnPoolingDescriptor_t poolingDesc,
    const void* alpha,
    const cudnnTensorDescriptor_t xDesc, const void* x,
    const void* beta,
    const cudnnTensorDescriptor_t yDesc, void* y)
{
    if (!handle || !poolingDesc || !alpha || !beta || !xDesc || !x || !yDesc || !y) {
        return CUDNN_STATUS_BAD_PARAM;
    }
    CUDNN_TRY
        dnnl::algorithm algo;
        if (!pooling_to_dnnl(poolingDesc->mode, algo)) return CUDNN_STATUS_NOT_SUPPORTED;
        const float a = read_scalar_f32(alpha, yDesc->data_type);
        const float b = read_scalar_f32(beta, yDesc->data_type);
        auto dstr = ensure_dstream(handle);
        auto& eng = *handle->engine;
        sycl::queue* q = get_sycl_queue(handle);
        const int dev = handle->device_index;

        auto cp = get_pool_fwd_prim(dev, eng, dnnl::prop_kind::forward_inference, algo, poolingDesc, xDesc, yDesc);
        run_with_alpha_beta(dev, eng, *dstr, q, cp->dst_md, y, a, b, [&](void* target_y) {
            std::unordered_map<int, dnnl::memory> args;
            args[DNNL_ARG_SRC] = wrap_usm(cp->src_md, eng, x);
            args[DNNL_ARG_DST] = wrap_usm(cp->dst_md, eng, target_y);
            exec_with_optional_scratch(*cp, eng, *dstr, dev, q, args);
        });
        return CUDNN_STATUS_SUCCESS;
    CUDNN_CATCH("cudnnPoolingForward")
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnPoolingBackward(
    cudnnHandle_t handle,
    const cudnnPoolingDescriptor_t poolingDesc,
    const void* alpha,
    const cudnnTensorDescriptor_t yDesc, const void* y,
    const cudnnTensorDescriptor_t dyDesc, const void* dy,
    const cudnnTensorDescriptor_t xDesc, const void* x,
    const void* beta,
    const cudnnTensorDescriptor_t dxDesc, void* dx)
{
    (void)y;
    if (!handle || !poolingDesc || !alpha || !beta || !yDesc || !dyDesc || !dy || !xDesc || !x || !dxDesc || !dx) {
        return CUDNN_STATUS_BAD_PARAM;
    }
    CUDNN_TRY
        dnnl::algorithm algo;
        if (!pooling_to_dnnl(poolingDesc->mode, algo)) return CUDNN_STATUS_NOT_SUPPORTED;
        const float a = read_scalar_f32(alpha, dxDesc->data_type);
        const float b = read_scalar_f32(beta, dxDesc->data_type);
        auto dstr = ensure_dstream(handle);
        auto& eng = *handle->engine;
        sycl::queue* q = get_sycl_queue(handle);
        const int dev = handle->device_index;

        auto x_md = make_tensor_md(xDesc);
        auto y_md = make_tensor_md(yDesc);
        auto dx_md = make_tensor_md(dxDesc);
        auto dy_md = make_tensor_md(dyDesc);

        dnnl::memory::dims kernel, strides, dilation, pad_l, pad_r;
        build_pool_params(poolingDesc, xDesc, yDesc, kernel, strides, dilation, pad_l, pad_r);

        dnnl::pooling_forward::primitive_desc fwd_pd(
            eng, dnnl::prop_kind::forward_training, algo, x_md, y_md, strides, kernel, dilation, pad_l, pad_r);
        dnnl::pooling_backward::primitive_desc bwd_pd(
            eng, algo, dx_md, dy_md, strides, kernel, dilation, pad_l, pad_r, fwd_pd);
        dnnl::pooling_backward bwd_prim(bwd_pd);

        ScopedUsm ws, y_tmp;
        const bool need_ws = (algo == dnnl::algorithm::pooling_max && fwd_pd.workspace_desc().get_size() > 0);
        if (need_ws) {
            ws = ScopedUsm(dev, fwd_pd.workspace_desc().get_size(), q);
            y_tmp = ScopedUsm(dev, y_md.get_size(), q);
            dnnl::pooling_forward fwd_prim(fwd_pd);
            std::unordered_map<int, dnnl::memory> fargs;
            fargs[DNNL_ARG_SRC] = wrap_usm(x_md, eng, x);
            fargs[DNNL_ARG_DST] = wrap_usm(y_md, eng, y_tmp.ptr);
            fargs[DNNL_ARG_WORKSPACE] = wrap_usm(fwd_pd.workspace_desc(), eng, ws.ptr);
            dnnl::sycl_interop::execute(fwd_prim, *dstr, fargs).wait();
        }

        run_with_alpha_beta(dev, eng, *dstr, q, dx_md, dx, a, b, [&](void* target_dx) {
            std::unordered_map<int, dnnl::memory> args;
            args[DNNL_ARG_DIFF_DST] = wrap_usm(dy_md, eng, dy);
            args[DNNL_ARG_DIFF_SRC] = wrap_usm(dx_md, eng, target_dx);
            if (need_ws) args[DNNL_ARG_WORKSPACE] = wrap_usm(fwd_pd.workspace_desc(), eng, ws.ptr);
            size_t sp_sz = bwd_pd.scratchpad_desc().get_size();
            ScopedUsm sp;
            if (sp_sz > 0) {
                sp = ScopedUsm(dev, sp_sz, q);
                dnnl::memory::desc sp_md({static_cast<dnnl::memory::dim>(sp_sz)}, dnnl::memory::data_type::u8, dnnl::memory::format_tag::a);
                args[DNNL_ARG_SCRATCHPAD] = wrap_usm(sp_md, eng, sp.ptr);
            }
            auto ev = dnnl::sycl_interop::execute(bwd_prim, *dstr, args);
            if (sp.ptr || need_ws) ev.wait();
        });
        return CUDNN_STATUS_SUCCESS;
    CUDNN_CATCH("cudnnPoolingBackward")
}

// =========================================================================
// Real GPU Execution: Softmax Forward / Backward
// =========================================================================

static void make_softmax_md_and_axis(
    const cudnnTensorStruct* t,
    cudnnSoftmaxMode_t mode,
    dnnl::memory::desc& out_md,
    int& out_axis)
{
    if (mode == CUDNN_SOFTMAX_MODE_INSTANCE) {
        const int64_t N = t->dims[0];
        const int64_t inner = tensor_numel(t) / std::max<int64_t>(1, N);
        out_md = dnnl::memory::desc({N, inner}, to_dnnl_dt(t->data_type), dnnl::memory::format_tag::nc);
        out_axis = 1;
    } else {
        out_md = make_tensor_md(t);
        out_axis = 1; // Channel axis in logical [N, C, ...]
    }
}

static std::shared_ptr<CachedPrimitive> get_softmax_fwd_prim(
    int dev, const dnnl::engine& eng,
    dnnl::algorithm algo,
    const dnnl::memory::desc& src_md,
    const dnnl::memory::desc& dst_md,
    int axis)
{
    PrimCacheKey key;
    key.kind = PrimKind::SoftmaxFwd;
    key.device_index = dev;
    key.algo = static_cast<int>(algo);
    key.flags = axis;
    key.ndims = src_md.get_ndims();
    key_store_md(key, 0, src_md);
    key_store_md(key, 1, dst_md);

    if (auto hit = prim_cache().get(key)) return hit;

    dnnl::softmax_forward::primitive_desc pd(eng, dnnl::prop_kind::forward_inference, algo, src_md, dst_md, axis);
    auto entry = std::make_shared<CachedPrimitive>();
    entry->prim = dnnl::softmax_forward(pd);
    entry->src_md = src_md;
    entry->dst_md = dst_md;
    entry->scratchpad_size = pd.scratchpad_desc().get_size();
    prim_cache().put(key, entry);
    return entry;
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnSoftmaxForward(
    cudnnHandle_t handle,
    cudnnSoftmaxAlgorithm_t algo,
    cudnnSoftmaxMode_t mode,
    const void* alpha,
    const cudnnTensorDescriptor_t xDesc, const void* x,
    const void* beta,
    const cudnnTensorDescriptor_t yDesc, void* y)
{
    if (!handle || !alpha || !beta || !xDesc || !x || !yDesc || !y) return CUDNN_STATUS_BAD_PARAM;
    CUDNN_TRY
        dnnl::algorithm dalgo = (algo == CUDNN_SOFTMAX_LOG) ? dnnl::algorithm::softmax_log : dnnl::algorithm::softmax_accurate;
        const float a = read_scalar_f32(alpha, yDesc->data_type);
        const float b = read_scalar_f32(beta, yDesc->data_type);
        auto dstr = ensure_dstream(handle);
        auto& eng = *handle->engine;
        sycl::queue* q = get_sycl_queue(handle);
        const int dev = handle->device_index;

        dnnl::memory::desc x_md, y_md;
        int axis = 1;
        make_softmax_md_and_axis(xDesc, mode, x_md, axis);
        make_softmax_md_and_axis(yDesc, mode, y_md, axis);
        auto cp = get_softmax_fwd_prim(dev, eng, dalgo, x_md, y_md, axis);

        run_with_alpha_beta(dev, eng, *dstr, q, y_md, y, a, b, [&](void* target_y) {
            std::unordered_map<int, dnnl::memory> args;
            args[DNNL_ARG_SRC] = wrap_usm(x_md, eng, x);
            args[DNNL_ARG_DST] = wrap_usm(y_md, eng, target_y);
            exec_with_optional_scratch(*cp, eng, *dstr, dev, q, args);
        });
        return CUDNN_STATUS_SUCCESS;
    CUDNN_CATCH("cudnnSoftmaxForward")
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnSoftmaxBackward(
    cudnnHandle_t handle,
    cudnnSoftmaxAlgorithm_t algo,
    cudnnSoftmaxMode_t mode,
    const void* alpha,
    const cudnnTensorDescriptor_t yDesc, const void* y,
    const cudnnTensorDescriptor_t dyDesc, const void* dy,
    const void* beta,
    const cudnnTensorDescriptor_t dxDesc, void* dx)
{
    if (!handle || !alpha || !beta || !yDesc || !y || !dyDesc || !dy || !dxDesc || !dx) return CUDNN_STATUS_BAD_PARAM;
    CUDNN_TRY
        dnnl::algorithm dalgo = (algo == CUDNN_SOFTMAX_LOG) ? dnnl::algorithm::softmax_log : dnnl::algorithm::softmax_accurate;
        const float a = read_scalar_f32(alpha, dxDesc->data_type);
        const float b = read_scalar_f32(beta, dxDesc->data_type);
        auto dstr = ensure_dstream(handle);
        auto& eng = *handle->engine;
        sycl::queue* q = get_sycl_queue(handle);
        const int dev = handle->device_index;

        dnnl::memory::desc y_md, dy_md, dx_md;
        int axis = 1;
        make_softmax_md_and_axis(yDesc, mode, y_md, axis);
        make_softmax_md_and_axis(dyDesc, mode, dy_md, axis);
        make_softmax_md_and_axis(dxDesc, mode, dx_md, axis);

        dnnl::softmax_forward::primitive_desc fwd_hint(eng, dnnl::prop_kind::forward_training, dalgo, dx_md, y_md, axis);
        dnnl::softmax_backward::primitive_desc bwd_pd(eng, dalgo, dx_md, dy_md, y_md, axis, fwd_hint);
        dnnl::softmax_backward bwd_prim(bwd_pd);

        run_with_alpha_beta(dev, eng, *dstr, q, dx_md, dx, a, b, [&](void* target_dx) {
            std::unordered_map<int, dnnl::memory> args;
            args[DNNL_ARG_DST] = wrap_usm(y_md, eng, y);
            args[DNNL_ARG_DIFF_DST] = wrap_usm(dy_md, eng, dy);
            args[DNNL_ARG_DIFF_SRC] = wrap_usm(dx_md, eng, target_dx);
            size_t sp_sz = bwd_pd.scratchpad_desc().get_size();
            ScopedUsm sp;
            if (sp_sz > 0) {
                sp = ScopedUsm(dev, sp_sz, q);
                dnnl::memory::desc sp_md({static_cast<dnnl::memory::dim>(sp_sz)}, dnnl::memory::data_type::u8, dnnl::memory::format_tag::a);
                args[DNNL_ARG_SCRATCHPAD] = wrap_usm(sp_md, eng, sp.ptr);
            }
            auto ev = dnnl::sycl_interop::execute(bwd_prim, *dstr, args);
            if (sp.ptr) ev.wait();
        });
        return CUDNN_STATUS_SUCCESS;
    CUDNN_CATCH("cudnnSoftmaxBackward")
}

// =========================================================================
// Real GPU Execution: Elementwise / Tensor Ops
// =========================================================================

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnAddTensor(
    cudnnHandle_t handle,
    const void* alpha,
    const cudnnTensorDescriptor_t aDesc, const void* A,
    const void* beta,
    const cudnnTensorDescriptor_t cDesc, void* C)
{
    if (!handle || !alpha || !beta || !aDesc || !A || !cDesc || !C) return CUDNN_STATUS_BAD_PARAM;
    CUDNN_TRY
        const float a = read_scalar_f32(alpha, cDesc->data_type);
        const float b = read_scalar_f32(beta, cDesc->data_type);
        auto dstr = ensure_dstream(handle);
        auto& eng = *handle->engine;
        sycl::queue* q = get_sycl_queue(handle);
        const int dev = handle->device_index;

        auto a_md = make_tensor_md(aDesc);
        auto c_md = make_tensor_md(cDesc);

        if (b == 0.0f) {
            auto cp = get_reorder_prim(dev, eng, a_md, c_md);
            std::unordered_map<int, dnnl::memory> args;
            args[DNNL_ARG_SRC] = wrap_usm(a_md, eng, A);
            args[DNNL_ARG_DST] = wrap_usm(c_md, eng, C);
            exec_with_optional_scratch(*cp, eng, *dstr, dev, q, args);
            if (a != 1.0f) scale_tensor_inplace(dev, eng, *dstr, q, c_md, C, a);
            return CUDNN_STATUS_SUCCESS;
        }
        if (b != 1.0f) scale_tensor_inplace(dev, eng, *dstr, q, c_md, C, b);

        ScopedUsm scaled_a;
        const void* a_ptr = A;
        if (a != 1.0f) {
            scaled_a = ScopedUsm(dev, a_md.get_size(), q);
            exec_reorder(dev, eng, *dstr, q, a_md, A, a_md, scaled_a.ptr);
            scale_tensor_inplace(dev, eng, *dstr, q, a_md, scaled_a.ptr, a);
            a_ptr = scaled_a.ptr;
        }
        auto cp = get_binary_prim(dev, eng, dnnl::algorithm::binary_add, c_md, a_md, c_md);
        std::unordered_map<int, dnnl::memory> args;
        auto mc = wrap_usm(c_md, eng, C);
        args[DNNL_ARG_SRC_0] = mc;
        args[DNNL_ARG_SRC_1] = wrap_usm(a_md, eng, a_ptr);
        args[DNNL_ARG_DST] = mc;
        exec_with_optional_scratch(*cp, eng, *dstr, dev, q, args);
        if (scaled_a.ptr) q->wait();
        return CUDNN_STATUS_SUCCESS;
    CUDNN_CATCH("cudnnAddTensor")
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnScaleTensor(
    cudnnHandle_t handle,
    const cudnnTensorDescriptor_t yDesc, void* y,
    const void* alpha)
{
    if (!handle || !yDesc || !y || !alpha) return CUDNN_STATUS_BAD_PARAM;
    CUDNN_TRY
        const float a = read_scalar_f32(alpha, yDesc->data_type);
        auto dstr = ensure_dstream(handle);
        auto& eng = *handle->engine;
        sycl::queue* q = get_sycl_queue(handle);
        auto y_md = make_tensor_md(yDesc);
        scale_tensor_inplace(handle->device_index, eng, *dstr, q, y_md, y, a);
        return CUDNN_STATUS_SUCCESS;
    CUDNN_CATCH("cudnnScaleTensor")
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnSetTensor(
    cudnnHandle_t handle,
    const cudnnTensorDescriptor_t yDesc, void* y,
    const void* valuePtr)
{
    if (!handle || !yDesc || !y || !valuePtr) return CUDNN_STATUS_BAD_PARAM;
    CUDNN_TRY
        sycl::queue* q = get_sycl_queue(handle);
        if (!q) return CUDNN_STATUS_NOT_INITIALIZED;
        const size_t n = static_cast<size_t>(tensor_numel(yDesc));
        if (n == 0) return CUDNN_STATUS_SUCCESS;

        switch (yDesc->data_type) {
            case CUDNN_DATA_FLOAT:
                sycl_fill_typed<float>(q, y, n, *static_cast<const float*>(valuePtr));
                break;
            case CUDNN_DATA_DOUBLE:
                sycl_fill_typed<double>(q, y, n, *static_cast<const double*>(valuePtr));
                break;
            case CUDNN_DATA_HALF:
                sycl_fill_typed<uint16_t>(q, y, n, *static_cast<const uint16_t*>(valuePtr));
                break;
            case CUDNN_DATA_BFLOAT16:
            case CUDNN_DATA_BFLOAT16_STD:
                sycl_fill_typed<uint16_t>(q, y, n, *static_cast<const uint16_t*>(valuePtr));
                break;
            case CUDNN_DATA_INT32:
                sycl_fill_typed<int32_t>(q, y, n, *static_cast<const int32_t*>(valuePtr));
                break;
            case CUDNN_DATA_INT8:
            case CUDNN_DATA_UINT8:
                sycl_fill_typed<uint8_t>(q, y, n, *static_cast<const uint8_t*>(valuePtr));
                break;
            default:
                return CUDNN_STATUS_NOT_SUPPORTED;
        }
        return CUDNN_STATUS_SUCCESS;
    CUDNN_CATCH("cudnnSetTensor")
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnTransformTensor(
    cudnnHandle_t handle,
    const void* alpha,
    const cudnnTensorDescriptor_t xDesc, const void* x,
    const void* beta,
    const cudnnTensorDescriptor_t yDesc, void* y)
{
    if (!handle || !alpha || !beta || !xDesc || !x || !yDesc || !y) return CUDNN_STATUS_BAD_PARAM;
    CUDNN_TRY
        const float a = read_scalar_f32(alpha, yDesc->data_type);
        const float b = read_scalar_f32(beta, yDesc->data_type);
        auto dstr = ensure_dstream(handle);
        auto& eng = *handle->engine;
        sycl::queue* q = get_sycl_queue(handle);
        const int dev = handle->device_index;
        auto x_md = make_tensor_md(xDesc);
        auto y_md = make_tensor_md(yDesc);

        run_with_alpha_beta(dev, eng, *dstr, q, y_md, y, a, b, [&](void* target_y) {
            exec_reorder(dev, eng, *dstr, q, x_md, x, y_md, target_y);
        });
        return CUDNN_STATUS_SUCCESS;
    CUDNN_CATCH("cudnnTransformTensor")
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnCreateOpTensorDescriptor(cudnnOpTensorDescriptor_t* opTensorDesc) {
    if (!opTensorDesc) return CUDNN_STATUS_BAD_PARAM;
    CUDNN_TRY
        *opTensorDesc = new cudnnOpTensorStruct();
        return CUDNN_STATUS_SUCCESS;
    CUDNN_CATCH("cudnnCreateOpTensorDescriptor")
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnDestroyOpTensorDescriptor(cudnnOpTensorDescriptor_t opTensorDesc) {
    if (!opTensorDesc) return CUDNN_STATUS_BAD_PARAM;
    delete opTensorDesc;
    return CUDNN_STATUS_SUCCESS;
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnSetOpTensorDescriptor(
    cudnnOpTensorDescriptor_t opTensorDesc,
    cudnnOpTensorOp_t opTensorOp,
    cudnnDataType_t opTensorCompType,
    cudnnNanPropagation_t opTensorNanOpt)
{
    if (!opTensorDesc) return CUDNN_STATUS_BAD_PARAM;
    opTensorDesc->op = opTensorOp;
    opTensorDesc->comp_type = opTensorCompType;
    opTensorDesc->nan_opt = opTensorNanOpt;
    return CUDNN_STATUS_SUCCESS;
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnGetOpTensorDescriptor(
    const cudnnOpTensorDescriptor_t opTensorDesc,
    cudnnOpTensorOp_t* opTensorOp,
    cudnnDataType_t* opTensorCompType,
    cudnnNanPropagation_t* opTensorNanOpt)
{
    if (!opTensorDesc) return CUDNN_STATUS_BAD_PARAM;
    if (opTensorOp) *opTensorOp = opTensorDesc->op;
    if (opTensorCompType) *opTensorCompType = opTensorDesc->comp_type;
    if (opTensorNanOpt) *opTensorNanOpt = opTensorDesc->nan_opt;
    return CUDNN_STATUS_SUCCESS;
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnOpTensor(
    cudnnHandle_t handle,
    const cudnnOpTensorDescriptor_t opTensorDesc,
    const void* alpha1,
    const cudnnTensorDescriptor_t aDesc, const void* A,
    const void* alpha2,
    const cudnnTensorDescriptor_t bDesc, const void* B,
    const void* beta,
    const cudnnTensorDescriptor_t cDesc, void* C)
{
    if (!handle || !opTensorDesc || !alpha1 || !alpha2 || !beta || !aDesc || !A || !bDesc || !B || !cDesc || !C) {
        return CUDNN_STATUS_BAD_PARAM;
    }
    CUDNN_TRY
        const float a1 = read_scalar_f32(alpha1, opTensorDesc->comp_type);
        const float a2 = read_scalar_f32(alpha2, opTensorDesc->comp_type);
        const float b = read_scalar_f32(beta, opTensorDesc->comp_type);
        auto dstr = ensure_dstream(handle);
        auto& eng = *handle->engine;
        sycl::queue* q = get_sycl_queue(handle);
        const int dev = handle->device_index;

        auto a_md = make_tensor_md(aDesc);
        auto b_md = make_tensor_md(bDesc);
        auto c_md = make_tensor_md(cDesc);

        ScopedUsm sa, sb;
        const void* pa = A;
        const void* pb = B;
        if (a1 != 1.0f) {
            sa = ScopedUsm(dev, a_md.get_size(), q);
            exec_reorder(dev, eng, *dstr, q, a_md, A, a_md, sa.ptr);
            scale_tensor_inplace(dev, eng, *dstr, q, a_md, sa.ptr, a1);
            pa = sa.ptr;
        }
        if (a2 != 1.0f) {
            sb = ScopedUsm(dev, b_md.get_size(), q);
            exec_reorder(dev, eng, *dstr, q, b_md, B, b_md, sb.ptr);
            scale_tensor_inplace(dev, eng, *dstr, q, b_md, sb.ptr, a2);
            pb = sb.ptr;
        }

        if (opTensorDesc->op == CUDNN_OP_TENSOR_SQRT) {
            auto cp = get_eltwise_fwd_prim(dev, eng, dnnl::algorithm::eltwise_sqrt, a_md, 0.0f, 0.0f);
            run_with_alpha_beta(dev, eng, *dstr, q, c_md, C, 1.0f, b, [&](void* dst_p) {
                std::unordered_map<int, dnnl::memory> args;
                args[DNNL_ARG_SRC] = wrap_usm(a_md, eng, pa);
                args[DNNL_ARG_DST] = wrap_usm(c_md, eng, dst_p);
                exec_with_optional_scratch(*cp, eng, *dstr, dev, q, args);
            });
            return CUDNN_STATUS_SUCCESS;
        }

        dnnl::algorithm dalgo;
        switch (opTensorDesc->op) {
            case CUDNN_OP_TENSOR_ADD: dalgo = dnnl::algorithm::binary_add; break;
            case CUDNN_OP_TENSOR_MUL: dalgo = dnnl::algorithm::binary_mul; break;
            case CUDNN_OP_TENSOR_MIN: dalgo = dnnl::algorithm::binary_min; break;
            case CUDNN_OP_TENSOR_MAX: dalgo = dnnl::algorithm::binary_max; break;
            default: return CUDNN_STATUS_NOT_SUPPORTED;
        }

        auto cp = get_binary_prim(dev, eng, dalgo, a_md, b_md, c_md);
        run_with_alpha_beta(dev, eng, *dstr, q, c_md, C, 1.0f, b, [&](void* dst_p) {
            std::unordered_map<int, dnnl::memory> args;
            args[DNNL_ARG_SRC_0] = wrap_usm(a_md, eng, pa);
            args[DNNL_ARG_SRC_1] = wrap_usm(b_md, eng, pb);
            args[DNNL_ARG_DST] = wrap_usm(c_md, eng, dst_p);
            exec_with_optional_scratch(*cp, eng, *dstr, dev, q, args);
        });
        if (sa.ptr || sb.ptr) q->wait();
        return CUDNN_STATUS_SUCCESS;
    CUDNN_CATCH("cudnnOpTensor")
}

// =========================================================================
// Dropout / ReduceTensor / Norm / LRN / Spatial / RNN / TensorTransform Stubs
// =========================================================================

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnCreateDropoutDescriptor(cudnnDropoutDescriptor_t* d) {
    if (!d) return CUDNN_STATUS_BAD_PARAM;
    *d = new cudnnDropoutStruct();
    return CUDNN_STATUS_SUCCESS;
}
CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnDestroyDropoutDescriptor(cudnnDropoutDescriptor_t d) {
    delete d;
    return CUDNN_STATUS_SUCCESS;
}
CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnDropoutGetStatesSize(cudnnHandle_t h, size_t* sizeInBytes) {
    (void)h;
    if (!sizeInBytes) return CUDNN_STATUS_BAD_PARAM;
    *sizeInBytes = 4096;
    return CUDNN_STATUS_SUCCESS;
}
CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnDropoutGetReserveSpaceSize(cudnnTensorDescriptor_t xDesc, size_t* sizeInBytes) {
    if (!xDesc || !sizeInBytes) return CUDNN_STATUS_BAD_PARAM;
    *sizeInBytes = static_cast<size_t>(tensor_numel(xDesc));
    return CUDNN_STATUS_SUCCESS;
}
CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnSetDropoutDescriptor(
    cudnnDropoutDescriptor_t d, cudnnHandle_t h, float dropout, void* states, size_t stateSizeInBytes, unsigned long long seed)
{
    (void)h;
    if (!d) return CUDNN_STATUS_BAD_PARAM;
    d->dropout = dropout; d->states = states; d->state_size = stateSizeInBytes; d->seed = seed;
    return CUDNN_STATUS_SUCCESS;
}
CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnRestoreDropoutDescriptor(
    cudnnDropoutDescriptor_t d, cudnnHandle_t h, float dropout, void* states, size_t stateSizeInBytes, unsigned long long seed)
{
    return cudnnSetDropoutDescriptor(d, h, dropout, states, stateSizeInBytes, seed);
}
CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnGetDropoutDescriptor(
    cudnnDropoutDescriptor_t d, cudnnHandle_t h, float* dropout, void** states, unsigned long long* seed)
{
    (void)h;
    if (!d) return CUDNN_STATUS_BAD_PARAM;
    if (dropout) *dropout = d->dropout;
    if (states) *states = d->states;
    if (seed) *seed = d->seed;
    return CUDNN_STATUS_SUCCESS;
}
CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnDropoutForward(
    cudnnHandle_t h, const cudnnDropoutDescriptor_t d,
    const cudnnTensorDescriptor_t xDesc, const void* x,
    const cudnnTensorDescriptor_t yDesc, void* y,
    void* reserveSpace, size_t reserveSpaceSizeInBytes)
{
    (void)reserveSpace; (void)reserveSpaceSizeInBytes;
    if (d && d->dropout > 0.0f) return CUDNN_STATUS_NOT_SUPPORTED;
    float one = 1.0f, zero = 0.0f;
    return cudnnTransformTensor(h, &one, xDesc, x, &zero, yDesc, y);
}
CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnDropoutBackward(
    cudnnHandle_t h, const cudnnDropoutDescriptor_t d,
    const cudnnTensorDescriptor_t dyDesc, const void* dy,
    const cudnnTensorDescriptor_t dxDesc, void* dx,
    void* reserveSpace, size_t reserveSpaceSizeInBytes)
{
    (void)reserveSpace; (void)reserveSpaceSizeInBytes;
    if (d && d->dropout > 0.0f) return CUDNN_STATUS_NOT_SUPPORTED;
    float one = 1.0f, zero = 0.0f;
    return cudnnTransformTensor(h, &one, dyDesc, dy, &zero, dxDesc, dx);
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnCreateReduceTensorDescriptor(cudnnReduceTensorDescriptor_t* d) {
    if (!d) return CUDNN_STATUS_BAD_PARAM;
    *d = new cudnnReduceTensorStruct();
    return CUDNN_STATUS_SUCCESS;
}
CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnDestroyReduceTensorDescriptor(cudnnReduceTensorDescriptor_t d) {
    delete d;
    return CUDNN_STATUS_SUCCESS;
}
CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnSetReduceTensorDescriptor(
    cudnnReduceTensorDescriptor_t d, int op, cudnnDataType_t compType, cudnnNanPropagation_t nanOpt, int indices, int indicesType)
{
    if (!d) return CUDNN_STATUS_BAD_PARAM;
    d->op = op; d->comp_type = compType; d->nan_opt = nanOpt; d->reduce_indices = indices; d->indices_type = indicesType;
    return CUDNN_STATUS_SUCCESS;
}
CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnGetReduceTensorDescriptor(
    const cudnnReduceTensorDescriptor_t d, int* op, cudnnDataType_t* compType, cudnnNanPropagation_t* nanOpt, int* indices, int* indicesType)
{
    if (!d) return CUDNN_STATUS_BAD_PARAM;
    if (op) *op = d->op;
    if (compType) *compType = d->comp_type;
    if (nanOpt) *nanOpt = d->nan_opt;
    if (indices) *indices = d->reduce_indices;
    if (indicesType) *indicesType = d->indices_type;
    return CUDNN_STATUS_SUCCESS;
}
CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnGetReductionIndicesSize(
    cudnnHandle_t h, const cudnnReduceTensorDescriptor_t d, const cudnnTensorDescriptor_t a, const cudnnTensorDescriptor_t c, size_t* sizeInBytes)
{
    (void)h; (void)d; (void)a; (void)c;
    if (!sizeInBytes) return CUDNN_STATUS_BAD_PARAM;
    *sizeInBytes = 0;
    return CUDNN_STATUS_SUCCESS;
}
CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnGetReductionWorkspaceSize(
    cudnnHandle_t h, const cudnnReduceTensorDescriptor_t d, const cudnnTensorDescriptor_t a, const cudnnTensorDescriptor_t c, size_t* sizeInBytes)
{
    (void)h; (void)d; (void)a; (void)c;
    if (!sizeInBytes) return CUDNN_STATUS_BAD_PARAM;
    *sizeInBytes = 0;
    return CUDNN_STATUS_SUCCESS;
}
CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnReduceTensor(
    cudnnHandle_t h, const cudnnReduceTensorDescriptor_t d,
    void* indices, size_t indicesSize, void* ws, size_t wsSize,
    const void* alpha, const cudnnTensorDescriptor_t aDesc, const void* A,
    const void* beta, const cudnnTensorDescriptor_t cDesc, void* C)
{
    (void)indices; (void)indicesSize; (void)ws; (void)wsSize;
    if (!h || !d || !alpha || !beta || !aDesc || !A || !cDesc || !C) return CUDNN_STATUS_BAD_PARAM;
    CUDNN_TRY
        const float al = read_scalar_f32(alpha, d->comp_type);
        const float be = read_scalar_f32(beta, d->comp_type);
        auto dstr = ensure_dstream(h);
        auto& eng = *h->engine;
        sycl::queue* q = get_sycl_queue(h);
        const int dev = h->device_index;
        auto a_md = make_tensor_md(aDesc);
        auto c_md = make_tensor_md(cDesc);

        /* Map cudnnReduceTensorOp_t to oneDNN reduction algorithm */
        bool use_dnnl = true;
        dnnl::algorithm dalgo = dnnl::algorithm::reduction_sum;
        float p_val = 0.0f;
        switch (d->op) {
            case 0: dalgo = dnnl::algorithm::reduction_sum; break;          /* ADD */
            case 1: dalgo = dnnl::algorithm::reduction_mul; break;          /* MUL */
            case 2: dalgo = dnnl::algorithm::reduction_min; break;          /* MIN */
            case 3: dalgo = dnnl::algorithm::reduction_max; break;          /* MAX */
            case 5: dalgo = dnnl::algorithm::reduction_mean; break;         /* AVG */
            case 6: dalgo = dnnl::algorithm::reduction_norm_lp_sum; p_val = 1.0f; break; /* NORM1 */
            case 7: dalgo = dnnl::algorithm::reduction_norm_lp_sum; p_val = 2.0f; break; /* NORM2 */
            default: use_dnnl = false; break;                               /* AMAX(4), MUL_NO_ZEROS(8) */
        }

        if (use_dnnl && aDesc->data_type != CUDNN_DATA_DOUBLE && cDesc->data_type != CUDNN_DATA_DOUBLE &&
            aDesc->nb_dims == cDesc->nb_dims) {
            try {
                dnnl::reduction::primitive_desc rpd(eng, dalgo, a_md, c_md, p_val, 0.0f);
                dnnl::reduction prim(rpd);
                run_with_alpha_beta(dev, eng, *dstr, q, c_md, C, al, be, [&](void* dst_p) {
                    std::unordered_map<int, dnnl::memory> args;
                    args[DNNL_ARG_SRC] = wrap_usm(a_md, eng, A);
                    args[DNNL_ARG_DST] = wrap_usm(c_md, eng, dst_p);
                    if (rpd.scratchpad_desc().get_size() > 0) {
                        ScopedUsm sc(dev, rpd.scratchpad_desc().get_size(), q);
                        args[DNNL_ARG_SCRATCHPAD] = wrap_usm(rpd.scratchpad_desc(), eng, sc.ptr);
                        prim.execute(*dstr, args);
                        q->wait();
                    } else {
                        prim.execute(*dstr, args);
                    }
                });
                return CUDNN_STATUS_SUCCESS;
            } catch (const std::exception&) {
                /* Fall through to exact host reduction below */
            }
        }

        /* Exact general host reduction (supports AMAX, MUL_NO_ZEROS, FP64, mixed dims) */
        const int nd = aDesc->nb_dims;
        if (nd <= 0 || nd != cDesc->nb_dims) return CUDNN_STATUS_BAD_PARAM;
        auto read_d = [](const void* buf, size_t idx, cudnnDataType_t dt) -> double {
            switch (dt) {
                case CUDNN_DATA_FLOAT: return static_cast<double>(static_cast<const float*>(buf)[idx]);
                case CUDNN_DATA_DOUBLE: return static_cast<const double*>(buf)[idx];
                case CUDNN_DATA_HALF: return static_cast<double>(static_cast<const sycl::half*>(buf)[idx]);
                case CUDNN_DATA_BFLOAT16:
                case CUDNN_DATA_BFLOAT16_STD: {
                    uint32_t fbits = static_cast<uint32_t>(static_cast<const uint16_t*>(buf)[idx]) << 16;
                    float f = 0.f; std::memcpy(&f, &fbits, 4); return static_cast<double>(f);
                }
                default: return 0.0;
            }
        };
        auto write_d = [](void* buf, size_t idx, cudnnDataType_t dt, double v) {
            switch (dt) {
                case CUDNN_DATA_FLOAT: static_cast<float*>(buf)[idx] = static_cast<float>(v); break;
                case CUDNN_DATA_DOUBLE: static_cast<double*>(buf)[idx] = v; break;
                case CUDNN_DATA_HALF: static_cast<sycl::half*>(buf)[idx] = static_cast<sycl::half>(static_cast<float>(v)); break;
                case CUDNN_DATA_BFLOAT16:
                case CUDNN_DATA_BFLOAT16_STD: {
                    float f = static_cast<float>(v); uint32_t fb = 0; std::memcpy(&fb, &f, 4);
                    static_cast<uint16_t*>(buf)[idx] = static_cast<uint16_t>((fb + 0x7FFFu + ((fb >> 16) & 1u)) >> 16);
                    break;
                }
                default: break;
            }
        };
        size_t a_bytes = tensor_span_bytes(aDesc);
        size_t c_bytes = tensor_span_bytes(cDesc);
        std::vector<uint8_t> hA(a_bytes), hC(c_bytes);
        q->memcpy(hA.data(), A, a_bytes);
        if (be != 0.0f) q->memcpy(hC.data(), C, c_bytes);
        q->wait();

        const int64_t a_numel = tensor_numel(aDesc);
        const int64_t c_numel = tensor_numel(cDesc);
        if (c_numel <= 0) return CUDNN_STATUS_SUCCESS;
        const double red_count = static_cast<double>(a_numel) / static_cast<double>(c_numel);

        std::vector<double> acc(static_cast<size_t>(c_numel), 0.0);
        std::vector<bool> init(static_cast<size_t>(c_numel), false);
        for (int64_t idx = 0; idx < a_numel; ++idx) {
            int64_t rem = idx;
            int64_t a_off = 0, c_off = 0, c_lin = 0, c_mul = 1;
            for (int dim = nd - 1; dim >= 0; --dim) {
                int64_t coord = rem % aDesc->dims[dim];
                rem /= aDesc->dims[dim];
                a_off += coord * aDesc->strides[dim];
                int64_t cc = (cDesc->dims[dim] == 1) ? 0 : coord;
                c_off += cc * cDesc->strides[dim];
                c_lin += cc * c_mul;
                c_mul *= cDesc->dims[dim];
            }
            (void)c_off;
            double v = read_d(hA.data(), static_cast<size_t>(a_off), aDesc->data_type);
            size_t ci = static_cast<size_t>(c_lin);
            if (!init[ci]) {
                init[ci] = true;
                switch (d->op) {
                    case 0: acc[ci] = v; break;
                    case 1: acc[ci] = v; break;
                    case 2: acc[ci] = v; break;
                    case 3: acc[ci] = v; break;
                    case 4: acc[ci] = std::abs(v); break;
                    case 5: acc[ci] = v; break;
                    case 6: acc[ci] = std::abs(v); break;
                    case 7: acc[ci] = v * v; break;
                    case 8: acc[ci] = (v != 0.0) ? v : 1.0; break;
                    default: acc[ci] = v; break;
                }
            } else {
                switch (d->op) {
                    case 0: acc[ci] += v; break;
                    case 1: acc[ci] *= v; break;
                    case 2: acc[ci] = std::min(acc[ci], v); break;
                    case 3: acc[ci] = std::max(acc[ci], v); break;
                    case 4: acc[ci] = std::max(acc[ci], std::abs(v)); break;
                    case 5: acc[ci] += v; break;
                    case 6: acc[ci] += std::abs(v); break;
                    case 7: acc[ci] += v * v; break;
                    case 8: if (v != 0.0) acc[ci] *= v; break;
                    default: acc[ci] += v; break;
                }
            }
        }
        for (int64_t ci_s = 0; ci_s < c_numel; ++ci_s) {
            size_t ci = static_cast<size_t>(ci_s);
            double res = acc[ci];
            if (d->op == 5 && red_count > 0.0) res /= red_count;
            if (d->op == 7) res = std::sqrt(res);
            int64_t rem = ci_s, c_off = 0;
            for (int dim = nd - 1; dim >= 0; --dim) {
                int64_t cc = rem % cDesc->dims[dim];
                rem /= cDesc->dims[dim];
                c_off += cc * cDesc->strides[dim];
            }
            double old_c = (be == 0.0f) ? 0.0 : read_d(hC.data(), static_cast<size_t>(c_off), cDesc->data_type);
            write_d(hC.data(), static_cast<size_t>(c_off), cDesc->data_type, static_cast<double>(al) * res + static_cast<double>(be) * old_c);
        }
        q->memcpy(C, hC.data(), c_bytes).wait();
        return CUDNN_STATUS_SUCCESS;
    CUDNN_CATCH("cudnnReduceTensor")
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnDeriveNormTensorDescriptor(
    cudnnTensorDescriptor_t derivedNormScaleBiasDesc,
    cudnnTensorDescriptor_t derivedNormMeanVarDesc,
    const cudnnTensorDescriptor_t xDesc,
    int mode, int groupCnt)
{
    (void)groupCnt;
    cudnnStatus_t st = cudnnDeriveBNTensorDescriptor(derivedNormScaleBiasDesc, xDesc, mode);
    if (st != CUDNN_STATUS_SUCCESS) return st;
    return cudnnDeriveBNTensorDescriptor(derivedNormMeanVarDesc, xDesc, mode);
}
CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnGetBatchNormalizationForwardTrainingExWorkspaceSize(
    cudnnHandle_t h, int mode, int bnOps, const cudnnTensorDescriptor_t xDesc, const cudnnTensorDescriptor_t zDesc,
    const cudnnTensorDescriptor_t yDesc, const cudnnTensorDescriptor_t bnScaleBiasMeanVarDesc,
    const cudnnActivationDescriptor_t activationDesc, size_t* sizeInBytes)
{
    (void)h; (void)mode; (void)bnOps; (void)xDesc; (void)zDesc; (void)yDesc; (void)bnScaleBiasMeanVarDesc; (void)activationDesc;
    if (!sizeInBytes) return CUDNN_STATUS_BAD_PARAM;
    *sizeInBytes = 0;
    return CUDNN_STATUS_SUCCESS;
}
CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnGetBatchNormalizationBackwardExWorkspaceSize(
    cudnnHandle_t h, int mode, int bnOps, const cudnnTensorDescriptor_t xDesc, const cudnnTensorDescriptor_t yDesc,
    const cudnnTensorDescriptor_t dyDesc, const cudnnTensorDescriptor_t dzDesc, const cudnnTensorDescriptor_t dxDesc,
    const cudnnTensorDescriptor_t dBnScaleBiasDesc, const cudnnActivationDescriptor_t activationDesc, size_t* sizeInBytes)
{
    (void)h; (void)mode; (void)bnOps; (void)xDesc; (void)yDesc; (void)dyDesc; (void)dzDesc; (void)dxDesc;
    (void)dBnScaleBiasDesc; (void)activationDesc;
    if (!sizeInBytes) return CUDNN_STATUS_BAD_PARAM;
    *sizeInBytes = 0;
    return CUDNN_STATUS_SUCCESS;
}
CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnGetBatchNormalizationTrainingExReserveSpaceSize(
    cudnnHandle_t h, int mode, int bnOps, const cudnnActivationDescriptor_t activationDesc,
    const cudnnTensorDescriptor_t xDesc, size_t* sizeInBytes)
{
    (void)h; (void)mode; (void)bnOps; (void)activationDesc; (void)xDesc;
    if (!sizeInBytes) return CUDNN_STATUS_BAD_PARAM;
    *sizeInBytes = 0;
    return CUDNN_STATUS_SUCCESS;
}
CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnBatchNormalizationForwardTrainingEx(
    cudnnHandle_t handle, cudnnBatchNormMode_t mode, int bnOps,
    const void* alpha, const void* beta,
    const cudnnTensorDescriptor_t xDesc, const void* xData,
    const cudnnTensorDescriptor_t zDesc, const void* zData,
    const cudnnTensorDescriptor_t yDesc, void* yData,
    const cudnnTensorDescriptor_t bnScaleBiasMeanVarDesc,
    const void* bnScaleData, const void* bnBiasData,
    double exponentialAverageFactor,
    void* resultRunningMeanData, void* resultRunningVarianceData,
    double epsilon, void* resultSaveMean, void* resultSaveInvVariance,
    const cudnnActivationDescriptor_t activationDesc,
    void* workspace, size_t workSpaceSizeInBytes,
    void* reserveSpace, size_t reserveSpaceSizeInBytes)
{
    (void)bnOps; (void)zDesc; (void)zData; (void)activationDesc;
    (void)workspace; (void)workSpaceSizeInBytes; (void)reserveSpace; (void)reserveSpaceSizeInBytes;
    return cudnnBatchNormalizationForwardTraining(
        handle, mode, alpha, beta, xDesc, xData, yDesc, yData,
        bnScaleBiasMeanVarDesc, bnScaleData, bnBiasData,
        exponentialAverageFactor, resultRunningMeanData, resultRunningVarianceData,
        epsilon, resultSaveMean, resultSaveInvVariance);
}
CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnBatchNormalizationBackwardEx(
    cudnnHandle_t handle, cudnnBatchNormMode_t mode, int bnOps,
    const void* alphaDataDiff, const void* betaDataDiff,
    const void* alphaParamDiff, const void* betaParamDiff,
    const cudnnTensorDescriptor_t xDesc, const void* xData,
    const cudnnTensorDescriptor_t yDesc, const void* yData,
    const cudnnTensorDescriptor_t dyDesc, const void* dyData,
    const cudnnTensorDescriptor_t dzDesc, void* dzData,
    const cudnnTensorDescriptor_t dxDesc, void* dxData,
    const cudnnTensorDescriptor_t dBnScaleBiasDesc,
    const void* bnScaleData, const void* bnBiasData,
    void* dBnScaleData, void* dBnBiasData,
    double epsilon, const void* savedMean, const void* savedInvVariance,
    const cudnnActivationDescriptor_t activationDesc,
    void* workSpace, size_t workSpaceSizeInBytes,
    void* reserveSpace, size_t reserveSpaceSizeInBytes)
{
    (void)bnOps; (void)yDesc; (void)yData; (void)dzDesc; (void)dzData; (void)bnBiasData;
    (void)activationDesc; (void)workSpace; (void)workSpaceSizeInBytes; (void)reserveSpace; (void)reserveSpaceSizeInBytes;
    return cudnnBatchNormalizationBackward(
        handle, mode, alphaDataDiff, betaDataDiff, alphaParamDiff, betaParamDiff,
        xDesc, xData, dyDesc, dyData, dxDesc, dxData,
        dBnScaleBiasDesc, bnScaleData, dBnScaleData, dBnBiasData,
        epsilon, savedMean, savedInvVariance);
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnCreateLRNDescriptor(cudnnLRNDescriptor_t* d) {
    if (!d) return CUDNN_STATUS_BAD_PARAM;
    *d = new cudnnLRNStruct();
    return CUDNN_STATUS_SUCCESS;
}
CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnDestroyLRNDescriptor(cudnnLRNDescriptor_t d) {
    delete d;
    return CUDNN_STATUS_SUCCESS;
}
CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnSetLRNDescriptor(cudnnLRNDescriptor_t d, unsigned lrnN, double lrnAlpha, double lrnBeta, double lrnK) {
    if (!d) return CUDNN_STATUS_BAD_PARAM;
    d->lrnN = lrnN; d->lrnAlpha = lrnAlpha; d->lrnBeta = lrnBeta; d->lrnK = lrnK;
    return CUDNN_STATUS_SUCCESS;
}
CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnGetLRNDescriptor(cudnnLRNDescriptor_t d, unsigned* lrnN, double* lrnAlpha, double* lrnBeta, double* lrnK) {
    if (!d) return CUDNN_STATUS_BAD_PARAM;
    if (lrnN) *lrnN = d->lrnN;
    if (lrnAlpha) *lrnAlpha = d->lrnAlpha;
    if (lrnBeta) *lrnBeta = d->lrnBeta;
    if (lrnK) *lrnK = d->lrnK;
    return CUDNN_STATUS_SUCCESS;
}
CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnLRNCrossChannelForward(
    cudnnHandle_t handle, cudnnLRNDescriptor_t normDesc, int lrnMode,
    const void* alpha, const cudnnTensorDescriptor_t xDesc, const void* x,
    const void* beta, const cudnnTensorDescriptor_t yDesc, void* y)
{
    (void)lrnMode;
    if (!handle || !normDesc || !alpha || !beta || !xDesc || !x || !yDesc || !y) return CUDNN_STATUS_BAD_PARAM;
    CUDNN_TRY
        const float al = read_scalar_f32(alpha, xDesc->data_type);
        const float be = read_scalar_f32(beta, yDesc->data_type);
        auto dstr = ensure_dstream(handle);
        auto& eng = *handle->engine;
        sycl::queue* q = get_sycl_queue(handle);
        const int dev = handle->device_index;
        auto x_md = make_tensor_md(xDesc);
        auto y_md = make_tensor_md(yDesc);
        dnnl::lrn_forward::primitive_desc pd(
            eng, dnnl::prop_kind::forward_inference, dnnl::algorithm::lrn_across_channels,
            x_md, y_md, static_cast<dnnl::memory::dim>(normDesc->lrnN),
            static_cast<float>(normDesc->lrnAlpha), static_cast<float>(normDesc->lrnBeta),
            static_cast<float>(normDesc->lrnK));
        dnnl::lrn_forward prim(pd);
        run_with_alpha_beta(dev, eng, *dstr, q, y_md, y, al, be, [&](void* dst_p) {
            prim.execute(*dstr, {{DNNL_ARG_SRC, wrap_usm(x_md, eng, x)},
                                 {DNNL_ARG_DST, wrap_usm(y_md, eng, dst_p)}});
        });
        return CUDNN_STATUS_SUCCESS;
    CUDNN_CATCH("cudnnLRNCrossChannelForward")
}
CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnLRNCrossChannelBackward(
    cudnnHandle_t handle, cudnnLRNDescriptor_t normDesc, int lrnMode,
    const void* alpha, const cudnnTensorDescriptor_t yDesc, const void* y,
    const cudnnTensorDescriptor_t dyDesc, const void* dy,
    const cudnnTensorDescriptor_t xDesc, const void* x,
    const void* beta, const cudnnTensorDescriptor_t dxDesc, void* dx)
{
    (void)lrnMode; (void)yDesc; (void)y;
    if (!handle || !normDesc || !alpha || !beta || !dyDesc || !dy || !xDesc || !x || !dxDesc || !dx) return CUDNN_STATUS_BAD_PARAM;
    CUDNN_TRY
        const float al = read_scalar_f32(alpha, xDesc->data_type);
        const float be = read_scalar_f32(beta, dxDesc->data_type);
        auto dstr = ensure_dstream(handle);
        auto& eng = *handle->engine;
        sycl::queue* q = get_sycl_queue(handle);
        const int dev = handle->device_index;
        auto x_md = make_tensor_md(xDesc);
        auto dy_md = make_tensor_md(dyDesc);
        auto dx_md = make_tensor_md(dxDesc);
        dnnl::lrn_forward::primitive_desc fwd_pd(
            eng, dnnl::prop_kind::forward_training, dnnl::algorithm::lrn_across_channels,
            x_md, dy_md, static_cast<dnnl::memory::dim>(normDesc->lrnN),
            static_cast<float>(normDesc->lrnAlpha), static_cast<float>(normDesc->lrnBeta),
            static_cast<float>(normDesc->lrnK));
        dnnl::lrn_backward::primitive_desc bwd_pd(
            eng, dnnl::algorithm::lrn_across_channels,
            dx_md, dy_md, x_md, static_cast<dnnl::memory::dim>(normDesc->lrnN),
            static_cast<float>(normDesc->lrnAlpha), static_cast<float>(normDesc->lrnBeta),
            static_cast<float>(normDesc->lrnK), fwd_pd);
        dnnl::lrn_backward prim(bwd_pd);
        run_with_alpha_beta(dev, eng, *dstr, q, dx_md, dx, al, be, [&](void* dst_p) {
            prim.execute(*dstr, {{DNNL_ARG_SRC, wrap_usm(x_md, eng, x)},
                                 {DNNL_ARG_DIFF_DST, wrap_usm(dy_md, eng, dy)},
                                 {DNNL_ARG_DIFF_SRC, wrap_usm(dx_md, eng, dst_p)}});
        });
        return CUDNN_STATUS_SUCCESS;
    CUDNN_CATCH("cudnnLRNCrossChannelBackward")
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnNormalizationForwardInference(
    cudnnHandle_t, int, int, int, const void*, const void*, const cudnnTensorDescriptor_t, const void*,
    const cudnnTensorDescriptor_t, const void*, const cudnnTensorDescriptor_t, void*,
    const cudnnTensorDescriptor_t, const void*, const void*,
    const cudnnTensorDescriptor_t, const void*, const void*,
    const cudnnActivationDescriptor_t, double, int)
{ return CUDNN_STATUS_NOT_SUPPORTED; }
CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnNormalizationForwardTraining(
    cudnnHandle_t, int, int, int, const void*, const void*, const cudnnTensorDescriptor_t, const void*,
    const cudnnTensorDescriptor_t, const void*, const cudnnTensorDescriptor_t, void*,
    const cudnnTensorDescriptor_t, const void*, const void*,
    double, const cudnnTensorDescriptor_t, void*, void*, double, void*, void*,
    const cudnnActivationDescriptor_t, void*, size_t, void*, size_t, int)
{ return CUDNN_STATUS_NOT_SUPPORTED; }
CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnNormalizationBackward(
    cudnnHandle_t, int, int, int, const void*, const void*, const void*, const void*,
    const cudnnTensorDescriptor_t, const void*, const cudnnTensorDescriptor_t, const void*,
    const cudnnTensorDescriptor_t, const void*, const cudnnTensorDescriptor_t, void*,
    const cudnnTensorDescriptor_t, void*, const cudnnTensorDescriptor_t, const void*, const void*, void*, void*,
    double, const cudnnTensorDescriptor_t, const void*, const void*,
    const cudnnActivationDescriptor_t, void*, size_t, void*, size_t, int)
{ return CUDNN_STATUS_NOT_SUPPORTED; }

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnCreateSpatialTransformerDescriptor(cudnnSpatialTransformerDescriptor_t* d) {
    if (!d) return CUDNN_STATUS_BAD_PARAM;
    *d = new cudnnSpatialTransformerStruct();
    return CUDNN_STATUS_SUCCESS;
}
CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnDestroySpatialTransformerDescriptor(cudnnSpatialTransformerDescriptor_t d) {
    delete d;
    return CUDNN_STATUS_SUCCESS;
}
CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnSetSpatialTransformerNdDescriptor(
    cudnnSpatialTransformerDescriptor_t d, int samplerType, cudnnDataType_t dataType, int nbDims, const int dimA[])
{
    if (!d || nbDims < 0 || nbDims > CUDNN_DIM_MAX) return CUDNN_STATUS_BAD_PARAM;
    d->sampler_type = samplerType; d->data_type = dataType; d->nb_dims = nbDims;
    if (dimA) for (int i = 0; i < nbDims; ++i) d->dims[i] = dimA[i];
    return CUDNN_STATUS_SUCCESS;
}
CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnSpatialTfGridGeneratorForward(
    cudnnHandle_t, const cudnnSpatialTransformerDescriptor_t, const void*, void*)
{ return CUDNN_STATUS_NOT_SUPPORTED; }
CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnSpatialTfGridGeneratorBackward(
    cudnnHandle_t, const cudnnSpatialTransformerDescriptor_t, const void*, void*)
{ return CUDNN_STATUS_NOT_SUPPORTED; }
CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnSpatialTfSamplerForward(
    cudnnHandle_t, cudnnSpatialTransformerDescriptor_t, const void*, const cudnnTensorDescriptor_t, const void*,
    const void*, const void*, cudnnTensorDescriptor_t, void*)
{ return CUDNN_STATUS_NOT_SUPPORTED; }
CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnSpatialTfSamplerBackward(
    cudnnHandle_t, cudnnSpatialTransformerDescriptor_t, const void*, const cudnnTensorDescriptor_t, const void*,
    const void*, const cudnnTensorDescriptor_t, void*, const void*, const cudnnTensorDescriptor_t, const void*,
    const void*, void*)
{ return CUDNN_STATUS_NOT_SUPPORTED; }

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnCreateRNNDescriptor(cudnnRNNDescriptor_t* d) {
    if (!d) return CUDNN_STATUS_BAD_PARAM;
    *d = new cudnnRNNStruct();
    return CUDNN_STATUS_SUCCESS;
}
CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnDestroyRNNDescriptor(cudnnRNNDescriptor_t d) {
    delete d;
    return CUDNN_STATUS_SUCCESS;
}
CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnSetRNNDescriptor_v8(
    cudnnRNNDescriptor_t d, int algo, int cellMode, int biasMode, int dirMode, int inputMode,
    cudnnDataType_t dataType, cudnnDataType_t mathPrec, cudnnMathType_t mathType,
    int32_t inputSize, int32_t hiddenSize, int32_t projSize, int32_t numLayers,
    cudnnDropoutDescriptor_t dropoutDesc, uint32_t auxFlags)
{
    (void)dropoutDesc;
    if (!d) return CUDNN_STATUS_BAD_PARAM;
    d->algo = algo; d->cell_mode = cellMode; d->bias_mode = biasMode; d->dir_mode = dirMode;
    d->input_mode = inputMode; d->data_type = dataType; d->math_prec = mathPrec; d->math_type = mathType;
    d->input_size = inputSize; d->hidden_size = hiddenSize; d->proj_size = projSize;
    d->num_layers = numLayers; d->aux_flags = auxFlags;
    return CUDNN_STATUS_SUCCESS;
}
static int rnn_num_gates(int cell_mode) {
    switch (cell_mode) {
        case 2: return 4; /* LSTM */
        case 3: return 3; /* GRU */
        default: return 1; /* RNN_RELU / RNN_TANH */
    }
}

static bool rnn_has_input_bias(int bias_mode) { return bias_mode == 1 || bias_mode == 2; }
static bool rnn_has_rec_bias(int bias_mode)   { return bias_mode == 2 || bias_mode == 3; }

static size_t rnn_compute_layout(const cudnnRNNStruct* d, int target_layer, int target_lin,
                                 size_t* out_w_off, int* out_w_r, int* out_w_c,
                                 size_t* out_b_off, int* out_b_len)
{
    const int num_dirs = (d->dir_mode == 1) ? 2 : 1;
    const int layers = std::max(1, d->num_layers);
    const int gates = rnn_num_gates(d->cell_mode);
    const int H = std::max(0, d->hidden_size);
    const int P = (d->cell_mode == 2 && d->proj_size > 0 && d->proj_size < H) ? d->proj_size : H;
    const size_t esz = std::max<size_t>(1, dtype_size(d->data_type));
    const bool skip_input = (d->input_mode == 1);
    size_t off = 0;

    for (int pl = 0; pl < layers * num_dirs; ++pl) {
        const int layer_idx = pl / num_dirs;
        const int in_sz = (layer_idx == 0) ? d->input_size : (num_dirs * P);
        const int n_mat = 2 * gates + ((P < H) ? 1 : 0);
        for (int lid = 0; lid < n_mat; ++lid) {
            int rows = 0, cols = 0;
            if (lid < gates) {
                rows = H; cols = (skip_input && layer_idx == 0) ? 0 : in_sz;
            } else if (lid < 2 * gates) {
                rows = H; cols = P;
            } else {
                rows = P; cols = H;
            }
            if (pl == target_layer && lid == target_lin) {
                if (out_w_off) *out_w_off = off;
                if (out_w_r) *out_w_r = rows;
                if (out_w_c) *out_w_c = cols;
            }
            off += static_cast<size_t>(rows) * static_cast<size_t>(cols) * esz;
        }
        for (int lid = 0; lid < 2 * gates; ++lid) {
            bool has_b = (lid < gates) ? rnn_has_input_bias(d->bias_mode) : rnn_has_rec_bias(d->bias_mode);
            int blen = has_b ? H : 0;
            if (pl == target_layer && lid == target_lin) {
                if (out_b_off) *out_b_off = off;
                if (out_b_len) *out_b_len = blen;
            }
            off += static_cast<size_t>(blen) * esz;
        }
    }
    return off;
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnGetRNNWeightSpaceSize(cudnnHandle_t, cudnnRNNDescriptor_t d, size_t* sizeInBytes) {
    if (!d || !sizeInBytes) return CUDNN_STATUS_BAD_PARAM;
    *sizeInBytes = rnn_compute_layout(d, -1, -1, nullptr, nullptr, nullptr, nullptr, nullptr);
    return CUDNN_STATUS_SUCCESS;
}
CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnGetRNNTempSpaceSizes(
    cudnnHandle_t, cudnnRNNDescriptor_t d, int fMode, cudnnRNNDataDescriptor_t xDesc, size_t* workSpaceSize, size_t* reserveSpaceSize)
{
    if (!d || !xDesc) return CUDNN_STATUS_BAD_PARAM;
    const int num_dirs = (d->dir_mode == 1) ? 2 : 1;
    const int layers = std::max(1, d->num_layers);
    const int gates = rnn_num_gates(d->cell_mode);
    const size_t esz = std::max<size_t>(1, dtype_size(d->data_type));
    const size_t T = static_cast<size_t>(std::max(1, xDesc->max_seq_length));
    const size_t N = static_cast<size_t>(std::max(1, xDesc->batch_size));
    const size_t H = static_cast<size_t>(std::max(1, d->hidden_size));
    if (workSpaceSize) *workSpaceSize = T * N * H * static_cast<size_t>(num_dirs) * static_cast<size_t>(gates) * esz;
    if (reserveSpaceSize) {
        *reserveSpaceSize = (fMode == 1) /* TRAINING */
            ? T * N * H * static_cast<size_t>(layers * num_dirs * (gates + 2)) * esz
            : 0;
    }
    return CUDNN_STATUS_SUCCESS;
}
CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnGetRNNWeightParams(
    cudnnHandle_t handle, cudnnRNNDescriptor_t d, int32_t pseudoLayer,
    size_t weightSpaceSize, const void* weightSpace, int32_t linLayerID,
    cudnnTensorDescriptor_t mDesc, void** mAddr,
    cudnnTensorDescriptor_t bDesc, void** bAddr)
{
    (void)handle;
    if (!d) return CUDNN_STATUS_BAD_PARAM;
    const int num_dirs = (d->dir_mode == 1) ? 2 : 1;
    const int layers = std::max(1, d->num_layers);
    const int gates = rnn_num_gates(d->cell_mode);
    const int H = std::max(0, d->hidden_size);
    const int P = (d->cell_mode == 2 && d->proj_size > 0 && d->proj_size < H) ? d->proj_size : H;
    const int n_mat = 2 * gates + ((P < H) ? 1 : 0);
    if (pseudoLayer < 0 || pseudoLayer >= layers * num_dirs || linLayerID < 0 || linLayerID >= n_mat) {
        return CUDNN_STATUS_BAD_PARAM;
    }
    size_t w_off = 0, b_off = 0;
    int w_r = 0, w_c = 0, b_len = 0;
    size_t total = rnn_compute_layout(d, pseudoLayer, linLayerID, &w_off, &w_r, &w_c, &b_off, &b_len);
    if (weightSpace && weightSpaceSize < total) return CUDNN_STATUS_BAD_PARAM;

    if (mDesc) {
        int dims[3] = {1, w_r, w_c};
        int strides[3] = {std::max(1, w_r * w_c), std::max(1, w_c), 1};
        cudnnSetTensorNdDescriptor(mDesc, d->data_type, 3, dims, strides);
    }
    if (mAddr) {
        *mAddr = (weightSpace && w_r > 0 && w_c > 0)
            ? const_cast<void*>(static_cast<const void*>(static_cast<const uint8_t*>(weightSpace) + w_off))
            : nullptr;
    }
    if (bDesc) {
        int dims[3] = {1, b_len, 1};
        int strides[3] = {std::max(1, b_len), 1, 1};
        cudnnSetTensorNdDescriptor(bDesc, d->data_type, 3, dims, strides);
    }
    if (bAddr) {
        *bAddr = (weightSpace && b_len > 0)
            ? const_cast<void*>(static_cast<const void*>(static_cast<const uint8_t*>(weightSpace) + b_off))
            : nullptr;
    }
    return CUDNN_STATUS_SUCCESS;
}
CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnRNNForward(
    cudnnHandle_t, cudnnRNNDescriptor_t, int, const int32_t[],
    cudnnRNNDataDescriptor_t, const void*, cudnnRNNDataDescriptor_t, void*,
    cudnnTensorDescriptor_t, const void*, void*, cudnnTensorDescriptor_t, const void*, void*,
    size_t, const void*, size_t, void*, size_t, void*)
{ return CUDNN_STATUS_NOT_SUPPORTED; }
CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnRNNBackwardData_v8(
    cudnnHandle_t, cudnnRNNDescriptor_t, const int32_t[],
    cudnnRNNDataDescriptor_t, const void*, const void*, cudnnRNNDataDescriptor_t, void*,
    cudnnTensorDescriptor_t, const void*, const void*, void*,
    cudnnTensorDescriptor_t, const void*, const void*, void*,
    size_t, const void*, size_t, void*, size_t, void*)
{ return CUDNN_STATUS_NOT_SUPPORTED; }
CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnRNNBackwardWeights_v8(
    cudnnHandle_t, cudnnRNNDescriptor_t, int, const int32_t[],
    cudnnRNNDataDescriptor_t, const void*, cudnnTensorDescriptor_t, const void*,
    cudnnRNNDataDescriptor_t, const void*, size_t, void*, size_t, void*, size_t, void*)
{ return CUDNN_STATUS_NOT_SUPPORTED; }
CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnCreateRNNDataDescriptor(cudnnRNNDataDescriptor_t* d) {
    if (!d) return CUDNN_STATUS_BAD_PARAM;
    *d = new cudnnRNNDataStruct();
    return CUDNN_STATUS_SUCCESS;
}
CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnDestroyRNNDataDescriptor(cudnnRNNDataDescriptor_t d) {
    delete d;
    return CUDNN_STATUS_SUCCESS;
}
CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnSetRNNDataDescriptor(
    cudnnRNNDataDescriptor_t d, cudnnDataType_t dataType, int layout, int maxSeqLength, int batchSize,
    int vectorSize, const int seqLengthArray[], void* paddingFill)
{
    (void)seqLengthArray; (void)paddingFill;
    if (!d) return CUDNN_STATUS_BAD_PARAM;
    d->data_type = dataType; d->layout = layout; d->max_seq_length = maxSeqLength;
    d->batch_size = batchSize; d->vector_size = vectorSize;
    return CUDNN_STATUS_SUCCESS;
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnCreateTensorTransformDescriptor(cudnnTensorTransformDescriptor_t* d) {
    if (!d) return CUDNN_STATUS_BAD_PARAM;
    *d = new cudnnTensorTransformStruct();
    return CUDNN_STATUS_SUCCESS;
}
CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnDestroyTensorTransformDescriptor(cudnnTensorTransformDescriptor_t d) {
    delete d;
    return CUDNN_STATUS_SUCCESS;
}
CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnSetTensorTransformDescriptor(
    cudnnTensorTransformDescriptor_t d, uint32_t nbDims, int destFormat,
    const int32_t padBeforeA[], const int32_t padAfterA[], const uint32_t foldA[], int direction)
{
    if (!d || nbDims > CUDNN_DIM_MAX) return CUDNN_STATUS_BAD_PARAM;
    d->nb_dims = nbDims; d->dest_format = destFormat; d->direction = direction;
    for (uint32_t i = 0; i < nbDims; ++i) {
        d->pad_before[i] = padBeforeA ? padBeforeA[i] : 0;
        d->pad_after[i] = padAfterA ? padAfterA[i] : 0;
        d->fold[i] = foldA ? foldA[i] : 1;
    }
    return CUDNN_STATUS_SUCCESS;
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnCreateFusedOpsConstParamPack(cudnnFusedOpsConstParamPack_t* p, int) {
    if (!p) return CUDNN_STATUS_BAD_PARAM;
    *p = new cudnnFusedOpsConstParamStruct();
    return CUDNN_STATUS_SUCCESS;
}
CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnDestroyFusedOpsConstParamPack(cudnnFusedOpsConstParamPack_t p) {
    delete p;
    return CUDNN_STATUS_SUCCESS;
}
CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnSetFusedOpsConstParamPackAttribute(cudnnFusedOpsConstParamPack_t, int, const void*) {
    return CUDNN_STATUS_SUCCESS;
}
CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnCreateFusedOpsVariantParamPack(cudnnFusedOpsVariantParamPack_t* p, int) {
    if (!p) return CUDNN_STATUS_BAD_PARAM;
    *p = new cudnnFusedOpsVariantParamStruct();
    return CUDNN_STATUS_SUCCESS;
}
CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnDestroyFusedOpsVariantParamPack(cudnnFusedOpsVariantParamPack_t p) {
    delete p;
    return CUDNN_STATUS_SUCCESS;
}
CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnSetFusedOpsVariantParamPackAttribute(cudnnFusedOpsVariantParamPack_t, int, void*) {
    return CUDNN_STATUS_SUCCESS;
}
CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnCreateFusedOpsPlan(cudnnFusedOpsPlan_t* p, int) {
    if (!p) return CUDNN_STATUS_BAD_PARAM;
    *p = new cudnnFusedOpsPlanStruct();
    return CUDNN_STATUS_SUCCESS;
}
CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnDestroyFusedOpsPlan(cudnnFusedOpsPlan_t p) {
    delete p;
    return CUDNN_STATUS_SUCCESS;
}
CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnMakeFusedOpsPlan(cudnnHandle_t, cudnnFusedOpsPlan_t, const cudnnFusedOpsConstParamPack_t, size_t* ws) {
    if (ws) *ws = 0;
    return CUDNN_STATUS_NOT_SUPPORTED;
}
CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnFusedOpsExecute(cudnnHandle_t, const cudnnFusedOpsPlan_t, cudnnFusedOpsVariantParamPack_t) {
    return CUDNN_STATUS_NOT_SUPPORTED;
}

// =========================================================================
// cuDNN 8/9 Backend Graph API Stubs
// =========================================================================

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnBackendCreateDescriptor(
    cudnnBackendDescriptorType_t descriptorType,
    cudnnBackendDescriptor_t* descriptor)
{
    if (!descriptor) return CUDNN_STATUS_BAD_PARAM;
    CUDNN_TRY
        auto* d = new cudnnBackendDescriptorStruct();
        d->type = descriptorType;
        *descriptor = d;
        return CUDNN_STATUS_SUCCESS;
    CUDNN_CATCH("cudnnBackendCreateDescriptor")
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnBackendDestroyDescriptor(cudnnBackendDescriptor_t descriptor) {
    if (!descriptor) return CUDNN_STATUS_BAD_PARAM;
    delete descriptor;
    return CUDNN_STATUS_SUCCESS;
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnBackendInitialize(cudnnBackendDescriptor_t descriptor) {
    if (!descriptor) return CUDNN_STATUS_BAD_PARAM;
    descriptor->finalized = false;
    return CUDNN_STATUS_SUCCESS;
}

static size_t backend_attr_elem_size(cudnnBackendAttributeType_t t) {
    /* Exact NVIDIA cuDNN 8/9 cudnnBackendAttributeType_t sizes */
    switch (static_cast<int>(t)) {
        case 0:  return 8; /* CUDNN_TYPE_HANDLE */
        case 1:  return 4; /* CUDNN_TYPE_DATA_TYPE */
        case 2:  return 1; /* CUDNN_TYPE_BOOLEAN */
        case 3:  return 8; /* CUDNN_TYPE_INT64 */
        case 4:  return 4; /* CUDNN_TYPE_FLOAT */
        case 5:  return 8; /* CUDNN_TYPE_DOUBLE */
        case 6:  return 8; /* CUDNN_TYPE_VOID_PTR */
        case 7:  return 4; /* CUDNN_TYPE_CONVOLUTION_MODE */
        case 8:  return 4; /* CUDNN_TYPE_HEUR_MODE */
        case 9:  return 4; /* CUDNN_TYPE_KNOB_TYPE */
        case 10: return 4; /* CUDNN_TYPE_NAN_PROPOGATION */
        case 11: return 4; /* CUDNN_TYPE_NUMERICAL_NOTE */
        case 12: return 4; /* CUDNN_TYPE_LAYOUT_TYPE */
        case 13: return 4; /* CUDNN_TYPE_ATTRIB_NAME */
        case 14: return 4; /* CUDNN_TYPE_POINTWISE_MODE */
        case 15: return 8; /* CUDNN_TYPE_BACKEND_DESCRIPTOR */
        case 16: return 4; /* CUDNN_TYPE_GENSTATS_MODE */
        case 17: return 4; /* CUDNN_TYPE_BN_FINALIZE_STATS_MODE */
        case 18: return 4; /* CUDNN_TYPE_REDUCTION_OPERATOR_TYPE */
        case 19: return 4; /* CUDNN_TYPE_BEHAVIOR_NOTE */
        case 20: return 4; /* CUDNN_TYPE_TENSOR_REORDERING_MODE */
        case 21: return 4; /* CUDNN_TYPE_RESAMPLE_MODE */
        case 22: return 4; /* CUDNN_TYPE_PADDING_MODE */
        case 23: return 4; /* CUDNN_TYPE_INT32 */
        case 24: return 1; /* CUDNN_TYPE_CHAR */
        default: return 8;
    }
}

static std::shared_ptr<cudnnBackendDescriptorStruct> backend_clone_deep(const cudnnBackendDescriptorStruct* src) {
    if (!src) return nullptr;
    auto copy = std::make_shared<cudnnBackendDescriptorStruct>();
    copy->type = src->type;
    copy->finalized = src->finalized;
    copy->attrs = src->attrs;
    copy->desc_refs = src->desc_refs;
    return copy;
}

static bool backend_read_i64_vec(const cudnnBackendDescriptorStruct* d, int attr, std::vector<int64_t>& out) {
    out.clear();
    if (!d) return false;
    auto it = d->attrs.find(attr);
    if (it == d->attrs.end() || it->second.empty()) return false;
    size_t n = it->second.size() / sizeof(int64_t);
    out.resize(n);
    std::memcpy(out.data(), it->second.data(), n * sizeof(int64_t));
    return true;
}

static bool backend_read_i32(const cudnnBackendDescriptorStruct* d, int attr, int32_t& out) {
    if (!d) return false;
    auto it = d->attrs.find(attr);
    if (it == d->attrs.end() || it->second.size() < 4) return false;
    std::memcpy(&out, it->second.data(), 4);
    return true;
}

static bool backend_read_i64(const cudnnBackendDescriptorStruct* d, int attr, int64_t& out) {
    if (!d) return false;
    auto it = d->attrs.find(attr);
    if (it == d->attrs.end() || it->second.size() < 8) return false;
    std::memcpy(&out, it->second.data(), 8);
    return true;
}

static float backend_read_scalar_f32(const cudnnBackendDescriptorStruct* d, int attr, float def_val) {
    if (!d) return def_val;
    auto it = d->attrs.find(attr);
    if (it == d->attrs.end()) return def_val;
    if (it->second.size() == 4) {
        float v = def_val; std::memcpy(&v, it->second.data(), 4); return v;
    }
    if (it->second.size() == 8) {
        double v = def_val; std::memcpy(&v, it->second.data(), 8); return static_cast<float>(v);
    }
    return def_val;
}

static std::shared_ptr<cudnnBackendDescriptorStruct> backend_get_desc_ref(const cudnnBackendDescriptorStruct* d, int attr) {
    if (!d) return nullptr;
    auto it = d->desc_refs.find(attr);
    if (it != d->desc_refs.end() && !it->second.empty()) return it->second[0];
    return nullptr;
}

static bool backend_to_legacy_tensor(const cudnnBackendDescriptorStruct* td, cudnnTensorStruct& out, int64_t* out_uid) {
    if (!td) return false;
    int32_t dt = CUDNN_DATA_FLOAT;
    backend_read_i32(td, 901 /* CUDNN_ATTR_TENSOR_DATA_TYPE */, dt);
    std::vector<int64_t> dims, strides;
    if (!backend_read_i64_vec(td, 902 /* CUDNN_ATTR_TENSOR_DIMENSIONS */, dims)) return false;
    if (!backend_read_i64_vec(td, 903 /* CUDNN_ATTR_TENSOR_STRIDES */, strides)) return false;
    if (dims.empty() || dims.size() != strides.size() || dims.size() > CUDNN_DIM_MAX) return false;
    int64_t uid = 0;
    backend_read_i64(td, 906 /* CUDNN_ATTR_TENSOR_UNIQUE_ID */, uid);
    if (out_uid) *out_uid = uid;
    out = cudnnTensorStruct{};
    out.data_type = dt;
    out.nb_dims = static_cast<int>(dims.size());
    for (size_t i = 0; i < dims.size(); ++i) {
        out.dims[i] = static_cast<int>(dims[i]);
        out.strides[i] = static_cast<int>(strides[i]);
    }
    /* Infer format NCHW vs NHWC for 4D */
    if (out.nb_dims == 4 && out.dims[1] > 1 && out.strides[1] == 1 && out.strides[3] >= out.dims[1]) {
        out.format = CUDNN_TENSOR_NHWC;
    } else {
        out.format = CUDNN_TENSOR_NCHW;
    }
    return true;
}

static bool backend_to_legacy_filter(const cudnnBackendDescriptorStruct* wd, cudnnFilterStruct& out, int64_t* out_uid) {
    cudnnTensorStruct ts{};
    if (!backend_to_legacy_tensor(wd, ts, out_uid)) return false;
    out = cudnnFilterStruct{};
    out.data_type = ts.data_type;
    out.nb_dims = ts.nb_dims;
    out.format = ts.format;
    for (int i = 0; i < ts.nb_dims; ++i) out.dims[i] = ts.dims[i];
    return true;
}

static bool backend_to_legacy_conv(const cudnnBackendDescriptorStruct* cd, const cudnnTensorStruct& x, const cudnnFilterStruct& w, cudnnConvolutionStruct& out) {
    if (!cd) return false;
    out = cudnnConvolutionStruct{};
    int32_t comp_type = CUDNN_DATA_FLOAT;
    int32_t conv_mode = CUDNN_CROSS_CORRELATION;
    backend_read_i32(cd, 100 /* COMP_TYPE */, comp_type);
    backend_read_i32(cd, 101 /* CONV_MODE */, conv_mode);
    std::vector<int64_t> dil, str, pre_pad, post_pad;
    backend_read_i64_vec(cd, 102 /* DILATIONS */, dil);
    backend_read_i64_vec(cd, 103 /* FILTER_STRIDES */, str);
    backend_read_i64_vec(cd, 104 /* POST_PADDINGS */, post_pad);
    backend_read_i64_vec(cd, 105 /* PRE_PADDINGS */, pre_pad);
    if (str.empty() || str.size() > 3) return false;
    if (!pre_pad.empty() && !post_pad.empty() && pre_pad != post_pad) return false;
    out.array_length = static_cast<int>(str.size());
    out.compute_type = comp_type;
    out.mode = conv_mode;
    for (size_t i = 0; i < str.size(); ++i) {
        out.pad[i] = (i < pre_pad.size()) ? static_cast<int>(pre_pad[i]) : 0;
        out.stride[i] = static_cast<int>(str[i]);
        out.dilation[i] = (i < dil.size()) ? static_cast<int>(dil[i]) : 1;
    }
    if (x.nb_dims >= 3 && w.nb_dims >= 3 && w.dims[1] > 0 && x.dims[1] % w.dims[1] == 0) {
        out.group_count = std::max(1, x.dims[1] / w.dims[1]);
    } else {
        out.group_count = 1;
    }
    return true;
}

static bool backend_is_supported_type(int type) {
    switch (type) {
        case 1:  /* CONVOLUTION */
        case 2:  /* ENGINE */
        case 3:  /* ENGINECFG */
        case 4:  /* ENGINEHEUR */
        case 5:  /* EXECUTION_PLAN */
        case 10: /* OPERATION_CONVOLUTION_FORWARD */
        case 11: /* OPERATION_CONVOLUTION_BACKWARD_FILTER */
        case 12: /* OPERATION_CONVOLUTION_BACKWARD_DATA */
        case 15: /* OPERATIONGRAPH */
        case 16: /* VARIANT_PACK */
        case 17: /* TENSOR */
            return true;
        default:
            return false;
    }
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnBackendSetAttribute(
    cudnnBackendDescriptor_t descriptor,
    cudnnBackendAttributeName_t attributeName,
    cudnnBackendAttributeType_t attributeType,
    int64_t elementCount,
    const void* arrayOfElements)
{
    if (!descriptor || (elementCount > 0 && !arrayOfElements)) return CUDNN_STATUS_BAD_PARAM;
    CUDNN_TRY
        if (elementCount > 0 && elementCount <= (1 << 16)) {
            const size_t elem_sz = backend_attr_elem_size(attributeType);
            const size_t bytes = static_cast<size_t>(elementCount) * elem_sz;
            auto& buf = descriptor->attrs[attributeName];
            buf.resize(bytes);
            std::memcpy(buf.data(), arrayOfElements, bytes);
            if (static_cast<int>(attributeType) == 15 /* CUDNN_TYPE_BACKEND_DESCRIPTOR */) {
                auto& refs = descriptor->desc_refs[attributeName];
                refs.clear();
                refs.reserve(static_cast<size_t>(elementCount));
                const auto* ptrs = static_cast<const cudnnBackendDescriptor_t*>(arrayOfElements);
                for (int64_t i = 0; i < elementCount; ++i) {
                    refs.push_back(backend_clone_deep(ptrs[i]));
                }
            }
        }
        return CUDNN_STATUS_SUCCESS;
    CUDNN_CATCH("cudnnBackendSetAttribute")
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnBackendGetAttribute(
    const cudnnBackendDescriptor_t descriptor,
    cudnnBackendAttributeName_t attributeName,
    cudnnBackendAttributeType_t attributeType,
    int64_t requestedElementCount,
    int64_t* elementCount,
    void* arrayOfElements)
{
    if (!descriptor) return CUDNN_STATUS_BAD_PARAM;
    CUDNN_TRY
        /* Dynamic/computed cuDNN 9 Backend attributes */
        if (descriptor->type == 15 /* OPERATIONGRAPH */ && attributeName == 802 /* ENGINE_GLOBAL_COUNT */) {
            if (elementCount) *elementCount = 1;
            if (arrayOfElements && requestedElementCount > 0) {
                int64_t one = 1; std::memcpy(arrayOfElements, &one, sizeof(one));
            }
            return CUDNN_STATUS_SUCCESS;
        }
        if (descriptor->type == 4 /* ENGINEHEUR */ && attributeName == 202 /* ENGINEHEUR_RESULTS */) {
            if (elementCount) *elementCount = 1;
            if (arrayOfElements && requestedElementCount > 0) {
                auto* out_arr = static_cast<cudnnBackendDescriptor_t*>(arrayOfElements);
                cudnnBackendDescriptor_t cfg = out_arr[0];
                if (!cfg) return CUDNN_STATUS_BAD_PARAM;
                auto eng = std::make_shared<cudnnBackendDescriptorStruct>();
                eng->type = 2; /* ENGINE */
                eng->finalized = true;
                int64_t idx0 = 0;
                eng->attrs[1301 /* ENGINE_GLOBAL_INDEX */].assign(reinterpret_cast<const uint8_t*>(&idx0), reinterpret_cast<const uint8_t*>(&idx0) + 8);
                auto op_graph = backend_get_desc_ref(descriptor, 201 /* ENGINEHEUR_OPERATION_GRAPH */);
                if (op_graph) eng->desc_refs[1300 /* ENGINE_OPERATION_GRAPH */] = {op_graph};

                cfg->type = 3; /* ENGINECFG */
                cfg->finalized = true;
                cfg->attrs.clear();
                cfg->desc_refs.clear();
                cudnnBackendDescriptor_t raw_eng = eng.get();
                cfg->attrs[300 /* ENGINECFG_ENGINE */].assign(reinterpret_cast<const uint8_t*>(&raw_eng), reinterpret_cast<const uint8_t*>(&raw_eng) + 8);
                cfg->desc_refs[300 /* ENGINECFG_ENGINE */] = {eng};
            }
            return CUDNN_STATUS_SUCCESS;
        }
        if (descriptor->type == 3 /* ENGINECFG */ && attributeName == 303 /* WORKSPACE_SIZE */) {
            if (elementCount) *elementCount = 1;
            if (arrayOfElements && requestedElementCount > 0) {
                int64_t zero = 0; std::memcpy(arrayOfElements, &zero, sizeof(zero));
            }
            return CUDNN_STATUS_SUCCESS;
        }
        if (descriptor->type == 3 /* ENGINECFG */ && attributeName == 300 /* ENGINE */) {
            auto eng = backend_get_desc_ref(descriptor, 300);
            if (!eng) {
                if (elementCount) *elementCount = 0;
                return CUDNN_STATUS_BAD_PARAM;
            }
            if (elementCount) *elementCount = 1;
            if (arrayOfElements && requestedElementCount > 0) {
                auto* out_arr = static_cast<cudnnBackendDescriptor_t*>(arrayOfElements);
                cudnnBackendDescriptor_t dst = out_arr[0];
                if (dst) {
                    dst->type = eng->type;
                    dst->finalized = eng->finalized;
                    dst->attrs = eng->attrs;
                    dst->desc_refs = eng->desc_refs;
                }
            }
            return CUDNN_STATUS_SUCCESS;
        }
        if (descriptor->type == 3 /* ENGINECFG */ && attributeName == 302 /* KNOB_CHOICES */) {
            if (elementCount) *elementCount = 0;
            return CUDNN_STATUS_SUCCESS;
        }
        if (descriptor->type == 2 /* ENGINE */ &&
            (attributeName == 1302 /* KNOB_INFO */ || attributeName == 1303 /* NUMERICAL_NOTE */ ||
             attributeName == 1304 /* LAYOUT_INFO */ || attributeName == 1305 /* BEHAVIOR_NOTE */)) {
            if (elementCount) *elementCount = 0;
            return CUDNN_STATUS_SUCCESS;
        }
        if (descriptor->type == 2 /* ENGINE */ && attributeName == 1301 /* GLOBAL_INDEX */) {
            if (elementCount) *elementCount = 1;
            if (arrayOfElements && requestedElementCount > 0) {
                int64_t idx = 0; backend_read_i64(descriptor, 1301, idx);
                std::memcpy(arrayOfElements, &idx, sizeof(idx));
            }
            return CUDNN_STATUS_SUCCESS;
        }
        if (descriptor->type == 5 /* EXECUTION_PLAN */ && attributeName == 402 /* WORKSPACE_SIZE */) {
            if (elementCount) *elementCount = 1;
            if (arrayOfElements && requestedElementCount > 0) {
                int64_t zero = 0; std::memcpy(arrayOfElements, &zero, sizeof(zero));
            }
            return CUDNN_STATUS_SUCCESS;
        }
        if (descriptor->type == 5 /* EXECUTION_PLAN */ &&
            (attributeName == 403 /* COMPUTED_INTERMEDIATE_UIDS */ || attributeName == 404 /* RUN_ONLY_INTERMEDIATE_UIDS */)) {
            if (elementCount) *elementCount = 0;
            return CUDNN_STATUS_SUCCESS;
        }

        auto it = descriptor->attrs.find(attributeName);
        if (it == descriptor->attrs.end()) {
            if (elementCount) *elementCount = 0;
            return CUDNN_STATUS_NOT_SUPPORTED;
        }
        const size_t elem_sz = backend_attr_elem_size(attributeType);
        const int64_t stored = static_cast<int64_t>(it->second.size() / elem_sz);
        if (elementCount) *elementCount = stored;
        if (arrayOfElements && requestedElementCount > 0) {
            const size_t copy_bytes = static_cast<size_t>(std::min(requestedElementCount, stored)) * elem_sz;
            std::memcpy(arrayOfElements, it->second.data(), copy_bytes);
        }
        return CUDNN_STATUS_SUCCESS;
    CUDNN_CATCH("cudnnBackendGetAttribute")
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnBackendFinalize(cudnnBackendDescriptor_t descriptor) {
    if (!descriptor) return CUDNN_STATUS_BAD_PARAM;
    if (!backend_is_supported_type(descriptor->type)) {
        return CUDNN_STATUS_NOT_SUPPORTED;
    }
    if (descriptor->type == 15 /* OPERATIONGRAPH */) {
        auto it = descriptor->desc_refs.find(801 /* OPS */);
        if (it == descriptor->desc_refs.end() || it->second.empty()) {
            return CUDNN_STATUS_BAD_PARAM;
        }
        for (const auto& op : it->second) {
            if (!op || (op->type != 10 && op->type != 11 && op->type != 12)) {
                return CUDNN_STATUS_NOT_SUPPORTED;
            }
        }
    }
    if (descriptor->type == 10 || descriptor->type == 11 || descriptor->type == 12) {
        /* Reject asymmetric padding cleanly during finalize */
        auto cd = backend_get_desc_ref(descriptor,
            (descriptor->type == 10) ? 702 : (descriptor->type == 12) ? 708 : 714);
        if (cd) {
            std::vector<int64_t> pre_p, post_p;
            if (backend_read_i64_vec(cd.get(), 105, pre_p) && backend_read_i64_vec(cd.get(), 104, post_p)) {
                if (!pre_p.empty() && !post_p.empty() && pre_p != post_p) {
                    return CUDNN_STATUS_NOT_SUPPORTED;
                }
            }
        }
    }
    descriptor->finalized = true;
    return CUDNN_STATUS_SUCCESS;
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnBackendExecute(
    cudnnHandle_t handle,
    cudnnBackendDescriptor_t executionPlan,
    cudnnBackendDescriptor_t variantPack)
{
    if (!handle || !executionPlan || !variantPack) return CUDNN_STATUS_BAD_PARAM;
    CUDNN_TRY
        auto cfg = backend_get_desc_ref(executionPlan, 401 /* ENGINE_CONFIG */);
        auto eng = cfg ? backend_get_desc_ref(cfg.get(), 300 /* ENGINE */) : nullptr;
        auto op_graph = eng ? backend_get_desc_ref(eng.get(), 1300 /* OPERATION_GRAPH */) : nullptr;
        if (!op_graph) return CUDNN_STATUS_BAD_PARAM;
        auto ops_it = op_graph->desc_refs.find(801 /* OPS */);
        if (ops_it == op_graph->desc_refs.end() || ops_it->second.empty()) return CUDNN_STATUS_BAD_PARAM;

        std::vector<int64_t> uids;
        if (!backend_read_i64_vec(variantPack, 1000 /* UNIQUE_IDS */, uids)) return CUDNN_STATUS_BAD_PARAM;
        auto ptr_it = variantPack->attrs.find(1001 /* DATA_POINTERS */);
        if (ptr_it == variantPack->attrs.end() || ptr_it->second.size() < uids.size() * sizeof(void*)) {
            return CUDNN_STATUS_BAD_PARAM;
        }
        std::vector<void*> ptrs(uids.size(), nullptr);
        std::memcpy(ptrs.data(), ptr_it->second.data(), uids.size() * sizeof(void*));
        std::unordered_map<int64_t, void*> uid_map;
        for (size_t i = 0; i < uids.size(); ++i) uid_map[uids[i]] = ptrs[i];

        void* ws = nullptr;
        auto ws_it = variantPack->attrs.find(1003 /* WORKSPACE */);
        if (ws_it != variantPack->attrs.end() && ws_it->second.size() >= sizeof(void*)) {
            std::memcpy(&ws, ws_it->second.data(), sizeof(void*));
        }

        for (const auto& op : ops_it->second) {
            if (!op) return CUDNN_STATUS_BAD_PARAM;
            if (op->type == 10 /* OPERATION_CONVOLUTION_FORWARD */) {
                cudnnTensorStruct xDesc{}, yDesc{};
                cudnnFilterStruct wDesc{};
                int64_t xUid = 0, wUid = 0, yUid = 0;
                if (!backend_to_legacy_tensor(backend_get_desc_ref(op.get(), 704 /* X */).get(), xDesc, &xUid) ||
                    !backend_to_legacy_filter(backend_get_desc_ref(op.get(), 703 /* W */).get(), wDesc, &wUid) ||
                    !backend_to_legacy_tensor(backend_get_desc_ref(op.get(), 705 /* Y */).get(), yDesc, &yUid)) {
                    return CUDNN_STATUS_BAD_PARAM;
                }
                cudnnConvolutionStruct convDesc{};
                if (!backend_to_legacy_conv(backend_get_desc_ref(op.get(), 702 /* CONV_DESC */).get(), xDesc, wDesc, convDesc)) {
                    return CUDNN_STATUS_NOT_SUPPORTED;
                }
                float alpha = backend_read_scalar_f32(op.get(), 700 /* ALPHA */, 1.0f);
                float beta = backend_read_scalar_f32(op.get(), 701 /* BETA */, 0.0f);
                void* xPtr = uid_map[xUid];
                void* wPtr = uid_map[wUid];
                void* yPtr = uid_map[yUid];
                if (!xPtr || !wPtr || !yPtr) return CUDNN_STATUS_BAD_PARAM;
                cudnnStatus_t st = cudnnConvolutionForward(
                    handle, &alpha, &xDesc, xPtr, &wDesc, wPtr, &convDesc,
                    CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM, ws, 0, &beta, &yDesc, yPtr);
                if (st != CUDNN_STATUS_SUCCESS) return st;
            } else if (op->type == 12 /* OPERATION_CONVOLUTION_BACKWARD_DATA */) {
                cudnnTensorStruct dxDesc{}, dyDesc{};
                cudnnFilterStruct wDesc{};
                int64_t wUid = 0, dxUid = 0, dyUid = 0;
                if (!backend_to_legacy_filter(backend_get_desc_ref(op.get(), 709 /* W */).get(), wDesc, &wUid) ||
                    !backend_to_legacy_tensor(backend_get_desc_ref(op.get(), 710 /* DX */).get(), dxDesc, &dxUid) ||
                    !backend_to_legacy_tensor(backend_get_desc_ref(op.get(), 711 /* DY */).get(), dyDesc, &dyUid)) {
                    return CUDNN_STATUS_BAD_PARAM;
                }
                cudnnConvolutionStruct convDesc{};
                if (!backend_to_legacy_conv(backend_get_desc_ref(op.get(), 708 /* CONV_DESC */).get(), dxDesc, wDesc, convDesc)) {
                    return CUDNN_STATUS_NOT_SUPPORTED;
                }
                float alpha = backend_read_scalar_f32(op.get(), 706, 1.0f);
                float beta = backend_read_scalar_f32(op.get(), 707, 0.0f);
                void* wPtr = uid_map[wUid];
                void* dxPtr = uid_map[dxUid];
                void* dyPtr = uid_map[dyUid];
                if (!wPtr || !dxPtr || !dyPtr) return CUDNN_STATUS_BAD_PARAM;
                cudnnStatus_t st = cudnnConvolutionBackwardData(
                    handle, &alpha, &wDesc, wPtr, &dyDesc, dyPtr, &convDesc,
                    0, ws, 0, &beta, &dxDesc, dxPtr);
                if (st != CUDNN_STATUS_SUCCESS) return st;
            } else if (op->type == 11 /* OPERATION_CONVOLUTION_BACKWARD_FILTER */) {
                cudnnTensorStruct xDesc{}, dyDesc{};
                cudnnFilterStruct dwDesc{};
                int64_t dwUid = 0, xUid = 0, dyUid = 0;
                if (!backend_to_legacy_filter(backend_get_desc_ref(op.get(), 715 /* DW */).get(), dwDesc, &dwUid) ||
                    !backend_to_legacy_tensor(backend_get_desc_ref(op.get(), 716 /* X */).get(), xDesc, &xUid) ||
                    !backend_to_legacy_tensor(backend_get_desc_ref(op.get(), 717 /* DY */).get(), dyDesc, &dyUid)) {
                    return CUDNN_STATUS_BAD_PARAM;
                }
                cudnnConvolutionStruct convDesc{};
                if (!backend_to_legacy_conv(backend_get_desc_ref(op.get(), 714 /* CONV_DESC */).get(), xDesc, dwDesc, convDesc)) {
                    return CUDNN_STATUS_NOT_SUPPORTED;
                }
                float alpha = backend_read_scalar_f32(op.get(), 712, 1.0f);
                float beta = backend_read_scalar_f32(op.get(), 713, 0.0f);
                void* xPtr = uid_map[xUid];
                void* dyPtr = uid_map[dyUid];
                void* dwPtr = uid_map[dwUid];
                if (!xPtr || !dyPtr || !dwPtr) return CUDNN_STATUS_BAD_PARAM;
                cudnnStatus_t st = cudnnConvolutionBackwardFilter(
                    handle, &alpha, &xDesc, xPtr, &dyDesc, dyPtr, &convDesc,
                    0, ws, 0, &beta, &dwDesc, dwPtr);
                if (st != CUDNN_STATUS_SUCCESS) return st;
            } else {
                return CUDNN_STATUS_NOT_SUPPORTED;
            }
        }
        return CUDNN_STATUS_SUCCESS;
    CUDNN_CATCH("cudnnBackendExecute")
}

// =========================================================================
// CTC Loss (Descriptors, Workspace, Exact Graves 2006 Forward-Backward)
// =========================================================================

static double log_add_exp(double a, double b) {
    const double neg_inf = -std::numeric_limits<double>::infinity();
    if (a == neg_inf) return b;
    if (b == neg_inf) return a;
    if (a < b) std::swap(a, b);
    return a + std::log1p(std::exp(b - a));
}

static void fetch_any_ptr(sycl::queue* q, const void* src, void* dst, size_t bytes) {
    if (!src || !dst || bytes == 0) return;
    a770_ptr_info_t info{};
    if (q && a770_query_pointer(src, &info) == 0 && info.kind == A770_MEM_DEVICE) {
        q->memcpy(dst, src, bytes).wait();
    } else {
        std::memcpy(dst, src, bytes);
    }
}

static void store_any_ptr(sycl::queue* q, void* dst, const void* src, size_t bytes) {
    if (!src || !dst || bytes == 0) return;
    a770_ptr_info_t info{};
    if (q && a770_query_pointer(dst, &info) == 0 && info.kind == A770_MEM_DEVICE) {
        q->memcpy(dst, src, bytes).wait();
    } else {
        std::memcpy(dst, src, bytes);
    }
}

static double ctc_read_elem(const void* buf, size_t idx, cudnnDataType_t dt) {
    switch (dt) {
        case CUDNN_DATA_FLOAT: return static_cast<double>(static_cast<const float*>(buf)[idx]);
        case CUDNN_DATA_DOUBLE: return static_cast<const double*>(buf)[idx];
        case CUDNN_DATA_HALF: return static_cast<double>(static_cast<const sycl::half*>(buf)[idx]);
        case CUDNN_DATA_BFLOAT16:
        case CUDNN_DATA_BFLOAT16_STD: {
            uint32_t fb = static_cast<uint32_t>(static_cast<const uint16_t*>(buf)[idx]) << 16;
            float f = 0.f; std::memcpy(&f, &fb, 4); return static_cast<double>(f);
        }
        default: return 0.0;
    }
}

static void ctc_write_elem(void* buf, size_t idx, cudnnDataType_t dt, double val) {
    switch (dt) {
        case CUDNN_DATA_FLOAT: static_cast<float*>(buf)[idx] = static_cast<float>(val); break;
        case CUDNN_DATA_DOUBLE: static_cast<double*>(buf)[idx] = val; break;
        case CUDNN_DATA_HALF: static_cast<sycl::half*>(buf)[idx] = static_cast<sycl::half>(static_cast<float>(val)); break;
        case CUDNN_DATA_BFLOAT16:
        case CUDNN_DATA_BFLOAT16_STD: {
            float f = static_cast<float>(val); uint32_t fb = 0; std::memcpy(&fb, &f, 4);
            static_cast<uint16_t*>(buf)[idx] = static_cast<uint16_t>((fb + 0x7FFFu + ((fb >> 16) & 1u)) >> 16);
            break;
        }
        default: break;
    }
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnCreateCTCLossDescriptor(cudnnCTCLossDescriptor_t* ctcLossDesc) {
    if (!ctcLossDesc) return CUDNN_STATUS_BAD_PARAM;
    CUDNN_TRY
        *ctcLossDesc = new cudnnCTCLossStruct();
        return CUDNN_STATUS_SUCCESS;
    CUDNN_CATCH("cudnnCreateCTCLossDescriptor")
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnDestroyCTCLossDescriptor(cudnnCTCLossDescriptor_t ctcLossDesc) {
    if (!ctcLossDesc) return CUDNN_STATUS_BAD_PARAM;
    delete ctcLossDesc;
    return CUDNN_STATUS_SUCCESS;
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnSetCTCLossDescriptor(
    cudnnCTCLossDescriptor_t ctcLossDesc, cudnnDataType_t compType)
{
    if (!ctcLossDesc) return CUDNN_STATUS_BAD_PARAM;
    ctcLossDesc->comp_type = compType;
    return CUDNN_STATUS_SUCCESS;
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnSetCTCLossDescriptorEx(
    cudnnCTCLossDescriptor_t ctcLossDesc, cudnnDataType_t compType,
    int normMode, cudnnNanPropagation_t gradMode)
{
    if (!ctcLossDesc) return CUDNN_STATUS_BAD_PARAM;
    ctcLossDesc->comp_type = compType;
    ctcLossDesc->norm_mode = normMode;
    ctcLossDesc->grad_mode = gradMode;
    return CUDNN_STATUS_SUCCESS;
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnSetCTCLossDescriptor_v9(
    cudnnCTCLossDescriptor_t ctcLossDesc, cudnnDataType_t compType,
    int normMode, cudnnNanPropagation_t gradMode, int maxLabelLength)
{
    if (!ctcLossDesc) return CUDNN_STATUS_BAD_PARAM;
    ctcLossDesc->comp_type = compType;
    ctcLossDesc->norm_mode = normMode;
    ctcLossDesc->grad_mode = gradMode;
    ctcLossDesc->max_label_length = maxLabelLength;
    return CUDNN_STATUS_SUCCESS;
}

static size_t ctc_workspace_bytes(const cudnnTensorDescriptor_t probsDesc) {
    if (!probsDesc || probsDesc->nb_dims < 3) return 0;
    const size_t T = static_cast<size_t>(std::max(1, probsDesc->dims[0]));
    const size_t N = static_cast<size_t>(std::max(1, probsDesc->dims[1]));
    const size_t A = static_cast<size_t>(std::max(1, probsDesc->dims[2]));
    return (T * N * A + 2 * T * (2 * A + 1)) * sizeof(double);
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnGetCTCLossWorkspaceSize(
    cudnnHandle_t handle,
    const cudnnTensorDescriptor_t probsDesc,
    const cudnnTensorDescriptor_t gradientsDesc,
    const int* labels, const int* labelLengths, const int* inputLengths,
    int algo, const cudnnCTCLossDescriptor_t ctcLossDesc,
    size_t* sizeInBytes)
{
    (void)handle; (void)gradientsDesc; (void)labels; (void)labelLengths;
    (void)inputLengths; (void)algo; (void)ctcLossDesc;
    if (!probsDesc || !sizeInBytes) return CUDNN_STATUS_BAD_PARAM;
    *sizeInBytes = ctc_workspace_bytes(probsDesc);
    return CUDNN_STATUS_SUCCESS;
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnGetCTCLossWorkspaceSize_v8(
    cudnnHandle_t handle, int algo,
    const cudnnCTCLossDescriptor_t ctcLossDesc,
    const cudnnTensorDescriptor_t probsDesc,
    const cudnnTensorDescriptor_t gradientsDesc,
    size_t* sizeInBytes)
{
    (void)handle; (void)algo; (void)ctcLossDesc; (void)gradientsDesc;
    if (!probsDesc || !sizeInBytes) return CUDNN_STATUS_BAD_PARAM;
    *sizeInBytes = ctc_workspace_bytes(probsDesc);
    return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t run_ctc_loss_impl(
    cudnnHandle_t handle,
    const cudnnCTCLossDescriptor_t ctcLossDesc,
    const cudnnTensorDescriptor_t probsDesc, const void* probs,
    const int* labels, const int* labelLengths, const int* inputLengths,
    void* costs,
    const cudnnTensorDescriptor_t gradientsDesc, void* gradients)
{
    if (!handle || !ctcLossDesc || !probsDesc || !probs || !labels || !labelLengths || !inputLengths || !costs) {
        return CUDNN_STATUS_BAD_PARAM;
    }
    if (probsDesc->nb_dims < 3) return CUDNN_STATUS_BAD_PARAM;
    const int maxT = probsDesc->dims[0];
    const int N = probsDesc->dims[1];
    const int A = probsDesc->dims[2];
    if (maxT <= 0 || N <= 0 || A <= 0) return CUDNN_STATUS_BAD_PARAM;

    sycl::queue* q = get_sycl_queue(handle);
    const size_t probs_bytes = tensor_span_bytes(probsDesc);
    std::vector<uint8_t> hProbs(probs_bytes);
    fetch_any_ptr(q, probs, hProbs.data(), probs_bytes);

    std::vector<int> hInputLens(static_cast<size_t>(N));
    std::vector<int> hLabelLens(static_cast<size_t>(N));
    fetch_any_ptr(q, inputLengths, hInputLens.data(), static_cast<size_t>(N) * sizeof(int));
    fetch_any_ptr(q, labelLengths, hLabelLens.data(), static_cast<size_t>(N) * sizeof(int));

    size_t total_labels = 0;
    for (int n = 0; n < N; ++n) total_labels += static_cast<size_t>(std::max(0, hLabelLens[n]));
    std::vector<int> hLabels(total_labels);
    if (total_labels > 0) fetch_any_ptr(q, labels, hLabels.data(), total_labels * sizeof(int));

    const size_t cost_esz = std::max<size_t>(1, dtype_size(probsDesc->data_type));
    std::vector<uint8_t> hCosts(static_cast<size_t>(N) * cost_esz, 0);
    const bool need_grad = (gradients != nullptr && gradientsDesc != nullptr);
    const size_t grad_bytes = need_grad ? tensor_span_bytes(gradientsDesc) : 0;
    std::vector<uint8_t> hGrads(grad_bytes, 0);

    const bool use_softmax = (ctcLossDesc->norm_mode == 1);
    const double neg_inf = -std::numeric_limits<double>::infinity();
    const int blank = 0;
    const int sT = probsDesc->strides[0], sN = probsDesc->strides[1], sA = probsDesc->strides[2];

    size_t label_off = 0;
    for (int n = 0; n < N; ++n) {
        const int T = std::min(maxT, std::max(0, hInputLens[n]));
        const int L = std::max(0, hLabelLens[n]);
        const int* y = hLabels.data() + label_off;
        label_off += static_cast<size_t>(L);

        int repeats = 0;
        for (int i = 1; i < L; ++i) {
            if (y[i] == y[i - 1]) ++repeats;
        }
        if (T <= 0 || L + repeats > T) {
            ctc_write_elem(hCosts.data(), static_cast<size_t>(n), probsDesc->data_type,
                           std::numeric_limits<double>::infinity());
            continue;
        }

        /* Compute log-probabilities (log_p[t*A + a]) */
        std::vector<double> log_p(static_cast<size_t>(T) * A, neg_inf);
        std::vector<double> prob_v(static_cast<size_t>(T) * A, 0.0);
        for (int t = 0; t < T; ++t) {
            if (use_softmax) {
                double m = neg_inf;
                for (int a = 0; a < A; ++a) {
                    double v = ctc_read_elem(hProbs.data(), static_cast<size_t>(t * sT + n * sN + a * sA), probsDesc->data_type);
                    m = std::max(m, v);
                }
                double sum_e = 0.0;
                for (int a = 0; a < A; ++a) {
                    double v = ctc_read_elem(hProbs.data(), static_cast<size_t>(t * sT + n * sN + a * sA), probsDesc->data_type);
                    double e = std::exp(v - m);
                    prob_v[static_cast<size_t>(t) * A + a] = e;
                    sum_e += e;
                }
                double lse = m + std::log(sum_e);
                for (int a = 0; a < A; ++a) {
                    double v = ctc_read_elem(hProbs.data(), static_cast<size_t>(t * sT + n * sN + a * sA), probsDesc->data_type);
                    log_p[static_cast<size_t>(t) * A + a] = v - lse;
                    prob_v[static_cast<size_t>(t) * A + a] /= sum_e;
                }
            } else {
                for (int a = 0; a < A; ++a) {
                    double p = ctc_read_elem(hProbs.data(), static_cast<size_t>(t * sT + n * sN + a * sA), probsDesc->data_type);
                    prob_v[static_cast<size_t>(t) * A + a] = p;
                    log_p[static_cast<size_t>(t) * A + a] = (p > 0.0) ? std::log(p) : neg_inf;
                }
            }
        }

        /* Extended label sequence with blanks: S = 2*L + 1 */
        const int S = 2 * L + 1;
        std::vector<int> ext(static_cast<size_t>(S), blank);
        for (int i = 0; i < L; ++i) ext[static_cast<size_t>(2 * i + 1)] = y[i];

        /* Forward alpha (log space) */
        std::vector<double> alpha(static_cast<size_t>(T) * S, neg_inf);
        alpha[0] = log_p[ext[0]];
        if (S > 1) alpha[1] = log_p[ext[1]];
        for (int t = 1; t < T; ++t) {
            for (int s = 0; s < S; ++s) {
                double a = alpha[static_cast<size_t>(t - 1) * S + s];
                if (s > 0) a = log_add_exp(a, alpha[static_cast<size_t>(t - 1) * S + s - 1]);
                if (s > 1 && ext[s] != blank && ext[s] != ext[s - 2]) {
                    a = log_add_exp(a, alpha[static_cast<size_t>(t - 1) * S + s - 2]);
                }
                alpha[static_cast<size_t>(t) * S + s] = a + log_p[static_cast<size_t>(t) * A + ext[s]];
            }
        }
        double log_lik = alpha[static_cast<size_t>(T - 1) * S + S - 1];
        if (S > 1) log_lik = log_add_exp(log_lik, alpha[static_cast<size_t>(T - 1) * S + S - 2]);
        ctc_write_elem(hCosts.data(), static_cast<size_t>(n), probsDesc->data_type, -log_lik);

        if (need_grad && std::isfinite(log_lik)) {
            /* Backward beta (log space) */
            std::vector<double> beta(static_cast<size_t>(T) * S, neg_inf);
            beta[static_cast<size_t>(T - 1) * S + S - 1] = 0.0;
            if (S > 1) beta[static_cast<size_t>(T - 1) * S + S - 2] = 0.0;
            for (int t = T - 2; t >= 0; --t) {
                for (int s = 0; s < S; ++s) {
                    double b = beta[static_cast<size_t>(t + 1) * S + s] + log_p[static_cast<size_t>(t + 1) * A + ext[s]];
                    if (s + 1 < S) {
                        b = log_add_exp(b, beta[static_cast<size_t>(t + 1) * S + s + 1] + log_p[static_cast<size_t>(t + 1) * A + ext[s + 1]]);
                    }
                    if (s + 2 < S && ext[s + 2] != blank && ext[s + 2] != ext[s]) {
                        b = log_add_exp(b, beta[static_cast<size_t>(t + 1) * S + s + 2] + log_p[static_cast<size_t>(t + 1) * A + ext[s + 2]]);
                    }
                    beta[static_cast<size_t>(t) * S + s] = b;
                }
            }
            const int gT = gradientsDesc->strides[0], gN = gradientsDesc->strides[1], gA = gradientsDesc->strides[2];
            for (int t = 0; t < T; ++t) {
                std::vector<double> log_ab_sum(static_cast<size_t>(A), neg_inf);
                for (int s = 0; s < S; ++s) {
                    double ab = alpha[static_cast<size_t>(t) * S + s] + beta[static_cast<size_t>(t) * S + s];
                    log_ab_sum[static_cast<size_t>(ext[s])] = log_add_exp(log_ab_sum[static_cast<size_t>(ext[s])], ab);
                }
                for (int a = 0; a < A; ++a) {
                    double p = prob_v[static_cast<size_t>(t) * A + a];
                    double post = (log_ab_sum[a] == neg_inf) ? 0.0 : std::exp(log_ab_sum[a] - log_lik);
                    double g = use_softmax ? (p - post) : ((p > 0.0) ? (-post / p) : 0.0);
                    ctc_write_elem(hGrads.data(), static_cast<size_t>(t * gT + n * gN + a * gA), gradientsDesc->data_type, g);
                }
            }
        }
    }

    store_any_ptr(q, costs, hCosts.data(), hCosts.size());
    if (need_grad) store_any_ptr(q, gradients, hGrads.data(), hGrads.size());
    return CUDNN_STATUS_SUCCESS;
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnCTCLoss(
    cudnnHandle_t handle,
    const cudnnTensorDescriptor_t probsDesc, const void* probs,
    const int* hostLabels, const int* hostLabelLengths, const int* hostInputLengths,
    void* costs,
    const cudnnTensorDescriptor_t gradientsDesc, void* gradients,
    int algo, const cudnnCTCLossDescriptor_t ctcLossDesc,
    void* workSpace, size_t workSpaceSizeInBytes)
{
    (void)algo; (void)workSpace; (void)workSpaceSizeInBytes;
    CUDNN_TRY
        return run_ctc_loss_impl(handle, ctcLossDesc, probsDesc, probs,
                                 hostLabels, hostLabelLengths, hostInputLengths,
                                 costs, gradientsDesc, gradients);
    CUDNN_CATCH("cudnnCTCLoss")
}

CUDNN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnCTCLoss_v8(
    cudnnHandle_t handle, int algo,
    const cudnnCTCLossDescriptor_t ctcLossDesc,
    const cudnnTensorDescriptor_t probsDesc, const void* probs,
    const int* labels, const int* labelLengths, const int* inputLengths,
    void* costs,
    const cudnnTensorDescriptor_t gradientsDesc, void* gradients,
    size_t workSpaceSizeInBytes, void* workSpace)
{
    (void)algo; (void)workSpaceSizeInBytes; (void)workSpace;
    CUDNN_TRY
        return run_ctc_loss_impl(handle, ctcLossDesc, probsDesc, probs,
                                 labels, labelLengths, inputLengths,
                                 costs, gradientsDesc, gradients);
    CUDNN_CATCH("cudnnCTCLoss_v8")
}
