#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "cuda_a770/cuda_types.h"

/* =========================================================================
 * Clean-room CUDA 12 / cuFFT 11 / cuRAND 10 / NVRTC 12.4 / cuBLAS 12 /
 * cuBLASLt 12 / cuDNN 9 C ABI Declarations (linked via import .libs)
 * ========================================================================= */
extern "C" {

/* ---- CUDA Runtime (cudart64_12.dll) ---- */
const char* cudaGetErrorString(cudaError_t error);
cudaError_t cudaGetLastError(void);
cudaError_t cudaGetDeviceCount(int* count);
cudaError_t cudaSetDevice(int device);
cudaError_t cudaGetDeviceProperties_v2(cudaDeviceProp_a770* prop, int device);
cudaError_t cudaDeviceSynchronize(void);

cudaError_t cudaMalloc(void** devPtr, size_t size);
cudaError_t cudaFree(void* devPtr);
cudaError_t cudaMallocHost(void** ptr, size_t size);
cudaError_t cudaFreeHost(void* ptr);
cudaError_t cudaMemcpy(void* dst, const void* src, size_t count, int kind);
cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t count, int kind, cudaStream_t stream);
cudaError_t cudaMemset(void* devPtr, int value, size_t count);
cudaError_t cudaMemsetAsync(void* devPtr, int value, size_t count, cudaStream_t stream);

cudaError_t cudaStreamCreate(cudaStream_t* pStream);
cudaError_t cudaStreamCreateWithFlags(cudaStream_t* pStream, unsigned int flags);
cudaError_t cudaStreamDestroy(cudaStream_t stream);
cudaError_t cudaStreamSynchronize(cudaStream_t stream);

cudaError_t cudaStreamBeginCapture(cudaStream_t stream, int mode);
cudaError_t cudaStreamEndCapture(cudaStream_t stream, cudaGraph_t* pGraph);
cudaError_t cudaGraphInstantiate(cudaGraphExec_t* pGraphExec, cudaGraph_t graph, unsigned long long flags);
cudaError_t cudaGraphLaunch(cudaGraphExec_t graphExec, cudaStream_t stream);
cudaError_t cudaGraphExecDestroy(cudaGraphExec_t graphExec);
cudaError_t cudaGraphDestroy(cudaGraph_t graph);

cudaError_t cudaEventCreate(cudaEvent_t* event);
cudaError_t cudaEventDestroy(cudaEvent_t event);
cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream);
cudaError_t cudaEventSynchronize(cudaEvent_t event);
cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t start, cudaEvent_t end);

/* ---- CUDA Driver (nvcuda.dll) ---- */
CUresult cuInit(unsigned int Flags);
CUresult cuDeviceGet(CUdevice* device, int ordinal);
CUresult cuDeviceGetName(char* name, int len, CUdevice dev);
CUresult cuDevicePrimaryCtxRetain(CUcontext* pctx, CUdevice dev);
CUresult cuCtxSetCurrent(CUcontext ctx);
CUresult cuCtxSynchronize(void);
CUresult cuModuleLoadData(CUmodule* module, const void* image);
CUresult cuModuleGetFunction(CUfunction* hfunc, CUmodule hmod, const char* name);
CUresult cuModuleUnload(CUmodule hmod);
CUresult cuLaunchKernel(CUfunction f,
                        unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                        unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                        unsigned int sharedMemBytes, CUstream hStream,
                        void** kernelParams, void** extra);

/* ---- cuFFT 11 (cufft64_11.dll) ---- */
struct cufftComplex { float x; float y; };
typedef int cufftHandle;
typedef int cufftResult;

cufftResult cufftPlan2d(cufftHandle* plan, int nx, int ny, int type);
cufftResult cufftSetStream(cufftHandle plan, cudaStream_t stream);
cufftResult cufftExecR2C(cufftHandle plan, float* idata, cufftComplex* odata);
cufftResult cufftExecC2R(cufftHandle plan, cufftComplex* idata, float* odata);
cufftResult cufftExecC2C(cufftHandle plan, cufftComplex* idata, cufftComplex* odata, int direction);
cufftResult cufftDestroy(cufftHandle plan);

/* ---- cuRAND 10 (curand64_10.dll) ---- */
typedef void* curandGenerator_t;
typedef int curandStatus_t;

curandStatus_t curandCreateGenerator(curandGenerator_t* generator, int rng_type);
curandStatus_t curandDestroyGenerator(curandGenerator_t generator);
curandStatus_t curandSetStream(curandGenerator_t generator, cudaStream_t stream);
curandStatus_t curandSetPseudoRandomGeneratorSeed(curandGenerator_t generator, unsigned long long seed);
curandStatus_t curandGenerateNormal(curandGenerator_t generator, float* outputPtr, size_t n, float mean, float stddev);
curandStatus_t curandGenerateUniform(curandGenerator_t generator, float* outputPtr, size_t num);

/* ---- NVRTC 12.4 (nvrtc64_120_0.dll) ---- */
typedef void* nvrtcProgram;
typedef int nvrtcResult;

const char* nvrtcGetErrorString(nvrtcResult result);
nvrtcResult nvrtcCreateProgram(nvrtcProgram* prog, const char* src, const char* name,
                               int numHeaders, const char* const* headers, const char* const* includeNames);
nvrtcResult nvrtcDestroyProgram(nvrtcProgram* prog);
nvrtcResult nvrtcCompileProgram(nvrtcProgram prog, int numOptions, const char* const* options);
nvrtcResult nvrtcGetPTXSize(nvrtcProgram prog, size_t* ptxSizeRet);
nvrtcResult nvrtcGetPTX(nvrtcProgram prog, char* ptx);
nvrtcResult nvrtcGetProgramLogSize(nvrtcProgram prog, size_t* logSizeRet);
nvrtcResult nvrtcGetProgramLog(nvrtcProgram prog, char* log);

/* ---- cuBLAS 12 (cublas64_12.dll) ---- */
typedef void* cublasHandle_t;
typedef int cublasStatus_t;

cublasStatus_t cublasCreate_v2(cublasHandle_t* handle);
cublasStatus_t cublasDestroy_v2(cublasHandle_t handle);
cublasStatus_t cublasSetStream_v2(cublasHandle_t handle, cudaStream_t streamId);
cublasStatus_t cublasSgemm_v2(cublasHandle_t handle, int transa, int transb,
                              int m, int n, int k,
                              const float* alpha, const float* A, int lda,
                              const float* B, int ldb,
                              const float* beta, float* C, int ldc);
cublasStatus_t cublasGemmEx(cublasHandle_t handle, int transa, int transb,
                            int m, int n, int k,
                            const void* alpha, const void* A, int Atype, int lda,
                            const void* B, int Btype, int ldb,
                            const void* beta, void* C, int Ctype, int ldc,
                            int computeType, int algo);
cublasStatus_t cublasGemmStridedBatchedEx(
    cublasHandle_t handle, int transa, int transb,
    int m, int n, int k,
    const void* alpha, const void* A, int Atype, int lda, long long strideA,
    const void* B, int Btype, int ldb, long long strideB,
    const void* beta, void* C, int Ctype, int ldc, long long strideC,
    int batchCount, int computeType, int algo);

/* ---- cuBLASLt 12 (cublasLt64_12.dll) ---- */
typedef void* cublasLtHandle_t;
typedef void* cublasLtMatmulDesc_t;
typedef void* cublasLtMatrixLayout_t;

cublasStatus_t cublasLtCreate(cublasLtHandle_t* lightHandle);
cublasStatus_t cublasLtDestroy(cublasLtHandle_t lightHandle);
cublasStatus_t cublasLtMatmulDescCreate(cublasLtMatmulDesc_t* matmulDesc, int computeType, int scaleType);
cublasStatus_t cublasLtMatmulDescDestroy(cublasLtMatmulDesc_t matmulDesc);
cublasStatus_t cublasLtMatmulDescSetAttribute(cublasLtMatmulDesc_t matmulDesc, int attr, const void* buf, size_t sizeInBytes);
cublasStatus_t cublasLtMatrixLayoutCreate(cublasLtMatrixLayout_t* matLayout, int type, uint64_t rows, uint64_t cols, int64_t ld);
cublasStatus_t cublasLtMatrixLayoutDestroy(cublasLtMatrixLayout_t matLayout);
cublasStatus_t cublasLtMatmul(cublasLtHandle_t lightHandle, cublasLtMatmulDesc_t computeDesc, const void* alpha,
                              const void* A, cublasLtMatrixLayout_t Adesc,
                              const void* B, cublasLtMatrixLayout_t Bdesc,
                              const void* beta, const void* C, cublasLtMatrixLayout_t Cdesc,
                              void* D, cublasLtMatrixLayout_t Ddesc,
                              const void* algo, void* workspace, size_t workspaceSizeInBytes, cudaStream_t stream);

/* ---- cuDNN 9 (cudnn64_9.dll) ---- */
typedef int cudnnStatus_t;
typedef void* cudnnHandle_t;
typedef void* cudnnTensorDescriptor_t;
typedef void* cudnnFilterDescriptor_t;
typedef void* cudnnConvolutionDescriptor_t;
typedef void* cudnnActivationDescriptor_t;
typedef void* cudnnPoolingDescriptor_t;

cudnnStatus_t cudnnCreate(cudnnHandle_t* handle);
cudnnStatus_t cudnnDestroy(cudnnHandle_t handle);
cudnnStatus_t cudnnSetStream(cudnnHandle_t handle, cudaStream_t streamId);
cudnnStatus_t cudnnCreateTensorDescriptor(cudnnTensorDescriptor_t* tensorDesc);
cudnnStatus_t cudnnDestroyTensorDescriptor(cudnnTensorDescriptor_t tensorDesc);
cudnnStatus_t cudnnSetTensor4dDescriptor(cudnnTensorDescriptor_t tensorDesc, int format, int dataType, int n, int c, int h, int w);
cudnnStatus_t cudnnCreateFilterDescriptor(cudnnFilterDescriptor_t* filterDesc);
cudnnStatus_t cudnnDestroyFilterDescriptor(cudnnFilterDescriptor_t filterDesc);
cudnnStatus_t cudnnSetFilter4dDescriptor(cudnnFilterDescriptor_t filterDesc, int dataType, int format, int k, int c, int h, int w);
cudnnStatus_t cudnnCreateConvolutionDescriptor(cudnnConvolutionDescriptor_t* convDesc);
cudnnStatus_t cudnnDestroyConvolutionDescriptor(cudnnConvolutionDescriptor_t convDesc);
cudnnStatus_t cudnnSetConvolution2dDescriptor(cudnnConvolutionDescriptor_t convDesc, int pad_h, int pad_w, int u, int v, int dilation_h, int dilation_w, int mode, int computeType);
cudnnStatus_t cudnnGetConvolutionForwardWorkspaceSize(cudnnHandle_t handle, cudnnTensorDescriptor_t xDesc, cudnnFilterDescriptor_t wDesc, cudnnConvolutionDescriptor_t convDesc, cudnnTensorDescriptor_t yDesc, int algo, size_t* sizeInBytes);
cudnnStatus_t cudnnConvolutionForward(cudnnHandle_t handle, const void* alpha, cudnnTensorDescriptor_t xDesc, const void* x, cudnnFilterDescriptor_t wDesc, const void* w, cudnnConvolutionDescriptor_t convDesc, int algo, void* workSpace, size_t workSpaceSizeInBytes, const void* beta, cudnnTensorDescriptor_t yDesc, void* y);
cudnnStatus_t cudnnBatchNormalizationForwardInference(cudnnHandle_t handle, int mode, const void* alpha, const void* beta, cudnnTensorDescriptor_t xDesc, const void* x, cudnnTensorDescriptor_t yDesc, void* y, cudnnTensorDescriptor_t bnScaleBiasMeanVarDesc, const void* bnScale, const void* bnBias, const void* estimatedMean, const void* estimatedVariance, double epsilon);
cudnnStatus_t cudnnCreateActivationDescriptor(cudnnActivationDescriptor_t* activationDesc);
cudnnStatus_t cudnnDestroyActivationDescriptor(cudnnActivationDescriptor_t activationDesc);
cudnnStatus_t cudnnSetActivationDescriptor(cudnnActivationDescriptor_t activationDesc, int mode, int reluNanOpt, double coef);
cudnnStatus_t cudnnActivationForward(cudnnHandle_t handle, cudnnActivationDescriptor_t activationDesc, const void* alpha, cudnnTensorDescriptor_t xDesc, const void* x, const void* beta, cudnnTensorDescriptor_t yDesc, void* y);
cudnnStatus_t cudnnCreatePoolingDescriptor(cudnnPoolingDescriptor_t* poolingDesc);
cudnnStatus_t cudnnDestroyPoolingDescriptor(cudnnPoolingDescriptor_t poolingDesc);
cudnnStatus_t cudnnSetPooling2dDescriptor(cudnnPoolingDescriptor_t poolingDesc, int mode, int maxpoolingNanOpt, int windowHeight, int windowWidth, int verticalPadding, int horizontalPadding, int verticalStride, int horizontalStride);
cudnnStatus_t cudnnPoolingForward(cudnnHandle_t handle, cudnnPoolingDescriptor_t poolingDesc, const void* alpha, cudnnTensorDescriptor_t xDesc, const void* x, const void* beta, cudnnTensorDescriptor_t yDesc, void* y);

} /* extern "C" */

/* =========================================================================
 * Constants matching CUDA 12 / cuFFT 11 / cuRAND 10 / cuBLAS 12 / cuDNN 9
 * ========================================================================= */
namespace native_app {

static constexpr int CUFFT_SUCCESS = 0;
static constexpr int CUFFT_C2C = 0x29;
static constexpr int CUFFT_R2C = 0x2a;
static constexpr int CUFFT_C2R = 0x2c;
static constexpr int CUFFT_FORWARD = -1;
static constexpr int CUFFT_INVERSE = 1;

static constexpr int CURAND_STATUS_SUCCESS = 0;
static constexpr int CURAND_RNG_PSEUDO_DEFAULT = 100;

static constexpr int NVRTC_SUCCESS = 0;

static constexpr int CUBLAS_STATUS_SUCCESS = 0;
static constexpr int CUBLAS_OP_N = 0;
static constexpr int CUBLAS_OP_T = 1;
static constexpr int CUDA_R_32F = 0;
static constexpr int CUDA_R_16F = 2;
static constexpr int CUBLAS_COMPUTE_16F = 64;
static constexpr int CUBLAS_COMPUTE_32F = 68;
static constexpr int CUBLAS_GEMM_DEFAULT = -1;

static constexpr int CUBLASLT_MATMUL_DESC_TRANSA = 3;
static constexpr int CUBLASLT_MATMUL_DESC_TRANSB = 4;
static constexpr int CUBLASLT_MATMUL_DESC_EPILOGUE = 7;
static constexpr int CUBLASLT_MATMUL_DESC_BIAS_POINTER = 8;
static constexpr int CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE = 25;
static constexpr int CUBLASLT_EPILOGUE_DEFAULT = 1;
static constexpr int CUBLASLT_EPILOGUE_RELU_BIAS = 6;
static constexpr int CUBLASLT_EPILOGUE_GELU_BIAS = 36;

static constexpr int CUDNN_STATUS_SUCCESS = 0;
static constexpr int CUDNN_TENSOR_NCHW = 0;
static constexpr int CUDNN_DATA_FLOAT = 0;
static constexpr int CUDNN_DATA_HALF = 2;
static constexpr int CUDNN_CROSS_CORRELATION = 1;
static constexpr int CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM = 1;
static constexpr int CUDNN_BATCHNORM_SPATIAL = 1;
static constexpr int CUDNN_ACTIVATION_RELU = 1;
static constexpr int CUDNN_ACTIVATION_SWISH = 6;
static constexpr int CUDNN_NOT_PROPAGATE_NAN = 0;
static constexpr int CUDNN_POOLING_MAX = 0;
static constexpr int CUDNN_POOLING_AVERAGE_COUNT_INCLUDE_PADDING = 1;

static constexpr int cudaStreamCaptureModeGlobal = 0;

/* =========================================================================
 * Error Checking Macros
 * ========================================================================= */
#define CHECK_CUDA(expr)                                                          \
    do {                                                                          \
        cudaError_t _e = (expr);                                                  \
        if (_e != cudaSuccess) {                                                  \
            std::fprintf(stderr, "[CUDA ERROR] %s:%d: %s -> %d (%s)\n",           \
                         __FILE__, __LINE__, #expr, int(_e),                      \
                         cudaGetErrorString(_e));                                 \
            std::exit(2);                                                         \
        }                                                                         \
    } while (0)

#define CHECK_CU(expr)                                                            \
    do {                                                                          \
        CUresult _r = (expr);                                                     \
        if (_r != CUDA_SUCCESS) {                                                 \
            std::fprintf(stderr, "[DRIVER ERROR] %s:%d: %s -> %d\n",              \
                         __FILE__, __LINE__, #expr, int(_r));                     \
            std::exit(2);                                                         \
        }                                                                         \
    } while (0)

#define CHECK_LIB(tag, expr, ok_val)                                              \
    do {                                                                          \
        auto _st = (expr);                                                        \
        if (_st != (ok_val)) {                                                    \
            std::fprintf(stderr, "[%s ERROR] %s:%d: %s -> %d\n",                  \
                         (tag), __FILE__, __LINE__, #expr, int(_st));             \
            std::exit(2);                                                         \
        }                                                                         \
    } while (0)

#define CHECK_CUFFT(expr)  CHECK_LIB("CUFFT",  (expr), native_app::CUFFT_SUCCESS)
#define CHECK_CURAND(expr) CHECK_LIB("CURAND", (expr), native_app::CURAND_STATUS_SUCCESS)
#define CHECK_CUBLAS(expr) CHECK_LIB("CUBLAS", (expr), native_app::CUBLAS_STATUS_SUCCESS)
#define CHECK_CUDNN(expr)  CHECK_LIB("CUDNN",  (expr), native_app::CUDNN_STATUS_SUCCESS)

/* =========================================================================
 * Device Initialization & NVRTC Compilation Helpers
 * ========================================================================= */
inline std::string init_cuda_device() {
    CHECK_CU(cuInit(0));
    CHECK_CUDA(cudaSetDevice(0));
    CUdevice dev = 0;
    CHECK_CU(cuDeviceGet(&dev, 0));
    CUcontext pctx = nullptr;
    if (cuDevicePrimaryCtxRetain(&pctx, dev) == CUDA_SUCCESS && pctx) {
        cuCtxSetCurrent(pctx);
    }
    cudaDeviceProp_a770 prop{};
    CHECK_CUDA(cudaGetDeviceProperties_v2(&prop, 0));
    return std::string(prop.name);
}

inline std::string compile_nvrtc_ptx(const char* cuda_src, const char* prog_name, double* out_compile_ms = nullptr) {
    auto t0 = std::chrono::steady_clock::now();
    nvrtcProgram prog = nullptr;
    nvrtcResult nr = nvrtcCreateProgram(&prog, cuda_src, prog_name, 0, nullptr, nullptr);
    if (nr != NVRTC_SUCCESS || !prog) {
        std::fprintf(stderr, "[NVRTC ERROR] nvrtcCreateProgram(%s) failed: %d (%s)\n",
                     prog_name, int(nr), nvrtcGetErrorString(nr));
        std::exit(2);
    }
    const char* opts[] = { "--gpu-architecture=compute_86" };
    nr = nvrtcCompileProgram(prog, 1, opts);
    if (nr != NVRTC_SUCCESS) {
        size_t log_sz = 0;
        nvrtcGetProgramLogSize(prog, &log_sz);
        std::string log(log_sz, '\0');
        if (log_sz > 1) nvrtcGetProgramLog(prog, &log[0]);
        std::fprintf(stderr, "[NVRTC COMPILE ERROR] %s -> %d (%s):\n%s\n",
                     prog_name, int(nr), nvrtcGetErrorString(nr), log.c_str());
        nvrtcDestroyProgram(&prog);
        std::exit(2);
    }
    size_t ptx_sz = 0;
    CHECK_LIB("NVRTC", nvrtcGetPTXSize(prog, &ptx_sz), NVRTC_SUCCESS);
    std::string ptx(ptx_sz, '\0');
    CHECK_LIB("NVRTC", nvrtcGetPTX(prog, &ptx[0]), NVRTC_SUCCESS);
    CHECK_LIB("NVRTC", nvrtcDestroyProgram(&prog), NVRTC_SUCCESS);
    if (out_compile_ms) {
        *out_compile_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
    }
    return ptx;
}

/* =========================================================================
 * Timing & CLI / JSON Helpers
 * ========================================================================= */
class WallTimer {
public:
    WallTimer() : t0_(std::chrono::steady_clock::now()) {}
    void reset() { t0_ = std::chrono::steady_clock::now(); }
    double elapsed_ms() const {
        return std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0_).count();
    }
    double elapsed_sec() const {
        return std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t0_).count();
    }
private:
    std::chrono::steady_clock::time_point t0_;
};

inline std::string get_arg(int argc, char** argv, const char* flag) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], flag) == 0) {
            return std::string(argv[i + 1]);
        }
    }
    return {};
}

inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:   out.push_back(c); break;
        }
    }
    return out;
}

inline bool write_text_file(const std::string& path, const std::string& content) {
    if (path.empty()) return true;
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        std::fprintf(stderr, "[ERROR] Failed to open JSON output path: %s\n", path.c_str());
        return false;
    }
    ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
    return ofs.good();
}

/* =========================================================================
 * IEEE-754 Software FP16 <-> FP32 Conversions
 * ========================================================================= */
inline uint16_t f32_to_f16(float value) {
    uint32_t x = 0;
    std::memcpy(&x, &value, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;

    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        uint32_t shift = static_cast<uint32_t>(14 - exp);
        uint32_t half_mant = mant >> shift;
        uint32_t round_bit = (mant >> (shift - 1)) & 1u;
        return static_cast<uint16_t>(sign | (half_mant + round_bit));
    } else if (exp >= 31) {
        if ((x & 0x7FFFFFFFu) == 0x7F800000u) {
            return static_cast<uint16_t>(sign | 0x7C00u);
        }
        return static_cast<uint16_t>(sign | 0x7C00u | (mant >> 13) | (mant ? 1u : 0u));
    }
    uint32_t half = sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
    if ((mant & 0x1FFFu) > 0x1000u || ((mant & 0x1FFFu) == 0x1000u && (half & 1u))) {
        half += 1u;
    }
    return static_cast<uint16_t>(half);
}

inline float f16_to_f32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out = 0;

    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 127 - 15 + 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            out = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, 4);
    return f;
}

} // namespace native_app
