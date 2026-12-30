#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include "cuda_a770/a770_log.h"
#include "cuda_a770/a770_ptx_abi.h"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

// =========================================================================
// NVRTC ABI types & constants (CUDA 12.4)
// =========================================================================

using nvrtcResult = int;
struct _nvrtcProgram;
using nvrtcProgram = _nvrtcProgram*;

enum : nvrtcResult {
    NVRTC_SUCCESS = 0,
    NVRTC_ERROR_OUT_OF_MEMORY = 1,
    NVRTC_ERROR_PROGRAM_CREATION_FAILURE = 2,
    NVRTC_ERROR_INVALID_INPUT = 3,
    NVRTC_ERROR_INVALID_PROGRAM = 4,
    NVRTC_ERROR_INVALID_OPTION = 5,
    NVRTC_ERROR_COMPILATION = 6,
    NVRTC_ERROR_BUILTIN_OPERATION_FAILURE = 7,
    NVRTC_ERROR_NO_NAME_EXPRESSIONS_AFTER_COMPILATION = 8,
    NVRTC_ERROR_NO_LOWERED_NAMES_BEFORE_COMPILATION = 9,
    NVRTC_ERROR_NAME_EXPRESSION_NOT_VALID = 10,
    NVRTC_ERROR_INTERNAL_ERROR = 11
};

constexpr int kNvrtcMajor = 12;
constexpr int kNvrtcMinor = 4;
constexpr const char* kOclMarker = "/* A770_OCL_SOURCE */\n";
constexpr int kSupportedArchs[] = { 75, 80, 86, 89, 90 };

struct _nvrtcProgram {
    std::string src;
    std::string name;
    std::unordered_map<std::string, std::string> headers;

    bool compiled = false;
    std::string ptx;                // OpenCL C source prefixed with /* A770_OCL_SOURCE */\n
    std::vector<uint8_t> cubin;     // Native Intel DG2 binary from ocloc64.dll
    std::string log;

    std::vector<std::string> name_expressions;
    std::unordered_map<std::string, std::string> lowered_names;
};

// =========================================================================
// CUDA C++ -> OpenCL C 2.0 preamble & helpers
// =========================================================================

constexpr const char* kOpenCLPreamble = R"OCL(
/* Auto-generated CUDA->OpenCL C 2.0 compatibility preamble (cuda-a770 nvrtc) */
#ifdef cl_khr_fp16
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#endif
#ifdef cl_khr_fp64
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#endif
#ifdef cl_khr_subgroups
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
#endif
#ifdef cl_intel_subgroups
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#endif
#ifdef cl_khr_int64_base_atomics
#pragma OPENCL EXTENSION cl_khr_int64_base_atomics : enable
#endif

#ifndef A770_STDINT_TYPES_DEFINED
#define A770_STDINT_TYPES_DEFINED
typedef char int8_t;
typedef uchar uint8_t;
typedef short int16_t;
typedef ushort uint16_t;
typedef int int32_t;
typedef uint uint32_t;
typedef long int64_t;
typedef ulong uint64_t;
#endif

#ifndef __CUDACC__
#define __CUDACC__ 1
#endif

#ifndef A770_CUDA_BARRIERS_DEFINED
#define A770_CUDA_BARRIERS_DEFINED
#define __syncthreads() barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE)
#define __syncwarp(...) sub_group_barrier(CLK_LOCAL_MEM_FENCE)
#define __threadfence() atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_seq_cst, memory_scope_device)
#define __threadfence_block() atomic_work_item_fence(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE, memory_order_seq_cst, memory_scope_work_group)
#define __threadfence_system() atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_seq_cst, memory_scope_all_svm_devices)
#define warpSize ((int)get_sub_group_size())
#endif

#ifndef A770_CUDA_FP16_DEFINED
#define A770_CUDA_FP16_DEFINED
#ifdef cl_khr_fp16
typedef half __half;
typedef half2 __half2;
#define __half2float(x) ((float)(x))
#define __float2half(x) ((half)(x))
#define __float2half_rn(x) ((half)(x))
#define __hadd(a, b) ((half)((a) + (b)))
#define __hsub(a, b) ((half)((a) - (b)))
#define __hmul(a, b) ((half)((a) * (b)))
#define __hdiv(a, b) ((half)((a) / (b)))
#define __hfma(a, b, c) ((half)fma((float)(a), (float)(b), (float)(c)))
#define __hneg(a) ((half)(-(a)))
#define __habs(a) ((half)fabs((float)(a)))
#define __hmax(a, b) ((half)fmax((float)(a), (float)(b)))
#define __hmin(a, b) ((half)fmin((float)(a), (float)(b)))
#define __half2half2(x) ((half2)((x), (x)))
#define __low2half(x) ((x).x)
#define __high2half(x) ((x).y)
#define __low2float(x) ((float)((x).x))
#define __high2float(x) ((float)((x).y))
#define __float22half2_rn(x) ((half2)((half)((x).x), (half)((x).y)))
#define __half22float2(x) ((float2)((float)((x).x), (float)((x).y)))
#define __floats2half2_rn(x, y) ((half2)((half)(x), (half)(y)))
#define __halves2half2(a, b) ((half2)((a), (b)))
#define __hadd2(a, b) ((half2)((a) + (b)))
#define __hsub2(a, b) ((half2)((a) - (b)))
#define __hmul2(a, b) ((half2)((a) * (b)))
#define __hfma2(a, b, c) ((half2)((half)fma((float)(a).x, (float)(b).x, (float)(c).x), (half)fma((float)(a).y, (float)(b).y, (float)(c).y)))
#endif
#endif

#ifndef A770_CUDA_SUBGROUP_DEFINED
#define A770_CUDA_SUBGROUP_DEFINED
#define A770_SHFL_CLAMP_LANE_IDX(lane, src, width) \
    ((((int)(lane)) & ~((width) - 1)) | (((int)(src)) & ((width) - 1)))
#define A770_SHFL_CLAMP_LANE_DOWN(lane, delta, width) \
    (((int)(delta) >= 0 && ((((int)(lane)) & ((width) - 1)) + (int)(delta)) < (width)) ? ((int)(lane) + (int)(delta)) : (int)(lane))
#define A770_SHFL_CLAMP_LANE_UP(lane, delta, width) \
    (((int)(delta) >= 0 && ((((int)(lane)) & ((width) - 1)) >= (int)(delta))) ? ((int)(lane) - (int)(delta)) : (int)(lane))
#define A770_SHFL_CLAMP_LANE_XOR(lane, mask, width) \
    ((((((int)(lane)) ^ (int)(mask)) & ~((width) - 1)) == (((int)(lane)) & ~((width) - 1))) ? (((int)(lane)) ^ (int)(mask)) : (int)(lane))

#define A770_DEFINE_SHFL_OP_32(NAME, TYPE, LANE_EXPR) \
    __attribute__((overloadable)) static inline TYPE NAME(TYPE val, int arg, int width) { \
        int lane = (int)get_sub_group_local_id(); \
        int j = LANE_EXPR; \
        return intel_sub_group_shuffle(val, (uint)(j & 31)); \
    } \
    __attribute__((overloadable)) static inline TYPE NAME(TYPE val, int arg) { \
        return NAME(val, arg, 32); \
    }
#define A770_DEFINE_SHFL_OP_64(NAME, TYPE, LANE_EXPR) \
    __attribute__((overloadable)) static inline TYPE NAME(TYPE val, int arg, int width) { \
        int lane = (int)get_sub_group_local_id(); \
        int j = LANE_EXPR; \
        uint2 p = as_uint2((ulong)val); \
        p.x = intel_sub_group_shuffle(p.x, (uint)(j & 31)); \
        p.y = intel_sub_group_shuffle(p.y, (uint)(j & 31)); \
        return (TYPE)as_ulong(p); \
    } \
    __attribute__((overloadable)) static inline TYPE NAME(TYPE val, int arg) { \
        return NAME(val, arg, 32); \
    }
#ifdef cl_khr_fp16
#define A770_DEFINE_SHFL_OP_F16(NAME, LANE_EXPR) \
    __attribute__((overloadable)) static inline half NAME(half val, int arg, int width) { \
        int lane = (int)get_sub_group_local_id(); \
        int j = LANE_EXPR; \
        uint bits = intel_sub_group_shuffle((uint)as_ushort(val), (uint)(j & 31)); \
        return as_half((ushort)bits); \
    } \
    __attribute__((overloadable)) static inline half NAME(half val, int arg) { \
        return NAME(val, arg, 32); \
    }
#else
#define A770_DEFINE_SHFL_OP_F16(NAME, LANE_EXPR)
#endif

A770_DEFINE_SHFL_OP_32(a770_nvrtc_shfl_idx,  float, A770_SHFL_CLAMP_LANE_IDX(lane, arg, width))
A770_DEFINE_SHFL_OP_32(a770_nvrtc_shfl_idx,  int,   A770_SHFL_CLAMP_LANE_IDX(lane, arg, width))
A770_DEFINE_SHFL_OP_32(a770_nvrtc_shfl_idx,  uint,  A770_SHFL_CLAMP_LANE_IDX(lane, arg, width))
A770_DEFINE_SHFL_OP_64(a770_nvrtc_shfl_idx,  long,  A770_SHFL_CLAMP_LANE_IDX(lane, arg, width))
A770_DEFINE_SHFL_OP_64(a770_nvrtc_shfl_idx,  ulong, A770_SHFL_CLAMP_LANE_IDX(lane, arg, width))
A770_DEFINE_SHFL_OP_F16(a770_nvrtc_shfl_idx,        A770_SHFL_CLAMP_LANE_IDX(lane, arg, width))

A770_DEFINE_SHFL_OP_32(a770_nvrtc_shfl_down, float, A770_SHFL_CLAMP_LANE_DOWN(lane, arg, width))
A770_DEFINE_SHFL_OP_32(a770_nvrtc_shfl_down, int,   A770_SHFL_CLAMP_LANE_DOWN(lane, arg, width))
A770_DEFINE_SHFL_OP_32(a770_nvrtc_shfl_down, uint,  A770_SHFL_CLAMP_LANE_DOWN(lane, arg, width))
A770_DEFINE_SHFL_OP_64(a770_nvrtc_shfl_down, long,  A770_SHFL_CLAMP_LANE_DOWN(lane, arg, width))
A770_DEFINE_SHFL_OP_64(a770_nvrtc_shfl_down, ulong, A770_SHFL_CLAMP_LANE_DOWN(lane, arg, width))
A770_DEFINE_SHFL_OP_F16(a770_nvrtc_shfl_down,       A770_SHFL_CLAMP_LANE_DOWN(lane, arg, width))

A770_DEFINE_SHFL_OP_32(a770_nvrtc_shfl_up,   float, A770_SHFL_CLAMP_LANE_UP(lane, arg, width))
A770_DEFINE_SHFL_OP_32(a770_nvrtc_shfl_up,   int,   A770_SHFL_CLAMP_LANE_UP(lane, arg, width))
A770_DEFINE_SHFL_OP_32(a770_nvrtc_shfl_up,   uint,  A770_SHFL_CLAMP_LANE_UP(lane, arg, width))
A770_DEFINE_SHFL_OP_64(a770_nvrtc_shfl_up,   long,  A770_SHFL_CLAMP_LANE_UP(lane, arg, width))
A770_DEFINE_SHFL_OP_64(a770_nvrtc_shfl_up,   ulong, A770_SHFL_CLAMP_LANE_UP(lane, arg, width))
A770_DEFINE_SHFL_OP_F16(a770_nvrtc_shfl_up,         A770_SHFL_CLAMP_LANE_UP(lane, arg, width))

A770_DEFINE_SHFL_OP_32(a770_nvrtc_shfl_xor,  float, A770_SHFL_CLAMP_LANE_XOR(lane, arg, width))
A770_DEFINE_SHFL_OP_32(a770_nvrtc_shfl_xor,  int,   A770_SHFL_CLAMP_LANE_XOR(lane, arg, width))
A770_DEFINE_SHFL_OP_32(a770_nvrtc_shfl_xor,  uint,  A770_SHFL_CLAMP_LANE_XOR(lane, arg, width))
A770_DEFINE_SHFL_OP_64(a770_nvrtc_shfl_xor,  long,  A770_SHFL_CLAMP_LANE_XOR(lane, arg, width))
A770_DEFINE_SHFL_OP_64(a770_nvrtc_shfl_xor,  ulong, A770_SHFL_CLAMP_LANE_XOR(lane, arg, width))
A770_DEFINE_SHFL_OP_F16(a770_nvrtc_shfl_xor,        A770_SHFL_CLAMP_LANE_XOR(lane, arg, width))

#define __shfl_xor_sync(mask, val, laneMask, ...) a770_nvrtc_shfl_xor((val), (int)(laneMask), ##__VA_ARGS__)
#define __shfl_down_sync(mask, val, delta, ...)   a770_nvrtc_shfl_down((val), (int)(delta), ##__VA_ARGS__)
#define __shfl_up_sync(mask, val, delta, ...)     a770_nvrtc_shfl_up((val), (int)(delta), ##__VA_ARGS__)
#define __shfl_sync(mask, val, srcLane, ...)      a770_nvrtc_shfl_idx((val), (int)(srcLane), ##__VA_ARGS__)
#define __ballot_sync(mask, pred) ((uint)sub_group_ballot((pred)).x)
#define __any_sync(mask, pred) sub_group_any((pred))
#define __all_sync(mask, pred) sub_group_all((pred))
#define __activemask() ((uint)sub_group_ballot(1).x)
#endif

#ifndef A770_CUDA_MATH_DEFINED
#define A770_CUDA_MATH_DEFINED
#define __sinf(x) native_sin((float)(x))
#define __cosf(x) native_cos((float)(x))
#define __tanf(x) native_tan((float)(x))
#define __expf(x) native_exp((float)(x))
#define __logf(x) native_log((float)(x))
#define __log2f(x) native_log2((float)(x))
#define __log10f(x) native_log10((float)(x))
#define __exp2f(x) native_exp2((float)(x))
#define __sqrtf(x) native_sqrt((float)(x))
#define __rsqrtf(x) native_rsqrt((float)(x))
#define __fdividef(x, y) native_divide((float)(x), (float)(y))
#define __frsqrt_rn(x) rsqrt((float)(x))
#define __fmaf_rn(a, b, c) fma((float)(a), (float)(b), (float)(c))
#define __ldg(ptr) (*(ptr))
#define sinf(x) sin((float)(x))
#define cosf(x) cos((float)(x))
#define tanf(x) tan((float)(x))
#define asinf(x) asin((float)(x))
#define acosf(x) acos((float)(x))
#define atanf(x) atan((float)(x))
#define atan2f(y, x) atan2((float)(y), (float)(x))
#define sinhf(x) sinh((float)(x))
#define coshf(x) cosh((float)(x))
#define tanhf(x) tanh((float)(x))
#define expf(x) exp((float)(x))
#define exp2f(x) exp2((float)(x))
#define logf(x) log((float)(x))
#define log2f(x) log2((float)(x))
#define log10f(x) log10((float)(x))
#define powf(x, y) pow((float)(x), (float)(y))
#define sqrtf(x) sqrt((float)(x))
#define rsqrtf(x) rsqrt((float)(x))
#define fabsf(x) fabs((float)(x))
#define fmaxf(x, y) fmax((float)(x), (float)(y))
#define fminf(x, y) fmin((float)(x), (float)(y))
#define fmaf(a, b, c) fma((float)(a), (float)(b), (float)(c))
#define floorf(x) floor((float)(x))
#define ceilf(x) ceil((float)(x))
#define roundf(x) round((float)(x))
#define truncf(x) trunc((float)(x))
#define fmodf(x, y) fmod((float)(x), (float)(y))
#define erff(x) erf((float)(x))
#define erfcf(x) erfc((float)(x))
#define __popc(x) popcount((uint)(x))
#define __popcll(x) popcount((ulong)(x))
#define __clz(x) clz((int)(x))
#define __clzll(x) clz((long)(x))
#define __ffs(x) ((x) ? (ctz((uint)(x)) + 1) : 0)
#define __ffsll(x) ((x) ? (ctz((ulong)(x)) + 1) : 0)
#define make_float2(x, y) ((float2)((x), (y)))
#define make_float3(x, y, z) ((float3)((x), (y), (z)))
#define make_float4(x, y, z, w) ((float4)((x), (y), (z), (w)))
#define make_int2(x, y) ((int2)((x), (y)))
#define make_int3(x, y, z) ((int3)((x), (y), (z)))
#define make_int4(x, y, z, w) ((int4)((x), (y), (z), (w)))
#define make_uint2(x, y) ((uint2)((x), (y)))
#define make_uint3(x, y, z) ((uint3)((x), (y), (z)))
#define make_uint4(x, y, z, w) ((uint4)((x), (y), (z), (w)))
#endif

#ifndef A770_CUDA_ATOMICS_DEFINED
#define A770_CUDA_ATOMICS_DEFINED
__attribute__((overloadable)) static inline int a770_atomic_add_i32(volatile __global int* addr, int val) {
    return atomic_add(addr, val);
}
__attribute__((overloadable)) static inline int a770_atomic_add_i32(volatile __local int* addr, int val) {
    return atomic_add(addr, val);
}
__attribute__((overloadable)) static inline uint a770_atomic_add_u32(volatile __global uint* addr, uint val) {
    return atomic_add(addr, val);
}
__attribute__((overloadable)) static inline uint a770_atomic_add_u32(volatile __local uint* addr, uint val) {
    return atomic_add(addr, val);
}
__attribute__((overloadable)) static inline float a770_atomic_add_f32(volatile __global float* addr, float val) {
    volatile __global int* iaddr = (volatile __global int*)addr;
    int old_bits = *iaddr;
    int assumed;
    do {
        assumed = old_bits;
        int new_bits = as_int(as_float(assumed) + val);
        old_bits = atomic_cmpxchg(iaddr, assumed, new_bits);
    } while (old_bits != assumed);
    return as_float(old_bits);
}
__attribute__((overloadable)) static inline float a770_atomic_add_f32(volatile __local float* addr, float val) {
    volatile __local int* iaddr = (volatile __local int*)addr;
    int old_bits = *iaddr;
    int assumed;
    do {
        assumed = old_bits;
        int new_bits = as_int(as_float(assumed) + val);
        old_bits = atomic_cmpxchg(iaddr, assumed, new_bits);
    } while (old_bits != assumed);
    return as_float(old_bits);
}

__attribute__((overloadable)) static inline int a770_atomic_add(volatile __global int* addr, int val) {
    return a770_atomic_add_i32(addr, val);
}
__attribute__((overloadable)) static inline int a770_atomic_add(volatile __local int* addr, int val) {
    return a770_atomic_add_i32(addr, val);
}
__attribute__((overloadable)) static inline uint a770_atomic_add(volatile __global uint* addr, uint val) {
    return a770_atomic_add_u32(addr, val);
}
__attribute__((overloadable)) static inline uint a770_atomic_add(volatile __local uint* addr, uint val) {
    return a770_atomic_add_u32(addr, val);
}
__attribute__((overloadable)) static inline float a770_atomic_add(volatile __global float* addr, float val) {
    return a770_atomic_add_f32(addr, val);
}
__attribute__((overloadable)) static inline float a770_atomic_add(volatile __local float* addr, float val) {
    return a770_atomic_add_f32(addr, val);
}
__attribute__((overloadable)) static inline int a770_atomic_add(__global int* addr, int val) {
    return a770_atomic_add_i32((volatile __global int*)addr, val);
}
__attribute__((overloadable)) static inline int a770_atomic_add(__local int* addr, int val) {
    return a770_atomic_add_i32((volatile __local int*)addr, val);
}
__attribute__((overloadable)) static inline uint a770_atomic_add(__global uint* addr, uint val) {
    return a770_atomic_add_u32((volatile __global uint*)addr, val);
}
__attribute__((overloadable)) static inline uint a770_atomic_add(__local uint* addr, uint val) {
    return a770_atomic_add_u32((volatile __local uint*)addr, val);
}
__attribute__((overloadable)) static inline float a770_atomic_add(__global float* addr, float val) {
    return a770_atomic_add_f32((volatile __global float*)addr, val);
}
__attribute__((overloadable)) static inline float a770_atomic_add(__local float* addr, float val) {
    return a770_atomic_add_f32((volatile __local float*)addr, val);
}

#define atomicSub(a, b) atomic_sub((a), (b))
#define atomicExch(a, b) atomic_xchg((a), (b))
#define atomicMin(a, b) atomic_min((a), (b))
#define atomicMax(a, b) atomic_max((a), (b))
#define atomicAnd(a, b) atomic_and((a), (b))
#define atomicOr(a, b) atomic_or((a), (b))
#define atomicXor(a, b) atomic_xor((a), (b))
#define atomicCAS(a, cmp, val) atomic_cmpxchg((a), (cmp), (val))
#endif

)OCL";

// =========================================================================
// Character / token helpers
// =========================================================================

bool is_ident_start(char c) {
    return std::isalpha(static_cast<unsigned char>(c)) || c == '_';
}

bool is_ident_char(char c) {
    return std::isalnum(static_cast<unsigned char>(c)) || c == '_';
}

size_t skip_ws(const std::string& s, size_t i) {
    while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
    return i;
}

size_t skip_string_literal(const std::string& s, size_t i) {
    const char quote = s[i++];
    while (i < s.size()) {
        if (s[i] == '\\' && i + 1 < s.size()) {
            i += 2;
            continue;
        }
        if (s[i++] == quote) break;
    }
    return i;
}

size_t skip_line_comment(const std::string& s, size_t i) {
    while (i < s.size() && s[i] != '\n') ++i;
    return i;
}

size_t skip_block_comment(const std::string& s, size_t i) {
    i += 2;
    while (i + 1 < s.size() && !(s[i] == '*' && s[i + 1] == '/')) ++i;
    return (i + 1 < s.size()) ? i + 2 : s.size();
}

size_t find_matching_delim(const std::string& s, size_t open_pos, char open_ch, char close_ch) {
    int depth = 0;
    size_t i = open_pos;
    while (i < s.size()) {
        if (s[i] == '"' || s[i] == '\'') {
            i = skip_string_literal(s, i);
            continue;
        }
        if (s[i] == '/' && i + 1 < s.size()) {
            if (s[i + 1] == '/') { i = skip_line_comment(s, i); continue; }
            if (s[i + 1] == '*') { i = skip_block_comment(s, i); continue; }
        }
        if (s[i] == open_ch) {
            ++depth;
        } else if (s[i] == close_ch) {
            --depth;
            if (depth == 0) return i;
        }
        ++i;
    }
    return std::string::npos;
}

bool is_cuda_system_header(const std::string& hdr) {
    static const std::unordered_set<std::string> kHeaders = {
        "cuda.h", "cuda_runtime.h", "cuda_runtime_api.h", "cuda_fp16.h",
        "cuda_bf16.h", "cuda_fp8.h", "math_constants.h", "math_functions.h",
        "vector_types.h", "device_launch_parameters.h", "device_functions.h",
        "cooperative_groups.h", "sm_20_intrinsics.h", "sm_30_intrinsics.h",
        "sm_60_atomic_functions.h", "stdint.h", "stddef.h", "limits.h",
        "float.h", "math.h", "cmath", "cstdint", "cstddef", "type_traits"
    };
    return kHeaders.count(hdr) > 0;
}

// Step 1: Inline virtual headers and comment out CUDA system includes.
std::string expand_includes(
    const std::string& src,
    const std::unordered_map<std::string, std::string>& headers,
    int depth = 0) {
    if (depth > 16) return src;
    std::string out;
    out.reserve(src.size() + 256);

    size_t pos = 0;
    while (pos < src.size()) {
        size_t eol = src.find('\n', pos);
        size_t line_end = (eol == std::string::npos) ? src.size() : eol + 1;
        std::string line = src.substr(pos, line_end - pos);

        size_t i = skip_ws(line, 0);
        if (i < line.size() && line[i] == '#') {
            size_t j = skip_ws(line, i + 1);
            if (line.compare(j, 7, "include") == 0 &&
                j + 7 < line.size() &&
                (std::isspace(static_cast<unsigned char>(line[j + 7])) || line[j + 7] == '"' || line[j + 7] == '<')) {
                size_t k = skip_ws(line, j + 7);
                if (k < line.size() && (line[k] == '"' || line[k] == '<')) {
                    char close_ch = (line[k] == '"') ? '"' : '>';
                    size_t end_q = line.find(close_ch, k + 1);
                    if (end_q != std::string::npos) {
                        std::string inc_name = line.substr(k + 1, end_q - k - 1);
                        auto it = headers.find(inc_name);
                        if (it != headers.end()) {
                            out += "/* inlined header: " + inc_name + " */\n";
                            out += expand_includes(it->second, headers, depth + 1);
                            if (!out.empty() && out.back() != '\n') out.push_back('\n');
                            pos = line_end;
                            continue;
                        }
                        if (is_cuda_system_header(inc_name)) {
                            out += "/* stripped include: " + inc_name + " */\n";
                            pos = line_end;
                            continue;
                        }
                    }
                }
            }
        }
        out += line;
        pos = line_end;
    }
    return out;
}

// Step 2: Strip `extern "C" { ... }` (unwrap body) and standalone `extern "C"`.
std::string strip_extern_c(const std::string& src) {
    std::string out;
    out.reserve(src.size());
    std::unordered_set<size_t> skip_positions;

    size_t i = 0;
    while (i < src.size()) {
        if (skip_positions.count(i)) {
            ++i;
            continue;
        }
        if (src[i] == '"' || src[i] == '\'') {
            size_t next = skip_string_literal(src, i);
            out.append(src, i, next - i);
            i = next;
            continue;
        }
        if (src[i] == '/' && i + 1 < src.size()) {
            if (src[i + 1] == '/') {
                size_t next = skip_line_comment(src, i);
                out.append(src, i, next - i);
                i = next;
                continue;
            }
            if (src[i + 1] == '*') {
                size_t next = skip_block_comment(src, i);
                out.append(src, i, next - i);
                i = next;
                continue;
            }
        }
        if (is_ident_start(src[i]) && (i == 0 || !is_ident_char(src[i - 1])) &&
            src.compare(i, 6, "extern") == 0 &&
            (i + 6 >= src.size() || !is_ident_char(src[i + 6]))) {
            size_t j = skip_ws(src, i + 6);
            if (src.compare(j, 3, "\"C\"") == 0) {
                size_t k = skip_ws(src, j + 3);
                if (k < src.size() && src[k] == '{') {
                    size_t match = find_matching_delim(src, k, '{', '}');
                    if (match != std::string::npos) {
                        skip_positions.insert(match);
                    }
                    i = k + 1;
                    continue;
                }
                i = k;
                continue;
            }
        }
        out.push_back(src[i]);
        ++i;
    }
    return out;
}

// Detect whether preprocessed source uses warp/subgroup intrinsics requiring SIMD32.
bool source_uses_warp_ops(const std::string& src) {
    size_t i = 0;
    while (i < src.size()) {
        if (src[i] == '"' || src[i] == '\'') { i = skip_string_literal(src, i); continue; }
        if (src[i] == '/' && i + 1 < src.size()) {
            if (src[i + 1] == '/') { i = skip_line_comment(src, i); continue; }
            if (src[i + 1] == '*') { i = skip_block_comment(src, i); continue; }
        }
        if (is_ident_start(src[i])) {
            size_t start = i;
            while (i < src.size() && is_ident_char(src[i])) ++i;
            std::string tok = src.substr(start, i - start);
            if (tok.compare(0, 6, "__shfl") == 0 ||
                tok.compare(0, 8, "__ballot") == 0 ||
                tok.compare(0, 7, "__match") == 0 ||
                tok == "__any_sync" || tok == "__all_sync" ||
                tok == "__activemask" || tok == "__syncwarp" ||
                tok == "warpSize" ||
                tok.compare(0, 10, "sub_group_") == 0 ||
                tok.compare(0, 14, "get_sub_group_") == 0 ||
                tok.compare(0, 16, "intel_sub_group_") == 0) {
                return true;
            }
            continue;
        }
        ++i;
    }
    return false;
}

// Step 3: Token-aware CUDA qualifier, built-in, and cast rewriting.
std::string rewrite_tokens(const std::string& src, bool force_simd32) {
    std::string out;
    out.reserve(src.size() + src.size() / 4);

    size_t i = 0;
    while (i < src.size()) {
        if (src[i] == '"' || src[i] == '\'') {
            size_t next = skip_string_literal(src, i);
            out.append(src, i, next - i);
            i = next;
            continue;
        }
        if (src[i] == '/' && i + 1 < src.size()) {
            if (src[i + 1] == '/') {
                size_t next = skip_line_comment(src, i);
                out.append(src, i, next - i);
                i = next;
                continue;
            }
            if (src[i + 1] == '*') {
                size_t next = skip_block_comment(src, i);
                out.append(src, i, next - i);
                i = next;
                continue;
            }
        }

        if (is_ident_start(src[i])) {
            size_t start = i;
            while (i < src.size() && is_ident_char(src[i])) ++i;
            std::string tok = src.substr(start, i - start);

            // __host__ __device__ or __device__ __host__ -> static inline
            if (tok == "__host__" || tok == "__device__") {
                size_t j = skip_ws(src, i);
                if (j < src.size() && is_ident_start(src[j])) {
                    size_t k = j;
                    while (k < src.size() && is_ident_char(src[k])) ++k;
                    std::string next_tok = src.substr(j, k - j);
                    if ((tok == "__host__" && next_tok == "__device__") ||
                        (tok == "__device__" && next_tok == "__host__")) {
                        out += "static inline";
                        i = k;
                        continue;
                    }
                }
                if (tok == "__host__") {
                    i = skip_ws(src, i);
                    continue;
                }
                out += "static inline";
                continue;
            }

            if (tok == "__global__") {
                out += force_simd32
                    ? "__kernel __attribute__((intel_reqd_sub_group_size(32)))"
                    : "__kernel";
                continue;
            }
            if (tok == "__shared__") { out += "__local"; continue; }
            if (tok == "__constant__") { out += "__constant"; continue; }
            if (tok == "__forceinline__" || tok == "__inline__") { out += "inline"; continue; }
            if (tok == "__noinline__") { i = skip_ws(src, i); continue; }
            if (tok == "__restrict__" || tok == "__restrict") { out += "restrict"; continue; }
            if (tok == "nullptr") { out += "NULL"; continue; }
            if (tok == "atomicAdd") { out += "a770_atomic_add"; continue; }

            if (tok == "__launch_bounds__") {
                size_t j = skip_ws(src, i);
                if (j < src.size() && src[j] == '(') {
                    size_t close_p = find_matching_delim(src, j, '(', ')');
                    if (close_p != std::string::npos) {
                        i = skip_ws(src, close_p + 1);
                        continue;
                    }
                }
                continue;
            }

            if (tok == "__align__") {
                size_t j = skip_ws(src, i);
                if (j < src.size() && src[j] == '(') {
                    size_t close_p = find_matching_delim(src, j, '(', ')');
                    if (close_p != std::string::npos) {
                        out += "__attribute__((aligned(";
                        out.append(src, j + 1, close_p - j - 1);
                        out += ")))";
                        i = close_p + 1;
                        continue;
                    }
                }
            }

            // C++ casts -> C casts: static_cast<T>(e), reinterpret_cast<T>(e), const_cast<T>(e)
            if (tok == "static_cast" || tok == "reinterpret_cast" || tok == "const_cast") {
                size_t j = skip_ws(src, i);
                if (j < src.size() && src[j] == '<') {
                    size_t close_a = find_matching_delim(src, j, '<', '>');
                    if (close_a != std::string::npos) {
                        size_t lp = skip_ws(src, close_a + 1);
                        if (lp < src.size() && src[lp] == '(') {
                            size_t rp = find_matching_delim(src, lp, '(', ')');
                            if (rp != std::string::npos) {
                                std::string ty = src.substr(j + 1, close_a - j - 1);
                                std::string expr = src.substr(lp + 1, rp - lp - 1);
                                out += "((" + ty + ")(" + expr + "))";
                                i = rp + 1;
                                continue;
                            }
                        }
                    }
                }
            }

            // threadIdx/blockIdx/blockDim/gridDim .x/.y/.z
            const char* fn = nullptr;
            if (tok == "threadIdx") fn = "get_local_id";
            else if (tok == "blockIdx") fn = "get_group_id";
            else if (tok == "blockDim") fn = "get_local_size";
            else if (tok == "gridDim") fn = "get_num_groups";

            if (fn) {
                size_t j = skip_ws(src, i);
                if (j < src.size() && src[j] == '.') {
                    size_t k = skip_ws(src, j + 1);
                    if (k < src.size() && (src[k] == 'x' || src[k] == 'y' || src[k] == 'z') &&
                        (k + 1 >= src.size() || !is_ident_char(src[k + 1]))) {
                        char dim = (src[k] == 'x') ? '0' : (src[k] == 'y' ? '1' : '2');
                        out += std::string("((uint)") + fn + "(" + dim + "))";
                        i = k + 1;
                        continue;
                    }
                }
            }

            out += tok;
            continue;
        }

        out.push_back(src[i]);
        ++i;
    }
    return out;
}

std::string trim_copy(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

bool has_addr_space_qualifier(const std::string& param) {
    static const char* kQuals[] = {
        "__global", "__local", "__constant", "__private",
        "global", "local", "constant", "private"
    };
    for (const char* q : kQuals) {
        size_t qlen = std::strlen(q);
        size_t pos = 0;
        while ((pos = param.find(q, pos)) != std::string::npos) {
            bool left_ok = (pos == 0 || !is_ident_char(param[pos - 1]));
            bool right_ok = (pos + qlen >= param.size() || !is_ident_char(param[pos + qlen]));
            if (left_ok && right_ok) return true;
            pos += qlen;
        }
    }
    return false;
}

std::string qualify_kernel_params(
    const std::string& params_raw,
    const std::vector<std::string>& extra_local_params) {
    std::vector<std::string> parts;
    int depth = 0;
    size_t seg_start = 0;
    for (size_t i = 0; i < params_raw.size(); ++i) {
        char c = params_raw[i];
        if (c == '(' || c == '[' || c == '<') ++depth;
        else if (c == ')' || c == ']' || c == '>') --depth;
        else if (c == ',' && depth == 0) {
            parts.push_back(trim_copy(params_raw.substr(seg_start, i - seg_start)));
            seg_start = i + 1;
        }
    }
    std::string tail = trim_copy(params_raw.substr(seg_start));
    if (!tail.empty()) parts.push_back(tail);

    if (parts.size() == 1 && parts[0] == "void") {
        parts.clear();
    }

    for (auto& p : parts) {
        if (p.find('*') != std::string::npos && !has_addr_space_qualifier(p)) {
            p = "__global " + p;
        }
    }
    for (const auto& extra : extra_local_params) {
        parts.push_back(extra);
    }

    if (parts.empty()) return "";
    std::string res;
    for (size_t i = 0; i < parts.size(); ++i) {
        if (i > 0) res += ", ";
        res += parts[i];
    }
    return res;
}

// Hoist `extern __local <type> <name>[];` out of a kernel body into kernel params.
std::string hoist_dynamic_local_mem(
    const std::string& body,
    std::vector<std::string>& out_extra_params) {
    std::string out;
    out.reserve(body.size());
    std::string first_local_name;

    size_t pos = 0;
    while (pos < body.size()) {
        size_t semi = body.find(';', pos);
        if (semi == std::string::npos) {
            out.append(body, pos, body.size() - pos);
            break;
        }
        std::string stmt = body.substr(pos, semi - pos + 1);

        // Skip leading whitespace, comments, and opening/closing braces to locate declaration start.
        size_t s = 0;
        while (s < stmt.size()) {
            s = skip_ws(stmt, s);
            if (s < stmt.size() && (stmt[s] == '{' || stmt[s] == '}')) {
                ++s;
                continue;
            }
            if (s + 1 < stmt.size() && stmt[s] == '/' && stmt[s + 1] == '/') {
                s = skip_line_comment(stmt, s);
                continue;
            }
            if (s + 1 < stmt.size() && stmt[s] == '/' && stmt[s + 1] == '*') {
                s = skip_block_comment(stmt, s);
                continue;
            }
            break;
        }

        std::string prefix = stmt.substr(0, s);
        std::string t = trim_copy(stmt.substr(s));

        if (t.compare(0, 6, "extern") == 0 && t.size() > 6 && std::isspace(static_cast<unsigned char>(t[6]))) {
            size_t j = skip_ws(t, 6);
            if (t.compare(j, 7, "__local") == 0 && j + 7 < t.size() &&
                std::isspace(static_cast<unsigned char>(t[j + 7]))) {
                size_t lb = t.find('[', j + 7);
                size_t rb = (lb != std::string::npos) ? skip_ws(t, lb + 1) : std::string::npos;
                if (lb != std::string::npos && rb < t.size() && t[rb] == ']') {
                    std::string decl = trim_copy(t.substr(j + 7, lb - (j + 7)));
                    // Split into <type> <name>
                    size_t name_end = decl.size();
                    while (name_end > 0 && std::isspace(static_cast<unsigned char>(decl[name_end - 1]))) --name_end;
                    size_t name_start = name_end;
                    while (name_start > 0 && is_ident_char(decl[name_start - 1])) --name_start;
                    std::string type_part = trim_copy(decl.substr(0, name_start));
                    std::string name_part = decl.substr(name_start, name_end - name_start);
                    if (!type_part.empty() && !name_part.empty()) {
                        out += prefix;
                        if (first_local_name.empty()) {
                            first_local_name = name_part;
                            out_extra_params.push_back("__local " + type_part + "* " + name_part);
                            out += "/* hoisted dynamic smem: " + name_part + " */";
                        } else {
                            out += "__local " + type_part + "* " + name_part +
                                   " = (__local " + type_part + "*)" + first_local_name + ";";
                        }
                        pos = semi + 1;
                        continue;
                    }
                }
            }
        }
        out += stmt;
        pos = semi + 1;
    }
    return out;
}

// Step 4: For every `__kernel` definition, add `__global` to pointer params & hoist dynamic smem.
std::string rewrite_kernel_signatures(const std::string& src) {
    std::string out;
    out.reserve(src.size() + 256);

    size_t i = 0;
    while (i < src.size()) {
        if (src[i] == '"' || src[i] == '\'') {
            size_t next = skip_string_literal(src, i);
            out.append(src, i, next - i);
            i = next;
            continue;
        }
        if (src[i] == '/' && i + 1 < src.size()) {
            if (src[i + 1] == '/') {
                size_t next = skip_line_comment(src, i);
                out.append(src, i, next - i);
                i = next;
                continue;
            }
            if (src[i + 1] == '*') {
                size_t next = skip_block_comment(src, i);
                out.append(src, i, next - i);
                i = next;
                continue;
            }
        }

        if (is_ident_start(src[i]) && (i == 0 || !is_ident_char(src[i - 1])) &&
            src.compare(i, 8, "__kernel") == 0 &&
            (i + 8 >= src.size() || !is_ident_char(src[i + 8]))) {
            // Find opening '(' of parameter list before any ';' or '{', skipping __attribute__((...)).
            size_t lp = i + 8;
            while (lp < src.size() && src[lp] != '(' && src[lp] != ';' && src[lp] != '{') {
                if (src[lp] == '/' && lp + 1 < src.size() && src[lp + 1] == '/') {
                    lp = skip_line_comment(src, lp);
                    continue;
                }
                if (src[lp] == '/' && lp + 1 < src.size() && src[lp + 1] == '*') {
                    lp = skip_block_comment(src, lp);
                    continue;
                }
                if (is_ident_start(src[lp]) &&
                    src.compare(lp, 13, "__attribute__") == 0 &&
                    (lp + 13 >= src.size() || !is_ident_char(src[lp + 13]))) {
                    size_t attr_lp = skip_ws(src, lp + 13);
                    if (attr_lp < src.size() && src[attr_lp] == '(') {
                        size_t attr_rp = find_matching_delim(src, attr_lp, '(', ')');
                        if (attr_rp != std::string::npos) {
                            lp = attr_rp + 1;
                            continue;
                        }
                    }
                }
                ++lp;
            }
            if (lp < src.size() && src[lp] == '(') {
                size_t rp = find_matching_delim(src, lp, '(', ')');
                if (rp != std::string::npos) {
                    size_t body_open = skip_ws(src, rp + 1);
                    std::string params = src.substr(lp + 1, rp - lp - 1);
                    std::vector<std::string> extra_local;
                    std::string new_body;
                    size_t resume_pos = rp + 1;

                    if (body_open < src.size() && src[body_open] == '{') {
                        size_t body_close = find_matching_delim(src, body_open, '{', '}');
                        if (body_close != std::string::npos) {
                            std::string raw_body = src.substr(body_open + 1, body_close - body_open - 1);
                            new_body = src.substr(rp + 1, body_open - rp) +
                                       hoist_dynamic_local_mem(raw_body, extra_local) + "}";
                            resume_pos = body_close + 1;
                        }
                    }

                    out.append(src, i, lp + 1 - i);
                    out += qualify_kernel_params(params, extra_local);
                    out.push_back(')');
                    if (!new_body.empty()) {
                        out += new_body;
                    }
                    i = resume_pos;
                    continue;
                }
            }
        }

        out.push_back(src[i]);
        ++i;
    }
    return out;
}

std::string translate_cuda_to_ocl(
    const std::string& src,
    const std::unordered_map<std::string, std::string>& headers) {
    std::string expanded = expand_includes(src, headers);
    std::string no_ext = strip_extern_c(expanded);
    bool force_simd32 = source_uses_warp_ops(no_ext);
    std::string rewritten = rewrite_tokens(no_ext, force_simd32);
    std::string qualified = rewrite_kernel_signatures(rewritten);
    return std::string(kOpenCLPreamble) + qualified;
}

std::string translate_nvrtc_options(int numOptions, const char* const* options) {
    std::string ocl_opts = "-cl-std=CL2.0";
    bool fast_math = false;

    for (int i = 0; i < numOptions; ++i) {
        if (!options || !options[i]) continue;
        std::string opt = options[i];

        if (opt == "-use_fast_math" || opt == "--use_fast_math") {
            fast_math = true;
            continue;
        }
        if (opt.compare(0, 2, "-D") == 0 && opt.size() > 2) {
            ocl_opts += " " + opt;
            continue;
        }
        if (opt.compare(0, 2, "-I") == 0 && opt.size() > 2) {
            ocl_opts += " " + opt;
            continue;
        }
        if (opt.compare(0, 14, "--define-macro") == 0) {
            if (opt.size() > 15 && opt[14] == '=') {
                ocl_opts += " -D" + opt.substr(15);
            } else if (i + 1 < numOptions && options[i + 1]) {
                ocl_opts += " -D" + std::string(options[++i]);
            }
            continue;
        }
        if (opt.compare(0, 14, "--include-path") == 0) {
            if (opt.size() > 15 && opt[14] == '=') {
                ocl_opts += " -I" + opt.substr(15);
            } else if (i + 1 < numOptions && options[i + 1]) {
                ocl_opts += " -I" + std::string(options[++i]);
            }
            continue;
        }
        // Ignore CUDA-specific flags cleanly: -arch, --gpu-architecture, -std, -O*, --fmad, -diag-suppress, etc.
    }

    if (fast_math) {
        ocl_opts += " -cl-fast-relaxed-math -cl-mad-enable";
    }
    return ocl_opts;
}

std::string normalize_name_expr(const std::string& expr) {
    std::string s = trim_copy(expr);
    if (!s.empty() && s[0] == '&') s = trim_copy(s.substr(1));
    // Strip trailing whitespace
    return s;
}

// Safely invoke a770_ocloc_compile without crashing if cuda_a770_ptx.dll is absent.
int safe_ocloc_compile(
    const char* ocl_src,
    size_t ocl_len,
    const char* device_name,
    const char* options,
    uint8_t** out_bin,
    size_t* out_bin_size,
    char* err_buf,
    size_t err_buf_size) {
    HMODULE hmod = GetModuleHandleA("cuda_a770_ptx.dll");
    if (!hmod) {
        HMODULE self_mod = nullptr;
        if (GetModuleHandleExA(
                GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                    GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                reinterpret_cast<LPCSTR>(&safe_ocloc_compile),
                &self_mod) && self_mod) {
            char self_path[MAX_PATH];
            DWORD len = GetModuleFileNameA(self_mod, self_path, MAX_PATH);
            if (len > 0 && len < MAX_PATH) {
                char* slash = std::strrchr(self_path, '\\');
                if (!slash) slash = std::strrchr(self_path, '/');
                if (slash) {
                    std::string sibling(self_path, static_cast<size_t>(slash - self_path + 1));
                    sibling += "cuda_a770_ptx.dll";
                    hmod = LoadLibraryA(sibling.c_str());
                }
            }
        }
    }
    if (!hmod) {
        hmod = LoadLibraryA("cuda_a770_ptx.dll");
    }
    if (!hmod) {
        if (err_buf && err_buf_size > 0) {
            std::snprintf(err_buf, err_buf_size,
                          "cuda_a770_ptx.dll not available for ocloc validation compile");
        }
        return -100;
    }
    return a770_ocloc_compile(ocl_src, ocl_len, device_name, options,
                              out_bin, out_bin_size, err_buf, err_buf_size);
}

void safe_ptx_free(void* p) {
    if (!p) return;
    HMODULE hmod = GetModuleHandleA("cuda_a770_ptx.dll");
    if (!hmod) return;
    a770_ptx_free_buffer(p);
}

} // namespace

// =========================================================================
// Exported NVRTC C API
// =========================================================================

extern "C" {

const char* nvrtcGetErrorString(nvrtcResult result) {
    switch (result) {
        case NVRTC_SUCCESS: return "NVRTC_SUCCESS";
        case NVRTC_ERROR_OUT_OF_MEMORY: return "NVRTC_ERROR_OUT_OF_MEMORY";
        case NVRTC_ERROR_PROGRAM_CREATION_FAILURE: return "NVRTC_ERROR_PROGRAM_CREATION_FAILURE";
        case NVRTC_ERROR_INVALID_INPUT: return "NVRTC_ERROR_INVALID_INPUT";
        case NVRTC_ERROR_INVALID_PROGRAM: return "NVRTC_ERROR_INVALID_PROGRAM";
        case NVRTC_ERROR_INVALID_OPTION: return "NVRTC_ERROR_INVALID_OPTION";
        case NVRTC_ERROR_COMPILATION: return "NVRTC_ERROR_COMPILATION";
        case NVRTC_ERROR_BUILTIN_OPERATION_FAILURE: return "NVRTC_ERROR_BUILTIN_OPERATION_FAILURE";
        case NVRTC_ERROR_NO_NAME_EXPRESSIONS_AFTER_COMPILATION:
            return "NVRTC_ERROR_NO_NAME_EXPRESSIONS_AFTER_COMPILATION";
        case NVRTC_ERROR_NO_LOWERED_NAMES_BEFORE_COMPILATION:
            return "NVRTC_ERROR_NO_LOWERED_NAMES_BEFORE_COMPILATION";
        case NVRTC_ERROR_NAME_EXPRESSION_NOT_VALID: return "NVRTC_ERROR_NAME_EXPRESSION_NOT_VALID";
        case NVRTC_ERROR_INTERNAL_ERROR: return "NVRTC_ERROR_INTERNAL_ERROR";
        default: return "NVRTC_ERROR_UNKNOWN";
    }
}

nvrtcResult nvrtcVersion(int* major, int* minor) {
    if (!major || !minor) return NVRTC_ERROR_INVALID_INPUT;
    *major = kNvrtcMajor;
    *minor = kNvrtcMinor;
    return NVRTC_SUCCESS;
}

nvrtcResult nvrtcGetNumSupportedArchs(int* numArchs) {
    if (!numArchs) return NVRTC_ERROR_INVALID_INPUT;
    *numArchs = static_cast<int>(sizeof(kSupportedArchs) / sizeof(kSupportedArchs[0]));
    return NVRTC_SUCCESS;
}

nvrtcResult nvrtcGetSupportedArchs(int* supportedArchs) {
    if (!supportedArchs) return NVRTC_ERROR_INVALID_INPUT;
    constexpr int kCount = static_cast<int>(sizeof(kSupportedArchs) / sizeof(kSupportedArchs[0]));
    for (int i = 0; i < kCount; ++i) {
        supportedArchs[i] = kSupportedArchs[i];
    }
    return NVRTC_SUCCESS;
}

nvrtcResult nvrtcCreateProgram(
    nvrtcProgram* prog,
    const char* src,
    const char* name,
    int numHeaders,
    const char* const* headers,
    const char* const* includeNames) {
    if (!prog || !src || numHeaders < 0) return NVRTC_ERROR_INVALID_INPUT;
    if (numHeaders > 0 && (!headers || !includeNames)) return NVRTC_ERROR_INVALID_INPUT;
    try {
        auto* p = new _nvrtcProgram();
        p->src = src;
        p->name = name ? name : "default_program";
        for (int i = 0; i < numHeaders; ++i) {
            if (includeNames[i] && headers[i]) {
                p->headers[includeNames[i]] = headers[i];
            }
        }
        *prog = p;
        A770_TRACE("nvrtcCreateProgram name=%s len=%zu headers=%d",
                   p->name.c_str(), p->src.size(), numHeaders);
        return NVRTC_SUCCESS;
    } catch (...) {
        return NVRTC_ERROR_OUT_OF_MEMORY;
    }
}

nvrtcResult nvrtcDestroyProgram(nvrtcProgram* prog) {
    if (!prog || !*prog) return NVRTC_ERROR_INVALID_PROGRAM;
    try {
        delete *prog;
        *prog = nullptr;
        return NVRTC_SUCCESS;
    } catch (...) {
        return NVRTC_ERROR_INTERNAL_ERROR;
    }
}

nvrtcResult nvrtcAddNameExpression(nvrtcProgram prog, const char* const name_expression) {
    if (!prog) return NVRTC_ERROR_INVALID_PROGRAM;
    if (!name_expression) return NVRTC_ERROR_INVALID_INPUT;
    try {
        if (prog->compiled) return NVRTC_ERROR_NO_NAME_EXPRESSIONS_AFTER_COMPILATION;
        std::string expr = name_expression;
        prog->name_expressions.push_back(expr);
        return NVRTC_SUCCESS;
    } catch (...) {
        return NVRTC_ERROR_OUT_OF_MEMORY;
    }
}

nvrtcResult nvrtcGetLoweredName(
    nvrtcProgram prog,
    const char* const name_expression,
    const char** lowered_name) {
    if (!prog) return NVRTC_ERROR_INVALID_PROGRAM;
    if (!name_expression || !lowered_name) return NVRTC_ERROR_INVALID_INPUT;
    try {
        if (!prog->compiled) return NVRTC_ERROR_NO_LOWERED_NAMES_BEFORE_COMPILATION;
        auto it = prog->lowered_names.find(name_expression);
        if (it == prog->lowered_names.end()) return NVRTC_ERROR_NAME_EXPRESSION_NOT_VALID;
        *lowered_name = it->second.c_str();
        return NVRTC_SUCCESS;
    } catch (...) {
        return NVRTC_ERROR_INTERNAL_ERROR;
    }
}

nvrtcResult nvrtcCompileProgram(
    nvrtcProgram prog,
    int numOptions,
    const char* const* options) {
    if (!prog) return NVRTC_ERROR_INVALID_PROGRAM;
    if (numOptions < 0 || (numOptions > 0 && !options)) return NVRTC_ERROR_INVALID_INPUT;
    try {
        prog->compiled = false;
        prog->ptx.clear();
        prog->cubin.clear();
        prog->log.clear();
        prog->lowered_names.clear();

        std::string ocl_src = translate_cuda_to_ocl(prog->src, prog->headers);
        std::string ocl_opts = translate_nvrtc_options(numOptions, options);
        const char* device_name = a770::env_str("CUDA_A770_OCLOC_DEVICE", "dg2");

        A770_TRACE("nvrtcCompileProgram name=%s opts='%s' dev='%s' ocl_len=%zu",
                   prog->name.c_str(), ocl_opts.c_str(), device_name, ocl_src.size());

        uint8_t* bin = nullptr;
        size_t bin_size = 0;
        char err_buf[8192];
        err_buf[0] = '\0';

        // Pass size() + 1 so the null terminator is included in oclocInvoke's lenSources[0];
        // Intel ocloc64.dll reads past non-NUL-terminated buffers and throws UTF-8 errors.
        int rc = safe_ocloc_compile(ocl_src.c_str(), ocl_src.size() + 1,
                                    device_name, ocl_opts.c_str(),
                                    &bin, &bin_size, err_buf, sizeof(err_buf));
        if (rc != 0) {
            if (err_buf[0] != '\0') {
                prog->log = err_buf;
            } else {
                prog->log = "ocloc compilation failed with error code " + std::to_string(rc);
            }
            if (rc == -100) {
                A770_WARN("nvrtcCompileProgram: %s", prog->log.c_str());
                return NVRTC_ERROR_INTERNAL_ERROR;
            }
            return NVRTC_ERROR_COMPILATION;
        }

        if (bin && bin_size > 0) {
            prog->cubin.assign(bin, bin + bin_size);
            safe_ptx_free(bin);
        }

        if (err_buf[0] != '\0') {
            prog->log = err_buf;
        }

        prog->ptx = std::string(kOclMarker) + ocl_src;
        for (const auto& expr : prog->name_expressions) {
            prog->lowered_names[expr] = normalize_name_expr(expr);
        }
        prog->compiled = true;
        return NVRTC_SUCCESS;
    } catch (const std::exception& e) {
        prog->log = std::string("nvrtc internal error: ") + e.what();
        return NVRTC_ERROR_INTERNAL_ERROR;
    } catch (...) {
        prog->log = "nvrtc internal error: unknown exception";
        return NVRTC_ERROR_INTERNAL_ERROR;
    }
}

nvrtcResult nvrtcGetPTXSize(nvrtcProgram prog, size_t* ptxSizeRet) {
    if (!prog) return NVRTC_ERROR_INVALID_PROGRAM;
    if (!ptxSizeRet) return NVRTC_ERROR_INVALID_INPUT;
    if (!prog->compiled) return NVRTC_ERROR_INVALID_PROGRAM;
    *ptxSizeRet = prog->ptx.size() + 1;
    return NVRTC_SUCCESS;
}

nvrtcResult nvrtcGetPTX(nvrtcProgram prog, char* ptx) {
    if (!prog) return NVRTC_ERROR_INVALID_PROGRAM;
    if (!ptx) return NVRTC_ERROR_INVALID_INPUT;
    if (!prog->compiled) return NVRTC_ERROR_INVALID_PROGRAM;
    std::memcpy(ptx, prog->ptx.c_str(), prog->ptx.size() + 1);
    return NVRTC_SUCCESS;
}

nvrtcResult nvrtcGetCUBINSize(nvrtcProgram prog, size_t* cubinSizeRet) {
    if (!prog) return NVRTC_ERROR_INVALID_PROGRAM;
    if (!cubinSizeRet) return NVRTC_ERROR_INVALID_INPUT;
    if (!prog->compiled) return NVRTC_ERROR_INVALID_PROGRAM;
    // Return the null-terminated A770_OCL_SOURCE text rather than the raw ZeBin ELF
    // so cuModuleLoadData can cache it via SHA-256 and retain exact kernel param metadata
    // (unblocks consumers such as CuPy RawKernel that request CUBIN and pass it to cuModuleLoadData).
    *cubinSizeRet = prog->ptx.size() + 1;
    return NVRTC_SUCCESS;
}

nvrtcResult nvrtcGetCUBIN(nvrtcProgram prog, char* cubin) {
    if (!prog) return NVRTC_ERROR_INVALID_PROGRAM;
    if (!cubin) return NVRTC_ERROR_INVALID_INPUT;
    if (!prog->compiled) return NVRTC_ERROR_INVALID_PROGRAM;
    std::memcpy(cubin, prog->ptx.c_str(), prog->ptx.size() + 1);
    return NVRTC_SUCCESS;
}

nvrtcResult nvrtcGetProgramLogSize(nvrtcProgram prog, size_t* logSizeRet) {
    if (!prog) return NVRTC_ERROR_INVALID_PROGRAM;
    if (!logSizeRet) return NVRTC_ERROR_INVALID_INPUT;
    *logSizeRet = prog->log.size() + 1;
    return NVRTC_SUCCESS;
}

nvrtcResult nvrtcGetProgramLog(nvrtcProgram prog, char* log) {
    if (!prog) return NVRTC_ERROR_INVALID_PROGRAM;
    if (!log) return NVRTC_ERROR_INVALID_INPUT;
    std::memcpy(log, prog->log.c_str(), prog->log.size() + 1);
    return NVRTC_SUCCESS;
}

} // extern "C"
