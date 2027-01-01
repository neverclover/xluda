#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include "cuda_a770/a770_log.h"
#include "cuda_a770/bounded_lru.h"
#include "cuda_a770/a770_ptx_abi.h"

#include "clang_cuda_headers_embed.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <mutex>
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
    std::string ptx;                // Real NVIDIA PTX text (clang path) or legacy /* A770_OCL_SOURCE */ OpenCL C text
    std::vector<uint8_t> cubin;     // Native Intel DG2 binary from ocloc64.dll
    std::string log;

    std::vector<std::string> name_expressions;
    std::unordered_map<std::string, std::string> lowered_names;
};

// =========================================================================
// Legacy CUDA C++ -> OpenCL C 2.0 fallback preamble & helpers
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

// =========================================================================
// Offline CUDA C++ -> real NVIDIA PTX via Clang/LLVM NVPTX frontend
// =========================================================================

std::string get_env_string(const char* name) {
    if (!name || !*name) return "";
    DWORD n = GetEnvironmentVariableA(name, nullptr, 0);
    if (n == 0) return "";
    std::vector<char> buf(static_cast<size_t>(n) + 1, 0);
    DWORD got = GetEnvironmentVariableA(name, buf.data(), n + 1);
    if (got == 0 || got >= n + 1) return "";
    return std::string(buf.data(), got);
}

std::string to_slashes(std::string s) {
    for (char& c : s) {
        if (c == '\\') c = '/';
    }
    while (s.size() > 1 && s.back() == '/') s.pop_back();
    return s;
}

bool is_regular_file(const std::string& p) {
    if (p.empty()) return false;
    DWORD a = GetFileAttributesA(p.c_str());
    return a != INVALID_FILE_ATTRIBUTES && !(a & FILE_ATTRIBUTE_DIRECTORY);
}

bool is_existing_dir(const std::string& p) {
    if (p.empty()) return false;
    DWORD a = GetFileAttributesA(p.c_str());
    return a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_DIRECTORY);
}

bool write_file_bytes(const std::string& path, const void* data, size_t len) {
    HANDLE h = CreateFileA(path.c_str(), GENERIC_WRITE, FILE_SHARE_READ, nullptr,
                           CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    bool ok = true;
    size_t written_total = 0;
    while (written_total < len) {
        DWORD chunk = static_cast<DWORD>(std::min<size_t>(len - written_total, 1u << 20));
        DWORD wrote = 0;
        if (!WriteFile(h, static_cast<const uint8_t*>(data) + written_total, chunk, &wrote, nullptr) || wrote == 0) {
            ok = false;
            break;
        }
        written_total += wrote;
    }
    CloseHandle(h);
    return ok;
}

bool write_text_atomic(const std::string& path, const std::string& content) {
    std::string tmp = path + ".tmp." + std::to_string(GetCurrentProcessId());
    if (!write_file_bytes(tmp, content.data(), content.size())) return false;
    if (MoveFileExA(tmp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING)) return true;
    DeleteFileA(tmp.c_str());
    return write_file_bytes(path, content.data(), content.size());
}

bool read_file_text(const std::string& path, std::string& out, size_t max_bytes = 32u << 20) {
    out.clear();
    HANDLE h = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                           OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    LARGE_INTEGER sz{};
    if (!GetFileSizeEx(h, &sz) || sz.QuadPart < 0 || static_cast<unsigned long long>(sz.QuadPart) > max_bytes) {
        CloseHandle(h);
        return false;
    }
    size_t total = static_cast<size_t>(sz.QuadPart);
    out.resize(total);
    size_t read_total = 0;
    while (read_total < total) {
        DWORD chunk = static_cast<DWORD>(std::min<size_t>(total - read_total, 1u << 20));
        DWORD got = 0;
        if (!ReadFile(h, out.data() + read_total, chunk, &got, nullptr) || got == 0) break;
        read_total += got;
    }
    CloseHandle(h);
    out.resize(read_total);
    return true;
}

std::string quote_win_arg(const std::string& s) {
    std::string q;
    q.reserve(s.size() + 2);
    q.push_back('"');
    size_t slashes = 0;
    for (char c : s) {
        if (c == '\\') {
            ++slashes;
            continue;
        }
        if (c == '"') {
            q.append(slashes * 2 + 1, '\\');
            q.push_back('"');
            slashes = 0;
            continue;
        }
        if (slashes) {
            q.append(slashes, '\\');
            slashes = 0;
        }
        q.push_back(c);
    }
    if (slashes) q.append(slashes * 2, '\\');
    q.push_back('"');
    return q;
}

struct ProcessRunResult {
    bool spawned = false;
    bool timed_out = false;
    DWORD exit_code = 0;
    DWORD win32_error = 0;
    std::string output;
};

ProcessRunResult run_clang_process(const std::string& exe,
                                   const std::vector<std::string>& args,
                                   const std::string& work_dir,
                                   const std::string& log_path,
                                   DWORD timeout_ms) {
    ProcessRunResult res;
    std::string cmdline = quote_win_arg(exe);
    for (const auto& a : args) {
        cmdline.push_back(' ');
        cmdline += quote_win_arg(a);
    }

    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;
    HANDLE hLog = CreateFileA(log_path.c_str(), GENERIC_WRITE,
                              FILE_SHARE_READ | FILE_SHARE_WRITE,
                              &sa, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (hLog == INVALID_HANDLE_VALUE) {
        res.win32_error = GetLastError();
        return res;
    }
    HANDLE hNul = CreateFileA("NUL", GENERIC_READ,
                              FILE_SHARE_READ | FILE_SHARE_WRITE,
                              &sa, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);

    STARTUPINFOA si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = hNul != INVALID_HANDLE_VALUE ? hNul : GetStdHandle(STD_INPUT_HANDLE);
    si.hStdOutput = hLog;
    si.hStdError = hLog;
    PROCESS_INFORMATION pi{};
    std::vector<char> cmd_buf(cmdline.begin(), cmdline.end());
    cmd_buf.push_back('\0');

    BOOL created = CreateProcessA(exe.c_str(), cmd_buf.data(), nullptr, nullptr, TRUE,
                                  CREATE_NO_WINDOW, nullptr, work_dir.c_str(), &si, &pi);
    DWORD create_err = created ? 0 : GetLastError();
    if (hNul != INVALID_HANDLE_VALUE) CloseHandle(hNul);

    if (!created) {
        CloseHandle(hLog);
        res.win32_error = create_err;
        return res;
    }

    res.spawned = true;
    DWORD wait_rc = WaitForSingleObject(pi.hProcess, timeout_ms);
    if (wait_rc == WAIT_TIMEOUT) {
        res.timed_out = true;
        TerminateProcess(pi.hProcess, 1);
        WaitForSingleObject(pi.hProcess, 5000);
    }
    DWORD exit_code = 1;
    if (GetExitCodeProcess(pi.hProcess, &exit_code)) {
        res.exit_code = exit_code;
    }
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    CloseHandle(hLog);

    std::string log_text;
    if (read_file_text(log_path, log_text, 4u << 20)) {
        res.output = std::move(log_text);
    }
    return res;
}

bool ensure_embedded_clang_headers(std::string& out_dir) {
    static std::mutex mtx;
    static std::string cached_dir;
    std::lock_guard<std::mutex> lock(mtx);
    if (!cached_dir.empty() && is_regular_file(cached_dir + "/a770_cuda_clang_wrapper.h")) {
        out_dir = cached_dir;
        return true;
    }

    uint64_t h1 = 14695981039346656037ull;
    std::vector<std::string> contents(a770_nvrtc_embed::kNumHeaders);
    for (size_t i = 0; i < a770_nvrtc_embed::kNumHeaders; ++i) {
        contents[i] = a770_nvrtc_embed::materialize(*a770_nvrtc_embed::kAllHeaders[i]);
        for (char ch : contents[i]) {
            h1 ^= static_cast<uint8_t>(ch);
            h1 *= 1099511628211ull;
        }
    }
    char hexbuf[32];
    std::snprintf(hexbuf, sizeof(hexbuf), "%016llx", static_cast<unsigned long long>(h1));

    char temp_buf[MAX_PATH * 2] = {0};
    DWORD tlen = GetTempPathA(MAX_PATH * 2, temp_buf);
    if (tlen == 0 || tlen >= MAX_PATH * 2) return false;
    std::string temp_root = to_slashes(temp_buf);
    std::string dir = temp_root + "/a770_nvrtc_clang_" + hexbuf;
    std::error_code ec;
    std::filesystem::create_directories(std::filesystem::path(dir), ec);

    for (size_t i = 0; i < a770_nvrtc_embed::kNumHeaders; ++i) {
        const auto* eh = a770_nvrtc_embed::kAllHeaders[i];
        const std::string& content = contents[i];
        std::string fp = dir + "/" + eh->filename;
        bool need_write = true;
        WIN32_FILE_ATTRIBUTE_DATA fad{};
        if (GetFileAttributesExA(fp.c_str(), GetFileExInfoStandard, &fad)) {
            unsigned long long fsz = (static_cast<unsigned long long>(fad.nFileSizeHigh) << 32) | fad.nFileSizeLow;
            if (fsz == content.size()) need_write = false;
        }
        if (need_write && !write_text_atomic(fp, content)) {
            return false;
        }
    }
    cached_dir = dir;
    out_dir = dir;
    return true;
}

int parse_cuda_version_from_header(const std::string& include_dir) {
    std::string txt;
    if (!read_file_text(to_slashes(include_dir) + "/cuda.h", txt, 1u << 20)) return 0;
    size_t pos = txt.find("CUDA_VERSION");
    while (pos != std::string::npos) {
        size_t line_start = txt.rfind('\n', pos);
        line_start = (line_start == std::string::npos) ? 0 : line_start + 1;
        size_t ls = skip_ws(txt, line_start);
        if (ls < pos && txt.compare(ls, 6, "#define") == 0) {
            size_t p = pos + std::strlen("CUDA_VERSION");
            p = skip_ws(txt, p);
            int v = 0;
            while (p < txt.size() && std::isdigit(static_cast<unsigned char>(txt[p]))) {
                v = v * 10 + (txt[p++] - '0');
            }
            if (v > 0) return v;
        }
        pos = txt.find("CUDA_VERSION", pos + 12);
    }
    return 0;
}

struct CudaSdkCandidate {
    std::string include_dir;
    std::string libdevice_bc;
    int cuda_version = 0;
    int priority = 100;
};

void expand_env_glob_dirs(const std::string& base_dir,
                         const std::string& rel_pattern,
                         std::vector<std::string>& out_dirs) {
    std::string rel = rel_pattern;
    for (char& c : rel) if (c == '\\') c = '/';
    size_t slash = rel.find('/');
    std::string first_seg = (slash == std::string::npos) ? rel : rel.substr(0, slash);
    std::string tail = (slash == std::string::npos) ? "" : rel.substr(slash);
    std::string base = to_slashes(base_dir);
    size_t star = first_seg.find('*');
    if (star == std::string::npos) {
        std::string d = base + "/" + first_seg + tail;
        if (is_existing_dir(d)) out_dirs.push_back(d);
        return;
    }
    std::string lit_prefix = first_seg.substr(0, star);
    std::string search = base + "/" + lit_prefix + "*";
    WIN32_FIND_DATAA fd{};
    HANDLE hf = FindFirstFileA(search.c_str(), &fd);
    if (hf == INVALID_HANDLE_VALUE) return;
    do {
        if (!(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) continue;
        std::string nm = fd.cFileName;
        if (nm == "." || nm == "..") continue;
        if (nm.compare(0, lit_prefix.size(), lit_prefix) != 0) continue;
        std::string full = base + "/" + nm + tail;
        if (is_existing_dir(full)) out_dirs.push_back(full);
    } while (FindNextFileA(hf, &fd));
    FindClose(hf);
}

void collect_cuda_sdk_candidates(int numOptions, const char* const* options,
                                 std::vector<CudaSdkCandidate>& out) {
    std::vector<CudaSdkCandidate> raw;

    auto try_add = [&](const std::string& inc_raw,
                      const std::string& lib_raw,
                      int priority) {
        if (inc_raw.empty()) return;
        std::string inc = to_slashes(std::filesystem::path(inc_raw).lexically_normal().string());
        std::string lib = lib_raw;
        if (!lib.empty()) {
            lib = to_slashes(std::filesystem::path(lib).lexically_normal().string());
        } else {
            std::vector<std::string> guesses = {
                to_slashes((std::filesystem::path(inc) / ".." / "nvvm" / "libdevice" / "libdevice.10.bc").lexically_normal().string()),
                to_slashes((std::filesystem::path(inc) / ".." / "lib" / "libdevice.10.bc").lexically_normal().string()),
            };
            const char* env_lib = "CUDA_A770_NVRTC_LIBDEVICE";
            std::string env_lib_val = get_env_string(env_lib);
            if (!env_lib_val.empty() && is_regular_file(env_lib_val)) guesses.insert(guesses.begin(), env_lib_val);
            for (const auto& g : guesses) {
                if (is_regular_file(g)) { lib = g; break; }
            }
        }
        if (!is_regular_file(inc + "/cuda_runtime.h") ||
            !is_regular_file(inc + "/cuda.h") ||
            lib.empty() || !is_regular_file(lib)) {
            return;
        }
        for (const auto& c : raw) {
            if (c.include_dir == inc) return;
        }
        CudaSdkCandidate c;
        c.include_dir = inc;
        c.libdevice_bc = lib;
        c.cuda_version = parse_cuda_version_from_header(inc);
        c.priority = priority;
        raw.push_back(c);
    };

    try_add(get_env_string("CUDA_A770_NVRTC_CUDA_INCLUDE"),
            get_env_string("CUDA_A770_NVRTC_LIBDEVICE"), 0);

    std::string cuda_path = get_env_string("CUDA_PATH");
    if (!cuda_path.empty()) {
        try_add(cuda_path + "/include", cuda_path + "/nvvm/libdevice/libdevice.10.bc", 10);
    }

    for (int i = 0; i < numOptions; ++i) {
        if (!options || !options[i]) continue;
        std::string opt = options[i];
        std::string inc;
        if (opt.compare(0, 2, "-I") == 0 && opt.size() > 2) inc = opt.substr(2);
        else if (opt == "-I" && i + 1 < numOptions && options[i + 1]) inc = options[i + 1];
        else if (opt.compare(0, 14, "--include-path") == 0) {
            if (opt.size() > 15 && opt[14] == '=') inc = opt.substr(15);
            else if (i + 1 < numOptions && options[i + 1]) inc = options[i + 1];
        }
        if (!inc.empty() && is_regular_file(to_slashes(inc) + "/cuda_runtime.h")) {
            try_add(inc, "", 20);
        }
    }

    std::vector<std::string> site_roots;
    char exe_buf[MAX_PATH] = {0};
    DWORD elen = GetModuleFileNameA(nullptr, exe_buf, MAX_PATH);
    if (elen > 0 && elen < MAX_PATH) {
        std::string exe_path = to_slashes(std::string(exe_buf, elen));
        std::string dir = to_slashes(std::filesystem::path(exe_path).parent_path().string());
        for (int up = 0; up < 3 && !dir.empty(); ++up) {
            site_roots.push_back(dir + "/Lib/site-packages");
            site_roots.push_back(dir + "/site-packages");
            std::filesystem::path parent = std::filesystem::path(dir).parent_path();
            std::string next_dir = to_slashes(parent.string());
            if (next_dir == dir) break;
            dir = next_dir;
        }
    }

    std::vector<std::string> triton_incs;
    std::vector<std::string> runtime_incs;

    for (const auto& sr : site_roots) {
        triton_incs.push_back(sr + "/triton/backends/nvidia/include");
        runtime_incs.push_back(sr + "/nvidia/cuda_runtime/include");
    }

    std::vector<std::string> conda_bases = {
        "C:/ProgramData/miniconda3",
        "C:/ProgramData/anaconda3"
    };
    std::string progdata = get_env_string("PROGRAMDATA");
    std::string userprof = get_env_string("USERPROFILE");
    if (!progdata.empty()) {
        conda_bases.push_back(to_slashes(progdata) + "/miniconda3");
        conda_bases.push_back(to_slashes(progdata) + "/anaconda3");
    }
    if (!userprof.empty()) {
        conda_bases.push_back(to_slashes(userprof) + "/miniconda3");
        conda_bases.push_back(to_slashes(userprof) + "/anaconda3");
    }

    for (const auto& cb : conda_bases) {
        std::vector<std::string> env_dirs;
        expand_env_glob_dirs(cb + "/envs", "*", env_dirs);
        env_dirs.push_back(cb);
        for (const auto& ed : env_dirs) {
            triton_incs.push_back(ed + "/Lib/site-packages/triton/backends/nvidia/include");
            runtime_incs.push_back(ed + "/Lib/site-packages/nvidia/cuda_runtime/include");
        }
    }

    for (const auto& ti : triton_incs) {
        try_add(ti, ti + "/../lib/libdevice.10.bc", 40);
    }
    for (const auto& ri : runtime_incs) {
        try_add(ri, ri + "/../cuda_nvcc/nvvm/libdevice/libdevice.10.bc", 50);
    }

    std::vector<std::string> cuda_toolkit_dirs;
    expand_env_glob_dirs("C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA", "v*/include", cuda_toolkit_dirs);
    for (const auto& td : cuda_toolkit_dirs) {
        std::string parent = to_slashes(std::filesystem::path(td).parent_path().string());
        try_add(td, parent + "/nvvm/libdevice/libdevice.10.bc", 30);
    }

    std::stable_sort(raw.begin(), raw.end(), [](const CudaSdkCandidate& a, const CudaSdkCandidate& b) {
        bool a12 = (a.cuda_version >= 12000 && a.cuda_version < 13000);
        bool b12 = (b.cuda_version >= 12000 && b.cuda_version < 13000);
        if (a12 != b12) return a12 > b12;
        return a.priority < b.priority;
    });

    out.clear();
    for (size_t i = 0; i < raw.size() && i < 16; ++i) out.push_back(raw[i]);
}

void collect_clang_compilers(std::vector<std::string>& out) {
    out.clear();
    auto add_exe = [&](const std::string& p) {
        if (p.empty()) return;
        std::string norm = to_slashes(std::filesystem::path(p).lexically_normal().string());
        if (!is_regular_file(norm)) return;
        for (const auto& e : out) {
            if (_stricmp(e.c_str(), norm.c_str()) == 0) return;
        }
        out.push_back(norm);
    };

    add_exe(get_env_string("CUDA_A770_NVRTC_CLANGXX"));
    add_exe(get_env_string("CUDA_A770_NVRTC_CLANG"));

    auto search_path = [&](const char* name) {
        char buf[MAX_PATH] = {0};
        DWORD n = SearchPathA(nullptr, name, nullptr, MAX_PATH, buf, nullptr);
        if (n > 0 && n < MAX_PATH) add_exe(buf);
    };
    search_path("clang++.exe");
    search_path("clang.exe");

    add_exe("C:/Program Files (x86)/Intel/oneAPI/compiler/latest/bin/compiler/clang++.exe");
    add_exe("C:/Program Files (x86)/Intel/oneAPI/compiler/latest/bin/clang++.exe");
    add_exe("C:/Program Files (x86)/Intel/oneAPI/compiler/latest/bin/icpx.exe");
    add_exe("C:/Program Files/LLVM/bin/clang++.exe");
}

std::string lower_copy(const std::string& s) {
    std::string r = s;
    for (char& c : r) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return r;
}

std::string map_nvrtc_std_to_clang(const std::string& raw_std) {
    std::string s = lower_copy(raw_std);
    if (s.find("c++20") != std::string::npos || s.find("20") != std::string::npos) return "c++20";
    return "c++17";
}

void parse_nvrtc_options_for_clang(int numOptions, const char* const* options,
                                   std::string& arch_digits,
                                   std::string& std_flag,
                                   std::vector<std::string>& inc_dirs,
                                   std::vector<std::string>& defs) {
    arch_digits = "86";
    std_flag = "c++17";
    auto set_arch = [&](const std::string& val) {
        std::string v = val;
        size_t pos = std::string::npos;
        if (v.rfind("sm_", 0) == 0) pos = 3;
        else if (v.rfind("compute_", 0) == 0) pos = 8;
        else if (!v.empty() && std::isdigit(static_cast<unsigned char>(v[0]))) pos = 0;
        if (pos != std::string::npos) {
            std::string digits;
            while (pos < v.size() && std::isdigit(static_cast<unsigned char>(v[pos]))) digits.push_back(v[pos++]);
            if (digits.size() >= 2 && digits.size() <= 3) arch_digits = digits;
        }
    };

    for (int i = 0; i < numOptions; ++i) {
        if (!options || !options[i]) continue;
        std::string opt = options[i];
        if (opt == "-I" && i + 1 < numOptions && options[i + 1]) {
            inc_dirs.push_back(to_slashes(options[++i]));
        } else if (opt.compare(0, 2, "-I") == 0 && opt.size() > 2) {
            inc_dirs.push_back(to_slashes(opt.substr(2)));
        } else if (opt.compare(0, 14, "--include-path") == 0) {
            if (opt.size() > 15 && opt[14] == '=') inc_dirs.push_back(to_slashes(opt.substr(15)));
            else if (i + 1 < numOptions && options[i + 1]) inc_dirs.push_back(to_slashes(options[++i]));
        } else if (opt == "-D" && i + 1 < numOptions && options[i + 1]) {
            defs.push_back("-D" + std::string(options[++i]));
        } else if (opt.compare(0, 2, "-D") == 0 && opt.size() > 2) {
            defs.push_back(opt);
        } else if (opt.compare(0, 14, "--define-macro") == 0) {
            if (opt.size() > 15 && opt[14] == '=') defs.push_back("-D" + opt.substr(15));
            else if (i + 1 < numOptions && options[i + 1]) defs.push_back("-D" + std::string(options[++i]));
        } else if (opt.compare(0, 2, "-U") == 0 && opt.size() > 2) {
            defs.push_back(opt);
        } else if (opt == "-arch" && i + 1 < numOptions && options[i + 1]) {
            set_arch(options[++i]);
        } else if (opt.compare(0, 6, "-arch=") == 0) {
            set_arch(opt.substr(6));
        } else if (opt.compare(0, 18, "--gpu-architecture") == 0) {
            if (opt.size() > 18 && opt[18] == '=') set_arch(opt.substr(19));
            else if (i + 1 < numOptions && options[i + 1]) set_arch(options[++i]);
        } else if (opt == "-std" && i + 1 < numOptions && options[i + 1]) {
            std_flag = map_nvrtc_std_to_clang(options[++i]);
        } else if (opt.compare(0, 5, "-std=") == 0) {
            std_flag = map_nvrtc_std_to_clang(opt.substr(5));
        } else if (opt.compare(0, 6, "--std=") == 0) {
            std_flag = map_nvrtc_std_to_clang(opt.substr(6));
        }
    }
}

bool is_plausible_ptx(const std::string& ptx) {
    return !ptx.empty() &&
           ptx.find(".version") != std::string::npos &&
           ptx.find(".target") != std::string::npos &&
           ptx.find('\0') == std::string::npos;
}

uint64_t fnv1a64(const std::string& s, uint64_t seed) {
    uint64_t h = seed;
    for (unsigned char c : s) {
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ull;
    }
    return h;
}

bool try_compile_nvrtc_source_clang(
    const std::string& src,
    const std::unordered_map<std::string, std::string>& headers,
    int numOptions,
    const char* const* options,
    std::string& out_ptx,
    std::string& out_log) {
    out_ptx.clear();
    out_log.clear();
    std::string backend_env = lower_copy(get_env_string("CUDA_A770_NVRTC_BACKEND"));
    if (backend_env == "legacy") return false;

    std::string arch_digits, std_flag;
    std::vector<std::string> inc_dirs, defs;
    parse_nvrtc_options_for_clang(numOptions, options, arch_digits, std_flag, inc_dirs, defs);

    std::vector<std::string> compilers;
    collect_clang_compilers(compilers);

    std::string key_material;
    key_material.reserve(src.size() + 1024);
    key_material.append(src);
    key_material.push_back('\0');
    std::vector<std::string> hkeys;
    hkeys.reserve(headers.size());
    for (const auto& kv : headers) hkeys.push_back(kv.first);
    std::sort(hkeys.begin(), hkeys.end());
    for (const auto& hk : hkeys) {
        key_material.append(hk);
        key_material.push_back('\0');
        key_material.append(headers.at(hk));
        key_material.push_back('\0');
    }
    for (int i = 0; i < numOptions; ++i) {
        if (options && options[i]) {
            key_material.append(options[i]);
        }
        key_material.push_back('\0');
    }
    key_material.append("arch_digits\0", 12);
    key_material.append(arch_digits);
    key_material.push_back('\0');
    key_material.append(std_flag);
    key_material.push_back('\0');
    {
        std::vector<std::string> sorted_compilers = compilers;
        std::sort(sorted_compilers.begin(), sorted_compilers.end());
        sorted_compilers.erase(std::unique(sorted_compilers.begin(), sorted_compilers.end()), sorted_compilers.end());
        for (const auto& cp : sorted_compilers) {
            key_material.append(cp);
            key_material.push_back('\0');
        }
    }
    char key_hex[40];
    std::snprintf(key_hex, sizeof(key_hex), "%016llx%016llx",
                  static_cast<unsigned long long>(fnv1a64(key_material, 14695981039346656037ull)),
                  static_cast<unsigned long long>(fnv1a64(key_material, 0x9e3779b97f4a7c15ull)));

    static std::mutex cache_mtx;
    static a770::BoundedLru<std::string, std::string> ptx_cache(256, 64);
    static std::string last_compiler;
    static std::string last_sdk_include;
    {
        std::lock_guard<std::mutex> lock(cache_mtx);
        std::string cached_ptx;
        if (ptx_cache.try_get(key_hex, &cached_ptx)) {
            out_ptx = std::move(cached_ptx);
            return true;
        }
    }

    std::string support_dir;
    if (!ensure_embedded_clang_headers(support_dir)) {
        out_log = "Failed to materialize embedded clang CUDA support headers";
        return false;
    }

    std::vector<CudaSdkCandidate> sdks;
    collect_cuda_sdk_candidates(numOptions, options, sdks);
    if (compilers.empty() || sdks.empty()) {
        out_log = "No clang NVPTX compiler or matching CUDA headers/libdevice found (compilers=" +
                  std::to_string(compilers.size()) + ", cuda_sdks=" + std::to_string(sdks.size()) + ")";
        return false;
    }

    {
        std::lock_guard<std::mutex> lock(cache_mtx);
        if (!last_compiler.empty()) {
            for (auto it = compilers.begin(); it != compilers.end(); ++it) {
                if (_stricmp(it->c_str(), last_compiler.c_str()) == 0) {
                    std::rotate(compilers.begin(), it, it + 1);
                    break;
                }
            }
        }
        if (!last_sdk_include.empty()) {
            for (auto it = sdks.begin(); it != sdks.end(); ++it) {
                if (it->include_dir == last_sdk_include) {
                    std::rotate(sdks.begin(), it, it + 1);
                    break;
                }
            }
        }
    }

    char temp_buf[MAX_PATH * 2] = {0};
    if (GetTempPathA(MAX_PATH * 2, temp_buf) == 0) return false;
    std::string temp_root = to_slashes(temp_buf);
    static std::atomic<unsigned long long> job_counter{1};

    std::string best_compile_log;
    int max_compilers = std::min<int>(static_cast<int>(compilers.size()), 4);
    int max_sdks = std::min<int>(static_cast<int>(sdks.size()), 4);
    int attempts = 0;
    const int kMaxAttempts = 8;

    for (int ci = 0; ci < max_compilers && attempts < kMaxAttempts; ++ci) {
        const std::string& comp = compilers[ci];
        for (int si = 0; si < max_sdks && attempts < kMaxAttempts; ++si) {
            const CudaSdkCandidate& sdk = sdks[si];
            ++attempts;

            unsigned long long seq = job_counter.fetch_add(1);
            std::string job_dir = temp_root + "/a770_nvrtc_job_" +
                                  std::to_string(GetCurrentProcessId()) + "_" + std::to_string(seq);
            std::error_code ec;
            std::filesystem::create_directories(std::filesystem::path(job_dir), ec);
            if (ec) continue;

            auto cleanup = [&]() {
                std::error_code r_ec;
                std::filesystem::remove_all(std::filesystem::path(job_dir), r_ec);
            };

            std::string cu_path = job_dir + "/input.cu";
            std::string cu_body = src;
            if (cu_body.empty() || cu_body.back() != '\n') cu_body.push_back('\n');
            if (!write_file_bytes(cu_path, cu_body.data(), cu_body.size())) {
                cleanup();
                continue;
            }

            bool have_vhdr = !headers.empty();
            std::string vhdr_root = job_dir + "/vhdr";
            for (const auto& kv : headers) {
                if (kv.first.find("..") != std::string::npos) continue;
                std::string hp = vhdr_root + "/" + to_slashes(kv.first);
                std::error_code h_ec;
                std::filesystem::create_directories(std::filesystem::path(hp).parent_path(), h_ec);
                write_file_bytes(hp, kv.second.data(), kv.second.size());
            }

            std::vector<std::string> args;
            std::string comp_name = lower_copy(std::filesystem::path(comp).filename().string());
            if (comp_name == "clang.exe" || comp_name.find("clang-cl") != std::string::npos) {
                args.push_back("--driver-mode=g++");
            }
            args.push_back("-x");
            args.push_back("cu");
            args.push_back("--cuda-gpu-arch=sm_" + arch_digits);
            args.push_back("--cuda-device-only");
            args.push_back("-nocudainc");
            args.push_back("-nocudalib");
            args.push_back("-D__NV_NO_HOST_COMPILER_CHECK=1");
            args.push_back("-U__INTEL_CLANG_COMPILER");
            args.push_back("-U__INTEL_LLVM_COMPILER");
            args.push_back("-D__CUDACC_VER_MAJOR__=12");
            args.push_back("-D__CUDACC_VER_MINOR__=4");
            args.push_back("-D__CUDACC_VER_BUILD__=0");
            args.push_back("-Xclang");
            args.push_back("-mlink-builtin-bitcode");
            args.push_back("-Xclang");
            args.push_back(sdk.libdevice_bc);
            args.push_back("-isystem");
            args.push_back(support_dir);
            args.push_back("-isystem");
            args.push_back(sdk.include_dir);

            if (have_vhdr) args.push_back("-I" + vhdr_root);
            for (const auto& inc : inc_dirs) args.push_back("-I" + inc);
            for (const auto& def : defs) args.push_back(def);

            args.push_back("-include");
            args.push_back(support_dir + "/a770_cuda_clang_wrapper.h");
            args.push_back("-Wno-macro-redefined");
            args.push_back("-Wno-deprecated-declarations");
            args.push_back("-Wno-ignored-attributes");
            args.push_back("-O3");
            args.push_back("-std=" + std_flag);
            args.push_back("-S");
            args.push_back(cu_path);
            args.push_back("-o");
            std::string ptx_path = job_dir + "/prog.ptx";
            args.push_back(ptx_path);

            std::string log_path = job_dir + "/clang.log";
            ProcessRunResult pr = run_clang_process(comp, args, job_dir, log_path, 180000);
            std::string ptx;
            bool ok = pr.spawned && !pr.timed_out && pr.exit_code == 0 &&
                      read_file_text(ptx_path, ptx, 64u << 20) && is_plausible_ptx(ptx);
            if (ok) {
                cleanup();
                {
                    std::lock_guard<std::mutex> lock(cache_mtx);
                    ptx_cache.put(key_hex, ptx);
                    last_compiler = comp;
                    last_sdk_include = sdk.include_dir;
                }
                out_ptx = std::move(ptx);
                out_log = pr.output.size() > 65536 ? pr.output.substr(0, 65536) : pr.output;
                return true;
            }

            if (pr.spawned && !pr.output.empty() && best_compile_log.empty()) {
                best_compile_log = pr.output;
            } else if (best_compile_log.empty()) {
                std::ostringstream oss;
                oss << "clang invocation failed: compiler=" << comp
                    << " spawned=" << (pr.spawned ? 1 : 0)
                    << " timed_out=" << (pr.timed_out ? 1 : 0)
                    << " exit_code=" << pr.exit_code
                    << " win32_err=" << pr.win32_error;
                best_compile_log = oss.str();
            }
            cleanup();
        }
    }

    out_log = best_compile_log.empty() ? "clang offline PTX compilation failed" : best_compile_log;
    return false;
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

        std::string clang_ptx;
        std::string clang_log;
        if (try_compile_nvrtc_source_clang(prog->src, prog->headers, numOptions, options,
                                           clang_ptx, clang_log)) {
            prog->ptx = std::move(clang_ptx);
            prog->cubin.assign(prog->ptx.begin(), prog->ptx.end());
            prog->log = clang_log.size() > 65536 ? clang_log.substr(0, 65536) : clang_log;
            for (const auto& expr : prog->name_expressions) {
                prog->lowered_names[expr] = normalize_name_expr(expr);
            }
            prog->compiled = true;
            A770_TRACE("nvrtcCompileProgram clang NVPTX OK name=%s ptx_len=%zu",
                       prog->name.c_str(), prog->ptx.size());
            return NVRTC_SUCCESS;
        }

        A770_TRACE("nvrtcCompileProgram clang path failed, falling back to OpenCL C rewrite: %s",
                   clang_log.substr(0, 400).c_str());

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
            std::string ocl_log;
            if (err_buf[0] != '\0') {
                ocl_log = err_buf;
            } else {
                ocl_log = "ocloc compilation failed with error code " + std::to_string(rc);
            }
            if (!clang_log.empty()) {
                std::string clog = (clang_log.size() > 6000) ? clang_log.substr(0, 6000) : clang_log;
                prog->log = clog + "\n--- legacy OpenCL fallback log ---\n" + ocl_log;
            } else {
                prog->log = ocl_log;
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
    // Return prog->ptx (real NVIDIA PTX text from the clang offline path, or legacy
    // A770_OCL_SOURCE text on the fallback path) so cuModuleLoadData can cache it via
    // SHA-256 and retain exact kernel param metadata.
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
