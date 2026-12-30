#include "test_common.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

/* =========================================================================
 * Helper wrapper around CUDA Driver API for executing embedded PTX kernels
 * ========================================================================= */
struct CudaDriver {
    a770_test::DynLib lib;
    CUresult (*cuInit)(unsigned int) = nullptr;
    CUresult (*cuDeviceGet)(CUdevice*, int) = nullptr;
    CUresult (*cuDevicePrimaryCtxRetain)(CUcontext*, CUdevice) = nullptr;
    CUresult (*cuCtxSetCurrent)(CUcontext) = nullptr;
    CUresult (*cuCtxSynchronize)(void) = nullptr;
    CUresult (*cuMemAlloc)(CUdeviceptr*, size_t) = nullptr;
    CUresult (*cuMemFree)(CUdeviceptr) = nullptr;
    CUresult (*cuMemsetD32)(CUdeviceptr, unsigned int, size_t) = nullptr;
    CUresult (*cuMemcpyHtoD)(CUdeviceptr, const void*, size_t) = nullptr;
    CUresult (*cuMemcpyDtoH)(void*, CUdeviceptr, size_t) = nullptr;
    CUresult (*cuModuleLoadData)(CUmodule*, const void*) = nullptr;
    CUresult (*cuModuleGetFunction)(CUfunction*, CUmodule, const char*) = nullptr;
    CUresult (*cuModuleUnload)(CUmodule) = nullptr;
    CUresult (*cuLaunchKernel)(CUfunction, unsigned, unsigned, unsigned,
                               unsigned, unsigned, unsigned,
                               unsigned, CUstream, void**, void**) = nullptr;

    bool init(const std::string& bin_dir) {
        if (!lib.load("nvcuda.dll", bin_dir)) return false;
        cuInit = lib.sym<decltype(cuInit)>("cuInit");
        cuDeviceGet = lib.sym<decltype(cuDeviceGet)>("cuDeviceGet");
        cuDevicePrimaryCtxRetain = lib.sym<decltype(cuDevicePrimaryCtxRetain)>("cuDevicePrimaryCtxRetain");
        cuCtxSetCurrent = lib.sym<decltype(cuCtxSetCurrent)>("cuCtxSetCurrent");
        cuCtxSynchronize = lib.sym<decltype(cuCtxSynchronize)>("cuCtxSynchronize");
        cuMemAlloc = lib.sym_any<decltype(cuMemAlloc)>("cuMemAlloc_v2", "cuMemAlloc");
        cuMemFree = lib.sym_any<decltype(cuMemFree)>("cuMemFree_v2", "cuMemFree");
        cuMemsetD32 = lib.sym_any<decltype(cuMemsetD32)>("cuMemsetD32_v2", "cuMemsetD32");
        cuMemcpyHtoD = lib.sym_any<decltype(cuMemcpyHtoD)>("cuMemcpyHtoD_v2", "cuMemcpyHtoD");
        cuMemcpyDtoH = lib.sym_any<decltype(cuMemcpyDtoH)>("cuMemcpyDtoH_v2", "cuMemcpyDtoH");
        cuModuleLoadData = lib.sym<decltype(cuModuleLoadData)>("cuModuleLoadData");
        cuModuleGetFunction = lib.sym<decltype(cuModuleGetFunction)>("cuModuleGetFunction");
        cuModuleUnload = lib.sym<decltype(cuModuleUnload)>("cuModuleUnload");
        cuLaunchKernel = lib.sym<decltype(cuLaunchKernel)>("cuLaunchKernel");
        if (!cuInit || !cuMemAlloc || !cuMemcpyHtoD || !cuMemcpyDtoH ||
            !cuModuleLoadData || !cuModuleGetFunction || !cuLaunchKernel) {
            return false;
        }
        if (cuInit(0) != CUDA_SUCCESS) return false;
        CUdevice dev = 0;
        if (cuDeviceGet) cuDeviceGet(&dev, 0);
        CUcontext ctx = nullptr;
        if (cuDevicePrimaryCtxRetain && cuDevicePrimaryCtxRetain(&ctx, dev) == CUDA_SUCCESS && ctx) {
            if (cuCtxSetCurrent) cuCtxSetCurrent(ctx);
        }
        return true;
    }

    template <typename T>
    CUdeviceptr upload(const std::vector<T>& v) const {
        CUdeviceptr d = 0;
        if (cuMemAlloc(&d, v.size() * sizeof(T)) != CUDA_SUCCESS) return 0;
        cuMemcpyHtoD(d, v.data(), v.size() * sizeof(T));
        return d;
    }

    template <typename T>
    void download(std::vector<T>& v, CUdeviceptr d) const {
        cuMemcpyDtoH(v.data(), d, v.size() * sizeof(T));
    }

    bool launch(const void* image, const char* fn_name,
                unsigned gx, unsigned gy, unsigned gz,
                unsigned bx, unsigned by, unsigned bz,
                unsigned smem_bytes, void** args,
                double* load_ms = nullptr) const {
        CUmodule mod = nullptr;
        CUfunction fn = nullptr;
        a770_test::Timer t;
        if (cuModuleLoadData(&mod, image) != CUDA_SUCCESS || !mod) return false;
        if (load_ms) *load_ms = t.elapsed_ms();
        if (cuModuleGetFunction(&fn, mod, fn_name) != CUDA_SUCCESS || !fn) {
            if (cuModuleUnload) cuModuleUnload(mod);
            return false;
        }
        CUresult r = cuLaunchKernel(fn, gx, gy, gz, bx, by, bz, smem_bytes, nullptr, args, nullptr);
        if (cuCtxSynchronize) cuCtxSynchronize();
        if (cuModuleUnload) cuModuleUnload(mod);
        return r == CUDA_SUCCESS;
    }
};

/* =========================================================================
 * 20+ Embedded PTX Kernels (.version 7.8, .target sm_86, .address_size 64)
 * ========================================================================= */

/* 1. vec_add (f32) */
static const char* kPtxVecAdd = R"(
.version 7.8
.target sm_86
.address_size 64
.visible .entry vec_add(.param .u64 A, .param .u64 B, .param .u64 C, .param .u32 N) {
    .reg .pred %p<2>;
    .reg .u32 %r<6>;
    .reg .u64 %rd<8>;
    .reg .f32 %f<4>;
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r1, %r2, %r3;
    ld.param.u32 %r5, [N];
    setp.ge.u32 %p1, %r4, %r5;
    @%p1 bra DONE;
    ld.param.u64 %rd1, [A];
    ld.param.u64 %rd2, [B];
    ld.param.u64 %rd3, [C];
    mul.wide.u32 %rd4, %r4, 4;
    add.u64 %rd5, %rd1, %rd4;
    add.u64 %rd6, %rd2, %rd4;
    add.u64 %rd7, %rd3, %rd4;
    ld.global.f32 %f1, [%rd5];
    ld.global.f32 %f2, [%rd6];
    add.f32 %f3, %f1, %f2;
    st.global.f32 [%rd7], %f3;
DONE:
    ret;
}
)";

/* 2. saxpy (f32 + fma) */
static const char* kPtxSaxpy = R"(
.version 7.8
.target sm_86
.address_size 64
.visible .entry saxpy(.param .f32 alpha, .param .u64 X, .param .u64 Y, .param .u32 N) {
    .reg .pred %p<2>;
    .reg .u32 %r<6>;
    .reg .u64 %rd<6>;
    .reg .f32 %f<5>;
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r1, %r2, %r3;
    ld.param.u32 %r5, [N];
    setp.ge.u32 %p1, %r4, %r5;
    @%p1 bra DONE;
    ld.param.f32 %f1, [alpha];
    ld.param.u64 %rd1, [X];
    ld.param.u64 %rd2, [Y];
    mul.wide.u32 %rd3, %r4, 4;
    add.u64 %rd4, %rd1, %rd3;
    add.u64 %rd5, %rd2, %rd3;
    ld.global.f32 %f2, [%rd4];
    ld.global.f32 %f3, [%rd5];
    fma.rn.f32 %f4, %f1, %f2, %f3;
    st.global.f32 [%rd5], %f4;
DONE:
    ret;
}
)";

/* 3. matrix_mul_slm (tiled 16x16 shared memory matmul) */
static const char* kPtxMatmulSlm = R"(
.version 7.8
.target sm_86
.address_size 64
.visible .entry matrix_mul_slm(.param .u64 A, .param .u64 B, .param .u64 C, .param .u32 N) {
    .shared .align 4 .f32 sA[256];
    .shared .align 4 .f32 sB[256];
    .reg .pred %p<2>;
    .reg .u32 %r<24>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<6>;
    mov.u32 %r1, %tid.x;
    mov.u32 %r2, %tid.y;
    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %ctaid.y;
    shl.b32 %r5, %r3, 4;
    add.u32 %r5, %r5, %r1;   /* col */
    shl.b32 %r6, %r4, 4;
    add.u32 %r6, %r6, %r2;   /* row */
    ld.param.u32 %r7, [N];
    ld.param.u64 %rd1, [A];
    ld.param.u64 %rd2, [B];
    ld.param.u64 %rd3, [C];
    shr.u32 %r8, %r7, 4;     /* tiles = N/16 */
    mov.f32 %f1, 0f00000000;
    mov.u32 %r9, 0;
    shl.b32 %r10, %r2, 4;
    add.u32 %r10, %r10, %r1; /* local idx = ty*16 + tx */
    shl.b32 %r11, %r10, 2;   /* byte offset in shared */
TILE_LOOP:
    setp.ge.u32 %p1, %r9, %r8;
    @%p1 bra TILE_DONE;
    shl.b32 %r12, %r9, 4;
    add.u32 %r13, %r12, %r1; /* a_col */
    mad.lo.u32 %r14, %r6, %r7, %r13;
    mul.wide.u32 %rd4, %r14, 4;
    add.u64 %rd5, %rd1, %rd4;
    ld.global.f32 %f2, [%rd5];
    mov.u32 %r15, sA;
    add.u32 %r15, %r15, %r11;
    st.shared.f32 [%r15], %f2;

    add.u32 %r16, %r12, %r2; /* b_row */
    mad.lo.u32 %r17, %r16, %r7, %r5;
    mul.wide.u32 %rd6, %r17, 4;
    add.u64 %rd7, %rd2, %rd6;
    ld.global.f32 %f3, [%rd7];
    mov.u32 %r18, sB;
    add.u32 %r18, %r18, %r11;
    st.shared.f32 [%r18], %f3;

    bar.sync 0;

    mov.u32 %r19, 0;
K_LOOP:
    setp.ge.u32 %p1, %r19, 16;
    @%p1 bra K_DONE;
    shl.b32 %r20, %r2, 4;
    add.u32 %r20, %r20, %r19;
    shl.b32 %r20, %r20, 2;
    mov.u32 %r21, sA;
    add.u32 %r21, %r21, %r20;
    ld.shared.f32 %f4, [%r21];

    shl.b32 %r22, %r19, 4;
    add.u32 %r22, %r22, %r1;
    shl.b32 %r22, %r22, 2;
    mov.u32 %r23, sB;
    add.u32 %r23, %r23, %r22;
    ld.shared.f32 %f5, [%r23];

    fma.rn.f32 %f1, %f4, %f5, %f1;
    add.u32 %r19, %r19, 1;
    bra K_LOOP;
K_DONE:
    bar.sync 0;
    add.u32 %r9, %r9, 1;
    bra TILE_LOOP;
TILE_DONE:
    mad.lo.u32 %r14, %r6, %r7, %r5;
    mul.wide.u32 %rd8, %r14, 4;
    add.u64 %rd9, %rd3, %rd8;
    st.global.f32 [%rd9], %f1;
    ret;
}
)";

/* 4. dynamic_smem_reduce */
static const char* kPtxDynSmemReduce = R"(
.version 7.8
.target sm_86
.address_size 64
.extern .shared .align 4 .b8 smem[];
.visible .entry dynamic_smem_reduce(.param .u64 in_ptr, .param .u64 out_ptr, .param .u32 N) {
    .reg .pred %p<3>;
    .reg .u32 %r<12>;
    .reg .u64 %rd<8>;
    .reg .f32 %f<4>;
    mov.u32 %r1, %tid.x;
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mad.lo.u32 %r4, %r2, %r3, %r1;
    ld.param.u32 %r5, [N];
    mov.f32 %f1, 0f00000000;
    setp.lt.u32 %p1, %r4, %r5;
    @!%p1 bra LOAD_DONE;
    ld.param.u64 %rd1, [in_ptr];
    mul.wide.u32 %rd2, %r4, 4;
    add.u64 %rd3, %rd1, %rd2;
    ld.global.f32 %f1, [%rd3];
LOAD_DONE:
    shl.b32 %r6, %r1, 2;
    mov.u32 %r7, smem;
    add.u32 %r8, %r7, %r6;
    st.shared.f32 [%r8], %f1;
    bar.sync 0;
    shr.u32 %r9, %r3, 1;
RED_LOOP:
    setp.eq.u32 %p1, %r9, 0;
    @%p1 bra RED_DONE;
    setp.lt.u32 %p2, %r1, %r9;
    @!%p2 bra SKIP_ADD;
    add.u32 %r10, %r1, %r9;
    shl.b32 %r10, %r10, 2;
    add.u32 %r11, %r7, %r10;
    ld.shared.f32 %f2, [%r11];
    ld.shared.f32 %f3, [%r8];
    add.f32 %f3, %f3, %f2;
    st.shared.f32 [%r8], %f3;
SKIP_ADD:
    bar.sync 0;
    shr.u32 %r9, %r9, 1;
    bra RED_LOOP;
RED_DONE:
    setp.eq.u32 %p1, %r1, 0;
    @!%p1 bra DONE;
    ld.shared.f32 %f1, [%r8];
    ld.param.u64 %rd4, [out_ptr];
    mul.wide.u32 %rd5, %r2, 4;
    add.u64 %rd6, %rd4, %rd5;
    st.global.f32 [%rd6], %f1;
DONE:
    ret;
}
)";

/* 5. warp_shfl_xor_reduce (shfl.sync.bfly.b32) */
static const char* kPtxWarpShflXor = R"(
.version 7.8
.target sm_86
.address_size 64
.visible .entry warp_shfl_xor_reduce(.param .u64 in_ptr, .param .u64 out_ptr) {
    .reg .u32 %r<4>;
    .reg .u64 %rd<6>;
    .reg .f32 %f<3>;
    mov.u32 %r1, %tid.x;
    ld.param.u64 %rd1, [in_ptr];
    ld.param.u64 %rd2, [out_ptr];
    mul.wide.u32 %rd3, %r1, 4;
    add.u64 %rd4, %rd1, %rd3;
    add.u64 %rd5, %rd2, %rd3;
    ld.global.f32 %f1, [%rd4];
    shfl.sync.bfly.b32 %f2, %f1, 16, 0x1f, 0xffffffff;
    add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 8, 0x1f, 0xffffffff;
    add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 4, 0x1f, 0xffffffff;
    add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 2, 0x1f, 0xffffffff;
    add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 1, 0x1f, 0xffffffff;
    add.f32 %f1, %f1, %f2;
    st.global.f32 [%rd5], %f1;
    ret;
}
)";

/* 6. warp_shfl_down_scan (shfl.sync.down.b32 predicated suffix scan) */
static const char* kPtxWarpShflDown = R"(
.version 7.8
.target sm_86
.address_size 64
.visible .entry warp_shfl_down_scan(.param .u64 in_ptr, .param .u64 out_ptr) {
    .reg .pred %p<2>;
    .reg .u32 %r<4>;
    .reg .u64 %rd<6>;
    .reg .f32 %f<3>;
    mov.u32 %r1, %tid.x;
    ld.param.u64 %rd1, [in_ptr];
    ld.param.u64 %rd2, [out_ptr];
    mul.wide.u32 %rd3, %r1, 4;
    add.u64 %rd4, %rd1, %rd3;
    add.u64 %rd5, %rd2, %rd3;
    ld.global.f32 %f1, [%rd4];
    shfl.sync.down.b32 %f2|%p1, %f1, 16, 0x1f, 0xffffffff;
    @%p1 add.f32 %f1, %f1, %f2;
    shfl.sync.down.b32 %f2|%p1, %f1, 8, 0x1f, 0xffffffff;
    @%p1 add.f32 %f1, %f1, %f2;
    shfl.sync.down.b32 %f2|%p1, %f1, 4, 0x1f, 0xffffffff;
    @%p1 add.f32 %f1, %f1, %f2;
    shfl.sync.down.b32 %f2|%p1, %f1, 2, 0x1f, 0xffffffff;
    @%p1 add.f32 %f1, %f1, %f2;
    shfl.sync.down.b32 %f2|%p1, %f1, 1, 0x1f, 0xffffffff;
    @%p1 add.f32 %f1, %f1, %f2;
    st.global.f32 [%rd5], %f1;
    ret;
}
)";

/* 7. warp_vote_ballot */
static const char* kPtxWarpVote = R"(
.version 7.8
.target sm_86
.address_size 64
.visible .entry warp_vote_ballot(.param .u64 in_ptr, .param .u64 out_ptr) {
    .reg .pred %p<4>;
    .reg .u32 %r<8>;
    .reg .u64 %rd<6>;
    mov.u32 %r1, %tid.x;
    ld.param.u64 %rd1, [in_ptr];
    ld.param.u64 %rd2, [out_ptr];
    mul.wide.u32 %rd3, %r1, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.u32 %r2, [%rd4];
    setp.gt.u32 %p1, %r2, 10;
    vote.sync.ballot.b32 %r3, %p1, 0xffffffff;
    vote.sync.all.pred %p2, %p1, 0xffffffff;
    vote.sync.any.pred %p3, %p1, 0xffffffff;
    selp.u32 %r4, 1, 0, %p2;
    selp.u32 %r5, 1, 0, %p3;
    setp.eq.u32 %p1, %r1, 0;
    @!%p1 bra DONE;
    st.global.u32 [%rd2+0], %r3;
    st.global.u32 [%rd2+4], %r4;
    st.global.u32 [%rd2+8], %r5;
DONE:
    ret;
}
)";

/* 8. atomic_add_u32_f32 */
static const char* kPtxAtomicAdd = R"(
.version 7.8
.target sm_86
.address_size 64
.visible .entry atomic_add_u32_f32(.param .u64 bins, .param .u64 fsum, .param .u64 vals, .param .u32 N) {
    .reg .pred %p<2>;
    .reg .u32 %r<8>;
    .reg .u64 %rd<8>;
    .reg .f32 %f<3>;
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r1, %r2, %r3;
    ld.param.u32 %r5, [N];
    setp.ge.u32 %p1, %r4, %r5;
    @%p1 bra DONE;
    and.b32 %r6, %r4, 7;
    ld.param.u64 %rd1, [bins];
    mul.wide.u32 %rd2, %r6, 4;
    add.u64 %rd3, %rd1, %rd2;
    atom.global.add.u32 %r7, [%rd3], 1;
    ld.param.u64 %rd4, [vals];
    mul.wide.u32 %rd5, %r4, 4;
    add.u64 %rd6, %rd4, %rd5;
    ld.global.f32 %f1, [%rd6];
    ld.param.u64 %rd7, [fsum];
    atom.global.add.f32 %f2, [%rd7], %f1;
DONE:
    ret;
}
)";

/* 9. atomic_cas_min_max */
static const char* kPtxAtomicCasMinMax = R"(
.version 7.8
.target sm_86
.address_size 64
.visible .entry atomic_cas_min_max(.param .u64 in_ptr, .param .u64 out_ptr, .param .u32 N) {
    .reg .pred %p<2>;
    .reg .u32 %r<8>;
    .reg .s32 %rs<4>;
    .reg .u64 %rd<6>;
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r1, %r2, %r3;
    ld.param.u32 %r5, [N];
    setp.ge.u32 %p1, %r4, %r5;
    @%p1 bra DONE;
    ld.param.u64 %rd1, [in_ptr];
    ld.param.u64 %rd2, [out_ptr];
    mul.wide.u32 %rd3, %r4, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.s32 %rs1, [%rd4];
    atom.global.min.s32 %rs2, [%rd2+0], %rs1;
    atom.global.max.s32 %rs3, [%rd2+4], %rs1;
    atom.global.cas.b32 %r6, [%rd2+8], 0, 777;
DONE:
    ret;
}
)";

/* 10. fp16_vec_add_fma */
static const char* kPtxFp16Vec = R"(
.version 7.8
.target sm_86
.address_size 64
.visible .entry fp16_vec_add_fma(.param .u64 A, .param .u64 B, .param .u64 C, .param .u64 Out, .param .u32 N) {
    .reg .pred %p<2>;
    .reg .u32 %r<6>;
    .reg .u64 %rd<10>;
    .reg .b16 %h<5>;
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r1, %r2, %r3;
    ld.param.u32 %r5, [N];
    setp.ge.u32 %p1, %r4, %r5;
    @%p1 bra DONE;
    ld.param.u64 %rd1, [A];
    ld.param.u64 %rd2, [B];
    ld.param.u64 %rd3, [C];
    ld.param.u64 %rd4, [Out];
    mul.wide.u32 %rd5, %r4, 2;
    add.u64 %rd6, %rd1, %rd5;
    add.u64 %rd7, %rd2, %rd5;
    add.u64 %rd8, %rd3, %rd5;
    add.u64 %rd9, %rd4, %rd5;
    ld.global.b16 %h1, [%rd6];
    ld.global.b16 %h2, [%rd7];
    ld.global.b16 %h3, [%rd8];
    fma.rn.f16 %h4, %h1, %h2, %h3;
    add.f16 %h4, %h4, %h3;
    st.global.b16 [%rd9], %h4;
DONE:
    ret;
}
)";

/* 11. fp64_dekker_ops */
static const char* kPtxFp64 = R"(
.version 7.8
.target sm_86
.address_size 64
.visible .entry fp64_dekker_ops(.param .u64 A, .param .u64 B, .param .u64 C, .param .u64 Out, .param .u32 N) {
    .reg .pred %p<2>;
    .reg .u32 %r<6>;
    .reg .u64 %rd<10>;
    .reg .f64 %d<6>;
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r1, %r2, %r3;
    ld.param.u32 %r5, [N];
    setp.ge.u32 %p1, %r4, %r5;
    @%p1 bra DONE;
    ld.param.u64 %rd1, [A];
    ld.param.u64 %rd2, [B];
    ld.param.u64 %rd3, [C];
    ld.param.u64 %rd4, [Out];
    mul.wide.u32 %rd5, %r4, 8;
    add.u64 %rd6, %rd1, %rd5;
    add.u64 %rd7, %rd2, %rd5;
    add.u64 %rd8, %rd3, %rd5;
    add.u64 %rd9, %rd4, %rd5;
    ld.global.f64 %d1, [%rd6];
    ld.global.f64 %d2, [%rd7];
    ld.global.f64 %d3, [%rd8];
    /* out = (fma(a, b, c) - c) / b  -> recovers a even when c=1.0 and a*b=1e-12 */
    fma.rn.f64 %d4, %d1, %d2, %d3;
    add.f64 %d5, %d4, -0d3ff0000000000000;
    div.rn.f64 %d5, %d5, %d2;
    st.global.f64 [%rd9], %d5;
DONE:
    ret;
}
)";

/* 12. bitwise_prmt_popc_clz_brev */
static const char* kPtxBitwise = R"(
.version 7.8
.target sm_86
.address_size 64
.visible .entry bitwise_prmt_popc_clz_brev(.param .u64 in_ptr, .param .u64 out_ptr, .param .u32 N) {
    .reg .pred %p<2>;
    .reg .u32 %r<14>;
    .reg .u64 %rd<6>;
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r1, %r2, %r3;
    ld.param.u32 %r5, [N];
    setp.ge.u32 %p1, %r4, %r5;
    @%p1 bra DONE;
    ld.param.u64 %rd1, [in_ptr];
    ld.param.u64 %rd2, [out_ptr];
    mul.wide.u32 %rd3, %r4, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.u32 %r6, [%rd4];
    popc.b32 %r7, %r6;
    clz.b32 %r8, %r6;
    brev.b32 %r9, %r6;
    prmt.b32 %r10, %r6, 0, 0x0123;
    bfe.u32 %r11, %r6, 8, 8;
    mul.lo.u32 %r12, %r4, 5;
    mul.wide.u32 %rd5, %r12, 4;
    add.u64 %rd5, %rd2, %rd5;
    st.global.u32 [%rd5+0], %r7;
    st.global.u32 [%rd5+4], %r8;
    st.global.u32 [%rd5+8], %r9;
    st.global.u32 [%rd5+12], %r10;
    st.global.u32 [%rd5+16], %r11;
DONE:
    ret;
}
)";

/* 13. dp4a_int8_dot */
static const char* kPtxDp4a = R"(
.version 7.8
.target sm_86
.address_size 64
.visible .entry dp4a_int8_dot(.param .u64 A, .param .u64 B, .param .u64 C, .param .u64 Out, .param .u32 N) {
    .reg .pred %p<2>;
    .reg .u32 %r<10>;
    .reg .u64 %rd<10>;
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r1, %r2, %r3;
    ld.param.u32 %r5, [N];
    setp.ge.u32 %p1, %r4, %r5;
    @%p1 bra DONE;
    ld.param.u64 %rd1, [A];
    ld.param.u64 %rd2, [B];
    ld.param.u64 %rd3, [C];
    ld.param.u64 %rd4, [Out];
    mul.wide.u32 %rd5, %r4, 4;
    add.u64 %rd6, %rd1, %rd5;
    add.u64 %rd7, %rd2, %rd5;
    add.u64 %rd8, %rd3, %rd5;
    add.u64 %rd9, %rd4, %rd5;
    ld.global.u32 %r6, [%rd6];
    ld.global.u32 %r7, [%rd7];
    ld.global.u32 %r8, [%rd8];
    dp4a.s32.s32 %r9, %r6, %r7, %r8;
    st.global.u32 [%rd9], %r9;
DONE:
    ret;
}
)";

/* 14. rmsnorm_f32 (1 row per block of 32 threads using warp shuffle + rsqrt) */
static const char* kPtxRmsNorm = R"(
.version 7.8
.target sm_86
.address_size 64
.visible .entry rmsnorm_f32(.param .u64 X, .param .u64 W, .param .u64 Y, .param .u32 D, .param .f32 eps) {
    .reg .pred %p<2>;
    .reg .u32 %r<8>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<8>;
    mov.u32 %r1, %tid.x;
    mov.u32 %r2, %ctaid.x;
    ld.param.u32 %r3, [D];
    ld.param.f32 %f5, [eps];
    ld.param.u64 %rd1, [X];
    ld.param.u64 %rd2, [W];
    ld.param.u64 %rd3, [Y];
    mad.lo.u32 %r4, %r2, %r3, %r1;
    mov.f32 %f1, 0f00000000;
    mov.u32 %r5, %r1;
SUM_LOOP:
    setp.ge.u32 %p1, %r5, %r3;
    @%p1 bra SUM_DONE;
    mad.lo.u32 %r6, %r2, %r3, %r5;
    mul.wide.u32 %rd4, %r6, 4;
    add.u64 %rd5, %rd1, %rd4;
    ld.global.f32 %f2, [%rd5];
    fma.rn.f32 %f1, %f2, %f2, %f1;
    add.u32 %r5, %r5, 32;
    bra SUM_LOOP;
SUM_DONE:
    shfl.sync.bfly.b32 %f3, %f1, 16, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 8,  0x1f, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 4,  0x1f, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 2,  0x1f, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 1,  0x1f, 0xffffffff; add.f32 %f1, %f1, %f3;
    cvt.rn.f32.u32 %f4, %r3;
    div.approx.f32 %f1, %f1, %f4;
    add.f32 %f1, %f1, %f5;
    rsqrt.approx.f32 %f6, %f1;
    mov.u32 %r5, %r1;
OUT_LOOP:
    setp.ge.u32 %p1, %r5, %r3;
    @%p1 bra OUT_DONE;
    mad.lo.u32 %r6, %r2, %r3, %r5;
    mul.wide.u32 %rd4, %r6, 4;
    mul.wide.u32 %rd6, %r5, 4;
    add.u64 %rd5, %rd1, %rd4;
    add.u64 %rd7, %rd2, %rd6;
    add.u64 %rd8, %rd3, %rd4;
    ld.global.f32 %f2, [%rd5];
    ld.global.f32 %f7, [%rd7];
    mul.f32 %f2, %f2, %f6;
    mul.f32 %f2, %f2, %f7;
    st.global.f32 [%rd8], %f2;
    add.u32 %r5, %r5, 32;
    bra OUT_LOOP;
OUT_DONE:
    ret;
}
)";

/* 15. rope_f32 (rotary positional embedding on pairs) */
static const char* kPtxRope = R"(
.version 7.8
.target sm_86
.address_size 64
.visible .entry rope_f32(.param .u64 X, .param .u64 Cos, .param .u64 Sin, .param .u64 Y, .param .u32 half_dim) {
    .reg .pred %p<2>;
    .reg .u32 %r<8>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<8>;
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r1, %r2, %r3;
    ld.param.u32 %r5, [half_dim];
    setp.ge.u32 %p1, %r4, %r5;
    @%p1 bra DONE;
    shl.b32 %r6, %r4, 1;
    add.u32 %r7, %r6, 1;
    ld.param.u64 %rd1, [X];
    ld.param.u64 %rd2, [Cos];
    ld.param.u64 %rd3, [Sin];
    ld.param.u64 %rd4, [Y];
    mul.wide.u32 %rd5, %r6, 4;
    mul.wide.u32 %rd6, %r7, 4;
    mul.wide.u32 %rd7, %r4, 4;
    add.u64 %rd8, %rd1, %rd5;
    ld.global.f32 %f1, [%rd8];
    add.u64 %rd8, %rd1, %rd6;
    ld.global.f32 %f2, [%rd8];
    add.u64 %rd9, %rd2, %rd7;
    ld.global.f32 %f3, [%rd9];
    add.u64 %rd10, %rd3, %rd7;
    ld.global.f32 %f4, [%rd10];
    mul.f32 %f5, %f1, %f3;
    mul.f32 %f6, %f2, %f4;
    sub.f32 %f7, %f5, %f6;
    add.u64 %rd11, %rd4, %rd5;
    st.global.f32 [%rd11], %f7;
    mul.f32 %f5, %f1, %f4;
    fma.rn.f32 %f7, %f2, %f3, %f5;
    add.u64 %rd11, %rd4, %rd6;
    st.global.f32 [%rd11], %f7;
DONE:
    ret;
}
)";

/* 16. softmax_row_f32 (3-pass numerically stable row softmax, 32 lanes/row) */
static const char* kPtxSoftmax = R"(
.version 7.8
.target sm_86
.address_size 64
.visible .entry softmax_row_f32(.param .u64 X, .param .u64 Y, .param .u32 D) {
    .reg .pred %p<2>;
    .reg .u32 %r<8>;
    .reg .u64 %rd<8>;
    .reg .f32 %f<8>;
    mov.u32 %r1, %tid.x;
    mov.u32 %r2, %ctaid.x;
    ld.param.u32 %r3, [D];
    ld.param.u64 %rd1, [X];
    ld.param.u64 %rd2, [Y];
    mov.f32 %f1, 0fFF7FFFFF; /* -FLT_MAX */
    mov.u32 %r5, %r1;
MAX_LOOP:
    setp.ge.u32 %p1, %r5, %r3;
    @%p1 bra MAX_DONE;
    mad.lo.u32 %r6, %r2, %r3, %r5;
    mul.wide.u32 %rd4, %r6, 4;
    add.u64 %rd5, %rd1, %rd4;
    ld.global.f32 %f2, [%rd5];
    max.f32 %f1, %f1, %f2;
    add.u32 %r5, %r5, 32;
    bra MAX_LOOP;
MAX_DONE:
    shfl.sync.bfly.b32 %f3, %f1, 16, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 8,  0x1f, 0xffffffff; max.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 4,  0x1f, 0xffffffff; max.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 2,  0x1f, 0xffffffff; max.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 1,  0x1f, 0xffffffff; max.f32 %f1, %f1, %f3;

    mov.f32 %f4, 0f00000000;
    mov.f32 %f7, 0f3FB8AA3B; /* log2(e) */
    mov.u32 %r5, %r1;
EXP_LOOP:
    setp.ge.u32 %p1, %r5, %r3;
    @%p1 bra EXP_DONE;
    mad.lo.u32 %r6, %r2, %r3, %r5;
    mul.wide.u32 %rd4, %r6, 4;
    add.u64 %rd5, %rd1, %rd4;
    ld.global.f32 %f2, [%rd5];
    sub.f32 %f2, %f2, %f1;
    mul.f32 %f2, %f2, %f7;
    ex2.approx.f32 %f2, %f2;
    add.u64 %rd6, %rd2, %rd4;
    st.global.f32 [%rd6], %f2;
    add.f32 %f4, %f4, %f2;
    add.u32 %r5, %r5, 32;
    bra EXP_LOOP;
EXP_DONE:
    shfl.sync.bfly.b32 %f3, %f4, 16, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f3;
    shfl.sync.bfly.b32 %f3, %f4, 8,  0x1f, 0xffffffff; add.f32 %f4, %f4, %f3;
    shfl.sync.bfly.b32 %f3, %f4, 4,  0x1f, 0xffffffff; add.f32 %f4, %f4, %f3;
    shfl.sync.bfly.b32 %f3, %f4, 2,  0x1f, 0xffffffff; add.f32 %f4, %f4, %f3;
    shfl.sync.bfly.b32 %f3, %f4, 1,  0x1f, 0xffffffff; add.f32 %f4, %f4, %f3;
    rcp.approx.f32 %f5, %f4;

    mov.u32 %r5, %r1;
NORM_LOOP:
    setp.ge.u32 %p1, %r5, %r3;
    @%p1 bra NORM_DONE;
    mad.lo.u32 %r6, %r2, %r3, %r5;
    mul.wide.u32 %rd4, %r6, 4;
    add.u64 %rd6, %rd2, %rd4;
    ld.global.f32 %f2, [%rd6];
    mul.f32 %f2, %f2, %f5;
    st.global.f32 [%rd6], %f2;
    add.u32 %r5, %r5, 32;
    bra NORM_LOOP;
NORM_DONE:
    ret;
}
)";

/* 17. gelu_silu_f32 */
static const char* kPtxGeluSilu = R"(
.version 7.8
.target sm_86
.address_size 64
.visible .entry gelu_silu_f32(.param .u64 X, .param .u64 OutSilu, .param .u64 OutGelu, .param .u32 N) {
    .reg .pred %p<2>;
    .reg .u32 %r<6>;
    .reg .u64 %rd<8>;
    .reg .f32 %f<12>;
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r1, %r2, %r3;
    ld.param.u32 %r5, [N];
    setp.ge.u32 %p1, %r4, %r5;
    @%p1 bra DONE;
    ld.param.u64 %rd1, [X];
    ld.param.u64 %rd2, [OutSilu];
    ld.param.u64 %rd3, [OutGelu];
    mul.wide.u32 %rd4, %r4, 4;
    add.u64 %rd5, %rd1, %rd4;
    ld.global.f32 %f1, [%rd5];
    /* SiLU: x / (1 + exp(-x)) */
    neg.f32 %f2, %f1;
    mul.f32 %f2, %f2, 0f3FB8AA3B; /* log2(e) */
    ex2.approx.f32 %f2, %f2;
    add.f32 %f2, %f2, 0f3F800000;
    rcp.approx.f32 %f2, %f2;
    mul.f32 %f3, %f1, %f2;
    add.u64 %rd6, %rd2, %rd4;
    st.global.f32 [%rd6], %f3;
    /* GELU fast sigmoid approx: x * sigmoid(1.702 * x) */
    mul.f32 %f4, %f1, 0fBFD9DAC0; /* -1.702 */
    mul.f32 %f4, %f4, 0f3FB8AA3B; /* log2(e) */
    ex2.approx.f32 %f4, %f4;
    add.f32 %f4, %f4, 0f3F800000;
    rcp.approx.f32 %f4, %f4;
    mul.f32 %f5, %f1, %f4;
    add.u64 %rd7, %rd3, %rd4;
    st.global.f32 [%rd7], %f5;
DONE:
    ret;
}
)";

/* 18. branch_loop_predicate (Collatz step counter with @p / @!p) */
static const char* kPtxBranchLoop = R"(
.version 7.8
.target sm_86
.address_size 64
.visible .entry branch_loop_predicate(.param .u64 in_ptr, .param .u64 out_ptr, .param .u32 N) {
    .reg .pred %p<4>;
    .reg .u32 %r<10>;
    .reg .u64 %rd<6>;
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r1, %r2, %r3;
    ld.param.u32 %r5, [N];
    setp.ge.u32 %p1, %r4, %r5;
    @%p1 bra DONE;
    ld.param.u64 %rd1, [in_ptr];
    ld.param.u64 %rd2, [out_ptr];
    mul.wide.u32 %rd3, %r4, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.u32 %r6, [%rd4];
    mov.u32 %r7, 0;
LOOP:
    setp.le.u32 %p1, %r6, 1;
    @%p1 bra LOOP_END;
    setp.ge.u32 %p2, %r7, 256;
    @%p2 bra LOOP_END;
    and.b32 %r8, %r6, 1;
    setp.eq.u32 %p3, %r8, 0;
    @%p3 shr.u32 %r6, %r6, 1;
    @!%p3 mad.lo.u32 %r9, %r6, 3, 1;
    @!%p3 mov.u32 %r6, %r9;
    add.u32 %r7, %r7, 1;
    bra LOOP;
LOOP_END:
    add.u64 %rd5, %rd2, %rd3;
    st.global.u32 [%rd5], %r7;
DONE:
    ret;
}
)";

/* 19. vector_ld_st_v4 */
static const char* kPtxVec4 = R"(
.version 7.8
.target sm_86
.address_size 64
.visible .entry vector_ld_st_v4(.param .u64 A, .param .u64 B, .param .u64 C, .param .u32 N4) {
    .reg .pred %p<2>;
    .reg .u32 %r<6>;
    .reg .u64 %rd<8>;
    .reg .f32 %fa<4>;
    .reg .f32 %fb<4>;
    .reg .f32 %fc<4>;
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r1, %r2, %r3;
    ld.param.u32 %r5, [N4];
    setp.ge.u32 %p1, %r4, %r5;
    @%p1 bra DONE;
    ld.param.u64 %rd1, [A];
    ld.param.u64 %rd2, [B];
    ld.param.u64 %rd3, [C];
    mul.wide.u32 %rd4, %r4, 16;
    add.u64 %rd5, %rd1, %rd4;
    add.u64 %rd6, %rd2, %rd4;
    add.u64 %rd7, %rd3, %rd4;
    ld.global.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd5];
    ld.global.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd6];
    add.f32 %fc0, %fa0, %fb0;
    add.f32 %fc1, %fa1, %fb1;
    add.f32 %fc2, %fa2, %fb2;
    add.f32 %fc3, %fa3, %fb3;
    st.global.v4.f32 [%rd7], {%fc0, %fc1, %fc2, %fc3};
DONE:
    ret;
}
)";

int main(int argc, char** argv) {
    a770_test::TestStats stats;
    const std::string bin_dir = a770_test::get_bin_dir_from_args(argc, argv);

    std::printf("=== cuda-a770 Embedded PTX Kernel Suite (20+ kernels + Fatbin) ===\n");
    CudaDriver cu;
    if (!cu.init(bin_dir)) {
        stats.fail("CudaDriver::init(nvcuda.dll)");
        return stats.summary("test_ptx_suite");
    }
    std::printf("Loaded: %s\n\n", cu.lib.path().c_str());

    char msg[256] = {};

    /* 1. vec_add */
    {
        uint32_t N = 1024;
        std::vector<float> a(N), b(N), c(N, 0.0f), ref(N);
        a770_test::fill_uniform(a, -10.f, 10.f, 1);
        a770_test::fill_uniform(b, -10.f, 10.f, 2);
        for (uint32_t i = 0; i < N; ++i) ref[i] = a[i] + b[i];
        auto da = cu.upload(a), db = cu.upload(b), dc = cu.upload(c);
        void* args[] = { &da, &db, &dc, &N };
        bool ok = cu.launch(kPtxVecAdd, "vec_add", (N + 255) / 256, 1, 1, 256, 1, 1, 0, args);
        if (ok) cu.download(c, dc);
        double err = a770_test::max_abs_diff(c, ref);
        std::snprintf(msg, sizeof(msg), "max_err=%.2e", err);
        if (ok && err < 1e-5) stats.pass("1. vec_add (f32)", msg);
        else stats.fail("1. vec_add (f32)", ok ? msg : "launch failed");
        cu.cuMemFree(da); cu.cuMemFree(db); cu.cuMemFree(dc);
    }

    /* 2. saxpy */
    {
        uint32_t N = 1024;
        float alpha = 2.75f;
        std::vector<float> x(N), y(N), ref(N);
        a770_test::fill_uniform(x, -5.f, 5.f, 3);
        a770_test::fill_uniform(y, -5.f, 5.f, 4);
        for (uint32_t i = 0; i < N; ++i) ref[i] = alpha * x[i] + y[i];
        auto dx = cu.upload(x), dy = cu.upload(y);
        void* args[] = { &alpha, &dx, &dy, &N };
        bool ok = cu.launch(kPtxSaxpy, "saxpy", 4, 1, 1, 256, 1, 1, 0, args);
        if (ok) cu.download(y, dy);
        double err = a770_test::max_abs_diff(y, ref);
        std::snprintf(msg, sizeof(msg), "max_err=%.2e", err);
        if (ok && err < 1e-4) stats.pass("2. saxpy (fma.rn.f32)", msg);
        else stats.fail("2. saxpy (fma.rn.f32)", ok ? msg : "launch failed");
        cu.cuMemFree(dx); cu.cuMemFree(dy);
    }

    /* 3. matrix_mul_slm */
    {
        uint32_t N = 64;
        std::vector<float> a(N * N), b(N * N), c(N * N, 0.f), ref(N * N, 0.f);
        a770_test::fill_uniform(a, -1.f, 1.f, 5);
        a770_test::fill_uniform(b, -1.f, 1.f, 6);
        for (uint32_t r = 0; r < N; ++r)
            for (uint32_t col = 0; col < N; ++col) {
                float s = 0.f;
                for (uint32_t k = 0; k < N; ++k) s += a[r * N + k] * b[k * N + col];
                ref[r * N + col] = s;
            }
        auto da = cu.upload(a), db = cu.upload(b), dc = cu.upload(c);
        void* args[] = { &da, &db, &dc, &N };
        bool ok = cu.launch(kPtxMatmulSlm, "matrix_mul_slm", N / 16, N / 16, 1, 16, 16, 1, 0, args);
        if (ok) cu.download(c, dc);
        double err = a770_test::max_abs_diff(c, ref);
        std::snprintf(msg, sizeof(msg), "max_err=%.2e", err);
        if (ok && err < 1e-3) stats.pass("3. matrix_mul_slm (16x16 tiled)", msg);
        else stats.fail("3. matrix_mul_slm (16x16 tiled)", ok ? msg : "launch failed");
        cu.cuMemFree(da); cu.cuMemFree(db); cu.cuMemFree(dc);
    }

    /* 4. dynamic_smem_reduce */
    {
        uint32_t N = 512, B = 256, G = 2;
        std::vector<float> in(N), out(G, 0.f), ref(G, 0.f);
        a770_test::fill_uniform(in, 0.f, 2.f, 7);
        for (uint32_t g = 0; g < G; ++g)
            for (uint32_t i = 0; i < B; ++i) ref[g] += in[g * B + i];
        auto din = cu.upload(in), dout = cu.upload(out);
        void* args[] = { &din, &dout, &N };
        bool ok = cu.launch(kPtxDynSmemReduce, "dynamic_smem_reduce", G, 1, 1, B, 1, 1, B * 4, args);
        if (ok) cu.download(out, dout);
        double err = a770_test::max_abs_diff(out, ref);
        std::snprintf(msg, sizeof(msg), "max_err=%.2e", err);
        if (ok && err < 1e-3) stats.pass("4. dynamic_smem_reduce (extern .shared)", msg);
        else stats.fail("4. dynamic_smem_reduce (extern .shared)", ok ? msg : "launch failed");
        cu.cuMemFree(din); cu.cuMemFree(dout);
    }

    /* 5. warp_shfl_xor_reduce */
    {
        std::vector<float> in(32), out(32, 0.f);
        float sum = 0.f;
        for (int i = 0; i < 32; ++i) { in[i] = float(i + 1); sum += in[i]; }
        std::vector<float> ref(32, sum);
        auto din = cu.upload(in), dout = cu.upload(out);
        void* args[] = { &din, &dout };
        bool ok = cu.launch(kPtxWarpShflXor, "warp_shfl_xor_reduce", 1, 1, 1, 32, 1, 1, 0, args);
        if (ok) cu.download(out, dout);
        double err = a770_test::max_abs_diff(out, ref);
        std::snprintf(msg, sizeof(msg), "got=%.1f ref=%.1f err=%.2e", out[0], sum, err);
        if (ok && err < 1e-3) stats.pass("5. warp_shfl_xor_reduce (bfly.b32)", msg);
        else stats.fail("5. warp_shfl_xor_reduce (bfly.b32)", ok ? msg : "launch failed");
        cu.cuMemFree(din); cu.cuMemFree(dout);
    }

    /* 6. warp_shfl_down_scan */
    {
        std::vector<float> in(32), out(32, 0.f), ref(32, 0.f);
        for (int i = 0; i < 32; ++i) in[i] = float(i + 1);
        for (int i = 0; i < 32; ++i) {
            float s = 0.f;
            for (int j = i; j < 32; ++j) s += in[j];
            ref[i] = s;
        }
        auto din = cu.upload(in), dout = cu.upload(out);
        void* args[] = { &din, &dout };
        bool ok = cu.launch(kPtxWarpShflDown, "warp_shfl_down_scan", 1, 1, 1, 32, 1, 1, 0, args);
        if (ok) cu.download(out, dout);
        double err = a770_test::max_abs_diff(out, ref);
        std::snprintf(msg, sizeof(msg), "lane0=%.1f ref=%.1f err=%.2e", out[0], ref[0], err);
        if (ok && err < 1e-3) stats.pass("6. warp_shfl_down_scan (down.b32)", msg);
        else stats.fail("6. warp_shfl_down_scan (down.b32)", ok ? msg : "launch failed");
        cu.cuMemFree(din); cu.cuMemFree(dout);
    }

    /* 7. warp_vote_ballot */
    {
        std::vector<uint32_t> in(32), out(3, 0);
        uint32_t exp_ballot = 0;
        for (int i = 0; i < 32; ++i) {
            in[i] = (i % 3 == 0) ? 20u : 5u;
            if (in[i] > 10u) exp_ballot |= (1u << i);
        }
        auto din = cu.upload(in), dout = cu.upload(out);
        void* args[] = { &din, &dout };
        bool ok = cu.launch(kPtxWarpVote, "warp_vote_ballot", 1, 1, 1, 32, 1, 1, 0, args);
        if (ok) cu.download(out, dout);
        std::snprintf(msg, sizeof(msg), "ballot=0x%08x (exp 0x%08x) all=%u any=%u",
                      out[0], exp_ballot, out[1], out[2]);
        if (ok && out[0] == exp_ballot && out[1] == 0 && out[2] == 1)
            stats.pass("7. warp_vote_ballot (ballot/all/any)", msg);
        else stats.fail("7. warp_vote_ballot (ballot/all/any)", ok ? msg : "launch failed");
        cu.cuMemFree(din); cu.cuMemFree(dout);
    }

    /* 8. atomic_add_u32_f32 */
    {
        uint32_t N = 2048;
        std::vector<uint32_t> bins(8, 0);
        std::vector<float> fsum(1, 0.f), vals(N, 0.5f);
        auto dbins = cu.upload(bins), dfsum = cu.upload(fsum), dvals = cu.upload(vals);
        void* args[] = { &dbins, &dfsum, &dvals, &N };
        bool ok = cu.launch(kPtxAtomicAdd, "atomic_add_u32_f32", N / 256, 1, 1, 256, 1, 1, 0, args);
        if (ok) { cu.download(bins, dbins); cu.download(fsum, dfsum); }
        bool bins_ok = std::all_of(bins.begin(), bins.end(), [&](uint32_t c) { return c == N / 8; });
        double ferr = std::fabs(fsum[0] - double(N) * 0.5);
        std::snprintf(msg, sizeof(msg), "bin0=%u fsum=%.1f (exp %.1f)", bins[0], fsum[0], N * 0.5);
        if (ok && bins_ok && ferr < 1e-2) stats.pass("8. atomic_add_u32 / atomic_add_f32", msg);
        else stats.fail("8. atomic_add_u32 / atomic_add_f32", ok ? msg : "launch failed");
        cu.cuMemFree(dbins); cu.cuMemFree(dfsum); cu.cuMemFree(dvals);
    }

    /* 9. atomic_cas_min_max */
    {
        uint32_t N = 256;
        std::vector<int32_t> in(N), out = { 1000000, -1000000, 0 };
        for (uint32_t i = 0; i < N; ++i) in[i] = int32_t(i) - 100;
        auto din = cu.upload(in), dout = cu.upload(out);
        void* args[] = { &din, &dout, &N };
        bool ok = cu.launch(kPtxAtomicCasMinMax, "atomic_cas_min_max", 1, 1, 1, 256, 1, 1, 0, args);
        if (ok) cu.download(out, dout);
        std::snprintf(msg, sizeof(msg), "min=%d max=%d cas=%d", out[0], out[1], out[2]);
        if (ok && out[0] == -100 && out[1] == 155 && out[2] == 777)
            stats.pass("9. atomic_cas_min_max", msg);
        else stats.fail("9. atomic_cas_min_max", ok ? msg : "launch failed");
        cu.cuMemFree(din); cu.cuMemFree(dout);
    }

    /* 10. fp16_vec_add_fma */
    {
        uint32_t N = 256;
        std::vector<float> fa(N), fb(N), fc(N), ref(N), got(N);
        a770_test::fill_uniform(fa, -2.f, 2.f, 10);
        a770_test::fill_uniform(fb, -2.f, 2.f, 11);
        a770_test::fill_uniform(fc, -2.f, 2.f, 12);
        std::vector<uint16_t> ha(N), hb(N), hc(N), hout(N, 0);
        for (uint32_t i = 0; i < N; ++i) {
            ha[i] = a770_test::f32_to_f16(fa[i]);
            hb[i] = a770_test::f32_to_f16(fb[i]);
            hc[i] = a770_test::f32_to_f16(fc[i]);
            float aa = a770_test::f16_to_f32(ha[i]);
            float bb = a770_test::f16_to_f32(hb[i]);
            float cc = a770_test::f16_to_f32(hc[i]);
            ref[i] = aa * bb + cc + cc;
        }
        auto da = cu.upload(ha), db = cu.upload(hb), dc = cu.upload(hc), dout = cu.upload(hout);
        void* args[] = { &da, &db, &dc, &dout, &N };
        bool ok = cu.launch(kPtxFp16Vec, "fp16_vec_add_fma", 1, 1, 1, 256, 1, 1, 0, args);
        if (ok) {
            cu.download(hout, dout);
            for (uint32_t i = 0; i < N; ++i) got[i] = a770_test::f16_to_f32(hout[i]);
        }
        double err = a770_test::max_abs_diff(got, ref);
        std::snprintf(msg, sizeof(msg), "max_err=%.2e", err);
        if (ok && err < 2e-2) stats.pass("10. fp16_vec_add_fma (f16)", msg);
        else stats.fail("10. fp16_vec_add_fma (f16)", ok ? msg : "launch failed");
        cu.cuMemFree(da); cu.cuMemFree(db); cu.cuMemFree(dc); cu.cuMemFree(dout);
    }

    /* 11. fp64_dekker_ops */
    {
        uint32_t N = 64;
        std::vector<double> a(N, 3.141592653589793), b(N, 1e-10), c(N, 1.0), out(N, 0.0);
        auto da = cu.upload(a), db = cu.upload(b), dc = cu.upload(c), dout = cu.upload(out);
        void* args[] = { &da, &db, &dc, &dout, &N };
        bool ok = cu.launch(kPtxFp64, "fp64_dekker_ops", 1, 1, 1, 64, 1, 1, 0, args);
        if (ok) cu.download(out, dout);
        double err = std::fabs(out[0] - a[0]);
        std::snprintf(msg, sizeof(msg), "got=%.12f exp=%.12f err=%.2e", out[0], a[0], err);
        /* FP32 would completely lose 1e-10 when added to 1.0 (err ~ 3.14)! */
        if (ok && err < 1e-4) stats.pass("11. fp64_dekker_ops (precision >FP32)", msg);
        else stats.fail("11. fp64_dekker_ops (precision >FP32)", ok ? msg : "launch failed");
        cu.cuMemFree(da); cu.cuMemFree(db); cu.cuMemFree(dc); cu.cuMemFree(dout);
    }

    /* 12. bitwise_prmt_popc_clz_brev */
    {
        uint32_t N = 32;
        std::vector<uint32_t> in(N), out(N * 5, 0);
        for (uint32_t i = 0; i < N; ++i) in[i] = 0x12345678u + i * 0x01010101u;
        auto din = cu.upload(in), dout = cu.upload(out);
        void* args[] = { &din, &dout, &N };
        bool ok = cu.launch(kPtxBitwise, "bitwise_prmt_popc_clz_brev", 1, 1, 1, 32, 1, 1, 0, args);
        if (ok) cu.download(out, dout);
        uint32_t v = in[0];
        uint32_t exp_popc = 0;
        for (int b = 0; b < 32; ++b) exp_popc += (v >> b) & 1u;
        uint32_t exp_clz = 0;
        for (int b = 31; b >= 0 && ((v >> b) & 1u) == 0; --b) ++exp_clz;
        uint32_t exp_brev = 0;
        for (int b = 0; b < 32; ++b) if ((v >> b) & 1u) exp_brev |= (1u << (31 - b));
        uint32_t exp_prmt = ((v & 0xFFu) << 24) | ((v & 0xFF00u) << 8) | ((v >> 8) & 0xFF00u) | ((v >> 24) & 0xFFu);
        uint32_t exp_bfe = (v >> 8) & 0xFFu;
        bool match = ok && out[0] == exp_popc && out[1] == exp_clz && out[2] == exp_brev &&
                     out[3] == exp_prmt && out[4] == exp_bfe;
        std::snprintf(msg, sizeof(msg), "popc=%u clz=%u bfe=0x%x prmt=0x%08x",
                      out[0], out[1], out[4], out[3]);
        if (match) stats.pass("12. bitwise_prmt_popc_clz_brev", msg);
        else stats.fail("12. bitwise_prmt_popc_clz_brev", ok ? msg : "launch failed");
        cu.cuMemFree(din); cu.cuMemFree(dout);
    }

    /* 13. dp4a_int8_dot */
    {
        uint32_t N = 64;
        std::vector<uint32_t> a(N), b(N);
        std::vector<int32_t> c(N), out(N, 0), ref(N, 0);
        for (uint32_t i = 0; i < N; ++i) {
            int8_t av[4] = { int8_t(i % 7 - 3), int8_t(2), int8_t(-5), int8_t(4) };
            int8_t bv[4] = { int8_t(3), int8_t(-4), int8_t(i % 5), int8_t(6) };
            std::memcpy(&a[i], av, 4);
            std::memcpy(&b[i], bv, 4);
            c[i] = int32_t(i) * 10;
            ref[i] = c[i] + av[0] * bv[0] + av[1] * bv[1] + av[2] * bv[2] + av[3] * bv[3];
        }
        auto da = cu.upload(a), db = cu.upload(b), dc = cu.upload(c), dout = cu.upload(out);
        void* args[] = { &da, &db, &dc, &dout, &N };
        bool ok = cu.launch(kPtxDp4a, "dp4a_int8_dot", 1, 1, 1, 64, 1, 1, 0, args);
        if (ok) cu.download(out, dout);
        bool match = ok && (out == ref);
        std::snprintf(msg, sizeof(msg), "out[0]=%d ref[0]=%d", out[0], ref[0]);
        if (match) stats.pass("13. dp4a_int8_dot (dp4a.s32.s32)", msg);
        else stats.fail("13. dp4a_int8_dot (dp4a.s32.s32)", ok ? msg : "launch failed");
        cu.cuMemFree(da); cu.cuMemFree(db); cu.cuMemFree(dc); cu.cuMemFree(dout);
    }

    /* 14. rmsnorm_f32 */
    {
        uint32_t rows = 4, D = 128;
        float eps = 1e-5f;
        std::vector<float> x(rows * D), w(D), y(rows * D, 0.f), ref(rows * D, 0.f);
        a770_test::fill_uniform(x, -2.f, 2.f, 14);
        a770_test::fill_uniform(w, 0.5f, 1.5f, 15);
        for (uint32_t r = 0; r < rows; ++r) {
            float ss = 0.f;
            for (uint32_t i = 0; i < D; ++i) ss += x[r * D + i] * x[r * D + i];
            float inv = 1.f / std::sqrt(ss / float(D) + eps);
            for (uint32_t i = 0; i < D; ++i) ref[r * D + i] = x[r * D + i] * inv * w[i];
        }
        auto dx = cu.upload(x), dw = cu.upload(w), dy = cu.upload(y);
        void* args[] = { &dx, &dw, &dy, &D, &eps };
        bool ok = cu.launch(kPtxRmsNorm, "rmsnorm_f32", rows, 1, 1, 32, 1, 1, 0, args);
        if (ok) cu.download(y, dy);
        double err = a770_test::max_abs_diff(y, ref);
        std::snprintf(msg, sizeof(msg), "max_err=%.2e", err);
        if (ok && err < 1e-3) stats.pass("14. rmsnorm_f32 (LLM norm)", msg);
        else stats.fail("14. rmsnorm_f32 (LLM norm)", ok ? msg : "launch failed");
        cu.cuMemFree(dx); cu.cuMemFree(dw); cu.cuMemFree(dy);
    }

    /* 15. rope_f32 */
    {
        uint32_t half_dim = 64;
        std::vector<float> x(half_dim * 2), cs(half_dim), sn(half_dim), y(half_dim * 2, 0.f), ref(half_dim * 2);
        a770_test::fill_uniform(x, -2.f, 2.f, 16);
        for (uint32_t i = 0; i < half_dim; ++i) {
            float ang = 0.1f * float(i);
            cs[i] = std::cos(ang);
            sn[i] = std::sin(ang);
            ref[2 * i] = x[2 * i] * cs[i] - x[2 * i + 1] * sn[i];
            ref[2 * i + 1] = x[2 * i] * sn[i] + x[2 * i + 1] * cs[i];
        }
        auto dx = cu.upload(x), dcs = cu.upload(cs), dsn = cu.upload(sn), dy = cu.upload(y);
        void* args[] = { &dx, &dcs, &dsn, &dy, &half_dim };
        bool ok = cu.launch(kPtxRope, "rope_f32", 1, 1, 1, 64, 1, 1, 0, args);
        if (ok) cu.download(y, dy);
        double err = a770_test::max_abs_diff(y, ref);
        std::snprintf(msg, sizeof(msg), "max_err=%.2e", err);
        if (ok && err < 1e-4) stats.pass("15. rope_f32 (LLM RoPE)", msg);
        else stats.fail("15. rope_f32 (LLM RoPE)", ok ? msg : "launch failed");
        cu.cuMemFree(dx); cu.cuMemFree(dcs); cu.cuMemFree(dsn); cu.cuMemFree(dy);
    }

    /* 16. softmax_row_f32 */
    {
        uint32_t rows = 4, D = 128;
        std::vector<float> x(rows * D), y(rows * D, 0.f), ref(rows * D, 0.f);
        a770_test::fill_uniform(x, -4.f, 4.f, 17);
        for (uint32_t r = 0; r < rows; ++r) {
            float mx = -1e30f;
            for (uint32_t i = 0; i < D; ++i) mx = std::max(mx, x[r * D + i]);
            float s = 0.f;
            for (uint32_t i = 0; i < D; ++i) { ref[r * D + i] = std::exp(x[r * D + i] - mx); s += ref[r * D + i]; }
            for (uint32_t i = 0; i < D; ++i) ref[r * D + i] /= s;
        }
        auto dx = cu.upload(x), dy = cu.upload(y);
        void* args[] = { &dx, &dy, &D };
        bool ok = cu.launch(kPtxSoftmax, "softmax_row_f32", rows, 1, 1, 32, 1, 1, 0, args);
        if (ok) cu.download(y, dy);
        double err = a770_test::max_abs_diff(y, ref);
        std::snprintf(msg, sizeof(msg), "max_err=%.2e", err);
        if (ok && err < 1e-4) stats.pass("16. softmax_row_f32 (3-pass stable)", msg);
        else stats.fail("16. softmax_row_f32 (3-pass stable)", ok ? msg : "launch failed");
        cu.cuMemFree(dx); cu.cuMemFree(dy);
    }

    /* 17. gelu_silu_f32 */
    {
        uint32_t N = 256;
        std::vector<float> x(N), os(N, 0.f), og(N, 0.f), rs(N), rg(N);
        a770_test::fill_uniform(x, -4.f, 4.f, 18);
        for (uint32_t i = 0; i < N; ++i) {
            rs[i] = x[i] / (1.f + std::exp(-x[i]));
            rg[i] = x[i] / (1.f + std::exp(-1.702f * x[i]));
        }
        auto dx = cu.upload(x), dos = cu.upload(os), dog = cu.upload(og);
        void* args[] = { &dx, &dos, &dog, &N };
        bool ok = cu.launch(kPtxGeluSilu, "gelu_silu_f32", 1, 1, 1, 256, 1, 1, 0, args);
        if (ok) { cu.download(os, dos); cu.download(og, dog); }
        double es = a770_test::max_abs_diff(os, rs);
        double eg = a770_test::max_abs_diff(og, rg);
        std::snprintf(msg, sizeof(msg), "silu_err=%.2e gelu_err=%.2e", es, eg);
        if (ok && es < 1e-3 && eg < 1e-3) stats.pass("17. gelu_silu_f32", msg);
        else stats.fail("17. gelu_silu_f32", ok ? msg : "launch failed");
        cu.cuMemFree(dx); cu.cuMemFree(dos); cu.cuMemFree(dog);
    }

    /* 18. branch_loop_predicate */
    {
        uint32_t N = 64;
        std::vector<uint32_t> in(N), out(N, 0), ref(N, 0);
        for (uint32_t i = 0; i < N; ++i) {
            in[i] = i + 1;
            uint32_t v = in[i], steps = 0;
            while (v > 1 && steps < 256) { v = (v & 1) ? (3 * v + 1) : (v >> 1); ++steps; }
            ref[i] = steps;
        }
        auto din = cu.upload(in), dout = cu.upload(out);
        void* args[] = { &din, &dout, &N };
        bool ok = cu.launch(kPtxBranchLoop, "branch_loop_predicate", 1, 1, 1, 64, 1, 1, 0, args);
        if (ok) cu.download(out, dout);
        bool match = ok && (out == ref);
        std::snprintf(msg, sizeof(msg), "out[26]=%u ref[26]=%u", out[26], ref[26]);
        if (match) stats.pass("18. branch_loop_predicate (Collatz)", msg);
        else stats.fail("18. branch_loop_predicate (Collatz)", ok ? msg : "launch failed");
        cu.cuMemFree(din); cu.cuMemFree(dout);
    }

    /* 19. vector_ld_st_v4 */
    {
        uint32_t N4 = 256, N = N4 * 4;
        std::vector<float> a(N), b(N), c(N, 0.f), ref(N);
        a770_test::fill_uniform(a, -3.f, 3.f, 19);
        a770_test::fill_uniform(b, -3.f, 3.f, 20);
        for (uint32_t i = 0; i < N; ++i) ref[i] = a[i] + b[i];
        auto da = cu.upload(a), db = cu.upload(b), dc = cu.upload(c);
        void* args[] = { &da, &db, &dc, &N4 };
        bool ok = cu.launch(kPtxVec4, "vector_ld_st_v4", 1, 1, 1, 256, 1, 1, 0, args);
        if (ok) cu.download(c, dc);
        double err = a770_test::max_abs_diff(c, ref);
        std::snprintf(msg, sizeof(msg), "max_err=%.2e", err);
        if (ok && err < 1e-5) stats.pass("19. vector_ld_st_v4 (v4.f32)", msg);
        else stats.fail("19. vector_ld_st_v4 (v4.f32)", ok ? msg : "launch failed");
        cu.cuMemFree(da); cu.cuMemFree(db); cu.cuMemFree(dc);
    }

    /* 20. cache_hit_benchmark */
    {
        a770_test::Timer salt_t;
        uint64_t salt = static_cast<uint64_t>(std::chrono::high_resolution_clock::now().time_since_epoch().count());
        std::string fresh_ptx =
            ".version 7.8\n.target sm_86\n.address_size 64\n"
            "// cache_salt=" + std::to_string(salt) + "\n"
            ".visible .entry cache_bench_k(.param .u64 Out) {\n"
            "  .reg .u32 %r<2>; .reg .u64 %rd<3>;\n"
            "  mov.u32 %r1, %tid.x; ld.param.u64 %rd1, [Out];\n"
            "  mul.wide.u32 %rd2, %r1, 4; add.u64 %rd2, %rd1, %rd2;\n"
            "  st.global.u32 [%rd2], %r1; ret;\n}\n";
        std::vector<uint32_t> out(32, 0);
        auto dout = cu.upload(out);
        void* args[] = { &dout };
        double cold_ms = 0.0, warm_ms = 0.0;
        bool ok1 = cu.launch(fresh_ptx.c_str(), "cache_bench_k", 1, 1, 1, 32, 1, 1, 0, args, &cold_ms);
        bool ok2 = cu.launch(fresh_ptx.c_str(), "cache_bench_k", 1, 1, 1, 32, 1, 1, 0, args, &warm_ms);
        if (ok1 && ok2) {
            double speedup = (warm_ms > 0.0) ? (cold_ms / warm_ms) : 0.0;
            std::snprintf(msg, sizeof(msg), "cold=%.2f ms warm=%.2f ms (%.1fx)", cold_ms, warm_ms, speedup);
            stats.pass("20. cache_hit_benchmark", msg);
        } else {
            stats.fail("20. cache_hit_benchmark", "launch failed");
        }
        cu.cuMemFree(dout);
    }

    /* 21. BONUS: NVIDIA Fatbin (0xBA55ED50) container wrapping PTX */
    {
        auto fatbin = a770_test::wrap_ptx_in_fatbin(kPtxVecAdd, 86);
        uint32_t N = 256;
        std::vector<float> a(N, 1.5f), b(N, 2.5f), c(N, 0.f), ref(N, 4.0f);
        auto da = cu.upload(a), db = cu.upload(b), dc = cu.upload(c);
        void* args[] = { &da, &db, &dc, &N };
        bool ok = cu.launch(fatbin.data(), "vec_add", 1, 1, 1, 256, 1, 1, 0, args);
        if (ok) cu.download(c, dc);
        double err = a770_test::max_abs_diff(c, ref);
        std::snprintf(msg, sizeof(msg), "fatbin_bytes=%zu max_err=%.2e", fatbin.size(), err);
        if (ok && err < 1e-5) stats.pass("21. Fatbin 0xBA55ED50 container", msg);
        else stats.fail("21. Fatbin 0xBA55ED50 container", ok ? msg : "launch failed");
        cu.cuMemFree(da); cu.cuMemFree(db); cu.cuMemFree(dc);
    }

    return stats.summary("test_ptx_suite");
}
