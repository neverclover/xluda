#include "test_common.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

struct cufftComplex { float x, y; };
struct cufftDoubleComplex { double x, y; };
typedef int cufftHandle;
typedef int cufftResult;
static constexpr cufftResult CUFFT_SUCCESS = 0;
static constexpr int CUFFT_C2C = 0x29;
static constexpr int CUFFT_R2C = 0x2a;
static constexpr int CUFFT_C2R = 0x2c;
static constexpr int CUFFT_Z2Z = 0x69;
static constexpr int CUFFT_FORWARD = -1;
static constexpr int CUFFT_INVERSE = 1;

static constexpr int CUDA_R_32F = 0;
static constexpr int CUDA_R_64F = 1;
static constexpr int CUDA_R_16F = 2;
static constexpr int CUDA_C_32F = 4;
static constexpr int CUDA_C_64F = 5;
static constexpr int CUDA_C_16F = 6;

struct fftw_iodim { int n, is, os; };
struct fftw_iodim64 { ptrdiff_t n, is, os; };
typedef double fftw_complex[2];
typedef float fftwf_complex[2];

typedef void* nvJitLinkHandle;
typedef int nvJitLinkResult;
static constexpr nvJitLinkResult NVJITLINK_SUCCESS = 0;
static constexpr int NVJITLINK_INPUT_PTX = 2;

static const char* kPtxAddOne = R"(
.version 7.0
.target sm_80
.address_size 64

.visible .entry add_one_f32(
    .param .u64 p_data,
    .param .u32 p_n
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<5>;
    .reg .b64 %rd<4>;
    .reg .f32 %f<3>;

    ld.param.u64 %rd1, [p_data];
    ld.param.u32 %r1, [p_n];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.s32 %r2, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r2, %r1;
    @%p1 bra DONE;
    mul.wide.u32 %rd2, %r2, 4;
    add.u64 %rd3, %rd1, %rd2;
    ld.global.f32 %f1, [%rd3];
    add.f32 %f2, %f1, 1.0;
    st.global.f32 [%rd3], %f2;
DONE:
    ret;
}
)";

static const char* kPtxScaleTwo = R"(
.version 7.0
.target sm_80
.address_size 64

.visible .entry scale_two_f32(
    .param .u64 p_data,
    .param .u32 p_n
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<5>;
    .reg .b64 %rd<4>;
    .reg .f32 %f<3>;

    ld.param.u64 %rd1, [p_data];
    ld.param.u32 %r1, [p_n];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.s32 %r2, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r2, %r1;
    @%p1 bra DONE;
    mul.wide.u32 %rd2, %r2, 4;
    add.u64 %rd3, %rd1, %rd2;
    ld.global.f32 %f1, [%rd3];
    mul.f32 %f2, %f1, 2.0;
    st.global.f32 [%rd3], %f2;
DONE:
    ret;
}
)";

static const char* kPtxAddBias = R"(
.version 7.0
.target sm_80
.address_size 64

.visible .entry add_bias_f32(
    .param .u64 p_data,
    .param .f32 p_bias,
    .param .u32 p_n
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<5>;
    .reg .b64 %rd<4>;
    .reg .f32 %f<4>;

    ld.param.u64 %rd1, [p_data];
    ld.param.f32 %f3, [p_bias];
    ld.param.u32 %r1, [p_n];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.s32 %r2, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r2, %r1;
    @%p1 bra DONE;
    mul.wide.u32 %rd2, %r2, 4;
    add.u64 %rd3, %rd1, %rd2;
    ld.global.f32 %f1, [%rd3];
    add.f32 %f2, %f1, %f3;
    st.global.f32 [%rd3], %f2;
DONE:
    ret;
}
)";

static const char* kExpectedCufftwExports[] = {
    "fftw_cleanup", "fftw_cost", "fftw_destroy_plan", "fftw_execute",
    "fftw_execute_dft", "fftw_execute_dft_c2r", "fftw_execute_dft_r2c",
    "fftw_export_wisdom_to_file", "fftw_flops", "fftw_free",
    "fftw_import_wisdom_from_file", "fftw_malloc",
    "fftw_plan_dft", "fftw_plan_dft_1d", "fftw_plan_dft_2d", "fftw_plan_dft_3d",
    "fftw_plan_dft_c2r", "fftw_plan_dft_c2r_1d", "fftw_plan_dft_c2r_2d", "fftw_plan_dft_c2r_3d",
    "fftw_plan_dft_r2c", "fftw_plan_dft_r2c_1d", "fftw_plan_dft_r2c_2d", "fftw_plan_dft_r2c_3d",
    "fftw_plan_guru64_dft", "fftw_plan_guru64_dft_c2r", "fftw_plan_guru64_dft_r2c",
    "fftw_plan_guru_dft", "fftw_plan_guru_dft_c2r", "fftw_plan_guru_dft_r2c",
    "fftw_plan_many_dft", "fftw_plan_many_dft_c2r", "fftw_plan_many_dft_r2c",
    "fftw_print_plan", "fftw_set_timelimit",
    "fftwf_cleanup", "fftwf_cost", "fftwf_destroy_plan", "fftwf_execute",
    "fftwf_execute_dft", "fftwf_execute_dft_c2r", "fftwf_execute_dft_r2c",
    "fftwf_export_wisdom_to_file", "fftwf_flops", "fftwf_free",
    "fftwf_import_wisdom_from_file", "fftwf_malloc",
    "fftwf_plan_dft", "fftwf_plan_dft_1d", "fftwf_plan_dft_2d", "fftwf_plan_dft_3d",
    "fftwf_plan_dft_c2r", "fftwf_plan_dft_c2r_1d", "fftwf_plan_dft_c2r_2d", "fftwf_plan_dft_c2r_3d",
    "fftwf_plan_dft_r2c", "fftwf_plan_dft_r2c_1d", "fftwf_plan_dft_r2c_2d", "fftwf_plan_dft_r2c_3d",
    "fftwf_plan_guru64_dft", "fftwf_plan_guru64_dft_c2r", "fftwf_plan_guru64_dft_r2c",
    "fftwf_plan_guru_dft", "fftwf_plan_guru_dft_c2r", "fftwf_plan_guru_dft_r2c",
    "fftwf_plan_many_dft", "fftwf_plan_many_dft_c2r", "fftwf_plan_many_dft_r2c",
    "fftwf_print_plan", "fftwf_set_timelimit"
};

int main(int argc, char** argv) {
    a770_test::TestStats stats;
    const std::string bin_dir = a770_test::get_bin_dir_from_args(argc, argv);
    char msg[256] = {};

    std::printf("=== cuda-a770 cuFFT Xt / cuFFTW / nvJitLink Suite ===\n");
    a770_test::DynLib cu, rt, fft, fftw, nvjl;
    if (!rt.load("cudart64_12.dll", bin_dir)) {
        stats.fail("LoadLibrary(cudart64_12.dll)");
        return stats.summary("test_cufftw_jitlink");
    }
    auto cudaMalloc = rt.sym<cudaError_t(*)(void**, size_t)>("cudaMalloc");
    auto cudaFree = rt.sym<cudaError_t(*)(void*)>("cudaFree");
    auto cudaMemcpy = rt.sym<cudaError_t(*)(void*, const void*, size_t, int)>("cudaMemcpy");
    auto cudaDeviceSynchronize = rt.sym<cudaError_t(*)(void)>("cudaDeviceSynchronize");

    // =====================================================================
    // 1. cuFFT Xt / 64-bit plan APIs
    // =====================================================================
    if (!fft.load("cufft64_11.dll", bin_dir)) {
        stats.fail("LoadLibrary(cufft64_11.dll)");
    } else {
        auto getVer = fft.sym<cufftResult(*)(int*)>("cufftGetVersion");
        auto getProp = fft.sym<cufftResult(*)(int, int*)>("cufftGetProperty");
        auto create = fft.sym<cufftResult(*)(cufftHandle*)>("cufftCreate");
        auto destroy = fft.sym<cufftResult(*)(cufftHandle)>("cufftDestroy");
        auto setAuto = fft.sym<cufftResult(*)(cufftHandle, int)>("cufftSetAutoAllocation");
        auto setWork = fft.sym<cufftResult(*)(cufftHandle, void*)>("cufftSetWorkArea");
        auto setStream = fft.sym<cufftResult(*)(cufftHandle, cudaStream_t)>("cufftSetStream");
        auto getSize = fft.sym<cufftResult(*)(cufftHandle, size_t*)>("cufftGetSize");
        auto getSizeMany64 = fft.sym<cufftResult(*)(cufftHandle, int, long long*, long long*, long long, long long, long long*, long long, long long, int, long long, size_t*)>("cufftGetSizeMany64");
        auto makeMany64 = fft.sym<cufftResult(*)(cufftHandle, int, long long*, long long*, long long, long long, long long*, long long, long long, int, long long, size_t*)>("cufftMakePlanMany64");
        auto xtGetSizeMany = fft.sym<cufftResult(*)(cufftHandle, int, long long*, long long*, long long, long long, int, long long*, long long, long long, int, long long, size_t*, int)>("cufftXtGetSizeMany");
        auto xtMakeMany = fft.sym<cufftResult(*)(cufftHandle, int, long long*, long long*, long long, long long, int, long long*, long long, long long, int, long long, size_t*, int)>("cufftXtMakePlanMany");
        auto xtSetWork = fft.sym<cufftResult(*)(cufftHandle, void*)>("cufftXtSetWorkArea");
        auto xtSetPolicy = fft.sym<cufftResult(*)(cufftHandle, int, size_t*)>("cufftXtSetWorkAreaPolicy");
        auto xtExec = fft.sym<cufftResult(*)(cufftHandle, void*, void*, int)>("cufftXtExec");

        int ver = 0, maj = 0, min = 0, pat = 0;
        if (getVer && getProp && getVer(&ver) == CUFFT_SUCCESS &&
            getProp(0, &maj) == CUFFT_SUCCESS && getProp(1, &min) == CUFFT_SUCCESS && getProp(2, &pat) == CUFFT_SUCCESS) {
            std::snprintf(msg, sizeof(msg), "ver=%d (%d.%d.%d)", ver, maj, min, pat);
            if (maj == 11) stats.pass("cufftGetVersion/Property", msg);
            else stats.fail("cufftGetVersion/Property", msg);
        } else {
            stats.fail("cufftGetVersion/Property");
        }

        // Xt C2C FP32 batched round-trip with manual work area
        if (create && destroy && setAuto && setWork && setStream && getSize &&
            xtGetSizeMany && xtMakeMany && xtSetWork && xtSetPolicy && xtExec) {
            cufftHandle h = 0;
            long long n[1] = { 256 };
            long long batch = 4;
            size_t ws_est = 0, ws_plan = 0, ws_get = 0, ws_pol = 0;
            cufftResult r = create(&h);
            setAuto(h, 0);
            setStream(h, nullptr);
            r |= xtGetSizeMany(h, 1, n, nullptr, 1, 256, CUDA_C_32F, nullptr, 1, 256, CUDA_C_32F, batch, &ws_est, CUDA_C_32F);
            r |= xtMakeMany(h, 1, n, nullptr, 1, 256, CUDA_C_32F, nullptr, 1, 256, CUDA_C_32F, batch, &ws_plan, CUDA_C_32F);
            r |= getSize(h, &ws_get);
            r |= xtSetPolicy(h, 1, &ws_pol);
            void* d_work = nullptr;
            if (ws_plan > 0) cudaMalloc(&d_work, ws_plan);
            r |= xtSetWork(h, d_work);

            const int total = 256 * 4;
            std::vector<cufftComplex> in(total), out(total);
            for (int i = 0; i < total; ++i) {
                in[i].x = std::sin(0.07f * i);
                in[i].y = std::cos(0.05f * i);
            }
            void* d = nullptr;
            cudaMalloc(&d, total * sizeof(cufftComplex));
            cudaMemcpy(d, in.data(), total * sizeof(cufftComplex), cudaMemcpyHostToDevice);
            r |= xtExec(h, d, d, CUFFT_FORWARD);
            r |= xtExec(h, d, d, CUFFT_INVERSE);
            cudaDeviceSynchronize();
            cudaMemcpy(out.data(), d, total * sizeof(cufftComplex), cudaMemcpyDeviceToHost);
            cudaFree(d);
            if (d_work) cudaFree(d_work);
            destroy(h);

            double mx = 0.0;
            for (int i = 0; i < total; ++i) {
                mx = std::max(mx, std::fabs(double(out[i].x) / 256.0 - in[i].x));
                mx = std::max(mx, std::fabs(double(out[i].y) / 256.0 - in[i].y));
            }
            std::snprintf(msg, sizeof(msg), "ws=%zu max_err=%.2e", ws_plan, mx);
            if (r == CUFFT_SUCCESS && ws_est == ws_plan && ws_get == ws_plan && mx < 1e-4)
                stats.pass("cufftXtMakePlanMany+Exec FP32 batch", msg);
            else stats.fail("cufftXtMakePlanMany+Exec FP32 batch", msg);

            // Xt C2C FP16 staging round-trip
            h = 0;
            long long n16[1] = { 128 };
            ws_plan = 0;
            r = create(&h);
            r |= xtMakeMany(h, 1, n16, nullptr, 1, 128, CUDA_C_16F, nullptr, 1, 128, CUDA_C_16F, 2, &ws_plan, CUDA_C_16F);
            const int tot16 = 256;
            std::vector<uint16_t> h16_in(tot16 * 2), h16_out(tot16 * 2);
            std::vector<float> ref16(tot16 * 2);
            for (int i = 0; i < tot16 * 2; ++i) {
                float v = 0.25f * std::sin(0.11f * i);
                h16_in[i] = a770_test::f32_to_f16(v);
                ref16[i] = a770_test::f16_to_f32(h16_in[i]);
            }
            void *d16_a = nullptr, *d16_b = nullptr;
            cudaMalloc(&d16_a, h16_in.size() * 2);
            cudaMalloc(&d16_b, h16_in.size() * 2);
            cudaMemcpy(d16_a, h16_in.data(), h16_in.size() * 2, cudaMemcpyHostToDevice);
            r |= xtExec(h, d16_a, d16_b, CUFFT_FORWARD);
            r |= xtExec(h, d16_b, d16_a, CUFFT_INVERSE);
            cudaDeviceSynchronize();
            cudaMemcpy(h16_out.data(), d16_a, h16_in.size() * 2, cudaMemcpyDeviceToHost);
            cudaFree(d16_a); cudaFree(d16_b);
            destroy(h);
            mx = 0.0;
            for (int i = 0; i < tot16 * 2; ++i) {
                mx = std::max(mx, std::fabs(double(a770_test::f16_to_f32(h16_out[i])) / 128.0 - ref16[i]));
            }
            std::snprintf(msg, sizeof(msg), "max_err=%.2e", mx);
            if (r == CUFFT_SUCCESS && mx < 5e-2) stats.pass("cufftXtMakePlanMany+Exec FP16 staged", msg);
            else stats.fail("cufftXtMakePlanMany+Exec FP16 staged", msg);
        } else {
            stats.fail("cufftXt symbols missing");
        }

        // Many64 + Z2Z FP64 round-trip
        if (create && destroy && getSizeMany64 && makeMany64 && xtExec) {
            cufftHandle h = 0;
            long long n64[1] = { 128 };
            size_t ws64 = 0, ws_est64 = 0;
            cufftResult r = create(&h);
            r |= getSizeMany64(h, 1, n64, nullptr, 1, 128, nullptr, 1, 128, CUFFT_Z2Z, 2, &ws_est64);
            r |= makeMany64(h, 1, n64, nullptr, 1, 128, nullptr, 1, 128, CUFFT_Z2Z, 2, &ws64);
            std::vector<cufftDoubleComplex> in(256), out(256);
            for (int i = 0; i < 256; ++i) {
                in[i].x = std::sin(0.09 * i);
                in[i].y = std::cos(0.04 * i);
            }
            void* d = nullptr;
            cudaMalloc(&d, 256 * sizeof(cufftDoubleComplex));
            cudaMemcpy(d, in.data(), 256 * sizeof(cufftDoubleComplex), cudaMemcpyHostToDevice);
            r |= xtExec(h, d, d, CUFFT_FORWARD);
            r |= xtExec(h, d, d, CUFFT_INVERSE);
            cudaDeviceSynchronize();
            cudaMemcpy(out.data(), d, 256 * sizeof(cufftDoubleComplex), cudaMemcpyDeviceToHost);
            cudaFree(d);
            destroy(h);
            double mx = 0.0;
            for (int i = 0; i < 256; ++i) {
                mx = std::max(mx, std::fabs(out[i].x / 128.0 - in[i].x));
                mx = std::max(mx, std::fabs(out[i].y / 128.0 - in[i].y));
            }
            std::snprintf(msg, sizeof(msg), "ws=%zu max_err=%.2e", ws64, mx);
            if (r == CUFFT_SUCCESS && ws64 == ws_est64 && mx < 1e-10)
                stats.pass("cufftMakePlanMany64+XtExec Z2Z", msg);
            else stats.fail("cufftMakePlanMany64+XtExec Z2Z", msg);
        }
    }

    // =====================================================================
    // 2. cuFFTW (FFTW3 wrapper)
    // =====================================================================
    if (!fftw.load("cufftw64_11.dll", bin_dir)) {
        stats.fail("LoadLibrary(cufftw64_11.dll)");
    } else {
        int found = 0, total_exp = int(sizeof(kExpectedCufftwExports) / sizeof(kExpectedCufftwExports[0]));
        for (int i = 0; i < total_exp; ++i) {
            if (fftw.sym<void*>(kExpectedCufftwExports[i])) ++found;
        }
        std::snprintf(msg, sizeof(msg), "%d/%d", found, total_exp);
        if (found == total_exp) stats.pass("cufftw64_11 exports present", msg);
        else stats.fail("cufftw64_11 exports present", msg);

        auto fmalloc = fftw.sym<void*(*)(size_t)>("fftwf_malloc");
        auto ffree = fftw.sym<void(*)(void*)>("fftwf_free");
        auto fplan1d = fftw.sym<void*(*)(int, fftwf_complex*, fftwf_complex*, int, unsigned)>("fftwf_plan_dft_1d");
        auto fplan_r2c = fftw.sym<void*(*)(int, float*, fftwf_complex*, unsigned)>("fftwf_plan_dft_r2c_1d");
        auto fplan_c2r = fftw.sym<void*(*)(int, fftwf_complex*, float*, unsigned)>("fftwf_plan_dft_c2r_1d");
        auto fplan_many = fftw.sym<void*(*)(int, const int*, int, fftwf_complex*, const int*, int, int, fftwf_complex*, const int*, int, int, int, unsigned)>("fftwf_plan_many_dft");
        auto fplan_guru = fftw.sym<void*(*)(int, const fftw_iodim*, int, const fftw_iodim*, fftwf_complex*, fftwf_complex*, int, unsigned)>("fftwf_plan_guru_dft");
        auto fplan_guru64 = fftw.sym<void*(*)(int, const fftw_iodim64*, int, const fftw_iodim64*, fftwf_complex*, fftwf_complex*, int, unsigned)>("fftwf_plan_guru64_dft");
        auto fexec = fftw.sym<void(*)(const void*)>("fftwf_execute");
        auto fdestroy = fftw.sym<void(*)(void*)>("fftwf_destroy_plan");
        auto fflops = fftw.sym<void(*)(const void*, double*, double*, double*)>("fftwf_flops");
        auto fcost = fftw.sym<double(*)(const void*)>("fftwf_cost");

        auto dmalloc = fftw.sym<void*(*)(size_t)>("fftw_malloc");
        auto dfree = fftw.sym<void(*)(void*)>("fftw_free");
        auto dplan1d = fftw.sym<void*(*)(int, fftw_complex*, fftw_complex*, int, unsigned)>("fftw_plan_dft_1d");
        auto dexec = fftw.sym<void(*)(const void*)>("fftw_execute");
        auto ddestroy = fftw.sym<void(*)(void*)>("fftw_destroy_plan");

        // Float 1D host pointer round-trip
        {
            const int N = 512;
            auto* a = (fftwf_complex*)fmalloc(N * sizeof(fftwf_complex));
            auto* b = (fftwf_complex*)fmalloc(N * sizeof(fftwf_complex));
            std::vector<float> orig_re(N), orig_im(N);
            for (int i = 0; i < N; ++i) {
                orig_re[i] = std::sin(0.05f * i);
                orig_im[i] = std::cos(0.09f * i);
                a[i][0] = orig_re[i]; a[i][1] = orig_im[i];
            }
            void* pf = fplan1d(N, a, b, CUFFT_FORWARD, 0);
            void* pb = fplan1d(N, b, a, CUFFT_INVERSE, 0);
            double fa = 0, fm = 0, ff = 0;
            fflops(pf, &fa, &fm, &ff);
            double cst = fcost(pf);
            fexec(pf);
            fexec(pb);
            fdestroy(pf);
            fdestroy(pb);
            double mx = 0.0;
            for (int i = 0; i < N; ++i) {
                mx = std::max(mx, std::fabs(double(a[i][0]) / N - orig_re[i]));
                mx = std::max(mx, std::fabs(double(a[i][1]) / N - orig_im[i]));
            }
            ffree(a); ffree(b);
            std::snprintf(msg, sizeof(msg), "max_err=%.2e cost=%.0f", mx, cst);
            if (mx < 1e-4 && cst > 0.0 && (fa + fm) > 0.0) stats.pass("fftwf_plan_dft_1d host round-trip", msg);
            else stats.fail("fftwf_plan_dft_1d host round-trip", msg);
        }

        // Float R2C + C2R round-trip
        {
            const int N = 256;
            auto* r_in = (float*)fmalloc(N * sizeof(float));
            auto* c_mid = (fftwf_complex*)fmalloc((N / 2 + 1) * sizeof(fftwf_complex));
            auto* r_out = (float*)fmalloc(N * sizeof(float));
            std::vector<float> orig(N);
            for (int i = 0; i < N; ++i) { orig[i] = std::sin(0.13f * i) + 0.3f * std::cos(0.07f * i); r_in[i] = orig[i]; }
            void* pr = fplan_r2c(N, r_in, c_mid, 0);
            void* pc = fplan_c2r(N, c_mid, r_out, 0);
            fexec(pr);
            fexec(pc);
            fdestroy(pr); fdestroy(pc);
            double mx = 0.0;
            for (int i = 0; i < N; ++i) mx = std::max(mx, std::fabs(double(r_out[i]) / N - orig[i]));
            ffree(r_in); ffree(c_mid); ffree(r_out);
            std::snprintf(msg, sizeof(msg), "max_err=%.2e", mx);
            if (mx < 1e-4) stats.pass("fftwf r2c/c2r 1D round-trip", msg);
            else stats.fail("fftwf r2c/c2r 1D round-trip", msg);
        }

        // Float guru & guru64 batched round-trip
        {
            const int N = 64, B = 4, TOT = N * B;
            auto* a = (fftwf_complex*)fmalloc(TOT * sizeof(fftwf_complex));
            auto* b = (fftwf_complex*)fmalloc(TOT * sizeof(fftwf_complex));
            std::vector<float> orig_re(TOT), orig_im(TOT);
            for (int i = 0; i < TOT; ++i) {
                orig_re[i] = std::sin(0.1f * i);
                orig_im[i] = std::cos(0.06f * i);
                a[i][0] = orig_re[i]; a[i][1] = orig_im[i];
            }
            fftw_iodim d{ N, 1, 1 }, hm{ B, N, N };
            fftw_iodim64 d64{ N, 1, 1 }, hm64{ B, N, N };
            void* pf = fplan_guru(1, &d, 1, &hm, a, b, CUFFT_FORWARD, 0);
            void* pb = fplan_guru64(1, &d64, 1, &hm64, b, a, CUFFT_INVERSE, 0);
            fexec(pf);
            fexec(pb);
            fdestroy(pf); fdestroy(pb);
            double mx = 0.0;
            for (int i = 0; i < TOT; ++i) {
                mx = std::max(mx, std::fabs(double(a[i][0]) / N - orig_re[i]));
                mx = std::max(mx, std::fabs(double(a[i][1]) / N - orig_im[i]));
            }
            ffree(a); ffree(b);
            std::snprintf(msg, sizeof(msg), "max_err=%.2e", mx);
            if (mx < 1e-4) stats.pass("fftwf guru + guru64 batch round-trip", msg);
            else stats.fail("fftwf guru + guru64 batch round-trip", msg);
        }

        // Double 1D host round-trip
        {
            const int N = 128;
            auto* a = (fftw_complex*)dmalloc(N * sizeof(fftw_complex));
            std::vector<double> orig_re(N), orig_im(N);
            for (int i = 0; i < N; ++i) {
                orig_re[i] = std::sin(0.08 * i);
                orig_im[i] = std::cos(0.03 * i);
                a[i][0] = orig_re[i]; a[i][1] = orig_im[i];
            }
            void* pf = dplan1d(N, a, a, CUFFT_FORWARD, 0);
            void* pb = dplan1d(N, a, a, CUFFT_INVERSE, 0);
            dexec(pf);
            dexec(pb);
            ddestroy(pf); ddestroy(pb);
            double mx = 0.0;
            for (int i = 0; i < N; ++i) {
                mx = std::max(mx, std::fabs(a[i][0] / N - orig_re[i]));
                mx = std::max(mx, std::fabs(a[i][1] / N - orig_im[i]));
            }
            dfree(a);
            std::snprintf(msg, sizeof(msg), "max_err=%.2e", mx);
            if (mx < 1e-10) stats.pass("fftw_plan_dft_1d FP64 in-place", msg);
            else stats.fail("fftw_plan_dft_1d FP64 in-place", msg);
        }
    }

    // =====================================================================
    // 3. nvJitLink_120_0.dll
    // =====================================================================
    if (!nvjl.load("nvJitLink_120_0.dll", bin_dir) || !cu.load("nvcuda.dll", bin_dir)) {
        stats.fail("LoadLibrary(nvJitLink_120_0.dll / nvcuda.dll)");
    } else {
        auto verFn = nvjl.sym<nvJitLinkResult(*)(unsigned*, unsigned*)>("nvJitLinkVersion");
        auto createFn = nvjl.sym<nvJitLinkResult(*)(nvJitLinkHandle*, uint32_t, const char**)>("nvJitLinkCreate");
        auto destroyFn = nvjl.sym<nvJitLinkResult(*)(nvJitLinkHandle*)>("nvJitLinkDestroy");
        auto addDataFn = nvjl.sym<nvJitLinkResult(*)(nvJitLinkHandle, int, const void*, size_t, const char*)>("nvJitLinkAddData");
        auto addFileFn = nvjl.sym<nvJitLinkResult(*)(nvJitLinkHandle, int, const char*)>("nvJitLinkAddFile");
        auto completeFn = nvjl.sym<nvJitLinkResult(*)(nvJitLinkHandle)>("nvJitLinkComplete");
        auto getPtxSzFn = nvjl.sym<nvJitLinkResult(*)(nvJitLinkHandle, size_t*)>("nvJitLinkGetLinkedPtxSize");
        auto getPtxFn = nvjl.sym<nvJitLinkResult(*)(nvJitLinkHandle, char*)>("nvJitLinkGetLinkedPtx");
        auto getCubinSzFn = nvjl.sym<nvJitLinkResult(*)(nvJitLinkHandle, size_t*)>("nvJitLinkGetLinkedCubinSize");
        auto getCubinFn = nvjl.sym<nvJitLinkResult(*)(nvJitLinkHandle, void*)>("nvJitLinkGetLinkedCubin");
        auto getInfoSzFn = nvjl.sym<nvJitLinkResult(*)(nvJitLinkHandle, size_t*)>("nvJitLinkGetInfoLogSize");
        auto getInfoFn = nvjl.sym<nvJitLinkResult(*)(nvJitLinkHandle, char*)>("nvJitLinkGetInfoLog");
        auto createV124 = nvjl.sym<nvJitLinkResult(*)(nvJitLinkHandle*, uint32_t, const char**)>("__nvJitLinkCreate_12_4");
        auto destroyV124 = nvjl.sym<nvJitLinkResult(*)(nvJitLinkHandle*)>("__nvJitLinkDestroy_12_4");

        auto cuInit = cu.sym<CUresult(*)(unsigned)>("cuInit");
        auto cuModLoad = cu.sym<CUresult(*)(CUmodule*, const void*)>("cuModuleLoadData");
        auto cuModFn = cu.sym<CUresult(*)(CUfunction*, CUmodule, const char*)>("cuModuleGetFunction");
        auto cuModUnload = cu.sym<CUresult(*)(CUmodule)>("cuModuleUnload");
        auto cuLaunch = cu.sym<CUresult(*)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, CUstream, void**, void**)>("cuLaunchKernel");

        unsigned maj = 0, min = 0;
        if (verFn && verFn(&maj, &min) == NVJITLINK_SUCCESS && maj == 12 && min == 4) {
            std::snprintf(msg, sizeof(msg), "%u.%u", maj, min);
            stats.pass("nvJitLinkVersion", msg);
        } else {
            stats.fail("nvJitLinkVersion");
        }

        // Write temp PTX file for AddFile
        std::string tmp_ptx = bin_dir.empty() ? "nvjitlink_tmp_bias.ptx" : (bin_dir + "\\nvjitlink_tmp_bias.ptx");
        {
            std::ofstream ofs(tmp_ptx, std::ios::binary);
            ofs.write(kPtxAddBias, std::strlen(kPtxAddBias));
        }

        nvJitLinkHandle h = nullptr;
        const char* opts[] = { "-arch=sm_80" };
        nvJitLinkResult jr = createFn(&h, 1, opts);
        jr |= addDataFn(h, NVJITLINK_INPUT_PTX, kPtxAddOne, std::strlen(kPtxAddOne) + 1, "add_one.ptx");
        jr |= addDataFn(h, NVJITLINK_INPUT_PTX, kPtxScaleTwo, std::strlen(kPtxScaleTwo) + 1, "scale_two.ptx");
        jr |= addFileFn(h, NVJITLINK_INPUT_PTX, tmp_ptx.c_str());
        jr |= completeFn(h);
        size_t psz = 0, csz = 0, isz = 0;
        jr |= getPtxSzFn(h, &psz);
        jr |= getCubinSzFn(h, &csz);
        jr |= getInfoSzFn(h, &isz);
        std::string ptx(psz, '\0'), info(isz, '\0');
        std::vector<uint8_t> cubin(csz, 0);
        if (psz) jr |= getPtxFn(h, &ptx[0]);
        if (csz) jr |= getCubinFn(h, cubin.data());
        if (isz) jr |= getInfoFn(h, &info[0]);
        destroyFn(&h);
        std::remove(tmp_ptx.c_str());

        std::snprintf(msg, sizeof(msg), "ptx=%zu cubin=%zu", psz, csz);
        if (jr == NVJITLINK_SUCCESS && psz > 100 && csz == psz && isz > 10)
            stats.pass("nvJitLink AddData+AddFile+Complete", msg);
        else stats.fail("nvJitLink AddData+AddFile+Complete", msg);

        // Execute all 3 linked kernels on physical A770!
        cuInit(0);
        CUmodule mod = nullptr;
        CUfunction fn1 = nullptr, fn2 = nullptr, fn3 = nullptr;
        if (cuModLoad(&mod, cubin.data()) == CUDA_SUCCESS &&
            cuModFn(&fn1, mod, "add_one_f32") == CUDA_SUCCESS &&
            cuModFn(&fn2, mod, "scale_two_f32") == CUDA_SUCCESS &&
            cuModFn(&fn3, mod, "add_bias_f32") == CUDA_SUCCESS) {
            const int N = 256;
            std::vector<float> hx(N), hy(N);
            for (int i = 0; i < N; ++i) hx[i] = float(i) * 0.25f;
            void* dx = nullptr;
            cudaMalloc(&dx, N * sizeof(float));
            cudaMemcpy(dx, hx.data(), N * sizeof(float), cudaMemcpyHostToDevice);
            int n_arg = N;
            float bias = 3.5f;
            void* a12[] = { &dx, &n_arg };
            void* a3[] = { &dx, &bias, &n_arg };
            CUresult lr = cuLaunch(fn1, 1, 1, 1, N, 1, 1, 0, nullptr, a12, nullptr);
            lr |= cuLaunch(fn2, 1, 1, 1, N, 1, 1, 0, nullptr, a12, nullptr);
            lr |= cuLaunch(fn3, 1, 1, 1, N, 1, 1, 0, nullptr, a3, nullptr);
            cudaDeviceSynchronize();
            cudaMemcpy(hy.data(), dx, N * sizeof(float), cudaMemcpyDeviceToHost);
            cudaFree(dx);
            cuModUnload(mod);

            double mx = 0.0;
            for (int i = 0; i < N; ++i) {
                double ref = (double(hx[i]) + 1.0) * 2.0 + bias;
                mx = std::max(mx, std::fabs(double(hy[i]) - ref));
            }
            std::snprintf(msg, sizeof(msg), "max_err=%.2e", mx);
            if (lr == CUDA_SUCCESS && mx < 1e-5) stats.pass("nvJitLink -> cuModuleLoadData (3 kernels)", msg);
            else stats.fail("nvJitLink -> cuModuleLoadData (3 kernels)", msg);
        } else {
            stats.fail("nvJitLink -> cuModuleLoadData (3 kernels)", "load/getfunc failed");
        }

        // Versioned entry check
        nvJitLinkHandle hv = nullptr;
        if (createV124 && destroyV124 && createV124(&hv, 0, nullptr) == NVJITLINK_SUCCESS && hv &&
            destroyV124(&hv) == NVJITLINK_SUCCESS && hv == nullptr) {
            stats.pass("nvJitLink versioned _12_4 API");
        } else {
            stats.fail("nvJitLink versioned _12_4 API");
        }
    }

    return stats.summary("test_cufftw_jitlink");
}
