#include "test_common.hpp"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

/* Minimal clean-room cuFFT / cuRAND / NVRTC ABI declarations */
struct cufftComplex { float x, y; };
typedef int cufftHandle;
typedef int cufftResult;
static constexpr cufftResult CUFFT_SUCCESS = 0;
static constexpr int CUFFT_C2C = 0x29;
static constexpr int CUFFT_FORWARD = -1;
static constexpr int CUFFT_INVERSE = 1;

typedef void* curandGenerator_t;
typedef int curandStatus_t;
static constexpr curandStatus_t CURAND_STATUS_SUCCESS = 0;
static constexpr int CURAND_RNG_PSEUDO_DEFAULT = 100;

typedef void* nvrtcProgram;
typedef int nvrtcResult;
static constexpr nvrtcResult NVRTC_SUCCESS = 0;

static const char* kNvrtcSource = R"(
extern "C" __global__ void saxpy_relu(float a, const float* x, float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = a * x[i] + y[i];
        y[i] = v > 0.0f ? v : 0.0f;
    }
}
)";

int main(int argc, char** argv) {
    a770_test::TestStats stats;
    const std::string bin_dir = a770_test::get_bin_dir_from_args(argc, argv);

    std::printf("=== cuda-a770 cuFFT / cuRAND / NVRTC Suite ===\n");
    a770_test::DynLib cu, rt, fft, rng, nvrtc;
    if (!rt.load("cudart64_12.dll", bin_dir)) {
        stats.fail("LoadLibrary(cudart64_12.dll)");
        return stats.summary("test_cufft_curand_nvrtc");
    }
    auto cudaMalloc = rt.sym<cudaError_t(*)(void**, size_t)>("cudaMalloc");
    auto cudaFree = rt.sym<cudaError_t(*)(void*)>("cudaFree");
    auto cudaMemcpy = rt.sym<cudaError_t(*)(void*, const void*, size_t, int)>("cudaMemcpy");
    auto cudaDeviceSynchronize = rt.sym<cudaError_t(*)(void)>("cudaDeviceSynchronize");

    char msg[256] = {};

    /* =====================================================================
     * 1. cuFFT 1D & 2D C2C Round-Trip
     * ===================================================================== */
    if (fft.load("cufft64_11.dll", bin_dir)) {
        auto plan1d = fft.sym<cufftResult(*)(cufftHandle*, int, int, int)>("cufftPlan1d");
        auto plan2d = fft.sym<cufftResult(*)(cufftHandle*, int, int, int)>("cufftPlan2d");
        auto execC2C = fft.sym<cufftResult(*)(cufftHandle, cufftComplex*, cufftComplex*, int)>("cufftExecC2C");
        auto destroy = fft.sym<cufftResult(*)(cufftHandle)>("cufftDestroy");

        if (plan1d && execC2C && destroy) {
            for (int N : { 1024, 4096 }) {
                std::vector<cufftComplex> in(N), out(N);
                for (int i = 0; i < N; ++i) {
                    in[i].x = std::sin(0.03f * i) + 0.5f * std::cos(0.11f * i);
                    in[i].y = std::cos(0.07f * i);
                }
                void* d = nullptr;
                cudaMalloc(&d, N * sizeof(cufftComplex));
                cudaMemcpy(d, in.data(), N * sizeof(cufftComplex), cudaMemcpyHostToDevice);
                cufftHandle plan = 0;
                cufftResult r = plan1d(&plan, N, CUFFT_C2C, 1);
                if (r == CUFFT_SUCCESS) {
                    r = execC2C(plan, (cufftComplex*)d, (cufftComplex*)d, CUFFT_FORWARD);
                    if (r == CUFFT_SUCCESS) r = execC2C(plan, (cufftComplex*)d, (cufftComplex*)d, CUFFT_INVERSE);
                    cudaDeviceSynchronize();
                    destroy(plan);
                }
                cudaMemcpy(out.data(), d, N * sizeof(cufftComplex), cudaMemcpyDeviceToHost);
                cudaFree(d);
                double mx = 0.0;
                for (int i = 0; i < N; ++i) {
                    double dx = std::fabs(double(out[i].x) / N - double(in[i].x));
                    double dy = std::fabs(double(out[i].y) / N - double(in[i].y));
                    mx = std::max(mx, std::max(dx, dy));
                }
                char lbl[64];
                std::snprintf(lbl, sizeof(lbl), "cufftExecC2C 1D (%d) round-trip", N);
                std::snprintf(msg, sizeof(msg), "max_err=%.2e", mx);
                if (r == CUFFT_SUCCESS && mx < 1e-4) stats.pass(lbl, msg);
                else stats.fail(lbl, msg);
            }
        }

        if (plan2d && execC2C && destroy) {
            const int H = 64, W = 64, N = H * W;
            std::vector<cufftComplex> in(N), out(N);
            for (int i = 0; i < N; ++i) {
                in[i].x = std::sin(0.05f * (i % W)) * std::cos(0.09f * (i / W));
                in[i].y = std::sin(0.02f * i);
            }
            void* d = nullptr;
            cudaMalloc(&d, N * sizeof(cufftComplex));
            cudaMemcpy(d, in.data(), N * sizeof(cufftComplex), cudaMemcpyHostToDevice);
            cufftHandle plan = 0;
            cufftResult r = plan2d(&plan, H, W, CUFFT_C2C);
            if (r == CUFFT_SUCCESS) {
                r = execC2C(plan, (cufftComplex*)d, (cufftComplex*)d, CUFFT_FORWARD);
                if (r == CUFFT_SUCCESS) r = execC2C(plan, (cufftComplex*)d, (cufftComplex*)d, CUFFT_INVERSE);
                cudaDeviceSynchronize();
                destroy(plan);
            }
            cudaMemcpy(out.data(), d, N * sizeof(cufftComplex), cudaMemcpyDeviceToHost);
            cudaFree(d);
            double mx = 0.0;
            for (int i = 0; i < N; ++i) {
                mx = std::max(mx, std::fabs(double(out[i].x) / N - double(in[i].x)));
                mx = std::max(mx, std::fabs(double(out[i].y) / N - double(in[i].y)));
            }
            std::snprintf(msg, sizeof(msg), "max_err=%.2e", mx);
            if (r == CUFFT_SUCCESS && mx < 1e-4) stats.pass("cufftExecC2C 2D (64x64) round-trip", msg);
            else stats.fail("cufftExecC2C 2D (64x64) round-trip", msg);
        }
    } else {
        stats.skip("cufft64_11.dll", "not found");
    }

    /* =====================================================================
     * 2. cuRAND Uniform & Normal
     * ===================================================================== */
    if (rng.load("curand64_10.dll", bin_dir)) {
        auto createGen = rng.sym<curandStatus_t(*)(curandGenerator_t*, int)>("curandCreateGenerator");
        auto destroyGen = rng.sym<curandStatus_t(*)(curandGenerator_t)>("curandDestroyGenerator");
        auto setSeed = rng.sym<curandStatus_t(*)(curandGenerator_t, unsigned long long)>("curandSetPseudoRandomGeneratorSeed");
        auto genUniform = rng.sym<curandStatus_t(*)(curandGenerator_t, float*, size_t)>("curandGenerateUniform");
        auto genNormal = rng.sym<curandStatus_t(*)(curandGenerator_t, float*, size_t, float, float)>("curandGenerateNormal");

        if (createGen && destroyGen && setSeed && genUniform && genNormal) {
            curandGenerator_t g = nullptr;
            if (createGen(&g, CURAND_RNG_PSEUDO_DEFAULT) == CURAND_STATUS_SUCCESS && g) {
                setSeed(g, 1337ULL);
                const size_t N = 65536;
                void* d = nullptr;
                cudaMalloc(&d, N * sizeof(float));
                std::vector<float> h(N);

                curandStatus_t r = genUniform(g, (float*)d, N);
                cudaDeviceSynchronize();
                cudaMemcpy(h.data(), d, N * sizeof(float), cudaMemcpyDeviceToHost);
                double sum = 0.0, sq = 0.0;
                bool in_range = true;
                for (float v : h) {
                    if (v < 0.f || v > 1.f) in_range = false;
                    sum += v; sq += double(v) * v;
                }
                double mean = sum / N;
                double stdv = std::sqrt(std::max(0.0, sq / N - mean * mean));
                std::snprintf(msg, sizeof(msg), "mean=%.4f std=%.4f in_0_1=%d", mean, stdv, int(in_range));
                if (r == CURAND_STATUS_SUCCESS && in_range && std::fabs(mean - 0.5) < 0.03 && std::fabs(stdv - 0.2887) < 0.03)
                    stats.pass("curandGenerateUniform", msg);
                else stats.fail("curandGenerateUniform", msg);

                r = genNormal(g, (float*)d, N, 0.0f, 1.0f);
                cudaDeviceSynchronize();
                cudaMemcpy(h.data(), d, N * sizeof(float), cudaMemcpyDeviceToHost);
                sum = 0.0; sq = 0.0;
                for (float v : h) { sum += v; sq += double(v) * v; }
                mean = sum / N;
                stdv = std::sqrt(std::max(0.0, sq / N - mean * mean));
                std::snprintf(msg, sizeof(msg), "mean=%.4f std=%.4f", mean, stdv);
                if (r == CURAND_STATUS_SUCCESS && std::fabs(mean) < 0.05 && std::fabs(stdv - 1.0) < 0.05)
                    stats.pass("curandGenerateNormal", msg);
                else stats.fail("curandGenerateNormal", msg);

                cudaFree(d);
                destroyGen(g);
            } else {
                stats.fail("curandCreateGenerator");
            }
        }
    } else {
        stats.skip("curand64_10.dll", "not found");
    }

    /* =====================================================================
     * 3. NVRTC live compile -> PTX -> cuModuleLoadData -> cuLaunchKernel
     * ===================================================================== */
    if (nvrtc.load("nvrtc64_120_0.dll", bin_dir) && cu.load("nvcuda.dll", bin_dir)) {
        auto createProg = nvrtc.sym<nvrtcResult(*)(nvrtcProgram*, const char*, const char*, int, const char* const*, const char* const*)>("nvrtcCreateProgram");
        auto compileProg = nvrtc.sym<nvrtcResult(*)(nvrtcProgram, int, const char* const*)>("nvrtcCompileProgram");
        auto getPtxSize = nvrtc.sym<nvrtcResult(*)(nvrtcProgram, size_t*)>("nvrtcGetPTXSize");
        auto getPtx = nvrtc.sym<nvrtcResult(*)(nvrtcProgram, char*)>("nvrtcGetPTX");
        auto getLogSize = nvrtc.sym<nvrtcResult(*)(nvrtcProgram, size_t*)>("nvrtcGetProgramLogSize");
        auto getLog = nvrtc.sym<nvrtcResult(*)(nvrtcProgram, char*)>("nvrtcGetProgramLog");
        auto destroyProg = nvrtc.sym<nvrtcResult(*)(nvrtcProgram*)>("nvrtcDestroyProgram");

        auto cuInit = cu.sym<CUresult(*)(unsigned int)>("cuInit");
        auto cuModuleLoadData = cu.sym<CUresult(*)(CUmodule*, const void*)>("cuModuleLoadData");
        auto cuModuleGetFunction = cu.sym<CUresult(*)(CUfunction*, CUmodule, const char*)>("cuModuleGetFunction");
        auto cuModuleUnload = cu.sym<CUresult(*)(CUmodule)>("cuModuleUnload");
        auto cuLaunchKernel = cu.sym<CUresult(*)(CUfunction, unsigned, unsigned, unsigned,
                                                 unsigned, unsigned, unsigned,
                                                 unsigned, CUstream, void**, void**)>("cuLaunchKernel");

        if (createProg && compileProg && getPtxSize && getPtx && destroyProg &&
            cuInit && cuModuleLoadData && cuModuleGetFunction && cuLaunchKernel) {
            cuInit(0);
            nvrtcProgram prog = nullptr;
            nvrtcResult nr = createProg(&prog, kNvrtcSource, "saxpy_relu.cu", 0, nullptr, nullptr);
            if (nr == NVRTC_SUCCESS && prog) {
                const char* opts[] = { "--gpu-architecture=compute_86" };
                nr = compileProg(prog, 1, opts);
                if (nr != NVRTC_SUCCESS && getLogSize && getLog) {
                    size_t lsz = 0; getLogSize(prog, &lsz);
                    std::string log(lsz, '\0');
                    if (lsz > 1) getLog(prog, &log[0]);
                    stats.fail("nvrtcCompileProgram", log.c_str());
                } else if (nr == NVRTC_SUCCESS) {
                    size_t psz = 0; getPtxSize(prog, &psz);
                    std::string ptx(psz, '\0');
                    getPtx(prog, &ptx[0]);
                    stats.pass("nvrtcCompileProgram -> PTX", (std::to_string(psz) + " bytes").c_str());

                    CUmodule mod = nullptr;
                    CUfunction fn = nullptr;
                    if (cuModuleLoadData(&mod, ptx.c_str()) == CUDA_SUCCESS &&
                        cuModuleGetFunction(&fn, mod, "saxpy_relu") == CUDA_SUCCESS) {
                        int N = 256;
                        float a = 2.0f;
                        std::vector<float> hx(N), hy(N), ref(N);
                        a770_test::fill_uniform(hx, -3.f, 3.f, 99);
                        a770_test::fill_uniform(hy, -3.f, 3.f, 100);
                        for (int i = 0; i < N; ++i) {
                            float v = a * hx[i] + hy[i];
                            ref[i] = v > 0.f ? v : 0.f;
                        }
                        void *dx = nullptr, *dy = nullptr;
                        cudaMalloc(&dx, N * 4); cudaMalloc(&dy, N * 4);
                        cudaMemcpy(dx, hx.data(), N * 4, cudaMemcpyHostToDevice);
                        cudaMemcpy(dy, hy.data(), N * 4, cudaMemcpyHostToDevice);
                        void* args[] = { &a, &dx, &dy, &N };
                        CUresult lr = cuLaunchKernel(fn, 1, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr);
                        cudaDeviceSynchronize();
                        cudaMemcpy(hy.data(), dy, N * 4, cudaMemcpyDeviceToHost);
                        double err = a770_test::max_abs_diff(hy, ref);
                        std::snprintf(msg, sizeof(msg), "max_err=%.2e", err);
                        if (lr == CUDA_SUCCESS && err < 1e-4)
                            stats.pass("NVRTC -> PTX -> cuLaunchKernel (e2e)", msg);
                        else
                            stats.fail("NVRTC -> PTX -> cuLaunchKernel (e2e)", msg);
                        cudaFree(dx); cudaFree(dy);
                        if (cuModuleUnload) cuModuleUnload(mod);
                    } else {
                        stats.fail("cuModuleLoadData(NVRTC PTX)");
                    }
                }
                destroyProg(&prog);
            } else {
                stats.fail("nvrtcCreateProgram");
            }
        }
    } else {
        stats.skip("nvrtc64_120_0.dll", "not found");
    }

    return stats.summary("test_cufft_curand_nvrtc");
}
