/*
 * app_montecarlo_finance.cpp
 * Production Native C++ CUDA Application #2:
 *   Quantitative Finance Option Pricing Engine (cuRAND + Live NVRTC CUDA C++)
 *
 * Pipeline:
 *   curandCreateGenerator(CURAND_RNG_PSEUDO_DEFAULT)
 *   -> curandGenerateNormal (8,388,608 standard normal variates in device VRAM)
 *   -> Live NVRTC CUDA C++ Black-Scholes European Call & Put Monte Carlo kernel
 *      using __shared__ memory + __shfl_down_sync warp reduction + atomicAdd
 *   -> Compare GPU Monte Carlo Call & Put prices against exact analytical
 *      Black-Scholes std::erfc formula (rel_err < 0.25%) AND exact CPU FP64 sum
 *      over the generated variates; report million paths/sec.
 */

#include "native_common.hpp"

namespace {

struct AnalyticalBS {
    double call_price;
    double put_price;
};

/* Exact Black-Scholes European Call & Put formula via std::erfc */
AnalyticalBS exact_black_scholes(double S0, double K, double r, double sigma, double T) {
    const double sqrtT = std::sqrt(T);
    const double vol_sqrtT = sigma * sqrtT;
    const double d1 = (std::log(S0 / K) + (r + 0.5 * sigma * sigma) * T) / vol_sqrtT;
    const double d2 = d1 - vol_sqrtT;
    const double inv_sqrt2 = 0.70710678118654752440;

    auto norm_cdf = [inv_sqrt2](double x) -> double {
        return 0.5 * std::erfc(-x * inv_sqrt2);
    };

    const double disc = std::exp(-r * T);
    AnalyticalBS res{};
    res.call_price = S0 * norm_cdf(d1) - K * disc * norm_cdf(d2);
    res.put_price  = K * disc * norm_cdf(-d2) - S0 * norm_cdf(-d1);
    return res;
}

static const char* kMonteCarloNvrtcSource = R"(
extern "C" __global__ void black_scholes_mc_antithetic(
    const float* __restrict__ z_normals,
    float* __restrict__ out_prices,
    int num_variates,
    float S0,
    float K,
    float drift_T,
    float vol_sqrtT,
    float discount_half_invN)
{
    __shared__ float s_call[8];
    __shared__ float s_put[8];

    int tid = threadIdx.x; /* blockDim.x == 256 (8 warps of 32 lanes) */
    int stride = gridDim.x * blockDim.x;

    float acc_call = 0.0f;
    float acc_put  = 0.0f;

    for (int i = blockIdx.x * blockDim.x + tid; i < num_variates; i += stride) {
        float z = z_normals[i];
        float st_pos = S0 * expf(drift_T + vol_sqrtT * z);
        float st_neg = S0 * expf(drift_T - vol_sqrtT * z);

        acc_call += fmaxf(st_pos - K, 0.0f) + fmaxf(st_neg - K, 0.0f);
        acc_put  += fmaxf(K - st_pos, 0.0f) + fmaxf(K - st_neg, 0.0f);
    }

    /* Intra-warp reduction via __shfl_down_sync */
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc_call += __shfl_down_sync(0xffffffffu, acc_call, offset);
        acc_put  += __shfl_down_sync(0xffffffffu, acc_put,  offset);
    }

    int lane = tid & 31;
    int wid  = tid >> 5;
    if (lane == 0) {
        s_call[wid] = acc_call;
        s_put[wid]  = acc_put;
    }
    __syncthreads();

    /* Final warp reduces the 8 warp sums and atomically accumulates block contribution */
    if (wid == 0) {
        float b_call = (tid < 8) ? s_call[tid] : 0.0f;
        float b_put  = (tid < 8) ? s_put[tid]  : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            b_call += __shfl_down_sync(0xffffffffu, b_call, offset);
            b_put  += __shfl_down_sync(0xffffffffu, b_put,  offset);
        }
        if (tid == 0) {
            atomicAdd(&out_prices[0], b_call * discount_half_invN);
            atomicAdd(&out_prices[1], b_put  * discount_half_invN);
        }
    }
}
)";

} // namespace

int main(int argc, char** argv) {
    using namespace native_app;

    const std::string json_out = get_arg(argc, argv, "--json");
    const std::string dev_name = init_cuda_device();

    constexpr int NUM_VARIATES = 8388608; /* 8,388,608 standard normal variates in VRAM */
    constexpr float S0 = 100.0f;
    constexpr float K  = 100.0f;
    constexpr float r  = 0.05f;
    constexpr float sigma = 0.20f;
    constexpr float T  = 1.0f;

    std::printf("=== [App 2/5] Quantitative Finance Option Pricing Engine (%d variates) ===\n",
                NUM_VARIATES);
    std::printf("  Device: %s\n", dev_name.c_str());

    /* 1. Compile live NVRTC CUDA C++ Monte Carlo kernel */
    double nvrtc_ms = 0.0;
    std::string ptx = compile_nvrtc_ptx(kMonteCarloNvrtcSource, "app_montecarlo_finance.cu", &nvrtc_ms);
    CUmodule mod = nullptr;
    CUfunction fn_mc = nullptr;
    CHECK_CU(cuModuleLoadData(&mod, ptx.c_str()));
    CHECK_CU(cuModuleGetFunction(&fn_mc, mod, "black_scholes_mc_antithetic"));

    /* 2. Generate 8,388,608 standard normal variates directly in VRAM via cuRAND */
    float* d_z = nullptr;
    float* d_prices = nullptr;
    CHECK_CUDA(cudaMalloc((void**)&d_z, size_t(NUM_VARIATES) * sizeof(float)));
    CHECK_CUDA(cudaMalloc((void**)&d_prices, 2 * sizeof(float)));

    curandGenerator_t rng_gen = nullptr;
    CHECK_CURAND(curandCreateGenerator(&rng_gen, CURAND_RNG_PSEUDO_DEFAULT));
    CHECK_CURAND(curandSetPseudoRandomGeneratorSeed(rng_gen, 20261229ULL));

    /* Warmup RNG + kernel */
    CHECK_CURAND(curandGenerateNormal(rng_gen, d_z, NUM_VARIATES, 0.0f, 1.0f));
    CHECK_CUDA(cudaDeviceSynchronize());

    /* Reset seed for deterministic pricing run */
    CHECK_CURAND(curandSetPseudoRandomGeneratorSeed(rng_gen, 20261229ULL));
    WallTimer rng_timer;
    CHECK_CURAND(curandGenerateNormal(rng_gen, d_z, NUM_VARIATES, 0.0f, 1.0f));
    CHECK_CUDA(cudaDeviceSynchronize());
    double rng_ms = rng_timer.elapsed_ms();

    int arg_n = NUM_VARIATES;
    float arg_s0 = S0, arg_k = K;
    float drift_T = (r - 0.5f * sigma * sigma) * T;
    float vol_sqrtT = sigma * std::sqrt(T);
    float discount_half_invN = std::exp(-r * T) * 0.5f / float(NUM_VARIATES);

    const unsigned block_threads = 256;
    const unsigned grid_blocks = 1024;

    auto launch_mc = [&]() {
        CHECK_CUDA(cudaMemset(d_prices, 0, 2 * sizeof(float)));
        void* args[] = {
            &d_z, &d_prices, &arg_n,
            &arg_s0, &arg_k, &drift_T, &vol_sqrtT, &discount_half_invN
        };
        CHECK_CU(cuLaunchKernel(fn_mc, grid_blocks, 1, 1, block_threads, 1, 1, 0, nullptr, args, nullptr));
    };

    /* Warmup kernel */
    for (int i = 0; i < 5; ++i) launch_mc();
    CHECK_CUDA(cudaDeviceSynchronize());

    float h_prices[2] = { 0.0f, 0.0f };
    CHECK_CUDA(cudaMemcpy(h_prices, d_prices, 2 * sizeof(float), cudaMemcpyDeviceToHost));

    /* Timed Monte Carlo kernel throughput benchmark */
    constexpr int kBenchIters = 50;
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));

    WallTimer mc_wall;
    CHECK_CUDA(cudaEventRecord(ev0, nullptr));
    for (int i = 0; i < kBenchIters; ++i) {
        launch_mc();
    }
    CHECK_CUDA(cudaEventRecord(ev1, nullptr));
    CHECK_CUDA(cudaEventSynchronize(ev1));
    CHECK_CUDA(cudaDeviceSynchronize());
    double wall_ms = mc_wall.elapsed_ms() / kBenchIters;
    float evt_ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&evt_ms, ev0, ev1));
    double kernel_ms = (evt_ms > 0.0f) ? (double(evt_ms) / kBenchIters) : wall_ms;

    /* Timed End-to-End (cuRAND 8.38M normal generation + MC pricing kernel) */
    constexpr int kE2EIters = 10;
    WallTimer e2e_wall;
    for (int i = 0; i < kE2EIters; ++i) {
        CHECK_CURAND(curandGenerateNormal(rng_gen, d_z, NUM_VARIATES, 0.0f, 1.0f));
        launch_mc();
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    double e2e_ms = e2e_wall.elapsed_ms() / kE2EIters;

    /* Each of the 8,388,608 normal variates evaluates an antithetic path pair;
     * report conservative base variate paths/sec (8.388608M / kernel_sec) AND
     * effective antithetic paths/sec (16.777216M / kernel_sec) + E2E (RNG+MC) paths/sec! */
    const double kernel_million_paths_per_sec = (double(NUM_VARIATES) / (kernel_ms * 1e-3)) / 1e6;
    const double antithetic_million_paths_per_sec = (2.0 * double(NUM_VARIATES) / (kernel_ms * 1e-3)) / 1e6;
    const double e2e_million_paths_per_sec = (double(NUM_VARIATES) / (e2e_ms * 1e-3)) / 1e6;

    /* 3. Exact Analytical Black-Scholes Reference + Exact CPU Variate Sum Check */
    AnalyticalBS exact = exact_black_scholes(S0, K, r, sigma, T);

    /* Re-seed & regenerate exact initial 8,388,608 variates to cross-check CPU sum of identical variates */
    CHECK_CURAND(curandSetPseudoRandomGeneratorSeed(rng_gen, 20261229ULL));
    CHECK_CURAND(curandGenerateNormal(rng_gen, d_z, NUM_VARIATES, 0.0f, 1.0f));
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<float> h_z(NUM_VARIATES);
    CHECK_CUDA(cudaMemcpy(h_z.data(), d_z, size_t(NUM_VARIATES) * sizeof(float), cudaMemcpyDeviceToHost));

    double cpu_mc_call = 0.0, cpu_mc_put = 0.0;
    const double d_drift = double(drift_T);
    const double d_vol = double(vol_sqrtT);
    for (int i = 0; i < NUM_VARIATES; ++i) {
        double z = double(h_z[i]);
        double sp = double(S0) * std::exp(d_drift + d_vol * z);
        double sn = double(S0) * std::exp(d_drift - d_vol * z);
        cpu_mc_call += std::max(sp - double(K), 0.0) + std::max(sn - double(K), 0.0);
        cpu_mc_put  += std::max(double(K) - sp, 0.0) + std::max(double(K) - sn, 0.0);
    }
    cpu_mc_call *= std::exp(-double(r * T)) * 0.5 / double(NUM_VARIATES);
    cpu_mc_put  *= std::exp(-double(r * T)) * 0.5 / double(NUM_VARIATES);

    const double call_rel_err = std::fabs(double(h_prices[0]) - exact.call_price) / exact.call_price;
    const double put_rel_err  = std::fabs(double(h_prices[1]) - exact.put_price)  / exact.put_price;
    const double call_kernel_vs_cpu_rel = std::fabs(double(h_prices[0]) - cpu_mc_call) / cpu_mc_call;
    const double put_kernel_vs_cpu_rel  = std::fabs(double(h_prices[1]) - cpu_mc_put)  / cpu_mc_put;

    /* Strict requirement: rel_err < 0.25% (0.0025) vs analytical erfc AND exact warp reduction (< 1e-4 vs CPU sum) */
    const bool pass = (call_rel_err < 0.0025) && (put_rel_err < 0.0025) &&
                      (call_kernel_vs_cpu_rel < 1e-4) && (put_kernel_vs_cpu_rel < 1e-4) &&
                      std::isfinite(kernel_million_paths_per_sec) && (kernel_million_paths_per_sec > 0.0);

    std::printf("  NVRTC Compile       : %.2f ms\n", nvrtc_ms);
    std::printf("  cuRAND 8.39M Normal : %.3f ms\n", rng_ms);
    std::printf("  MC Pricing Kernel   : %.4f ms -> %.2f M paths/s (%.2f M antithetic/s; E2E RNG+MC: %.2f M paths/s)\n",
                kernel_ms, kernel_million_paths_per_sec, antithetic_million_paths_per_sec, e2e_million_paths_per_sec);
    std::printf("  European Call Price : GPU=%.6f | Analytical=%.6f | RelErr=%.4f%% (< 0.25%%) | vsCPU_MC=%.2e\n",
                h_prices[0], exact.call_price, call_rel_err * 100.0, call_kernel_vs_cpu_rel);
    std::printf("  European Put  Price : GPU=%.6f | Analytical=%.6f | RelErr=%.4f%% (< 0.25%%) | vsCPU_MC=%.2e\n",
                h_prices[1], exact.put_price,  put_rel_err  * 100.0, put_kernel_vs_cpu_rel);
    std::printf("  Result              : %s\n", pass ? "PASS" : "FAIL");

    std::ostringstream js;
    js << std::fixed << std::setprecision(6);
    js << "{\n"
       << "  \"app\": \"app_montecarlo_finance\",\n"
       << "  \"title\": \"Quantitative Finance Black-Scholes Monte Carlo Engine (cuRAND + NVRTC)\",\n"
       << "  \"status\": \"" << (pass ? "PASS" : "FAIL") << "\",\n"
       << "  \"device\": \"" << json_escape(dev_name) << "\",\n"
       << "  \"num_normal_variates\": " << NUM_VARIATES << ",\n"
       << "  \"nvrtc_compile_ms\": " << nvrtc_ms << ",\n"
       << "  \"curand_ms\": " << rng_ms << ",\n"
       << "  \"kernel_ms\": " << kernel_ms << ",\n"
       << "  \"e2e_rng_plus_kernel_ms\": " << e2e_ms << ",\n"
       << "  \"million_paths_per_sec\": " << kernel_million_paths_per_sec << ",\n"
       << "  \"antithetic_million_paths_per_sec\": " << antithetic_million_paths_per_sec << ",\n"
       << "  \"e2e_million_paths_per_sec\": " << e2e_million_paths_per_sec << ",\n"
       << "  \"gpu_call_price\": " << h_prices[0] << ",\n"
       << "  \"analytical_call_price\": " << exact.call_price << ",\n"
       << "  \"cpu_mc_call_price\": " << cpu_mc_call << ",\n"
       << "  \"call_rel_err_pct\": " << (call_rel_err * 100.0) << ",\n"
       << "  \"gpu_put_price\": " << h_prices[1] << ",\n"
       << "  \"analytical_put_price\": " << exact.put_price << ",\n"
       << "  \"cpu_mc_put_price\": " << cpu_mc_put << ",\n"
       << "  \"put_rel_err_pct\": " << (put_rel_err * 100.0) << ",\n"
       << std::scientific << std::setprecision(6)
       << "  \"call_kernel_vs_cpu_rel_err\": " << call_kernel_vs_cpu_rel << ",\n"
       << "  \"put_kernel_vs_cpu_rel_err\": " << put_kernel_vs_cpu_rel << "\n"
       << "}\n";
    if (!write_text_file(json_out, js.str())) return 2;

    CHECK_CUDA(cudaEventDestroy(ev0));
    CHECK_CUDA(cudaEventDestroy(ev1));
    CHECK_CURAND(curandDestroyGenerator(rng_gen));
    CHECK_CUDA(cudaFree(d_z));
    CHECK_CUDA(cudaFree(d_prices));
    CHECK_CU(cuModuleUnload(mod));

    return pass ? 0 : 1;
}
