/*
 * app_spectral_fft2d.cpp
 * Production Native C++ CUDA Application #1:
 *   2D cuFFT (R2C / C2R) + Live NVRTC CUDA C++ Image Spectral Convolution
 *
 * Pipeline:
 *   1024x1024 FP32 Image -> cufftPlan2d R2C (cufftExecR2C)
 *   -> Live NVRTC CUDA C++ Frequency-Domain Gaussian Smoothing + Difference-of-Gaussians
 *      Bandpass + Phase-Shifted Complex Multiplication Kernel
 *   -> cufftExecC2R Inverse 2D FFT -> NVRTC Normalize Kernel
 *   -> Full 1024x1024 FP64 CPU Separable Radix-2 DFT + Direct Spatial Circular Convolution
 *      Verification (max_abs_err < 1e-4, PSNR > 70 dB; reports ms & effective bandwidth).
 */

#include "native_common.hpp"

#include <complex>

namespace {

constexpr double kPi = 3.1415926535897932384626433832795;

/* In-place 1D Radix-2 Cooley-Tukey FFT in FP64 (direction = -1 forward, +1 inverse) */
void cpu_fft1d_radix2(std::complex<double>* a, int n, int direction) {
    int j = 0;
    for (int i = 1; i < n; ++i) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    for (int len = 2; len <= n; len <<= 1) {
        double ang = 2.0 * kPi / double(len) * double(direction);
        std::complex<double> wlen(std::cos(ang), std::sin(ang));
        for (int i = 0; i < n; i += len) {
            std::complex<double> w(1.0, 0.0);
            int half_len = len >> 1;
            for (int k = 0; k < half_len; ++k) {
                std::complex<double> u = a[i + k];
                std::complex<double> v = a[i + k + half_len] * w;
                a[i + k] = u + v;
                a[i + k + half_len] = u - v;
                w *= wlen;
            }
        }
    }
}

void cpu_fft2d_f64(std::vector<std::complex<double>>& grid, int H, int W, int direction) {
    std::vector<std::complex<double>> col(H);
    for (int y = 0; y < H; ++y) {
        cpu_fft1d_radix2(grid.data() + size_t(y) * W, W, direction);
    }
    for (int x = 0; x < W; ++x) {
        for (int y = 0; y < H; ++y) col[y] = grid[size_t(y) * W + x];
        cpu_fft1d_radix2(col.data(), H, direction);
        for (int y = 0; y < H; ++y) grid[size_t(y) * W + x] = col[y];
    }
}

/* Exact frequency-domain Gaussian smoothing + DoG bandpass + integer-shift complex filter */
std::complex<double> eval_spectral_filter_f64(
    int ky, int kx, int H, int W,
    double sigma_lp, double sigma_hi, double sigma_lo,
    int shift_x, int shift_y)
{
    double r2 = double(kx) * double(kx) + double(ky) * double(ky);
    double g_lp = std::exp(-r2 / (2.0 * sigma_lp * sigma_lp));
    double g_bp = std::exp(-r2 / (2.0 * sigma_hi * sigma_hi)) -
                  std::exp(-r2 / (2.0 * sigma_lo * sigma_lo));
    double mag = 0.75 * g_lp + 0.35 * g_bp;
    /* Even pixel shift guarantees real values on Nyquist planes -> exact Hermitian symmetry */
    double phase = -2.0 * kPi * (double(shift_x * kx) / double(W) + double(shift_y * ky) / double(H));
    return std::complex<double>(mag * std::cos(phase), mag * std::sin(phase));
}

static const char* kSpectralNvrtcSource = R"(
extern "C" __global__ void spectral_gaussian_bandpass_mul(
    const float2* __restrict__ in_spec,
    float2* __restrict__ out_spec,
    int H,
    int W,
    int CW,
    float inv_2sigma_lp2,
    float inv_2sigma_hi2,
    float inv_2sigma_lo2,
    int shift_x,
    int shift_y)
{
    int kx = blockIdx.x * blockDim.x + threadIdx.x;
    int y  = blockIdx.y * blockDim.y + threadIdx.y;
    if (kx >= CW || y >= H) return;

    int ky = (y <= (H >> 1)) ? y : (y - H);
    float r2 = (float)(kx * kx + ky * ky);

    float g_lp = expf(-r2 * inv_2sigma_lp2);
    float g_bp = expf(-r2 * inv_2sigma_hi2) - expf(-r2 * inv_2sigma_lo2);
    float mag  = 0.75f * g_lp + 0.35f * g_bp;

    const float two_pi = 6.2831853071795864769f;
    float phase = -two_pi * (((float)(shift_x * kx)) / (float)W +
                             ((float)(shift_y * ky)) / (float)H);
    float h_re = mag * cosf(phase);
    float h_im = mag * sinf(phase);

    int idx = y * CW + kx;
    float2 s = in_spec[idx];

    float2 res;
    res.x = s.x * h_re - s.y * h_im;
    res.y = s.x * h_im + s.y * h_re;
    out_spec[idx] = res;
}

extern "C" __global__ void normalize_real_2d(
    float* __restrict__ img,
    int total_pixels,
    float inv_n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_pixels) {
        img[idx] *= inv_n;
    }
}
)";

} // namespace

int main(int argc, char** argv) {
    using namespace native_app;

    const std::string json_out = get_arg(argc, argv, "--json");
    const std::string dev_name = init_cuda_device();

    constexpr int H = 1024;
    constexpr int W = 1024;
    constexpr int CW = W / 2 + 1; /* 513 Hermitian columns */
    constexpr int N = H * W;
    constexpr int N_SPEC = H * CW;

    constexpr float sigma_lp = 48.0f;
    constexpr float sigma_hi = 36.0f;
    constexpr float sigma_lo = 10.0f;
    constexpr int shift_x = 4;
    constexpr int shift_y = -2;

    std::printf("=== [App 1/5] 2D cuFFT + NVRTC Image Spectral Convolution (%dx%d) ===\n", H, W);
    std::printf("  Device: %s\n", dev_name.c_str());

    /* 1. Synthesize multi-scale 1024x1024 FP32 image in [0, 1] */
    std::vector<float> h_img(N);
    std::mt19937 rng(20260401u);
    std::uniform_real_distribution<float> noise_dist(-0.04f, 0.04f);
    for (int y = 0; y < H; ++y) {
        float ny = (float(y) - 512.0f) / 512.0f;
        for (int x = 0; x < W; ++x) {
            float nx = (float(x) - 512.0f) / 512.0f;
            float r2 = nx * nx + ny * ny;
            float ring = 0.30f * std::exp(-18.0f * (r2 - 0.18f) * (r2 - 0.18f));
            float blob = 0.35f * std::exp(-12.0f * ((nx - 0.25f) * (nx - 0.25f) + (ny + 0.20f) * (ny + 0.20f)));
            float carrier = 0.15f * std::sin(22.0f * nx) * std::cos(18.0f * ny) +
                            0.08f * std::cos(95.0f * nx + 70.0f * ny);
            float v = 0.35f + ring + blob + carrier + noise_dist(rng);
            h_img[size_t(y) * W + x] = std::clamp(v, 0.0f, 1.0f);
        }
    }

    /* 2. Live NVRTC compilation -> CUmodule -> CUfunction */
    double nvrtc_ms = 0.0;
    std::string ptx = compile_nvrtc_ptx(kSpectralNvrtcSource, "app_spectral_fft2d.cu", &nvrtc_ms);
    CUmodule mod = nullptr;
    CUfunction fn_filter = nullptr;
    CUfunction fn_norm = nullptr;
    CHECK_CU(cuModuleLoadData(&mod, ptx.c_str()));
    CHECK_CU(cuModuleGetFunction(&fn_filter, mod, "spectral_gaussian_bandpass_mul"));
    CHECK_CU(cuModuleGetFunction(&fn_norm, mod, "normalize_real_2d"));

    /* 3. Allocate GPU buffers & cuFFT 2D R2C / C2R plans */
    float *d_in = nullptr, *d_out = nullptr;
    cufftComplex *d_spec_in = nullptr, *d_spec_filt = nullptr;
    CHECK_CUDA(cudaMalloc((void**)&d_in, N * sizeof(float)));
    CHECK_CUDA(cudaMalloc((void**)&d_out, N * sizeof(float)));
    CHECK_CUDA(cudaMalloc((void**)&d_spec_in, N_SPEC * sizeof(cufftComplex)));
    CHECK_CUDA(cudaMalloc((void**)&d_spec_filt, N_SPEC * sizeof(cufftComplex)));
    CHECK_CUDA(cudaMemcpy(d_in, h_img.data(), N * sizeof(float), cudaMemcpyHostToDevice));

    cufftHandle plan_r2c = 0, plan_c2r = 0;
    CHECK_CUFFT(cufftPlan2d(&plan_r2c, H, W, CUFFT_R2C));
    CHECK_CUFFT(cufftPlan2d(&plan_c2r, H, W, CUFFT_C2R));

    int arg_H = H, arg_W = W, arg_CW = CW, arg_N = N;
    int arg_sx = shift_x, arg_sy = shift_y;
    float inv_lp2 = 1.0f / (2.0f * sigma_lp * sigma_lp);
    float inv_hi2 = 1.0f / (2.0f * sigma_hi * sigma_hi);
    float inv_lo2 = 1.0f / (2.0f * sigma_lo * sigma_lo);
    float inv_n = 1.0f / float(N);

    const unsigned bx2 = 16, by2 = 16;
    const unsigned gx2 = (CW + bx2 - 1) / bx2;
    const unsigned gy2 = (H + by2 - 1) / by2;
    const unsigned bx1 = 256;
    const unsigned gx1 = (N + bx1 - 1) / bx1;

    auto run_gpu_pipeline = [&]() {
        CHECK_CUFFT(cufftExecR2C(plan_r2c, d_in, d_spec_in));
        void* f_args[] = {
            &d_spec_in, &d_spec_filt,
            &arg_H, &arg_W, &arg_CW,
            &inv_lp2, &inv_hi2, &inv_lo2,
            &arg_sx, &arg_sy
        };
        CHECK_CU(cuLaunchKernel(fn_filter, gx2, gy2, 1, bx2, by2, 1, 0, nullptr, f_args, nullptr));
        CHECK_CUFFT(cufftExecC2R(plan_c2r, d_spec_filt, d_out));
        void* n_args[] = { &d_out, &arg_N, &inv_n };
        CHECK_CU(cuLaunchKernel(fn_norm, gx1, 1, 1, bx1, 1, 1, 0, nullptr, n_args, nullptr));
    };

    /* Warmup */
    for (int i = 0; i < 5; ++i) {
        run_gpu_pipeline();
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    /* Copy accuracy output after warmup */
    std::vector<float> h_gpu(N, 0.0f);
    CHECK_CUDA(cudaMemcpy(h_gpu.data(), d_out, N * sizeof(float), cudaMemcpyDeviceToHost));

    /* Timed benchmark */
    constexpr int kBenchIters = 50;
    cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
    CHECK_CUDA(cudaEventCreate(&ev_start));
    CHECK_CUDA(cudaEventCreate(&ev_stop));

    WallTimer wall;
    CHECK_CUDA(cudaEventRecord(ev_start, nullptr));
    for (int i = 0; i < kBenchIters; ++i) {
        run_gpu_pipeline();
    }
    CHECK_CUDA(cudaEventRecord(ev_stop, nullptr));
    CHECK_CUDA(cudaEventSynchronize(ev_stop));
    CHECK_CUDA(cudaDeviceSynchronize());
    double wall_ms = wall.elapsed_ms() / double(kBenchIters);
    float evt_total_ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&evt_total_ms, ev_start, ev_stop));
    double avg_ms = (evt_total_ms > 0.0f) ? (double(evt_total_ms) / kBenchIters) : wall_ms;

    /* Logical DRAM bytes moved across the 4-stage pipeline:
     *   1) R2C: read N*4 + write N_SPEC*8
     *   2) Spectral kernel: read N_SPEC*8 + write N_SPEC*8
     *   3) C2R: read N_SPEC*8 + write N*4
     *   4) Normalize: read N*4 + write N*4
     */
    const double pipeline_bytes = double(N) * 4.0 * 4.0 + double(N_SPEC) * 8.0 * 4.0;
    const double effective_bw_gbps = (pipeline_bytes / (avg_ms * 1e-3)) / 1e9;
    /* Asymptotic FFT + spectral filter FLOPs: 2 * (2.5 * N * log2(N)) + 16 * N_SPEC + N */
    const double pipeline_flops = 5.0 * double(N) * std::log2(double(N)) + 16.0 * double(N_SPEC) + double(N);
    const double effective_gflops = (pipeline_flops / (avg_ms * 1e-3)) / 1e9;

    /* 4. Exact FP64 CPU 2D DFT Reference + Direct Spatial Circular Convolution Check */
    WallTimer cpu_timer;
    std::vector<std::complex<double>> cpu_grid(N);
    std::vector<std::complex<double>> filter_grid(N);
    for (int i = 0; i < N; ++i) cpu_grid[i] = std::complex<double>(double(h_img[i]), 0.0);
    cpu_fft2d_f64(cpu_grid, H, W, -1);

    for (int y = 0; y < H; ++y) {
        int ky = (y <= H / 2) ? y : (y - H);
        for (int x = 0; x < W; ++x) {
            int kx = (x <= W / 2) ? x : (x - W);
            std::complex<double> h_val = eval_spectral_filter_f64(
                ky, kx, H, W, sigma_lp, sigma_hi, sigma_lo, shift_x, shift_y);
            filter_grid[size_t(y) * W + x] = h_val;
            cpu_grid[size_t(y) * W + x] *= h_val;
        }
    }
    cpu_fft2d_f64(cpu_grid, H, W, +1);
    /* Also invert filter_grid to obtain exact 2D spatial impulse response h_spatial[u, v] */
    cpu_fft2d_f64(filter_grid, H, W, +1);
    const double inv_n64 = 1.0 / double(N);

    std::vector<double> h_ref(N);
    double max_abs_err = 0.0;
    double mse = 0.0;
    double peak_val = 0.0;
    for (int i = 0; i < N; ++i) {
        double r = cpu_grid[i].real() * inv_n64;
        h_ref[i] = r;
        peak_val = std::max(peak_val, std::fabs(r));
        double d = std::fabs(double(h_gpu[i]) - r);
        max_abs_err = std::max(max_abs_err, d);
        mse += d * d;
    }
    mse /= double(N);
    double psnr_peak = std::max(1.0, peak_val);
    double psnr_db = 10.0 * std::log10((psnr_peak * psnr_peak) / std::max(mse, 1e-30));

    /* Direct 2D spatial circular convolution spot-check on 4 interior coordinates */
    const int probe_coords[4][2] = { {256, 256}, {512, 512}, {333, 777}, {800, 192} };
    double spatial_conv_max_err = 0.0;
    for (const auto& pt : probe_coords) {
        int py = pt[0], px = pt[1];
        double acc = 0.0;
        for (int u = 0; u < H; ++u) {
            int iy = (py - u + H) & (H - 1);
            const float* img_row = h_img.data() + size_t(iy) * W;
            const std::complex<double>* ker_row = filter_grid.data() + size_t(u) * W;
            for (int v = 0; v < W; ++v) {
                int ix = (px - v + W) & (W - 1);
                acc += double(img_row[ix]) * (ker_row[v].real() * inv_n64);
            }
        }
        double diff_gpu_spatial = std::fabs(double(h_gpu[size_t(py) * W + px]) - acc);
        spatial_conv_max_err = std::max(spatial_conv_max_err, diff_gpu_spatial);
    }
    double cpu_ref_ms = cpu_timer.elapsed_ms();

    const bool pass = (max_abs_err < 1e-4) && (spatial_conv_max_err < 1e-4) && (psnr_db > 70.0) &&
                      std::isfinite(avg_ms) && (avg_ms > 0.0);

    std::printf("  NVRTC Compile       : %.2f ms\n", nvrtc_ms);
    std::printf("  GPU Pipeline Time   : %.4f ms/iter (wall=%.4f ms, %d iters)\n", avg_ms, wall_ms, kBenchIters);
    std::printf("  Effective Bandwidth : %.2f GB/s (%.2f GFLOPS)\n", effective_bw_gbps, effective_gflops);
    std::printf("  Max Abs Error (DFT) : %.3e (threshold < 1.00e-04)\n", max_abs_err);
    std::printf("  Max Abs Error (Spat): %.3e (direct 2D circular conv probes)\n", spatial_conv_max_err);
    std::printf("  PSNR vs CPU Ref     : %.2f dB (threshold > 70.0 dB)\n", psnr_db);
    std::printf("  Result              : %s\n", pass ? "PASS" : "FAIL");

    std::ostringstream js;
    js << std::fixed << std::setprecision(6);
    js << "{\n"
       << "  \"app\": \"app_spectral_fft2d\",\n"
       << "  \"title\": \"2D cuFFT + NVRTC Image Spectral Convolution (1024x1024)\",\n"
       << "  \"status\": \"" << (pass ? "PASS" : "FAIL") << "\",\n"
       << "  \"device\": \"" << json_escape(dev_name) << "\",\n"
       << "  \"height\": " << H << ",\n"
       << "  \"width\": " << W << ",\n"
       << "  \"nvrtc_compile_ms\": " << nvrtc_ms << ",\n"
       << "  \"gpu_ms_per_iter\": " << avg_ms << ",\n"
       << "  \"wall_ms_per_iter\": " << wall_ms << ",\n"
       << "  \"cpu_ref_ms\": " << cpu_ref_ms << ",\n"
       << "  \"effective_bandwidth_gbps\": " << effective_bw_gbps << ",\n"
       << "  \"effective_gflops\": " << effective_gflops << ",\n"
       << std::scientific << std::setprecision(6)
       << "  \"max_abs_err\": " << max_abs_err << ",\n"
       << "  \"spatial_conv_max_abs_err\": " << spatial_conv_max_err << ",\n"
       << "  \"mse\": " << mse << ",\n"
       << std::fixed << std::setprecision(3)
       << "  \"psnr_db\": " << psnr_db << "\n"
       << "}\n";
    if (!write_text_file(json_out, js.str())) return 2;

    CHECK_CUDA(cudaEventDestroy(ev_start));
    CHECK_CUDA(cudaEventDestroy(ev_stop));
    CHECK_CUFFT(cufftDestroy(plan_r2c));
    CHECK_CUFFT(cufftDestroy(plan_c2r));
    CHECK_CUDA(cudaFree(d_in));
    CHECK_CUDA(cudaFree(d_out));
    CHECK_CUDA(cudaFree(d_spec_in));
    CHECK_CUDA(cudaFree(d_spec_filt));
    CHECK_CU(cuModuleUnload(mod));

    return pass ? 0 : 1;
}
