/*
 * app_cudnn_convnet.cpp
 * Production Native C++ CUDA Application #4:
 *   Native C++ cuDNN 9 + cuBLASLt Fused Vision Inference Engine
 *
 * Architecture:
 *   Input: [N=8, C=3, H=64, W=64] FP32
 *   Block 1 (cudnn64_9.dll):
 *     Conv3x3 (3 -> 32, pad=1, s=1) -> BatchNorm (Spatial) -> SiLU (Swish) -> MaxPool 2x2 (s=2)
 *     Output: [8, 32, 32, 32]
 *   Block 2 (cudnn64_9.dll):
 *     Conv3x3 (32 -> 64, pad=1, s=1) -> BatchNorm (Spatial) -> ReLU -> AvgPool 4x4 (s=4)
 *     Output: [8, 64, 8, 8] -> flattened [8, 4096]
 *   Dense Head (cublasLt64_12.dll):
 *     cublasLtMatmul [8, 4096] x [4096, 128] + Bias[128] with fused CUBLASLT_EPILOGUE_GELU_BIAS
 *     (verifies BOTH FP32 Dense head < 1e-3 AND FP16 Dense head < 1e-3 vs exact CPU FP64 reference,
 *      and reports batch latency + images/sec).
 */

#include "native_common.hpp"

namespace {

void cpu_conv2d_nchw_f64(
    const std::vector<double>& x, int N, int C, int H, int W,
    const std::vector<double>& w, int K, int R, int S,
    int pad_h, int pad_w, int str_h, int str_w,
    std::vector<double>& y, int OH, int OW)
{
    y.assign(size_t(N) * K * OH * OW, 0.0);
    for (int n = 0; n < N; ++n) {
        for (int k = 0; k < K; ++k) {
            for (int oh = 0; oh < OH; ++oh) {
                for (int ow = 0; ow < OW; ++ow) {
                    double acc = 0.0;
                    for (int c = 0; c < C; ++c) {
                        for (int r = 0; r < R; ++r) {
                            int ih = oh * str_h - pad_h + r;
                            if (ih < 0 || ih >= H) continue;
                            for (int s = 0; s < S; ++s) {
                                int iw = ow * str_w - pad_w + s;
                                if (iw < 0 || iw >= W) continue;
                                acc += x[((size_t(n) * C + c) * H + ih) * W + iw] *
                                       w[((size_t(k) * C + c) * R + r) * S + s];
                            }
                        }
                    }
                    y[((size_t(n) * K + k) * OH + oh) * OW + ow] = acc;
                }
            }
        }
    }
}

void cpu_bn_act_nchw_f64(
    std::vector<double>& x, int N, int C, int H, int W,
    const std::vector<float>& scale, const std::vector<float>& bias,
    const std::vector<float>& mean, const std::vector<float>& var,
    double eps, bool is_silu)
{
    const size_t hw = size_t(H) * W;
    for (int n = 0; n < N; ++n) {
        for (int c = 0; c < C; ++c) {
            double sc = double(scale[c]);
            double bi = double(bias[c]);
            double mn = double(mean[c]);
            double inv_std = 1.0 / std::sqrt(double(var[c]) + eps);
            size_t base = (size_t(n) * C + c) * hw;
            for (size_t i = 0; i < hw; ++i) {
                double v = sc * (x[base + i] - mn) * inv_std + bi;
                if (is_silu) {
                    v = v / (1.0 + std::exp(-v));
                } else {
                    v = (v > 0.0) ? v : 0.0;
                }
                x[base + i] = v;
            }
        }
    }
}

void cpu_pool2d_nchw_f64(
    const std::vector<double>& x, int N, int C, int H, int W,
    int win_h, int win_w, int str_h, int str_w, bool is_max,
    std::vector<double>& y, int OH, int OW)
{
    y.assign(size_t(N) * C * OH * OW, 0.0);
    const double inv_area = 1.0 / double(win_h * win_w);
    for (int n = 0; n < N; ++n) {
        for (int c = 0; c < C; ++c) {
            for (int oh = 0; oh < OH; ++oh) {
                for (int ow = 0; ow < OW; ++ow) {
                    double acc = is_max ? -1e300 : 0.0;
                    for (int r = 0; r < win_h; ++r) {
                        for (int s = 0; s < win_w; ++s) {
                            double v = x[((size_t(n) * C + c) * H + (oh * str_h + r)) * W + (ow * str_w + s)];
                            if (is_max) acc = std::max(acc, v);
                            else acc += v;
                        }
                    }
                    y[((size_t(n) * C + c) * OH + oh) * OW + ow] = is_max ? acc : (acc * inv_area);
                }
            }
        }
    }
}

inline double gelu_tanh_f64(double x) {
    constexpr double kSqrt2OverPi = 0.79788456080286535588;
    return 0.5 * x * (1.0 + std::tanh(kSqrt2OverPi * (x + 0.044715 * x * x * x)));
}

void fill_scaled(std::vector<float>& v, float scale, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-scale, scale);
    for (float& x : v) x = dist(rng);
}

} // namespace

int main(int argc, char** argv) {
    using namespace native_app;

    const std::string json_out = get_arg(argc, argv, "--json");
    const std::string dev_name = init_cuda_device();

    constexpr int N = 8;
    constexpr int C0 = 3,  H0 = 64, W0 = 64;
    constexpr int C1 = 32, H1 = 64, W1 = 64;
    constexpr int HP1 = 32, WP1 = 32;
    constexpr int C2 = 64, H2 = 32, W2 = 32;
    constexpr int HP2 = 8,  WP2 = 8;
    constexpr int K_FEAT = C2 * HP2 * WP2; /* 4096 */
    constexpr int OUT_DIM = 128;
    constexpr double kBnEps = 1e-5;

    std::printf("=== [App 4/5] cuDNN 9 + cuBLASLt Fused Vision Inference Engine (N=%d, %dx%dx%d) ===\n",
                N, C0, H0, W0);
    std::printf("  Device: %s\n", dev_name.c_str());

    /* 1. Initialize deterministic weights & inputs (Xavier-scaled) */
    std::vector<float> h_x(size_t(N) * C0 * H0 * W0);
    std::vector<float> h_w1(size_t(C1) * C0 * 3 * 3);
    std::vector<float> h_bn1_s(C1), h_bn1_b(C1), h_bn1_m(C1), h_bn1_v(C1);
    std::vector<float> h_w2(size_t(C2) * C1 * 3 * 3);
    std::vector<float> h_bn2_s(C2), h_bn2_b(C2), h_bn2_m(C2), h_bn2_v(C2);
    /* Column-major Dense weight [OUT_DIM, K_FEAT] so Y_cm [OUT_DIM, N] = GELU(W_cm * Feat_cm + bias) */
    std::vector<float> h_fc_w(size_t(OUT_DIM) * K_FEAT);
    std::vector<float> h_fc_b(OUT_DIM);

    fill_scaled(h_x,  0.50f, 1001u);
    fill_scaled(h_w1, 0.25f, 1002u);
    fill_scaled(h_bn1_s, 0.30f, 1003u); for (float& s : h_bn1_s) s += 1.0f;
    fill_scaled(h_bn1_b, 0.15f, 1004u);
    fill_scaled(h_bn1_m, 0.10f, 1005u);
    fill_scaled(h_bn1_v, 0.20f, 1006u); for (float& v : h_bn1_v) v = std::fabs(v) + 0.65f;

    fill_scaled(h_w2, 0.12f, 1007u);
    fill_scaled(h_bn2_s, 0.25f, 1008u); for (float& s : h_bn2_s) s += 0.95f;
    fill_scaled(h_bn2_b, 0.15f, 1009u);
    fill_scaled(h_bn2_m, 0.10f, 1010u);
    fill_scaled(h_bn2_v, 0.20f, 1011u); for (float& v : h_bn2_v) v = std::fabs(v) + 0.75f;

    fill_scaled(h_fc_w, 0.035f, 1012u);
    fill_scaled(h_fc_b, 0.20f,  1013u);

    /* 2. CPU FP64 Reference Forward Pass */
    WallTimer cpu_timer;
    std::vector<double> ref_x(h_x.begin(), h_x.end());
    std::vector<double> ref_w1(h_w1.begin(), h_w1.end());
    std::vector<double> ref_w2(h_w2.begin(), h_w2.end());
    std::vector<double> ref_c1, ref_p1, ref_c2, ref_p2;

    cpu_conv2d_nchw_f64(ref_x, N, C0, H0, W0, ref_w1, C1, 3, 3, 1, 1, 1, 1, ref_c1, H1, W1);
    cpu_bn_act_nchw_f64(ref_c1, N, C1, H1, W1, h_bn1_s, h_bn1_b, h_bn1_m, h_bn1_v, kBnEps, /*is_silu=*/true);
    cpu_pool2d_nchw_f64(ref_c1, N, C1, H1, W1, 2, 2, 2, 2, /*is_max=*/true, ref_p1, HP1, WP1);

    cpu_conv2d_nchw_f64(ref_p1, N, C1, HP1, WP1, ref_w2, C2, 3, 3, 1, 1, 1, 1, ref_c2, H2, W2);
    cpu_bn_act_nchw_f64(ref_c2, N, C2, H2, W2, h_bn2_s, h_bn2_b, h_bn2_m, h_bn2_v, kBnEps, /*is_silu=*/false);
    cpu_pool2d_nchw_f64(ref_c2, N, C2, H2, W2, 4, 4, 4, 4, /*is_max=*/false, ref_p2, HP2, WP2);

    /* Dense Head Reference (both exact FP32-weight ref and quantized FP16-weight ref) */
    std::vector<float> ref_out_f32(size_t(N) * OUT_DIM, 0.0f);
    std::vector<uint16_t> h_fc_w16(h_fc_w.size()), h_fc_b16(h_fc_b.size()), h_p2_16(ref_p2.size());
    for (size_t i = 0; i < h_fc_w.size(); ++i) h_fc_w16[i] = f32_to_f16(h_fc_w[i]);
    for (size_t i = 0; i < h_fc_b.size(); ++i) h_fc_b16[i] = f32_to_f16(h_fc_b[i]);
    for (size_t i = 0; i < ref_p2.size(); ++i) h_p2_16[i] = f32_to_f16(static_cast<float>(ref_p2[i]));

    std::vector<float> ref_out_f16(size_t(N) * OUT_DIM, 0.0f);
    for (int n = 0; n < N; ++n) {
        for (int m = 0; m < OUT_DIM; ++m) {
            double acc32 = double(h_fc_b[m]);
            double acc16 = double(f16_to_f32(h_fc_b16[m]));
            for (int k = 0; k < K_FEAT; ++k) {
                acc32 += double(h_fc_w[size_t(k) * OUT_DIM + m]) * ref_p2[size_t(n) * K_FEAT + k];
                acc16 += double(f16_to_f32(h_fc_w16[size_t(k) * OUT_DIM + m])) *
                         double(f16_to_f32(h_p2_16[size_t(n) * K_FEAT + k]));
            }
            ref_out_f32[size_t(n) * OUT_DIM + m] = static_cast<float>(gelu_tanh_f64(acc32));
            ref_out_f16[size_t(n) * OUT_DIM + m] = static_cast<float>(gelu_tanh_f64(acc16));
        }
    }
    double cpu_ref_ms = cpu_timer.elapsed_ms();

    /* 3. Set up cuDNN 9 & cuBLASLt 12 handles and descriptors */
    cudnnHandle_t dnn = nullptr;
    cublasLtHandle_t lt = nullptr;
    CHECK_CUDNN(cudnnCreate(&dnn));
    CHECK_CUBLAS(cublasLtCreate(&lt));

    auto upload_f32 = [](const std::vector<float>& v) -> float* {
        float* d = nullptr;
        CHECK_CUDA(cudaMalloc((void**)&d, v.size() * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice));
        return d;
    };

    float* d_x     = upload_f32(h_x);
    float* d_w1    = upload_f32(h_w1);
    float* d_bn1_s = upload_f32(h_bn1_s);
    float* d_bn1_b = upload_f32(h_bn1_b);
    float* d_bn1_m = upload_f32(h_bn1_m);
    float* d_bn1_v = upload_f32(h_bn1_v);
    float* d_w2    = upload_f32(h_w2);
    float* d_bn2_s = upload_f32(h_bn2_s);
    float* d_bn2_b = upload_f32(h_bn2_b);
    float* d_bn2_m = upload_f32(h_bn2_m);
    float* d_bn2_v = upload_f32(h_bn2_v);
    float* d_fc_w  = upload_f32(h_fc_w);
    float* d_fc_b  = upload_f32(h_fc_b);

    float *d_c1 = nullptr, *d_bn1 = nullptr, *d_act1 = nullptr, *d_p1 = nullptr;
    float *d_c2 = nullptr, *d_bn2 = nullptr, *d_act2 = nullptr, *d_p2 = nullptr;
    float *d_out = nullptr;
    CHECK_CUDA(cudaMalloc((void**)&d_c1,   size_t(N) * C1 * H1 * W1 * 4));
    CHECK_CUDA(cudaMalloc((void**)&d_bn1,  size_t(N) * C1 * H1 * W1 * 4));
    CHECK_CUDA(cudaMalloc((void**)&d_act1, size_t(N) * C1 * H1 * W1 * 4));
    CHECK_CUDA(cudaMalloc((void**)&d_p1,   size_t(N) * C1 * HP1 * WP1 * 4));
    CHECK_CUDA(cudaMalloc((void**)&d_c2,   size_t(N) * C2 * H2 * W2 * 4));
    CHECK_CUDA(cudaMalloc((void**)&d_bn2,  size_t(N) * C2 * H2 * W2 * 4));
    CHECK_CUDA(cudaMalloc((void**)&d_act2, size_t(N) * C2 * H2 * W2 * 4));
    CHECK_CUDA(cudaMalloc((void**)&d_p2,   size_t(N) * C2 * HP2 * WP2 * 4));
    CHECK_CUDA(cudaMalloc((void**)&d_out,  size_t(N) * OUT_DIM * 4));

    cudnnTensorDescriptor_t t_x, t_c1, t_bn1_param, t_p1, t_c2, t_bn2_param, t_p2;
    cudnnFilterDescriptor_t f_w1, f_w2;
    cudnnConvolutionDescriptor_t conv1, conv2;
    cudnnActivationDescriptor_t act_silu, act_relu;
    cudnnPoolingDescriptor_t pool_max2, pool_avg4;

    CHECK_CUDNN(cudnnCreateTensorDescriptor(&t_x));
    CHECK_CUDNN(cudnnCreateTensorDescriptor(&t_c1));
    CHECK_CUDNN(cudnnCreateTensorDescriptor(&t_bn1_param));
    CHECK_CUDNN(cudnnCreateTensorDescriptor(&t_p1));
    CHECK_CUDNN(cudnnCreateTensorDescriptor(&t_c2));
    CHECK_CUDNN(cudnnCreateTensorDescriptor(&t_bn2_param));
    CHECK_CUDNN(cudnnCreateTensorDescriptor(&t_p2));
    CHECK_CUDNN(cudnnCreateFilterDescriptor(&f_w1));
    CHECK_CUDNN(cudnnCreateFilterDescriptor(&f_w2));
    CHECK_CUDNN(cudnnCreateConvolutionDescriptor(&conv1));
    CHECK_CUDNN(cudnnCreateConvolutionDescriptor(&conv2));
    CHECK_CUDNN(cudnnCreateActivationDescriptor(&act_silu));
    CHECK_CUDNN(cudnnCreateActivationDescriptor(&act_relu));
    CHECK_CUDNN(cudnnCreatePoolingDescriptor(&pool_max2));
    CHECK_CUDNN(cudnnCreatePoolingDescriptor(&pool_avg4));

    CHECK_CUDNN(cudnnSetTensor4dDescriptor(t_x,         CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, N, C0, H0, W0));
    CHECK_CUDNN(cudnnSetTensor4dDescriptor(t_c1,        CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, N, C1, H1, W1));
    CHECK_CUDNN(cudnnSetTensor4dDescriptor(t_bn1_param, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, 1, C1, 1,  1));
    CHECK_CUDNN(cudnnSetTensor4dDescriptor(t_p1,        CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, N, C1, HP1, WP1));
    CHECK_CUDNN(cudnnSetTensor4dDescriptor(t_c2,        CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, N, C2, H2, W2));
    CHECK_CUDNN(cudnnSetTensor4dDescriptor(t_bn2_param, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, 1, C2, 1,  1));
    CHECK_CUDNN(cudnnSetTensor4dDescriptor(t_p2,        CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, N, C2, HP2, WP2));

    CHECK_CUDNN(cudnnSetFilter4dDescriptor(f_w1, CUDNN_DATA_FLOAT, CUDNN_TENSOR_NCHW, C1, C0, 3, 3));
    CHECK_CUDNN(cudnnSetFilter4dDescriptor(f_w2, CUDNN_DATA_FLOAT, CUDNN_TENSOR_NCHW, C2, C1, 3, 3));
    CHECK_CUDNN(cudnnSetConvolution2dDescriptor(conv1, 1, 1, 1, 1, 1, 1, CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT));
    CHECK_CUDNN(cudnnSetConvolution2dDescriptor(conv2, 1, 1, 1, 1, 1, 1, CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT));
    CHECK_CUDNN(cudnnSetActivationDescriptor(act_silu, CUDNN_ACTIVATION_SWISH, CUDNN_NOT_PROPAGATE_NAN, 0.0));
    CHECK_CUDNN(cudnnSetActivationDescriptor(act_relu, CUDNN_ACTIVATION_RELU,  CUDNN_NOT_PROPAGATE_NAN, 0.0));
    CHECK_CUDNN(cudnnSetPooling2dDescriptor(pool_max2, CUDNN_POOLING_MAX, CUDNN_NOT_PROPAGATE_NAN, 2, 2, 0, 0, 2, 2));
    CHECK_CUDNN(cudnnSetPooling2dDescriptor(pool_avg4, CUDNN_POOLING_AVERAGE_COUNT_INCLUDE_PADDING, CUDNN_NOT_PROPAGATE_NAN, 4, 4, 0, 0, 4, 4));

    size_t ws1 = 0, ws2 = 0;
    CHECK_CUDNN(cudnnGetConvolutionForwardWorkspaceSize(dnn, t_x,  f_w1, conv1, t_c1, CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM, &ws1));
    CHECK_CUDNN(cudnnGetConvolutionForwardWorkspaceSize(dnn, t_p1, f_w2, conv2, t_c2, CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM, &ws2));
    size_t ws_bytes = std::max(ws1, ws2);
    void* d_ws = nullptr;
    if (ws_bytes > 0) CHECK_CUDA(cudaMalloc(&d_ws, ws_bytes));

    /* cuBLASLt FP32 Fused GELU+Bias Dense Head Descriptors */
    cublasLtMatmulDesc_t lt_desc32 = nullptr;
    cublasLtMatrixLayout_t lt_w32 = nullptr, lt_x32 = nullptr, lt_y32 = nullptr;
    CHECK_CUBLAS(cublasLtMatmulDescCreate(&lt_desc32, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    int epilogue = CUBLASLT_EPILOGUE_GELU_BIAS;
    CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(lt_desc32, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)));
    CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(lt_desc32, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &d_fc_b, sizeof(d_fc_b)));
    CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&lt_w32, CUDA_R_32F, OUT_DIM, K_FEAT, OUT_DIM));
    CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&lt_x32, CUDA_R_32F, K_FEAT,  N,      K_FEAT));
    CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&lt_y32, CUDA_R_32F, OUT_DIM, N,      OUT_DIM));

    const float alpha = 1.0f, beta = 0.0f;

    auto run_forward_fp32 = [&]() {
        /* Block 1: Conv3x3 -> BatchNorm -> SiLU -> MaxPool2x2 */
        CHECK_CUDNN(cudnnConvolutionForward(
            dnn, &alpha, t_x, d_x, f_w1, d_w1, conv1,
            CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM, d_ws, ws_bytes, &beta, t_c1, d_c1));
        CHECK_CUDNN(cudnnBatchNormalizationForwardInference(
            dnn, CUDNN_BATCHNORM_SPATIAL, &alpha, &beta, t_c1, d_c1, t_c1, d_bn1,
            t_bn1_param, d_bn1_s, d_bn1_b, d_bn1_m, d_bn1_v, kBnEps));
        CHECK_CUDNN(cudnnActivationForward(dnn, act_silu, &alpha, t_c1, d_bn1, &beta, t_c1, d_act1));
        CHECK_CUDNN(cudnnPoolingForward(dnn, pool_max2, &alpha, t_c1, d_act1, &beta, t_p1, d_p1));

        /* Block 2: Conv3x3 -> BatchNorm -> ReLU -> AvgPool4x4 */
        CHECK_CUDNN(cudnnConvolutionForward(
            dnn, &alpha, t_p1, d_p1, f_w2, d_w2, conv2,
            CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM, d_ws, ws_bytes, &beta, t_c2, d_c2));
        CHECK_CUDNN(cudnnBatchNormalizationForwardInference(
            dnn, CUDNN_BATCHNORM_SPATIAL, &alpha, &beta, t_c2, d_c2, t_c2, d_bn2,
            t_bn2_param, d_bn2_s, d_bn2_b, d_bn2_m, d_bn2_v, kBnEps));
        CHECK_CUDNN(cudnnActivationForward(dnn, act_relu, &alpha, t_c2, d_bn2, &beta, t_c2, d_act2));
        CHECK_CUDNN(cudnnPoolingForward(dnn, pool_avg4, &alpha, t_c2, d_act2, &beta, t_p2, d_p2));

        /* Fused Dense Head: Y = GELU(W * Pool2 + Bias) */
        CHECK_CUBLAS(cublasLtMatmul(
            lt, lt_desc32, &alpha,
            d_fc_w, lt_w32,
            d_p2,   lt_x32,
            &beta,
            d_out,  lt_y32,
            d_out,  lt_y32,
            nullptr, nullptr, 0, nullptr));
    };

    /* Warmup (populates oneDNN primitive LRU caches in cudnn64_9 & cublasLt64_12) */
    for (int i = 0; i < 5; ++i) {
        run_forward_fp32();
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> h_gpu_out(size_t(N) * OUT_DIM, 0.0f);
    CHECK_CUDA(cudaMemcpy(h_gpu_out.data(), d_out, h_gpu_out.size() * sizeof(float), cudaMemcpyDeviceToHost));

    double max_err_fp32 = 0.0;
    for (size_t i = 0; i < h_gpu_out.size(); ++i) {
        max_err_fp32 = std::max(max_err_fp32, std::fabs(double(h_gpu_out[i]) - double(ref_out_f32[i])));
    }

    /* Also verify FP16 cuBLASLt Dense Head with fused CUBLASLT_EPILOGUE_GELU_BIAS */
    uint16_t *d_fc_w16 = nullptr, *d_fc_b16 = nullptr, *d_p2_16 = nullptr, *d_out16 = nullptr;
    CHECK_CUDA(cudaMalloc((void**)&d_fc_w16, h_fc_w16.size() * 2));
    CHECK_CUDA(cudaMalloc((void**)&d_fc_b16, h_fc_b16.size() * 2));
    CHECK_CUDA(cudaMalloc((void**)&d_p2_16,  h_p2_16.size() * 2));
    CHECK_CUDA(cudaMalloc((void**)&d_out16,  size_t(N) * OUT_DIM * 2));
    CHECK_CUDA(cudaMemcpy(d_fc_w16, h_fc_w16.data(), h_fc_w16.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_fc_b16, h_fc_b16.data(), h_fc_b16.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_p2_16,  h_p2_16.data(),  h_p2_16.size() * 2,  cudaMemcpyHostToDevice));

    cublasLtMatmulDesc_t lt_desc16 = nullptr;
    cublasLtMatrixLayout_t lt_w16 = nullptr, lt_x16 = nullptr, lt_y16 = nullptr;
    CHECK_CUBLAS(cublasLtMatmulDescCreate(&lt_desc16, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(lt_desc16, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)));
    CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(lt_desc16, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &d_fc_b16, sizeof(d_fc_b16)));
    CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&lt_w16, CUDA_R_16F, OUT_DIM, K_FEAT, OUT_DIM));
    CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&lt_x16, CUDA_R_16F, K_FEAT,  N,      K_FEAT));
    CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&lt_y16, CUDA_R_16F, OUT_DIM, N,      OUT_DIM));

    CHECK_CUBLAS(cublasLtMatmul(
        lt, lt_desc16, &alpha,
        d_fc_w16, lt_w16,
        d_p2_16,  lt_x16,
        &beta,
        d_out16,  lt_y16,
        d_out16,  lt_y16,
        nullptr, nullptr, 0, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<uint16_t> h_out16_raw(size_t(N) * OUT_DIM, 0);
    CHECK_CUDA(cudaMemcpy(h_out16_raw.data(), d_out16, h_out16_raw.size() * 2, cudaMemcpyDeviceToHost));
    double max_err_fp16 = 0.0;
    for (size_t i = 0; i < h_out16_raw.size(); ++i) {
        double got = double(f16_to_f32(h_out16_raw[i]));
        max_err_fp16 = std::max(max_err_fp16, std::fabs(got - double(ref_out_f16[i])));
    }

    /* 4. Timed End-to-End Inference Throughput Benchmark */
    constexpr int kBenchIters = 100;
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));

    WallTimer wall;
    CHECK_CUDA(cudaEventRecord(ev0, nullptr));
    for (int i = 0; i < kBenchIters; ++i) {
        run_forward_fp32();
    }
    CHECK_CUDA(cudaEventRecord(ev1, nullptr));
    CHECK_CUDA(cudaEventSynchronize(ev1));
    CHECK_CUDA(cudaDeviceSynchronize());
    double wall_batch_ms = wall.elapsed_ms() / double(kBenchIters);
    float evt_ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&evt_ms, ev0, ev1));
    double batch_ms = (evt_ms > 0.0f) ? (double(evt_ms) / kBenchIters) : wall_batch_ms;
    double images_per_sec = (double(N) * 1000.0) / batch_ms;

    const bool pass = (max_err_fp32 < 1e-3) && (max_err_fp16 < 1e-3) &&
                      std::isfinite(images_per_sec) && (images_per_sec > 0.0);

    std::printf("  Batch-8 Latency     : %.4f ms/batch (wall=%.4f ms, %d iters)\n",
                batch_ms, wall_batch_ms, kBenchIters);
    std::printf("  Throughput          : %.2f images/sec\n", images_per_sec);
    std::printf("  Max Error (FP32 E2E): %.3e (threshold < 1.00e-03)\n", max_err_fp32);
    std::printf("  Max Error (FP16 Lt) : %.3e (fused GELU+Bias head, < 1.00e-03)\n", max_err_fp16);
    std::printf("  Result              : %s\n", pass ? "PASS" : "FAIL");

    std::ostringstream js;
    js << std::fixed << std::setprecision(4);
    js << "{\n"
       << "  \"app\": \"app_cudnn_convnet\",\n"
       << "  \"title\": \"Native C++ cuDNN 9 + cuBLASLt Fused Vision Inference Engine\",\n"
       << "  \"status\": \"" << (pass ? "PASS" : "FAIL") << "\",\n"
       << "  \"device\": \"" << json_escape(dev_name) << "\",\n"
       << "  \"batch_size\": " << N << ",\n"
       << "  \"input_shape\": [8, 3, 64, 64],\n"
       << "  \"output_shape\": [8, 128],\n"
       << "  \"ms_per_batch\": " << batch_ms << ",\n"
       << "  \"wall_ms_per_batch\": " << wall_batch_ms << ",\n"
       << "  \"cpu_ref_ms\": " << cpu_ref_ms << ",\n"
       << "  \"images_per_sec\": " << images_per_sec << ",\n"
       << std::scientific << std::setprecision(6)
       << "  \"max_abs_err\": " << max_err_fp32 << ",\n"
       << "  \"fp16_gelu_head_max_abs_err\": " << max_err_fp16 << "\n"
       << "}\n";
    if (!write_text_file(json_out, js.str())) return 2;

    CHECK_CUDA(cudaEventDestroy(ev0));
    CHECK_CUDA(cudaEventDestroy(ev1));
    CHECK_CUBLAS(cublasLtMatrixLayoutDestroy(lt_w16));
    CHECK_CUBLAS(cublasLtMatrixLayoutDestroy(lt_x16));
    CHECK_CUBLAS(cublasLtMatrixLayoutDestroy(lt_y16));
    CHECK_CUBLAS(cublasLtMatmulDescDestroy(lt_desc16));
    CHECK_CUBLAS(cublasLtMatrixLayoutDestroy(lt_w32));
    CHECK_CUBLAS(cublasLtMatrixLayoutDestroy(lt_x32));
    CHECK_CUBLAS(cublasLtMatrixLayoutDestroy(lt_y32));
    CHECK_CUBLAS(cublasLtMatmulDescDestroy(lt_desc32));

    CHECK_CUDNN(cudnnDestroyPoolingDescriptor(pool_max2));
    CHECK_CUDNN(cudnnDestroyPoolingDescriptor(pool_avg4));
    CHECK_CUDNN(cudnnDestroyActivationDescriptor(act_silu));
    CHECK_CUDNN(cudnnDestroyActivationDescriptor(act_relu));
    CHECK_CUDNN(cudnnDestroyConvolutionDescriptor(conv1));
    CHECK_CUDNN(cudnnDestroyConvolutionDescriptor(conv2));
    CHECK_CUDNN(cudnnDestroyFilterDescriptor(f_w1));
    CHECK_CUDNN(cudnnDestroyFilterDescriptor(f_w2));
    CHECK_CUDNN(cudnnDestroyTensorDescriptor(t_x));
    CHECK_CUDNN(cudnnDestroyTensorDescriptor(t_c1));
    CHECK_CUDNN(cudnnDestroyTensorDescriptor(t_bn1_param));
    CHECK_CUDNN(cudnnDestroyTensorDescriptor(t_p1));
    CHECK_CUDNN(cudnnDestroyTensorDescriptor(t_c2));
    CHECK_CUDNN(cudnnDestroyTensorDescriptor(t_bn2_param));
    CHECK_CUDNN(cudnnDestroyTensorDescriptor(t_p2));

    for (void* p : { (void*)d_x, (void*)d_w1, (void*)d_bn1_s, (void*)d_bn1_b, (void*)d_bn1_m, (void*)d_bn1_v,
                     (void*)d_w2, (void*)d_bn2_s, (void*)d_bn2_b, (void*)d_bn2_m, (void*)d_bn2_v,
                     (void*)d_fc_w, (void*)d_fc_b, (void*)d_c1, (void*)d_bn1, (void*)d_act1, (void*)d_p1,
                     (void*)d_c2, (void*)d_bn2, (void*)d_act2, (void*)d_p2, (void*)d_out,
                     (void*)d_fc_w16, (void*)d_fc_b16, (void*)d_p2_16, (void*)d_out16, d_ws }) {
        if (p) CHECK_CUDA(cudaFree(p));
    }
    CHECK_CUBLAS(cublasLtDestroy(lt));
    CHECK_CUDNN(cudnnDestroy(dnn));

    return pass ? 0 : 1;
}
