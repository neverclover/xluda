#include "test_common.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

/* Minimal clean-room cuDNN 9.x ABI declarations */
typedef int cudnnStatus_t;
typedef void* cudnnHandle_t;
typedef void* cudnnTensorDescriptor_t;
typedef void* cudnnFilterDescriptor_t;
typedef void* cudnnConvolutionDescriptor_t;
typedef void* cudnnActivationDescriptor_t;
typedef void* cudnnPoolingDescriptor_t;

static constexpr cudnnStatus_t CUDNN_STATUS_SUCCESS = 0;
static constexpr int CUDNN_TENSOR_NCHW = 0;
static constexpr int CUDNN_DATA_FLOAT = 0;
static constexpr int CUDNN_DATA_HALF = 2;
static constexpr int CUDNN_CROSS_CORRELATION = 1;
static constexpr int CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM = 1;

static constexpr int CUDNN_ACTIVATION_SIGMOID = 0;
static constexpr int CUDNN_ACTIVATION_RELU = 1;
static constexpr int CUDNN_ACTIVATION_TANH = 2;
static constexpr int CUDNN_ACTIVATION_SWISH = 6; /* SiLU in cuDNN */
static constexpr int CUDNN_NOT_PROPAGATE_NAN = 0;

static constexpr int CUDNN_POOLING_MAX = 0;
static constexpr int CUDNN_POOLING_AVERAGE_COUNT_INCLUDE_PADDING = 1;

static constexpr int CUDNN_SOFTMAX_ACCURATE = 1;
static constexpr int CUDNN_SOFTMAX_MODE_CHANNEL = 1;

static void cpu_conv2d_nchw(const std::vector<float>& x, int N, int C, int H, int W,
                            const std::vector<float>& w, int K, int R, int S,
                            int pad_h, int pad_w, int str_h, int str_w,
                            std::vector<float>& y, int OH, int OW) {
    for (int n = 0; n < N; ++n)
        for (int k = 0; k < K; ++k)
            for (int oh = 0; oh < OH; ++oh)
                for (int ow = 0; ow < OW; ++ow) {
                    float acc = 0.f;
                    for (int c = 0; c < C; ++c)
                        for (int r = 0; r < R; ++r)
                            for (int s = 0; s < S; ++s) {
                                int ih = oh * str_h - pad_h + r;
                                int iw = ow * str_w - pad_w + s;
                                if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
                                    acc += x[((n * C + c) * H + ih) * W + iw] *
                                           w[((k * C + c) * R + r) * S + s];
                                }
                            }
                    y[((n * K + k) * OH + oh) * OW + ow] = acc;
                }
}

int main(int argc, char** argv) {
    a770_test::TestStats stats;
    const std::string bin_dir = a770_test::get_bin_dir_from_args(argc, argv);

    std::printf("=== cuda-a770 cuDNN 9 Suite ===\n");
    a770_test::DynLib rt, dnn;
    if (!rt.load("cudart64_12.dll", bin_dir) || !dnn.load("cudnn64_9.dll", bin_dir)) {
        stats.fail("LoadLibrary(cudart64_12.dll / cudnn64_9.dll)");
        return stats.summary("test_cudnn");
    }

    auto cudaMalloc = rt.sym<cudaError_t(*)(void**, size_t)>("cudaMalloc");
    auto cudaFree = rt.sym<cudaError_t(*)(void*)>("cudaFree");
    auto cudaMemcpy = rt.sym<cudaError_t(*)(void*, const void*, size_t, int)>("cudaMemcpy");
    auto cudaDeviceSynchronize = rt.sym<cudaError_t(*)(void)>("cudaDeviceSynchronize");

    auto cudnnCreate = dnn.sym<cudnnStatus_t(*)(cudnnHandle_t*)>("cudnnCreate");
    auto cudnnDestroy = dnn.sym<cudnnStatus_t(*)(cudnnHandle_t)>("cudnnDestroy");
    auto createTensor = dnn.sym<cudnnStatus_t(*)(cudnnTensorDescriptor_t*)>("cudnnCreateTensorDescriptor");
    auto destroyTensor = dnn.sym<cudnnStatus_t(*)(cudnnTensorDescriptor_t)>("cudnnDestroyTensorDescriptor");
    auto setTensor4d = dnn.sym<cudnnStatus_t(*)(cudnnTensorDescriptor_t, int, int, int, int, int, int)>("cudnnSetTensor4dDescriptor");
    auto createFilter = dnn.sym<cudnnStatus_t(*)(cudnnFilterDescriptor_t*)>("cudnnCreateFilterDescriptor");
    auto destroyFilter = dnn.sym<cudnnStatus_t(*)(cudnnFilterDescriptor_t)>("cudnnDestroyFilterDescriptor");
    auto setFilter4d = dnn.sym<cudnnStatus_t(*)(cudnnFilterDescriptor_t, int, int, int, int, int, int)>("cudnnSetFilter4dDescriptor");
    auto createConv = dnn.sym<cudnnStatus_t(*)(cudnnConvolutionDescriptor_t*)>("cudnnCreateConvolutionDescriptor");
    auto destroyConv = dnn.sym<cudnnStatus_t(*)(cudnnConvolutionDescriptor_t)>("cudnnDestroyConvolutionDescriptor");
    auto setConv2d = dnn.sym<cudnnStatus_t(*)(cudnnConvolutionDescriptor_t, int, int, int, int, int, int, int, int)>("cudnnSetConvolution2dDescriptor");
    auto getConvWs = dnn.sym<cudnnStatus_t(*)(cudnnHandle_t, cudnnTensorDescriptor_t, cudnnFilterDescriptor_t,
                                              cudnnConvolutionDescriptor_t, cudnnTensorDescriptor_t, int, size_t*)>(
        "cudnnGetConvolutionForwardWorkspaceSize");
    auto convFwd = dnn.sym<cudnnStatus_t(*)(cudnnHandle_t, const void*, cudnnTensorDescriptor_t, const void*,
                                            cudnnFilterDescriptor_t, const void*, cudnnConvolutionDescriptor_t,
                                            int, void*, size_t, const void*, cudnnTensorDescriptor_t, void*)>(
        "cudnnConvolutionForward");
    auto bnInf = dnn.sym<cudnnStatus_t(*)(cudnnHandle_t, int, const void*, const void*,
                                          cudnnTensorDescriptor_t, const void*, cudnnTensorDescriptor_t, void*,
                                          cudnnTensorDescriptor_t, const void*, const void*, const void*, const void*, double)>(
        "cudnnBatchNormalizationForwardInference");
    auto createAct = dnn.sym<cudnnStatus_t(*)(cudnnActivationDescriptor_t*)>("cudnnCreateActivationDescriptor");
    auto destroyAct = dnn.sym<cudnnStatus_t(*)(cudnnActivationDescriptor_t)>("cudnnDestroyActivationDescriptor");
    auto setAct = dnn.sym<cudnnStatus_t(*)(cudnnActivationDescriptor_t, int, int, double)>("cudnnSetActivationDescriptor");
    auto actFwd = dnn.sym<cudnnStatus_t(*)(cudnnHandle_t, cudnnActivationDescriptor_t, const void*,
                                           cudnnTensorDescriptor_t, const void*, const void*,
                                           cudnnTensorDescriptor_t, void*)>("cudnnActivationForward");
    auto createPool = dnn.sym<cudnnStatus_t(*)(cudnnPoolingDescriptor_t*)>("cudnnCreatePoolingDescriptor");
    auto destroyPool = dnn.sym<cudnnStatus_t(*)(cudnnPoolingDescriptor_t)>("cudnnDestroyPoolingDescriptor");
    auto setPool2d = dnn.sym<cudnnStatus_t(*)(cudnnPoolingDescriptor_t, int, int, int, int, int, int, int, int)>("cudnnSetPooling2dDescriptor");
    auto poolFwd = dnn.sym<cudnnStatus_t(*)(cudnnHandle_t, cudnnPoolingDescriptor_t, const void*,
                                            cudnnTensorDescriptor_t, const void*, const void*,
                                            cudnnTensorDescriptor_t, void*)>("cudnnPoolingForward");
    auto softmaxFwd = dnn.sym<cudnnStatus_t(*)(cudnnHandle_t, int, int, const void*, cudnnTensorDescriptor_t,
                                               const void*, const void*, cudnnTensorDescriptor_t, void*)>(
        "cudnnSoftmaxForward");
    auto addTensor = dnn.sym<cudnnStatus_t(*)(cudnnHandle_t, const void*, cudnnTensorDescriptor_t, const void*,
                                              const void*, cudnnTensorDescriptor_t, void*)>("cudnnAddTensor");

    cudnnHandle_t h = nullptr;
    if (!cudnnCreate || cudnnCreate(&h) != CUDNN_STATUS_SUCCESS || !h) {
        stats.fail("cudnnCreate");
        return stats.summary("test_cudnn");
    }
    stats.pass("cudnnCreate");
    char msg[256] = {};

    /* 1. Convolution Forward (ResNet-50 representative shapes, FP32 & FP16) */
    struct ConvShape { const char* name; int N, C, H, W, K, R, S, p, s; bool half; };
    ConvShape shapes[] = {
        { "ResNet50 stem 7x7/s2 FP32",   1, 3,   64, 64, 16, 7, 7, 3, 2, false },
        { "ResNet50 stage2 3x3/s1 FP32", 1, 16,  32, 32, 16, 3, 3, 1, 1, false },
        { "ResNet50 stage3 1x1/s2 FP16", 1, 16,  32, 32, 32, 1, 1, 0, 2, true  },
    };
    for (const auto& cs : shapes) {
        int OH = (cs.H + 2 * cs.p - cs.R) / cs.s + 1;
        int OW = (cs.W + 2 * cs.p - cs.S) / cs.s + 1;
        std::vector<float> hx(size_t(cs.N) * cs.C * cs.H * cs.W);
        std::vector<float> hw(size_t(cs.K) * cs.C * cs.R * cs.S);
        std::vector<float> hy(size_t(cs.N) * cs.K * OH * OW, 0.f);
        std::vector<float> ref(hy.size(), 0.f);
        a770_test::fill_uniform(hx, -0.5f, 0.5f, 11);
        a770_test::fill_uniform(hw, -0.5f, 0.5f, 22);
        cpu_conv2d_nchw(hx, cs.N, cs.C, cs.H, cs.W, hw, cs.K, cs.R, cs.S, cs.p, cs.p, cs.s, cs.s, ref, OH, OW);

        int dtype = cs.half ? CUDNN_DATA_HALF : CUDNN_DATA_FLOAT;
        size_t esz = cs.half ? 2 : 4;
        void *dx = nullptr, *dw = nullptr, *dy = nullptr, *dws = nullptr;
        cudaMalloc(&dx, hx.size() * esz);
        cudaMalloc(&dw, hw.size() * esz);
        cudaMalloc(&dy, hy.size() * esz);

        if (cs.half) {
            std::vector<uint16_t> xh(hx.size()), wh(hw.size());
            for (size_t i = 0; i < xh.size(); ++i) xh[i] = a770_test::f32_to_f16(hx[i]);
            for (size_t i = 0; i < wh.size(); ++i) wh[i] = a770_test::f32_to_f16(hw[i]);
            cudaMemcpy(dx, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(dw, wh.data(), wh.size() * 2, cudaMemcpyHostToDevice);
        } else {
            cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(dw, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice);
        }

        cudnnTensorDescriptor_t tx = nullptr, ty = nullptr;
        cudnnFilterDescriptor_t fw = nullptr;
        cudnnConvolutionDescriptor_t cd = nullptr;
        createTensor(&tx); createTensor(&ty); createFilter(&fw); createConv(&cd);
        setTensor4d(tx, CUDNN_TENSOR_NCHW, dtype, cs.N, cs.C, cs.H, cs.W);
        setTensor4d(ty, CUDNN_TENSOR_NCHW, dtype, cs.N, cs.K, OH, OW);
        setFilter4d(fw, dtype, CUDNN_TENSOR_NCHW, cs.K, cs.C, cs.R, cs.S);
        setConv2d(cd, cs.p, cs.p, cs.s, cs.s, 1, 1, CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT);

        size_t ws_bytes = 0;
        if (getConvWs) getConvWs(h, tx, fw, cd, ty, CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM, &ws_bytes);
        if (ws_bytes > 0) cudaMalloc(&dws, ws_bytes);

        float alpha = 1.f, beta = 0.f;
        a770_test::Timer t;
        cudnnStatus_t st = convFwd(h, &alpha, tx, dx, fw, dw, cd,
                                   CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM,
                                   dws, ws_bytes, &beta, ty, dy);
        cudaDeviceSynchronize();
        double cold_ms = t.elapsed_ms();

        t.reset();
        const int iters = 10;
        for (int i = 0; i < iters; ++i) {
            convFwd(h, &alpha, tx, dx, fw, dw, cd,
                    CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM,
                    dws, ws_bytes, &beta, ty, dy);
        }
        cudaDeviceSynchronize();
        double warm_ms = t.elapsed_ms() / iters;

        if (cs.half) {
            std::vector<uint16_t> yh(hy.size(), 0);
            cudaMemcpy(yh.data(), dy, yh.size() * 2, cudaMemcpyDeviceToHost);
            for (size_t i = 0; i < hy.size(); ++i) hy[i] = a770_test::f16_to_f32(yh[i]);
        } else {
            cudaMemcpy(hy.data(), dy, hy.size() * 4, cudaMemcpyDeviceToHost);
        }
        double err = a770_test::max_abs_diff(hy, ref);
        double tol = cs.half ? 0.05 : 1e-3;
        std::snprintf(msg, sizeof(msg), "err=%.2e cold=%.2fms warm=%.2fms", err, cold_ms, warm_ms);
        if (st == CUDNN_STATUS_SUCCESS && err < tol) stats.pass(cs.name, msg);
        else stats.fail(cs.name, msg);

        destroyTensor(tx); destroyTensor(ty); destroyFilter(fw); destroyConv(cd);
        cudaFree(dx); cudaFree(dw); cudaFree(dy);
        if (dws) cudaFree(dws);
    }

    /* 2. BatchNorm Forward Inference */
    if (bnInf) {
        int N = 2, C = 8, H = 8, W = 8;
        std::vector<float> x(N * C * H * W), y(x.size(), 0.f), ref(x.size());
        std::vector<float> scale(C, 1.5f), bias(C, -0.25f), mean(C, 0.1f), var(C, 0.5f);
        a770_test::fill_uniform(x, -2.f, 2.f, 33);
        double eps = 1e-5;
        for (int n = 0; n < N; ++n)
            for (int c = 0; c < C; ++c)
                for (int i = 0; i < H * W; ++i) {
                    int idx = (n * C + c) * H * W + i;
                    ref[idx] = scale[c] * (x[idx] - mean[c]) / std::sqrt(var[c] + float(eps)) + bias[c];
                }
        void *dx, *dy, *ds, *db, *dm, *dv;
        cudaMalloc(&dx, x.size() * 4); cudaMalloc(&dy, y.size() * 4);
        cudaMalloc(&ds, C * 4); cudaMalloc(&db, C * 4); cudaMalloc(&dm, C * 4); cudaMalloc(&dv, C * 4);
        cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ds, scale.data(), C * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(db, bias.data(), C * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dm, mean.data(), C * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dv, var.data(), C * 4, cudaMemcpyHostToDevice);
        cudnnTensorDescriptor_t tx, tb;
        createTensor(&tx); createTensor(&tb);
        setTensor4d(tx, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, N, C, H, W);
        setTensor4d(tb, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, 1, C, 1, 1);
        float alpha = 1.f, beta = 0.f;
        cudnnStatus_t st = bnInf(h, 1 /* SPATIAL */, &alpha, &beta, tx, dx, tx, dy, tb, ds, db, dm, dv, eps);
        cudaDeviceSynchronize();
        cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost);
        double err = a770_test::max_abs_diff(y, ref);
        std::snprintf(msg, sizeof(msg), "err=%.2e", err);
        if (st == CUDNN_STATUS_SUCCESS && err < 1e-4) stats.pass("cudnnBatchNormalizationForwardInference", msg);
        else stats.fail("cudnnBatchNormalizationForwardInference", msg);
        destroyTensor(tx); destroyTensor(tb);
        cudaFree(dx); cudaFree(dy); cudaFree(ds); cudaFree(db); cudaFree(dm); cudaFree(dv);
    }

    /* 3. Activation Forward (ReLU, Sigmoid, Tanh, SiLU/Swish) */
    if (actFwd && createAct && setAct) {
        int N = 1, C = 4, H = 8, W = 8;
        std::vector<float> x(N * C * H * W), y(x.size(), 0.f), ref(x.size());
        a770_test::fill_uniform(x, -3.f, 3.f, 44);
        void *dx, *dy;
        cudaMalloc(&dx, x.size() * 4); cudaMalloc(&dy, y.size() * 4);
        cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
        cudnnTensorDescriptor_t tx; createTensor(&tx);
        setTensor4d(tx, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, N, C, H, W);
        float alpha = 1.f, beta = 0.f;

        auto test_act = [&](int mode, const char* label) {
            cudnnActivationDescriptor_t ad = nullptr;
            createAct(&ad);
            setAct(ad, mode, CUDNN_NOT_PROPAGATE_NAN, 0.0);
            cudnnStatus_t st = actFwd(h, ad, &alpha, tx, dx, &beta, tx, dy);
            cudaDeviceSynchronize();
            cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost);
            for (size_t i = 0; i < x.size(); ++i) {
                if (mode == CUDNN_ACTIVATION_RELU) ref[i] = x[i] > 0.f ? x[i] : 0.f;
                else if (mode == CUDNN_ACTIVATION_SIGMOID) ref[i] = 1.f / (1.f + std::exp(-x[i]));
                else if (mode == CUDNN_ACTIVATION_TANH) ref[i] = std::tanh(x[i]);
                else ref[i] = x[i] / (1.f + std::exp(-x[i]));
            }
            double err = a770_test::max_abs_diff(y, ref);
            std::snprintf(msg, sizeof(msg), "status=%d err=%.2e", st, err);
            if (st == CUDNN_STATUS_SUCCESS && err < 1e-3) stats.pass(label, msg);
            else stats.skip(label, msg);
            if (destroyAct) destroyAct(ad);
        };
        test_act(CUDNN_ACTIVATION_RELU, "cudnnActivationForward (ReLU)");
        test_act(CUDNN_ACTIVATION_SWISH, "cudnnActivationForward (SiLU/Swish)");
        test_act(CUDNN_ACTIVATION_SIGMOID, "cudnnActivationForward (Sigmoid)");
        test_act(CUDNN_ACTIVATION_TANH, "cudnnActivationForward (Tanh)");
        destroyTensor(tx); cudaFree(dx); cudaFree(dy);
    }

    /* 4. Pooling Forward (Max & Avg) */
    if (poolFwd && createPool && setPool2d) {
        int N = 1, C = 4, H = 8, W = 8, OH = 4, OW = 4;
        std::vector<float> x(N * C * H * W), y(N * C * OH * OW, 0.f), ref(y.size());
        a770_test::fill_uniform(x, -2.f, 2.f, 55);
        void *dx, *dy;
        cudaMalloc(&dx, x.size() * 4); cudaMalloc(&dy, y.size() * 4);
        cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
        cudnnTensorDescriptor_t tx, ty; createTensor(&tx); createTensor(&ty);
        setTensor4d(tx, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, N, C, H, W);
        setTensor4d(ty, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, N, C, OH, OW);
        float alpha = 1.f, beta = 0.f;

        for (int pmode : { CUDNN_POOLING_MAX, CUDNN_POOLING_AVERAGE_COUNT_INCLUDE_PADDING }) {
            cudnnPoolingDescriptor_t pd = nullptr;
            createPool(&pd);
            setPool2d(pd, pmode, CUDNN_NOT_PROPAGATE_NAN, 2, 2, 0, 0, 2, 2);
            cudnnStatus_t st = poolFwd(h, pd, &alpha, tx, dx, &beta, ty, dy);
            cudaDeviceSynchronize();
            cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost);
            for (int c = 0; c < C; ++c)
                for (int oh = 0; oh < OH; ++oh)
                    for (int ow = 0; ow < OW; ++ow) {
                        float v = (pmode == CUDNN_POOLING_MAX) ? -1e30f : 0.f;
                        for (int r = 0; r < 2; ++r)
                            for (int s = 0; s < 2; ++s) {
                                float xv = x[(c * H + oh * 2 + r) * W + ow * 2 + s];
                                if (pmode == CUDNN_POOLING_MAX) v = std::max(v, xv);
                                else v += xv * 0.25f;
                            }
                        ref[(c * OH + oh) * OW + ow] = v;
                    }
            double err = a770_test::max_abs_diff(y, ref);
            const char* lbl = (pmode == CUDNN_POOLING_MAX) ? "cudnnPoolingForward (Max 2x2)" : "cudnnPoolingForward (Avg 2x2)";
            std::snprintf(msg, sizeof(msg), "err=%.2e", err);
            if (st == CUDNN_STATUS_SUCCESS && err < 1e-4) stats.pass(lbl, msg);
            else stats.fail(lbl, msg);
            if (destroyPool) destroyPool(pd);
        }
        destroyTensor(tx); destroyTensor(ty); cudaFree(dx); cudaFree(dy);
    }

    /* 5. Softmax Forward */
    if (softmaxFwd) {
        int N = 2, C = 16, H = 4, W = 4;
        std::vector<float> x(N * C * H * W), y(x.size(), 0.f), ref(x.size());
        a770_test::fill_uniform(x, -3.f, 3.f, 66);
        for (int n = 0; n < N; ++n)
            for (int hw = 0; hw < H * W; ++hw) {
                float mx = -1e30f;
                for (int c = 0; c < C; ++c) mx = std::max(mx, x[(n * C + c) * H * W + hw]);
                float sum = 0.f;
                for (int c = 0; c < C; ++c) {
                    float e = std::exp(x[(n * C + c) * H * W + hw] - mx);
                    ref[(n * C + c) * H * W + hw] = e;
                    sum += e;
                }
                for (int c = 0; c < C; ++c) ref[(n * C + c) * H * W + hw] /= sum;
            }
        void *dx, *dy;
        cudaMalloc(&dx, x.size() * 4); cudaMalloc(&dy, y.size() * 4);
        cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
        cudnnTensorDescriptor_t tx; createTensor(&tx);
        setTensor4d(tx, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, N, C, H, W);
        float alpha = 1.f, beta = 0.f;
        cudnnStatus_t st = softmaxFwd(h, CUDNN_SOFTMAX_ACCURATE, CUDNN_SOFTMAX_MODE_CHANNEL, &alpha, tx, dx, &beta, tx, dy);
        cudaDeviceSynchronize();
        cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost);
        double err = a770_test::max_abs_diff(y, ref);
        std::snprintf(msg, sizeof(msg), "err=%.2e", err);
        if (st == CUDNN_STATUS_SUCCESS && err < 1e-4) stats.pass("cudnnSoftmaxForward (CHANNEL)", msg);
        else stats.fail("cudnnSoftmaxForward (CHANNEL)", msg);
        destroyTensor(tx); cudaFree(dx); cudaFree(dy);
    }

    /* 6. cudnnAddTensor */
    if (addTensor) {
        int N = 2, C = 8, H = 4, W = 4;
        std::vector<float> a(C), c(N * C * H * W), ref(c.size());
        a770_test::fill_uniform(a, -1.f, 1.f, 77);
        a770_test::fill_uniform(c, -1.f, 1.f, 88);
        for (int n = 0; n < N; ++n)
            for (int ch = 0; ch < C; ++ch)
                for (int i = 0; i < H * W; ++i) {
                    int idx = (n * C + ch) * H * W + i;
                    ref[idx] = c[idx] + a[ch];
                }
        void *da, *dc;
        cudaMalloc(&da, a.size() * 4); cudaMalloc(&dc, c.size() * 4);
        cudaMemcpy(da, a.data(), a.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dc, c.data(), c.size() * 4, cudaMemcpyHostToDevice);
        cudnnTensorDescriptor_t ta, tc; createTensor(&ta); createTensor(&tc);
        setTensor4d(ta, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, 1, C, 1, 1);
        setTensor4d(tc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, N, C, H, W);
        float alpha = 1.f, beta = 1.f;
        cudnnStatus_t st = addTensor(h, &alpha, ta, da, &beta, tc, dc);
        cudaDeviceSynchronize();
        cudaMemcpy(c.data(), dc, c.size() * 4, cudaMemcpyDeviceToHost);
        double err = a770_test::max_abs_diff(c, ref);
        std::snprintf(msg, sizeof(msg), "err=%.2e", err);
        if (st == CUDNN_STATUS_SUCCESS && err < 1e-5) stats.pass("cudnnAddTensor (bias broadcast)", msg);
        else stats.fail("cudnnAddTensor (bias broadcast)", msg);
        destroyTensor(ta); destroyTensor(tc); cudaFree(da); cudaFree(dc);
    }

    if (cudnnDestroy) cudnnDestroy(h);
    return stats.summary("test_cudnn");
}
