#include "test_common.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace {
constexpr char kSuite[] = "test_graph_replay";
constexpr unsigned kD = 1024, kBlock = 256;
constexpr unsigned kA = 32, kB = 64, kReplays = 10;
constexpr size_t kBytes = kD * sizeof(float);
constexpr unsigned kNaN = 0x7fc00000u;
constexpr int kCaptureGlobal = 0, kKernelNode = 0;

constexpr char kPtx[] = R"(
.version 7.8
.target sm_86
.address_size 64
.visible .entry replay_add(
    .param .f32 delta, .param .u64 src, .param .u64 dst, .param .u32 n
) {
    .reg .pred %p<2>;
    .reg .u32 %r<6>;
    .reg .u64 %rd<6>;
    .reg .f32 %f<3>;
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r1, %r2, %r3;
    ld.param.u32 %r5, [n];
    setp.ge.u32 %p1, %r4, %r5;
    @%p1 bra DONE;
    ld.param.f32 %f1, [delta];
    ld.param.u64 %rd1, [src];
    ld.param.u64 %rd2, [dst];
    mul.wide.u32 %rd3, %r4, 4;
    add.u64 %rd4, %rd1, %rd3;
    add.u64 %rd5, %rd2, %rd3;
    ld.global.f32 %f2, [%rd4];
    add.f32 %f2, %f2, %f1;
    st.global.f32 [%rd5], %f2;
DONE:
    ret;
}
)";

struct Replay {
    CUgraph graph = nullptr;
    CUgraphExec exec = nullptr;
};

using Clock = std::chrono::steady_clock;

double elapsed_us(Clock::time_point start) {
    return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
}
} // namespace

int main(int argc, char** argv) {
    a770_test::TestStats stats;
    a770_test::DynLib cu;
    std::printf("=== cuda-a770 CUDA Graph Replay Suite ===\n");
    if (!cu.load("nvcuda.dll", a770_test::get_bin_dir_from_args(argc, argv))) {
        stats.fail("LoadLibrary(nvcuda.dll)");
        return stats.summary(kSuite);
    }
    std::printf("nvcuda: %s\n", cu.path().c_str());

#define LOAD(name, ...) \
    const auto name = cu.sym<CUresult (*)(__VA_ARGS__)>(#name); \
    if (!name) { \
        stats.fail("Missing symbol " #name); \
        return stats.summary(kSuite); \
    }

    LOAD(cuInit, unsigned)
    LOAD(cuDeviceGet, CUdevice*, int)
    LOAD(cuDevicePrimaryCtxRetain, CUcontext*, CUdevice)
    LOAD(cuDevicePrimaryCtxRelease_v2, CUdevice)
    LOAD(cuCtxSetCurrent, CUcontext)
    LOAD(cuModuleLoadData, CUmodule*, const void*)
    LOAD(cuModuleGetFunction, CUfunction*, CUmodule, const char*)
    LOAD(cuModuleUnload, CUmodule)
    LOAD(cuMemAlloc_v2, CUdeviceptr*, size_t)
    LOAD(cuMemFree_v2, CUdeviceptr)
    LOAD(cuMemAllocHost_v2, void**, size_t)
    LOAD(cuMemFreeHost, void*)
    LOAD(cuMemsetD32_v2, CUdeviceptr, unsigned, size_t)
    LOAD(cuMemcpyHtoDAsync_v2, CUdeviceptr, const void*, size_t, CUstream)
    LOAD(cuMemcpyDtoH_v2, void*, CUdeviceptr, size_t)
    LOAD(cuStreamCreate, CUstream*, unsigned)
    LOAD(cuStreamSynchronize, CUstream)
    LOAD(cuStreamDestroy_v2, CUstream)
    LOAD(cuLaunchKernel, CUfunction, unsigned, unsigned, unsigned,
         unsigned, unsigned, unsigned, unsigned, CUstream, void**, void**)
    LOAD(cuStreamBeginCapture_v2, CUstream, int)
    LOAD(cuStreamEndCapture, CUstream, CUgraph*)
    LOAD(cuGraphInstantiate, CUgraphExec*, CUgraph, CUgraphNode*, char*, size_t)
    LOAD(cuGraphLaunch, CUgraphExec, CUstream)
    LOAD(cuGraphExecDestroy, CUgraphExec)
    LOAD(cuGraphDestroy, CUgraph)
    LOAD(cuGraphGetNodes, CUgraph, CUgraphNode*, size_t*)
    LOAD(cuGraphNodeGetType, CUgraphNode, int*)
#undef LOAD

    auto check = [&](CUresult rc, const char* api) {
        if (rc == CUDA_SUCCESS) return true;
        char detail[32];
        std::snprintf(detail, sizeof(detail), "rc=%d", rc);
        stats.fail(api, detail);
        return false;
    };

    CUdevice dev = 0;
    CUcontext ctx = nullptr;
    CUmodule mod = nullptr;
    CUfunction fn = nullptr;
    CUstream stream = nullptr;
    CUdeviceptr in = 0, out = 0, src = 0, dst = 0;
    void* host = nullptr;
    float result[kD]{}, delta = 0.0f;
    unsigned n = kD;
    void* args[] = {&delta, &src, &dst, &n};
    Replay a, b;

    auto sync = [&] { return check(cuStreamSynchronize(stream), "cuStreamSynchronize"); };
    auto clear_out = [&] { return check(cuMemsetD32_v2(out, kNaN, kD), "cuMemsetD32(out)"); };
    auto read_out = [&] { return check(cuMemcpyDtoH_v2(result, out, kBytes), "cuMemcpyDtoH(out)"); };
    auto overwrite_args = [&] {
        src = out;
        dst = in;
        delta = -512.0f;
    };

    auto submit = [&](unsigned count) {
        for (unsigned j = 0; j < count; ++j) {
            src = j == 0 ? in : out;
            dst = out;
            delta = float(j + 1) * 0.25f;
            const CUresult rc = cuLaunchKernel(fn, kD / kBlock, 1, 1,
                                               kBlock, 1, 1, 0, stream, args, nullptr);
            if (rc != CUDA_SUCCESS) return rc;
        }
        return CUresult(CUDA_SUCCESS);
    };

    auto capture = [&](Replay& replay, unsigned count) {
        if (!check(cuStreamBeginCapture_v2(stream, kCaptureGlobal), "cuStreamBeginCapture_v2"))
            return false;
        const CUresult recorded = submit(count);
        const CUresult ended = cuStreamEndCapture(stream, &replay.graph);
        const bool recorded_ok = check(recorded, "cuLaunchKernel (capture)");
        if (!check(ended, "cuStreamEndCapture") || !recorded_ok) return false;

        CUgraphNode nodes[kB + 1]{};
        size_t actual = kB + 1;
        if (!check(cuGraphGetNodes(replay.graph, nodes, &actual), "cuGraphGetNodes"))
            return false;
        if (actual != count) {
            stats.fail("Captured graph node count");
            return false;
        }
        for (size_t i = 0; i < actual; ++i) {
            int type = -1;
            if (!check(cuGraphNodeGetType(nodes[i], &type), "cuGraphNodeGetType")) return false;
            if (type != kKernelNode) {
                stats.fail("Captured graph node type");
                return false;
            }
        }
        overwrite_args();
        return check(cuGraphInstantiate(&replay.exec, replay.graph, nullptr, nullptr, 0),
                     "cuGraphInstantiate");
    };

    auto matches = [&](unsigned count) {
        const auto* input = static_cast<const float*>(host);
        const float sum = float(count * (count + 1)) * 0.125f;
        unsigned correct = 0;
        for (unsigned i = 0; i < kD; ++i) {
            if (std::fabs(result[i] - (input[i] + sum)) < 1e-4f) ++correct;
        }
        return correct;
    };

    auto run = [&] {
        if (!check(cuInit(0), "cuInit") ||
            !check(cuDeviceGet(&dev, 0), "cuDeviceGet") ||
            !check(cuDevicePrimaryCtxRetain(&ctx, dev), "cuDevicePrimaryCtxRetain") ||
            !check(cuCtxSetCurrent(ctx), "cuCtxSetCurrent") ||
            !check(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "cuStreamCreate") ||
            !check(cuModuleLoadData(&mod, kPtx), "cuModuleLoadData") ||
            !check(cuModuleGetFunction(&fn, mod, "replay_add"), "cuModuleGetFunction") ||
            !check(cuMemAlloc_v2(&in, kBytes), "cuMemAlloc(in)") ||
            !check(cuMemAlloc_v2(&out, kBytes), "cuMemAlloc(out)") ||
            !check(cuMemAllocHost_v2(&host, kBytes), "cuMemAllocHost") ||
            !check(cuMemsetD32_v2(in, 0, kD), "cuMemsetD32(in)") ||
            !clear_out() || !capture(a, kA) || !sync() || !read_out()) return;

        for (float value : result) {
            if (!std::isnan(value)) {
                stats.fail("A: output changed before first replay");
                return;
            }
        }

        auto* input = static_cast<float*>(host);
        unsigned correct = 0;
        for (unsigned round = 0; round < kReplays; ++round) {
            for (unsigned i = 0; i < kD; ++i)
                input[i] = float(16 * round + i % 97) * 0.125f;
            if (!check(cuMemcpyHtoDAsync_v2(in, input, kBytes, stream), "cuMemcpyHtoDAsync") ||
                !check(cuGraphLaunch(a.exec, stream), "cuGraphLaunch (A)") ||
                !sync() || !read_out()) return;
            correct += matches(kA);
        }
        constexpr unsigned total = kD * kReplays;
        char detail[64];
        std::snprintf(detail, sizeof(detail), "%u/%u (%.2f%%), abs error < 1e-4",
                      correct, total, 100.0 * correct / total);
        if (correct == total) stats.pass("A: graph replay output", detail);
        else stats.fail("A: graph replay output", detail);

        if (!capture(b, kB)) return;
        auto verify_b = [&](const char* label) {
            if (!read_out()) return false;
            if (matches(kB) == kD) return true;
            stats.fail(label, "64-node output mismatch");
            return false;
        };
        auto measure = [&](bool graph, double& mean) {
            auto round = [&] {
                const CUresult rc = graph ? cuGraphLaunch(b.exec, stream) : submit(kB);
                return check(rc, graph ? "cuGraphLaunch (B)" : "cuLaunchKernel (B)") && sync();
            };
            if (!clear_out()) return false;
            for (int i = 0; i < 10; ++i) if (!round()) return false;
            const auto start = Clock::now();
            for (int i = 0; i < 100; ++i) if (!round()) return false;
            mean = elapsed_us(start) / 100.0;
            return verify_b(graph ? "B: graph output" : "B: eager output");
        };

        double eager_us = 0.0, graph_us = 0.0;
        if (!measure(false, eager_us)) return;
        overwrite_args();
        if (!measure(true, graph_us) || !clear_out()) return;

        const auto start = Clock::now();
        for (int i = 0; i < 50; ++i) {
            if (!check(cuGraphLaunch(b.exec, stream), "cuGraphLaunch (submit)")) return;
        }
        const double submit_us = elapsed_us(start) / 50.0;
        if (!sync() || !verify_b("B: batched graph output")) return;

        stats.pass("B: 64-node eager and graph outputs");
        std::printf("  eager=%.3f us/round  graph=%.3f us/round  graph_submit=%.3f us/call\n",
                    eager_us, graph_us, submit_us);
        std::printf("  PERF target %s (informational)\n",
                    stats.failed == 0 && graph_us < eager_us ? "PASS" : "FAIL");
    };
    run();

    if (stream && !sync()) std::exit(stats.summary(kSuite));
    for (const Replay* replay : {&b, &a}) {
        if (replay->exec) check(cuGraphExecDestroy(replay->exec), "cuGraphExecDestroy");
        if (replay->graph) check(cuGraphDestroy(replay->graph), "cuGraphDestroy");
    }
    if (stream) check(cuStreamDestroy_v2(stream), "cuStreamDestroy");
    if (mod) check(cuModuleUnload(mod), "cuModuleUnload");
    if (out) check(cuMemFree_v2(out), "cuMemFree(out)");
    if (in) check(cuMemFree_v2(in), "cuMemFree(in)");
    if (host) check(cuMemFreeHost(host), "cuMemFreeHost");
    if (ctx) {
        check(cuCtxSetCurrent(nullptr), "cuCtxSetCurrent(nullptr)");
        check(cuDevicePrimaryCtxRelease_v2(dev), "cuDevicePrimaryCtxRelease");
    }
    return stats.summary(kSuite);
}
