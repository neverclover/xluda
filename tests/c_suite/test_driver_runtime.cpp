#include "test_common.hpp"

#include <cstdio>
#include <cstring>
#include <numeric>
#include <vector>

static const char* kEmptyKernelPtx = R"(
.version 7.8
.target sm_86
.address_size 64

.visible .entry noop_kernel(
    .param .u64 out_ptr,
    .param .u32 n
)
{
    ret;
}
)";

int main(int argc, char** argv) {
    a770_test::TestStats stats;
    const std::string bin_dir = a770_test::get_bin_dir_from_args(argc, argv);

    std::printf("=== cuda-a770 Driver & Runtime Suite ===\n");
    a770_test::DynLib cu, rt;
    if (!cu.load("nvcuda.dll", bin_dir)) {
        stats.fail("LoadLibrary(nvcuda.dll)");
        return stats.summary("test_driver_runtime");
    }
    if (!rt.load("cudart64_12.dll", bin_dir)) {
        stats.fail("LoadLibrary(cudart64_12.dll)");
        return stats.summary("test_driver_runtime");
    }
    std::printf("nvcuda: %s\ncudart: %s\n\n", cu.path().c_str(), rt.path().c_str());

    /* Driver symbols */
    auto cuInit = cu.sym<CUresult(*)(unsigned int)>("cuInit");
    auto cuDriverGetVersion = cu.sym<CUresult(*)(int*)>("cuDriverGetVersion");
    auto cuDeviceGetCount = cu.sym<CUresult(*)(int*)>("cuDeviceGetCount");
    auto cuDeviceGet = cu.sym<CUresult(*)(CUdevice*, int)>("cuDeviceGet");
    auto cuDeviceGetName = cu.sym<CUresult(*)(char*, int, CUdevice)>("cuDeviceGetName");
    auto cuDeviceGetAttribute = cu.sym<CUresult(*)(int*, int, CUdevice)>("cuDeviceGetAttribute");
    auto cuDeviceTotalMem = cu.sym_any<CUresult(*)(size_t*, CUdevice)>("cuDeviceTotalMem_v2", "cuDeviceTotalMem");
    auto cuDevicePrimaryCtxRetain = cu.sym<CUresult(*)(CUcontext*, CUdevice)>("cuDevicePrimaryCtxRetain");
    auto cuCtxSetCurrent = cu.sym<CUresult(*)(CUcontext)>("cuCtxSetCurrent");
    auto cuCtxSynchronize = cu.sym<CUresult(*)(void)>("cuCtxSynchronize");
    auto cuGetProcAddress = cu.sym_any<CUresult(*)(const char*, void**, int, uint64_t, int*)>(
        "cuGetProcAddress_v2", "cuGetProcAddress");
    auto cuGetProcAddress_v1 = cu.sym<CUresult(*)(const char*, void**, int, uint64_t)>("cuGetProcAddress");
    auto cuModuleLoadData = cu.sym<CUresult(*)(CUmodule*, const void*)>("cuModuleLoadData");
    auto cuModuleGetFunction = cu.sym<CUresult(*)(CUfunction*, CUmodule, const char*)>("cuModuleGetFunction");
    auto cuModuleUnload = cu.sym<CUresult(*)(CUmodule)>("cuModuleUnload");
    auto cuLaunchKernel = cu.sym<CUresult(*)(CUfunction, unsigned, unsigned, unsigned,
                                             unsigned, unsigned, unsigned,
                                             unsigned, CUstream, void**, void**)>("cuLaunchKernel");
    auto cuMemcpyHtoD = cu.sym_any<CUresult(*)(CUdeviceptr, const void*, size_t)>("cuMemcpyHtoD_v2", "cuMemcpyHtoD");
    auto cuMemcpyDtoH = cu.sym_any<CUresult(*)(void*, CUdeviceptr, size_t)>("cuMemcpyDtoH_v2", "cuMemcpyDtoH");

    /* VMM symbols */
    auto cuMemGetAllocationGranularity = cu.sym<CUresult(*)(size_t*, const CUmemAllocationProp*, int)>(
        "cuMemGetAllocationGranularity");
    auto cuMemAddressReserve = cu.sym<CUresult(*)(CUdeviceptr*, size_t, size_t, CUdeviceptr, unsigned long long)>(
        "cuMemAddressReserve");
    auto cuMemAddressFree = cu.sym<CUresult(*)(CUdeviceptr, size_t)>("cuMemAddressFree");
    auto cuMemCreate = cu.sym<CUresult(*)(CUmemGenericAllocationHandle*, size_t, const CUmemAllocationProp*, unsigned long long)>(
        "cuMemCreate");
    auto cuMemRelease = cu.sym<CUresult(*)(CUmemGenericAllocationHandle)>("cuMemRelease");
    auto cuMemMap = cu.sym<CUresult(*)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long)>(
        "cuMemMap");
    auto cuMemUnmap = cu.sym<CUresult(*)(CUdeviceptr, size_t)>("cuMemUnmap");
    auto cuMemSetAccess = cu.sym<CUresult(*)(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t)>(
        "cuMemSetAccess");

    /* MemPool symbols */
    auto cuDeviceGetDefaultMemPool = cu.sym<CUresult(*)(CUmemoryPool*, CUdevice)>("cuDeviceGetDefaultMemPool");
    auto cuMemPoolCreate = cu.sym<CUresult(*)(CUmemoryPool*, const CUmemPoolProps*)>("cuMemPoolCreate");
    auto cuMemPoolDestroy = cu.sym<CUresult(*)(CUmemoryPool)>("cuMemPoolDestroy");
    auto cuMemAllocFromPoolAsync = cu.sym<CUresult(*)(CUdeviceptr*, size_t, CUmemoryPool, CUstream)>(
        "cuMemAllocFromPoolAsync");
    auto cuMemFreeAsync = cu.sym<CUresult(*)(CUdeviceptr, CUstream)>("cuMemFreeAsync");
    auto cuMemPoolTrimTo = cu.sym<CUresult(*)(CUmemoryPool, size_t)>("cuMemPoolTrimTo");
    auto cuMemPoolGetAttribute = cu.sym<CUresult(*)(CUmemoryPool, int, void*)>("cuMemPoolGetAttribute");
    auto cuMemPoolSetAttribute = cu.sym<CUresult(*)(CUmemoryPool, int, void*)>("cuMemPoolSetAttribute");

    /* Runtime symbols */
    auto cudaGetDeviceCount = rt.sym<cudaError_t(*)(int*)>("cudaGetDeviceCount");
    auto cudaGetDeviceProperties = rt.sym_any<cudaError_t(*)(cudaDeviceProp_a770*, int)>(
        "cudaGetDeviceProperties_v2", "cudaGetDeviceProperties");
    auto cudaMemGetInfo = rt.sym<cudaError_t(*)(size_t*, size_t*)>("cudaMemGetInfo");
    auto cudaMalloc = rt.sym<cudaError_t(*)(void**, size_t)>("cudaMalloc");
    auto cudaFree = rt.sym<cudaError_t(*)(void*)>("cudaFree");
    auto cudaMallocHost = rt.sym<cudaError_t(*)(void**, size_t)>("cudaMallocHost");
    auto cudaFreeHost = rt.sym<cudaError_t(*)(void*)>("cudaFreeHost");
    auto cudaMallocManaged = rt.sym<cudaError_t(*)(void**, size_t, unsigned int)>("cudaMallocManaged");
    auto cudaMemcpy = rt.sym<cudaError_t(*)(void*, const void*, size_t, int)>("cudaMemcpy");
    auto cudaMemcpyAsync = rt.sym<cudaError_t(*)(void*, const void*, size_t, int, cudaStream_t)>("cudaMemcpyAsync");
    auto cudaMemset = rt.sym<cudaError_t(*)(void*, int, size_t)>("cudaMemset");
    auto cudaStreamCreate = rt.sym<cudaError_t(*)(cudaStream_t*)>("cudaStreamCreate");
    auto cudaStreamSynchronize = rt.sym<cudaError_t(*)(cudaStream_t)>("cudaStreamSynchronize");
    auto cudaStreamDestroy = rt.sym<cudaError_t(*)(cudaStream_t)>("cudaStreamDestroy");
    auto cudaEventCreate = rt.sym<cudaError_t(*)(cudaEvent_t*)>("cudaEventCreate");
    auto cudaEventRecord = rt.sym<cudaError_t(*)(cudaEvent_t, cudaStream_t)>("cudaEventRecord");
    auto cudaEventSynchronize = rt.sym<cudaError_t(*)(cudaEvent_t)>("cudaEventSynchronize");
    auto cudaEventElapsedTime = rt.sym<cudaError_t(*)(float*, cudaEvent_t, cudaEvent_t)>("cudaEventElapsedTime");
    auto cudaEventDestroy = rt.sym<cudaError_t(*)(cudaEvent_t)>("cudaEventDestroy");
    auto cudaDeviceSynchronize = rt.sym<cudaError_t(*)(void)>("cudaDeviceSynchronize");
    auto cudaPointerGetAttributes = rt.sym<cudaError_t(*)(cudaPointerAttributes_a770*, const void*)>(
        "cudaPointerGetAttributes");

    char msg[256] = {};

    /* --- Driver Core --- */
    if (cuInit && cuInit(0) == CUDA_SUCCESS) stats.pass("cuInit(0)");
    else {
        stats.fail("cuInit(0)");
        return stats.summary("test_driver_runtime");
    }

    int drv_ver = 0;
    if (cuDriverGetVersion && cuDriverGetVersion(&drv_ver) == CUDA_SUCCESS) {
        std::snprintf(msg, sizeof(msg), "version=%d", drv_ver);
        stats.pass("cuDriverGetVersion", msg);
    } else {
        stats.fail("cuDriverGetVersion");
    }

    int dev_count = 0;
    if (cuDeviceGetCount && cuDeviceGetCount(&dev_count) == CUDA_SUCCESS && dev_count > 0) {
        std::snprintf(msg, sizeof(msg), "count=%d", dev_count);
        stats.pass("cuDeviceGetCount", msg);
    } else {
        stats.fail("cuDeviceGetCount");
        return stats.summary("test_driver_runtime");
    }

    CUdevice dev = 0;
    cuDeviceGet(&dev, 0);
    char name[256] = {};
    if (cuDeviceGetName && cuDeviceGetName(name, sizeof(name), dev) == CUDA_SUCCESS) {
        stats.pass("cuDeviceGetName", name);
    } else {
        stats.fail("cuDeviceGetName");
    }

    size_t total_mem = 0;
    if (cuDeviceTotalMem && cuDeviceTotalMem(&total_mem, dev) == CUDA_SUCCESS) {
        std::snprintf(msg, sizeof(msg), "%.2f GB", total_mem / (1024.0 * 1024.0 * 1024.0));
        stats.pass("cuDeviceTotalMem", msg);
    } else {
        stats.fail("cuDeviceTotalMem");
    }

    if (cuDeviceGetAttribute) {
        int sm = 0, warp = 0, maj = 0, min = 0, vmm = 0, pool = 0, managed = 0, smem = 0;
        cuDeviceGetAttribute(&sm, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev);
        cuDeviceGetAttribute(&warp, CU_DEVICE_ATTRIBUTE_WARP_SIZE, dev);
        cuDeviceGetAttribute(&maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
        cuDeviceGetAttribute(&min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
        cuDeviceGetAttribute(&smem, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK, dev);
        cuDeviceGetAttribute(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, dev);
        cuDeviceGetAttribute(&pool, CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED, dev);
        cuDeviceGetAttribute(&managed, CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY, dev);
        std::snprintf(msg, sizeof(msg), "cc=%d.%d SMs=%d warp=%d smem=%dB vmm=%d pool=%d managed=%d",
                      maj, min, sm, warp, smem, vmm, pool, managed);
        if (maj == 8 && min == 6 && sm > 0 && warp == 32) stats.pass("cuDeviceGetAttribute", msg);
        else stats.fail("cuDeviceGetAttribute", msg);
    }

    CUcontext ctx = nullptr;
    if (cuDevicePrimaryCtxRetain && cuDevicePrimaryCtxRetain(&ctx, dev) == CUDA_SUCCESS && ctx) {
        if (cuCtxSetCurrent) cuCtxSetCurrent(ctx);
        stats.pass("cuDevicePrimaryCtxRetain");
    } else {
        stats.skip("cuDevicePrimaryCtxRetain", "unavailable or implicit context");
    }

    /* cuGetProcAddress */
    {
        void* pfn = nullptr;
        int status = 0;
        CUresult r = CUDA_ERROR_NOT_FOUND;
        if (cuGetProcAddress) {
            r = cuGetProcAddress("cuLaunchKernel", &pfn, 12000, 0, &status);
        } else if (cuGetProcAddress_v1) {
            r = cuGetProcAddress_v1("cuLaunchKernel", &pfn, 12000, 0);
        }
        if (r == CUDA_SUCCESS && pfn != nullptr) {
            stats.pass("cuGetProcAddress(cuLaunchKernel)");
        } else {
            stats.fail("cuGetProcAddress(cuLaunchKernel)");
        }
    }

    /* --- Runtime Core --- */
    if (cudaGetDeviceCount) {
        int rc = 0;
        if (cudaGetDeviceCount(&rc) == cudaSuccess && rc > 0) stats.pass("cudaGetDeviceCount");
        else stats.fail("cudaGetDeviceCount");
    }
    if (cudaGetDeviceProperties) {
        cudaDeviceProp_a770 prop{};
        if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
            std::snprintf(msg, sizeof(msg), "%s (%.2f GB, sm_%d%d, %d SMs)",
                          prop.name, prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0),
                          prop.major, prop.minor, prop.multiProcessorCount);
            stats.pass("cudaGetDeviceProperties", msg);
        } else {
            stats.fail("cudaGetDeviceProperties");
        }
    }
    if (cudaMemGetInfo) {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && total_b > 0) {
            std::snprintf(msg, sizeof(msg), "free=%.2f GB / total=%.2f GB",
                          free_b / (1024.0 * 1024.0 * 1024.0), total_b / (1024.0 * 1024.0 * 1024.0));
            stats.pass("cudaMemGetInfo", msg);
        } else {
            stats.fail("cudaMemGetInfo");
        }
    }

    /* cudaMalloc / cudaMemcpy / cudaMemset / cudaFree */
    {
        const size_t N = 1 << 20;
        const size_t bytes = N * sizeof(uint32_t);
        std::vector<uint32_t> h_src(N), h_dst(N, 0);
        std::iota(h_src.begin(), h_src.end(), 12345u);
        void* d_a = nullptr;
        void* d_b = nullptr;
        bool ok = cudaMalloc(&d_a, bytes) == cudaSuccess &&
                  cudaMalloc(&d_b, bytes) == cudaSuccess &&
                  cudaMemcpy(d_a, h_src.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(d_b, d_a, bytes, cudaMemcpyDeviceToDevice) == cudaSuccess &&
                  cudaMemcpy(h_dst.data(), d_b, bytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
                  h_src == h_dst;
        if (ok) stats.pass("cudaMalloc + Memcpy H2D/D2D/D2H");
        else stats.fail("cudaMalloc + Memcpy H2D/D2D/D2H");

        ok = cudaMemset(d_a, 0x5A, bytes) == cudaSuccess &&
             cudaMemcpy(h_dst.data(), d_a, bytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
             h_dst[0] == 0x5A5A5A5Au && h_dst[N - 1] == 0x5A5A5A5Au;
        if (ok) stats.pass("cudaMemset");
        else stats.fail("cudaMemset");

        if (cudaPointerGetAttributes) {
            cudaPointerAttributes_a770 attr{};
            if (cudaPointerGetAttributes(&attr, d_a) == cudaSuccess && attr.type == 2) {
                stats.pass("cudaPointerGetAttributes(device)");
            } else {
                std::snprintf(msg, sizeof(msg), "type=%d", attr.type);
                stats.fail("cudaPointerGetAttributes(device)", msg);
            }
        }
        cudaFree(d_a);
        cudaFree(d_b);
    }

    /* cudaMallocHost & cudaMallocManaged */
    {
        const size_t bytes = 1 << 20;
        void* h_pin = nullptr;
        if (cudaMallocHost && cudaMallocHost(&h_pin, bytes) == cudaSuccess && h_pin) {
            std::memset(h_pin, 0x3C, bytes);
            cudaFreeHost(h_pin);
            stats.pass("cudaMallocHost / cudaFreeHost");
        } else {
            stats.fail("cudaMallocHost / cudaFreeHost");
        }

        void* m_ptr = nullptr;
        if (cudaMallocManaged && cudaMallocManaged(&m_ptr, bytes, 1) == cudaSuccess && m_ptr) {
            std::memset(m_ptr, 0x7E, bytes);
            cudaFree(m_ptr);
            stats.pass("cudaMallocManaged / cudaFree");
        } else {
            stats.fail("cudaMallocManaged / cudaFree");
        }
    }

    /* Stream + Async Memcpy + Event Elapsed Time */
    {
        const size_t bytes = 16u << 20;
        void* d_buf = nullptr;
        void* h_src = nullptr;
        void* h_dst = nullptr;
        cudaStream_t stream = nullptr;
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        cudaMalloc(&d_buf, bytes);
        cudaMallocHost(&h_src, bytes);
        cudaMallocHost(&h_dst, bytes);
        std::memset(h_src, 0x2F, bytes);
        std::memset(h_dst, 0x00, bytes);
        cudaStreamCreate(&stream);
        cudaEventCreate(&ev0);
        cudaEventCreate(&ev1);

        cudaEventRecord(ev0, stream);
        cudaMemcpyAsync(d_buf, h_src, bytes, cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(h_dst, d_buf, bytes, cudaMemcpyDeviceToHost, stream);
        cudaEventRecord(ev1, stream);
        cudaEventSynchronize(ev1);
        cudaStreamSynchronize(stream);

        float ms = -1.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        bool match = std::memcmp(h_src, h_dst, bytes) == 0;
        std::snprintf(msg, sizeof(msg), "elapsed=%.3f ms match=%d", ms, int(match));
        if (match && ms >= 0.0f) stats.pass("Stream + MemcpyAsync + EventElapsedTime", msg);
        else stats.fail("Stream + MemcpyAsync + EventElapsedTime", msg);

        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
        cudaStreamDestroy(stream);
        cudaFreeHost(h_src);
        cudaFreeHost(h_dst);
        cudaFree(d_buf);
    }

    /* --- Bandwidth Benchmarks --- */
    std::printf("\n--- Bandwidth Microbenchmarks (A770 peak VRAM: 560 GB/s) ---\n");
    {
        const size_t bytes = 256u << 20; /* 256 MB */
        const int iters = 10;
        void *d_a = nullptr, *d_b = nullptr, *h_pin = nullptr;
        if (cudaMalloc(&d_a, bytes) == cudaSuccess &&
            cudaMalloc(&d_b, bytes) == cudaSuccess &&
            cudaMallocHost(&h_pin, bytes) == cudaSuccess) {
            std::memset(h_pin, 1, bytes);

            /* Warmup */
            cudaMemcpy(d_a, h_pin, bytes, cudaMemcpyHostToDevice);
            cudaMemcpy(d_b, d_a, bytes, cudaMemcpyDeviceToDevice);
            cudaMemcpy(h_pin, d_b, bytes, cudaMemcpyDeviceToHost);
            if (cudaDeviceSynchronize) cudaDeviceSynchronize();

            a770_test::Timer t;
            for (int i = 0; i < iters; ++i) cudaMemcpy(d_a, h_pin, bytes, cudaMemcpyHostToDevice);
            if (cudaDeviceSynchronize) cudaDeviceSynchronize();
            double h2d_gbps = (double(bytes) * iters) / (t.elapsed_sec() * 1e9);

            t.reset();
            for (int i = 0; i < iters; ++i) cudaMemcpy(h_pin, d_a, bytes, cudaMemcpyDeviceToHost);
            if (cudaDeviceSynchronize) cudaDeviceSynchronize();
            double d2h_gbps = (double(bytes) * iters) / (t.elapsed_sec() * 1e9);

            t.reset();
            for (int i = 0; i < iters; ++i) cudaMemcpy(d_b, d_a, bytes, cudaMemcpyDeviceToDevice);
            if (cudaDeviceSynchronize) cudaDeviceSynchronize();
            /* D2D read+write = 2x logical bytes for effective DRAM bandwidth */
            double d2d_gbps = (double(bytes) * iters) / (t.elapsed_sec() * 1e9);
            double d2d_rw_gbps = d2d_gbps * 2.0;

            std::printf("  H2D (pinned 256MB): %.2f GB/s\n", h2d_gbps);
            std::printf("  D2H (pinned 256MB): %.2f GB/s\n", d2h_gbps);
            std::printf("  D2D (VRAM   256MB): %.2f GB/s payload (%.2f GB/s R+W, %.1f%% of 560 GB/s peak)\n",
                        d2d_gbps, d2d_rw_gbps, 100.0 * d2d_rw_gbps / 560.0);
            stats.pass("Bandwidth benchmarks", "completed");
        } else {
            stats.skip("Bandwidth benchmarks", "256MB allocation failed");
        }
        if (h_pin) cudaFreeHost(h_pin);
        if (d_a) cudaFree(d_a);
        if (d_b) cudaFree(d_b);
    }

    /* --- Kernel Launch Latency Microbenchmark --- */
    if (cuModuleLoadData && cuModuleGetFunction && cuLaunchKernel) {
        CUmodule mod = nullptr;
        CUfunction fn = nullptr;
        if (cuModuleLoadData(&mod, kEmptyKernelPtx) == CUDA_SUCCESS &&
            cuModuleGetFunction(&fn, mod, "noop_kernel") == CUDA_SUCCESS) {
            CUdeviceptr dummy = 0;
            uint32_t n = 0;
            void* args[] = { &dummy, &n };
            /* Warmup */
            for (int i = 0; i < 50; ++i) {
                cuLaunchKernel(fn, 1, 1, 1, 32, 1, 1, 0, nullptr, args, nullptr);
            }
            if (cuCtxSynchronize) cuCtxSynchronize();

            const int NLAUNCH = 1000;
            a770_test::Timer t;
            for (int i = 0; i < NLAUNCH; ++i) {
                cuLaunchKernel(fn, 1, 1, 1, 32, 1, 1, 0, nullptr, args, nullptr);
            }
            double enqueue_us = t.elapsed_us() / NLAUNCH;
            if (cuCtxSynchronize) cuCtxSynchronize();
            double total_us = t.elapsed_us() / NLAUNCH;

            std::snprintf(msg, sizeof(msg), "enqueue=%.2f us/launch, total=%.2f us/launch", enqueue_us, total_us);
            stats.pass("Kernel launch latency", msg);
            if (cuModuleUnload) cuModuleUnload(mod);
        } else {
            stats.skip("Kernel launch latency", "noop PTX load failed");
        }
    }

    /* --- VMM (Virtual Memory Management) --- */
    if (cuMemGetAllocationGranularity && cuMemAddressReserve && cuMemCreate &&
        cuMemMap && cuMemSetAccess && cuMemUnmap && cuMemRelease && cuMemAddressFree) {
        CUmemAllocationProp prop{};
        prop.type = 1; /* CU_MEM_ALLOCATION_TYPE_PINNED */
        prop.location.type = 1; /* CU_MEM_LOCATION_TYPE_DEVICE */
        prop.location.id = dev;

        size_t gran = 0;
        CUresult r = cuMemGetAllocationGranularity(&gran, &prop, 0);
        if (r == CUDA_SUCCESS && gran > 0) {
            size_t sz = gran;
            CUdeviceptr va = 0;
            CUmemGenericAllocationHandle handle = 0;
            r = cuMemAddressReserve(&va, sz, 0, 0, 0);
            if (r == CUDA_SUCCESS) {
                r = cuMemCreate(&handle, sz, &prop, 0);
                if (r == CUDA_SUCCESS) {
                    r = cuMemMap(va, sz, 0, handle, 0);
                    CUmemAccessDesc desc{};
                    desc.location.type = 1;
                    desc.location.id = dev;
                    desc.flags = 3; /* READWRITE */
                    if (r == CUDA_SUCCESS) r = cuMemSetAccess(va, sz, &desc, 1);

                    bool io_ok = false;
                    if (r == CUDA_SUCCESS && cuMemcpyHtoD && cuMemcpyDtoH) {
                        std::vector<uint32_t> h_in(1024, 0xCAFEBABEu), h_out(1024, 0);
                        cuMemcpyHtoD(va, h_in.data(), h_in.size() * sizeof(uint32_t));
                        cuMemcpyDtoH(h_out.data(), va, h_out.size() * sizeof(uint32_t));
                        io_ok = (h_in == h_out);
                    }
                    std::snprintf(msg, sizeof(msg), "gran=%zu KB io_ok=%d", gran / 1024, int(io_ok));
                    if (r == CUDA_SUCCESS && io_ok) stats.pass("VMM reserve/create/map/RW/unmap", msg);
                    else stats.fail("VMM reserve/create/map/RW/unmap", msg);

                    cuMemUnmap(va, sz);
                    cuMemRelease(handle);
                } else {
                    stats.skip("VMM cuMemCreate", "returned error");
                }
                cuMemAddressFree(va, sz);
            } else {
                stats.skip("VMM cuMemAddressReserve", "returned error");
            }
        } else {
            stats.skip("VMM cuMemGetAllocationGranularity", "returned error");
        }
    } else {
        stats.skip("VMM", "symbols missing");
    }

    /* --- Memory Pool --- */
    if (cuMemPoolCreate && cuMemAllocFromPoolAsync && cuMemFreeAsync && cuMemPoolDestroy) {
        CUmemPoolProps props{};
        props.allocType = 1; /* PINNED */
        props.location.type = 1; /* DEVICE */
        props.location.id = dev;
        CUmemoryPool pool = nullptr;
        CUresult r = cuMemPoolCreate(&pool, &props);
        if (r == CUDA_SUCCESS && pool) {
            CUdeviceptr p = 0;
            uint64_t threshold = UINT64_MAX;
            if (cuMemPoolSetAttribute) cuMemPoolSetAttribute(pool, 4 /* RELEASE_THRESHOLD */, &threshold);
            r = cuMemAllocFromPoolAsync(&p, 4u << 20, pool, nullptr);
            if (r == CUDA_SUCCESS && p) {
                cuMemFreeAsync(p, nullptr);
                if (cuCtxSynchronize) cuCtxSynchronize();
                uint64_t reserved = 0;
                if (cuMemPoolGetAttribute) cuMemPoolGetAttribute(pool, 5 /* RESERVED_MEM_CURRENT */, &reserved);
                if (cuMemPoolTrimTo) cuMemPoolTrimTo(pool, 0);
                std::snprintf(msg, sizeof(msg), "reserved_before_trim=%llu B", (unsigned long long)reserved);
                stats.pass("cuMemPool create/alloc/free/trim", msg);
            } else {
                stats.fail("cuMemAllocFromPoolAsync");
            }
            cuMemPoolDestroy(pool);
        } else if (cuDeviceGetDefaultMemPool) {
            CUresult rd = cuDeviceGetDefaultMemPool(&pool, dev);
            if (rd == CUDA_SUCCESS && pool) stats.pass("cuDeviceGetDefaultMemPool", "(create unsupported)");
            else stats.skip("MemoryPool", "unsupported");
        } else {
            stats.skip("MemoryPool", "unsupported");
        }
    } else {
        stats.skip("MemoryPool", "symbols missing");
    }

    return stats.summary("test_driver_runtime");
}
