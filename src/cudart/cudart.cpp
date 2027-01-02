#include "cuda_a770/cuda_types.h"
#include "cuda_a770/target_sm_abi.h"

static_assert(sizeof(cudaLaunchAttribute_a770) == 72, "launch attr size");
static_assert(offsetof(cudaLaunchAttribute_a770, val) == 8, "launch attr val offset");
#include "cuda_a770/compute_cap.h"
#include "cuda_a770/a770_core_abi.h"
#include "cuda_a770/a770_log.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

/* =========================================================================
 * Driver API imports from nvcuda.dll
 * ========================================================================= */
extern "C" {

typedef struct CUDA_MEMCPY2D_rt {
    size_t srcXInBytes, srcY;
    int srcMemoryType;
    const void* srcHost;
    CUdeviceptr srcDevice;
    CUarray srcArray;
    size_t srcPitch;
    size_t dstXInBytes, dstY;
    int dstMemoryType;
    void* dstHost;
    CUdeviceptr dstDevice;
    CUarray dstArray;
    size_t dstPitch;
    size_t WidthInBytes, Height;
} CUDA_MEMCPY2D_rt;

typedef struct CUDA_MEMCPY3D_rt {
    size_t srcXInBytes, srcY, srcZ, srcLOD;
    int srcMemoryType;
    const void* srcHost;
    CUdeviceptr srcDevice;
    CUarray srcArray;
    void* reserved0;
    size_t srcPitch, srcHeight;
    size_t dstXInBytes, dstY, dstZ, dstLOD;
    int dstMemoryType;
    void* dstHost;
    CUdeviceptr dstDevice;
    CUarray dstArray;
    void* reserved1;
    size_t dstPitch, dstHeight;
    size_t WidthInBytes, Height, Depth;
} CUDA_MEMCPY3D_rt;

typedef void (*CUstreamCallback_rt)(CUstream, CUresult, void*);
typedef void (*CUhostFn_rt)(void*);
typedef void (*cudaStreamCallback_t)(cudaStream_t, cudaError_t, void*);
typedef void (*cudaHostFn_t)(void*);
typedef size_t (*cudaOccupancyB2DSize)(int);

struct cudaChannelFormatDesc_a770 {
    int x, y, z, w;
    int f;
};

struct cudaIpcMemHandle_a770 {
    char reserved[64];
};

struct cudaIpcEventHandle_a770 {
    char reserved[64];
};

/* Imported from nvcuda.dll */
CUresult cuInit(unsigned int Flags);
CUresult cuDriverGetVersion(int* driverVersion);
CUresult cuGetErrorString(CUresult error, const char** pStr);
CUresult cuGetErrorName(CUresult error, const char** pStr);
CUresult cuDeviceGetCount(int* count);
CUresult cuDeviceGetName(char* name, int len, CUdevice dev);
CUresult cuDeviceGetUuid_v2(CUuuid* uuid, CUdevice dev);
CUresult cuDeviceGetLuid(char* luid, unsigned int* deviceNodeMask, CUdevice dev);
CUresult cuDeviceTotalMem_v2(size_t* bytes, CUdevice dev);
CUresult cuDeviceGetAttribute(int* pi, int attrib, CUdevice dev);
CUresult cuDeviceGetPCIBusId(char* pciBusId, int len, CUdevice dev);
CUresult cuDeviceGetByPCIBusId(CUdevice* dev, const char* pciBusId);
CUresult cuDeviceCanAccessPeer(int* canAccessPeer, CUdevice dev, CUdevice peerDev);
CUresult cuDeviceGetP2PAttribute(int* value, int attrib, CUdevice srcDevice, CUdevice dstDevice);
CUresult cuDeviceGetDefaultMemPool(CUmemoryPool* pool_out, CUdevice dev);
CUresult cuDeviceGetMemPool(CUmemoryPool* pool_out, CUdevice dev);
CUresult cuDeviceSetMemPool(CUdevice dev, CUmemoryPool pool);
CUresult cuDevicePrimaryCtxRetain(CUcontext* pctx, CUdevice dev);
CUresult cuDevicePrimaryCtxReset_v2(CUdevice dev);
CUresult cuDevicePrimaryCtxGetState(CUdevice dev, unsigned int* flags, int* active);
CUresult cuDevicePrimaryCtxSetFlags_v2(CUdevice dev, unsigned int flags);
CUresult cuCtxSetCurrent(CUcontext ctx);
CUresult cuCtxGetCurrent(CUcontext* pctx);
CUresult cuCtxGetDevice(CUdevice* device);
CUresult cuCtxGetLimit(size_t* pvalue, int limit);
CUresult cuCtxSetLimit(int limit, size_t value);
CUresult cuCtxGetCacheConfig(int* pconfig);
CUresult cuCtxSetCacheConfig(int config);
CUresult cuCtxGetSharedMemConfig(int* pConfig);
CUresult cuCtxSetSharedMemConfig(int config);
CUresult cuCtxGetStreamPriorityRange(int* leastPriority, int* greatestPriority);
CUresult cuCtxSynchronize(void);
CUresult cuCtxEnablePeerAccess(CUcontext peerContext, unsigned int Flags);
CUresult cuCtxDisablePeerAccess(CUcontext peerContext);
CUresult cuMemAlloc_v2(CUdeviceptr* dptr, size_t bytesize);
CUresult cuMemAllocPitch_v2(CUdeviceptr* dptr, size_t* pPitch, size_t WidthInBytes, size_t Height, unsigned int ElementSizeBytes);
CUresult cuMemFree_v2(CUdeviceptr dptr);
CUresult cuMemAllocHost_v2(void** pp, size_t bytesize);
CUresult cuMemHostAlloc(void** pp, size_t bytesize, unsigned int Flags);
CUresult cuMemFreeHost(void* p);
CUresult cuMemAllocManaged(CUdeviceptr* dptr, size_t bytesize, unsigned int flags);
CUresult cuMemHostGetDevicePointer_v2(CUdeviceptr* pdptr, void* p, unsigned int Flags);
CUresult cuMemHostGetFlags(unsigned int* pFlags, void* p);
CUresult cuMemHostRegister_v2(void* p, size_t bytesize, unsigned int Flags);
CUresult cuMemHostUnregister(void* p);
CUresult cuMemGetInfo_v2(size_t* free, size_t* total);
CUresult cuPointerGetAttribute(void* data, int attribute, CUdeviceptr ptr);
CUresult cuMemPrefetchAsync(CUdeviceptr devPtr, size_t count, CUdevice dstDevice, CUstream hStream);
CUresult cuMemAdvise(CUdeviceptr devPtr, size_t count, int advice, CUdevice device);
CUresult cuMemAllocAsync(CUdeviceptr* dptr, size_t bytesize, CUstream hStream);
CUresult cuMemFreeAsync(CUdeviceptr dptr, CUstream hStream);
CUresult cuMemAllocFromPoolAsync(CUdeviceptr* dptr, size_t bytesize, CUmemoryPool pool, CUstream hStream);
CUresult cuMemPoolCreate(CUmemoryPool* pool, const CUmemPoolProps* poolProps);
CUresult cuMemPoolDestroy(CUmemoryPool pool);
CUresult cuMemPoolTrimTo(CUmemoryPool pool, size_t minBytesToKeep);
CUresult cuMemPoolSetAttribute(CUmemoryPool pool, int attr, void* value);
CUresult cuMemPoolGetAttribute(CUmemoryPool pool, int attr, void* value);
CUresult cuMemPoolSetAccess(CUmemoryPool pool, const CUmemAccessDesc* map, size_t count);
CUresult cuMemPoolGetAccess(int* flags, CUmemoryPool memPool, CUmemLocation* location);
CUresult cuMemcpy(CUdeviceptr dst, CUdeviceptr src, size_t ByteCount);
CUresult cuMemcpyAsync(CUdeviceptr dst, CUdeviceptr src, size_t ByteCount, CUstream hStream);
CUresult cuMemcpyHtoD_v2(CUdeviceptr dstDevice, const void* srcHost, size_t ByteCount);
CUresult cuMemcpyHtoDAsync_v2(CUdeviceptr dstDevice, const void* srcHost, size_t ByteCount, CUstream hStream);
CUresult cuMemcpyDtoH_v2(void* dstHost, CUdeviceptr srcDevice, size_t ByteCount);
CUresult cuMemcpyDtoHAsync_v2(void* dstHost, CUdeviceptr srcDevice, size_t ByteCount, CUstream hStream);
CUresult cuMemcpyDtoD_v2(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount);
CUresult cuMemcpyDtoDAsync_v2(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount, CUstream hStream);
CUresult cuMemcpy2D_v2(const CUDA_MEMCPY2D_rt* pCopy);
CUresult cuMemcpy2DAsync_v2(const CUDA_MEMCPY2D_rt* pCopy, CUstream hStream);
CUresult cuMemcpy3D_v2(const CUDA_MEMCPY3D_rt* pCopy);
CUresult cuMemcpy3DAsync_v2(const CUDA_MEMCPY3D_rt* pCopy, CUstream hStream);
CUresult cuMemsetD8_v2(CUdeviceptr dstDevice, unsigned char uc, size_t N);
CUresult cuMemsetD8Async(CUdeviceptr dstDevice, unsigned char uc, size_t N, CUstream hStream);
CUresult cuMemsetD2D8_v2(CUdeviceptr dstDevice, size_t dstPitch, unsigned char uc, size_t Width, size_t Height);
CUresult cuMemsetD2D8Async(CUdeviceptr dstDevice, size_t dstPitch, unsigned char uc, size_t Width, size_t Height, CUstream hStream);
CUresult cuModuleLoadFatBinary(CUmodule* module, const void* fatCubin);
CUresult cuModuleUnload(CUmodule hmod);
CUresult cuModuleGetFunction(CUfunction* hfunc, CUmodule hmod, const char* name);
CUresult cuModuleGetGlobal_v2(CUdeviceptr* dptr, size_t* bytes, CUmodule hmod, const char* name);
CUresult cuFuncGetAttribute(int* pi, int attrib, CUfunction hfunc);
CUresult cuFuncSetAttribute(CUfunction hfunc, int attrib, int value);
CUresult cuFuncSetCacheConfig(CUfunction hfunc, int config);
CUresult cuFuncSetSharedMemConfig(CUfunction hfunc, int config);
CUresult cuLaunchKernel(CUfunction f, unsigned int gx, unsigned int gy, unsigned int gz, unsigned int bx, unsigned int by, unsigned int bz, unsigned int smem, CUstream hStream, void** kernelParams, void** extra);
CUresult cuLaunchCooperativeKernel(CUfunction f, unsigned int gx, unsigned int gy, unsigned int gz, unsigned int bx, unsigned int by, unsigned int bz, unsigned int smem, CUstream hStream, void** kernelParams);
CUresult cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(int* numBlocks, CUfunction func, int blockSize, size_t dynamicSMemSize, unsigned int flags);
CUresult cuOccupancyMaxPotentialBlockSizeWithFlags(int* minGridSize, int* blockSize, CUfunction func, cudaOccupancyB2DSize blockSizeToDynamicSMemSize, size_t dynamicSMemSize, int blockSizeLimit, unsigned int flags);
CUresult cuStreamCreateWithPriority(CUstream* phStream, unsigned int flags, int priority);
CUresult cuStreamDestroy_v2(CUstream hStream);
CUresult cuStreamSynchronize(CUstream hStream);
CUresult cuStreamQuery(CUstream hStream);
CUresult cuStreamWaitEvent(CUstream hStream, CUevent hEvent, unsigned int Flags);
CUresult cuStreamGetFlags(CUstream hStream, unsigned int* flags);
CUresult cuStreamGetPriority(CUstream hStream, int* priority);
CUresult cuStreamAddCallback(CUstream hStream, CUstreamCallback_rt callback, void* userData, unsigned int flags);
CUresult cuLaunchHostFunc(CUstream hStream, CUhostFn_rt fn, void* userData);
CUresult cuStreamBeginCapture_v2(CUstream hStream, int mode);
CUresult cuStreamEndCapture(CUstream hStream, CUgraph* phGraph);
CUresult cuStreamIsCapturing(CUstream hStream, int* captureStatus);
CUresult cuStreamGetCaptureInfo_v2(CUstream hStream, int* captureStatus_out, uint64_t* id_out, CUgraph* graph_out, const CUgraphNode** dependencies_out, size_t* numDependencies_out);
CUresult cuGraphCreate(CUgraph* phGraph, unsigned int flags);
CUresult cuGraphDestroy(CUgraph hGraph);
CUresult cuGraphInstantiate(CUgraphExec* phGraphExec, CUgraph hGraph, CUgraphNode* phErrorNode, char* logBuffer, size_t bufferSize);
CUresult cuGraphInstantiateWithFlags(CUgraphExec* phGraphExec, CUgraph hGraph, unsigned long long flags);
CUresult cuGraphLaunch(CUgraphExec hGraphExec, CUstream hStream);
CUresult cuGraphExecDestroy(CUgraphExec hGraphExec);
CUresult cuGraphExecUpdate_v2(CUgraphExec hGraphExec, CUgraph hGraph, void* resultInfo);
CUresult cuGraphGetNodes(CUgraph hGraph, CUgraphNode* nodes, size_t* numNodes);
CUresult cuGraphNodeGetType(CUgraphNode hNode, int* type);
CUresult cuEventCreate(CUevent* phEvent, unsigned int Flags);
CUresult cuEventDestroy_v2(CUevent hEvent);
CUresult cuEventRecord(CUevent hEvent, CUstream hStream);
CUresult cuEventRecordWithFlags(CUevent hEvent, CUstream hStream, unsigned int flags);
CUresult cuEventQuery(CUevent hEvent);
CUresult cuEventSynchronize(CUevent hEvent);
CUresult cuEventElapsedTime(float* pMilliseconds, CUevent hStart, CUevent hEnd);
CUresult cuGetProcAddress(const char* symbol, void** pfn, int cudaVersion, uint64_t flags);
CUresult cuGetProcAddress_v2(const char* symbol, void** pfn, int cudaVersion, uint64_t flags, int* symbolStatus);

} /* extern "C" */

/* =========================================================================
 * Internal Runtime State (thread-safe)
 * ========================================================================= */
namespace {

thread_local cudaError_t tl_last_error = cudaSuccess;

inline cudaError_t set_err(cudaError_t e) {
    if (e != cudaSuccess) tl_last_error = e;
    return e;
}

inline cudaError_t map_cu(CUresult r) {
    if (r == CUDA_SUCCESS) return cudaSuccess;
    return set_err(static_cast<cudaError_t>(r));
}

inline int current_dev() {
    CUdevice d = 0;
    cuCtxGetDevice(&d);
    return d;
}

inline cudaError_t ensure_rt_init() {
    CUresult r = cuInit(0);
    if (r != CUDA_SUCCESS) return map_cu(r);
    CUcontext cur = nullptr;
    cuCtxGetCurrent(&cur);
    if (!cur) {
        int dev = a770_get_current_device();
        if (dev < 0) dev = 0;
        CUcontext pctx = nullptr;
        if (cuDevicePrimaryCtxRetain(&pctx, dev) == CUDA_SUCCESS && pctx) {
            cuCtxSetCurrent(pctx);
        }
    }
    return cudaSuccess;
}

/* Thread-local <<<grid, block, shared, stream>>> call configuration stack */
struct CallConfig {
    dim3_a770 gridDim{1, 1, 1};
    dim3_a770 blockDim{1, 1, 1};
    size_t sharedMem = 0;
    cudaStream_t stream = nullptr;
};
thread_local std::vector<CallConfig> tl_call_stack;

/* Fatbin registration & lazy loading */
struct FatbinEntry {
    const void* raw_cubin = nullptr;
    std::unordered_map<int, CUmodule> modules;
    std::unordered_map<const void*, std::string> fun_names;
    std::unordered_map<const void*, std::string> var_names;
    std::unordered_map<const void*, size_t> var_sizes;
};

std::mutex g_fatbin_mtx;
std::unordered_map<const void*, std::pair<FatbinEntry*, std::string>> g_fun_registry;
std::unordered_map<const void*, std::pair<FatbinEntry*, std::string>> g_var_registry;
std::unordered_map<const void*, std::unordered_map<int, CUfunction>> g_resolved_funcs;
std::unordered_map<const void*, std::unordered_map<int, std::pair<CUdeviceptr, size_t>>> g_resolved_vars;
std::atomic<bool> g_process_detaching{false};

CUmodule load_fatbin_for_device_locked(FatbinEntry* entry, int dev) {
    if (!entry || !entry->raw_cubin) return nullptr;
    auto it = entry->modules.find(dev);
    if (it != entry->modules.end()) return it->second;

    CUcontext pctx = nullptr;
    if (cuDevicePrimaryCtxRetain(&pctx, dev) == CUDA_SUCCESS && pctx) {
        cuCtxSetCurrent(pctx);
    }

    CUmodule mod = nullptr;
    CUresult r = cuModuleLoadFatBinary(&mod, entry->raw_cubin);
    if (r != CUDA_SUCCESS || !mod) {
        A770_WARN("cudaRT lazy cuModuleLoadFatBinary failed (dev=%d, rc=%d)", dev, r);
        return nullptr;
    }
    entry->modules[dev] = mod;
    return mod;
}

cudaError_t resolve_function(const void* hostFun, CUfunction* out_fn) {
    if (!hostFun || !out_fn) return set_err(cudaErrorInvalidValue);
    ensure_rt_init();
    int dev = current_dev();

    std::lock_guard<std::mutex> lk(g_fatbin_mtx);
    auto rit = g_resolved_funcs.find(hostFun);
    if (rit != g_resolved_funcs.end()) {
        auto dit = rit->second.find(dev);
        if (dit != rit->second.end() && dit->second) {
            *out_fn = dit->second;
            return cudaSuccess;
        }
    }

    auto fit = g_fun_registry.find(hostFun);
    if (fit == g_fun_registry.end()) {
        A770_TRACE("resolve_function: hostFun=%p not registered", hostFun);
        return set_err(cudaErrorInvalidDeviceFunction);
    }
    FatbinEntry* entry = fit->second.first;
    const std::string& kname = fit->second.second;
    CUmodule mod = load_fatbin_for_device_locked(entry, dev);
    if (!mod) return set_err(cudaErrorNoKernelImageForDevice);

    CUfunction fn = nullptr;
    CUresult r = cuModuleGetFunction(&fn, mod, kname.c_str());
    if (r != CUDA_SUCCESS || !fn) {
        A770_WARN("resolve_function: kernel '%s' not found in module (rc=%d)", kname.c_str(), r);
        return set_err(cudaErrorInvalidDeviceFunction);
    }
    g_resolved_funcs[hostFun][dev] = fn;
    *out_fn = fn;
    return cudaSuccess;
}

cudaError_t resolve_symbol(const void* hostVar, CUdeviceptr* out_ptr, size_t* out_size) {
    if (!hostVar) return set_err(cudaErrorInvalidValue);
    ensure_rt_init();
    int dev = current_dev();

    std::lock_guard<std::mutex> lk(g_fatbin_mtx);
    auto rit = g_resolved_vars.find(hostVar);
    if (rit != g_resolved_vars.end()) {
        auto dit = rit->second.find(dev);
        if (dit != rit->second.end()) {
            if (out_ptr) *out_ptr = dit->second.first;
            if (out_size) *out_size = dit->second.second;
            return cudaSuccess;
        }
    }

    auto vit = g_var_registry.find(hostVar);
    if (vit == g_var_registry.end()) {
        return set_err(cudaErrorInvalidValue);
    }
    FatbinEntry* entry = vit->second.first;
    const std::string& vname = vit->second.second;
    CUmodule mod = load_fatbin_for_device_locked(entry, dev);
    if (!mod) return set_err(cudaErrorNoKernelImageForDevice);

    CUdeviceptr dptr = 0;
    size_t bytes = 0;
    CUresult r = cuModuleGetGlobal_v2(&dptr, &bytes, mod, vname.c_str());
    if (r != CUDA_SUCCESS) {
        return set_err(cudaErrorNotFound);
    }
    if (bytes == 0) {
        auto sit = entry->var_sizes.find(hostVar);
        if (sit != entry->var_sizes.end()) bytes = sit->second;
    }
    g_resolved_vars[hostVar][dev] = {dptr, bytes};
    if (out_ptr) *out_ptr = dptr;
    if (out_size) *out_size = bytes;
    return cudaSuccess;
}

/* Callback trampoline for cudaStreamAddCallback */
struct StreamCbCtx {
    cudaStreamCallback_t fn;
    void* userData;
};
void stream_cb_trampoline(CUstream s, CUresult status, void* ctx) {
    auto* c = static_cast<StreamCbCtx*>(ctx);
    if (c && c->fn) {
        c->fn(s, static_cast<cudaError_t>(status), c->userData);
    }
    delete c;
}

} /* anonymous namespace */

/* =========================================================================
 * Exported CUDA Runtime API Functions
 * ========================================================================= */
extern "C" {

/* ---- Error & Version ---- */
thread_local uint64_t tl_trap_consumed_epoch[64] = {};

static int trap_current_dev_index() {
    int d = current_dev();
    return (d >= 0 && d < 64) ? d : 0;
}

static cudaError_t query_sticky_trap_error(bool consume) {
    int d = trap_current_dev_index();
    uint64_t ep = 0;
    int tr = a770_get_trap_status(d, &ep);
    if (tr == 0) return cudaSuccess;
    if (tl_trap_consumed_epoch[d] == ep) return cudaSuccess;
    if (consume) tl_trap_consumed_epoch[d] = ep;
    return cudaErrorAssert;
}

cudaError_t cudaGetLastError(void) {
    cudaError_t e = tl_last_error;
    tl_last_error = cudaSuccess;
    if (e != cudaSuccess) return e;
    return query_sticky_trap_error(true);
}

cudaError_t cudaPeekAtLastError(void) {
    if (tl_last_error != cudaSuccess) return tl_last_error;
    return query_sticky_trap_error(false);
}

const char* cudaGetErrorString(cudaError_t error) {
    if (error == cudaErrorAssert) return "device-side assert triggered";
    const char* s = nullptr;
    if (cuGetErrorString(static_cast<CUresult>(error), &s) == CUDA_SUCCESS && s) return s;
    switch (error) {
    case cudaErrorInvalidDeviceFunction: return "invalid device function";
    case cudaErrorInvalidMemcpyDirection: return "invalid copy direction for memcpy";
    default: return "unknown error";
    }
}

const char* cudaGetErrorName(cudaError_t error) {
    if (error == cudaErrorAssert) return "cudaErrorAssert";
    const char* s = nullptr;
    if (cuGetErrorName(static_cast<CUresult>(error), &s) == CUDA_SUCCESS && s) return s;
    switch (error) {
    case cudaErrorInvalidDeviceFunction: return "cudaErrorInvalidDeviceFunction";
    case cudaErrorInvalidMemcpyDirection: return "cudaErrorInvalidMemcpyDirection";
    default: return "cudaErrorUnknown";
    }
}

cudaError_t cudaDriverGetVersion(int* driverVersion) {
    if (!driverVersion) return set_err(cudaErrorInvalidValue);
    int v = CUDA_A770_DRIVER_VERSION;
    if (cuDriverGetVersion(&v) == CUDA_SUCCESS && v > 0) {
        *driverVersion = v;
    } else {
        *driverVersion = CUDA_A770_DRIVER_VERSION;
    }
    return cudaSuccess;
}

cudaError_t cudaRuntimeGetVersion(int* runtimeVersion) {
    if (!runtimeVersion) return set_err(cudaErrorInvalidValue);
    *runtimeVersion = CUDA_A770_RUNTIME_VERSION;
    return cudaSuccess;
}

/* ---- Device Management ---- */
cudaError_t cudaGetDeviceCount(int* count) {
    if (!count) return set_err(cudaErrorInvalidValue);
    CUresult r = cuInit(0);
    if (r != CUDA_SUCCESS) {
        *count = 0;
        return map_cu(r);
    }
    return map_cu(cuDeviceGetCount(count));
}

cudaError_t cudaGetDevice(int* device) {
    if (!device) return set_err(cudaErrorInvalidValue);
    cudaError_t e = ensure_rt_init();
    if (e != cudaSuccess) return e;
    *device = current_dev();
    return cudaSuccess;
}

cudaError_t cudaSetDevice(int device) {
    CUresult r = cuInit(0);
    if (r != CUDA_SUCCESS) return map_cu(r);
    int count = 0;
    cuDeviceGetCount(&count);
    if (device < 0 || device >= count) return set_err(cudaErrorInvalidDevice);
    CUcontext pctx = nullptr;
    r = cuDevicePrimaryCtxRetain(&pctx, device);
    if (r != CUDA_SUCCESS) return map_cu(r);
    cuCtxSetCurrent(pctx);
    a770_set_current_device(device);
    return cudaSuccess;
}

cudaError_t cudaInitDevice(int device, unsigned int deviceFlags, unsigned int flags) {
    (void)flags;
    cudaError_t e = cudaSetDevice(device);
    if (e != cudaSuccess) return e;
    return map_cu(cuDevicePrimaryCtxSetFlags_v2(device, deviceFlags));
}

cudaError_t cudaSetDeviceFlags(unsigned int flags) {
    ensure_rt_init();
    return map_cu(cuDevicePrimaryCtxSetFlags_v2(current_dev(), flags));
}

cudaError_t cudaGetDeviceFlags(unsigned int* flags) {
    if (!flags) return set_err(cudaErrorInvalidValue);
    ensure_rt_init();
    int active = 0;
    return map_cu(cuDevicePrimaryCtxGetState(current_dev(), flags, &active));
}

cudaError_t cudaGetDeviceProperties_v2(cudaDeviceProp_a770* prop, int device) {
    if (!prop) return set_err(cudaErrorInvalidValue);
    CUresult r = cuInit(0);
    if (r != CUDA_SUCCESS) return map_cu(r);
    int count = 0;
    cuDeviceGetCount(&count);
    if (device < 0 || device >= count) return set_err(cudaErrorInvalidDevice);

    std::memset(prop, 0, sizeof(*prop));
    a770_device_info_t info{};
    a770_get_device_info(device, &info);

    const char* chosen = (info.spoof_name[0] != '\0') ? info.spoof_name : info.name;
    std::strncpy(prop->name, chosen, sizeof(prop->name) - 1);
    std::memcpy(prop->uuid.bytes, info.uuid, 16);
    std::memcpy(prop->luid, info.uuid, 8);
    prop->luidDeviceNodeMask = 1u << (device & 31);

    prop->totalGlobalMem = static_cast<size_t>(info.total_mem_bytes);
    prop->sharedMemPerBlock = info.local_mem_size;
    prop->regsPerBlock = 65536;
    prop->warpSize = 32;
    prop->memPitch = 2147483647;
    prop->maxThreadsPerBlock = 1024;
    prop->maxThreadsDim[0] = 1024;
    prop->maxThreadsDim[1] = 1024;
    prop->maxThreadsDim[2] = 64;
    prop->maxGridSize[0] = 2147483647;
    prop->maxGridSize[1] = 65535;
    prop->maxGridSize[2] = 65535;
    prop->clockRate = static_cast<int>((info.core_clock_mhz ? info.core_clock_mhz : 2100) * 1000u);
    prop->totalConstMem = 65536;
    const auto cc = a770::effective_compute_cap();
    prop->major = cc.first;
    prop->minor = cc.second;
    prop->textureAlignment = 512;
    prop->texturePitchAlignment = 32;
    prop->deviceOverlap = 1;
    prop->multiProcessorCount = info.xe_cores ? static_cast<int>(info.xe_cores) : 32;
    prop->kernelExecTimeoutEnabled = 0;
    prop->integrated = 0;
    prop->canMapHostMemory = 1;
    prop->computeMode = 0;
    prop->maxTexture1D = 131072;
    prop->maxTexture1DMipmap = 32768;
    prop->maxTexture1DLinear = 268435456;
    prop->maxTexture2D[0] = 131072; prop->maxTexture2D[1] = 65536;
    prop->maxTexture2DMipmap[0] = 32768; prop->maxTexture2DMipmap[1] = 32768;
    prop->maxTexture2DLinear[0] = 131072; prop->maxTexture2DLinear[1] = 65000; prop->maxTexture2DLinear[2] = 2097120;
    prop->maxTexture2DGather[0] = 32768; prop->maxTexture2DGather[1] = 32768;
    prop->maxTexture3D[0] = 16384; prop->maxTexture3D[1] = 16384; prop->maxTexture3D[2] = 16384;
    prop->maxTexture3DAlt[0] = 8192; prop->maxTexture3DAlt[1] = 8192; prop->maxTexture3DAlt[2] = 32768;
    prop->maxTextureCubemap = 32768;
    prop->maxTexture1DLayered[0] = 32768; prop->maxTexture1DLayered[1] = 2048;
    prop->maxTexture2DLayered[0] = 32768; prop->maxTexture2DLayered[1] = 32768; prop->maxTexture2DLayered[2] = 2048;
    prop->maxTextureCubemapLayered[0] = 32768; prop->maxTextureCubemapLayered[1] = 2046;
    prop->maxSurface1D = 32768;
    prop->maxSurface2D[0] = 131072; prop->maxSurface2D[1] = 65536;
    prop->maxSurface3D[0] = 16384; prop->maxSurface3D[1] = 16384; prop->maxSurface3D[2] = 16384;
    prop->maxSurface1DLayered[0] = 32768; prop->maxSurface1DLayered[1] = 2048;
    prop->maxSurface2DLayered[0] = 32768; prop->maxSurface2DLayered[1] = 32768; prop->maxSurface2DLayered[2] = 2048;
    prop->maxSurfaceCubemap = 32768;
    prop->maxSurfaceCubemapLayered[0] = 32768; prop->maxSurfaceCubemapLayered[1] = 2046;
    prop->surfaceAlignment = 512;
    prop->concurrentKernels = 1;
    prop->ECCEnabled = 0;
    prop->pciBusID = static_cast<int>(info.pci_bus);
    prop->pciDeviceID = static_cast<int>(info.pci_device);
    prop->pciDomainID = static_cast<int>(info.pci_domain);
    prop->tccDriver = 0;
    prop->asyncEngineCount = 2;
    prop->unifiedAddressing = 1;
    prop->memoryClockRate = 8750000;
    prop->memoryBusWidth = 256;
    prop->l2CacheSize = info.l2_cache_size ? static_cast<int>(info.l2_cache_size) : (16 * 1024 * 1024);
    prop->persistingL2CacheMaxSize = 0;
    prop->maxThreadsPerMultiProcessor = 1536;
    prop->streamPrioritiesSupported = 1;
    prop->globalL1CacheSupported = 1;
    prop->localL1CacheSupported = 1;
    prop->sharedMemPerMultiprocessor = 131072;
    prop->regsPerMultiprocessor = 65536;
    prop->managedMemory = 1;
    prop->isMultiGpuBoard = 0;
    prop->multiGpuBoardGroupID = 0;
    prop->hostNativeAtomicSupported = 1;
    prop->singleToDoublePrecisionPerfRatio = 32;
    prop->pageableMemoryAccess = 1;
    prop->concurrentManagedAccess = 1;
    prop->computePreemptionSupported = 1;
    prop->canUseHostPointerForRegisteredMem = 1;
    prop->cooperativeLaunch = 1;
    prop->cooperativeMultiDeviceLaunch = 0;
    prop->sharedMemPerBlockOptin = info.local_mem_size;
    prop->pageableMemoryAccessUsesHostPageTables = 0;
    prop->directManagedMemAccessFromHost = 1;
    prop->maxBlocksPerMultiProcessor = 16;
    prop->accessPolicyMaxWindowSize = 0;
    prop->reservedSharedMemPerBlock = 0;
    prop->hostRegisterSupported = 1;
    prop->sparseCudaArraySupported = 0;
    prop->hostRegisterReadOnlySupported = 1;
    prop->timelineSemaphoreInteropSupported = 0;
    prop->memoryPoolsSupported = 1;
    prop->gpuDirectRDMASupported = 0;
    prop->unifiedFunctionPointers = 1;
    return cudaSuccess;
}

cudaError_t cudaGetDeviceProperties(cudaDeviceProp_a770* prop, int device) {
    return cudaGetDeviceProperties_v2(prop, device);
}

cudaError_t cudaDeviceGetAttribute(int* value, int attr, int device) {
    if (!value) return set_err(cudaErrorInvalidValue);
    cudaError_t e = ensure_rt_init();
    if (e != cudaSuccess) return e;
    return map_cu(cuDeviceGetAttribute(value, attr, device));
}

cudaError_t cudaDeviceSynchronize(void) {
    ensure_rt_init();
    CUresult r = cuCtxSynchronize();
    if (r == static_cast<CUresult>(CUDA_ERROR_ASSERT)) return cudaErrorAssert;
    return map_cu(r);
}

cudaError_t cudaThreadSynchronize(void) {
    return cudaDeviceSynchronize();
}

cudaError_t cudaDeviceReset(void) {
    ensure_rt_init();
    cudaError_t e = map_cu(cuDevicePrimaryCtxReset_v2(current_dev()));
    if (e == cudaSuccess) {
        tl_last_error = cudaSuccess;
        int d = trap_current_dev_index();
        tl_trap_consumed_epoch[d] = 0;
    }
    return e;
}

cudaError_t cudaThreadExit(void) {
    return cudaDeviceReset();
}

cudaError_t cudaDeviceCanAccessPeer(int* canAccessPeer, int device, int peerDevice) {
    ensure_rt_init();
    return map_cu(cuDeviceCanAccessPeer(canAccessPeer, device, peerDevice));
}

cudaError_t cudaDeviceEnablePeerAccess(int peerDevice, unsigned int flags) {
    (void)peerDevice; (void)flags;
    return cudaSuccess;
}

cudaError_t cudaDeviceDisablePeerAccess(int peerDevice) {
    (void)peerDevice;
    return cudaSuccess;
}

cudaError_t cudaDeviceGetP2PAttribute(int* value, int attr, int srcDevice, int dstDevice) {
    ensure_rt_init();
    return map_cu(cuDeviceGetP2PAttribute(value, attr, srcDevice, dstDevice));
}

cudaError_t cudaDeviceGetPCIBusId(char* pciBusId, int len, int device) {
    ensure_rt_init();
    return map_cu(cuDeviceGetPCIBusId(pciBusId, len, device));
}

cudaError_t cudaDeviceGetByPCIBusId(int* device, const char* pciBusId) {
    ensure_rt_init();
    return map_cu(cuDeviceGetByPCIBusId(device, pciBusId));
}

cudaError_t cudaChooseDevice(int* device, const cudaDeviceProp_a770* prop) {
    (void)prop;
    if (!device) return set_err(cudaErrorInvalidValue);
    ensure_rt_init();
    *device = 0;
    return cudaSuccess;
}

cudaError_t cudaSetValidDevices(int* device_arr, int len) {
    (void)device_arr; (void)len;
    return cudaSuccess;
}

cudaError_t cudaDeviceGetStreamPriorityRange(int* leastPriority, int* greatestPriority) {
    return map_cu(cuCtxGetStreamPriorityRange(leastPriority, greatestPriority));
}

cudaError_t cudaDeviceGetLimit(size_t* pValue, int limit) {
    return map_cu(cuCtxGetLimit(pValue, limit));
}

cudaError_t cudaDeviceSetLimit(int limit, size_t value) {
    return map_cu(cuCtxSetLimit(limit, value));
}

cudaError_t cudaDeviceSetCacheConfig(int cacheConfig) {
    return map_cu(cuCtxSetCacheConfig(cacheConfig));
}

cudaError_t cudaDeviceGetCacheConfig(int* pCacheConfig) {
    return map_cu(cuCtxGetCacheConfig(pCacheConfig));
}

cudaError_t cudaDeviceGetSharedMemConfig(int* pConfig) {
    return map_cu(cuCtxGetSharedMemConfig(pConfig));
}

cudaError_t cudaDeviceSetSharedMemConfig(int config) {
    return map_cu(cuCtxSetSharedMemConfig(config));
}

cudaError_t cudaDeviceGetDefaultMemPool(cudaMemPool_t* memPool, int device) {
    ensure_rt_init();
    return map_cu(cuDeviceGetDefaultMemPool(memPool, device));
}

cudaError_t cudaDeviceGetMemPool(cudaMemPool_t* memPool, int device) {
    ensure_rt_init();
    return map_cu(cuDeviceGetMemPool(memPool, device));
}

cudaError_t cudaDeviceSetMemPool(int device, cudaMemPool_t memPool) {
    ensure_rt_init();
    return map_cu(cuDeviceSetMemPool(device, memPool));
}

/* ---- Memory Management ---- */
cudaError_t cudaMalloc(void** devPtr, size_t size) {
    if (!devPtr) return set_err(cudaErrorInvalidValue);
    cudaError_t e = ensure_rt_init();
    if (e != cudaSuccess) return e;
    CUdeviceptr dp = 0;
    CUresult r = cuMemAlloc_v2(&dp, size);
    if (r == CUDA_SUCCESS) *devPtr = reinterpret_cast<void*>(dp);
    return map_cu(r);
}

cudaError_t cudaMallocPitch(void** devPtr, size_t* pitch, size_t width, size_t height) {
    if (!devPtr || !pitch) return set_err(cudaErrorInvalidValue);
    cudaError_t e = ensure_rt_init();
    if (e != cudaSuccess) return e;
    CUdeviceptr dp = 0;
    CUresult r = cuMemAllocPitch_v2(&dp, pitch, width, height, 16);
    if (r == CUDA_SUCCESS) *devPtr = reinterpret_cast<void*>(dp);
    return map_cu(r);
}

cudaError_t cudaMalloc3D(cudaPitchedPtr_a770* pitchedDevPtr, cudaExtent_a770 extent) {
    if (!pitchedDevPtr) return set_err(cudaErrorInvalidValue);
    const size_t align = 512;
    size_t pitch = ((extent.width + align - 1) / align) * align;
    if (pitch == 0) pitch = align;
    size_t total = pitch * (extent.height ? extent.height : 1) * (extent.depth ? extent.depth : 1);
    void* ptr = nullptr;
    cudaError_t e = cudaMalloc(&ptr, total);
    if (e != cudaSuccess) return e;
    pitchedDevPtr->ptr = ptr;
    pitchedDevPtr->pitch = pitch;
    pitchedDevPtr->xsize = extent.width;
    pitchedDevPtr->ysize = extent.height;
    return cudaSuccess;
}

cudaError_t cudaMallocManaged(void** devPtr, size_t size, unsigned int flags) {
    if (!devPtr) return set_err(cudaErrorInvalidValue);
    cudaError_t e = ensure_rt_init();
    if (e != cudaSuccess) return e;
    CUdeviceptr dp = 0;
    CUresult r = cuMemAllocManaged(&dp, size, flags);
    if (r == CUDA_SUCCESS) *devPtr = reinterpret_cast<void*>(dp);
    return map_cu(r);
}

cudaError_t cudaMallocHost(void** ptr, size_t size) {
    cudaError_t e = ensure_rt_init();
    if (e != cudaSuccess) return e;
    return map_cu(cuMemAllocHost_v2(ptr, size));
}

cudaError_t cudaHostAlloc(void** pHost, size_t size, unsigned int flags) {
    cudaError_t e = ensure_rt_init();
    if (e != cudaSuccess) return e;
    return map_cu(cuMemHostAlloc(pHost, size, flags));
}

cudaError_t cudaFree(void* devPtr) {
    if (!devPtr) return cudaSuccess;
    return map_cu(cuMemFree_v2(reinterpret_cast<CUdeviceptr>(devPtr)));
}

cudaError_t cudaFreeHost(void* ptr) {
    if (!ptr) return cudaSuccess;
    return map_cu(cuMemFreeHost(ptr));
}

cudaError_t cudaHostGetDevicePointer(void** pDevice, void* pHost, unsigned int flags) {
    if (!pDevice) return set_err(cudaErrorInvalidValue);
    CUdeviceptr dp = 0;
    CUresult r = cuMemHostGetDevicePointer_v2(&dp, pHost, flags);
    if (r == CUDA_SUCCESS) *pDevice = reinterpret_cast<void*>(dp);
    return map_cu(r);
}

cudaError_t cudaHostGetFlags(unsigned int* pFlags, void* pHost) {
    return map_cu(cuMemHostGetFlags(pFlags, pHost));
}

cudaError_t cudaHostRegister(void* ptr, size_t size, unsigned int flags) {
    ensure_rt_init();
    return map_cu(cuMemHostRegister_v2(ptr, size, flags));
}

cudaError_t cudaHostUnregister(void* ptr) {
    return map_cu(cuMemHostUnregister(ptr));
}

cudaError_t cudaMemGetInfo(size_t* free, size_t* total) {
    cudaError_t e = ensure_rt_init();
    if (e != cudaSuccess) return e;
    return map_cu(cuMemGetInfo_v2(free, total));
}

cudaError_t cudaMemPrefetchAsync(const void* devPtr, size_t count, int dstDevice, cudaStream_t stream) {
    ensure_rt_init();
    return map_cu(cuMemPrefetchAsync(reinterpret_cast<CUdeviceptr>(devPtr), count, dstDevice, stream));
}

cudaError_t cudaMemAdvise(const void* devPtr, size_t count, int advice, int device) {
    return map_cu(cuMemAdvise(reinterpret_cast<CUdeviceptr>(devPtr), count, advice, device));
}

cudaError_t cudaPointerGetAttributes(cudaPointerAttributes_a770* attributes, const void* ptr) {
    if (!attributes) return set_err(cudaErrorInvalidValue);
    std::memset(attributes, 0, sizeof(*attributes));
    if (!ptr) return cudaSuccess;
    a770_ptr_info_t info{};
    if (a770_query_pointer(ptr, &info) != 0) return cudaSuccess;
    attributes->device = info.device_index >= 0 ? info.device_index : 0;
    if (info.kind == A770_MEM_HOST) {
        attributes->type = 1;
        attributes->hostPointer = const_cast<void*>(ptr);
        attributes->devicePointer = const_cast<void*>(ptr);
    } else if (info.kind == A770_MEM_DEVICE) {
        attributes->type = 2;
        attributes->devicePointer = const_cast<void*>(ptr);
    } else if (info.kind == A770_MEM_SHARED) {
        attributes->type = 3;
        attributes->devicePointer = const_cast<void*>(ptr);
        attributes->hostPointer = const_cast<void*>(ptr);
    }
    return cudaSuccess;
}

cudaError_t cudaMallocAsync(void** devPtr, size_t size, cudaStream_t hStream) {
    if (!devPtr) return set_err(cudaErrorInvalidValue);
    cudaError_t e = ensure_rt_init();
    if (e != cudaSuccess) return e;
    CUdeviceptr dp = 0;
    CUresult r = cuMemAllocAsync(&dp, size, hStream);
    if (r == CUDA_SUCCESS) *devPtr = reinterpret_cast<void*>(dp);
    return map_cu(r);
}

cudaError_t cudaFreeAsync(void* devPtr, cudaStream_t hStream) {
    if (!devPtr) return cudaSuccess;
    return map_cu(cuMemFreeAsync(reinterpret_cast<CUdeviceptr>(devPtr), hStream));
}

cudaError_t cudaMallocFromPoolAsync(void** ptr, size_t size, cudaMemPool_t memPool, cudaStream_t stream) {
    if (!ptr) return set_err(cudaErrorInvalidValue);
    cudaError_t e = ensure_rt_init();
    if (e != cudaSuccess) return e;
    CUdeviceptr dp = 0;
    CUresult r = cuMemAllocFromPoolAsync(&dp, size, memPool, stream);
    if (r == CUDA_SUCCESS) *ptr = reinterpret_cast<void*>(dp);
    return map_cu(r);
}

cudaError_t cudaMemPoolCreate(cudaMemPool_t* memPool, const CUmemPoolProps* poolProps) {
    ensure_rt_init();
    return map_cu(cuMemPoolCreate(memPool, poolProps));
}

cudaError_t cudaMemPoolDestroy(cudaMemPool_t memPool) {
    return map_cu(cuMemPoolDestroy(memPool));
}

cudaError_t cudaMemPoolTrimTo(cudaMemPool_t memPool, size_t minBytesToKeep) {
    return map_cu(cuMemPoolTrimTo(memPool, minBytesToKeep));
}

cudaError_t cudaMemPoolSetAttribute(cudaMemPool_t memPool, int attr, void* value) {
    return map_cu(cuMemPoolSetAttribute(memPool, attr, value));
}

cudaError_t cudaMemPoolGetAttribute(cudaMemPool_t memPool, int attr, void* value) {
    return map_cu(cuMemPoolGetAttribute(memPool, attr, value));
}

cudaError_t cudaMemPoolSetAccess(cudaMemPool_t memPool, const CUmemAccessDesc* descList, size_t count) {
    return map_cu(cuMemPoolSetAccess(memPool, descList, count));
}

cudaError_t cudaMemPoolGetAccess(int* flags, cudaMemPool_t memPool, CUmemLocation* location) {
    return map_cu(cuMemPoolGetAccess(flags, memPool, location));
}

/* ---- Copy & Memset ---- */
cudaError_t cudaMemcpy(void* dst, const void* src, size_t count, int kind) {
    if (count == 0) return cudaSuccess;
    if (!dst || !src) return set_err(cudaErrorInvalidValue);
    if (kind == cudaMemcpyHostToHost) {
        std::memcpy(dst, src, count);
        return cudaSuccess;
    }
    ensure_rt_init();
    switch (kind) {
    case cudaMemcpyHostToDevice: return map_cu(cuMemcpyHtoD_v2(reinterpret_cast<CUdeviceptr>(dst), src, count));
    case cudaMemcpyDeviceToHost: return map_cu(cuMemcpyDtoH_v2(dst, reinterpret_cast<CUdeviceptr>(src), count));
    case cudaMemcpyDeviceToDevice: return map_cu(cuMemcpyDtoD_v2(reinterpret_cast<CUdeviceptr>(dst), reinterpret_cast<CUdeviceptr>(src), count));
    default: return map_cu(cuMemcpy(reinterpret_cast<CUdeviceptr>(dst), reinterpret_cast<CUdeviceptr>(src), count));
    }
}

cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t count, int kind, cudaStream_t stream) {
    if (count == 0) return cudaSuccess;
    if (!dst || !src) return set_err(cudaErrorInvalidValue);
    ensure_rt_init();
    switch (kind) {
    case cudaMemcpyHostToHost:
        std::memcpy(dst, src, count);
        return cudaSuccess;
    case cudaMemcpyHostToDevice: return map_cu(cuMemcpyHtoDAsync_v2(reinterpret_cast<CUdeviceptr>(dst), src, count, stream));
    case cudaMemcpyDeviceToHost: return map_cu(cuMemcpyDtoHAsync_v2(dst, reinterpret_cast<CUdeviceptr>(src), count, stream));
    case cudaMemcpyDeviceToDevice: return map_cu(cuMemcpyDtoDAsync_v2(reinterpret_cast<CUdeviceptr>(dst), reinterpret_cast<CUdeviceptr>(src), count, stream));
    default: return map_cu(cuMemcpyAsync(reinterpret_cast<CUdeviceptr>(dst), reinterpret_cast<CUdeviceptr>(src), count, stream));
    }
}

cudaError_t cudaMemcpyPeer(void* dst, int dstDevice, const void* src, int srcDevice, size_t count) {
    (void)dstDevice; (void)srcDevice;
    return cudaMemcpy(dst, src, count, cudaMemcpyDeviceToDevice);
}

cudaError_t cudaMemcpyPeerAsync(void* dst, int dstDevice, const void* src, int srcDevice, size_t count, cudaStream_t stream) {
    (void)dstDevice; (void)srcDevice;
    return cudaMemcpyAsync(dst, src, count, cudaMemcpyDeviceToDevice, stream);
}

static void fill_memcpy2d(CUDA_MEMCPY2D_rt* c, void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height, int kind) {
    std::memset(c, 0, sizeof(*c));
    c->srcMemoryType = (kind == cudaMemcpyHostToHost || kind == cudaMemcpyHostToDevice) ? CU_MEMORYTYPE_HOST : CU_MEMORYTYPE_DEVICE;
    c->dstMemoryType = (kind == cudaMemcpyHostToHost || kind == cudaMemcpyDeviceToHost) ? CU_MEMORYTYPE_HOST : CU_MEMORYTYPE_DEVICE;
    if (kind == cudaMemcpyDefault) {
        c->srcMemoryType = CU_MEMORYTYPE_UNIFIED;
        c->dstMemoryType = CU_MEMORYTYPE_UNIFIED;
    }
    if (c->srcMemoryType == CU_MEMORYTYPE_HOST) c->srcHost = src;
    else c->srcDevice = reinterpret_cast<CUdeviceptr>(src);
    if (c->dstMemoryType == CU_MEMORYTYPE_HOST) c->dstHost = dst;
    else c->dstDevice = reinterpret_cast<CUdeviceptr>(dst);
    c->srcPitch = spitch;
    c->dstPitch = dpitch;
    c->WidthInBytes = width;
    c->Height = height;
}

cudaError_t cudaMemcpy2D(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height, int kind) {
    if (width == 0 || height == 0) return cudaSuccess;
    ensure_rt_init();
    CUDA_MEMCPY2D_rt c{};
    fill_memcpy2d(&c, dst, dpitch, src, spitch, width, height, kind);
    return map_cu(cuMemcpy2D_v2(&c));
}

cudaError_t cudaMemcpy2DAsync(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height, int kind, cudaStream_t stream) {
    if (width == 0 || height == 0) return cudaSuccess;
    ensure_rt_init();
    CUDA_MEMCPY2D_rt c{};
    fill_memcpy2d(&c, dst, dpitch, src, spitch, width, height, kind);
    return map_cu(cuMemcpy2DAsync_v2(&c, stream));
}

static void fill_memcpy3d(CUDA_MEMCPY3D_rt* c, const cudaMemcpy3DParms_a770* p) {
    std::memset(c, 0, sizeof(*c));
    c->srcXInBytes = p->srcPos.x; c->srcY = p->srcPos.y; c->srcZ = p->srcPos.z;
    c->dstXInBytes = p->dstPos.x; c->dstY = p->dstPos.y; c->dstZ = p->dstPos.z;
    c->srcMemoryType = (p->kind == cudaMemcpyHostToHost || p->kind == cudaMemcpyHostToDevice) ? CU_MEMORYTYPE_HOST : CU_MEMORYTYPE_DEVICE;
    c->dstMemoryType = (p->kind == cudaMemcpyHostToHost || p->kind == cudaMemcpyDeviceToHost) ? CU_MEMORYTYPE_HOST : CU_MEMORYTYPE_DEVICE;
    if (p->kind == cudaMemcpyDefault) {
        c->srcMemoryType = CU_MEMORYTYPE_UNIFIED;
        c->dstMemoryType = CU_MEMORYTYPE_UNIFIED;
    }
    if (c->srcMemoryType == CU_MEMORYTYPE_HOST) c->srcHost = p->srcPtr.ptr;
    else c->srcDevice = reinterpret_cast<CUdeviceptr>(p->srcPtr.ptr);
    if (c->dstMemoryType == CU_MEMORYTYPE_HOST) c->dstHost = p->dstPtr.ptr;
    else c->dstDevice = reinterpret_cast<CUdeviceptr>(p->dstPtr.ptr);
    c->srcPitch = p->srcPtr.pitch; c->srcHeight = p->srcPtr.ysize;
    c->dstPitch = p->dstPtr.pitch; c->dstHeight = p->dstPtr.ysize;
    c->WidthInBytes = p->extent.width;
    c->Height = p->extent.height;
    c->Depth = p->extent.depth;
}

cudaError_t cudaMemcpy3D(const cudaMemcpy3DParms_a770* p) {
    if (!p) return set_err(cudaErrorInvalidValue);
    ensure_rt_init();
    CUDA_MEMCPY3D_rt c{};
    fill_memcpy3d(&c, p);
    return map_cu(cuMemcpy3D_v2(&c));
}

cudaError_t cudaMemcpy3DAsync(const cudaMemcpy3DParms_a770* p, cudaStream_t stream) {
    if (!p) return set_err(cudaErrorInvalidValue);
    ensure_rt_init();
    CUDA_MEMCPY3D_rt c{};
    fill_memcpy3d(&c, p);
    return map_cu(cuMemcpy3DAsync_v2(&c, stream));
}

cudaError_t cudaMemcpyToSymbol(const void* symbol, const void* src, size_t count, size_t offset, int kind) {
    CUdeviceptr dptr = 0;
    cudaError_t e = resolve_symbol(symbol, &dptr, nullptr);
    if (e != cudaSuccess) return e;
    return cudaMemcpy(reinterpret_cast<uint8_t*>(dptr) + offset, src, count, kind);
}

cudaError_t cudaMemcpyToSymbolAsync(const void* symbol, const void* src, size_t count, size_t offset, int kind, cudaStream_t stream) {
    CUdeviceptr dptr = 0;
    cudaError_t e = resolve_symbol(symbol, &dptr, nullptr);
    if (e != cudaSuccess) return e;
    return cudaMemcpyAsync(reinterpret_cast<uint8_t*>(dptr) + offset, src, count, kind, stream);
}

cudaError_t cudaMemcpyFromSymbol(void* dst, const void* symbol, size_t count, size_t offset, int kind) {
    CUdeviceptr dptr = 0;
    cudaError_t e = resolve_symbol(symbol, &dptr, nullptr);
    if (e != cudaSuccess) return e;
    return cudaMemcpy(dst, reinterpret_cast<const uint8_t*>(dptr) + offset, count, kind);
}

cudaError_t cudaMemcpyFromSymbolAsync(void* dst, const void* symbol, size_t count, size_t offset, int kind, cudaStream_t stream) {
    CUdeviceptr dptr = 0;
    cudaError_t e = resolve_symbol(symbol, &dptr, nullptr);
    if (e != cudaSuccess) return e;
    return cudaMemcpyAsync(dst, reinterpret_cast<const uint8_t*>(dptr) + offset, count, kind, stream);
}

cudaError_t cudaMemset(void* devPtr, int value, size_t count) {
    if (count == 0) return cudaSuccess;
    ensure_rt_init();
    return map_cu(cuMemsetD8_v2(reinterpret_cast<CUdeviceptr>(devPtr), static_cast<unsigned char>(value), count));
}

cudaError_t cudaMemsetAsync(void* devPtr, int value, size_t count, cudaStream_t stream) {
    if (count == 0) return cudaSuccess;
    ensure_rt_init();
    return map_cu(cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(devPtr), static_cast<unsigned char>(value), count, stream));
}

cudaError_t cudaMemset2D(void* devPtr, size_t pitch, int value, size_t width, size_t height) {
    if (width == 0 || height == 0) return cudaSuccess;
    ensure_rt_init();
    return map_cu(cuMemsetD2D8_v2(reinterpret_cast<CUdeviceptr>(devPtr), pitch, static_cast<unsigned char>(value), width, height));
}

cudaError_t cudaMemset2DAsync(void* devPtr, size_t pitch, int value, size_t width, size_t height, cudaStream_t stream) {
    if (width == 0 || height == 0) return cudaSuccess;
    ensure_rt_init();
    return map_cu(cuMemsetD2D8Async(reinterpret_cast<CUdeviceptr>(devPtr), pitch, static_cast<unsigned char>(value), width, height, stream));
}

cudaError_t cudaMemset3D(cudaPitchedPtr_a770 pitchedDevPtr, int value, cudaExtent_a770 extent) {
    ensure_rt_init();
    size_t slice = pitchedDevPtr.pitch * pitchedDevPtr.ysize;
    for (size_t z = 0; z < extent.depth; ++z) {
        uint8_t* base = static_cast<uint8_t*>(pitchedDevPtr.ptr) + z * slice;
        CUresult r = cuMemsetD2D8_v2(reinterpret_cast<CUdeviceptr>(base), pitchedDevPtr.pitch, static_cast<unsigned char>(value), extent.width, extent.height);
        if (r != CUDA_SUCCESS) return map_cu(r);
    }
    return cudaSuccess;
}

cudaError_t cudaMemset3DAsync(cudaPitchedPtr_a770 pitchedDevPtr, int value, cudaExtent_a770 extent, cudaStream_t stream) {
    ensure_rt_init();
    size_t slice = pitchedDevPtr.pitch * pitchedDevPtr.ysize;
    for (size_t z = 0; z < extent.depth; ++z) {
        uint8_t* base = static_cast<uint8_t*>(pitchedDevPtr.ptr) + z * slice;
        CUresult r = cuMemsetD2D8Async(reinterpret_cast<CUdeviceptr>(base), pitchedDevPtr.pitch, static_cast<unsigned char>(value), extent.width, extent.height, stream);
        if (r != CUDA_SUCCESS) return map_cu(r);
    }
    return cudaSuccess;
}

/* ---- Streams & Events ---- */
cudaError_t cudaStreamCreateWithPriority(cudaStream_t* pStream, unsigned int flags, int priority);
cudaError_t cudaEventCreateWithFlags(cudaEvent_t* event, unsigned int flags);

cudaError_t cudaStreamCreate(cudaStream_t* pStream) {
    return cudaStreamCreateWithPriority(pStream, 0, 0);
}

cudaError_t cudaStreamCreateWithFlags(cudaStream_t* pStream, unsigned int flags) {
    return cudaStreamCreateWithPriority(pStream, flags, 0);
}

cudaError_t cudaStreamCreateWithPriority(cudaStream_t* pStream, unsigned int flags, int priority) {
    cudaError_t e = ensure_rt_init();
    if (e != cudaSuccess) return e;
    return map_cu(cuStreamCreateWithPriority(pStream, flags, priority));
}

cudaError_t cudaStreamDestroy(cudaStream_t stream) {
    return map_cu(cuStreamDestroy_v2(stream));
}

cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
    ensure_rt_init();
    CUresult sr = cuStreamSynchronize(stream);
    if (sr == static_cast<CUresult>(CUDA_ERROR_ASSERT)) return cudaErrorAssert;
    return map_cu(sr);
}

cudaError_t cudaStreamQuery(cudaStream_t stream) {
    return static_cast<cudaError_t>(cuStreamQuery(stream));
}

cudaError_t cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t event, unsigned int flags) {
    return map_cu(cuStreamWaitEvent(stream, event, flags));
}

cudaError_t cudaStreamGetFlags(cudaStream_t hStream, unsigned int* flags) {
    return map_cu(cuStreamGetFlags(hStream, flags));
}

cudaError_t cudaStreamGetPriority(cudaStream_t hStream, int* priority) {
    return map_cu(cuStreamGetPriority(hStream, priority));
}

cudaError_t cudaStreamAddCallback(cudaStream_t stream, cudaStreamCallback_t callback, void* userData, unsigned int flags) {
    if (!callback) return set_err(cudaErrorInvalidValue);
    auto* ctx = new StreamCbCtx{callback, userData};
    return map_cu(cuStreamAddCallback(stream, &stream_cb_trampoline, ctx, flags));
}

cudaError_t cudaLaunchHostFunc(cudaStream_t stream, cudaHostFn_t fn, void* userData) {
    return map_cu(cuLaunchHostFunc(stream, fn, userData));
}

cudaError_t cudaStreamBeginCapture(cudaStream_t stream, int mode) {
    ensure_rt_init();
    return map_cu(cuStreamBeginCapture_v2(stream, mode));
}

cudaError_t cudaStreamEndCapture(cudaStream_t stream, cudaGraph_t* pGraph) {
    return map_cu(cuStreamEndCapture(stream, pGraph));
}

cudaError_t cudaStreamIsCapturing(cudaStream_t stream, int* pCaptureStatus) {
    return map_cu(cuStreamIsCapturing(stream, pCaptureStatus));
}

cudaError_t cudaThreadExchangeStreamCaptureMode(int* mode) {
    static thread_local int g_capture_mode = 0; /* cudaStreamCaptureModeGlobal */
    if (!mode) return cudaErrorInvalidValue;
    int prev = g_capture_mode;
    g_capture_mode = *mode;
    *mode = prev;
    return cudaSuccess;
}

cudaError_t cudaStreamGetCaptureInfo_v2(cudaStream_t stream, int* captureStatus_out, uint64_t* id_out, cudaGraph_t* graph_out, const cudaGraphNode_t** dependencies_out, size_t* numDependencies_out) {
    return map_cu(cuStreamGetCaptureInfo_v2(stream, captureStatus_out, id_out, graph_out, dependencies_out, numDependencies_out));
}

cudaError_t cudaStreamGetCaptureInfo(cudaStream_t stream, int* captureStatus_out, uint64_t* id_out) {
    return cudaStreamGetCaptureInfo_v2(stream, captureStatus_out, id_out, nullptr, nullptr, nullptr);
}

cudaError_t cudaEventCreate(cudaEvent_t* event) {
    return cudaEventCreateWithFlags(event, 0);
}

cudaError_t cudaEventCreateWithFlags(cudaEvent_t* event, unsigned int flags) {
    cudaError_t e = ensure_rt_init();
    if (e != cudaSuccess) return e;
    return map_cu(cuEventCreate(event, flags));
}

cudaError_t cudaEventDestroy(cudaEvent_t event) {
    return map_cu(cuEventDestroy_v2(event));
}

cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream) {
    return map_cu(cuEventRecord(event, stream));
}

cudaError_t cudaEventRecordWithFlags(cudaEvent_t event, cudaStream_t stream, unsigned int flags) {
    return map_cu(cuEventRecordWithFlags(event, stream, flags));
}

cudaError_t cudaEventQuery(cudaEvent_t event) {
    return static_cast<cudaError_t>(cuEventQuery(event));
}

cudaError_t cudaEventSynchronize(cudaEvent_t event) {
    return map_cu(cuEventSynchronize(event));
}

cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t start, cudaEvent_t end) {
    return map_cu(cuEventElapsedTime(ms, start, end));
}

/* ---- Graphs ---- */
cudaError_t cudaGraphCreate(cudaGraph_t* pGraph, unsigned int flags) {
    return map_cu(cuGraphCreate(pGraph, flags));
}

cudaError_t cudaGraphDestroy(cudaGraph_t graph) {
    return map_cu(cuGraphDestroy(graph));
}

cudaError_t cudaGraphInstantiate(cudaGraphExec_t* pGraphExec, cudaGraph_t graph, unsigned long long flags) {
    return map_cu(cuGraphInstantiateWithFlags(pGraphExec, graph, flags));
}

cudaError_t cudaGraphInstantiateWithFlags(cudaGraphExec_t* pGraphExec, cudaGraph_t graph, unsigned long long flags) {
    return map_cu(cuGraphInstantiateWithFlags(pGraphExec, graph, flags));
}

cudaError_t cudaGraphInstantiateWithParams(cudaGraphExec_t* pGraphExec, cudaGraph_t graph, void* instantiateParams) {
    (void)instantiateParams;
    return cudaGraphInstantiateWithFlags(pGraphExec, graph, 0);
}

cudaError_t cudaGraphLaunch(cudaGraphExec_t graphExec, cudaStream_t stream) {
    return map_cu(cuGraphLaunch(graphExec, stream));
}

cudaError_t cudaGraphExecDestroy(cudaGraphExec_t graphExec) {
    return map_cu(cuGraphExecDestroy(graphExec));
}

cudaError_t cudaGraphExecUpdate(cudaGraphExec_t hGraphExec, cudaGraph_t hGraph, void* resultInfo) {
    return map_cu(cuGraphExecUpdate_v2(hGraphExec, hGraph, resultInfo));
}

cudaError_t cudaGraphGetNodes(cudaGraph_t graph, cudaGraphNode_t* nodes, size_t* numNodes) {
    return map_cu(cuGraphGetNodes(graph, nodes, numNodes));
}

cudaError_t cudaGraphGetEdges(cudaGraph_t graph, cudaGraphNode_t* from, cudaGraphNode_t* to, size_t* numEdges) {
    (void)graph; (void)from; (void)to;
    if (numEdges) *numEdges = 0;
    return cudaSuccess;
}

cudaError_t cudaGraphNodeGetType(cudaGraphNode_t node, int* pType) {
    return map_cu(cuGraphNodeGetType(node, pType));
}

cudaError_t cudaGraphKernelNodeGetAttribute(cudaGraphNode_t hNode, int attr, void* value_out) {
    (void)hNode; (void)attr;
    if (value_out) std::memset(value_out, 0, 64);
    return cudaSuccess;
}

cudaError_t cudaGraphAddEmptyNode(cudaGraphNode_t* pGraphNode, cudaGraph_t graph, const cudaGraphNode_t* pDependencies, size_t numDependencies) {
    (void)graph; (void)pDependencies; (void)numDependencies;
    if (pGraphNode) *pGraphNode = nullptr;
    return cudaSuccess;
}

/* ---- Fatbin Registration (nvcc runtime hooks) ---- */
void** __cudaRegisterFatBinary(void* fatCubin) {
    if (!fatCubin) return nullptr;
    auto* entry = new FatbinEntry();
    entry->raw_cubin = fatCubin;
    A770_TRACE("__cudaRegisterFatBinary(fatCubin=%p) -> handle=%p", fatCubin, entry);
    return reinterpret_cast<void**>(entry);
}

void __cudaRegisterFatBinaryEnd(void** fatCubinHandle) {
    (void)fatCubinHandle;
}

void __cudaUnregisterFatBinary(void** fatCubinHandle) {
    if (!fatCubinHandle) return;
    auto* entry = reinterpret_cast<FatbinEntry*>(fatCubinHandle);
    std::unordered_map<int, CUmodule> mods_to_unload;
    {
        std::lock_guard<std::mutex> lk(g_fatbin_mtx);
        for (const auto& kv : entry->fun_names) {
            g_fun_registry.erase(kv.first);
            g_resolved_funcs.erase(kv.first);
        }
        for (const auto& kv : entry->var_names) {
            g_var_registry.erase(kv.first);
            g_resolved_vars.erase(kv.first);
        }
        mods_to_unload = std::move(entry->modules);
    }
    if (!g_process_detaching.load(std::memory_order_acquire)) {
        for (auto& kv : mods_to_unload) {
            if (kv.second) cuModuleUnload(kv.second);
        }
    }
    delete entry;
}

void __cudaRegisterFunction(
    void** fatCubinHandle,
    const char* hostFun,
    char* deviceFun,
    const char* deviceName,
    int thread_limit,
    void* tid, void* bid, void* bDim, void* gDim, int* wSize)
{
    (void)thread_limit; (void)tid; (void)bid; (void)bDim; (void)gDim; (void)wSize;
    if (!fatCubinHandle || !hostFun) return;
    const char* name = deviceFun ? deviceFun : deviceName;
    if (!name) return;
    auto* entry = reinterpret_cast<FatbinEntry*>(fatCubinHandle);
    std::lock_guard<std::mutex> lk(g_fatbin_mtx);
    entry->fun_names[hostFun] = name;
    g_fun_registry[hostFun] = {entry, name};
    A770_TRACE("__cudaRegisterFunction: host=%p -> '%s'", hostFun, name);
}

void __cudaRegisterVar(
    void** fatCubinHandle,
    char* hostVar,
    char* deviceAddress,
    const char* deviceName,
    int ext,
    size_t size,
    int constant,
    int global)
{
    (void)ext; (void)constant; (void)global;
    if (!fatCubinHandle || !hostVar) return;
    const char* name = deviceName ? deviceName : deviceAddress;
    if (!name) return;
    auto* entry = reinterpret_cast<FatbinEntry*>(fatCubinHandle);
    std::lock_guard<std::mutex> lk(g_fatbin_mtx);
    entry->var_names[hostVar] = name;
    entry->var_sizes[hostVar] = size;
    g_var_registry[hostVar] = {entry, name};
}

void __cudaRegisterManagedVar(
    void** fatCubinHandle,
    void** hostVarPtrAddress,
    char* deviceAddress,
    const char* deviceName,
    int ext,
    size_t size,
    int constant,
    int global)
{
    __cudaRegisterVar(fatCubinHandle, reinterpret_cast<char*>(hostVarPtrAddress), deviceAddress, deviceName, ext, size, constant, global);
}

void __cudaRegisterTexture(void** fatCubinHandle, const void* hostVar, const void** deviceAddress, const char* deviceName, int dim, int norm, int ext) {
    (void)fatCubinHandle; (void)hostVar; (void)deviceAddress; (void)dim; (void)norm; (void)ext;
    A770_TRACE("__cudaRegisterTexture('%s') stubbed", deviceName ? deviceName : "");
}

void __cudaRegisterSurface(void** fatCubinHandle, const void* hostVar, const void** deviceAddress, const char* deviceName, int dim, int ext) {
    (void)fatCubinHandle; (void)hostVar; (void)deviceAddress; (void)dim; (void)ext;
    A770_TRACE("__cudaRegisterSurface('%s') stubbed", deviceName ? deviceName : "");
}

/* ---- Call Config & Launch ---- */
unsigned int __cudaPushCallConfiguration(dim3_a770 gridDim, dim3_a770 blockDim, size_t sharedMem, cudaStream_t stream) {
    tl_call_stack.push_back(CallConfig{gridDim, blockDim, sharedMem, stream});
    return 0; /* cudaSuccess */
}

cudaError_t __cudaPopCallConfiguration(dim3_a770* gridDim, dim3_a770* blockDim, size_t* sharedMem, cudaStream_t* stream) {
    if (tl_call_stack.empty()) {
        if (gridDim) *gridDim = {1, 1, 1};
        if (blockDim) *blockDim = {1, 1, 1};
        if (sharedMem) *sharedMem = 0;
        if (stream) *stream = nullptr;
        return set_err(cudaErrorInvalidValue);
    }
    CallConfig cfg = tl_call_stack.back();
    tl_call_stack.pop_back();
    if (gridDim) *gridDim = cfg.gridDim;
    if (blockDim) *blockDim = cfg.blockDim;
    if (sharedMem) *sharedMem = cfg.sharedMem;
    if (stream) *stream = cfg.stream;
    return cudaSuccess;
}

cudaError_t cudaLaunchKernel(const void* func, dim3_a770 gridDim, dim3_a770 blockDim, void** args, size_t sharedMem, cudaStream_t stream) {
    CUfunction cu_fn = nullptr;
    cudaError_t e = resolve_function(func, &cu_fn);
    if (e != cudaSuccess) return e;
    if (sharedMem > 0xFFFFFFFFull) return set_err(cudaErrorInvalidValue);
    return map_cu(cuLaunchKernel(
        cu_fn,
        gridDim.x, gridDim.y, gridDim.z,
        blockDim.x, blockDim.y, blockDim.z,
        static_cast<unsigned int>(sharedMem),
        stream, args, nullptr));
}

cudaError_t cudaLaunchKernelExC(const cudaLaunchConfig_a770* config, const void* func, void** args) {
    if (!config) return set_err(cudaErrorInvalidValue);
    const int arc = a770_inline_validate_launch_attrs(config->attrs, config->numAttrs, nullptr);
    if (arc != 0) return map_cu(static_cast<CUresult>(arc));
    return cudaLaunchKernel(func, config->gridDim, config->blockDim, args, config->dynamicSmemBytes, config->stream);
}

cudaError_t cudaLaunchCooperativeKernel(const void* func, dim3_a770 gridDim, dim3_a770 blockDim, void** args, size_t sharedMem, cudaStream_t stream) {
    CUfunction cu_fn = nullptr;
    cudaError_t e = resolve_function(func, &cu_fn);
    if (e != cudaSuccess) return e;
    return map_cu(cuLaunchCooperativeKernel(
        cu_fn,
        gridDim.x, gridDim.y, gridDim.z,
        blockDim.x, blockDim.y, blockDim.z,
        static_cast<unsigned int>(sharedMem),
        stream, args));
}

cudaError_t cudaFuncGetAttributes(cudaFuncAttributes_a770* attr, const void* func) {
    if (!attr) return set_err(cudaErrorInvalidValue);
    std::memset(attr, 0, sizeof(*attr));
    CUfunction cu_fn = nullptr;
    cudaError_t e = resolve_function(func, &cu_fn);
    if (e != cudaSuccess) return e;
    int values[CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT + 1]{};
    for (int attrib = CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK;
         attrib <= CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT; ++attrib) {
        const CUresult r = cuFuncGetAttribute(&values[attrib], attrib, cu_fn);
        if (r != CUDA_SUCCESS) return map_cu(r);
    }
    attr->sharedSizeBytes = static_cast<size_t>(values[CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES]);
    attr->constSizeBytes = static_cast<size_t>(values[CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES]);
    attr->localSizeBytes = static_cast<size_t>(values[CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES]);
    attr->maxThreadsPerBlock = values[CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK];
    attr->numRegs = values[CU_FUNC_ATTRIBUTE_NUM_REGS];
    attr->ptxVersion = values[CU_FUNC_ATTRIBUTE_PTX_VERSION];
    attr->binaryVersion = values[CU_FUNC_ATTRIBUTE_BINARY_VERSION];
    attr->cacheModeCA = values[CU_FUNC_ATTRIBUTE_CACHE_MODE_CA];
    attr->maxDynamicSharedSizeBytes = values[CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES];
    attr->preferredShmemCarveout = values[CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT];
    return cudaSuccess;
}

cudaError_t cudaFuncSetAttribute(const void* func, int attr, int value) {
    CUfunction cu_fn = nullptr;
    cudaError_t e = resolve_function(func, &cu_fn);
    if (e != cudaSuccess) return e;
    return map_cu(cuFuncSetAttribute(cu_fn, attr, value));
}

cudaError_t cudaFuncSetCacheConfig(const void* func, int cacheConfig) {
    CUfunction cu_fn = nullptr;
    cudaError_t e = resolve_function(func, &cu_fn);
    if (e != cudaSuccess) return e;
    return map_cu(cuFuncSetCacheConfig(cu_fn, cacheConfig));
}

cudaError_t cudaFuncSetSharedMemConfig(const void* func, int config) {
    CUfunction cu_fn = nullptr;
    cudaError_t e = resolve_function(func, &cu_fn);
    if (e != cudaSuccess) return e;
    return map_cu(cuFuncSetSharedMemConfig(cu_fn, config));
}

cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(int* numBlocks, const void* func, int blockSize, size_t dynamicSMemSize, unsigned int flags) {
    CUfunction cu_fn = nullptr;
    cudaError_t e = resolve_function(func, &cu_fn);
    if (e != cudaSuccess) return e;
    return map_cu(cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(numBlocks, cu_fn, blockSize, dynamicSMemSize, flags));
}

cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(int* numBlocks, const void* func, int blockSize, size_t dynamicSMemSize) {
    return cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(numBlocks, func, blockSize, dynamicSMemSize, 0);
}

cudaError_t cudaOccupancyMaxPotentialBlockSizeWithFlags(int* minGridSize, int* blockSize, const void* func, cudaOccupancyB2DSize blockSizeToDynamicSMemSize, size_t dynamicSMemSize, int blockSizeLimit, unsigned int flags) {
    CUfunction cu_fn = nullptr;
    cudaError_t e = resolve_function(func, &cu_fn);
    if (e != cudaSuccess) return e;
    return map_cu(cuOccupancyMaxPotentialBlockSizeWithFlags(minGridSize, blockSize, cu_fn, blockSizeToDynamicSMemSize, dynamicSMemSize, blockSizeLimit, flags));
}

cudaError_t cudaOccupancyMaxPotentialBlockSize(int* minGridSize, int* blockSize, const void* func, cudaOccupancyB2DSize blockSizeToDynamicSMemSize, size_t dynamicSMemSize, int blockSizeLimit) {
    return cudaOccupancyMaxPotentialBlockSizeWithFlags(minGridSize, blockSize, func, blockSizeToDynamicSMemSize, dynamicSMemSize, blockSizeLimit, 0);
}

cudaError_t cudaGetSymbolAddress(void** devPtr, const void* symbol) {
    if (!devPtr) return set_err(cudaErrorInvalidValue);
    CUdeviceptr dp = 0;
    cudaError_t e = resolve_symbol(symbol, &dp, nullptr);
    if (e == cudaSuccess) *devPtr = reinterpret_cast<void*>(dp);
    return e;
}

cudaError_t cudaGetSymbolSize(size_t* size, const void* symbol) {
    if (!size) return set_err(cudaErrorInvalidValue);
    return resolve_symbol(symbol, nullptr, size);
}

cudaError_t cudaGetFuncBySymbol(CUfunction* functionPtr, const void* symbolPtr) {
    if (!functionPtr) return set_err(cudaErrorInvalidValue);
    return resolve_function(symbolPtr, functionPtr);
}

/* ---- Misc / Profiler / Interop / IPC ---- */
cudaError_t cudaProfilerStart(void) { return cudaSuccess; }
cudaError_t cudaProfilerStop(void) { return cudaSuccess; }

cudaError_t cudaGetDriverEntryPoint(const char* symbol, void** funcPtr, unsigned long long flags, int* driverStatus) {
    return map_cu(cuGetProcAddress_v2(symbol, funcPtr, CUDA_A770_DRIVER_VERSION, flags, driverStatus));
}

cudaError_t cudaGetDriverEntryPointByVersion(const char* symbol, void** funcPtr, unsigned int cudaVersion, unsigned long long flags, int* driverStatus) {
    return map_cu(cuGetProcAddress_v2(symbol, funcPtr, static_cast<int>(cudaVersion), flags, driverStatus));
}

cudaError_t cudaIpcGetMemHandle(cudaIpcMemHandle_a770* handle, void* devPtr) {
    (void)devPtr;
    if (!handle) return set_err(cudaErrorInvalidValue);
    std::memset(handle, 0, sizeof(*handle));
    return set_err(cudaErrorNotSupported);
}

cudaError_t cudaIpcOpenMemHandle(void** devPtr, cudaIpcMemHandle_a770 handle, unsigned int flags) {
    (void)handle; (void)flags;
    if (devPtr) *devPtr = nullptr;
    return set_err(cudaErrorNotSupported);
}

cudaError_t cudaIpcCloseMemHandle(void* devPtr) {
    (void)devPtr;
    return set_err(cudaErrorNotSupported);
}

cudaError_t cudaIpcGetEventHandle(cudaIpcEventHandle_a770* handle, cudaEvent_t event) {
    (void)event;
    if (!handle) return set_err(cudaErrorInvalidValue);
    std::memset(handle, 0, sizeof(*handle));
    return set_err(cudaErrorNotSupported);
}

cudaError_t cudaIpcOpenEventHandle(cudaEvent_t* event, cudaIpcEventHandle_a770 handle) {
    (void)handle;
    if (event) *event = nullptr;
    return set_err(cudaErrorNotSupported);
}

cudaChannelFormatDesc_a770 cudaCreateChannelDesc(int x, int y, int z, int w, int f) {
    return cudaChannelFormatDesc_a770{x, y, z, w, f};
}

} /* extern "C" */

BOOL APIENTRY DllMain(HMODULE hModule, DWORD ul_reason_for_call, LPVOID lpReserved) {
    (void)hModule;
    if (ul_reason_for_call == DLL_PROCESS_DETACH && lpReserved != nullptr) {
        g_process_detaching.store(true, std::memory_order_release);
    }
    return TRUE;
}
