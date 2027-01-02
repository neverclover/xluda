#include "cuda_a770/cuda_types.h"
#include "cuda_a770/compute_cap.h"
#include "cuda_a770/a770_core_abi.h"
#include "cuda_a770/a770_ptx_abi.h"
#include "cuda_a770/a770_log.h"
#include "cuda_a770/module_load_retry.h"
#include "cuda_a770/target_sm_abi.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

/* =========================================================================
 * Driver-local ABI structures (Windows x64 CUDA 12.x layout)
 * ========================================================================= */
extern "C" {

typedef struct CUdevprop_st {
    int maxThreadsPerBlock;
    int maxThreadsDim[3];
    int maxGridSize[3];
    int sharedMemPerBlock;
    int totalConstantMemory;
    int SIMDWidth;
    int memPitch;
    int regsPerBlock;
    int clockRate;
    int textureAlign;
} CUdevprop;

typedef struct CUDA_MEMCPY2D_st {
    size_t srcXInBytes;
    size_t srcY;
    int srcMemoryType;
    const void* srcHost;
    CUdeviceptr srcDevice;
    CUarray srcArray;
    size_t srcPitch;
    size_t dstXInBytes;
    size_t dstY;
    int dstMemoryType;
    void* dstHost;
    CUdeviceptr dstDevice;
    CUarray dstArray;
    size_t dstPitch;
    size_t WidthInBytes;
    size_t Height;
} CUDA_MEMCPY2D;

typedef struct CUDA_MEMCPY3D_st {
    size_t srcXInBytes;
    size_t srcY;
    size_t srcZ;
    size_t srcLOD;
    int srcMemoryType;
    const void* srcHost;
    CUdeviceptr srcDevice;
    CUarray srcArray;
    void* reserved0;
    size_t srcPitch;
    size_t srcHeight;
    size_t dstXInBytes;
    size_t dstY;
    size_t dstZ;
    size_t dstLOD;
    int dstMemoryType;
    void* dstHost;
    CUdeviceptr dstDevice;
    CUarray dstArray;
    void* reserved1;
    size_t dstPitch;
    size_t dstHeight;
    size_t WidthInBytes;
    size_t Height;
    size_t Depth;
} CUDA_MEMCPY3D;

typedef struct CUlaunchConfig_st {
    unsigned int gridDimX;
    unsigned int gridDimY;
    unsigned int gridDimZ;
    unsigned int blockDimX;
    unsigned int blockDimY;
    unsigned int blockDimZ;
    unsigned int sharedMemBytes;
    CUstream hStream;
    void* attrs;
    unsigned int numAttrs;
} CUlaunchConfig;

typedef struct CUexecAffinityParam_st {
    int type;
    union {
        int count;
    } param;
} CUexecAffinityParam;

typedef struct CUctxCreateParams_st {
    CUexecAffinityParam* execAffinityParams;
    int numExecAffinityParams;
    int cigParams;
    void* cigData;
} CUctxCreateParams;

typedef struct CUmemPoolPtrExportData_st {
    unsigned char reserved[64];
} CUmemPoolPtrExportData;

typedef void (*CUstreamCallback)(CUstream hStream, CUresult status, void* userData);
typedef void (*CUhostFn)(void* userData);
typedef size_t (*CUoccupancyB2DSize)(int blockSize);

/* Fatbin wrapper emitted by nvcc */
struct __fatBinC_Wrapper_t {
    uint32_t magic;       /* 0x466243B1 */
    uint32_t version;
    const void* data;     /* points to fatbin starting with 0xBA55ED50 */
    void* filename_or_fatbins;
};

/* Stream capture status constants */
enum {
    CU_STREAM_CAPTURE_STATUS_NONE = 0,
    CU_STREAM_CAPTURE_STATUS_ACTIVE = 1,
    CU_STREAM_CAPTURE_STATUS_INVALIDATED = 2
};

/* Graph node types */
enum {
    CU_GRAPH_NODE_TYPE_KERNEL = 0,
    CU_GRAPH_NODE_TYPE_MEMCPY = 1,
    CU_GRAPH_NODE_TYPE_MEMSET = 2,
    CU_GRAPH_NODE_TYPE_HOST = 3,
    CU_GRAPH_NODE_TYPE_GRAPH = 4,
    CU_GRAPH_NODE_TYPE_EMPTY = 5,
    CU_GRAPH_NODE_TYPE_WAIT_EVENT = 6,
    CU_GRAPH_NODE_TYPE_EVENT_RECORD = 7
};

/* MemPool attributes */
enum {
    CU_MEMPOOL_ATTR_REUSE_FOLLOW_EVENT_DEPENDENCIES = 1,
    CU_MEMPOOL_ATTR_REUSE_ALLOW_OPPORTUNISTIC = 2,
    CU_MEMPOOL_ATTR_REUSE_ALLOW_INTERNAL_DEPENDENCIES = 3,
    CU_MEMPOOL_ATTR_RELEASE_THRESHOLD = 4,
    CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT = 5,
    CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH = 6,
    CU_MEMPOOL_ATTR_USED_MEM_CURRENT = 7,
    CU_MEMPOOL_ATTR_USED_MEM_HIGH = 8
};

/* cuGetProcAddress_v2 symbolStatus */
enum {
    CU_GET_PROC_ADDRESS_SUCCESS = 0,
    CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND = 1,
    CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT = 2
};

/* CUarray_format */
enum {
    CU_AD_FORMAT_UNSIGNED_INT8  = 0x01,
    CU_AD_FORMAT_UNSIGNED_INT16 = 0x02,
    CU_AD_FORMAT_UNSIGNED_INT32 = 0x03,
    CU_AD_FORMAT_SIGNED_INT8    = 0x08,
    CU_AD_FORMAT_SIGNED_INT16   = 0x09,
    CU_AD_FORMAT_SIGNED_INT32   = 0x0a,
    CU_AD_FORMAT_HALF           = 0x10,
    CU_AD_FORMAT_FLOAT          = 0x20,
    CU_AD_FORMAT_NV12           = 0xb0
};

/* CUresourcetype */
enum {
    CU_RESOURCE_TYPE_ARRAY           = 0x00,
    CU_RESOURCE_TYPE_MIPMAPPED_ARRAY = 0x01,
    CU_RESOURCE_TYPE_LINEAR          = 0x02,
    CU_RESOURCE_TYPE_PITCH2D         = 0x03
};

/* CUaddress_mode */
enum {
    CU_TR_ADDRESS_MODE_WRAP   = 0,
    CU_TR_ADDRESS_MODE_CLAMP  = 1,
    CU_TR_ADDRESS_MODE_MIRROR = 2,
    CU_TR_ADDRESS_MODE_BORDER = 3
};

/* CUfilter_mode */
enum {
    CU_TR_FILTER_MODE_POINT  = 0,
    CU_TR_FILTER_MODE_LINEAR = 1
};

/* CUtexref_flags / CUDA_TEXTURE_DESC::flags */
enum {
    CU_TRSF_READ_AS_INTEGER        = 0x01,
    CU_TRSF_NORMALIZED_COORDINATES = 0x02,
    CU_TRSF_SRGB                   = 0x10
};

typedef struct CUDA_ARRAY_DESCRIPTOR_v1_st {
    unsigned int Width;
    unsigned int Height;
    int Format;
    unsigned int NumChannels;
} CUDA_ARRAY_DESCRIPTOR_v1;

typedef struct CUDA_ARRAY_DESCRIPTOR_st {
    size_t Width;
    size_t Height;
    int Format;
    unsigned int NumChannels;
} CUDA_ARRAY_DESCRIPTOR;

typedef struct CUDA_ARRAY3D_DESCRIPTOR_v1_st {
    unsigned int Width;
    unsigned int Height;
    unsigned int Depth;
    int Format;
    unsigned int NumChannels;
    unsigned int Flags;
} CUDA_ARRAY3D_DESCRIPTOR_v1;

typedef struct CUDA_ARRAY3D_DESCRIPTOR_st {
    size_t Width;
    size_t Height;
    size_t Depth;
    int Format;
    unsigned int NumChannels;
    unsigned int Flags;
} CUDA_ARRAY3D_DESCRIPTOR;

typedef struct CUDA_RESOURCE_DESC_st {
    int resType;
    union {
        struct {
            CUarray hArray;
        } array;
        struct {
            CUmipmappedArray hMipmappedArray;
        } mipmap;
        struct {
            CUdeviceptr devPtr;
            int format;
            unsigned int numChannels;
            size_t sizeInBytes;
        } linear;
        struct {
            CUdeviceptr devPtr;
            int format;
            unsigned int numChannels;
            size_t width;
            size_t height;
            size_t pitchInBytes;
        } pitch2D;
        struct {
            int reserved[32];
        } reserved;
    } res;
    unsigned int flags;
} CUDA_RESOURCE_DESC;
static_assert(sizeof(CUDA_RESOURCE_DESC) == 144, "CUDA_RESOURCE_DESC ABI mismatch on Windows x64");

typedef struct CUDA_TEXTURE_DESC_st {
    int addressMode[3];
    int filterMode;
    unsigned int flags;
    unsigned int maxAnisotropy;
    int mipmapFilterMode;
    float mipmapLevelBias;
    float minMipmapLevelClamp;
    float maxMipmapLevelClamp;
    float borderColor[4];
    int reserved[12];
} CUDA_TEXTURE_DESC;
static_assert(sizeof(CUDA_TEXTURE_DESC) == 104, "CUDA_TEXTURE_DESC ABI mismatch on Windows x64");

typedef struct CUDA_RESOURCE_VIEW_DESC_st {
    int format;
    size_t width;
    size_t height;
    size_t depth;
    unsigned int firstMipmapLevel;
    unsigned int lastMipmapLevel;
    unsigned int firstLayer;
    unsigned int lastLayer;
    unsigned int reserved[16];
} CUDA_RESOURCE_VIEW_DESC;
static_assert(sizeof(CUDA_RESOURCE_VIEW_DESC) == 112, "CUDA_RESOURCE_VIEW_DESC ABI mismatch on Windows x64");

/* Device-USM texture descriptor shared with ptx_to_ocl.cpp (magic 0xA7705445584F424AULL) */
static constexpr uint64_t A770_TEX_MAGIC_HEADER = 0xA7705445584F424AULL;
struct A770TexDesc {
    uint64_t magic;
    uint64_t data_ptr;
    uint32_t width;
    uint32_t height;
    uint32_t depth;
    uint32_t pitch_bytes;
    uint32_t slice_pitch_bytes;
    uint32_t format;
    uint32_t num_channels;
    uint32_t normalized_coords;
    uint32_t filter_mode;
    uint32_t address_mode0;
    uint32_t address_mode1;
    uint32_t address_mode2;
    uint32_t srgb;
    uint32_t read_as_integer;
    float    border_color[4];
    uint32_t res_type;
    uint32_t reserved;
};
static_assert(sizeof(A770TexDesc) == 96, "A770TexDesc layout mismatch with ptx_to_ocl.cpp");

} /* extern "C" */

/* =========================================================================
 * Internal Driver State (thread-safe)
 * ========================================================================= */
namespace {

struct NvcudaCtx;
struct NvcudaModule;
struct NvcudaFunction;
struct NvcudaLibrary;
struct NvcudaStream;
struct NvcudaEvent;
struct NvcudaMemPool;
struct NvcudaGraph;
struct NvcudaGraphExec;

struct NvcudaCtx {
    int device = 0;
    unsigned int flags = 0;
    bool is_primary = false;
    int ref_count = 1;
    int cache_config = 0;
    int shared_mem_config = 0;
    std::map<int, size_t> limits;
    std::mutex mtx;
};

struct NvcudaFunction {
    NvcudaModule* module = nullptr;
    a770_kernel_t core_kernel = nullptr;
    std::string name;
    a770_kernel_meta_t meta{};
    bool has_meta = false;
    uint32_t hw_slm_bytes = 0;
    uint32_t dynamic_smem_capacity = 0;
    std::atomic<uint32_t> max_dynamic_smem{0};
    std::atomic<int> preferred_smem_carveout{-1};
    int cache_config = 0;
    int shared_mem_config = 0;
    uint32_t num_args = 0;
    uint32_t max_wg_size = 1024;
    uint32_t local_mem_bytes = 0;
    uint32_t private_mem_bytes = 0;
    uint32_t spill_mem_bytes = 0;
    uint32_t req_sg_size = 32;
    uint64_t synced_globals_gen = 0;
    std::atomic<bool> compiled{true};
    std::mutex compile_mtx;
};

struct NvcudaSubModule {
    a770_module_t core_mod = nullptr;
    a770_compiled_module_t ptx_mod = nullptr;
};

struct NvcudaGlobalEntry {
    void* dev_ptr = nullptr;
    size_t size = 0;
    bool owns_alloc = false;
};

struct NvcudaModule {
    int device = 0;
    a770_module_t core_mod = nullptr;
    a770_compiled_module_t ptx_mod = nullptr;
    bool lazy_ptx = false;
    int selected_target_sm = 0;
    int target_sm_source = 0;
    uint32_t selected_ptx_version = 0;
    uint32_t selected_ptx_arch = 0;
    uint64_t module_seq = 0;
    char* lazy_ptx_buf = nullptr;
    size_t lazy_ptx_len = 0;
    bool ptx_globals_parsed = false;
    std::vector<a770_ptx_global_meta_t> ptx_globals_meta;
    std::vector<uint8_t> ptx_globals_blob;
    std::atomic<uint64_t> globals_gen{0};
    std::unordered_map<std::string, NvcudaSubModule> sub_modules;
    std::unordered_map<std::string, NvcudaFunction*> functions;
    std::unordered_map<std::string, NvcudaGlobalEntry> globals;
    std::mutex mtx;
};

struct NvcudaLibrary {
    NvcudaModule* mod = nullptr;
    bool owns_mod = true;
};

struct GraphNode {
    int type = CU_GRAPH_NODE_TYPE_EMPTY;
    /* Kernel */
    NvcudaFunction* func = nullptr;
    uint32_t gx = 1, gy = 1, gz = 1;
    uint32_t bx = 1, by = 1, bz = 1;
    uint32_t smem = 0;
    std::vector<std::vector<uint8_t>> arg_data;
    std::vector<size_t> arg_sizes;
    int uses_dynamic_smem = 0;
    /* Memcpy */
    void* dst = nullptr;
    const void* src = nullptr;
    size_t bytes = 0;
    int kind = cudaMemcpyDefault;
    /* Memset */
    uint32_t memset_val = 0;
    int memset_elem_size = 1;
    size_t memset_count = 0;
    /* HostFunc */
    CUhostFn host_fn = nullptr;
    void* user_data = nullptr;
    /* Event */
    NvcudaEvent* event = nullptr;
};

struct NvcudaGraph {
    int device_index = 0;
    std::vector<std::shared_ptr<GraphNode>> nodes;
    std::mutex mtx;
};

struct NvcudaGraphExec {
    int device_index = 0;
    a770_graph_exec_t gpu_exec = nullptr;
    std::vector<std::shared_ptr<GraphNode>> nodes;
    std::mutex mtx;
};

struct NvcudaStream {
    a770_stream_t core_stream = nullptr;
    int device = 0;
    unsigned int flags = 0;
    int priority = 0;
    bool is_default = false;
    bool capturing = false;
    int capture_mode = 0;
    NvcudaGraph* capture_graph = nullptr;
    uint64_t capture_id = 0;
    std::mutex mtx;
};

struct NvcudaEvent {
    a770_event_t core_event = nullptr;
    int device = 0;
    unsigned int flags = 0;
    std::mutex mtx;
};

struct NvcudaMemPool {
    a770_mempool_t core_pool = nullptr;
    int device = 0;
    bool is_default = false;
    uint64_t release_threshold = 0;
    uint64_t reserved_mem_current = 0;
    uint64_t reserved_mem_high = 0;
    uint64_t used_mem_current = 0;
    uint64_t used_mem_high = 0;
    int reuse_follow_event = 1;
    int reuse_opportunistic = 1;
    int reuse_internal = 1;
    std::mutex mtx;
};

/* Global registries */
std::mutex g_init_mtx;
std::atomic<bool> g_initialized{false};
std::atomic<uint64_t> g_next_capture_id{1};

std::shared_mutex g_ctx_mtx;
std::unordered_set<NvcudaCtx*> g_contexts;
std::unordered_map<int, NvcudaCtx*> g_primary_ctx;
thread_local std::vector<NvcudaCtx*> tl_ctx_stack;

std::shared_mutex g_mod_mtx;
std::unordered_set<NvcudaModule*> g_modules;
std::unordered_set<NvcudaFunction*> g_functions;
std::unordered_set<NvcudaLibrary*> g_libraries;

std::shared_mutex g_stream_mtx;
std::unordered_set<NvcudaStream*> g_streams;
std::unordered_map<int, NvcudaStream*> g_default_streams;

std::shared_mutex g_event_mtx;
std::unordered_set<NvcudaEvent*> g_events;

std::shared_mutex g_pool_mtx;
std::unordered_set<NvcudaMemPool*> g_pools;
std::unordered_map<int, NvcudaMemPool*> g_default_pools;
std::unordered_map<int, NvcudaMemPool*> g_current_pools;

std::shared_mutex g_graph_mtx;
std::unordered_set<NvcudaGraph*> g_graphs;
std::unordered_set<NvcudaGraphExec*> g_graph_execs;

std::mutex g_host_reg_mtx;
std::unordered_map<void*, unsigned int> g_host_reg_flags;

struct NvcudaArray {
    int device = 0;
    void* dev_ptr = nullptr;
    size_t desc_width = 0;
    size_t desc_height = 0;
    size_t desc_depth = 0;
    size_t eff_width = 1;
    size_t eff_height = 1;
    size_t eff_depth = 1;
    int format = CU_AD_FORMAT_UNSIGNED_INT8;
    unsigned int num_channels = 1;
    unsigned int flags = 0;
    size_t elem_bytes = 1;
    size_t pitch_bytes = 1;
    size_t slice_pitch_bytes = 1;
    size_t total_bytes = 1;
    bool owned_by_mipmap = false;
};

struct NvcudaMipmappedArray {
    int device = 0;
    CUDA_ARRAY3D_DESCRIPTOR base_desc{};
    unsigned int num_levels = 1;
    std::vector<NvcudaArray*> levels;
};

struct NvcudaTexObject {
    int device = 0;
    void* dev_desc_ptr = nullptr;
    A770TexDesc host_desc{};
    CUDA_RESOURCE_DESC res_desc{};
    CUDA_TEXTURE_DESC tex_desc{};
    bool has_view_desc = false;
    CUDA_RESOURCE_VIEW_DESC view_desc{};
};

struct NvcudaSurfObject {
    uint64_t id = 0;
    CUDA_RESOURCE_DESC res_desc{};
};

std::shared_mutex g_array_mtx;
std::unordered_set<NvcudaArray*> g_arrays;
std::unordered_set<NvcudaMipmappedArray*> g_mipmapped_arrays;

std::shared_mutex g_tex_mtx;
std::unordered_map<CUtexObject, NvcudaTexObject*> g_tex_objects;
std::unordered_map<CUsurfObject, NvcudaSurfObject*> g_surf_objects;
std::atomic<uint64_t> g_next_surf_id{1};
std::atomic<uint64_t> g_tex_create_count{0};
std::atomic<uint64_t> g_array_create_count{0};

size_t cu_format_elem_bytes(int fmt) {
    switch (fmt) {
    case CU_AD_FORMAT_UNSIGNED_INT8:
    case CU_AD_FORMAT_SIGNED_INT8:
    case CU_AD_FORMAT_NV12:
        return 1;
    case CU_AD_FORMAT_UNSIGNED_INT16:
    case CU_AD_FORMAT_SIGNED_INT16:
    case CU_AD_FORMAT_HALF:
        return 2;
    case CU_AD_FORMAT_UNSIGNED_INT32:
    case CU_AD_FORMAT_SIGNED_INT32:
    case CU_AD_FORMAT_FLOAT:
        return 4;
    default:
        return 0;
    }
}

uint32_t cu_format_to_a770_fmt(int fmt) {
    switch (fmt) {
    case CU_AD_FORMAT_UNSIGNED_INT8:  return 0u;
    case CU_AD_FORMAT_UNSIGNED_INT16: return 1u;
    case CU_AD_FORMAT_HALF:           return 2u;
    case CU_AD_FORMAT_FLOAT:          return 3u;
    case CU_AD_FORMAT_SIGNED_INT8:    return 4u;
    case CU_AD_FORMAT_SIGNED_INT16:   return 5u;
    case CU_AD_FORMAT_UNSIGNED_INT32: return 6u;
    case CU_AD_FORMAT_SIGNED_INT32:   return 7u;
    default:                          return 0u;
    }
}

NvcudaArray* lookup_live_array(CUarray hArray) {
    if (!hArray) return nullptr;
    auto* a = static_cast<NvcudaArray*>(hArray);
    std::shared_lock<std::shared_mutex> lk(g_array_mtx);
    return (g_arrays.find(a) != g_arrays.end()) ? a : nullptr;
}

NvcudaMipmappedArray* lookup_live_mipmapped_array(CUmipmappedArray hMipmappedArray) {
    if (!hMipmappedArray) return nullptr;
    auto* m = static_cast<NvcudaMipmappedArray*>(hMipmappedArray);
    std::shared_lock<std::shared_mutex> lk(g_array_mtx);
    return (g_mipmapped_arrays.find(m) != g_mipmapped_arrays.end()) ? m : nullptr;
}

struct GlobalPtrRange {
    uintptr_t start = 0;
    uintptr_t end = 0;
    NvcudaModule* mod = nullptr;
};
std::shared_mutex g_global_ptr_mtx;
std::vector<GlobalPtrRange> g_global_ptr_ranges;

void register_global_ptr_range(void* ptr, size_t size, NvcudaModule* mod) {
    if (!ptr || size == 0 || !mod) return;
    std::unique_lock<std::shared_mutex> lk(g_global_ptr_mtx);
    uintptr_t s = reinterpret_cast<uintptr_t>(ptr);
    g_global_ptr_ranges.push_back(GlobalPtrRange{s, s + size, mod});
}

void unregister_global_ptr_ranges_for_module(NvcudaModule* mod) {
    std::unique_lock<std::shared_mutex> lk(g_global_ptr_mtx);
    g_global_ptr_ranges.erase(
        std::remove_if(g_global_ptr_ranges.begin(), g_global_ptr_ranges.end(),
                       [mod](const GlobalPtrRange& r) { return r.mod == mod; }),
        g_global_ptr_ranges.end());
}

void mark_global_written_if_tracked(const void* dst, size_t bytes) {
    if (!dst || bytes == 0) return;
    std::shared_lock<std::shared_mutex> lk(g_global_ptr_mtx);
    if (g_global_ptr_ranges.empty()) return;
    uintptr_t s = reinterpret_cast<uintptr_t>(dst);
    uintptr_t e = s + bytes;
    for (const auto& r : g_global_ptr_ranges) {
        if (s < r.end && e > r.start) {
            r.mod->globals_gen.fetch_add(1, std::memory_order_release);
        }
    }
}

void detect_process_auto_compute_cap(int* out_major, int* out_minor) {
    const auto cc = a770::effective_compute_cap();
    if (out_major) *out_major = cc.first;
    if (out_minor) *out_minor = cc.second;
}

void get_compute_cap(int* out_major, int* out_minor) {
    detect_process_auto_compute_cap(out_major, out_minor);
}

void ensure_ptx_globals_parsed_locked(NvcudaModule* mod) {
    if (!mod || mod->ptx_globals_parsed || !mod->lazy_ptx_buf || mod->lazy_ptx_len == 0) return;
    mod->ptx_globals_parsed = true;
    a770_ptx_global_meta_t* metas = nullptr;
    uint32_t count = 0;
    uint8_t* blob = nullptr;
    size_t blob_size = 0;
    if (a770_ptx_extract_globals(mod->lazy_ptx_buf, mod->lazy_ptx_len, &metas, &count, &blob, &blob_size) == 0) {
        if (metas && count > 0) {
            mod->ptx_globals_meta.assign(metas, metas + count);
        }
        if (blob && blob_size > 0) {
            mod->ptx_globals_blob.assign(blob, blob + blob_size);
        }
    }
    if (metas) a770_ptx_free_buffer(metas);
    if (blob) a770_ptx_free_buffer(blob);
    A770_TRACE("Parsed %zu PTX module globals for lazy mod %p (init_blob=%zu bytes)",
               mod->ptx_globals_meta.size(), mod, mod->ptx_globals_blob.size());
}

void sync_submodule_globals_if_needed(NvcudaFunction* fn, a770_stream_t cs) {
    if (!fn || !fn->module || !fn->module->lazy_ptx) return;
    NvcudaModule* mod = fn->module;
    uint64_t cur_gen = mod->globals_gen.load(std::memory_order_acquire);
    if (cur_gen == fn->synced_globals_gen) return;
    std::lock_guard<std::mutex> mlk(mod->mtx);
    auto sm_it = mod->sub_modules.find(fn->name);
    if (sm_it == mod->sub_modules.end() || !sm_it->second.core_mod) {
        fn->synced_globals_gen = cur_gen;
        return;
    }
    a770_module_t sub_core = sm_it->second.core_mod;
    for (const auto& kv : mod->globals) {
        if (!kv.second.dev_ptr || kv.second.size == 0) continue;
        void* sub_ptr = nullptr;
        size_t sub_sz = 0;
        int grc = a770_module_get_global(sub_core, kv.first.c_str(), &sub_ptr, &sub_sz);
        if (grc == 0 && sub_ptr) {
            size_t copy_sz = (sub_sz > 0 && sub_sz < kv.second.size) ? sub_sz : kv.second.size;
            int crc = a770_memcpy_async(sub_ptr, kv.second.dev_ptr, copy_sz, cudaMemcpyDeviceToDevice, cs);
            A770_TRACE("sync_global('%s' -> '%s'): %p -> %p (%zu B, gen=%llu, rc=%d)",
                       kv.first.c_str(), fn->name.c_str(), kv.second.dev_ptr, sub_ptr, copy_sz,
                       (unsigned long long)cur_gen, crc);
        } else {
            A770_TRACE("sync_global('%s' -> '%s'): get_global rc=%d",
                       kv.first.c_str(), fn->name.c_str(), grc);
        }
    }
    fn->synced_globals_gen = cur_gen;
}

/* Helpers */
CUresult ensure_init() {
    if (g_initialized.load(std::memory_order_acquire)) return CUDA_SUCCESS;
    std::lock_guard<std::mutex> lk(g_init_mtx);
    if (g_initialized.load(std::memory_order_relaxed)) return CUDA_SUCCESS;
    int rc = a770_init();
    if (rc != 0) {
        A770_WARN("a770_init() failed with rc=%d", rc);
        return CUDA_ERROR_NO_DEVICE;
    }
    g_initialized.store(true, std::memory_order_release);
    return CUDA_SUCCESS;
}

bool is_valid_device(int dev) {
    if (ensure_init() != CUDA_SUCCESS) return false;
    int count = a770_device_count();
    return dev >= 0 && dev < count;
}

int current_device() {
    if (!tl_ctx_stack.empty() && tl_ctx_stack.back()) {
        return tl_ctx_stack.back()->device;
    }
    int dev = a770_get_current_device();
    return dev >= 0 ? dev : 0;
}

NvcudaCtx* get_or_create_primary_ctx(int dev) {
    std::unique_lock<std::shared_mutex> lk(g_ctx_mtx);
    auto it = g_primary_ctx.find(dev);
    if (it != g_primary_ctx.end()) return it->second;
    auto* ctx = new NvcudaCtx();
    ctx->device = dev;
    ctx->is_primary = true;
    ctx->ref_count = 0;
    ctx->limits[0] = 1024;
    ctx->limits[1] = 8192;
    ctx->limits[2] = 8 * 1024 * 1024;
    ctx->limits[3] = 2;
    g_primary_ctx[dev] = ctx;
    g_contexts.insert(ctx);
    return ctx;
}

bool is_live_ctx(CUcontext hctx) {
    if (!hctx) return false;
    std::shared_lock<std::shared_mutex> lk(g_ctx_mtx);
    return g_contexts.find(static_cast<NvcudaCtx*>(hctx)) != g_contexts.end();
}

bool is_live_module(CUmodule hmod) {
    if (!hmod) return false;
    std::shared_lock<std::shared_mutex> lk(g_mod_mtx);
    return g_modules.find(static_cast<NvcudaModule*>(hmod)) != g_modules.end();
}

bool is_live_func(CUfunction hfunc) {
    if (!hfunc) return false;
    std::shared_lock<std::shared_mutex> lk(g_mod_mtx);
    return g_functions.find(static_cast<NvcudaFunction*>(hfunc)) != g_functions.end();
}

bool is_live_library(CUlibrary hlib) {
    if (!hlib) return false;
    std::shared_lock<std::shared_mutex> lk(g_mod_mtx);
    return g_libraries.find(static_cast<NvcudaLibrary*>(hlib)) != g_libraries.end();
}

bool is_live_event(CUevent hev) {
    if (!hev) return false;
    std::shared_lock<std::shared_mutex> lk(g_event_mtx);
    return g_events.find(static_cast<NvcudaEvent*>(hev)) != g_events.end();
}

bool is_live_pool(CUmemoryPool hpool) {
    if (!hpool) return false;
    std::shared_lock<std::shared_mutex> lk(g_pool_mtx);
    return g_pools.find(static_cast<NvcudaMemPool*>(hpool)) != g_pools.end();
}

bool snapshot_graph(NvcudaGraph* g, std::vector<std::shared_ptr<GraphNode>>& nodes, int& device_index) {
    std::shared_lock<std::shared_mutex> lk(g_graph_mtx);
    if (g_graphs.find(g) == g_graphs.end()) return false;
    std::lock_guard<std::mutex> glk(g->mtx);
    nodes = g->nodes;
    device_index = g->device_index;
    return true;
}

std::unique_lock<std::mutex> lock_graph_exec(NvcudaGraphExec* ge) {
    std::shared_lock<std::shared_mutex> lk(g_graph_mtx);
    if (g_graph_execs.find(ge) == g_graph_execs.end()) return {};
    /* Keep the handle registered until the instance lock takes over. */
    return std::unique_lock<std::mutex>(ge->mtx);
}

NvcudaStream* get_or_create_default_stream(int dev) {
    std::unique_lock<std::shared_mutex> lk(g_stream_mtx);
    auto it = g_default_streams.find(dev);
    if (it != g_default_streams.end()) return it->second;
    auto* s = new NvcudaStream();
    s->core_stream = a770_get_default_stream(dev);
    s->device = dev;
    s->is_default = true;
    g_default_streams[dev] = s;
    g_streams.insert(s);
    return s;
}

NvcudaStream* resolve_stream_obj(CUstream hStream) {
    uintptr_t v = reinterpret_cast<uintptr_t>(hStream);
    if (v == 0 || v == 1 || v == 2) { /* NULL, CU_STREAM_LEGACY, CU_STREAM_PER_THREAD */
        return get_or_create_default_stream(current_device());
    }
    std::shared_lock<std::shared_mutex> lk(g_stream_mtx);
    auto* s = static_cast<NvcudaStream*>(hStream);
    if (g_streams.find(s) != g_streams.end()) return s;
    return nullptr;
}

a770_stream_t resolve_core_stream(CUstream hStream) {
    /* 0/1/2 map to a real default NvcudaStream object via resolve_stream_obj; nullptr here means invalid/destroyed. */
    NvcudaStream* s = resolve_stream_obj(hStream);
    if (!s || !s->core_stream) return nullptr;
    return s->core_stream;
}

NvcudaMemPool* get_or_create_default_pool(int dev) {
    std::unique_lock<std::shared_mutex> lk(g_pool_mtx);
    auto it = g_default_pools.find(dev);
    if (it != g_default_pools.end()) return it->second;
    a770_mempool_t cp = nullptr;
    if (a770_mempool_get_default(dev, &cp) != 0) return nullptr;
    auto* p = new NvcudaMemPool();
    p->core_pool = cp;
    p->device = dev;
    p->is_default = true;
    g_default_pools[dev] = p;
    g_pools.insert(p);
    if (g_current_pools.find(dev) == g_current_pools.end()) g_current_pools[dev] = p;
    return p;
}

CUresult map_core_err(int rc) {
    if (rc == CUDA_SUCCESS) return CUDA_SUCCESS;
    if (rc == -2) return CUDA_ERROR_OUT_OF_MEMORY;
    if (rc == -1) return CUDA_ERROR_INVALID_VALUE;
    switch (rc) {
        case CUDA_ERROR_INVALID_VALUE:
        case CUDA_ERROR_OUT_OF_MEMORY:
        case CUDA_ERROR_NOT_INITIALIZED:
        case CUDA_ERROR_DEINITIALIZED:
        case CUDA_ERROR_NO_DEVICE:
        case CUDA_ERROR_INVALID_DEVICE:
        case CUDA_ERROR_INVALID_IMAGE:
        case CUDA_ERROR_INVALID_CONTEXT:
        case CUDA_ERROR_CONTEXT_ALREADY_CURRENT:
        case CUDA_ERROR_MAP_FAILED:
        case CUDA_ERROR_ALREADY_MAPPED:
        case CUDA_ERROR_NO_BINARY_FOR_GPU:
        case CUDA_ERROR_INVALID_PTX:
        case CUDA_ERROR_INVALID_GRAPHICS_CONTEXT:
        case CUDA_ERROR_UNSUPPORTED_PTX_VERSION:
        case CUDA_ERROR_INVALID_SOURCE:
        case CUDA_ERROR_FILE_NOT_FOUND:
        case CUDA_ERROR_SHARED_OBJECT_SYMBOL_NOT_FOUND:
        case CUDA_ERROR_SHARED_OBJECT_INIT_FAILED:
        case CUDA_ERROR_INVALID_HANDLE:
        case CUDA_ERROR_NOT_FOUND:
        case CUDA_ERROR_NOT_READY:
        case CUDA_ERROR_ILLEGAL_ADDRESS:
        case CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES:
        case CUDA_ERROR_LAUNCH_TIMEOUT:
        case CUDA_ERROR_LAUNCH_FAILED:
        case CUDA_ERROR_NOT_SUPPORTED:
        case CUDA_ERROR_SYSTEM_NOT_READY:
        case CUDA_ERROR_ASSERT:
            return static_cast<CUresult>(rc);
        default:
            return CUDA_ERROR_UNKNOWN;
    }
}

int mem_kind_from_cu(int srcType, int dstType) {
    bool src_host = (srcType == CU_MEMORYTYPE_HOST);
    bool dst_host = (dstType == CU_MEMORYTYPE_HOST);
    bool src_dev = (srcType == CU_MEMORYTYPE_DEVICE || srcType == CU_MEMORYTYPE_UNIFIED || srcType == CU_MEMORYTYPE_ARRAY);
    bool dst_dev = (dstType == CU_MEMORYTYPE_DEVICE || dstType == CU_MEMORYTYPE_UNIFIED || dstType == CU_MEMORYTYPE_ARRAY);
    if (src_host && dst_host) return cudaMemcpyHostToHost;
    if (src_host && dst_dev) return cudaMemcpyHostToDevice;
    if (src_dev && dst_host) return cudaMemcpyDeviceToHost;
    if (src_dev && dst_dev) return cudaMemcpyDeviceToDevice;
    return cudaMemcpyDefault;
}

/* Determine byte size of a CUDA image passed without explicit size (cuModuleLoadData / cuModuleLoadFatBinary) */
bool sniff_image_size(const void* raw_image, const void** out_ptr, size_t* out_size) {
    if (!raw_image || !out_ptr || !out_size) return false;
    const uint8_t* p = static_cast<const uint8_t*>(raw_image);
    uint32_t magic = 0;
    std::memcpy(&magic, p, sizeof(magic));

    /* Unwrap nvcc __fatBinC_Wrapper_t (0x466243B1) */
    if (magic == 0x466243B1u) {
        const auto* wrap = static_cast<const __fatBinC_Wrapper_t*>(raw_image);
        if (!wrap->data) return false;
        p = static_cast<const uint8_t*>(wrap->data);
        std::memcpy(&magic, p, sizeof(magic));
    }

    /* NVIDIA Fatbin (0xBA55ED50) */
    if (magic == 0xBA55ED50u) {
        uint16_t header_size = 0;
        uint64_t payload_size = 0;
        std::memcpy(&header_size, p + 6, sizeof(header_size));
        std::memcpy(&payload_size, p + 8, sizeof(payload_size));
        if (header_size < 16 || payload_size > (1ULL << 31)) return false;
        *out_ptr = p;
        *out_size = static_cast<size_t>(header_size) + static_cast<size_t>(payload_size);
        return true;
    }

    /* ELF64 image (\x7FELF) */
    if (p[0] == 0x7F && p[1] == 'E' && p[2] == 'L' && p[3] == 'F' && p[4] == 2) {
        uint64_t shoff = 0;
        uint16_t shentsize = 0, shnum = 0;
        std::memcpy(&shoff, p + 40, sizeof(shoff));
        std::memcpy(&shentsize, p + 58, sizeof(shentsize));
        std::memcpy(&shnum, p + 60, sizeof(shnum));
        size_t total = static_cast<size_t>(shoff) + static_cast<size_t>(shentsize) * static_cast<size_t>(shnum);
        if (shentsize >= 64 && shnum > 0 && shnum < 4096) {
            for (uint16_t i = 0; i < shnum; ++i) {
                const uint8_t* sh = p + shoff + static_cast<size_t>(i) * shentsize;
                uint32_t sh_type = 0;
                uint64_t sh_offset = 0, sh_size = 0;
                std::memcpy(&sh_type, sh + 4, sizeof(sh_type));
                std::memcpy(&sh_offset, sh + 24, sizeof(sh_offset));
                std::memcpy(&sh_size, sh + 32, sizeof(sh_size));
                if (sh_type != 8 /* SHT_NOBITS */) {
                    size_t end = static_cast<size_t>(sh_offset + sh_size);
                    if (end > total) total = end;
                }
            }
        }
        if (total == 0) return false;
        *out_ptr = p;
        *out_size = total;
        return true;
    }

    /* Fallback: treat as null-terminated PTX / OpenCL C text (max 64 MB) */
    size_t len = strnlen(reinterpret_cast<const char*>(p), 64ULL * 1024 * 1024);
    if (len == 0) return false;
    *out_ptr = p;
    *out_size = len + 1;
    return true;
}

static bool is_ocl_marker_text(const char* data, size_t size) {
    if (!data || size < 18) return false;
    size_t i = 0;
    if (size >= 3 &&
        static_cast<uint8_t>(data[0]) == 0xEF &&
        static_cast<uint8_t>(data[1]) == 0xBB &&
        static_cast<uint8_t>(data[2]) == 0xBF) {
        i = 3;
    }
    while (i < size && (data[i] == ' ' || data[i] == '\t' || data[i] == '\r' || data[i] == '\n')) ++i;
    const char* m1 = "/* A770_OCL_SOURCE */";
    const char* m2 = "/*A770_OCL_SOURCE*/";
    const size_t n1 = 21;
    const size_t n2 = 19;
    return (size - i >= n1 && std::memcmp(data + i, m1, n1) == 0) ||
           (size - i >= n2 && std::memcmp(data + i, m2, n2) == 0);
}

struct PtxImgForRetry {
    a770_compiled_module_t m = nullptr;
    bool empty() const { return m == nullptr; }
};

template <typename RawCompileFn>
int nvcuda_compile_and_load_module_retry(int dev, RawCompileFn&& raw_compile, int compile_fail_rc,
                                         a770_compiled_module_t* out_ptx, a770_module_t* out_core) {
    if (!out_ptx || !out_core) return CUDA_ERROR_INVALID_VALUE;
    *out_ptx = nullptr;
    *out_core = nullptr;

    std::vector<a770_compiled_module_t> created;
    std::map<std::string, PtxImgForRetry> local_images;
    const std::string local_key = "module";
    const std::set<int64_t> recoverable_ze = {
        static_cast<int64_t>(0x7800000Fu),
        static_cast<int64_t>(0x70000004u),
        static_cast<int64_t>(0x78000018u),
        static_cast<int64_t>(0x78000002u),
    };
    int loader_calls = 0, compile_calls = 0;
    bool cache_hit = false;

    auto compile_fn = [&]() -> PtxImgForRetry {
        const bool force = (compile_calls > 1);
        char ebuf[1024] = {0};
        a770_compiled_module_t m = nullptr;
        int crc = raw_compile(force, &m, ebuf, sizeof(ebuf));
        if (crc != 0 || !m) {
            throw std::runtime_error("compile failed");
        }
        created.push_back(m);
        return PtxImgForRetry{m};
    };

    auto loader_fn = [&](const PtxImgForRetry& img) -> std::optional<a770_module_t> {
        const void* bin = nullptr;
        size_t bsz = 0;
        int is_spv = 0;
        int grc = a770_compiled_get_binary(img.m, &bin, &bsz, &is_spv);
        if (grc != 0 || !bin || bsz == 0) {
            throw std::runtime_error("compiled module returned empty binary");
        }
        uint32_t raw_ze = 0xFFFFFFFFu;
        a770_module_t core = nullptr;
        int mrc = a770_module_create_from_binary_ex(dev, bin, bsz, is_spv, nullptr, &raw_ze, &core);
        if (mrc == 0 && core) {
            return std::optional<a770_module_t>(core);
        }
        if (core) a770_module_destroy(core);
        throw a770::ModuleLoadError(static_cast<int64_t>(raw_ze));
    };

    auto destroy_non_winner_ptx = [&](a770_compiled_module_t keep) {
        for (size_t i = 0; i < created.size(); ++i) {
            if (created[i] && created[i] != keep) a770_compiled_destroy(created[i]);
        }
        created.clear();
    };

    try {
        a770_module_t core = a770::run_module_load_with_retry<PtxImgForRetry, a770_module_t>(
            local_images, local_key, compile_fn, loader_fn, recoverable_ze, loader_calls, compile_calls, &cache_hit);
        a770_compiled_module_t winner = nullptr;
        auto it = local_images.find(local_key);
        if (it != local_images.end()) winner = it->second.m;
        if (!core || !winner) {
            if (core) a770_module_destroy(core);
            destroy_non_winner_ptx(nullptr);
            return compile_fail_rc;
        }
        destroy_non_winner_ptx(winner);
        *out_ptx = winner;
        *out_core = core;
        return CUDA_SUCCESS;
    } catch (const a770::ModuleLoadError& e) {
        A770_WARN("zeModuleCreate failed after selective cache retry (raw ze_result=0x%llx, loader_calls=%d)",
                  (unsigned long long)e.code, loader_calls);
        if (loader_calls < 2) A770_WARN("module load failed without retry on non-recoverable raw code");
        destroy_non_winner_ptx(nullptr);
        return CUDA_ERROR_INVALID_IMAGE;
    } catch (...) {
        destroy_non_winner_ptx(nullptr);
        return compile_fail_rc;
    }
}


struct TargetSmTls {
    int32_t sm[64];
    uint64_t token[64];
    uint32_t depth;
};
static_assert(offsetof(TargetSmTls, sm) == 0);
static_assert(offsetof(TargetSmTls, token) == 256);
static_assert(offsetof(TargetSmTls, depth) == 768);
static_assert(sizeof(TargetSmTls) == 776);

thread_local TargetSmTls g_target_tls{};
std::atomic<uint64_t> g_target_next_token{0};
std::atomic<uint64_t> g_target_next_module_seq{0};
std::atomic<uint64_t> g_target_stats[8]{};

int target_tls_push_impl(int32_t target_sm, uint64_t* out_token) {
    if (!out_token || !a770_inline_valid_explicit_sm(target_sm) || g_target_tls.depth >= 64) return 1;
    uint64_t cur = g_target_next_token.load(std::memory_order_relaxed);
    uint64_t next_val = 0;
    for (;;) {
        if (cur == UINT64_MAX) return 1;
        next_val = cur + 1;
        if (g_target_next_token.compare_exchange_weak(cur, next_val, std::memory_order_relaxed, std::memory_order_relaxed)) break;
    }
    const uint32_t d = g_target_tls.depth;
    g_target_tls.sm[d] = target_sm;
    g_target_tls.token[d] = next_val;
    g_target_tls.depth = d + 1;
    *out_token = next_val;
    return 0;
}

int target_tls_pop_impl(uint64_t token) {
    const uint32_t d = g_target_tls.depth;
    if (token == 0 || d == 0 || g_target_tls.token[d - 1] != token) return 1;
    g_target_tls.depth = d - 1;
    return 0;
}

int target_tls_current_impl(int32_t* out_sm, uint32_t* out_depth) {
    if (!out_sm && !out_depth) return 1;
    const uint32_t d = g_target_tls.depth;
    if (out_sm) *out_sm = (d == 0) ? 0 : g_target_tls.sm[d - 1];
    if (out_depth) *out_depth = d;
    return 0;
}

int target_resolve_sm_pure_impl(
    int32_t explicit_sm, int32_t has_explicit, int32_t env_sm, int32_t has_env,
    int32_t tls_sm, int32_t has_tls, int32_t cc_sm, int32_t* out_sm, int32_t* out_source)
{
    if (!out_sm || !out_source) return 1;
    if ((has_explicit != 0 && has_explicit != 1) ||
        (has_env != 0 && has_env != 1) ||
        (has_tls != 0 && has_tls != 1)) return 1;
    if (cc_sm <= 0) return 1;
    if (has_explicit && !a770_inline_valid_explicit_sm(explicit_sm)) return 1;
    if (has_tls && !a770_inline_valid_explicit_sm(tls_sm)) return 1;

    int32_t sm = cc_sm;
    int32_t source = 4;
    if (has_explicit) {
        sm = explicit_sm;
        source = 1;
    } else if (has_env) {
        sm = env_sm;
        source = 2;
    } else if (has_tls) {
        sm = tls_sm;
        source = 3;
    }
    *out_sm = sm;
    *out_source = source;
    return 0;
}

struct ScopedTargetSm {
    uint32_t entry_depth = 0;
    uint64_t token = 0;
    bool armed = false;
    explicit ScopedTargetSm(int32_t target_sm) noexcept {
        entry_depth = g_target_tls.depth;
        if (target_tls_push_impl(target_sm, &token) == 0) armed = true;
    }
    ~ScopedTargetSm() noexcept {
        if (armed && g_target_tls.depth != entry_depth) {
            g_target_tls.depth = entry_depth;
        }
    }
    ScopedTargetSm(const ScopedTargetSm&) = delete;
    ScopedTargetSm& operator=(const ScopedTargetSm&) = delete;
};

/* Module loading from PTX / fatbin / ELF */
CUresult load_module_from_bytes(int dev, const void* data, size_t size, CUmodule* out_mod, int32_t explicit_target_sm = 0) {
    if (!data || size == 0 || !out_mod) return CUDA_ERROR_INVALID_VALUE;
    if (!is_valid_device(dev)) return CUDA_ERROR_INVALID_DEVICE;
    if (explicit_target_sm != 0 && !a770_inline_valid_explicit_sm(explicit_target_sm)) return CUDA_ERROR_INVALID_VALUE;

    const int32_t has_explicit = explicit_target_sm > 0 ? 1 : 0;
    const std::string raw_env = a770::read_process_env("CUDA_A770_PTX_TARGET_SM");
    int env_sm_parsed = 0;
    const int32_t has_env = (!raw_env.empty() && a770::parse_sm_string(raw_env, env_sm_parsed)) ? 1 : 0;
    int32_t tls_sm = 0;
    uint32_t tls_depth = 0;
    target_tls_current_impl(&tls_sm, &tls_depth);
    const int32_t cc_sm = a770::effective_compute_cap_sm();
    int32_t sel_sm = 0, source = 0;
    g_target_stats[0].fetch_add(1, std::memory_order_relaxed);
    if (target_resolve_sm_pure_impl(explicit_target_sm, has_explicit, env_sm_parsed, has_env,
                                    tls_sm, tls_depth != 0 ? 1 : 0, cc_sm, &sel_sm, &source) != 0) {
        return CUDA_ERROR_INVALID_VALUE;
    }

    int32_t mod_ptx_ver = 0, mod_ptx_arch = 0;
    /* Try extracting PTX first: large or multi-entry fatbins (e.g. ggml-cuda.dll)
     * defer compilation to cuModuleGetFunction via single-entry PTX slicing. */
    char err_buf[4096]{};
    {
        char* ptx_buf = nullptr;
        size_t ptx_len = 0;
        int has_sass_only = 0;
        int ex_rc = a770_fatbin_extract_ptx_for_target(data, size, sel_sm, &ptx_buf, &ptx_len, &has_sass_only, err_buf, sizeof(err_buf));
        if (ex_rc == 0 && ptx_buf && ptx_len > 0) {
            if (!is_ocl_marker_text(ptx_buf, ptx_len)) {
                (void)a770_ptx_parse_metadata(ptx_buf, ptx_len, &mod_ptx_ver, &mod_ptx_arch);
            }
            bool use_lazy = false;
            uint32_t entry_cnt = 0;
            if (!is_ocl_marker_text(ptx_buf, ptx_len)) {
                use_lazy = (ptx_len > 65536u);
                if (!use_lazy) {
                    entry_cnt = a770_ptx_count_entries(ptx_buf, ptx_len);
                    use_lazy = (entry_cnt > 4u);
                }
            }
            if (use_lazy) {
                const uint64_t seq = g_target_next_module_seq.fetch_add(1, std::memory_order_relaxed) + 1;
                auto* mod = new NvcudaModule();
                mod->device = dev;
                mod->lazy_ptx = true;
                mod->selected_target_sm = sel_sm;
                mod->target_sm_source = source;
                mod->selected_ptx_version = static_cast<uint32_t>(mod_ptx_ver > 0 ? mod_ptx_ver : 0);
                mod->selected_ptx_arch = static_cast<uint32_t>(mod_ptx_arch > 0 ? mod_ptx_arch : 0);
                mod->module_seq = seq;
                mod->lazy_ptx_buf = ptx_buf;
                mod->lazy_ptx_len = ptx_len;
                {
                    std::unique_lock<std::shared_mutex> lk(g_mod_mtx);
                    g_modules.insert(mod);
                }
                g_target_stats[1].fetch_add(1, std::memory_order_relaxed);
                *out_mod = mod;
                A770_TRACE("Module loaded LAZY (%p): dev=%d src=%zu ptx=%zu entries=%u",
                           mod, dev, size, ptx_len, entry_cnt);
                if (a770::read_process_env("CUDA_A770_TARGET_SM_TRACE") == "1") {
                    std::fprintf(stderr,
                                 "XLUDA_TARGET module=%llu target_sm=%d source=%d ptx_arch=%u ptx_ver=%u lazy=%d\n",
                                 static_cast<unsigned long long>(seq), sel_sm, source,
                                 mod->selected_ptx_arch, mod->selected_ptx_version, 1);
                }
                return CUDA_SUCCESS;
            }
        }
        if (ptx_buf) a770_ptx_free_buffer(ptx_buf);
        if (ex_rc != 0 && has_sass_only) {
            A770_WARN("a770_fatbin_extract_ptx failed (SASS-only, size=%zu): %s", size, err_buf);
            return CUDA_ERROR_NO_BINARY_FOR_GPU;
        }
        err_buf[0] = '\0';
    }

    const char* ocloc_dev = a770_get_ocloc_device_name(dev);
    a770_compiled_module_t ptx_mod = nullptr;
    a770_module_t core_mod = nullptr;
    int rc = nvcuda_compile_and_load_module_retry(
        dev,
        [&](bool force, a770_compiled_module_t* out_m, char* ebuf, size_t ecap) -> int {
            return a770_ptx_compile_image_for_target(data, size, ocloc_dev ? ocloc_dev : "dg2", 0, nullptr,
                                                     sel_sm, out_m, ebuf, ecap,
                                                     force ? A770_PTX_COMPILE_FLAG_FORCE_RECOMPILE : 0);
        },
        CUDA_ERROR_NO_BINARY_FOR_GPU, &ptx_mod, &core_mod);
    if (rc != 0) {
        A770_WARN("module compile/create failed after retry policy (rc=%d, size=%zu)", rc, size);
        return rc;
    }

    const uint64_t seq = g_target_next_module_seq.fetch_add(1, std::memory_order_relaxed) + 1;
    auto* mod = new NvcudaModule();
    mod->device = dev;
    mod->core_mod = core_mod;
    mod->ptx_mod = ptx_mod;
    mod->selected_target_sm = sel_sm;
    mod->target_sm_source = source;
    mod->selected_ptx_version = static_cast<uint32_t>(mod_ptx_ver > 0 ? mod_ptx_ver : 0);
    mod->selected_ptx_arch = static_cast<uint32_t>(mod_ptx_arch > 0 ? mod_ptx_arch : 0);
    mod->module_seq = seq;

    {
        std::unique_lock<std::shared_mutex> lk(g_mod_mtx);
        g_modules.insert(mod);
    }
    g_target_stats[1].fetch_add(1, std::memory_order_relaxed);
    *out_mod = mod;
    if (a770::read_process_env("CUDA_A770_TARGET_SM_TRACE") == "1") {
        std::fprintf(stderr,
                     "XLUDA_TARGET module=%llu target_sm=%d source=%d ptx_arch=%u ptx_ver=%u lazy=%d\n",
                     static_cast<unsigned long long>(seq), sel_sm, source,
                     mod->selected_ptx_arch, mod->selected_ptx_version, 0);
    }
    size_t bin_size = 0;
    { const void* _bd = nullptr; int _bi = 0; a770_compiled_get_binary(ptx_mod, &_bd, &bin_size, &_bi); }
    A770_TRACE("Module loaded (%p): dev=%d src=%zu bin=%zu cache_hit=%d kernels=%u",
               mod, dev, size, bin_size, a770_compiled_was_cache_hit(ptx_mod),
               a770_compiled_kernel_count(ptx_mod));
    return CUDA_SUCCESS;
}

/* Unpack kernelParams or extra buffer (CU_LAUNCH_PARAM_BUFFER_POINTER / SIZE / END) */
void unpack_kernel_args(
    NvcudaFunction* fn,
    void** kernelParams,
    void** extra,
    std::vector<const void*>& arg_ptrs,
    std::vector<size_t>& arg_sizes,
    int& uses_dyn_smem)
{
    arg_ptrs.clear();
    arg_sizes.clear();
    uses_dyn_smem = fn->has_meta ? (fn->meta.uses_dynamic_smem ? 1 : 0) : 0;

    if (kernelParams) {
        uint32_t count = 0;
        if (fn->has_meta) {
            count = fn->meta.num_params;
        } else {
            count = fn->num_args;
            if (uses_dyn_smem && count > 0) count--;
        }
        if (count > A770_MAX_KERNEL_PARAMS) count = A770_MAX_KERNEL_PARAMS;
        arg_ptrs.reserve(count);
        arg_sizes.reserve(count);
        for (uint32_t i = 0; i < count; ++i) {
            size_t sz = (fn->has_meta && fn->meta.arg_sizes[i] > 0)
                            ? static_cast<size_t>(fn->meta.arg_sizes[i])
                            : sizeof(uint64_t);
            arg_ptrs.push_back(kernelParams[i]);
            arg_sizes.push_back(sz);
        }
        return;
    }

    if (extra) {
        const uint8_t* buf_ptr = nullptr;
        size_t buf_size = 0;
        for (int i = 0; i < 64; ++i) {
            void* tag = extra[i];
            if (tag == CU_LAUNCH_PARAM_END) break;
            if (tag == CU_LAUNCH_PARAM_BUFFER_POINTER && i + 1 < 64) {
                buf_ptr = static_cast<const uint8_t*>(extra[++i]);
            } else if (tag == CU_LAUNCH_PARAM_BUFFER_SIZE && i + 1 < 64) {
                if (extra[++i]) {
                    buf_size = *static_cast<const size_t*>(extra[i]);
                }
            }
        }

        if (buf_ptr && buf_size > 0) {
            if (fn->has_meta && fn->meta.num_params > 0) {
                uint32_t count = std::min<uint32_t>(fn->meta.num_params, A770_MAX_KERNEL_PARAMS);
                arg_ptrs.reserve(count);
                arg_sizes.reserve(count);
                for (uint32_t i = 0; i < count; ++i) {
                    size_t off = fn->meta.arg_offsets[i];
                    size_t sz = fn->meta.arg_sizes[i];
                    if (sz == 0) sz = sizeof(uint64_t);
                    if (off + sz > buf_size) {
                        A770_WARN("extra buffer underflow for kernel '%s' arg %u (off=%zu sz=%zu buf=%zu)",
                                  fn->name.c_str(), i, off, sz, buf_size);
                        if (off < buf_size) {
                            sz = buf_size - off;
                        } else {
                            arg_ptrs.push_back(nullptr);
                            arg_sizes.push_back(sz);
                            continue;
                        }
                    }
                    arg_ptrs.push_back(buf_ptr + off);
                    arg_sizes.push_back(sz);
                }
            } else if (fn->num_args > 0) {
                uint32_t count = fn->num_args;
                if (uses_dyn_smem && count > 0) count--;
                if (count == 1) {
                    arg_ptrs.push_back(buf_ptr);
                    arg_sizes.push_back(buf_size);
                } else {
                    size_t off = 0;
                    for (uint32_t i = 0; i < count && off < buf_size; ++i) {
                        size_t sz = std::min<size_t>(sizeof(uint64_t), buf_size - off);
                        arg_ptrs.push_back(buf_ptr + off);
                        arg_sizes.push_back(sz);
                        off += sz;
                    }
                }
            }
        }
    }
}

static bool graph_device_range(const void* ptr, size_t bytes, int device_index) {
    a770_ptr_info_t info{};
    if (!ptr || !bytes || a770_query_pointer(ptr, &info) != CUDA_SUCCESS ||
        info.kind != A770_MEM_DEVICE || info.device_index != device_index ||
        !info.base_ptr || bytes > info.size) return false;
    uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    uintptr_t base = reinterpret_cast<uintptr_t>(info.base_ptr);
    return addr >= base && addr - base <= info.size - bytes;
}

static size_t graph_memset_bytes(const GraphNode& n) {
    const int elem = n.memset_elem_size;
    if ((elem != 1 && elem != 2 && elem != 4) || n.memset_count > SIZE_MAX / elem) return 0;
    return n.memset_count * elem;
}

static void graph_kernel_arg_ptrs(const GraphNode& n, std::vector<const void*>& ptrs) {
    ptrs.reserve(n.arg_data.size());
    for (const auto& arg : n.arg_data) {
        ptrs.push_back(arg.empty() ? nullptr : static_cast<const void*>(arg.data()));
    }
}

static bool try_build_gpu_graph_exec(const std::vector<std::shared_ptr<GraphNode>>& nodes,
                                     int device_index, a770_graph_exec_t* out_exec) {
    if (nodes.empty()) return false;
    std::vector<a770_l0_graph_node_desc_t> descs;
    descs.reserve(nodes.size());
    std::vector<std::vector<const void*>> ptr_rows(nodes.size());
    std::shared_lock<std::shared_mutex> mlk(g_mod_mtx);
    for (size_t i = 0; i < nodes.size(); ++i) {
        const auto& n = nodes[i];
        if (!n) return false;
        a770_l0_graph_node_desc_t desc{};
        switch (n->type) {
        case CU_GRAPH_NODE_TYPE_KERNEL: {
            if (!n->func || g_functions.find(n->func) == g_functions.end() || !n->func->core_kernel ||
                n->arg_data.size() != n->arg_sizes.size() || n->arg_data.size() > UINT32_MAX ||
                !n->gx || !n->gy || !n->gz || !n->bx || !n->by || !n->bz) return false;
            auto* mod = n->func->module;
            if (mod && mod->device != device_index) return false;
            /* Lazy submodules with mutable globals need a sync before each kernel. */
            if (mod && mod->lazy_ptx && mod->globals_gen.load(std::memory_order_acquire)) return false;
            auto& ptrs = ptr_rows[i];
            graph_kernel_arg_ptrs(*n, ptrs);
            desc.type = A770_L0_GNODE_KERNEL;
            desc.kernel = n->func->core_kernel;
            desc.grid_x = n->gx; desc.grid_y = n->gy; desc.grid_z = n->gz;
            desc.block_x = n->bx; desc.block_y = n->by; desc.block_z = n->bz;
            desc.shared_mem_bytes = n->smem;
            desc.num_args = static_cast<uint32_t>(ptrs.size());
            desc.has_dynamic_smem_arg = n->uses_dynamic_smem;
            desc.arg_ptrs = ptrs.empty() ? nullptr : ptrs.data();
            desc.arg_sizes = n->arg_sizes.empty() ? nullptr : n->arg_sizes.data();
            break;
        }
        case CU_GRAPH_NODE_TYPE_MEMCPY:
            /* Host transfers must read current host data on every replay. */
            if (n->kind != cudaMemcpyDeviceToDevice && n->kind != cudaMemcpyDefault) return false;
            if (!graph_device_range(n->dst, n->bytes, device_index) ||
                !graph_device_range(n->src, n->bytes, device_index)) return false;
            desc.type = A770_L0_GNODE_MEMCPY;
            desc.dst = n->dst;
            desc.src = n->src;
            desc.bytes = n->bytes;
            desc.kind = n->kind;
            break;
        case CU_GRAPH_NODE_TYPE_MEMSET:
            desc.bytes = graph_memset_bytes(*n);
            if (!graph_device_range(n->dst, desc.bytes, device_index)) return false;
            desc.type = A770_L0_GNODE_MEMSET;
            desc.dst = n->dst;
            desc.memset_val = n->memset_val;
            desc.memset_elem_size = n->memset_elem_size;
            desc.memset_count = n->memset_count;
            break;
        default:
            return false;
        }
        if (desc.dst) {
            /* Writes to lazy globals must advance globals_gen on each replay. */
            std::shared_lock<std::shared_mutex> glk(g_global_ptr_mtx);
            uintptr_t dst = reinterpret_cast<uintptr_t>(desc.dst);
            for (const auto& r : g_global_ptr_ranges) {
                if (r.mod->lazy_ptx && dst < r.end && (dst >= r.start || desc.bytes > r.start - dst)) return false;
            }
        }
        descs.push_back(desc);
    }

    int rc = a770_graph_exec_create(device_index, descs.data(), descs.size(), out_exec);
    if (rc == CUDA_SUCCESS) return true;
    A770_WARN("a770_graph_exec_create failed (rc=%d), using per-node replay", rc);
    *out_exec = nullptr;
    return false;
}

int exec_graph_node(const GraphNode& n, a770_stream_t stream) {
    switch (n.type) {
    case CU_GRAPH_NODE_TYPE_KERNEL: {
        std::shared_lock<std::shared_mutex> mlk(g_mod_mtx);
        if (g_functions.find(n.func) == g_functions.end() || !n.func->core_kernel) return CUDA_ERROR_INVALID_HANDLE;
        if (n.arg_data.size() != n.arg_sizes.size()) return CUDA_ERROR_INVALID_VALUE;
        std::vector<const void*> ptrs;
        graph_kernel_arg_ptrs(n, ptrs);
        sync_submodule_globals_if_needed(n.func, stream);
        return map_core_err(a770_kernel_launch(
            n.func->core_kernel,
            n.gx, n.gy, n.gz,
            n.bx, n.by, n.bz,
            n.smem,
            stream,
            ptrs.empty() ? nullptr : ptrs.data(),
            n.arg_sizes.empty() ? nullptr : n.arg_sizes.data(),
            static_cast<uint32_t>(ptrs.size()),
            n.uses_dynamic_smem));
    }
    case CU_GRAPH_NODE_TYPE_MEMCPY:
        mark_global_written_if_tracked(n.dst, n.bytes);
        return map_core_err(a770_memcpy_async(n.dst, n.src, n.bytes, n.kind, stream));
    case CU_GRAPH_NODE_TYPE_MEMSET: {
        size_t bytes = graph_memset_bytes(n);
        if (!bytes) return CUDA_ERROR_INVALID_VALUE;
        mark_global_written_if_tracked(n.dst, bytes);
        if (n.memset_elem_size == 1) {
            return map_core_err(a770_memset_async(n.dst, static_cast<uint8_t>(n.memset_val), n.memset_count, stream));
        } else if (n.memset_elem_size == 2) {
            return map_core_err(a770_memset_d16_async(n.dst, static_cast<uint16_t>(n.memset_val), n.memset_count, stream));
        }
        return map_core_err(a770_memset_d32_async(n.dst, n.memset_val, n.memset_count, stream));
    }
    case CU_GRAPH_NODE_TYPE_HOST: {
        if (!n.host_fn) return CUDA_ERROR_INVALID_VALUE;
        int rc = a770_stream_synchronize(stream);
        if (rc != CUDA_SUCCESS) return map_core_err(rc);
        n.host_fn(n.user_data);
        return CUDA_SUCCESS;
    }
    case CU_GRAPH_NODE_TYPE_EVENT_RECORD:
    case CU_GRAPH_NODE_TYPE_WAIT_EVENT: {
        std::shared_lock<std::shared_mutex> elk(g_event_mtx);
        if (g_events.find(n.event) == g_events.end() || !n.event->core_event) return CUDA_ERROR_INVALID_HANDLE;
        if (n.type == CU_GRAPH_NODE_TYPE_EVENT_RECORD) {
            return map_core_err(a770_event_record(n.event->core_event, stream));
        }
        return map_core_err(a770_stream_wait_event(stream, n.event->core_event));
    }
    default:
        break;
    }
    return CUDA_SUCCESS;
}

/* =========================================================================
 * CUDA Runtime Internal Export Tables (cuGetExportTable)
 * UUID-matched tables + INTEGRITY_CHECK hash (ported from ZLUDA dark_api)
 * ========================================================================= */
namespace dark_api {

static alignas(64) uint8_t g_unknown_buf1[4096] = {};
static alignas(64) uint8_t g_unknown_buf2[256] = {};

struct ClsEntry {
    void* value = nullptr;
    void (*dtor_cb)(CUcontext, void*, void*) = nullptr;
};
static std::mutex g_cls_mtx;
static std::unordered_map<uintptr_t, std::unordered_map<uintptr_t, ClsEntry>> g_cls_map;

struct HeapAllocRecord {
    size_t x = 0;
    size_t y = 0;
};

static constexpr uint8_t kPass1Result[16] = {
    0x14, 0x6A, 0xDD, 0xAE, 0x53, 0xA9, 0xA7, 0x52,
    0xAA, 0x08, 0x41, 0x36, 0x0B, 0xF5, 0x5A, 0x9F,
};

static constexpr uint8_t kMixingTable[256] = {
    0x29, 0x2E, 0x43, 0xC9, 0xA2, 0xD8, 0x7C, 0x01, 0x3D, 0x36, 0x54, 0xA1, 0xEC, 0xF0, 0x06, 0x13,
    0x62, 0xA7, 0x05, 0xF3, 0xC0, 0xC7, 0x73, 0x8C, 0x98, 0x93, 0x2B, 0xD9, 0xBC, 0x4C, 0x82, 0xCA,
    0x1E, 0x9B, 0x57, 0x3C, 0xFD, 0xD4, 0xE0, 0x16, 0x67, 0x42, 0x6F, 0x18, 0x8A, 0x17, 0xE5, 0x12,
    0xBE, 0x4E, 0xC4, 0xD6, 0xDA, 0x9E, 0xDE, 0x49, 0xA0, 0xFB, 0xF5, 0x8E, 0xBB, 0x2F, 0xEE, 0x7A,
    0xA9, 0x68, 0x79, 0x91, 0x15, 0xB2, 0x07, 0x3F, 0x94, 0xC2, 0x10, 0x89, 0x0B, 0x22, 0x5F, 0x21,
    0x80, 0x7F, 0x5D, 0x9A, 0x5A, 0x90, 0x32, 0x27, 0x35, 0x3E, 0xCC, 0xE7, 0xBF, 0xF7, 0x97, 0x03,
    0xFF, 0x19, 0x30, 0xB3, 0x48, 0xA5, 0xB5, 0xD1, 0xD7, 0x5E, 0x92, 0x2A, 0xAC, 0x56, 0xAA, 0xC6,
    0x4F, 0xB8, 0x38, 0xD2, 0x96, 0xA4, 0x7D, 0xB6, 0x76, 0xFC, 0x6B, 0xE2, 0x9C, 0x74, 0x04, 0xF1,
    0x45, 0x9D, 0x70, 0x59, 0x64, 0x71, 0x87, 0x20, 0x86, 0x5B, 0xCF, 0x65, 0xE6, 0x2D, 0xA8, 0x02,
    0x1B, 0x60, 0x25, 0xAD, 0xAE, 0xB0, 0xB9, 0xF6, 0x1C, 0x46, 0x61, 0x69, 0x34, 0x40, 0x7E, 0x0F,
    0x55, 0x47, 0xA3, 0x23, 0xDD, 0x51, 0xAF, 0x3A, 0xC3, 0x5C, 0xF9, 0xCE, 0xBA, 0xC5, 0xEA, 0x26,
    0x2C, 0x53, 0x0D, 0x6E, 0x85, 0x28, 0x84, 0x09, 0xD3, 0xDF, 0xCD, 0xF4, 0x41, 0x81, 0x4D, 0x52,
    0x6A, 0xDC, 0x37, 0xC8, 0x6C, 0xC1, 0xAB, 0xFA, 0x24, 0xE1, 0x7B, 0x08, 0x0C, 0xBD, 0xB1, 0x4A,
    0x78, 0x88, 0x95, 0x8B, 0xE3, 0x63, 0xE8, 0x6D, 0xE9, 0xCB, 0xD5, 0xFE, 0x3B, 0x00, 0x1D, 0x39,
    0xF2, 0xEF, 0xB7, 0x0E, 0x66, 0x58, 0xD0, 0xE4, 0xA6, 0x77, 0x72, 0xF8, 0xEB, 0x75, 0x4B, 0x0A,
    0x31, 0x44, 0x50, 0xB4, 0x8F, 0xED, 0x1F, 0x1A, 0xDB, 0x99, 0x8D, 0x33, 0x9F, 0x11, 0x83, 0x14,
};

struct Pass3Input {
    uint32_t driver_version;
    uint32_t version;
    uint32_t current_process;
    uint32_t current_thread;
    const void* cudart_table;
    const void* integrity_check_table;
    const void* fn_address;
    uint64_t unix_seconds;
};
static_assert(sizeof(Pass3Input) == 48, "Pass3Input layout mismatch");

struct DeviceHashInfo {
    CUuuid guid;
    int32_t pci_domain;
    int32_t pci_bus;
    int32_t pci_device;
};
static_assert(sizeof(DeviceHashInfo) == 28, "DeviceHashInfo layout mismatch");

static inline void integrity_single_pass(uint8_t acc[66], uint8_t b) {
    uint8_t idx = acc[0x40];
    acc[idx + 0x10] = b;
    acc[idx + 0x20] = static_cast<uint8_t>(acc[idx] ^ b);
    uint8_t t4 = kMixingTable[static_cast<uint8_t>(b ^ acc[0x41])];
    uint8_t t1 = static_cast<uint8_t>(t4 ^ acc[idx + 0x30]);
    acc[idx + 0x30] = t1;
    acc[0x41] = t1;
    uint8_t next_idx = static_cast<uint8_t>((idx + 1u) & 0x0Fu);
    acc[0x40] = next_idx;
    if (next_idx != 0) return;

    uint8_t r = 0x29;
    uint8_t round = 0;
    for (;;) {
        r = static_cast<uint8_t>(r ^ acc[0]);
        acc[0] = r;
        for (size_t k = 1; k < 0x30; ++k) {
            r = static_cast<uint8_t>(acc[k] ^ kMixingTable[r]);
            acc[k] = r;
        }
        r = static_cast<uint8_t>(r + round);
        round = static_cast<uint8_t>(round + 1u);
        if (round == 0x12) break;
        r = kMixingTable[r];
    }
}

static inline void hash_pass_bytes(uint8_t acc[66], const void* ptr, size_t len, uint8_t xor_mask) {
    const auto* p = static_cast<const uint8_t*>(ptr);
    for (size_t i = 0; i < len; ++i) {
        integrity_single_pass(acc, static_cast<uint8_t>(p[i] ^ xor_mask));
    }
}

static inline void pass5(uint8_t acc[66], uint64_t out[2]) {
    uint8_t pad = static_cast<uint8_t>(16u - acc[64]);
    for (uint8_t i = 0; i < pad; ++i) integrity_single_pass(acc, pad);
    for (size_t i = 0x30; i < 0x40; ++i) integrity_single_pass(acc, acc[i]);
    std::memcpy(&out[0], &acc[0], sizeof(uint64_t));
    std::memcpy(&out[1], &acc[8], sizeof(uint64_t));
}

/* Forward declarations for tables referenced inside integrity_check */
extern uintptr_t g_cudart_interface[13];
extern uintptr_t g_integrity_check[3];

extern "C" {
CUresult cuModuleLoadData(CUmodule* module, const void* image);
CUresult cuDevicePrimaryCtxRetain(CUcontext* pctx, CUdevice dev);
CUresult cuDevicePrimaryCtxSetFlags_v2(CUdevice dev, unsigned int flags);
CUresult cuCtxGetCurrent(CUcontext* pctx);
CUresult cuCtxCreate_v2(CUcontext* pctx, unsigned int flags, CUdevice dev);
CUresult cuDriverGetVersion(int* driverVersion);
CUresult cuDeviceGetCount(int* count);
CUresult cuDeviceGetUuid_v2(CUuuid* uuid, CUdevice dev);
CUresult cuDeviceGetAttribute(int* pi, int attrib, CUdevice dev);
}

static CUresult get_module_from_cubin(CUmodule* mod, const void* fatbinc_wrapper) {
    if (!mod || !fatbinc_wrapper) return CUDA_ERROR_INVALID_VALUE;
    return cuModuleLoadData(mod, fatbinc_wrapper);
}
static CUresult cudart_interface_fn2(CUcontext* pctx, CUdevice dev) {
    if (!pctx) return CUDA_ERROR_INVALID_VALUE;
    return cuDevicePrimaryCtxRetain(pctx, dev);
}
static CUresult primary_ctx_retain_with_flags(CUdevice dev, unsigned int flags) {
    CUcontext ctx = nullptr;
    CUresult r = cuDevicePrimaryCtxRetain(&ctx, dev);
    if (r != CUDA_SUCCESS) return r;
    return cuDevicePrimaryCtxSetFlags_v2(dev, flags);
}
static CUresult get_module_from_cubin_ext1(CUmodule* result, const void* fatbinc_wrapper, void* a3, void* a4, uint32_t a5) {
    if (a3 || a4 || a5) return CUDA_ERROR_NOT_SUPPORTED;
    if (!result || !fatbinc_wrapper) return CUDA_ERROR_INVALID_VALUE;
    return cuModuleLoadData(result, fatbinc_wrapper);
}
static void cudart_interface_fn7(size_t) {}
static CUresult get_module_from_cubin_ext2(const void* fatbin_header, CUmodule* result, void* a3, void* a4, uint32_t a5) {
    if (a3 || a4 || a5) return CUDA_ERROR_NOT_SUPPORTED;
    if (!result || !fatbin_header) return CUDA_ERROR_INVALID_VALUE;
    return cuModuleLoadData(result, fatbin_header);
}
static CUresult load_compilers() { return CUDA_SUCCESS; }

static void get_unknown_buffer1(void** ptr, size_t* size) {
    if (ptr) *ptr = g_unknown_buf1;
    if (size) *size = 1024;
}
static void get_unknown_buffer2(void** ptr, size_t* size) {
    if (ptr) *ptr = g_unknown_buf2;
    if (size) *size = 14;
}

static CUresult cls_put(CUcontext cu_ctx, void* key, void* value, void (*dtor_cb)(CUcontext, void*, void*)) {
    CUcontext ctx = cu_ctx;
    if (!ctx) {
        CUresult r = cuCtxGetCurrent(&ctx);
        if (r != CUDA_SUCCESS || !ctx) return r ? r : CUDA_ERROR_INVALID_CONTEXT;
    }
    std::lock_guard<std::mutex> lk(g_cls_mtx);
    g_cls_map[reinterpret_cast<uintptr_t>(ctx)][reinterpret_cast<uintptr_t>(key)] = ClsEntry{ value, dtor_cb };
    return CUDA_SUCCESS;
}
static CUresult cls_delete(CUcontext cu_ctx, void* key) {
    CUcontext ctx = cu_ctx;
    if (!ctx) {
        CUresult r = cuCtxGetCurrent(&ctx);
        if (r != CUDA_SUCCESS || !ctx) return r ? r : CUDA_ERROR_INVALID_CONTEXT;
    }
    std::lock_guard<std::mutex> lk(g_cls_mtx);
    auto it = g_cls_map.find(reinterpret_cast<uintptr_t>(ctx));
    if (it != g_cls_map.end()) it->second.erase(reinterpret_cast<uintptr_t>(key));
    return CUDA_SUCCESS;
}
static CUresult cls_get(void** value, CUcontext cu_ctx, void* key) {
    if (!value) return CUDA_ERROR_INVALID_VALUE;
    CUcontext ctx = cu_ctx;
    if (!ctx) {
        CUresult r = cuCtxGetCurrent(&ctx);
        if (r != CUDA_SUCCESS || !ctx) return r ? r : CUDA_ERROR_INVALID_CONTEXT;
    }
    std::lock_guard<std::mutex> lk(g_cls_mtx);
    auto it = g_cls_map.find(reinterpret_cast<uintptr_t>(ctx));
    if (it == g_cls_map.end()) return CUDA_ERROR_INVALID_HANDLE;
    auto kit = it->second.find(reinterpret_cast<uintptr_t>(key));
    if (kit == it->second.end()) return CUDA_ERROR_INVALID_HANDLE;
    *value = kit->second.value;
    return CUDA_SUCCESS;
}

static CUresult ctx_create_bypass(CUcontext* pctx, unsigned int flags, CUdevice dev) {
    if (!pctx) return CUDA_ERROR_INVALID_VALUE;
    return cuCtxCreate_v2(pctx, flags, dev);
}
static CUresult heap_alloc(const void** out_rec, size_t a2, size_t a3) {
    if (!out_rec) return CUDA_ERROR_INVALID_VALUE;
    *out_rec = new HeapAllocRecord{ a2, a3 };
    return CUDA_SUCCESS;
}
static CUresult heap_free(const void* rec, size_t* out_y) {
    if (!rec) return CUDA_ERROR_INVALID_VALUE;
    auto* r = const_cast<HeapAllocRecord*>(static_cast<const HeapAllocRecord*>(rec));
    if (out_y) *out_y = r->y;
    delete r;
    return CUDA_SUCCESS;
}
static CUresult dev_get_attr_ext(CUdevice, unsigned int, int, size_t[2]) { return CUDA_ERROR_NOT_SUPPORTED; }
static CUresult dev_get_something(unsigned char*, CUdevice) { return CUDA_ERROR_NOT_SUPPORTED; }
static CUresult context_check(CUcontext, uint32_t* result1, const void** result2) {
    if (result1) *result1 = 0;
    if (result2) *result2 = nullptr;
    return CUDA_SUCCESS;
}
static uint32_t check_fn3() { return 0; }

static CUresult integrity_check(uint32_t version, uint64_t unix_seconds, uint64_t result[2]) {
    if (!result) return CUDA_ERROR_INVALID_VALUE;
    uint32_t mod = version % 10u;
    if (mod == 0u) {
        result[0] = 0x3341181C03CB675CULL;
        result[1] = 0x8ED383AA1F4CD1E8ULL;
        return CUDA_SUCCESS;
    }
    if (mod == 1u) {
        result[0] = 0x1841181C03CB675CULL;
        result[1] = 0x8ED383AA1F4CD1E8ULL;
        return CUDA_SUCCESS;
    }
    int drv_ver = CUDA_A770_DRIVER_VERSION;
    cuDriverGetVersion(&drv_ver);

    uint8_t acc[66] = {};
    hash_pass_bytes(acc, kPass1Result, sizeof(kPass1Result), 0x36);

    Pass3Input p3{};
    p3.driver_version = static_cast<uint32_t>(drv_ver);
    p3.version = version;
    p3.current_process = GetCurrentProcessId();
    p3.current_thread = GetCurrentThreadId();
    p3.cudart_table = g_cudart_interface;
    p3.integrity_check_table = g_integrity_check;
    p3.fn_address = reinterpret_cast<const void*>(g_integrity_check[1]);
    p3.unix_seconds = unix_seconds;
    hash_pass_bytes(acc, &p3, sizeof(p3), 0);

    int dev_count = 0;
    cuDeviceGetCount(&dev_count);
    for (int d = 0; d < dev_count; ++d) {
        DeviceHashInfo di{};
        cuDeviceGetUuid_v2(&di.guid, d);
        cuDeviceGetAttribute(&di.pci_domain, 50 /* PCI_DOMAIN_ID */, d);
        cuDeviceGetAttribute(&di.pci_bus,    33 /* PCI_BUS_ID */, d);
        cuDeviceGetAttribute(&di.pci_device, 34 /* PCI_DEVICE_ID */, d);
        hash_pass_bytes(acc, &di, sizeof(di), 0);
    }

    uint64_t p5_1[2] = {};
    pass5(acc, p5_1);
    std::memset(&acc[0], 0, 16);
    std::memset(&acc[48], 0, 18);
    hash_pass_bytes(acc, kPass1Result, sizeof(kPass1Result), 0x5c);
    hash_pass_bytes(acc, p5_1, sizeof(p5_1), 0);
    pass5(acc, result);
    return CUDA_SUCCESS;
}

alignas(16) uintptr_t g_cudart_interface[13] = {};
alignas(16) uintptr_t g_tools_tls[4] = {};
alignas(16) uintptr_t g_tools_rt_hooks[7] = {};
alignas(16) uintptr_t g_cls_v0301[4] = {};
alignas(16) uintptr_t g_ctx_create_bypass[2] = {};
alignas(16) uintptr_t g_heap_access[3] = {};
alignas(16) uintptr_t g_dev_ext_rt[26] = {};
alignas(16) uintptr_t g_integrity_check[3] = {};
alignas(16) uintptr_t g_ctx_checks[4] = {};
std::once_flag g_tables_once;

static void init_tables() {
    g_cudart_interface[0]  = sizeof(g_cudart_interface);
    g_cudart_interface[1]  = reinterpret_cast<uintptr_t>(&get_module_from_cubin);
    g_cudart_interface[2]  = reinterpret_cast<uintptr_t>(&cudart_interface_fn2);
    g_cudart_interface[4]  = reinterpret_cast<uintptr_t>(&primary_ctx_retain_with_flags);
    g_cudart_interface[6]  = reinterpret_cast<uintptr_t>(&get_module_from_cubin_ext1);
    g_cudart_interface[7]  = reinterpret_cast<uintptr_t>(&cudart_interface_fn7);
    g_cudart_interface[8]  = reinterpret_cast<uintptr_t>(&get_module_from_cubin_ext2);
    g_cudart_interface[12] = reinterpret_cast<uintptr_t>(&load_compilers);

    g_tools_tls[0] = sizeof(g_tools_tls);

    g_tools_rt_hooks[0] = sizeof(g_tools_rt_hooks);
    g_tools_rt_hooks[2] = reinterpret_cast<uintptr_t>(&get_unknown_buffer1);
    g_tools_rt_hooks[6] = reinterpret_cast<uintptr_t>(&get_unknown_buffer2);

    /* CONTEXT_LOCAL_STORAGE_INTERFACE_V0301 has NO SIZE_OF slot! */
    g_cls_v0301[0] = reinterpret_cast<uintptr_t>(&cls_put);
    g_cls_v0301[1] = reinterpret_cast<uintptr_t>(&cls_delete);
    g_cls_v0301[2] = reinterpret_cast<uintptr_t>(&cls_get);

    g_ctx_create_bypass[0] = sizeof(g_ctx_create_bypass);
    g_ctx_create_bypass[1] = reinterpret_cast<uintptr_t>(&ctx_create_bypass);

    g_heap_access[0] = sizeof(g_heap_access);
    g_heap_access[1] = reinterpret_cast<uintptr_t>(&heap_alloc);
    g_heap_access[2] = reinterpret_cast<uintptr_t>(&heap_free);

    g_dev_ext_rt[0]  = sizeof(g_dev_ext_rt);
    g_dev_ext_rt[5]  = reinterpret_cast<uintptr_t>(&dev_get_attr_ext);
    g_dev_ext_rt[13] = reinterpret_cast<uintptr_t>(&dev_get_something);

    g_integrity_check[0] = sizeof(g_integrity_check);
    g_integrity_check[1] = reinterpret_cast<uintptr_t>(&integrity_check);

    g_ctx_checks[0] = sizeof(g_ctx_checks);
    g_ctx_checks[2] = reinterpret_cast<uintptr_t>(&context_check);
    g_ctx_checks[3] = reinterpret_cast<uintptr_t>(&check_fn3);
}

static bool match_uuid(const CUuuid* id, const uint8_t expected[16]) {
    return id && std::memcmp(id->bytes, expected, 16) == 0;
}

static const void* find_table(const CUuuid* id) {
    static constexpr uint8_t kUuidCudartInterface[16] = {
        0x6B, 0xD5, 0xFB, 0x6C, 0x5B, 0xF4, 0xE7, 0x4A, 0x89, 0x87, 0xD9, 0x39, 0x12, 0xFD, 0x9D, 0xF9
    };
    static constexpr uint8_t kUuidToolsTls[16] = {
        0x42, 0xD8, 0x5A, 0x81, 0x23, 0xF6, 0xCB, 0x47, 0x82, 0x98, 0xF6, 0xE7, 0x8A, 0x3A, 0xEC, 0xDC
    };
    static constexpr uint8_t kUuidToolsRtHooks[16] = {
        0xA0, 0x94, 0x79, 0x8C, 0x2E, 0x74, 0x2E, 0x74, 0x93, 0xF2, 0x08, 0x00, 0x20, 0x0C, 0x0A, 0x66
    };
    static constexpr uint8_t kUuidClsV0301[16] = {
        0xC6, 0x93, 0x33, 0x6E, 0x11, 0x21, 0xDF, 0x11, 0xA8, 0xC3, 0x68, 0xF3, 0x55, 0xD8, 0x95, 0x93
    };
    static constexpr uint8_t kUuidCtxCreateBypass[16] = {
        0x0C, 0xA5, 0x0B, 0x8C, 0x10, 0x04, 0x92, 0x9A, 0x89, 0xA7, 0xD0, 0xDF, 0x10, 0xE7, 0x72, 0x86
    };
    static constexpr uint8_t kUuidHeapAccess[16] = {
        0x19, 0x5B, 0xCB, 0xF4, 0xD6, 0x7D, 0x02, 0x4A, 0xAC, 0xC5, 0x1D, 0x29, 0xCE, 0xA6, 0x31, 0xAE
    };
    static constexpr uint8_t kUuidDevExtRt[16] = {
        0xB1, 0x05, 0x41, 0xE1, 0xF7, 0xC7, 0xC7, 0x4A, 0x9F, 0x64, 0xF2, 0x23, 0xBE, 0x99, 0xF1, 0xE2
    };
    static constexpr uint8_t kUuidIntegrityCheck[16] = {
        0xD4, 0x08, 0x20, 0x55, 0xBD, 0xE6, 0x70, 0x4B, 0x8D, 0x34, 0xBA, 0x12, 0x3C, 0x66, 0xE1, 0xF2
    };
    static constexpr uint8_t kUuidCtxChecks[16] = {
        0x26, 0x3E, 0x88, 0x60, 0x7C, 0xD2, 0x61, 0x43, 0x92, 0xF6, 0xBB, 0xD5, 0x00, 0x6D, 0xFA, 0x7E
    };

    std::call_once(g_tables_once, init_tables);
    if (match_uuid(id, kUuidCudartInterface)) return g_cudart_interface;
    if (match_uuid(id, kUuidToolsTls))        return g_tools_tls;
    if (match_uuid(id, kUuidToolsRtHooks))    return g_tools_rt_hooks;
    if (match_uuid(id, kUuidClsV0301))        return g_cls_v0301;
    if (match_uuid(id, kUuidCtxCreateBypass)) return g_ctx_create_bypass;
    if (match_uuid(id, kUuidHeapAccess))      return g_heap_access;
    if (match_uuid(id, kUuidDevExtRt))        return g_dev_ext_rt;
    if (match_uuid(id, kUuidIntegrityCheck))  return g_integrity_check;
    if (match_uuid(id, kUuidCtxChecks))       return g_ctx_checks;
    return nullptr;
}

} /* namespace dark_api */

void* lookup_proc_address(const char* symbol);

} /* anonymous namespace */

/* =========================================================================
 * Exported CUDA Driver API Functions
 * ========================================================================= */
extern "C" {

/* ---- Init & Error ---- */
CUresult cuInit(unsigned int Flags) {
    if (Flags != 0) return CUDA_ERROR_INVALID_VALUE;
    CUresult r = ensure_init();
    A770_TRACE("cuInit(%u) -> %d", Flags, r);
    return r;
}

CUresult cuDriverGetVersion(int* driverVersion) {
    if (!driverVersion) return CUDA_ERROR_INVALID_VALUE;
    static const int kVer = []() -> int {
        const char* env = std::getenv("CUDA_A770_DRIVER_VERSION");
        char buf[64] = {};
        if (!env || env[0] == '\0') {
            DWORD n = GetEnvironmentVariableA("CUDA_A770_DRIVER_VERSION", buf, sizeof(buf));
            if (n > 0 && n < sizeof(buf)) env = buf;
        }
        if (env && env[0] != '\0') {
            int v = std::atoi(env);
            if (v >= 10000 && v <= 99999) return v;
        }
        return CUDA_A770_DRIVER_VERSION;
    }();
    *driverVersion = kVer;
    return CUDA_SUCCESS;
}

CUresult cuGetErrorString(CUresult error, const char** pStr) {
    if (!pStr) return CUDA_ERROR_INVALID_VALUE;
    switch (error) {
    case CUDA_SUCCESS: *pStr = "no error"; break;
    case CUDA_ERROR_INVALID_VALUE: *pStr = "invalid argument"; break;
    case CUDA_ERROR_OUT_OF_MEMORY: *pStr = "out of memory"; break;
    case CUDA_ERROR_NOT_INITIALIZED: *pStr = "initialization error"; break;
    case CUDA_ERROR_DEINITIALIZED: *pStr = "driver shutting down"; break;
    case CUDA_ERROR_NO_DEVICE: *pStr = "no CUDA-capable device is detected"; break;
    case CUDA_ERROR_INVALID_DEVICE: *pStr = "invalid device ordinal"; break;
    case CUDA_ERROR_INVALID_IMAGE: *pStr = "device kernel image is invalid"; break;
    case CUDA_ERROR_INVALID_CONTEXT: *pStr = "invalid device context"; break;
    case CUDA_ERROR_CONTEXT_ALREADY_CURRENT: *pStr = "context already current"; break;
    case CUDA_ERROR_MAP_FAILED: *pStr = "mapping of buffer object failed"; break;
    case CUDA_ERROR_ALREADY_MAPPED: *pStr = "device is already mapped"; break;
    case CUDA_ERROR_NO_BINARY_FOR_GPU: *pStr = "no kernel image is available for execution on the device"; break;
    case CUDA_ERROR_INVALID_PTX: *pStr = "a PTX JIT compilation failed"; break;
    case CUDA_ERROR_INVALID_GRAPHICS_CONTEXT: *pStr = "invalid graphics context"; break;
    case CUDA_ERROR_UNSUPPORTED_PTX_VERSION: *pStr = "the provided PTX was compiled with an unsupported toolchain"; break;
    case CUDA_ERROR_INVALID_SOURCE: *pStr = "device kernel image is invalid"; break;
    case CUDA_ERROR_FILE_NOT_FOUND: *pStr = "file not found"; break;
    case CUDA_ERROR_SHARED_OBJECT_SYMBOL_NOT_FOUND: *pStr = "shared object symbol not found"; break;
    case CUDA_ERROR_SHARED_OBJECT_INIT_FAILED: *pStr = "shared object initialization failed"; break;
    case CUDA_ERROR_INVALID_HANDLE: *pStr = "invalid resource handle"; break;
    case CUDA_ERROR_NOT_FOUND: *pStr = "named symbol not found"; break;
    case CUDA_ERROR_NOT_READY: *pStr = "device not ready"; break;
    case CUDA_ERROR_ILLEGAL_ADDRESS: *pStr = "an illegal memory access was encountered"; break;
    case CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES: *pStr = "too many resources requested for launch"; break;
    case CUDA_ERROR_LAUNCH_TIMEOUT: *pStr = "the launch timed out and was terminated"; break;
    case CUDA_ERROR_LAUNCH_FAILED: *pStr = "unspecified launch failure"; break;
    case CUDA_ERROR_NOT_SUPPORTED: *pStr = "operation not supported"; break;
    case CUDA_ERROR_SYSTEM_NOT_READY: *pStr = "system not yet initialized"; break;
    case CUDA_ERROR_ASSERT: *pStr = "device-side assert triggered"; break;
    default: *pStr = "unknown error"; break;
    }
    return CUDA_SUCCESS;
}

CUresult cuGetErrorName(CUresult error, const char** pStr) {
    if (!pStr) return CUDA_ERROR_INVALID_VALUE;
    switch (error) {
    case CUDA_SUCCESS: *pStr = "CUDA_SUCCESS"; break;
    case CUDA_ERROR_INVALID_VALUE: *pStr = "CUDA_ERROR_INVALID_VALUE"; break;
    case CUDA_ERROR_OUT_OF_MEMORY: *pStr = "CUDA_ERROR_OUT_OF_MEMORY"; break;
    case CUDA_ERROR_NOT_INITIALIZED: *pStr = "CUDA_ERROR_NOT_INITIALIZED"; break;
    case CUDA_ERROR_DEINITIALIZED: *pStr = "CUDA_ERROR_DEINITIALIZED"; break;
    case CUDA_ERROR_NO_DEVICE: *pStr = "CUDA_ERROR_NO_DEVICE"; break;
    case CUDA_ERROR_INVALID_DEVICE: *pStr = "CUDA_ERROR_INVALID_DEVICE"; break;
    case CUDA_ERROR_INVALID_IMAGE: *pStr = "CUDA_ERROR_INVALID_IMAGE"; break;
    case CUDA_ERROR_INVALID_CONTEXT: *pStr = "CUDA_ERROR_INVALID_CONTEXT"; break;
    case CUDA_ERROR_CONTEXT_ALREADY_CURRENT: *pStr = "CUDA_ERROR_CONTEXT_ALREADY_CURRENT"; break;
    case CUDA_ERROR_MAP_FAILED: *pStr = "CUDA_ERROR_MAP_FAILED"; break;
    case CUDA_ERROR_ALREADY_MAPPED: *pStr = "CUDA_ERROR_ALREADY_MAPPED"; break;
    case CUDA_ERROR_NO_BINARY_FOR_GPU: *pStr = "CUDA_ERROR_NO_BINARY_FOR_GPU"; break;
    case CUDA_ERROR_INVALID_PTX: *pStr = "CUDA_ERROR_INVALID_PTX"; break;
    case CUDA_ERROR_INVALID_GRAPHICS_CONTEXT: *pStr = "CUDA_ERROR_INVALID_GRAPHICS_CONTEXT"; break;
    case CUDA_ERROR_UNSUPPORTED_PTX_VERSION: *pStr = "CUDA_ERROR_UNSUPPORTED_PTX_VERSION"; break;
    case CUDA_ERROR_INVALID_SOURCE: *pStr = "CUDA_ERROR_INVALID_SOURCE"; break;
    case CUDA_ERROR_FILE_NOT_FOUND: *pStr = "CUDA_ERROR_FILE_NOT_FOUND"; break;
    case CUDA_ERROR_SHARED_OBJECT_SYMBOL_NOT_FOUND: *pStr = "CUDA_ERROR_SHARED_OBJECT_SYMBOL_NOT_FOUND"; break;
    case CUDA_ERROR_SHARED_OBJECT_INIT_FAILED: *pStr = "CUDA_ERROR_SHARED_OBJECT_INIT_FAILED"; break;
    case CUDA_ERROR_INVALID_HANDLE: *pStr = "CUDA_ERROR_INVALID_HANDLE"; break;
    case CUDA_ERROR_NOT_FOUND: *pStr = "CUDA_ERROR_NOT_FOUND"; break;
    case CUDA_ERROR_NOT_READY: *pStr = "CUDA_ERROR_NOT_READY"; break;
    case CUDA_ERROR_ILLEGAL_ADDRESS: *pStr = "CUDA_ERROR_ILLEGAL_ADDRESS"; break;
    case CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES: *pStr = "CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES"; break;
    case CUDA_ERROR_LAUNCH_TIMEOUT: *pStr = "CUDA_ERROR_LAUNCH_TIMEOUT"; break;
    case CUDA_ERROR_LAUNCH_FAILED: *pStr = "CUDA_ERROR_LAUNCH_FAILED"; break;
    case CUDA_ERROR_NOT_SUPPORTED: *pStr = "CUDA_ERROR_NOT_SUPPORTED"; break;
    case CUDA_ERROR_SYSTEM_NOT_READY: *pStr = "CUDA_ERROR_SYSTEM_NOT_READY"; break;
    case CUDA_ERROR_ASSERT: *pStr = "CUDA_ERROR_ASSERT"; break;
    default: *pStr = "CUDA_ERROR_UNKNOWN"; break;
    }
    return CUDA_SUCCESS;
}

/* ---- Device Queries ---- */
CUresult cuDeviceGet(CUdevice* device, int ordinal) {
    if (!device) return CUDA_ERROR_INVALID_VALUE;
    CUresult r = ensure_init();
    if (r != CUDA_SUCCESS) return r;
    if (ordinal < 0 || ordinal >= a770_device_count()) return CUDA_ERROR_INVALID_DEVICE;
    *device = ordinal;
    return CUDA_SUCCESS;
}

CUresult cuDeviceGetCount(int* count) {
    if (!count) return CUDA_ERROR_INVALID_VALUE;
    CUresult r = ensure_init();
    if (r != CUDA_SUCCESS) {
        *count = 0;
        return r;
    }
    *count = a770_device_count();
    return CUDA_SUCCESS;
}

CUresult cuDeviceGetName(char* name, int len, CUdevice dev) {
    if (!name || len <= 0) return CUDA_ERROR_INVALID_VALUE;
    if (!is_valid_device(dev)) return CUDA_ERROR_INVALID_DEVICE;
    a770_device_info_t info{};
    if (a770_get_device_info(dev, &info) != 0) return CUDA_ERROR_INVALID_DEVICE;
    const char* chosen = (info.spoof_name[0] != '\0') ? info.spoof_name : info.name;
    std::strncpy(name, chosen, static_cast<size_t>(len) - 1);
    name[len - 1] = '\0';
    return CUDA_SUCCESS;
}

CUresult cuDeviceGetUuid(CUuuid* uuid, CUdevice dev) {
    if (!uuid) return CUDA_ERROR_INVALID_VALUE;
    if (!is_valid_device(dev)) return CUDA_ERROR_INVALID_DEVICE;
    a770_device_info_t info{};
    if (a770_get_device_info(dev, &info) != 0) return CUDA_ERROR_INVALID_DEVICE;
    std::memcpy(uuid->bytes, info.uuid, 16);
    return CUDA_SUCCESS;
}

CUresult cuDeviceGetUuid_v2(CUuuid* uuid, CUdevice dev) {
    return cuDeviceGetUuid(uuid, dev);
}

CUresult cuDeviceGetLuid(char* luid, unsigned int* deviceNodeMask, CUdevice dev) {
    if (!luid || !deviceNodeMask) return CUDA_ERROR_INVALID_VALUE;
    if (!is_valid_device(dev)) return CUDA_ERROR_INVALID_DEVICE;
    a770_device_info_t info{};
    a770_get_device_info(dev, &info);
    std::memset(luid, 0, 8);
    std::memcpy(luid, info.uuid, 8);
    *deviceNodeMask = 1u << (dev & 31);
    return CUDA_SUCCESS;
}

CUresult cuDeviceTotalMem_v2(size_t* bytes, CUdevice dev) {
    if (!bytes) return CUDA_ERROR_INVALID_VALUE;
    if (!is_valid_device(dev)) return CUDA_ERROR_INVALID_DEVICE;
    a770_device_info_t info{};
    if (a770_get_device_info(dev, &info) != 0) return CUDA_ERROR_INVALID_DEVICE;
    *bytes = static_cast<size_t>(info.total_mem_bytes);
    return CUDA_SUCCESS;
}

CUresult cuDeviceTotalMem(size_t* bytes, CUdevice dev) {
    return cuDeviceTotalMem_v2(bytes, dev);
}

CUresult cuDeviceGetAttribute(int* pi, int attrib, CUdevice dev) {
    if (!pi) return CUDA_ERROR_INVALID_VALUE;
    if (!is_valid_device(dev)) return CUDA_ERROR_INVALID_DEVICE;
    a770_device_info_t info{};
    a770_get_device_info(dev, &info);

    int mp_count = info.xe_cores ? static_cast<int>(info.xe_cores) : 32;
    int max_wg = info.max_work_group_size ? static_cast<int>(info.max_work_group_size) : 1024;
    if (max_wg < 1024) max_wg = 1024;
    int clock_khz = static_cast<int>((info.core_clock_mhz ? info.core_clock_mhz : 2100) * 1000u);
    int l2_bytes = info.l2_cache_size ? static_cast<int>(info.l2_cache_size) : (16 * 1024 * 1024);

    switch (attrib) {
    case CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK: *pi = max_wg; break;
    case CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X: *pi = 1024; break;
    case CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y: *pi = 1024; break;
    case CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z: *pi = 64; break;
    case CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X: *pi = 2147483647; break;
    case CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y: *pi = 65535; break;
    case CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z: *pi = 65535; break;
    case CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK: *pi = static_cast<int>(info.local_mem_size); break;
    case CU_DEVICE_ATTRIBUTE_TOTAL_CONSTANT_MEMORY: *pi = 65536; break;
    case CU_DEVICE_ATTRIBUTE_WARP_SIZE: *pi = 32; break;
    case CU_DEVICE_ATTRIBUTE_MAX_PITCH: *pi = 2147483647; break;
    case CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK: *pi = 65536; break;
    case CU_DEVICE_ATTRIBUTE_CLOCK_RATE: *pi = clock_khz; break;
    case CU_DEVICE_ATTRIBUTE_TEXTURE_ALIGNMENT: *pi = 512; break;
    case CU_DEVICE_ATTRIBUTE_GPU_OVERLAP: *pi = 1; break;
    case CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: *pi = mp_count; break;
    case CU_DEVICE_ATTRIBUTE_KERNEL_EXEC_TIMEOUT: *pi = 0; break;
    case CU_DEVICE_ATTRIBUTE_INTEGRATED: *pi = 0; break;
    case CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY: *pi = 1; break;
    case CU_DEVICE_ATTRIBUTE_COMPUTE_MODE: *pi = 0; break;
    case 21: /* MAXIMUM_TEXTURE1D_WIDTH */ *pi = 131072; break;
    case 22: /* MAXIMUM_TEXTURE2D_WIDTH */ *pi = 131072; break;
    case 23: /* MAXIMUM_TEXTURE2D_HEIGHT */ *pi = 65536; break;
    case 24: /* MAXIMUM_TEXTURE3D_WIDTH */ *pi = 16384; break;
    case 25: /* MAXIMUM_TEXTURE3D_HEIGHT */ *pi = 16384; break;
    case 26: /* MAXIMUM_TEXTURE3D_DEPTH */ *pi = 16384; break;
    case 27: /* MAXIMUM_TEXTURE2D_LAYERED_WIDTH */ *pi = 32768; break;
    case 28: /* MAXIMUM_TEXTURE2D_LAYERED_HEIGHT */ *pi = 32768; break;
    case 29: /* MAXIMUM_TEXTURE2D_LAYERED_LAYERS */ *pi = 2048; break;
    case 30: /* SURFACE_ALIGNMENT */ *pi = 512; break;
    case CU_DEVICE_ATTRIBUTE_CONCURRENT_KERNELS: *pi = 1; break;
    case CU_DEVICE_ATTRIBUTE_ECC_ENABLED: *pi = 0; break;
    case CU_DEVICE_ATTRIBUTE_PCI_BUS_ID: *pi = static_cast<int>(info.pci_bus); break;
    case CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID: *pi = static_cast<int>(info.pci_device); break;
    case CU_DEVICE_ATTRIBUTE_TCC_DRIVER: *pi = 0; break;
    case CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE: *pi = 8750000; break;
    case CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH: *pi = 256; break;
    case CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE: *pi = l2_bytes; break;
    case CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR: *pi = 1536; break;
    case CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT: *pi = 2; break;
    case CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING: *pi = 1; break;
    case 42: /* MAXIMUM_TEXTURE1D_LAYERED_WIDTH */ *pi = 32768; break;
    case 43: /* MAXIMUM_TEXTURE1D_LAYERED_LAYERS */ *pi = 2048; break;
    case 45: /* MAXIMUM_TEXTURE2D_GATHER_WIDTH */ *pi = 32768; break;
    case 46: /* MAXIMUM_TEXTURE2D_GATHER_HEIGHT */ *pi = 32768; break;
    case 47: /* MAXIMUM_TEXTURE3D_WIDTH_ALTERNATE */ *pi = 8192; break;
    case 48: /* MAXIMUM_TEXTURE3D_HEIGHT_ALTERNATE */ *pi = 8192; break;
    case 49: /* MAXIMUM_TEXTURE3D_DEPTH_ALTERNATE */ *pi = 32768; break;
    case CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID: *pi = static_cast<int>(info.pci_domain); break;
    case 51: /* TEXTURE_PITCH_ALIGNMENT */ *pi = 32; break;
    case 52: /* MAXIMUM_TEXTURECUBEMAP_WIDTH */ *pi = 32768; break;
    case 53: /* MAXIMUM_TEXTURECUBEMAP_LAYERED_WIDTH */ *pi = 32768; break;
    case 54: /* MAXIMUM_TEXTURECUBEMAP_LAYERED_LAYERS */ *pi = 2048; break;
    case 55: /* MAXIMUM_SURFACE1D_WIDTH */ *pi = 32768; break;
    case 56: /* MAXIMUM_SURFACE2D_WIDTH */ *pi = 131072; break;
    case 57: /* MAXIMUM_SURFACE2D_HEIGHT */ *pi = 65536; break;
    case 58: /* MAXIMUM_SURFACE3D_WIDTH */ *pi = 16384; break;
    case 59: /* MAXIMUM_SURFACE3D_HEIGHT */ *pi = 16384; break;
    case 60: /* MAXIMUM_SURFACE3D_DEPTH */ *pi = 16384; break;
    case 61: /* MAXIMUM_SURFACE1D_LAYERED_WIDTH */ *pi = 32768; break;
    case 62: /* MAXIMUM_SURFACE1D_LAYERED_LAYERS */ *pi = 2048; break;
    case 63: /* MAXIMUM_SURFACE2D_LAYERED_WIDTH */ *pi = 32768; break;
    case 64: /* MAXIMUM_SURFACE2D_LAYERED_HEIGHT */ *pi = 32768; break;
    case 65: /* MAXIMUM_SURFACE2D_LAYERED_LAYERS */ *pi = 2048; break;
    case 66: /* MAXIMUM_SURFACECUBEMAP_WIDTH */ *pi = 32768; break;
    case 67: /* MAXIMUM_SURFACECUBEMAP_LAYERED_WIDTH */ *pi = 32768; break;
    case 68: /* MAXIMUM_SURFACECUBEMAP_LAYERED_LAYERS */ *pi = 2048; break;
    case 69: /* MAXIMUM_TEXTURE1D_LINEAR_WIDTH */ *pi = 268435456; break;
    case 70: /* MAXIMUM_TEXTURE2D_LINEAR_WIDTH */ *pi = 65536; break;
    case 71: /* MAXIMUM_TEXTURE2D_LINEAR_HEIGHT */ *pi = 65536; break;
    case 72: /* MAXIMUM_TEXTURE2D_LINEAR_PITCH */ *pi = 134217728; break;
    case 73: /* MAXIMUM_TEXTURE2D_MIPMAPPED_WIDTH */ *pi = 32768; break;
    case 74: /* MAXIMUM_TEXTURE2D_MIPMAPPED_HEIGHT */ *pi = 32768; break;
    case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR:
    case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: {
        int ma = 0, mi = 0;
        get_compute_cap(&ma, &mi);
        *pi = (attrib == CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR) ? ma : mi;
        break;
    }
    case 77: /* MAXIMUM_TEXTURE1D_MIPMAPPED_WIDTH */ *pi = 32768; break;
    case CU_DEVICE_ATTRIBUTE_STREAM_PRIORITIES_SUPPORTED: *pi = 1; break;
    case CU_DEVICE_ATTRIBUTE_GLOBAL_L1_CACHE_SUPPORTED: *pi = 1; break;
    case CU_DEVICE_ATTRIBUTE_LOCAL_L1_CACHE_SUPPORTED: *pi = 1; break;
    case CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR: *pi = 131072; break;
    case CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR: *pi = 65536; break;
    case CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY: *pi = 1; break;
    case CU_DEVICE_ATTRIBUTE_MULTI_GPU_BOARD: *pi = 0; break;
    case CU_DEVICE_ATTRIBUTE_MULTI_GPU_BOARD_GROUP_ID: *pi = 0; break;
    case CU_DEVICE_ATTRIBUTE_HOST_NATIVE_ATOMIC_SUPPORTED: *pi = 1; break;
    case CU_DEVICE_ATTRIBUTE_SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO: *pi = 32; break;
    case CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS: *pi = 1; break;
    case CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS: *pi = 1; break;
    case CU_DEVICE_ATTRIBUTE_COMPUTE_PREEMPTION_SUPPORTED: *pi = 1; break;
    case CU_DEVICE_ATTRIBUTE_CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM: *pi = 1; break;
    case CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH: *pi = 1; break;
    case CU_DEVICE_ATTRIBUTE_COOPERATIVE_MULTI_DEVICE_LAUNCH: *pi = 0; break;
    case CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN: *pi = static_cast<int>(info.local_mem_size); break;
    case CU_DEVICE_ATTRIBUTE_CAN_FLUSH_REMOTE_WRITES: *pi = 0; break;
    case CU_DEVICE_ATTRIBUTE_HOST_REGISTER_SUPPORTED: *pi = 1; break;
    case CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES: *pi = 0; break;
    case CU_DEVICE_ATTRIBUTE_DIRECT_MANAGED_MEM_ACCESS_FROM_HOST: *pi = 1; break;
    case CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED: *pi = 0; break;
    case CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED: *pi = 0; break;
    case CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_WIN32_HANDLE_SUPPORTED: *pi = 1; break;
    case CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR: *pi = 16; break;
    case 108: /* MAX_PERSISTING_L2_CACHE_SIZE */ *pi = 0; break;
    case CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED: *pi = 0; break;
    case CU_DEVICE_ATTRIBUTE_RESERVED_SHARED_MEMORY_PER_BLOCK: *pi = 0; break;
    case CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED: *pi = 1; break;
    case CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_SUPPORTED: *pi = 0; break;
    case CU_DEVICE_ATTRIBUTE_MEMPOOL_SUPPORTED_HANDLE_TYPES: *pi = 0; break;
    case CU_DEVICE_ATTRIBUTE_HOST_REGISTER_READ_ONLY_SUPPORTED: *pi = 1; break;
    case CU_DEVICE_ATTRIBUTE_DEFERRED_MAPPING_CUDA_ARRAY_SUPPORTED: *pi = 0; break;
    case CU_DEVICE_ATTRIBUTE_CLUSTER_LAUNCH: *pi = 0; break;
    case 136: /* UNIFIED_FUNCTION_POINTERS */ *pi = 1; break;
    default:
        if (attrib < 0 || attrib > 200) return CUDA_ERROR_INVALID_VALUE;
        A770_TRACE("cuDeviceGetAttribute: unhandled attr=%d -> 0", attrib);
        *pi = 0;
        break;
    }
    return CUDA_SUCCESS;
}

CUresult cuDeviceGetProperties(CUdevprop* prop, CUdevice dev) {
    if (!prop) return CUDA_ERROR_INVALID_VALUE;
    if (!is_valid_device(dev)) return CUDA_ERROR_INVALID_DEVICE;
    a770_device_info_t info{};
    a770_get_device_info(dev, &info);
    std::memset(prop, 0, sizeof(*prop));
    prop->maxThreadsPerBlock = 1024;
    prop->maxThreadsDim[0] = 1024;
    prop->maxThreadsDim[1] = 1024;
    prop->maxThreadsDim[2] = 64;
    prop->maxGridSize[0] = 2147483647;
    prop->maxGridSize[1] = 65535;
    prop->maxGridSize[2] = 65535;
    prop->sharedMemPerBlock = static_cast<int>(info.local_mem_size);
    prop->totalConstantMemory = 65536;
    prop->SIMDWidth = 32;
    prop->memPitch = 2147483647;
    prop->regsPerBlock = 65536;
    prop->clockRate = static_cast<int>((info.core_clock_mhz ? info.core_clock_mhz : 2100) * 1000u);
    prop->textureAlign = 512;
    return CUDA_SUCCESS;
}

CUresult cuDeviceComputeCapability(int* major, int* minor, CUdevice dev) {
    if (!major || !minor) return CUDA_ERROR_INVALID_VALUE;
    if (!is_valid_device(dev)) return CUDA_ERROR_INVALID_DEVICE;
    get_compute_cap(major, minor);
    return CUDA_SUCCESS;
}

CUresult cuDeviceGetPCIBusId(char* pciBusId, int len, CUdevice dev) {
    if (!pciBusId || len <= 0) return CUDA_ERROR_INVALID_VALUE;
    if (!is_valid_device(dev)) return CUDA_ERROR_INVALID_DEVICE;
    a770_device_info_t info{};
    a770_get_device_info(dev, &info);
    std::snprintf(pciBusId, static_cast<size_t>(len), "%04X:%02X:%02X.0",
                  info.pci_domain, info.pci_bus, info.pci_device);
    return CUDA_SUCCESS;
}

CUresult cuDeviceGetByPCIBusId(CUdevice* dev, const char* pciBusId) {
    if (!dev || !pciBusId) return CUDA_ERROR_INVALID_VALUE;
    CUresult r = ensure_init();
    if (r != CUDA_SUCCESS) return r;
    int count = a770_device_count();
    unsigned int dom = 0, bus = 0, device = 0, fn = 0;
    int parsed = std::sscanf(pciBusId, "%x:%x:%x.%x", &dom, &bus, &device, &fn);
    if (parsed < 2) {
        parsed = std::sscanf(pciBusId, "%x:%x", &bus, &device);
    }
    for (int i = 0; i < count; ++i) {
        a770_device_info_t info{};
        if (a770_get_device_info(i, &info) == 0) {
            if (parsed >= 3 && info.pci_domain == dom && info.pci_bus == bus && info.pci_device == device) {
                *dev = i;
                return CUDA_SUCCESS;
            }
            if (parsed == 2 && info.pci_bus == bus && info.pci_device == device) {
                *dev = i;
                return CUDA_SUCCESS;
            }
        }
    }
    return CUDA_ERROR_INVALID_DEVICE;
}

CUresult cuDeviceCanAccessPeer(int* canAccessPeer, CUdevice dev, CUdevice peerDev) {
    if (!canAccessPeer) return CUDA_ERROR_INVALID_VALUE;
    if (!is_valid_device(dev) || !is_valid_device(peerDev)) return CUDA_ERROR_INVALID_DEVICE;
    *canAccessPeer = (dev == peerDev) ? 0 : 1;
    return CUDA_SUCCESS;
}

CUresult cuDeviceGetP2PAttribute(int* value, int attrib, CUdevice srcDevice, CUdevice dstDevice) {
    if (!value) return CUDA_ERROR_INVALID_VALUE;
    if (!is_valid_device(srcDevice) || !is_valid_device(dstDevice)) return CUDA_ERROR_INVALID_DEVICE;
    (void)attrib;
    *value = (srcDevice == dstDevice) ? 0 : 1;
    return CUDA_SUCCESS;
}

CUresult cuDeviceGetDefaultMemPool(CUmemoryPool* pool_out, CUdevice dev) {
    if (!pool_out) return CUDA_ERROR_INVALID_VALUE;
    if (!is_valid_device(dev)) return CUDA_ERROR_INVALID_DEVICE;
    NvcudaMemPool* p = get_or_create_default_pool(dev);
    if (!p) return CUDA_ERROR_NOT_SUPPORTED;
    *pool_out = p;
    return CUDA_SUCCESS;
}

CUresult cuDeviceGetMemPool(CUmemoryPool* pool_out, CUdevice dev) {
    if (!pool_out) return CUDA_ERROR_INVALID_VALUE;
    if (!is_valid_device(dev)) return CUDA_ERROR_INVALID_DEVICE;
    get_or_create_default_pool(dev);
    std::shared_lock<std::shared_mutex> lk(g_pool_mtx);
    auto it = g_current_pools.find(dev);
    if (it == g_current_pools.end()) return CUDA_ERROR_NOT_SUPPORTED;
    *pool_out = it->second;
    return CUDA_SUCCESS;
}

CUresult cuDeviceSetMemPool(CUdevice dev, CUmemoryPool pool) {
    if (!is_valid_device(dev)) return CUDA_ERROR_INVALID_DEVICE;
    if (!is_live_pool(pool)) return CUDA_ERROR_INVALID_VALUE;
    std::unique_lock<std::shared_mutex> lk(g_pool_mtx);
    g_current_pools[dev] = static_cast<NvcudaMemPool*>(pool);
    return CUDA_SUCCESS;
}

CUresult cuDevicePrimaryCtxRetain(CUcontext* pctx, CUdevice dev) {
    if (!pctx) return CUDA_ERROR_INVALID_VALUE;
    if (!is_valid_device(dev)) return CUDA_ERROR_INVALID_DEVICE;
    NvcudaCtx* ctx = get_or_create_primary_ctx(dev);
    std::lock_guard<std::mutex> lk(ctx->mtx);
    ctx->ref_count++;
    *pctx = ctx;
    return CUDA_SUCCESS;
}

namespace {

void cleanup_nvcuda_wrappers_after_core_reset(int dev) {
    /* Core a770_device_reset() has already destroyed non-default core streams and user core pools.
     * Here we ONLY clean up nvcuda-layer wrapper objects and registries (never double-destroy core handles). */
    std::vector<NvcudaStream*> dead_streams;
    {
        std::unique_lock<std::shared_mutex> lk(g_stream_mtx);
        for (auto it = g_streams.begin(); it != g_streams.end();) {
            NvcudaStream* s = *it;
            if (s && !s->is_default && s->device == dev) {
                dead_streams.push_back(s);
                it = g_streams.erase(it);
            } else {
                ++it;
            }
        }
        for (auto& kv : g_default_streams) {
            if (kv.first == dev && kv.second) {
                kv.second->capturing = false;
                kv.second->capture_mode = 0;
                kv.second->capture_id = 0;
            }
        }
    }
    for (auto* s : dead_streams) {
        a770_unregister_stream_alias(s);
        delete s;
    }

    std::vector<NvcudaMemPool*> dead_pools;
    {
        std::unique_lock<std::shared_mutex> lk(g_pool_mtx);
        for (auto it = g_pools.begin(); it != g_pools.end();) {
            NvcudaMemPool* p = *it;
            if (p && !p->is_default && p->device == dev) {
                dead_pools.push_back(p);
                it = g_pools.erase(it);
            } else {
                ++it;
            }
        }
        for (auto& kv : g_current_pools) {
            for (auto* p : dead_pools) {
                if (kv.second == p) {
                    auto dit = g_default_pools.find(kv.first);
                    kv.second = (dit != g_default_pools.end()) ? dit->second : nullptr;
                    break;
                }
            }
        }
    }
    for (auto* p : dead_pools) {
        delete p;  /* wrapper-only delete; core pool was already freed by a770_device_reset */
    }
}

} // namespace

CUresult cuDevicePrimaryCtxRelease_v2(CUdevice dev) {
    if (!is_valid_device(dev)) return CUDA_ERROR_INVALID_DEVICE;
    NvcudaCtx* ctx = nullptr;
    bool need_reset_resources = false;
    {
        std::unique_lock<std::shared_mutex> lk(g_ctx_mtx);
        auto it = g_primary_ctx.find(dev);
        if (it != g_primary_ctx.end()) {
            ctx = it->second;
            std::lock_guard<std::mutex> clk(ctx->mtx);
            if (ctx->ref_count > 0) {
                ctx->ref_count--;
            }
            if (ctx->ref_count == 0) {
                need_reset_resources = true;
            }
        } else {
            return CUDA_SUCCESS;
        }
    }

    if (need_reset_resources && ctx) {
        /* Primary context refcount reached 0: actually release context-owned resources so
         * GetState(active=0) reflects reality and next Retain starts from a clean context. */
        a770_device_reset(dev);
        cleanup_nvcuda_wrappers_after_core_reset(dev);
        std::lock_guard<std::mutex> clk(ctx->mtx);
        if (ctx->ref_count == 0) {
            ctx->flags = 0;
        }
    }
    return CUDA_SUCCESS;
}


CUresult cuDevicePrimaryCtxRelease(CUdevice dev) {
    return cuDevicePrimaryCtxRelease_v2(dev);
}

CUresult cuDevicePrimaryCtxReset_v2(CUdevice dev) {
    if (!is_valid_device(dev)) return CUDA_ERROR_INVALID_DEVICE;
    a770_device_reset(dev);
    cleanup_nvcuda_wrappers_after_core_reset(dev);
    {
        std::shared_lock<std::shared_mutex> lk(g_ctx_mtx);
        auto it = g_primary_ctx.find(dev);
        if (it != g_primary_ctx.end()) {
            std::lock_guard<std::mutex> clk(it->second->mtx);
            it->second->ref_count = 0;
            it->second->flags = 0;
        }
    }
    return CUDA_SUCCESS;
}

CUresult cuDevicePrimaryCtxReset(CUdevice dev) {
    return cuDevicePrimaryCtxReset_v2(dev);
}

CUresult cuDevicePrimaryCtxGetState(CUdevice dev, unsigned int* flags, int* active) {
    if (!is_valid_device(dev)) return CUDA_ERROR_INVALID_DEVICE;
    NvcudaCtx* ctx = get_or_create_primary_ctx(dev);
    std::lock_guard<std::mutex> lk(ctx->mtx);
    if (flags) *flags = ctx->flags;
    if (active) *active = ctx->ref_count > 0 ? 1 : 0;
    return CUDA_SUCCESS;
}

CUresult cuDevicePrimaryCtxSetFlags_v2(CUdevice dev, unsigned int flags) {
    if (!is_valid_device(dev)) return CUDA_ERROR_INVALID_DEVICE;
    NvcudaCtx* ctx = get_or_create_primary_ctx(dev);
    std::lock_guard<std::mutex> lk(ctx->mtx);
    ctx->flags = flags;
    return CUDA_SUCCESS;
}

CUresult cuDevicePrimaryCtxSetFlags(CUdevice dev, unsigned int flags) {
    return cuDevicePrimaryCtxSetFlags_v2(dev, flags);
}

/* ---- Context Management ---- */
CUresult cuCtxCreate_v2(CUcontext* pctx, unsigned int flags, CUdevice dev) {
    if (!pctx) return CUDA_ERROR_INVALID_VALUE;
    if (!is_valid_device(dev)) return CUDA_ERROR_INVALID_DEVICE;
    auto* ctx = new NvcudaCtx();
    ctx->device = dev;
    ctx->flags = flags;
    ctx->is_primary = false;
    ctx->ref_count = 1;
    ctx->limits[0] = 1024;
    ctx->limits[1] = 8192;
    ctx->limits[2] = 8 * 1024 * 1024;
    ctx->limits[3] = 2;
    {
        std::unique_lock<std::shared_mutex> lk(g_ctx_mtx);
        g_contexts.insert(ctx);
    }
    tl_ctx_stack.push_back(ctx);
    a770_set_current_device(dev);
    *pctx = ctx;
    return CUDA_SUCCESS;
}

CUresult cuCtxCreate(CUcontext* pctx, unsigned int flags, CUdevice dev) {
    return cuCtxCreate_v2(pctx, flags, dev);
}

CUresult cuCtxCreate_v3(CUcontext* pctx, CUexecAffinityParam* paramsArray, int numParams, unsigned int flags, CUdevice dev) {
    (void)paramsArray;
    (void)numParams;
    return cuCtxCreate_v2(pctx, flags, dev);
}

CUresult cuCtxDestroy_v2(CUcontext ctx) {
    if (!is_live_ctx(ctx)) return CUDA_ERROR_INVALID_CONTEXT;
    auto* c = static_cast<NvcudaCtx*>(ctx);
    if (c->is_primary) return CUDA_ERROR_INVALID_VALUE;
    if (!tl_ctx_stack.empty() && tl_ctx_stack.back() == c) {
        tl_ctx_stack.pop_back();
    } else {
        tl_ctx_stack.erase(std::remove(tl_ctx_stack.begin(), tl_ctx_stack.end(), c), tl_ctx_stack.end());
    }
    {
        std::unique_lock<std::shared_mutex> lk(g_ctx_mtx);
        g_contexts.erase(c);
    }
    delete c;
    return CUDA_SUCCESS;
}

CUresult cuCtxDestroy(CUcontext ctx) {
    return cuCtxDestroy_v2(ctx);
}

CUresult cuCtxPushCurrent_v2(CUcontext ctx) {
    if (!is_live_ctx(ctx)) return CUDA_ERROR_INVALID_CONTEXT;
    auto* c = static_cast<NvcudaCtx*>(ctx);
    tl_ctx_stack.push_back(c);
    a770_set_current_device(c->device);
    return CUDA_SUCCESS;
}

CUresult cuCtxPushCurrent(CUcontext ctx) {
    return cuCtxPushCurrent_v2(ctx);
}

CUresult cuCtxPopCurrent_v2(CUcontext* pctx) {
    CUcontext popped = nullptr;
    if (!tl_ctx_stack.empty()) {
        popped = tl_ctx_stack.back();
        tl_ctx_stack.pop_back();
    }
    if (!tl_ctx_stack.empty() && tl_ctx_stack.back()) {
        a770_set_current_device(tl_ctx_stack.back()->device);
    }
    if (pctx) *pctx = popped;
    return CUDA_SUCCESS;
}

CUresult cuCtxPopCurrent(CUcontext* pctx) {
    return cuCtxPopCurrent_v2(pctx);
}

CUresult cuCtxSetCurrent(CUcontext ctx) {
    if (!ctx) {
        if (!tl_ctx_stack.empty()) tl_ctx_stack.pop_back();
        return CUDA_SUCCESS;
    }
    if (!is_live_ctx(ctx)) return CUDA_ERROR_INVALID_CONTEXT;
    auto* c = static_cast<NvcudaCtx*>(ctx);
    if (tl_ctx_stack.empty()) {
        tl_ctx_stack.push_back(c);
    } else {
        tl_ctx_stack.back() = c;
    }
    a770_set_current_device(c->device);
    return CUDA_SUCCESS;
}

CUresult cuCtxGetCurrent(CUcontext* pctx) {
    if (!pctx) return CUDA_ERROR_INVALID_VALUE;
    *pctx = tl_ctx_stack.empty() ? nullptr : tl_ctx_stack.back();
    return CUDA_SUCCESS;
}

CUresult cuCtxGetDevice(CUdevice* device) {
    if (!device) return CUDA_ERROR_INVALID_VALUE;
    *device = current_device();
    return CUDA_SUCCESS;
}

CUresult cuCtxGetApiVersion(CUcontext ctx, unsigned int* version) {
    (void)ctx;
    if (!version) return CUDA_ERROR_INVALID_VALUE;
    *version = 3020;
    return CUDA_SUCCESS;
}

CUresult cuCtxGetLimit(size_t* pvalue, int limit) {
    if (!pvalue) return CUDA_ERROR_INVALID_VALUE;
    if (!tl_ctx_stack.empty() && tl_ctx_stack.back()) {
        auto* c = tl_ctx_stack.back();
        std::lock_guard<std::mutex> lk(c->mtx);
        auto it = c->limits.find(limit);
        *pvalue = (it != c->limits.end()) ? it->second : 0;
        return CUDA_SUCCESS;
    }
    switch (limit) {
    case 0: *pvalue = 1024; break;            /* STACK_SIZE */
    case 1: *pvalue = 1024 * 1024; break;     /* PRINTF_FIFO_SIZE */
    case 2: *pvalue = 8 * 1024 * 1024; break; /* MALLOC_HEAP_SIZE */
    case 3: *pvalue = 2; break;               /* DEV_RUNTIME_SYNC_DEPTH */
    default: *pvalue = 0; break;
    }
    return CUDA_SUCCESS;
}

CUresult cuCtxSetLimit(int limit, size_t value) {
    if (!tl_ctx_stack.empty() && tl_ctx_stack.back()) {
        auto* c = tl_ctx_stack.back();
        std::lock_guard<std::mutex> lk(c->mtx);
        c->limits[limit] = value;
    }
    return CUDA_SUCCESS;
}

CUresult cuCtxGetCacheConfig(int* pconfig) {
    if (!pconfig) return CUDA_ERROR_INVALID_VALUE;
    *pconfig = (!tl_ctx_stack.empty() && tl_ctx_stack.back()) ? tl_ctx_stack.back()->cache_config : 0;
    return CUDA_SUCCESS;
}

CUresult cuCtxSetCacheConfig(int config) {
    if (!tl_ctx_stack.empty() && tl_ctx_stack.back()) {
        tl_ctx_stack.back()->cache_config = config;
    }
    return CUDA_SUCCESS;
}

CUresult cuCtxGetSharedMemConfig(int* pConfig) {
    if (!pConfig) return CUDA_ERROR_INVALID_VALUE;
    *pConfig = (!tl_ctx_stack.empty() && tl_ctx_stack.back()) ? tl_ctx_stack.back()->shared_mem_config : 0;
    return CUDA_SUCCESS;
}

CUresult cuCtxSetSharedMemConfig(int config) {
    if (!tl_ctx_stack.empty() && tl_ctx_stack.back()) {
        tl_ctx_stack.back()->shared_mem_config = config;
    }
    return CUDA_SUCCESS;
}

CUresult cuCtxGetStreamPriorityRange(int* leastPriority, int* greatestPriority) {
    if (leastPriority) *leastPriority = 0;
    if (greatestPriority) *greatestPriority = -1;
    return CUDA_SUCCESS;
}

CUresult cuCtxSynchronize(void) {
    CUresult r = ensure_init();
    if (r != CUDA_SUCCESS) return r;
    CUresult sr = map_core_err(a770_device_synchronize(current_device()));
    if (sr != CUDA_SUCCESS) return sr;
    int tr = a770_get_trap_status(current_device(), nullptr);
    if (tr != 0) return static_cast<CUresult>(tr);
    return CUDA_SUCCESS;
}

CUresult cuCtxGetFlags(unsigned int* flags) {
    if (!flags) return CUDA_ERROR_INVALID_VALUE;
    *flags = (!tl_ctx_stack.empty() && tl_ctx_stack.back()) ? tl_ctx_stack.back()->flags : 0;
    return CUDA_SUCCESS;
}

CUresult cuCtxResetPersistingL2Cache(void) {
    return CUDA_SUCCESS;
}

CUresult cuCtxEnablePeerAccess(CUcontext peerContext, unsigned int Flags) {
    (void)peerContext;
    (void)Flags;
    return CUDA_SUCCESS;
}

CUresult cuCtxDisablePeerAccess(CUcontext peerContext) {
    (void)peerContext;
    return CUDA_SUCCESS;
}

/* ---- Memory ---- */
CUresult cuMemAlloc_v2(CUdeviceptr* dptr, size_t bytesize) {
    if (!dptr) return CUDA_ERROR_INVALID_VALUE;
    CUresult r = ensure_init();
    if (r != CUDA_SUCCESS) return r;
    if (bytesize == 0) {
        *dptr = 0;
        return CUDA_SUCCESS;
    }
    void* ptr = nullptr;
    int rc = a770_malloc_device(current_device(), bytesize, &ptr);
    if (rc != 0) return map_core_err(rc);
    *dptr = reinterpret_cast<CUdeviceptr>(ptr);
    return CUDA_SUCCESS;
}

CUresult cuMemAlloc(CUdeviceptr* dptr, size_t bytesize) {
    return cuMemAlloc_v2(dptr, bytesize);
}

CUresult cuMemAllocPitch_v2(CUdeviceptr* dptr, size_t* pPitch, size_t WidthInBytes, size_t Height, unsigned int ElementSizeBytes) {
    if (!dptr || !pPitch) return CUDA_ERROR_INVALID_VALUE;
    (void)ElementSizeBytes;
    const size_t align = 512;
    size_t pitch = ((WidthInBytes + align - 1) / align) * align;
    if (pitch == 0) pitch = align;
    CUresult r = cuMemAlloc_v2(dptr, pitch * (Height ? Height : 1));
    if (r == CUDA_SUCCESS) *pPitch = pitch;
    return r;
}

CUresult cuMemAllocPitch(CUdeviceptr* dptr, size_t* pPitch, size_t WidthInBytes, size_t Height, unsigned int ElementSizeBytes) {
    return cuMemAllocPitch_v2(dptr, pPitch, WidthInBytes, Height, ElementSizeBytes);
}

CUresult cuMemFree_v2(CUdeviceptr dptr) {
    if (!dptr) return CUDA_SUCCESS;
    return map_core_err(a770_free(reinterpret_cast<void*>(dptr)));
}

CUresult cuMemFree(CUdeviceptr dptr) {
    return cuMemFree_v2(dptr);
}

CUresult cuMemAllocHost_v2(void** pp, size_t bytesize) {
    if (!pp) return CUDA_ERROR_INVALID_VALUE;
    CUresult r = ensure_init();
    if (r != CUDA_SUCCESS) return r;
    if (bytesize == 0) {
        *pp = nullptr;
        return CUDA_SUCCESS;
    }
    return map_core_err(a770_malloc_host(current_device(), bytesize, pp));
}

CUresult cuMemAllocHost(void** pp, size_t bytesize) {
    return cuMemAllocHost_v2(pp, bytesize);
}

CUresult cuMemHostAlloc(void** pp, size_t bytesize, unsigned int Flags) {
    CUresult r = cuMemAllocHost_v2(pp, bytesize);
    if (r == CUDA_SUCCESS && *pp) {
        std::lock_guard<std::mutex> lk(g_host_reg_mtx);
        g_host_reg_flags[*pp] = Flags;
    }
    return r;
}

CUresult cuMemFreeHost(void* p) {
    if (!p) return CUDA_SUCCESS;
    {
        std::lock_guard<std::mutex> lk(g_host_reg_mtx);
        g_host_reg_flags.erase(p);
    }
    return map_core_err(a770_free(p));
}

CUresult cuMemAllocManaged(CUdeviceptr* dptr, size_t bytesize, unsigned int flags) {
    (void)flags;
    if (!dptr) return CUDA_ERROR_INVALID_VALUE;
    CUresult r = ensure_init();
    if (r != CUDA_SUCCESS) return r;
    if (bytesize == 0) {
        *dptr = 0;
        return CUDA_SUCCESS;
    }
    void* ptr = nullptr;
    int rc = a770_malloc_shared(current_device(), bytesize, &ptr);
    if (rc != 0) return map_core_err(rc);
    *dptr = reinterpret_cast<CUdeviceptr>(ptr);
    return CUDA_SUCCESS;
}

CUresult cuMemHostGetDevicePointer_v2(CUdeviceptr* pdptr, void* p, unsigned int Flags) {
    (void)Flags;
    if (!pdptr || !p) return CUDA_ERROR_INVALID_VALUE;
    *pdptr = reinterpret_cast<CUdeviceptr>(p);
    return CUDA_SUCCESS;
}

CUresult cuMemHostGetDevicePointer(CUdeviceptr* pdptr, void* p, unsigned int Flags) {
    return cuMemHostGetDevicePointer_v2(pdptr, p, Flags);
}

CUresult cuMemHostGetFlags(unsigned int* pFlags, void* p) {
    if (!pFlags || !p) return CUDA_ERROR_INVALID_VALUE;
    std::lock_guard<std::mutex> lk(g_host_reg_mtx);
    auto it = g_host_reg_flags.find(p);
    *pFlags = (it != g_host_reg_flags.end()) ? it->second : 0;
    return CUDA_SUCCESS;
}

CUresult cuMemHostRegister_v2(void* p, size_t bytesize, unsigned int Flags) {
    if (!p || bytesize == 0) return CUDA_ERROR_INVALID_VALUE;
    int rc = a770_host_register(p, bytesize, Flags);
    if (rc == 0) {
        std::lock_guard<std::mutex> lk(g_host_reg_mtx);
        g_host_reg_flags[p] = Flags;
    }
    return map_core_err(rc);
}

CUresult cuMemHostRegister(void* p, size_t bytesize, unsigned int Flags) {
    return cuMemHostRegister_v2(p, bytesize, Flags);
}

CUresult cuMemHostUnregister(void* p) {
    if (!p) return CUDA_ERROR_INVALID_VALUE;
    {
        std::lock_guard<std::mutex> lk(g_host_reg_mtx);
        g_host_reg_flags.erase(p);
    }
    return map_core_err(a770_host_unregister(p));
}

CUresult cuMemGetInfo_v2(size_t* free, size_t* total) {
    CUresult r = ensure_init();
    if (r != CUDA_SUCCESS) return r;
    size_t f = 0, t = 0;
    int rc = a770_get_mem_info(current_device(), &f, &t);
    if (rc != 0) return map_core_err(rc);
    if (free) *free = f;
    if (total) *total = t;
    return CUDA_SUCCESS;
}

CUresult cuMemGetInfo(size_t* free, size_t* total) {
    return cuMemGetInfo_v2(free, total);
}

CUresult cuMemGetAddressRange_v2(CUdeviceptr* pbase, size_t* psize, CUdeviceptr dptr) {
    if (!dptr) return CUDA_ERROR_NOT_FOUND;
    a770_ptr_info_t info{};
    if (a770_query_pointer(reinterpret_cast<const void*>(dptr), &info) != 0 || info.kind == A770_MEM_UNKNOWN) {
        return CUDA_ERROR_NOT_FOUND;
    }
    if (pbase) *pbase = reinterpret_cast<CUdeviceptr>(info.base_ptr);
    if (psize) *psize = info.size;
    return CUDA_SUCCESS;
}

CUresult cuMemGetAddressRange(CUdeviceptr* pbase, size_t* psize, CUdeviceptr dptr) {
    return cuMemGetAddressRange_v2(pbase, psize, dptr);
}

CUresult cuPointerGetAttribute(void* data, int attribute, CUdeviceptr ptr) {
    if (!data) return CUDA_ERROR_INVALID_VALUE;
    a770_ptr_info_t info{};
    a770_query_pointer(reinterpret_cast<const void*>(ptr), &info);

    switch (attribute) {
    case CU_POINTER_ATTRIBUTE_CONTEXT: {
        NvcudaCtx* c = !tl_ctx_stack.empty() ? tl_ctx_stack.back() : get_or_create_primary_ctx(info.device_index >= 0 ? info.device_index : 0);
        *static_cast<CUcontext*>(data) = c;
        break;
    }
    case CU_POINTER_ATTRIBUTE_MEMORY_TYPE: {
        int mtype = 0;
        if (info.kind == A770_MEM_HOST) mtype = CU_MEMORYTYPE_HOST;
        else if (info.kind == A770_MEM_DEVICE) mtype = CU_MEMORYTYPE_DEVICE;
        else if (info.kind == A770_MEM_SHARED) mtype = CU_MEMORYTYPE_UNIFIED;
        *static_cast<int*>(data) = mtype;
        break;
    }
    case CU_POINTER_ATTRIBUTE_DEVICE_POINTER:
        *static_cast<CUdeviceptr*>(data) = (info.kind != A770_MEM_UNKNOWN) ? ptr : 0;
        break;
    case CU_POINTER_ATTRIBUTE_HOST_POINTER:
        *static_cast<void**>(data) = (info.kind == A770_MEM_HOST || info.kind == A770_MEM_SHARED) ? reinterpret_cast<void*>(ptr) : nullptr;
        break;
    case CU_POINTER_ATTRIBUTE_IS_MANAGED:
        *static_cast<int*>(data) = (info.kind == A770_MEM_SHARED) ? 1 : 0;
        break;
    case CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL:
        *static_cast<int*>(data) = info.device_index >= 0 ? info.device_index : 0;
        break;
    case CU_POINTER_ATTRIBUTE_RANGE_START_ADDR:
        *static_cast<CUdeviceptr*>(data) = reinterpret_cast<CUdeviceptr>(info.base_ptr);
        break;
    case CU_POINTER_ATTRIBUTE_RANGE_SIZE:
        *static_cast<size_t*>(data) = info.size;
        break;
    case CU_POINTER_ATTRIBUTE_MAPPED:
        *static_cast<int*>(data) = (info.kind != A770_MEM_UNKNOWN) ? 1 : 0;
        break;
    case CU_POINTER_ATTRIBUTE_SYNC_MEMOPS:
    case CU_POINTER_ATTRIBUTE_IS_LEGACY_CUDA_IPC_CAPABLE:
    case CU_POINTER_ATTRIBUTE_IS_GPU_DIRECT_RDMA_CAPABLE:
        *static_cast<int*>(data) = 0;
        break;
    case CU_POINTER_ATTRIBUTE_BUFFER_ID:
        *static_cast<uint64_t*>(data) = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(info.base_ptr));
        break;
    case CU_POINTER_ATTRIBUTE_MEMPOOL_HANDLE:
        *static_cast<CUmemoryPool*>(data) = nullptr;
        break;
    default:
        *static_cast<uint64_t*>(data) = 0;
        break;
    }
    return CUDA_SUCCESS;
}

CUresult cuPointerGetAttributes(unsigned int numAttributes, int* attributes, void** data, CUdeviceptr ptr) {
    if (!attributes || !data) return CUDA_ERROR_INVALID_VALUE;
    for (unsigned int i = 0; i < numAttributes; ++i) {
        if (!data[i]) continue;
        cuPointerGetAttribute(data[i], attributes[i], ptr);
    }
    return CUDA_SUCCESS;
}

CUresult cuPointerSetAttribute(const void* value, int attribute, CUdeviceptr ptr) {
    (void)value;
    (void)attribute;
    (void)ptr;
    return CUDA_SUCCESS;
}

CUresult cuMemPrefetchAsync(CUdeviceptr devPtr, size_t count, CUdevice dstDevice, CUstream hStream) {
    if (!devPtr || count == 0) return CUDA_SUCCESS;
    a770_stream_t cs = resolve_core_stream(hStream);
    if (!cs) return CUDA_ERROR_INVALID_HANDLE;
    return map_core_err(a770_mem_prefetch_async(reinterpret_cast<const void*>(devPtr), count, dstDevice, cs));
}

CUresult cuMemAdvise(CUdeviceptr devPtr, size_t count, int advice, CUdevice device) {
    (void)devPtr;
    (void)count;
    (void)advice;
    (void)device;
    return CUDA_SUCCESS;
}

/* ---- Async Pool & VMM ---- */
CUresult cuMemAllocAsync(CUdeviceptr* dptr, size_t bytesize, CUstream hStream) {
    a770_stream_t cs_checked = resolve_core_stream(hStream);
    if (!cs_checked) return CUDA_ERROR_INVALID_HANDLE;
    if (!dptr) return CUDA_ERROR_INVALID_VALUE;
    CUresult r = ensure_init();
    if (r != CUDA_SUCCESS) return r;
    if (bytesize == 0) {
        *dptr = 0;
        return CUDA_SUCCESS;
    }
    void* ptr = nullptr;
    int rc = a770_malloc_device_async(bytesize, cs_checked, &ptr);
    if (rc != 0) return map_core_err(rc);
    *dptr = reinterpret_cast<CUdeviceptr>(ptr);
    return CUDA_SUCCESS;
}

CUresult cuMemFreeAsync(CUdeviceptr dptr, CUstream hStream) {
    a770_stream_t cs_checked = resolve_core_stream(hStream);
    if (!cs_checked) return CUDA_ERROR_INVALID_HANDLE;
    if (!dptr) return CUDA_SUCCESS;
    return map_core_err(a770_free_async(reinterpret_cast<void*>(dptr), cs_checked));
}

CUresult cuMemAllocFromPoolAsync(CUdeviceptr* dptr, size_t bytesize, CUmemoryPool pool, CUstream hStream) {
    (void)pool;
    return cuMemAllocAsync(dptr, bytesize, hStream);
}

CUresult cuMemPoolCreate(CUmemoryPool* pool, const CUmemPoolProps* poolProps) {
    if (!pool) return CUDA_ERROR_INVALID_VALUE;
    int dev = (poolProps && poolProps->location.id >= 0) ? poolProps->location.id : current_device();
    if (!is_valid_device(dev)) return CUDA_ERROR_INVALID_DEVICE;
    a770_mempool_t cp = nullptr;
    int rc = a770_mempool_create(dev, &cp);
    if (rc != 0) return map_core_err(rc);
    auto* p = new NvcudaMemPool();
    p->core_pool = cp;
    p->device = dev;
    p->is_default = false;
    {
        std::unique_lock<std::shared_mutex> lk(g_pool_mtx);
        g_pools.insert(p);
    }
    *pool = p;
    return CUDA_SUCCESS;
}

CUresult cuMemPoolDestroy(CUmemoryPool pool) {
    if (!is_live_pool(pool)) return CUDA_ERROR_INVALID_VALUE;
    auto* p = static_cast<NvcudaMemPool*>(pool);
    if (p->is_default) return CUDA_ERROR_INVALID_VALUE;
    {
        std::unique_lock<std::shared_mutex> lk(g_pool_mtx);
        g_pools.erase(p);
        for (auto& kv : g_current_pools) {
            if (kv.second == p) {
                auto dit = g_default_pools.find(kv.first);
                kv.second = (dit != g_default_pools.end()) ? dit->second : nullptr;
            }
        }
    }
    a770_mempool_destroy(p->core_pool);
    delete p;
    return CUDA_SUCCESS;
}

CUresult cuMemPoolTrimTo(CUmemoryPool pool, size_t minBytesToKeep) {
    if (!is_live_pool(pool)) return CUDA_ERROR_INVALID_VALUE;
    auto* p = static_cast<NvcudaMemPool*>(pool);
    return map_core_err(a770_mempool_trim(p->core_pool, minBytesToKeep));
}

CUresult cuMemPoolSetAttribute(CUmemoryPool pool, int attr, void* value) {
    if (!is_live_pool(pool) || !value) return CUDA_ERROR_INVALID_VALUE;
    auto* p = static_cast<NvcudaMemPool*>(pool);
    std::lock_guard<std::mutex> lk(p->mtx);
    switch (attr) {
    case CU_MEMPOOL_ATTR_REUSE_FOLLOW_EVENT_DEPENDENCIES: p->reuse_follow_event = *static_cast<int*>(value); break;
    case CU_MEMPOOL_ATTR_REUSE_ALLOW_OPPORTUNISTIC: p->reuse_opportunistic = *static_cast<int*>(value); break;
    case CU_MEMPOOL_ATTR_REUSE_ALLOW_INTERNAL_DEPENDENCIES: p->reuse_internal = *static_cast<int*>(value); break;
    case CU_MEMPOOL_ATTR_RELEASE_THRESHOLD: p->release_threshold = *static_cast<uint64_t*>(value); break;
    case CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH: p->reserved_mem_high = *static_cast<uint64_t*>(value); break;
    case CU_MEMPOOL_ATTR_USED_MEM_HIGH: p->used_mem_high = *static_cast<uint64_t*>(value); break;
    default: break;
    }
    return CUDA_SUCCESS;
}

CUresult cuMemPoolGetAttribute(CUmemoryPool pool, int attr, void* value) {
    if (!is_live_pool(pool) || !value) return CUDA_ERROR_INVALID_VALUE;
    auto* p = static_cast<NvcudaMemPool*>(pool);
    std::lock_guard<std::mutex> lk(p->mtx);
    switch (attr) {
    case CU_MEMPOOL_ATTR_REUSE_FOLLOW_EVENT_DEPENDENCIES: *static_cast<int*>(value) = p->reuse_follow_event; break;
    case CU_MEMPOOL_ATTR_REUSE_ALLOW_OPPORTUNISTIC: *static_cast<int*>(value) = p->reuse_opportunistic; break;
    case CU_MEMPOOL_ATTR_REUSE_ALLOW_INTERNAL_DEPENDENCIES: *static_cast<int*>(value) = p->reuse_internal; break;
    case CU_MEMPOOL_ATTR_RELEASE_THRESHOLD: *static_cast<uint64_t*>(value) = p->release_threshold; break;
    case CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT: *static_cast<uint64_t*>(value) = p->reserved_mem_current; break;
    case CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH: *static_cast<uint64_t*>(value) = p->reserved_mem_high; break;
    case CU_MEMPOOL_ATTR_USED_MEM_CURRENT: *static_cast<uint64_t*>(value) = p->used_mem_current; break;
    case CU_MEMPOOL_ATTR_USED_MEM_HIGH: *static_cast<uint64_t*>(value) = p->used_mem_high; break;
    default: *static_cast<uint64_t*>(value) = 0; break;
    }
    return CUDA_SUCCESS;
}

CUresult cuMemPoolSetAccess(CUmemoryPool pool, const CUmemAccessDesc* map, size_t count) {
    (void)map; (void)count;
    return is_live_pool(pool) ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}

CUresult cuMemPoolGetAccess(int* flags, CUmemoryPool memPool, CUmemLocation* location) {
    (void)location;
    if (!flags || !is_live_pool(memPool)) return CUDA_ERROR_INVALID_VALUE;
    *flags = 3; /* READWRITE */
    return CUDA_SUCCESS;
}

CUresult cuMemAddressReserve(CUdeviceptr* ptr, size_t size, size_t alignment, CUdeviceptr addr, unsigned long long flags) {
    (void)flags;
    if (!ptr) return CUDA_ERROR_INVALID_VALUE;
    void* out = nullptr;
    int rc = a770_vmm_reserve(&out, size, alignment, reinterpret_cast<void*>(addr));
    if (rc != 0) return map_core_err(rc);
    *ptr = reinterpret_cast<CUdeviceptr>(out);
    return CUDA_SUCCESS;
}

CUresult cuMemAddressFree(CUdeviceptr ptr, size_t size) {
    if (!ptr) return CUDA_SUCCESS;
    return map_core_err(a770_vmm_release(reinterpret_cast<void*>(ptr), size));
}

CUresult cuMemCreate(CUmemGenericAllocationHandle* handle, size_t size, const CUmemAllocationProp* prop, unsigned long long flags) {
    (void)flags;
    if (!handle) return CUDA_ERROR_INVALID_VALUE;
    int dev = (prop && prop->location.id >= 0) ? prop->location.id : current_device();
    uint64_t h = 0;
    int rc = a770_vmm_create(dev, size, &h);
    if (rc != 0) return map_core_err(rc);
    *handle = h;
    return CUDA_SUCCESS;
}

CUresult cuMemRelease(CUmemGenericAllocationHandle handle) {
    if (!handle) return CUDA_SUCCESS;
    return map_core_err(a770_vmm_destroy(handle));
}

CUresult cuMemMap(CUdeviceptr ptr, size_t size, size_t offset, CUmemGenericAllocationHandle handle, unsigned long long flags) {
    (void)flags;
    if (!ptr) return CUDA_ERROR_INVALID_VALUE;
    return map_core_err(a770_vmm_map(reinterpret_cast<void*>(ptr), size, offset, handle));
}

CUresult cuMemUnmap(CUdeviceptr ptr, size_t size) {
    if (!ptr) return CUDA_SUCCESS;
    return map_core_err(a770_vmm_unmap(reinterpret_cast<void*>(ptr), size));
}

CUresult cuMemSetAccess(CUdeviceptr ptr, size_t size, const CUmemAccessDesc* desc, size_t count) {
    (void)ptr; (void)size; (void)desc; (void)count;
    return CUDA_SUCCESS;
}

CUresult cuMemGetAllocationGranularity(size_t* granularity, const CUmemAllocationProp* prop, int option) {
    (void)option;
    if (!granularity) return CUDA_ERROR_INVALID_VALUE;
    int dev = (prop && prop->location.id >= 0) ? prop->location.id : current_device();
    size_t g = a770_vmm_granularity(dev);
    *granularity = g ? g : (2ULL * 1024 * 1024);
    return CUDA_SUCCESS;
}

/* ---- Copies & Memset ---- */
CUresult cuMemcpy(CUdeviceptr dst, CUdeviceptr src, size_t ByteCount) {
    if (ByteCount == 0) return CUDA_SUCCESS;
    mark_global_written_if_tracked(reinterpret_cast<const void*>(dst), ByteCount);
    return map_core_err(a770_memcpy(reinterpret_cast<void*>(dst), reinterpret_cast<const void*>(src), ByteCount, cudaMemcpyDefault));
}

CUresult cuMemcpyAsync(CUdeviceptr dst, CUdeviceptr src, size_t ByteCount, CUstream hStream) {
    a770_stream_t cs_checked = resolve_core_stream(hStream);
    if (!cs_checked) return CUDA_ERROR_INVALID_HANDLE;
    if (ByteCount == 0) return CUDA_SUCCESS;
    NvcudaStream* s = resolve_stream_obj(hStream);
    if (s) {
        std::lock_guard<std::mutex> lk(s->mtx);
        if (s->capturing && s->capture_graph) {
            auto node = std::make_shared<GraphNode>();
            node->type = CU_GRAPH_NODE_TYPE_MEMCPY;
            node->dst = reinterpret_cast<void*>(dst);
            node->src = reinterpret_cast<const void*>(src);
            node->bytes = ByteCount;
            node->kind = cudaMemcpyDefault;
            std::lock_guard<std::mutex> glk(s->capture_graph->mtx);
            s->capture_graph->nodes.push_back(node);
            return CUDA_SUCCESS;
        }
    }
    mark_global_written_if_tracked(reinterpret_cast<const void*>(dst), ByteCount);
    return map_core_err(a770_memcpy_async(reinterpret_cast<void*>(dst), reinterpret_cast<const void*>(src), ByteCount, cudaMemcpyDefault, cs_checked));
}

CUresult cuMemcpyHtoD_v2(CUdeviceptr dstDevice, const void* srcHost, size_t ByteCount) {
    if (ByteCount == 0) return CUDA_SUCCESS;
    mark_global_written_if_tracked(reinterpret_cast<const void*>(dstDevice), ByteCount);
    return map_core_err(a770_memcpy(reinterpret_cast<void*>(dstDevice), srcHost, ByteCount, cudaMemcpyHostToDevice));
}
CUresult cuMemcpyHtoD(CUdeviceptr dstDevice, const void* srcHost, size_t ByteCount) {
    return cuMemcpyHtoD_v2(dstDevice, srcHost, ByteCount);
}

CUresult cuMemcpyHtoDAsync_v2(CUdeviceptr dstDevice, const void* srcHost, size_t ByteCount, CUstream hStream) {
    a770_stream_t cs_checked = resolve_core_stream(hStream);
    if (!cs_checked) return CUDA_ERROR_INVALID_HANDLE;
    if (ByteCount == 0) return CUDA_SUCCESS;
    NvcudaStream* s = resolve_stream_obj(hStream);
    if (s) {
        std::lock_guard<std::mutex> lk(s->mtx);
        if (s->capturing && s->capture_graph) {
            auto node = std::make_shared<GraphNode>();
            node->type = CU_GRAPH_NODE_TYPE_MEMCPY;
            node->dst = reinterpret_cast<void*>(dstDevice);
            node->src = srcHost;
            node->bytes = ByteCount;
            node->kind = cudaMemcpyHostToDevice;
            std::lock_guard<std::mutex> glk(s->capture_graph->mtx);
            s->capture_graph->nodes.push_back(node);
            return CUDA_SUCCESS;
        }
    }
    mark_global_written_if_tracked(reinterpret_cast<const void*>(dstDevice), ByteCount);
    return map_core_err(a770_memcpy_async(reinterpret_cast<void*>(dstDevice), srcHost, ByteCount, cudaMemcpyHostToDevice, cs_checked));
}
CUresult cuMemcpyHtoDAsync(CUdeviceptr dstDevice, const void* srcHost, size_t ByteCount, CUstream hStream) {
    return cuMemcpyHtoDAsync_v2(dstDevice, srcHost, ByteCount, hStream);
}

CUresult cuMemcpyDtoH_v2(void* dstHost, CUdeviceptr srcDevice, size_t ByteCount) {
    if (ByteCount == 0) return CUDA_SUCCESS;
    return map_core_err(a770_memcpy(dstHost, reinterpret_cast<const void*>(srcDevice), ByteCount, cudaMemcpyDeviceToHost));
}
CUresult cuMemcpyDtoH(void* dstHost, CUdeviceptr srcDevice, size_t ByteCount) {
    return cuMemcpyDtoH_v2(dstHost, srcDevice, ByteCount);
}

CUresult cuMemcpyDtoHAsync_v2(void* dstHost, CUdeviceptr srcDevice, size_t ByteCount, CUstream hStream) {
    a770_stream_t cs_checked = resolve_core_stream(hStream);
    if (!cs_checked) return CUDA_ERROR_INVALID_HANDLE;
    if (ByteCount == 0) return CUDA_SUCCESS;
    NvcudaStream* s = resolve_stream_obj(hStream);
    if (s) {
        std::lock_guard<std::mutex> lk(s->mtx);
        if (s->capturing && s->capture_graph) {
            auto node = std::make_shared<GraphNode>();
            node->type = CU_GRAPH_NODE_TYPE_MEMCPY;
            node->dst = dstHost;
            node->src = reinterpret_cast<const void*>(srcDevice);
            node->bytes = ByteCount;
            node->kind = cudaMemcpyDeviceToHost;
            std::lock_guard<std::mutex> glk(s->capture_graph->mtx);
            s->capture_graph->nodes.push_back(node);
            return CUDA_SUCCESS;
        }
    }
    return map_core_err(a770_memcpy_async(dstHost, reinterpret_cast<const void*>(srcDevice), ByteCount, cudaMemcpyDeviceToHost, cs_checked));
}
CUresult cuMemcpyDtoHAsync(void* dstHost, CUdeviceptr srcDevice, size_t ByteCount, CUstream hStream) {
    return cuMemcpyDtoHAsync_v2(dstHost, srcDevice, ByteCount, hStream);
}

CUresult cuMemcpyDtoD_v2(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount) {
    if (ByteCount == 0) return CUDA_SUCCESS;
    mark_global_written_if_tracked(reinterpret_cast<const void*>(dstDevice), ByteCount);
    return map_core_err(a770_memcpy(reinterpret_cast<void*>(dstDevice), reinterpret_cast<const void*>(srcDevice), ByteCount, cudaMemcpyDeviceToDevice));
}
CUresult cuMemcpyDtoD(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount) {
    return cuMemcpyDtoD_v2(dstDevice, srcDevice, ByteCount);
}

CUresult cuMemcpyDtoDAsync_v2(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount, CUstream hStream) {
    a770_stream_t cs_checked = resolve_core_stream(hStream);
    if (!cs_checked) return CUDA_ERROR_INVALID_HANDLE;
    if (ByteCount == 0) return CUDA_SUCCESS;
    NvcudaStream* s = resolve_stream_obj(hStream);
    if (s) {
        std::lock_guard<std::mutex> lk(s->mtx);
        if (s->capturing && s->capture_graph) {
            auto node = std::make_shared<GraphNode>();
            node->type = CU_GRAPH_NODE_TYPE_MEMCPY;
            node->dst = reinterpret_cast<void*>(dstDevice);
            node->src = reinterpret_cast<const void*>(srcDevice);
            node->bytes = ByteCount;
            node->kind = cudaMemcpyDeviceToDevice;
            std::lock_guard<std::mutex> glk(s->capture_graph->mtx);
            s->capture_graph->nodes.push_back(node);
            return CUDA_SUCCESS;
        }
    }
    mark_global_written_if_tracked(reinterpret_cast<const void*>(dstDevice), ByteCount);
    return map_core_err(a770_memcpy_async(reinterpret_cast<void*>(dstDevice), reinterpret_cast<const void*>(srcDevice), ByteCount, cudaMemcpyDeviceToDevice, cs_checked));
}
CUresult cuMemcpyDtoDAsync(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount, CUstream hStream) {
    return cuMemcpyDtoDAsync_v2(dstDevice, srcDevice, ByteCount, hStream);
}

CUresult cuMemcpy2DAsync_v2(const CUDA_MEMCPY2D* pCopy, CUstream hStream) {
    a770_stream_t cs_checked = resolve_core_stream(hStream);
    if (!cs_checked) return CUDA_ERROR_INVALID_HANDLE;
    if (!pCopy) return CUDA_ERROR_INVALID_VALUE;
    if (pCopy->WidthInBytes == 0 || pCopy->Height == 0) return CUDA_SUCCESS;

    const uint8_t* src_base = nullptr;
    size_t spitch = pCopy->srcPitch ? pCopy->srcPitch : pCopy->WidthInBytes;
    if (pCopy->srcMemoryType == CU_MEMORYTYPE_ARRAY) {
        NvcudaArray* sarr = lookup_live_array(pCopy->srcArray);
        if (!sarr || !sarr->dev_ptr) return CUDA_ERROR_INVALID_HANDLE;
        src_base = static_cast<const uint8_t*>(sarr->dev_ptr);
        spitch = sarr->pitch_bytes;
    } else if (pCopy->srcMemoryType == CU_MEMORYTYPE_HOST) {
        src_base = static_cast<const uint8_t*>(pCopy->srcHost);
    } else {
        src_base = pCopy->srcDevice ? reinterpret_cast<const uint8_t*>(pCopy->srcDevice)
                                    : static_cast<const uint8_t*>(pCopy->srcHost);
    }

    uint8_t* dst_base = nullptr;
    size_t dpitch = pCopy->dstPitch ? pCopy->dstPitch : pCopy->WidthInBytes;
    if (pCopy->dstMemoryType == CU_MEMORYTYPE_ARRAY) {
        NvcudaArray* darr = lookup_live_array(pCopy->dstArray);
        if (!darr || !darr->dev_ptr) return CUDA_ERROR_INVALID_HANDLE;
        dst_base = static_cast<uint8_t*>(darr->dev_ptr);
        dpitch = darr->pitch_bytes;
    } else if (pCopy->dstMemoryType == CU_MEMORYTYPE_HOST) {
        dst_base = static_cast<uint8_t*>(pCopy->dstHost);
    } else {
        dst_base = pCopy->dstDevice ? reinterpret_cast<uint8_t*>(pCopy->dstDevice)
                                    : static_cast<uint8_t*>(pCopy->dstHost);
    }

    if (!src_base || !dst_base) return CUDA_ERROR_INVALID_VALUE;
    const void* src = src_base + pCopy->srcY * spitch + pCopy->srcXInBytes;
    void* dst = dst_base + pCopy->dstY * dpitch + pCopy->dstXInBytes;
    int kind = mem_kind_from_cu(pCopy->srcMemoryType, pCopy->dstMemoryType);
    return map_core_err(a770_memcpy_2d_async(dst, dpitch, src, spitch, pCopy->WidthInBytes, pCopy->Height, kind, cs_checked));
}
CUresult cuMemcpy2DAsync(const CUDA_MEMCPY2D* pCopy, CUstream hStream) {
    return cuMemcpy2DAsync_v2(pCopy, hStream);
}

CUresult cuMemcpy2D_v2(const CUDA_MEMCPY2D* pCopy) {
    a770_stream_t cs = a770_get_default_stream(current_device());
    CUresult r = cuMemcpy2DAsync_v2(pCopy, nullptr);
    if (r == CUDA_SUCCESS) a770_stream_synchronize(cs);
    return r;
}
CUresult cuMemcpy2D(const CUDA_MEMCPY2D* pCopy) {
    return cuMemcpy2D_v2(pCopy);
}
CUresult cuMemcpy2DUnaligned_v2(const CUDA_MEMCPY2D* pCopy) {
    return cuMemcpy2D_v2(pCopy);
}
CUresult cuMemcpy2DUnaligned(const CUDA_MEMCPY2D* pCopy) {
    return cuMemcpy2D_v2(pCopy);
}

CUresult cuMemcpy3DAsync_v2(const CUDA_MEMCPY3D* pCopy, CUstream hStream) {
    if (!pCopy) return CUDA_ERROR_INVALID_VALUE;
    if (pCopy->WidthInBytes == 0 || pCopy->Height == 0 || pCopy->Depth == 0) return CUDA_SUCCESS;

    const uint8_t* src_base = nullptr;
    size_t spitch = pCopy->srcPitch ? pCopy->srcPitch : pCopy->WidthInBytes;
    size_t sheight = pCopy->srcHeight ? pCopy->srcHeight : pCopy->Height;
    if (pCopy->srcMemoryType == CU_MEMORYTYPE_ARRAY) {
        NvcudaArray* sarr = lookup_live_array(pCopy->srcArray);
        if (!sarr || !sarr->dev_ptr) return CUDA_ERROR_INVALID_HANDLE;
        src_base = static_cast<const uint8_t*>(sarr->dev_ptr);
        spitch = sarr->pitch_bytes;
        sheight = sarr->eff_height;
    } else if (pCopy->srcMemoryType == CU_MEMORYTYPE_HOST) {
        src_base = static_cast<const uint8_t*>(pCopy->srcHost);
    } else {
        src_base = pCopy->srcDevice ? reinterpret_cast<const uint8_t*>(pCopy->srcDevice)
                                    : static_cast<const uint8_t*>(pCopy->srcHost);
    }

    uint8_t* dst_base = nullptr;
    size_t dpitch = pCopy->dstPitch ? pCopy->dstPitch : pCopy->WidthInBytes;
    size_t dheight = pCopy->dstHeight ? pCopy->dstHeight : pCopy->Height;
    if (pCopy->dstMemoryType == CU_MEMORYTYPE_ARRAY) {
        NvcudaArray* darr = lookup_live_array(pCopy->dstArray);
        if (!darr || !darr->dev_ptr) return CUDA_ERROR_INVALID_HANDLE;
        dst_base = static_cast<uint8_t*>(darr->dev_ptr);
        dpitch = darr->pitch_bytes;
        dheight = darr->eff_height;
    } else if (pCopy->dstMemoryType == CU_MEMORYTYPE_HOST) {
        dst_base = static_cast<uint8_t*>(pCopy->dstHost);
    } else {
        dst_base = pCopy->dstDevice ? reinterpret_cast<uint8_t*>(pCopy->dstDevice)
                                    : static_cast<uint8_t*>(pCopy->dstHost);
    }

    if (!src_base || !dst_base) return CUDA_ERROR_INVALID_VALUE;
    size_t s_slice = spitch * sheight;
    size_t d_slice = dpitch * dheight;
    int kind = mem_kind_from_cu(pCopy->srcMemoryType, pCopy->dstMemoryType);
    a770_stream_t cs = resolve_core_stream(hStream);
    if (!cs) return CUDA_ERROR_INVALID_HANDLE;
    for (size_t z = 0; z < pCopy->Depth; ++z) {
        const void* src = src_base + (pCopy->srcZ + z) * s_slice + pCopy->srcY * spitch + pCopy->srcXInBytes;
        void* dst = dst_base + (pCopy->dstZ + z) * d_slice + pCopy->dstY * dpitch + pCopy->dstXInBytes;
        int rc = a770_memcpy_2d_async(dst, dpitch, src, spitch, pCopy->WidthInBytes, pCopy->Height, kind, cs);
        if (rc != 0) return map_core_err(rc);
    }
    return CUDA_SUCCESS;
}
CUresult cuMemcpy3DAsync(const CUDA_MEMCPY3D* pCopy, CUstream hStream) {
    return cuMemcpy3DAsync_v2(pCopy, hStream);
}

CUresult cuMemcpy3D_v2(const CUDA_MEMCPY3D* pCopy) {
    a770_stream_t cs = a770_get_default_stream(current_device());
    CUresult r = cuMemcpy3DAsync_v2(pCopy, nullptr);
    if (r == CUDA_SUCCESS) a770_stream_synchronize(cs);
    return r;
}
CUresult cuMemcpy3D(const CUDA_MEMCPY3D* pCopy) {
    return cuMemcpy3D_v2(pCopy);
}

CUresult cuMemsetD8Async(CUdeviceptr dstDevice, unsigned char uc, size_t N, CUstream hStream) {
    a770_stream_t cs_checked = resolve_core_stream(hStream);
    if (!cs_checked) return CUDA_ERROR_INVALID_HANDLE;
    if (N == 0) return CUDA_SUCCESS;
    NvcudaStream* s = resolve_stream_obj(hStream);
    if (s) {
        std::lock_guard<std::mutex> lk(s->mtx);
        if (s->capturing && s->capture_graph) {
            auto node = std::make_shared<GraphNode>();
            node->type = CU_GRAPH_NODE_TYPE_MEMSET;
            node->dst = reinterpret_cast<void*>(dstDevice);
            node->memset_val = uc;
            node->memset_elem_size = 1;
            node->memset_count = N;
            std::lock_guard<std::mutex> glk(s->capture_graph->mtx);
            s->capture_graph->nodes.push_back(node);
            return CUDA_SUCCESS;
        }
    }
    return map_core_err(a770_memset_async(reinterpret_cast<void*>(dstDevice), uc, N, cs_checked));
}

CUresult cuMemsetD8_v2(CUdeviceptr dstDevice, unsigned char uc, size_t N) {
    a770_stream_t cs = a770_get_default_stream(current_device());
    CUresult r = cuMemsetD8Async(dstDevice, uc, N, nullptr);
    if (r == CUDA_SUCCESS) a770_stream_synchronize(cs);
    return r;
}
CUresult cuMemsetD8(CUdeviceptr dstDevice, unsigned char uc, size_t N) {
    return cuMemsetD8_v2(dstDevice, uc, N);
}

CUresult cuMemsetD16Async(CUdeviceptr dstDevice, unsigned short us, size_t N, CUstream hStream) {
    a770_stream_t cs_checked = resolve_core_stream(hStream);
    if (!cs_checked) return CUDA_ERROR_INVALID_HANDLE;
    if (N == 0) return CUDA_SUCCESS;
    NvcudaStream* s = resolve_stream_obj(hStream);
    if (s) {
        std::lock_guard<std::mutex> lk(s->mtx);
        if (s->capturing && s->capture_graph) {
            auto node = std::make_shared<GraphNode>();
            node->type = CU_GRAPH_NODE_TYPE_MEMSET;
            node->dst = reinterpret_cast<void*>(dstDevice);
            node->memset_val = us;
            node->memset_elem_size = 2;
            node->memset_count = N;
            std::lock_guard<std::mutex> glk(s->capture_graph->mtx);
            s->capture_graph->nodes.push_back(node);
            return CUDA_SUCCESS;
        }
    }
    return map_core_err(a770_memset_d16_async(reinterpret_cast<void*>(dstDevice), us, N, cs_checked));
}

CUresult cuMemsetD16_v2(CUdeviceptr dstDevice, unsigned short us, size_t N) {
    a770_stream_t cs = a770_get_default_stream(current_device());
    CUresult r = cuMemsetD16Async(dstDevice, us, N, nullptr);
    if (r == CUDA_SUCCESS) a770_stream_synchronize(cs);
    return r;
}
CUresult cuMemsetD16(CUdeviceptr dstDevice, unsigned short us, size_t N) {
    return cuMemsetD16_v2(dstDevice, us, N);
}

CUresult cuMemsetD32Async(CUdeviceptr dstDevice, unsigned int ui, size_t N, CUstream hStream) {
    a770_stream_t cs_checked = resolve_core_stream(hStream);
    if (!cs_checked) return CUDA_ERROR_INVALID_HANDLE;
    if (N == 0) return CUDA_SUCCESS;
    NvcudaStream* s = resolve_stream_obj(hStream);
    if (s) {
        std::lock_guard<std::mutex> lk(s->mtx);
        if (s->capturing && s->capture_graph) {
            auto node = std::make_shared<GraphNode>();
            node->type = CU_GRAPH_NODE_TYPE_MEMSET;
            node->dst = reinterpret_cast<void*>(dstDevice);
            node->memset_val = ui;
            node->memset_elem_size = 4;
            node->memset_count = N;
            std::lock_guard<std::mutex> glk(s->capture_graph->mtx);
            s->capture_graph->nodes.push_back(node);
            return CUDA_SUCCESS;
        }
    }
    return map_core_err(a770_memset_d32_async(reinterpret_cast<void*>(dstDevice), ui, N, cs_checked));
}

CUresult cuMemsetD32_v2(CUdeviceptr dstDevice, unsigned int ui, size_t N) {
    a770_stream_t cs = a770_get_default_stream(current_device());
    CUresult r = cuMemsetD32Async(dstDevice, ui, N, nullptr);
    if (r == CUDA_SUCCESS) a770_stream_synchronize(cs);
    return r;
}
CUresult cuMemsetD32(CUdeviceptr dstDevice, unsigned int ui, size_t N) {
    return cuMemsetD32_v2(dstDevice, ui, N);
}

CUresult cuMemsetD2D8Async(CUdeviceptr dstDevice, size_t dstPitch, unsigned char uc, size_t Width, size_t Height, CUstream hStream) {
    a770_stream_t cs = resolve_core_stream(hStream);
    if (!cs) return CUDA_ERROR_INVALID_HANDLE;
    for (size_t y = 0; y < Height; ++y) {
        int rc = a770_memset_async(reinterpret_cast<uint8_t*>(dstDevice) + y * dstPitch, uc, Width, cs);
        if (rc != 0) return map_core_err(rc);
    }
    return CUDA_SUCCESS;
}
CUresult cuMemsetD2D8_v2(CUdeviceptr dstDevice, size_t dstPitch, unsigned char uc, size_t Width, size_t Height) {
    a770_stream_t cs = a770_get_default_stream(current_device());
    CUresult r = cuMemsetD2D8Async(dstDevice, dstPitch, uc, Width, Height, nullptr);
    if (r == CUDA_SUCCESS) a770_stream_synchronize(cs);
    return r;
}
CUresult cuMemsetD2D8(CUdeviceptr dstDevice, size_t dstPitch, unsigned char uc, size_t Width, size_t Height) {
    return cuMemsetD2D8_v2(dstDevice, dstPitch, uc, Width, Height);
}
CUresult cuMemsetD2D16Async(CUdeviceptr dstDevice, size_t dstPitch, unsigned short us, size_t Width, size_t Height, CUstream hStream) {
    a770_stream_t cs = resolve_core_stream(hStream);
    if (!cs) return CUDA_ERROR_INVALID_HANDLE;
    for (size_t y = 0; y < Height; ++y) {
        int rc = a770_memset_d16_async(reinterpret_cast<uint8_t*>(dstDevice) + y * dstPitch, us, Width, cs);
        if (rc != 0) return map_core_err(rc);
    }
    return CUDA_SUCCESS;
}
CUresult cuMemsetD2D16_v2(CUdeviceptr dstDevice, size_t dstPitch, unsigned short us, size_t Width, size_t Height) {
    a770_stream_t cs = a770_get_default_stream(current_device());
    CUresult r = cuMemsetD2D16Async(dstDevice, dstPitch, us, Width, Height, nullptr);
    if (r == CUDA_SUCCESS) a770_stream_synchronize(cs);
    return r;
}
CUresult cuMemsetD2D32Async(CUdeviceptr dstDevice, size_t dstPitch, unsigned int ui, size_t Width, size_t Height, CUstream hStream) {
    a770_stream_t cs = resolve_core_stream(hStream);
    if (!cs) return CUDA_ERROR_INVALID_HANDLE;
    for (size_t y = 0; y < Height; ++y) {
        int rc = a770_memset_d32_async(reinterpret_cast<uint8_t*>(dstDevice) + y * dstPitch, ui, Width, cs);
        if (rc != 0) return map_core_err(rc);
    }
    return CUDA_SUCCESS;
}
CUresult cuMemsetD2D32_v2(CUdeviceptr dstDevice, size_t dstPitch, unsigned int ui, size_t Width, size_t Height) {
    a770_stream_t cs = a770_get_default_stream(current_device());
    CUresult r = cuMemsetD2D32Async(dstDevice, dstPitch, ui, Width, Height, nullptr);
    if (r == CUDA_SUCCESS) a770_stream_synchronize(cs);
    return r;
}

/* ---- Modules & Libraries ---- */
CUresult cuModuleLoad(CUmodule* module, const char* fname) {
    if (!module || !fname) return CUDA_ERROR_INVALID_VALUE;
    std::ifstream ifs(fname, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) return CUDA_ERROR_FILE_NOT_FOUND;
    std::streamsize sz = ifs.tellg();
    if (sz <= 0) return CUDA_ERROR_INVALID_IMAGE;
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), sz)) return CUDA_ERROR_FILE_NOT_FOUND;
    return load_module_from_bytes(current_device(), buf.data(), buf.size(), module);
}

CUresult cuModuleLoadData(CUmodule* module, const void* image) {
    if (!module || !image) return CUDA_ERROR_INVALID_VALUE;
    const void* data = nullptr;
    size_t size = 0;
    if (!sniff_image_size(image, &data, &size)) return CUDA_ERROR_INVALID_IMAGE;
    return load_module_from_bytes(current_device(), data, size, module);
}

CUresult cuModuleLoadDataEx(CUmodule* module, const void* image, unsigned int numOptions, int* options, void** optionValues) {
    (void)numOptions; (void)options; (void)optionValues;
    return cuModuleLoadData(module, image);
}

CUresult cuModuleLoadFatBinary(CUmodule* module, const void* fatCubin) {
    return cuModuleLoadData(module, fatCubin);
}

/* ---- JIT Linker (cuLink*) for Numba CUDA / PTX linking ---- */
namespace {
struct NvcudaLinkState {
    std::vector<std::string> ptx_units;
    std::vector<std::vector<uint8_t>> bin_units;
    std::vector<uint8_t> linked_output;
    char* info_log_buf = nullptr;
    size_t info_log_cap = 0;
    char* err_log_buf = nullptr;
    size_t err_log_cap = 0;
    std::string info_log;
    std::string err_log;
};

static std::shared_mutex g_link_mtx;
static std::unordered_set<NvcudaLinkState*> g_link_states;

static bool is_live_link_state(void* st) {
    if (!st) return false;
    std::shared_lock<std::shared_mutex> lk(g_link_mtx);
    return g_link_states.count(static_cast<NvcudaLinkState*>(st)) > 0;
}

static bool looks_like_ptx_text(const uint8_t* p, size_t n) {
    size_t i = 0;
    while (i < n && (p[i] == ' ' || p[i] == '\t' || p[i] == '\r' || p[i] == '\n')) ++i;
    if (i >= n) return false;
    /* Check for common PTX starters or C/PTX comment headers */
    const char* s = reinterpret_cast<const char*>(p + i);
    size_t rem = n - i;
    if (rem >= 8 && std::memcmp(s, ".version", 8) == 0) return true;
    if (rem >= 7 && std::memcmp(s, ".target", 7) == 0) return true;
    if (rem >= 2 && s[0] == '/' && (s[1] == '/' || s[1] == '*')) return true;
    if (rem >= 6 && std::memcmp(s, ".entry", 6) == 0) return true;
    if (rem >= 13 && std::memcmp(s, ".address_size", 13) == 0) return true;
    return false;
}

static void strip_duplicate_ptx_header(const std::string& ptx, std::string& out) {
    out.clear();
    out.reserve(ptx.size());
    size_t pos = 0;
    while (pos < ptx.size()) {
        size_t eol = ptx.find('\n', pos);
        size_t next = (eol == std::string::npos) ? ptx.size() : (eol + 1);
        std::string line = ptx.substr(pos, next - pos);
        size_t k = 0;
        while (k < line.size() && (line[k] == ' ' || line[k] == '\t')) ++k;
        bool is_hdr = (line.compare(k, 8, ".version") == 0) ||
                      (line.compare(k, 7, ".target") == 0) ||
                      (line.compare(k, 13, ".address_size") == 0);
        if (!is_hdr) {
            out += line;
        }
        pos = next;
    }
}

static void write_jit_log(char* dst, size_t cap, const std::string& msg) {
    if (!dst || cap == 0) return;
    size_t n = std::min<size_t>(msg.size(), cap - 1);
    if (n > 0) std::memcpy(dst, msg.data(), n);
    dst[n] = '\0';
}
} // namespace

CUresult cuLinkCreate_v2(unsigned int numOptions, int* options, void** optionValues, void** stateOut) {
    if (!stateOut) return CUDA_ERROR_INVALID_VALUE;
    CUresult r = ensure_init();
    if (r != CUDA_SUCCESS) return r;
    auto* st = new (std::nothrow) NvcudaLinkState();
    if (!st) return CUDA_ERROR_OUT_OF_MEMORY;
    if (options && optionValues) {
        for (unsigned int i = 0; i < numOptions; ++i) {
            /* CU_JIT_INFO_LOG_BUFFER=3, SIZE=4, ERROR_LOG_BUFFER=5, SIZE=6 */
            if (options[i] == 3) st->info_log_buf = static_cast<char*>(optionValues[i]);
            else if (options[i] == 4) st->info_log_cap = reinterpret_cast<size_t>(optionValues[i]);
            else if (options[i] == 5) st->err_log_buf = static_cast<char*>(optionValues[i]);
            else if (options[i] == 6) st->err_log_cap = reinterpret_cast<size_t>(optionValues[i]);
        }
    }
    {
        std::unique_lock<std::shared_mutex> lk(g_link_mtx);
        g_link_states.insert(st);
    }
    *stateOut = st;
    A770_TRACE("cuLinkCreate_v2 -> state=%p numOptions=%u", st, numOptions);
    return CUDA_SUCCESS;
}

CUresult cuLinkCreate(unsigned int numOptions, int* options, void** optionValues, void** stateOut) {
    return cuLinkCreate_v2(numOptions, options, optionValues, stateOut);
}

CUresult cuLinkAddData_v2(
    void* state,
    int type,
    void* data,
    size_t size,
    const char* name,
    unsigned int numOptions,
    int* options,
    void** optionValues) {
    (void)numOptions; (void)options; (void)optionValues;
    if (!is_live_link_state(state)) return CUDA_ERROR_INVALID_HANDLE;
    if (!data || size == 0) return CUDA_ERROR_INVALID_VALUE;
    auto* st = static_cast<NvcudaLinkState*>(state);
    const auto* bytes = static_cast<const uint8_t*>(data);

    /* CU_JIT_INPUT_PTX == 1 */
    if (type == 1 || looks_like_ptx_text(bytes, size)) {
        size_t len = size;
        while (len > 0 && bytes[len - 1] == 0) --len;
        std::string s(reinterpret_cast<const char*>(bytes), len);
        st->ptx_units.push_back(std::move(s));
        A770_TRACE("cuLinkAddData_v2: PTX '%s' len=%zu (total_ptx=%zu)", name ? name : "<mem>", len, st->ptx_units.size());
    } else {
        st->bin_units.emplace_back(bytes, bytes + size);
        A770_TRACE("cuLinkAddData_v2: BIN type=%d '%s' size=%zu (total_bin=%zu)", type, name ? name : "<mem>", size, st->bin_units.size());
    }
    return CUDA_SUCCESS;
}

CUresult cuLinkAddData(
    void* state,
    int type,
    void* data,
    size_t size,
    const char* name,
    unsigned int numOptions,
    int* options,
    void** optionValues) {
    return cuLinkAddData_v2(state, type, data, size, name, numOptions, options, optionValues);
}

CUresult cuLinkAddFile_v2(
    void* state,
    int type,
    const char* path,
    unsigned int numOptions,
    int* options,
    void** optionValues) {
    if (!is_live_link_state(state)) return CUDA_ERROR_INVALID_HANDLE;
    if (!path || path[0] == '\0') return CUDA_ERROR_INVALID_VALUE;
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) return CUDA_ERROR_FILE_NOT_FOUND;
    std::streamsize sz = ifs.tellg();
    if (sz <= 0) return CUDA_ERROR_INVALID_IMAGE;
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), sz)) return CUDA_ERROR_FILE_NOT_FOUND;
    return cuLinkAddData_v2(state, type, buf.data(), buf.size(), path, numOptions, options, optionValues);
}

CUresult cuLinkAddFile(
    void* state,
    int type,
    const char* path,
    unsigned int numOptions,
    int* options,
    void** optionValues) {
    return cuLinkAddFile_v2(state, type, path, numOptions, options, optionValues);
}

CUresult cuLinkComplete(void* state, void** cubinOut, size_t* sizeOut) {
    if (!is_live_link_state(state)) return CUDA_ERROR_INVALID_HANDLE;
    auto* st = static_cast<NvcudaLinkState*>(state);
    st->linked_output.clear();

    if (!st->ptx_units.empty()) {
        std::string combined = st->ptx_units[0];
        std::string stripped;
        for (size_t i = 1; i < st->ptx_units.size(); ++i) {
            if (!combined.empty() && combined.back() != '\n') combined.push_back('\n');
            strip_duplicate_ptx_header(st->ptx_units[i], stripped);
            combined += stripped;
        }
        st->linked_output.assign(combined.begin(), combined.end());
        st->linked_output.push_back('\0');
        st->info_log = "cuda-a770 linker: linked " + std::to_string(st->ptx_units.size()) + " PTX unit(s)";
        write_jit_log(st->info_log_buf, st->info_log_cap, st->info_log);
        write_jit_log(st->err_log_buf, st->err_log_cap, "");
    } else if (!st->bin_units.empty()) {
        st->linked_output = st->bin_units[0];
        st->info_log = "cuda-a770 linker: forwarded binary unit (" + std::to_string(st->linked_output.size()) + " bytes)";
        write_jit_log(st->info_log_buf, st->info_log_cap, st->info_log);
        write_jit_log(st->err_log_buf, st->err_log_cap, "");
    } else {
        st->err_log = "cuda-a770 linker: no input units added";
        write_jit_log(st->err_log_buf, st->err_log_cap, st->err_log);
        return CUDA_ERROR_INVALID_IMAGE;
    }

    if (cubinOut) *cubinOut = st->linked_output.data();
    if (sizeOut) *sizeOut = st->linked_output.size();
    A770_TRACE("cuLinkComplete -> %zu bytes", st->linked_output.size());
    return CUDA_SUCCESS;
}

CUresult cuLinkDestroy(void* state) {
    if (!state) return CUDA_SUCCESS;
    NvcudaLinkState* st = nullptr;
    {
        std::unique_lock<std::shared_mutex> lk(g_link_mtx);
        auto it = g_link_states.find(static_cast<NvcudaLinkState*>(state));
        if (it == g_link_states.end()) return CUDA_ERROR_INVALID_HANDLE;
        st = *it;
        g_link_states.erase(it);
    }
    delete st;
    return CUDA_SUCCESS;
}

/* ---- CUDA 12 IPC / GreenCtx / Graph / Graphics / TMA / Batch stubs (for cuda.core / Numba CUDA) ---- */
CUresult cuIpcGetEventHandle(void* pHandle, CUevent event) { (void)pHandle; (void)event; return CUDA_ERROR_NOT_SUPPORTED; }
CUresult cuIpcOpenEventHandle(CUevent* phEvent, void* handle) { (void)phEvent; (void)handle; return CUDA_ERROR_NOT_SUPPORTED; }
CUresult cuIpcGetMemHandle(void* pHandle, CUdeviceptr dptr) { (void)pHandle; (void)dptr; return CUDA_ERROR_NOT_SUPPORTED; }
CUresult cuIpcOpenMemHandle(CUdeviceptr* pdptr, void* handle, unsigned int Flags) { (void)pdptr; (void)handle; (void)Flags; return CUDA_ERROR_NOT_SUPPORTED; }
CUresult cuIpcCloseMemHandle(CUdeviceptr dptr) { (void)dptr; return CUDA_ERROR_NOT_SUPPORTED; }
CUresult cuCtxFromGreenCtx(CUcontext* pContext, void* hCtx) { (void)pContext; (void)hCtx; return CUDA_ERROR_NOT_SUPPORTED; }
CUresult cuDevResourceGenerateDesc(void* phDesc, void* resources, unsigned int nbResources) { (void)phDesc; (void)resources; (void)nbResources; return CUDA_ERROR_NOT_SUPPORTED; }
CUresult cuGreenCtxCreate(void** phCtx, void* desc, CUdevice dev, unsigned int flags) { (void)phCtx; (void)desc; (void)dev; (void)flags; return CUDA_ERROR_NOT_SUPPORTED; }
CUresult cuGreenCtxDestroy(void* hCtx) { (void)hCtx; return CUDA_ERROR_NOT_SUPPORTED; }
CUresult cuGreenCtxStreamCreate(CUstream* phStream, void* greenCtx, unsigned int flags, int priority) { (void)phStream; (void)greenCtx; (void)flags; (void)priority; return CUDA_ERROR_NOT_SUPPORTED; }
CUresult cuGraphChildGraphNodeGetGraph(void* hNode, CUgraph* phGraph) { (void)hNode; (void)phGraph; return CUDA_ERROR_NOT_SUPPORTED; }
CUresult cuGraphDestroyNode(void* hNode) { (void)hNode; return CUDA_ERROR_NOT_SUPPORTED; }
CUresult cuGraphInstantiateWithParams(CUgraphExec* phGraphExec, CUgraph hGraph, void* instantiateParams) { (void)phGraphExec; (void)hGraph; (void)instantiateParams; return CUDA_ERROR_NOT_SUPPORTED; }
CUresult cuGraphNodeFindInClone(void** phNode, void* hOriginalNode, CUgraph hClonedGraph) { (void)phNode; (void)hOriginalNode; (void)hClonedGraph; return CUDA_ERROR_NOT_SUPPORTED; }
CUresult cuGraphNodeGetParams(void* hNode, void* nodeParams) { (void)hNode; (void)nodeParams; return CUDA_ERROR_NOT_SUPPORTED; }
CUresult cuGraphNodeSetParams(void* hNode, const void* nodeParams) { (void)hNode; (void)nodeParams; return CUDA_ERROR_NOT_SUPPORTED; }
CUresult cuGraphReleaseUserObject(CUgraph graph, void* object, unsigned int count) { (void)graph; (void)object; (void)count; return CUDA_ERROR_NOT_SUPPORTED; }
CUresult cuGraphRetainUserObject(CUgraph graph, void* object, unsigned int count, unsigned int flags) { (void)graph; (void)object; (void)count; (void)flags; return CUDA_ERROR_NOT_SUPPORTED; }
CUresult cuGraphicsSubResourceGetMappedArray(CUarray* pArray, void* resource, unsigned int arrayIndex, unsigned int mipLevel) { (void)pArray; (void)resource; (void)arrayIndex; (void)mipLevel; return CUDA_ERROR_NOT_SUPPORTED; }
CUresult cuGraphicsUnmapResources(unsigned int count, void** resources, CUstream hStream) { (void)count; (void)resources; (void)hStream; return CUDA_ERROR_NOT_SUPPORTED; }
CUresult cuGraphicsUnregisterResource(void* resource) { (void)resource; return CUDA_ERROR_NOT_SUPPORTED; }
CUresult cuMemExportToShareableHandle(void* shareableHandle, void* handle, int handleType, unsigned long long flags) { (void)shareableHandle; (void)handle; (void)handleType; (void)flags; return CUDA_ERROR_NOT_SUPPORTED; }
CUresult cuMemImportFromShareableHandle(void** handle, void* osHandle, int shHandleType) { (void)handle; (void)osHandle; (void)shHandleType; return CUDA_ERROR_NOT_SUPPORTED; }
CUresult cuMemPoolImportFromShareableHandle(CUmemoryPool* pool_out, void* handle, int handleType, unsigned long long flags) { (void)pool_out; (void)handle; (void)handleType; (void)flags; return CUDA_ERROR_NOT_SUPPORTED; }
CUresult cuMemPoolImportPointer(CUdeviceptr* ptr_out, CUmemoryPool pool, void* shareData) { (void)ptr_out; (void)pool; (void)shareData; return CUDA_ERROR_NOT_SUPPORTED; }
CUresult cuMemPrefetchBatchAsync(CUdeviceptr* dptrs, size_t* sizes, size_t count, void* prefetchLocs, size_t* prefetchLocIdxs, size_t numPrefetchLocs, unsigned long long flags, CUstream hStream) { (void)dptrs; (void)sizes; (void)count; (void)prefetchLocs; (void)prefetchLocIdxs; (void)numPrefetchLocs; (void)flags; (void)hStream; return CUDA_ERROR_NOT_SUPPORTED; }
CUresult cuMemcpyBatchAsync(CUdeviceptr* dsts, CUdeviceptr* srcs, size_t* sizes, size_t count, void* attrs, size_t* attrsIdxs, size_t numAttrs, size_t* failIdx, CUstream hStream) { (void)dsts; (void)srcs; (void)sizes; (void)count; (void)attrs; (void)attrsIdxs; (void)numAttrs; (void)failIdx; (void)hStream; return CUDA_ERROR_NOT_SUPPORTED; }
CUresult cuStreamBatchMemOp(CUstream stream, unsigned int count, void* paramArray, unsigned int flags) { (void)stream; (void)count; (void)paramArray; (void)flags; return CUDA_ERROR_NOT_SUPPORTED; }
CUresult cuTensorMapEncodeTiled(void* tensorMap, int tensorDataType, unsigned int tensorRank, void* globalAddress, const unsigned long long* globalDim, const unsigned long long* globalStrides, const unsigned int* boxDim, const unsigned int* elementStrides, int interleave, int swizzle, int l2Promotion, int oobFill) { (void)tensorMap; (void)tensorDataType; (void)tensorRank; (void)globalAddress; (void)globalDim; (void)globalStrides; (void)boxDim; (void)elementStrides; (void)interleave; (void)swizzle; (void)l2Promotion; (void)oobFill; return CUDA_ERROR_NOT_SUPPORTED; }
CUresult cuUserObjectCreate(void** object_out, void* ptr, void* destroy, unsigned int initialRefcount, unsigned int flags) { (void)object_out; (void)ptr; (void)destroy; (void)initialRefcount; (void)flags; return CUDA_ERROR_NOT_SUPPORTED; }
CUresult cuUserObjectRelease(void* object, unsigned int count) { (void)object; (void)count; return CUDA_ERROR_NOT_SUPPORTED; }

CUresult a770_nvcuda_module_load_data(CUmodule* module, const void* image, size_t size) {
    if (!module || !image || size == 0) return CUDA_ERROR_INVALID_VALUE;
    return load_module_from_bytes(current_device(), image, size, module);
}

CUresult cuModuleUnload(CUmodule hmod) {
    if (!is_live_module(hmod)) return CUDA_ERROR_INVALID_HANDLE;
    auto* mod = static_cast<NvcudaModule*>(hmod);
    {
        std::unique_lock<std::shared_mutex> lk(g_mod_mtx);
        g_modules.erase(mod);
        std::lock_guard<std::mutex> mlk(mod->mtx);
        for (auto& kv : mod->functions) {
            g_functions.erase(kv.second);
        }
    }
    unregister_global_ptr_ranges_for_module(mod);
    for (auto& kv : mod->globals) {
        if (kv.second.owns_alloc && kv.second.dev_ptr) {
            a770_free(kv.second.dev_ptr);
        }
    }
    mod->globals.clear();
    for (auto& kv : mod->functions) {
        if (kv.second->core_kernel) a770_kernel_destroy(kv.second->core_kernel);
        delete kv.second;
    }
    for (auto& kv : mod->sub_modules) {
        if (kv.second.core_mod) a770_module_destroy(kv.second.core_mod);
        if (kv.second.ptx_mod) a770_compiled_destroy(kv.second.ptx_mod);
    }
    if (mod->core_mod) a770_module_destroy(mod->core_mod);
    if (mod->ptx_mod) a770_compiled_destroy(mod->ptx_mod);
    if (mod->lazy_ptx_buf) a770_ptx_free_buffer(mod->lazy_ptx_buf);
    delete mod;
    return CUDA_SUCCESS;
}

static CUresult init_function_properties(NvcudaFunction* fn, a770_kernel_t kernel) {
    // Query before the first launch, while no dynamic local argument is bound.
    int rc = a770_kernel_get_properties(kernel, &fn->num_args, &fn->max_wg_size, &fn->local_mem_bytes,
                                        &fn->private_mem_bytes, &fn->spill_mem_bytes, &fn->req_sg_size);
    if (rc != CUDA_SUCCESS) return map_core_err(rc);

    a770_device_info_t info{};
    rc = a770_get_device_info(fn->module->device, &info);
    if (rc != CUDA_SUCCESS) return map_core_err(rc);
    fn->hw_slm_bytes = info.local_mem_size ? info.local_mem_size : 65536u;
    fn->dynamic_smem_capacity = (fn->local_mem_bytes < fn->hw_slm_bytes)
        ? (fn->hw_slm_bytes - fn->local_mem_bytes) : 0u;
    fn->max_dynamic_smem.store(fn->dynamic_smem_capacity, std::memory_order_relaxed);
    return CUDA_SUCCESS;
}

CUresult cuModuleGetFunction(CUfunction* hfunc, CUmodule hmod, const char* name) {
    if (!hfunc || !name) return CUDA_ERROR_INVALID_VALUE;
    if (!is_live_module(hmod)) return CUDA_ERROR_INVALID_HANDLE;
    auto* mod = static_cast<NvcudaModule*>(hmod);
    {
        std::lock_guard<std::mutex> mlk(mod->mtx);
        auto it = mod->functions.find(name);
        if (it != mod->functions.end()) {
            *hfunc = it->second;
            return CUDA_SUCCESS;
        }
    }

    if (mod->lazy_ptx) {
        if (!mod->lazy_ptx_buf || mod->lazy_ptx_len == 0) {
            return CUDA_ERROR_INVALID_IMAGE;
        }
        /* Fast O(N) scan verifying the .entry exists in PTX without running ocloc yet;
         * actual ocloc compilation is deferred until launch or a resource query
         * so giant uber-modules like Blender Cycles (82 entries, ~10 launched) never compile
         * 70+ unused kernels upfront. */
        size_t slice_len = 0;
        char err_buf[1024]{};
        int src = a770_ptx_slice_single_entry(
            mod->lazy_ptx_buf, mod->lazy_ptx_len, name,
            nullptr, &slice_len, err_buf, sizeof(err_buf));
        if (src != 0 || slice_len == 0) {
            A770_TRACE("cuModuleGetFunction (lazy): kernel '%s' not found in mod %p", name, hmod);
            return CUDA_ERROR_NOT_FOUND;
        }

        auto* fn = new NvcudaFunction();
        fn->module = mod;
        fn->core_kernel = nullptr;
        fn->name = name;
        fn->compiled.store(false, std::memory_order_relaxed);

        NvcudaFunction* existing = nullptr;
        {
            std::unique_lock<std::shared_mutex> glk(g_mod_mtx);
            std::lock_guard<std::mutex> mlk(mod->mtx);
            auto it = mod->functions.find(name);
            if (it != mod->functions.end()) {
                existing = it->second;
            } else {
                g_functions.insert(fn);
                mod->functions[name] = fn;
            }
        }
        if (existing) {
            delete fn;
            *hfunc = existing;
            return CUDA_SUCCESS;
        }
        A770_TRACE("Lazy kernel registered on-demand (%p): mod=%p name='%s' slice=%zu", fn, mod, name, slice_len);
        *hfunc = fn;
        return CUDA_SUCCESS;
    }

    if (!mod->core_mod) return CUDA_ERROR_NOT_FOUND;
    a770_kernel_t core_kernel = nullptr;
    int rc = a770_module_get_kernel(mod->core_mod, name, &core_kernel);
    if (rc != 0 || !core_kernel) {
        A770_TRACE("cuModuleGetFunction: kernel '%s' not found in mod %p", name, hmod);
        return CUDA_ERROR_NOT_FOUND;
    }
    auto* fn = new NvcudaFunction();
    fn->module = mod;
    fn->core_kernel = core_kernel;
    fn->name = name;
    if (mod->ptx_mod && a770_compiled_find_kernel_meta(mod->ptx_mod, name, &fn->meta) == 0) {
        fn->has_meta = true;
        fn->req_sg_size = fn->meta.req_sub_group_size ? fn->meta.req_sub_group_size : 32;
    }
    const CUresult props_result = init_function_properties(fn, core_kernel);
    if (props_result != CUDA_SUCCESS) {
        a770_kernel_destroy(core_kernel);
        delete fn;
        return props_result;
    }
    {
        std::unique_lock<std::shared_mutex> glk(g_mod_mtx);
        std::lock_guard<std::mutex> mlk(mod->mtx);
        auto [it, inserted] = mod->functions.emplace(name, fn);
        if (inserted) g_functions.insert(fn);
        *hfunc = it->second;
    }
    if (*hfunc != fn) {
        a770_kernel_destroy(core_kernel);
        delete fn;
    }
    return CUDA_SUCCESS;
}

CUresult cuModuleGetGlobal_v2(CUdeviceptr* dptr, size_t* bytes, CUmodule hmod, const char* name) {
    if (!name) return CUDA_ERROR_INVALID_VALUE;
    if (!is_live_module(hmod)) return CUDA_ERROR_INVALID_HANDLE;
    auto* mod = static_cast<NvcudaModule*>(hmod);

    /* Fast path: already resolved & cached */
    {
        std::lock_guard<std::mutex> mlk(mod->mtx);
        auto it = mod->globals.find(name);
        if (it != mod->globals.end()) {
            if (dptr) *dptr = reinterpret_cast<CUdeviceptr>(it->second.dev_ptr);
            if (bytes) *bytes = it->second.size;
            A770_TRACE("cuModuleGetGlobal('%s') -> cached %p (%zu bytes)", name, it->second.dev_ptr, it->second.size);
            return CUDA_SUCCESS;
        }
    }

    /* Try native Level Zero module symbol lookup first (eager module) */
    if (mod->core_mod) {
        void* ptr = nullptr;
        size_t sz = 0;
        int rc = a770_module_get_global(mod->core_mod, name, &ptr, &sz);
        if (rc == 0 && ptr) {
            {
                std::lock_guard<std::mutex> mlk(mod->mtx);
                mod->globals[name] = NvcudaGlobalEntry{ptr, sz, false};
            }
            register_global_ptr_range(ptr, sz, mod);
            if (dptr) *dptr = reinterpret_cast<CUdeviceptr>(ptr);
            if (bytes) *bytes = sz;
            A770_TRACE("cuModuleGetGlobal('%s') -> zeModuleGetGlobalPointer %p (%zu bytes)", name, ptr, sz);
            return CUDA_SUCCESS;
        }
    }

    /* Lazy PTX module (or fallback): allocate real device buffer backed by PTX symbol table */
    if (mod->lazy_ptx && mod->lazy_ptx_buf && mod->lazy_ptx_len > 0) {
        std::lock_guard<std::mutex> mlk(mod->mtx);
        ensure_ptx_globals_parsed_locked(mod);

        /* Check if any already-compiled sub-module exports this symbol */
        size_t meta_sz = 0;
        const a770_ptx_global_meta_t* matched = nullptr;
        for (const auto& gm : mod->ptx_globals_meta) {
            if (std::strcmp(gm.name, name) == 0) {
                matched = &gm;
                meta_sz = static_cast<size_t>(gm.size_bytes);
                break;
            }
        }
        if (matched) {
            size_t alloc_sz = meta_sz > 0 ? meta_sz : 16u;
            void* dev_ptr = nullptr;
            int rc = a770_malloc_device(mod->device, alloc_sz, &dev_ptr);
            if (rc != 0 || !dev_ptr) {
                A770_WARN("cuModuleGetGlobal('%s'): a770_malloc_device(%zu) failed rc=%d", name, alloc_sz, rc);
                return map_core_err(rc ? rc : CUDA_ERROR_OUT_OF_MEMORY);
            }
            if (matched->init_bytes_size > 0 &&
                static_cast<size_t>(matched->init_bytes_offset) + matched->init_bytes_size <= mod->ptx_globals_blob.size()) {
                size_t copy_sz = std::min<size_t>(matched->init_bytes_size, alloc_sz);
                a770_memcpy(dev_ptr, mod->ptx_globals_blob.data() + matched->init_bytes_offset, copy_sz, cudaMemcpyHostToDevice);
            } else {
                a770_stream_t cs = a770_get_default_stream(mod->device);
                a770_memset_async(dev_ptr, 0, alloc_sz, cs);
                a770_stream_synchronize(cs);
            }
            mod->globals[name] = NvcudaGlobalEntry{dev_ptr, meta_sz, true};
            mod->globals_gen.fetch_add(1, std::memory_order_release);
            register_global_ptr_range(dev_ptr, alloc_sz, mod);
            if (dptr) *dptr = reinterpret_cast<CUdeviceptr>(dev_ptr);
            if (bytes) *bytes = meta_sz;
            A770_TRACE("cuModuleGetGlobal('%s') -> device-backed %p (%zu bytes, space=%u, init=%u)",
                       name, dev_ptr, meta_sz, matched->space, matched->init_bytes_size);
            return CUDA_SUCCESS;
        }
    }

    A770_TRACE("cuModuleGetGlobal('%s') -> NOT FOUND in mod %p (lazy=%d)", name, hmod, mod->lazy_ptx ? 1 : 0);
    return CUDA_ERROR_NOT_FOUND;
}
CUresult cuModuleGetGlobal(CUdeviceptr* dptr, size_t* bytes, CUmodule hmod, const char* name) {
    return cuModuleGetGlobal_v2(dptr, bytes, hmod, name);
}

CUresult cuModuleGetTexRef(CUtexref* pTexRef, CUmodule hmod, const char* name) {
    (void)hmod; (void)name;
    if (pTexRef) *pTexRef = nullptr;
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult cuModuleGetSurfRef(CUsurfref* pSurfRef, CUmodule hmod, const char* name) {
    (void)hmod; (void)name;
    if (pSurfRef) *pSurfRef = nullptr;
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult cuModuleGetFunctionCount(unsigned int* count, CUmodule mod) {
    if (!count) return CUDA_ERROR_INVALID_VALUE;
    if (!is_live_module(mod)) return CUDA_ERROR_INVALID_HANDLE;
    auto* m = static_cast<NvcudaModule*>(mod);
    if (m->lazy_ptx && m->lazy_ptx_buf) {
        *count = a770_ptx_count_entries(m->lazy_ptx_buf, m->lazy_ptx_len);
        return CUDA_SUCCESS;
    }
    if (m->ptx_mod) {
        *count = a770_compiled_kernel_count(m->ptx_mod);
        return CUDA_SUCCESS;
    }
    if (!m->core_mod) {
        *count = 0;
        return CUDA_SUCCESS;
    }
    size_t cnt = 0;
    a770_module_list_kernels(m->core_mod, nullptr, 0, &cnt);
    *count = static_cast<unsigned int>(cnt);
    return CUDA_SUCCESS;
}

CUresult cuLibraryLoadData(CUlibrary* library, const void* code, void* jitOptions, void** jitOptionsValues, unsigned int numJitOptions, void* libraryOptions, void** libraryOptionValues, unsigned int numLibraryOptions) {
    (void)jitOptions; (void)jitOptionsValues; (void)numJitOptions;
    (void)libraryOptions; (void)libraryOptionValues; (void)numLibraryOptions;
    if (!library || !code) return CUDA_ERROR_INVALID_VALUE;
    CUmodule mod = nullptr;
    CUresult r = cuModuleLoadData(&mod, code);
    if (r != CUDA_SUCCESS) return r;
    auto* lib = new NvcudaLibrary();
    lib->mod = static_cast<NvcudaModule*>(mod);
    lib->owns_mod = true;
    {
        std::unique_lock<std::shared_mutex> lk(g_mod_mtx);
        g_libraries.insert(lib);
    }
    *library = lib;
    return CUDA_SUCCESS;
}

CUresult cuLibraryLoadFromFile(CUlibrary* library, const char* fileName, void* jitOptions, void** jitOptionsValues, unsigned int numJitOptions, void* libraryOptions, void** libraryOptionValues, unsigned int numLibraryOptions) {
    (void)jitOptions; (void)jitOptionsValues; (void)numJitOptions;
    (void)libraryOptions; (void)libraryOptionValues; (void)numLibraryOptions;
    if (!library || !fileName) return CUDA_ERROR_INVALID_VALUE;
    CUmodule mod = nullptr;
    CUresult r = cuModuleLoad(&mod, fileName);
    if (r != CUDA_SUCCESS) return r;
    auto* lib = new NvcudaLibrary();
    lib->mod = static_cast<NvcudaModule*>(mod);
    lib->owns_mod = true;
    {
        std::unique_lock<std::shared_mutex> lk(g_mod_mtx);
        g_libraries.insert(lib);
    }
    *library = lib;
    return CUDA_SUCCESS;
}

CUresult cuLibraryUnload(CUlibrary library) {
    if (!is_live_library(library)) return CUDA_ERROR_INVALID_HANDLE;
    auto* lib = static_cast<NvcudaLibrary*>(library);
    {
        std::unique_lock<std::shared_mutex> lk(g_mod_mtx);
        g_libraries.erase(lib);
    }
    if (lib->owns_mod && lib->mod) {
        cuModuleUnload(lib->mod);
    }
    delete lib;
    return CUDA_SUCCESS;
}

CUresult cuLibraryGetKernel(CUkernel* pKernel, CUlibrary library, const char* name) {
    if (!pKernel || !name) return CUDA_ERROR_INVALID_VALUE;
    if (!is_live_library(library)) return CUDA_ERROR_INVALID_HANDLE;
    auto* lib = static_cast<NvcudaLibrary*>(library);
    CUfunction fn = nullptr;
    CUresult r = cuModuleGetFunction(&fn, lib->mod, name);
    if (r != CUDA_SUCCESS) return r;
    *pKernel = fn;
    return CUDA_SUCCESS;
}

CUresult cuLibraryGetModule(CUmodule* pMod, CUlibrary library) {
    if (!pMod) return CUDA_ERROR_INVALID_VALUE;
    if (!is_live_library(library)) return CUDA_ERROR_INVALID_HANDLE;
    *pMod = static_cast<NvcudaLibrary*>(library)->mod;
    return CUDA_SUCCESS;
}

CUresult cuLibraryGetGlobal(CUdeviceptr* dptr, size_t* bytes, CUlibrary library, const char* name) {
    if (!is_live_library(library)) return CUDA_ERROR_INVALID_HANDLE;
    return cuModuleGetGlobal_v2(dptr, bytes, static_cast<NvcudaLibrary*>(library)->mod, name);
}

CUresult cuKernelGetFunction(CUfunction* pFunc, CUkernel kernel) {
    if (!pFunc || !kernel) return CUDA_ERROR_INVALID_VALUE;
    *pFunc = kernel;
    return CUDA_SUCCESS;
}

CUresult cuFuncGetAttribute(int* pi, int attrib, CUfunction hfunc);
CUresult cuFuncSetAttribute(CUfunction hfunc, int attrib, int value);
CUresult cuGraphDestroy(CUgraph hGraph);
static CUresult ensure_lazy_func_compiled(NvcudaFunction* fn);

static CUresult validate_kernel_device(CUkernel kernel, CUdevice dev) {
    if (!is_live_func(kernel)) return CUDA_ERROR_INVALID_HANDLE;
    auto* fn = static_cast<NvcudaFunction*>(kernel);
    if (!fn->module) return CUDA_ERROR_INVALID_HANDLE;
    return fn->module->device == dev ? CUDA_SUCCESS : CUDA_ERROR_INVALID_DEVICE;
}

CUresult cuKernelGetAttribute(int* pi, int attrib, CUkernel kernel, CUdevice dev) {
    const CUresult r = validate_kernel_device(kernel, dev);
    if (r != CUDA_SUCCESS) return r;
    return cuFuncGetAttribute(pi, attrib, kernel);
}

CUresult cuKernelSetAttribute(int attrib, int val, CUkernel kernel, CUdevice dev) {
    const CUresult r = validate_kernel_device(kernel, dev);
    if (r != CUDA_SUCCESS) return r;
    return cuFuncSetAttribute(kernel, attrib, val);
}

/* ---- Functions & Launching ---- */
CUresult cuFuncGetAttribute(int* pi, int attrib, CUfunction hfunc) {
    if (!pi) return CUDA_ERROR_INVALID_VALUE;
    if (!is_live_func(hfunc)) return CUDA_ERROR_INVALID_HANDLE;
    if (attrib < 0 || attrib > CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT) {
        g_target_stats[4].fetch_add(1, std::memory_order_relaxed);
        return CUDA_ERROR_INVALID_VALUE;
    }
    auto* fn = static_cast<NvcudaFunction*>(hfunc);
    if (attrib == CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK || attrib == CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES ||
        attrib == CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES || attrib == CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES) {
        const CUresult r = ensure_lazy_func_compiled(fn);
        if (r != CUDA_SUCCESS) return r;
    }
    int32_t result = 0;
    switch (attrib) {
    case CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK: result = static_cast<int32_t>(fn->max_wg_size ? fn->max_wg_size : 1024); break;
    case CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES: result = static_cast<int32_t>(fn->local_mem_bytes); break;
    case CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES: result = 0; break;
    case CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES:
        result = static_cast<int32_t>(static_cast<uint32_t>(fn->private_mem_bytes) + static_cast<uint32_t>(fn->spill_mem_bytes));
        break;
    case CU_FUNC_ATTRIBUTE_NUM_REGS: result = 32; break;  // Synthetic compat placeholder: L0 exposes no register count.
    case CU_FUNC_ATTRIBUTE_PTX_VERSION:
        result = fn->module->selected_ptx_version ? static_cast<int32_t>(fn->module->selected_ptx_version) : 80;
        break;
    case CU_FUNC_ATTRIBUTE_BINARY_VERSION: result = a770::kDefaultComputeCapSm; break;
    case CU_FUNC_ATTRIBUTE_CACHE_MODE_CA: result = 0; break;
    case CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES:
        result = static_cast<int32_t>(fn->max_dynamic_smem.load(std::memory_order_relaxed));
        break;
    case CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT:
        result = fn->preferred_smem_carveout.load(std::memory_order_relaxed);
        break;
    default:
        return CUDA_ERROR_INVALID_VALUE;
    }
    *pi = result;
    return CUDA_SUCCESS;
}

CUresult cuFuncSetAttribute(CUfunction hfunc, int attrib, int value) {
    if (!is_live_func(hfunc)) return CUDA_ERROR_INVALID_HANDLE;
    auto* fn = static_cast<NvcudaFunction*>(hfunc);
    switch (attrib) {
    case CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: {
        if (value < 0) return CUDA_ERROR_INVALID_VALUE;
        const CUresult r = ensure_lazy_func_compiled(fn);
        if (r != CUDA_SUCCESS) return r;
        const auto bytes = static_cast<uint32_t>(value);
        if (static_cast<uint64_t>(bytes) + fn->local_mem_bytes > fn->hw_slm_bytes) {
            A770_WARN("cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES): bytes=%u static_slm=%u hw_slm=%u",
                      bytes, fn->local_mem_bytes, fn->hw_slm_bytes);
            return CUDA_ERROR_INVALID_VALUE;
        }
        fn->max_dynamic_smem.store(bytes, std::memory_order_relaxed);
        return CUDA_SUCCESS;
    }
    case CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT:
        if (value != -1 && (value < 0 || value > 100)) return CUDA_ERROR_INVALID_VALUE;
        fn->preferred_smem_carveout.store(value, std::memory_order_relaxed);
        return CUDA_SUCCESS;
    default:
        g_target_stats[4].fetch_add(1, std::memory_order_relaxed);
        return CUDA_ERROR_INVALID_VALUE;
    }
}

extern "C" __declspec(dllexport) int a770_target_tls_push(int32_t target_sm, uint64_t* out_token) {
    return target_tls_push_impl(target_sm, out_token);
}
extern "C" __declspec(dllexport) int a770_target_tls_pop(uint64_t token) {
    return target_tls_pop_impl(token);
}
extern "C" __declspec(dllexport) int a770_target_tls_current(int32_t* out_sm, uint32_t* out_depth) {
    return target_tls_current_impl(out_sm, out_depth);
}
extern "C" __declspec(dllexport) int a770_target_resolve_sm_pure(
    int32_t explicit_sm, int32_t has_explicit, int32_t env_sm, int32_t has_env,
    int32_t tls_sm, int32_t has_tls, int32_t cc_sm, int32_t* out_sm, int32_t* out_source) {
    return target_resolve_sm_pure_impl(explicit_sm, has_explicit, env_sm, has_env,
                                       tls_sm, has_tls, cc_sm, out_sm, out_source);
}
extern "C" __declspec(dllexport) int a770_target_validate_launch_slm_pure(
    uint32_t static_slm, uint32_t dyn_smem, uint32_t max_dynamic_smem, uint32_t hw_slm) {
    return a770_inline_validate_launch_slm(static_slm, dyn_smem, max_dynamic_smem, hw_slm);
}
extern "C" __declspec(dllexport) int a770_target_validate_launch_attrs_pure(
    const void* attrs, uint32_t num_attrs) {
    return a770_inline_validate_launch_attrs(attrs, num_attrs, nullptr);
}
extern "C" __declspec(dllexport) CUresult a770_nvcuda_module_load_data_for_target(
    CUmodule* module, const void* image, size_t size, int32_t target_sm) {
    if (!module || !image || size == 0) return CUDA_ERROR_INVALID_VALUE;
    if (target_sm != 0 && !a770_inline_valid_explicit_sm(target_sm)) return CUDA_ERROR_INVALID_VALUE;
    return load_module_from_bytes(current_device(), image, size, module, target_sm);
}
extern "C" __declspec(dllexport) int a770_target_get_module_info_v1(
    void* mod_handle, a770_target_module_info_v1* out, uint32_t out_size) {
    if (!out || out_size < sizeof(a770_target_module_info_v1)) return 1;
    if (!is_live_module(static_cast<CUmodule>(mod_handle))) return 400;
    a770_target_module_info_v1 tmp{};
    {
        std::shared_lock<std::shared_mutex> lk(g_mod_mtx);
        auto* m = static_cast<NvcudaModule*>(mod_handle);
        if (g_modules.find(m) == g_modules.end()) return 400;
        tmp.module_seq = m->module_seq;
        tmp.struct_size = static_cast<uint32_t>(sizeof(a770_target_module_info_v1));
        tmp.selected_target_sm = static_cast<uint32_t>(m->selected_target_sm);
        tmp.target_sm_source = static_cast<uint32_t>(m->target_sm_source);
        tmp.selected_ptx_version = m->selected_ptx_version;
        tmp.selected_ptx_arch = m->selected_ptx_arch;
        tmp.lazy_ptx = m->lazy_ptx ? 1u : 0u;
    }
    *out = tmp;
    return 0;
}
extern "C" __declspec(dllexport) int a770_target_get_stats_v1(uint64_t* out8, uint32_t count) {
    if (!out8 || count < 8u) return 1;
    uint64_t tmp[8];
    for (int i = 0; i < 8; ++i) tmp[i] = g_target_stats[i].load(std::memory_order_relaxed);
    for (int i = 0; i < 8; ++i) out8[i] = tmp[i];
    return 0;
}

CUresult cuFuncSetCacheConfig(CUfunction hfunc, int config) {
    if (!is_live_func(hfunc)) return CUDA_ERROR_INVALID_HANDLE;
    static_cast<NvcudaFunction*>(hfunc)->cache_config = config;
    return CUDA_SUCCESS;
}

CUresult cuFuncSetSharedMemConfig(CUfunction hfunc, int config) {
    if (!is_live_func(hfunc)) return CUDA_ERROR_INVALID_HANDLE;
    static_cast<NvcudaFunction*>(hfunc)->shared_mem_config = config;
    return CUDA_SUCCESS;
}

static CUresult ensure_lazy_func_compiled(NvcudaFunction* fn) {
    if (!fn) return CUDA_ERROR_INVALID_HANDLE;
    if (fn->compiled.load(std::memory_order_acquire)) {
        return fn->core_kernel ? CUDA_SUCCESS : CUDA_ERROR_INVALID_IMAGE;
    }
    std::lock_guard<std::mutex> clk(fn->compile_mtx);
    if (fn->compiled.load(std::memory_order_relaxed)) {
        return fn->core_kernel ? CUDA_SUCCESS : CUDA_ERROR_INVALID_IMAGE;
    }
    NvcudaModule* mod = fn->module;
    if (!mod || !mod->lazy_ptx || !mod->lazy_ptx_buf || mod->lazy_ptx_len == 0) {
        return CUDA_ERROR_INVALID_IMAGE;
    }

    const char* ocloc_dev = a770_get_ocloc_device_name(mod->device);
    a770_compiled_module_t sub_ptx_mod = nullptr;
    a770_module_t sub_core_mod = nullptr;
    char err_buf[4096]{};
    g_target_stats[2].fetch_add(1, std::memory_order_relaxed);
    int rc = nvcuda_compile_and_load_module_retry(
        mod->device,
        [&](bool force, a770_compiled_module_t* out_m, char* ebuf, size_t ecap) -> int {
            return a770_ptx_compile_single_entry_for_target(
                mod->lazy_ptx_buf, mod->lazy_ptx_len, fn->name.c_str(),
                ocloc_dev ? ocloc_dev : "dg2", nullptr, mod->selected_target_sm, out_m, ebuf, ecap,
                force ? A770_PTX_COMPILE_FLAG_FORCE_RECOMPILE : 0);
        },
        CUDA_ERROR_INVALID_PTX, &sub_ptx_mod, &sub_core_mod);
    if (rc != 0) {
        A770_WARN("ensure_lazy_func_compiled: compile/create failed for '%s' (rc=%d)",
                  fn->name.c_str(), rc);
        return rc;
    }

    a770_kernel_t core_kernel = nullptr;
    rc = a770_module_get_kernel(sub_core_mod, fn->name.c_str(), &core_kernel);
    if (rc != 0 || !core_kernel) {
        A770_WARN("ensure_lazy_func_compiled: kernel '%s' missing from compiled sub-module %p",
                  fn->name.c_str(), static_cast<void*>(sub_core_mod));
        a770_module_destroy(sub_core_mod);
        a770_compiled_destroy(sub_ptx_mod);
        return CUDA_ERROR_NOT_FOUND;
    }

    if (a770_compiled_find_kernel_meta(sub_ptx_mod, fn->name.c_str(), &fn->meta) == 0) {
        fn->has_meta = true;
        fn->req_sg_size = fn->meta.req_sub_group_size ? fn->meta.req_sub_group_size : 32;
    }
    const CUresult props_result = init_function_properties(fn, core_kernel);
    if (props_result != CUDA_SUCCESS) {
        a770_kernel_destroy(core_kernel);
        a770_module_destroy(sub_core_mod);
        a770_compiled_destroy(sub_ptx_mod);
        return props_result;
    }

    {
        std::lock_guard<std::mutex> mlk(mod->mtx);
        mod->sub_modules[fn->name] = NvcudaSubModule{sub_core_mod, sub_ptx_mod};
    }
    fn->synced_globals_gen = 0;
    fn->core_kernel = core_kernel;
    fn->compiled.store(true, std::memory_order_release);
    g_target_stats[3].fetch_add(1, std::memory_order_relaxed);
    size_t bin_size = 0;
    { const void* _bd = nullptr; int _bi = 0; a770_compiled_get_binary(sub_ptx_mod, &_bd, &bin_size, &_bi); }
    A770_TRACE("Lazy kernel compiled (%p): mod=%p name='%s' bin=%zu cache_hit=%d",
               static_cast<void*>(fn), static_cast<void*>(mod), fn->name.c_str(),
               bin_size, a770_compiled_was_cache_hit(sub_ptx_mod));
    return CUDA_SUCCESS;
}

CUresult cuLaunchKernel(
    CUfunction f,
    unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
    unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
    unsigned int sharedMemBytes,
    CUstream hStream,
    void** kernelParams,
    void** extra)
{
    if (!is_live_func(f)) return CUDA_ERROR_INVALID_HANDLE;
    if (gridDimX == 0 || gridDimY == 0 || gridDimZ == 0 ||
        blockDimX == 0 || blockDimY == 0 || blockDimZ == 0) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    auto* fn = static_cast<NvcudaFunction*>(f);
    CUresult comp_r = ensure_lazy_func_compiled(fn);
    if (comp_r != CUDA_SUCCESS) return comp_r;
    if (a770_inline_validate_launch_slm(fn->local_mem_bytes, sharedMemBytes,
                                        fn->max_dynamic_smem.load(std::memory_order_relaxed), fn->hw_slm_bytes)) {
        g_target_stats[5].fetch_add(1, std::memory_order_relaxed);
        return CUDA_ERROR_INVALID_VALUE;
    }

    std::vector<const void*> arg_ptrs;
    std::vector<size_t> arg_sizes;
    int uses_dyn_smem = 0;
    unpack_kernel_args(fn, kernelParams, extra, arg_ptrs, arg_sizes, uses_dyn_smem);

    /* Record into graph if stream is capturing */
    NvcudaStream* s = resolve_stream_obj(hStream);
    if (s) {
        std::lock_guard<std::mutex> lk(s->mtx);
        if (s->capturing && s->capture_graph) {
            auto node = std::make_shared<GraphNode>();
            node->type = CU_GRAPH_NODE_TYPE_KERNEL;
            node->func = fn;
            node->gx = gridDimX; node->gy = gridDimY; node->gz = gridDimZ;
            node->bx = blockDimX; node->by = blockDimY; node->bz = blockDimZ;
            node->smem = sharedMemBytes;
            node->uses_dynamic_smem = uses_dyn_smem;
            node->arg_sizes = arg_sizes;
            node->arg_data.resize(arg_ptrs.size());
            for (size_t i = 0; i < arg_ptrs.size(); ++i) {
                if (arg_ptrs[i] && arg_sizes[i] > 0) {
                    const uint8_t* p = static_cast<const uint8_t*>(arg_ptrs[i]);
                    node->arg_data[i].assign(p, p + arg_sizes[i]);
                }
            }
            std::lock_guard<std::mutex> glk(s->capture_graph->mtx);
            s->capture_graph->nodes.push_back(node);
            return CUDA_SUCCESS;
        }
    }

    a770_stream_t cs = resolve_core_stream(hStream);
    if (!cs) return CUDA_ERROR_INVALID_HANDLE;
    sync_submodule_globals_if_needed(fn, cs);
    A770_TRACE("cuLaunchKernel('%s', grid=(%u,%u,%u), block=(%u,%u,%u), smem=%u, args=%zu, dyn=%d)",
               fn->name.c_str(), gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ,
               sharedMemBytes, arg_ptrs.size(), uses_dyn_smem);
    int rc = a770_kernel_launch(
        fn->core_kernel,
        gridDimX, gridDimY, gridDimZ,
        blockDimX, blockDimY, blockDimZ,
        sharedMemBytes,
        cs,
        arg_ptrs.empty() ? nullptr : arg_ptrs.data(),
        arg_sizes.empty() ? nullptr : arg_sizes.data(),
        static_cast<uint32_t>(arg_ptrs.size()),
        uses_dyn_smem);
    if (rc != CUDA_SUCCESS) {
        A770_WARN("a770_kernel_launch('%s') failed rc=%d", fn->name.c_str(), rc);
        return map_core_err(rc);
    }
    return CUDA_SUCCESS;
}

CUresult cuLaunchKernelEx(const CUlaunchConfig* config, CUfunction f, void** kernelParams, void** extra) {
    if (!config) return CUDA_ERROR_INVALID_VALUE;
    uint32_t hint_n = 0;
    const int arc = a770_inline_validate_launch_attrs(config->attrs, config->numAttrs, &hint_n);
    if (arc != 0) {
        g_target_stats[6].fetch_add(1, std::memory_order_relaxed);
        return static_cast<CUresult>(arc);
    }
    g_target_stats[7].fetch_add(static_cast<uint64_t>(hint_n), std::memory_order_relaxed);
    return cuLaunchKernel(
        f,
        config->gridDimX, config->gridDimY, config->gridDimZ,
        config->blockDimX, config->blockDimY, config->blockDimZ,
        config->sharedMemBytes, config->hStream, kernelParams, extra);
}

CUresult cuLaunchCooperativeKernel(
    CUfunction f,
    unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
    unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
    unsigned int sharedMemBytes,
    CUstream hStream,
    void** kernelParams)
{
    return cuLaunchKernel(f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ, sharedMemBytes, hStream, kernelParams, nullptr);
}

CUresult cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(int* numBlocks, CUfunction func, int blockSize, size_t dynamicSMemSize, unsigned int flags) {
    (void)flags;
    if (!numBlocks) return CUDA_ERROR_INVALID_VALUE;
    if (!is_live_func(func)) return CUDA_ERROR_INVALID_HANDLE;
    if (blockSize <= 0) return CUDA_ERROR_INVALID_VALUE;
    auto* fn = static_cast<NvcudaFunction*>(func);
    const CUresult r = ensure_lazy_func_compiled(fn);
    if (r != CUDA_SUCCESS) return r;
    if (static_cast<uint32_t>(blockSize) > fn->max_wg_size ||
        dynamicSMemSize > fn->max_dynamic_smem.load(std::memory_order_relaxed) ||
        static_cast<uint64_t>(fn->local_mem_bytes) + dynamicSMemSize > fn->hw_slm_bytes) {
        *numBlocks = 0;
        return CUDA_SUCCESS;
    }

    int by_threads = 1536 / blockSize;
    size_t total_smem = static_cast<size_t>(fn->local_mem_bytes) + dynamicSMemSize;
    // The occupancy estimate uses the aggregate budget per multiprocessor.
    int by_smem = (total_smem > 0) ? static_cast<int>(131072 / total_smem) : 16;
    *numBlocks = std::min({by_threads, by_smem, 16});
    return CUDA_SUCCESS;
}

CUresult cuOccupancyMaxActiveBlocksPerMultiprocessor(int* numBlocks, CUfunction func, int blockSize, size_t dynamicSMemSize) {
    return cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(numBlocks, func, blockSize, dynamicSMemSize, 0);
}

CUresult cuOccupancyMaxPotentialBlockSizeWithFlags(int* minGridSize, int* blockSize, CUfunction func, CUoccupancyB2DSize blockSizeToDynamicSMemSize, size_t dynamicSMemSize, int blockSizeLimit, unsigned int flags) {
    (void)blockSizeToDynamicSMemSize; (void)dynamicSMemSize; (void)flags;
    if (!minGridSize || !blockSize) return CUDA_ERROR_INVALID_VALUE;
    if (!is_live_func(func)) return CUDA_ERROR_INVALID_HANDLE;
    int bs = 256;
    if (blockSizeLimit > 0 && bs > blockSizeLimit) bs = blockSizeLimit;
    auto* fn = static_cast<NvcudaFunction*>(func);
    int mp = 32;
    cuDeviceGetAttribute(&mp, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, fn->module ? fn->module->device : 0);
    *blockSize = bs;
    *minGridSize = mp * 2;
    return CUDA_SUCCESS;
}

CUresult cuOccupancyMaxPotentialBlockSize(int* minGridSize, int* blockSize, CUfunction func, CUoccupancyB2DSize blockSizeToDynamicSMemSize, size_t dynamicSMemSize, int blockSizeLimit) {
    return cuOccupancyMaxPotentialBlockSizeWithFlags(minGridSize, blockSize, func, blockSizeToDynamicSMemSize, dynamicSMemSize, blockSizeLimit, 0);
}

/* ---- Streams & Graphs ---- */
CUresult cuStreamCreateWithPriority(CUstream* phStream, unsigned int flags, int priority) {
    if (!phStream) return CUDA_ERROR_INVALID_VALUE;
    CUresult r = ensure_init();
    if (r != CUDA_SUCCESS) return r;
    int dev = current_device();
    a770_stream_t cs = nullptr;
    int rc = a770_stream_create(dev, flags, priority, &cs);
    if (rc != 0 || !cs) return map_core_err(rc);
    auto* s = new NvcudaStream();
    s->core_stream = cs;
    s->device = dev;
    s->flags = flags;
    s->priority = priority;
    s->is_default = false;
    {
        std::unique_lock<std::shared_mutex> lk(g_stream_mtx);
        g_streams.insert(s);
    }
    a770_register_stream_alias(s, cs);
    *phStream = s;
    return CUDA_SUCCESS;
}

CUresult cuStreamCreate(CUstream* phStream, unsigned int Flags) {
    return cuStreamCreateWithPriority(phStream, Flags, 0);
}

CUresult cuStreamDestroy_v2(CUstream hStream) {
    if (!hStream) return CUDA_SUCCESS;
    NvcudaStream* s = static_cast<NvcudaStream*>(hStream);
    {
        std::unique_lock<std::shared_mutex> lk(g_stream_mtx);
        if (g_streams.find(s) == g_streams.end()) return CUDA_ERROR_INVALID_HANDLE;
        if (s->is_default) return CUDA_ERROR_INVALID_VALUE;
        g_streams.erase(s);
    }
    a770_unregister_stream_alias(s);
    if (s->core_stream) a770_stream_destroy(s->core_stream);
    delete s;
    return CUDA_SUCCESS;
}
CUresult cuStreamDestroy(CUstream hStream) {
    return cuStreamDestroy_v2(hStream);
}

CUresult cuStreamSynchronize(CUstream hStream) {
    a770_stream_t cs = resolve_core_stream(hStream);
    if (!cs) return CUDA_ERROR_INVALID_HANDLE;
    if (!cs) return CUDA_ERROR_INVALID_HANDLE;
    CUresult sr = map_core_err(a770_stream_synchronize(cs));
    if (sr != CUDA_SUCCESS) return sr;
    int tr = a770_get_trap_status(current_device(), nullptr);
    if (tr != 0) return static_cast<CUresult>(tr);
    return CUDA_SUCCESS;
}

CUresult cuStreamQuery(CUstream hStream) {
    a770_stream_t cs = resolve_core_stream(hStream);
    if (!cs) return CUDA_ERROR_INVALID_HANDLE;
    if (!cs) return CUDA_ERROR_INVALID_HANDLE;
    int rc = a770_stream_query(cs);
    if (rc == 0) return CUDA_SUCCESS;
    if (rc == 1) return CUDA_ERROR_NOT_READY;
    return CUDA_ERROR_UNKNOWN;
}

CUresult cuStreamWaitEvent(CUstream hStream, CUevent hEvent, unsigned int Flags) {
    a770_stream_t cs_checked = resolve_core_stream(hStream);
    if (!cs_checked) return CUDA_ERROR_INVALID_HANDLE;
    (void)Flags;
    if (!is_live_event(hEvent)) return CUDA_ERROR_INVALID_HANDLE;
    auto* ev = static_cast<NvcudaEvent*>(hEvent);
    NvcudaStream* s = resolve_stream_obj(hStream);
    if (s) {
        std::lock_guard<std::mutex> lk(s->mtx);
        if (s->capturing && s->capture_graph) {
            auto node = std::make_shared<GraphNode>();
            node->type = CU_GRAPH_NODE_TYPE_WAIT_EVENT;
            node->event = ev;
            std::lock_guard<std::mutex> glk(s->capture_graph->mtx);
            s->capture_graph->nodes.push_back(node);
            return CUDA_SUCCESS;
        }
    }
    return map_core_err(a770_stream_wait_event(cs_checked, ev->core_event));
}

CUresult cuStreamGetFlags(CUstream hStream, unsigned int* flags) {
    if (!flags) return CUDA_ERROR_INVALID_VALUE;
    NvcudaStream* s = resolve_stream_obj(hStream);
    if (!s) return CUDA_ERROR_INVALID_HANDLE;
    *flags = s->flags;
    return CUDA_SUCCESS;
}

CUresult cuStreamGetPriority(CUstream hStream, int* priority) {
    if (!priority) return CUDA_ERROR_INVALID_VALUE;
    NvcudaStream* s = resolve_stream_obj(hStream);
    if (!s) return CUDA_ERROR_INVALID_HANDLE;
    *priority = s->priority;
    return CUDA_SUCCESS;
}

CUresult cuStreamGetCtx(CUstream hStream, CUcontext* pctx) {
    if (!pctx) return CUDA_ERROR_INVALID_VALUE;
    NvcudaStream* s = resolve_stream_obj(hStream);
    if (!s) return CUDA_ERROR_INVALID_HANDLE;
    int dev = s->device;
    *pctx = !tl_ctx_stack.empty() ? tl_ctx_stack.back() : get_or_create_primary_ctx(dev);
    return CUDA_SUCCESS;
}

CUresult cuStreamAddCallback(CUstream hStream, CUstreamCallback callback, void* userData, unsigned int flags) {
    a770_stream_t cs_checked = resolve_core_stream(hStream);
    if (!cs_checked) return CUDA_ERROR_INVALID_HANDLE;
    (void)flags;
    if (!callback) return CUDA_ERROR_INVALID_VALUE;
    CUresult sync_rc = map_core_err(a770_stream_synchronize(cs_checked));
    if (sync_rc != CUDA_SUCCESS) return sync_rc;
    callback(hStream, CUDA_SUCCESS, userData);
    return CUDA_SUCCESS;
}

CUresult cuLaunchHostFunc(CUstream hStream, CUhostFn fn, void* userData) {
    a770_stream_t cs_checked = resolve_core_stream(hStream);
    if (!cs_checked) return CUDA_ERROR_INVALID_HANDLE;
    if (!fn) return CUDA_ERROR_INVALID_VALUE;
    NvcudaStream* s = resolve_stream_obj(hStream);
    if (s) {
        std::lock_guard<std::mutex> lk(s->mtx);
        if (s->capturing && s->capture_graph) {
            auto node = std::make_shared<GraphNode>();
            node->type = CU_GRAPH_NODE_TYPE_HOST;
            node->host_fn = fn;
            node->user_data = userData;
            std::lock_guard<std::mutex> glk(s->capture_graph->mtx);
            s->capture_graph->nodes.push_back(node);
            return CUDA_SUCCESS;
        }
    }
    CUresult sync_rc = map_core_err(a770_stream_synchronize(cs_checked));
    if (sync_rc != CUDA_SUCCESS) return sync_rc;
    fn(userData);
    return CUDA_SUCCESS;
}

CUresult cuStreamBeginCapture_v2(CUstream hStream, int mode) {
    NvcudaStream* s = resolve_stream_obj(hStream);
    if (!s) return CUDA_ERROR_INVALID_HANDLE;
    std::lock_guard<std::mutex> lk(s->mtx);
    if (s->capturing) return CUDA_ERROR_INVALID_VALUE;
    auto* g = new NvcudaGraph();
    g->device_index = s->device;
    {
        std::unique_lock<std::shared_mutex> glk(g_graph_mtx);
        g_graphs.insert(g);
    }
    s->capturing = true;
    s->capture_mode = mode;
    s->capture_graph = g;
    s->capture_id = g_next_capture_id.fetch_add(1, std::memory_order_relaxed);
    return CUDA_SUCCESS;
}
CUresult cuStreamBeginCapture(CUstream hStream, int mode) {
    return cuStreamBeginCapture_v2(hStream, mode);
}

CUresult cuStreamEndCapture(CUstream hStream, CUgraph* phGraph) {
    NvcudaStream* s = resolve_stream_obj(hStream);
    if (!s) return CUDA_ERROR_INVALID_HANDLE;
    NvcudaGraph* g = nullptr;
    {
        std::lock_guard<std::mutex> lk(s->mtx);
        if (!s->capturing) return CUDA_ERROR_INVALID_VALUE;
        g = s->capture_graph;
        s->capturing = false;
        s->capture_graph = nullptr;
        s->capture_id = 0;
    }
    if (phGraph) {
        *phGraph = g;
    } else if (g) {
        cuGraphDestroy(g);
    }
    return CUDA_SUCCESS;
}

CUresult cuStreamIsCapturing(CUstream hStream, int* captureStatus) {
    if (!captureStatus) return CUDA_ERROR_INVALID_VALUE;
    NvcudaStream* s = resolve_stream_obj(hStream);
    if (!s) return CUDA_ERROR_INVALID_HANDLE;
    std::lock_guard<std::mutex> lk(s->mtx);
    *captureStatus = s->capturing ? CU_STREAM_CAPTURE_STATUS_ACTIVE : CU_STREAM_CAPTURE_STATUS_NONE;
    return CUDA_SUCCESS;
}

CUresult cuThreadExchangeStreamCaptureMode(int* mode) {
    if (!mode) return CUDA_ERROR_INVALID_VALUE;
    static thread_local int t_capture_mode = 0; /* CU_STREAM_CAPTURE_MODE_GLOBAL */
    int prev = t_capture_mode;
    t_capture_mode = *mode;
    *mode = prev;
    return CUDA_SUCCESS;
}

CUresult cuStreamGetDevice(CUstream hStream, CUdevice* device) {
    if (!device) return CUDA_ERROR_INVALID_VALUE;
    NvcudaStream* s = resolve_stream_obj(hStream);
    if (!s) return CUDA_ERROR_INVALID_HANDLE;
    *device = s->device;
    return CUDA_SUCCESS;
}

CUresult cuStreamGetId(CUstream hStream, unsigned long long* streamId) {
    if (!streamId) return CUDA_ERROR_INVALID_VALUE;
    *streamId = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(hStream));
    return CUDA_SUCCESS;
}

CUresult cuModuleGetLoadingMode(int* mode) {
    if (!mode) return CUDA_ERROR_INVALID_VALUE;
    *mode = 2; /* CU_MODULE_LAZY_LOADING */
    return CUDA_SUCCESS;
}

CUresult cuFuncGetName(const char** name, CUfunction hfunc) {
    if (!name) return CUDA_ERROR_INVALID_VALUE;
    if (!is_live_func(hfunc)) return CUDA_ERROR_INVALID_HANDLE;
    auto* fn = static_cast<NvcudaFunction*>(hfunc);
    *name = fn->name.c_str();
    return CUDA_SUCCESS;
}

CUresult cuKernelGetName(const char** name, CUkernel hfunc) {
    return cuFuncGetName(name, hfunc);
}

CUresult cuFuncGetParamInfo(CUfunction func, size_t paramIndex, size_t* paramOffset, size_t* paramSize) {
    if (!is_live_func(func)) return CUDA_ERROR_INVALID_HANDLE;
    auto* fn = static_cast<NvcudaFunction*>(func);
    if (!fn->has_meta || paramIndex >= fn->meta.num_params) return CUDA_ERROR_INVALID_VALUE;
    if (paramOffset) *paramOffset = fn->meta.arg_offsets[paramIndex];
    if (paramSize) *paramSize = fn->meta.arg_sizes[paramIndex];
    return CUDA_SUCCESS;
}

CUresult cuKernelGetParamInfo(CUkernel kernel, size_t paramIndex, size_t* paramOffset, size_t* paramSize) {
    return cuFuncGetParamInfo(kernel, paramIndex, paramOffset, paramSize);
}

CUresult cuLibraryGetKernelCount(unsigned int* count, CUlibrary lib) {
    if (!count) return CUDA_ERROR_INVALID_VALUE;
    if (!is_live_library(lib)) return CUDA_ERROR_INVALID_HANDLE;
    auto* l = static_cast<NvcudaLibrary*>(lib);
    return cuModuleGetFunctionCount(count, l->mod);
}

CUresult cuOccupancyAvailableDynamicSMemPerBlock(size_t* dynamicSmemSize, CUfunction func, int numBlocks, int blockSize) {
    (void)numBlocks; (void)blockSize;
    if (!dynamicSmemSize) return CUDA_ERROR_INVALID_VALUE;
    if (!is_live_func(func)) return CUDA_ERROR_INVALID_HANDLE;
    auto* fn = static_cast<NvcudaFunction*>(func);
    const CUresult r = ensure_lazy_func_compiled(fn);
    if (r != CUDA_SUCCESS) return r;
    *dynamicSmemSize = fn->max_dynamic_smem.load(std::memory_order_relaxed);
    return CUDA_SUCCESS;
}

CUresult cuStreamGetCaptureInfo_v2(CUstream hStream, int* captureStatus_out, uint64_t* id_out, CUgraph* graph_out, const CUgraphNode** dependencies_out, size_t* numDependencies_out) {
    if (!captureStatus_out) return CUDA_ERROR_INVALID_VALUE;
    NvcudaStream* s = resolve_stream_obj(hStream);
    if (!s) return CUDA_ERROR_INVALID_HANDLE;
    std::lock_guard<std::mutex> lk(s->mtx);
    *captureStatus_out = s->capturing ? CU_STREAM_CAPTURE_STATUS_ACTIVE : CU_STREAM_CAPTURE_STATUS_NONE;
    if (id_out) *id_out = s->capture_id;
    if (graph_out) *graph_out = s->capture_graph;
    if (dependencies_out) *dependencies_out = nullptr;
    if (numDependencies_out) *numDependencies_out = 0;
    return CUDA_SUCCESS;
}
CUresult cuStreamGetCaptureInfo(CUstream hStream, int* captureStatus_out, uint64_t* id_out) {
    return cuStreamGetCaptureInfo_v2(hStream, captureStatus_out, id_out, nullptr, nullptr, nullptr);
}

CUresult cuGraphCreate(CUgraph* phGraph, unsigned int flags) {
    (void)flags;
    if (!phGraph) return CUDA_ERROR_INVALID_VALUE;
    auto* g = new NvcudaGraph();
    g->device_index = current_device();
    {
        std::unique_lock<std::shared_mutex> lk(g_graph_mtx);
        g_graphs.insert(g);
    }
    *phGraph = g;
    return CUDA_SUCCESS;
}

CUresult cuGraphDestroy(CUgraph hGraph) {
    if (!hGraph) return CUDA_SUCCESS;
    auto* g = static_cast<NvcudaGraph*>(hGraph);
    {
        std::unique_lock<std::shared_mutex> lk(g_graph_mtx);
        if (g_graphs.find(g) == g_graphs.end()) return CUDA_ERROR_INVALID_HANDLE;
        g_graphs.erase(g);
    }
    delete g;
    return CUDA_SUCCESS;
}

CUresult cuGraphInstantiateWithFlags(CUgraphExec* phGraphExec, CUgraph hGraph, unsigned long long flags) {
    (void)flags;
    if (!phGraphExec) return CUDA_ERROR_INVALID_VALUE;
    auto* g = static_cast<NvcudaGraph*>(hGraph);
    auto ge = std::make_unique<NvcudaGraphExec>();
    if (!snapshot_graph(g, ge->nodes, ge->device_index)) return CUDA_ERROR_INVALID_HANDLE;
    try_build_gpu_graph_exec(ge->nodes, ge->device_index, &ge->gpu_exec);
    {
        std::unique_lock<std::shared_mutex> lk(g_graph_mtx);
        g_graph_execs.insert(ge.get());
    }
    *phGraphExec = ge.release();
    return CUDA_SUCCESS;
}

CUresult cuGraphInstantiate(CUgraphExec* phGraphExec, CUgraph hGraph, CUgraphNode* phErrorNode, char* logBuffer, size_t bufferSize) {
    /* CUDA 12+ Runtime API cudaGraphInstantiate takes (exec, graph, flags);
     * older callers pass (exec, graph, pErrorNode, pLogBuffer, bufferSize).
     * Never blindly dereference arg4 (logBuffer) / arg3 (phErrorNode) in case
     * a 3-arg CUDA 12 caller forwarded uninitialized registers via cudart. */
    (void)phErrorNode;
    (void)logBuffer;
    (void)bufferSize;
    return cuGraphInstantiateWithFlags(phGraphExec, hGraph, 0);
}

CUresult cuGraphLaunch(CUgraphExec hGraphExec, CUstream hStream) {
    auto* ge = static_cast<NvcudaGraphExec*>(hGraphExec);
    std::shared_lock<std::shared_mutex> glk(g_graph_mtx);
    if (g_graph_execs.find(ge) == g_graph_execs.end()) return CUDA_ERROR_INVALID_HANDLE;
    std::lock_guard<std::mutex> lk(ge->mtx);
    a770_stream_t cs = resolve_core_stream(hStream);
    if (!cs) return CUDA_ERROR_INVALID_HANDLE;
    if (!cs) return CUDA_ERROR_INVALID_HANDLE;
    if (ge->gpu_exec) {
        int rc = a770_graph_exec_launch(ge->gpu_exec, cs);
        if (rc == CUDA_SUCCESS) return CUDA_SUCCESS;
        /* Only NOT_SUPPORTED guarantees that no work was submitted. */
        if (rc != CUDA_ERROR_NOT_SUPPORTED) return map_core_err(rc);
    }
    for (const auto& node : ge->nodes) {
        if (!node) return CUDA_ERROR_INVALID_VALUE;
        int rc = exec_graph_node(*node, cs);
        if (rc != CUDA_SUCCESS) return rc;
    }
    return CUDA_SUCCESS;
}

CUresult cuGraphExecDestroy(CUgraphExec hGraphExec) {
    if (!hGraphExec) return CUDA_SUCCESS;
    auto* ge = static_cast<NvcudaGraphExec*>(hGraphExec);
    {
        std::unique_lock<std::shared_mutex> lk(g_graph_mtx);
        if (g_graph_execs.find(ge) == g_graph_execs.end()) return CUDA_ERROR_INVALID_HANDLE;
        g_graph_execs.erase(ge);
    }
    {
        std::lock_guard<std::mutex> lk(ge->mtx);
        if (ge->gpu_exec) {
            a770_graph_exec_destroy(ge->gpu_exec);
            ge->gpu_exec = nullptr;
        }
    }
    delete ge;
    return CUDA_SUCCESS;
}

CUresult cuGraphExecUpdate_v2(CUgraphExec hGraphExec, CUgraph hGraph, void* resultInfo) {
    auto* ge = static_cast<NvcudaGraphExec*>(hGraphExec);
    auto* g = static_cast<NvcudaGraph*>(hGraph);
    std::vector<std::shared_ptr<GraphNode>> nodes;
    int device_index = 0;
    if (!snapshot_graph(g, nodes, device_index)) return CUDA_ERROR_INVALID_HANDLE;
    auto lk = lock_graph_exec(ge);
    if (!lk) return CUDA_ERROR_INVALID_HANDLE;
    a770_graph_exec_t new_gpu = nullptr;
    try_build_gpu_graph_exec(nodes, device_index, &new_gpu);
    if (ge->gpu_exec) a770_graph_exec_destroy(ge->gpu_exec);
    ge->gpu_exec = new_gpu;
    ge->device_index = device_index;
    ge->nodes = std::move(nodes);
    if (resultInfo) {
        std::memset(resultInfo, 0, sizeof(int)); /* CU_GRAPH_EXEC_UPDATE_SUCCESS = 0 */
    }
    return CUDA_SUCCESS;
}
CUresult cuGraphExecUpdate(CUgraphExec hGraphExec, CUgraph hGraph, CUgraphNode* hErrorNode_out, int* updateResult_out) {
    if (hErrorNode_out) *hErrorNode_out = nullptr;
    return cuGraphExecUpdate_v2(hGraphExec, hGraph, updateResult_out);
}

CUresult cuGraphGetNodes(CUgraph hGraph, CUgraphNode* nodes, size_t* numNodes) {
    auto* g = static_cast<NvcudaGraph*>(hGraph);
    std::shared_lock<std::shared_mutex> glk(g_graph_mtx);
    if (!numNodes || g_graphs.find(g) == g_graphs.end()) return CUDA_ERROR_INVALID_HANDLE;
    std::lock_guard<std::mutex> lk(g->mtx);
    if (!nodes) {
        *numNodes = g->nodes.size();
        return CUDA_SUCCESS;
    }
    size_t n = std::min(*numNodes, g->nodes.size());
    for (size_t i = 0; i < n; ++i) nodes[i] = g->nodes[i].get();
    *numNodes = n;
    return CUDA_SUCCESS;
}

CUresult cuGraphNodeGetType(CUgraphNode hNode, int* type) {
    if (!hNode || !type) return CUDA_ERROR_INVALID_VALUE;
    *type = static_cast<const GraphNode*>(hNode)->type;
    return CUDA_SUCCESS;
}

/* ---- Events ---- */
CUresult cuEventCreate(CUevent* phEvent, unsigned int Flags) {
    if (!phEvent) return CUDA_ERROR_INVALID_VALUE;
    CUresult r = ensure_init();
    if (r != CUDA_SUCCESS) return r;
    int dev = current_device();
    a770_event_t ce = nullptr;
    int rc = a770_event_create(dev, Flags, &ce);
    if (rc != 0 || !ce) return map_core_err(rc);
    auto* ev = new NvcudaEvent();
    ev->core_event = ce;
    ev->device = dev;
    ev->flags = Flags;
    {
        std::unique_lock<std::shared_mutex> lk(g_event_mtx);
        g_events.insert(ev);
    }
    *phEvent = ev;
    return CUDA_SUCCESS;
}

CUresult cuEventDestroy_v2(CUevent hEvent) {
    if (!hEvent) return CUDA_SUCCESS;
    auto* ev = static_cast<NvcudaEvent*>(hEvent);
    {
        std::unique_lock<std::shared_mutex> lk(g_event_mtx);
        if (g_events.find(ev) == g_events.end()) return CUDA_ERROR_INVALID_HANDLE;
        g_events.erase(ev);
    }
    if (ev->core_event) a770_event_destroy(ev->core_event);
    delete ev;
    return CUDA_SUCCESS;
}
CUresult cuEventDestroy(CUevent hEvent) {
    return cuEventDestroy_v2(hEvent);
}

CUresult cuEventRecordWithFlags(CUevent hEvent, CUstream hStream, unsigned int flags) {
    a770_stream_t cs_checked = resolve_core_stream(hStream);
    if (!cs_checked) return CUDA_ERROR_INVALID_HANDLE;
    (void)flags;
    if (!is_live_event(hEvent)) return CUDA_ERROR_INVALID_HANDLE;
    auto* ev = static_cast<NvcudaEvent*>(hEvent);
    NvcudaStream* s = resolve_stream_obj(hStream);
    if (s) {
        std::lock_guard<std::mutex> lk(s->mtx);
        if (s->capturing && s->capture_graph) {
            auto node = std::make_shared<GraphNode>();
            node->type = CU_GRAPH_NODE_TYPE_EVENT_RECORD;
            node->event = ev;
            std::lock_guard<std::mutex> glk(s->capture_graph->mtx);
            s->capture_graph->nodes.push_back(node);
            return CUDA_SUCCESS;
        }
    }
    return map_core_err(a770_event_record(ev->core_event, cs_checked));
}

CUresult cuEventRecord(CUevent hEvent, CUstream hStream) {
    return cuEventRecordWithFlags(hEvent, hStream, 0);
}

CUresult cuEventQuery(CUevent hEvent) {
    if (!is_live_event(hEvent)) return CUDA_ERROR_INVALID_HANDLE;
    auto* ev = static_cast<NvcudaEvent*>(hEvent);
    int rc = a770_event_query(ev->core_event);
    if (rc == 0) return CUDA_SUCCESS;
    if (rc == 1) return CUDA_ERROR_NOT_READY;
    return CUDA_ERROR_UNKNOWN;
}

CUresult cuEventSynchronize(CUevent hEvent) {
    if (!is_live_event(hEvent)) return CUDA_ERROR_INVALID_HANDLE;
    auto* ev = static_cast<NvcudaEvent*>(hEvent);
    return map_core_err(a770_event_synchronize(ev->core_event));
}

CUresult cuEventElapsedTime(float* pMilliseconds, CUevent hStart, CUevent hEnd) {
    if (!pMilliseconds) return CUDA_ERROR_INVALID_VALUE;
    if (!is_live_event(hStart) || !is_live_event(hEnd)) return CUDA_ERROR_INVALID_HANDLE;
    auto* s = static_cast<NvcudaEvent*>(hStart);
    auto* e = static_cast<NvcudaEvent*>(hEnd);
    return map_core_err(a770_event_elapsed_ms(s->core_event, e->core_event, pMilliseconds));
}

/* ---- CUDA Arrays, Array Memcpy & Texture/Surface Objects ---- */
__declspec(dllexport) CUresult cuArray3DCreate_v2(CUarray* pHandle, const CUDA_ARRAY3D_DESCRIPTOR* pAllocateArray) {
    if (!pHandle || !pAllocateArray) return CUDA_ERROR_INVALID_VALUE;
    CUresult r = ensure_init();
    if (r != CUDA_SUCCESS) return r;
    if (pAllocateArray->Width == 0) return CUDA_ERROR_INVALID_VALUE;
    if (pAllocateArray->NumChannels != 1 && pAllocateArray->NumChannels != 2 &&
        pAllocateArray->NumChannels != 3 && pAllocateArray->NumChannels != 4) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    size_t elem_bytes = cu_format_elem_bytes(pAllocateArray->Format);
    if (elem_bytes == 0) return CUDA_ERROR_INVALID_VALUE;

    size_t eff_w = pAllocateArray->Width;
    size_t eff_h = pAllocateArray->Height ? pAllocateArray->Height : 1;
    size_t eff_d = pAllocateArray->Depth ? pAllocateArray->Depth : 1;
    size_t pitch_bytes = eff_w * static_cast<size_t>(pAllocateArray->NumChannels) * elem_bytes;
    size_t slice_pitch = pitch_bytes * eff_h;
    size_t total_bytes = slice_pitch * eff_d;
    if (total_bytes == 0) total_bytes = 16;

    int dev = current_device();
    void* dev_ptr = nullptr;
    int rc = a770_malloc_device(dev, total_bytes, &dev_ptr);
    if (rc != 0 || !dev_ptr) return map_core_err(rc);

    auto* arr = new NvcudaArray();
    arr->device = dev;
    arr->dev_ptr = dev_ptr;
    arr->desc_width = pAllocateArray->Width;
    arr->desc_height = pAllocateArray->Height;
    arr->desc_depth = pAllocateArray->Depth;
    arr->eff_width = eff_w;
    arr->eff_height = eff_h;
    arr->eff_depth = eff_d;
    arr->format = pAllocateArray->Format;
    arr->num_channels = pAllocateArray->NumChannels;
    arr->flags = pAllocateArray->Flags;
    arr->elem_bytes = elem_bytes;
    arr->pitch_bytes = pitch_bytes;
    arr->slice_pitch_bytes = slice_pitch;
    arr->total_bytes = total_bytes;
    {
        std::unique_lock<std::shared_mutex> lk(g_array_mtx);
        g_arrays.insert(arr);
    }
    g_array_create_count.fetch_add(1, std::memory_order_relaxed);
    A770_TRACE("cuArray3DCreate_v2: handle=%p dev_ptr=%p %zux%zux%zu fmt=0x%x ch=%u bytes=%zu",
               static_cast<void*>(arr), dev_ptr, eff_w, eff_h, eff_d,
               pAllocateArray->Format, pAllocateArray->NumChannels, total_bytes);
    *pHandle = arr;
    return CUDA_SUCCESS;
}

__declspec(dllexport) CUresult cuArray3DCreate(CUarray* pHandle, const CUDA_ARRAY3D_DESCRIPTOR_v1* pAllocateArray) {
    if (!pAllocateArray) return CUDA_ERROR_INVALID_VALUE;
    CUDA_ARRAY3D_DESCRIPTOR d{};
    d.Width = pAllocateArray->Width;
    d.Height = pAllocateArray->Height;
    d.Depth = pAllocateArray->Depth;
    d.Format = pAllocateArray->Format;
    d.NumChannels = pAllocateArray->NumChannels;
    d.Flags = pAllocateArray->Flags;
    return cuArray3DCreate_v2(pHandle, &d);
}

__declspec(dllexport) CUresult cuArrayCreate_v2(CUarray* pHandle, const CUDA_ARRAY_DESCRIPTOR* pAllocateArray) {
    if (!pAllocateArray) return CUDA_ERROR_INVALID_VALUE;
    CUDA_ARRAY3D_DESCRIPTOR d{};
    d.Width = pAllocateArray->Width;
    d.Height = pAllocateArray->Height;
    d.Depth = 0;
    d.Format = pAllocateArray->Format;
    d.NumChannels = pAllocateArray->NumChannels;
    d.Flags = 0;
    return cuArray3DCreate_v2(pHandle, &d);
}

__declspec(dllexport) CUresult cuArrayCreate(CUarray* pHandle, const CUDA_ARRAY_DESCRIPTOR_v1* pAllocateArray) {
    if (!pAllocateArray) return CUDA_ERROR_INVALID_VALUE;
    CUDA_ARRAY_DESCRIPTOR d{};
    d.Width = pAllocateArray->Width;
    d.Height = pAllocateArray->Height;
    d.Format = pAllocateArray->Format;
    d.NumChannels = pAllocateArray->NumChannels;
    return cuArrayCreate_v2(pHandle, &d);
}

__declspec(dllexport) CUresult cuArrayDestroy(CUarray hArray) {
    if (!hArray) return CUDA_SUCCESS;
    auto* arr = static_cast<NvcudaArray*>(hArray);
    void* dev_ptr = nullptr;
    {
        std::unique_lock<std::shared_mutex> lk(g_array_mtx);
        auto it = g_arrays.find(arr);
        if (it == g_arrays.end()) return CUDA_ERROR_INVALID_HANDLE;
        if (arr->owned_by_mipmap) return CUDA_ERROR_INVALID_VALUE;
        dev_ptr = arr->dev_ptr;
        g_arrays.erase(it);
    }
    if (dev_ptr) a770_free(dev_ptr);
    delete arr;
    return CUDA_SUCCESS;
}

__declspec(dllexport) CUresult cuArrayGetDescriptor_v2(CUDA_ARRAY_DESCRIPTOR* pArrayDescriptor, CUarray hArray) {
    if (!pArrayDescriptor) return CUDA_ERROR_INVALID_VALUE;
    NvcudaArray* arr = lookup_live_array(hArray);
    if (!arr) return CUDA_ERROR_INVALID_HANDLE;
    pArrayDescriptor->Width = arr->desc_width;
    pArrayDescriptor->Height = arr->desc_height;
    pArrayDescriptor->Format = arr->format;
    pArrayDescriptor->NumChannels = arr->num_channels;
    return CUDA_SUCCESS;
}

__declspec(dllexport) CUresult cuArrayGetDescriptor(CUDA_ARRAY_DESCRIPTOR_v1* pArrayDescriptor, CUarray hArray) {
    if (!pArrayDescriptor) return CUDA_ERROR_INVALID_VALUE;
    CUDA_ARRAY_DESCRIPTOR d{};
    CUresult r = cuArrayGetDescriptor_v2(&d, hArray);
    if (r != CUDA_SUCCESS) return r;
    pArrayDescriptor->Width = static_cast<unsigned int>(d.Width);
    pArrayDescriptor->Height = static_cast<unsigned int>(d.Height);
    pArrayDescriptor->Format = d.Format;
    pArrayDescriptor->NumChannels = d.NumChannels;
    return CUDA_SUCCESS;
}

__declspec(dllexport) CUresult cuArray3DGetDescriptor_v2(CUDA_ARRAY3D_DESCRIPTOR* pArrayDescriptor, CUarray hArray) {
    if (!pArrayDescriptor) return CUDA_ERROR_INVALID_VALUE;
    NvcudaArray* arr = lookup_live_array(hArray);
    if (!arr) return CUDA_ERROR_INVALID_HANDLE;
    pArrayDescriptor->Width = arr->desc_width;
    pArrayDescriptor->Height = arr->desc_height;
    pArrayDescriptor->Depth = arr->desc_depth;
    pArrayDescriptor->Format = arr->format;
    pArrayDescriptor->NumChannels = arr->num_channels;
    pArrayDescriptor->Flags = arr->flags;
    return CUDA_SUCCESS;
}

__declspec(dllexport) CUresult cuArray3DGetDescriptor(CUDA_ARRAY3D_DESCRIPTOR_v1* pArrayDescriptor, CUarray hArray) {
    if (!pArrayDescriptor) return CUDA_ERROR_INVALID_VALUE;
    CUDA_ARRAY3D_DESCRIPTOR d{};
    CUresult r = cuArray3DGetDescriptor_v2(&d, hArray);
    if (r != CUDA_SUCCESS) return r;
    pArrayDescriptor->Width = static_cast<unsigned int>(d.Width);
    pArrayDescriptor->Height = static_cast<unsigned int>(d.Height);
    pArrayDescriptor->Depth = static_cast<unsigned int>(d.Depth);
    pArrayDescriptor->Format = d.Format;
    pArrayDescriptor->NumChannels = d.NumChannels;
    pArrayDescriptor->Flags = d.Flags;
    return CUDA_SUCCESS;
}

__declspec(dllexport) CUresult cuMipmappedArrayCreate(CUmipmappedArray* pHandle, const CUDA_ARRAY3D_DESCRIPTOR* pMipmappedArrayDesc, unsigned int numMipmapLevels) {
    if (!pHandle || !pMipmappedArrayDesc || numMipmapLevels == 0) return CUDA_ERROR_INVALID_VALUE;
    CUresult r = ensure_init();
    if (r != CUDA_SUCCESS) return r;
    auto* mm = new NvcudaMipmappedArray();
    mm->device = current_device();
    mm->base_desc = *pMipmappedArrayDesc;
    mm->num_levels = numMipmapLevels;
    size_t w = pMipmappedArrayDesc->Width;
    size_t h = pMipmappedArrayDesc->Height;
    size_t d = pMipmappedArrayDesc->Depth;
    for (unsigned int lvl = 0; lvl < numMipmapLevels; ++lvl) {
        CUDA_ARRAY3D_DESCRIPTOR ld = *pMipmappedArrayDesc;
        ld.Width = std::max<size_t>(1, w);
        ld.Height = pMipmappedArrayDesc->Height ? std::max<size_t>(1, h) : 0;
        ld.Depth = pMipmappedArrayDesc->Depth ? std::max<size_t>(1, d) : 0;
        CUarray la = nullptr;
        CUresult lr = cuArray3DCreate_v2(&la, &ld);
        if (lr != CUDA_SUCCESS || !la) {
            for (auto* prev : mm->levels) {
                prev->owned_by_mipmap = false;
                cuArrayDestroy(prev);
            }
            delete mm;
            return lr != CUDA_SUCCESS ? lr : CUDA_ERROR_OUT_OF_MEMORY;
        }
        auto* larr = static_cast<NvcudaArray*>(la);
        larr->owned_by_mipmap = true;
        mm->levels.push_back(larr);
        if (w > 1) w >>= 1;
        if (h > 1) h >>= 1;
        if (d > 1) d >>= 1;
    }
    {
        std::unique_lock<std::shared_mutex> lk(g_array_mtx);
        g_mipmapped_arrays.insert(mm);
    }
    *pHandle = mm;
    return CUDA_SUCCESS;
}

__declspec(dllexport) CUresult cuMipmappedArrayGetLevel(CUarray* pLevelArray, CUmipmappedArray hMipmappedArray, unsigned int level) {
    if (!pLevelArray) return CUDA_ERROR_INVALID_VALUE;
    NvcudaMipmappedArray* mm = lookup_live_mipmapped_array(hMipmappedArray);
    if (!mm) return CUDA_ERROR_INVALID_HANDLE;
    if (level >= mm->levels.size()) return CUDA_ERROR_INVALID_VALUE;
    *pLevelArray = mm->levels[level];
    return CUDA_SUCCESS;
}

__declspec(dllexport) CUresult cuMipmappedArrayDestroy(CUmipmappedArray hMipmappedArray) {
    if (!hMipmappedArray) return CUDA_SUCCESS;
    auto* mm = static_cast<NvcudaMipmappedArray*>(hMipmappedArray);
    std::vector<NvcudaArray*> levels;
    {
        std::unique_lock<std::shared_mutex> lk(g_array_mtx);
        auto it = g_mipmapped_arrays.find(mm);
        if (it == g_mipmapped_arrays.end()) return CUDA_ERROR_INVALID_HANDLE;
        levels = std::move(mm->levels);
        g_mipmapped_arrays.erase(it);
        for (auto* l : levels) {
            g_arrays.erase(l);
        }
    }
    for (auto* l : levels) {
        if (l->dev_ptr) a770_free(l->dev_ptr);
        delete l;
    }
    delete mm;
    return CUDA_SUCCESS;
}

__declspec(dllexport) CUresult cuMemcpyHtoAAsync_v2(CUarray dstArray, size_t dstOffset, const void* srcHost, size_t ByteCount, CUstream hStream) {
    a770_stream_t cs_checked = resolve_core_stream(hStream);
    if (!cs_checked) return CUDA_ERROR_INVALID_HANDLE;
    if (ByteCount == 0) return CUDA_SUCCESS;
    if (!srcHost) return CUDA_ERROR_INVALID_VALUE;
    NvcudaArray* arr = lookup_live_array(dstArray);
    if (!arr || !arr->dev_ptr) return CUDA_ERROR_INVALID_HANDLE;
    if (dstOffset + ByteCount > arr->total_bytes) return CUDA_ERROR_INVALID_VALUE;
    return map_core_err(a770_memcpy_async(static_cast<uint8_t*>(arr->dev_ptr) + dstOffset, srcHost, ByteCount, cudaMemcpyHostToDevice, cs_checked));
}
__declspec(dllexport) CUresult cuMemcpyHtoAAsync(CUarray dstArray, unsigned int dstOffset, const void* srcHost, unsigned int ByteCount, CUstream hStream) {
    return cuMemcpyHtoAAsync_v2(dstArray, dstOffset, srcHost, ByteCount, hStream);
}

__declspec(dllexport) CUresult cuMemcpyHtoA_v2(CUarray dstArray, size_t dstOffset, const void* srcHost, size_t ByteCount) {
    if (ByteCount == 0) return CUDA_SUCCESS;
    if (!srcHost) return CUDA_ERROR_INVALID_VALUE;
    NvcudaArray* arr = lookup_live_array(dstArray);
    if (!arr || !arr->dev_ptr) return CUDA_ERROR_INVALID_HANDLE;
    if (dstOffset + ByteCount > arr->total_bytes) return CUDA_ERROR_INVALID_VALUE;
    return map_core_err(a770_memcpy(static_cast<uint8_t*>(arr->dev_ptr) + dstOffset, srcHost, ByteCount, cudaMemcpyHostToDevice));
}
__declspec(dllexport) CUresult cuMemcpyHtoA(CUarray dstArray, unsigned int dstOffset, const void* srcHost, unsigned int ByteCount) {
    return cuMemcpyHtoA_v2(dstArray, dstOffset, srcHost, ByteCount);
}

__declspec(dllexport) CUresult cuMemcpyAtoHAsync_v2(void* dstHost, CUarray srcArray, size_t srcOffset, size_t ByteCount, CUstream hStream) {
    a770_stream_t cs_checked = resolve_core_stream(hStream);
    if (!cs_checked) return CUDA_ERROR_INVALID_HANDLE;
    if (ByteCount == 0) return CUDA_SUCCESS;
    if (!dstHost) return CUDA_ERROR_INVALID_VALUE;
    NvcudaArray* arr = lookup_live_array(srcArray);
    if (!arr || !arr->dev_ptr) return CUDA_ERROR_INVALID_HANDLE;
    if (srcOffset + ByteCount > arr->total_bytes) return CUDA_ERROR_INVALID_VALUE;
    return map_core_err(a770_memcpy_async(dstHost, static_cast<const uint8_t*>(arr->dev_ptr) + srcOffset, ByteCount, cudaMemcpyDeviceToHost, cs_checked));
}
__declspec(dllexport) CUresult cuMemcpyAtoHAsync(void* dstHost, CUarray srcArray, unsigned int srcOffset, unsigned int ByteCount, CUstream hStream) {
    return cuMemcpyAtoHAsync_v2(dstHost, srcArray, srcOffset, ByteCount, hStream);
}

__declspec(dllexport) CUresult cuMemcpyAtoH_v2(void* dstHost, CUarray srcArray, size_t srcOffset, size_t ByteCount) {
    if (ByteCount == 0) return CUDA_SUCCESS;
    if (!dstHost) return CUDA_ERROR_INVALID_VALUE;
    NvcudaArray* arr = lookup_live_array(srcArray);
    if (!arr || !arr->dev_ptr) return CUDA_ERROR_INVALID_HANDLE;
    if (srcOffset + ByteCount > arr->total_bytes) return CUDA_ERROR_INVALID_VALUE;
    return map_core_err(a770_memcpy(dstHost, static_cast<const uint8_t*>(arr->dev_ptr) + srcOffset, ByteCount, cudaMemcpyDeviceToHost));
}
__declspec(dllexport) CUresult cuMemcpyAtoH(void* dstHost, CUarray srcArray, unsigned int srcOffset, unsigned int ByteCount) {
    return cuMemcpyAtoH_v2(dstHost, srcArray, srcOffset, ByteCount);
}

__declspec(dllexport) CUresult cuMemcpyDtoA_v2(CUarray dstArray, size_t dstOffset, CUdeviceptr srcDevice, size_t ByteCount) {
    if (ByteCount == 0) return CUDA_SUCCESS;
    if (!srcDevice) return CUDA_ERROR_INVALID_VALUE;
    NvcudaArray* arr = lookup_live_array(dstArray);
    if (!arr || !arr->dev_ptr) return CUDA_ERROR_INVALID_HANDLE;
    if (dstOffset + ByteCount > arr->total_bytes) return CUDA_ERROR_INVALID_VALUE;
    return map_core_err(a770_memcpy(static_cast<uint8_t*>(arr->dev_ptr) + dstOffset, reinterpret_cast<const void*>(srcDevice), ByteCount, cudaMemcpyDeviceToDevice));
}
__declspec(dllexport) CUresult cuMemcpyDtoA(CUarray dstArray, unsigned int dstOffset, CUdeviceptr srcDevice, unsigned int ByteCount) {
    return cuMemcpyDtoA_v2(dstArray, dstOffset, srcDevice, ByteCount);
}

__declspec(dllexport) CUresult cuMemcpyAtoD_v2(CUdeviceptr dstDevice, CUarray srcArray, size_t srcOffset, size_t ByteCount) {
    if (ByteCount == 0) return CUDA_SUCCESS;
    if (!dstDevice) return CUDA_ERROR_INVALID_VALUE;
    NvcudaArray* arr = lookup_live_array(srcArray);
    if (!arr || !arr->dev_ptr) return CUDA_ERROR_INVALID_HANDLE;
    if (srcOffset + ByteCount > arr->total_bytes) return CUDA_ERROR_INVALID_VALUE;
    return map_core_err(a770_memcpy(reinterpret_cast<void*>(dstDevice), static_cast<const uint8_t*>(arr->dev_ptr) + srcOffset, ByteCount, cudaMemcpyDeviceToDevice));
}
__declspec(dllexport) CUresult cuMemcpyAtoD(CUdeviceptr dstDevice, CUarray srcArray, unsigned int srcOffset, unsigned int ByteCount) {
    return cuMemcpyAtoD_v2(dstDevice, srcArray, srcOffset, ByteCount);
}

__declspec(dllexport) CUresult cuMemcpyAtoA_v2(CUarray dstArray, size_t dstOffset, CUarray srcArray, size_t srcOffset, size_t ByteCount) {
    if (ByteCount == 0) return CUDA_SUCCESS;
    NvcudaArray* darr = lookup_live_array(dstArray);
    NvcudaArray* sarr = lookup_live_array(srcArray);
    if (!darr || !darr->dev_ptr || !sarr || !sarr->dev_ptr) return CUDA_ERROR_INVALID_HANDLE;
    if (dstOffset + ByteCount > darr->total_bytes || srcOffset + ByteCount > sarr->total_bytes) return CUDA_ERROR_INVALID_VALUE;
    return map_core_err(a770_memcpy(static_cast<uint8_t*>(darr->dev_ptr) + dstOffset, static_cast<const uint8_t*>(sarr->dev_ptr) + srcOffset, ByteCount, cudaMemcpyDeviceToDevice));
}
__declspec(dllexport) CUresult cuMemcpyAtoA(CUarray dstArray, unsigned int dstOffset, CUarray srcArray, unsigned int srcOffset, unsigned int ByteCount) {
    return cuMemcpyAtoA_v2(dstArray, dstOffset, srcArray, srcOffset, ByteCount);
}

__declspec(dllexport) CUresult cuTexObjectCreate(
    CUtexObject* pTexObject,
    const CUDA_RESOURCE_DESC* pResDesc,
    const CUDA_TEXTURE_DESC* pTexDesc,
    const CUDA_RESOURCE_VIEW_DESC* pResViewDesc)
{
    if (!pTexObject || !pResDesc || !pTexDesc) return CUDA_ERROR_INVALID_VALUE;
    CUresult r = ensure_init();
    if (r != CUDA_SUCCESS) return r;

    A770TexDesc desc{};
    desc.magic = A770_TEX_MAGIC_HEADER;
    desc.res_type = static_cast<uint32_t>(pResDesc->resType);

    switch (pResDesc->resType) {
    case CU_RESOURCE_TYPE_ARRAY: {
        NvcudaArray* arr = lookup_live_array(pResDesc->res.array.hArray);
        if (!arr || !arr->dev_ptr) return CUDA_ERROR_INVALID_HANDLE;
        desc.data_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(arr->dev_ptr));
        desc.width = static_cast<uint32_t>(arr->eff_width);
        desc.height = static_cast<uint32_t>(arr->eff_height);
        desc.depth = static_cast<uint32_t>(arr->eff_depth);
        desc.pitch_bytes = static_cast<uint32_t>(arr->pitch_bytes);
        desc.slice_pitch_bytes = static_cast<uint32_t>(arr->slice_pitch_bytes);
        desc.format = cu_format_to_a770_fmt(arr->format);
        desc.num_channels = arr->num_channels;
        break;
    }
    case CU_RESOURCE_TYPE_MIPMAPPED_ARRAY: {
        NvcudaMipmappedArray* mm = lookup_live_mipmapped_array(pResDesc->res.mipmap.hMipmappedArray);
        if (!mm || mm->levels.empty() || !mm->levels[0] || !mm->levels[0]->dev_ptr) return CUDA_ERROR_INVALID_HANDLE;
        NvcudaArray* arr = mm->levels[0];
        desc.data_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(arr->dev_ptr));
        desc.width = static_cast<uint32_t>(arr->eff_width);
        desc.height = static_cast<uint32_t>(arr->eff_height);
        desc.depth = static_cast<uint32_t>(arr->eff_depth);
        desc.pitch_bytes = static_cast<uint32_t>(arr->pitch_bytes);
        desc.slice_pitch_bytes = static_cast<uint32_t>(arr->slice_pitch_bytes);
        desc.format = cu_format_to_a770_fmt(arr->format);
        desc.num_channels = arr->num_channels;
        break;
    }
    case CU_RESOURCE_TYPE_LINEAR: {
        if (!pResDesc->res.linear.devPtr || pResDesc->res.linear.numChannels == 0) return CUDA_ERROR_INVALID_VALUE;
        size_t eb = cu_format_elem_bytes(pResDesc->res.linear.format);
        if (eb == 0) return CUDA_ERROR_INVALID_VALUE;
        size_t px_bytes = eb * static_cast<size_t>(pResDesc->res.linear.numChannels);
        size_t w = pResDesc->res.linear.sizeInBytes / px_bytes;
        if (w == 0) return CUDA_ERROR_INVALID_VALUE;
        desc.data_ptr = static_cast<uint64_t>(pResDesc->res.linear.devPtr);
        desc.width = static_cast<uint32_t>(w);
        desc.height = 1u;
        desc.depth = 1u;
        desc.pitch_bytes = static_cast<uint32_t>(w * px_bytes);
        desc.slice_pitch_bytes = desc.pitch_bytes;
        desc.format = cu_format_to_a770_fmt(pResDesc->res.linear.format);
        desc.num_channels = pResDesc->res.linear.numChannels;
        break;
    }
    case CU_RESOURCE_TYPE_PITCH2D: {
        if (!pResDesc->res.pitch2D.devPtr || pResDesc->res.pitch2D.width == 0 ||
            pResDesc->res.pitch2D.height == 0 || pResDesc->res.pitch2D.numChannels == 0) {
            return CUDA_ERROR_INVALID_VALUE;
        }
        size_t eb = cu_format_elem_bytes(pResDesc->res.pitch2D.format);
        if (eb == 0) return CUDA_ERROR_INVALID_VALUE;
        size_t min_pitch = pResDesc->res.pitch2D.width * static_cast<size_t>(pResDesc->res.pitch2D.numChannels) * eb;
        size_t pitch = pResDesc->res.pitch2D.pitchInBytes ? pResDesc->res.pitch2D.pitchInBytes : min_pitch;
        desc.data_ptr = static_cast<uint64_t>(pResDesc->res.pitch2D.devPtr);
        desc.width = static_cast<uint32_t>(pResDesc->res.pitch2D.width);
        desc.height = static_cast<uint32_t>(pResDesc->res.pitch2D.height);
        desc.depth = 1u;
        desc.pitch_bytes = static_cast<uint32_t>(pitch);
        desc.slice_pitch_bytes = static_cast<uint32_t>(pitch * pResDesc->res.pitch2D.height);
        desc.format = cu_format_to_a770_fmt(pResDesc->res.pitch2D.format);
        desc.num_channels = pResDesc->res.pitch2D.numChannels;
        break;
    }
    default:
        return CUDA_ERROR_INVALID_VALUE;
    }

    desc.normalized_coords = (pTexDesc->flags & CU_TRSF_NORMALIZED_COORDINATES) ? 1u : 0u;
    desc.read_as_integer   = (pTexDesc->flags & CU_TRSF_READ_AS_INTEGER) ? 1u : 0u;
    desc.srgb              = (pTexDesc->flags & CU_TRSF_SRGB) ? 1u : 0u;
    desc.filter_mode       = (pTexDesc->filterMode == CU_TR_FILTER_MODE_LINEAR) ? 1u : 0u;
    desc.address_mode0     = static_cast<uint32_t>(pTexDesc->addressMode[0] & 3);
    desc.address_mode1     = static_cast<uint32_t>(pTexDesc->addressMode[1] & 3);
    desc.address_mode2     = static_cast<uint32_t>(pTexDesc->addressMode[2] & 3);
    for (int k = 0; k < 4; ++k) {
        desc.border_color[k] = pTexDesc->borderColor[k];
    }

    int dev = current_device();
    void* dev_desc_ptr = nullptr;
    int rc = a770_malloc_device(dev, sizeof(A770TexDesc), &dev_desc_ptr);
    if (rc != 0 || !dev_desc_ptr) return map_core_err(rc);
    rc = a770_memcpy(dev_desc_ptr, &desc, sizeof(A770TexDesc), cudaMemcpyHostToDevice);
    if (rc != 0) {
        a770_free(dev_desc_ptr);
        return map_core_err(rc);
    }

    CUtexObject handle = static_cast<CUtexObject>(reinterpret_cast<uintptr_t>(dev_desc_ptr));
    auto* tobj = new NvcudaTexObject();
    tobj->device = dev;
    tobj->dev_desc_ptr = dev_desc_ptr;
    tobj->host_desc = desc;
    tobj->res_desc = *pResDesc;
    tobj->tex_desc = *pTexDesc;
    if (pResViewDesc) {
        tobj->has_view_desc = true;
        tobj->view_desc = *pResViewDesc;
    }
    {
        std::unique_lock<std::shared_mutex> lk(g_tex_mtx);
        g_tex_objects[handle] = tobj;
    }
    g_tex_create_count.fetch_add(1, std::memory_order_relaxed);
    A770_TRACE("cuTexObjectCreate: handle=0x%llx resType=%d data=0x%llx %ux%ux%u pitch=%u fmt=%u ch=%u norm=%u filt=%u addr=(%u,%u,%u) srgb=%u",
               static_cast<unsigned long long>(handle), pResDesc->resType,
               static_cast<unsigned long long>(desc.data_ptr),
               desc.width, desc.height, desc.depth, desc.pitch_bytes,
               desc.format, desc.num_channels, desc.normalized_coords,
               desc.filter_mode, desc.address_mode0, desc.address_mode1, desc.address_mode2,
               desc.srgb);
    *pTexObject = handle;
    return CUDA_SUCCESS;
}

__declspec(dllexport) CUresult cuTexObjectDestroy(CUtexObject texObject) {
    if (!texObject) return CUDA_SUCCESS;
    NvcudaTexObject* tobj = nullptr;
    {
        std::unique_lock<std::shared_mutex> lk(g_tex_mtx);
        auto it = g_tex_objects.find(texObject);
        if (it == g_tex_objects.end()) return CUDA_ERROR_INVALID_HANDLE;
        tobj = it->second;
        g_tex_objects.erase(it);
    }
    if (tobj) {
        if (tobj->dev_desc_ptr) {
            uint64_t zero_magic = 0;
            a770_memcpy(tobj->dev_desc_ptr, &zero_magic, sizeof(zero_magic), cudaMemcpyHostToDevice);
            a770_free(tobj->dev_desc_ptr);
        }
        delete tobj;
    }
    return CUDA_SUCCESS;
}

__declspec(dllexport) CUresult cuTexObjectGetResourceDesc(CUDA_RESOURCE_DESC* pResDesc, CUtexObject texObject) {
    if (!pResDesc) return CUDA_ERROR_INVALID_VALUE;
    std::shared_lock<std::shared_mutex> lk(g_tex_mtx);
    auto it = g_tex_objects.find(texObject);
    if (it == g_tex_objects.end() || !it->second) return CUDA_ERROR_INVALID_HANDLE;
    *pResDesc = it->second->res_desc;
    return CUDA_SUCCESS;
}

__declspec(dllexport) CUresult cuTexObjectGetTextureDesc(CUDA_TEXTURE_DESC* pTexDesc, CUtexObject texObject) {
    if (!pTexDesc) return CUDA_ERROR_INVALID_VALUE;
    std::shared_lock<std::shared_mutex> lk(g_tex_mtx);
    auto it = g_tex_objects.find(texObject);
    if (it == g_tex_objects.end() || !it->second) return CUDA_ERROR_INVALID_HANDLE;
    *pTexDesc = it->second->tex_desc;
    return CUDA_SUCCESS;
}

__declspec(dllexport) CUresult cuTexObjectGetResourceViewDesc(CUDA_RESOURCE_VIEW_DESC* pResViewDesc, CUtexObject texObject) {
    if (!pResViewDesc) return CUDA_ERROR_INVALID_VALUE;
    std::shared_lock<std::shared_mutex> lk(g_tex_mtx);
    auto it = g_tex_objects.find(texObject);
    if (it == g_tex_objects.end() || !it->second) return CUDA_ERROR_INVALID_HANDLE;
    if (!it->second->has_view_desc) return CUDA_ERROR_INVALID_VALUE;
    *pResViewDesc = it->second->view_desc;
    return CUDA_SUCCESS;
}

__declspec(dllexport) CUresult cuSurfObjectCreate(CUsurfObject* pSurfObject, const CUDA_RESOURCE_DESC* pResDesc) {
    if (!pSurfObject || !pResDesc) return CUDA_ERROR_INVALID_VALUE;
    auto* sobj = new NvcudaSurfObject();
    sobj->id = g_next_surf_id.fetch_add(1, std::memory_order_relaxed);
    sobj->res_desc = *pResDesc;
    {
        std::unique_lock<std::shared_mutex> lk(g_tex_mtx);
        g_surf_objects[sobj->id] = sobj;
    }
    *pSurfObject = sobj->id;
    return CUDA_SUCCESS;
}

__declspec(dllexport) CUresult cuSurfObjectDestroy(CUsurfObject surfObject) {
    if (!surfObject) return CUDA_SUCCESS;
    NvcudaSurfObject* sobj = nullptr;
    {
        std::unique_lock<std::shared_mutex> lk(g_tex_mtx);
        auto it = g_surf_objects.find(surfObject);
        if (it == g_surf_objects.end()) return CUDA_ERROR_INVALID_HANDLE;
        sobj = it->second;
        g_surf_objects.erase(it);
    }
    delete sobj;
    return CUDA_SUCCESS;
}

__declspec(dllexport) CUresult cuSurfObjectGetResourceDesc(CUDA_RESOURCE_DESC* pResDesc, CUsurfObject surfObject) {
    if (!pResDesc) return CUDA_ERROR_INVALID_VALUE;
    std::shared_lock<std::shared_mutex> lk(g_tex_mtx);
    auto it = g_surf_objects.find(surfObject);
    if (it == g_surf_objects.end() || !it->second) return CUDA_ERROR_INVALID_HANDLE;
    *pResDesc = it->second->res_desc;
    return CUDA_SUCCESS;
}

/* Diagnostics counters exported for zero-config production verification */
__declspec(dllexport) uint64_t a770_nvcuda_tex_create_count(void) {
    return g_tex_create_count.load(std::memory_order_relaxed);
}
__declspec(dllexport) uint64_t a770_nvcuda_array_create_count(void) {
    return g_array_create_count.load(std::memory_order_relaxed);
}

/* ---- Profiler ---- */
CUresult cuProfilerStart(void) { return CUDA_SUCCESS; }
CUresult cuProfilerStop(void) { return CUDA_SUCCESS; }

/* ---- Export Table & ProcAddress ---- */
CUresult cuGetExportTable(const void** ppExportTable, const CUuuid* pExportTableId) {
    if (!ppExportTable || !pExportTableId) return CUDA_ERROR_INVALID_VALUE;
    const void* tbl = dark_api::find_table(pExportTableId);
    if (::a770::trace_enabled()) {
        const auto* b = reinterpret_cast<const unsigned char*>(pExportTableId->bytes);
        A770_TRACE("cuGetExportTable uuid=%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x -> %s",
                   b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
                   b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15],
                   tbl ? "MATCHED" : "NOT_FOUND");
    }
    if (!tbl) {
        *ppExportTable = nullptr;
        return CUDA_ERROR_INVALID_VALUE;
    }
    *ppExportTable = tbl;
    return CUDA_SUCCESS;
}

CUresult cuGetProcAddress(const char* symbol, void** pfn, int cudaVersion, uint64_t flags) {
    (void)flags;
    if (!symbol || !pfn) return CUDA_ERROR_INVALID_VALUE;
    void* fn = lookup_proc_address(symbol);
    if (!fn) {
        A770_TRACE("cuGetProcAddress: unknown symbol '%s' (ver=%d)", symbol, cudaVersion);
        *pfn = nullptr;
        return CUDA_ERROR_NOT_FOUND;
    }
    *pfn = fn;
    return CUDA_SUCCESS;
}

CUresult cuGetProcAddress_v2(const char* symbol, void** pfn, int cudaVersion, uint64_t flags, int* symbolStatus) {
    CUresult r = cuGetProcAddress(symbol, pfn, cudaVersion, flags);
    if (symbolStatus) {
        *symbolStatus = (r == CUDA_SUCCESS) ? CU_GET_PROC_ADDRESS_SUCCESS : CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
    }
    return r;
}

} /* extern "C" */

/* =========================================================================
 * ProcAddress Symbol Lookup Table
 * ========================================================================= */
namespace {

struct ProcEntry {
    const char* name;
    void* fn;
};

#define PROC_ENTRY(sym) { #sym, reinterpret_cast<void*>(&sym) }
#define PROC_ALIAS(name, sym) { name, reinterpret_cast<void*>(&sym) }

void* lookup_proc_address(const char* symbol) {
    static const ProcEntry kTable[] = {
        /* Init & Error */
        PROC_ENTRY(cuInit),
        PROC_ENTRY(cuDriverGetVersion),
        PROC_ENTRY(cuGetErrorString),
        PROC_ENTRY(cuGetErrorName),

        /* Device */
        PROC_ENTRY(cuDeviceGet),
        PROC_ENTRY(cuDeviceGetCount),
        PROC_ENTRY(cuDeviceGetName),
        PROC_ENTRY(cuDeviceGetUuid),
        PROC_ENTRY(cuDeviceGetUuid_v2),
        PROC_ENTRY(cuDeviceGetLuid),
        PROC_ENTRY(cuDeviceTotalMem_v2),
        PROC_ALIAS("cuDeviceTotalMem", cuDeviceTotalMem_v2),
        PROC_ENTRY(cuDeviceGetAttribute),
        PROC_ENTRY(cuDeviceGetProperties),
        PROC_ENTRY(cuDeviceComputeCapability),
        PROC_ENTRY(cuDeviceGetPCIBusId),
        PROC_ENTRY(cuDeviceGetByPCIBusId),
        PROC_ENTRY(cuDeviceCanAccessPeer),
        PROC_ENTRY(cuDeviceGetP2PAttribute),
        PROC_ENTRY(cuDeviceGetDefaultMemPool),
        PROC_ENTRY(cuDeviceGetMemPool),
        PROC_ENTRY(cuDeviceSetMemPool),
        PROC_ENTRY(cuDevicePrimaryCtxRetain),
        PROC_ENTRY(cuDevicePrimaryCtxRelease_v2),
        PROC_ALIAS("cuDevicePrimaryCtxRelease", cuDevicePrimaryCtxRelease_v2),
        PROC_ENTRY(cuDevicePrimaryCtxReset_v2),
        PROC_ALIAS("cuDevicePrimaryCtxReset", cuDevicePrimaryCtxReset_v2),
        PROC_ENTRY(cuDevicePrimaryCtxGetState),
        PROC_ENTRY(cuDevicePrimaryCtxSetFlags_v2),
        PROC_ALIAS("cuDevicePrimaryCtxSetFlags", cuDevicePrimaryCtxSetFlags_v2),

        /* Context */
        PROC_ENTRY(cuCtxCreate_v2),
        PROC_ALIAS("cuCtxCreate", cuCtxCreate_v2),
        PROC_ENTRY(cuCtxCreate_v3),
        PROC_ENTRY(cuCtxDestroy_v2),
        PROC_ALIAS("cuCtxDestroy", cuCtxDestroy_v2),
        PROC_ENTRY(cuCtxPushCurrent_v2),
        PROC_ALIAS("cuCtxPushCurrent", cuCtxPushCurrent_v2),
        PROC_ENTRY(cuCtxPopCurrent_v2),
        PROC_ALIAS("cuCtxPopCurrent", cuCtxPopCurrent_v2),
        PROC_ENTRY(cuCtxSetCurrent),
        PROC_ENTRY(cuCtxGetCurrent),
        PROC_ENTRY(cuCtxGetDevice),
        PROC_ENTRY(cuCtxGetApiVersion),
        PROC_ENTRY(cuCtxGetLimit),
        PROC_ENTRY(cuCtxSetLimit),
        PROC_ENTRY(cuCtxGetCacheConfig),
        PROC_ENTRY(cuCtxSetCacheConfig),
        PROC_ENTRY(cuCtxGetSharedMemConfig),
        PROC_ENTRY(cuCtxSetSharedMemConfig),
        PROC_ENTRY(cuCtxGetStreamPriorityRange),
        PROC_ENTRY(cuCtxSynchronize),
        PROC_ENTRY(cuCtxGetFlags),
        PROC_ENTRY(cuCtxResetPersistingL2Cache),
        PROC_ENTRY(cuCtxEnablePeerAccess),
        PROC_ENTRY(cuCtxDisablePeerAccess),

        /* Memory */
        PROC_ENTRY(cuMemAlloc_v2),
        PROC_ALIAS("cuMemAlloc", cuMemAlloc_v2),
        PROC_ENTRY(cuMemAllocPitch_v2),
        PROC_ALIAS("cuMemAllocPitch", cuMemAllocPitch_v2),
        PROC_ENTRY(cuMemFree_v2),
        PROC_ALIAS("cuMemFree", cuMemFree_v2),
        PROC_ENTRY(cuMemAllocHost_v2),
        PROC_ALIAS("cuMemAllocHost", cuMemAllocHost_v2),
        PROC_ENTRY(cuMemHostAlloc),
        PROC_ENTRY(cuMemFreeHost),
        PROC_ENTRY(cuMemAllocManaged),
        PROC_ENTRY(cuMemHostGetDevicePointer_v2),
        PROC_ALIAS("cuMemHostGetDevicePointer", cuMemHostGetDevicePointer_v2),
        PROC_ENTRY(cuMemHostGetFlags),
        PROC_ENTRY(cuMemHostRegister_v2),
        PROC_ALIAS("cuMemHostRegister", cuMemHostRegister_v2),
        PROC_ENTRY(cuMemHostUnregister),
        PROC_ENTRY(cuMemGetInfo_v2),
        PROC_ALIAS("cuMemGetInfo", cuMemGetInfo_v2),
        PROC_ENTRY(cuMemGetAddressRange_v2),
        PROC_ALIAS("cuMemGetAddressRange", cuMemGetAddressRange_v2),
        PROC_ENTRY(cuPointerGetAttribute),
        PROC_ENTRY(cuPointerGetAttributes),
        PROC_ENTRY(cuPointerSetAttribute),
        PROC_ENTRY(cuMemPrefetchAsync),
        PROC_ENTRY(cuMemAdvise),

        /* Pools & VMM */
        PROC_ENTRY(cuMemAllocAsync),
        PROC_ENTRY(cuMemFreeAsync),
        PROC_ENTRY(cuMemAllocFromPoolAsync),
        PROC_ENTRY(cuMemPoolCreate),
        PROC_ENTRY(cuMemPoolDestroy),
        PROC_ENTRY(cuMemPoolTrimTo),
        PROC_ENTRY(cuMemPoolSetAttribute),
        PROC_ENTRY(cuMemPoolGetAttribute),
        PROC_ENTRY(cuMemPoolSetAccess),
        PROC_ENTRY(cuMemPoolGetAccess),
        PROC_ENTRY(cuMemAddressReserve),
        PROC_ENTRY(cuMemAddressFree),
        PROC_ENTRY(cuMemCreate),
        PROC_ENTRY(cuMemRelease),
        PROC_ENTRY(cuMemMap),
        PROC_ENTRY(cuMemUnmap),
        PROC_ENTRY(cuMemSetAccess),
        PROC_ENTRY(cuMemGetAllocationGranularity),

        /* Copies & Memset */
        PROC_ENTRY(cuMemcpy),
        PROC_ENTRY(cuMemcpyAsync),
        PROC_ENTRY(cuMemcpyHtoD_v2),
        PROC_ALIAS("cuMemcpyHtoD", cuMemcpyHtoD_v2),
        PROC_ENTRY(cuMemcpyHtoDAsync_v2),
        PROC_ALIAS("cuMemcpyHtoDAsync", cuMemcpyHtoDAsync_v2),
        PROC_ENTRY(cuMemcpyDtoH_v2),
        PROC_ALIAS("cuMemcpyDtoH", cuMemcpyDtoH_v2),
        PROC_ENTRY(cuMemcpyDtoHAsync_v2),
        PROC_ALIAS("cuMemcpyDtoHAsync", cuMemcpyDtoHAsync_v2),
        PROC_ENTRY(cuMemcpyDtoD_v2),
        PROC_ALIAS("cuMemcpyDtoD", cuMemcpyDtoD_v2),
        PROC_ENTRY(cuMemcpyDtoDAsync_v2),
        PROC_ALIAS("cuMemcpyDtoDAsync", cuMemcpyDtoDAsync_v2),
        PROC_ENTRY(cuMemcpy2D_v2),
        PROC_ALIAS("cuMemcpy2D", cuMemcpy2D_v2),
        PROC_ENTRY(cuMemcpy2DAsync_v2),
        PROC_ALIAS("cuMemcpy2DAsync", cuMemcpy2DAsync_v2),
        PROC_ENTRY(cuMemcpy2DUnaligned_v2),
        PROC_ALIAS("cuMemcpy2DUnaligned", cuMemcpy2DUnaligned_v2),
        PROC_ENTRY(cuMemcpy3D_v2),
        PROC_ALIAS("cuMemcpy3D", cuMemcpy3D_v2),
        PROC_ENTRY(cuMemcpy3DAsync_v2),
        PROC_ALIAS("cuMemcpy3DAsync", cuMemcpy3DAsync_v2),
        PROC_ENTRY(cuMemsetD8_v2),
        PROC_ALIAS("cuMemsetD8", cuMemsetD8_v2),
        PROC_ENTRY(cuMemsetD8Async),
        PROC_ENTRY(cuMemsetD16_v2),
        PROC_ALIAS("cuMemsetD16", cuMemsetD16_v2),
        PROC_ENTRY(cuMemsetD16Async),
        PROC_ENTRY(cuMemsetD32_v2),
        PROC_ALIAS("cuMemsetD32", cuMemsetD32_v2),
        PROC_ENTRY(cuMemsetD32Async),
        PROC_ENTRY(cuMemsetD2D8_v2),
        PROC_ALIAS("cuMemsetD2D8", cuMemsetD2D8_v2),
        PROC_ENTRY(cuMemsetD2D8Async),
        PROC_ENTRY(cuMemsetD2D16_v2),
        PROC_ENTRY(cuMemsetD2D16Async),
        PROC_ENTRY(cuMemsetD2D32_v2),
        PROC_ENTRY(cuMemsetD2D32Async),

        /* Modules & Libraries */
        PROC_ENTRY(cuModuleLoad),
        PROC_ENTRY(cuModuleLoadData),
        PROC_ENTRY(cuModuleLoadDataEx),
        PROC_ENTRY(cuModuleLoadFatBinary),
        PROC_ENTRY(cuLinkCreate_v2),
        PROC_ALIAS("cuLinkCreate", cuLinkCreate_v2),
        PROC_ENTRY(cuLinkAddData_v2),
        PROC_ALIAS("cuLinkAddData", cuLinkAddData_v2),
        PROC_ENTRY(cuLinkAddFile_v2),
        PROC_ALIAS("cuLinkAddFile", cuLinkAddFile_v2),
        PROC_ENTRY(cuLinkComplete),
        PROC_ENTRY(cuLinkDestroy),
        /* CUDA 12 IPC / GreenCtx / Graph / Graphics / TMA / Batch stubs */
        PROC_ENTRY(cuIpcGetEventHandle),
        PROC_ENTRY(cuIpcOpenEventHandle),
        PROC_ENTRY(cuIpcGetMemHandle),
        PROC_ENTRY(cuIpcOpenMemHandle),
        PROC_ENTRY(cuIpcCloseMemHandle),
        PROC_ENTRY(cuCtxFromGreenCtx),
        PROC_ENTRY(cuDevResourceGenerateDesc),
        PROC_ENTRY(cuGreenCtxCreate),
        PROC_ENTRY(cuGreenCtxDestroy),
        PROC_ENTRY(cuGreenCtxStreamCreate),
        PROC_ENTRY(cuGraphChildGraphNodeGetGraph),
        PROC_ENTRY(cuGraphDestroyNode),
        PROC_ENTRY(cuGraphInstantiateWithParams),
        PROC_ENTRY(cuGraphNodeFindInClone),
        PROC_ENTRY(cuGraphNodeGetParams),
        PROC_ENTRY(cuGraphNodeSetParams),
        PROC_ENTRY(cuGraphReleaseUserObject),
        PROC_ENTRY(cuGraphRetainUserObject),
        PROC_ENTRY(cuGraphicsSubResourceGetMappedArray),
        PROC_ENTRY(cuGraphicsUnmapResources),
        PROC_ENTRY(cuGraphicsUnregisterResource),
        PROC_ENTRY(cuMemExportToShareableHandle),
        PROC_ENTRY(cuMemImportFromShareableHandle),
        PROC_ENTRY(cuMemPoolImportFromShareableHandle),
        PROC_ENTRY(cuMemPoolImportPointer),
        PROC_ENTRY(cuMemPrefetchBatchAsync),
        PROC_ENTRY(cuMemcpyBatchAsync),
        PROC_ENTRY(cuStreamBatchMemOp),
        PROC_ENTRY(cuTensorMapEncodeTiled),
        PROC_ENTRY(cuUserObjectCreate),
        PROC_ENTRY(cuUserObjectRelease),
        PROC_ENTRY(cuModuleUnload),
        PROC_ENTRY(cuModuleGetFunction),
        PROC_ENTRY(cuModuleGetGlobal_v2),
        PROC_ALIAS("cuModuleGetGlobal", cuModuleGetGlobal_v2),
        PROC_ENTRY(cuModuleGetTexRef),
        PROC_ENTRY(cuModuleGetSurfRef),
        PROC_ENTRY(cuModuleGetFunctionCount),
        PROC_ENTRY(cuLibraryLoadData),
        PROC_ENTRY(cuLibraryLoadFromFile),
        PROC_ENTRY(cuLibraryUnload),
        PROC_ENTRY(cuLibraryGetKernel),
        PROC_ENTRY(cuLibraryGetModule),
        PROC_ENTRY(cuLibraryGetGlobal),
        PROC_ENTRY(cuKernelGetFunction),
        PROC_ENTRY(cuKernelGetAttribute),
        PROC_ENTRY(cuKernelSetAttribute),

        /* Functions & Launch */
        PROC_ENTRY(cuFuncGetAttribute),
        PROC_ENTRY(cuFuncSetAttribute),
        PROC_ENTRY(cuFuncSetCacheConfig),
        PROC_ENTRY(cuFuncSetSharedMemConfig),
        PROC_ENTRY(cuLaunchKernel),
        PROC_ENTRY(cuLaunchKernelEx),
        PROC_ENTRY(cuLaunchCooperativeKernel),
        PROC_ENTRY(cuOccupancyMaxActiveBlocksPerMultiprocessor),
        PROC_ENTRY(cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags),
        PROC_ENTRY(cuOccupancyMaxPotentialBlockSize),
        PROC_ENTRY(cuOccupancyMaxPotentialBlockSizeWithFlags),

        /* Streams, Graphs & Events */
        PROC_ENTRY(cuStreamCreate),
        PROC_ENTRY(cuStreamCreateWithPriority),
        PROC_ENTRY(cuStreamDestroy_v2),
        PROC_ALIAS("cuStreamDestroy", cuStreamDestroy_v2),
        PROC_ENTRY(cuStreamSynchronize),
        PROC_ENTRY(cuStreamQuery),
        PROC_ENTRY(cuStreamWaitEvent),
        PROC_ENTRY(cuStreamGetFlags),
        PROC_ENTRY(cuStreamGetPriority),
        PROC_ENTRY(cuStreamGetCtx),
        PROC_ENTRY(cuStreamAddCallback),
        PROC_ENTRY(cuLaunchHostFunc),
        PROC_ENTRY(cuStreamBeginCapture_v2),
        PROC_ALIAS("cuStreamBeginCapture", cuStreamBeginCapture_v2),
        PROC_ENTRY(cuStreamEndCapture),
        PROC_ENTRY(cuStreamIsCapturing),
        PROC_ENTRY(cuThreadExchangeStreamCaptureMode),
        PROC_ENTRY(cuStreamGetDevice),
        PROC_ENTRY(cuStreamGetId),
        PROC_ENTRY(cuModuleGetLoadingMode),
        PROC_ENTRY(cuFuncGetName),
        PROC_ENTRY(cuKernelGetName),
        PROC_ENTRY(cuFuncGetParamInfo),
        PROC_ENTRY(cuKernelGetParamInfo),
        PROC_ENTRY(cuLibraryGetKernelCount),
        PROC_ENTRY(cuOccupancyAvailableDynamicSMemPerBlock),
        PROC_ENTRY(cuStreamGetCaptureInfo_v2),
        PROC_ENTRY(cuStreamGetCaptureInfo),
        PROC_ENTRY(cuGraphCreate),
        PROC_ENTRY(cuGraphDestroy),
        PROC_ENTRY(cuGraphInstantiate),
        PROC_ENTRY(cuGraphInstantiateWithFlags),
        PROC_ENTRY(cuGraphLaunch),
        PROC_ENTRY(cuGraphExecDestroy),
        PROC_ENTRY(cuGraphExecUpdate_v2),
        PROC_ENTRY(cuGraphExecUpdate),
        PROC_ENTRY(cuGraphGetNodes),
        PROC_ENTRY(cuGraphNodeGetType),
        PROC_ENTRY(cuEventCreate),
        PROC_ENTRY(cuEventDestroy_v2),
        PROC_ALIAS("cuEventDestroy", cuEventDestroy_v2),
        PROC_ENTRY(cuEventRecord),
        PROC_ENTRY(cuEventRecordWithFlags),
        PROC_ENTRY(cuEventQuery),
        PROC_ENTRY(cuEventSynchronize),
        PROC_ENTRY(cuEventElapsedTime),

        /* Arrays, Array Memcpy & Texture/Surface Objects */
        PROC_ENTRY(cuArrayCreate_v2),
        PROC_ALIAS("cuArrayCreate", cuArrayCreate),
        PROC_ENTRY(cuArray3DCreate_v2),
        PROC_ALIAS("cuArray3DCreate", cuArray3DCreate),
        PROC_ENTRY(cuArrayDestroy),
        PROC_ENTRY(cuArrayGetDescriptor_v2),
        PROC_ALIAS("cuArrayGetDescriptor", cuArrayGetDescriptor),
        PROC_ENTRY(cuArray3DGetDescriptor_v2),
        PROC_ALIAS("cuArray3DGetDescriptor", cuArray3DGetDescriptor),
        PROC_ENTRY(cuMipmappedArrayCreate),
        PROC_ENTRY(cuMipmappedArrayGetLevel),
        PROC_ENTRY(cuMipmappedArrayDestroy),
        PROC_ENTRY(cuMemcpyHtoA_v2),
        PROC_ALIAS("cuMemcpyHtoA", cuMemcpyHtoA),
        PROC_ENTRY(cuMemcpyHtoAAsync_v2),
        PROC_ALIAS("cuMemcpyHtoAAsync", cuMemcpyHtoAAsync),
        PROC_ENTRY(cuMemcpyAtoH_v2),
        PROC_ALIAS("cuMemcpyAtoH", cuMemcpyAtoH),
        PROC_ENTRY(cuMemcpyAtoHAsync_v2),
        PROC_ALIAS("cuMemcpyAtoHAsync", cuMemcpyAtoHAsync),
        PROC_ENTRY(cuMemcpyDtoA_v2),
        PROC_ALIAS("cuMemcpyDtoA", cuMemcpyDtoA),
        PROC_ENTRY(cuMemcpyAtoD_v2),
        PROC_ALIAS("cuMemcpyAtoD", cuMemcpyAtoD),
        PROC_ENTRY(cuMemcpyAtoA_v2),
        PROC_ALIAS("cuMemcpyAtoA", cuMemcpyAtoA),
        PROC_ENTRY(cuTexObjectCreate),
        PROC_ENTRY(cuTexObjectDestroy),
        PROC_ENTRY(cuTexObjectGetResourceDesc),
        PROC_ENTRY(cuTexObjectGetTextureDesc),
        PROC_ENTRY(cuTexObjectGetResourceViewDesc),
        PROC_ENTRY(cuSurfObjectCreate),
        PROC_ENTRY(cuSurfObjectDestroy),
        PROC_ENTRY(cuSurfObjectGetResourceDesc),

        /* Profiler, ExportTable & ProcAddress */
        PROC_ENTRY(cuProfilerStart),
        PROC_ENTRY(cuProfilerStop),
        PROC_ENTRY(cuGetExportTable),
        PROC_ENTRY(cuGetProcAddress),
        PROC_ENTRY(cuGetProcAddress_v2),
    };

    static const std::unordered_map<std::string, void*> kMap = [] {
        std::unordered_map<std::string, void*> m;
        m.reserve(sizeof(kTable) / sizeof(kTable[0]) * 2);
        for (const auto& e : kTable) m.emplace(e.name, e.fn);
        return m;
    }();

    auto it = kMap.find(symbol);
    return (it != kMap.end()) ? it->second : nullptr;
}

} /* anonymous namespace */
