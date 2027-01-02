#include <windows.h>
#include <pdh.h>
#include <pdhmsg.h>
#ifndef A770_CORE_EXPORTS
#define A770_CORE_EXPORTS
#endif

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wignored-attributes"
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#pragma clang diagnostic ignored "-Wmicrosoft-cast"
#endif

#include <level_zero/ze_api.h>
#include <level_zero/zes_api.h>
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>

#if defined(__clang__)
#pragma clang diagnostic pop
#endif

#include "cuda_a770/a770_core_abi.h"
#include "cuda_a770/a770_log.h"
#include "cuda_a770/cuda_types.h"
#include "cuda_a770/trap_state.h"
#include "cuda_a770/bounded_lru.h"
#include "cuda_a770/module_load_retry.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <new>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

constexpr uint32_t kIntelVendorId = 0x8086;
constexpr uint32_t kEventPoolChunkSize = 256;
constexpr size_t kDefaultMinAlign = 256;
constexpr size_t kMaxPow2BucketBytes = 16ULL * 1024ULL * 1024ULL;
constexpr size_t kLargeBucketGranularity = 2ULL * 1024ULL * 1024ULL;
constexpr size_t kDefaultVmmPageSize = 2ULL * 1024ULL * 1024ULL;

inline size_t align_up(size_t value, size_t alignment) {
    if (alignment <= 1) return value;
    size_t rem = value % alignment;
    return rem == 0 ? value : value + (alignment - rem);
}

inline size_t bucket_size_for(size_t bytes) {
    if (bytes == 0) return kDefaultMinAlign;
    if (bytes <= kDefaultMinAlign) return kDefaultMinAlign;
    if (bytes <= kMaxPow2BucketBytes) {
        size_t b = kDefaultMinAlign;
        while (b < bytes) b <<= 1;
        return b;
    }
    return align_up(bytes, kLargeBucketGranularity);
}

inline void copy_cstr(char* dst, size_t dst_size, const char* src) {
    if (!dst || dst_size == 0) return;
    if (!src) {
        dst[0] = '\0';
        return;
    }
    size_t len = std::strlen(src);
    if (len >= dst_size) len = dst_size - 1;
    std::memcpy(dst, src, len);
    dst[len] = '\0';
}

inline bool is_dg2_device_id(uint32_t id) {
    return (id & 0xFF00u) == 0x5600u;
}

inline bool is_bmg_device_id(uint32_t id) {
    return (id & 0xFFF0u) == 0xE200u || (id & 0xFFF0u) == 0xE210u;
}

inline bool is_a770_device_id(uint32_t id) {
    return id == 0x56A0u;
}

inline int ze_to_status(ze_result_t res) {
    switch (res) {
        case ZE_RESULT_SUCCESS: return CUDA_SUCCESS;
        case ZE_RESULT_NOT_READY: return CUDA_ERROR_NOT_READY;
        case ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY:
        case ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY: return CUDA_ERROR_OUT_OF_MEMORY;
        case ZE_RESULT_ERROR_UNINITIALIZED: return CUDA_ERROR_NOT_INITIALIZED;
        case ZE_RESULT_ERROR_INVALID_NULL_HANDLE:
            return CUDA_ERROR_INVALID_HANDLE;
        case ZE_RESULT_ERROR_INVALID_ARGUMENT:
        case ZE_RESULT_ERROR_INVALID_NULL_POINTER:
        case ZE_RESULT_ERROR_INVALID_SIZE:
        case ZE_RESULT_ERROR_INVALID_GROUP_SIZE_DIMENSION:
        case ZE_RESULT_ERROR_INVALID_KERNEL_ARGUMENT_INDEX:
        case ZE_RESULT_ERROR_INVALID_KERNEL_ARGUMENT_SIZE:
        case ZE_RESULT_ERROR_UNSUPPORTED_ALIGNMENT:
        case ZE_RESULT_ERROR_UNSUPPORTED_SIZE: return CUDA_ERROR_INVALID_VALUE;
        case ZE_RESULT_ERROR_UNSUPPORTED_FEATURE:
        case ZE_RESULT_ERROR_UNSUPPORTED_ENUMERATION:
        case ZE_RESULT_ERROR_UNSUPPORTED_VERSION: return CUDA_ERROR_NOT_SUPPORTED;
        case ZE_RESULT_ERROR_MODULE_BUILD_FAILURE:
        case ZE_RESULT_ERROR_INVALID_MODULE_UNLINKED: return CUDA_ERROR_INVALID_IMAGE;
        case ZE_RESULT_ERROR_DEVICE_LOST: return CUDA_ERROR_LAUNCH_FAILED;
        default: return CUDA_ERROR_UNKNOWN;
    }
}

struct DeviceState;

struct EventPoolChunk {
    ze_event_pool_handle_t pool = nullptr;
    uint32_t capacity = 0;
    uint32_t next_index = 0;
};

struct EventSlot {
    ze_event_handle_t ze_ev = nullptr;
    bool timing = false;
    int device_index = 0;
};

struct PoolBlock {
    void* ptr = nullptr;
    size_t alloc_size = 0;
    a770_stream_t last_stream = nullptr;
};

struct AllocRecord {
    void* base_ptr = nullptr;
    size_t size = 0;
    size_t alloc_size = 0;
    a770_mem_kind_t kind = A770_MEM_UNKNOWN;
    int device_index = 0;
    a770_mempool_t pool = nullptr; // non-null if owned by a pool
    bool host_registered = false;
};

struct VmmReservation {
    void* ptr = nullptr;
    size_t size = 0;
    int device_index = 0;
};

struct VmmPhysicalObj {
    ze_context_handle_t ze_ctx = nullptr;
    ze_physical_mem_handle_t ze_phys = nullptr;
    size_t size = 0;
    int device_index = 0;
};

struct SysmanState {
    bool available = false;
    zes_device_handle_t h_dev = nullptr;
    std::vector<zes_temp_handle_t> temps;
    zes_temp_handle_t gpu_temp = nullptr;
    std::vector<zes_pwr_handle_t> powers;
    zes_pwr_handle_t main_power = nullptr;
    std::vector<zes_freq_handle_t> freqs;
    zes_freq_handle_t gpu_freq = nullptr;
    zes_freq_handle_t mem_freq = nullptr;
    std::vector<zes_mem_handle_t> mems;
    std::vector<zes_engine_handle_t> engines;
    zes_engine_handle_t main_engine = nullptr;

    std::mutex mu;
    bool has_prev_energy = false;
    uint64_t prev_energy_uj = 0;
    uint64_t prev_energy_ts_us = 0;
    double last_power_watts = 0.0;
    double cached_power_limit_watts = 0.0;

    bool has_prev_engine = false;
    uint64_t prev_active_time = 0;
    uint64_t prev_engine_ts = 0;
    uint32_t last_gpu_util_pct = 0;
};

struct EventManager {
    std::mutex mu;
    std::vector<EventPoolChunk> non_timing_chunks;
    std::vector<EventPoolChunk> timing_chunks;
    std::vector<EventSlot> free_non_timing;
    std::vector<EventSlot> free_timing;

    bool acquire(ze_context_handle_t ctx, ze_device_handle_t dev, int dev_idx, bool timing, EventSlot& out) {
        std::lock_guard<std::mutex> lk(mu);
        auto& free_list = timing ? free_timing : free_non_timing;
        if (!free_list.empty()) {
            out = free_list.back();
            free_list.pop_back();
            zeEventHostReset(out.ze_ev);
            return true;
        }

        auto& chunks = timing ? timing_chunks : non_timing_chunks;
        if (chunks.empty() || chunks.back().next_index >= chunks.back().capacity) {
            ze_event_pool_desc_t pdesc = {};
            pdesc.stype = ZE_STRUCTURE_TYPE_EVENT_POOL_DESC;
            pdesc.flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE;
            if (timing) pdesc.flags |= ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP;
            pdesc.count = kEventPoolChunkSize;

            ze_event_pool_handle_t pool = nullptr;
            ze_result_t res = zeEventPoolCreate(ctx, &pdesc, 1, &dev, &pool);
            if (res != ZE_RESULT_SUCCESS && timing) {
                // Retry without timestamp flag if driver rejects it
                pdesc.flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE;
                res = zeEventPoolCreate(ctx, &pdesc, 1, &dev, &pool);
            }
            if (res != ZE_RESULT_SUCCESS) {
                A770_WARN("zeEventPoolCreate failed: 0x%x (timing=%d)", (unsigned)res, (int)timing);
                return false;
            }
            EventPoolChunk chunk;
            chunk.pool = pool;
            chunk.capacity = kEventPoolChunkSize;
            chunk.next_index = 0;
            chunks.push_back(chunk);
        }

        EventPoolChunk& cur = chunks.back();
        ze_event_desc_t edesc = {};
        edesc.stype = ZE_STRUCTURE_TYPE_EVENT_DESC;
        edesc.index = cur.next_index++;
        edesc.signal = ZE_EVENT_SCOPE_FLAG_HOST;
        edesc.wait = ZE_EVENT_SCOPE_FLAG_HOST;

        ze_event_handle_t ev = nullptr;
        ze_result_t res = zeEventCreate(cur.pool, &edesc, &ev);
        if (res != ZE_RESULT_SUCCESS) {
            A770_WARN("zeEventCreate failed: 0x%x", (unsigned)res);
            return false;
        }
        out.ze_ev = ev;
        out.timing = timing;
        out.device_index = dev_idx;
        return true;
    }

    void release(const EventSlot& slot) {
        if (!slot.ze_ev) return;
        std::lock_guard<std::mutex> lk(mu);
        if (slot.timing) {
            free_timing.push_back(slot);
        } else {
            free_non_timing.push_back(slot);
        }
    }

    void destroy_all() {
        std::lock_guard<std::mutex> lk(mu);
        for (auto& s : free_non_timing) {
            if (s.ze_ev) zeEventDestroy(s.ze_ev);
        }
        for (auto& s : free_timing) {
            if (s.ze_ev) zeEventDestroy(s.ze_ev);
        }
        free_non_timing.clear();
        free_timing.clear();
        for (auto& c : non_timing_chunks) {
            if (c.pool) zeEventPoolDestroy(c.pool);
        }
        for (auto& c : timing_chunks) {
            if (c.pool) zeEventPoolDestroy(c.pool);
        }
        non_timing_chunks.clear();
        timing_chunks.clear();
    }
};

} // namespace

/* =========================================================================
 * Opaque handle definitions
 * ========================================================================= */

struct a770_stream_s {
    static constexpr int kRingSlots = 8;
    static constexpr int kBridgeEvents = 16;
    static constexpr size_t kStageBufBytes = 512 * 1024;

    int device_index = 0;
    unsigned int flags = 0;
    int priority = 0;
    bool is_default = false;
    bool in_order = false;
    ze_context_handle_t ze_ctx = nullptr;
    ze_device_handle_t ze_dev = nullptr;
    ze_command_list_handle_t cmdlist = nullptr;
    std::mutex sycl_mu;
    std::unique_ptr<sycl::queue> sycl_q;

    /* Ring-batched IN_ORDER command list engine (amortizes WDDM D3DKMTSubmitCommand overhead ~20x) */
    bool use_batch_ring = false;
    uint32_t batch_limit = 64;
    std::mutex ring_mu;
    ze_command_queue_handle_t cmdq = nullptr;
    ze_command_list_handle_t ring_cl[kRingSlots]{};
    ze_fence_handle_t ring_fence[kRingSlots]{};
    bool ring_in_flight[kRingSlots]{};
    int cur_slot = 0;
    uint32_t pending_cmds = 0;
    uint32_t in_flight_count = 0;
    std::atomic<bool> has_unflushed_or_inflight{false};

    /* Pinned host USM staging ring for zero-stall unpinned H2D <= 64 KB copies */
    uint8_t* stage_host_buf = nullptr;
    size_t stage_offset = 0;

    /* Handshake flag between ring cmdq and SYCL immediate cmdlist (avoids WDDM cross-queue semaphore deadlock) */
    std::atomic<bool> sycl_dirty{false};

    void update_active_flag_locked() {
        has_unflushed_or_inflight.store(
            pending_cmds > 0 || in_flight_count > 0 || sycl_dirty.load(std::memory_order_relaxed),
            std::memory_order_release);
    }

    void reap_completed_slots_locked() {
        if (!use_batch_ring || in_flight_count == 0) return;
        for (int r = 0; r < kRingSlots; ++r) {
            if (ring_in_flight[r] && zeFenceQueryStatus(ring_fence[r]) == ZE_RESULT_SUCCESS) {
                zeCommandListReset(ring_cl[r]);
                ring_in_flight[r] = false;
                if (in_flight_count > 0) --in_flight_count;
            }
        }
        if (in_flight_count == 0 && pending_cmds == 0) {
            stage_offset = 0;
        }
        update_active_flag_locked();
    }

    ze_result_t reclaim_ring_slot_locked(int r) {
        if (!ring_in_flight[r]) return ZE_RESULT_SUCCESS;
        ze_result_t res = zeFenceHostSynchronize(ring_fence[r], UINT64_MAX);
        if (res != ZE_RESULT_SUCCESS) return res;
        res = zeCommandListReset(ring_cl[r]);
        if (res != ZE_RESULT_SUCCESS) return res;
        ring_in_flight[r] = false;
        if (in_flight_count > 0) --in_flight_count;
        if (in_flight_count == 0) update_active_flag_locked();
        return ZE_RESULT_SUCCESS;
    }

    ze_result_t flush_ring_locked() {
        if (!use_batch_ring || pending_cmds == 0) return ZE_RESULT_SUCCESS;
        ze_command_list_handle_t cl = ring_cl[cur_slot];
        ze_result_t r = zeCommandListClose(cl);
        if (r != ZE_RESULT_SUCCESS) return r;
        zeFenceReset(ring_fence[cur_slot]);
        r = zeCommandQueueExecuteCommandLists(cmdq, 1, &cl, ring_fence[cur_slot]);
        if (r != ZE_RESULT_SUCCESS) {
            zeCommandListReset(cl);
            pending_cmds = 0;
            update_active_flag_locked();
            return r;
        }
        if (!ring_in_flight[cur_slot]) {
            ring_in_flight[cur_slot] = true;
            ++in_flight_count;
        }
        pending_cmds = 0;
        cur_slot = (cur_slot + 1) % kRingSlots;
        r = reclaim_ring_slot_locked(cur_slot);
        update_active_flag_locked();
        return r;
    }

    void drain_sycl_before_ring() {
        if (!use_batch_ring || !sycl_dirty.load(std::memory_order_acquire)) return;
        {
            std::lock_guard<std::mutex> slk(sycl_mu);
            if (sycl_q) {
                try { sycl_q->wait(); } catch (...) {}
            }
        }
        if (cmdlist) {
            zeCommandListHostSynchronize(cmdlist, UINT64_MAX);
        }
        std::lock_guard<std::mutex> lk(ring_mu);
        sycl_dirty.store(false, std::memory_order_release);
        update_active_flag_locked();
    }

    ze_result_t prepare_append_locked(ze_command_list_handle_t& cl) {
        if (!use_batch_ring) {
            cl = cmdlist;
            return ZE_RESULT_SUCCESS;
        }
        if (sycl_dirty.load(std::memory_order_relaxed)) {
            if (cmdlist) {
                zeCommandListHostSynchronize(cmdlist, UINT64_MAX);
            }
            sycl_dirty.store(false, std::memory_order_release);
            update_active_flag_locked();
        }
        // Graph replay advances cur_slot without waiting on the next slot.
        ze_result_t res = reclaim_ring_slot_locked(cur_slot);
        if (res != ZE_RESULT_SUCCESS) return res;
        cl = ring_cl[cur_slot];
        return ZE_RESULT_SUCCESS;
    }

    void note_appended_locked(bool force_flush = false) {
        if (!use_batch_ring) return;
        ++pending_cmds;
        if (force_flush || pending_cmds >= batch_limit) {
            flush_ring_locked();
        } else {
            has_unflushed_or_inflight.store(true, std::memory_order_release);
        }
    }

    void prepare_for_external_cmdlist() {
        std::lock_guard<std::mutex> lk(ring_mu);
        if (use_batch_ring) {
            flush_ring_locked();
            if (in_flight_count > 0 && cmdq) {
                zeCommandQueueSynchronize(cmdq, UINT64_MAX);
                for (int r = 0; r < kRingSlots; ++r) {
                    if (ring_in_flight[r]) {
                        zeCommandListReset(ring_cl[r]);
                        ring_in_flight[r] = false;
                    }
                }
                in_flight_count = 0;
            }
            stage_offset = 0;
            sycl_dirty.store(true, std::memory_order_release);
            update_active_flag_locked();
        }
    }

    ze_result_t sync_full() {
        ze_result_t qres = ZE_RESULT_SUCCESS;
        bool sync_imm = true;
        {
            std::lock_guard<std::mutex> lk(ring_mu);
            if (use_batch_ring) {
                ze_result_t fr = flush_ring_locked();
                if (fr != ZE_RESULT_SUCCESS) qres = fr;
                if (in_flight_count > 0 && cmdq) {
                    ze_result_t sr = zeCommandQueueSynchronize(cmdq, UINT64_MAX);
                    if (qres == ZE_RESULT_SUCCESS) qres = sr;
                    for (int r = 0; r < kRingSlots; ++r) {
                        if (ring_in_flight[r]) {
                            zeCommandListReset(ring_cl[r]);
                            ring_in_flight[r] = false;
                        }
                    }
                    in_flight_count = 0;
                }
                stage_offset = 0;
                sync_imm = sycl_dirty.load(std::memory_order_relaxed) || (sycl_q != nullptr);
                sycl_dirty.store(false, std::memory_order_release);
                update_active_flag_locked();
            }
        }
        if (sync_imm) {
            {
                std::lock_guard<std::mutex> slk(sycl_mu);
                if (sycl_q) {
                    try { sycl_q->wait(); } catch (...) {}
                }
            }
            if (cmdlist) {
                ze_result_t cr = zeCommandListHostSynchronize(cmdlist, UINT64_MAX);
                if (qres == ZE_RESULT_SUCCESS) qres = cr;
            }
        }
        return qres;
    }

    int query_status_nonblocking() {
        bool check_imm = true;
        {
            std::lock_guard<std::mutex> lk(ring_mu);
            if (use_batch_ring) {
                if (pending_cmds > 0) {
                    if (flush_ring_locked() != ZE_RESULT_SUCCESS) return -1;
                }
                for (int r = 0; r < kRingSlots; ++r) {
                    if (ring_in_flight[r]) {
                        ze_result_t fr = zeFenceQueryStatus(ring_fence[r]);
                        if (fr == ZE_RESULT_SUCCESS) {
                            zeCommandListReset(ring_cl[r]);
                            ring_in_flight[r] = false;
                            if (in_flight_count > 0) --in_flight_count;
                        } else if (fr == ZE_RESULT_NOT_READY) {
                            update_active_flag_locked();
                            return 1;
                        } else {
                            return -1;
                        }
                    }
                }
                if (in_flight_count == 0) stage_offset = 0;
                check_imm = sycl_dirty.load(std::memory_order_relaxed) || (sycl_q != nullptr);
                update_active_flag_locked();
            }
        }
        if (check_imm && cmdlist) {
            ze_result_t res = zeCommandListHostSynchronize(cmdlist, 0);
            if (res == ZE_RESULT_NOT_READY) return 1;
            if (res != ZE_RESULT_SUCCESS) return -1;
            if (use_batch_ring) {
                std::lock_guard<std::mutex> lk(ring_mu);
                sycl_dirty.store(false, std::memory_order_release);
                update_active_flag_locked();
            }
        }
        return 0;
    }
};

struct EventGenState {
    EventSlot sig_slot{};
    std::vector<EventSlot> tracks;
    uint32_t refs = 0;
    DeviceState* dev = nullptr;
};

struct a770_event_s {
    EventSlot slot; /* legacy mirror of current published slot, kept in sync for debug */
    DeviceState* dev = nullptr;
    unsigned int flags = 0;
    bool timing = false;
    std::atomic<a770_stream_t> last_stream{nullptr};
    std::list<EventGenState> gens;
    std::list<EventGenState>::iterator cur_it;
    bool has_cur = false;
};

struct a770_module_s {
    std::atomic<uint32_t> refs{1};
    int device_index = 0;
    ze_module_handle_t ze_mod = nullptr;
    std::atomic<bool> has_indirect_globals{false};
    std::atomic<bool> has_trap_slot{false};
};

struct a770_kernel_s {
    static constexpr uint32_t kMaxCachedArgs = 32;
    static constexpr size_t kMaxCachedArgBytes = 32;

    struct CachedArgSlot {
        size_t size = 0;
        bool valid = false;
        bool was_null = false;
        alignas(8) uint8_t bytes[kMaxCachedArgBytes]{};
    };

    std::atomic<uint32_t> refs{1};
    int device_index = 0;
    a770_module_t mod = nullptr;
    ze_kernel_handle_t ze_kernel = nullptr;
    char name[256]{};
    std::mutex launch_mu;
    uint32_t last_bx = 0;
    uint32_t last_by = 0;
    uint32_t last_bz = 0;
    bool group_size_set = false;
    uint32_t indirect_flags_applied = 0;
    uint32_t cached_local_mem_bytes = 0;
    uint64_t arg_cache_epoch = 0;
    CachedArgSlot arg_cache[kMaxCachedArgs]{};
    bool dyn_smem_set = false;
    uint32_t last_dyn_smem_index = 0;
    uint32_t last_dyn_smem_bytes = 0;
};

struct a770_graph_exec_s {
    static constexpr int kSlots = 8;

    int device_index = 0;
    ze_command_list_handle_t cl[kSlots]{};
    ze_event_pool_handle_t ev_pool = nullptr;
    ze_event_handle_t ev[kSlots]{};
    bool ev_armed[kSlots]{};
    int next_slot = 0;
    std::mutex mu;
    std::vector<a770_kernel_t> retained_kernels;
    std::vector<uint32_t> fill_patterns;
};

struct a770_mempool_s {
    int device_index = 0;
    bool is_default = false;
    std::mutex mu;
    std::unordered_map<size_t, std::vector<PoolBlock>> free_buckets;
    size_t total_cached_bytes = 0;
};

namespace {

static void module_retain(a770_module_t mod) {
    mod->refs.fetch_add(1, std::memory_order_relaxed);
}

static void module_release(a770_module_t mod) {
    if (!mod || mod->refs.fetch_sub(1, std::memory_order_acq_rel) != 1) return;
    if (mod->ze_mod) zeModuleDestroy(mod->ze_mod);
    delete mod;
}

static void kernel_retain(a770_kernel_t kernel) {
    kernel->refs.fetch_add(1, std::memory_order_relaxed);
}

static void kernel_release(a770_kernel_t kernel) {
    if (!kernel || kernel->refs.fetch_sub(1, std::memory_order_acq_rel) != 1) return;
    if (kernel->ze_kernel) zeKernelDestroy(kernel->ze_kernel);
    a770_module_t mod = kernel->mod;
    delete kernel;
    module_release(mod);
}

struct DeviceState;

struct LowVaSlab {
    void* base = nullptr;
    size_t size = 0;
    ze_physical_mem_handle_t phys = nullptr;
    int device_index = 0;
    std::map<uintptr_t, size_t> free_blocks; // offset (from slab base) -> length
};

struct LowVaChunk {
    uintptr_t slab_key = 0;
    size_t offset = 0;
    size_t size = 0;
};

extern "C" {
bool low_va_device_alloc(DeviceState* dev, size_t bytes, void** out_ptr);
bool low_va_free_chunk(DeviceState* dev, void* base_ptr);
bool low_va_is_tracked(DeviceState* dev, void* base_ptr);
void low_va_reset_device(DeviceState* dev);
}

struct DeviceState {
    int index = 0;
    ze_driver_handle_t ze_driver = nullptr;
    ze_device_handle_t ze_device = nullptr;
    ze_context_handle_t ze_ctx = nullptr;
    uint32_t compute_ordinal = 0;
    uint32_t max_cmdq_priority = 0;
    double tick_to_ns = 1.0;
    uint64_t timestamp_mask = ~0ULL;
    size_t vmm_page_size = kDefaultVmmPageSize;

    std::mutex low_va_mu;
    std::map<uintptr_t, LowVaSlab> low_va_slabs;
    std::unordered_map<uintptr_t, LowVaChunk> low_va_chunks;
    uint64_t low_va_hint_cursor = 0x10000000000ULL;

    a770_device_info_t info = {};
    SysmanState sysman;
    EventManager events;

    std::mutex mem_mod_mu;
    bool mem_mod_init = false;
    std::vector<zes_mem_handle_t> mem_mod_handles;

    std::mutex sycl_mu;
    std::unique_ptr<sycl::device> sycl_dev;
    std::unique_ptr<sycl::context> sycl_ctx;

    a770_stream_s* default_stream = nullptr;
    a770_mempool_s* default_pool = nullptr;

    std::atomic<uint64_t> tracked_device_bytes{0};
    std::atomic<uint64_t> live_device_usm_count{0};
    std::atomic<uint64_t> live_host_usm_count{0};
    std::atomic<uint64_t> live_shared_usm_count{0};
    std::mutex streams_mu;
    std::vector<a770_stream_s*> owned_streams;
    std::mutex pools_mu;
    std::vector<a770_mempool_s*> owned_pools;

    std::mutex trap_mu;
    a770::TrapStateCore trap_core{710, false};
    void* trap_usm = nullptr;
    ze_command_queue_handle_t trap_cq = nullptr;
    ze_command_list_handle_t trap_cl = nullptr;

    std::unique_ptr<sycl::device>& ensure_sycl_device_locked() {
        if (!sycl_dev) {
            sycl_dev = std::make_unique<sycl::device>(
                sycl::make_device<sycl::backend::ext_oneapi_level_zero>(ze_device));
        }
        return sycl_dev;
    }

    sycl::context* ensure_sycl_context() {
        std::lock_guard<std::mutex> lk(sycl_mu);
        if (!sycl_ctx) {
            auto& sdev = ensure_sycl_device_locked();
            sycl_ctx = std::make_unique<sycl::context>(
                sycl::make_context<sycl::backend::ext_oneapi_level_zero>(
                    {ze_ctx, {*sdev}, sycl::ext::oneapi::level_zero::ownership::keep}));
        }
        return sycl_ctx.get();
    }

    sycl::device* ensure_sycl_device() {
        std::lock_guard<std::mutex> lk(sycl_mu);
        return ensure_sycl_device_locked().get();
    }
};

thread_local int tl_current_device = 0;

struct Runtime {
    std::once_flag init_once;
    int init_result = CUDA_ERROR_NOT_INITIALIZED;
    std::atomic<bool> initialized{false};
    std::atomic<bool> tearing_down{false};

    std::vector<std::unique_ptr<DeviceState>> devices;

    std::shared_mutex alloc_mu;
    std::map<uintptr_t, AllocRecord> allocs;

    std::mutex vmm_mu;
    std::unordered_map<uintptr_t, VmmReservation> vmm_reservations;
    std::unordered_map<uint64_t, VmmPhysicalObj> vmm_handles;
    uint64_t next_vmm_handle = 1;

    static Runtime& instance() {
        static Runtime rt;
        return rt;
    }

    ~Runtime() {
        shutdown();
    }

    int ensure_init() {
        std::call_once(init_once, [this]() {
            init_result = do_init();
            if (init_result == CUDA_SUCCESS) {
                initialized.store(true, std::memory_order_release);
            }
        });
        return init_result;
    }

    DeviceState* get_device(int idx) {
        if (idx < 0 || static_cast<size_t>(idx) >= devices.size()) return nullptr;
        return devices[static_cast<size_t>(idx)].get();
    }

    int valid_device_index(int idx) const {
        if (devices.empty()) return -1;
        if (idx < 0 || static_cast<size_t>(idx) >= devices.size()) return -1;
        return idx;
    }

    int current_device_index() const {
        if (devices.empty()) return -1;
        if (tl_current_device >= 0 && static_cast<size_t>(tl_current_device) < devices.size()) {
            return tl_current_device;
        }
        return 0;
    }

    void init_sysman_for_devices() {
        ze_result_t sres = zesInit(0);
        if (sres != ZE_RESULT_SUCCESS) {
            A770_TRACE("zesInit returned 0x%x (Sysman telemetry unavailable)", (unsigned)sres);
            return;
        }
        uint32_t drv_count = 0;
        if (zesDriverGet(&drv_count, nullptr) != ZE_RESULT_SUCCESS || drv_count == 0) {
            return;
        }
        std::vector<zes_driver_handle_t> sdrivers(drv_count);
        if (zesDriverGet(&drv_count, sdrivers.data()) != ZE_RESULT_SUCCESS) {
            return;
        }

        struct ZesCand {
            zes_device_handle_t handle;
            zes_device_properties_t props;
        };
        std::vector<ZesCand> cands;
        for (auto sd : sdrivers) {
            uint32_t dcnt = 0;
            if (zesDeviceGet(sd, &dcnt, nullptr) != ZE_RESULT_SUCCESS || dcnt == 0) continue;
            std::vector<zes_device_handle_t> sdevs(dcnt);
            if (zesDeviceGet(sd, &dcnt, sdevs.data()) != ZE_RESULT_SUCCESS) continue;
            for (auto h : sdevs) {
                ZesCand c{};
                c.handle = h;
                c.props.stype = ZES_STRUCTURE_TYPE_DEVICE_PROPERTIES;
                if (zesDeviceGetProperties(h, &c.props) == ZE_RESULT_SUCCESS) {
                    cands.push_back(c);
                }
            }
        }

        for (auto& dev_ptr : devices) {
            DeviceState& d = *dev_ptr;
            zes_device_handle_t matched = nullptr;
            for (const auto& c : cands) {
                if (std::memcmp(c.props.core.uuid.id, d.info.uuid, 16) == 0) {
                    matched = c.handle;
                    break;
                }
            }
            if (!matched) {
                for (const auto& c : cands) {
                    if (c.props.core.vendorId == d.info.vendor_id &&
                        c.props.core.deviceId == d.info.device_id) {
                        matched = c.handle;
                        break;
                    }
                }
            }
            if (!matched) continue;

            SysmanState& sm = d.sysman;
            sm.available = true;
            sm.h_dev = matched;

            // Temperature sensors
            uint32_t cnt = 0;
            if (zesDeviceEnumTemperatureSensors(matched, &cnt, nullptr) == ZE_RESULT_SUCCESS && cnt > 0) {
                sm.temps.resize(cnt);
                if (zesDeviceEnumTemperatureSensors(matched, &cnt, sm.temps.data()) == ZE_RESULT_SUCCESS) {
                    sm.temps.resize(cnt);
                    for (auto th : sm.temps) {
                        zes_temp_properties_t tp = {};
                        tp.stype = ZES_STRUCTURE_TYPE_TEMP_PROPERTIES;
                        if (zesTemperatureGetProperties(th, &tp) == ZE_RESULT_SUCCESS) {
                            if (tp.type == ZES_TEMP_SENSORS_GPU) {
                                sm.gpu_temp = th;
                                break;
                            }
                        }
                    }
                    if (!sm.gpu_temp && !sm.temps.empty()) sm.gpu_temp = sm.temps[0];
                } else {
                    sm.temps.clear();
                }
            }

            // Power domains
            cnt = 0;
            if (zesDeviceEnumPowerDomains(matched, &cnt, nullptr) == ZE_RESULT_SUCCESS && cnt > 0) {
                sm.powers.resize(cnt);
                if (zesDeviceEnumPowerDomains(matched, &cnt, sm.powers.data()) == ZE_RESULT_SUCCESS) {
                    sm.powers.resize(cnt);
                    sm.main_power = sm.powers[0];
                    // Prime energy counter & limit
                    zes_power_energy_counter_t ec = {};
                    if (zesPowerGetEnergyCounter(sm.main_power, &ec) == ZE_RESULT_SUCCESS) {
                        sm.has_prev_energy = true;
                        sm.prev_energy_uj = ec.energy;
                        sm.prev_energy_ts_us = ec.timestamp;
                    }
                    uint32_t lcnt = 0;
                    if (zesPowerGetLimitsExt(sm.main_power, &lcnt, nullptr) == ZE_RESULT_SUCCESS && lcnt > 0) {
                        std::vector<zes_power_limit_ext_desc_t> lims(lcnt);
                        for (auto& l : lims) l.stype = ZES_STRUCTURE_TYPE_POWER_LIMIT_EXT_DESC;
                        if (zesPowerGetLimitsExt(sm.main_power, &lcnt, lims.data()) == ZE_RESULT_SUCCESS) {
                            for (uint32_t i = 0; i < lcnt; ++i) {
                                if (lims[i].level == ZES_POWER_LEVEL_SUSTAINED &&
                                    lims[i].limitUnit == ZES_LIMIT_UNIT_POWER &&
                                    lims[i].limit > 0) {
                                    sm.cached_power_limit_watts = static_cast<double>(lims[i].limit) / 1000.0;
                                    break;
                                }
                            }
                        }
                    }
                    if (sm.cached_power_limit_watts <= 0.0) {
                        zes_power_sustained_limit_t sus = {};
                        zes_power_burst_limit_t burst = {};
                        zes_power_peak_limit_t peak = {};
                        if (zesPowerGetLimits(sm.main_power, &sus, &burst, &peak) == ZE_RESULT_SUCCESS &&
                            sus.power > 0) {
                            sm.cached_power_limit_watts = static_cast<double>(sus.power) / 1000.0;
                        }
                    }
                } else {
                    sm.powers.clear();
                }
            }

            // Frequency domains
            cnt = 0;
            if (zesDeviceEnumFrequencyDomains(matched, &cnt, nullptr) == ZE_RESULT_SUCCESS && cnt > 0) {
                sm.freqs.resize(cnt);
                if (zesDeviceEnumFrequencyDomains(matched, &cnt, sm.freqs.data()) == ZE_RESULT_SUCCESS) {
                    sm.freqs.resize(cnt);
                    for (auto fh : sm.freqs) {
                        zes_freq_properties_t fp = {};
                        fp.stype = ZES_STRUCTURE_TYPE_FREQ_PROPERTIES;
                        if (zesFrequencyGetProperties(fh, &fp) == ZE_RESULT_SUCCESS) {
                            if (fp.type == ZES_FREQ_DOMAIN_GPU && !sm.gpu_freq) sm.gpu_freq = fh;
                            if (fp.type == ZES_FREQ_DOMAIN_MEMORY && !sm.mem_freq) sm.mem_freq = fh;
                        }
                    }
                } else {
                    sm.freqs.clear();
                }
            }

            // Memory modules
            cnt = 0;
            if (zesDeviceEnumMemoryModules(matched, &cnt, nullptr) == ZE_RESULT_SUCCESS && cnt > 0) {
                sm.mems.resize(cnt);
                if (zesDeviceEnumMemoryModules(matched, &cnt, sm.mems.data()) == ZE_RESULT_SUCCESS) {
                    sm.mems.resize(cnt);
                } else {
                    sm.mems.clear();
                }
            }

            // Engine groups
            cnt = 0;
            if (zesDeviceEnumEngineGroups(matched, &cnt, nullptr) == ZE_RESULT_SUCCESS && cnt > 0) {
                sm.engines.resize(cnt);
                if (zesDeviceEnumEngineGroups(matched, &cnt, sm.engines.data()) == ZE_RESULT_SUCCESS) {
                    sm.engines.resize(cnt);
                    zes_engine_handle_t compute_all = nullptr;
                    for (auto eh : sm.engines) {
                        zes_engine_properties_t ep = {};
                        ep.stype = ZES_STRUCTURE_TYPE_ENGINE_PROPERTIES;
                        if (zesEngineGetProperties(eh, &ep) == ZE_RESULT_SUCCESS) {
                            if (ep.type == ZES_ENGINE_GROUP_ALL) {
                                sm.main_engine = eh;
                                break;
                            }
                            if (ep.type == ZES_ENGINE_GROUP_COMPUTE_ALL && !compute_all) {
                                compute_all = eh;
                            }
                        }
                    }
                    if (!sm.main_engine) sm.main_engine = compute_all;
                    if (!sm.main_engine && !sm.engines.empty()) sm.main_engine = sm.engines[0];
                    if (sm.main_engine) {
                        zes_engine_stats_t es = {};
                        if (zesEngineGetActivity(sm.main_engine, &es) == ZE_RESULT_SUCCESS) {
                            sm.has_prev_engine = true;
                            sm.prev_active_time = es.activeTime;
                            sm.prev_engine_ts = es.timestamp;
                        }
                    }
                } else {
                    sm.engines.clear();
                }
            }
        }
    }

    int do_init() {
        ze_result_t res = zeInit(ZE_INIT_FLAG_GPU_ONLY);
        if (res != ZE_RESULT_SUCCESS) {
            A770_WARN("zeInit(ZE_INIT_FLAG_GPU_ONLY) failed: 0x%x", (unsigned)res);
            return CUDA_ERROR_NO_DEVICE;
        }

        uint32_t driver_count = 0;
        res = zeDriverGet(&driver_count, nullptr);
        if (res != ZE_RESULT_SUCCESS || driver_count == 0) {
            A770_WARN("No Level Zero GPU drivers found (res=0x%x count=%u)", (unsigned)res, driver_count);
            return CUDA_ERROR_NO_DEVICE;
        }

        std::vector<ze_driver_handle_t> drivers(driver_count);
        res = zeDriverGet(&driver_count, drivers.data());
        if (res != ZE_RESULT_SUCCESS) {
            return ze_to_status(res);
        }

        struct Candidate {
            ze_driver_handle_t driver;
            ze_device_handle_t device;
            ze_device_properties_t props;
            uint32_t driver_version;
            int rank;
        };
        std::vector<Candidate> candidates;

        for (auto drv : drivers) {
            ze_driver_properties_t dprops = {};
            dprops.stype = ZE_STRUCTURE_TYPE_DRIVER_PROPERTIES;
            uint32_t drv_ver = 0;
            if (zeDriverGetProperties(drv, &dprops) == ZE_RESULT_SUCCESS) {
                drv_ver = dprops.driverVersion;
            }

            uint32_t dev_count = 0;
            if (zeDeviceGet(drv, &dev_count, nullptr) != ZE_RESULT_SUCCESS || dev_count == 0) continue;
            std::vector<ze_device_handle_t> devs(dev_count);
            if (zeDeviceGet(drv, &dev_count, devs.data()) != ZE_RESULT_SUCCESS) continue;

            for (auto dev : devs) {
                ze_device_properties_t props = {};
                props.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
                if (zeDeviceGetProperties(dev, &props) != ZE_RESULT_SUCCESS) continue;
                if (props.type != ZE_DEVICE_TYPE_GPU) continue;
                if (props.vendorId != kIntelVendorId) continue;

                bool is_integrated = (props.flags & ZE_DEVICE_PROPERTY_FLAG_INTEGRATED) != 0;
                if (is_integrated) continue; // Prefer/enumerate Intel discrete GPUs

                int rank = 3;
                if (is_a770_device_id(props.deviceId)) rank = 0;
                else if (is_dg2_device_id(props.deviceId)) rank = 1;
                else if (is_bmg_device_id(props.deviceId)) rank = 2;

                candidates.push_back({drv, dev, props, drv_ver, rank});
            }
        }

        if (candidates.empty()) {
            A770_WARN("No discrete Intel GPU devices found via Level Zero");
            return CUDA_ERROR_NO_DEVICE;
        }

        std::stable_sort(candidates.begin(), candidates.end(),
                         [](const Candidate& a, const Candidate& b) { return a.rank < b.rank; });

        const char* spoof_env = a770::env_str("CUDA_A770_SPOOF_NAME", nullptr);

        for (size_t i = 0; i < candidates.size(); ++i) {
            const auto& c = candidates[i];
            auto st = std::make_unique<DeviceState>();
            st->index = static_cast<int>(i);
            st->ze_driver = c.driver;
            st->ze_device = c.device;

            ze_context_desc_t cdesc = {};
            cdesc.stype = ZE_STRUCTURE_TYPE_CONTEXT_DESC;
            res = zeContextCreate(c.driver, &cdesc, &st->ze_ctx);
            if (res != ZE_RESULT_SUCCESS) {
                A770_WARN("zeContextCreate failed for device %zu: 0x%x", i, (unsigned)res);
                continue;
            }

            // Fill device info
            a770_device_info_t& info = st->info;
            copy_cstr(info.name, sizeof(info.name), c.props.name);
            if (spoof_env && spoof_env[0] != '\0') {
                copy_cstr(info.spoof_name, sizeof(info.spoof_name), spoof_env);
            } else {
                copy_cstr(info.spoof_name, sizeof(info.spoof_name), c.props.name);
            }
            std::memcpy(info.uuid, c.props.uuid.id, 16);
            info.vendor_id = c.props.vendorId;
            info.device_id = c.props.deviceId;
            info.max_mem_alloc_size = c.props.maxMemAllocSize;
            info.num_slices = c.props.numSlices;
            info.num_subslices_per_slice = c.props.numSubslicesPerSlice;
            info.num_eus_per_subslice = c.props.numEUsPerSubslice;
            info.total_eus = c.props.numSlices * c.props.numSubslicesPerSlice * c.props.numEUsPerSubslice;
            info.xe_cores = c.props.numSlices * c.props.numSubslicesPerSlice;
            if (info.xe_cores == 0 && info.total_eus > 0) info.xe_cores = info.total_eus / 16;
            info.core_clock_mhz = c.props.coreClockRate;
            info.driver_version = c.driver_version;
            info.timestamp_valid_bits = c.props.kernelTimestampValidBits
                ? c.props.kernelTimestampValidBits
                : c.props.timestampValidBits;
            if (info.timestamp_valid_bits > 0 && info.timestamp_valid_bits < 64) {
                st->timestamp_mask = (1ULL << info.timestamp_valid_bits) - 1ULL;
            } else {
                st->timestamp_mask = ~0ULL;
            }

            // Timer resolution: prefer 1.2 (Hz) for sub-ns accuracy, fallback to legacy (ns)
            ze_device_properties_t props12 = {};
            props12.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_1_2;
            if (zeDeviceGetProperties(c.device, &props12) == ZE_RESULT_SUCCESS && props12.timerResolution > 0) {
                st->tick_to_ns = 1e9 / static_cast<double>(props12.timerResolution);
                info.timer_resolution_ns = static_cast<uint64_t>(st->tick_to_ns + 0.5);
                if (info.timer_resolution_ns == 0) info.timer_resolution_ns = 1;
            } else {
                info.timer_resolution_ns = c.props.timerResolution ? c.props.timerResolution : 1;
                st->tick_to_ns = static_cast<double>(info.timer_resolution_ns);
            }

            info.is_dg2 = is_dg2_device_id(c.props.deviceId) ? 1 : 0;
            info.is_bmg = is_bmg_device_id(c.props.deviceId) ? 1 : 0;
            st->max_cmdq_priority = c.props.maxCommandQueuePriority;

            // Memory properties
            uint32_t mcnt = 0;
            if (zeDeviceGetMemoryProperties(c.device, &mcnt, nullptr) == ZE_RESULT_SUCCESS && mcnt > 0) {
                std::vector<ze_device_memory_properties_t> mprops(mcnt);
                for (auto& mp : mprops) mp.stype = ZE_STRUCTURE_TYPE_DEVICE_MEMORY_PROPERTIES;
                if (zeDeviceGetMemoryProperties(c.device, &mcnt, mprops.data()) == ZE_RESULT_SUCCESS) {
                    uint64_t total_mem = 0;
                    for (uint32_t m = 0; m < mcnt; ++m) {
                        total_mem += mprops[m].totalSize;
                    }
                    info.total_mem_bytes = total_mem;
                }
            }

            // Compute properties
            ze_device_compute_properties_t cprops = {};
            cprops.stype = ZE_STRUCTURE_TYPE_DEVICE_COMPUTE_PROPERTIES;
            if (zeDeviceGetComputeProperties(c.device, &cprops) == ZE_RESULT_SUCCESS) {
                info.local_mem_size = cprops.maxSharedLocalMemory;
                info.max_work_group_size = cprops.maxTotalGroupSize;
            }

            // Module properties (fp16, fp64, int64 atomics)
            ze_device_module_properties_t modprops = {};
            modprops.stype = ZE_STRUCTURE_TYPE_DEVICE_MODULE_PROPERTIES;
            if (zeDeviceGetModuleProperties(c.device, &modprops) == ZE_RESULT_SUCCESS) {
                info.has_fp16 = (modprops.flags & ZE_DEVICE_MODULE_FLAG_FP16) ? 1 : 0;
                info.has_fp64 = (modprops.flags & ZE_DEVICE_MODULE_FLAG_FP64) ? 1 : 0;
                info.has_atomic64 = (modprops.flags & ZE_DEVICE_MODULE_FLAG_INT64_ATOMICS) ? 1 : 0;
            }

            // Cache properties (largest cache ~ L2/L3)
            uint32_t ccnt = 0;
            if (zeDeviceGetCacheProperties(c.device, &ccnt, nullptr) == ZE_RESULT_SUCCESS && ccnt > 0) {
                std::vector<ze_device_cache_properties_t> cache_props(ccnt);
                for (auto& cp : cache_props) cp.stype = ZE_STRUCTURE_TYPE_DEVICE_CACHE_PROPERTIES;
                if (zeDeviceGetCacheProperties(c.device, &ccnt, cache_props.data()) == ZE_RESULT_SUCCESS) {
                    size_t max_cache = 0;
                    for (uint32_t k = 0; k < ccnt; ++k) {
                        if (cache_props[k].cacheSize > max_cache) max_cache = cache_props[k].cacheSize;
                    }
                    info.l2_cache_size = static_cast<uint32_t>(
                        std::min<size_t>(max_cache, UINT32_MAX));
                }
            }

            // PCI properties (ext)
            ze_pci_ext_properties_t pci = {};
            pci.stype = ZE_STRUCTURE_TYPE_PCI_EXT_PROPERTIES;
            if (zeDevicePciGetPropertiesExt(c.device, &pci) == ZE_RESULT_SUCCESS) {
                info.pci_domain = pci.address.domain;
                info.pci_bus = pci.address.bus;
                info.pci_device = pci.address.device;
                info.pci_function = pci.address.function;
            }

            // Choose compute command queue ordinal
            uint32_t qg_count = 0;
            if (zeDeviceGetCommandQueueGroupProperties(c.device, &qg_count, nullptr) == ZE_RESULT_SUCCESS && qg_count > 0) {
                std::vector<ze_command_queue_group_properties_t> qgs(qg_count);
                for (auto& qg : qgs) qg.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES;
                if (zeDeviceGetCommandQueueGroupProperties(c.device, &qg_count, qgs.data()) == ZE_RESULT_SUCCESS) {
                    for (uint32_t q = 0; q < qg_count; ++q) {
                        if (qgs[q].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE) {
                            st->compute_ordinal = q;
                            break;
                        }
                    }
                }
            }

            // VMM page granularity
            size_t page_sz = 0;
            if (zeVirtualMemQueryPageSize(st->ze_ctx, st->ze_device, 0, &page_sz) == ZE_RESULT_SUCCESS && page_sz > 0) {
                st->vmm_page_size = page_sz;
            }

            // Create default pool and default stream
            auto* def_pool = new a770_mempool_s();
            def_pool->device_index = st->index;
            def_pool->is_default = true;
            st->default_pool = def_pool;

            a770_stream_s* def_stream = create_stream_internal(*st, 0, 0, true);
            if (!def_stream) {
                A770_WARN("Failed to create default immediate command list for device %d", st->index);
                delete def_pool;
                zeContextDestroy(st->ze_ctx);
                continue;
            }
            st->default_stream = def_stream;

            A770_TRACE("Initialized device[%d]: %s (0x%04X) VRAM=%llu MB XeCores=%u EUs=%u dg2=%d bmg=%d tick_ns=%.3f",
                       st->index, info.name, info.device_id,
                       (unsigned long long)(info.total_mem_bytes / (1024ULL * 1024ULL)),
                       info.xe_cores, info.total_eus, info.is_dg2, info.is_bmg, st->tick_to_ns);

            devices.push_back(std::move(st));
        }

        if (devices.empty()) {
            return CUDA_ERROR_NO_DEVICE;
        }

        init_sysman_for_devices();
        return CUDA_SUCCESS;
    }

    a770_stream_s* create_stream_internal(DeviceState& dev, unsigned int flags, int priority, bool is_default) {
        ze_command_queue_desc_t qdesc = {};
        qdesc.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
        qdesc.ordinal = dev.compute_ordinal;
        qdesc.index = 0;
        qdesc.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
        qdesc.flags = ZE_COMMAND_QUEUE_FLAG_IN_ORDER;
        if (priority < 0) qdesc.priority = ZE_COMMAND_QUEUE_PRIORITY_PRIORITY_HIGH;
        else if (priority > 0) qdesc.priority = ZE_COMMAND_QUEUE_PRIORITY_PRIORITY_LOW;
        else qdesc.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;

        ze_command_list_handle_t cmdlist = nullptr;
        bool in_order = true;
        ze_result_t res = zeCommandListCreateImmediate(dev.ze_ctx, dev.ze_device, &qdesc, &cmdlist);
        if (res != ZE_RESULT_SUCCESS) {
            // Fallback without IN_ORDER flag if unsupported on older driver
            qdesc.flags = 0;
            in_order = false;
            res = zeCommandListCreateImmediate(dev.ze_ctx, dev.ze_device, &qdesc, &cmdlist);
        }
        if (res != ZE_RESULT_SUCCESS) {
            A770_WARN("zeCommandListCreateImmediate failed: 0x%x", (unsigned)res);
            return nullptr;
        }

        auto* s = new a770_stream_s();
        s->device_index = dev.index;
        s->flags = flags;
        s->priority = priority;
        s->is_default = is_default;
        s->in_order = in_order;
        s->ze_ctx = dev.ze_ctx;
        s->ze_dev = dev.ze_device;
        s->cmdlist = cmdlist;

        /* Initialize ring-batched IN_ORDER command queue + command lists unless explicitly disabled */
        int batch_cfg = a770::env_int("CUDA_A770_STREAM_BATCH_SIZE", 64);
        if (batch_cfg > 1 && a770::env_int("CUDA_A770_DISABLE_BATCH_RING", 0) == 0) {
            ze_command_queue_desc_t rqdesc = {};
            rqdesc.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
            rqdesc.ordinal = dev.compute_ordinal;
            rqdesc.index = 0;
            rqdesc.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
            rqdesc.priority = qdesc.priority;

            ze_command_queue_handle_t rq = nullptr;
            if (zeCommandQueueCreate(dev.ze_ctx, dev.ze_device, &rqdesc, &rq) == ZE_RESULT_SUCCESS && rq) {
                ze_command_list_desc_t ldesc = {};
                ldesc.stype = ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC;
                ldesc.commandQueueGroupOrdinal = dev.compute_ordinal;
                ldesc.flags = ZE_COMMAND_LIST_FLAG_IN_ORDER;

                bool ring_ok = true;
                for (int r = 0; r < a770_stream_s::kRingSlots; ++r) {
                    if (zeCommandListCreate(dev.ze_ctx, dev.ze_device, &ldesc, &s->ring_cl[r]) != ZE_RESULT_SUCCESS) {
                        ring_ok = false;
                        break;
                    }
                    ze_fence_desc_t fdesc = {};
                    fdesc.stype = ZE_STRUCTURE_TYPE_FENCE_DESC;
                    if (zeFenceCreate(rq, &fdesc, &s->ring_fence[r]) != ZE_RESULT_SUCCESS) {
                        ring_ok = false;
                        break;
                    }
                }

                if (ring_ok) {
                    ze_host_mem_alloc_desc_t hdesc = {};
                    hdesc.stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC;
                    void* sbuf = nullptr;
                    if (zeMemAllocHost(dev.ze_ctx, &hdesc, a770_stream_s::kStageBufBytes, 64, &sbuf) == ZE_RESULT_SUCCESS) {
                        s->stage_host_buf = static_cast<uint8_t*>(sbuf);
                    }
                    s->cmdq = rq;
                    s->batch_limit = static_cast<uint32_t>(batch_cfg);
                    s->use_batch_ring = true;
                    s->in_order = true;
                } else {
                    for (int r = 0; r < a770_stream_s::kRingSlots; ++r) {
                        if (s->ring_fence[r]) { zeFenceDestroy(s->ring_fence[r]); s->ring_fence[r] = nullptr; }
                        if (s->ring_cl[r]) { zeCommandListDestroy(s->ring_cl[r]); s->ring_cl[r] = nullptr; }
                    }
                    zeCommandQueueDestroy(rq);
                }
            }
        }

        std::lock_guard<std::mutex> lk(dev.streams_mu);
        dev.owned_streams.push_back(s);
        return s;
    }

    void destroy_stream_internal(DeviceState& dev, a770_stream_s* s, bool remove_from_list) {
        if (!s) return;
        // Synchronize full stream (both ring cmdq and SYCL immediate cmdlist) first
        s->sync_full();
        // Destroy SYCL queue wrapper BEFORE destroying the underlying immediate command list
        {
            std::lock_guard<std::mutex> lk(s->sycl_mu);
            if (s->sycl_q) {
                try {
                    s->sycl_q->wait();
                } catch (...) {}
                s->sycl_q.reset();
            }
        }
        {
            std::lock_guard<std::mutex> lk(s->ring_mu);
            for (int r = 0; r < a770_stream_s::kRingSlots; ++r) {
                if (s->ring_fence[r]) { zeFenceDestroy(s->ring_fence[r]); s->ring_fence[r] = nullptr; }
                if (s->ring_cl[r]) { zeCommandListDestroy(s->ring_cl[r]); s->ring_cl[r] = nullptr; }
            }
            if (s->cmdq) {
                zeCommandQueueSynchronize(s->cmdq, UINT64_MAX);
                zeCommandQueueDestroy(s->cmdq);
                s->cmdq = nullptr;
            }
            if (s->stage_host_buf && dev.ze_ctx) {
                zeMemFree(dev.ze_ctx, s->stage_host_buf);
                s->stage_host_buf = nullptr;
            }
            s->use_batch_ring = false;
        }
        if (s->cmdlist) {
            zeCommandListHostSynchronize(s->cmdlist, UINT64_MAX);
            zeCommandListDestroy(s->cmdlist);
            s->cmdlist = nullptr;
        }
        if (remove_from_list) {
            std::lock_guard<std::mutex> lk(dev.streams_mu);
            auto it = std::find(dev.owned_streams.begin(), dev.owned_streams.end(), s);
            if (it != dev.owned_streams.end()) dev.owned_streams.erase(it);
        }
        delete s;
    }

    void trim_pool_internal(a770_mempool_s* pool, size_t min_bytes_to_keep);

    void record_alloc(void* ptr, size_t user_size, size_t alloc_size, a770_mem_kind_t kind,
                      int dev_idx, a770_mempool_t pool = nullptr, bool host_reg = false) {
        if (!ptr) return;
        AllocRecord rec;
        rec.base_ptr = ptr;
        rec.size = user_size;
        rec.alloc_size = alloc_size;
        rec.kind = kind;
        rec.device_index = dev_idx;
        rec.pool = pool;
        rec.host_registered = host_reg;
        std::unique_lock<std::shared_mutex> lk(alloc_mu);
        allocs[reinterpret_cast<uintptr_t>(ptr)] = rec;
    }

    bool erase_alloc(void* ptr, AllocRecord& out) {
        std::unique_lock<std::shared_mutex> lk(alloc_mu);
        auto it = allocs.find(reinterpret_cast<uintptr_t>(ptr));
        if (it == allocs.end()) return false;
        out = it->second;
        allocs.erase(it);
        return true;
    }

    bool lookup_ptr_locked(uintptr_t addr, a770_ptr_info_t* out_info) const {
        if (allocs.empty()) return false;
        auto it = allocs.upper_bound(addr);
        if (it == allocs.begin()) return false;
        --it;
        const AllocRecord& r = it->second;
        uintptr_t base = reinterpret_cast<uintptr_t>(r.base_ptr);
        if (addr >= base && addr < base + r.size) {
            if (out_info) {
                out_info->kind = r.kind;
                out_info->base_ptr = r.base_ptr;
                out_info->size = r.size;
                out_info->device_index = r.device_index;
            }
            return true;
        }
        return false;
    }

    int query_pointer_impl(const void* ptr, a770_ptr_info_t* out_info) {
        if (out_info) {
            out_info->kind = A770_MEM_UNKNOWN;
            out_info->base_ptr = nullptr;
            out_info->size = 0;
            out_info->device_index = -1;
        }
        if (!ptr) return CUDA_SUCCESS;

        uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
        {
            std::shared_lock<std::shared_mutex> lk(alloc_mu);
            if (lookup_ptr_locked(addr, out_info)) {
                return CUDA_SUCCESS;
            }
        }

        // Fallback to Level Zero allocation query (handles VMM / external USM)
        for (const auto& dev_ptr : devices) {
            ze_memory_allocation_properties_t props = {};
            props.stype = ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES;
            ze_device_handle_t alloc_dev = nullptr;
            if (zeMemGetAllocProperties(dev_ptr->ze_ctx, ptr, &props, &alloc_dev) == ZE_RESULT_SUCCESS &&
                props.type != ZE_MEMORY_TYPE_UNKNOWN) {
                if (out_info) {
                    switch (props.type) {
                        case ZE_MEMORY_TYPE_HOST: out_info->kind = A770_MEM_HOST; break;
                        case ZE_MEMORY_TYPE_DEVICE: out_info->kind = A770_MEM_DEVICE; break;
                        case ZE_MEMORY_TYPE_SHARED: out_info->kind = A770_MEM_SHARED; break;
                        default: out_info->kind = A770_MEM_UNKNOWN; break;
                    }
                    void* base = nullptr;
                    size_t sz = 0;
                    if (zeMemGetAddressRange(dev_ptr->ze_ctx, ptr, &base, &sz) == ZE_RESULT_SUCCESS) {
                        out_info->base_ptr = base;
                        out_info->size = sz;
                    } else {
                        out_info->base_ptr = const_cast<void*>(ptr);
                        out_info->size = 0;
                    }
                    int didx = dev_ptr->index;
                    if (alloc_dev) {
                        for (const auto& d : devices) {
                            if (d->ze_device == alloc_dev) {
                                didx = d->index;
                                break;
                            }
                        }
                    }
                    out_info->device_index = didx;
                }
                return CUDA_SUCCESS;
            }
        }

        return CUDA_SUCCESS;
    }

    int reset_device(int device_index) {
        DeviceState* dev = get_device(device_index);
        if (!dev) return CUDA_ERROR_INVALID_DEVICE;

        // Sync & destroy non-default streams
        std::vector<a770_stream_s*> all_s;
        std::vector<a770_stream_s*> to_destroy;
        {
            std::lock_guard<std::mutex> lk(dev->streams_mu);
            all_s = dev->owned_streams;
            for (auto* s : dev->owned_streams) {
                if (s && !s->is_default) to_destroy.push_back(s);
            }
        }
        for (auto* s : all_s) {
            if (s) s->sync_full();
        }
        for (auto* s : to_destroy) {
            destroy_stream_internal(*dev, s, true);
        }

        // Trim default pool & destroy user pools
        trim_pool_internal(dev->default_pool, 0);
        std::vector<a770_mempool_s*> pools_to_destroy;
        {
            std::lock_guard<std::mutex> lk(dev->pools_mu);
            pools_to_destroy.swap(dev->owned_pools);
        }
        for (auto* p : pools_to_destroy) {
            trim_pool_internal(p, 0);
            delete p;
        }

        // Free any remaining tracked allocations belonging to this device
        std::vector<AllocRecord> remaining;
        {
            std::unique_lock<std::shared_mutex> lk(alloc_mu);
            for (auto it = allocs.begin(); it != allocs.end(); ) {
                if (it->second.device_index == device_index && !it->second.host_registered) {
                    remaining.push_back(it->second);
                    it = allocs.erase(it);
                } else {
                    ++it;
                }
            }
        }
        for (const auto& r : remaining) {
            if (low_va_is_tracked(dev, r.base_ptr)) {
                low_va_free_chunk(dev, r.base_ptr);
                continue;
            }
            zeMemFree(dev->ze_ctx, r.base_ptr);
        }
        low_va_reset_device(dev);
        dev->tracked_device_bytes.store(0, std::memory_order_relaxed);
        dev->live_device_usm_count.store(0, std::memory_order_relaxed);
        dev->live_host_usm_count.store(0, std::memory_order_relaxed);
        dev->live_shared_usm_count.store(0, std::memory_order_relaxed);

        {
            std::lock_guard<std::mutex> lk(dev->trap_mu);
            if (dev->trap_usm) {
                *reinterpret_cast<volatile int32_t*>(dev->trap_usm) = 0;
            }
            dev->trap_core.reset_context();
        }

        // Clean up VMM mappings/handles belonging to this device
        {
            std::lock_guard<std::mutex> lk(vmm_mu);
            for (auto it = vmm_reservations.begin(); it != vmm_reservations.end(); ) {
                if (it->second.device_index == device_index) {
                    zeVirtualMemFree(dev->ze_ctx, it->second.ptr, it->second.size);
                    it = vmm_reservations.erase(it);
                } else {
                    ++it;
                }
            }
            for (auto it = vmm_handles.begin(); it != vmm_handles.end(); ) {
                if (it->second.device_index == device_index) {
                    zePhysicalMemDestroy(it->second.ze_ctx, it->second.ze_phys);
                    it = vmm_handles.erase(it);
                } else {
                    ++it;
                }
            }
        }
        return CUDA_SUCCESS;
    }

    void shutdown() {
        bool expected = false;
        if (!tearing_down.compare_exchange_strong(expected, true)) return;
        if (!initialized.load(std::memory_order_acquire)) return;

        for (auto& dev_ptr : devices) {
            DeviceState& dev = *dev_ptr;

            // 1. Destroy non-default and default streams (destroys cached sycl::queue before cmdlist)
            std::vector<a770_stream_s*> all_streams;
            {
                std::lock_guard<std::mutex> lk(dev.streams_mu);
                all_streams.swap(dev.owned_streams);
            }
            for (auto* s : all_streams) {
                destroy_stream_internal(dev, s, false);
            }
            dev.default_stream = nullptr;

            // 2. Trim & free memory pools
            if (dev.default_pool) {
                for (auto& kv : dev.default_pool->free_buckets) {
                    for (auto& blk : kv.second) zeMemFree(dev.ze_ctx, blk.ptr);
                }
                delete dev.default_pool;
                dev.default_pool = nullptr;
            }
            std::vector<a770_mempool_s*> pools;
            {
                std::lock_guard<std::mutex> lk(dev.pools_mu);
                pools.swap(dev.owned_pools);
            }
            for (auto* p : pools) {
                for (auto& kv : p->free_buckets) {
                    for (auto& blk : kv.second) zeMemFree(dev.ze_ctx, blk.ptr);
                }
                delete p;
            }

            // 3. Destroy pooled events
            dev.events.destroy_all();

            // 4. Destroy cached sycl::context BEFORE zeContextDestroy
            {
                std::lock_guard<std::mutex> lk(dev.sycl_mu);
                dev.sycl_ctx.reset();
            }

            {
                std::lock_guard<std::mutex> lk(dev.trap_mu);
                if (dev.trap_cl) { zeCommandListDestroy(dev.trap_cl); dev.trap_cl = nullptr; }
                if (dev.trap_cq) { zeCommandQueueDestroy(dev.trap_cq); dev.trap_cq = nullptr; }
                if (dev.trap_usm && dev.ze_ctx) { zeMemFree(dev.ze_ctx, dev.trap_usm); dev.trap_usm = nullptr; }
            }

            // 5. Destroy ze_context (release low-VA VMM mappings & physical handles first)
            if (dev.ze_ctx) {
                low_va_reset_device(&dev);
                zeContextDestroy(dev.ze_ctx);
                dev.ze_ctx = nullptr;
            }

            // 6. Destroy cached sycl::device
            {
                std::lock_guard<std::mutex> lk(dev.sycl_mu);
                dev.sycl_dev.reset();
            }
        }
        devices.clear();
    }
};

static std::shared_mutex g_stream_alias_mu;
static std::unordered_map<const void*, a770_stream_t> g_stream_aliases;
static std::atomic<size_t> g_stream_alias_count{0};
static std::atomic<uint64_t> g_stream_alias_epoch{1};
static std::atomic<uint64_t> g_usm_free_epoch{1};

inline void dec_atomic_saturating(std::atomic<uint64_t>& ctr, uint64_t n = 1) {
    uint64_t cur = ctr.load(std::memory_order_relaxed);
    while (cur > 0) {
        uint64_t next = (cur > n) ? (cur - n) : 0;
        if (ctr.compare_exchange_weak(cur, next, std::memory_order_relaxed)) break;
    }
}

void Runtime::trim_pool_internal(a770_mempool_s* pool, size_t min_bytes_to_keep) {
    if (!pool) return;
    DeviceState* dev = get_device(pool->device_index);
    if (!dev) return;

    std::vector<PoolBlock> to_free;
    {
        std::lock_guard<std::mutex> lk(pool->mu);
        if (pool->total_cached_bytes <= min_bytes_to_keep) return;

        for (auto it = pool->free_buckets.begin(); it != pool->free_buckets.end(); ) {
            auto& vec = it->second;
            while (!vec.empty() && pool->total_cached_bytes > min_bytes_to_keep) {
                PoolBlock blk = vec.back();
                vec.pop_back();
                if (pool->total_cached_bytes >= blk.alloc_size) {
                    pool->total_cached_bytes -= blk.alloc_size;
                } else {
                    pool->total_cached_bytes = 0;
                }
                to_free.push_back(blk);
            }
            if (vec.empty()) it = pool->free_buckets.erase(it);
            else ++it;
            if (pool->total_cached_bytes <= min_bytes_to_keep) break;
        }
    }

    if (!to_free.empty()) {
        std::vector<a770_stream_s*> snapshot;
        {
            std::lock_guard<std::mutex> lk(dev->streams_mu);
            snapshot = dev->owned_streams;
        }
        for (auto* s : snapshot) {
            if (s) s->sync_full();
        }
        for (const auto& blk : to_free) {
            zeMemFree(dev->ze_ctx, blk.ptr);
            dev->tracked_device_bytes.fetch_sub(
                std::min<uint64_t>(dev->tracked_device_bytes.load(), blk.alloc_size),
                std::memory_order_relaxed);
            dec_atomic_saturating(dev->live_device_usm_count);
        }
        g_usm_free_epoch.fetch_add(1, std::memory_order_release);
    }
}

inline int force_indirect_access_mode() {
    /* -1 = auto (DEVICE when device USM exists; SHARED when shared USM exists; HOST when module uses globals),
     *  1 = force full HOST|DEVICE|SHARED on all kernels,
     *  0 = globals-only (only modules that called a770_module_get_global) */
    static int cached = -2;
    if (cached == -2) {
        const char* s = a770::env_str("CUDA_A770_FORCE_INDIRECT_ACCESS", "");
        if (!s || s[0] == '\0') {
            cached = -1;
        } else if (std::strcmp(s, "0") == 0 || _stricmp(s, "none") == 0 || _stricmp(s, "globals") == 0) {
            cached = 0;
        } else {
            cached = 1;
        }
    }
    return cached;
}

inline bool force_launch_barrier_enabled() {
    static int cached = -1;
    if (cached < 0) cached = a770::env_int("CUDA_A770_FORCE_LAUNCH_BARRIER", 0);
    return cached != 0;
}

inline bool arg_cache_disabled() {
    static int cached = -1;
    if (cached < 0) cached = a770::env_int("CUDA_A770_DISABLE_ARG_CACHE", 0);
    return cached != 0;
}

static bool ensure_trap_resources_locked(DeviceState* dev) {
    if (dev->trap_usm && dev->trap_cq && dev->trap_cl) return true;
    if (dev->trap_cl) { zeCommandListDestroy(dev->trap_cl); dev->trap_cl = nullptr; }
    if (dev->trap_cq) { zeCommandQueueDestroy(dev->trap_cq); dev->trap_cq = nullptr; }
    if (dev->trap_usm) { zeMemFree(dev->ze_ctx, dev->trap_usm); dev->trap_usm = nullptr; }
    if (!dev->ze_ctx || !dev->ze_device) return false;

    ze_device_mem_alloc_desc_t ddesc = {};
    ddesc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
    ze_host_mem_alloc_desc_t hdesc = {};
    hdesc.stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC;
    void* ptr = nullptr;
    if (zeMemAllocShared(dev->ze_ctx, &ddesc, &hdesc, 64, 64, dev->ze_device, &ptr) != ZE_RESULT_SUCCESS || !ptr) {
        return false;
    }
    std::memset(ptr, 0, 64);

    ze_command_queue_desc_t qdesc = {};
    qdesc.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
    qdesc.ordinal = dev->compute_ordinal;
    qdesc.index = 0;
    qdesc.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
    qdesc.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
    ze_command_queue_handle_t cq = nullptr;
    if (zeCommandQueueCreate(dev->ze_ctx, dev->ze_device, &qdesc, &cq) != ZE_RESULT_SUCCESS || !cq) {
        zeMemFree(dev->ze_ctx, ptr);
        return false;
    }

    ze_command_list_desc_t ldesc = {};
    ldesc.stype = ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC;
    ldesc.commandQueueGroupOrdinal = dev->compute_ordinal;
    ldesc.flags = ZE_COMMAND_LIST_FLAG_IN_ORDER;
    ze_command_list_handle_t cl = nullptr;
    if (zeCommandListCreate(dev->ze_ctx, dev->ze_device, &ldesc, &cl) != ZE_RESULT_SUCCESS || !cl) {
        zeCommandQueueDestroy(cq);
        zeMemFree(dev->ze_ctx, ptr);
        return false;
    }
    dev->trap_usm = ptr;
    dev->trap_cq = cq;
    dev->trap_cl = cl;
    return true;
}

static ze_result_t trap_sync_copy_locked(DeviceState* dev, void* dst, const void* src, size_t bytes) {
    if (!dev->trap_cl || !dev->trap_cq) return ZE_RESULT_ERROR_UNINITIALIZED;
    ze_result_t r = zeCommandListReset(dev->trap_cl);
    if (r == ZE_RESULT_SUCCESS) r = zeCommandListAppendMemoryCopy(dev->trap_cl, dst, src, bytes, nullptr, 0, nullptr);
    if (r == ZE_RESULT_SUCCESS) r = zeCommandListClose(dev->trap_cl);
    if (r == ZE_RESULT_SUCCESS) {
        ze_command_list_handle_t list = dev->trap_cl;
        r = zeCommandQueueExecuteCommandLists(dev->trap_cq, 1, &list, nullptr);
    }
    if (r == ZE_RESULT_SUCCESS) r = zeCommandQueueSynchronize(dev->trap_cq, UINT64_MAX);
    return r;
}

static void try_bind_trap_slot(DeviceState* dev, a770_module_t mod, ze_module_handle_t hmod) {
    size_t gsz = 0;
    void* gptr = nullptr;
    ze_result_t r = zeModuleGetGlobalPointer(hmod, "a770_trap_slot_addr_7e3", &gsz, &gptr);
    if (r != ZE_RESULT_SUCCESS) return;
    if (!gptr || gsz != sizeof(uint64_t)) return;

    std::lock_guard<std::mutex> lk(dev->trap_mu);
    if (!ensure_trap_resources_locked(dev)) {
        A770_WARN("trap USM/queue setup failed on device %d; trap slot left unbound", dev->index);
        return;
    }
    uint64_t* stage = reinterpret_cast<uint64_t*>(static_cast<char*>(dev->trap_usm) + 32);
    *stage = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dev->trap_usm));
    r = trap_sync_copy_locked(dev, gptr, stage, sizeof(uint64_t));
    if (r == ZE_RESULT_SUCCESS) {
        mod->has_trap_slot.store(true, std::memory_order_release);
        mod->has_indirect_globals.store(true, std::memory_order_release);
        dev->trap_core.observe_device_flag(0);
    } else {
        A770_WARN("trap slot bind copy failed (0x%x) on device %d", (unsigned)r, dev->index);
    }
}

inline uint32_t compute_desired_indirect_flags(const DeviceState* dev, const a770_module_s* mod) {
    const uint32_t kAll = ZE_KERNEL_INDIRECT_ACCESS_FLAG_HOST |
                          ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE |
                          ZE_KERNEL_INDIRECT_ACCESS_FLAG_SHARED;
    if (mod && mod->has_trap_slot.load(std::memory_order_acquire)) return kAll;
    int mode = force_indirect_access_mode();
    if (mode == 1) return kAll;

    bool mod_globals = mod && mod->has_indirect_globals.load(std::memory_order_acquire);
    if (mode == 0) {
        return mod_globals ? kAll : 0u;
    }

    uint32_t flags = 0u;
    if (mod_globals || (dev && dev->live_device_usm_count.load(std::memory_order_relaxed) > 0)) {
        flags |= ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE;
    }
    if (dev && dev->live_shared_usm_count.load(std::memory_order_relaxed) > 0) {
        flags |= ZE_KERNEL_INDIRECT_ACCESS_FLAG_SHARED;
    }
    if (mod_globals && dev && dev->live_host_usm_count.load(std::memory_order_relaxed) > 0) {
        flags |= ZE_KERNEL_INDIRECT_ACCESS_FLAG_HOST;
    }
    return flags;
}

inline a770_stream_t resolve_stream(Runtime& rt, a770_stream_t stream, int fallback_dev = -1) {
    if (stream) {
        if (g_stream_alias_count.load(std::memory_order_acquire) == 0) {
            return stream;
        }
        struct TlsAliasCache {
            const void* key = nullptr;
            a770_stream_t val = nullptr;
            uint64_t epoch = 0;
        };
        thread_local TlsAliasCache tls_cache;
        uint64_t ep = g_stream_alias_epoch.load(std::memory_order_acquire);
        if (tls_cache.epoch == ep && tls_cache.key == stream) {
            return tls_cache.val;
        }
        a770_stream_t resolved = stream;
        {
            std::shared_lock<std::shared_mutex> lk(g_stream_alias_mu);
            auto it = g_stream_aliases.find(stream);
            if (it != g_stream_aliases.end()) resolved = it->second;
        }
        tls_cache = {stream, resolved, ep};
        uintptr_t rv = reinterpret_cast<uintptr_t>(resolved);
        if (rv != 1 && rv != 2) {
            return resolved;
        }
        /* CUDA reserved handles 1 (legacy default) and 2 (per-thread) without explicit alias */
    }
    int didx = fallback_dev >= 0 ? fallback_dev : rt.current_device_index();
    DeviceState* dev = rt.get_device(didx);
    if (!dev) dev = rt.get_device(0);
    return dev ? dev->default_stream : nullptr;
}

inline int infer_device_for_copy(Runtime& rt, const void* dst, const void* src, a770_ptr_info_t& dst_info, a770_ptr_info_t& src_info) {
    rt.query_pointer_impl(dst, &dst_info);
    rt.query_pointer_impl(src, &src_info);
    if (dst_info.kind == A770_MEM_DEVICE || dst_info.kind == A770_MEM_SHARED) {
        if (dst_info.device_index >= 0) return dst_info.device_index;
    }
    if (src_info.kind == A770_MEM_DEVICE || src_info.kind == A770_MEM_SHARED) {
        if (src_info.device_index >= 0) return src_info.device_index;
    }
    return rt.current_device_index();
}

} // namespace

/* =========================================================================
 * Exported ABI Implementation
 * ========================================================================= */

namespace {

bool query_direct_mem_modules_used(DeviceState* dev, uint64_t& out_used) {
    std::lock_guard<std::mutex> lk(dev->mem_mod_mu);
    if (!dev->mem_mod_init) {
        dev->mem_mod_init = true;
        uint32_t cnt = 0;
        if (zesDeviceEnumMemoryModules(dev->ze_device, &cnt, nullptr) == ZE_RESULT_SUCCESS && cnt > 0) {
            std::vector<zes_mem_handle_t> hs(cnt, nullptr);
            if (zesDeviceEnumMemoryModules(dev->ze_device, &cnt, hs.data()) == ZE_RESULT_SUCCESS) {
                hs.resize(cnt);
                dev->mem_mod_handles = std::move(hs);
            }
        }
    }
    if (dev->mem_mod_handles.empty()) return false;

    uint64_t s_free = 0;
    uint64_t s_cap = 0;
    bool any_ok = false;
    for (auto mh : dev->mem_mod_handles) {
        if (!mh) continue;
        zes_mem_state_t ms = {};
        ms.stype = ZES_STRUCTURE_TYPE_MEM_STATE;
        if (zesMemoryGetState(mh, &ms) != ZE_RESULT_SUCCESS) continue;
        zes_mem_properties_t mp = {};
        mp.stype = ZES_STRUCTURE_TYPE_MEM_PROPERTIES;
        uint64_t cap = ms.size;
        if (zesMemoryGetProperties(mh, &mp) == ZE_RESULT_SUCCESS && mp.physicalSize > 0) {
            cap = mp.physicalSize;
        }
        if (cap > 0 && ms.free <= cap) {
            s_free += ms.free;
            s_cap += cap;
            any_ok = true;
        }
    }
    if (!any_ok || s_cap == 0 || s_free > s_cap) return false;
    out_used = s_cap - s_free;
    return true;
}

struct PdhDynApi {
    HMODULE dll = nullptr;
    using FnOpen = PDH_STATUS (WINAPI *)(LPCWSTR, DWORD_PTR, PDH_HQUERY*);
    using FnAddEn = PDH_STATUS (WINAPI *)(PDH_HQUERY, LPCWSTR, DWORD_PTR, PDH_HCOUNTER*);
    using FnCollect = PDH_STATUS (WINAPI *)(PDH_HQUERY);
    using FnGetArr = PDH_STATUS (WINAPI *)(PDH_HCOUNTER, DWORD, LPDWORD, LPDWORD, PPDH_FMT_COUNTERVALUE_ITEM_W);
    using FnClose = PDH_STATUS (WINAPI *)(PDH_HQUERY);
    FnOpen open_q = nullptr;
    FnAddEn add_en = nullptr;
    FnCollect collect = nullptr;
    FnGetArr get_arr = nullptr;
    FnClose close_q = nullptr;

    PDH_HQUERY query = nullptr;
    PDH_HCOUNTER counter = nullptr;
    bool tried = false;
    bool ready = false;
    std::mutex mu;
};

PdhDynApi& pdh_api_inst() {
    static PdhDynApi inst;
    return inst;
}

bool query_pdh_gpu_dedicated_used(uint64_t& out_used) {
    auto& a = pdh_api_inst();
    std::lock_guard<std::mutex> lk(a.mu);
    if (!a.tried) {
        a.tried = true;
        a.dll = LoadLibraryW(L"pdh.dll");
        if (a.dll) {
            a.open_q = reinterpret_cast<PdhDynApi::FnOpen>(GetProcAddress(a.dll, "PdhOpenQueryW"));
            a.add_en = reinterpret_cast<PdhDynApi::FnAddEn>(GetProcAddress(a.dll, "PdhAddEnglishCounterW"));
            a.collect = reinterpret_cast<PdhDynApi::FnCollect>(GetProcAddress(a.dll, "PdhCollectQueryData"));
            a.get_arr = reinterpret_cast<PdhDynApi::FnGetArr>(GetProcAddress(a.dll, "PdhGetFormattedCounterArrayW"));
            a.close_q = reinterpret_cast<PdhDynApi::FnClose>(GetProcAddress(a.dll, "PdhCloseQuery"));
            if (a.open_q && a.add_en && a.collect && a.get_arr && a.close_q) {
                if (a.open_q(nullptr, 0, &a.query) == ERROR_SUCCESS && a.query &&
                    a.add_en(a.query, L"\\GPU Adapter Memory(*)\\Dedicated Usage", 0, &a.counter) == ERROR_SUCCESS && a.counter) {
                    a.collect(a.query);
                    Sleep(15);
                    a.collect(a.query);
                    a.ready = true;
                } else if (a.query && a.close_q) {
                    a.close_q(a.query);
                    a.query = nullptr;
                }
            }
        }
    }
    if (!a.ready) return false;
    a.collect(a.query);

    DWORD buf_bytes = 0;
    DWORD item_count = 0;
    PDH_STATUS st = a.get_arr(a.counter, PDH_FMT_DOUBLE, &buf_bytes, &item_count, nullptr);
    if (st != PDH_MORE_DATA || buf_bytes == 0 || item_count == 0 || buf_bytes > (16u * 1024u * 1024u)) return false;
    std::vector<unsigned char> buf(buf_bytes);
    auto* items = reinterpret_cast<PDH_FMT_COUNTERVALUE_ITEM_W*>(buf.data());
    st = a.get_arr(a.counter, PDH_FMT_DOUBLE, &buf_bytes, &item_count, items);
    if (st != ERROR_SUCCESS) return false;

    double total_used = 0.0;
    uint32_t valid_cnt = 0;
    for (DWORD i = 0; i < item_count; ++i) {
        LONG cs = static_cast<LONG>(items[i].FmtValue.CStatus);
        if (cs == PDH_CSTATUS_VALID_DATA || cs == PDH_CSTATUS_NEW_DATA) {
            double v = items[i].FmtValue.doubleValue;
            if (v > 0.0) {
                total_used += v;
                ++valid_cnt;
            }
        }
    }
    if (valid_cnt == 0) return false;
    out_used = static_cast<uint64_t>(total_used);
    return true;
}

} // namespace

extern "C" {

/* Lifecycle & device discovery */
A770_CORE_API int a770_init(void) {
    return Runtime::instance().ensure_init();
}

A770_CORE_API int a770_device_count(void) {
    auto& rt = Runtime::instance();
    if (rt.ensure_init() != CUDA_SUCCESS) return 0;
    return static_cast<int>(rt.devices.size());
}

A770_CORE_API int a770_get_device_info(int device_index, a770_device_info_t* out_info) {
    if (!out_info) return CUDA_ERROR_INVALID_VALUE;
    auto& rt = Runtime::instance();
    int rc = rt.ensure_init();
    if (rc != CUDA_SUCCESS) return rc;
    DeviceState* dev = rt.get_device(device_index);
    if (!dev) return CUDA_ERROR_INVALID_DEVICE;
    *out_info = dev->info;
    return CUDA_SUCCESS;
}

A770_CORE_API int a770_get_mem_info(int device_index, size_t* out_free, size_t* out_total) {
    auto& rt = Runtime::instance();
    int rc = rt.ensure_init();
    if (rc != CUDA_SUCCESS) return rc;
    DeviceState* dev = rt.get_device(device_index);
    if (!dev) return CUDA_ERROR_INVALID_DEVICE;

    uint64_t total = dev->info.total_mem_bytes;
    uint64_t used = 0;
    bool got_real = false;

    uint64_t sys_used = 0;
    if (query_direct_mem_modules_used(dev, sys_used)) {
        used = sys_used;
        got_real = true;
    }

    if (!got_real) {
        uint64_t pdh_used = 0;
        if (query_pdh_gpu_dedicated_used(pdh_used)) {
            used = std::max(pdh_used, dev->tracked_device_bytes.load(std::memory_order_relaxed));
            got_real = true;
        }
    }

    if (!got_real) {
        used = dev->tracked_device_bytes.load(std::memory_order_relaxed);
    }

    uint64_t free_bytes = used < total ? (total - used) : 0;
    if (out_free) *out_free = static_cast<size_t>(free_bytes);
    if (out_total) *out_total = static_cast<size_t>(total);
    return CUDA_SUCCESS;
}

A770_CORE_API int a770_get_telemetry(int device_index, a770_telemetry_t* out_tel) {
    if (!out_tel) return CUDA_ERROR_INVALID_VALUE;
    std::memset(out_tel, 0, sizeof(*out_tel));
    auto& rt = Runtime::instance();
    int rc = rt.ensure_init();
    if (rc != CUDA_SUCCESS) return rc;
    DeviceState* dev = rt.get_device(device_index);
    if (!dev) return CUDA_ERROR_INVALID_DEVICE;

    size_t mem_free = 0, mem_total = 0;
    a770_get_mem_info(device_index, &mem_free, &mem_total);
    out_tel->mem_total = mem_total;
    out_tel->mem_free = mem_free;
    out_tel->mem_used = mem_total >= mem_free ? (mem_total - mem_free) : 0;
    out_tel->clock_core_mhz = dev->info.core_clock_mhz;
    if (mem_total > 0) {
        out_tel->mem_util_pct = static_cast<uint32_t>(
            std::min<uint64_t>(100ULL, (out_tel->mem_used * 100ULL) / mem_total));
    }

    SysmanState& sm = dev->sysman;
    if (!sm.available) {
        out_tel->sysman_available = 0;
        return CUDA_SUCCESS;
    }
    out_tel->sysman_available = 1;

    // Temperature
    if (sm.gpu_temp) {
        double temp_c = 0.0;
        if (zesTemperatureGetState(sm.gpu_temp, &temp_c) == ZE_RESULT_SUCCESS) {
            out_tel->temp_celsius = temp_c;
        }
    }

    // Power (delta energy / delta time) & limit
    if (sm.main_power) {
        std::lock_guard<std::mutex> lk(sm.mu);
        out_tel->power_limit_watts = sm.cached_power_limit_watts;
        zes_power_energy_counter_t ec = {};
        if (zesPowerGetEnergyCounter(sm.main_power, &ec) == ZE_RESULT_SUCCESS) {
            if (sm.has_prev_energy && ec.timestamp > sm.prev_energy_ts_us && ec.energy >= sm.prev_energy_uj) {
                double d_energy = static_cast<double>(ec.energy - sm.prev_energy_uj);
                double d_time = static_cast<double>(ec.timestamp - sm.prev_energy_ts_us);
                if (d_time > 0.0) {
                    sm.last_power_watts = d_energy / d_time; // uJ / us == W
                }
            }
            sm.prev_energy_uj = ec.energy;
            sm.prev_energy_ts_us = ec.timestamp;
            sm.has_prev_energy = true;
            out_tel->power_watts = sm.last_power_watts;
        }
    }

    // Frequency
    if (sm.gpu_freq) {
        zes_freq_state_t fs = {};
        fs.stype = ZES_STRUCTURE_TYPE_FREQ_STATE;
        if (zesFrequencyGetState(sm.gpu_freq, &fs) == ZE_RESULT_SUCCESS) {
            double f = fs.actual >= 0.0 ? fs.actual : fs.request;
            if (f > 0.0) out_tel->clock_core_mhz = static_cast<uint32_t>(f + 0.5);
        }
    }
    if (sm.mem_freq) {
        zes_freq_state_t fs = {};
        fs.stype = ZES_STRUCTURE_TYPE_FREQ_STATE;
        if (zesFrequencyGetState(sm.mem_freq, &fs) == ZE_RESULT_SUCCESS) {
            double f = fs.actual >= 0.0 ? fs.actual : fs.request;
            if (f > 0.0) out_tel->clock_mem_mhz = static_cast<uint32_t>(f + 0.5);
        }
    }

    // GPU engine utilization (delta activeTime / delta timestamp)
    if (sm.main_engine) {
        std::lock_guard<std::mutex> lk(sm.mu);
        zes_engine_stats_t es = {};
        if (zesEngineGetActivity(sm.main_engine, &es) == ZE_RESULT_SUCCESS) {
            if (sm.has_prev_engine && es.timestamp > sm.prev_engine_ts && es.activeTime >= sm.prev_active_time) {
                double pct = (static_cast<double>(es.activeTime - sm.prev_active_time) * 100.0) /
                             static_cast<double>(es.timestamp - sm.prev_engine_ts);
                if (pct < 0.0) pct = 0.0;
                if (pct > 100.0) pct = 100.0;
                sm.last_gpu_util_pct = static_cast<uint32_t>(pct + 0.5);
            }
            sm.prev_active_time = es.activeTime;
            sm.prev_engine_ts = es.timestamp;
            sm.has_prev_engine = true;
            out_tel->gpu_util_pct = sm.last_gpu_util_pct;
        }
    }

    return CUDA_SUCCESS;
}

A770_CORE_API int a770_set_current_device(int device_index) {
    auto& rt = Runtime::instance();
    int rc = rt.ensure_init();
    if (rc != CUDA_SUCCESS) return rc;
    if (rt.valid_device_index(device_index) < 0) return CUDA_ERROR_INVALID_DEVICE;
    tl_current_device = device_index;
    return CUDA_SUCCESS;
}

A770_CORE_API int a770_get_current_device(void) {
    auto& rt = Runtime::instance();
    if (rt.ensure_init() != CUDA_SUCCESS) return -1;
    return rt.current_device_index();
}

A770_CORE_API int a770_device_synchronize(int device_index) {
    auto& rt = Runtime::instance();
    int rc = rt.ensure_init();
    if (rc != CUDA_SUCCESS) return rc;
    DeviceState* dev = rt.get_device(device_index);
    if (!dev) return CUDA_ERROR_INVALID_DEVICE;

    std::vector<a770_stream_s*> snapshot;
    {
        std::lock_guard<std::mutex> lk(dev->streams_mu);
        snapshot = dev->owned_streams;
    }
    int first_err = CUDA_SUCCESS;
    for (auto* s : snapshot) {
        if (!s) continue;
        ze_result_t res = s->sync_full();
        if (res != ZE_RESULT_SUCCESS && first_err == CUDA_SUCCESS) {
            first_err = ze_to_status(res);
        }
    }
    return first_err;
}

A770_CORE_API int a770_device_reset(int device_index) {
    auto& rt = Runtime::instance();
    int rc = rt.ensure_init();
    if (rc != CUDA_SUCCESS) return rc;
    return rt.reset_device(device_index);
}

/* Raw Level Zero handle getters */
A770_CORE_API void* a770_get_ze_driver(int device_index) {
    auto& rt = Runtime::instance();
    if (rt.ensure_init() != CUDA_SUCCESS) return nullptr;
    DeviceState* dev = rt.get_device(device_index);
    return dev ? static_cast<void*>(dev->ze_driver) : nullptr;
}

A770_CORE_API void* a770_get_ze_device(int device_index) {
    auto& rt = Runtime::instance();
    if (rt.ensure_init() != CUDA_SUCCESS) return nullptr;
    DeviceState* dev = rt.get_device(device_index);
    return dev ? static_cast<void*>(dev->ze_device) : nullptr;
}

A770_CORE_API void* a770_get_ze_context(int device_index) {
    auto& rt = Runtime::instance();
    if (rt.ensure_init() != CUDA_SUCCESS) return nullptr;
    DeviceState* dev = rt.get_device(device_index);
    return dev ? static_cast<void*>(dev->ze_ctx) : nullptr;
}

A770_CORE_API void* a770_get_ze_cmdlist(a770_stream_t stream) {
    auto& rt = Runtime::instance();
    if (rt.ensure_init() != CUDA_SUCCESS) return nullptr;
    a770_stream_t s = resolve_stream(rt, stream);
    if (!s) return nullptr;
    s->prepare_for_external_cmdlist();
    return static_cast<void*>(s->cmdlist);
}

A770_CORE_API const char* a770_get_ocloc_device_name(int device_index) {
    auto& rt = Runtime::instance();
    if (rt.ensure_init() != CUDA_SUCCESS) return "dg2";
    DeviceState* dev = rt.get_device(device_index);
    if (!dev) return "dg2";
    if (dev->info.is_bmg) return "bmg";
    return "dg2";
}

/* SYCL Interop */
A770_CORE_API void* a770_get_sycl_device(int device_index) {
    auto& rt = Runtime::instance();
    if (rt.ensure_init() != CUDA_SUCCESS) return nullptr;
    DeviceState* dev = rt.get_device(device_index);
    if (!dev) return nullptr;
    try {
        return dev->ensure_sycl_device();
    } catch (const std::exception& e) {
        A770_WARN("a770_get_sycl_device failed: %s", e.what());
        return nullptr;
    }
}

A770_CORE_API void* a770_get_sycl_context(int device_index) {
    auto& rt = Runtime::instance();
    if (rt.ensure_init() != CUDA_SUCCESS) return nullptr;
    DeviceState* dev = rt.get_device(device_index);
    if (!dev) return nullptr;
    try {
        return dev->ensure_sycl_context();
    } catch (const std::exception& e) {
        A770_WARN("a770_get_sycl_context failed: %s", e.what());
        return nullptr;
    }
}

A770_CORE_API void* a770_get_sycl_queue(a770_stream_t stream) {
    auto& rt = Runtime::instance();
    if (rt.ensure_init() != CUDA_SUCCESS) return nullptr;
    a770_stream_t s = resolve_stream(rt, stream);
    if (!s) return nullptr;
    DeviceState* dev = rt.get_device(s->device_index);
    if (!dev) return nullptr;

    std::lock_guard<std::mutex> lk(s->sycl_mu);
    if (!s->sycl_q) {
        try {
            sycl::device* sdev = dev->ensure_sycl_device();
            sycl::context* sctx = dev->ensure_sycl_context();
            s->sycl_q = std::make_unique<sycl::queue>(
                sycl::make_queue<sycl::backend::ext_oneapi_level_zero>(
                    {s->cmdlist,
                     *sdev,
                     sycl::ext::oneapi::level_zero::ownership::keep,
                     sycl::property_list{}},
                    *sctx));
        } catch (const std::exception& e) {
            A770_WARN("a770_get_sycl_queue failed: %s", e.what());
            return nullptr;
        }
    }
    s->prepare_for_external_cmdlist();
    return s->sycl_q.get();
}

A770_CORE_API void a770_sycl_sync_stream(a770_stream_t stream) {
    auto& rt = Runtime::instance();
    if (rt.ensure_init() != CUDA_SUCCESS) return;
    a770_stream_t s = resolve_stream(rt, stream);
    if (!s) return;

    {
        std::lock_guard<std::mutex> lk(s->sycl_mu);
        if (s->sycl_q) {
            try {
                s->sycl_q->wait();
            } catch (const std::exception& e) {
                A770_WARN("sycl::queue::wait failed: %s", e.what());
            }
        }
    }
    s->sync_full();
}

/* Memory (USM Device / Host Pinned / Shared Managed) */
static bool low_va_alloc_enabled() {
    static const int enabled = []() -> int {
        char* buf = nullptr;
        size_t len = 0;
        int off = 0;
        if (_dupenv_s(&buf, &len, "CUDA_A770_LOW_VA_DEVICE_ALLOC") == 0 && buf != nullptr) {
            if (buf[0] == '0' && buf[1] == '\0') off = 1;
            free(buf);
        }
        return off ? 0 : 1;
    }();
    return enabled == 1;
}

bool low_va_is_tracked(DeviceState* dev, void* base_ptr) {
    if (!dev || !base_ptr) return false;
    std::lock_guard<std::mutex> lk(dev->low_va_mu);
    return dev->low_va_chunks.find(reinterpret_cast<uintptr_t>(base_ptr)) != dev->low_va_chunks.end();
}

bool low_va_free_chunk(DeviceState* dev, void* base_ptr) {
    if (!dev || !base_ptr) return false;
    size_t freed_size = 0;
    {
        std::lock_guard<std::mutex> lk(dev->low_va_mu);
        auto cit = dev->low_va_chunks.find(reinterpret_cast<uintptr_t>(base_ptr));
        if (cit == dev->low_va_chunks.end()) return false;
        const LowVaChunk ch = cit->second;
        dev->low_va_chunks.erase(cit);
        freed_size = ch.size;

        auto sit = dev->low_va_slabs.find(ch.slab_key);
        if (sit != dev->low_va_slabs.end()) {
            LowVaSlab& slab = sit->second;
            auto fit = slab.free_blocks.emplace(ch.offset, ch.size).first;
            auto nit = std::next(fit);
            if (nit != slab.free_blocks.end() && fit->first + fit->second == nit->first) {
                fit->second += nit->second;
                slab.free_blocks.erase(nit);
            }
            if (fit != slab.free_blocks.begin()) {
                auto pit = std::prev(fit);
                if (pit->first + pit->second == fit->first) {
                    pit->second += fit->second;
                    slab.free_blocks.erase(fit);
                    fit = pit;
                }
            }
            if (slab.free_blocks.size() == 1 && fit->first == 0 && fit->second == slab.size) {
                const size_t slab_size = slab.size;
                ze_physical_mem_handle_t phys = slab.phys;
                void* slab_base = slab.base;
                dev->low_va_slabs.erase(sit);
                ze_result_t ur = zeVirtualMemUnmap(dev->ze_ctx, slab_base, slab_size);
                ze_result_t pr = zePhysicalMemDestroy(dev->ze_ctx, phys);
                ze_result_t vr = zeVirtualMemFree(dev->ze_ctx, slab_base, slab_size);
                if (ur != ZE_RESULT_SUCCESS || pr != ZE_RESULT_SUCCESS || vr != ZE_RESULT_SUCCESS) {
                    A770_WARN("low_va slab release errors: unmap=0x%x phys_destroy=0x%x va_free=0x%x",
                              (unsigned)ur, (unsigned)pr, (unsigned)vr);
                }
            }
        }
    }
    uint64_t cur = dev->tracked_device_bytes.load(std::memory_order_relaxed);
    dev->tracked_device_bytes.fetch_sub(std::min<uint64_t>(cur, (uint64_t)freed_size), std::memory_order_relaxed);
    dec_atomic_saturating(dev->live_device_usm_count);
    g_usm_free_epoch.fetch_add(1, std::memory_order_release);
    return true;
}

void low_va_reset_device(DeviceState* dev) {
    if (!dev) return;
    std::lock_guard<std::mutex> lk(dev->low_va_mu);
    for (auto& kv : dev->low_va_slabs) {
        LowVaSlab& slab = kv.second;
        if (dev->ze_ctx && slab.base) {
            zeVirtualMemUnmap(dev->ze_ctx, slab.base, slab.size);
            if (slab.phys) zePhysicalMemDestroy(dev->ze_ctx, slab.phys);
            zeVirtualMemFree(dev->ze_ctx, slab.base, slab.size);
        }
    }
    dev->low_va_slabs.clear();
    dev->low_va_chunks.clear();
}

bool low_va_device_alloc(DeviceState* dev, size_t bytes, void** out_ptr) {
    if (!out_ptr) return false;
    *out_ptr = nullptr;
    if (!dev || !low_va_alloc_enabled()) return false;

    const size_t page_sz = dev->vmm_page_size ? dev->vmm_page_size : kDefaultVmmPageSize;
    const size_t align = 256;
    size_t sub_sz = align_up(bytes == 0 ? 1 : bytes, align);
    if (sub_sz < align) sub_sz = align;

    void* result_ptr = nullptr;
    {
        std::lock_guard<std::mutex> lk(dev->low_va_mu);
        uintptr_t best_slab_key = 0;
        size_t best_off = 0;
        size_t best_len = SIZE_MAX;
        for (const auto& skv : dev->low_va_slabs) {
            const LowVaSlab& slab = skv.second;
            for (const auto& fb : slab.free_blocks) {
                if (fb.second >= sub_sz && fb.second < best_len) {
                    best_len = fb.second;
                    best_slab_key = skv.first;
                    best_off = fb.first;
                    if (fb.second == sub_sz) break;
                }
            }
            if (best_len == sub_sz) break;
        }

        if (best_slab_key == 0) {
            constexpr size_t kSmallSlab = 8ULL * 1024ULL * 1024ULL;
            constexpr size_t kDedicatedMin = 4ULL * 1024ULL * 1024ULL;
            size_t slab_sz = (bytes >= kDedicatedMin)
                ? align_up(sub_sz, page_sz)
                : std::max<size_t>(align_up(kSmallSlab, page_sz), align_up(sub_sz, page_sz));

            void* slab_base = nullptr;
            for (int attempt = 0; attempt < 16; ++attempt) {
                void* hint = reinterpret_cast<void*>(static_cast<uintptr_t>(dev->low_va_hint_cursor));
                dev->low_va_hint_cursor += 0x400000000ULL;
                slab_base = nullptr;
                ze_result_t rr = zeVirtualMemReserve(dev->ze_ctx, hint, slab_sz, &slab_base);
                if (rr == ZE_RESULT_SUCCESS && slab_base != nullptr &&
                    ((reinterpret_cast<uintptr_t>(slab_base) >> 63) == 0)) {
                    break;
                }
                if (rr == ZE_RESULT_SUCCESS && slab_base != nullptr) {
                    zeVirtualMemFree(dev->ze_ctx, slab_base, slab_sz);
                    slab_base = nullptr;
                }
            }
            if (!slab_base) return false;

            ze_physical_mem_desc_t pdesc = {};
            pdesc.stype = ZE_STRUCTURE_TYPE_PHYSICAL_MEM_DESC;
            pdesc.flags = ZE_PHYSICAL_MEM_FLAG_ALLOCATE_ON_DEVICE;
            pdesc.size = slab_sz;
            ze_physical_mem_handle_t hphys = nullptr;
            ze_result_t prc = zePhysicalMemCreate(dev->ze_ctx, dev->ze_device, &pdesc, &hphys);
            if (prc != ZE_RESULT_SUCCESS || !hphys) {
                zeVirtualMemFree(dev->ze_ctx, slab_base, slab_sz);
                return false;
            }
            ze_result_t mrc = zeVirtualMemMap(dev->ze_ctx, slab_base, slab_sz, hphys, 0,
                                              ZE_MEMORY_ACCESS_ATTRIBUTE_READWRITE);
            if (mrc != ZE_RESULT_SUCCESS) {
                zePhysicalMemDestroy(dev->ze_ctx, hphys);
                zeVirtualMemFree(dev->ze_ctx, slab_base, slab_sz);
                return false;
            }
            ze_result_t arc = zeVirtualMemSetAccessAttribute(dev->ze_ctx, slab_base, slab_sz,
                                                             ZE_MEMORY_ACCESS_ATTRIBUTE_READWRITE);
            if (arc != ZE_RESULT_SUCCESS) {
                A770_WARN("low_va zeVirtualMemSetAccessAttribute failed: 0x%x", (unsigned)arc);
            }

            LowVaSlab slab;
            slab.base = slab_base;
            slab.size = slab_sz;
            slab.phys = hphys;
            slab.device_index = dev->index;
            slab.free_blocks[0] = slab_sz;
            best_slab_key = reinterpret_cast<uintptr_t>(slab_base);
            best_off = 0;
            best_len = slab_sz;
            dev->low_va_slabs.emplace(best_slab_key, std::move(slab));
        }

        auto& slab = dev->low_va_slabs.find(best_slab_key)->second;
        auto fit = slab.free_blocks.find(best_off);
        if (fit == slab.free_blocks.end()) return false;
        const size_t full_len = fit->second;
        slab.free_blocks.erase(fit);
        if (full_len > sub_sz) {
            slab.free_blocks.emplace(best_off + sub_sz, full_len - sub_sz);
        }

        LowVaChunk ch;
        ch.slab_key = best_slab_key;
        ch.offset = best_off;
        ch.size = sub_sz;
        result_ptr = reinterpret_cast<void*>(best_slab_key + best_off);
        dev->low_va_chunks.emplace(reinterpret_cast<uintptr_t>(result_ptr), ch);
    }

    Runtime::instance().record_alloc(result_ptr, bytes == 0 ? 1 : bytes, sub_sz, A770_MEM_DEVICE,
                                     dev->index, nullptr, false);
    dev->tracked_device_bytes.fetch_add((uint64_t)sub_sz, std::memory_order_relaxed);
    dev->live_device_usm_count.fetch_add(1, std::memory_order_relaxed);
    *out_ptr = result_ptr;
    return true;
}

A770_CORE_API int a770_malloc_device(int device_index, size_t bytes, void** out_ptr) {
    if (!out_ptr) return CUDA_ERROR_INVALID_VALUE;
    *out_ptr = nullptr;
    auto& rt = Runtime::instance();
    int rc = rt.ensure_init();
    if (rc != CUDA_SUCCESS) return rc;
    DeviceState* dev = rt.get_device(device_index);
    if (!dev) return CUDA_ERROR_INVALID_DEVICE;

    if (low_va_device_alloc(dev, bytes, out_ptr)) {
        return CUDA_SUCCESS;
    }

    size_t alloc_bytes = bytes == 0 ? kDefaultMinAlign : align_up(bytes, kDefaultMinAlign);
    ze_device_mem_alloc_desc_t ddesc = {};
    ddesc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
    void* ptr = nullptr;
    ze_result_t res = zeMemAllocDevice(dev->ze_ctx, &ddesc, alloc_bytes, kDefaultMinAlign, dev->ze_device, &ptr);
    if (res != ZE_RESULT_SUCCESS) {
        // Emergency trim of default pool and retry once
        rt.trim_pool_internal(dev->default_pool, 0);
        res = zeMemAllocDevice(dev->ze_ctx, &ddesc, alloc_bytes, kDefaultMinAlign, dev->ze_device, &ptr);
        if (res != ZE_RESULT_SUCCESS) {
            return ze_to_status(res);
        }
    }
    *out_ptr = ptr;
    dev->tracked_device_bytes.fetch_add(alloc_bytes, std::memory_order_relaxed);
    dev->live_device_usm_count.fetch_add(1, std::memory_order_relaxed);
    rt.record_alloc(ptr, bytes == 0 ? 1 : bytes, alloc_bytes, A770_MEM_DEVICE, dev->index, nullptr, false);
    return CUDA_SUCCESS;
}

A770_CORE_API int a770_malloc_host(int device_index, size_t bytes, void** out_ptr) {
    if (!out_ptr) return CUDA_ERROR_INVALID_VALUE;
    *out_ptr = nullptr;
    auto& rt = Runtime::instance();
    int rc = rt.ensure_init();
    if (rc != CUDA_SUCCESS) return rc;
    DeviceState* dev = rt.get_device(device_index >= 0 ? device_index : rt.current_device_index());
    if (!dev) return CUDA_ERROR_INVALID_DEVICE;

    size_t alloc_bytes = bytes == 0 ? 64 : bytes;
    ze_host_mem_alloc_desc_t hdesc = {};
    hdesc.stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC;
    void* ptr = nullptr;
    ze_result_t res = zeMemAllocHost(dev->ze_ctx, &hdesc, alloc_bytes, 64, &ptr);
    if (res != ZE_RESULT_SUCCESS) return ze_to_status(res);
    *out_ptr = ptr;
    dev->live_host_usm_count.fetch_add(1, std::memory_order_relaxed);
    rt.record_alloc(ptr, alloc_bytes, alloc_bytes, A770_MEM_HOST, dev->index, nullptr, false);
    return CUDA_SUCCESS;
}

A770_CORE_API int a770_malloc_shared(int device_index, size_t bytes, void** out_ptr) {
    if (!out_ptr) return CUDA_ERROR_INVALID_VALUE;
    *out_ptr = nullptr;
    auto& rt = Runtime::instance();
    int rc = rt.ensure_init();
    if (rc != CUDA_SUCCESS) return rc;
    DeviceState* dev = rt.get_device(device_index >= 0 ? device_index : rt.current_device_index());
    if (!dev) return CUDA_ERROR_INVALID_DEVICE;

    size_t alloc_bytes = bytes == 0 ? kDefaultMinAlign : align_up(bytes, kDefaultMinAlign);
    ze_device_mem_alloc_desc_t ddesc = {};
    ddesc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
    ze_host_mem_alloc_desc_t hdesc = {};
    hdesc.stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC;
    void* ptr = nullptr;
    ze_result_t res = zeMemAllocShared(dev->ze_ctx, &ddesc, &hdesc, alloc_bytes, kDefaultMinAlign, dev->ze_device, &ptr);
    if (res != ZE_RESULT_SUCCESS) return ze_to_status(res);
    *out_ptr = ptr;
    dev->live_shared_usm_count.fetch_add(1, std::memory_order_relaxed);
    rt.record_alloc(ptr, bytes == 0 ? 1 : bytes, alloc_bytes, A770_MEM_SHARED, dev->index, nullptr, false);
    return CUDA_SUCCESS;
}

A770_CORE_API int a770_malloc_device_async(size_t bytes, a770_stream_t stream, void** out_ptr) {
    if (!out_ptr) return CUDA_ERROR_INVALID_VALUE;
    *out_ptr = nullptr;
    auto& rt = Runtime::instance();
    int rc = rt.ensure_init();
    if (rc != CUDA_SUCCESS) return rc;
    a770_stream_t s = resolve_stream(rt, stream);
    if (!s) return CUDA_ERROR_INVALID_DEVICE;
    DeviceState* dev = rt.get_device(s->device_index);
    if (!dev) return CUDA_ERROR_INVALID_DEVICE;

    size_t bucket = bucket_size_for(bytes);
    a770_mempool_s* pool = dev->default_pool;
    if (pool) {
        std::lock_guard<std::mutex> lk(pool->mu);
        auto it = pool->free_buckets.find(bucket);
        if (it != pool->free_buckets.end() && !it->second.empty()) {
            auto& vec = it->second;
            for (int i = static_cast<int>(vec.size()) - 1; i >= 0; --i) {
                const PoolBlock& cand = vec[static_cast<size_t>(i)];
                bool ready = (cand.last_stream == nullptr || cand.last_stream == s);
                if (!ready && cand.last_stream) {
                    if (cand.last_stream->query_status_nonblocking() == 0) {
                        ready = true;
                    }
                }
                if (ready) {
                    void* ptr = cand.ptr;
                    size_t alloc_sz = cand.alloc_size;
                    vec.erase(vec.begin() + i);
                    if (pool->total_cached_bytes >= alloc_sz) pool->total_cached_bytes -= alloc_sz;
                    else pool->total_cached_bytes = 0;
                    if (vec.empty()) pool->free_buckets.erase(it);
                    *out_ptr = ptr;
                    rt.record_alloc(ptr, bytes == 0 ? 1 : bytes, alloc_sz, A770_MEM_DEVICE, dev->index, pool, false);
                    return CUDA_SUCCESS;
                }
            }
        }
    }

    // Pool miss -> allocate bucket-sized block for future reuse
    ze_device_mem_alloc_desc_t ddesc = {};
    ddesc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
    void* ptr = nullptr;
    ze_result_t res = zeMemAllocDevice(dev->ze_ctx, &ddesc, bucket, kDefaultMinAlign, dev->ze_device, &ptr);
    if (res != ZE_RESULT_SUCCESS) {
        rt.trim_pool_internal(pool, 0);
        res = zeMemAllocDevice(dev->ze_ctx, &ddesc, bucket, kDefaultMinAlign, dev->ze_device, &ptr);
        if (res != ZE_RESULT_SUCCESS) {
            return ze_to_status(res);
        }
    }
    *out_ptr = ptr;
    dev->tracked_device_bytes.fetch_add(bucket, std::memory_order_relaxed);
    dev->live_device_usm_count.fetch_add(1, std::memory_order_relaxed);
    rt.record_alloc(ptr, bytes == 0 ? 1 : bytes, bucket, A770_MEM_DEVICE, dev->index, pool, false);
    return CUDA_SUCCESS;
}

A770_CORE_API int a770_free(void* ptr) {
    if (!ptr) return CUDA_SUCCESS;
    auto& rt = Runtime::instance();
    if (!rt.initialized.load(std::memory_order_acquire)) return CUDA_SUCCESS;

    AllocRecord rec;
    if (!rt.erase_alloc(ptr, rec)) {
        // Fallback: try freeing from active device context if recognized by L0
        a770_ptr_info_t info;
        rt.query_pointer_impl(ptr, &info);
        if (info.kind != A770_MEM_UNKNOWN && info.base_ptr == ptr) {
            DeviceState* dev = rt.get_device(info.device_index);
            if (dev) {
                if (low_va_is_tracked(dev, ptr)) {
                    if (dev->default_stream) dev->default_stream->sync_full();
                    low_va_free_chunk(dev, ptr);
                    return CUDA_SUCCESS;
                }
                ze_result_t res = zeMemFree(dev->ze_ctx, ptr);
                g_usm_free_epoch.fetch_add(1, std::memory_order_release);
                return ze_to_status(res);
            }
        }
        return CUDA_SUCCESS;
    }

    if (rec.host_registered) {
        return CUDA_SUCCESS;
    }

    DeviceState* dev = rt.get_device(rec.device_index);
    if (!dev) return CUDA_ERROR_INVALID_DEVICE;

    if (rec.kind == A770_MEM_DEVICE && low_va_is_tracked(dev, rec.base_ptr)) {
        if (dev->default_stream) dev->default_stream->sync_full();
        low_va_free_chunk(dev, rec.base_ptr);
        return CUDA_SUCCESS;
    }

    ze_result_t res = zeMemFree(dev->ze_ctx, rec.base_ptr);
    if (rec.kind == A770_MEM_DEVICE) {
        uint64_t cur = dev->tracked_device_bytes.load(std::memory_order_relaxed);
        dev->tracked_device_bytes.fetch_sub(std::min<uint64_t>(cur, rec.alloc_size), std::memory_order_relaxed);
        dec_atomic_saturating(dev->live_device_usm_count);
    } else if (rec.kind == A770_MEM_HOST) {
        dec_atomic_saturating(dev->live_host_usm_count);
    } else if (rec.kind == A770_MEM_SHARED) {
        dec_atomic_saturating(dev->live_shared_usm_count);
    }
    g_usm_free_epoch.fetch_add(1, std::memory_order_release);
    return ze_to_status(res);
}

A770_CORE_API int a770_free_async(void* ptr, a770_stream_t stream) {
    if (!ptr) return CUDA_SUCCESS;
    auto& rt = Runtime::instance();
    if (!rt.initialized.load(std::memory_order_acquire)) return CUDA_SUCCESS;

    AllocRecord rec;
    if (!rt.erase_alloc(ptr, rec)) {
        return CUDA_SUCCESS;
    }
    if (rec.host_registered) {
        return CUDA_SUCCESS;
    }

    DeviceState* dev = rt.get_device(rec.device_index);
    if (!dev) return CUDA_ERROR_INVALID_DEVICE;

    if (rec.kind == A770_MEM_DEVICE && low_va_is_tracked(dev, rec.base_ptr)) {
        a770_stream_t s = resolve_stream(rt, stream, dev->index);
        if (s) s->sync_full();
        low_va_free_chunk(dev, rec.base_ptr);
        return CUDA_SUCCESS;
    }

    if (rec.kind == A770_MEM_DEVICE) {
        a770_mempool_s* pool = rec.pool ? rec.pool : dev->default_pool;
        if (pool) {
            size_t bucket = bucket_size_for(rec.alloc_size);
            // Only recycle blocks whose actual allocation matches bucket size
            if (rec.alloc_size == bucket) {
                a770_stream_t s = resolve_stream(rt, stream, dev->index);
                std::lock_guard<std::mutex> lk(pool->mu);
                pool->free_buckets[bucket].push_back({rec.base_ptr, rec.alloc_size, s});
                pool->total_cached_bytes += rec.alloc_size;
                return CUDA_SUCCESS;
            }
        }
    }

    // Non-poolable block: synchronize stream safely then free
    a770_stream_t s = resolve_stream(rt, stream, dev->index);
    if (s) {
        s->sync_full();
    }
    ze_result_t res = zeMemFree(dev->ze_ctx, rec.base_ptr);
    if (rec.kind == A770_MEM_DEVICE) {
        uint64_t cur = dev->tracked_device_bytes.load(std::memory_order_relaxed);
        dev->tracked_device_bytes.fetch_sub(std::min<uint64_t>(cur, rec.alloc_size), std::memory_order_relaxed);
        dec_atomic_saturating(dev->live_device_usm_count);
    } else if (rec.kind == A770_MEM_HOST) {
        dec_atomic_saturating(dev->live_host_usm_count);
    } else if (rec.kind == A770_MEM_SHARED) {
        dec_atomic_saturating(dev->live_shared_usm_count);
    }
    g_usm_free_epoch.fetch_add(1, std::memory_order_release);
    return ze_to_status(res);
}

A770_CORE_API int a770_query_pointer(const void* ptr, a770_ptr_info_t* out_info) {
    auto& rt = Runtime::instance();
    if (rt.ensure_init() != CUDA_SUCCESS) {
        if (out_info) *out_info = {A770_MEM_UNKNOWN, nullptr, 0, -1};
        return CUDA_ERROR_NOT_INITIALIZED;
    }
    return rt.query_pointer_impl(ptr, out_info);
}

A770_CORE_API int a770_host_register(void* ptr, size_t bytes, unsigned int /*flags*/) {
    if (!ptr || bytes == 0) return CUDA_ERROR_INVALID_VALUE;
    auto& rt = Runtime::instance();
    int rc = rt.ensure_init();
    if (rc != CUDA_SUCCESS) return rc;
    int didx = rt.current_device_index();
    rt.record_alloc(ptr, bytes, bytes, A770_MEM_HOST, didx, nullptr, true);
    return CUDA_SUCCESS;
}

A770_CORE_API int a770_host_unregister(void* ptr) {
    if (!ptr) return CUDA_SUCCESS;
    auto& rt = Runtime::instance();
    AllocRecord rec;
    rt.erase_alloc(ptr, rec);
    return CUDA_SUCCESS;
}

A770_CORE_API int a770_mem_prefetch_async(const void* ptr, size_t bytes, int device_index, a770_stream_t stream) {
    if (!ptr || bytes == 0) return CUDA_SUCCESS;
    auto& rt = Runtime::instance();
    int rc = rt.ensure_init();
    if (rc != CUDA_SUCCESS) return rc;
    a770_stream_t s = resolve_stream(rt, stream, device_index);
    if (!s) return CUDA_ERROR_INVALID_DEVICE;
    DeviceState* dev = rt.get_device(device_index >= 0 ? device_index : s->device_index);
    if (!dev) return CUDA_ERROR_INVALID_DEVICE;

    ze_result_t res;
    {
        std::lock_guard<std::mutex> lk(s->ring_mu);
        ze_command_list_handle_t cl;
        res = s->prepare_append_locked(cl);
        if (res != ZE_RESULT_SUCCESS) return ze_to_status(res);
        res = zeCommandListAppendMemoryPrefetch(cl, ptr, bytes);
        if (res == ZE_RESULT_SUCCESS) {
            s->note_appended_locked();
        }
    }
    if (res != ZE_RESULT_SUCCESS && res != ZE_RESULT_ERROR_UNSUPPORTED_FEATURE) {
        return ze_to_status(res);
    }
    return CUDA_SUCCESS;
}

/* Virtual Memory Management */
A770_CORE_API size_t a770_vmm_granularity(int device_index) {
    auto& rt = Runtime::instance();
    if (rt.ensure_init() != CUDA_SUCCESS) return kDefaultVmmPageSize;
    DeviceState* dev = rt.get_device(device_index >= 0 ? device_index : rt.current_device_index());
    if (!dev) return kDefaultVmmPageSize;
    size_t page_sz = 0;
    if (zeVirtualMemQueryPageSize(dev->ze_ctx, dev->ze_device, 0, &page_sz) == ZE_RESULT_SUCCESS && page_sz > 0) {
        dev->vmm_page_size = page_sz;
        return page_sz;
    }
    return dev->vmm_page_size;
}

A770_CORE_API int a770_vmm_reserve(void** out_ptr, size_t size, size_t alignment, void* addr_hint) {
    if (!out_ptr || size == 0) return CUDA_ERROR_INVALID_VALUE;
    *out_ptr = nullptr;
    auto& rt = Runtime::instance();
    int rc = rt.ensure_init();
    if (rc != CUDA_SUCCESS) return rc;
    int didx = rt.current_device_index();
    DeviceState* dev = rt.get_device(didx);
    if (!dev) return CUDA_ERROR_INVALID_DEVICE;

    size_t page_sz = dev->vmm_page_size ? dev->vmm_page_size : kDefaultVmmPageSize;
    size_t aligned_sz = align_up(size, page_sz);
    size_t aligned_hint = alignment > page_sz ? alignment : page_sz;
    (void)aligned_hint;

    void* ptr = nullptr;
    ze_result_t res = zeVirtualMemReserve(dev->ze_ctx, addr_hint, aligned_sz, &ptr);
    if (res != ZE_RESULT_SUCCESS) return ze_to_status(res);

    *out_ptr = ptr;
    std::lock_guard<std::mutex> lk(rt.vmm_mu);
    rt.vmm_reservations[reinterpret_cast<uintptr_t>(ptr)] = {ptr, aligned_sz, dev->index};
    return CUDA_SUCCESS;
}

A770_CORE_API int a770_vmm_release(void* ptr, size_t size) {
    if (!ptr) return CUDA_SUCCESS;
    auto& rt = Runtime::instance();
    int rc = rt.ensure_init();
    if (rc != CUDA_SUCCESS) return rc;

    int didx = rt.current_device_index();
    size_t rel_sz = size;
    {
        std::lock_guard<std::mutex> lk(rt.vmm_mu);
        auto it = rt.vmm_reservations.find(reinterpret_cast<uintptr_t>(ptr));
        if (it != rt.vmm_reservations.end()) {
            didx = it->second.device_index;
            if (rel_sz == 0) rel_sz = it->second.size;
            rt.vmm_reservations.erase(it);
        }
    }
    DeviceState* dev = rt.get_device(didx);
    if (!dev) return CUDA_ERROR_INVALID_DEVICE;
    ze_result_t res = zeVirtualMemFree(dev->ze_ctx, ptr, align_up(rel_sz, dev->vmm_page_size));
    return ze_to_status(res);
}

A770_CORE_API int a770_vmm_create(int device_index, size_t size, uint64_t* out_handle) {
    if (!out_handle || size == 0) return CUDA_ERROR_INVALID_VALUE;
    *out_handle = 0;
    auto& rt = Runtime::instance();
    int rc = rt.ensure_init();
    if (rc != CUDA_SUCCESS) return rc;
    DeviceState* dev = rt.get_device(device_index >= 0 ? device_index : rt.current_device_index());
    if (!dev) return CUDA_ERROR_INVALID_DEVICE;

    size_t aligned_sz = align_up(size, dev->vmm_page_size);
    ze_physical_mem_desc_t pdesc = {};
    pdesc.stype = ZE_STRUCTURE_TYPE_PHYSICAL_MEM_DESC;
    pdesc.flags = ZE_PHYSICAL_MEM_FLAG_ALLOCATE_ON_DEVICE;
    pdesc.size = aligned_sz;

    ze_physical_mem_handle_t hphys = nullptr;
    ze_result_t res = zePhysicalMemCreate(dev->ze_ctx, dev->ze_device, &pdesc, &hphys);
    if (res != ZE_RESULT_SUCCESS) return ze_to_status(res);

    std::lock_guard<std::mutex> lk(rt.vmm_mu);
    uint64_t id = rt.next_vmm_handle++;
    rt.vmm_handles[id] = {dev->ze_ctx, hphys, aligned_sz, dev->index};
    *out_handle = id;
    return CUDA_SUCCESS;
}

A770_CORE_API int a770_vmm_destroy(uint64_t handle) {
    if (handle == 0) return CUDA_ERROR_INVALID_HANDLE;
    auto& rt = Runtime::instance();
    VmmPhysicalObj obj;
    {
        std::lock_guard<std::mutex> lk(rt.vmm_mu);
        auto it = rt.vmm_handles.find(handle);
        if (it == rt.vmm_handles.end()) return CUDA_ERROR_INVALID_HANDLE;
        obj = it->second;
        rt.vmm_handles.erase(it);
    }
    ze_result_t res = zePhysicalMemDestroy(obj.ze_ctx, obj.ze_phys);
    return ze_to_status(res);
}

A770_CORE_API int a770_vmm_map(void* ptr, size_t size, size_t offset, uint64_t handle) {
    if (!ptr || size == 0 || handle == 0) return CUDA_ERROR_INVALID_VALUE;
    auto& rt = Runtime::instance();
    int rc = rt.ensure_init();
    if (rc != CUDA_SUCCESS) return rc;

    VmmPhysicalObj obj;
    {
        std::lock_guard<std::mutex> lk(rt.vmm_mu);
        auto it = rt.vmm_handles.find(handle);
        if (it == rt.vmm_handles.end()) return CUDA_ERROR_INVALID_HANDLE;
        obj = it->second;
    }

    DeviceState* dev = rt.get_device(obj.device_index);
    size_t page_sz = dev ? dev->vmm_page_size : kDefaultVmmPageSize;
    size_t aligned_sz = align_up(size, page_sz);

    ze_result_t res = zeVirtualMemMap(obj.ze_ctx, ptr, aligned_sz, obj.ze_phys, offset,
                                      ZE_MEMORY_ACCESS_ATTRIBUTE_READWRITE);
    if (res != ZE_RESULT_SUCCESS) return ze_to_status(res);

    ze_result_t ares = zeVirtualMemSetAccessAttribute(obj.ze_ctx, ptr, aligned_sz,
                                                      ZE_MEMORY_ACCESS_ATTRIBUTE_READWRITE);
    if (ares != ZE_RESULT_SUCCESS) {
        A770_WARN("zeVirtualMemSetAccessAttribute failed: 0x%x", (unsigned)ares);
    }
    if (DeviceState* map_dev = rt.get_device(obj.device_index)) {
        map_dev->live_device_usm_count.fetch_add(1, std::memory_order_relaxed);
    }
    rt.record_alloc(ptr, aligned_sz, aligned_sz, A770_MEM_DEVICE, obj.device_index, nullptr, false);
    return CUDA_SUCCESS;
}

A770_CORE_API int a770_vmm_unmap(void* ptr, size_t size) {
    if (!ptr || size == 0) return CUDA_ERROR_INVALID_VALUE;
    auto& rt = Runtime::instance();
    int rc = rt.ensure_init();
    if (rc != CUDA_SUCCESS) return rc;

    int didx = rt.current_device_index();
    {
        std::lock_guard<std::mutex> lk(rt.vmm_mu);
        uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
        for (const auto& kv : rt.vmm_reservations) {
            uintptr_t base = kv.first;
            if (addr >= base && addr < base + kv.second.size) {
                didx = kv.second.device_index;
                break;
            }
        }
    }
    DeviceState* dev = rt.get_device(didx);
    if (!dev) return CUDA_ERROR_INVALID_DEVICE;

    AllocRecord rec;
    if (rt.erase_alloc(ptr, rec) && rec.kind == A770_MEM_DEVICE) {
        dec_atomic_saturating(dev->live_device_usm_count);
    }

    size_t aligned_sz = align_up(size, dev->vmm_page_size);
    ze_result_t res = zeVirtualMemUnmap(dev->ze_ctx, ptr, aligned_sz);
    g_usm_free_epoch.fetch_add(1, std::memory_order_release);
    return ze_to_status(res);
}

/* Memory pools */
A770_CORE_API int a770_mempool_get_default(int device_index, a770_mempool_t* out_pool) {
    if (!out_pool) return CUDA_ERROR_INVALID_VALUE;
    auto& rt = Runtime::instance();
    int rc = rt.ensure_init();
    if (rc != CUDA_SUCCESS) return rc;
    DeviceState* dev = rt.get_device(device_index);
    if (!dev) return CUDA_ERROR_INVALID_DEVICE;
    *out_pool = dev->default_pool;
    return CUDA_SUCCESS;
}

A770_CORE_API int a770_mempool_create(int device_index, a770_mempool_t* out_pool) {
    if (!out_pool) return CUDA_ERROR_INVALID_VALUE;
    auto& rt = Runtime::instance();
    int rc = rt.ensure_init();
    if (rc != CUDA_SUCCESS) return rc;
    DeviceState* dev = rt.get_device(device_index);
    if (!dev) return CUDA_ERROR_INVALID_DEVICE;

    auto* p = new a770_mempool_s();
    p->device_index = dev->index;
    p->is_default = false;
    {
        std::lock_guard<std::mutex> lk(dev->pools_mu);
        dev->owned_pools.push_back(p);
    }
    *out_pool = p;
    return CUDA_SUCCESS;
}

A770_CORE_API int a770_mempool_destroy(a770_mempool_t pool) {
    if (!pool) return CUDA_SUCCESS;
    if (pool->is_default) return CUDA_SUCCESS;
    auto& rt = Runtime::instance();
    DeviceState* dev = rt.get_device(pool->device_index);
    if (!dev) return CUDA_ERROR_INVALID_DEVICE;

    rt.trim_pool_internal(pool, 0);
    {
        std::lock_guard<std::mutex> lk(dev->pools_mu);
        auto it = std::find(dev->owned_pools.begin(), dev->owned_pools.end(), pool);
        if (it != dev->owned_pools.end()) dev->owned_pools.erase(it);
    }
    delete pool;
    return CUDA_SUCCESS;
}

A770_CORE_API int a770_mempool_trim(a770_mempool_t pool, size_t min_bytes_to_keep) {
    if (!pool) return CUDA_ERROR_INVALID_HANDLE;
    Runtime::instance().trim_pool_internal(pool, min_bytes_to_keep);
    return CUDA_SUCCESS;
}

/* Copies & Memset */
A770_CORE_API int a770_memcpy(void* dst, const void* src, size_t bytes, int kind) {
    if (bytes == 0) return CUDA_SUCCESS;
    if (!dst || !src) return CUDA_ERROR_INVALID_VALUE;
    auto& rt = Runtime::instance();
    int rc = rt.ensure_init();
    if (rc != CUDA_SUCCESS) return rc;

    a770_ptr_info_t dinfo, sinfo;
    int didx = infer_device_for_copy(rt, dst, src, dinfo, sinfo);

    bool dst_usm = (dinfo.kind != A770_MEM_UNKNOWN);
    bool src_usm = (sinfo.kind != A770_MEM_UNKNOWN);
    if (!dst_usm && !src_usm && (kind == cudaMemcpyHostToHost || kind == cudaMemcpyDefault)) {
        std::memcpy(dst, src, bytes);
        return CUDA_SUCCESS;
    }

    DeviceState* dev = rt.get_device(didx);
    if (!dev || !dev->default_stream) return CUDA_ERROR_INVALID_DEVICE;

    /* Honor CUDA legacy default-stream implicit sync with any pending ring batches */
    if (dev->default_stream->has_unflushed_or_inflight.load(std::memory_order_acquire)) {
        dev->default_stream->sync_full();
    }
    if (dev->owned_streams.size() > 1) {
        std::vector<a770_stream_s*> snapshot;
        {
            std::lock_guard<std::mutex> lk(dev->streams_mu);
            snapshot = dev->owned_streams;
        }
        for (auto* os : snapshot) {
            if (os && os != dev->default_stream &&
                os->has_unflushed_or_inflight.load(std::memory_order_acquire)) {
                os->sync_full();
            }
        }
    }

    EventSlot ev;
    if (!dev->events.acquire(dev->ze_ctx, dev->ze_device, dev->index, false, ev)) {
        ze_result_t res = zeCommandListAppendMemoryCopy(dev->default_stream->cmdlist, dst, src, bytes, nullptr, 0, nullptr);
        if (res != ZE_RESULT_SUCCESS) return ze_to_status(res);
        return ze_to_status(zeCommandListHostSynchronize(dev->default_stream->cmdlist, UINT64_MAX));
    }

    ze_result_t res = zeCommandListAppendMemoryCopy(dev->default_stream->cmdlist, dst, src, bytes, ev.ze_ev, 0, nullptr);
    if (res == ZE_RESULT_SUCCESS) {
        res = zeEventHostSynchronize(ev.ze_ev, UINT64_MAX);
    }
    dev->events.release(ev);
    return ze_to_status(res);
}

A770_CORE_API int a770_memcpy_async(void* dst, const void* src, size_t bytes, int kind, a770_stream_t stream) {
    if (bytes == 0) return CUDA_SUCCESS;
    if (!dst || !src) return CUDA_ERROR_INVALID_VALUE;
    auto& rt = Runtime::instance();
    int rc = rt.ensure_init();
    if (rc != CUDA_SUCCESS) return rc;

    a770_ptr_info_t dinfo, sinfo;
    int didx = infer_device_for_copy(rt, dst, src, dinfo, sinfo);
    bool dst_usm = (dinfo.kind != A770_MEM_UNKNOWN);
    bool src_usm = (sinfo.kind != A770_MEM_UNKNOWN);
    if (!dst_usm && !src_usm && (kind == cudaMemcpyHostToHost || kind == cudaMemcpyDefault)) {
        std::memcpy(dst, src, bytes);
        return CUDA_SUCCESS;
    }

    a770_stream_t s = resolve_stream(rt, stream, didx);
    if (!s || !s->cmdlist) return CUDA_ERROR_INVALID_DEVICE;

    if (!s->use_batch_ring) {
        ze_result_t res = zeCommandListAppendMemoryCopy(s->cmdlist, dst, src, bytes, nullptr, 0, nullptr);
        if (res == ZE_RESULT_SUCCESS && bytes <= 65536 && (!s->in_order || force_launch_barrier_enabled())) {
            zeCommandListAppendBarrier(s->cmdlist, nullptr, 0, nullptr);
        }
        return ze_to_status(res);
    }

    /* Ring-batched async copy:
     * - USM <-> USM (D2D, Pinned H2D, Pinned D2H): append directly into ring_cl!
     * - Unpinned stack/pageable H2D <= 64 KB: snapshot into pinned stage_host_buf and append USM copy into ring_cl!
     * - Large pageable H2D (> 64 KB) or pageable D2H: sync stream and copy synchronously (CUDA pageable spec). */
    s->drain_sycl_before_ring();
    if (dst_usm && src_usm) {
        std::lock_guard<std::mutex> lk(s->ring_mu);
        ze_command_list_handle_t cl;
        ze_result_t res = s->prepare_append_locked(cl);
        if (res != ZE_RESULT_SUCCESS) return ze_to_status(res);
        res = zeCommandListAppendMemoryCopy(cl, dst, src, bytes, nullptr, 0, nullptr);
        if (res == ZE_RESULT_SUCCESS) {
            if (force_launch_barrier_enabled()) zeCommandListAppendBarrier(cl, nullptr, 0, nullptr);
            s->note_appended_locked();
        }
        return ze_to_status(res);
    }

    if (dst_usm && !src_usm && bytes <= 65536 && s->stage_host_buf) {
        std::lock_guard<std::mutex> lk(s->ring_mu);
        size_t aligned = align_up(bytes, 64);
        if (s->stage_offset + aligned > a770_stream_s::kStageBufBytes) {
            s->flush_ring_locked();
            if (s->in_flight_count > 0 && s->cmdq) {
                zeCommandQueueSynchronize(s->cmdq, UINT64_MAX);
                for (int r = 0; r < a770_stream_s::kRingSlots; ++r) {
                    if (s->ring_in_flight[r]) {
                        zeCommandListReset(s->ring_cl[r]);
                        s->ring_in_flight[r] = false;
                    }
                }
                s->in_flight_count = 0;
            }
            s->stage_offset = 0;
            s->update_active_flag_locked();
        }
        uint8_t* stage_ptr = s->stage_host_buf + s->stage_offset;
        std::memcpy(stage_ptr, src, bytes);
        s->stage_offset += aligned;

        ze_command_list_handle_t cl;
        ze_result_t res = s->prepare_append_locked(cl);
        if (res != ZE_RESULT_SUCCESS) return ze_to_status(res);
        res = zeCommandListAppendMemoryCopy(cl, dst, stage_ptr, bytes, nullptr, 0, nullptr);
        if (res == ZE_RESULT_SUCCESS) {
            if (force_launch_barrier_enabled()) zeCommandListAppendBarrier(cl, nullptr, 0, nullptr);
            s->note_appended_locked();
        }
        return ze_to_status(res);
    }

    /* Pageable D2H or >64 KB pageable H2D: synchronize stream and execute blocking copy */
    s->sync_full();
    DeviceState* dev = rt.get_device(s->device_index);
    EventSlot ev;
    if (dev && dev->events.acquire(dev->ze_ctx, dev->ze_device, dev->index, false, ev)) {
        ze_result_t res = zeCommandListAppendMemoryCopy(s->cmdlist, dst, src, bytes, ev.ze_ev, 0, nullptr);
        if (res == ZE_RESULT_SUCCESS) res = zeEventHostSynchronize(ev.ze_ev, UINT64_MAX);
        dev->events.release(ev);
        return ze_to_status(res);
    }
    ze_result_t res = zeCommandListAppendMemoryCopy(s->cmdlist, dst, src, bytes, nullptr, 0, nullptr);
    if (res == ZE_RESULT_SUCCESS) res = zeCommandListHostSynchronize(s->cmdlist, UINT64_MAX);
    return ze_to_status(res);
}

A770_CORE_API int a770_memcpy_2d_async(void* dst, size_t dpitch, const void* src, size_t spitch,
                                       size_t width, size_t height, int kind, a770_stream_t stream) {
    if (width == 0 || height == 0) return CUDA_SUCCESS;
    if (!dst || !src) return CUDA_ERROR_INVALID_VALUE;
    if (width > dpitch || width > spitch) return CUDA_ERROR_INVALID_VALUE;

    auto& rt = Runtime::instance();
    int rc = rt.ensure_init();
    if (rc != CUDA_SUCCESS) return rc;

    a770_ptr_info_t dinfo, sinfo;
    int didx = infer_device_for_copy(rt, dst, src, dinfo, sinfo);
    bool dst_usm = (dinfo.kind != A770_MEM_UNKNOWN);
    bool src_usm = (sinfo.kind != A770_MEM_UNKNOWN);

    if (!dst_usm && !src_usm && (kind == cudaMemcpyHostToHost || kind == cudaMemcpyDefault)) {
        auto* d = static_cast<uint8_t*>(dst);
        const auto* s = static_cast<const uint8_t*>(src);
        for (size_t r = 0; r < height; ++r) {
            std::memcpy(d + r * dpitch, s + r * spitch, width);
        }
        return CUDA_SUCCESS;
    }

    a770_stream_t st = resolve_stream(rt, stream, didx);
    if (!st || !st->cmdlist) return CUDA_ERROR_INVALID_DEVICE;

    const bool both_usm = dst_usm && src_usm;
    if (!both_usm && st->use_batch_ring) {
        st->sync_full();
    }

    if (dpitch <= UINT32_MAX && spitch <= UINT32_MAX && width <= UINT32_MAX && height <= UINT32_MAX) {
        ze_copy_region_t reg = {};
        reg.originX = 0;
        reg.originY = 0;
        reg.originZ = 0;
        reg.width = static_cast<uint32_t>(width);
        reg.height = static_cast<uint32_t>(height);
        reg.depth = 0; // 2D copy
        if (both_usm && st->use_batch_ring) {
            std::lock_guard<std::mutex> lk(st->ring_mu);
            ze_command_list_handle_t cl;
            ze_result_t res = st->prepare_append_locked(cl);
            if (res != ZE_RESULT_SUCCESS) return ze_to_status(res);
            res = zeCommandListAppendMemoryCopyRegion(
                cl, dst, &reg, static_cast<uint32_t>(dpitch), 0,
                src, &reg, static_cast<uint32_t>(spitch), 0,
                nullptr, 0, nullptr);
            if (res == ZE_RESULT_SUCCESS) st->note_appended_locked();
            return ze_to_status(res);
        }
        ze_result_t res = zeCommandListAppendMemoryCopyRegion(
            st->cmdlist, dst, &reg, static_cast<uint32_t>(dpitch), 0,
            src, &reg, static_cast<uint32_t>(spitch), 0,
            nullptr, 0, nullptr);
        if (!both_usm && st->use_batch_ring && res == ZE_RESULT_SUCCESS) {
            res = zeCommandListHostSynchronize(st->cmdlist, UINT64_MAX);
        }
        return ze_to_status(res);
    }

    // >4GB pitch fallback: row-by-row async copies
    auto* d = static_cast<uint8_t*>(dst);
    const auto* s = static_cast<const uint8_t*>(src);
    for (size_t r = 0; r < height; ++r) {
        int rrc = a770_memcpy_async(d + r * dpitch, s + r * spitch, width, kind, st);
        if (rrc != CUDA_SUCCESS) return rrc;
    }
    return CUDA_SUCCESS;
}

A770_CORE_API int a770_memset_async(void* dst, uint8_t val, size_t bytes, a770_stream_t stream) {
    if (bytes == 0) return CUDA_SUCCESS;
    if (!dst) return CUDA_ERROR_INVALID_VALUE;
    auto& rt = Runtime::instance();
    int rc = rt.ensure_init();
    if (rc != CUDA_SUCCESS) return rc;

    a770_ptr_info_t info;
    rt.query_pointer_impl(dst, &info);
    a770_stream_t s = resolve_stream(rt, stream, info.device_index);
    if (!s || !s->cmdlist) return CUDA_ERROR_INVALID_DEVICE;
    s->drain_sycl_before_ring();
    std::lock_guard<std::mutex> lk(s->ring_mu);
    ze_command_list_handle_t cl;
    ze_result_t res = s->prepare_append_locked(cl);
    if (res != ZE_RESULT_SUCCESS) return ze_to_status(res);
    res = zeCommandListAppendMemoryFill(cl, dst, &val, sizeof(val), bytes, nullptr, 0, nullptr);
    if (res == ZE_RESULT_SUCCESS) {
        if (!s->in_order || force_launch_barrier_enabled()) {
            zeCommandListAppendBarrier(cl, nullptr, 0, nullptr);
        }
        s->note_appended_locked();
    }
    return ze_to_status(res);
}

A770_CORE_API int a770_memset_d16_async(void* dst, uint16_t val, size_t count, a770_stream_t stream) {
    if (count == 0) return CUDA_SUCCESS;
    if (!dst) return CUDA_ERROR_INVALID_VALUE;
    auto& rt = Runtime::instance();
    int rc = rt.ensure_init();
    if (rc != CUDA_SUCCESS) return rc;

    a770_ptr_info_t info;
    rt.query_pointer_impl(dst, &info);
    a770_stream_t s = resolve_stream(rt, stream, info.device_index);
    if (!s || !s->cmdlist) return CUDA_ERROR_INVALID_DEVICE;
    s->drain_sycl_before_ring();
    std::lock_guard<std::mutex> lk(s->ring_mu);
    ze_command_list_handle_t cl;
    ze_result_t res = s->prepare_append_locked(cl);
    if (res != ZE_RESULT_SUCCESS) return ze_to_status(res);
    res = zeCommandListAppendMemoryFill(cl, dst, &val, sizeof(val), count * sizeof(uint16_t), nullptr, 0, nullptr);
    if (res == ZE_RESULT_SUCCESS) {
        if (!s->in_order || force_launch_barrier_enabled()) {
            zeCommandListAppendBarrier(cl, nullptr, 0, nullptr);
        }
        s->note_appended_locked();
    }
    return ze_to_status(res);
}

A770_CORE_API int a770_memset_d32_async(void* dst, uint32_t val, size_t count, a770_stream_t stream) {
    if (count == 0) return CUDA_SUCCESS;
    if (!dst) return CUDA_ERROR_INVALID_VALUE;
    auto& rt = Runtime::instance();
    int rc = rt.ensure_init();
    if (rc != CUDA_SUCCESS) return rc;

    a770_ptr_info_t info;
    rt.query_pointer_impl(dst, &info);
    a770_stream_t s = resolve_stream(rt, stream, info.device_index);
    if (!s || !s->cmdlist) return CUDA_ERROR_INVALID_DEVICE;
    s->drain_sycl_before_ring();
    std::lock_guard<std::mutex> lk(s->ring_mu);
    ze_command_list_handle_t cl;
    ze_result_t res = s->prepare_append_locked(cl);
    if (res != ZE_RESULT_SUCCESS) return ze_to_status(res);
    res = zeCommandListAppendMemoryFill(cl, dst, &val, sizeof(val), count * sizeof(uint32_t), nullptr, 0, nullptr);
    if (res == ZE_RESULT_SUCCESS) {
        if (!s->in_order || force_launch_barrier_enabled()) {
            zeCommandListAppendBarrier(cl, nullptr, 0, nullptr);
        }
        s->note_appended_locked();
    }
    return ze_to_status(res);
}

/* Streams & Events */
A770_CORE_API a770_stream_t a770_get_default_stream(int device_index) {
    auto& rt = Runtime::instance();
    if (rt.ensure_init() != CUDA_SUCCESS) return nullptr;
    DeviceState* dev = rt.get_device(device_index >= 0 ? device_index : rt.current_device_index());
    return dev ? dev->default_stream : nullptr;
}

A770_CORE_API int a770_stream_create(int device_index, unsigned int flags, int priority, a770_stream_t* out_stream) {
    if (!out_stream) return CUDA_ERROR_INVALID_VALUE;
    *out_stream = nullptr;
    auto& rt = Runtime::instance();
    int rc = rt.ensure_init();
    if (rc != CUDA_SUCCESS) return rc;
    DeviceState* dev = rt.get_device(device_index >= 0 ? device_index : rt.current_device_index());
    if (!dev) return CUDA_ERROR_INVALID_DEVICE;

    a770_stream_s* s = rt.create_stream_internal(*dev, flags, priority, false);
    if (!s) return CUDA_ERROR_UNKNOWN;
    *out_stream = s;
    return CUDA_SUCCESS;
}

A770_CORE_API int a770_stream_destroy(a770_stream_t stream) {
    if (!stream || stream->is_default) return CUDA_SUCCESS;
    auto& rt = Runtime::instance();
    DeviceState* dev = rt.get_device(stream->device_index);
    if (!dev) return CUDA_ERROR_INVALID_DEVICE;
    g_stream_alias_epoch.fetch_add(1, std::memory_order_release);
    rt.destroy_stream_internal(*dev, stream, true);
    return CUDA_SUCCESS;
}

A770_CORE_API int a770_stream_query(a770_stream_t stream) {
    auto& rt = Runtime::instance();
    if (rt.ensure_init() != CUDA_SUCCESS) return -1;
    a770_stream_t s = resolve_stream(rt, stream);
    if (!s || !s->cmdlist) return -1;
    return s->query_status_nonblocking();
}

A770_CORE_API int a770_stream_synchronize(a770_stream_t stream) {
    auto& rt = Runtime::instance();
    int rc = rt.ensure_init();
    if (rc != CUDA_SUCCESS) return rc;
    a770_stream_t s = resolve_stream(rt, stream);
    if (!s || !s->cmdlist) return CUDA_ERROR_INVALID_HANDLE;
    if (s->use_batch_ring) {
        return ze_to_status(s->sync_full());
    }
    DeviceState* dev = rt.get_device(s->device_index);
    if (dev) {
        EventSlot ev;
        if (dev->events.acquire(dev->ze_ctx, dev->ze_device, dev->index, false, ev)) {
            ze_result_t res = zeCommandListAppendBarrier(s->cmdlist, ev.ze_ev, 0, nullptr);
            if (res == ZE_RESULT_SUCCESS) {
                res = zeEventHostSynchronize(ev.ze_ev, UINT64_MAX);
            }
            dev->events.release(ev);
            if (res == ZE_RESULT_SUCCESS) return CUDA_SUCCESS;
        }
    }
    ze_result_t res = zeCommandListHostSynchronize(s->cmdlist, UINT64_MAX);
    return ze_to_status(res);
}

namespace {

std::recursive_mutex g_ev_gen_mu;
std::list<EventGenState> g_deferred_event_gens;

inline bool ev_slot_signaled(const EventSlot& s) {
    return s.ze_ev != nullptr && zeEventQueryStatus(s.ze_ev) == ZE_RESULT_SUCCESS;
}

bool ev_gen_retireable_locked(const EventGenState& g) {
    if (g.refs != 0) return false;
    if (!ev_slot_signaled(g.sig_slot)) return false;
    for (const auto& tr : g.tracks) {
        if (!ev_slot_signaled(tr)) return false;
    }
    return true;
}

void ev_release_gen_slots_locked(const EventGenState& g) {
    if (!g.dev) return;
    if (g.sig_slot.ze_ev) g.dev->events.release(g.sig_slot);
    for (const auto& tr : g.tracks) {
        if (tr.ze_ev) g.dev->events.release(tr);
    }
}

void sweep_deferred_event_gens_locked() {
    for (auto it = g_deferred_event_gens.begin(); it != g_deferred_event_gens.end();) {
        if (ev_gen_retireable_locked(*it)) {
            ev_release_gen_slots_locked(*it);
            it = g_deferred_event_gens.erase(it);
        } else {
            ++it;
        }
    }
}

void reap_event_retired_locked(a770_event_s* e, std::list<EventGenState>::iterator stop_it) {
    DeviceState* dev = e->dev;
    auto it = e->gens.begin();
    while (it != stop_it) {
        if (ev_gen_retireable_locked(*it)) {
            ev_release_gen_slots_locked(*it);
            it = e->gens.erase(it);
        } else {
            ++it;
        }
    }
}

} // namespace

/*
 * CUDA events have monotonic snapshot semantics: StreamWaitEvent captures the value of the event
 * at call time, and later EventRecord calls must NOT reset or reuse the backing L0 handle while
 * prior cross-stream waits or signals can still reference it. Resetting a shared ze_event_handle_t
 * under outstanding WaitOnEvents deadlocks the GPU queue (observed under multi-stream stress).
 *
 * Design:
 *  - Each record acquires a fresh EventSlot from EventManager, submits its signal and force-flushes
 *    BEFORE publishing it as the current snapshot generation. No host blocking in record.
 *  - Each StreamWaitEvent waits on the currently published handle and immediately appends a fresh
 *    non-timing track event signal on the same stream (then force-flushes). When track signals,
 *    that stream has provably passed its WaitOnEvents on the snapshot handle.
 *  - Retired generations are returned to EventManager only when non-blocking queries confirm
 *    sig signaled AND all track handles signaled AND refs == 0. Until then pool acquire can never
 *    reset a handle referenced by in-flight or unsubmitted GPU commands.
 */
A770_CORE_API int a770_stream_wait_event(a770_stream_t stream, a770_event_t event) {
    if (!event) return CUDA_ERROR_INVALID_HANDLE;
    auto& rt = Runtime::instance();
    int rc = rt.ensure_init();
    if (rc != CUDA_SUCCESS) return rc;
    int fb_dev = event->dev ? event->dev->index : -1;
    a770_stream_t s = resolve_stream(rt, stream, fb_dev);
    if (!s || !s->cmdlist) return CUDA_ERROR_INVALID_HANDLE;

    std::lock_guard<std::recursive_mutex> lk(g_ev_gen_mu);
    sweep_deferred_event_gens_locked();
    if (!event->has_cur) {
        return CUDA_SUCCESS; /* CUDA: wait on never-recorded event completes immediately */
    }
    DeviceState* dev = event->dev ? event->dev : rt.get_device(s->device_index);
    if (!dev) return CUDA_ERROR_INVALID_DEVICE;

    EventSlot tr;
    if (!dev->events.acquire(dev->ze_ctx, dev->ze_device, dev->index, false, tr)) {
        return CUDA_ERROR_OUT_OF_MEMORY;
    }

    ze_event_handle_t sig_h = event->cur_it->sig_slot.ze_ev;
    ze_result_t res = ZE_RESULT_SUCCESS;
    bool wait_appended = false;
    bool sig_appended = false;
    {
        std::lock_guard<std::mutex> rlk(s->ring_mu);
        ze_command_list_handle_t cl = nullptr;
        res = s->prepare_append_locked(cl);
        if (res == ZE_RESULT_SUCCESS) {
            res = zeCommandListAppendWaitOnEvents(cl, 1, &sig_h);
            wait_appended = (res == ZE_RESULT_SUCCESS);
            if (wait_appended) {
                res = zeCommandListAppendSignalEvent(cl, tr.ze_ev);
                sig_appended = (res == ZE_RESULT_SUCCESS);
            }
            if (res == ZE_RESULT_SUCCESS) {
                s->note_appended_locked(/*force_flush=*/true);
            }
        }
    }

    if (res == ZE_RESULT_SUCCESS && sig_appended) {
        event->cur_it->tracks.push_back(tr);
        return CUDA_SUCCESS;
    }

    if (wait_appended) {
        /* Ensure the partially appended WaitOnEvents is submitted and completed on GPU before
         * sig_h could ever become re-usable, and release tr only after host completion. */
        {
            std::lock_guard<std::mutex> rlk(s->ring_mu);
            s->note_appended_locked(/*force_flush=*/true);
        }
        s->sync_full();
    }
    zeEventHostSignal(tr.ze_ev);
    zeEventHostSynchronize(tr.ze_ev, UINT64_MAX);
    dev->events.release(tr);
    return ze_to_status(res != ZE_RESULT_SUCCESS ? res : ZE_RESULT_ERROR_UNKNOWN);
}

A770_CORE_API int a770_event_create(int device_index, unsigned int flags, a770_event_t* out_event) {
    if (!out_event) return CUDA_ERROR_INVALID_VALUE;
    *out_event = nullptr;
    auto& rt = Runtime::instance();
    int rc = rt.ensure_init();
    if (rc != CUDA_SUCCESS) return rc;
    DeviceState* dev = rt.get_device(device_index >= 0 ? device_index : rt.current_device_index());
    if (!dev) return CUDA_ERROR_INVALID_DEVICE;

    bool timing = (flags & CU_EVENT_DISABLE_TIMING) == 0;
    auto* ev = new a770_event_s();
    ev->dev = dev;
    ev->flags = flags;
    ev->timing = timing;
    ev->has_cur = false;

    std::lock_guard<std::recursive_mutex> lk(g_ev_gen_mu);
    sweep_deferred_event_gens_locked();
    *out_event = ev;
    return CUDA_SUCCESS;
}

A770_CORE_API int a770_event_destroy(a770_event_t event) {
    if (!event) return CUDA_SUCCESS;
    std::lock_guard<std::recursive_mutex> lk(g_ev_gen_mu);
    if (!event->gens.empty()) {
        /* std::list::splice preserves iterators: in-flight synchronize refs remain valid */
        g_deferred_event_gens.splice(g_deferred_event_gens.end(), event->gens);
    }
    event->has_cur = false;
    sweep_deferred_event_gens_locked();
    delete event;
    return CUDA_SUCCESS;
}

A770_CORE_API int a770_event_record(a770_event_t event, a770_stream_t stream) {
    if (!event) return CUDA_ERROR_INVALID_HANDLE;
    auto& rt = Runtime::instance();
    int rc = rt.ensure_init();
    if (rc != CUDA_SUCCESS) return rc;
    DeviceState* dev = event->dev ? event->dev : rt.get_device(rt.current_device_index());
    if (!dev) return CUDA_ERROR_INVALID_DEVICE;
    a770_stream_t s = resolve_stream(rt, stream, dev->index);
    if (!s || !s->cmdlist) return CUDA_ERROR_INVALID_HANDLE;

    std::lock_guard<std::recursive_mutex> lk(g_ev_gen_mu);
    sweep_deferred_event_gens_locked();

    EventSlot new_slot;
    if (!dev->events.acquire(dev->ze_ctx, dev->ze_device, dev->index, event->timing, new_slot)) {
        return CUDA_ERROR_OUT_OF_MEMORY;
    }

    ze_result_t res = ZE_RESULT_SUCCESS;
    bool append_ok = false;
    {
        std::lock_guard<std::mutex> rlk(s->ring_mu);
        ze_command_list_handle_t cl = nullptr;
        res = s->prepare_append_locked(cl);
        if (res == ZE_RESULT_SUCCESS) {
            if (!new_slot.timing && s->in_order) {
                res = zeCommandListAppendSignalEvent(cl, new_slot.ze_ev);
            } else {
                res = zeCommandListAppendBarrier(cl, new_slot.ze_ev, 0, nullptr);
            }
            append_ok = (res == ZE_RESULT_SUCCESS);
            if (append_ok) {
                s->note_appended_locked(/*force_flush=*/true);
            }
        }
    }

    if (!append_ok) {
        zeEventHostSignal(new_slot.ze_ev);
        zeEventHostSynchronize(new_slot.ze_ev, UINT64_MAX);
        dev->events.release(new_slot);
        return ze_to_status(res != ZE_RESULT_SUCCESS ? res : ZE_RESULT_ERROR_UNKNOWN);
    }

    event->gens.emplace_back();
    event->gens.back().sig_slot = new_slot;
    event->gens.back().dev = dev;
    auto new_it = event->gens.end();
    --new_it;
    event->cur_it = new_it;
    event->has_cur = true;
    event->last_stream.store(s, std::memory_order_relaxed);
    if (event->gens.size() > 1) {
        reap_event_retired_locked(event, event->cur_it);
    }
    return CUDA_SUCCESS;
}

A770_CORE_API int a770_event_query(a770_event_t event) {
    if (!event) return -1;
    std::lock_guard<std::recursive_mutex> lk(g_ev_gen_mu);
    if (!event->has_cur) return 0; /* CUDA: unrecorded event is complete */
    ze_result_t res = zeEventQueryStatus(event->cur_it->sig_slot.ze_ev);
    if (res == ZE_RESULT_SUCCESS) return 0;
    if (res == ZE_RESULT_NOT_READY) return 1;
    return -1;
}

A770_CORE_API int a770_event_synchronize(a770_event_t event) {
    if (!event) return CUDA_ERROR_INVALID_HANDLE;
    ze_event_handle_t h = nullptr;
    std::list<EventGenState>::iterator git;
    {
        std::lock_guard<std::recursive_mutex> lk(g_ev_gen_mu);
        if (!event->has_cur) return CUDA_SUCCESS;
        git = event->cur_it;
        git->refs++;
        h = git->sig_slot.ze_ev;
    }
    ze_result_t res = zeEventHostSynchronize(h, UINT64_MAX);
    {
        std::lock_guard<std::recursive_mutex> lk(g_ev_gen_mu);
        git->refs--;
        sweep_deferred_event_gens_locked();
        /* Safe to reap retired nodes of event only via global sweep; current list nodes stay until next record */
    }
    return ze_to_status(res);
}

A770_CORE_API int a770_event_elapsed_ms(a770_event_t start, a770_event_t end, float* out_ms) {
    if (!start || !end || !out_ms) return CUDA_ERROR_INVALID_VALUE;
    *out_ms = 0.0f;
    auto& rt = Runtime::instance();
    std::lock_guard<std::recursive_mutex> lk(g_ev_gen_mu);
    if (!start->has_cur || !end->has_cur) return CUDA_ERROR_INVALID_HANDLE;
    if (!start->timing || !end->timing) return CUDA_ERROR_INVALID_HANDLE;

    DeviceState* dev = start->dev ? start->dev : rt.get_device(start->slot.device_index);
    if (!dev) return CUDA_ERROR_INVALID_DEVICE;

    ze_event_handle_t hs = start->cur_it->sig_slot.ze_ev;
    ze_event_handle_t he = end->cur_it->sig_slot.ze_ev;
    ze_result_t sres = zeEventQueryStatus(hs);
    ze_result_t eres = zeEventQueryStatus(he);
    if (sres == ZE_RESULT_NOT_READY || eres == ZE_RESULT_NOT_READY) return CUDA_ERROR_NOT_READY;
    if (sres != ZE_RESULT_SUCCESS) return ze_to_status(sres);
    if (eres != ZE_RESULT_SUCCESS) return ze_to_status(eres);

    ze_kernel_timestamp_result_t ts_start = {};
    ze_kernel_timestamp_result_t ts_end = {};
    sres = zeEventQueryKernelTimestamp(hs, &ts_start);
    if (sres != ZE_RESULT_SUCCESS) return ze_to_status(sres);
    eres = zeEventQueryKernelTimestamp(he, &ts_end);
    if (eres != ZE_RESULT_SUCCESS) return ze_to_status(eres);

    uint64_t t0 = ts_start.global.kernelEnd ? ts_start.global.kernelEnd : ts_start.global.kernelStart;
    uint64_t t1 = ts_end.global.kernelEnd ? ts_end.global.kernelEnd : ts_end.global.kernelStart;
    uint64_t mask = dev->timestamp_mask;
    uint64_t diff = (t1 - t0) & mask;
    double ns = static_cast<double>(diff) * dev->tick_to_ns;
    *out_ms = static_cast<float>(ns * 1e-6);
    return CUDA_SUCCESS;
}

/* Modules & Kernel Launch */
A770_CORE_API int a770_module_create_from_binary_ex(int device_index, const void* data, size_t size,
                                                      int is_spirv, const char* build_flags,
                                                      uint32_t* out_raw_ze_result, a770_module_t* out_mod) {
    if (out_raw_ze_result) *out_raw_ze_result = 0xFFFFFFFFu;
    if (!data || size == 0 || !out_mod) return CUDA_ERROR_INVALID_VALUE;
    *out_mod = nullptr;
    auto& rt = Runtime::instance();
    int rc = rt.ensure_init();
    if (rc != CUDA_SUCCESS) return rc;
    DeviceState* dev = rt.get_device(device_index >= 0 ? device_index : rt.current_device_index());
    if (!dev) return CUDA_ERROR_INVALID_DEVICE;

    ze_module_desc_t mdesc = {};
    mdesc.stype = ZE_STRUCTURE_TYPE_MODULE_DESC;
    mdesc.format = is_spirv ? ZE_MODULE_FORMAT_IL_SPIRV : ZE_MODULE_FORMAT_NATIVE;
    mdesc.inputSize = size;
    mdesc.pInputModule = static_cast<const uint8_t*>(data);
    mdesc.pBuildFlags = (build_flags && build_flags[0] != '\0') ? build_flags : nullptr;

    ze_module_handle_t hmod = nullptr;
    ze_module_build_log_handle_t hlog = nullptr;
    ze_result_t res = zeModuleCreate(dev->ze_ctx, dev->ze_device, &mdesc, &hmod, &hlog);
    if (out_raw_ze_result) *out_raw_ze_result = static_cast<uint32_t>(res);
    if (res != ZE_RESULT_SUCCESS) {
        if (hlog) {
            size_t log_sz = 0;
            if (zeModuleBuildLogGetString(hlog, &log_sz, nullptr) == ZE_RESULT_SUCCESS && log_sz > 1) {
                std::string log_buf(log_sz, '\0');
                zeModuleBuildLogGetString(hlog, &log_sz, log_buf.data());
                A770_WARN("zeModuleCreate failed (0x%x, is_spirv=%d): %s",
                          (unsigned)res, is_spirv, log_buf.c_str());
            }
            zeModuleBuildLogDestroy(hlog);
        } else {
            A770_WARN("zeModuleCreate failed (0x%x, is_spirv=%d)", (unsigned)res, is_spirv);
        }
        return ze_to_status(res);
    }
    if (hlog) zeModuleBuildLogDestroy(hlog);

    auto* mod = new a770_module_s();
    mod->device_index = dev->index;
    mod->ze_mod = hmod;
    try_bind_trap_slot(dev, mod, hmod);
    *out_mod = mod;
    return CUDA_SUCCESS;
}

A770_CORE_API int a770_module_create_from_binary(int device_index, const void* data, size_t size,
                                                 int is_spirv, const char* build_flags,
                                                 a770_module_t* out_mod) {
    return a770_module_create_from_binary_ex(device_index, data, size, is_spirv, build_flags, nullptr, out_mod);
}

A770_CORE_API int a770_module_destroy(a770_module_t mod) {
    module_release(mod);
    return CUDA_SUCCESS;
}

A770_CORE_API int a770_module_get_kernel(a770_module_t mod, const char* name, a770_kernel_t* out_kernel) {
    if (!mod || !mod->ze_mod || !name || !out_kernel) return CUDA_ERROR_INVALID_VALUE;
    *out_kernel = nullptr;

    ze_kernel_desc_t kdesc = {};
    kdesc.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC;
    kdesc.pKernelName = name;

    ze_kernel_handle_t hk = nullptr;
    ze_result_t res = zeKernelCreate(mod->ze_mod, &kdesc, &hk);
    if (res != ZE_RESULT_SUCCESS) {
        if (res == ZE_RESULT_ERROR_INVALID_KERNEL_NAME) return CUDA_ERROR_NOT_FOUND;
        return ze_to_status(res);
    }

    ze_kernel_properties_t kprops = {};
    kprops.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
    ze_result_t kpres = zeKernelGetProperties(hk, &kprops);
    if (kpres != ZE_RESULT_SUCCESS) {
        zeKernelDestroy(hk);
        return ze_to_status(kpres);
    }

    auto& rt = Runtime::instance();
    DeviceState* dev = rt.get_device(mod->device_index);
    uint32_t init_flags = compute_desired_indirect_flags(dev, mod);
    if (init_flags != 0) {
        ze_result_t ires = zeKernelSetIndirectAccess(hk, init_flags);
        if (ires != ZE_RESULT_SUCCESS) {
            A770_WARN("zeKernelSetIndirectAccess('%s', 0x%x) failed: 0x%x", name, init_flags, (unsigned)ires);
            init_flags = 0;
        }
    }

    auto* k = new a770_kernel_s();
    module_retain(mod);
    k->device_index = mod->device_index;
    k->mod = mod;
    k->ze_kernel = hk;
    copy_cstr(k->name, sizeof(k->name), name);
    k->indirect_flags_applied = init_flags;
    k->cached_local_mem_bytes = kprops.localMemSize;
    *out_kernel = k;
    return CUDA_SUCCESS;
}

A770_CORE_API int a770_module_list_kernels(a770_module_t mod, char* buf, size_t buf_size, size_t* out_count) {
    if (!mod || !mod->ze_mod) return CUDA_ERROR_INVALID_HANDLE;
    uint32_t count = 0;
    ze_result_t res = zeModuleGetKernelNames(mod->ze_mod, &count, nullptr);
    if (res != ZE_RESULT_SUCCESS) return ze_to_status(res);
    if (out_count) *out_count = count;
    if (count == 0 || !buf || buf_size == 0) {
        if (buf && buf_size > 0) buf[0] = '\0';
        return CUDA_SUCCESS;
    }

    std::vector<const char*> names(count, nullptr);
    res = zeModuleGetKernelNames(mod->ze_mod, &count, names.data());
    if (res != ZE_RESULT_SUCCESS) return ze_to_status(res);

    size_t pos = 0;
    size_t written = 0;
    for (uint32_t i = 0; i < count; ++i) {
        if (!names[i]) continue;
        size_t len = std::strlen(names[i]);
        if (pos + len + 2 > buf_size) break; // keep room for double-NUL
        std::memcpy(buf + pos, names[i], len);
        pos += len;
        buf[pos++] = '\0';
        ++written;
    }
    if (pos < buf_size) buf[pos] = '\0';
    if (out_count) *out_count = written;
    return CUDA_SUCCESS;
}

A770_CORE_API int a770_module_get_global(a770_module_t mod, const char* name, void** out_ptr, size_t* out_bytes) {
    if (!mod || !mod->ze_mod || !name) return CUDA_ERROR_INVALID_VALUE;
    if (out_ptr) *out_ptr = nullptr;
    if (out_bytes) *out_bytes = 0;
    ze_result_t res = zeModuleGetGlobalPointer(mod->ze_mod, name, out_bytes, out_ptr);
    if (res == ZE_RESULT_ERROR_INVALID_ARGUMENT || res == ZE_RESULT_ERROR_INVALID_GLOBAL_NAME) {
        return CUDA_ERROR_NOT_FOUND;
    }
    if (res != ZE_RESULT_SUCCESS) {
        A770_WARN("zeModuleGetGlobalPointer('%s') failed: 0x%x", name, (unsigned)res);
    } else {
        mod->has_indirect_globals.store(true, std::memory_order_release);
    }
    return ze_to_status(res);
}

A770_CORE_API int a770_kernel_destroy(a770_kernel_t kernel) {
    kernel_release(kernel);
    return CUDA_SUCCESS;
}

A770_CORE_API int a770_kernel_get_properties(a770_kernel_t kernel, uint32_t* out_num_args,
                                             uint32_t* out_max_wg, uint32_t* out_local_mem,
                                             uint32_t* out_private_mem, uint32_t* out_spill_mem,
                                             uint32_t* out_required_sg) {
    if (!kernel || !kernel->ze_kernel) return CUDA_ERROR_INVALID_HANDLE;
    ze_kernel_properties_t props = {};
    props.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
    ze_result_t res = zeKernelGetProperties(kernel->ze_kernel, &props);
    if (res != ZE_RESULT_SUCCESS) return ze_to_status(res);

    auto& rt = Runtime::instance();
    DeviceState* dev = rt.get_device(kernel->device_index);
    uint32_t dev_max_wg = dev ? dev->info.max_work_group_size : 1024;

    if (out_num_args) *out_num_args = props.numKernelArgs;
    if (out_max_wg) {
        uint32_t max_wg = 0;
        if (props.maxSubgroupSize > 0 && props.maxNumSubgroups > 0) {
            max_wg = props.maxSubgroupSize * props.maxNumSubgroups;
        }
        if (max_wg == 0) max_wg = dev_max_wg ? dev_max_wg : props.maxSubgroupSize;
        if (dev_max_wg > 0 && max_wg > dev_max_wg) max_wg = dev_max_wg;
        *out_max_wg = max_wg;
    }
    if (out_local_mem) *out_local_mem = props.localMemSize;
    if (out_private_mem) *out_private_mem = props.privateMemSize;
    if (out_spill_mem) *out_spill_mem = props.spillMemSize;
    if (out_required_sg) *out_required_sg = props.requiredSubgroupSize;
    return CUDA_SUCCESS;
}

// Keep launch_mu held through AppendLaunchKernel, which captures the kernel state.
static int set_kernel_launch_state_locked(
    a770_kernel_t kernel, DeviceState* dev,
    uint32_t bx, uint32_t by, uint32_t bz, uint32_t shared_mem_bytes,
    const void* const* arg_ptrs, const size_t* arg_sizes,
    uint32_t num_args, int has_dynamic_smem_arg) {
    const uint64_t hw_slm_limit = (dev && dev->info.local_mem_size)
        ? static_cast<uint64_t>(dev->info.local_mem_size) : 65536ull;
    const uint64_t static_slm = static_cast<uint64_t>(kernel->cached_local_mem_bytes);
    if (static_slm > hw_slm_limit || static_cast<uint64_t>(shared_mem_bytes) + static_slm > hw_slm_limit) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    uint32_t desired_indirect = compute_desired_indirect_flags(dev, kernel->mod);
    uint32_t missing_indirect = desired_indirect & ~kernel->indirect_flags_applied;
    if (missing_indirect != 0) {
        uint32_t merged = kernel->indirect_flags_applied | desired_indirect;
        ze_result_t ires = zeKernelSetIndirectAccess(kernel->ze_kernel, merged);
        if (ires == ZE_RESULT_SUCCESS) {
            kernel->indirect_flags_applied = merged;
        } else {
            A770_WARN("zeKernelSetIndirectAccess(lazy upgrade 0x%x) failed: 0x%x", merged, (unsigned)ires);
        }
    }

    if (!kernel->group_size_set ||
        kernel->last_bx != bx || kernel->last_by != by || kernel->last_bz != bz) {
        ze_result_t gres = zeKernelSetGroupSize(kernel->ze_kernel, bx, by, bz);
        if (gres != ZE_RESULT_SUCCESS) {
            kernel->group_size_set = false;
            A770_WARN("a770_kernel_launch('%s') zeKernelSetGroupSize block=(%u,%u,%u) num_args=%u l0=0x%x",
                      kernel->name, bx, by, bz, num_args, (unsigned)gres);
            return ze_to_status(gres);
        }
        kernel->last_bx = bx;
        kernel->last_by = by;
        kernel->last_bz = bz;
        kernel->group_size_set = true;
    }

    const bool use_arg_cache = !arg_cache_disabled();
    if (use_arg_cache) {
        uint64_t cur_free_ep = g_usm_free_epoch.load(std::memory_order_acquire);
        if (kernel->arg_cache_epoch != cur_free_ep) {
            for (uint32_t i = 0; i < a770_kernel_s::kMaxCachedArgs; ++i) {
                kernel->arg_cache[i].valid = false;
            }
            kernel->arg_cache_epoch = cur_free_ep;
        }
    }

    if (kernel->dyn_smem_set && kernel->last_dyn_smem_index < num_args) {
        kernel->dyn_smem_set = false;
    }
    for (uint32_t i = 0; i < num_args; ++i) {
        size_t asz = arg_sizes ? arg_sizes[i] : 0;
        const void* aptr = arg_ptrs ? arg_ptrs[i] : nullptr;
        auto* slot = i < a770_kernel_s::kMaxCachedArgs ? &kernel->arg_cache[i] : nullptr;
        bool cacheable = use_arg_cache && slot && asz > 0 && asz <= a770_kernel_s::kMaxCachedArgBytes;
        if (cacheable && slot->valid && slot->size == asz && slot->was_null == (aptr == nullptr) &&
            (!aptr || std::memcmp(slot->bytes, aptr, asz) == 0)) {
            continue;
        }

        if (slot) slot->valid = false;
        ze_result_t ares = zeKernelSetArgumentValue(kernel->ze_kernel, i, asz, aptr);
        if (ares != ZE_RESULT_SUCCESS) {
            A770_WARN("a770_kernel_launch('%s') zeKernelSetArgumentValue arg=%u size=%zu num_args=%u l0=0x%x",
                      kernel->name, i, asz, num_args, (unsigned)ares);
            return ze_to_status(ares);
        }
        if (cacheable) {
            slot->size = asz;
            slot->was_null = (aptr == nullptr);
            if (aptr) std::memcpy(slot->bytes, aptr, asz);
            slot->valid = true;
        }
    }

    if (has_dynamic_smem_arg && (!use_arg_cache || !kernel->dyn_smem_set ||
        kernel->last_dyn_smem_index != num_args || kernel->last_dyn_smem_bytes != shared_mem_bytes)) {
        if (num_args < a770_kernel_s::kMaxCachedArgs) kernel->arg_cache[num_args].valid = false;
        ze_result_t sres = zeKernelSetArgumentValue(kernel->ze_kernel, num_args, shared_mem_bytes, nullptr);
        if (sres != ZE_RESULT_SUCCESS) {
            kernel->dyn_smem_set = false;
            A770_WARN("a770_kernel_launch('%s') zeKernelSetArgumentValue dynamic_smem idx=%u bytes=%u l0=0x%x",
                      kernel->name, num_args, shared_mem_bytes, (unsigned)sres);
            return ze_to_status(sres);
        }
        kernel->dyn_smem_set = true;
        kernel->last_dyn_smem_index = num_args;
        kernel->last_dyn_smem_bytes = shared_mem_bytes;
    }
    return CUDA_SUCCESS;
}

A770_CORE_API int a770_kernel_launch(
    a770_kernel_t kernel,
    uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
    uint32_t block_x, uint32_t block_y, uint32_t block_z,
    uint32_t shared_mem_bytes,
    a770_stream_t stream,
    const void* const* arg_ptrs,
    const size_t* arg_sizes,
    uint32_t num_args,
    int has_dynamic_smem_arg) {
    if (!kernel || !kernel->ze_kernel) return CUDA_ERROR_INVALID_HANDLE;
    if (grid_x == 0 || grid_y == 0 || grid_z == 0 ||
        block_x == 0 || block_y == 0 || block_z == 0) {
        return CUDA_ERROR_INVALID_VALUE;
    }

    auto& rt = Runtime::instance();
    int rc = rt.ensure_init();
    if (rc != CUDA_SUCCESS) return rc;
    a770_stream_t s = resolve_stream(rt, stream, kernel->device_index);
    if (!s || !s->cmdlist) return CUDA_ERROR_INVALID_HANDLE;

    std::lock_guard<std::mutex> lk(kernel->launch_mu);
    DeviceState* dev = rt.get_device(kernel->device_index);
    rc = set_kernel_launch_state_locked(kernel, dev, block_x, block_y, block_z, shared_mem_bytes,
                                        arg_ptrs, arg_sizes, num_args, has_dynamic_smem_arg);
    if (rc != CUDA_SUCCESS) return rc;

    ze_group_count_t gc = {grid_x, grid_y, grid_z};
    s->drain_sycl_before_ring();
    ze_result_t lres;
    {
        std::lock_guard<std::mutex> slk(s->ring_mu);
        ze_command_list_handle_t cl;
        lres = s->prepare_append_locked(cl);
        if (lres != ZE_RESULT_SUCCESS) return ze_to_status(lres);
        lres = zeCommandListAppendLaunchKernel(cl, kernel->ze_kernel, &gc, nullptr, 0, nullptr);
        if (lres == ZE_RESULT_SUCCESS) {
            if (!s->in_order || force_launch_barrier_enabled()) {
                zeCommandListAppendBarrier(cl, nullptr, 0, nullptr);
            }
            s->note_appended_locked();
        }
    }
    if (lres != ZE_RESULT_SUCCESS) {
        A770_WARN("a770_kernel_launch('%s') zeCommandListAppendLaunchKernel grid=(%u,%u,%u) num_args=%u l0=0x%x",
                  kernel->name, grid_x, grid_y, grid_z, num_args, (unsigned)lres);
    }
    return ze_to_status(lres);
}

A770_CORE_API int a770_stream_record_on_ring(
    a770_stream_t stream, uint32_t expected_cmds,
    a770_l0_record_fn fn, void* user_data) {
    if (!fn || expected_cmds == 0) return CUDA_ERROR_INVALID_VALUE;
    auto& rt = Runtime::instance();
    int rc = rt.ensure_init();
    if (rc != CUDA_SUCCESS) return rc;
    a770_stream_t s = resolve_stream(rt, stream);
    if (!s) return CUDA_ERROR_INVALID_HANDLE;

    s->drain_sycl_before_ring();
    std::lock_guard<std::mutex> lk(s->ring_mu);
    if (s->use_batch_ring && s->pending_cmds > 0 &&
        static_cast<uint64_t>(s->pending_cmds) + expected_cmds > s->batch_limit) {
        ze_result_t fr = s->flush_ring_locked();
        if (fr != ZE_RESULT_SUCCESS) return ze_to_status(fr);
    }
    ze_command_list_handle_t cl = nullptr;
    ze_result_t pres = s->prepare_append_locked(cl);
    if (pres != ZE_RESULT_SUCCESS) return ze_to_status(pres);

    int added = 0;
    try {
        added = fn(reinterpret_cast<void*>(cl), user_data);
    } catch (...) {
        return CUDA_ERROR_UNKNOWN;
    }
    if (added <= 0) {
        return (added == 0) ? CUDA_SUCCESS : CUDA_ERROR_UNKNOWN;
    }

    if (s->use_batch_ring) {
        s->pending_cmds += static_cast<uint32_t>(added);
        if (s->pending_cmds >= s->batch_limit) {
            ze_result_t fr = s->flush_ring_locked();
            if (fr != ZE_RESULT_SUCCESS) return ze_to_status(fr);
        } else {
            s->update_active_flag_locked();
        }
    }
    return CUDA_SUCCESS;
}

/* Pre-recorded Level Zero graphs */
static int append_graph_node(ze_command_list_handle_t cl, DeviceState* dev,
                             const a770_l0_graph_node_desc_t& node, const uint32_t* pattern) {
    switch (node.type) {
        case A770_L0_GNODE_KERNEL: {
            a770_kernel_t k = node.kernel;
            ze_group_count_t gc = {node.grid_x, node.grid_y, node.grid_z};
            std::lock_guard<std::mutex> kl(k->launch_mu);
            int rc = set_kernel_launch_state_locked(k, dev, node.block_x, node.block_y, node.block_z,
                                                     node.shared_mem_bytes, node.arg_ptrs, node.arg_sizes,
                                                     node.num_args, node.has_dynamic_smem_arg);
            if (rc != CUDA_SUCCESS) return rc;
            ze_result_t res = zeCommandListAppendLaunchKernel(cl, k->ze_kernel, &gc, nullptr, 0, nullptr);
            if (res != ZE_RESULT_SUCCESS) {
                A770_WARN("a770_graph_exec_create('%s') zeCommandListAppendLaunchKernel num_args=%u l0=0x%x",
                          k->name, node.num_args, (unsigned)res);
            }
            return ze_to_status(res);
        }
        case A770_L0_GNODE_MEMCPY:
            return ze_to_status(zeCommandListAppendMemoryCopy(cl, node.dst, node.src, node.bytes,
                                                               nullptr, 0, nullptr));
        case A770_L0_GNODE_MEMSET:
            return ze_to_status(zeCommandListAppendMemoryFill(cl, node.dst, pattern, node.memset_elem_size,
                                                               node.memset_count * node.memset_elem_size,
                                                               nullptr, 0, nullptr));
        default:
            return CUDA_ERROR_INVALID_VALUE;
    }
}

A770_CORE_API int a770_graph_exec_create(int device_index, const a770_l0_graph_node_desc_t* nodes,
                                        size_t count, a770_graph_exec_t* out_exec) {
    if (!out_exec) return CUDA_ERROR_INVALID_VALUE;
    *out_exec = nullptr;
    if (!nodes || count == 0 || count > SIZE_MAX / sizeof(*nodes)) return CUDA_ERROR_INVALID_VALUE;
    auto& rt = Runtime::instance();
    int rc = rt.ensure_init();
    if (rc != CUDA_SUCCESS) return rc;
    DeviceState* dev = rt.get_device(device_index);
    if (!dev) return CUDA_ERROR_INVALID_DEVICE;

    auto is_device_ptr = [&rt](const void* ptr) {
        a770_ptr_info_t info = {};
        return rt.query_pointer_impl(ptr, &info) == CUDA_SUCCESS && info.kind == A770_MEM_DEVICE;
    };
    size_t kernel_count = 0;
    for (size_t i = 0; i < count; ++i) {
        const auto& node = nodes[i];
        switch (node.type) {
            case A770_L0_GNODE_KERNEL:
                if (!node.kernel || !node.kernel->ze_kernel) return CUDA_ERROR_INVALID_HANDLE;
                if (node.kernel->device_index != device_index) return CUDA_ERROR_INVALID_DEVICE;
                if (!node.grid_x || !node.grid_y || !node.grid_z ||
                    !node.block_x || !node.block_y || !node.block_z ||
                    (node.num_args && (!node.arg_ptrs || !node.arg_sizes))) {
                    return CUDA_ERROR_INVALID_VALUE;
                }
                ++kernel_count;
                break;
            case A770_L0_GNODE_MEMCPY:
                if (!node.dst || !node.src || !node.bytes) return CUDA_ERROR_INVALID_VALUE;
                if (!is_device_ptr(node.dst) || !is_device_ptr(node.src)) return CUDA_ERROR_NOT_SUPPORTED;
                break;
            case A770_L0_GNODE_MEMSET:
                if (!node.dst || (node.memset_elem_size != 1 && node.memset_elem_size != 2 &&
                    node.memset_elem_size != 4) || !node.memset_count ||
                    node.memset_count > SIZE_MAX / node.memset_elem_size) {
                    return CUDA_ERROR_INVALID_VALUE;
                }
                if (!is_device_ptr(node.dst)) return CUDA_ERROR_NOT_SUPPORTED;
                break;
            default:
                return CUDA_ERROR_INVALID_VALUE;
        }
    }

    // The normal teardown also handles partial recording and duplicate kernel nodes.
    std::unique_ptr<a770_graph_exec_s, decltype(&a770_graph_exec_destroy)> g(nullptr, a770_graph_exec_destroy);
    try {
        g.reset(new a770_graph_exec_s());
        g->device_index = device_index;
        g->retained_kernels.reserve(kernel_count);
        g->fill_patterns.resize(count);
    } catch (const std::bad_alloc&) {
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    for (size_t i = 0; i < count; ++i) {
        const auto& node = nodes[i];
        if (node.type == A770_L0_GNODE_KERNEL) {
            kernel_retain(node.kernel);
            g->retained_kernels.push_back(node.kernel);
        } else if (node.type == A770_L0_GNODE_MEMSET && node.memset_val) {
            g->fill_patterns[i] = node.memset_val;
        }
    }

    ze_event_pool_desc_t pdesc = {};
    pdesc.stype = ZE_STRUCTURE_TYPE_EVENT_POOL_DESC;
    pdesc.flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE;
    pdesc.count = a770_graph_exec_s::kSlots;
    ze_result_t res = zeEventPoolCreate(dev->ze_ctx, &pdesc, 1, &dev->ze_device, &g->ev_pool);
    if (res != ZE_RESULT_SUCCESS) return ze_to_status(res);

    ze_event_desc_t edesc = {};
    edesc.stype = ZE_STRUCTURE_TYPE_EVENT_DESC;
    edesc.signal = ZE_EVENT_SCOPE_FLAG_HOST;
    edesc.wait = ZE_EVENT_SCOPE_FLAG_HOST;
    ze_command_list_desc_t ldesc = {};
    ldesc.stype = ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC;
    ldesc.commandQueueGroupOrdinal = dev->compute_ordinal;
    ldesc.flags = ZE_COMMAND_LIST_FLAG_IN_ORDER;
    for (int r = 0; r < a770_graph_exec_s::kSlots; ++r) {
        edesc.index = r;
        res = zeEventCreate(g->ev_pool, &edesc, &g->ev[r]);
        if (res != ZE_RESULT_SUCCESS) return ze_to_status(res);
        res = zeCommandListCreate(dev->ze_ctx, dev->ze_device, &ldesc, &g->cl[r]);
        if (res != ZE_RESULT_SUCCESS) return ze_to_status(res);
        for (size_t i = 0; i < count; ++i) {
            rc = append_graph_node(g->cl[r], dev, nodes[i], &g->fill_patterns[i]);
            if (rc != CUDA_SUCCESS) return rc;
        }
        res = zeCommandListAppendSignalEvent(g->cl[r], g->ev[r]);
        if (res != ZE_RESULT_SUCCESS) return ze_to_status(res);
        res = zeCommandListClose(g->cl[r]);
        if (res != ZE_RESULT_SUCCESS) return ze_to_status(res);
    }
    *out_exec = g.release();
    return CUDA_SUCCESS;
}

A770_CORE_API int a770_graph_exec_launch(a770_graph_exec_t exec, a770_stream_t stream) {
    if (!exec) return CUDA_ERROR_INVALID_HANDLE;
    auto& rt = Runtime::instance();
    a770_stream_t s = resolve_stream(rt, stream, exec->device_index);
    if (!s) return CUDA_ERROR_INVALID_HANDLE;
    if (s->device_index != exec->device_index) return CUDA_ERROR_INVALID_DEVICE;
    if (!s->use_batch_ring || !s->in_order || !s->cmdq) return CUDA_ERROR_NOT_SUPPORTED;

    std::lock_guard<std::mutex> glock(exec->mu);
    int r = exec->next_slot;
    ze_result_t res;
    // The previous launch of this list may have used a different stream.
    if (exec->ev_armed[r]) {
        res = zeEventHostSynchronize(exec->ev[r], UINT64_MAX);
        if (res != ZE_RESULT_SUCCESS) return ze_to_status(res);
        res = zeEventHostReset(exec->ev[r]);
        if (res != ZE_RESULT_SUCCESS) return ze_to_status(res);
        exec->ev_armed[r] = false;
    }

    s->drain_sycl_before_ring();
    std::lock_guard<std::mutex> lk(s->ring_mu);
    if (s->pending_cmds > 0) {
        res = s->flush_ring_locked();
        if (res != ZE_RESULT_SUCCESS) return ze_to_status(res);
    }

    // Borrow only the ring fence for stream synchronization. Graph lists stay closed.
    int r2 = s->cur_slot;
    res = s->reclaim_ring_slot_locked(r2);
    if (res != ZE_RESULT_SUCCESS) return ze_to_status(res);
    res = zeFenceReset(s->ring_fence[r2]);
    if (res != ZE_RESULT_SUCCESS) return ze_to_status(res);
    res = zeCommandQueueExecuteCommandLists(s->cmdq, 1, &exec->cl[r], s->ring_fence[r2]);
    if (res != ZE_RESULT_SUCCESS) return ze_to_status(res);

    s->ring_in_flight[r2] = true;
    ++s->in_flight_count;
    s->update_active_flag_locked();
    s->cur_slot = (r2 + 1) % a770_stream_s::kRingSlots;
    exec->ev_armed[r] = true;
    exec->next_slot = (r + 1) % a770_graph_exec_s::kSlots;
    return CUDA_SUCCESS;
}

A770_CORE_API int a770_graph_exec_destroy(a770_graph_exec_t exec) {
    if (!exec) return CUDA_SUCCESS;
    std::unique_lock<std::mutex> ul(exec->mu);
    for (int r = 0; r < a770_graph_exec_s::kSlots; ++r) {
        if (exec->ev_armed[r]) zeEventHostSynchronize(exec->ev[r], UINT64_MAX);
    }
    for (auto cl : exec->cl) {
        if (cl) zeCommandListDestroy(cl);
    }
    for (auto ev : exec->ev) {
        if (ev) zeEventDestroy(ev);
    }
    if (exec->ev_pool) zeEventPoolDestroy(exec->ev_pool);
    for (auto kernel : exec->retained_kernels) kernel_release(kernel);
    ul.unlock();
    delete exec;
    return CUDA_SUCCESS;
}

A770_CORE_API void a770_register_stream_alias(void* external_handle, a770_stream_t core_stream) {
    if (!external_handle || !core_stream) return;
    std::unique_lock<std::shared_mutex> lk(g_stream_alias_mu);
    g_stream_aliases[external_handle] = core_stream;
    g_stream_alias_count.store(g_stream_aliases.size(), std::memory_order_release);
    g_stream_alias_epoch.fetch_add(1, std::memory_order_release);
}

A770_CORE_API void a770_unregister_stream_alias(void* external_handle) {
    if (!external_handle) return;
    std::unique_lock<std::shared_mutex> lk(g_stream_alias_mu);
    g_stream_aliases.erase(external_handle);
    g_stream_alias_count.store(g_stream_aliases.size(), std::memory_order_release);
    g_stream_alias_epoch.fetch_add(1, std::memory_order_release);
}


A770_CORE_API int a770_get_trap_status(int device_index, uint64_t* out_reset_epoch) {
    if (out_reset_epoch) *out_reset_epoch = 0;
    Runtime& rt = Runtime::instance();
    if (!rt.initialized.load(std::memory_order_acquire)) return 0;
    DeviceState* dev = rt.get_device(device_index >= 0 ? device_index : rt.current_device_index());
    if (!dev) return 0;
    std::lock_guard<std::mutex> lk(dev->trap_mu);
    int64_t raw = dev->trap_usm ? static_cast<int64_t>(*reinterpret_cast<volatile int32_t*>(dev->trap_usm)) : 0;
    dev->trap_core.observe_device_flag(raw);
    if (out_reset_epoch) *out_reset_epoch = dev->trap_core.reset_epoch();
    return static_cast<int>(dev->trap_core.sync(0));
}

A770_CORE_API int a770_driver_fingerprint(int device_index, char* out_buf, size_t buf_cap) {
    if (!out_buf || buf_cap == 0) return 1;
    out_buf[0] = '\0';
    Runtime& rt = Runtime::instance();
    if (!rt.initialized.load(std::memory_order_acquire)) return 2;
    DeviceState* dev = rt.get_device(device_index >= 0 ? device_index : 0);
    if (!dev) return 2;
    const unsigned char* u = reinterpret_cast<const unsigned char*>(dev->info.uuid);
    int n = std::snprintf(out_buf, buf_cap, "0x%08x-%02x%02x%02x%02x%02x%02x%02x%02x",
                          (unsigned)dev->info.driver_version,
                          u[0], u[1], u[2], u[3], u[4], u[5], u[6], u[7]);
    return (n > 0 && static_cast<size_t>(n) < buf_cap) ? 0 : 3;
}

static a770::BoundedLru<std::string, std::string>* ih_lru(void* h) {
    return reinterpret_cast<a770::BoundedLru<std::string, std::string>*>(h);
}
static a770::TrapStateCore* ih_trap(void* h) {
    return reinterpret_cast<a770::TrapStateCore*>(h);
}
static bool ih_copy_cstr(char* dst, size_t cap, const std::string& s) {
    if (s.size() >= cap) return false;
    if (s.size()) std::memcpy(dst, s.data(), s.size());
    dst[s.size()] = '\0';
    return true;
}

A770_CORE_API int a770_test_trap_create(int64_t code, int32_t clear_on_sync, void** out_handle) {
    if (!out_handle) return 1;
    *out_handle = nullptr;
    try {
        *out_handle = new a770::TrapStateCore(code, clear_on_sync != 0);
        return 0;
    } catch (...) {
        return 1;
    }
}
A770_CORE_API void a770_test_trap_destroy(void* h) { delete ih_trap(h); }
A770_CORE_API int a770_test_trap_inject(void* h, int64_t code, int64_t tid, int32_t* out_won) {
    if (!h || !out_won) return 1;
    try {
        *out_won = ih_trap(h)->device_trap(code, tid) ? 1 : 0;
        return 0;
    } catch (...) {
        return 1;
    }
}
A770_CORE_API int a770_test_trap_sync(void* h, int64_t tid, int64_t* out) {
    if (!h || !out) return 1;
    *out = ih_trap(h)->sync(tid);
    return 0;
}
A770_CORE_API int a770_test_trap_get_last_error(void* h, int64_t tid, int64_t* out) {
    if (!h || !out) return 1;
    *out = ih_trap(h)->get_last_error(tid);
    return 0;
}
A770_CORE_API int a770_test_trap_peek_last_error(void* h, int64_t tid, int64_t* out) {
    if (!h || !out) return 1;
    *out = ih_trap(h)->peek_last_error(tid);
    return 0;
}
A770_CORE_API int a770_test_trap_set_last_error(void* h, int64_t code, int64_t tid) {
    if (!h) return 1;
    ih_trap(h)->set_last_error(code, tid);
    return 0;
}
A770_CORE_API int a770_test_trap_reset(void* h) {
    if (!h) return 1;
    ih_trap(h)->reset_context();
    return 0;
}
A770_CORE_API int a770_test_trap_snapshot(void* h, a770_trap_test_snapshot_t* out) {
    if (!h || !out) return 1;
    auto s = ih_trap(h)->snapshot();
    std::memset(out, 0, sizeof(*out));
    out->trap_flag = s.trap_flag;
    out->trap_return_code = s.trap_return_code;
    out->clear_on_sync = s.clear_on_sync ? 1 : 0;
    out->trap_event_count = s.trap_event_count;
    out->context_reset_count = s.context_reset_count;
    out->sync_calls_count = s.sync_calls_count;
    size_t n = s.thread_last_errors.size();
    if (n > 256) return 2;
    out->slot_count = static_cast<int32_t>(n);
    for (size_t i = 0; i < n; ++i) {
        out->slot_tids[i] = s.thread_last_errors[i].first;
        out->slot_vals[i] = s.thread_last_errors[i].second;
    }
    return 0;
}

A770_CORE_API int a770_test_lru_create(uint32_t capacity, uint32_t evict_count, void** out_handle) {
    if (!out_handle) return 1;
    *out_handle = nullptr;
    try {
        *out_handle = reinterpret_cast<void*>(new a770::BoundedLru<std::string, std::string>(capacity, evict_count));
        return 0;
    } catch (...) {
        return 1;
    }
}
A770_CORE_API void a770_test_lru_destroy(void* h) { delete ih_lru(h); }
A770_CORE_API int a770_test_lru_contains(void* h, const char* key, int32_t* out_present) {
    if (!h || !key || !out_present) return 1;
    *out_present = ih_lru(h)->contains(key) ? 1 : 0;
    return 0;
}
A770_CORE_API int a770_test_lru_get(void* h, const char* key, int32_t* out_found, char* out_val, size_t cap, size_t* out_len) {
    if (!h || !key || !out_found || !out_len) return 1;
    *out_found = 0;
    *out_len = 0;
    std::string val;
    if (!ih_lru(h)->try_get(key, &val)) return 0;
    *out_found = 1;
    *out_len = val.size();
    if (!out_val || cap <= val.size()) return 2;
    std::memcpy(out_val, val.data(), val.size());
    out_val[val.size()] = '\0';
    return 0;
}
A770_CORE_API int a770_test_lru_put(void* h, const char* key, const char* val) {
    if (!h || !key || !val) return 1;
    ih_lru(h)->put(std::string(key), std::string(val));
    return 0;
}
A770_CORE_API int a770_test_lru_clear(void* h) {
    if (!h) return 1;
    ih_lru(h)->clear();
    return 0;
}
A770_CORE_API int a770_test_lru_stats(void* h, a770_lru_stats_t* out) {
    if (!h || !out) return 1;
    auto s = ih_lru(h)->stats();
    out->hits = s.hits; out->misses = s.misses; out->puts = s.puts;
    out->evictions_events = s.evictions_events; out->evicted_entries = s.evicted_entries;
    out->size = s.size; out->capacity = s.capacity; out->evict_count = s.evict_count;
    return 0;
}
A770_CORE_API int a770_test_lru_key_at(void* h, uint32_t idx_mru, char* out_key, size_t cap, size_t* out_len) {
    if (!h || !out_key || !out_len) return 1;
    std::string k;
    if (!ih_lru(h)->key_at_mru(idx_mru, k)) return 1;
    *out_len = k.size();
    if (cap <= k.size()) return 2;
    std::memcpy(out_key, k.data(), k.size());
    out_key[k.size()] = '\0';
    return 0;
}

A770_CORE_API int a770_test_run_retry_trace(const a770_test_retry_cfg_t* cfg, a770_test_retry_out_t* out) {
    if (!cfg || !out || !cfg->cache_key) return 1;
    std::memset(out, 0, sizeof(*out));
    if (cfg->n_compile_outputs < 0 || cfg->n_loader_steps < 0 || cfg->n_recoverable < 0 ||
        cfg->n_other_entries > 16 || cfg->n_compile_outputs > 64 || cfg->n_loader_steps > 16) {
        return 1;
    }
    std::map<std::string, std::string> cache;
    const std::string key(cfg->cache_key);
    if (cfg->has_initial_key) {
        if (!cfg->initial_value) return 1;
        cache[key] = std::string(cfg->initial_value);
    }
    for (uint32_t i = 0; i < cfg->n_other_entries; ++i) {
        if (!cfg->other_keys[i] || !cfg->other_vals[i]) return 1;
        cache[cfg->other_keys[i]] = cfg->other_vals[i];
    }
    std::vector<std::string> comp;
    for (int32_t i = 0; i < cfg->n_compile_outputs; ++i) {
        if (!cfg->compile_outputs[i]) return 1;
        comp.emplace_back(cfg->compile_outputs[i]);
    }
    std::set<int64_t> rec;
    for (int32_t i = 0; i < cfg->n_recoverable; ++i) rec.insert(cfg->recoverable_codes[i]);
    size_t comp_idx = 0, script_idx = 0;
    std::vector<std::string> received;
    int loader_calls = 0, compile_calls = 0;
    bool cache_hit = false, ok_flag = true, has_err = false;
    int64_t err_code = 0;
    auto compile_fn = [&]() -> std::string {
        if (comp_idx >= comp.size()) throw std::runtime_error("compile_outputs exhausted");
        return comp[comp_idx++];
    };
    auto loader_fn = [&](const std::string& image) -> std::optional<std::string> {
        received.push_back(image);
        size_t idx = script_idx++;
        if (idx >= static_cast<size_t>(cfg->n_loader_steps)) throw std::runtime_error("loader_script exhausted");
        if (cfg->loader_is_err[idx]) throw a770::ModuleLoadError(cfg->loader_codes[idx]);
        return std::string("HANDLE_OK");
    };
    try {
        (void)a770::run_module_load_with_retry<std::string, std::string>(
            cache, key, compile_fn, loader_fn, rec, loader_calls, compile_calls, &cache_hit);
    } catch (const a770::ModuleLoadError& e) {
        ok_flag = false; has_err = true; err_code = e.code;
    } catch (...) {
        return 2;
    }
    out->ok = ok_flag ? 1 : 0;
    out->cache_hit_initial = cache_hit ? 1 : 0;
    out->attempts_loader_calls = loader_calls;
    out->compile_calls = compile_calls;
    out->has_error_code = has_err ? 1 : 0;
    out->error_code = err_code;
    if (received.size() > 16 || cache.size() > 16) return 3;
    out->n_received = static_cast<uint32_t>(received.size());
    for (size_t i = 0; i < received.size(); ++i) {
        if (!ih_copy_cstr(out->received[i], 1024, received[i])) return 3;
    }
    out->n_final_entries = static_cast<uint32_t>(cache.size());
    size_t j = 0;
    for (const auto& kv : cache) {
        if (!ih_copy_cstr(out->final_entries[j].key, 256, kv.first) ||
            !ih_copy_cstr(out->final_entries[j].val, 1024, kv.second)) return 3;
        ++j;
    }
    return 0;
}

} // extern "C"
