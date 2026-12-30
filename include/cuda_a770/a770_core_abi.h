#pragma once
#include <cstdint>
#include <cstddef>

#ifdef A770_CORE_EXPORTS
#define A770_CORE_API __declspec(dllexport)
#else
#define A770_CORE_API __declspec(dllimport)
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque handles owned by cuda_a770_core.dll */
typedef struct a770_stream_s* a770_stream_t;
typedef struct a770_event_s* a770_event_t;
typedef struct a770_module_s* a770_module_t;
typedef struct a770_kernel_s* a770_kernel_t;
typedef struct a770_mempool_s* a770_mempool_t;

typedef enum a770_mem_kind_e {
    A770_MEM_UNKNOWN = 0,
    A770_MEM_HOST = 1,
    A770_MEM_DEVICE = 2,
    A770_MEM_SHARED = 3
} a770_mem_kind_t;

typedef struct a770_device_info_s {
    char name[256];
    char spoof_name[256];
    uint8_t uuid[16];
    uint32_t vendor_id;
    uint32_t device_id;
    uint32_t pci_domain;
    uint32_t pci_bus;
    uint32_t pci_device;
    uint32_t pci_function;
    uint64_t total_mem_bytes;
    uint64_t max_mem_alloc_size;
    uint32_t num_slices;
    uint32_t num_subslices_per_slice;
    uint32_t num_eus_per_subslice;
    uint32_t total_eus;
    uint32_t xe_cores;
    uint32_t local_mem_size;
    uint32_t l2_cache_size;
    uint32_t max_work_group_size;
    uint32_t core_clock_mhz;
    uint32_t driver_version;
    uint32_t has_fp64;
    uint32_t has_fp16;
    uint32_t has_atomic64;
    uint32_t timestamp_valid_bits;
    uint64_t timer_resolution_ns;
    int is_dg2;
    int is_bmg;
} a770_device_info_t;

typedef struct a770_telemetry_s {
    uint64_t mem_total;
    uint64_t mem_free;
    uint64_t mem_used;
    double temp_celsius;
    double power_watts;
    double power_limit_watts;
    uint32_t clock_core_mhz;
    uint32_t clock_mem_mhz;
    uint32_t gpu_util_pct;
    uint32_t mem_util_pct;
    int sysman_available;
} a770_telemetry_t;

typedef struct a770_ptr_info_s {
    a770_mem_kind_t kind;
    void* base_ptr;
    size_t size;
    int device_index;
} a770_ptr_info_t;

/* Lifecycle & device discovery */
A770_CORE_API int a770_init(void);
A770_CORE_API int a770_device_count(void);
A770_CORE_API int a770_get_device_info(int device_index, a770_device_info_t* out_info);
A770_CORE_API int a770_get_mem_info(int device_index, size_t* out_free, size_t* out_total);
A770_CORE_API int a770_get_telemetry(int device_index, a770_telemetry_t* out_tel);
A770_CORE_API int a770_set_current_device(int device_index);
A770_CORE_API int a770_get_current_device(void);
A770_CORE_API int a770_device_synchronize(int device_index);
A770_CORE_API int a770_device_reset(int device_index);

/* Raw Level Zero handle getters (for SYCL interop & ocloc/ptx) */
A770_CORE_API void* a770_get_ze_driver(int device_index);
A770_CORE_API void* a770_get_ze_device(int device_index);
A770_CORE_API void* a770_get_ze_context(int device_index);
A770_CORE_API void* a770_get_ze_cmdlist(a770_stream_t stream);
A770_CORE_API const char* a770_get_ocloc_device_name(int device_index);

/* SYCL Interop (returns pointer to persistent sycl::queue owned by core, castable to sycl::queue*) */
A770_CORE_API void* a770_get_sycl_device(int device_index);
A770_CORE_API void* a770_get_sycl_context(int device_index);
A770_CORE_API void* a770_get_sycl_queue(a770_stream_t stream);
A770_CORE_API void a770_sycl_sync_stream(a770_stream_t stream);

/* Memory (USM Device / Host Pinned / Shared Managed) */
A770_CORE_API int a770_malloc_device(int device_index, size_t bytes, void** out_ptr);
A770_CORE_API int a770_malloc_host(int device_index, size_t bytes, void** out_ptr);
A770_CORE_API int a770_malloc_shared(int device_index, size_t bytes, void** out_ptr);
A770_CORE_API int a770_malloc_device_async(size_t bytes, a770_stream_t stream, void** out_ptr);
A770_CORE_API int a770_free(void* ptr);
A770_CORE_API int a770_free_async(void* ptr, a770_stream_t stream);
A770_CORE_API int a770_query_pointer(const void* ptr, a770_ptr_info_t* out_info);
A770_CORE_API int a770_host_register(void* ptr, size_t bytes, unsigned int flags);
A770_CORE_API int a770_host_unregister(void* ptr);
A770_CORE_API int a770_mem_prefetch_async(const void* ptr, size_t bytes, int device_index, a770_stream_t stream);

/* Virtual Memory Management (cuMemAddress* / cuMemCreate / cuMemMap) */
A770_CORE_API size_t a770_vmm_granularity(int device_index);
A770_CORE_API int a770_vmm_reserve(void** out_ptr, size_t size, size_t alignment, void* addr_hint);
A770_CORE_API int a770_vmm_release(void* ptr, size_t size);
A770_CORE_API int a770_vmm_create(int device_index, size_t size, uint64_t* out_handle);
A770_CORE_API int a770_vmm_destroy(uint64_t handle);
A770_CORE_API int a770_vmm_map(void* ptr, size_t size, size_t offset, uint64_t handle);
A770_CORE_API int a770_vmm_unmap(void* ptr, size_t size);

/* Memory pools */
A770_CORE_API int a770_mempool_get_default(int device_index, a770_mempool_t* out_pool);
A770_CORE_API int a770_mempool_create(int device_index, a770_mempool_t* out_pool);
A770_CORE_API int a770_mempool_destroy(a770_mempool_t pool);
A770_CORE_API int a770_mempool_trim(a770_mempool_t pool, size_t min_bytes_to_keep);

/* Copies & Memset */
A770_CORE_API int a770_memcpy(void* dst, const void* src, size_t bytes, int kind);
A770_CORE_API int a770_memcpy_async(void* dst, const void* src, size_t bytes, int kind, a770_stream_t stream);
A770_CORE_API int a770_memcpy_2d_async(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height, int kind, a770_stream_t stream);
A770_CORE_API int a770_memset_async(void* dst, uint8_t val, size_t bytes, a770_stream_t stream);
A770_CORE_API int a770_memset_d16_async(void* dst, uint16_t val, size_t count, a770_stream_t stream);
A770_CORE_API int a770_memset_d32_async(void* dst, uint32_t val, size_t count, a770_stream_t stream);

/* Streams & Events */
A770_CORE_API a770_stream_t a770_get_default_stream(int device_index);
A770_CORE_API int a770_stream_create(int device_index, unsigned int flags, int priority, a770_stream_t* out_stream);
A770_CORE_API int a770_stream_destroy(a770_stream_t stream);
A770_CORE_API int a770_stream_query(a770_stream_t stream); /* 0=done, 1=busy, <0=error */
A770_CORE_API int a770_stream_synchronize(a770_stream_t stream);
A770_CORE_API int a770_stream_wait_event(a770_stream_t stream, a770_event_t event);
A770_CORE_API void a770_register_stream_alias(void* external_handle, a770_stream_t core_stream);
A770_CORE_API void a770_unregister_stream_alias(void* external_handle);

A770_CORE_API int a770_event_create(int device_index, unsigned int flags, a770_event_t* out_event);
A770_CORE_API int a770_event_destroy(a770_event_t event);
A770_CORE_API int a770_event_record(a770_event_t event, a770_stream_t stream);
A770_CORE_API int a770_event_query(a770_event_t event); /* 0=done, 1=busy, <0=error */
A770_CORE_API int a770_event_synchronize(a770_event_t event);
A770_CORE_API int a770_event_elapsed_ms(a770_event_t start, a770_event_t end, float* out_ms);

/* Modules & Kernel Launch (takes native DG2 binary or SPIR-V bytes) */
A770_CORE_API int a770_module_create_from_binary(int device_index, const void* data, size_t size, int is_spirv, const char* build_flags, a770_module_t* out_mod);
A770_CORE_API int a770_module_destroy(a770_module_t mod);
A770_CORE_API int a770_module_get_kernel(a770_module_t mod, const char* name, a770_kernel_t* out_kernel);
A770_CORE_API int a770_module_list_kernels(a770_module_t mod, char* buf, size_t buf_size, size_t* out_count);
A770_CORE_API int a770_module_get_global(a770_module_t mod, const char* name, void** out_ptr, size_t* out_bytes);
A770_CORE_API int a770_kernel_destroy(a770_kernel_t kernel);
A770_CORE_API int a770_kernel_get_properties(a770_kernel_t kernel, uint32_t* out_num_args, uint32_t* out_max_wg, uint32_t* out_local_mem, uint32_t* out_private_mem, uint32_t* out_spill_mem, uint32_t* out_required_sg);
A770_CORE_API int a770_kernel_launch(
    a770_kernel_t kernel,
    uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
    uint32_t block_x, uint32_t block_y, uint32_t block_z,
    uint32_t shared_mem_bytes,
    a770_stream_t stream,
    const void* const* arg_ptrs,
    const size_t* arg_sizes,
    uint32_t num_args,
    int has_dynamic_smem_arg);

typedef struct a770_graph_exec_s* a770_graph_exec_t;

enum {
    A770_L0_GNODE_KERNEL = 1,
    A770_L0_GNODE_MEMCPY = 2,
    A770_L0_GNODE_MEMSET = 3
};

typedef struct a770_l0_graph_node_desc_s {
    uint32_t type;
    a770_kernel_t kernel;
    uint32_t grid_x, grid_y, grid_z;
    uint32_t block_x, block_y, block_z;
    uint32_t shared_mem_bytes;
    uint32_t num_args;
    uint32_t has_dynamic_smem_arg;
    const void* const* arg_ptrs;
    const size_t* arg_sizes;
    void* dst;
    const void* src;
    size_t bytes;
    int kind;
    uint32_t memset_val;
    uint32_t memset_elem_size;
    size_t memset_count;
} a770_l0_graph_node_desc_t;

A770_CORE_API int a770_graph_exec_create(int device_index, const a770_l0_graph_node_desc_t* nodes, size_t count, a770_graph_exec_t* out_exec);
A770_CORE_API int a770_graph_exec_launch(a770_graph_exec_t exec, a770_stream_t stream);
A770_CORE_API int a770_graph_exec_destroy(a770_graph_exec_t exec);

/*
 * Append custom Level Zero commands directly into a stream's ring batch while the
 * core holds stream bookkeeping locks.
 *
 * Contract for the callback:
 *  - May ONLY call Level Zero append APIs (zeCommandListAppend*), never any a770_* API
 *    (re-acquiring ring_mu would deadlock) and never host-blocking waits.
 *  - Must return the number of kernel/copy commands appended (>= 0), or < 0 on error.
 *  - Argument pointers captured by Level Zero are snapshotted by AppendLaunchKernel,
 *    so stack-resident argument values in the caller are safe.
 * expected_cmds: estimated upper bound of commands the callback will append, used by
 * the core to flush the current ring slot first if it would exceed batch_limit.
 */
typedef int (*a770_l0_record_fn)(void* command_list, void* user_data);
A770_CORE_API int a770_stream_record_on_ring(
    a770_stream_t stream, uint32_t expected_cmds,
    a770_l0_record_fn fn, void* user_data);

#ifdef __cplusplus
}
#endif
