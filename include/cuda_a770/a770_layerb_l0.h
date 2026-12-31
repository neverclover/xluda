#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef _WIN32
#  if defined(A770_LB_EXPORTS)
#    define A770_LB_API __declspec(dllexport)
#  else
#    define A770_LB_API __declspec(dllimport)
#  endif
#else
#  define A770_LB_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define A770_LB_ABI_VERSION 1u
#define A770_LB_MAX_ARGS 64u

typedef struct a770_lb_kernel_s* a770_lb_kernel_t;

typedef struct a770_lb_stats_s {
    uint64_t launches_immediate;
    uint64_t launches_queue_ring;
    uint64_t errors_total;
    uint64_t kernels_created;
    uint64_t kernels_destroyed;
} a770_lb_stats_t;

/* Status codes */
#define A770_LB_OK 0
#define A770_LB_ERR_INVALID_ARG (-1)
#define A770_LB_ERR_L0 (-2)
#define A770_LB_ERR_SYCL8_EXPORT (-3)
#define A770_LB_ERR_ARG_COUNT_MISMATCH (-4)
#define A770_LB_ERR_CONTEXT_MISMATCH (-5)
#define A770_LB_ERR_GROUP_SIZE (-6)
#define A770_LB_ERR_TOO_MANY_ARGS (-7)
#define A770_LB_ERR_ENTRY_NOT_FOUND (-8)
#define A770_LB_ERR_LAYOUT (-9)

/* Check sycl8.dll availability and resolve its native handle helpers. */
A770_LB_API int a770_lb_runtime_check(void);

/* Thread-local human-readable error string from the most recent failed call on this thread. */
A770_LB_API const char* a770_lb_get_last_error(void);
A770_LB_API uint32_t a770_lb_last_l0_result(void);

/*
 * Create and validate a native ESIMD kernel inside the given PyTorch L0 ze_context.
 *
 * - Loads .zebin as ZE_MODULE_FORMAT_NATIVE.
 * - entry_name_or_null == NULL auto-selects the first mangled (_Z...) kernel name.
 * - Verifies zeKernelGetProperties().numKernelArgs == num_args (prevents ABI mismatches).
 * - Sets fixed group size (group_size_x, 1, 1) once; group_size_x must be in [1, 1024]
 *   (validated further by zeKernelSetGroupSize on device).
 * - Precomputes aligned argument offsets in an internal staging buffer readable via
 *   a770_lb_arg_storage() / a770_lb_arg_offset() so Python never allocates per-arg ctypes
 *   objects on the hot path.
 */
A770_LB_API a770_lb_kernel_t a770_lb_create_kernel(
    uint64_t ze_ctx,
    uint64_t ze_dev,
    const void* module_bytes,
    size_t module_size,
    const char* entry_name_or_null,
    const uint32_t* arg_sizes,
    uint32_t num_args,
    uint32_t group_size_x,
    int* out_status);

A770_LB_API void a770_lb_destroy_kernel(a770_lb_kernel_t kernel);

A770_LB_API void* a770_lb_arg_storage(a770_lb_kernel_t kernel);
A770_LB_API int a770_lb_arg_offset(a770_lb_kernel_t kernel, uint32_t index, uint32_t* out_offset);
A770_LB_API uint32_t a770_lb_num_args(a770_lb_kernel_t kernel);
A770_LB_API uint64_t a770_lb_kernel_properties(a770_lb_kernel_t kernel, uint32_t* local_mem, uint32_t* private_mem, uint32_t* spill_mem);

/*
 * Launch with values already written into a770_lb_arg_storage().
 *
 * Must be called serially per kernel handle (Python layer holds its RLock across argument
 * writes + this call). Zero per-argument ctypes calls happen inside this function:
 * it resolves torch's current stream native handle/context in C++, flushes pending SYCL
 * work via sycl8.dll ext_oneapi_prod, binds the pre-staged pointers, and appends to either
 * the immediate command list (is_imm=1) or a 32-slot IN_ORDER command-list/fence ring (is_imm=0).
 */
A770_LB_API int a770_lb_launch(void* sycl_queue_ptr, a770_lb_kernel_t kernel, uint32_t gx);

/*
 * Additive fast-launch and pre-recorded command-list replay API (backward compatible ABI).
 */
#define A770_LB_EX2_SKIP_PROD 2u

/*
 * Single launch using zeCommandListAppendLaunchKernelWithArguments (binds group size
 * and all pre-staged argument pointers in one L0 call).
 * flags = 0 (default) flushes sycl::queue::ext_oneapi_prod for SYCL/torch stream order.
 * flags = A770_LB_EX2_SKIP_PROD omits prod; for isolated benchmarks only after sync.
 */
A770_LB_API int a770_lb_launch_ex2(void* sycl_queue_ptr, a770_lb_kernel_t kernel, uint32_t gx, uint32_t flags);

/*
 * Pre-recorded regular command-list replay on one specific stream/queue.
 *
 * Sequence: a770_lb_replay_create(qptr, anchor_kernel, &handle), then
 * a770_lb_replay_append(handle, kernel, gx) for each node (argument values are read
 * from each kernel's staged storage at append time), then a770_lb_replay_close(handle).
 * After close, call a770_lb_replay_run(handle, qptr) on the SAME stream handle and ze_ctx.
 *
 * Argument values (including pointers) are baked into recorded lists; call
 * a770_lb_replay_reset(handle) before appending changed arguments. Replay objects
 * pin recorded kernel objects internally and drain GPU work in reset/destroy.
 *
 * Return codes for all functions: 0 on success, negative error on failure with
 * a770_lb_get_last_error() set. a770_lb_replay_run may additionally return +1 to
 * indicate execution via the synchronous queue fallback path (still a valid run).
 * a770_lb_replay_destroy drains outstanding work before freeing command lists.
 */
A770_LB_API int a770_lb_replay_create(void* sycl_queue_ptr, a770_lb_kernel_t anchor, void** out_handle);
A770_LB_API int a770_lb_replay_append(void* handle, a770_lb_kernel_t kernel, uint32_t gx);
A770_LB_API int a770_lb_replay_close(void* handle);
A770_LB_API int a770_lb_replay_run(void* handle, void* sycl_queue_ptr);
A770_LB_API int a770_lb_replay_reset(void* handle);
A770_LB_API int a770_lb_replay_stats(void* handle, uint64_t* out_nodes, uint64_t* out_runs, int* out_last_status);
A770_LB_API int a770_lb_replay_destroy(void* handle);

A770_LB_API void a770_lb_get_stats(a770_lb_stats_t* out_stats);

#ifdef __cplusplus
}
#endif
