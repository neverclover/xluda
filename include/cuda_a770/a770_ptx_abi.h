#pragma once
#include <cstdint>
#include <cstddef>

#ifdef A770_PTX_EXPORTS
#define A770_PTX_API __declspec(dllexport)
#else
#define A770_PTX_API __declspec(dllimport)
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define A770_MAX_KERNEL_PARAMS 64

typedef struct a770_kernel_param_meta_s {
    uint32_t index;
    uint32_t offset;
    uint32_t size;
    int is_pointer;
    int is_struct;
    char name[64];
} a770_kernel_param_meta_t;

typedef struct a770_kernel_meta_s {
    char name[256];
    uint32_t num_params;
    uint32_t req_sub_group_size;
    uint32_t uses_dynamic_smem;
    uint32_t static_smem_bytes;
    uint32_t uses_fp64;
    uint32_t uses_warp_ops;
    uint32_t uses_mma;
    uint32_t arg_sizes[A770_MAX_KERNEL_PARAMS];
    uint32_t arg_offsets[A770_MAX_KERNEL_PARAMS];
    uint8_t  arg_is_ptr[A770_MAX_KERNEL_PARAMS];
} a770_kernel_meta_t;

typedef struct a770_compiled_module_s* a770_compiled_module_t;

/* Compile CUDA image (raw PTX text, NVIDIA Fatbin 0xBA55ED50, ELF w/ .nv_fatbin, or OpenCL C source)
 * into native Intel GPU binary via in-process ocloc64.dll (with persistent SHA-256 disk cache).
 * is_opencl_source: 0 = auto-detect (PTX/Fatbin/ELF/OpenCL-marker), 1 = force OpenCL C source.
 * Returns 0 on success.
 */
A770_PTX_API int a770_ptx_compile_image(
    const void* image,
    size_t image_size,
    const char* device_name,     /* e.g. "dg2" */
    int is_opencl_source,
    const char* extra_options,   /* optional compiler options */
    a770_compiled_module_t* out_mod,
    char* err_buf,
    size_t err_buf_size);

/* Translate PTX text to Intel OpenCL C (for diagnostics / NVRTC / unit tests) */
A770_PTX_API int a770_ptx_translate_to_ocl(
    const char* ptx_text,
    size_t ptx_len,
    int fp64_mode,               /* 0 = Dekker df64 emulation, 1 = fast fp32 */
    char** out_ocl,
    size_t* out_ocl_len,
    char* err_buf,
    size_t err_buf_size);

A770_PTX_API void a770_ptx_free_buffer(void* p);

/* Extract PTX text strings from NVIDIA Fatbin / ELF / raw PTX */
A770_PTX_API int a770_fatbin_extract_ptx(
    const void* image,
    size_t image_size,
    char** out_ptx,
    size_t* out_ptx_len,
    int* out_has_sass_only,
    char* err_buf,
    size_t err_buf_size);

/* Query compiled module results */
A770_PTX_API int a770_compiled_get_binary(a770_compiled_module_t mod, const void** out_data, size_t* out_size, int* out_is_spirv);
A770_PTX_API int a770_compiled_was_cache_hit(a770_compiled_module_t mod);
A770_PTX_API uint32_t a770_compiled_kernel_count(a770_compiled_module_t mod);
A770_PTX_API int a770_compiled_get_kernel_meta(a770_compiled_module_t mod, uint32_t index, a770_kernel_meta_t* out_meta);
A770_PTX_API int a770_compiled_find_kernel_meta(a770_compiled_module_t mod, const char* name, a770_kernel_meta_t* out_meta);
A770_PTX_API const char* a770_compiled_get_ocl_source(a770_compiled_module_t mod);
A770_PTX_API void a770_compiled_destroy(a770_compiled_module_t mod);

/* Direct in-process ocloc compile helper */
A770_PTX_API int a770_ocloc_compile(
    const char* ocl_src,
    size_t ocl_len,
    const char* device_name,
    const char* options,
    uint8_t** out_bin,
    size_t* out_bin_size,
    char* err_buf,
    size_t err_buf_size);

/* Count top-level .entry kernel definitions in PTX text (brace-depth-aware). */
A770_PTX_API uint32_t a770_ptx_count_entries(
    const char* ptx_text,
    size_t ptx_len);

/* Slice PTX text to a single .entry kernel (+ transitive .func callees + module directives/globals)
 * and compile it via ptx_translate_internal + ocloc with persistent SHA-256 disk cache.
 * Returns 0 on success.
 */
A770_PTX_API int a770_ptx_compile_single_entry(
    const char* ptx_text,
    size_t ptx_len,
    const char* entry_name,
    const char* device_name,
    const char* extra_options,
    a770_compiled_module_t* out_mod,
    char* err_buf,
    size_t err_buf_size);

/* Module-level PTX global/const symbol metadata (appended ABI - backwards compatible). */
typedef struct a770_ptx_global_meta_s {
    char name[256];
    uint32_t space;             /* 0 = .global, 1 = .const, 2 = .shared */
    uint32_t alignment;         /* alignment in bytes (default 4) */
    uint64_t size_bytes;        /* declared byte size */
    uint32_t init_bytes_offset; /* byte offset into init_blob */
    uint32_t init_bytes_size;   /* byte length of initializer (0 if uninitialized) */
} a770_ptx_global_meta_t;

/* Extract module-level .const/.global/.shared variable declarations and initializer bytes from PTX.
 * Free *out_globals and *out_init_blob with a770_ptx_free_buffer().
 * Returns 0 on success.
 */
A770_PTX_API int a770_ptx_extract_globals(
    const char* ptx_text,
    size_t ptx_len,
    a770_ptx_global_meta_t** out_globals,
    uint32_t* out_count,
    uint8_t** out_init_blob,
    size_t* out_init_blob_size);

/* Query module-level globals recorded in a compiled module (when available). */
A770_PTX_API uint32_t a770_compiled_global_count(a770_compiled_module_t mod);
A770_PTX_API int a770_compiled_get_global_meta(
    a770_compiled_module_t mod,
    uint32_t index,
    a770_ptx_global_meta_t* out_meta);

/* Slice PTX text to a single .entry kernel (+ transitive .func callees + referenced .const/.global)
 * without compiling. Free *out_slice with a770_ptx_free_buffer().
 * Returns 0 on success.
 */
A770_PTX_API int a770_ptx_slice_single_entry(
    const char* ptx_text,
    size_t ptx_len,
    const char* entry_name,
    char** out_slice,
    size_t* out_slice_len,
    char* err_buf,
    size_t err_buf_size);

/* Force-recompile / extended compile entries for selective cache-invalidation retry.
 * A770_PTX_COMPILE_FLAG_FORCE_RECOMPILE (1): skip all disk cache reads, delete stale entry before
 * compiling, and atomically write fresh result on success; never alters ocloc -options.
 * Legacy entry points delegate with flags = 0.
 */
#define A770_PTX_COMPILE_FLAG_FORCE_RECOMPILE 1

A770_PTX_API int a770_ptx_compile_image_ex(
    const void* image, size_t image_size, const char* device_name,
    int is_opencl_source, const char* extra_options,
    a770_compiled_module_t* out_mod, char* err_buf, size_t err_buf_size, int flags);

A770_PTX_API int a770_ptx_compile_single_entry_ex(
    const char* ptx_text, size_t ptx_len, const char* entry_name, const char* device_name,
    const char* extra_options, a770_compiled_module_t* out_mod,
    char* err_buf, size_t err_buf_size, int flags);

/* Returns exact on-disk .a770bin cache path for a compiled module (0 on success, nonzero if uncached). */
A770_PTX_API int a770_compiled_get_cache_path(a770_compiled_module_t mod, char* out_path, size_t buf_cap);

/* Canonical six-field JSON SHA-256 matching tools/cache_fingerprint_retry_model.compute_cache_key. */
A770_PTX_API int a770_ptx_compute_cache_key_sha256(
    const char* source_sha256, int32_t target_sm, const char* compiler_fp, const char* driver_fp,
    int32_t cache_version, const char* extra_salt, char* out65, size_t cap);

/* P1.3b explicit-target entries. target_sm == 0 resolves legacy effective PTX target once.
 * Legacy entry points above delegate with target_sm = 0 and keep identical behavior/keys. */
A770_PTX_API int a770_fatbin_extract_ptx_for_target(
    const void* image, size_t image_size, int32_t target_sm,
    char** out_ptx, size_t* out_ptx_len, int* out_has_sass_only,
    char* err_buf, size_t err_buf_size);
A770_PTX_API int a770_ptx_compile_image_for_target(
    const void* image, size_t image_size, const char* device_name,
    int is_opencl_source, const char* extra_options, int32_t target_sm,
    a770_compiled_module_t* out_mod, char* err_buf, size_t err_buf_size, int flags);
A770_PTX_API int a770_ptx_compile_single_entry_for_target(
    const char* ptx_text, size_t ptx_len, const char* entry_name,
    const char* device_name, const char* extra_options, int32_t target_sm,
    a770_compiled_module_t* out_mod, char* err_buf, size_t err_buf_size, int flags);
A770_PTX_API int a770_ptx_parse_metadata(
    const char* ptx_text, size_t ptx_len,
    int32_t* out_ptx_version, int32_t* out_target_arch);
A770_PTX_API int a770_test_select_ptx_entry_v1(
    const int32_t* archs, const int32_t* ptx_vers, size_t n, int32_t target_sm,
    int64_t* out_index, int32_t* out_match_kind);

#ifdef __cplusplus
}
#endif
