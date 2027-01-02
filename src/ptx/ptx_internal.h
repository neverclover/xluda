#pragma once
#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>

#include "cuda_a770/a770_ptx_abi.h"
#include "cuda_a770/a770_log.h"

namespace a770 {

void ptx_set_error(char* err_buf, size_t err_buf_size, const char* fmt, ...);

/* Clean FIPS 180-4 SHA-256 */
struct Sha256 {
    uint32_t state[8];
    uint64_t bitcount;
    uint8_t  buffer[64];
    size_t   buf_len;

    Sha256();
    void update(const void* data, size_t len);
    void finalize(uint8_t out[32]);
    std::string finalize_hex();
};

/* Fatbin / ELF / Wrapper / PTX / OpenCL-marker unpacker */
struct FatbinPtxEntry {
    std::string ptx;
    uint32_t arch = 0;        /* e.g. 75 for sm_75 */
    uint32_t ptx_ver = 0;     /* e.g. 80 for .version 8.0 */
};

bool is_a770_ocl_marker(const char* data, size_t size);
bool looks_like_ptx_text(const char* data, size_t size);

bool fatbin_extract_internal(
    const void* image,
    size_t image_size,
    std::vector<FatbinPtxEntry>& out_entries,
    bool& out_has_sass_only,
    bool& out_is_ocl_marker,
    std::string& out_err);

/* Select preferred PTX entry: explicit target_sm overload, or legacy effective target for 1-arg. */
const FatbinPtxEntry* select_best_ptx_entry(const std::vector<FatbinPtxEntry>& entries);
const FatbinPtxEntry* select_best_ptx_entry(const std::vector<FatbinPtxEntry>& entries, int target_sm);

/* PTX -> Intel OpenCL C 2.0 translator */
bool ptx_translate_internal(
    const char* ptx_text,
    size_t ptx_len,
    int fp64_mode,
    std::string& out_ocl,
    std::vector<a770_kernel_meta_t>& out_kernels,
    std::string& out_err);

/* Extract best-effort kernel metadata from raw OpenCL C source (e.g. NVRTC output) */
void parse_ocl_kernel_meta(
    const std::string& ocl_src,
    std::vector<a770_kernel_meta_t>& out_kernels);

/* Brace-depth-aware PTX entry counter & single-entry transitive slicer */
uint32_t ptx_count_entries_internal(const char* ptx_text, size_t ptx_len);
bool slice_ptx_single_entry(
    const char* ptx_text,
    size_t ptx_len,
    const char* entry_name,
    std::string& out_slice,
    std::string& out_err);

} // namespace a770
