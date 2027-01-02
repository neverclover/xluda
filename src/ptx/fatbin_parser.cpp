#include "ptx_internal.h"
#include "cuda_a770/compute_cap.h"

#include <algorithm>
#include <cctype>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace a770 {

void ptx_set_error(char* err_buf, size_t err_buf_size, const char* fmt, ...) {
    if (!err_buf || err_buf_size == 0) return;
    va_list args;
    va_start(args, fmt);
    std::vsnprintf(err_buf, err_buf_size, fmt, args);
    va_end(args);
    err_buf[err_buf_size - 1] = '\0';
}

/* ============================================================================
 * Constants & Header Structures
 * ============================================================================ */

static constexpr uint32_t kFatbinMagic        = 0xBA55ED50u;
static constexpr uint32_t kFatbinWrapperMagic = 0x466243B1u;
static constexpr uint32_t kZstdMagic          = 0xFD2FB528u;
static constexpr uint16_t kFatbinKindPTX      = 1;
static constexpr uint16_t kFatbinKindELF      = 2;
static constexpr uint64_t kFatbinFlagCompressDeflate = 0x1000ull;
static constexpr uint64_t kFatbinFlagCompressLz4     = 0x2000ull;
static constexpr uint64_t kFatbinFlagCompressZstd    = 0x8000ull;

#pragma pack(push, 1)
struct FatbinHeader {
    uint32_t magic;
    uint16_t version;
    uint16_t header_size;
    uint64_t data_size;
};

struct FatbinWrapper {
    uint32_t magic;
    uint32_t version;
    const void* data;
    void* filename_or_fatbins;
};

/* Exact NVIDIA fatbin entry header layout (verified against ZLUDA-ref & llama.cpp b13791 ehdr=88) */
struct FatbinEntryHeader {
    uint16_t kind;              /* +0x00: 1 = PTX, 2 = ELF/SASS */
    uint16_t version;           /* +0x02: commonly 0x0101 */
    uint32_t header_size;       /* +0x04: commonly 0x40, 0x48, 0x58 (88 for PTX) */
    uint32_t payload_size;      /* +0x08: padded payload size in bytes */
    uint32_t unknown0;          /* +0x0C */
    uint32_t compressed_size;   /* +0x10: compressed byte count (0 if uncompressed) */
    uint32_t unknown1;          /* +0x14 */
    uint32_t unknown2;          /* +0x18 */
    uint32_t arch;              /* +0x1C: SM version (e.g. 50, 61, 70, 75, 80, 90) */
    uint32_t bit_width;         /* +0x20: 32 or 64 */
    uint32_t unknown3;          /* +0x24 */
    uint64_t flags;             /* +0x28: 0x01=64b, 0x40=Win, 0x1000=deflate, 0x2000=LZ4, 0x8000=ZSTD */
    uint64_t unknown5;          /* +0x30 */
    uint64_t uncompressed_size; /* +0x38: exact decompressed size when compressed */
};

/* ELF64 / ELF32 minimal headers */
struct Elf64Ehdr {
    uint8_t  e_ident[16];
    uint16_t e_type;
    uint16_t e_machine;
    uint32_t e_version;
    uint64_t e_entry;
    uint64_t e_phoff;
    uint64_t e_shoff;
    uint32_t e_flags;
    uint16_t e_ehsize;
    uint16_t e_phentsize;
    uint16_t e_phnum;
    uint16_t e_shentsize;
    uint16_t e_shnum;
    uint16_t e_shstrndx;
};

struct Elf64Shdr {
    uint32_t sh_name;
    uint32_t sh_type;
    uint64_t sh_flags;
    uint64_t sh_addr;
    uint64_t sh_offset;
    uint64_t sh_size;
    uint32_t sh_link;
    uint32_t sh_info;
    uint64_t sh_addralign;
    uint64_t sh_entsize;
};

struct Elf32Ehdr {
    uint8_t  e_ident[16];
    uint16_t e_type;
    uint16_t e_machine;
    uint32_t e_version;
    uint32_t e_entry;
    uint32_t e_phoff;
    uint32_t e_shoff;
    uint32_t e_flags;
    uint16_t e_ehsize;
    uint16_t e_phentsize;
    uint16_t e_phnum;
    uint16_t e_shentsize;
    uint16_t e_shnum;
    uint16_t e_shstrndx;
};

struct Elf32Shdr {
    uint32_t sh_name;
    uint32_t sh_type;
    uint32_t sh_flags;
    uint32_t sh_addr;
    uint32_t sh_offset;
    uint32_t sh_size;
    uint32_t sh_link;
    uint32_t sh_info;
    uint32_t sh_addralign;
    uint32_t sh_entsize;
};
#pragma pack(pop)

/* ============================================================================
 * Built-in LZ4 Raw Block Decompressor
 * ============================================================================ */

static int lz4_decompress_block(
    const uint8_t* src, size_t src_size,
    uint8_t* dst, size_t dst_cap,
    size_t* out_written)
{
    size_t sp = 0;
    size_t dp = 0;

    while (sp < src_size) {
        uint8_t token = src[sp++];

        /* Literal length */
        size_t lit_len = (token >> 4) & 0x0F;
        if (lit_len == 15) {
            uint8_t s;
            do {
                if (sp >= src_size) return -1;
                s = src[sp++];
                lit_len += s;
            } while (s == 255);
        }

        if (lit_len > src_size - sp) return -2;
        if (lit_len > dst_cap - dp) return -3;
        if (lit_len > 0) {
            std::memcpy(dst + dp, src + sp, lit_len);
            sp += lit_len;
            dp += lit_len;
        }

        if (sp >= src_size) break;
        /* NVIDIA fatbins sometimes pad compressed blocks with trailing zero bytes */
        if (sp + 2 > src_size) break;

        uint16_t offset = static_cast<uint16_t>(src[sp]) |
                          (static_cast<uint16_t>(src[sp + 1]) << 8);
        sp += 2;

        if (offset == 0) {
            /* Zero offset can appear in padded end of CUDA LZ4 streams */
            if (dp == dst_cap) break;
            return -4;
        }
        if (offset > dp) return -5;

        /* Match length */
        size_t match_len = (token & 0x0F) + 4;
        if ((token & 0x0F) == 15) {
            uint8_t s;
            do {
                if (sp >= src_size) return -6;
                s = src[sp++];
                match_len += s;
            } while (s == 255);
        }

        if (match_len > dst_cap - dp) return -7;
        /* Byte-by-byte copy handles overlapping matches safely */
        size_t match_pos = dp - offset;
        for (size_t i = 0; i < match_len; ++i) {
            dst[dp++] = dst[match_pos++];
        }
    }

    if (out_written) *out_written = dp;
    return 0;
}

/* ============================================================================
 * Optional Dynamic ZSTD / Zlib Helpers
 * ============================================================================ */

using FnZstdDecompress = size_t(__cdecl*)(void* dst, size_t dstCap, const void* src, size_t srcSize);
using FnZstdIsError    = unsigned(__cdecl*)(size_t code);
using FnZlibUncompress = int(__cdecl*)(uint8_t* dest, unsigned long* destLen, const uint8_t* source, unsigned long sourceLen);

static bool try_zstd_decompress(
    const uint8_t* src, size_t src_size,
    size_t expected_size, std::vector<uint8_t>& out,
    std::string& err)
{
    static std::mutex s_mu;
    static bool s_loaded = false;
    static FnZstdDecompress s_decomp = nullptr;
    static FnZstdIsError s_is_err = nullptr;
    {
        std::lock_guard<std::mutex> lk(s_mu);
        if (!s_loaded) {
            s_loaded = true;
            const char* candidates[] = { "zstd.dll", "libzstd.dll" };
            for (const char* name : candidates) {
                HMODULE h = LoadLibraryA(name);
                if (h) {
                    s_decomp = reinterpret_cast<FnZstdDecompress>(GetProcAddress(h, "ZSTD_decompress"));
                    s_is_err = reinterpret_cast<FnZstdIsError>(GetProcAddress(h, "ZSTD_isError"));
                    if (s_decomp && s_is_err) break;
                    s_decomp = nullptr;
                    s_is_err = nullptr;
                }
            }
        }
    }
    if (!s_decomp) {
        err = "Fatbin entry uses ZSTD compression (magic 0xFD2FB528), but zstd.dll/libzstd.dll was not found on PATH";
        return false;
    }
    out.resize(expected_size);
    size_t r = s_decomp(out.data(), expected_size, src, src_size);
    if (s_is_err(r)) {
        err = "ZSTD_decompress failed on fatbin PTX entry";
        out.clear();
        return false;
    }
    out.resize(r);
    return true;
}

static bool is_zlib_header(const uint8_t* data, size_t size) {
    if (size < 6) return false;
    uint8_t cmf = data[0];
    uint8_t flg = data[1];
    if ((cmf & 0x0F) != 8) return false;
    if ((cmf >> 4) > 7) return false;
    if (((static_cast<uint16_t>(cmf) << 8) | flg) % 31 != 0) return false;
    return true;
}

static bool try_zlib_decompress(
    const uint8_t* src, size_t src_size,
    size_t expected_size, std::vector<uint8_t>& out,
    std::string& err)
{
    static std::mutex s_mu;
    static bool s_loaded = false;
    static FnZlibUncompress s_uncomp = nullptr;
    {
        std::lock_guard<std::mutex> lk(s_mu);
        if (!s_loaded) {
            s_loaded = true;
            const char* candidates[] = { "zlib1.dll", "zlib.dll", "zlibwapi.dll" };
            for (const char* name : candidates) {
                HMODULE h = LoadLibraryA(name);
                if (h) {
                    s_uncomp = reinterpret_cast<FnZlibUncompress>(GetProcAddress(h, "uncompress"));
                    if (s_uncomp) break;
                }
            }
        }
    }
    if (!s_uncomp) {
        err = "Fatbin entry uses zlib compression, but zlib1.dll/zlib.dll was not found on PATH";
        return false;
    }
    out.resize(expected_size);
    unsigned long dest_len = static_cast<unsigned long>(expected_size);
    int rc = s_uncomp(out.data(), &dest_len, src, static_cast<unsigned long>(src_size));
    if (rc != 0) {
        err = "zlib uncompress() failed on fatbin PTX entry (rc=" + std::to_string(rc) + ")";
        out.clear();
        return false;
    }
    out.resize(dest_len);
    return true;
}

/* ============================================================================
 * Format Detection Helpers
 * ============================================================================ */

static size_t skip_ws_and_comments(const char* s, size_t n) {
    size_t i = 0;
    if (n >= 3 && (uint8_t)s[0] == 0xEF && (uint8_t)s[1] == 0xBB && (uint8_t)s[2] == 0xBF) {
        i = 3;
    }
    while (i < n) {
        char c = s[i];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f' || c == '\v') {
            ++i;
            continue;
        }
        if (c == '/' && i + 1 < n && s[i + 1] == '/') {
            i += 2;
            while (i < n && s[i] != '\n') ++i;
            continue;
        }
        if (c == '/' && i + 1 < n && s[i + 1] == '*') {
            i += 2;
            while (i + 1 < n && !(s[i] == '*' && s[i + 1] == '/')) ++i;
            i = (i + 1 < n) ? (i + 2) : n;
            continue;
        }
        break;
    }
    return i;
}

static bool starts_with(const char* s, size_t n, const char* prefix) {
    size_t plen = std::strlen(prefix);
    return n >= plen && std::memcmp(s, prefix, plen) == 0;
}

bool is_a770_ocl_marker(const char* data, size_t size) {
    if (!data || size < 18) return false;
    size_t i = 0;
    if (size >= 3 && (uint8_t)data[0] == 0xEF && (uint8_t)data[1] == 0xBB && (uint8_t)data[2] == 0xBF) i = 3;
    while (i < size && (data[i] == ' ' || data[i] == '\t' || data[i] == '\r' || data[i] == '\n')) ++i;
    const char* marker = "/* A770_OCL_SOURCE */";
    const char* marker_tight = "/*A770_OCL_SOURCE*/";
    return starts_with(data + i, size - i, marker) || starts_with(data + i, size - i, marker_tight);
}

bool looks_like_ptx_text(const char* data, size_t size) {
    if (!data || size < 8) return false;
    /* Reject obvious binary inputs early */
    size_t check_n = std::min<size_t>(size, 64);
    for (size_t k = 0; k < check_n; ++k) {
        uint8_t c = static_cast<uint8_t>(data[k]);
        if (c == 0) {
            /* Null byte before any text directive => binary */
            return false;
        }
    }
    size_t off = skip_ws_and_comments(data, size);
    if (off >= size) return false;
    const char* p = data + off;
    size_t rem = size - off;
    return starts_with(p, rem, ".version") ||
           starts_with(p, rem, ".target") ||
           starts_with(p, rem, ".address_size") ||
           starts_with(p, rem, ".visible") ||
           starts_with(p, rem, ".extern") ||
           starts_with(p, rem, ".entry") ||
           starts_with(p, rem, ".func");
}

static uint32_t parse_ptx_version_from_text(const std::string& ptx) {
    size_t pos = ptx.find(".version");
    if (pos == std::string::npos) return 0;
    pos += 8;
    while (pos < ptx.size() && (ptx[pos] == ' ' || ptx[pos] == '\t')) ++pos;
    uint32_t maj = 0, min = 0;
    while (pos < ptx.size() && std::isdigit((unsigned char)ptx[pos])) {
        maj = maj * 10 + (ptx[pos++] - '0');
    }
    if (pos < ptx.size() && ptx[pos] == '.') {
        ++pos;
        while (pos < ptx.size() && std::isdigit((unsigned char)ptx[pos])) {
            min = min * 10 + (ptx[pos++] - '0');
        }
    }
    return maj * 10 + min;
}

static uint32_t parse_ptx_arch_from_text(const std::string& ptx) {
    size_t pos = ptx.find(".target");
    if (pos == std::string::npos) return 0;
    size_t sm = ptx.find("sm_", pos);
    if (sm == std::string::npos || sm - pos > 64) return 0;
    sm += 3;
    uint32_t arch = 0;
    while (sm < ptx.size() && std::isdigit((unsigned char)ptx[sm])) {
        arch = arch * 10 + (ptx[sm++] - '0');
    }
    return arch;
}

static std::string trim_nul_bytes(const uint8_t* data, size_t size) {
    size_t len = 0;
    while (len < size && data[len] != 0) ++len;
    return std::string(reinterpret_cast<const char*>(data), len);
}

/* ============================================================================
 * Fatbin Buffer Parser (supports multiple concatenated 0xBA55ED50 blocks)
 * ============================================================================ */

static bool parse_fatbin_buffer(
    const uint8_t* data, size_t size,
    std::vector<FatbinPtxEntry>& out_entries,
    bool& out_has_elf,
    std::string& out_err)
{
    size_t fb_off = 0;
    bool parsed_any = false;

    while (fb_off + sizeof(FatbinHeader) <= size) {
        FatbinHeader hdr{};
        std::memcpy(&hdr, data + fb_off, sizeof(hdr));
        if (hdr.magic != kFatbinMagic) break;

        if (hdr.header_size < sizeof(FatbinHeader) || fb_off + hdr.header_size > size) {
            if (!parsed_any) {
                out_err = "Invalid fatbin header_size";
                return false;
            }
            break;
        }

        size_t data_end = fb_off + hdr.header_size + static_cast<size_t>(hdr.data_size);
        if (data_end > size) data_end = size;
        parsed_any = true;

        size_t entry_off = fb_off + hdr.header_size;
        while (entry_off + 16 <= data_end) {
            FatbinEntryHeader eh{};
            size_t avail = data_end - entry_off;
            std::memcpy(&eh, data + entry_off, std::min<size_t>(avail, sizeof(eh)));

            if (eh.header_size < 16 || entry_off + eh.header_size > data_end) {
                break;
            }

            size_t payload_off = entry_off + eh.header_size;
            size_t step_payload = static_cast<size_t>(std::max<uint32_t>(eh.payload_size, eh.compressed_size));
            if (payload_off + step_payload > data_end) {
                step_payload = data_end - payload_off;
            }
            const uint8_t* payload = data + payload_off;

            if (eh.kind == kFatbinKindELF) {
                out_has_elf = true;
            } else if (eh.kind == kFatbinKindPTX) {
                bool flag_lz4     = (eh.header_size >= 0x30) && ((eh.flags & kFatbinFlagCompressLz4) != 0);
                bool flag_deflate = (eh.header_size >= 0x30) && ((eh.flags & kFatbinFlagCompressDeflate) != 0);
                bool flag_zstd    = (eh.header_size >= 0x30) && ((eh.flags & kFatbinFlagCompressZstd) != 0);
                bool is_compressed = flag_lz4 || flag_deflate || flag_zstd ||
                                     (eh.compressed_size > 0) ||
                                     (eh.header_size >= 0x40 && eh.uncompressed_size > 0);

                std::string ptx_str;
                if (!is_compressed) {
                    size_t raw_len = (eh.payload_size > 0 && eh.payload_size <= step_payload)
                        ? static_cast<size_t>(eh.payload_size)
                        : step_payload;
                    ptx_str = trim_nul_bytes(payload, raw_len);
                } else {
                    size_t src_len = (eh.compressed_size > 0 && eh.compressed_size <= step_payload)
                        ? static_cast<size_t>(eh.compressed_size)
                        : step_payload;
                    size_t dst_cap = (eh.header_size >= 0x40 && eh.uncompressed_size > 0)
                        ? static_cast<size_t>(eh.uncompressed_size)
                        : (step_payload * 8 + 4096);
                    if (dst_cap < 1024) dst_cap = 1024;

                    uint32_t magic32 = 0;
                    if (src_len >= 4) std::memcpy(&magic32, payload, 4);

                    std::vector<uint8_t> decomp;
                    std::string comp_err;
                    bool ok = false;

                    if (flag_zstd || magic32 == kZstdMagic) {
                        ok = try_zstd_decompress(payload, src_len, dst_cap, decomp, comp_err);
                    } else if (flag_deflate || is_zlib_header(payload, src_len)) {
                        ok = try_zlib_decompress(payload, src_len, dst_cap, decomp, comp_err);
                    } else {
                        /* NVIDIA CUDA LZ4 raw block (grow dst buffer up to 64 MB if needed) */
                        static constexpr size_t kMaxDecomp = 64ull * 1024ull * 1024ull;
                        size_t cur_cap = dst_cap;
                        int rc = -1;
                        while (cur_cap <= kMaxDecomp) {
                            decomp.resize(cur_cap);
                            size_t written = 0;
                            rc = lz4_decompress_block(payload, src_len, decomp.data(), cur_cap, &written);
                            if (rc == 0 && written > 0) {
                                decomp.resize(written);
                                ok = true;
                                break;
                            }
                            if (rc == -3 || rc == -7) {
                                cur_cap *= 2;
                                continue;
                            }
                            break;
                        }
                        if (!ok && src_len != step_payload) {
                            decomp.resize(dst_cap);
                            size_t written = 0;
                            rc = lz4_decompress_block(payload, step_payload, decomp.data(), dst_cap, &written);
                            if (rc == 0 && written > 0) {
                                decomp.resize(written);
                                ok = true;
                            }
                        }
                        if (!ok) {
                            comp_err = "Built-in LZ4 block decompression failed on fatbin PTX entry (rc=" +
                                       std::to_string(rc) + ", src=" + std::to_string(src_len) +
                                       ", expected=" + std::to_string(dst_cap) +
                                       ", ehdr=" + std::to_string(eh.header_size) + ")";
                        }
                    }

                    if (!ok) {
                        out_err = comp_err;
                        A770_WARN("%s", comp_err.c_str());
                    } else {
                        ptx_str = trim_nul_bytes(decomp.data(), decomp.size());
                    }
                }

                if (!ptx_str.empty() && looks_like_ptx_text(ptx_str.data(), ptx_str.size())) {
                    FatbinPtxEntry e;
                    e.arch = (eh.header_size >= 0x20 && eh.arch > 0) ? eh.arch : parse_ptx_arch_from_text(ptx_str);
                    e.ptx_ver = parse_ptx_version_from_text(ptx_str);
                    e.ptx = std::move(ptx_str);
                    out_entries.push_back(std::move(e));
                }
            }

            size_t next_off = payload_off + step_payload;
            if (next_off <= entry_off) break;
            entry_off = next_off;
        }

        fb_off = data_end;
        /* Skip zero padding between concatenated fatbins */
        while (fb_off + 4 <= size) {
            uint32_t m = 0;
            std::memcpy(&m, data + fb_off, 4);
            if (m == kFatbinMagic) break;
            if (m != 0) break;
            fb_off += 4;
        }
    }

    return parsed_any;
}

/* ============================================================================
 * Safe Memory Read Helper for __fatBinC_Wrapper_t Pointers
 * ============================================================================ */

static bool is_readable_ptr(const void* ptr, size_t min_bytes) {
    if (!ptr) return false;
    MEMORY_BASIC_INFORMATION mbi{};
    if (VirtualQuery(ptr, &mbi, sizeof(mbi)) == 0) return false;
    if (mbi.State != MEM_COMMIT) return false;
    const DWORD readable = PAGE_READONLY | PAGE_READWRITE | PAGE_WRITECOPY |
                           PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY;
    if ((mbi.Protect & readable) == 0 || (mbi.Protect & PAGE_GUARD) != 0) return false;
    uintptr_t base = reinterpret_cast<uintptr_t>(mbi.BaseAddress);
    uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    if (addr < base) return false;
    return (addr - base) + min_bytes <= mbi.RegionSize;
}

static bool parse_fatbin_from_ptr(
    const void* ptr,
    std::vector<FatbinPtxEntry>& out_entries,
    bool& out_has_elf,
    std::string& out_err)
{
    if (!is_readable_ptr(ptr, sizeof(FatbinHeader))) {
        out_err = "Fatbin wrapper data pointer is unreadable";
        return false;
    }
    FatbinHeader hdr{};
    std::memcpy(&hdr, ptr, sizeof(hdr));
    if (hdr.magic != kFatbinMagic) {
        /* Could point directly to raw PTX text */
        MEMORY_BASIC_INFORMATION mbi{};
        VirtualQuery(ptr, &mbi, sizeof(mbi));
        size_t max_len = mbi.RegionSize - (reinterpret_cast<uintptr_t>(ptr) - reinterpret_cast<uintptr_t>(mbi.BaseAddress));
        size_t cap = std::min<size_t>(max_len, 64ull * 1024ull * 1024ull);
        const char* cs = reinterpret_cast<const char*>(ptr);
        if (looks_like_ptx_text(cs, std::min<size_t>(cap, 4096))) {
            size_t len = strnlen(cs, cap);
            FatbinPtxEntry e;
            e.ptx.assign(cs, len);
            e.arch = parse_ptx_arch_from_text(e.ptx);
            e.ptx_ver = parse_ptx_version_from_text(e.ptx);
            out_entries.push_back(std::move(e));
            return true;
        }
        out_err = "Fatbin wrapper data pointer does not reference 0xBA55ED50 magic";
        return false;
    }
    size_t total = static_cast<size_t>(hdr.header_size) + static_cast<size_t>(hdr.data_size);
    if (!is_readable_ptr(ptr, total)) {
        out_err = "Fatbin header claims size beyond readable memory region";
        return false;
    }
    return parse_fatbin_buffer(reinterpret_cast<const uint8_t*>(ptr), total, out_entries, out_has_elf, out_err);
}

/* ============================================================================
 * ELF Container Scanner (.nv_fatbin, .nv_fatbin_rel, __nv_relfatbin, .text)
 * ============================================================================ */

static void scan_bytes_for_fatbins_or_ptx(
    const uint8_t* data, size_t size,
    bool allow_raw_ptx_scan,
    std::vector<FatbinPtxEntry>& out_entries,
    bool& out_has_elf,
    std::string& out_err)
{
    size_t pos = 0;
    while (pos + sizeof(FatbinHeader) <= size) {
        uint32_t m = 0;
        std::memcpy(&m, data + pos, 4);
        if (m == kFatbinMagic) {
            FatbinHeader hdr{};
            std::memcpy(&hdr, data + pos, sizeof(hdr));
            if (hdr.header_size >= sizeof(FatbinHeader) && hdr.header_size <= 256 &&
                hdr.data_size > 0 && hdr.data_size <= size - pos) {
                size_t chunk = static_cast<size_t>(hdr.header_size + hdr.data_size);
                parse_fatbin_buffer(data + pos, chunk, out_entries, out_has_elf, out_err);
                pos += chunk;
                continue;
            }
        }
        pos += 4;
    }

    if (out_entries.empty() && allow_raw_ptx_scan) {
        const char* cs = reinterpret_cast<const char*>(data);
        const char* needle = ".version ";
        size_t nlen = std::strlen(needle);
        for (size_t i = 0; i + nlen < size; ++i) {
            if (std::memcmp(cs + i, needle, nlen) == 0) {
                size_t end = i;
                while (end < size && cs[end] != '\0') ++end;
                std::string cand(cs + i, end - i);
                if (cand.find(".target") != std::string::npos && cand.find(".entry") != std::string::npos) {
                    FatbinPtxEntry e;
                    e.arch = parse_ptx_arch_from_text(cand);
                    e.ptx_ver = parse_ptx_version_from_text(cand);
                    e.ptx = std::move(cand);
                    out_entries.push_back(std::move(e));
                }
                i = end;
            }
        }
    }
}

static bool parse_elf_container(
    const uint8_t* data, size_t size,
    std::vector<FatbinPtxEntry>& out_entries,
    bool& out_has_elf,
    std::string& out_err)
{
    if (size < 16 || data[0] != 0x7F || data[1] != 'E' || data[2] != 'L' || data[3] != 'F') {
        return false;
    }
    uint8_t elf_class = data[4]; /* 1 = ELF32, 2 = ELF64 */
    auto is_priority_section = [](const char* name) {
        return std::strcmp(name, ".nv_fatbin") == 0 ||
               std::strcmp(name, ".nv_fatbin_rel") == 0 ||
               std::strcmp(name, "__nv_relfatbin") == 0 ||
               std::strcmp(name, ".nvFatBinSegment") == 0;
    };
    auto is_fallback_section = [](const char* name) {
        return std::strcmp(name, ".text") == 0 ||
               std::strcmp(name, ".rodata") == 0 ||
               std::strstr(name, "fatbin") != nullptr;
    };

    std::vector<std::pair<size_t, size_t>> priority_ranges;
    std::vector<std::pair<size_t, size_t>> fallback_ranges;

    if (elf_class == 2 && size >= sizeof(Elf64Ehdr)) {
        Elf64Ehdr eh{};
        std::memcpy(&eh, data, sizeof(eh));
        if (eh.e_shoff > 0 && eh.e_shentsize >= sizeof(Elf64Shdr) &&
            eh.e_shoff + static_cast<uint64_t>(eh.e_shnum) * eh.e_shentsize <= size &&
            eh.e_shstrndx < eh.e_shnum) {
            Elf64Shdr shstr{};
            std::memcpy(&shstr, data + eh.e_shoff + static_cast<uint64_t>(eh.e_shstrndx) * eh.e_shentsize, sizeof(shstr));
            const char* strtab = (shstr.sh_offset < size)
                ? reinterpret_cast<const char*>(data + shstr.sh_offset) : nullptr;
            size_t strsz = (shstr.sh_offset < size) ? std::min<size_t>(static_cast<size_t>(shstr.sh_size), size - static_cast<size_t>(shstr.sh_offset)) : 0;

            for (uint16_t i = 0; i < eh.e_shnum; ++i) {
                Elf64Shdr sh{};
                std::memcpy(&sh, data + eh.e_shoff + static_cast<uint64_t>(i) * eh.e_shentsize, sizeof(sh));
                if (sh.sh_offset >= size || sh.sh_size == 0) continue;
                size_t sec_sz = std::min<size_t>(static_cast<size_t>(sh.sh_size), size - static_cast<size_t>(sh.sh_offset));
                const char* sname = (strtab && sh.sh_name < strsz) ? (strtab + sh.sh_name) : "";
                if (is_priority_section(sname)) {
                    priority_ranges.emplace_back(static_cast<size_t>(sh.sh_offset), sec_sz);
                } else if (is_fallback_section(sname)) {
                    fallback_ranges.emplace_back(static_cast<size_t>(sh.sh_offset), sec_sz);
                }
            }
        }
    } else if (elf_class == 1 && size >= sizeof(Elf32Ehdr)) {
        Elf32Ehdr eh{};
        std::memcpy(&eh, data, sizeof(eh));
        if (eh.e_shoff > 0 && eh.e_shentsize >= sizeof(Elf32Shdr) &&
            eh.e_shoff + static_cast<uint64_t>(eh.e_shnum) * eh.e_shentsize <= size &&
            eh.e_shstrndx < eh.e_shnum) {
            Elf32Shdr shstr{};
            std::memcpy(&shstr, data + eh.e_shoff + static_cast<uint64_t>(eh.e_shstrndx) * eh.e_shentsize, sizeof(shstr));
            const char* strtab = (shstr.sh_offset < size)
                ? reinterpret_cast<const char*>(data + shstr.sh_offset) : nullptr;
            size_t strsz = (shstr.sh_offset < size) ? std::min<size_t>(static_cast<size_t>(shstr.sh_size), size - static_cast<size_t>(shstr.sh_offset)) : 0;

            for (uint16_t i = 0; i < eh.e_shnum; ++i) {
                Elf32Shdr sh{};
                std::memcpy(&sh, data + eh.e_shoff + static_cast<uint64_t>(i) * eh.e_shentsize, sizeof(sh));
                if (sh.sh_offset >= size || sh.sh_size == 0) continue;
                size_t sec_sz = std::min<size_t>(static_cast<size_t>(sh.sh_size), size - static_cast<size_t>(sh.sh_offset));
                const char* sname = (strtab && sh.sh_name < strsz) ? (strtab + sh.sh_name) : "";
                if (is_priority_section(sname)) {
                    priority_ranges.emplace_back(static_cast<size_t>(sh.sh_offset), sec_sz);
                } else if (is_fallback_section(sname)) {
                    fallback_ranges.emplace_back(static_cast<size_t>(sh.sh_offset), sec_sz);
                }
            }
        }
    }

    for (auto& r : priority_ranges) {
        scan_bytes_for_fatbins_or_ptx(data + r.first, r.second, true, out_entries, out_has_elf, out_err);
    }
    if (out_entries.empty()) {
        for (auto& r : fallback_ranges) {
            scan_bytes_for_fatbins_or_ptx(data + r.first, r.second, true, out_entries, out_has_elf, out_err);
        }
    }
    if (out_entries.empty()) {
        /* Raw ELF scan as last resort */
        scan_bytes_for_fatbins_or_ptx(data, size, false, out_entries, out_has_elf, out_err);
    }
    if (out_entries.empty()) {
        /* Check if this ELF itself is a cubin (e_machine == EM_CUDA = 190) */
        if (size >= 20) {
            uint16_t e_machine = 0;
            std::memcpy(&e_machine, data + 18, 2);
            if (e_machine == 190) out_has_elf = true;
        }
    }
    return true;
}

/* ============================================================================
 * Main Internal Unpacker Entry Point
 * ============================================================================ */

bool fatbin_extract_internal(
    const void* image,
    size_t image_size,
    std::vector<FatbinPtxEntry>& out_entries,
    bool& out_has_sass_only,
    bool& out_is_ocl_marker,
    std::string& out_err)
{
    out_entries.clear();
    out_has_sass_only = false;
    out_is_ocl_marker = false;
    out_err.clear();

    if (!image) {
        out_err = "Null image pointer passed to fatbin unpacker";
        return false;
    }

    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(image);

    /* Special case: image_size == 0 is allowed when caller passes a raw __fatBinC_Wrapper_t
     * or null-terminated PTX string from cuModuleLoadData(ptr) */
    if (image_size == 0) {
        if (!is_readable_ptr(image, 4)) {
            out_err = "Empty image with unreadable pointer";
            return false;
        }
        uint32_t magic = 0;
        std::memcpy(&magic, bytes, 4);
        if (magic == kFatbinWrapperMagic && is_readable_ptr(image, sizeof(FatbinWrapper))) {
            FatbinWrapper w{};
            std::memcpy(&w, bytes, sizeof(w));
            bool has_elf = false;
            parse_fatbin_from_ptr(w.data, out_entries, has_elf, out_err);
            out_has_sass_only = out_entries.empty() && has_elf;
            if (out_entries.empty()) {
                if (out_err.empty()) out_err = has_elf ? "Fatbin contains only SASS/CUBIN with no PTX" : "No PTX found in fatbin wrapper";
                return false;
            }
            return true;
        }
        if (magic == kFatbinMagic) {
            bool has_elf = false;
            parse_fatbin_from_ptr(image, out_entries, has_elf, out_err);
            out_has_sass_only = out_entries.empty() && has_elf;
            if (out_entries.empty()) {
                if (out_err.empty()) out_err = has_elf ? "Fatbin contains only SASS/CUBIN with no PTX" : "No PTX found in fatbin";
                return false;
            }
            return true;
        }
        /* Assume null-terminated text (PTX or A770_OCL_SOURCE) */
        size_t len = strnlen(reinterpret_cast<const char*>(bytes), 16ull * 1024ull * 1024ull);
        if (len == 0) {
            out_err = "Empty image buffer";
            return false;
        }
        image_size = len;
    }

    const char* cdata = reinterpret_cast<const char*>(bytes);

    /* 1. Custom OpenCL C marker from nvrtc64_120_0.dll */
    if (is_a770_ocl_marker(cdata, image_size)) {
        out_is_ocl_marker = true;
        return true;
    }

    /* 2. Check binary magic headers */
    uint32_t magic = 0;
    if (image_size >= 4) std::memcpy(&magic, bytes, 4);

    bool has_elf = false;
    if (magic == kFatbinWrapperMagic && image_size >= sizeof(FatbinWrapper)) {
        FatbinWrapper w{};
        std::memcpy(&w, bytes, sizeof(w));
        if (w.data) {
            parse_fatbin_from_ptr(w.data, out_entries, has_elf, out_err);
        }
        /* Handle version 2 relocatable fatbin arrays if present */
        if (w.version >= 2 && w.filename_or_fatbins && is_readable_ptr(w.filename_or_fatbins, sizeof(void*))) {
            const void* const* arr = reinterpret_cast<const void* const*>(w.filename_or_fatbins);
            for (int idx = 0; idx < 64 && is_readable_ptr(arr + idx, sizeof(void*)); ++idx) {
                if (!arr[idx]) break;
                parse_fatbin_from_ptr(arr[idx], out_entries, has_elf, out_err);
            }
        }
        out_has_sass_only = out_entries.empty() && has_elf;
        if (out_entries.empty()) {
            if (out_err.empty()) {
                out_err = has_elf ? "Fatbin wrapper contains only SASS/ELF with zero PTX entries"
                                  : "Fatbin wrapper contains no PTX entries";
            }
            return false;
        }
        return true;
    }

    if (magic == kFatbinMagic) {
        parse_fatbin_buffer(bytes, image_size, out_entries, has_elf, out_err);
        out_has_sass_only = out_entries.empty() && has_elf;
        if (out_entries.empty()) {
            if (out_err.empty()) {
                out_err = has_elf ? "NVIDIA Fatbin contains only SASS/ELF (CUBIN) with zero PTX entries"
                                  : "NVIDIA Fatbin contains no valid PTX entries";
            }
            return false;
        }
        return true;
    }

    /* 3. ELF container (.nv_fatbin / .nv_fatbin_rel / .text) */
    if (image_size >= 16 && bytes[0] == 0x7F && bytes[1] == 'E' && bytes[2] == 'L' && bytes[3] == 'F') {
        parse_elf_container(bytes, image_size, out_entries, has_elf, out_err);
        out_has_sass_only = out_entries.empty() && has_elf;
        if (out_entries.empty()) {
            if (out_err.empty()) {
                out_err = has_elf ? "ELF/CUBIN container contains only SASS with zero PTX entries"
                                  : "ELF container contains no embedded fatbin or PTX";
            }
            return false;
        }
        return true;
    }

    /* 4. Raw PTX text */
    if (looks_like_ptx_text(cdata, image_size)) {
        size_t len = image_size;
        while (len > 0 && bytes[len - 1] == 0) --len;
        FatbinPtxEntry e;
        e.ptx.assign(cdata, len);
        e.arch = parse_ptx_arch_from_text(e.ptx);
        e.ptx_ver = parse_ptx_version_from_text(e.ptx);
        out_entries.push_back(std::move(e));
        return true;
    }

    out_err = "Unrecognized CUDA image format (expected PTX text, Fatbin 0xBA55ED50, Wrapper 0x466243B1, ELF, or A770_OCL_SOURCE)";
    return false;
}

int get_effective_ptx_target_sm() {
    return a770::effective_ptx_target_sm();
}

const FatbinPtxEntry* select_best_ptx_entry(const std::vector<FatbinPtxEntry>& entries) {
    return select_best_ptx_entry(entries, get_effective_ptx_target_sm());
}

const FatbinPtxEntry* select_best_ptx_entry(const std::vector<FatbinPtxEntry>& entries, int target_sm) {
    if (entries.empty()) return nullptr;

    /* Priority:
     * 1. Exact match arch == target_sm (highest ptx_ver)
     * 2. Highest arch < target_sm (closest compatible scalar PTX)
     * 3. Lowest arch > target_sm (avoid Hopper sm_90 when sm_70/sm_75 exists)
     * 4. Fallback highest ptx_ver */
    const FatbinPtxEntry* exact = nullptr;
    const FatbinPtxEntry* best_below = nullptr;
    const FatbinPtxEntry* best_above = nullptr;
    const FatbinPtxEntry* best_zero = nullptr;

    for (const auto& e : entries) {
        if (e.arch == 0) {
            if (!best_zero || e.ptx_ver > best_zero->ptx_ver) best_zero = &e;
        } else if (static_cast<int>(e.arch) == target_sm) {
            if (!exact || e.ptx_ver > exact->ptx_ver) exact = &e;
        } else if (static_cast<int>(e.arch) < target_sm) {
            if (!best_below || e.arch > best_below->arch ||
                (e.arch == best_below->arch && e.ptx_ver > best_below->ptx_ver)) {
                best_below = &e;
            }
        } else {
            if (!best_above || e.arch < best_above->arch ||
                (e.arch == best_above->arch && e.ptx_ver > best_above->ptx_ver)) {
                best_above = &e;
            }
        }
    }
    if (exact) return exact;
    if (best_below) return best_below;
    if (best_above) return best_above;
    return best_zero ? best_zero : &entries[0];
}

} // namespace a770

/* ============================================================================
 * Public C ABI
 * ============================================================================ */

extern "C" A770_PTX_API int a770_fatbin_extract_ptx_for_target(
    const void* image,
    size_t image_size,
    int32_t target_sm,
    char** out_ptx,
    size_t* out_ptx_len,
    int* out_has_sass_only,
    char* err_buf,
    size_t err_buf_size)
{
    if (out_ptx) *out_ptx = nullptr;
    if (out_ptx_len) *out_ptx_len = 0;
    if (out_has_sass_only) *out_has_sass_only = 0;

    std::vector<a770::FatbinPtxEntry> entries;
    bool has_sass_only = false;
    bool is_ocl_marker = false;
    std::string err;

    if (!a770::fatbin_extract_internal(image, image_size, entries, has_sass_only, is_ocl_marker, err)) {
        if (out_has_sass_only) *out_has_sass_only = has_sass_only ? 1 : 0;
        a770::ptx_set_error(err_buf, err_buf_size, "%s", err.c_str());
        return -1;
    }

    if (is_ocl_marker) {
        if (out_ptx && out_ptx_len) {
            size_t len = image_size ? image_size : std::strlen(reinterpret_cast<const char*>(image));
            char* buf = static_cast<char*>(std::malloc(len + 1));
            if (!buf) {
                a770::ptx_set_error(err_buf, err_buf_size, "Out of memory");
                return -2;
            }
            std::memcpy(buf, image, len);
            buf[len] = '\0';
            *out_ptx = buf;
            *out_ptx_len = len;
        }
        return 0;
    }

    const int eff_target_sm = (target_sm != 0) ? target_sm : a770::get_effective_ptx_target_sm();
    const a770::FatbinPtxEntry* best = a770::select_best_ptx_entry(entries, eff_target_sm);

    if (out_ptx) {
        char* buf = static_cast<char*>(std::malloc(best->ptx.size() + 1));
        if (!buf) {
            a770::ptx_set_error(err_buf, err_buf_size, "Out of memory");
            return -2;
        }
        std::memcpy(buf, best->ptx.data(), best->ptx.size());
        buf[best->ptx.size()] = '\0';
        *out_ptx = buf;
    }
    if (out_ptx_len) {
        *out_ptx_len = best->ptx.size();
    }
    return 0;
}

extern "C" A770_PTX_API int a770_fatbin_extract_ptx(
    const void* image,
    size_t image_size,
    char** out_ptx,
    size_t* out_ptx_len,
    int* out_has_sass_only,
    char* err_buf,
    size_t err_buf_size)
{
    return a770_fatbin_extract_ptx_for_target(image, image_size, 0,
                                              out_ptx, out_ptx_len, out_has_sass_only,
                                              err_buf, err_buf_size);
}

namespace {

bool a770_meta_ws(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

bool a770_meta_dir_next(char c) {
    return a770_meta_ws(c) || c == ',' || c == ';';
}

uint64_t a770_meta_decimal_field(const std::string& s, size_t b, size_t e) {
    size_t i = b;
    while (i < e && s[i] == '0') ++i;
    const size_t sig = e - i;
    if (sig == 0) return 0;
    if (sig > 10) return 2147483648ULL;
    uint64_t v = 0;
    for (; i < e; ++i) v = v * 10ULL + static_cast<uint64_t>(s[i] - '0');
    return v;
}

// Visible text matching oracle _visible_ptx: strip one leading UTF-8 BOM, cut at first NUL,
// mask line comments -> ' ', block comments -> '\n' (if multiline) or ' ', strings -> '""'.
std::string a770_visible_ptx_copy(const char* data, size_t len) {
    size_t start = 0;
    if (len >= 3 && static_cast<unsigned char>(data[0]) == 0xEF &&
        static_cast<unsigned char>(data[1]) == 0xBB &&
        static_cast<unsigned char>(data[2]) == 0xBF) {
        start = 3;
    }
    size_t n = len - start;
    size_t nul = 0;
    while (nul < n && data[start + nul] != '\0') ++nul;
    const size_t end_all = start + nul;

    std::string vis;
    vis.reserve(nul);
    size_t i = start;
    while (i < end_all) {
        const char c = data[i];
        if (c == '/' && i + 1 < end_all && data[i + 1] == '/') {
            size_t j = i + 2;
            while (j < end_all && data[j] != '\r' && data[j] != '\n') ++j;
            vis.push_back(' ');
            i = j;
            continue;
        }
        if (c == '/' && i + 1 < end_all && data[i + 1] == '*') {
            size_t j = i + 2;
            bool closed = false;
            while (j + 1 < end_all) {
                if (data[j] == '*' && data[j + 1] == '/') {
                    j += 2;
                    closed = true;
                    break;
                }
                ++j;
            }
            if (!closed) j = end_all;
            bool multiline = false;
            for (size_t k = i; k < j; ++k) {
                if (data[k] == '\n' || data[k] == '\r') {
                    multiline = true;
                    break;
                }
            }
            vis.push_back(multiline ? '\n' : ' ');
            i = j;
            continue;
        }
        if (c == '"') {
            size_t j = i + 1;
            bool closed = false;
            while (j < end_all) {
                if (data[j] == '\\' && j + 1 < end_all) {
                    j += 2;
                    continue;
                }
                if (data[j] == '"') {
                    j += 1;
                    closed = true;
                    break;
                }
                ++j;
            }
            if (closed) {
                vis.push_back('"');
                vis.push_back('"');
                i = j;
                continue;
            }
        }
        vis.push_back(c);
        ++i;
    }
    return vis;
}

void a770_parse_ptx_meta_impl(const char* data, size_t len, int32_t& out_ver, int32_t& out_arch) {
    int32_t ver = 0;
    int32_t arch = 0;
    const std::string vis = a770_visible_ptx_copy(data, len);
    const size_t nv = vis.size();

    // First _VERSION_DIRECTIVE: (?<!\S)\.version(?=[\s,;]|\Z), take first only
    size_t search = 0;
    while (search + 8 <= nv) {
        size_t p = vis.find(".version", search);
        if (p == std::string::npos) break;
        bool prev_ok = (p == 0) || a770_meta_ws(vis[p - 1]);
        size_t after = p + 8;
        bool next_ok = (after == nv) || a770_meta_dir_next(vis[after]);
        if (prev_ok && next_ok) {
            // _VERSION_FIELDS anchored at after: [ \t]+([0-9]+)(?:\.([0-9]*))?
            size_t q = after;
            while (q < nv && (vis[q] == ' ' || vis[q] == '\t')) ++q;
            if (q < nv && vis[q] >= '0' && vis[q] <= '9') {
                size_t maj_b = q;
                while (q < nv && vis[q] >= '0' && vis[q] <= '9') ++q;
                size_t maj_e = q;
                size_t min_b = q;
                size_t min_e = q;
                if (q < nv && vis[q] == '.') {
                    ++q;
                    min_b = q;
                    while (q < nv && vis[q] >= '0' && vis[q] <= '9') ++q;
                    min_e = q;
                }
                uint64_t maj_v = a770_meta_decimal_field(vis, maj_b, maj_e);
                uint64_t min_v = a770_meta_decimal_field(vis, min_b, min_e);
                uint64_t v = maj_v * 10ULL + min_v;
                ver = (v <= 2147483647ULL) ? static_cast<int32_t>(v) : 0;
            }
            break;
        }
        search = p + 1;
    }

    // First _TARGET: (?<!\S)\.target(?=[\s,;\0]|\Z), first only; then _TARGET_PREFIX at end
    search = 0;
    while (search + 7 <= nv) {
        size_t p = vis.find(".target", search);
        if (p == std::string::npos) break;
        bool prev_ok = (p == 0) || a770_meta_ws(vis[p - 1]);
        size_t after = p + 7;
        bool next_ok = (after == nv) || a770_meta_dir_next(vis[after]);
        if (prev_ok && next_ok) {
            size_t q = after;
            while (q < nv && (vis[q] == ' ' || vis[q] == '\t')) ++q;
            if (q + 3 <= nv && vis.compare(q, 3, "sm_") == 0) {
                size_t sm_pos = q;
                size_t digits_b = q + 3;
                size_t digits_e = digits_b;
                while (digits_e < nv && vis[digits_e] >= '0' && vis[digits_e] <= '9') ++digits_e;
                if (digits_e > digits_b && (sm_pos - p) <= 64) {
                    uint64_t av = a770_meta_decimal_field(vis, digits_b, digits_e);
                    arch = (av <= 2147483647ULL) ? static_cast<int32_t>(av) : 0;
                }
            }
            break;
        }
        search = p + 1;
    }

    out_ver = ver;
    out_arch = arch;
}

} // namespace

extern "C" A770_PTX_API int a770_ptx_parse_metadata(
    const char* ptx_text, size_t ptx_len,
    int32_t* out_ptx_version, int32_t* out_target_arch)
{
    if (!ptx_text || !out_ptx_version || !out_target_arch) return 1;
    int32_t ver = 0, arch = 0;
    try {
        a770_parse_ptx_meta_impl(ptx_text, ptx_len, ver, arch);
    } catch (...) {
        return 1;
    }
    *out_ptx_version = ver;
    *out_target_arch = arch;
    return 0;
}

extern "C" A770_PTX_API int a770_test_select_ptx_entry_v1(
    const int32_t* archs, const int32_t* ptx_vers, size_t n, int32_t target_sm,
    int64_t* out_index, int32_t* out_match_kind)
{
    if (!out_index || !out_match_kind) return 1;
    if (target_sm < 30 || n > 1000000u) return 1;
    if (n == 0) {
        *out_index = -1;
        *out_match_kind = 0;
        return 0;
    }
    if (!archs || !ptx_vers) return 1;
    for (size_t i = 0; i < n; ++i) {
        if (archs[i] < 0 || ptx_vers[i] < 0) return 1;
    }
    try {
        std::vector<a770::FatbinPtxEntry> vec;
        vec.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            a770::FatbinPtxEntry e;
            e.arch = static_cast<uint32_t>(archs[i]);
            e.ptx_ver = static_cast<uint32_t>(ptx_vers[i]);
            vec.push_back(std::move(e));
        }
        const a770::FatbinPtxEntry* chosen = a770::select_best_ptx_entry(vec, static_cast<int>(target_sm));
        if (!chosen) return 1;
        const int64_t idx = static_cast<int64_t>(chosen - vec.data());
        const uint32_t ca = chosen->arch;
        int32_t mk = 5;
        if (ca == static_cast<uint32_t>(target_sm)) mk = 1;
        else if (ca == 0) mk = 4;
        else if (ca < static_cast<uint32_t>(target_sm)) mk = 2;
        else mk = 3;
        *out_index = idx;
        *out_match_kind = mk;
        return 0;
    } catch (...) {
        return 1;
    }
}
