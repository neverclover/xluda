#include "ptx_internal.h"
#include <windows.h>
#include <atomic>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

/* ============================================================================
 * Minimal ocloc C API Typedefs (matches Intel oneAPI ocloc_api.h)
 * ============================================================================ */

using FnOclocInvoke = int(__cdecl*)(
    unsigned int numArgs, const char* argv[],
    const uint32_t numSources, const uint8_t** dataSources, const uint64_t* lenSources, const char** nameSources,
    const uint32_t numInputHeaders, const uint8_t** dataInputHeaders, const uint64_t* lenInputHeaders, const char** nameInputHeaders,
    uint32_t* numOutputs, uint8_t*** dataOutputs, uint64_t** lenOutputs, char*** nameOutputs);

using FnOclocFreeOutput = int(__cdecl*)(
    uint32_t* numOutputs, uint8_t*** dataOutputs, uint64_t** lenOutputs, char*** nameOutputs);

struct a770_compiled_module_s {
    std::vector<uint8_t> binary;
    int is_spirv = 0;
    int was_cache_hit = 0;
    std::string ocl_source;
    std::vector<a770_kernel_meta_t> kernels;
    std::vector<a770_ptx_global_meta_t> globals;
    std::string cache_path;
};

namespace a770 {

/* Defined in fatbin_parser.cpp */
int get_effective_ptx_target_sm();

/* ============================================================================
 * Built-in FIPS 180-4 SHA-256
 * ============================================================================ */

static const uint32_t kSha256K[64] = {
    0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
    0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
    0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
    0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
    0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
    0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
    0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
    0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
};

static inline uint32_t sha_rotr(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

static void sha256_transform(uint32_t state[8], const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (uint32_t(block[i * 4 + 0]) << 24) |
               (uint32_t(block[i * 4 + 1]) << 16) |
               (uint32_t(block[i * 4 + 2]) << 8)  |
               uint32_t(block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = sha_rotr(w[i - 15], 7) ^ sha_rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = sha_rotr(w[i - 2], 17) ^ sha_rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = sha_rotr(e, 6) ^ sha_rotr(e, 11) ^ sha_rotr(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + kSha256K[i] + w[i];
        uint32_t S0 = sha_rotr(a, 2) ^ sha_rotr(a, 13) ^ sha_rotr(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

Sha256::Sha256() : bitcount(0), buf_len(0) {
    state[0] = 0x6a09e667u; state[1] = 0xbb67ae85u;
    state[2] = 0x3c6ef372u; state[3] = 0xa54ff53au;
    state[4] = 0x510e527fu; state[5] = 0x9b05688cu;
    state[6] = 0x1f83d9abu; state[7] = 0x5be0cd19u;
}

void Sha256::update(const void* data, size_t len) {
    if (!data || len == 0) return;
    const uint8_t* p = static_cast<const uint8_t*>(data);
    bitcount += uint64_t(len) * 8ull;
    while (len > 0) {
        size_t take = std::min<size_t>(len, 64 - buf_len);
        std::memcpy(buffer + buf_len, p, take);
        buf_len += take;
        p += take;
        len -= take;
        if (buf_len == 64) {
            sha256_transform(state, buffer);
            buf_len = 0;
        }
    }
}

void Sha256::finalize(uint8_t out[32]) {
    buffer[buf_len++] = 0x80;
    if (buf_len > 56) {
        std::memset(buffer + buf_len, 0, 64 - buf_len);
        sha256_transform(state, buffer);
        buf_len = 0;
    }
    std::memset(buffer + buf_len, 0, 56 - buf_len);
    for (int i = 0; i < 8; ++i) {
        buffer[56 + i] = uint8_t((bitcount >> (56 - i * 8)) & 0xFFu);
    }
    sha256_transform(state, buffer);
    for (int i = 0; i < 8; ++i) {
        out[i * 4 + 0] = uint8_t((state[i] >> 24) & 0xFFu);
        out[i * 4 + 1] = uint8_t((state[i] >> 16) & 0xFFu);
        out[i * 4 + 2] = uint8_t((state[i] >> 8) & 0xFFu);
        out[i * 4 + 3] = uint8_t(state[i] & 0xFFu);
    }
}

std::string Sha256::finalize_hex() {
    uint8_t d[32];
    finalize(d);
    static const char* hex = "0123456789abcdef";
    std::string s(64, '0');
    for (int i = 0; i < 32; ++i) {
        s[i * 2 + 0] = hex[d[i] >> 4];
        s[i * 2 + 1] = hex[d[i] & 0x0Fu];
    }
    return s;
}

/* ============================================================================
 * Filesystem / Cache Helpers
 * ============================================================================ */

static void ensure_dir_recursive(const std::string& path) {
    if (path.empty()) return;
    std::string cur;
    cur.reserve(path.size());
    for (size_t i = 0; i < path.size(); ++i) {
        char c = path[i];
        cur.push_back(c);
        if ((c == '\\' || c == '/') && cur.size() > 3) {
            CreateDirectoryA(cur.c_str(), nullptr);
        }
    }
    CreateDirectoryA(cur.c_str(), nullptr);
}

static std::string get_cache_dir() {
    std::string fallback = ".\\.cuda_a770_cache\\ptx\\";
    char local_app[MAX_PATH] = {};
    DWORD n = GetEnvironmentVariableA("LOCALAPPDATA", local_app, MAX_PATH);
    if (n > 0 && n < MAX_PATH) {
        fallback = std::string(local_app) + "\\cuda-a770\\cache\\ptx\\";
    }
    std::string dir = env_str("CUDA_A770_CACHE_DIR", fallback.c_str());
    if (!dir.empty() && dir.back() != '\\' && dir.back() != '/') dir.push_back('\\');
    ensure_dir_recursive(dir);
    return dir;
}

static bool write_all_bytes(const std::string& path, const void* data, size_t size) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    bool ok = (size == 0) || (std::fwrite(data, 1, size, f) == size);
    std::fclose(f);
    return ok;
}

static bool read_all_bytes(const std::string& path, std::vector<uint8_t>& out) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    std::fseek(f, 0, SEEK_END);
    long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (sz < 0) {
        std::fclose(f);
        return false;
    }
    out.resize(static_cast<size_t>(sz));
    size_t got = (sz == 0) ? 0 : std::fread(out.data(), 1, static_cast<size_t>(sz), f);
    std::fclose(f);
    return got == static_cast<size_t>(sz);
}

static constexpr uint32_t kCacheMagic   = 0x31435450u; /* "PTC1" */
static constexpr uint32_t kCacheVersion = 2u;

#pragma pack(push, 1)
struct CacheFileHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t is_spirv;
    uint32_t kernel_count;
    uint64_t binary_size;
    uint64_t ocl_len;
};
#pragma pack(pop)

static bool load_cache_entry(const std::string& cache_path, a770_compiled_module_s& mod) {
    std::vector<uint8_t> raw;
    if (!read_all_bytes(cache_path, raw)) return false;
    if (raw.size() < sizeof(CacheFileHeader)) return false;
    CacheFileHeader hdr{};
    std::memcpy(&hdr, raw.data(), sizeof(hdr));
    if (hdr.magic != kCacheMagic || hdr.version != kCacheVersion) return false;
    if (hdr.kernel_count > 65536) return false;
    size_t meta_bytes = static_cast<size_t>(hdr.kernel_count) * sizeof(a770_kernel_meta_t);
    size_t need = sizeof(hdr) + meta_bytes + static_cast<size_t>(hdr.binary_size) + static_cast<size_t>(hdr.ocl_len);
    if (raw.size() != need) return false;

    const uint8_t* p = raw.data() + sizeof(hdr);
    mod.is_spirv = static_cast<int>(hdr.is_spirv);
    mod.kernels.resize(hdr.kernel_count);
    if (meta_bytes > 0) {
        std::memcpy(mod.kernels.data(), p, meta_bytes);
        p += meta_bytes;
    }
    mod.binary.resize(static_cast<size_t>(hdr.binary_size));
    if (hdr.binary_size > 0) {
        std::memcpy(mod.binary.data(), p, static_cast<size_t>(hdr.binary_size));
        p += hdr.binary_size;
    }
    mod.ocl_source.assign(reinterpret_cast<const char*>(p), static_cast<size_t>(hdr.ocl_len));
    mod.was_cache_hit = 1;
    return true;
}

static bool save_cache_entry(const std::string& cache_path, const a770_compiled_module_s& mod) {
    if (mod.binary.empty()) return false;
    static std::atomic<unsigned long> s_tmp_seq{1};
    CacheFileHeader hdr{};
    hdr.magic = kCacheMagic;
    hdr.version = kCacheVersion;
    hdr.is_spirv = static_cast<uint32_t>(mod.is_spirv);
    hdr.kernel_count = static_cast<uint32_t>(mod.kernels.size());
    hdr.binary_size = static_cast<uint64_t>(mod.binary.size());
    hdr.ocl_len = static_cast<uint64_t>(mod.ocl_source.size());

    const unsigned long seq = s_tmp_seq.fetch_add(1, std::memory_order_relaxed);
    std::string tmp_path = cache_path + ".tmp" + std::to_string(GetCurrentProcessId()) +
                          "_" + std::to_string(GetCurrentThreadId()) + "_" + std::to_string(seq);
    FILE* f = std::fopen(tmp_path.c_str(), "wb");
    if (!f) return false;
    bool ok = true;
    ok = ok && (std::fwrite(&hdr, 1, sizeof(hdr), f) == sizeof(hdr));
    if (!mod.kernels.empty()) {
        size_t mb = mod.kernels.size() * sizeof(a770_kernel_meta_t);
        ok = ok && (std::fwrite(mod.kernels.data(), 1, mb, f) == mb);
    }
    if (!mod.binary.empty()) {
        ok = ok && (std::fwrite(mod.binary.data(), 1, mod.binary.size(), f) == mod.binary.size());
    }
    if (!mod.ocl_source.empty()) {
        ok = ok && (std::fwrite(mod.ocl_source.data(), 1, mod.ocl_source.size(), f) == mod.ocl_source.size());
    }
    std::fclose(f);
    if (ok) {
        if (MoveFileExA(tmp_path.c_str(), cache_path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            return true;
        }
    }
    DeleteFileA(tmp_path.c_str());
    return false;
}

/* ============================================================================
 * Best-Effort OpenCL C Kernel Metadata Parser (for NVRTC / direct OpenCL C)
 * ============================================================================ */

static bool has_ocl_local_qual(const std::string& decl) {
    static const char* kLocalQuals[] = { "__local", "local" };
    for (const char* q : kLocalQuals) {
        size_t qlen = std::strlen(q);
        size_t p = 0;
        while ((p = decl.find(q, p)) != std::string::npos) {
            bool left_ok = (p == 0 || (!std::isalnum((unsigned char)decl[p - 1]) && decl[p - 1] != '_'));
            bool right_ok = (p + qlen >= decl.size() || (!std::isalnum((unsigned char)decl[p + qlen]) && decl[p + qlen] != '_'));
            if (left_ok && right_ok) return true;
            p += qlen;
        }
    }
    return false;
}

static uint32_t ocl_type_size(const std::string& decl, bool& is_ptr) {
    is_ptr = (decl.find('*') != std::string::npos);
    if (is_ptr) return 8;
    std::string d = " " + decl + " ";
    if (d.find(" double2 ") != std::string::npos || d.find(" ulong2 ") != std::string::npos ||
        d.find(" long2 ") != std::string::npos) return 16;
    if (d.find(" double ") != std::string::npos || d.find(" ulong ") != std::string::npos ||
        d.find(" long ") != std::string::npos || d.find(" size_t ") != std::string::npos ||
        d.find(" ptrdiff_t ") != std::string::npos || d.find(" int64_t ") != std::string::npos ||
        d.find(" uint64_t ") != std::string::npos) return 8;
    if (d.find(" __half2 ") != std::string::npos || d.find(" half2 ") != std::string::npos ||
        d.find(" uchar4 ") != std::string::npos || d.find(" char4 ") != std::string::npos) return 4;
    if (d.find(" short ") != std::string::npos || d.find(" ushort ") != std::string::npos ||
        d.find(" __half ") != std::string::npos || d.find(" half ") != std::string::npos ||
        d.find(" int16_t ") != std::string::npos || d.find(" uint16_t ") != std::string::npos) return 2;
    if (d.find(" char ") != std::string::npos || d.find(" uchar ") != std::string::npos ||
        d.find(" int8_t ") != std::string::npos || d.find(" uint8_t ") != std::string::npos) return 1;
    if (d.find(" float4 ") != std::string::npos || d.find(" int4 ") != std::string::npos ||
        d.find(" uint4 ") != std::string::npos) return 16;
    if (d.find(" float2 ") != std::string::npos || d.find(" int2 ") != std::string::npos ||
        d.find(" uint2 ") != std::string::npos || d.find(" half4 ") != std::string::npos ||
        d.find(" short4 ") != std::string::npos || d.find(" ushort4 ") != std::string::npos) return 8;
    return 4;
}

void parse_ocl_kernel_meta(const std::string& ocl_src, std::vector<a770_kernel_meta_t>& out_kernels) {
    out_kernels.clear();
    size_t pos = 0;
    while (true) {
        size_t k1 = ocl_src.find("__kernel", pos);
        size_t k2 = ocl_src.find("kernel ", pos);
        size_t k = std::string::npos;
        if (k1 != std::string::npos && (k2 == std::string::npos || k1 < k2)) {
            k = k1;
        } else if (k2 != std::string::npos) {
            if (k2 == 0 || (!std::isalnum((unsigned char)ocl_src[k2 - 1]) && ocl_src[k2 - 1] != '_')) {
                k = k2;
            } else {
                pos = k2 + 7;
                continue;
            }
        }
        if (k == std::string::npos) break;

        /* Skip to '(' after kernel name, avoiding attributes like __attribute__((...)) */
        size_t cur = k;
        size_t void_pos = ocl_src.find("void", cur);
        if (void_pos == std::string::npos || void_pos - k > 256) {
            pos = k + 8;
            continue;
        }
        cur = void_pos + 4;
        while (cur < ocl_src.size() && std::isspace((unsigned char)ocl_src[cur])) ++cur;
        size_t name_start = cur;
        while (cur < ocl_src.size() && (std::isalnum((unsigned char)ocl_src[cur]) || ocl_src[cur] == '_')) ++cur;
        if (cur == name_start) {
            pos = void_pos + 4;
            continue;
        }
        std::string kname = ocl_src.substr(name_start, cur - name_start);
        while (cur < ocl_src.size() && std::isspace((unsigned char)ocl_src[cur])) ++cur;
        if (cur >= ocl_src.size() || ocl_src[cur] != '(') {
            pos = cur;
            continue;
        }
        size_t lp = cur;
        int depth = 1;
        ++cur;
        while (cur < ocl_src.size() && depth > 0) {
            if (ocl_src[cur] == '(') ++depth;
            else if (ocl_src[cur] == ')') --depth;
            ++cur;
        }
        std::string params = ocl_src.substr(lp + 1, (cur > lp + 2) ? (cur - lp - 2) : 0);

        a770_kernel_meta_t m{};
        std::strncpy(m.name, kname.c_str(), sizeof(m.name) - 1);

        /* Check attributes both immediately before __kernel and between __kernel and void */
        size_t attr_start = k;
        while (attr_start > 0 && (k - attr_start) < 160 &&
               ocl_src[attr_start - 1] != ';' && ocl_src[attr_start - 1] != '}') {
            --attr_start;
        }
        std::string prefix = ocl_src.substr(attr_start, void_pos - attr_start);
        if (prefix.find("intel_reqd_sub_group_size(32)") != std::string::npos) {
            m.req_sub_group_size = 32;
            m.uses_warp_ops = 1;
        }

        /* Split params by top-level commas */
        uint32_t offset = 0;
        size_t ps = 0;
        int pdepth = 0;
        for (size_t i = 0; i <= params.size(); ++i) {
            char c = (i < params.size()) ? params[i] : ',';
            if (c == '(') ++pdepth;
            else if (c == ')') --pdepth;
            else if (c == ',' && pdepth == 0) {
                std::string tok = params.substr(ps, i - ps);
                ps = i + 1;
                while (!tok.empty() && std::isspace((unsigned char)tok.front())) tok.erase(tok.begin());
                while (!tok.empty() && std::isspace((unsigned char)tok.back())) tok.pop_back();
                if (tok.empty() || tok == "void") continue;
                /* Hoisted dynamic shared memory parameter (__local T* smem from nvrtc / ptx_to_ocl):
                 * mark uses_dynamic_smem = 1 without counting it as a caller kernelParams[] entry. */
                if (has_ocl_local_qual(tok)) {
                    m.uses_dynamic_smem = 1;
                    continue;
                }
                if (m.num_params >= A770_MAX_KERNEL_PARAMS) break;
                bool is_ptr = false;
                uint32_t sz = ocl_type_size(tok, is_ptr);
                uint32_t align = std::min<uint32_t>(sz, 8);
                if (align > 1 && (offset % align) != 0) offset += align - (offset % align);
                m.arg_sizes[m.num_params] = sz;
                m.arg_offsets[m.num_params] = offset;
                m.arg_is_ptr[m.num_params] = is_ptr ? 1 : 0;
                offset += sz;
                m.num_params++;
            }
        }
        out_kernels.push_back(m);
        pos = cur;
    }
}

/* ============================================================================
 * In-Process ocloc64.dll Loader & Compiler
 * ============================================================================ */

struct OclocState {
    std::mutex mu;
    HMODULE dll = nullptr;
    FnOclocInvoke invoke = nullptr;
    FnOclocFreeOutput free_output = nullptr;
    std::string loaded_path;
    bool load_attempted = false;
    std::string load_err;
};

static OclocState g_ocloc;

static bool ensure_ocloc_loaded_locked() {
    if (g_ocloc.invoke && g_ocloc.free_output) return true;
    if (g_ocloc.load_attempted) return false;
    g_ocloc.load_attempted = true;

    std::vector<std::string> candidates;
    const char* env_p = env_str("OCLOC_PATH", "");
    if (env_p && env_p[0] != '\0') {
        candidates.emplace_back(env_p);
    }
    HMODULE self_mod = nullptr;
    if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           reinterpret_cast<LPCSTR>(&ensure_ocloc_loaded_locked), &self_mod) && self_mod) {
        char self_path[MAX_PATH];
        DWORD len = GetModuleFileNameA(self_mod, self_path, MAX_PATH);
        if (len > 0 && len < MAX_PATH) {
            char* slash = std::strrchr(self_path, '\\');
            if (!slash) slash = std::strrchr(self_path, '/');
            if (slash) {
                candidates.emplace_back(std::string(self_path, static_cast<size_t>(slash - self_path + 1)) + "ocloc64.dll");
            }
        }
    }
    candidates.emplace_back("C:\\Program Files (x86)\\Intel\\oneAPI\\ocloc\\latest\\bin\\ocloc64.dll");
    candidates.emplace_back("ocloc64.dll");

    for (const auto& path : candidates) {
        HMODULE h = LoadLibraryExA(path.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
        if (!h) h = LoadLibraryA(path.c_str());
        if (!h) continue;
        auto fn_inv = reinterpret_cast<FnOclocInvoke>(GetProcAddress(h, "oclocInvoke"));
        auto fn_free = reinterpret_cast<FnOclocFreeOutput>(GetProcAddress(h, "oclocFreeOutput"));
        if (fn_inv && fn_free) {
            g_ocloc.dll = h;
            g_ocloc.invoke = fn_inv;
            g_ocloc.free_output = fn_free;
            g_ocloc.loaded_path = path;
            A770_TRACE("Loaded ocloc64.dll from: %s", path.c_str());
            return true;
        }
        FreeLibrary(h);
    }
    g_ocloc.load_err = "Failed to load ocloc64.dll (checked OCLOC_PATH, adjacent module dir ocloc64.dll, C:\\Program Files (x86)\\Intel\\oneAPI\\ocloc\\latest\\bin\\ocloc64.dll, and PATH)";
    return false;
}

static bool ends_with_ci(const char* str, const char* suffix) {
    if (!str || !suffix) return false;
    size_t sl = std::strlen(str);
    size_t xl = std::strlen(suffix);
    if (sl < xl) return false;
    return _stricmp(str + (sl - xl), suffix) == 0;
}

static bool run_ocloc_once(
    const char* ocl_src,
    size_t ocl_len,
    const char* device_name,
    const std::string& full_options,
    std::vector<uint8_t>& out_bin,
    int& out_is_spirv,
    std::string& out_log,
    std::string& out_err)
{
    out_bin.clear();
    out_is_spirv = 0;
    out_log.clear();

    const char* dev = (device_name && device_name[0] != '\0') ? device_name : "dg2";
    const char* argv[] = {
        "ocloc",
        "compile",
        "-file", "kernel.cl",
        "-device", dev,
        "-options", full_options.c_str()
    };
    unsigned int argc = static_cast<unsigned int>(sizeof(argv) / sizeof(argv[0]));

    std::string nul_src(ocl_src, ocl_len);
    if (nul_src.empty() || nul_src.back() != '\0') nul_src.push_back('\0');
    const uint8_t* src_ptrs[1] = { reinterpret_cast<const uint8_t*>(nul_src.data()) };
    uint64_t src_lens[1] = { static_cast<uint64_t>(nul_src.size()) };
    const char* src_names[1] = { "kernel.cl" };

    uint32_t num_out = 0;
    uint8_t** data_out = nullptr;
    uint64_t* len_out = nullptr;
    char** name_out = nullptr;

    int rc = g_ocloc.invoke(
        argc, argv,
        1, src_ptrs, src_lens, src_names,
        0, nullptr, nullptr, nullptr,
        &num_out, &data_out, &len_out, &name_out);

    int bin_idx = -1;
    int gen_idx = -1;
    int spv_idx = -1;
    for (uint32_t i = 0; i < num_out; ++i) {
        const char* nm = name_out ? name_out[i] : "";
        if (!nm) continue;
        if (std::strcmp(nm, "stdout.log") == 0 && data_out[i] && len_out[i] > 0) {
            out_log.assign(reinterpret_cast<const char*>(data_out[i]), static_cast<size_t>(len_out[i]));
        } else if (ends_with_ci(nm, ".bin")) {
            bin_idx = static_cast<int>(i);
        } else if (ends_with_ci(nm, ".gen")) {
            gen_idx = static_cast<int>(i);
        } else if (ends_with_ci(nm, ".spv")) {
            spv_idx = static_cast<int>(i);
        }
    }

    if (rc == 0) {
        int chosen = (bin_idx >= 0) ? bin_idx : ((gen_idx >= 0) ? gen_idx : spv_idx);
        if (chosen >= 0 && data_out[chosen] && len_out[chosen] > 0) {
            out_bin.assign(data_out[chosen], data_out[chosen] + static_cast<size_t>(len_out[chosen]));
            out_is_spirv = (chosen == spv_idx) ? 1 : 0;
        } else {
            rc = -1;
            out_err = "ocloc succeeded but emitted no .bin/.gen/.spv artifact";
        }
    } else {
        out_err = "oclocInvoke failed (rc=" + std::to_string(rc) + ")";
        if (!out_log.empty()) {
            out_err += ": ";
            out_err += (out_log.size() > 1500) ? out_log.substr(0, 1500) : out_log;
        }
    }

    if (num_out > 0) {
        g_ocloc.free_output(&num_out, &data_out, &len_out, &name_out);
    }
    return rc == 0 && !out_bin.empty();
}

static bool compile_ocl_in_process(
    const char* ocl_src,
    size_t ocl_len,
    const char* device_name,
    const char* extra_options,
    std::vector<uint8_t>& out_bin,
    int& out_is_spirv,
    std::string& out_log,
    std::string& out_err)
{
    std::lock_guard<std::mutex> lk(g_ocloc.mu);
    if (!ensure_ocloc_loaded_locked()) {
        out_err = g_ocloc.load_err;
        return false;
    }

    std::string opts = "-cl-std=CL2.0 -cl-mad-enable -cl-no-signed-zeros";
    if (extra_options && extra_options[0] != '\0') {
        opts.push_back(' ');
        opts += extra_options;
    }

    if (run_ocloc_once(ocl_src, ocl_len, device_name, opts, out_bin, out_is_spirv, out_log, out_err)) {
        return true;
    }

    /* Retry with large register file if IGC hit register pressure / GRF spill error */
    if (opts.find("large-register-file") == std::string::npos) {
        std::string lower_log = out_log;
        std::transform(lower_log.begin(), lower_log.end(), lower_log.begin(),
            [](unsigned char c) { return char(std::tolower(c)); });
        if (lower_log.find("spill") != std::string::npos ||
            lower_log.find("grf") != std::string::npos ||
            lower_log.find("register") != std::string::npos ||
            lower_log.find("out of registers") != std::string::npos) {
            std::string retry_opts = opts + " -ze-opt-large-register-file";
            A770_TRACE("Retrying ocloc with -ze-opt-large-register-file");
            std::string retry_log, retry_err;
            if (run_ocloc_once(ocl_src, ocl_len, device_name, retry_opts, out_bin, out_is_spirv, retry_log, retry_err)) {
                out_log = retry_log;
                out_err.clear();
                return true;
            }
        }
    }
    return false;
}

/* ============================================================================
 * Fast Brace-Depth-Aware Single-Entry PTX Slicer (zero-copy string_view scan)
 * ============================================================================ */

static inline bool slicer_is_ident_start(char c) {
    return std::isalpha(static_cast<unsigned char>(c)) || c == '_' || c == '.' || c == '$' || c == '%';
}

static inline bool slicer_is_ident_cont(char c) {
    return std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '.' || c == '$' || c == '%';
}

static size_t slicer_skip_string(const char* s, size_t len, size_t pos) {
    if (pos >= len || s[pos] != '"') return pos;
    ++pos;
    while (pos < len) {
        char c = s[pos++];
        if (c == '\\' && pos < len) {
            ++pos;
        } else if (c == '"') {
            break;
        }
    }
    return pos;
}

static size_t slicer_skip_ws_and_comments(const char* s, size_t len, size_t pos) {
    while (pos < len) {
        char c = s[pos];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f' || c == '\v') {
            ++pos;
        } else if (c == '/' && pos + 1 < len && s[pos + 1] == '/') {
            pos += 2;
            while (pos < len && s[pos] != '\n') ++pos;
        } else if (c == '/' && pos + 1 < len && s[pos + 1] == '*') {
            pos += 2;
            while (pos + 1 < len && !(s[pos] == '*' && s[pos + 1] == '/')) ++pos;
            pos = (pos + 1 < len) ? (pos + 2) : len;
        } else {
            break;
        }
    }
    return pos;
}

static std::string_view slicer_read_ident(const char* s, size_t len, size_t pos, size_t& out_end) {
    if (pos >= len || !slicer_is_ident_start(s[pos])) {
        out_end = pos;
        return {};
    }
    size_t start = pos++;
    while (pos < len && slicer_is_ident_cont(s[pos])) ++pos;
    out_end = pos;
    return std::string_view(s + start, pos - start);
}

static size_t slicer_skip_balanced(const char* s, size_t len, size_t pos, char open_ch, char close_ch) {
    if (pos >= len || s[pos] != open_ch) return pos;
    int depth = 1;
    ++pos;
    while (pos < len && depth > 0) {
        char c = s[pos];
        if (c == '/' && pos + 1 < len && s[pos + 1] == '/') {
            pos += 2;
            while (pos < len && s[pos] != '\n') ++pos;
        } else if (c == '/' && pos + 1 < len && s[pos + 1] == '*') {
            pos += 2;
            while (pos + 1 < len && !(s[pos] == '*' && s[pos + 1] == '/')) ++pos;
            pos = (pos + 1 < len) ? (pos + 2) : len;
        } else if (c == '"') {
            pos = slicer_skip_string(s, len, pos);
        } else if (c == open_ch) {
            ++depth;
            ++pos;
        } else if (c == close_ch) {
            --depth;
            ++pos;
        } else {
            ++pos;
        }
    }
    return pos;
}

static inline bool slicer_is_prefix_qual(std::string_view tok) {
    return tok == ".visible" || tok == ".weak" || tok == ".extern" ||
           tok == ".common" || tok == ".noreturn";
}

static inline bool slicer_is_line_directive(std::string_view tok) {
    return tok == ".version" || tok == ".target" || tok == ".address_size" ||
           tok == ".file" || tok == ".loc";
}

static inline bool slicer_is_semi_directive(std::string_view tok) {
    return tok == ".const" || tok == ".global" || tok == ".shared" ||
           tok == ".texref" || tok == ".surfref" || tok == ".samplerref" ||
           tok == ".alias" || tok == ".callprototype" || tok == ".pragma" ||
           tok == ".attribute" || tok == ".param";
}

struct PtxSpan {
    size_t start = 0;
    size_t end = 0;
};

struct PtxFuncItem {
    size_t start = 0;
    size_t end = 0;
    size_t body_start = 0;
    size_t body_end = 0;
    std::string_view name;
    bool is_entry = false;
    bool is_decl = false;
};

struct PtxGlobalItem {
    size_t start = 0;
    size_t end = 0;
    std::string_view name;
    uint32_t space = 0; /* 0=.global, 1=.const, 2=.shared */
    uint32_t alignment = 4;
    uint64_t size_bytes = 0;
    size_t init_start = 0;
    size_t init_end = 0;
    uint32_t elem_bytes = 1;
};

struct PtxTopLevelIndex {
    std::vector<PtxSpan> dirs;
    std::vector<PtxGlobalItem> globals;
    std::vector<PtxFuncItem> entries;
    std::vector<PtxFuncItem> func_defs;
    std::vector<PtxFuncItem> func_decls;
};

static uint32_t slicer_ptx_type_bytes(std::string_view ty) {
    if (ty == ".b8" || ty == ".u8" || ty == ".s8" || ty == ".pred") return 1;
    if (ty == ".b16" || ty == ".u16" || ty == ".s16" || ty == ".f16") return 2;
    if (ty == ".b32" || ty == ".u32" || ty == ".s32" || ty == ".f32") return 4;
    if (ty == ".b64" || ty == ".u64" || ty == ".s64" || ty == ".f64") return 8;
    if (ty == ".b128" || ty == ".v4") return 16;
    return 0;
}

static bool slicer_parse_u64(std::string_view tok, uint64_t& out_val) {
    if (tok.empty()) return false;
    std::string tmp(tok);
    char* endp = nullptr;
    unsigned long long v = std::strtoull(tmp.c_str(), &endp, 0);
    if (!endp || endp == tmp.c_str()) return false;
    out_val = static_cast<uint64_t>(v);
    return true;
}

static bool slicer_parse_init_value(std::string_view tok, uint32_t elem_bytes, uint64_t& out_bits) {
    if (tok.empty()) return false;
    /* PTX hex float literals: 0fXXXXXXXX or 0dXXXXXXXXXXXXXXXX */
    if (tok.size() > 2 && tok[0] == '0' && (tok[1] == 'f' || tok[1] == 'F' || tok[1] == 'd' || tok[1] == 'D')) {
        std::string tmp("0x");
        tmp.append(tok.data() + 2, tok.size() - 2);
        char* endp = nullptr;
        out_bits = static_cast<uint64_t>(std::strtoull(tmp.c_str(), &endp, 16));
        return endp && endp != tmp.c_str();
    }
    std::string tmp(tok);
    char* endp = nullptr;
    if (tok[0] == '-') {
        long long sv = std::strtoll(tmp.c_str(), &endp, 0);
        if (!endp || endp == tmp.c_str()) return false;
        out_bits = static_cast<uint64_t>(sv);
        return true;
    }
    if (tok.find('.') != std::string_view::npos && elem_bytes == 4) {
        float fv = std::strtof(tmp.c_str(), &endp);
        if (!endp || endp == tmp.c_str()) return false;
        uint32_t u = 0;
        std::memcpy(&u, &fv, 4);
        out_bits = u;
        return true;
    }
    if (tok.find('.') != std::string_view::npos && elem_bytes == 8) {
        double dv = std::strtod(tmp.c_str(), &endp);
        if (!endp || endp == tmp.c_str()) return false;
        std::memcpy(&out_bits, &dv, 8);
        return true;
    }
    unsigned long long uv = std::strtoull(tmp.c_str(), &endp, 0);
    if (!endp || endp == tmp.c_str()) return false;
    out_bits = static_cast<uint64_t>(uv);
    return true;
}

static bool parse_ptx_global_decl(const char* s, size_t item_start, size_t item_end, uint32_t space, PtxGlobalItem& out) {
    out = PtxGlobalItem{};
    out.start = item_start;
    out.end = item_end;
    out.space = space;
    out.alignment = 4;
    out.elem_bytes = 1;

    size_t pos = item_start;
    uint32_t vec_count = 1;
    uint64_t arr_count = 1;
    bool got_name = false;

    while (pos < item_end) {
        pos = slicer_skip_ws_and_comments(s, item_end, pos);
        if (pos >= item_end) break;
        char c = s[pos];
        if (c == ';') break;
        if (c == '=') {
            ++pos;
            pos = slicer_skip_ws_and_comments(s, item_end, pos);
            out.init_start = pos;
            out.init_end = item_end;
            break;
        }
        if (c == '[') {
            size_t close_pos = slicer_skip_balanced(s, item_end, pos, '[', ']');
            std::string_view inner(s + pos + 1, (close_pos > pos + 1) ? (close_pos - pos - 2) : 0);
            size_t a = 0;
            while (a < inner.size() && std::isspace(static_cast<unsigned char>(inner[a]))) ++a;
            size_t b = inner.size();
            while (b > a && std::isspace(static_cast<unsigned char>(inner[b - 1]))) --b;
            uint64_t dim = 0;
            if (b > a && slicer_parse_u64(inner.substr(a, b - a), dim) && dim > 0) {
                arr_count *= dim;
            }
            pos = close_pos;
            continue;
        }
        if (slicer_is_ident_start(c)) {
            size_t tok_end = pos;
            std::string_view tok = slicer_read_ident(s, item_end, pos, tok_end);
            pos = tok_end;
            if (tok == ".align") {
                pos = slicer_skip_ws_and_comments(s, item_end, pos);
                size_t num_end = pos;
                while (num_end < item_end && (std::isalnum(static_cast<unsigned char>(s[num_end])))) ++num_end;
                uint64_t al = 0;
                if (slicer_parse_u64(std::string_view(s + pos, num_end - pos), al) && al > 0) {
                    out.alignment = static_cast<uint32_t>(al);
                }
                pos = num_end;
            } else if (tok == ".v2") {
                vec_count = 2;
            } else if (tok == ".v4") {
                vec_count = 4;
            } else if (tok[0] == '.') {
                uint32_t eb = slicer_ptx_type_bytes(tok);
                if (eb > 0) out.elem_bytes = eb;
            } else if (!got_name) {
                out.name = tok;
                got_name = true;
            }
            continue;
        }
        ++pos;
    }

    if (!got_name || out.name.empty()) return false;
    uint32_t eff_elem = out.elem_bytes * vec_count;
    if (eff_elem == 0) eff_elem = 1;
    out.size_bytes = static_cast<uint64_t>(eff_elem) * arr_count;
    if (out.init_start > 0 && out.size_bytes == 0) out.size_bytes = eff_elem;
    return true;
}

static void extract_global_init_bytes(const char* s, const PtxGlobalItem& g, std::vector<uint8_t>& out_bytes) {
    out_bytes.clear();
    if (g.init_start == 0 || g.init_end <= g.init_start) return;
    size_t pos = slicer_skip_ws_and_comments(s, g.init_end, g.init_start);
    if (pos >= g.init_end) return;

    auto push_val = [&](uint64_t bits) {
        for (uint32_t b = 0; b < g.elem_bytes; ++b) {
            out_bytes.push_back(static_cast<uint8_t>((bits >> (b * 8u)) & 0xFFu));
        }
    };

    size_t end_pos = g.init_end;
    if (s[pos] == '{') {
        end_pos = slicer_skip_balanced(s, g.init_end, pos, '{', '}');
        ++pos;
        if (end_pos > pos && s[end_pos - 1] == '}') --end_pos;
    }

    out_bytes.reserve(static_cast<size_t>(std::min<uint64_t>(g.size_bytes, 16u * 1024u * 1024u)));
    while (pos < end_pos) {
        pos = slicer_skip_ws_and_comments(s, end_pos, pos);
        if (pos >= end_pos) break;
        if (s[pos] == ',' || s[pos] == ';') {
            ++pos;
            continue;
        }
        size_t tok_end = pos;
        while (tok_end < end_pos && !std::isspace(static_cast<unsigned char>(s[tok_end])) &&
               s[tok_end] != ',' && s[tok_end] != ';' && s[tok_end] != '}') {
            ++tok_end;
        }
        uint64_t bits = 0;
        if (slicer_parse_init_value(std::string_view(s + pos, tok_end - pos), g.elem_bytes, bits)) {
            push_val(bits);
        }
        pos = tok_end;
    }

    if (out_bytes.size() > g.size_bytes && g.size_bytes > 0) {
        out_bytes.resize(static_cast<size_t>(g.size_bytes));
    }
}

static size_t slicer_skip_to_body_or_semi(
    const char* s, size_t len, size_t pos, bool& out_has_body, size_t& out_body_start, size_t& out_body_end)
{
    out_has_body = false;
    out_body_start = 0;
    out_body_end = 0;
    while (pos < len) {
        char c = s[pos];
        if (c == '/' && pos + 1 < len && s[pos + 1] == '/') {
            pos += 2;
            while (pos < len && s[pos] != '\n') ++pos;
        } else if (c == '/' && pos + 1 < len && s[pos + 1] == '*') {
            pos += 2;
            while (pos + 1 < len && !(s[pos] == '*' && s[pos + 1] == '/')) ++pos;
            pos = (pos + 1 < len) ? (pos + 2) : len;
        } else if (c == '"') {
            pos = slicer_skip_string(s, len, pos);
        } else if (c == '(') {
            pos = slicer_skip_balanced(s, len, pos, '(', ')');
        } else if (c == '[') {
            pos = slicer_skip_balanced(s, len, pos, '[', ']');
        } else if (c == '{') {
            out_has_body = true;
            out_body_start = pos;
            out_body_end = slicer_skip_balanced(s, len, pos, '{', '}');
            return out_body_end;
        } else if (c == ';') {
            return pos + 1;
        } else {
            ++pos;
        }
    }
    return len;
}

static size_t slicer_skip_directive_stmt(const char* s, size_t len, size_t pos, std::string_view kw) {
    const bool line_term = slicer_is_line_directive(kw);
    const bool semi_only = slicer_is_semi_directive(kw);
    bool saw_brace = false;
    while (pos < len) {
        char c = s[pos];
        if (c == '/' && pos + 1 < len && s[pos + 1] == '/') {
            pos += 2;
            while (pos < len && s[pos] != '\n') ++pos;
            if (!semi_only && (line_term || saw_brace)) {
                return (pos < len) ? (pos + 1) : len;
            }
        } else if (c == '/' && pos + 1 < len && s[pos + 1] == '*') {
            pos += 2;
            while (pos + 1 < len && !(s[pos] == '*' && s[pos + 1] == '/')) ++pos;
            pos = (pos + 1 < len) ? (pos + 2) : len;
        } else if (c == '"') {
            pos = slicer_skip_string(s, len, pos);
        } else if (c == '(') {
            pos = slicer_skip_balanced(s, len, pos, '(', ')');
        } else if (c == '[') {
            pos = slicer_skip_balanced(s, len, pos, '[', ']');
        } else if (c == '{') {
            saw_brace = true;
            pos = slicer_skip_balanced(s, len, pos, '{', '}');
        } else if (c == ';') {
            return pos + 1;
        } else if (c == '\n' && !semi_only) {
            return pos + 1;
        } else {
            ++pos;
        }
    }
    return len;
}

static void slicer_push_dir(std::vector<PtxSpan>& dirs, size_t start, size_t end) {
    if (end <= start) return;
    if (!dirs.empty() && dirs.back().end == start) {
        dirs.back().end = end;
    } else {
        dirs.push_back({start, end});
    }
}

static void scan_ptx_top_level(
    const char* s, size_t len, PtxTopLevelIndex* out_idx, uint32_t* out_entry_count_only)
{
    size_t pos = 0;
    if (len >= 3 &&
        static_cast<uint8_t>(s[0]) == 0xEF &&
        static_cast<uint8_t>(s[1]) == 0xBB &&
        static_cast<uint8_t>(s[2]) == 0xBF) {
        pos = 3;
    }

    uint32_t entry_count = 0;
    while (pos < len) {
        pos = slicer_skip_ws_and_comments(s, len, pos);
        if (pos >= len) break;

        size_t item_start = pos;
        size_t scan = pos;
        std::string_view kw;
        while (scan < len) {
            size_t tok_end = scan;
            std::string_view tok = slicer_read_ident(s, len, scan, tok_end);
            if (tok.empty()) break;
            if (slicer_is_prefix_qual(tok)) {
                scan = slicer_skip_ws_and_comments(s, len, tok_end);
                continue;
            }
            kw = tok;
            scan = tok_end;
            break;
        }

        if (kw.empty()) {
            if (s[pos] == '"') {
                pos = slicer_skip_string(s, len, pos);
            } else if (s[pos] == '{') {
                pos = slicer_skip_balanced(s, len, pos, '{', '}');
            } else {
                ++pos;
            }
            if (out_idx) slicer_push_dir(out_idx->dirs, item_start, pos);
            continue;
        }

        if (kw == ".entry" || kw == ".func") {
            const bool is_entry = (kw == ".entry");
            size_t hdr = slicer_skip_ws_and_comments(s, len, scan);
            std::string_view name;
            if (!is_entry && hdr < len && s[hdr] == '(') {
                /* Optional return param list: .func (.param .u32 ret) name(...) */
                hdr = slicer_skip_balanced(s, len, hdr, '(', ')');
                hdr = slicer_skip_ws_and_comments(s, len, hdr);
            }
            size_t name_end = hdr;
            name = slicer_read_ident(s, len, hdr, name_end);
            hdr = name_end;

            bool has_body = false;
            size_t body_start = 0, body_end = 0;
            size_t item_end = slicer_skip_to_body_or_semi(s, len, hdr, has_body, body_start, body_end);
            pos = item_end;

            if (is_entry && has_body) {
                ++entry_count;
            }
            if (out_idx) {
                PtxFuncItem item{};
                item.start = item_start;
                item.end = item_end;
                item.body_start = body_start;
                item.body_end = body_end;
                item.name = name;
                item.is_entry = is_entry;
                item.is_decl = !has_body;
                if (is_entry) {
                    if (has_body) out_idx->entries.push_back(item);
                } else {
                    if (has_body) out_idx->func_defs.push_back(item);
                    else out_idx->func_decls.push_back(item);
                }
            }
            continue;
        }

        if (kw == ".section") {
            bool has_body = false;
            size_t body_start = 0, body_end = 0;
            pos = slicer_skip_to_body_or_semi(s, len, scan, has_body, body_start, body_end);
            /* Debug/metadata .section blocks are discarded by ptx_to_ocl.cpp */
            continue;
        }

        if (kw == ".const" || kw == ".global" || kw == ".shared") {
            pos = slicer_skip_directive_stmt(s, len, scan, kw);
            if (out_idx) {
                uint32_t space = (kw == ".const") ? 1u : ((kw == ".shared") ? 2u : 0u);
                PtxGlobalItem gitem{};
                if (parse_ptx_global_decl(s, item_start, pos, space, gitem)) {
                    out_idx->globals.push_back(gitem);
                } else {
                    slicer_push_dir(out_idx->dirs, item_start, pos);
                }
            }
            continue;
        }

        pos = slicer_skip_directive_stmt(s, len, scan, kw);
        if (out_idx) slicer_push_dir(out_idx->dirs, item_start, pos);
    }

    if (out_entry_count_only) *out_entry_count_only = entry_count;
}

static void slicer_scan_callees_and_globals(
    const char* s,
    size_t body_start,
    size_t body_end,
    const std::unordered_map<std::string_view, size_t>& func_def_map,
    const std::unordered_map<std::string_view, std::vector<size_t>>& func_decl_map,
    const std::unordered_map<std::string_view, size_t>& global_map,
    std::vector<size_t>& worklist,
    std::vector<uint8_t>& visited_defs,
    std::vector<uint8_t>& visited_decls,
    std::vector<uint8_t>& visited_globals)
{
    size_t pos = body_start;
    while (pos < body_end) {
        char c = s[pos];
        if (c == '/' && pos + 1 < body_end && s[pos + 1] == '/') {
            pos += 2;
            while (pos < body_end && s[pos] != '\n') ++pos;
            continue;
        }
        if (c == '/' && pos + 1 < body_end && s[pos + 1] == '*') {
            pos += 2;
            while (pos + 1 < body_end && !(s[pos] == '*' && s[pos + 1] == '/')) ++pos;
            pos = (pos + 1 < body_end) ? (pos + 2) : body_end;
            continue;
        }
        if (c == '"') {
            pos = slicer_skip_string(s, body_end, pos);
            continue;
        }
        if (slicer_is_ident_start(c)) {
            const bool prev_is_ident = (pos > body_start && slicer_is_ident_cont(s[pos - 1]));
            size_t tok_end = pos;
            std::string_view tok = slicer_read_ident(s, body_end, pos, tok_end);
            pos = tok_end;
            if (prev_is_ident) continue;

            if (tok == "call" || (tok.size() > 5 && tok.substr(0, 5) == "call.")) {
                size_t p = slicer_skip_ws_and_comments(s, body_end, pos);
                if (p < body_end && s[p] == ':') continue; /* label named call: */
                if (p < body_end && s[p] == '(') {
                    /* Optional return tuple: call.uni (ret0, ...), callee, (args...); */
                    p = slicer_skip_balanced(s, body_end, p, '(', ')');
                    p = slicer_skip_ws_and_comments(s, body_end, p);
                    if (p < body_end && s[p] == ',') {
                        ++p;
                        p = slicer_skip_ws_and_comments(s, body_end, p);
                    }
                }
                size_t callee_end = p;
                std::string_view callee = slicer_read_ident(s, body_end, p, callee_end);
                if (callee.empty() || callee[0] == '%' || callee[0] == '.') continue;

                auto def_it = func_def_map.find(callee);
                if (def_it != func_def_map.end()) {
                    size_t idx = def_it->second;
                    if (!visited_defs[idx]) {
                        visited_defs[idx] = 1;
                        worklist.push_back(idx);
                    }
                } else {
                    auto decl_it = func_decl_map.find(callee);
                    if (decl_it != func_decl_map.end()) {
                        for (size_t idx : decl_it->second) {
                            visited_decls[idx] = 1;
                        }
                    }
                }
                pos = callee_end;
                continue;
            }

            if (!global_map.empty() && tok[0] != '%' && tok[0] != '.') {
                auto git = global_map.find(tok);
                if (git != global_map.end()) {
                    visited_globals[git->second] = 1;
                }
            }
            continue;
        }
        ++pos;
    }
}

uint32_t ptx_count_entries_internal(const char* ptx_text, size_t ptx_len) {
    if (!ptx_text || ptx_len == 0) return 0;
    uint32_t count = 0;
    scan_ptx_top_level(ptx_text, ptx_len, nullptr, &count);
    return count;
}

static void populate_global_metas(
    const char* ptx_text,
    const std::vector<PtxGlobalItem>& items,
    const std::vector<uint8_t>* mask,
    std::vector<a770_ptx_global_meta_t>& out_metas,
    std::vector<uint8_t>* out_blob)
{
    out_metas.clear();
    if (out_blob) out_blob->clear();
    std::vector<uint8_t> tmp;
    for (size_t i = 0; i < items.size(); ++i) {
        if (mask && !(*mask)[i]) continue;
        const auto& g = items[i];
        a770_ptx_global_meta_t m{};
        size_t nlen = std::min(g.name.size(), sizeof(m.name) - 1);
        std::memcpy(m.name, g.name.data(), nlen);
        m.name[nlen] = '\0';
        m.space = g.space;
        m.alignment = g.alignment;
        m.size_bytes = g.size_bytes;
        if (g.init_start > 0 && g.init_end > g.init_start) {
            extract_global_init_bytes(ptx_text, g, tmp);
            m.init_bytes_size = static_cast<uint32_t>(tmp.size());
            if (out_blob && !tmp.empty()) {
                m.init_bytes_offset = static_cast<uint32_t>(out_blob->size());
                out_blob->insert(out_blob->end(), tmp.begin(), tmp.end());
            }
        }
        out_metas.push_back(m);
    }
}

static bool slice_ptx_single_entry_ex(
    const char* ptx_text,
    size_t ptx_len,
    const char* entry_name,
    std::string& out_slice,
    std::vector<a770_ptx_global_meta_t>* out_globals,
    std::string& out_err)
{
    out_slice.clear();
    out_err.clear();
    if (out_globals) out_globals->clear();
    if (!ptx_text || ptx_len == 0) {
        out_err = "Empty PTX input";
        return false;
    }
    if (!entry_name || entry_name[0] == '\0') {
        out_err = "Empty entry name";
        return false;
    }

    PtxTopLevelIndex idx;
    scan_ptx_top_level(ptx_text, ptx_len, &idx, nullptr);

    std::string_view target_name(entry_name);
    const PtxFuncItem* target = nullptr;
    for (const auto& e : idx.entries) {
        if (e.name == target_name) {
            target = &e;
            break;
        }
    }
    if (!target) {
        out_err = std::string("PTX .entry '") + entry_name + "' not found";
        return false;
    }

    std::unordered_map<std::string_view, size_t> func_def_map;
    func_def_map.reserve(idx.func_defs.size() * 2 + 1);
    for (size_t i = 0; i < idx.func_defs.size(); ++i) {
        if (!idx.func_defs[i].name.empty()) {
            func_def_map[idx.func_defs[i].name] = i;
        }
    }
    std::unordered_map<std::string_view, std::vector<size_t>> func_decl_map;
    func_decl_map.reserve(idx.func_decls.size() * 2 + 1);
    for (size_t i = 0; i < idx.func_decls.size(); ++i) {
        if (!idx.func_decls[i].name.empty()) {
            func_decl_map[idx.func_decls[i].name].push_back(i);
        }
    }
    std::unordered_map<std::string_view, size_t> global_map;
    global_map.reserve(idx.globals.size() * 2 + 1);
    for (size_t i = 0; i < idx.globals.size(); ++i) {
        if (!idx.globals[i].name.empty()) {
            global_map[idx.globals[i].name] = i;
        }
    }

    std::vector<uint8_t> visited_defs(idx.func_defs.size(), 0);
    std::vector<uint8_t> visited_decls(idx.func_decls.size(), 0);
    std::vector<uint8_t> visited_globals(idx.globals.size(), 0);
    std::vector<size_t> worklist;

    /* Transitive closure of .func callees AND referenced module-level .const/.global/.shared */
    slicer_scan_callees_and_globals(
        ptx_text, target->body_start, target->body_end,
        func_def_map, func_decl_map, global_map,
        worklist, visited_defs, visited_decls, visited_globals);

    for (size_t w = 0; w < worklist.size(); ++w) {
        const PtxFuncItem& fn = idx.func_defs[worklist[w]];
        slicer_scan_callees_and_globals(
            ptx_text, fn.body_start, fn.body_end,
            func_def_map, func_decl_map, global_map,
            worklist, visited_defs, visited_decls, visited_globals);
    }

    /* Compute output size upfront to avoid reallocations */
    size_t est_size = (target->end - target->start) + 2;
    for (const auto& d : idx.dirs) est_size += (d.end - d.start) + 1;
    for (size_t i = 0; i < idx.globals.size(); ++i) {
        if (visited_globals[i]) est_size += (idx.globals[i].end - idx.globals[i].start) + 1;
    }
    for (size_t i = 0; i < idx.func_decls.size(); ++i) {
        if (visited_decls[i]) est_size += (idx.func_decls[i].end - idx.func_decls[i].start) + 1;
    }
    for (size_t i = 0; i < idx.func_defs.size(); ++i) {
        if (visited_defs[i]) est_size += (idx.func_defs[i].end - idx.func_defs[i].start) + 2;
    }

    out_slice.reserve(est_size);
    auto append_chunk = [&](size_t s_off, size_t e_off) {
        if (e_off <= s_off) return;
        out_slice.append(ptx_text + s_off, e_off - s_off);
        if (ptx_text[e_off - 1] != '\n') out_slice.push_back('\n');
    };

    /* 1. Header + non-global module directives */
    for (const auto& d : idx.dirs) {
        append_chunk(d.start, d.end);
    }
    /* 2. Referenced module-level .const/.global/.shared declarations (in source order) */
    for (size_t i = 0; i < idx.globals.size(); ++i) {
        if (visited_globals[i]) append_chunk(idx.globals[i].start, idx.globals[i].end);
    }
    /* 3. Required .func declarations (those without a definition) */
    for (size_t i = 0; i < idx.func_decls.size(); ++i) {
        if (visited_decls[i]) append_chunk(idx.func_decls[i].start, idx.func_decls[i].end);
    }
    /* 4. Required .func definitions (in original source order) */
    for (size_t i = 0; i < idx.func_defs.size(); ++i) {
        if (visited_defs[i]) append_chunk(idx.func_defs[i].start, idx.func_defs[i].end);
    }
    /* 5. Target .entry block */
    append_chunk(target->start, target->end);

    if (out_globals) {
        populate_global_metas(ptx_text, idx.globals, &visited_globals, *out_globals, nullptr);
    }
    return true;
}

bool slice_ptx_single_entry(
    const char* ptx_text,
    size_t ptx_len,
    const char* entry_name,
    std::string& out_slice,
    std::string& out_err)
{
    return slice_ptx_single_entry_ex(ptx_text, ptx_len, entry_name, out_slice, nullptr, out_err);
}

/* ============================================================================
 * Deterministic Build & Translator Fingerprint (cached once on first call)
 * Automatically invalidates stale .a770bin cache entries whenever ptx_to_ocl
 * or ocloc_compiler is rebuilt or modified.
 * ============================================================================ */

static std::string compute_build_translator_fingerprint() {
    Sha256 h;
    /* Hash a schema tag plus translator probe output rather than __DATE__/__TIME__/PE
     * timestamps: relinking cuda_a770_ptx.dll without changing translation output must
     * not invalidate warm .a770bin caches on disk. Bump schema tag when prelude rules change. */
    const char* build_stamp = "ocloc_translator_schema:v5";
    h.update(build_stamp, std::strlen(build_stamp));

    /* Translate a canonical 3-line mini-PTX snippet once via ptx_translate_internal
     * to fingerprint the live ptx_to_ocl prelude, helpers, and instruction emitter. */
    static const char* kCanonicalMiniPtx =
        ".version 7.8\n.target sm_86\n.address_size 64\n"
        ".visible .entry __a770_fp_probe(.param .u64 p, .param .u32 x) {\n"
        "  .reg .u64 %rd<2>; .reg .u32 %r<3>;\n"
        "  ld.param.u64 %rd1, [p]; ld.param.u32 %r1, [x]; dp4a.s32.s32 %r2, %r1, %r1, 0; st.global.u32 [%rd1], %r2; ret;\n}\n";
    std::string probe_ocl;
    std::vector<a770_kernel_meta_t> probe_metas;
    std::string probe_err;
    if (ptx_translate_internal(kCanonicalMiniPtx, std::strlen(kCanonicalMiniPtx), 0,
                               probe_ocl, probe_metas, probe_err)) {
        /* FNV-1a 64-bit + SHA-256 mix over translated OpenCL C output */
        uint64_t fnv = 14695981039346656037ull;
        for (unsigned char ch : probe_ocl) {
            fnv ^= static_cast<uint64_t>(ch);
            fnv *= 1099511628211ull;
        }
        h.update(&fnv, sizeof(fnv));
        h.update(probe_ocl.data(), probe_ocl.size());
    }

    return h.finalize_hex();
}

static const std::string& get_build_translator_fingerprint() {
    static const std::string kCachedFp = compute_build_translator_fingerprint();
    return kCachedFp;
}

static std::string compute_compiler_fingerprint_once() {
    std::string path;
    {
        std::lock_guard<std::mutex> gk(g_ocloc.mu);
        if (ensure_ocloc_loaded_locked() && g_ocloc.dll) {
            char mod_path[MAX_PATH];
            DWORD n = GetModuleFileNameA(g_ocloc.dll, mod_path, MAX_PATH);
            if (n > 0 && n < MAX_PATH) path.assign(mod_path, n);
        }
    }
    if (!path.empty()) {
        std::vector<uint8_t> bytes;
        if (read_all_bytes(path, bytes) && !bytes.empty()) {
            Sha256 sh;
            sh.update(bytes.data(), bytes.size());
            return std::string("compiler:ocloc_sha256:") + sh.finalize_hex();
        }
    }
    return "compiler:unknown";
}

static const std::string& get_compiler_fingerprint() {
    static const std::string kCached = compute_compiler_fingerprint_once();
    return kCached;
}

typedef int (*FnGetDriverFp)(int, char*, size_t);
static std::string compute_driver_fingerprint_once() {
    HMODULE hCore = GetModuleHandleA("cuda_a770_core.dll");
    if (hCore) {
        FnGetDriverFp fn = reinterpret_cast<FnGetDriverFp>(GetProcAddress(hCore, "a770_driver_fingerprint"));
        if (fn) {
            char buf[128];
            buf[0] = '\0';
            if (fn(0, buf, sizeof(buf)) == 0 && buf[0] != '\0') {
                return std::string("umd:") + buf;
            }
        }
    }
    return "umd:unknown";
}

static const std::string& get_driver_fingerprint() {
    static const std::string kCached = compute_driver_fingerprint_once();
    return kCached;
}

static void hash_framed_bytes(Sha256& h, const void* data, size_t n) {
    uint64_t len = static_cast<uint64_t>(n);
    h.update(&len, sizeof(len));
    if (n) h.update(data, n);
}
static void hash_framed_str(Sha256& h, const std::string& s) {
    hash_framed_bytes(h, s.data(), s.size());
}
static void hash_framed_cstr(Sha256& h, const char* s) {
    hash_framed_str(h, std::string(s ? s : ""));
}

static std::string compute_module_cache_key(
    const char* tag, const std::string& build_fp, const std::string& compiler_fp, const std::string& driver_fp,
    int is_opencl_source, int fp64_mode, int target_sm, const char* dev, const char* ext,
    const std::string& salt, const void* payload, size_t payload_size) {
    Sha256 h;
    hash_framed_cstr(h, tag);
    h.update(&kCacheVersion, sizeof(kCacheVersion));
    hash_framed_str(h, build_fp);
    hash_framed_str(h, compiler_fp);
    hash_framed_str(h, driver_fp);
    h.update(&is_opencl_source, sizeof(is_opencl_source));
    h.update(&fp64_mode, sizeof(fp64_mode));
    h.update(&target_sm, sizeof(target_sm));
    hash_framed_cstr(h, dev);
    hash_framed_cstr(h, ext);
    hash_framed_str(h, salt);
    hash_framed_bytes(h, payload, payload_size);
    return h.finalize_hex();
}

static std::mutex& cache_shard_mutex(const std::string& key) {
    static std::mutex shards[64];
    return shards[std::hash<std::string>{}(key) & 63u];
}

static void append_json_hex4(std::string& out, uint32_t v) {
    static const char* hex = "0123456789abcdef";
    out.push_back('\\');
    out.push_back('u');
    out.push_back(hex[(v >> 12) & 0xF]);
    out.push_back(hex[(v >> 8) & 0xF]);
    out.push_back(hex[(v >> 4) & 0xF]);
    out.push_back(hex[v & 0xF]);
}

static bool append_json_escaped_string(std::string& out, const char* s) {
    if (!s) return false;
    out.push_back('"');
    const uint8_t* p = reinterpret_cast<const uint8_t*>(s);
    size_t i = 0, n = std::strlen(s);
    while (i < n) {
        uint32_t cp = 0;
        uint8_t b0 = p[i];
        if (b0 < 0x80) { cp = b0; ++i; }
        else if ((b0 & 0xE0) == 0xC0) {
            if (i + 1 >= n || (p[i + 1] & 0xC0) != 0x80) return false;
            cp = ((b0 & 0x1F) << 6) | (p[i + 1] & 0x3F);
            if (cp < 0x80) return false;
            i += 2;
        } else if ((b0 & 0xF0) == 0xE0) {
            if (i + 2 >= n || (p[i + 1] & 0xC0) != 0x80 || (p[i + 2] & 0xC0) != 0x80) return false;
            cp = ((b0 & 0x0F) << 12) | ((p[i + 1] & 0x3F) << 6) | (p[i + 2] & 0x3F);
            if (cp < 0x800 || (cp >= 0xD800 && cp <= 0xDFFF)) return false;
            i += 3;
        } else if ((b0 & 0xF8) == 0xF0) {
            if (i + 3 >= n || (p[i + 1] & 0xC0) != 0x80 || (p[i + 2] & 0xC0) != 0x80 || (p[i + 3] & 0xC0) != 0x80) return false;
            cp = ((b0 & 0x07) << 18) | ((p[i + 1] & 0x3F) << 12) | ((p[i + 2] & 0x3F) << 6) | (p[i + 3] & 0x3F);
            if (cp < 0x10000 || cp > 0x10FFFF) return false;
            i += 4;
        } else return false;

        switch (cp) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case 0x08: out += "\\b"; break;
            case 0x0C: out += "\\f"; break;
            case 0x0A: out += "\\n"; break;
            case 0x0D: out += "\\r"; break;
            case 0x09: out += "\\t"; break;
            default:
                if (cp < 0x20) append_json_hex4(out, cp);
                else if (cp <= 0x7F) out.push_back(static_cast<char>(cp));
                else if (cp <= 0xFFFF) append_json_hex4(out, cp);
                else {
                    uint32_t v = cp - 0x10000;
                    append_json_hex4(out, 0xD800 + (v >> 10));
                    append_json_hex4(out, 0xDC00 + (v & 0x3FF));
                }
        }
    }
    out.push_back('"');
    return true;
}

static bool is_lower_hex64(const char* s) {
    if (!s || std::strlen(s) != 64) return false;
    for (int i = 0; i < 64; ++i) {
        char c = s[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return true;
}

} // namespace a770

/* ============================================================================
 * Public C ABI Implementation
 * ============================================================================ */

extern "C" {

A770_PTX_API int a770_ptx_compile_image_for_target(
    const void* image,
    size_t image_size,
    const char* device_name,
    int is_opencl_source,
    const char* extra_options,
    int32_t target_sm,
    a770_compiled_module_t* out_mod,
    char* err_buf,
    size_t err_buf_size,
    int flags)
{
    if (!out_mod) {
        a770::ptx_set_error(err_buf, err_buf_size, "out_mod is null");
        return -1;
    }
    *out_mod = nullptr;
    if (!image) {
        a770::ptx_set_error(err_buf, err_buf_size, "image is null");
        return -1;
    }

    const char* dev = (device_name && device_name[0] != '\0') ? device_name : "dg2";
    const char* ext = extra_options ? extra_options : "";
    int fp64_mode = a770::fp64_fast_mode() ? 1 : 0;
    const int eff_target_sm = (target_sm != 0) ? target_sm : a770::get_effective_ptx_target_sm();

    /* Compute effective size if caller passed 0 (null-terminated text or wrapper) */
    size_t hash_size = image_size;
    if (hash_size == 0) {
        if (is_opencl_source) {
            hash_size = std::strlen(reinterpret_cast<const char*>(image));
        }
    }

    /* Check persistent SHA-256 disk cache when we have a stable byte range */
    std::string cache_dir = a770::get_cache_dir();
    std::string cache_key;
    std::string cache_path;
    bool can_cache = (hash_size > 0);
    std::unique_lock<std::mutex> shard_lk;
    const bool force_recompile = (flags & A770_PTX_COMPILE_FLAG_FORCE_RECOMPILE) != 0;
    if (can_cache) {
        const std::string& build_fp = a770::get_build_translator_fingerprint();
        const std::string& compiler_fp = a770::get_compiler_fingerprint();
        const std::string& driver_fp = a770::get_driver_fingerprint();
        const std::string salt_str = a770::env_str("CUDA_A770_CACHE_SALT", "");
        cache_key = a770::compute_module_cache_key(
            "a770_ptx_v4", build_fp, compiler_fp, driver_fp, is_opencl_source, fp64_mode,
            eff_target_sm, dev, ext, salt_str, image, hash_size);
        cache_path = cache_dir + cache_key + ".a770bin";
        shard_lk = std::unique_lock<std::mutex>(a770::cache_shard_mutex(cache_key));

        if (!force_recompile) {
            auto* mod = new a770_compiled_module_s();
            if (a770::load_cache_entry(cache_path, *mod)) {
                mod->cache_path = cache_path;
                A770_TRACE("PTX cache HIT: %s (%zu bytes, %zu kernels)",
                           cache_key.substr(0, 12).c_str(), mod->binary.size(), mod->kernels.size());
                *out_mod = mod;
                return 0;
            }
            delete mod;
        } else {
            DeleteFileA(cache_path.c_str());
        }
    }

    std::string ptx_text;
    std::string ocl_text;
    std::vector<a770_kernel_meta_t> kernels;
    std::string err;

    if (is_opencl_source) {
        size_t len = image_size ? image_size : std::strlen(reinterpret_cast<const char*>(image));
        ocl_text.assign(reinterpret_cast<const char*>(image), len);
        a770::parse_ocl_kernel_meta(ocl_text, kernels);
    } else {
        std::vector<a770::FatbinPtxEntry> entries;
        bool has_sass_only = false;
        bool is_ocl_marker = false;
        if (!a770::fatbin_extract_internal(image, image_size, entries, has_sass_only, is_ocl_marker, err)) {
            a770::ptx_set_error(err_buf, err_buf_size, "%s", err.c_str());
            return has_sass_only ? -3 : -2;
        }

        if (is_ocl_marker) {
            size_t len = image_size ? image_size : std::strlen(reinterpret_cast<const char*>(image));
            ocl_text.assign(reinterpret_cast<const char*>(image), len);
            a770::parse_ocl_kernel_meta(ocl_text, kernels);
        } else {
            /* Select preferred SM PTX entry using resolved eff_target_sm */
            const a770::FatbinPtxEntry* best = a770::select_best_ptx_entry(entries, eff_target_sm);
            ptx_text = best->ptx;

            /* If caller passed image_size==0 (e.g., __fatBinC_Wrapper_t), hash extracted PTX now! */
            if (!can_cache && !ptx_text.empty()) {
                const std::string& build_fp = a770::get_build_translator_fingerprint();
                const std::string& compiler_fp = a770::get_compiler_fingerprint();
                const std::string& driver_fp = a770::get_driver_fingerprint();
                const std::string salt_str = a770::env_str("CUDA_A770_CACHE_SALT", "");
                cache_key = a770::compute_module_cache_key(
                    "a770_ptx_unwrap_v4", build_fp, compiler_fp, driver_fp, is_opencl_source, fp64_mode,
                    eff_target_sm, dev, ext, salt_str, ptx_text.data(), ptx_text.size());
                cache_path = cache_dir + cache_key + ".a770bin";
                can_cache = true;
                shard_lk = std::unique_lock<std::mutex>(a770::cache_shard_mutex(cache_key));

                if (!force_recompile) {
                    auto* mod = new a770_compiled_module_s();
                    if (a770::load_cache_entry(cache_path, *mod)) {
                        mod->cache_path = cache_path;
                        A770_TRACE("PTX cache HIT (unwrapped): %s", cache_key.substr(0, 12).c_str());
                        *out_mod = mod;
                        return 0;
                    }
                    delete mod;
                } else {
                    DeleteFileA(cache_path.c_str());
                }
            }

            if (!a770::ptx_translate_internal(ptx_text.data(), ptx_text.size(), fp64_mode, ocl_text, kernels, err)) {
                if (a770::dump_kernels_enabled() && !cache_key.empty()) {
                    a770::write_all_bytes(cache_dir + cache_key.substr(0, 16) + ".ptx", ptx_text.data(), ptx_text.size());
                }
                a770::ptx_set_error(err_buf, err_buf_size, "PTX translation failed: %s", err.c_str());
                return -4;
            }
        }
    }

    std::string dump_prefix = cache_dir + (cache_key.empty() ? "latest" : cache_key.substr(0, 16));
    if (a770::dump_kernels_enabled()) {
        if (!ptx_text.empty()) a770::write_all_bytes(dump_prefix + ".ptx", ptx_text.data(), ptx_text.size());
        a770::write_all_bytes(dump_prefix + ".cl", ocl_text.data(), ocl_text.size());
    }

    std::vector<uint8_t> bin;
    int is_spirv = 0;
    std::string log;
    if (!a770::compile_ocl_in_process(ocl_text.data(), ocl_text.size(), dev, ext, bin, is_spirv, log, err)) {
        if (a770::dump_kernels_enabled()) {
            a770::write_all_bytes(dump_prefix + ".log", log.data(), log.size());
            if (!ptx_text.empty()) a770::write_all_bytes(dump_prefix + ".ptx", ptx_text.data(), ptx_text.size());
            a770::write_all_bytes(dump_prefix + ".cl", ocl_text.data(), ocl_text.size());
        }
        a770::ptx_set_error(err_buf, err_buf_size, "%s", err.c_str());
        return -5;
    }

    if (a770::dump_kernels_enabled() && !log.empty()) {
        a770::write_all_bytes(dump_prefix + ".log", log.data(), log.size());
    }

    auto* mod = new a770_compiled_module_s();
    mod->binary = std::move(bin);
    mod->is_spirv = is_spirv;
    mod->was_cache_hit = 0;
    mod->ocl_source = std::move(ocl_text);
    mod->kernels = std::move(kernels);

    mod->cache_path = cache_path;
    if (can_cache) {
        (void)a770::save_cache_entry(cache_path, *mod);
        A770_TRACE("PTX cache SAVE: %s (%zu bytes, %zu kernels, spirv=%d)",
                   cache_key.substr(0, 12).c_str(), mod->binary.size(), mod->kernels.size(), mod->is_spirv);
    }

    *out_mod = mod;
    return 0;
}

A770_PTX_API int a770_ptx_compile_image_ex(
    const void* image, size_t image_size, const char* device_name, int is_opencl_source,
    const char* extra_options, a770_compiled_module_t* out_mod, char* err_buf, size_t err_buf_size, int flags)
{
    return a770_ptx_compile_image_for_target(image, image_size, device_name, is_opencl_source,
                                             extra_options, 0, out_mod, err_buf, err_buf_size, flags);
}

A770_PTX_API int a770_ptx_compile_image(
    const void* image, size_t image_size, const char* device_name, int is_opencl_source,
    const char* extra_options, a770_compiled_module_t* out_mod, char* err_buf, size_t err_buf_size)
{
    return a770_ptx_compile_image_ex(image, image_size, device_name, is_opencl_source,
                                     extra_options, out_mod, err_buf, err_buf_size, 0);
}

A770_PTX_API int a770_compiled_get_cache_path(a770_compiled_module_t mod, char* out_path, size_t buf_cap) {
    if (!mod || !out_path || buf_cap == 0) return -1;
    out_path[0] = '\0';
    if (mod->cache_path.empty() || mod->cache_path.size() >= buf_cap) return -2;
    std::memcpy(out_path, mod->cache_path.data(), mod->cache_path.size());
    out_path[mod->cache_path.size()] = '\0';
    return 0;
}

A770_PTX_API int a770_ptx_compute_cache_key_sha256(
    const char* source_sha256, int32_t target_sm, const char* compiler_fp, const char* driver_fp,
    int32_t cache_version, const char* extra_salt, char* out65, size_t cap)
{
    if (!out65 || cap < 65) return -1;
    out65[0] = '\0';
    if (!a770::is_lower_hex64(source_sha256) || target_sm < 30 || target_sm > 120 || cache_version < 1 ||
        !compiler_fp || !compiler_fp[0] || !driver_fp || !driver_fp[0] || !extra_salt) {
        return -2;
    }
    std::string j;
    j.reserve(512);
    j += "{\"cache_version\":";
    j += std::to_string(cache_version);
    j += ",\"compiler_fp\":";
    if (!a770::append_json_escaped_string(j, compiler_fp)) return -3;
    j += ",\"driver_fp\":";
    if (!a770::append_json_escaped_string(j, driver_fp)) return -3;
    j += ",\"extra_salt\":";
    if (!a770::append_json_escaped_string(j, extra_salt)) return -3;
    j += ",\"source_sha256\":\"";
    j.append(source_sha256, 64);
    j += "\",\"target_sm\":";
    j += std::to_string(target_sm);
    j.push_back('}');
    a770::Sha256 h;
    h.update(j.data(), j.size());
    std::string hex = h.finalize_hex();
    std::memcpy(out65, hex.data(), 64);
    out65[64] = '\0';
    return 0;
}

A770_PTX_API int a770_ptx_translate_to_ocl(
    const char* ptx_text,
    size_t ptx_len,
    int fp64_mode,
    char** out_ocl,
    size_t* out_ocl_len,
    char* err_buf,
    size_t err_buf_size)
{
    if (out_ocl) *out_ocl = nullptr;
    if (out_ocl_len) *out_ocl_len = 0;
    if (!ptx_text) {
        a770::ptx_set_error(err_buf, err_buf_size, "ptx_text is null");
        return -1;
    }
    if (ptx_len == 0) ptx_len = std::strlen(ptx_text);

    std::string ocl;
    std::vector<a770_kernel_meta_t> kernels;
    std::string err;
    if (!a770::ptx_translate_internal(ptx_text, ptx_len, fp64_mode, ocl, kernels, err)) {
        a770::ptx_set_error(err_buf, err_buf_size, "%s", err.c_str());
        return -1;
    }
    if (out_ocl) {
        char* buf = static_cast<char*>(std::malloc(ocl.size() + 1));
        if (!buf) {
            a770::ptx_set_error(err_buf, err_buf_size, "Out of memory");
            return -2;
        }
        std::memcpy(buf, ocl.data(), ocl.size());
        buf[ocl.size()] = '\0';
        *out_ocl = buf;
    }
    if (out_ocl_len) *out_ocl_len = ocl.size();
    return 0;
}

A770_PTX_API void a770_ptx_free_buffer(void* p) {
    std::free(p);
}

A770_PTX_API int a770_compiled_get_binary(
    a770_compiled_module_t mod,
    const void** out_data,
    size_t* out_size,
    int* out_is_spirv)
{
    if (!mod) return -1;
    if (out_data) *out_data = mod->binary.data();
    if (out_size) *out_size = mod->binary.size();
    if (out_is_spirv) *out_is_spirv = mod->is_spirv;
    return 0;
}

A770_PTX_API int a770_compiled_was_cache_hit(a770_compiled_module_t mod) {
    return mod ? mod->was_cache_hit : 0;
}

A770_PTX_API uint32_t a770_compiled_kernel_count(a770_compiled_module_t mod) {
    return mod ? static_cast<uint32_t>(mod->kernels.size()) : 0u;
}

A770_PTX_API int a770_compiled_get_kernel_meta(
    a770_compiled_module_t mod,
    uint32_t index,
    a770_kernel_meta_t* out_meta)
{
    if (!mod || !out_meta || index >= mod->kernels.size()) return -1;
    *out_meta = mod->kernels[index];
    return 0;
}

A770_PTX_API int a770_compiled_find_kernel_meta(
    a770_compiled_module_t mod,
    const char* name,
    a770_kernel_meta_t* out_meta)
{
    if (!mod || !name || !out_meta) return -1;
    for (const auto& k : mod->kernels) {
        if (std::strcmp(k.name, name) == 0) {
            *out_meta = k;
            return 0;
        }
    }
    return -1;
}

A770_PTX_API const char* a770_compiled_get_ocl_source(a770_compiled_module_t mod) {
    return mod ? mod->ocl_source.c_str() : "";
}

A770_PTX_API void a770_compiled_destroy(a770_compiled_module_t mod) {
    delete mod;
}

A770_PTX_API int a770_ocloc_compile(
    const char* ocl_src,
    size_t ocl_len,
    const char* device_name,
    const char* options,
    uint8_t** out_bin,
    size_t* out_bin_size,
    char* err_buf,
    size_t err_buf_size)
{
    if (out_bin) *out_bin = nullptr;
    if (out_bin_size) *out_bin_size = 0;
    if (!ocl_src) {
        a770::ptx_set_error(err_buf, err_buf_size, "ocl_src is null");
        return -1;
    }
    if (ocl_len == 0) ocl_len = std::strlen(ocl_src);

    std::vector<uint8_t> bin;
    int is_spirv = 0;
    std::string log, err;
    if (!a770::compile_ocl_in_process(ocl_src, ocl_len, device_name, options, bin, is_spirv, log, err)) {
        a770::ptx_set_error(err_buf, err_buf_size, "%s", err.c_str());
        return -1;
    }
    if (out_bin) {
        uint8_t* buf = static_cast<uint8_t*>(std::malloc(bin.size()));
        if (!buf) {
            a770::ptx_set_error(err_buf, err_buf_size, "Out of memory");
            return -2;
        }
        std::memcpy(buf, bin.data(), bin.size());
        *out_bin = buf;
    }
    if (out_bin_size) *out_bin_size = bin.size();
    return 0;
}

A770_PTX_API uint32_t a770_ptx_count_entries(
    const char* ptx_text,
    size_t ptx_len)
{
    if (!ptx_text) return 0;
    if (ptx_len == 0) ptx_len = std::strlen(ptx_text);
    return a770::ptx_count_entries_internal(ptx_text, ptx_len);
}

A770_PTX_API int a770_ptx_compile_single_entry_for_target(
    const char* ptx_text,
    size_t ptx_len,
    const char* entry_name,
    const char* device_name,
    const char* extra_options,
    int32_t target_sm,
    a770_compiled_module_t* out_mod,
    char* err_buf,
    size_t err_buf_size,
    int flags)
{
    if (!out_mod) {
        a770::ptx_set_error(err_buf, err_buf_size, "out_mod is null");
        return -1;
    }
    *out_mod = nullptr;
    if (!ptx_text) {
        a770::ptx_set_error(err_buf, err_buf_size, "ptx_text is null");
        return -1;
    }
    if (!entry_name || entry_name[0] == '\0') {
        a770::ptx_set_error(err_buf, err_buf_size, "entry_name is null or empty");
        return -1;
    }
    if (ptx_len == 0) ptx_len = std::strlen(ptx_text);

    std::string sliced_ptx;
    std::vector<a770_ptx_global_meta_t> sliced_globals;
    std::string err;
    if (!a770::slice_ptx_single_entry_ex(ptx_text, ptx_len, entry_name, sliced_ptx, &sliced_globals, err)) {
        a770::ptx_set_error(err_buf, err_buf_size, "PTX slice failed: %s", err.c_str());
        return -2;
    }

    const char* dev = (device_name && device_name[0] != '\0') ? device_name : "dg2";
    const char* ext = extra_options ? extra_options : "";
    int fp64_mode = a770::fp64_fast_mode() ? 1 : 0;
    const int eff_target_sm = (target_sm != 0) ? target_sm : a770::get_effective_ptx_target_sm();
    const std::string& build_fp = a770::get_build_translator_fingerprint();
    const std::string salt_str = a770::env_str("CUDA_A770_CACHE_SALT", "");

    std::string cache_dir = a770::get_cache_dir();
    std::string cache_key;
    std::string cache_path;
    {
        const std::string& compiler_fp = a770::get_compiler_fingerprint();
        const std::string& driver_fp = a770::get_driver_fingerprint();
        cache_key = a770::compute_module_cache_key(
            "a770_ptx_single_v4", build_fp, compiler_fp, driver_fp, 0, fp64_mode,
            eff_target_sm, dev, ext, salt_str, sliced_ptx.data(), sliced_ptx.size());
        cache_path = cache_dir + cache_key + ".a770bin";
    }
    std::unique_lock<std::mutex> shard_lk(a770::cache_shard_mutex(cache_key));
    const bool force_recompile = (flags & A770_PTX_COMPILE_FLAG_FORCE_RECOMPILE) != 0;

    if (!force_recompile) {
        auto* mod = new a770_compiled_module_s();
        if (a770::load_cache_entry(cache_path, *mod)) {
            mod->cache_path = cache_path;
            mod->globals = std::move(sliced_globals);
            A770_TRACE("PTX single-entry cache HIT: '%s' %s (%zu bytes, sliced %zu/%zu, globals=%zu)",
                       entry_name, cache_key.substr(0, 12).c_str(),
                       mod->binary.size(), sliced_ptx.size(), ptx_len, mod->globals.size());
            *out_mod = mod;
            return 0;
        }
        delete mod;
    } else {
        DeleteFileA(cache_path.c_str());
    }

    std::string ocl_text;
    std::vector<a770_kernel_meta_t> kernels;
    std::string dump_prefix = cache_dir + cache_key.substr(0, 16);

    if (!a770::ptx_translate_internal(sliced_ptx.data(), sliced_ptx.size(), fp64_mode, ocl_text, kernels, err)) {
        if (a770::dump_kernels_enabled()) {
            a770::write_all_bytes(dump_prefix + ".ptx", sliced_ptx.data(), sliced_ptx.size());
        }
        a770::ptx_set_error(err_buf, err_buf_size, "PTX single-entry translation failed for '%s': %s",
                            entry_name, err.c_str());
        return -4;
    }

    if (a770::dump_kernels_enabled()) {
        a770::write_all_bytes(dump_prefix + ".ptx", sliced_ptx.data(), sliced_ptx.size());
        a770::write_all_bytes(dump_prefix + ".cl", ocl_text.data(), ocl_text.size());
    }

    std::vector<uint8_t> bin;
    int is_spirv = 0;
    std::string log;
    if (!a770::compile_ocl_in_process(ocl_text.data(), ocl_text.size(), dev, ext, bin, is_spirv, log, err)) {
        if (a770::dump_kernels_enabled()) {
            a770::write_all_bytes(dump_prefix + ".log", log.data(), log.size());
            a770::write_all_bytes(dump_prefix + ".ptx", sliced_ptx.data(), sliced_ptx.size());
            a770::write_all_bytes(dump_prefix + ".cl", ocl_text.data(), ocl_text.size());
        }
        a770::ptx_set_error(err_buf, err_buf_size, "ocloc failed for '%s': %s", entry_name, err.c_str());
        return -5;
    }

    if (a770::dump_kernels_enabled() && !log.empty()) {
        a770::write_all_bytes(dump_prefix + ".log", log.data(), log.size());
    }

    auto* mod = new a770_compiled_module_s();
    mod->binary = std::move(bin);
    mod->is_spirv = is_spirv;
    mod->was_cache_hit = 0;
    mod->ocl_source = std::move(ocl_text);
    mod->kernels = std::move(kernels);
    mod->globals = std::move(sliced_globals);
    mod->cache_path = cache_path;

    (void)a770::save_cache_entry(cache_path, *mod);
    A770_TRACE("PTX single-entry cache SAVE: '%s' %s (%zu bytes, sliced %zu/%zu, spirv=%d, globals=%zu)",
               entry_name, cache_key.substr(0, 12).c_str(),
               mod->binary.size(), sliced_ptx.size(), ptx_len, mod->is_spirv, mod->globals.size());

    *out_mod = mod;
    return 0;
}

A770_PTX_API int a770_ptx_compile_single_entry_ex(
    const char* ptx_text, size_t ptx_len, const char* entry_name, const char* device_name,
    const char* extra_options, a770_compiled_module_t* out_mod, char* err_buf, size_t err_buf_size, int flags)
{
    return a770_ptx_compile_single_entry_for_target(ptx_text, ptx_len, entry_name, device_name,
                                                    extra_options, 0, out_mod, err_buf, err_buf_size, flags);
}

A770_PTX_API int a770_ptx_compile_single_entry(
    const char* ptx_text, size_t ptx_len, const char* entry_name, const char* device_name,
    const char* extra_options, a770_compiled_module_t* out_mod, char* err_buf, size_t err_buf_size)
{
    return a770_ptx_compile_single_entry_ex(ptx_text, ptx_len, entry_name, device_name,
                                            extra_options, out_mod, err_buf, err_buf_size, 0);
}

A770_PTX_API int a770_ptx_extract_globals(
    const char* ptx_text,
    size_t ptx_len,
    a770_ptx_global_meta_t** out_globals,
    uint32_t* out_count,
    uint8_t** out_init_blob,
    size_t* out_init_blob_size)
{
    if (out_globals) *out_globals = nullptr;
    if (out_count) *out_count = 0;
    if (out_init_blob) *out_init_blob = nullptr;
    if (out_init_blob_size) *out_init_blob_size = 0;
    if (!ptx_text) return -1;
    if (ptx_len == 0) ptx_len = std::strlen(ptx_text);

    a770::PtxTopLevelIndex idx;
    a770::scan_ptx_top_level(ptx_text, ptx_len, &idx, nullptr);

    std::vector<a770_ptx_global_meta_t> metas;
    std::vector<uint8_t> blob;
    a770::populate_global_metas(ptx_text, idx.globals, nullptr, metas, out_init_blob ? &blob : nullptr);

    if (out_count) *out_count = static_cast<uint32_t>(metas.size());
    if (out_globals && !metas.empty()) {
        auto* arr = static_cast<a770_ptx_global_meta_t*>(std::malloc(metas.size() * sizeof(a770_ptx_global_meta_t)));
        if (!arr) return -2;
        std::memcpy(arr, metas.data(), metas.size() * sizeof(a770_ptx_global_meta_t));
        *out_globals = arr;
    }
    if (out_init_blob && !blob.empty()) {
        auto* buf = static_cast<uint8_t*>(std::malloc(blob.size()));
        if (!buf) {
            if (out_globals && *out_globals) { std::free(*out_globals); *out_globals = nullptr; }
            return -2;
        }
        std::memcpy(buf, blob.data(), blob.size());
        *out_init_blob = buf;
    }
    if (out_init_blob_size) *out_init_blob_size = blob.size();
    return 0;
}

A770_PTX_API uint32_t a770_compiled_global_count(a770_compiled_module_t mod) {
    return mod ? static_cast<uint32_t>(mod->globals.size()) : 0u;
}

A770_PTX_API int a770_compiled_get_global_meta(
    a770_compiled_module_t mod,
    uint32_t index,
    a770_ptx_global_meta_t* out_meta)
{
    if (!mod || !out_meta || index >= mod->globals.size()) return -1;
    *out_meta = mod->globals[index];
    return 0;
}

A770_PTX_API int a770_ptx_slice_single_entry(
    const char* ptx_text,
    size_t ptx_len,
    const char* entry_name,
    char** out_slice,
    size_t* out_slice_len,
    char* err_buf,
    size_t err_buf_size)
{
    if (out_slice) *out_slice = nullptr;
    if (out_slice_len) *out_slice_len = 0;
    if (!ptx_text || !entry_name || entry_name[0] == '\0') {
        a770::ptx_set_error(err_buf, err_buf_size, "Invalid argument");
        return -1;
    }
    if (ptx_len == 0) ptx_len = std::strlen(ptx_text);
    std::string sliced, err;
    if (!a770::slice_ptx_single_entry_ex(ptx_text, ptx_len, entry_name, sliced, nullptr, err)) {
        a770::ptx_set_error(err_buf, err_buf_size, "%s", err.c_str());
        return -2;
    }
    if (out_slice) {
        char* buf = static_cast<char*>(std::malloc(sliced.size() + 1));
        if (!buf) {
            a770::ptx_set_error(err_buf, err_buf_size, "Out of memory");
            return -3;
        }
        std::memcpy(buf, sliced.data(), sliced.size());
        buf[sliced.size()] = '\0';
        *out_slice = buf;
    }
    if (out_slice_len) *out_slice_len = sliced.size();
    return 0;
}

} // extern "C"
