#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "cuda_a770/a770_log.h"

namespace {

using nvJitLinkResult = int;
using nvJitLinkInputType = int;
struct _nvJitLinkHandle;
using nvJitLinkHandle = _nvJitLinkHandle*;

enum : nvJitLinkResult {
    NVJITLINK_SUCCESS = 0,
    NVJITLINK_ERROR_UNRECOGNIZED_OPTION = 1,
    NVJITLINK_ERROR_MISSING_ARCH = 2,
    NVJITLINK_ERROR_INVALID_INPUT = 3,
    NVJITLINK_ERROR_PTX_COMPILE = 4,
    NVJITLINK_ERROR_NVVM_COMPILE = 5,
    NVJITLINK_ERROR_INTERNAL = 6,
    NVJITLINK_ERROR_THREADPOOL = 7,
    NVJITLINK_ERROR_UNRECOGNIZED_INPUT = 8,
    NVJITLINK_ERROR_FINALIZE = 9
};

enum : nvJitLinkInputType {
    NVJITLINK_INPUT_NONE = 0,
    NVJITLINK_INPUT_CUBIN = 1,
    NVJITLINK_INPUT_PTX = 2,
    NVJITLINK_INPUT_LTOIR = 3,
    NVJITLINK_INPUT_FATBIN = 4,
    NVJITLINK_INPUT_OBJECT = 5,
    NVJITLINK_INPUT_LIBRARY = 6,
    NVJITLINK_INPUT_INDEX = 7,
    NVJITLINK_INPUT_ANY = 10
};

constexpr unsigned int kMajor = 12;
constexpr unsigned int kMinor = 4;

struct InputUnit {
    nvJitLinkInputType type = NVJITLINK_INPUT_NONE;
    std::string name;
    std::vector<uint8_t> data;
};

struct _nvJitLinkHandle {
    std::vector<std::string> options;
    std::vector<InputUnit> inputs;
    std::string linked_ptx;
    std::vector<uint8_t> linked_cubin;
    std::string error_log;
    std::string info_log;
    bool completed = false;
};

bool looks_like_ptx(const uint8_t* data, size_t size) {
    if (!data || size == 0) return false;
    std::string head(reinterpret_cast<const char*>(data), (size < 512) ? size : 512);
    return head.find(".version") != std::string::npos ||
           head.find(".entry") != std::string::npos ||
           head.find(".target") != std::string::npos ||
           head.find("A770_OCL_SOURCE") != std::string::npos;
}

std::string strip_ptx_header_for_merge(const std::string& ptx, bool is_first) {
    if (is_first) return ptx;
    // Drop duplicate .version / .target / .address_size header lines when concatenating multiple PTX units
    std::istringstream iss(ptx);
    std::string line;
    std::string out;
    while (std::getline(iss, line)) {
        size_t p = line.find_first_not_of(" \t\r");
        if (p != std::string::npos) {
            std::string trimmed = line.substr(p);
            if (trimmed.rfind(".version", 0) == 0 ||
                trimmed.rfind(".target", 0) == 0 ||
                trimmed.rfind(".address_size", 0) == 0) {
                continue;
            }
        }
        out += line;
        out.push_back('\n');
    }
    return out;
}

nvJitLinkResult add_unit(
    nvJitLinkHandle handle, nvJitLinkInputType inputType,
    const void* data, size_t size, const char* name) {
    if (!handle) return NVJITLINK_ERROR_INVALID_INPUT;
    if (!data && size > 0) return NVJITLINK_ERROR_INVALID_INPUT;
    if (inputType == NVJITLINK_INPUT_NONE) return NVJITLINK_ERROR_UNRECOGNIZED_INPUT;
    if (inputType == NVJITLINK_INPUT_LTOIR) {
        handle->error_log += std::string("LTOIR input is not supported by cuda-a770 nvJitLink (") +
                             (name ? name : "<memory>") + "); provide PTX input.\n";
        A770_TRACE("nvJitLinkAddData rejecting unsupported LTOIR size=%zu name=%s",
                   size, name ? name : "<memory>");
        return NVJITLINK_ERROR_UNRECOGNIZED_INPUT;
    }

    InputUnit u;
    u.type = inputType;
    u.name = name ? name : "<memory>";
    if (size > 0) {
        const auto* bytes = reinterpret_cast<const uint8_t*>(data);
        // Strip trailing NULs from PTX strings so concatenation stays clean for cuModuleLoadData
        size_t effective = size;
        if (inputType == NVJITLINK_INPUT_PTX ||
            (inputType == NVJITLINK_INPUT_ANY && looks_like_ptx(bytes, size))) {
            while (effective > 0 && bytes[effective - 1] == '\0') --effective;
        }
        u.data.assign(bytes, bytes + effective);
    }
    handle->inputs.push_back(std::move(u));
    handle->completed = false;
    A770_TRACE("nvJitLinkAddData type=%d size=%zu name=%s", inputType, size, name ? name : "<memory>");
    return NVJITLINK_SUCCESS;
}

} // namespace

extern "C" {

void* __nvJitLinkAPI(uint32_t id) {
    (void)id;
    return nullptr;
}

nvJitLinkResult nvJitLinkVersion(unsigned int* major, unsigned int* minor) {
    if (!major || !minor) return NVJITLINK_ERROR_INVALID_INPUT;
    *major = kMajor;
    *minor = kMinor;
    return NVJITLINK_SUCCESS;
}

nvJitLinkResult nvJitLinkCreate(nvJitLinkHandle* handle, uint32_t numOptions, const char** options) {
    if (!handle) return NVJITLINK_ERROR_INVALID_INPUT;
    if (numOptions > 0 && !options) return NVJITLINK_ERROR_INVALID_INPUT;
    auto* h = new (std::nothrow) _nvJitLinkHandle();
    if (!h) return NVJITLINK_ERROR_INTERNAL;
    for (uint32_t i = 0; i < numOptions; ++i) {
        if (options[i]) h->options.emplace_back(options[i]);
    }
    *handle = h;
    A770_TRACE("nvJitLinkCreate numOptions=%u", numOptions);
    return NVJITLINK_SUCCESS;
}

nvJitLinkResult nvJitLinkDestroy(nvJitLinkHandle* handle) {
    if (!handle) return NVJITLINK_ERROR_INVALID_INPUT;
    if (*handle) {
        delete *handle;
        *handle = nullptr;
    }
    return NVJITLINK_SUCCESS;
}

nvJitLinkResult nvJitLinkAddData(
    nvJitLinkHandle handle, nvJitLinkInputType inputType,
    const void* data, size_t size, const char* name) {
    return add_unit(handle, inputType, data, size, name);
}

nvJitLinkResult nvJitLinkAddFile(
    nvJitLinkHandle handle, nvJitLinkInputType inputType, const char* fileName) {
    if (!handle || !fileName) return NVJITLINK_ERROR_INVALID_INPUT;
    std::ifstream ifs(fileName, std::ios::binary | std::ios::ate);
    if (!ifs) {
        handle->error_log += std::string("Failed to open input file: ") + fileName + "\n";
        return NVJITLINK_ERROR_INVALID_INPUT;
    }
    std::streamsize sz = ifs.tellg();
    if (sz < 0) return NVJITLINK_ERROR_INVALID_INPUT;
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (sz > 0 && !ifs.read(reinterpret_cast<char*>(buf.data()), sz)) {
        handle->error_log += std::string("Failed to read input file: ") + fileName + "\n";
        return NVJITLINK_ERROR_INVALID_INPUT;
    }
    return add_unit(handle, inputType, buf.data(), buf.size(), fileName);
}

nvJitLinkResult nvJitLinkComplete(nvJitLinkHandle handle) {
    if (!handle) return NVJITLINK_ERROR_INVALID_INPUT;
    handle->linked_ptx.clear();
    handle->linked_cubin.clear();
    handle->error_log.clear();
    handle->info_log.clear();

    bool first_ptx = true;
    size_t ptx_units = 0;
    size_t bin_units = 0;
    std::vector<uint8_t> raw_bin;

    for (const auto& u : handle->inputs) {
        const bool is_ptx = (u.type == NVJITLINK_INPUT_PTX) ||
                            (u.type == NVJITLINK_INPUT_ANY && looks_like_ptx(u.data.data(), u.data.size()));
        if (is_ptx) {
            std::string text(reinterpret_cast<const char*>(u.data.data()), u.data.size());
            if (!first_ptx && !handle->linked_ptx.empty() && handle->linked_ptx.back() != '\n') {
                handle->linked_ptx.push_back('\n');
            }
            handle->linked_ptx += strip_ptx_header_for_merge(text, first_ptx);
            if (!handle->linked_ptx.empty() && handle->linked_ptx.back() != '\n') {
                handle->linked_ptx.push_back('\n');
            }
            first_ptx = false;
            ++ptx_units;
        } else if (!u.data.empty()) {
            // Preserve binary cubin/fatbin/ltoir payload if no PTX was supplied
            raw_bin.insert(raw_bin.end(), u.data.begin(), u.data.end());
            ++bin_units;
        }
    }

    if (!handle->linked_ptx.empty()) {
        // Emit null-terminated PTX both as linked PTX and as linked "cubin" payload
        // so cuModuleLoadData can load either output directly via cuda-a770 nvcuda.dll.
        handle->linked_ptx.push_back('\0');
        handle->linked_cubin.assign(handle->linked_ptx.begin(), handle->linked_ptx.end());
    } else if (!raw_bin.empty()) {
        handle->linked_cubin = std::move(raw_bin);
    }

    std::ostringstream oss;
    oss << "cuda-a770 nvJitLink linked " << ptx_units << " PTX unit(s) and "
        << bin_units << " binary unit(s); cubin_bytes=" << handle->linked_cubin.size()
        << " ptx_bytes=" << handle->linked_ptx.size() << "\n";
    handle->info_log = oss.str();
    handle->completed = true;
    return NVJITLINK_SUCCESS;
}

nvJitLinkResult nvJitLinkGetLinkedCubinSize(nvJitLinkHandle handle, size_t* size) {
    if (!handle || !size) return NVJITLINK_ERROR_INVALID_INPUT;
    if (!handle->completed) return NVJITLINK_ERROR_FINALIZE;
    *size = handle->linked_cubin.size();
    return NVJITLINK_SUCCESS;
}

nvJitLinkResult nvJitLinkGetLinkedCubin(nvJitLinkHandle handle, void* cubin) {
    if (!handle || (!cubin && !handle->linked_cubin.empty())) return NVJITLINK_ERROR_INVALID_INPUT;
    if (!handle->completed) return NVJITLINK_ERROR_FINALIZE;
    if (!handle->linked_cubin.empty()) {
        std::memcpy(cubin, handle->linked_cubin.data(), handle->linked_cubin.size());
    }
    return NVJITLINK_SUCCESS;
}

nvJitLinkResult nvJitLinkGetLinkedPtxSize(nvJitLinkHandle handle, size_t* size) {
    if (!handle || !size) return NVJITLINK_ERROR_INVALID_INPUT;
    if (!handle->completed) return NVJITLINK_ERROR_FINALIZE;
    *size = handle->linked_ptx.size();
    return NVJITLINK_SUCCESS;
}

nvJitLinkResult nvJitLinkGetLinkedPtx(nvJitLinkHandle handle, char* ptx) {
    if (!handle || (!ptx && !handle->linked_ptx.empty())) return NVJITLINK_ERROR_INVALID_INPUT;
    if (!handle->completed) return NVJITLINK_ERROR_FINALIZE;
    if (!handle->linked_ptx.empty()) {
        std::memcpy(ptx, handle->linked_ptx.data(), handle->linked_ptx.size());
    }
    return NVJITLINK_SUCCESS;
}

nvJitLinkResult nvJitLinkGetErrorLogSize(nvJitLinkHandle handle, size_t* size) {
    if (!handle || !size) return NVJITLINK_ERROR_INVALID_INPUT;
    *size = handle->error_log.empty() ? 0 : (handle->error_log.size() + 1);
    return NVJITLINK_SUCCESS;
}

nvJitLinkResult nvJitLinkGetErrorLog(nvJitLinkHandle handle, char* log) {
    if (!handle || !log) return NVJITLINK_ERROR_INVALID_INPUT;
    if (!handle->error_log.empty()) {
        std::memcpy(log, handle->error_log.c_str(), handle->error_log.size() + 1);
    }
    return NVJITLINK_SUCCESS;
}

nvJitLinkResult nvJitLinkGetInfoLogSize(nvJitLinkHandle handle, size_t* size) {
    if (!handle || !size) return NVJITLINK_ERROR_INVALID_INPUT;
    *size = handle->info_log.empty() ? 0 : (handle->info_log.size() + 1);
    return NVJITLINK_SUCCESS;
}

nvJitLinkResult nvJitLinkGetInfoLog(nvJitLinkHandle handle, char* log) {
    if (!handle || !log) return NVJITLINK_ERROR_INVALID_INPUT;
    if (!handle->info_log.empty()) {
        std::memcpy(log, handle->info_log.c_str(), handle->info_log.size() + 1);
    }
    return NVJITLINK_SUCCESS;
}

// =========================================================================
// Versioned forwarders (__nvJitLink*_12_{0,1,2,3,4})
// =========================================================================

#define A770_NVJL_VER_WRAPPERS(V) \
    nvJitLinkResult __nvJitLinkCreate_##V(nvJitLinkHandle* h, uint32_t n, const char** o) { return nvJitLinkCreate(h, n, o); } \
    nvJitLinkResult __nvJitLinkDestroy_##V(nvJitLinkHandle* h) { return nvJitLinkDestroy(h); } \
    nvJitLinkResult __nvJitLinkAddData_##V(nvJitLinkHandle h, nvJitLinkInputType t, const void* d, size_t s, const char* nm) { return nvJitLinkAddData(h, t, d, s, nm); } \
    nvJitLinkResult __nvJitLinkAddFile_##V(nvJitLinkHandle h, nvJitLinkInputType t, const char* f) { return nvJitLinkAddFile(h, t, f); } \
    nvJitLinkResult __nvJitLinkComplete_##V(nvJitLinkHandle h) { return nvJitLinkComplete(h); } \
    nvJitLinkResult __nvJitLinkGetLinkedCubinSize_##V(nvJitLinkHandle h, size_t* s) { return nvJitLinkGetLinkedCubinSize(h, s); } \
    nvJitLinkResult __nvJitLinkGetLinkedCubin_##V(nvJitLinkHandle h, void* c) { return nvJitLinkGetLinkedCubin(h, c); } \
    nvJitLinkResult __nvJitLinkGetLinkedPtxSize_##V(nvJitLinkHandle h, size_t* s) { return nvJitLinkGetLinkedPtxSize(h, s); } \
    nvJitLinkResult __nvJitLinkGetLinkedPtx_##V(nvJitLinkHandle h, char* p) { return nvJitLinkGetLinkedPtx(h, p); } \
    nvJitLinkResult __nvJitLinkGetErrorLogSize_##V(nvJitLinkHandle h, size_t* s) { return nvJitLinkGetErrorLogSize(h, s); } \
    nvJitLinkResult __nvJitLinkGetErrorLog_##V(nvJitLinkHandle h, char* l) { return nvJitLinkGetErrorLog(h, l); } \
    nvJitLinkResult __nvJitLinkGetInfoLogSize_##V(nvJitLinkHandle h, size_t* s) { return nvJitLinkGetInfoLogSize(h, s); } \
    nvJitLinkResult __nvJitLinkGetInfoLog_##V(nvJitLinkHandle h, char* l) { return nvJitLinkGetInfoLog(h, l); }

A770_NVJL_VER_WRAPPERS(12_0)
A770_NVJL_VER_WRAPPERS(12_1)
A770_NVJL_VER_WRAPPERS(12_2)
A770_NVJL_VER_WRAPPERS(12_3)
A770_NVJL_VER_WRAPPERS(12_4)

#undef A770_NVJL_VER_WRAPPERS

} // extern "C"
