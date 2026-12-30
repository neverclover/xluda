#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

#include "cuda_a770/a770_core_abi.h"
#include "cuda_a770/a770_log.h"
#include "cuda_a770/compute_cap.h"
#include "igcl_telemetry.h"

/* =========================================================================
 * Clean-room NVML ABI definitions (Windows x64)
 * ========================================================================= */

extern "C" {

typedef struct nvmlDevice_st* nvmlDevice_t;

typedef int nvmlReturn_t;
enum {
    NVML_SUCCESS = 0,
    NVML_ERROR_UNINITIALIZED = 1,
    NVML_ERROR_INVALID_ARGUMENT = 2,
    NVML_ERROR_NOT_SUPPORTED = 3,
    NVML_ERROR_NO_PERMISSION = 4,
    NVML_ERROR_ALREADY_INITIALIZED = 5,
    NVML_ERROR_NOT_FOUND = 6,
    NVML_ERROR_INSUFFICIENT_SIZE = 7,
    NVML_ERROR_INSUFFICIENT_POWER = 8,
    NVML_ERROR_DRIVER_NOT_LOADED = 9,
    NVML_ERROR_TIMEOUT = 10,
    NVML_ERROR_IRQ_ISSUE = 11,
    NVML_ERROR_LIBRARY_NOT_FOUND = 12,
    NVML_ERROR_FUNCTION_NOT_FOUND = 13,
    NVML_ERROR_CORRUPTED_INFOROM = 14,
    NVML_ERROR_GPU_IS_LOST = 15,
    NVML_ERROR_RESET_REQUIRED = 16,
    NVML_ERROR_OPERATING_SYSTEM = 17,
    NVML_ERROR_LIB_RM_VERSION_MISMATCH = 18,
    NVML_ERROR_IN_USE = 19,
    NVML_ERROR_MEMORY = 20,
    NVML_ERROR_NO_DATA = 21,
    NVML_ERROR_VGPU_ECC_NOT_SUPPORTED = 22,
    NVML_ERROR_INSUFFICIENT_RESOURCES = 23,
    NVML_ERROR_FREQ_NOT_SUPPORTED = 24,
    NVML_ERROR_ARGUMENT_VERSION_MISMATCH = 25,
    NVML_ERROR_DEPRECATED = 26,
    NVML_ERROR_NOT_READY = 27,
    NVML_ERROR_GPU_NOT_FOUND = 28,
    NVML_ERROR_UNKNOWN = 999
};

#define NVML_DEVICE_PCI_BUS_ID_BUFFER_SIZE    32
#define NVML_DEVICE_PCI_BUS_ID_BUFFER_V2_SIZE 16
#define NVML_DEVICE_NAME_BUFFER_SIZE          64
#define NVML_DEVICE_NAME_V2_BUFFER_SIZE       96
#define NVML_DEVICE_UUID_BUFFER_SIZE          80
#define NVML_DEVICE_UUID_V2_BUFFER_SIZE       96
#define NVML_DEVICE_SERIAL_BUFFER_SIZE        30
#define NVML_DEVICE_PART_NUMBER_BUFFER_SIZE   80
#define NVML_DEVICE_VBIOS_VERSION_BUFFER_SIZE 32
#define NVML_DEVICE_INFOROM_VERSION_BUFFER_SIZE 16
#define NVML_SYSTEM_DRIVER_VERSION_BUFFER_SIZE  80
#define NVML_SYSTEM_NVML_VERSION_BUFFER_SIZE    80
#define NVML_PLATFORM_GUID_BUFFER_SIZE        16
#define NVML_PLATFORM_CHASSIS_SERIAL_SIZE     16

#define NVML_STRUCT_VERSION(data, ver) \
    ((unsigned int)(sizeof(data##_v##ver##_t) | ((unsigned int)(ver) << 24U)))

typedef struct nvmlMemory_st {
    unsigned long long total;
    unsigned long long free;
    unsigned long long used;
} nvmlMemory_t;
static_assert(sizeof(nvmlMemory_t) == 24, "nvmlMemory_t must be 24 bytes");

typedef struct nvmlMemory_v2_st {
    unsigned int version;
    unsigned long long total;
    unsigned long long reserved;
    unsigned long long free;
    unsigned long long used;
} nvmlMemory_v2_t;
static_assert(sizeof(nvmlMemory_v2_t) == 40, "nvmlMemory_v2_t must be 40 bytes");
#define nvmlMemory_v2 NVML_STRUCT_VERSION(nvmlMemory, 2)

/* Real NVIDIA NVML nvmlPciInfo_t ABI is 68 bytes (16 + 4*5 + 32). */
typedef struct nvmlPciInfo_st {
    char busIdLegacy[NVML_DEVICE_PCI_BUS_ID_BUFFER_V2_SIZE];
    unsigned int domain;
    unsigned int bus;
    unsigned int device;
    unsigned int pciDeviceId;
    unsigned int pciSubSystemId;
    char busId[NVML_DEVICE_PCI_BUS_ID_BUFFER_SIZE];
} nvmlPciInfo_t;
static_assert(sizeof(nvmlPciInfo_t) == 68, "nvmlPciInfo_t must be 68 bytes");

typedef struct nvmlUtilization_st {
    unsigned int gpu;
    unsigned int memory;
} nvmlUtilization_t;
static_assert(sizeof(nvmlUtilization_t) == 8, "nvmlUtilization_t must be 8 bytes");

typedef struct nvmlBAR1Memory_st {
    unsigned long long bar1Total;
    unsigned long long bar1Free;
    unsigned long long bar1Used;
} nvmlBAR1Memory_t;
static_assert(sizeof(nvmlBAR1Memory_t) == 24, "nvmlBAR1Memory_t must be 24 bytes");

typedef struct nvmlProcessInfo_v1_st {
    unsigned int pid;
    unsigned long long usedGpuMemory;
} nvmlProcessInfo_v1_t;
static_assert(sizeof(nvmlProcessInfo_v1_t) == 16, "nvmlProcessInfo_v1_t must be 16 bytes");

typedef struct nvmlProcessInfo_v2_st {
    unsigned int pid;
    unsigned long long usedGpuMemory;
    unsigned int gpuInstanceId;
    unsigned int computeInstanceId;
} nvmlProcessInfo_v2_t;
static_assert(sizeof(nvmlProcessInfo_v2_t) == 24, "nvmlProcessInfo_v2_t must be 24 bytes");
typedef nvmlProcessInfo_v2_t nvmlProcessInfo_t;

typedef struct nvmlDeviceAttributes_st {
    unsigned int multiprocessorCount;
    unsigned int sharedCopyEngineCount;
    unsigned int sharedDecoderCount;
    unsigned int sharedEncoderCount;
    unsigned int sharedJpegCount;
    unsigned int sharedOfaCount;
    unsigned int gpuInstanceSliceCount;
    unsigned int computeInstanceSliceCount;
    unsigned long long memorySizeMB;
} nvmlDeviceAttributes_t;
static_assert(sizeof(nvmlDeviceAttributes_t) == 40, "nvmlDeviceAttributes_t must be 40 bytes");

typedef struct nvmlPlatformInfo_v1_st {
    unsigned int version;
    unsigned char ibGuid[NVML_PLATFORM_GUID_BUFFER_SIZE];
    unsigned char chassisSerialNumber[NVML_PLATFORM_CHASSIS_SERIAL_SIZE];
    unsigned char slotNumber;
    unsigned char trayIndex;
    unsigned char hostId;
    unsigned char peerType;
    unsigned char moduleId;
} nvmlPlatformInfo_v1_t;

typedef struct nvmlPlatformInfo_v2_st {
    unsigned int version;
    unsigned char ibGuid[NVML_PLATFORM_GUID_BUFFER_SIZE];
    unsigned char rackGuid[NVML_PLATFORM_GUID_BUFFER_SIZE];
    unsigned char chassisPhysicalSlotNumber;
    unsigned char computeSlotIndex;
    unsigned char nodeIndex;
    unsigned char peerType;
    unsigned char moduleId;
} nvmlPlatformInfo_v2_t;

typedef int nvmlValueType_t;
enum {
    NVML_VALUE_TYPE_DOUBLE = 0,
    NVML_VALUE_TYPE_UNSIGNED_INT = 1,
    NVML_VALUE_TYPE_UNSIGNED_LONG = 2,
    NVML_VALUE_TYPE_UNSIGNED_LONG_LONG = 3,
    NVML_VALUE_TYPE_SIGNED_LONG_LONG = 4,
    NVML_VALUE_TYPE_SIGNED_INT = 5
};

typedef union nvmlValue_st {
    double dVal;
    unsigned int uiVal;
    unsigned long ulVal;
    unsigned long long ullVal;
    signed long long sllVal;
    int siVal;
} nvmlValue_t;

typedef struct nvmlFieldValue_st {
    unsigned int fieldId;
    unsigned int scopeId;
    long long timestamp;
    long long latencyUsec;
    nvmlValueType_t valueType;
    nvmlReturn_t nvmlReturn;
    nvmlValue_t value;
} nvmlFieldValue_t;

typedef struct nvmlSample_st {
    unsigned long long timeStamp;
    nvmlValue_t sampleValue;
} nvmlSample_t;

typedef int nvmlTemperatureSensors_t;
enum {
    NVML_TEMPERATURE_GPU = 0
};

typedef int nvmlTemperatureThresholds_t;
enum {
    NVML_TEMPERATURE_THRESHOLD_SHUTDOWN = 0,
    NVML_TEMPERATURE_THRESHOLD_SLOWDOWN = 1,
    NVML_TEMPERATURE_THRESHOLD_MEM_MAX = 2,
    NVML_TEMPERATURE_THRESHOLD_GPU_MAX = 3,
    NVML_TEMPERATURE_THRESHOLD_ACOUSTIC_MIN = 4,
    NVML_TEMPERATURE_THRESHOLD_ACOUSTIC_CURR = 5,
    NVML_TEMPERATURE_THRESHOLD_ACOUSTIC_MAX = 6
};

typedef int nvmlClockType_t;
enum {
    NVML_CLOCK_GRAPHICS = 0,
    NVML_CLOCK_SM = 1,
    NVML_CLOCK_MEM = 2,
    NVML_CLOCK_VIDEO = 3
};

typedef int nvmlClockId_t;
enum {
    NVML_CLOCK_ID_CURRENT = 0,
    NVML_CLOCK_ID_APP_CLOCK_TARGET = 1,
    NVML_CLOCK_ID_APP_CLOCK_DEFAULT = 2,
    NVML_CLOCK_ID_CUSTOMER_BOOST_MAX = 3
};

typedef int nvmlPstates_t;
enum {
    NVML_PSTATE_0 = 0,
    NVML_PSTATE_2 = 2,
    NVML_PSTATE_8 = 8,
    NVML_PSTATE_15 = 15,
    NVML_PSTATE_UNKNOWN = 32
};

typedef int nvmlEnableState_t;
enum {
    NVML_FEATURE_DISABLED = 0,
    NVML_FEATURE_ENABLED = 1
};

typedef int nvmlComputeMode_t;
enum {
    NVML_COMPUTEMODE_DEFAULT = 0,
    NVML_COMPUTEMODE_EXCLUSIVE_THREAD = 1,
    NVML_COMPUTEMODE_PROHIBITED = 2,
    NVML_COMPUTEMODE_EXCLUSIVE_PROCESS = 3
};

typedef int nvmlBrandType_t;
enum {
    NVML_BRAND_UNKNOWN = 0,
    NVML_BRAND_QUADRO = 1,
    NVML_BRAND_TESLA = 2,
    NVML_BRAND_GEFORCE = 4
};

typedef unsigned int nvmlDeviceArchitecture_t;
enum {
    NVML_DEVICE_ARCH_UNKNOWN = 0xFFFFFFFFu,
    NVML_DEVICE_ARCH_AMPERE = 7,
    NVML_DEVICE_ARCH_ADA = 9
};

typedef int nvmlPcieUtilCounter_t;
enum {
    NVML_PCIE_UTIL_TX_BYTES = 0,
    NVML_PCIE_UTIL_RX_BYTES = 1
};

typedef int nvmlMemoryErrorType_t;
typedef int nvmlEccCounterType_t;
typedef int nvmlInforomObject_t;
typedef int nvmlSamplingType_t;
enum {
    NVML_TOTAL_POWER_SAMPLES = 0,
    NVML_GPU_UTILIZATION_SAMPLES = 1,
    NVML_MEMORY_UTILIZATION_SAMPLES = 2,
    NVML_ENC_UTILIZATION_SAMPLES = 3,
    NVML_DEC_UTILIZATION_SAMPLES = 4,
    NVML_PROCESSOR_CLK_SAMPLES = 5,
    NVML_MEMORY_CLK_SAMPLES = 6
};

/* Common NVML FI field IDs */
#define NVML_FI_DEV_ECC_SBE_VOL_TOTAL 1
#define NVML_FI_DEV_ECC_DBE_VOL_TOTAL 2
#define NVML_FI_DEV_POWER_INSTANT     186
#define NVML_FI_DEV_TOTAL_ENERGY_CONSUMPTION 147
#define NVML_FI_DEV_GPU_TEMP          100
#define NVML_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_TOTAL 23
#define NVML_FI_DEV_RETIRED_PENDING   10
#define NVML_FI_DEV_MEM_TEMP          82
#define NVML_FI_DEV_CUDA_CORES        105

#define NVML_CUDA_DRIVER_VERSION_INT  12040 /* CUDA 12.4 */
#define NVML_DRIVER_VERSION_STR       "551.61"
#define NVML_VERSION_STR              "12.551.61"
#define NVML_DEFAULT_NAME             "Intel(R) Arc(TM) A770 Graphics"

#define NVML_DEFAULT_POWER_LIMIT_MW   225000u
#define NVML_MIN_POWER_LIMIT_MW       100000u
#define NVML_MAX_POWER_LIMIT_MW       252000u
#define NVML_DEFAULT_CORE_CLOCK_MHZ   2100u
#define NVML_MAX_CORE_CLOCK_MHZ       2400u
#define NVML_DEFAULT_MEM_CLOCK_MHZ    2187u
#define NVML_DEFAULT_VIDEO_CLOCK_MHZ  1600u
#define NVML_HANDLE_BASE              static_cast<uintptr_t>(0xA7700001u)

} /* extern "C" */

/* =========================================================================
 * Internal State & Helpers
 * ========================================================================= */

namespace {

std::mutex g_mutex;
int g_init_count = 0;
int g_device_count = 0;

struct EnergyTracker {
    LARGE_INTEGER freq{};
    LARGE_INTEGER last_qpc{};
    double accum_mj = 0.0;
    bool initialized = false;
};

std::vector<EnergyTracker> g_energy;

nvmlDevice_t make_handle(int index) {
    return reinterpret_cast<nvmlDevice_t>(NVML_HANDLE_BASE + static_cast<uintptr_t>(index));
}

bool decode_handle(nvmlDevice_t dev, int* out_index) {
    if (g_init_count <= 0) return false;
    uintptr_t v = reinterpret_cast<uintptr_t>(dev);
    if (v < NVML_HANDLE_BASE) return false;
    uintptr_t idx = v - NVML_HANDLE_BASE;
    if (idx >= static_cast<uintptr_t>(g_device_count)) return false;
    *out_index = static_cast<int>(idx);
    return true;
}

bool ensure_initialized_locked() {
    return g_init_count > 0;
}

void copy_str(char* dst, unsigned int dst_len, const char* src) {
    if (!dst || dst_len == 0) return;
    if (!src) {
        dst[0] = '\0';
        return;
    }
    size_t n = std::strlen(src);
    if (n >= dst_len) n = dst_len - 1;
    std::memcpy(dst, src, n);
    dst[n] = '\0';
}

bool get_device_info_checked(nvmlDevice_t dev, int* out_idx, a770_device_info_t* out_info) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!decode_handle(dev, out_idx)) return false;
    std::memset(out_info, 0, sizeof(*out_info));
    return a770_get_device_info(*out_idx, out_info) == 0;
}

nvmlReturn_t query_info_and_tel(nvmlDevice_t dev, int* out_idx, a770_device_info_t* out_info, a770_telemetry_t* out_tel, a770_igcl::TelemetrySnapshot* out_igcl = nullptr) {
    int idx = -1;
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        if (g_init_count <= 0) return NVML_ERROR_UNINITIALIZED;
        if (!decode_handle(dev, &idx)) return NVML_ERROR_INVALID_ARGUMENT;
    }
    if (out_idx) *out_idx = idx;

    a770_device_info_t local_info{};
    bool have_info = false;
    if (out_info || out_tel || out_igcl) {
        if (a770_get_device_info(idx, &local_info) == 0) {
            have_info = true;
            if (out_info) *out_info = local_info;
        } else if (out_info) {
            return NVML_ERROR_UNKNOWN;
        }
    }

    if (out_tel) {
        std::memset(out_tel, 0, sizeof(*out_tel));
        if (a770_get_telemetry(idx, out_tel) != 0) {
            size_t mem_free = 0, mem_total = 0;
            if (a770_get_mem_info(idx, &mem_free, &mem_total) == 0) {
                out_tel->mem_total = mem_total;
                out_tel->mem_free = mem_free;
                out_tel->mem_used = (mem_total >= mem_free) ? (mem_total - mem_free) : 0;
            }
        }
    }

    if (out_tel || out_igcl) {
        a770_igcl::TelemetrySnapshot snap = a770_igcl::TelemetryProvider::instance().query(
            have_info ? local_info.pci_bus : 0u,
            have_info ? local_info.pci_device : 0u,
            have_info ? local_info.pci_function : 0u);

        if (out_tel) {
            // Overlay live IGCL readings; fall back cleanly to Level Zero Sysman / PDH.
            if (snap.has_gpu_temp) {
                out_tel->temp_celsius = snap.gpu_temp_c;
            }
            if (snap.has_power_w) {
                out_tel->power_watts = snap.power_w;
            }
            if (snap.has_power_limit_w) {
                out_tel->power_limit_watts = snap.power_limit_w;
            }
            if (snap.has_gpu_clock_mhz) {
                out_tel->clock_core_mhz = snap.gpu_clock_mhz;
            }
            if (snap.has_mem_clock_mhz) {
                out_tel->clock_mem_mhz = snap.mem_clock_mhz;
            }
            if (snap.has_gpu_util_pct) {
                out_tel->gpu_util_pct = snap.gpu_util_pct;
            } else if (snap.has_pdh_gpu_util) {
                out_tel->gpu_util_pct = snap.pdh_gpu_util_pct;
            }
            if (snap.has_mem_bw_util_pct) {
                out_tel->mem_util_pct = snap.mem_bw_util_pct;
            }
            if (snap.has_pdh_mem_used && snap.pdh_mem_used_bytes > out_tel->mem_used) {
                unsigned long long total = out_tel->mem_total ? out_tel->mem_total : (have_info ? local_info.total_mem_bytes : 0ULL);
                if (total > 0) {
                    unsigned long long used = (snap.pdh_mem_used_bytes <= total) ? snap.pdh_mem_used_bytes : total;
                    out_tel->mem_total = total;
                    out_tel->mem_used = used;
                    out_tel->mem_free = total - used;
                    if (!snap.has_mem_bw_util_pct) {
                        out_tel->mem_util_pct = static_cast<unsigned int>((used * 100ULL) / total);
                    }
                }
            }
        }
        if (out_igcl) *out_igcl = snap;
    }
    return NVML_SUCCESS;
}

void resolve_device_name(const a770_device_info_t& info, char* out, unsigned int length) {
    char spoof[256] = {};
    DWORD n = GetEnvironmentVariableA("CUDA_A770_SPOOF_NAME", spoof, sizeof(spoof));
    if (n > 0 && n < sizeof(spoof)) {
        copy_str(out, length, spoof);
        return;
    }
    if (info.name[0] != '\0') {
        copy_str(out, length, info.name);
        return;
    }
    copy_str(out, length, NVML_DEFAULT_NAME);
}

void format_uuid(const uint8_t uuid[16], char* out, unsigned int length) {
    char buf[64];
    std::snprintf(
        buf, sizeof(buf),
        "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
        uuid[0], uuid[1], uuid[2], uuid[3],
        uuid[4], uuid[5],
        uuid[6], uuid[7],
        uuid[8], uuid[9],
        uuid[10], uuid[11], uuid[12], uuid[13], uuid[14], uuid[15]);
    copy_str(out, length, buf);
}

void fill_pci_info(const a770_device_info_t& info, nvmlPciInfo_t* pci) {
    std::memset(pci, 0, sizeof(*pci));
    pci->domain = info.pci_domain;
    pci->bus = info.pci_bus;
    pci->device = info.pci_device;
    pci->pciDeviceId = (info.device_id << 16) | (info.vendor_id & 0xFFFFu);
    pci->pciSubSystemId = 0;
    std::snprintf(
        pci->busIdLegacy, sizeof(pci->busIdLegacy),
        "%04X:%02X:%02X.%X",
        pci->domain & 0xFFFFu, pci->bus & 0xFFu, pci->device & 0xFFu, info.pci_function & 0x7u);
    std::snprintf(
        pci->busId, sizeof(pci->busId),
        "%08X:%02X:%02X.%X",
        pci->domain, pci->bus & 0xFFu, pci->device & 0xFFu, info.pci_function & 0x7u);
}

unsigned long long update_energy_mj(int idx, double power_watts) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (idx < 0 || idx >= static_cast<int>(g_energy.size())) return 0;
    EnergyTracker& et = g_energy[idx];
    LARGE_INTEGER now{};
    QueryPerformanceCounter(&now);
    if (!et.initialized) {
        QueryPerformanceFrequency(&et.freq);
        et.last_qpc = now;
        et.initialized = true;
        return static_cast<unsigned long long>(et.accum_mj);
    }
    if (et.freq.QuadPart > 0 && now.QuadPart > et.last_qpc.QuadPart) {
        double dt = static_cast<double>(now.QuadPart - et.last_qpc.QuadPart) / static_cast<double>(et.freq.QuadPart);
        double w = (power_watts > 0.0) ? power_watts : 0.0;
        et.accum_mj += w * dt * 1000.0;
        et.last_qpc = now;
    }
    return static_cast<unsigned long long>(et.accum_mj);
}

bool parse_pci_bus_id(const char* s, unsigned int* domain, unsigned int* bus, unsigned int* dev, unsigned int* func) {
    if (!s || !*s) return false;
    unsigned int d = 0, b = 0, dv = 0, f = 0;
    if (std::sscanf(s, "%x:%x:%x.%x", &d, &b, &dv, &f) == 4) {
        *domain = d; *bus = b; *dev = dv; *func = f;
        return true;
    }
    if (std::sscanf(s, "%x:%x.%x", &b, &dv, &f) == 3) {
        *domain = 0; *bus = b; *dev = dv; *func = f;
        return true;
    }
    return false;
}

unsigned int get_core_clock_mhz(const a770_device_info_t& info, const a770_telemetry_t& tel) {
    if (tel.clock_core_mhz > 0) return tel.clock_core_mhz;
    if (info.core_clock_mhz > 0) return info.core_clock_mhz;
    return NVML_DEFAULT_CORE_CLOCK_MHZ;
}

unsigned int get_max_core_clock_mhz(const a770_device_info_t& info, const a770_telemetry_t& tel) {
    unsigned int m = NVML_MAX_CORE_CLOCK_MHZ;
    if (info.core_clock_mhz > m) m = info.core_clock_mhz;
    if (tel.clock_core_mhz > m) m = tel.clock_core_mhz;
    return m;
}

unsigned int get_mem_clock_mhz(const a770_telemetry_t& tel) {
    return (tel.clock_mem_mhz > 0) ? tel.clock_mem_mhz : NVML_DEFAULT_MEM_CLOCK_MHZ;
}

unsigned int get_power_limit_mw(const a770_telemetry_t& tel) {
    if (tel.power_limit_watts > 0.0) {
        return static_cast<unsigned int>(tel.power_limit_watts * 1000.0 + 0.5);
    }
    return NVML_DEFAULT_POWER_LIMIT_MW;
}

long long unix_timestamp_usec() {
    FILETIME ft{};
    GetSystemTimeAsFileTime(&ft);
    ULARGE_INTEGER u{};
    u.LowPart = ft.dwLowDateTime;
    u.HighPart = ft.dwHighDateTime;
    const unsigned long long EPOCH_DIFF = 116444736000000000ULL;
    if (u.QuadPart < EPOCH_DIFF) return 0;
    return static_cast<long long>((u.QuadPart - EPOCH_DIFF) / 10ULL);
}

nvmlReturn_t fill_running_processes_v1(nvmlDevice_t dev, unsigned int* infoCount, nvmlProcessInfo_v1_t* infos) {
    if (!infoCount) return NVML_ERROR_INVALID_ARGUMENT;
    int idx = -1;
    a770_telemetry_t tel{};
    nvmlReturn_t rc = query_info_and_tel(dev, &idx, nullptr, &tel);
    if (rc != NVML_SUCCESS) return rc;
    if (*infoCount < 1 || !infos) {
        *infoCount = 0;
        return NVML_SUCCESS;
    }
    *infoCount = 0;
    return NVML_SUCCESS;
}

nvmlReturn_t fill_running_processes_v2(nvmlDevice_t dev, unsigned int* infoCount, nvmlProcessInfo_v2_t* infos) {
    (void)infos;
    if (!infoCount) return NVML_ERROR_INVALID_ARGUMENT;
    int idx = -1;
    nvmlReturn_t rc = query_info_and_tel(dev, &idx, nullptr, nullptr);
    if (rc != NVML_SUCCESS) return rc;
    *infoCount = 0;
    return NVML_SUCCESS;
}

} /* anonymous namespace */

/* =========================================================================
 * Exported NVML API Implementation (81 functions, exported via nvml.def)
 * ========================================================================= */

extern "C" {

nvmlReturn_t nvmlInit_v2(void) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_init_count > 0) {
        ++g_init_count;
        return NVML_SUCCESS;
    }
    int rc = a770_init();
    if (rc < 0) {
        A770_WARN("nvmlInit_v2: a770_init failed (%d)", rc);
        return NVML_ERROR_DRIVER_NOT_LOADED;
    }
    int count = a770_device_count();
    if (count < 0) count = 0;
    g_device_count = count;
    g_energy.assign(static_cast<size_t>(count), EnergyTracker{});
    g_init_count = 1;
    A770_TRACE("nvmlInit_v2: initialized (%d device(s))", g_device_count);
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlInit(void) {
    return nvmlInit_v2();
}

nvmlReturn_t nvmlInitWithFlags(unsigned int flags) {
    (void)flags;
    return nvmlInit_v2();
}

nvmlReturn_t nvmlShutdown(void) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_init_count <= 0) {
        return NVML_SUCCESS;
    }
    --g_init_count;
    if (g_init_count == 0) {
        a770_igcl::TelemetryProvider::instance().shutdown();
    }
    return NVML_SUCCESS;
}

const char* nvmlErrorString(nvmlReturn_t result) {
    switch (result) {
        case NVML_SUCCESS: return "Success";
        case NVML_ERROR_UNINITIALIZED: return "Uninitialized";
        case NVML_ERROR_INVALID_ARGUMENT: return "Invalid Argument";
        case NVML_ERROR_NOT_SUPPORTED: return "Not Supported";
        case NVML_ERROR_NO_PERMISSION: return "Insufficient Permissions";
        case NVML_ERROR_ALREADY_INITIALIZED: return "Already Initialized";
        case NVML_ERROR_NOT_FOUND: return "Not Found";
        case NVML_ERROR_INSUFFICIENT_SIZE: return "Insufficient Size";
        case NVML_ERROR_INSUFFICIENT_POWER: return "Insufficient Power";
        case NVML_ERROR_DRIVER_NOT_LOADED: return "Driver Not Loaded";
        case NVML_ERROR_TIMEOUT: return "Timeout";
        case NVML_ERROR_IRQ_ISSUE: return "Interrupt Request Issue";
        case NVML_ERROR_LIBRARY_NOT_FOUND: return "Library Not Found";
        case NVML_ERROR_FUNCTION_NOT_FOUND: return "Function Not Found";
        case NVML_ERROR_CORRUPTED_INFOROM: return "Corrupted infoROM";
        case NVML_ERROR_GPU_IS_LOST: return "GPU is lost";
        case NVML_ERROR_RESET_REQUIRED: return "GPU requires reset";
        case NVML_ERROR_OPERATING_SYSTEM: return "Operating System";
        case NVML_ERROR_LIB_RM_VERSION_MISMATCH: return "Library version mismatch";
        case NVML_ERROR_IN_USE: return "In Use";
        case NVML_ERROR_MEMORY: return "Insufficient Memory";
        case NVML_ERROR_NO_DATA: return "No Data";
        case NVML_ERROR_VGPU_ECC_NOT_SUPPORTED: return "vGPU ECC Not Supported";
        case NVML_ERROR_INSUFFICIENT_RESOURCES: return "Insufficient Resources";
        case NVML_ERROR_FREQ_NOT_SUPPORTED: return "Frequency Not Supported";
        case NVML_ERROR_ARGUMENT_VERSION_MISMATCH: return "Argument Version Mismatch";
        case NVML_ERROR_DEPRECATED: return "Deprecated";
        case NVML_ERROR_NOT_READY: return "Not Ready";
        case NVML_ERROR_GPU_NOT_FOUND: return "GPU Not Found";
        default: return "Unknown Error";
    }
}

nvmlReturn_t nvmlSystemGetDriverVersion(char* version, unsigned int length) {
    if (!version || length == 0) return NVML_ERROR_INVALID_ARGUMENT;
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!ensure_initialized_locked()) return NVML_ERROR_UNINITIALIZED;
    copy_str(version, length, NVML_DRIVER_VERSION_STR);
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlSystemGetCudaDriverVersion(int* cudaDriverVersion) {
    if (!cudaDriverVersion) return NVML_ERROR_INVALID_ARGUMENT;
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!ensure_initialized_locked()) return NVML_ERROR_UNINITIALIZED;
    *cudaDriverVersion = NVML_CUDA_DRIVER_VERSION_INT;
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlSystemGetCudaDriverVersion_v2(int* cudaDriverVersion) {
    return nvmlSystemGetCudaDriverVersion(cudaDriverVersion);
}

nvmlReturn_t nvmlSystemGetNVMLVersion(char* version, unsigned int length) {
    if (!version || length == 0) return NVML_ERROR_INVALID_ARGUMENT;
    copy_str(version, length, NVML_VERSION_STR);
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlSystemGetProcessName(unsigned int pid, char* name, unsigned int length) {
    if (!name || length == 0) return NVML_ERROR_INVALID_ARGUMENT;
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!ensure_initialized_locked()) return NVML_ERROR_UNINITIALIZED;
    HANDLE hProc = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, static_cast<DWORD>(pid));
    if (!hProc) return NVML_ERROR_NOT_FOUND;
    char full[MAX_PATH] = {};
    DWORD sz = MAX_PATH;
    BOOL ok = QueryFullProcessImageNameA(hProc, 0, full, &sz);
    CloseHandle(hProc);
    if (!ok) return NVML_ERROR_UNKNOWN;
    copy_str(name, length, full);
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetCount_v2(unsigned int* deviceCount) {
    if (!deviceCount) return NVML_ERROR_INVALID_ARGUMENT;
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!ensure_initialized_locked()) return NVML_ERROR_UNINITIALIZED;
    *deviceCount = static_cast<unsigned int>(g_device_count);
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetCount(unsigned int* deviceCount) {
    return nvmlDeviceGetCount_v2(deviceCount);
}

nvmlReturn_t nvmlDeviceGetHandleByIndex_v2(unsigned int index, nvmlDevice_t* device) {
    if (!device) return NVML_ERROR_INVALID_ARGUMENT;
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!ensure_initialized_locked()) return NVML_ERROR_UNINITIALIZED;
    if (index >= static_cast<unsigned int>(g_device_count)) return NVML_ERROR_INVALID_ARGUMENT;
    *device = make_handle(static_cast<int>(index));
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetHandleByIndex(unsigned int index, nvmlDevice_t* device) {
    return nvmlDeviceGetHandleByIndex_v2(index, device);
}

nvmlReturn_t nvmlDeviceGetHandleByPciBusId_v2(const char* pciBusId, nvmlDevice_t* device) {
    if (!pciBusId || !device) return NVML_ERROR_INVALID_ARGUMENT;
    int count = 0;
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        if (!ensure_initialized_locked()) return NVML_ERROR_UNINITIALIZED;
        count = g_device_count;
    }
    unsigned int req_d = 0, req_b = 0, req_dv = 0, req_f = 0;
    if (!parse_pci_bus_id(pciBusId, &req_d, &req_b, &req_dv, &req_f)) {
        return NVML_ERROR_INVALID_ARGUMENT;
    }
    for (int i = 0; i < count; ++i) {
        a770_device_info_t info{};
        if (a770_get_device_info(i, &info) == 0) {
            if (info.pci_domain == req_d && info.pci_bus == req_b &&
                info.pci_device == req_dv && info.pci_function == req_f) {
                *device = make_handle(i);
                return NVML_SUCCESS;
            }
        }
    }
    return NVML_ERROR_NOT_FOUND;
}

nvmlReturn_t nvmlDeviceGetHandleByPciBusId(const char* pciBusId, nvmlDevice_t* device) {
    return nvmlDeviceGetHandleByPciBusId_v2(pciBusId, device);
}

nvmlReturn_t nvmlDeviceGetHandleByUUID(const char* uuid, nvmlDevice_t* device) {
    if (!uuid || !device) return NVML_ERROR_INVALID_ARGUMENT;
    int count = 0;
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        if (!ensure_initialized_locked()) return NVML_ERROR_UNINITIALIZED;
        count = g_device_count;
    }
    for (int i = 0; i < count; ++i) {
        a770_device_info_t info{};
        if (a770_get_device_info(i, &info) == 0) {
            char formatted[96];
            format_uuid(info.uuid, formatted, sizeof(formatted));
            if (_stricmp(formatted, uuid) == 0) {
                *device = make_handle(i);
                return NVML_SUCCESS;
            }
        }
    }
    return NVML_ERROR_NOT_FOUND;
}

nvmlReturn_t nvmlDeviceGetName(nvmlDevice_t device, char* name, unsigned int length) {
    if (!name || length == 0) return NVML_ERROR_INVALID_ARGUMENT;
    a770_device_info_t info{};
    nvmlReturn_t rc = query_info_and_tel(device, nullptr, &info, nullptr);
    if (rc != NVML_SUCCESS) return rc;
    resolve_device_name(info, name, length);
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetUUID(nvmlDevice_t device, char* uuid, unsigned int length) {
    if (!uuid || length == 0) return NVML_ERROR_INVALID_ARGUMENT;
    a770_device_info_t info{};
    nvmlReturn_t rc = query_info_and_tel(device, nullptr, &info, nullptr);
    if (rc != NVML_SUCCESS) return rc;
    format_uuid(info.uuid, uuid, length);
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetSerial(nvmlDevice_t device, char* serial, unsigned int length) {
    if (!serial || length == 0) return NVML_ERROR_INVALID_ARGUMENT;
    a770_device_info_t info{};
    nvmlReturn_t rc = query_info_and_tel(device, nullptr, &info, nullptr);
    if (rc != NVML_SUCCESS) return rc;
    char buf[32];
    std::snprintf(buf, sizeof(buf), "A770%02X%02X%02X%02X%02X%02X",
                  info.uuid[0], info.uuid[1], info.uuid[2],
                  info.uuid[3], info.uuid[4], info.uuid[5]);
    copy_str(serial, length, buf);
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetBoardPartNumber(nvmlDevice_t device, char* partNumber, unsigned int length) {
    if (!partNumber || length == 0) return NVML_ERROR_INVALID_ARGUMENT;
    a770_device_info_t info{};
    nvmlReturn_t rc = query_info_and_tel(device, nullptr, &info, nullptr);
    if (rc != NVML_SUCCESS) return rc;
    copy_str(partNumber, length, "21P01J00BA");
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetBrand(nvmlDevice_t device, nvmlBrandType_t* type) {
    if (!type) return NVML_ERROR_INVALID_ARGUMENT;
    a770_device_info_t info{};
    nvmlReturn_t rc = query_info_and_tel(device, nullptr, &info, nullptr);
    if (rc != NVML_SUCCESS) return rc;
    *type = NVML_BRAND_GEFORCE;
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetArchitecture(nvmlDevice_t device, nvmlDeviceArchitecture_t* arch) {
    if (!arch) return NVML_ERROR_INVALID_ARGUMENT;
    a770_device_info_t info{};
    nvmlReturn_t rc = query_info_and_tel(device, nullptr, &info, nullptr);
    if (rc != NVML_SUCCESS) return rc;
    *arch = NVML_DEVICE_ARCH_AMPERE;
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetIndex(nvmlDevice_t device, unsigned int* index) {
    if (!index) return NVML_ERROR_INVALID_ARGUMENT;
    int idx = -1;
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!ensure_initialized_locked()) return NVML_ERROR_UNINITIALIZED;
    if (!decode_handle(device, &idx)) return NVML_ERROR_INVALID_ARGUMENT;
    *index = static_cast<unsigned int>(idx);
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetMinorNumber(nvmlDevice_t device, unsigned int* minorNumber) {
    return nvmlDeviceGetIndex(device, minorNumber);
}

nvmlReturn_t nvmlDeviceGetPciInfo_v3(nvmlDevice_t device, nvmlPciInfo_t* pci) {
    if (!pci) return NVML_ERROR_INVALID_ARGUMENT;
    a770_device_info_t info{};
    nvmlReturn_t rc = query_info_and_tel(device, nullptr, &info, nullptr);
    if (rc != NVML_SUCCESS) return rc;
    fill_pci_info(info, pci);
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetPciInfo_v2(nvmlDevice_t device, nvmlPciInfo_t* pci) {
    return nvmlDeviceGetPciInfo_v3(device, pci);
}

nvmlReturn_t nvmlDeviceGetPciInfo(nvmlDevice_t device, nvmlPciInfo_t* pci) {
    return nvmlDeviceGetPciInfo_v3(device, pci);
}

nvmlReturn_t nvmlDeviceGetMemoryInfo(nvmlDevice_t device, nvmlMemory_t* memory) {
    if (!memory) return NVML_ERROR_INVALID_ARGUMENT;
    a770_device_info_t info{};
    a770_telemetry_t tel{};
    nvmlReturn_t rc = query_info_and_tel(device, nullptr, &info, &tel);
    if (rc != NVML_SUCCESS) return rc;
    unsigned long long total = tel.mem_total ? tel.mem_total : info.total_mem_bytes;
    unsigned long long used = tel.mem_used;
    unsigned long long free_b = tel.mem_free;
    if (total > 0 && used == 0 && free_b == 0) {
        free_b = total;
    } else if (total > 0 && free_b + used != total) {
        if (used <= total) free_b = total - used;
        else if (free_b <= total) used = total - free_b;
    }
    memory->total = total;
    memory->free = free_b;
    memory->used = used;
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetMemoryInfo_v2(nvmlDevice_t device, nvmlMemory_v2_t* memory) {
    if (!memory) return NVML_ERROR_INVALID_ARGUMENT;
    if (memory->version != nvmlMemory_v2 && memory->version != 0) {
        return NVML_ERROR_ARGUMENT_VERSION_MISMATCH;
    }
    nvmlMemory_t v1{};
    nvmlReturn_t rc = nvmlDeviceGetMemoryInfo(device, &v1);
    if (rc != NVML_SUCCESS) return rc;
    memory->version = nvmlMemory_v2;
    memory->total = v1.total;
    memory->reserved = 0;
    memory->free = v1.free;
    memory->used = v1.used;
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetTemperature(nvmlDevice_t device, nvmlTemperatureSensors_t sensorType, unsigned int* temp) {
    if (!temp) return NVML_ERROR_INVALID_ARGUMENT;
    if (sensorType != NVML_TEMPERATURE_GPU) return NVML_ERROR_NOT_SUPPORTED;
    a770_telemetry_t tel{};
    nvmlReturn_t rc = query_info_and_tel(device, nullptr, nullptr, &tel);
    if (rc != NVML_SUCCESS) return rc;
    if (tel.temp_celsius > 0.0) {
        *temp = static_cast<unsigned int>(tel.temp_celsius + 0.5);
    } else {
        *temp = 0;
    }
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetTemperatureThreshold(nvmlDevice_t device, nvmlTemperatureThresholds_t thresholdType, unsigned int* temp) {
    if (!temp) return NVML_ERROR_INVALID_ARGUMENT;
    int idx = -1;
    a770_igcl::TelemetrySnapshot ig{};
    nvmlReturn_t rc = query_info_and_tel(device, &idx, nullptr, nullptr, &ig);
    if (rc != NVML_SUCCESS) return rc;
    unsigned int gpu_max = (ig.has_temp_limit_c && ig.temp_limit_c > 0.0)
        ? static_cast<unsigned int>(ig.temp_limit_c + 0.5)
        : 90u;
    switch (thresholdType) {
        case NVML_TEMPERATURE_THRESHOLD_SHUTDOWN: *temp = 105; break;
        case NVML_TEMPERATURE_THRESHOLD_SLOWDOWN: *temp = 95; break;
        case NVML_TEMPERATURE_THRESHOLD_MEM_MAX:  *temp = 95; break;
        case NVML_TEMPERATURE_THRESHOLD_GPU_MAX:  *temp = gpu_max; break;
        case NVML_TEMPERATURE_THRESHOLD_ACOUSTIC_MIN: *temp = 50; break;
        case NVML_TEMPERATURE_THRESHOLD_ACOUSTIC_CURR: *temp = 80; break;
        case NVML_TEMPERATURE_THRESHOLD_ACOUSTIC_MAX: *temp = gpu_max; break;
        default: return NVML_ERROR_NOT_SUPPORTED;
    }
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetPowerUsage(nvmlDevice_t device, unsigned int* power) {
    if (!power) return NVML_ERROR_INVALID_ARGUMENT;
    a770_telemetry_t tel{};
    nvmlReturn_t rc = query_info_and_tel(device, nullptr, nullptr, &tel);
    if (rc != NVML_SUCCESS) return rc;
    *power = (tel.power_watts > 0.0) ? static_cast<unsigned int>(tel.power_watts * 1000.0 + 0.5) : 0u;
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetPowerManagementLimit(nvmlDevice_t device, unsigned int* limit) {
    if (!limit) return NVML_ERROR_INVALID_ARGUMENT;
    a770_telemetry_t tel{};
    nvmlReturn_t rc = query_info_and_tel(device, nullptr, nullptr, &tel);
    if (rc != NVML_SUCCESS) return rc;
    *limit = get_power_limit_mw(tel);
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetPowerManagementDefaultLimit(nvmlDevice_t device, unsigned int* defaultLimit) {
    return nvmlDeviceGetPowerManagementLimit(device, defaultLimit);
}

nvmlReturn_t nvmlDeviceGetPowerManagementLimitConstraints(nvmlDevice_t device, unsigned int* minLimit, unsigned int* maxLimit) {
    if (!minLimit || !maxLimit) return NVML_ERROR_INVALID_ARGUMENT;
    a770_telemetry_t tel{};
    nvmlReturn_t rc = query_info_and_tel(device, nullptr, nullptr, &tel);
    if (rc != NVML_SUCCESS) return rc;
    unsigned int lim = get_power_limit_mw(tel);
    *minLimit = NVML_MIN_POWER_LIMIT_MW;
    *maxLimit = (lim > NVML_MAX_POWER_LIMIT_MW) ? lim : NVML_MAX_POWER_LIMIT_MW;
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetEnforcedPowerLimit(nvmlDevice_t device, unsigned int* limit) {
    return nvmlDeviceGetPowerManagementLimit(device, limit);
}

nvmlReturn_t nvmlDeviceGetTotalEnergyConsumption(nvmlDevice_t device, unsigned long long* energy) {
    if (!energy) return NVML_ERROR_INVALID_ARGUMENT;
    int idx = -1;
    a770_telemetry_t tel{};
    a770_igcl::TelemetrySnapshot ig{};
    nvmlReturn_t rc = query_info_and_tel(device, &idx, nullptr, &tel, &ig);
    if (rc != NVML_SUCCESS) return rc;
    if (ig.has_energy_j && ig.energy_j > 0.0) {
        *energy = static_cast<unsigned long long>(ig.energy_j * 1000.0);
    } else {
        *energy = update_energy_mj(idx, tel.power_watts);
    }
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetUtilizationRates(nvmlDevice_t device, nvmlUtilization_t* utilization) {
    if (!utilization) return NVML_ERROR_INVALID_ARGUMENT;
    a770_telemetry_t tel{};
    nvmlReturn_t rc = query_info_and_tel(device, nullptr, nullptr, &tel);
    if (rc != NVML_SUCCESS) return rc;
    utilization->gpu = (tel.gpu_util_pct <= 100u) ? tel.gpu_util_pct : 100u;
    utilization->memory = (tel.mem_util_pct <= 100u) ? tel.mem_util_pct : 100u;
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetClockInfo(nvmlDevice_t device, nvmlClockType_t type, unsigned int* clock) {
    if (!clock) return NVML_ERROR_INVALID_ARGUMENT;
    a770_device_info_t info{};
    a770_telemetry_t tel{};
    nvmlReturn_t rc = query_info_and_tel(device, nullptr, &info, &tel);
    if (rc != NVML_SUCCESS) return rc;
    switch (type) {
        case NVML_CLOCK_GRAPHICS:
        case NVML_CLOCK_SM:
            *clock = get_core_clock_mhz(info, tel);
            return NVML_SUCCESS;
        case NVML_CLOCK_MEM:
            *clock = get_mem_clock_mhz(tel);
            return NVML_SUCCESS;
        case NVML_CLOCK_VIDEO:
            *clock = NVML_DEFAULT_VIDEO_CLOCK_MHZ;
            return NVML_SUCCESS;
        default:
            return NVML_ERROR_INVALID_ARGUMENT;
    }
}

nvmlReturn_t nvmlDeviceGetMaxClockInfo(nvmlDevice_t device, nvmlClockType_t type, unsigned int* clock) {
    if (!clock) return NVML_ERROR_INVALID_ARGUMENT;
    a770_device_info_t info{};
    a770_telemetry_t tel{};
    nvmlReturn_t rc = query_info_and_tel(device, nullptr, &info, &tel);
    if (rc != NVML_SUCCESS) return rc;
    switch (type) {
        case NVML_CLOCK_GRAPHICS:
        case NVML_CLOCK_SM:
            *clock = get_max_core_clock_mhz(info, tel);
            return NVML_SUCCESS;
        case NVML_CLOCK_MEM: {
            unsigned int m = get_mem_clock_mhz(tel);
            *clock = (m > NVML_DEFAULT_MEM_CLOCK_MHZ) ? m : NVML_DEFAULT_MEM_CLOCK_MHZ;
            return NVML_SUCCESS;
        }
        case NVML_CLOCK_VIDEO:
            *clock = NVML_DEFAULT_VIDEO_CLOCK_MHZ;
            return NVML_SUCCESS;
        default:
            return NVML_ERROR_INVALID_ARGUMENT;
    }
}

nvmlReturn_t nvmlDeviceGetApplicationsClock(nvmlDevice_t device, nvmlClockType_t clockType, unsigned int* clockMHz) {
    return nvmlDeviceGetMaxClockInfo(device, clockType, clockMHz);
}

nvmlReturn_t nvmlDeviceGetClock(nvmlDevice_t device, nvmlClockType_t clockType, nvmlClockId_t clockId, unsigned int* clockMHz) {
    if (clockId == NVML_CLOCK_ID_CURRENT) {
        return nvmlDeviceGetClockInfo(device, clockType, clockMHz);
    }
    return nvmlDeviceGetMaxClockInfo(device, clockType, clockMHz);
}

nvmlReturn_t nvmlDeviceGetPerformanceState(nvmlDevice_t device, nvmlPstates_t* pState) {
    if (!pState) return NVML_ERROR_INVALID_ARGUMENT;
    a770_telemetry_t tel{};
    nvmlReturn_t rc = query_info_and_tel(device, nullptr, nullptr, &tel);
    if (rc != NVML_SUCCESS) return rc;
    if (tel.gpu_util_pct >= 25u || tel.clock_core_mhz >= 1500u) {
        *pState = NVML_PSTATE_0;
    } else if (tel.gpu_util_pct > 5u) {
        *pState = NVML_PSTATE_2;
    } else {
        *pState = NVML_PSTATE_8;
    }
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetPowerState(nvmlDevice_t device, nvmlPstates_t* pState) {
    return nvmlDeviceGetPerformanceState(device, pState);
}

nvmlReturn_t nvmlDeviceGetFanSpeed(nvmlDevice_t device, unsigned int* speed) {
    if (!speed) return NVML_ERROR_INVALID_ARGUMENT;
    a770_telemetry_t tel{};
    a770_igcl::TelemetrySnapshot ig{};
    nvmlReturn_t rc = query_info_and_tel(device, nullptr, nullptr, &tel, &ig);
    if (rc != NVML_SUCCESS) return rc;
    if (ig.has_fan_pct) {
        *speed = (ig.fan_pct <= 100u) ? ig.fan_pct : 100u;
    } else if (tel.temp_celsius <= 40.0) {
        *speed = 0;
    } else if (tel.temp_celsius >= 85.0) {
        *speed = 100;
    } else {
        *speed = static_cast<unsigned int>((tel.temp_celsius - 40.0) * (100.0 / 45.0) + 0.5);
    }
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetFanSpeed_v2(nvmlDevice_t device, unsigned int fan, unsigned int* speed) {
    if (fan > 1) return NVML_ERROR_INVALID_ARGUMENT;
    return nvmlDeviceGetFanSpeed(device, speed);
}

nvmlReturn_t nvmlDeviceGetNumGpuCores(nvmlDevice_t device, unsigned int* numCores) {
    if (!numCores) return NVML_ERROR_INVALID_ARGUMENT;
    a770_device_info_t info{};
    nvmlReturn_t rc = query_info_and_tel(device, nullptr, &info, nullptr);
    if (rc != NVML_SUCCESS) return rc;
    if (info.total_eus > 0) {
        *numCores = info.total_eus * 8u; /* 512 EUs -> 4096 FP32 lanes on A770 */
    } else if (info.xe_cores > 0) {
        *numCores = info.xe_cores * 128u; /* 32 Xe-cores -> 4096 */
    } else {
        *numCores = 4096u;
    }
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetCudaComputeCapability(nvmlDevice_t device, int* major, int* minor) {
    if (!major || !minor) return NVML_ERROR_INVALID_ARGUMENT;
    int idx = -1;
    nvmlReturn_t rc = query_info_and_tel(device, &idx, nullptr, nullptr);
    if (rc != NVML_SUCCESS) return rc;
    const auto cc = a770::effective_compute_cap();
    *major = cc.first;
    *minor = cc.second;
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetPersistenceMode(nvmlDevice_t device, nvmlEnableState_t* mode) {
    if (!mode) return NVML_ERROR_INVALID_ARGUMENT;
    int idx = -1;
    nvmlReturn_t rc = query_info_and_tel(device, &idx, nullptr, nullptr);
    if (rc != NVML_SUCCESS) return rc;
    *mode = NVML_FEATURE_DISABLED;
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetComputeMode(nvmlDevice_t device, nvmlComputeMode_t* mode) {
    if (!mode) return NVML_ERROR_INVALID_ARGUMENT;
    int idx = -1;
    nvmlReturn_t rc = query_info_and_tel(device, &idx, nullptr, nullptr);
    if (rc != NVML_SUCCESS) return rc;
    *mode = NVML_COMPUTEMODE_DEFAULT;
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetEccMode(nvmlDevice_t device, nvmlEnableState_t* current, nvmlEnableState_t* pending) {
    if (!current || !pending) return NVML_ERROR_INVALID_ARGUMENT;
    int idx = -1;
    nvmlReturn_t rc = query_info_and_tel(device, &idx, nullptr, nullptr);
    if (rc != NVML_SUCCESS) return rc;
    *current = NVML_FEATURE_DISABLED;
    *pending = NVML_FEATURE_DISABLED;
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetDisplayMode(nvmlDevice_t device, nvmlEnableState_t* display) {
    if (!display) return NVML_ERROR_INVALID_ARGUMENT;
    int idx = -1;
    nvmlReturn_t rc = query_info_and_tel(device, &idx, nullptr, nullptr);
    if (rc != NVML_SUCCESS) return rc;
    *display = NVML_FEATURE_ENABLED;
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetDisplayActive(nvmlDevice_t device, nvmlEnableState_t* isActive) {
    if (!isActive) return NVML_ERROR_INVALID_ARGUMENT;
    int idx = -1;
    nvmlReturn_t rc = query_info_and_tel(device, &idx, nullptr, nullptr);
    if (rc != NVML_SUCCESS) return rc;
    *isActive = NVML_FEATURE_ENABLED;
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetComputeRunningProcesses(nvmlDevice_t device, unsigned int* infoCount, nvmlProcessInfo_v1_t* infos) {
    return fill_running_processes_v1(device, infoCount, infos);
}

nvmlReturn_t nvmlDeviceGetComputeRunningProcesses_v2(nvmlDevice_t device, unsigned int* infoCount, nvmlProcessInfo_v2_t* infos) {
    return fill_running_processes_v2(device, infoCount, infos);
}

nvmlReturn_t nvmlDeviceGetComputeRunningProcesses_v3(nvmlDevice_t device, unsigned int* infoCount, nvmlProcessInfo_t* infos) {
    return fill_running_processes_v2(device, infoCount, infos);
}

nvmlReturn_t nvmlDeviceGetGraphicsRunningProcesses(nvmlDevice_t device, unsigned int* infoCount, nvmlProcessInfo_v1_t* infos) {
    return fill_running_processes_v1(device, infoCount, infos);
}

nvmlReturn_t nvmlDeviceGetGraphicsRunningProcesses_v2(nvmlDevice_t device, unsigned int* infoCount, nvmlProcessInfo_v2_t* infos) {
    return fill_running_processes_v2(device, infoCount, infos);
}

nvmlReturn_t nvmlDeviceGetGraphicsRunningProcesses_v3(nvmlDevice_t device, unsigned int* infoCount, nvmlProcessInfo_t* infos) {
    return fill_running_processes_v2(device, infoCount, infos);
}

nvmlReturn_t nvmlDeviceGetCurrPcieLinkGeneration(nvmlDevice_t device, unsigned int* currLinkGen) {
    if (!currLinkGen) return NVML_ERROR_INVALID_ARGUMENT;
    int idx = -1;
    nvmlReturn_t rc = query_info_and_tel(device, &idx, nullptr, nullptr);
    if (rc != NVML_SUCCESS) return rc;
    *currLinkGen = 4; /* Arc A770: PCIe Gen4 */
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetCurrPcieLinkWidth(nvmlDevice_t device, unsigned int* currLinkWidth) {
    if (!currLinkWidth) return NVML_ERROR_INVALID_ARGUMENT;
    int idx = -1;
    nvmlReturn_t rc = query_info_and_tel(device, &idx, nullptr, nullptr);
    if (rc != NVML_SUCCESS) return rc;
    *currLinkWidth = 16; /* Arc A770: x16 */
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetMaxPcieLinkGeneration(nvmlDevice_t device, unsigned int* maxLinkGen) {
    return nvmlDeviceGetCurrPcieLinkGeneration(device, maxLinkGen);
}

nvmlReturn_t nvmlDeviceGetMaxPcieLinkWidth(nvmlDevice_t device, unsigned int* maxLinkWidth) {
    return nvmlDeviceGetCurrPcieLinkWidth(device, maxLinkWidth);
}

nvmlReturn_t nvmlDeviceGetPcieThroughput(nvmlDevice_t device, nvmlPcieUtilCounter_t counter, unsigned int* value) {
    if (!value) return NVML_ERROR_INVALID_ARGUMENT;
    if (counter != NVML_PCIE_UTIL_TX_BYTES && counter != NVML_PCIE_UTIL_RX_BYTES) {
        return NVML_ERROR_INVALID_ARGUMENT;
    }
    int idx = -1;
    nvmlReturn_t rc = query_info_and_tel(device, &idx, nullptr, nullptr);
    if (rc != NVML_SUCCESS) return rc;
    *value = 0; /* KB/s */
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetEncoderUtilization(nvmlDevice_t device, unsigned int* utilization, unsigned int* samplingPeriodUs) {
    if (!utilization || !samplingPeriodUs) return NVML_ERROR_INVALID_ARGUMENT;
    int idx = -1;
    nvmlReturn_t rc = query_info_and_tel(device, &idx, nullptr, nullptr);
    if (rc != NVML_SUCCESS) return rc;
    *utilization = 0;
    *samplingPeriodUs = 100000;
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetDecoderUtilization(nvmlDevice_t device, unsigned int* utilization, unsigned int* samplingPeriodUs) {
    if (!utilization || !samplingPeriodUs) return NVML_ERROR_INVALID_ARGUMENT;
    int idx = -1;
    nvmlReturn_t rc = query_info_and_tel(device, &idx, nullptr, nullptr);
    if (rc != NVML_SUCCESS) return rc;
    *utilization = 0;
    *samplingPeriodUs = 100000;
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetMemoryBusWidth(nvmlDevice_t device, unsigned int* busWidth) {
    if (!busWidth) return NVML_ERROR_INVALID_ARGUMENT;
    int idx = -1;
    nvmlReturn_t rc = query_info_and_tel(device, &idx, nullptr, nullptr);
    if (rc != NVML_SUCCESS) return rc;
    *busWidth = 256u;
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetTotalEccErrors(nvmlDevice_t device, nvmlMemoryErrorType_t errorType, nvmlEccCounterType_t counterType, unsigned long long* eccCounts) {
    (void)errorType; (void)counterType;
    if (!eccCounts) return NVML_ERROR_INVALID_ARGUMENT;
    int idx = -1;
    nvmlReturn_t rc = query_info_and_tel(device, &idx, nullptr, nullptr);
    if (rc != NVML_SUCCESS) return rc;
    *eccCounts = 0ULL;
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetVbiosVersion(nvmlDevice_t device, char* version, unsigned int length) {
    if (!version || length == 0) return NVML_ERROR_INVALID_ARGUMENT;
    a770_device_info_t info{};
    nvmlReturn_t rc = query_info_and_tel(device, nullptr, &info, nullptr);
    if (rc != NVML_SUCCESS) return rc;
    char buf[32];
    std::snprintf(buf, sizeof(buf), "20.0.1053.%u", info.driver_version);
    copy_str(version, length, buf);
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetInforomVersion(nvmlDevice_t device, nvmlInforomObject_t object, char* version, unsigned int length) {
    (void)object;
    if (!version || length == 0) return NVML_ERROR_INVALID_ARGUMENT;
    int idx = -1;
    nvmlReturn_t rc = query_info_and_tel(device, &idx, nullptr, nullptr);
    if (rc != NVML_SUCCESS) return rc;
    copy_str(version, length, "G001.0000.00.03");
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetPlatformInfo(nvmlDevice_t device, nvmlPlatformInfo_v1_t* platformInfo) {
    if (!platformInfo) return NVML_ERROR_INVALID_ARGUMENT;
    int idx = -1;
    a770_device_info_t info{};
    nvmlReturn_t rc = query_info_and_tel(device, &idx, &info, nullptr);
    if (rc != NVML_SUCCESS) return rc;
    unsigned int ver = platformInfo->version;
    unsigned int ver_num = (ver >> 24U) & 0xFFu;
    unsigned int sz = ver & 0x00FFFFFFu;
    if (ver == 0 || (ver_num == 1 && sz >= sizeof(nvmlPlatformInfo_v1_t))) {
        std::memset(platformInfo, 0, sizeof(nvmlPlatformInfo_v1_t));
        platformInfo->version = (ver != 0) ? ver : NVML_STRUCT_VERSION(nvmlPlatformInfo, 1);
        std::memcpy(platformInfo->ibGuid, info.uuid, sizeof(platformInfo->ibGuid));
        platformInfo->slotNumber = static_cast<unsigned char>(idx);
        return NVML_SUCCESS;
    }
    if (ver_num == 2 && sz >= sizeof(nvmlPlatformInfo_v2_t)) {
        auto* p2 = reinterpret_cast<nvmlPlatformInfo_v2_t*>(platformInfo);
        std::memset(p2, 0, sizeof(nvmlPlatformInfo_v2_t));
        p2->version = ver;
        std::memcpy(p2->ibGuid, info.uuid, sizeof(p2->ibGuid));
        p2->chassisPhysicalSlotNumber = static_cast<unsigned char>(idx);
        return NVML_SUCCESS;
    }
    return NVML_ERROR_ARGUMENT_VERSION_MISMATCH;
}

nvmlReturn_t nvmlDeviceGetBar1MemoryInfo(nvmlDevice_t device, nvmlBAR1Memory_t* bar1Memory) {
    if (!bar1Memory) return NVML_ERROR_INVALID_ARGUMENT;
    a770_device_info_t info{};
    a770_telemetry_t tel{};
    nvmlReturn_t rc = query_info_and_tel(device, nullptr, &info, &tel);
    if (rc != NVML_SUCCESS) return rc;
    /* Arc A770 typically uses Resizable BAR covering full VRAM */
    unsigned long long total = tel.mem_total ? tel.mem_total : info.total_mem_bytes;
    unsigned long long used = (tel.mem_used <= total) ? tel.mem_used : 0;
    bar1Memory->bar1Total = total;
    bar1Memory->bar1Used = used;
    bar1Memory->bar1Free = total - used;
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetFieldValues(nvmlDevice_t device, int valuesCount, nvmlFieldValue_t* values) {
    if (valuesCount < 0 || (valuesCount > 0 && !values)) return NVML_ERROR_INVALID_ARGUMENT;
    int idx = -1;
    a770_device_info_t info{};
    a770_telemetry_t tel{};
    a770_igcl::TelemetrySnapshot ig{};
    nvmlReturn_t rc = query_info_and_tel(device, &idx, &info, &tel, &ig);
    if (rc != NVML_SUCCESS) return rc;
    long long ts = unix_timestamp_usec();
    for (int i = 0; i < valuesCount; ++i) {
        nvmlFieldValue_t& fv = values[i];
        fv.timestamp = ts;
        fv.latencyUsec = 50;
        fv.value.ullVal = 0;
        switch (fv.fieldId) {
            case NVML_FI_DEV_ECC_SBE_VOL_TOTAL:
            case NVML_FI_DEV_ECC_DBE_VOL_TOTAL:
            case NVML_FI_DEV_RETIRED_PENDING:
            case NVML_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_TOTAL:
                fv.valueType = NVML_VALUE_TYPE_UNSIGNED_LONG_LONG;
                fv.value.ullVal = 0ULL;
                fv.nvmlReturn = NVML_SUCCESS;
                break;
            case NVML_FI_DEV_POWER_INSTANT:
                fv.valueType = NVML_VALUE_TYPE_UNSIGNED_INT;
                fv.value.uiVal = static_cast<unsigned int>(tel.power_watts * 1000.0 + 0.5);
                fv.nvmlReturn = NVML_SUCCESS;
                break;
            case NVML_FI_DEV_TOTAL_ENERGY_CONSUMPTION:
                fv.valueType = NVML_VALUE_TYPE_UNSIGNED_LONG_LONG;
                fv.value.ullVal = (ig.has_energy_j && ig.energy_j > 0.0)
                    ? static_cast<unsigned long long>(ig.energy_j * 1000.0)
                    : update_energy_mj(idx, tel.power_watts);
                fv.nvmlReturn = NVML_SUCCESS;
                break;
            case NVML_FI_DEV_GPU_TEMP:
                fv.valueType = NVML_VALUE_TYPE_UNSIGNED_INT;
                fv.value.uiVal = (tel.temp_celsius > 0.0) ? static_cast<unsigned int>(tel.temp_celsius + 0.5) : 0u;
                fv.nvmlReturn = NVML_SUCCESS;
                break;
            case NVML_FI_DEV_MEM_TEMP: {
                double mt = ig.has_vram_temp ? ig.vram_temp_c : tel.temp_celsius;
                fv.valueType = NVML_VALUE_TYPE_UNSIGNED_INT;
                fv.value.uiVal = (mt > 0.0) ? static_cast<unsigned int>(mt + 0.5) : 0u;
                fv.nvmlReturn = NVML_SUCCESS;
                break;
            }
            case NVML_FI_DEV_CUDA_CORES:
                fv.valueType = NVML_VALUE_TYPE_UNSIGNED_INT;
                fv.value.uiVal = info.total_eus ? (info.total_eus * 8u) : 4096u;
                fv.nvmlReturn = NVML_SUCCESS;
                break;
            default:
                fv.valueType = NVML_VALUE_TYPE_UNSIGNED_INT;
                fv.nvmlReturn = NVML_ERROR_NOT_SUPPORTED;
                break;
        }
    }
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetMigMode(nvmlDevice_t device, unsigned int* currentMode, unsigned int* pendingMode) {
    if (!currentMode || !pendingMode) return NVML_ERROR_INVALID_ARGUMENT;
    int idx = -1;
    nvmlReturn_t rc = query_info_and_tel(device, &idx, nullptr, nullptr);
    if (rc != NVML_SUCCESS) return rc;
    *currentMode = 0; /* NVML_DEVICE_MIG_DISABLE */
    *pendingMode = 0;
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetSamples(nvmlDevice_t device, nvmlSamplingType_t type, unsigned long long lastSeenTimeStamp, nvmlValueType_t* sampleValType, unsigned int* sampleCount, nvmlSample_t* samples) {
    if (!sampleValType || !sampleCount) return NVML_ERROR_INVALID_ARGUMENT;
    a770_device_info_t info{};
    a770_telemetry_t tel{};
    nvmlReturn_t rc = query_info_and_tel(device, nullptr, &info, &tel);
    if (rc != NVML_SUCCESS) return rc;
    *sampleValType = NVML_VALUE_TYPE_UNSIGNED_INT;
    unsigned long long now = static_cast<unsigned long long>(unix_timestamp_usec());
    if (samples == nullptr) {
        *sampleCount = 1;
        return NVML_SUCCESS;
    }
    if (*sampleCount == 0) {
        return NVML_ERROR_INVALID_ARGUMENT;
    }
    if (now <= lastSeenTimeStamp) {
        *sampleCount = 0;
        return NVML_ERROR_NOT_FOUND;
    }
    samples[0].timeStamp = now;
    switch (type) {
        case NVML_TOTAL_POWER_SAMPLES:
            samples[0].sampleValue.uiVal = static_cast<unsigned int>(tel.power_watts * 1000.0 + 0.5);
            break;
        case NVML_GPU_UTILIZATION_SAMPLES:
            samples[0].sampleValue.uiVal = (tel.gpu_util_pct <= 100u) ? tel.gpu_util_pct : 100u;
            break;
        case NVML_MEMORY_UTILIZATION_SAMPLES:
            samples[0].sampleValue.uiVal = (tel.mem_util_pct <= 100u) ? tel.mem_util_pct : 100u;
            break;
        case NVML_PROCESSOR_CLK_SAMPLES:
            samples[0].sampleValue.uiVal = get_core_clock_mhz(info, tel);
            break;
        case NVML_MEMORY_CLK_SAMPLES:
            samples[0].sampleValue.uiVal = get_mem_clock_mhz(tel);
            break;
        case NVML_ENC_UTILIZATION_SAMPLES:
        case NVML_DEC_UTILIZATION_SAMPLES:
            samples[0].sampleValue.uiVal = 0;
            break;
        default:
            return NVML_ERROR_NOT_SUPPORTED;
    }
    *sampleCount = 1;
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetSupportedMemoryClocks(nvmlDevice_t device, unsigned int* count, unsigned int* clocksMHz) {
    if (!count) return NVML_ERROR_INVALID_ARGUMENT;
    a770_telemetry_t tel{};
    nvmlReturn_t rc = query_info_and_tel(device, nullptr, nullptr, &tel);
    if (rc != NVML_SUCCESS) return rc;
    const unsigned int mem_clk = get_mem_clock_mhz(tel);
    if (*count < 1 || !clocksMHz) {
        *count = 1;
        return clocksMHz ? NVML_ERROR_INSUFFICIENT_SIZE : NVML_SUCCESS;
    }
    clocksMHz[0] = mem_clk;
    *count = 1;
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetSupportedGraphicsClocks(nvmlDevice_t device, unsigned int memoryClockMHz, unsigned int* count, unsigned int* clocksMHz) {
    (void)memoryClockMHz;
    if (!count) return NVML_ERROR_INVALID_ARGUMENT;
    a770_device_info_t info{};
    a770_telemetry_t tel{};
    nvmlReturn_t rc = query_info_and_tel(device, nullptr, &info, &tel);
    if (rc != NVML_SUCCESS) return rc;
    const unsigned int max_clk = get_max_core_clock_mhz(info, tel);
    const unsigned int supported[] = { max_clk, 2100u, 1800u, 1200u, 600u, 300u };
    const unsigned int n = static_cast<unsigned int>(sizeof(supported) / sizeof(supported[0]));
    if (*count < n || !clocksMHz) {
        *count = n;
        return clocksMHz ? NVML_ERROR_INSUFFICIENT_SIZE : NVML_SUCCESS;
    }
    for (unsigned int i = 0; i < n; ++i) clocksMHz[i] = supported[i];
    *count = n;
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlUnitGetCount(unsigned int* unitCount) {
    if (!unitCount) return NVML_ERROR_INVALID_ARGUMENT;
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!ensure_initialized_locked()) return NVML_ERROR_UNINITIALIZED;
    *unitCount = 0;
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetAttributes_v2(nvmlDevice_t device, nvmlDeviceAttributes_t* attributes) {
    if (!attributes) return NVML_ERROR_INVALID_ARGUMENT;
    a770_device_info_t info{};
    a770_telemetry_t tel{};
    nvmlReturn_t rc = query_info_and_tel(device, nullptr, &info, &tel);
    if (rc != NVML_SUCCESS) return rc;
    std::memset(attributes, 0, sizeof(*attributes));
    attributes->multiprocessorCount = info.xe_cores ? info.xe_cores : 32u;
    attributes->sharedCopyEngineCount = 1u;
    attributes->sharedDecoderCount = 2u;
    attributes->sharedEncoderCount = 2u;
    attributes->sharedJpegCount = 1u;
    attributes->sharedOfaCount = 0u;
    attributes->gpuInstanceSliceCount = 0u;
    attributes->computeInstanceSliceCount = 0u;
    unsigned long long total = tel.mem_total ? tel.mem_total : info.total_mem_bytes;
    attributes->memorySizeMB = total / (1024ULL * 1024ULL);
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetAttributes(nvmlDevice_t device, nvmlDeviceAttributes_t* attributes) {
    return nvmlDeviceGetAttributes_v2(device, attributes);
}

} /* extern "C" */
