#pragma once

/*
 * Clean-room dynamic Intel IGCL (ControlLib.dll) + Windows PDH telemetry
 * helper for nvml.dll.
 *
 * Verified live against C:\Windows\System32\ControlLib.dll on Intel Arc A770
 * (driver 32.0.101.9150, IGCL supportedVersion 1.1).
 *
 * Zero static library dependencies: loads ControlLib.dll and pdh.dll dynamically.
 */

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cwchar>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace a770_igcl {

/* =========================================================================
 * Minimal IGCL ABI definitions (matching intel/drivers.gpu.control-library)
 * ========================================================================= */

#define IGCL_MAKE_VERSION(maj, min) (((uint32_t)(maj) << 16) | ((uint32_t)(min) & 0xFFFFu))
#define IGCL_IMPL_VERSION           IGCL_MAKE_VERSION(1, 1)
#define IGCL_MAX_DEVICE_NAME_LEN    100
#define IGCL_MAX_RESERVED_SIZE      108
#define IGCL_PSU_COUNT              5
#define IGCL_FAN_COUNT              5

#define IGCL_APICALL __cdecl

typedef uint32_t ctl_init_flags_t;
typedef uint32_t ctl_version_info_t;
typedef uint32_t ctl_supported_functions_flags_t;
typedef uint32_t ctl_adapter_properties_flags_t;

typedef struct _ctl_api_handle_t* ctl_api_handle_t;
typedef struct _ctl_device_adapter_handle_t* ctl_device_adapter_handle_t;
typedef struct _ctl_temp_handle_t* ctl_temp_handle_t;
typedef struct _ctl_freq_handle_t* ctl_freq_handle_t;
typedef struct _ctl_pwr_handle_t* ctl_pwr_handle_t;
typedef struct _ctl_fan_handle_t* ctl_fan_handle_t;
typedef struct _ctl_engine_handle_t* ctl_engine_handle_t;
typedef struct _ctl_mem_handle_t* ctl_mem_handle_t;

typedef enum _ctl_init_flag_t {
    CTL_INIT_FLAG_USE_LEVEL_ZERO = (1u << 0),
    CTL_INIT_FLAG_IGSC_FUL = (1u << 1),
} ctl_init_flag_t;

typedef enum _ctl_result_t {
    CTL_RESULT_SUCCESS = 0x00000000,
    CTL_RESULT_SUCCESS_STILL_OPEN_BY_ANOTHER_CALLER = 0x00000001,
    CTL_RESULT_ERROR_SWITCH_TO_ZESINIT_IN_APP = 0x40000028,
} ctl_result_t;

inline bool ctl_ok(ctl_result_t r) {
    return r == CTL_RESULT_SUCCESS || r == CTL_RESULT_SUCCESS_STILL_OPEN_BY_ANOTHER_CALLER;
}

typedef enum _ctl_units_t {
    CTL_UNITS_FREQUENCY_MHZ = 0,
    CTL_UNITS_OPERATIONS_GTS = 1,
    CTL_UNITS_OPERATIONS_MTS = 2,
    CTL_UNITS_VOLTAGE_VOLTS = 3,
    CTL_UNITS_POWER_WATTS = 4,
    CTL_UNITS_TEMPERATURE_CELSIUS = 5,
    CTL_UNITS_ENERGY_JOULES = 6,
    CTL_UNITS_TIME_SECONDS = 7,
    CTL_UNITS_MEMORY_BYTES = 8,
    CTL_UNITS_ANGULAR_SPEED_RPM = 9,
    CTL_UNITS_POWER_MILLIWATTS = 10,
    CTL_UNITS_PERCENT = 11,
    CTL_UNITS_MEM_SPEED_GBPS = 12,
    CTL_UNITS_VOLTAGE_MILLIVOLTS = 13,
    CTL_UNITS_BANDWIDTH_MBPS = 14,
    CTL_UNITS_UNKNOWN = 0x4800FFFF,
} ctl_units_t;

typedef enum _ctl_data_type_t {
    CTL_DATA_TYPE_INT8 = 0,
    CTL_DATA_TYPE_UINT8 = 1,
    CTL_DATA_TYPE_INT16 = 2,
    CTL_DATA_TYPE_UINT16 = 3,
    CTL_DATA_TYPE_INT32 = 4,
    CTL_DATA_TYPE_UINT32 = 5,
    CTL_DATA_TYPE_INT64 = 6,
    CTL_DATA_TYPE_UINT64 = 7,
    CTL_DATA_TYPE_FLOAT = 8,
    CTL_DATA_TYPE_DOUBLE = 9,
    CTL_DATA_TYPE_STRING_ASCII = 10,
    CTL_DATA_TYPE_STRING_UTF16 = 11,
    CTL_DATA_TYPE_STRING_UTF132 = 12,
    CTL_DATA_TYPE_UNKNOWN = 0x4800FFFF,
} ctl_data_type_t;

typedef union _ctl_data_value_t {
    int8_t data8;
    uint8_t datau8;
    int16_t data16;
    uint16_t datau16;
    int32_t data32;
    uint32_t datau32;
    int64_t data64;
    uint64_t datau64;
    float datafloat;
    double datadouble;
} ctl_data_value_t;

typedef struct _ctl_application_id_t {
    uint32_t Data1;
    uint16_t Data2;
    uint16_t Data3;
    uint8_t Data4[8];
} ctl_application_id_t;

typedef struct _ctl_init_args_t {
    uint32_t Size;
    uint8_t Version;
    ctl_version_info_t AppVersion;
    ctl_init_flags_t flags;
    ctl_version_info_t SupportedVersion;
    ctl_application_id_t ApplicationUID;
} ctl_init_args_t;
static_assert(sizeof(ctl_init_args_t) == 36, "ctl_init_args_t size mismatch");

typedef struct _ctl_firmware_version_t {
    uint64_t major_version;
    uint64_t minor_version;
    uint64_t build_number;
} ctl_firmware_version_t;

typedef enum _ctl_device_type_t {
    CTL_DEVICE_TYPE_GRAPHICS = 1,
    CTL_DEVICE_TYPE_SYSTEM = 2,
} ctl_device_type_t;

typedef struct _ctl_adapter_bdf_t {
    uint8_t bus;
    uint8_t device;
    uint8_t function;
} ctl_adapter_bdf_t;

typedef struct _ctl_device_adapter_properties_t {
    uint32_t Size;
    uint8_t Version;
    void* pDeviceID;
    uint32_t device_id_size;
    ctl_device_type_t device_type;
    ctl_supported_functions_flags_t supported_subfunction_flags;
    uint64_t driver_version;
    ctl_firmware_version_t firmware_version;
    uint32_t pci_vendor_id;
    uint32_t pci_device_id;
    uint32_t rev_id;
    uint32_t num_eus_per_sub_slice;
    uint32_t num_sub_slices_per_slice;
    uint32_t num_slices;
    char name[IGCL_MAX_DEVICE_NAME_LEN];
    ctl_adapter_properties_flags_t graphics_adapter_properties;
    uint32_t Frequency;
    uint16_t pci_subsys_id;
    uint16_t pci_subsys_vendor_id;
    ctl_adapter_bdf_t adapter_bdf;
    uint32_t num_xe_cores;
    char reserved[IGCL_MAX_RESERVED_SIZE];
} ctl_device_adapter_properties_t;
static_assert(sizeof(ctl_device_adapter_properties_t) == 320, "ctl_device_adapter_properties_t size mismatch");

typedef struct _ctl_oc_telemetry_item_t {
    bool bSupported;
    ctl_units_t units;
    ctl_data_type_t type;
    ctl_data_value_t value;
} ctl_oc_telemetry_item_t;
static_assert(sizeof(ctl_oc_telemetry_item_t) == 24, "ctl_oc_telemetry_item_t size mismatch");

typedef enum _ctl_psu_type_t {
    CTL_PSU_TYPE_PSU_NONE = 0,
    CTL_PSU_TYPE_PSU_PCIE = 1,
    CTL_PSU_TYPE_PSU_6PIN = 2,
    CTL_PSU_TYPE_PSU_8PIN = 3,
} ctl_psu_type_t;

typedef struct _ctl_psu_info_t {
    bool bSupported;
    ctl_psu_type_t psuType;
    ctl_oc_telemetry_item_t energyCounter;
    ctl_oc_telemetry_item_t voltage;
} ctl_psu_info_t;
static_assert(sizeof(ctl_psu_info_t) == 56, "ctl_psu_info_t size mismatch");

typedef struct _ctl_power_telemetry_t {
    uint32_t Size;
    uint8_t Version;
    ctl_oc_telemetry_item_t timeStamp;
    ctl_oc_telemetry_item_t gpuEnergyCounter;
    ctl_oc_telemetry_item_t gpuVoltage;
    ctl_oc_telemetry_item_t gpuCurrentClockFrequency;
    ctl_oc_telemetry_item_t gpuCurrentTemperature;
    ctl_oc_telemetry_item_t globalActivityCounter;
    ctl_oc_telemetry_item_t renderComputeActivityCounter;
    ctl_oc_telemetry_item_t mediaActivityCounter;
    bool gpuPowerLimited;
    bool gpuTemperatureLimited;
    bool gpuCurrentLimited;
    bool gpuVoltageLimited;
    bool gpuUtilizationLimited;
    ctl_oc_telemetry_item_t vramEnergyCounter;
    ctl_oc_telemetry_item_t vramVoltage;
    ctl_oc_telemetry_item_t vramCurrentClockFrequency;
    ctl_oc_telemetry_item_t vramCurrentEffectiveFrequency;
    ctl_oc_telemetry_item_t vramReadBandwidthCounter;
    ctl_oc_telemetry_item_t vramWriteBandwidthCounter;
    ctl_oc_telemetry_item_t vramCurrentTemperature;
    bool vramPowerLimited;
    bool vramTemperatureLimited;
    bool vramCurrentLimited;
    bool vramVoltageLimited;
    bool vramUtilizationLimited;
    ctl_oc_telemetry_item_t totalCardEnergyCounter;
    ctl_psu_info_t psu[IGCL_PSU_COUNT];
    ctl_oc_telemetry_item_t fanSpeed[IGCL_FAN_COUNT];
    ctl_oc_telemetry_item_t gpuVrTemp;
    ctl_oc_telemetry_item_t vramVrTemp;
    ctl_oc_telemetry_item_t saVrTemp;
    ctl_oc_telemetry_item_t gpuEffectiveClock;
    ctl_oc_telemetry_item_t gpuOverVoltagePercent;
    ctl_oc_telemetry_item_t gpuPowerPercent;
    ctl_oc_telemetry_item_t gpuTemperaturePercent;
    ctl_oc_telemetry_item_t vramReadBandwidth;
    ctl_oc_telemetry_item_t vramWriteBandwidth;
} ctl_power_telemetry_t;
static_assert(sizeof(ctl_power_telemetry_t) == 1024, "ctl_power_telemetry_t size mismatch");

typedef struct _ctl_power_telemetry_v2_t {
    uint32_t Size;
    uint8_t Version;
    ctl_oc_telemetry_item_t timeStamp;
    ctl_oc_telemetry_item_t gpuEnergyCounter;
    ctl_oc_telemetry_item_t gpuVoltage;
    ctl_oc_telemetry_item_t gpuCurrentClockFrequency;
    ctl_oc_telemetry_item_t gpuCurrentTemperature;
    ctl_oc_telemetry_item_t globalActivityCounter;
    ctl_oc_telemetry_item_t renderComputeActivityCounter;
    ctl_oc_telemetry_item_t mediaActivityCounter;
    bool gpuPowerLimited;
    bool gpuTemperatureLimited;
    bool gpuCurrentLimited;
    bool gpuVoltageLimited;
    bool gpuUtilizationLimited;
    ctl_oc_telemetry_item_t vramEnergyCounter;
    ctl_oc_telemetry_item_t vramVoltage;
    ctl_oc_telemetry_item_t vramCurrentClockFrequency;
    ctl_oc_telemetry_item_t vramCurrentEffectiveFrequency;
    ctl_oc_telemetry_item_t vramReadBandwidthCounter;
    ctl_oc_telemetry_item_t vramWriteBandwidthCounter;
    ctl_oc_telemetry_item_t vramCurrentTemperature;
    ctl_oc_telemetry_item_t totalCardEnergyCounter;
    ctl_psu_info_t psu[IGCL_PSU_COUNT];
    ctl_oc_telemetry_item_t fanSpeed[IGCL_FAN_COUNT];
    ctl_oc_telemetry_item_t gpuVrTemp;
    ctl_oc_telemetry_item_t vramVrTemp;
    ctl_oc_telemetry_item_t saVrTemp;
    ctl_oc_telemetry_item_t gpuEffectiveClock;
    ctl_oc_telemetry_item_t gpuOverVoltagePercent;
    ctl_oc_telemetry_item_t gpuPowerPercent;
    ctl_oc_telemetry_item_t gpuTemperaturePercent;
    ctl_oc_telemetry_item_t vramReadBandwidth;
    ctl_oc_telemetry_item_t vramWriteBandwidth;
} ctl_power_telemetry_v2_t;
static_assert(sizeof(ctl_power_telemetry_v2_t) == 1016, "ctl_power_telemetry_v2_t size mismatch");

typedef ctl_result_t (IGCL_APICALL *pfn_ctlInit)(ctl_init_args_t*, ctl_api_handle_t*);
typedef ctl_result_t (IGCL_APICALL *pfn_ctlClose)(ctl_api_handle_t);
typedef ctl_result_t (IGCL_APICALL *pfn_ctlEnumerateDevices)(ctl_api_handle_t, uint32_t*, ctl_device_adapter_handle_t*);
typedef ctl_result_t (IGCL_APICALL *pfn_ctlGetDeviceProperties)(ctl_device_adapter_handle_t, ctl_device_adapter_properties_t*);
typedef ctl_result_t (IGCL_APICALL *pfn_ctlPowerTelemetryGet)(ctl_device_adapter_handle_t, ctl_power_telemetry_t*);
typedef ctl_result_t (IGCL_APICALL *pfn_ctlPowerTelemetryGetV2)(ctl_device_adapter_handle_t, ctl_power_telemetry_v2_t*);
typedef ctl_result_t (IGCL_APICALL *pfn_ctlOverclockPowerLimitGet)(ctl_device_adapter_handle_t, double*);
typedef ctl_result_t (IGCL_APICALL *pfn_ctlOverclockTemperatureLimitGet)(ctl_device_adapter_handle_t, double*);

inline double item_to_double(const ctl_oc_telemetry_item_t& it) {
    if (!it.bSupported) return 0.0;
    switch (it.type) {
        case CTL_DATA_TYPE_INT8:   return static_cast<double>(it.value.data8);
        case CTL_DATA_TYPE_UINT8:  return static_cast<double>(it.value.datau8);
        case CTL_DATA_TYPE_INT16:  return static_cast<double>(it.value.data16);
        case CTL_DATA_TYPE_UINT16: return static_cast<double>(it.value.datau16);
        case CTL_DATA_TYPE_INT32:  return static_cast<double>(it.value.data32);
        case CTL_DATA_TYPE_UINT32: return static_cast<double>(it.value.datau32);
        case CTL_DATA_TYPE_INT64:  return static_cast<double>(it.value.data64);
        case CTL_DATA_TYPE_UINT64: return static_cast<double>(it.value.datau64);
        case CTL_DATA_TYPE_FLOAT:  return static_cast<double>(it.value.datafloat);
        case CTL_DATA_TYPE_DOUBLE: return it.value.datadouble;
        default: return 0.0;
    }
}

/* =========================================================================
 * Minimal dynamic PDH ABI definitions (avoids linking pdh.lib)
 * ========================================================================= */

typedef HANDLE PDH_HQUERY_T;
typedef HANDLE PDH_HCOUNTER_T;
typedef LONG   PDH_STATUS_T;

static constexpr DWORD PDH_FMT_DOUBLE_VAL = 0x00000200u;
static constexpr DWORD PDH_FMT_LARGE_VAL  = 0x00000400u;
static constexpr PDH_STATUS_T PDH_MORE_DATA_VAL = static_cast<PDH_STATUS_T>(0x800007D2L);

struct PdhFmtCounterValue {
    DWORD CStatus;
    union {
        LONG     longValue;
        double   doubleValue;
        LONGLONG largeValue;
        LPCSTR   AnsiStringValue;
        LPCWSTR  WideStringValue;
    };
};

struct PdhFmtCounterValueItemW {
    LPWSTR szName;
    PdhFmtCounterValue FmtValue;
};

typedef PDH_STATUS_T (WINAPI *pfn_PdhOpenQueryW)(LPCWSTR, DWORD_PTR, PDH_HQUERY_T*);
typedef PDH_STATUS_T (WINAPI *pfn_PdhAddEnglishCounterW)(PDH_HQUERY_T, LPCWSTR, DWORD_PTR, PDH_HCOUNTER_T*);
typedef PDH_STATUS_T (WINAPI *pfn_PdhCollectQueryData)(PDH_HQUERY_T);
typedef PDH_STATUS_T (WINAPI *pfn_PdhGetFormattedCounterArrayW)(PDH_HCOUNTER_T, DWORD, LPDWORD, LPDWORD, PdhFmtCounterValueItemW*);
typedef PDH_STATUS_T (WINAPI *pfn_PdhCloseQuery)(PDH_HQUERY_T);

/* =========================================================================
 * Telemetry snapshot & provider
 * ========================================================================= */

struct TelemetrySnapshot {
    bool igcl_ok = false;
    bool pdh_ok = false;

    bool has_gpu_temp = false;
    double gpu_temp_c = 0.0;

    bool has_vram_temp = false;
    double vram_temp_c = 0.0;

    bool has_power_w = false;
    double power_w = 0.0;

    bool has_power_limit_w = false;
    double power_limit_w = 0.0;

    bool has_temp_limit_c = false;
    double temp_limit_c = 0.0;

    bool has_energy_j = false;
    double energy_j = 0.0;

    bool has_gpu_clock_mhz = false;
    uint32_t gpu_clock_mhz = 0;

    bool has_mem_clock_mhz = false;
    uint32_t mem_clock_mhz = 0;

    bool has_fan_rpm = false;
    double fan_rpm = 0.0;

    bool has_fan_pct = false;
    uint32_t fan_pct = 0;

    bool has_gpu_util_pct = false;
    uint32_t gpu_util_pct = 0;

    bool has_mem_bw_util_pct = false;
    uint32_t mem_bw_util_pct = 0;

    bool has_pdh_mem_used = false;
    uint64_t pdh_mem_used_bytes = 0;

    bool has_pdh_gpu_util = false;
    uint32_t pdh_gpu_util_pct = 0;
};

/* Nominal max fan RPM for Intel Arc A770 (IGCL exposes RPM only with maxRPM=0). */
static constexpr double kNominalA770MaxFanRpm = 3000.0;
/* Coherent snapshot TTL (ms): avoids redundant queries inside one nvidia-smi pass. */
static constexpr double kSnapshotCacheMs = 200.0;
/* Minimum baseline separation (ms) on the very first delta query so power/util are real. */
static constexpr DWORD kFirstDeltaSleepMs = 120;
/* Default fallback GDDR6 peak bandwidth (bytes/s) for 256-bit A770 16GB @ 17.5 Gbps. */
static constexpr double kDefaultPeakVramBps = 560.0e9;

class TelemetryProvider {
public:
    static TelemetryProvider& instance() {
        static TelemetryProvider inst;
        return inst;
    }

    void ensure_init() {
        std::lock_guard<std::mutex> lock(mu_);
        ensure_init_locked();
    }

    void shutdown() {
        std::lock_guard<std::mutex> lock(mu_);
        if (pdh_query_ && pdh_close_) {
            pdh_close_(pdh_query_);
        }
        pdh_query_ = nullptr;
        pdh_mem_counter_ = nullptr;
        pdh_eng_counter_ = nullptr;
        pdh_has_baseline_ = false;
        pdh_initialized_ = false;

        if (ctl_api_ && ctl_close_) {
            ctl_close_(ctl_api_);
        }
        ctl_api_ = nullptr;
        adapters_.clear();
        ctl_initialized_ = false;
    }

    TelemetrySnapshot query(uint32_t pci_bus, uint32_t pci_dev, uint32_t pci_func) {
        std::lock_guard<std::mutex> lock(mu_);
        ensure_init_locked();

        AdapterState* st = find_adapter_locked(pci_bus, pci_dev, pci_func);
        const LARGE_INTEGER now = qpc_now();

        if (st && st->has_cached && qpc_elapsed_ms(st->cached_qpc, now) < kSnapshotCacheMs) {
            return st->cached;
        }
        if (!st && has_pdh_only_cache_ && qpc_elapsed_ms(pdh_only_qpc_, now) < kSnapshotCacheMs) {
            return pdh_only_cache_;
        }

        TelemetrySnapshot out{};

        // First-ever sample on this adapter: capture baseline, sleep briefly once
        // so that single-shot tools like nvidia-smi get real delta-based W and %.
        if (st && !st->has_prev) {
            RawIgcl raw0{};
            if (read_igcl_raw(st->handle, raw0)) {
                st->prev_raw = raw0;
                st->prev_qpc = qpc_now();
                st->has_prev = true;
            }
            if (pdh_query_ && pdh_collect_ && !pdh_has_baseline_) {
                pdh_collect_(pdh_query_);
                pdh_has_baseline_ = true;
            }
            Sleep(kFirstDeltaSleepMs);
        } else if (!st && pdh_query_ && pdh_collect_ && !pdh_has_baseline_) {
            pdh_collect_(pdh_query_);
            pdh_has_baseline_ = true;
            Sleep(kFirstDeltaSleepMs);
        }

        LARGE_INTEGER sample_qpc = qpc_now();

        if (st) {
            RawIgcl raw{};
            if (read_igcl_raw(st->handle, raw)) {
                out.igcl_ok = true;
                fill_from_igcl(*st, raw, sample_qpc, out);

                // If the first delta landed on the driver's cached tick, retry briefly once.
                if (!st->has_delta && (!out.has_power_w || raw.energy_j <= st->prev_raw.energy_j)) {
                    for (int attempt = 0; attempt < 2; ++attempt) {
                        Sleep(45);
                        RawIgcl raw2{};
                        const LARGE_INTEGER q2 = qpc_now();
                        if (read_igcl_raw(st->handle, raw2) &&
                            raw2.has_energy && raw2.energy_j > st->prev_raw.energy_j) {
                            fill_from_igcl(*st, raw2, q2, out);
                            raw = raw2;
                            sample_qpc = q2;
                            break;
                        }
                    }
                }

                // Query cached/live power & temp limits
                if (ctl_oc_power_limit_get_) {
                    double lim_mw = 0.0;
                    if (ctl_ok(ctl_oc_power_limit_get_(st->handle, &lim_mw)) && lim_mw > 0.0) {
                        st->cached_power_limit_w = lim_mw / 1000.0;
                        st->has_power_limit = true;
                    }
                }
                if (st->has_power_limit) {
                    out.has_power_limit_w = true;
                    out.power_limit_w = st->cached_power_limit_w;
                }
                if (ctl_oc_temp_limit_get_) {
                    double tlim = 0.0;
                    if (ctl_ok(ctl_oc_temp_limit_get_(st->handle, &tlim)) && tlim > 0.0 && tlim < 150.0) {
                        st->cached_temp_limit_c = tlim;
                        st->has_temp_limit = true;
                    }
                }
                if (st->has_temp_limit) {
                    out.has_temp_limit_c = true;
                    out.temp_limit_c = st->cached_temp_limit_c;
                }

                double dt_s = qpc_elapsed_ms(st->prev_qpc, sample_qpc) / 1000.0;
                if (!st->has_delta || dt_s >= 0.05) {
                    st->prev_raw = raw;
                    st->prev_qpc = sample_qpc;
                    st->has_delta = true;
                }
            }
        }

        // PDH fallback / VRAM dedicated usage
        if (pdh_query_ && pdh_collect_) {
            const wchar_t* luid_filter = (st && st->has_luid) ? st->luid_substr : nullptr;
            read_pdh(luid_filter, out);
        }

        if (st) {
            st->cached = out;
            st->cached_qpc = sample_qpc;
            st->has_cached = true;
        } else {
            pdh_only_cache_ = out;
            pdh_only_qpc_ = sample_qpc;
            has_pdh_only_cache_ = true;
        }
        return out;
    }

private:
    struct RawIgcl {
        bool has_gpu_temp = false;
        double gpu_temp_c = 0.0;
        bool has_vram_temp = false;
        double vram_temp_c = 0.0;
        bool has_energy = false;
        double energy_j = 0.0;
        bool has_card_energy = false;
        double card_energy_j = 0.0;
        bool has_gpu_clk = false;
        double gpu_clk_mhz = 0.0;
        bool has_mem_clk = false;
        double mem_clk_mhz = 0.0;
        bool has_mem_eff_clk = false;
        double mem_eff_clk_mhz = 0.0;
        bool has_global_act = false;
        double global_act_s = 0.0;
        bool has_render_act = false;
        double render_act_s = 0.0;
        bool has_read_bw = false;
        double read_bw_bytes = 0.0;
        bool has_write_bw = false;
        double write_bw_bytes = 0.0;
        bool has_fan = false;
        double fan_val = 0.0;
        ctl_units_t fan_units = CTL_UNITS_UNKNOWN;
    };

    struct AdapterState {
        ctl_device_adapter_handle_t handle = nullptr;
        uint32_t vendor_id = 0;
        uint32_t device_id = 0;
        uint8_t bus = 0;
        uint8_t dev = 0;
        uint8_t func = 0;
        bool has_luid = false;
        wchar_t luid_substr[64]{};

        bool has_prev = false;
        bool has_delta = false;
        LARGE_INTEGER prev_qpc{};
        RawIgcl prev_raw{};

        bool has_last_power = false;
        double last_power_w = 0.0;
        bool has_last_gpu_util = false;
        uint32_t last_gpu_util_pct = 0;
        bool has_last_mem_bw_util = false;
        uint32_t last_mem_bw_util_pct = 0;

        bool has_power_limit = false;
        double cached_power_limit_w = 0.0;
        bool has_temp_limit = false;
        double cached_temp_limit_c = 0.0;

        bool has_cached = false;
        LARGE_INTEGER cached_qpc{};
        TelemetrySnapshot cached{};
    };

    TelemetryProvider() {
        QueryPerformanceFrequency(&qpc_freq_);
    }

    ~TelemetryProvider() = default;

    LARGE_INTEGER qpc_now() const {
        LARGE_INTEGER t{};
        QueryPerformanceCounter(&t);
        return t;
    }

    double qpc_elapsed_ms(LARGE_INTEGER a, LARGE_INTEGER b) const {
        if (qpc_freq_.QuadPart <= 0 || b.QuadPart <= a.QuadPart) return 0.0;
        return static_cast<double>(b.QuadPart - a.QuadPart) * 1000.0 /
               static_cast<double>(qpc_freq_.QuadPart);
    }

    void ensure_init_locked() {
        if (!ctl_initialized_) {
            ctl_initialized_ = true;
            init_igcl_locked();
        }
        if (!pdh_initialized_) {
            pdh_initialized_ = true;
            init_pdh_locked();
        }
    }

    void init_igcl_locked() {
        if (!ctl_lib_) {
            ctl_lib_ = LoadLibraryW(L"C:\\Windows\\System32\\ControlLib.dll");
            if (!ctl_lib_) {
                ctl_lib_ = LoadLibraryW(L"ControlLib.dll");
            }
        }
        if (!ctl_lib_) return;

        ctl_init_ = reinterpret_cast<pfn_ctlInit>(GetProcAddress(ctl_lib_, "ctlInit"));
        ctl_close_ = reinterpret_cast<pfn_ctlClose>(GetProcAddress(ctl_lib_, "ctlClose"));
        ctl_enum_devices_ = reinterpret_cast<pfn_ctlEnumerateDevices>(GetProcAddress(ctl_lib_, "ctlEnumerateDevices"));
        ctl_get_dev_props_ = reinterpret_cast<pfn_ctlGetDeviceProperties>(GetProcAddress(ctl_lib_, "ctlGetDeviceProperties"));
        ctl_power_tel_get_ = reinterpret_cast<pfn_ctlPowerTelemetryGet>(GetProcAddress(ctl_lib_, "ctlPowerTelemetryGet"));
        ctl_power_tel_get_v2_ = reinterpret_cast<pfn_ctlPowerTelemetryGetV2>(GetProcAddress(ctl_lib_, "ctlPowerTelemetryGetV2"));
        ctl_oc_power_limit_get_ = reinterpret_cast<pfn_ctlOverclockPowerLimitGet>(GetProcAddress(ctl_lib_, "ctlOverclockPowerLimitGet"));
        ctl_oc_temp_limit_get_ = reinterpret_cast<pfn_ctlOverclockTemperatureLimitGet>(GetProcAddress(ctl_lib_, "ctlOverclockTemperatureLimitGet"));

        if (!ctl_init_ || !ctl_close_ || !ctl_enum_devices_ || !ctl_get_dev_props_) {
            return;
        }

        // Use flags=0 so we never collide with Level Zero initialization in cuda_a770_core.dll.
        ctl_init_args_t args{};
        args.Size = sizeof(args);
        args.Version = 0;
        args.AppVersion = IGCL_IMPL_VERSION;
        args.flags = 0;

        ctl_result_t r = ctl_init_(&args, &ctl_api_);
        if (!ctl_ok(r) || !ctl_api_) {
            ctl_api_ = nullptr;
            return;
        }

        uint32_t count = 0;
        r = ctl_enum_devices_(ctl_api_, &count, nullptr);
        if (!ctl_ok(r) || count == 0) {
            return;
        }
        std::vector<ctl_device_adapter_handle_t> handles(count);
        r = ctl_enum_devices_(ctl_api_, &count, handles.data());
        if (!ctl_ok(r)) {
            return;
        }

        adapters_.reserve(count);
        for (uint32_t i = 0; i < count; ++i) {
            ctl_device_adapter_properties_t props{};
            props.Size = sizeof(props);
            props.Version = 2;
            LUID luid{};
            props.pDeviceID = &luid;
            props.device_id_size = sizeof(luid);

            ctl_result_t rp = ctl_get_dev_props_(handles[i], &props);
            if (!ctl_ok(rp)) {
                props = ctl_device_adapter_properties_t{};
                props.Size = sizeof(props);
                props.Version = 0;
                rp = ctl_get_dev_props_(handles[i], &props);
            }
            if (!ctl_ok(rp)) continue;

            AdapterState st{};
            st.handle = handles[i];
            st.vendor_id = props.pci_vendor_id;
            st.device_id = props.pci_device_id;
            st.bus = props.adapter_bdf.bus;
            st.dev = props.adapter_bdf.device;
            st.func = props.adapter_bdf.function;
            if (luid.HighPart != 0 || luid.LowPart != 0) {
                st.has_luid = true;
                std::swprintf(st.luid_substr, 64, L"luid_0x%08lx_0x%08lx",
                              static_cast<unsigned long>(luid.HighPart),
                              static_cast<unsigned long>(luid.LowPart));
            }
            adapters_.push_back(st);
        }
    }

    void init_pdh_locked() {
        if (!pdh_lib_) {
            pdh_lib_ = LoadLibraryW(L"pdh.dll");
        }
        if (!pdh_lib_) return;

        pdh_open_ = reinterpret_cast<pfn_PdhOpenQueryW>(GetProcAddress(pdh_lib_, "PdhOpenQueryW"));
        pdh_add_en_ = reinterpret_cast<pfn_PdhAddEnglishCounterW>(GetProcAddress(pdh_lib_, "PdhAddEnglishCounterW"));
        pdh_collect_ = reinterpret_cast<pfn_PdhCollectQueryData>(GetProcAddress(pdh_lib_, "PdhCollectQueryData"));
        pdh_get_arr_ = reinterpret_cast<pfn_PdhGetFormattedCounterArrayW>(GetProcAddress(pdh_lib_, "PdhGetFormattedCounterArrayW"));
        pdh_close_ = reinterpret_cast<pfn_PdhCloseQuery>(GetProcAddress(pdh_lib_, "PdhCloseQuery"));

        if (!pdh_open_ || !pdh_add_en_ || !pdh_collect_ || !pdh_get_arr_ || !pdh_close_) {
            return;
        }

        if (pdh_open_(nullptr, 0, &pdh_query_) != ERROR_SUCCESS || !pdh_query_) {
            pdh_query_ = nullptr;
            return;
        }

        if (pdh_add_en_(pdh_query_, L"\\GPU Adapter Memory(*)\\Dedicated Usage", 0, &pdh_mem_counter_) != ERROR_SUCCESS) {
            pdh_mem_counter_ = nullptr;
        }
        if (pdh_add_en_(pdh_query_, L"\\GPU Engine(*)\\Utilization Percentage", 0, &pdh_eng_counter_) != ERROR_SUCCESS) {
            pdh_eng_counter_ = nullptr;
        }
        if (!pdh_mem_counter_ && !pdh_eng_counter_) {
            pdh_close_(pdh_query_);
            pdh_query_ = nullptr;
        }
    }

    AdapterState* find_adapter_locked(uint32_t bus, uint32_t dev, uint32_t func) {
        if (adapters_.empty()) return nullptr;
        for (auto& a : adapters_) {
            if (a.bus == static_cast<uint8_t>(bus) &&
                a.dev == static_cast<uint8_t>(dev) &&
                a.func == static_cast<uint8_t>(func)) {
                return &a;
            }
        }
        if (adapters_.size() == 1) return &adapters_[0];
        // Prefer Intel discrete adapter (vendor 0x8086)
        for (auto& a : adapters_) {
            if (a.vendor_id == 0x8086u) return &a;
        }
        return &adapters_[0];
    }

    static void extract_common_items(
        const ctl_oc_telemetry_item_t& gpu_temp,
        const ctl_oc_telemetry_item_t& vram_temp,
        const ctl_oc_telemetry_item_t& gpu_energy,
        const ctl_oc_telemetry_item_t& card_energy,
        const ctl_oc_telemetry_item_t& gpu_clk,
        const ctl_oc_telemetry_item_t& gpu_eff_clk,
        const ctl_oc_telemetry_item_t& vram_clk,
        const ctl_oc_telemetry_item_t& vram_eff_clk,
        const ctl_oc_telemetry_item_t& global_act,
        const ctl_oc_telemetry_item_t& render_act,
        const ctl_oc_telemetry_item_t& read_bw,
        const ctl_oc_telemetry_item_t& write_bw,
        const ctl_oc_telemetry_item_t fan_arr[IGCL_FAN_COUNT],
        RawIgcl& r) {
        if (gpu_temp.bSupported) {
            r.has_gpu_temp = true;
            r.gpu_temp_c = item_to_double(gpu_temp);
        }
        if (vram_temp.bSupported) {
            r.has_vram_temp = true;
            r.vram_temp_c = item_to_double(vram_temp);
        }
        if (gpu_energy.bSupported) {
            r.has_energy = true;
            r.energy_j = item_to_double(gpu_energy);
        }
        if (card_energy.bSupported) {
            r.has_card_energy = true;
            r.card_energy_j = item_to_double(card_energy);
        }
        if (gpu_eff_clk.bSupported && item_to_double(gpu_eff_clk) > 0.0) {
            r.has_gpu_clk = true;
            r.gpu_clk_mhz = item_to_double(gpu_eff_clk);
        } else if (gpu_clk.bSupported) {
            r.has_gpu_clk = true;
            r.gpu_clk_mhz = item_to_double(gpu_clk);
        }
        if (vram_clk.bSupported) {
            r.has_mem_clk = true;
            r.mem_clk_mhz = item_to_double(vram_clk);
        }
        if (vram_eff_clk.bSupported) {
            r.has_mem_eff_clk = true;
            r.mem_eff_clk_mhz = item_to_double(vram_eff_clk);
        }
        if (global_act.bSupported) {
            r.has_global_act = true;
            r.global_act_s = item_to_double(global_act);
        }
        if (render_act.bSupported) {
            r.has_render_act = true;
            r.render_act_s = item_to_double(render_act);
        }
        if (read_bw.bSupported) {
            r.has_read_bw = true;
            r.read_bw_bytes = item_to_double(read_bw);
        }
        if (write_bw.bSupported) {
            r.has_write_bw = true;
            r.write_bw_bytes = item_to_double(write_bw);
        }
        for (int i = 0; i < IGCL_FAN_COUNT; ++i) {
            if (fan_arr[i].bSupported) {
                r.has_fan = true;
                r.fan_val = item_to_double(fan_arr[i]);
                r.fan_units = fan_arr[i].units;
                break;
            }
        }
    }

    bool read_igcl_raw(ctl_device_adapter_handle_t h, RawIgcl& out) {
        if (!h) return false;
        if (ctl_power_tel_get_) {
            for (uint8_t ver : { uint8_t{1}, uint8_t{0} }) {
                ctl_power_telemetry_t t{};
                t.Size = sizeof(t);
                t.Version = ver;
                if (ctl_ok(ctl_power_tel_get_(h, &t))) {
                    extract_common_items(
                        t.gpuCurrentTemperature,
                        t.vramCurrentTemperature,
                        t.gpuEnergyCounter,
                        t.totalCardEnergyCounter,
                        t.gpuCurrentClockFrequency,
                        t.gpuEffectiveClock,
                        t.vramCurrentClockFrequency,
                        t.vramCurrentEffectiveFrequency,
                        t.globalActivityCounter,
                        t.renderComputeActivityCounter,
                        t.vramReadBandwidthCounter,
                        t.vramWriteBandwidthCounter,
                        t.fanSpeed,
                        out);
                    return true;
                }
            }
        }
        if (ctl_power_tel_get_v2_) {
            for (uint8_t ver : { uint8_t{1}, uint8_t{0} }) {
                ctl_power_telemetry_v2_t t{};
                t.Size = sizeof(t);
                t.Version = ver;
                if (ctl_ok(ctl_power_tel_get_v2_(h, &t))) {
                    extract_common_items(
                        t.gpuCurrentTemperature,
                        t.vramCurrentTemperature,
                        t.gpuEnergyCounter,
                        t.totalCardEnergyCounter,
                        t.gpuCurrentClockFrequency,
                        t.gpuEffectiveClock,
                        t.vramCurrentClockFrequency,
                        t.vramCurrentEffectiveFrequency,
                        t.globalActivityCounter,
                        t.renderComputeActivityCounter,
                        t.vramReadBandwidthCounter,
                        t.vramWriteBandwidthCounter,
                        t.fanSpeed,
                        out);
                    return true;
                }
            }
        }
        return false;
    }

    void fill_from_igcl(AdapterState& st, const RawIgcl& raw, LARGE_INTEGER now_qpc, TelemetrySnapshot& out) {
        if (raw.has_gpu_temp && raw.gpu_temp_c > 0.0 && raw.gpu_temp_c < 200.0) {
            out.has_gpu_temp = true;
            out.gpu_temp_c = raw.gpu_temp_c;
        }
        if (raw.has_vram_temp && raw.vram_temp_c > 0.0 && raw.vram_temp_c < 200.0) {
            out.has_vram_temp = true;
            out.vram_temp_c = raw.vram_temp_c;
        }
        if (raw.has_gpu_clk && raw.gpu_clk_mhz > 0.0) {
            out.has_gpu_clock_mhz = true;
            out.gpu_clock_mhz = static_cast<uint32_t>(raw.gpu_clk_mhz + 0.5);
        }
        if (raw.has_mem_clk && raw.mem_clk_mhz > 0.0) {
            out.has_mem_clock_mhz = true;
            out.mem_clock_mhz = static_cast<uint32_t>(raw.mem_clk_mhz + 0.5);
        }
        if (raw.has_card_energy && raw.card_energy_j > 0.0) {
            out.has_energy_j = true;
            out.energy_j = raw.card_energy_j;
        } else if (raw.has_energy && raw.energy_j > 0.0) {
            out.has_energy_j = true;
            out.energy_j = raw.energy_j;
        }
        if (raw.has_fan && raw.fan_val >= 0.0) {
            if (raw.fan_units == CTL_UNITS_PERCENT) {
                out.has_fan_pct = true;
                out.fan_pct = static_cast<uint32_t>(std::clamp(raw.fan_val + 0.5, 0.0, 100.0));
            } else {
                out.has_fan_rpm = true;
                out.fan_rpm = raw.fan_val;
                out.has_fan_pct = true;
                if (raw.fan_val <= 0.0) {
                    out.fan_pct = 0u;
                } else {
                    double pct = (raw.fan_val * 100.0) / kNominalA770MaxFanRpm;
                    out.fan_pct = static_cast<uint32_t>(std::clamp(pct + 0.5, 1.0, 100.0));
                }
            }
        }

        const double dt_s = qpc_elapsed_ms(st.prev_qpc, now_qpc) / 1000.0;
        if (st.has_prev && dt_s >= 0.05) {
            // Prefer totalCardEnergyCounter if supported and advancing, else gpuEnergyCounter.
            double w = -1.0;
            if (raw.has_card_energy && st.prev_raw.has_card_energy &&
                raw.card_energy_j >= st.prev_raw.card_energy_j) {
                w = (raw.card_energy_j - st.prev_raw.card_energy_j) / dt_s;
            } else if (raw.has_energy && st.prev_raw.has_energy &&
                       raw.energy_j >= st.prev_raw.energy_j) {
                w = (raw.energy_j - st.prev_raw.energy_j) / dt_s;
            }
            if (w >= 0.0 && w < 1000.0) {
                st.last_power_w = w;
                st.has_last_power = true;
            }

            // Prefer globalActivityCounter, fallback to renderComputeActivityCounter.
            double util = -1.0;
            if (raw.has_global_act && st.prev_raw.has_global_act &&
                raw.global_act_s >= st.prev_raw.global_act_s) {
                util = 100.0 * (raw.global_act_s - st.prev_raw.global_act_s) / dt_s;
            } else if (raw.has_render_act && st.prev_raw.has_render_act &&
                       raw.render_act_s >= st.prev_raw.render_act_s) {
                util = 100.0 * (raw.render_act_s - st.prev_raw.render_act_s) / dt_s;
            }
            if (util >= 0.0) {
                st.last_gpu_util_pct = static_cast<uint32_t>(std::clamp(util + 0.5, 0.0, 100.0));
                st.has_last_gpu_util = true;
            }

            if (raw.has_read_bw && st.prev_raw.has_read_bw &&
                raw.has_write_bw && st.prev_raw.has_write_bw &&
                raw.read_bw_bytes >= st.prev_raw.read_bw_bytes &&
                raw.write_bw_bytes >= st.prev_raw.write_bw_bytes) {
                double bps = ((raw.read_bw_bytes - st.prev_raw.read_bw_bytes) +
                              (raw.write_bw_bytes - st.prev_raw.write_bw_bytes)) / dt_s;
                double peak_bps = kDefaultPeakVramBps;
                if (raw.has_mem_eff_clk && raw.mem_eff_clk_mhz > 0.0) {
                    peak_bps = raw.mem_eff_clk_mhz * 1.0e6 * 32.0; // 256-bit bus = 32 B/transfer
                }
                if (peak_bps > 0.0) {
                    double mem_pct = (bps * 100.0) / peak_bps;
                    st.last_mem_bw_util_pct = static_cast<uint32_t>(std::clamp(mem_pct + 0.5, 0.0, 100.0));
                    st.has_last_mem_bw_util = true;
                }
            }
        }

        if (st.has_last_power) {
            out.has_power_w = true;
            out.power_w = st.last_power_w;
        }
        if (st.has_last_gpu_util) {
            out.has_gpu_util_pct = true;
            out.gpu_util_pct = st.last_gpu_util_pct;
        }
        if (st.has_last_mem_bw_util) {
            out.has_mem_bw_util_pct = true;
            out.mem_bw_util_pct = st.last_mem_bw_util_pct;
        }
    }

    static bool contains_ci(const wchar_t* hay, const wchar_t* needle) {
        if (!hay || !needle || !*needle) return true;
        size_t nlen = std::wcslen(needle);
        for (const wchar_t* p = hay; *p; ++p) {
            if (_wcsnicmp(p, needle, nlen) == 0) return true;
        }
        return false;
    }

    void read_pdh(const wchar_t* luid_substr, TelemetrySnapshot& out) {
        if (pdh_collect_(pdh_query_) != ERROR_SUCCESS) return;
        pdh_has_baseline_ = true;
        out.pdh_ok = true;

        if (pdh_mem_counter_) {
            DWORD buf_sz = 0, count = 0;
            PDH_STATUS_T st = pdh_get_arr_(pdh_mem_counter_, PDH_FMT_LARGE_VAL, &buf_sz, &count, nullptr);
            if (st == PDH_MORE_DATA_VAL && buf_sz > 0) {
                std::vector<uint8_t> buf(buf_sz);
                auto* items = reinterpret_cast<PdhFmtCounterValueItemW*>(buf.data());
                if (pdh_get_arr_(pdh_mem_counter_, PDH_FMT_LARGE_VAL, &buf_sz, &count, items) == ERROR_SUCCESS) {
                    uint64_t total_ded = 0;
                    bool matched = false;
                    for (DWORD i = 0; i < count; ++i) {
                        if (items[i].FmtValue.largeValue < 0) continue;
                        if (luid_substr && !contains_ci(items[i].szName, luid_substr)) continue;
                        total_ded += static_cast<uint64_t>(items[i].FmtValue.largeValue);
                        matched = true;
                    }
                    if (matched) {
                        out.has_pdh_mem_used = true;
                        out.pdh_mem_used_bytes = total_ded;
                    }
                }
            }
        }

        if (pdh_eng_counter_) {
            DWORD buf_sz = 0, count = 0;
            PDH_STATUS_T st = pdh_get_arr_(pdh_eng_counter_, PDH_FMT_DOUBLE_VAL, &buf_sz, &count, nullptr);
            if (st == PDH_MORE_DATA_VAL && buf_sz > 0) {
                std::vector<uint8_t> buf(buf_sz);
                auto* items = reinterpret_cast<PdhFmtCounterValueItemW*>(buf.data());
                if (pdh_get_arr_(pdh_eng_counter_, PDH_FMT_DOUBLE_VAL, &buf_sz, &count, items) == ERROR_SUCCESS) {
                    // Sum utilization across PIDs per engine instance (eng_X_engtype_Y), then take max.
                    std::unordered_map<std::wstring, double> eng_sums;
                    for (DWORD i = 0; i < count; ++i) {
                        double v = items[i].FmtValue.doubleValue;
                        if (v <= 0.0) continue;
                        if (luid_substr && !contains_ci(items[i].szName, luid_substr)) continue;
                        const wchar_t* name = items[i].szName;
                        const wchar_t* eng_pos = name ? std::wcsstr(name, L"_eng_") : nullptr;
                        std::wstring key = eng_pos ? std::wstring(eng_pos) : std::wstring(L"all");
                        eng_sums[key] += v;
                    }
                    double max_eng = 0.0;
                    for (const auto& kv : eng_sums) {
                        if (kv.second > max_eng) max_eng = kv.second;
                    }
                    out.has_pdh_gpu_util = true;
                    out.pdh_gpu_util_pct = static_cast<uint32_t>(std::clamp(max_eng + 0.5, 0.0, 100.0));
                }
            }
        }
    }

    std::mutex mu_;
    LARGE_INTEGER qpc_freq_{};

    bool ctl_initialized_ = false;
    HMODULE ctl_lib_ = nullptr;
    ctl_api_handle_t ctl_api_ = nullptr;
    pfn_ctlInit ctl_init_ = nullptr;
    pfn_ctlClose ctl_close_ = nullptr;
    pfn_ctlEnumerateDevices ctl_enum_devices_ = nullptr;
    pfn_ctlGetDeviceProperties ctl_get_dev_props_ = nullptr;
    pfn_ctlPowerTelemetryGet ctl_power_tel_get_ = nullptr;
    pfn_ctlPowerTelemetryGetV2 ctl_power_tel_get_v2_ = nullptr;
    pfn_ctlOverclockPowerLimitGet ctl_oc_power_limit_get_ = nullptr;
    pfn_ctlOverclockTemperatureLimitGet ctl_oc_temp_limit_get_ = nullptr;
    std::vector<AdapterState> adapters_;

    bool pdh_initialized_ = false;
    bool pdh_has_baseline_ = false;
    HMODULE pdh_lib_ = nullptr;
    PDH_HQUERY_T pdh_query_ = nullptr;
    PDH_HCOUNTER_T pdh_mem_counter_ = nullptr;
    PDH_HCOUNTER_T pdh_eng_counter_ = nullptr;
    pfn_PdhOpenQueryW pdh_open_ = nullptr;
    pfn_PdhAddEnglishCounterW pdh_add_en_ = nullptr;
    pfn_PdhCollectQueryData pdh_collect_ = nullptr;
    pfn_PdhGetFormattedCounterArrayW pdh_get_arr_ = nullptr;
    pfn_PdhCloseQuery pdh_close_ = nullptr;

    bool has_pdh_only_cache_ = false;
    LARGE_INTEGER pdh_only_qpc_{};
    TelemetrySnapshot pdh_only_cache_{};
};

} // namespace a770_igcl
