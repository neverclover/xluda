#pragma once
#include <cstdint>
#include <cstddef>
#include <cstring>

// source 1 explicit_arg, 2 user_env, 3 tls_context, 4 legacy_fallback
struct a770_target_module_info_v1 {
    uint64_t module_seq;
    uint32_t struct_size;
    uint32_t selected_target_sm;
    uint32_t target_sm_source;
    uint32_t selected_ptx_version;
    uint32_t selected_ptx_arch;
    uint32_t lazy_ptx;
};
static_assert(sizeof(a770_target_module_info_v1) == 32);
static_assert(offsetof(a770_target_module_info_v1, module_seq) == 0);
static_assert(offsetof(a770_target_module_info_v1, struct_size) == 8);
static_assert(offsetof(a770_target_module_info_v1, selected_target_sm) == 12);
static_assert(offsetof(a770_target_module_info_v1, target_sm_source) == 16);
static_assert(offsetof(a770_target_module_info_v1, selected_ptx_version) == 20);
static_assert(offsetof(a770_target_module_info_v1, selected_ptx_arch) == 24);
static_assert(offsetof(a770_target_module_info_v1, lazy_ptx) == 28);

struct a770_launch_attr_abi_v1 {
    int32_t id;
    int32_t pad;
    uint64_t val[8];
};
static_assert(sizeof(a770_launch_attr_abi_v1) == 72);
static_assert(offsetof(a770_launch_attr_abi_v1, id) == 0);
static_assert(offsetof(a770_launch_attr_abi_v1, pad) == 4);
static_assert(offsetof(a770_launch_attr_abi_v1, val) == 8);

inline bool a770_inline_valid_explicit_sm(int32_t sm) {
    return sm >= 30 && sm <= 120;
}

inline int a770_inline_validate_launch_slm(uint32_t static_slm, uint32_t dyn_smem,
                                           uint32_t max_dynamic_smem, uint32_t hw_slm) {
    return (uint64_t(static_slm) > hw_slm || uint64_t(dyn_smem) > max_dynamic_smem ||
            uint64_t(dyn_smem) + uint64_t(static_slm) > uint64_t(hw_slm)) ? 1 : 0;
}

// Pure pre-validation of CUlaunchAttribute records (72-byte ABI). out_hint_count is
// written ONLY on full success (return 0); failure paths (1 or 801) never touch it.
// Hint ids {1, 8, 14}; trivial cluster (1,1,1) is exact-equivalent and not a hint.
inline int a770_inline_validate_launch_attrs(const void* attrs, uint32_t num_attrs,
                                             uint32_t* out_hint_count = nullptr) {
    if (num_attrs == 0) {
        if (out_hint_count) *out_hint_count = 0;
        return 0;
    }
    if (num_attrs > 32 || !attrs) return 1;
    const auto* bytes = static_cast<const unsigned char*>(attrs);
    uint32_t hints = 0;
    for (uint32_t i = 0; i < num_attrs; ++i) {
        const auto* row = bytes + i * sizeof(a770_launch_attr_abi_v1);
        int32_t id;
        std::memcpy(&id, row, sizeof id);
        const auto* value = row + offsetof(a770_launch_attr_abi_v1, val);
        switch (id) {
        case 0: break;
        case 1: case 8: ++hints; break;
        case 4: {
            uint32_t xyz[3];
            std::memcpy(xyz, value, sizeof xyz);
            if (!xyz[0] || !xyz[1] || !xyz[2]) return 1;
            if (xyz[0] != 1 || xyz[1] != 1 || xyz[2] != 1) return 801;
            break;
        }
        case 14: {
            int32_t v;
            std::memcpy(&v, value, sizeof v);
            if (v < -1 || v > 100) return 1;
            ++hints;
            break;
        }
        case 2: case 3: case 5: case 6: case 7:
        case 9: case 10: case 11: case 12: case 13: return 801;
        default: return 1;
        }
    }
    if (out_hint_count) *out_hint_count = hints;
    return 0;
}
