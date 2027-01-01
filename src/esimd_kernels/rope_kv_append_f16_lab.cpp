/*
 * A770 lab, single-launch Llama RoPE and paged KV append. Launch with
 * bx = 32 and gx = B * sk * hkv. See test_rope_kv_append_f16_lab.py for
 * the standalone build, native argument binding and two-kernel benchmark.
 * From the worktree root, run xpu-daily under gpu_lock with
 *   -B -X utf8 -m unittest discover -s tests/esimd_bridge
 *   -p test_rope_kv_append_f16_lab.py -v
 * Add -k test_stress_ for the first append, the 1023/1024 page crossing,
 * 20 alternating D launches, padded tables, exact fills and page remapping.
 * These cases compare full caches and lengths with both PyTorch and the
 * production pair. Keep the same handle and rebind all 13 slots per call.
 *
 * Sample A770 wall time for B=8, sk=1, hkv=8, D=128, ps=16 (100 queued
 * steps per sync): 59.45 us/step fused vs 119.67 us/step for production
 * rope_packed_f16 followed by kv_append_paged_f16 (2.013x).
 *
 * Contiguous FP16 inputs [B, sk, hkv, D] and NHD caches [pages, ps, hkv, D].
 * As in rope_packed_f16 with d_rot = D, interleave = 0, offsets_mode = 1
 * and indptr[b] = b * sk, pos = seq_lens_in[b] + s. For the half-split
 * pair (x1, x2) at (p, p + D/2), a = inv_freq[p] * float(pos). Store
 * (x1*cos(a) - x2*sin(a), x1*sin(a) + x2*cos(a)) rounded once to FP16.
 * V is copied verbatim. Each thread owns its output dimensions, so no
 * intermediate K, shared memory or barriers are needed.
 *
 * Use D in {64, 128} and separate int32 input and output lengths, with
 * seq + sk fitting int32. Pass the full row width in bt_cols, including
 * unused columns. The last position written is seq_after[b] - 1.
 * As in kv_append_paged_f16, block_table is indexed by batch and logical
 * page. The caller must ensure distinct destination slots and in-range
 * physical pages since the 13-argument ABI carries no physical page count.
 */
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>

namespace es = sycl::ext::intel::esimd;

struct RopeKvAppendF16LabKernel {
    static constexpr int BX = 32;
    const sycl::half* k_new;
    const sycl::half* v_new;
    sycl::half* k_cache;
    sycl::half* v_cache;
    const float* inv_freq;
    const int* block_table;
    const int* seq_lens_in;
    int* seq_after;
    int sk;
    int ps;
    int hkv;
    int D;
    int bt_cols;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        if (sk <= 0 || ps <= 0 || hkv <= 0 || (D != 64 && D != 128) || bt_cols <= 0) return;
        const int g = (int)it.get_group(0);
        const int lid = (int)it.get_local_id(0);
        const int b = g / (sk * hkv);
        const int rem = g % (sk * hkv);
        const int s = rem / hkv;
        const int h = rem % hkv;
        const int seq = seq_lens_in[b];
        if (lid == 0 && s == 0 && h == 0) seq_after[b] = seq + sk;

        const int pos = seq + s;
        if (pos < 0 || pos / ps >= bt_cols) return;
        const int phys_page = block_table[(size_t)b * bt_cols + pos / ps];
        if (phys_page < 0) return;
        const int slot = pos % ps;
        const size_t cache_base = (((size_t)phys_page * ps + slot) * hkv + h) * D;
        const size_t new_base = (size_t)g * D;  // g == (b * sk + s) * hkv + h

        const int half = D / 2;
        for (int p = lid; p < half; p += BX) {
            const float x1 = (float)k_new[new_base + p];
            const float x2 = (float)k_new[new_base + p + half];
            es::simd<float, 1> angle(inv_freq[p] * (float)pos);
            const float c = es::cos(angle)[0];
            const float sn = es::sin(angle)[0];
            const float r1 = x1 * c - x2 * sn;
            const float r2 = x1 * sn + x2 * c;
            k_cache[cache_base + p] = (sycl::half)r1;
            k_cache[cache_base + p + half] = (sycl::half)r2;
        }
        for (int d = lid; d < D; d += BX) {
            v_cache[cache_base + d] = v_new[new_base + d];
        }
    }
};

void host_launch_rope_kv_append_f16_lab(
    sycl::queue& q, const sycl::half* k_new, const sycl::half* v_new,
    sycl::half* k_cache, sycl::half* v_cache, const float* inv_freq,
    const int* block_table, const int* seq_lens_in, int* seq_after,
    int sk, int ps, int hkv, int D, int bt_cols, int gx) {
    constexpr int BX = RopeKvAppendF16LabKernel::BX;
    q.submit([&](sycl::handler& h) {
        h.parallel_for<RopeKvAppendF16LabKernel>(
            sycl::nd_range<1>(sycl::range<1>((size_t)gx * BX), sycl::range<1>(BX)),
            RopeKvAppendF16LabKernel{k_new, v_new, k_cache, v_cache, inv_freq, block_table,
                                     seq_lens_in, seq_after, sk, ps, hkv, D, bt_cols});
    });
}
