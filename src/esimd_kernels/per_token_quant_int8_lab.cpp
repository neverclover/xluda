/*
 * A770 per-token symmetric INT8 quantization in one ESIMD launch.
 * Level Zero ABI (pppii), separate contiguous buffers in argument order
 *   0  const sycl::half* x    finite FP16 [rows, cols]
 *   1  int8_t* q_out          signed INT8 [rows, cols]
 *   2  float* scale_out       FP32 [rows]
 *   3  int cols               1..32768, no padding or multiple required
 *   4  int rows               >= 1
 *
 * Launch gx = rows, bx = 32. Each group scans one row twice. Each item
 * publishes its maximum magnitude in one FP32 SLM slot, including zero
 * for empty lanes. After the sole barrier all 32 items read the same
 * immutable slots and compute scale = max(abs(x)) / 127 independently.
 * A zero row uses scale 1 and emits only zeros. The second pass rounds
 * x / scale to nearest even and clamps symmetrically to [-127, 127],
 * leaving -128 unused. Dequantize with q_out[row, col] * scale_out[row].
 *
 * Run from the worktree root under gpu_lock with xpu-daily and the
 * deployed Layer B DLL. The test builds and caches just this device image.
 *   python -B -X utf8 -m unittest discover -s tests/esimd_bridge -p test_per_token_quant_int8_lab.py -v
 * Append -k test_stress_ for the five boundary and stream tests. They cover
 * signed extrema, 2049 x 333 nonzero inputs, offset views, the scale tail
 * guard and 300 consecutive launches reusing the same buffers. Each launch
 * follows a fresh torch write on the current XPU stream. Check all saved
 * outputs after the batch completes. Pack strided slices with contiguous()
 * before launch. A dense view may start at any two-byte-aligned address.
 *
 * In one A770 run of 100 queued calls per batch, the torch 6-op chain
 * took 4.782 times the ESIMD time at [256, 4096] and 6.352 times at
 * [64, 4096]. See the test module docstring for the measurement details.
 */
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>

namespace es = sycl::ext::intel::esimd;

struct PerTokenQuantInt8LabKernel {
    static constexpr int BX = 32;
    const sycl::half* x;
    int8_t* q_out;
    float* scale_out;
    int cols;
    int rows;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<128>();
        const int row = static_cast<int>(it.get_group(0));
        const int lid = static_cast<int>(it.get_local_id(0));
        const size_t base = static_cast<size_t>(row) * cols;
        const sycl::half* x_row = x + base;

        float m = 0.0f;
        for (int c = lid; c < cols; c += BX) {
            const float v = static_cast<float>(x_row[c]);
            const float av = v < 0.0f ? -v : v;
            if (av > m) m = av;
        }
        es::slm_scalar_store<float>(lid * sizeof(float), m);
        es::barrier();

        float m_row = 0.0f;
        for (int j = 0; j < BX; ++j) {
            const float v = es::slm_scalar_load<float>(j * sizeof(float));
            if (v > m_row) m_row = v;
        }
        const float scale = m_row > 0.0f ? m_row / 127.0f : 1.0f;
        if (lid == 0 && row < rows) scale_out[row] = scale;

        for (int c = lid; c < cols; c += BX) {
            const float qf = static_cast<float>(x_row[c]) / scale;
            const float rounded = es::rnde<float>(qf);
            const float clamped = rounded < -127.0f ? -127.0f :
                                  rounded > 127.0f ? 127.0f : rounded;
            q_out[base + c] = static_cast<int8_t>(static_cast<int>(clamped));
        }
    }
};

void host_launch_per_token_quant_int8_lab(
    sycl::queue& q, const sycl::half* x, int8_t* q_out, float* scale_out, int cols, int rows) {
    constexpr size_t BX = PerTokenQuantInt8LabKernel::BX;
    const size_t gx = static_cast<size_t>(rows);
    q.submit([&](sycl::handler& h) {
        h.parallel_for<PerTokenQuantInt8LabKernel>(
            sycl::nd_range<1>(sycl::range<1>(gx * BX), sycl::range<1>(BX)),
            PerTokenQuantInt8LabKernel{x, q_out, scale_out, cols, rows});
    });
}
