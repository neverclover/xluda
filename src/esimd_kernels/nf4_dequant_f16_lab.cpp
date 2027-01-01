/*
 * DG2 ESIMD NF4 dequantization to contiguous FP16. Level Zero ABI (ppppiiii)
 *   0  packed      uint8 [rows, row_bytes], low nibble for column 2*j,
 *                  high nibble for 2*j+1. Byte 33 (0x21) gives codes 1, 2.
 *   1  scales      FP32 [rows, num_blocks], one absmax per column block
 *   2  lut         FP32 [16], caller-supplied NF4 codebook
 *   3  out         FP16 [rows, cols]
 *   4  row_bytes   byte stride >= ceil(cols / 2)
 *   5  cols        positive logical width, possibly odd
 *   6  block_size  positive number of columns per scale
 *   7  num_blocks  scale stride in floats >= ceil(cols / block_size)
 *
 * Launch gx = rows, bx = 32. Each group copies its codebook into 64 bytes
 * of SLM, then all work-items cross one barrier. Each valid column reads
 * one SLM entry and multiplies by scales[row, c / block_size] in FP32
 * before rounding once to half. The unused high nibble and row padding
 * never contribute to the output. No per-thread lookup array is needed.
 * Zero and negative scales follow FP32 multiplication, including signed
 * zero. Each launch reloads lut, so a prior in-place update on the same
 * stream is visible even when the address and kernel handle are reused.
 *
 * Run from the worktree root under gpu_lock with xpu-daily and the native
 * Level Zero DLL. The test builds and caches this standalone kernel.
 *   python -B -m unittest discover -s tests/esimd_bridge -p test_nf4_dequant_f16_lab.py -v
 * Append -k test_stress_ for six checks covering 5000 random rows per
 * stride (64, 65, 67 and 72 bytes), per-element and per-row scales,
 * signed zero, negative scales, in-place LUT updates and guard rows.
 * Only the logical rows contribute to gx, excluding any trailing guards.
 *
 * A770 sample for 512 x 4096, row_bytes = 2048 and block_size = 64.
 * Mean wall time over 200 queued calls after warm-up, one sync per batch
 *   ESIMD native launch                         248.96 us/call
 *   PyTorch eager, 7 tensor ops and 4 views   15106.10 us/call
 * The eager chain masks, shifts, stacks, converts indices to int64,
 * gathers from the LUT, multiplies by broadcast scales and casts to half.
 */
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>

namespace es = sycl::ext::intel::esimd;

struct NF4DequantF16LabKernel {
    static constexpr int BX = 32;
    const uint8_t* packed;
    const float* scales;
    const float* lut;
    sycl::half* out;
    int row_bytes;
    int cols;
    int block_size;
    int num_blocks;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<64>();
        const int row = static_cast<int>(it.get_group(0));
        const int lid = static_cast<int>(it.get_local_id(0));
        if (lid < 16) {
            es::slm_scalar_store<float>(lid * 4, lut[lid]);
        }
        es::barrier();

        const size_t base_packed = static_cast<size_t>(row) * row_bytes;
        const size_t base_scale = static_cast<size_t>(row) * num_blocks;
        const size_t base_out = static_cast<size_t>(row) * cols;
        for (int c = lid; c < cols; c += BX) {
            const uint32_t bval = packed[base_packed + static_cast<size_t>(c >> 1)];
            const uint32_t code = (c & 1) == 0 ? (bval & 15u) : ((bval >> 4) & 15u);
            const float code_val = es::slm_scalar_load<float>(code * 4u);
            const float scale = scales[base_scale + static_cast<size_t>(c / block_size)];
            out[base_out + c] = static_cast<sycl::half>(code_val * scale);
            // Avoid signed overflow on the last stride for widths near INT_MAX.
            if (cols - c <= BX) break;
        }
    }
};

void host_launch_nf4_dequant_f16_lab(
    sycl::queue& q, const uint8_t* packed, const float* scales, const float* lut,
    sycl::half* out, int row_bytes, int cols, int block_size, int num_blocks, int gx) {
    constexpr size_t BX = NF4DequantF16LabKernel::BX;
    q.submit([&](sycl::handler& h) {
        h.parallel_for<NF4DequantF16LabKernel>(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(gx) * BX), sycl::range<1>(BX)),
            NF4DequantF16LabKernel{packed, scales, lut, out, row_bytes, cols, block_size, num_blocks});
    });
}
