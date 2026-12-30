/*
 * app_nbody_scan.cpp
 * Production Native C++ CUDA Application #5:
 *   16K-Particle 3D Gravitational N-Body + Parallel Prefix-Sum & 256-Bin Atomic Histogram
 *
 * Workloads:
 *   Part A: Live NVRTC CUDA C++ tiled __shared__ memory 16,384-body 3D gravitational
 *           force & symplectic integrator (rsqrtf, __syncthreads(), softening eps^2),
 *           verified against exact CPU reference across 1,024 stratified sample bodies
 *           (rel_err < 1e-4; reports GInteractions/s & GFLOPS).
 *   Part B: 1,048,576-element parallel 256-bin shared-memory privatized atomicAdd histogram
 *           + work-efficient Blelloch __shared__ parallel prefix scan (both 256-bin CDF scan
 *           and full 1,048,576-element hierarchical multi-block prefix scan) verified for
 *           EXACT 0 integer difference against CPU!
 */

#include "native_common.hpp"

namespace {

struct alignas(16) Float4 {
    float x, y, z, w;
};

static const char* kNbodyScanNvrtcSource = R"(
/* -------------------------------------------------------------------------
 * 1. Tiled Shared-Memory 3D Gravitational N-Body Force & Symplectic Step
 * ------------------------------------------------------------------------- */
extern "C" __global__ void nbody_tiled_step(
    const float4* __restrict__ pos_mass,
    const float4* __restrict__ vel_in,
    float4* __restrict__ acc_out,
    float4* __restrict__ pos_out,
    float4* __restrict__ vel_out,
    int num_bodies,
    float eps2,
    float dt)
{
    __shared__ float4 sh_tile[256];

    int tid = threadIdx.x;
    int i   = blockIdx.x * blockDim.x + tid;

    float4 my_pos = (i < num_bodies) ? pos_mass[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float ax = 0.0f;
    float ay = 0.0f;
    float az = 0.0f;

    int num_tiles = (num_bodies + 255) >> 8;
    for (int tile = 0; tile < num_tiles; ++tile) {
        int j = (tile << 8) + tid;
        sh_tile[tid] = (j < num_bodies) ? pos_mass[j] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        __syncthreads();

        #pragma unroll 8
        for (int k = 0; k < 256; ++k) {
            float4 other = sh_tile[k];
            float dx = other.x - my_pos.x;
            float dy = other.y - my_pos.y;
            float dz = other.z - my_pos.z;
            float dist2 = dx * dx + dy * dy + dz * dz + eps2;
            float inv_dist = rsqrtf(dist2);
            float s = other.w * inv_dist * inv_dist * inv_dist;
            ax += dx * s;
            ay += dy * s;
            az += dz * s;
        }
        __syncthreads();
    }

    if (i < num_bodies) {
        acc_out[i] = make_float4(ax, ay, az, 0.0f);
        float4 v = vel_in[i];
        v.x += ax * dt;
        v.y += ay * dt;
        v.z += az * dt;
        vel_out[i] = v;
        pos_out[i] = make_float4(
            my_pos.x + v.x * dt,
            my_pos.y + v.y * dt,
            my_pos.z + v.z * dt,
            my_pos.w);
    }
}

/* -------------------------------------------------------------------------
 * 2. Shared-Memory Privatized 256-Bin Atomic Histogram (1,048,576 elements)
 * ------------------------------------------------------------------------- */
extern "C" __global__ void histogram_256_privatized(
    const unsigned int* __restrict__ data,
    unsigned int* __restrict__ global_bins,
    int n)
{
    __shared__ unsigned int s_bins[256];

    int tid = threadIdx.x;
    s_bins[tid] = 0u;
    __syncthreads();

    int stride = gridDim.x * blockDim.x;
    for (int idx = blockIdx.x * blockDim.x + tid; idx < n; idx += stride) {
        unsigned int bin = data[idx] & 255u;
        atomicAdd(&s_bins[bin], 1u);
    }
    __syncthreads();

    unsigned int local_cnt = s_bins[tid];
    if (local_cnt > 0u) {
        atomicAdd(&global_bins[tid], local_cnt);
    }
}

/* -------------------------------------------------------------------------
 * 3. Work-Efficient Blelloch Exclusive Parallel Prefix Scan (512 elems/block)
 *    + Block-Sum Hierarchy for 1,048,576-element exact integer scan
 * ------------------------------------------------------------------------- */
extern "C" __global__ void blelloch_scan_block512(
    const unsigned int* __restrict__ in_data,
    unsigned int* __restrict__ out_data,
    unsigned int* __restrict__ block_sums,
    int n,
    int write_block_sums)
{
    __shared__ unsigned int temp[512];

    int tid = threadIdx.x; /* 0..255 */
    int base = blockIdx.x * 512;
    int ai = tid;
    int bi = tid + 256;

    unsigned int va = (base + ai < n) ? in_data[base + ai] : 0u;
    unsigned int vb = (base + bi < n) ? in_data[base + bi] : 0u;
    temp[ai] = va;
    temp[bi] = vb;

    int offset = 1;
    for (int d = 256; d > 0; d >>= 1) {
        __syncthreads();
        if (tid < d) {
            int i1 = offset * (2 * tid + 1) - 1;
            int i2 = offset * (2 * tid + 2) - 1;
            temp[i2] += temp[i1];
        }
        offset <<= 1;
    }

    if (tid == 0) {
        if (write_block_sums != 0) {
            block_sums[blockIdx.x] = temp[511];
        }
        temp[511] = 0u;
    }

    for (int d = 1; d < 512; d <<= 1) {
        offset >>= 1;
        __syncthreads();
        if (tid < d) {
            int i1 = offset * (2 * tid + 1) - 1;
            int i2 = offset * (2 * tid + 2) - 1;
            unsigned int t = temp[i1];
            temp[i1] = temp[i2];
            temp[i2] += t;
        }
    }
    __syncthreads();

    /* Inclusive prefix sum = exclusive_scan + original_val */
    if (base + ai < n) out_data[base + ai] = temp[ai] + va;
    if (base + bi < n) out_data[base + bi] = temp[bi] + vb;
}

extern "C" __global__ void scan_add_block_offsets(
    unsigned int* __restrict__ data,
    const unsigned int* __restrict__ scanned_block_sums,
    int n)
{
    int b = blockIdx.x;
    if (b == 0) return;
    unsigned int carry = scanned_block_sums[b - 1];
    int idx0 = b * 512 + threadIdx.x;
    int idx1 = idx0 + 256;
    if (idx0 < n) data[idx0] += carry;
    if (idx1 < n) data[idx1] += carry;
}
)";

} // namespace

int main(int argc, char** argv) {
    using namespace native_app;

    const std::string json_out = get_arg(argc, argv, "--json");
    const std::string dev_name = init_cuda_device();

    constexpr int NBODY = 16384;
    constexpr float kEps2 = 1e-3f;
    constexpr float kDt = 0.005f;
    constexpr int NSCAN = 1048576; /* 1 << 20 */
    constexpr int NBINS = 256;

    std::printf("=== [App 5/5] 16K 3D N-Body + 1M Parallel Prefix Scan & 256-Bin Histogram ===\n");
    std::printf("  Device: %s\n", dev_name.c_str());

    /* 1. Compile all 4 CUDA C++ kernels via NVRTC */
    double nvrtc_ms = 0.0;
    std::string ptx = compile_nvrtc_ptx(kNbodyScanNvrtcSource, "app_nbody_scan.cu", &nvrtc_ms);
    CUmodule mod = nullptr;
    CUfunction fn_nbody = nullptr, fn_hist = nullptr, fn_scan = nullptr, fn_add_off = nullptr;
    CHECK_CU(cuModuleLoadData(&mod, ptx.c_str()));
    CHECK_CU(cuModuleGetFunction(&fn_nbody,   mod, "nbody_tiled_step"));
    CHECK_CU(cuModuleGetFunction(&fn_hist,    mod, "histogram_256_privatized"));
    CHECK_CU(cuModuleGetFunction(&fn_scan,    mod, "blelloch_scan_block512"));
    CHECK_CU(cuModuleGetFunction(&fn_add_off, mod, "scan_add_block_offsets"));

    /* =====================================================================
     * PART A: 16,384-Body 3D Gravitational Force Integrator
     * ===================================================================== */
    std::vector<Float4> h_pos(NBODY), h_vel(NBODY);
    std::mt19937 rng(7771337u);
    std::normal_distribution<float> pos_dist(0.0f, 1.5f);
    std::uniform_real_distribution<float> mass_dist(0.5f, 2.5f);
    std::uniform_real_distribution<float> vel_dist(-0.1f, 0.1f);
    for (int i = 0; i < NBODY; ++i) {
        h_pos[i] = { pos_dist(rng), pos_dist(rng), pos_dist(rng), mass_dist(rng) };
        h_vel[i] = { vel_dist(rng), vel_dist(rng), vel_dist(rng), 0.0f };
    }

    Float4 *d_pos_in = nullptr, *d_vel_in = nullptr, *d_acc_out = nullptr, *d_pos_out = nullptr, *d_vel_out = nullptr;
    CHECK_CUDA(cudaMalloc((void**)&d_pos_in,  NBODY * sizeof(Float4)));
    CHECK_CUDA(cudaMalloc((void**)&d_vel_in,  NBODY * sizeof(Float4)));
    CHECK_CUDA(cudaMalloc((void**)&d_acc_out, NBODY * sizeof(Float4)));
    CHECK_CUDA(cudaMalloc((void**)&d_pos_out, NBODY * sizeof(Float4)));
    CHECK_CUDA(cudaMalloc((void**)&d_vel_out, NBODY * sizeof(Float4)));
    CHECK_CUDA(cudaMemcpy(d_pos_in, h_pos.data(), NBODY * sizeof(Float4), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_vel_in, h_vel.data(), NBODY * sizeof(Float4), cudaMemcpyHostToDevice));

    int arg_nb = NBODY;
    float arg_eps2 = kEps2, arg_dt = kDt;
    void* nbody_args[] = {
        &d_pos_in, &d_vel_in, &d_acc_out, &d_pos_out, &d_vel_out,
        &arg_nb, &arg_eps2, &arg_dt
    };
    const unsigned nb_block = 256;
    const unsigned nb_grid = NBODY / nb_block; /* 64 */

    /* Warmup + read back step-1 accelerations & integrated positions */
    for (int i = 0; i < 3; ++i) {
        CHECK_CU(cuLaunchKernel(fn_nbody, nb_grid, 1, 1, nb_block, 1, 1, 0, nullptr, nbody_args, nullptr));
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<Float4> h_acc_gpu(NBODY), h_pos_gpu(NBODY);
    CHECK_CUDA(cudaMemcpy(h_acc_gpu.data(), d_acc_out, NBODY * sizeof(Float4), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_pos_gpu.data(), d_pos_out, NBODY * sizeof(Float4), cudaMemcpyDeviceToHost));

    /* Timed N-Body throughput benchmark */
    constexpr int kNbodyIters = 25;
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));

    WallTimer nbody_wall;
    CHECK_CUDA(cudaEventRecord(ev0, nullptr));
    for (int i = 0; i < kNbodyIters; ++i) {
        CHECK_CU(cuLaunchKernel(fn_nbody, nb_grid, 1, 1, nb_block, 1, 1, 0, nullptr, nbody_args, nullptr));
    }
    CHECK_CUDA(cudaEventRecord(ev1, nullptr));
    CHECK_CUDA(cudaEventSynchronize(ev1));
    CHECK_CUDA(cudaDeviceSynchronize());
    double nbody_wall_ms = nbody_wall.elapsed_ms() / kNbodyIters;
    float nbody_evt_ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&nbody_evt_ms, ev0, ev1));
    double nbody_ms = (nbody_evt_ms > 0.0f) ? (double(nbody_evt_ms) / kNbodyIters) : nbody_wall_ms;
    const double interactions = double(NBODY) * double(NBODY);
    const double ginteractions_per_s = (interactions / (nbody_ms * 1e-3)) / 1e9;
    const double nbody_gflops = ginteractions_per_s * 20.0; /* 20 FLOPs per pair interaction */

    /* CPU FP64 Reference across 1,024 stratified sample bodies (stride 16 across all 16,384 bodies) */
    constexpr int kSampleStride = 16;
    int num_samples = 0;
    double max_acc_rel_err = 0.0;
    double max_pos_rel_err = 0.0;
    for (int i = 0; i < NBODY; i += kSampleStride) {
        ++num_samples;
        double px = h_pos[i].x, py = h_pos[i].y, pz = h_pos[i].z;
        double ax = 0.0, ay = 0.0, az = 0.0;
        for (int j = 0; j < NBODY; ++j) {
            double dx = double(h_pos[j].x) - px;
            double dy = double(h_pos[j].y) - py;
            double dz = double(h_pos[j].z) - pz;
            double d2 = dx * dx + dy * dy + dz * dz + double(kEps2);
            double inv_d = 1.0 / std::sqrt(d2);
            double s = double(h_pos[j].w) * inv_d * inv_d * inv_d;
            ax += dx * s;
            ay += dy * s;
            az += dz * s;
        }
        double gax = h_acc_gpu[i].x, gay = h_acc_gpu[i].y, gaz = h_acc_gpu[i].z;
        double diff_norm = std::sqrt((gax - ax) * (gax - ax) + (gay - ay) * (gay - ay) + (gaz - az) * (gaz - az));
        double ref_norm  = std::max(1e-6, std::sqrt(ax * ax + ay * ay + az * az));
        max_acc_rel_err = std::max(max_acc_rel_err, diff_norm / ref_norm);

        double vx = double(h_vel[i].x) + ax * double(kDt);
        double vy = double(h_vel[i].y) + ay * double(kDt);
        double vz = double(h_vel[i].z) + az * double(kDt);
        double npx = px + vx * double(kDt);
        double npy = py + vy * double(kDt);
        double npz = pz + vz * double(kDt);
        double p_diff = std::sqrt(
            (double(h_pos_gpu[i].x) - npx) * (double(h_pos_gpu[i].x) - npx) +
            (double(h_pos_gpu[i].y) - npy) * (double(h_pos_gpu[i].y) - npy) +
            (double(h_pos_gpu[i].z) - npz) * (double(h_pos_gpu[i].z) - npz));
        double p_norm = std::max(1.0, std::sqrt(npx * npx + npy * npy + npz * npz));
        max_pos_rel_err = std::max(max_pos_rel_err, p_diff / p_norm);
    }

    /* =====================================================================
     * PART B: 1,048,576-Element 256-Bin Atomic Histogram + Blelloch Scan
     * ===================================================================== */
    std::vector<uint32_t> h_hist_in(NSCAN);
    std::vector<uint32_t> h_scan_in(NSCAN);
    /* Max value <= 1024 so 1,048,576 sum <= 1.07e9 (strictly fits in exact uint32_t without wrap) */
    std::uniform_int_distribution<uint32_t> val_dist(0u, 511u);
    for (int i = 0; i < NSCAN; ++i) {
        uint32_t v = val_dist(rng);
        /* Non-uniform distribution across 256 bins */
        uint32_t skew_bin = ((v * v + uint32_t(i) * 7u) >> 2) & 255u;
        h_hist_in[i] = skew_bin | (v << 8);
        h_scan_in[i] = v;
    }

    /* CPU Exact Integer References */
    std::vector<uint32_t> ref_hist(NBINS, 0u);
    for (int i = 0; i < NSCAN; ++i) {
        ref_hist[h_hist_in[i] & 255u] += 1u;
    }
    std::vector<uint32_t> ref_hist_cdf(NBINS, 0u);
    {
        uint32_t run = 0u;
        for (int b = 0; b < NBINS; ++b) {
            run += ref_hist[b];
            ref_hist_cdf[b] = run;
        }
    }
    std::vector<uint32_t> ref_scan(NSCAN, 0u);
    {
        uint32_t run = 0u;
        for (int i = 0; i < NSCAN; ++i) {
            run += h_scan_in[i];
            ref_scan[i] = run;
        }
    }

    uint32_t *d_hist_in = nullptr, *d_bins = nullptr, *d_bins_cdf = nullptr;
    uint32_t *d_scan_in = nullptr, *d_scan_out = nullptr;
    uint32_t *d_lvl1_sums = nullptr, *d_lvl1_scanned = nullptr;
    uint32_t *d_lvl2_sums = nullptr, *d_lvl2_scanned = nullptr;

    constexpr int LVL1_BLOCKS = NSCAN / 512; /* 2048 */
    constexpr int LVL2_BLOCKS = (LVL1_BLOCKS + 511) / 512; /* 4 */

    CHECK_CUDA(cudaMalloc((void**)&d_hist_in,      NSCAN * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc((void**)&d_bins,         NBINS * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc((void**)&d_bins_cdf,     NBINS * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc((void**)&d_scan_in,      NSCAN * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc((void**)&d_scan_out,     NSCAN * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc((void**)&d_lvl1_sums,    LVL1_BLOCKS * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc((void**)&d_lvl1_scanned, LVL1_BLOCKS * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc((void**)&d_lvl2_sums,    LVL2_BLOCKS * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc((void**)&d_lvl2_scanned, LVL2_BLOCKS * sizeof(uint32_t)));

    CHECK_CUDA(cudaMemcpy(d_hist_in, h_hist_in.data(), NSCAN * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_scan_in, h_scan_in.data(), NSCAN * sizeof(uint32_t), cudaMemcpyHostToDevice));

    auto run_hist_and_scan = [&]() {
        /* 1) 256-bin privatized atomicAdd histogram over 1,048,576 items */
        CHECK_CUDA(cudaMemset(d_bins, 0, NBINS * sizeof(uint32_t)));
        int n_items = NSCAN;
        void* h_args[] = { &d_hist_in, &d_bins, &n_items };
        CHECK_CU(cuLaunchKernel(fn_hist, 256, 1, 1, 256, 1, 1, 0, nullptr, h_args, nullptr));

        /* 2) Single-block Blelloch scan over the 256 histogram bins -> CDF */
        int n_bins = NBINS, zero_flag = 0, one_flag = 1;
        uint32_t* null_sums = d_lvl2_sums;
        void* cdf_args[] = { &d_bins, &d_bins_cdf, &null_sums, &n_bins, &zero_flag };
        CHECK_CU(cuLaunchKernel(fn_scan, 1, 1, 1, 256, 1, 1, 0, nullptr, cdf_args, nullptr));

        /* 3) Hierarchical 3-level Blelloch scan over 1,048,576 elements (2048 -> 4 -> 1) */
        void* s1_args[] = { &d_scan_in, &d_scan_out, &d_lvl1_sums, &n_items, &one_flag };
        CHECK_CU(cuLaunchKernel(fn_scan, LVL1_BLOCKS, 1, 1, 256, 1, 1, 0, nullptr, s1_args, nullptr));

        int n_lvl1 = LVL1_BLOCKS;
        void* s2_args[] = { &d_lvl1_sums, &d_lvl1_scanned, &d_lvl2_sums, &n_lvl1, &one_flag };
        CHECK_CU(cuLaunchKernel(fn_scan, LVL2_BLOCKS, 1, 1, 256, 1, 1, 0, nullptr, s2_args, nullptr));

        int n_lvl2 = LVL2_BLOCKS;
        void* s3_args[] = { &d_lvl2_sums, &d_lvl2_scanned, &null_sums, &n_lvl2, &zero_flag };
        CHECK_CU(cuLaunchKernel(fn_scan, 1, 1, 1, 256, 1, 1, 0, nullptr, s3_args, nullptr));

        void* add2_args[] = { &d_lvl1_scanned, &d_lvl2_scanned, &n_lvl1 };
        CHECK_CU(cuLaunchKernel(fn_add_off, LVL2_BLOCKS, 1, 1, 256, 1, 1, 0, nullptr, add2_args, nullptr));

        void* add1_args[] = { &d_scan_out, &d_lvl1_scanned, &n_items };
        CHECK_CU(cuLaunchKernel(fn_add_off, LVL1_BLOCKS, 1, 1, 256, 1, 1, 0, nullptr, add1_args, nullptr));
    };

    /* Warmup + read back exact integers */
    for (int i = 0; i < 3; ++i) run_hist_and_scan();
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<uint32_t> got_hist(NBINS), got_cdf(NBINS), got_scan(NSCAN);
    CHECK_CUDA(cudaMemcpy(got_hist.data(), d_bins,     NBINS * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(got_cdf.data(),  d_bins_cdf, NBINS * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(got_scan.data(), d_scan_out, NSCAN * sizeof(uint32_t), cudaMemcpyDeviceToHost));

    uint64_t hist_diff_count = 0, cdf_diff_count = 0, scan_diff_count = 0;
    uint32_t max_int_diff = 0;
    for (int b = 0; b < NBINS; ++b) {
        if (got_hist[b] != ref_hist[b]) {
            ++hist_diff_count;
            max_int_diff = std::max(max_int_diff, (got_hist[b] > ref_hist[b]) ? (got_hist[b] - ref_hist[b]) : (ref_hist[b] - got_hist[b]));
        }
        if (got_cdf[b] != ref_hist_cdf[b]) {
            ++cdf_diff_count;
            max_int_diff = std::max(max_int_diff, (got_cdf[b] > ref_hist_cdf[b]) ? (got_cdf[b] - ref_hist_cdf[b]) : (ref_hist_cdf[b] - got_cdf[b]));
        }
    }
    for (int i = 0; i < NSCAN; ++i) {
        if (got_scan[i] != ref_scan[i]) {
            ++scan_diff_count;
            max_int_diff = std::max(max_int_diff, (got_scan[i] > ref_scan[i]) ? (got_scan[i] - ref_scan[i]) : (ref_scan[i] - got_scan[i]));
        }
    }

    /* Timed Histogram + 1M Scan benchmark */
    constexpr int kScanIters = 50;
    WallTimer scan_wall;
    CHECK_CUDA(cudaEventRecord(ev0, nullptr));
    for (int i = 0; i < kScanIters; ++i) {
        run_hist_and_scan();
    }
    CHECK_CUDA(cudaEventRecord(ev1, nullptr));
    CHECK_CUDA(cudaEventSynchronize(ev1));
    CHECK_CUDA(cudaDeviceSynchronize());
    double scan_wall_ms = scan_wall.elapsed_ms() / kScanIters;
    float scan_evt_ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&scan_evt_ms, ev0, ev1));
    double hist_scan_ms = (scan_evt_ms > 0.0f) ? (double(scan_evt_ms) / kScanIters) : scan_wall_ms;
    const double scan_melems_per_s = (double(NSCAN) / (hist_scan_ms * 1e-3)) / 1e6;

    const bool exact_zero_int_diff = (hist_diff_count == 0) && (cdf_diff_count == 0) &&
                                     (scan_diff_count == 0) && (max_int_diff == 0) &&
                                     (got_cdf[NBINS - 1] == uint32_t(NSCAN));
    const bool pass = (max_acc_rel_err < 1e-4) && (max_pos_rel_err < 1e-4) &&
                      exact_zero_int_diff && std::isfinite(ginteractions_per_s) && (ginteractions_per_s > 0.0);

    std::printf("  NVRTC Compile       : %.2f ms\n", nvrtc_ms);
    std::printf("  16K N-Body Step     : %.4f ms/step -> %.2f GInteractions/s (%.2f GFLOPS)\n",
                nbody_ms, ginteractions_per_s, nbody_gflops);
    std::printf("  N-Body Max Rel Err  : acc=%.3e, pos=%.3e across %d sample bodies (< 1.00e-04)\n",
                max_acc_rel_err, max_pos_rel_err, num_samples);
    std::printf("  1M Hist + PrefixScan: %.4f ms/iter -> %.2f M elements/s\n",
                hist_scan_ms, scan_melems_per_s);
    std::printf("  Exact Integer Diff  : max_diff=%u (hist_errs=%llu, cdf_errs=%llu, scan_errs=%llu, cdf_total=%u)\n",
                max_int_diff,
                (unsigned long long)hist_diff_count,
                (unsigned long long)cdf_diff_count,
                (unsigned long long)scan_diff_count,
                got_cdf[NBINS - 1]);
    std::printf("  Result              : %s\n", pass ? "PASS" : "FAIL");

    std::ostringstream js;
    js << std::fixed << std::setprecision(4);
    js << "{\n"
       << "  \"app\": \"app_nbody_scan\",\n"
       << "  \"title\": \"16K 3D Gravitational N-Body + 1M Blelloch Prefix-Sum & 256-Bin Atomic Histogram\",\n"
       << "  \"status\": \"" << (pass ? "PASS" : "FAIL") << "\",\n"
       << "  \"device\": \"" << json_escape(dev_name) << "\",\n"
       << "  \"num_bodies\": " << NBODY << ",\n"
       << "  \"sampled_bodies_verified\": " << num_samples << ",\n"
       << "  \"scan_elements\": " << NSCAN << ",\n"
       << "  \"histogram_bins\": " << NBINS << ",\n"
       << "  \"nvrtc_compile_ms\": " << nvrtc_ms << ",\n"
       << "  \"nbody_ms_per_step\": " << nbody_ms << ",\n"
       << "  \"ginteractions_per_s\": " << ginteractions_per_s << ",\n"
       << "  \"nbody_gflops\": " << nbody_gflops << ",\n"
       << std::scientific << std::setprecision(6)
       << "  \"nbody_acc_rel_err\": " << max_acc_rel_err << ",\n"
       << "  \"nbody_pos_rel_err\": " << max_pos_rel_err << ",\n"
       << std::fixed << std::setprecision(4)
       << "  \"hist_scan_ms_per_iter\": " << hist_scan_ms << ",\n"
       << "  \"scan_melems_per_s\": " << scan_melems_per_s << ",\n"
       << "  \"max_integer_diff\": " << max_int_diff << ",\n"
       << "  \"hist_mismatches\": " << hist_diff_count << ",\n"
       << "  \"cdf_mismatches\": " << cdf_diff_count << ",\n"
       << "  \"scan_mismatches\": " << scan_diff_count << ",\n"
       << "  \"cdf_final_total\": " << got_cdf[NBINS - 1] << "\n"
       << "}\n";
    if (!write_text_file(json_out, js.str())) return 2;

    CHECK_CUDA(cudaEventDestroy(ev0));
    CHECK_CUDA(cudaEventDestroy(ev1));
    for (void* p : { (void*)d_pos_in, (void*)d_vel_in, (void*)d_acc_out, (void*)d_pos_out, (void*)d_vel_out,
                     (void*)d_hist_in, (void*)d_bins, (void*)d_bins_cdf, (void*)d_scan_in, (void*)d_scan_out,
                     (void*)d_lvl1_sums, (void*)d_lvl1_scanned, (void*)d_lvl2_sums, (void*)d_lvl2_scanned }) {
        if (p) CHECK_CUDA(cudaFree(p));
    }
    CHECK_CU(cuModuleUnload(mod));

    return pass ? 0 : 1;
}
