/*
 * app_3dgs_rasterizer.cpp
 * Frontier Native C++/NVRTC CUDA 3D Gaussian Splatting Rasterizer for Intel Arc A770
 *
 * Pure GPU 5-stage Kerbl et al. (SIGGRAPH 2023) 3DGS Pipeline (live NVRTC -> OpenCL -> DG2):
 *   1. preprocess_gaussians : 32,768 3D Gaussians (pos, 3D scale, quat -> 3D cov -> EWA 2D conic)
 *                             + 3-sigma screen-space bounding radius & 16x16 tile bbox
 *   2. gpu_radix_sort       : 4-pass 8-bit stable GPU radix sort by view-space depth (IEEE uint32)
 *   3. bin_tiles            : 16x16 (256 tiles) exact front-to-back compacted tile lists via SLM scan
 *   4. rasterize_tiles      : __shared__ memory batched alpha-compositing rasterizer (256x256 RGB)
 *   5. Verification & PNG   : CPU float32 reference check (MAE < 1e-3, PSNR > 65 dB),
 *                             direct uncompressed PNG output (3dgs_native_256.png), FPS & M splats/s
 */

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {

// =========================================================================
// Minimal clean-room CUDA / Driver / NVRTC ABI declarations
// =========================================================================
using cudaError_t = int;
using CUresult = int;
using CUmodule = void*;
using CUfunction = void*;
using CUstream = void*;
using cudaStream_t = void*;
using nvrtcProgram = void*;
using nvrtcResult = int;

constexpr int CUDA_SUCCESS_VAL = 0;
constexpr int NVRTC_SUCCESS_VAL = 0;
constexpr int cudaMemcpyHostToDevice = 1;
constexpr int cudaMemcpyDeviceToHost = 2;

extern "C" {
cudaError_t __cdecl cudaMalloc(void** devPtr, size_t size);
cudaError_t __cdecl cudaFree(void* devPtr);
cudaError_t __cdecl cudaMemcpy(void* dst, const void* src, size_t count, int kind);
cudaError_t __cdecl cudaDeviceSynchronize(void);
const char* __cdecl cudaGetErrorString(cudaError_t error);

CUresult __cdecl cuInit(unsigned int Flags);
CUresult __cdecl cuModuleLoadData(CUmodule* module, const void* image);
CUresult __cdecl cuModuleGetFunction(CUfunction* hfunc, CUmodule hmod, const char* name);
CUresult __cdecl cuModuleUnload(CUmodule hmod);
CUresult __cdecl cuLaunchKernel(CUfunction f,
                                unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                                unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                                unsigned int sharedMemBytes, CUstream hStream,
                                void** kernelParams, void** extra);

nvrtcResult __cdecl nvrtcCreateProgram(nvrtcProgram* prog, const char* src, const char* name,
                                       int numHeaders, const char* const* headers, const char* const* includeNames);
nvrtcResult __cdecl nvrtcCompileProgram(nvrtcProgram prog, int numOptions, const char* const* options);
nvrtcResult __cdecl nvrtcGetPTXSize(nvrtcProgram prog, size_t* ptxSizeRet);
nvrtcResult __cdecl nvrtcGetPTX(nvrtcProgram prog, char* ptx);
nvrtcResult __cdecl nvrtcGetProgramLogSize(nvrtcProgram prog, size_t* logSizeRet);
nvrtcResult __cdecl nvrtcGetProgramLog(nvrtcProgram prog, char* log);
nvrtcResult __cdecl nvrtcDestroyProgram(nvrtcProgram* prog);
}

#define CHECK_CUDA(expr) do { \
    cudaError_t _e = (expr); \
    if (_e != CUDA_SUCCESS_VAL) { \
        std::fprintf(stderr, "[CUDA FAIL] %s -> %d (%s)\n", #expr, _e, cudaGetErrorString(_e)); \
        return 1; \
    } \
} while (0)

#define CHECK_CU(expr) do { \
    CUresult _e = (expr); \
    if (_e != CUDA_SUCCESS_VAL) { \
        std::fprintf(stderr, "[CU FAIL] %s -> %d\n", #expr, _e); \
        return 1; \
    } \
} while (0)

// =========================================================================
// Problem constants
// =========================================================================
constexpr int kNumGaussians = 32768;
constexpr int kWidth = 256;
constexpr int kHeight = 256;
constexpr int kTileSize = 16;
constexpr int kTilesX = (kWidth + kTileSize - 1) / kTileSize;   // 16
constexpr int kTilesY = (kHeight + kTileSize - 1) / kTileSize;  // 16
constexpr int kNumTiles = kTilesX * kTilesY;                    // 256
constexpr int kRadixBlockItems = 512;
constexpr int kRadixBlocks = kNumGaussians / kRadixBlockItems;  // 64
constexpr int kMaxPerTile = kNumGaussians;                      // zero-overflow guarantee

constexpr float kFx = 230.0f;
constexpr float kFy = 230.0f;
constexpr float kCx = 128.0f;
constexpr float kCy = 128.0f;
constexpr float kBgR = 0.03f;
constexpr float kBgG = 0.04f;
constexpr float kBgB = 0.08f;

struct alignas(8) Float2 { float x, y; };
struct alignas(16) Float4 { float x, y, z, w; };
struct alignas(16) Int4 { int x, y, z, w; };

// =========================================================================
// Live NVRTC CUDA C++ 3DGS Rasterizer Kernels
// =========================================================================
static const char* k3dgsNvrtcSource = R"(
extern "C" __global__ void preprocess_gaussians(
    const float4* __restrict__ positions,
    const float4* __restrict__ scales,
    const float4* __restrict__ quats,
    const float4* __restrict__ colors,
    const float*  __restrict__ opacities,
    float2*       __restrict__ screen_xy,
    float4*       __restrict__ conic_opacity,
    float4*       __restrict__ rgb_out,
    int4*         __restrict__ tile_bbox,
    unsigned int* __restrict__ sort_keys,
    unsigned int* __restrict__ sort_vals,
    int num_gaussians,
    int width,
    int height,
    int tiles_x,
    int tiles_y,
    float fx,
    float fy,
    float cx,
    float cy,
    float r00, float r01, float r02,
    float r10, float r11, float r12,
    float r20, float r21, float r22,
    float tx_cam, float ty_cam, float tz_cam)
{
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= num_gaussians) return;

    float4 p = positions[idx];
    float vx = r00 * p.x + r01 * p.y + r02 * p.z + tx_cam;
    float vy = r10 * p.x + r11 * p.y + r12 * p.z + ty_cam;
    float vz = r20 * p.x + r21 * p.y + r22 * p.z + tz_cam;

    // Default: culled (sorts to end with 0xFFFFFFFFu)
    sort_keys[idx] = 0xFFFFFFFFu;
    sort_vals[idx] = (unsigned int)idx;
    tile_bbox[idx] = make_int4(0, 0, 0, 0);

    if (vz <= 0.25f) return;

    // Normalized quaternion -> 3x3 rotation R_g
    float4 q = quats[idx];
    float qlen = sqrtf(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
    if (qlen < 1e-8f) return;
    float inv_q = 1.0f / qlen;
    float qw = q.x * inv_q;
    float qx = q.y * inv_q;
    float qy = q.z * inv_q;
    float qz = q.w * inv_q;

    float g00 = 1.0f - 2.0f * (qy * qy + qz * qz);
    float g01 = 2.0f * (qx * qy - qw * qz);
    float g02 = 2.0f * (qx * qz + qw * qy);
    float g10 = 2.0f * (qx * qy + qw * qz);
    float g11 = 1.0f - 2.0f * (qx * qx + qz * qz);
    float g12 = 2.0f * (qy * qz - qw * qx);
    float g20 = 2.0f * (qx * qz - qw * qy);
    float g21 = 2.0f * (qy * qz + qw * qx);
    float g22 = 1.0f - 2.0f * (qx * qx + qy * qy);

    // M = R_g * diag(s)
    float4 s = scales[idx];
    float m00 = g00 * s.x, m01 = g01 * s.y, m02 = g02 * s.z;
    float m10 = g10 * s.x, m11 = g11 * s.y, m12 = g12 * s.z;
    float m20 = g20 * s.x, m21 = g21 * s.y, m22 = g22 * s.z;

    // 3D covariance in world space (symmetric)
    float c00 = m00 * m00 + m01 * m01 + m02 * m02;
    float c01 = m00 * m10 + m01 * m11 + m02 * m12;
    float c02 = m00 * m20 + m01 * m21 + m02 * m22;
    float c11 = m10 * m10 + m11 * m11 + m12 * m12;
    float c12 = m10 * m20 + m11 * m21 + m12 * m22;
    float c22 = m20 * m20 + m21 * m21 + m22 * m22;

    // Transform covariance to camera space: W * Cov3D * W^T
    float w00 = r00 * c00 + r01 * c01 + r02 * c02;
    float w01 = r00 * c01 + r01 * c11 + r02 * c12;
    float w02 = r00 * c02 + r01 * c12 + r02 * c22;
    float w10 = r10 * c00 + r11 * c01 + r12 * c02;
    float w11 = r10 * c01 + r11 * c11 + r12 * c12;
    float w12 = r10 * c02 + r11 * c12 + r12 * c22;
    float w20 = r20 * c00 + r21 * c01 + r22 * c02;
    float w21 = r20 * c01 + r21 * c11 + r22 * c12;
    float w22 = r20 * c02 + r21 * c12 + r22 * c22;

    float v00 = w00 * r00 + w01 * r01 + w02 * r02;
    float v01 = w00 * r10 + w01 * r11 + w02 * r12;
    float v02 = w00 * r20 + w01 * r21 + w02 * r22;
    float v11 = w10 * r10 + w11 * r11 + w12 * r12;
    float v12 = w10 * r20 + w11 * r21 + w12 * r22;
    float v22 = w20 * r20 + w21 * r21 + w22 * r22;

    // EWA projection Jacobian J (2x3)
    float tan_fovx = (float)width * 0.5f / fx;
    float tan_fovy = (float)height * 0.5f / fy;
    float limx = 1.3f * tan_fovx;
    float limy = 1.3f * tan_fovy;
    float inv_z = 1.0f / vz;
    float inv_z2 = inv_z * inv_z;
    float tx = fminf(limx, fmaxf(-limx, vx * inv_z)) * vz;
    float ty = fminf(limy, fmaxf(-limy, vy * inv_z)) * vz;

    float j00 = fx * inv_z;
    float j02 = -fx * tx * inv_z2;
    float j11 = fy * inv_z;
    float j12 = -fy * ty * inv_z2;

    // cov2d = J * V * J^T + 0.3 * I (low-pass AA filter)
    float t00 = j00 * v00 + j02 * v02;
    float t01 = j00 * v01 + j02 * v12;
    float t02 = j00 * v02 + j02 * v22;
    float t10 = j11 * v01 + j12 * v02;
    float t11 = j11 * v11 + j12 * v12;
    float t12 = j11 * v12 + j12 * v22;

    float a = t00 * j00 + t02 * j02 + 0.3f;
    float b = t01 * j11 + t02 * j12;
    float c = t11 * j11 + t12 * j12 + 0.3f;
    (void)t10;

    float det = a * c - b * b;
    if (det <= 1e-6f) return;

    float inv_det = 1.0f / det;
    float conic_x = c * inv_det;
    float conic_y = -b * inv_det;
    float conic_z = a * inv_det;

    float mid = 0.5f * (a + c);
    float disc = sqrtf(fmaxf(0.1f, mid * mid - det));
    float lambda_max = mid + disc;
    float radius_f = ceilf(3.0f * sqrtf(lambda_max));
    if (radius_f < 1.0f) radius_f = 1.0f;
    if (radius_f > 32.0f) radius_f = 32.0f;

    float ux = fx * vx * inv_z + cx;
    float uy = fy * vy * inv_z + cy;

    int tx0 = (int)floorf((ux - radius_f) * 0.0625f);
    int tx1 = (int)floorf((ux + radius_f) * 0.0625f) + 1;
    int ty0 = (int)floorf((uy - radius_f) * 0.0625f);
    int ty1 = (int)floorf((uy + radius_f) * 0.0625f) + 1;

    if (tx0 < 0) tx0 = 0;
    if (ty0 < 0) ty0 = 0;
    if (tx1 > tiles_x) tx1 = tiles_x;
    if (ty1 > tiles_y) ty1 = tiles_y;
    if (tx0 >= tx1 || ty0 >= ty1) return;

    float op = opacities[idx];
    if (op < (1.0f / 255.0f)) return;

    screen_xy[idx] = make_float2(ux, uy);
    conic_opacity[idx] = make_float4(conic_x, conic_y, conic_z, op);
    rgb_out[idx] = colors[idx];
    tile_bbox[idx] = make_int4(tx0, ty0, tx1, ty1);

    // Since vz > 0.25f, IEEE-754 float bits are strictly monotonic ascending with depth
    union { float f; unsigned int u; } zbits;
    zbits.f = vz;
    sort_keys[idx] = zbits.u;
    sort_vals[idx] = (unsigned int)idx;
}

/* -------------------------------------------------------------------------
 * 4-Pass 8-Bit Stable GPU Radix Sort (N = 32,768 = 64 blocks * 512 items)
 * ------------------------------------------------------------------------- */
extern "C" __global__ void radix_hist(
    const unsigned int* __restrict__ keys,
    unsigned int* __restrict__ block_hist,
    int shift,
    int num_blocks)
{
    __shared__ unsigned int sh_hist[256];
    int tid = (int)threadIdx.x;
    int bid = (int)blockIdx.x;

    sh_hist[tid] = 0u;
    __syncthreads();

    int base = bid * 512;
    unsigned int d0 = (keys[base + tid] >> shift) & 255u;
    unsigned int d1 = (keys[base + tid + 256] >> shift) & 255u;
    atomicAdd(&sh_hist[d0], 1u);
    atomicAdd(&sh_hist[d1], 1u);
    __syncthreads();

    block_hist[tid * num_blocks + bid] = sh_hist[tid];
}

extern "C" __global__ void radix_scan(
    const unsigned int* __restrict__ block_hist,
    unsigned int* __restrict__ block_offsets,
    int num_blocks)
{
    __shared__ unsigned int sh_buf[256];
    __shared__ unsigned int sh_tmp[256];
    int d = (int)threadIdx.x;

    unsigned int running = 0u;
    int row = d * num_blocks;
    for (int b = 0; b < num_blocks; ++b) {
        unsigned int c = block_hist[row + b];
        block_offsets[row + b] = running;
        running += c;
    }
    sh_buf[d] = running;
    __syncthreads();

    // Inclusive Hillis-Steele scan across 256 digit totals
    for (int step = 1; step < 256; step <<= 1) {
        unsigned int v = sh_buf[d];
        if (d >= step) v += sh_buf[d - step];
        sh_tmp[d] = v;
        __syncthreads();
        sh_buf[d] = sh_tmp[d];
        __syncthreads();
    }

    unsigned int digit_base = (d == 0) ? 0u : sh_buf[d - 1];
    for (int b = 0; b < num_blocks; ++b) {
        block_offsets[row + b] += digit_base;
    }
}

extern "C" __global__ void radix_scatter(
    const unsigned int* __restrict__ keys_in,
    const unsigned int* __restrict__ vals_in,
    const unsigned int* __restrict__ block_offsets,
    unsigned int* __restrict__ keys_out,
    unsigned int* __restrict__ vals_out,
    int shift,
    int num_blocks)
{
    __shared__ unsigned int sh_keys[512];
    __shared__ unsigned int sh_vals[512];
    __shared__ unsigned int sh_digits[512];

    int tid = (int)threadIdx.x;
    int bid = (int)blockIdx.x;
    int base = bid * 512;

    unsigned int k0 = keys_in[base + tid];
    unsigned int k1 = keys_in[base + tid + 256];
    sh_keys[tid] = k0;
    sh_keys[tid + 256] = k1;
    sh_vals[tid] = vals_in[base + tid];
    sh_vals[tid + 256] = vals_in[base + tid + 256];
    sh_digits[tid] = (k0 >> shift) & 255u;
    sh_digits[tid + 256] = (k1 >> shift) & 255u;
    __syncthreads();

    // Thread tid handles digit `tid` strictly in order 0..511 -> 100% stable!
    unsigned int pos = block_offsets[tid * num_blocks + bid];
    unsigned int target = (unsigned int)tid;
    for (int i = 0; i < 512; ++i) {
        if (sh_digits[i] == target) {
            keys_out[pos] = sh_keys[i];
            vals_out[pos] = sh_vals[i];
            ++pos;
        }
    }
}

/* -------------------------------------------------------------------------
 * Exact Front-to-Back Tile Binning (256 tiles, 256 threads/tile)
 * ------------------------------------------------------------------------- */
extern "C" __global__ void bin_tiles(
    const unsigned int* __restrict__ sorted_keys,
    const unsigned int* __restrict__ sorted_vals,
    const int4*         __restrict__ tile_bbox,
    unsigned int*       __restrict__ tile_lists,
    int*                __restrict__ tile_counts,
    int num_gaussians,
    int tiles_x,
    int max_per_tile)
{
    __shared__ int sh_scan[256];
    __shared__ int sh_tmp[256];
    __shared__ unsigned int sh_gid[256];
    __shared__ int sh_hit[256];
    __shared__ int sh_done;

    int tid = (int)threadIdx.x;
    int tile_id = (int)blockIdx.x;
    int tx = tile_id % tiles_x;
    int ty = tile_id / tiles_x;

    unsigned int out_base = (unsigned int)(tile_id * max_per_tile);
    int count = 0;

    for (int base = 0; base < num_gaussians; base += 256) {
        int pos = base + tid;
        if (tid == 0) {
            sh_done = (sorted_keys[base] == 0xFFFFFFFFu) ? 1 : 0;
        }
        __syncthreads();
        if (sh_done != 0) break;

        int hit = 0;
        unsigned int gid = 0u;
        if (pos < num_gaussians && sorted_keys[pos] != 0xFFFFFFFFu) {
            gid = sorted_vals[pos];
            int4 bb = tile_bbox[gid];
            if (tx >= bb.x && tx < bb.z && ty >= bb.y && ty < bb.w) {
                hit = 1;
            }
        }
        sh_hit[tid] = hit;
        sh_scan[tid] = hit;
        sh_gid[tid] = gid;
        __syncthreads();

        // Inclusive prefix sum across 256 lanes
        for (int step = 1; step < 256; step <<= 1) {
            int v = sh_scan[tid];
            if (tid >= step) v += sh_scan[tid - step];
            sh_tmp[tid] = v;
            __syncthreads();
            sh_scan[tid] = sh_tmp[tid];
            __syncthreads();
        }

        if (hit != 0) {
            int local_idx = sh_scan[tid] - 1;
            if (count + local_idx < max_per_tile) {
                tile_lists[out_base + (unsigned int)(count + local_idx)] = sh_gid[tid];
            }
        }
        count += sh_scan[255];
        __syncthreads();
    }

    if (tid == 0) {
        tile_counts[tile_id] = (count < max_per_tile) ? count : max_per_tile;
    }
}

/* -------------------------------------------------------------------------
 * Shared-Memory Batched Alpha-Compositing Rasterizer (16x16 tiles, 256x256)
 * ------------------------------------------------------------------------- */
extern "C" __global__ void rasterize_tiles(
    const unsigned int* __restrict__ tile_lists,
    const int*          __restrict__ tile_counts,
    const float2*       __restrict__ screen_xy,
    const float4*       __restrict__ conic_opacity,
    const float4*       __restrict__ rgb_in,
    float*              __restrict__ out_rgb,
    int width,
    int height,
    int tiles_x,
    int max_per_tile,
    float bg_r, float bg_g, float bg_b)
{
    __shared__ float2 sh_xy[256];
    __shared__ float4 sh_conic[256];
    __shared__ float4 sh_rgb[256];
    __shared__ int sh_active;

    int tid = (int)threadIdx.x;
    int tile_id = (int)blockIdx.x;
    int tx = tile_id % tiles_x;
    int ty = tile_id / tiles_x;

    int lx = tid & 15;
    int ly = tid >> 4;
    int px = tx * 16 + lx;
    int py = ty * 16 + ly;
    int inside = (px < width && py < height) ? 1 : 0;

    float px_c = (float)px + 0.5f;
    float py_c = (float)py + 0.5f;

    float T = 1.0f;
    float cr = 0.0f;
    float cg = 0.0f;
    float cb = 0.0f;
    int done = inside ? 0 : 1;

    int count = tile_counts[tile_id];
    unsigned int list_base = (unsigned int)(tile_id * max_per_tile);

    for (int batch_start = 0; batch_start < count; batch_start += 256) {
        if (tid == 0) sh_active = 0;
        __syncthreads();
        if (done == 0) atomicAdd(&sh_active, 1);

        int load_idx = batch_start + tid;
        if (load_idx < count) {
            unsigned int gid = tile_lists[list_base + (unsigned int)load_idx];
            sh_xy[tid] = screen_xy[gid];
            sh_conic[tid] = conic_opacity[gid];
            sh_rgb[tid] = rgb_in[gid];
        }
        __syncthreads();

        if (sh_active == 0) break;

        int batch_end = count - batch_start;
        if (batch_end > 256) batch_end = 256;

        if (done == 0) {
            for (int k = 0; k < batch_end; ++k) {
                float2 xy = sh_xy[k];
                float dx = xy.x - px_c;
                float dy = xy.y - py_c;
                float4 co = sh_conic[k];
                float power = -0.5f * (co.x * dx * dx + co.z * dy * dy) - co.y * dx * dy;
                if (power > 0.0f) continue;

                float alpha = fminf(0.99f, co.w * expf(power));
                if (alpha < (1.0f / 255.0f)) continue;

                float test_T = T * (1.0f - alpha);
                if (test_T < 0.0001f) {
                    done = 1;
                    break;
                }

                float weight = alpha * T;
                float4 col = sh_rgb[k];
                cr += col.x * weight;
                cg += col.y * weight;
                cb += col.z * weight;
                T = test_T;
            }
        }
        __syncthreads();
    }

    if (inside != 0) {
        float out_r = fminf(1.0f, fmaxf(0.0f, cr + T * bg_r));
        float out_g = fminf(1.0f, fmaxf(0.0f, cg + T * bg_g));
        float out_b = fminf(1.0f, fmaxf(0.0f, cb + T * bg_b));
        int pidx = (py * width + px) * 3;
        out_rgb[pidx + 0] = out_r;
        out_rgb[pidx + 1] = out_g;
        out_rgb[pidx + 2] = out_b;
    }
}
)";

// =========================================================================
// Minimal Zero-Dependency Valid PNG Writer (RGB8, zlib-stored deflate)
// =========================================================================
uint32_t crc32_update(uint32_t crc, const uint8_t* data, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        crc ^= data[i];
        for (int b = 0; b < 8; ++b) {
            crc = (crc & 1u) ? ((crc >> 1) ^ 0xEDB88320u) : (crc >> 1);
        }
    }
    return crc;
}

void write_be32(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back((uint8_t)((v >> 24) & 0xFF));
    out.push_back((uint8_t)((v >> 16) & 0xFF));
    out.push_back((uint8_t)((v >> 8) & 0xFF));
    out.push_back((uint8_t)(v & 0xFF));
}

void append_png_chunk(std::vector<uint8_t>& png, const char tag[4], const uint8_t* data, size_t len) {
    write_be32(png, (uint32_t)len);
    size_t crc_start = png.size();
    png.insert(png.end(), tag, tag + 4);
    if (len > 0) png.insert(png.end(), data, data + len);
    uint32_t crc = ~crc32_update(0xFFFFFFFFu, png.data() + crc_start, 4 + len);
    write_be32(png, crc);
}

bool save_rgb_png(const std::string& path, int w, int h, const std::vector<float>& rgb) {
    std::vector<uint8_t> raw;
    raw.reserve((size_t)h * (1 + (size_t)w * 3));
    for (int y = 0; y < h; ++y) {
        raw.push_back(0); // filter type 0 (None)
        for (int x = 0; x < w; ++x) {
            int idx = (y * w + x) * 3;
            for (int c = 0; c < 3; ++c) {
                float v = std::max(0.0f, std::min(1.0f, rgb[idx + c]));
                raw.push_back((uint8_t)std::lround(v * 255.0f));
            }
        }
    }

    // Wrap raw scanlines in a valid zlib stream using uncompressed DEFLATE blocks
    std::vector<uint8_t> zlib_buf;
    zlib_buf.reserve(raw.size() + 64);
    zlib_buf.push_back(0x78);
    zlib_buf.push_back(0x01);
    size_t offset = 0;
    while (offset < raw.size()) {
        size_t chunk = std::min<size_t>(65535, raw.size() - offset);
        uint8_t is_last = (offset + chunk == raw.size()) ? 1 : 0;
        zlib_buf.push_back(is_last);
        uint16_t len = (uint16_t)chunk;
        uint16_t nlen = (uint16_t)(~len);
        zlib_buf.push_back((uint8_t)(len & 0xFF));
        zlib_buf.push_back((uint8_t)((len >> 8) & 0xFF));
        zlib_buf.push_back((uint8_t)(nlen & 0xFF));
        zlib_buf.push_back((uint8_t)((nlen >> 8) & 0xFF));
        zlib_buf.insert(zlib_buf.end(), raw.begin() + offset, raw.begin() + offset + chunk);
        offset += chunk;
    }
    uint32_t s1 = 1, s2 = 0;
    for (uint8_t b : raw) {
        s1 = (s1 + b) % 65521u;
        s2 = (s2 + s1) % 65521u;
    }
    write_be32(zlib_buf, (s2 << 16) | s1);

    std::vector<uint8_t> png;
    static const uint8_t sig[8] = { 137, 80, 78, 71, 13, 10, 26, 10 };
    png.insert(png.end(), sig, sig + 8);

    std::vector<uint8_t> ihdr;
    write_be32(ihdr, (uint32_t)w);
    write_be32(ihdr, (uint32_t)h);
    ihdr.push_back(8); // bit depth
    ihdr.push_back(2); // color type: RGB
    ihdr.push_back(0); // compression
    ihdr.push_back(0); // filter
    ihdr.push_back(0); // interlace
    append_png_chunk(png, "IHDR", ihdr.data(), ihdr.size());
    append_png_chunk(png, "IDAT", zlib_buf.data(), zlib_buf.size());
    append_png_chunk(png, "IEND", nullptr, 0);

    std::filesystem::create_directories(std::filesystem::path(path).parent_path());
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char*>(png.data()), (std::streamsize)png.size());
    return ofs.good();
}

// =========================================================================
// Procedural 32,768-Gaussian 3D Scene (rings, glowing spheres, galaxy spiral)
// =========================================================================
void build_scene(std::vector<Float4>& pos,
                 std::vector<Float4>& scale,
                 std::vector<Float4>& quat,
                 std::vector<Float4>& color,
                 std::vector<float>& opacity)
{
    pos.resize(kNumGaussians);
    scale.resize(kNumGaussians);
    quat.resize(kNumGaussians);
    color.resize(kNumGaussians);
    opacity.resize(kNumGaussians);

    std::mt19937 rng(20261230u);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    std::normal_distribution<float> n01(0.0f, 1.0f);

    auto rand_quat = [&]() -> Float4 {
        float a = n01(rng), b = n01(rng), c = n01(rng), d = n01(rng);
        float len = std::sqrt(a * a + b * b + c * c + d * d) + 1e-8f;
        return { a / len, b / len, c / len, d / len };
    };

    constexpr float kTwoPi = 6.28318530718f;
    for (int i = 0; i < kNumGaussians; ++i) {
        Float4 p{}, s{}, c{};
        float op = 0.72f;

        if (i < 12000) {
            // Central iridescent planetary sphere shell
            float z = 2.0f * u01(rng) - 1.0f;
            float phi = kTwoPi * u01(rng);
            float r_xy = std::sqrt(std::max(0.0f, 1.0f - z * z));
            float rad = 0.78f + 0.08f * n01(rng);
            float x = rad * r_xy * std::cos(phi);
            float y = rad * z;
            float zz = rad * r_xy * std::sin(phi);
            p = { x, y, zz, 0.0f };
            float sc = 0.018f + 0.022f * u01(rng);
            s = { sc * 1.4f, sc * 0.9f, sc * 1.1f, 0.0f };
            float t = 0.5f * (y / 0.85f + 1.0f);
            c = {
                std::min(1.0f, 0.15f + 0.85f * t),
                std::min(1.0f, 0.45f + 0.45f * std::sin(phi * 2.0f + 1.1f)),
                std::min(1.0f, 0.95f - 0.55f * t),
                0.0f
            };
            op = 0.55f + 0.35f * u01(rng);
        } else if (i < 22000) {
            // Tilted luminous torus ring (Saturn-like arc)
            float u = kTwoPi * u01(rng);
            float v = kTwoPi * u01(rng);
            float R = 1.48f + 0.12f * n01(rng);
            float rr = 0.14f * (0.4f + 0.6f * u01(rng));
            float x = (R + rr * std::cos(v)) * std::cos(u);
            float y = rr * std::sin(v);
            float z = (R + rr * std::cos(v)) * std::sin(u);
            // Tilt around X by 24 deg, around Z by -16 deg
            float y1 = y * 0.9135f - z * 0.4067f;
            float z1 = y * 0.4067f + z * 0.9135f;
            float x2 = x * 0.9613f + y1 * 0.2756f;
            float y2 = -x * 0.2756f + y1 * 0.9613f;
            p = { x2, y2, z1, 0.0f };
            float sc = 0.015f + 0.025f * u01(rng);
            s = { sc * 1.6f, sc * 0.8f, sc * 0.8f, 0.0f };
            float band = 0.5f + 0.5f * std::cos(u * 3.0f);
            c = { 0.95f, 0.48f + 0.38f * band, 0.18f + 0.55f * (1.0f - band), 0.0f };
            op = 0.45f + 0.40f * u01(rng);
        } else if (i < 28000) {
            // Orbiting cyan & magenta crystal clusters
            int cluster = i % 3;
            float cx = (cluster == 0) ? -1.45f : ((cluster == 1) ? 1.48f : 0.0f);
            float cy = (cluster == 0) ? 0.92f : ((cluster == 1) ? -0.82f : 1.38f);
            float cz = (cluster == 0) ? -0.35f : ((cluster == 1) ? 0.45f : 0.65f);
            float rad = 0.28f * std::cbrt(u01(rng));
            float z = 2.0f * u01(rng) - 1.0f;
            float phi = kTwoPi * u01(rng);
            float r_xy = std::sqrt(std::max(0.0f, 1.0f - z * z));
            p = { cx + rad * r_xy * std::cos(phi), cy + rad * z, cz + rad * r_xy * std::sin(phi), 0.0f };
            float sc = 0.016f + 0.020f * u01(rng);
            s = { sc, sc, sc * 1.3f, 0.0f };
            if (cluster == 0) c = { 0.12f, 0.92f, 0.98f, 0.0f };
            else if (cluster == 1) c = { 0.98f, 0.20f, 0.72f, 0.0f };
            else c = { 0.45f, 1.0f, 0.48f, 0.0f };
            op = 0.55f + 0.35f * u01(rng);
        } else {
            // Wide background nebula starfield
            float x = (u01(rng) * 2.0f - 1.0f) * 3.8f;
            float y = (u01(rng) * 2.0f - 1.0f) * 3.8f;
            float z = 1.6f + u01(rng) * 3.0f;
            p = { x, y, z, 0.0f };
            float sc = 0.025f + 0.045f * u01(rng);
            s = { sc, sc, sc, 0.0f };
            float h = u01(rng);
            c = { 0.45f + 0.50f * h, 0.52f + 0.40f * (1.0f - h), 0.85f + 0.15f * h, 0.0f };
            op = 0.22f + 0.30f * u01(rng);
        }

        pos[i] = p;
        scale[i] = s;
        quat[i] = rand_quat();
        color[i] = c;
        opacity[i] = op;
    }
}

// =========================================================================
// Exact CPU Reference Rasterizer (float32 math matching GPU NVRTC pipeline)
// =========================================================================
struct CpuSplat {
    Float2 xy;
    Float4 conic_op;
    Float4 rgb;
    Int4 bbox;
    uint32_t key;
    uint32_t gid;
};

void render_cpu_reference(const std::vector<Float4>& pos,
                          const std::vector<Float4>& scale,
                          const std::vector<Float4>& quat,
                          const std::vector<Float4>& color,
                          const std::vector<float>& opacity,
                          const float R[9], const float t[3],
                          std::vector<float>& out_rgb)
{
    std::vector<CpuSplat> splats;
    splats.reserve(kNumGaussians);

    float tan_fovx = (float)kWidth * 0.5f / kFx;
    float tan_fovy = (float)kHeight * 0.5f / kFy;
    float limx = 1.3f * tan_fovx;
    float limy = 1.3f * tan_fovy;

    for (int idx = 0; idx < kNumGaussians; ++idx) {
        Float4 p = pos[idx];
        float vx = R[0] * p.x + R[1] * p.y + R[2] * p.z + t[0];
        float vy = R[3] * p.x + R[4] * p.y + R[5] * p.z + t[1];
        float vz = R[6] * p.x + R[7] * p.y + R[8] * p.z + t[2];
        if (vz <= 0.25f) continue;

        Float4 q = quat[idx];
        float qlen = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
        if (qlen < 1e-8f) continue;
        float inv_q = 1.0f / qlen;
        float qw = q.x * inv_q, qx = q.y * inv_q, qy = q.z * inv_q, qz = q.w * inv_q;

        float g00 = 1.0f - 2.0f * (qy * qy + qz * qz);
        float g01 = 2.0f * (qx * qy - qw * qz);
        float g02 = 2.0f * (qx * qz + qw * qy);
        float g10 = 2.0f * (qx * qy + qw * qz);
        float g11 = 1.0f - 2.0f * (qx * qx + qz * qz);
        float g12 = 2.0f * (qy * qz - qw * qx);
        float g20 = 2.0f * (qx * qz - qw * qy);
        float g21 = 2.0f * (qy * qz + qw * qx);
        float g22 = 1.0f - 2.0f * (qx * qx + qy * qy);

        Float4 s = scale[idx];
        float m00 = g00 * s.x, m01 = g01 * s.y, m02 = g02 * s.z;
        float m10 = g10 * s.x, m11 = g11 * s.y, m12 = g12 * s.z;
        float m20 = g20 * s.x, m21 = g21 * s.y, m22 = g22 * s.z;

        float c00 = m00 * m00 + m01 * m01 + m02 * m02;
        float c01 = m00 * m10 + m01 * m11 + m02 * m12;
        float c02 = m00 * m20 + m01 * m21 + m02 * m22;
        float c11 = m10 * m10 + m11 * m11 + m12 * m12;
        float c12 = m10 * m20 + m11 * m21 + m12 * m22;
        float c22 = m20 * m20 + m21 * m21 + m22 * m22;

        float w00 = R[0] * c00 + R[1] * c01 + R[2] * c02;
        float w01 = R[0] * c01 + R[1] * c11 + R[2] * c12;
        float w02 = R[0] * c02 + R[1] * c12 + R[2] * c22;
        float w10 = R[3] * c00 + R[4] * c01 + R[5] * c02;
        float w11 = R[3] * c01 + R[4] * c11 + R[5] * c12;
        float w12 = R[3] * c02 + R[4] * c12 + R[5] * c22;
        float w20 = R[6] * c00 + R[7] * c01 + R[8] * c02;
        float w21 = R[6] * c01 + R[7] * c11 + R[8] * c12;
        float w22 = R[6] * c02 + R[7] * c12 + R[8] * c22;

        float v00 = w00 * R[0] + w01 * R[1] + w02 * R[2];
        float v01 = w00 * R[3] + w01 * R[4] + w02 * R[5];
        float v02 = w00 * R[6] + w01 * R[7] + w02 * R[8];
        float v11 = w10 * R[3] + w11 * R[4] + w12 * R[5];
        float v12 = w10 * R[6] + w11 * R[7] + w12 * R[8];
        float v22 = w20 * R[6] + w21 * R[7] + w22 * R[8];

        float inv_z = 1.0f / vz;
        float inv_z2 = inv_z * inv_z;
        float tx = std::min(limx, std::max(-limx, vx * inv_z)) * vz;
        float ty = std::min(limy, std::max(-limy, vy * inv_z)) * vz;

        float j00 = kFx * inv_z;
        float j02 = -kFx * tx * inv_z2;
        float j11 = kFy * inv_z;
        float j12 = -kFy * ty * inv_z2;

        float t00 = j00 * v00 + j02 * v02;
        float t01 = j00 * v01 + j02 * v12;
        float t02 = j00 * v02 + j02 * v22;
        float t11 = j11 * v11 + j12 * v12;
        float t12 = j11 * v12 + j12 * v22;

        float a = t00 * j00 + t02 * j02 + 0.3f;
        float b = t01 * j11 + t02 * j12;
        float c = t11 * j11 + t12 * j12 + 0.3f;
        float det = a * c - b * b;
        if (det <= 1e-6f) continue;

        float inv_det = 1.0f / det;
        float mid = 0.5f * (a + c);
        float disc = std::sqrt(std::max(0.1f, mid * mid - det));
        float radius_f = std::ceil(3.0f * std::sqrt(mid + disc));
        if (radius_f < 1.0f) radius_f = 1.0f;
        if (radius_f > 32.0f) radius_f = 32.0f;

        float ux = kFx * vx * inv_z + kCx;
        float uy = kFy * vy * inv_z + kCy;
        int tx0 = std::max(0, (int)std::floor((ux - radius_f) * 0.0625f));
        int tx1 = std::min(kTilesX, (int)std::floor((ux + radius_f) * 0.0625f) + 1);
        int ty0 = std::max(0, (int)std::floor((uy - radius_f) * 0.0625f));
        int ty1 = std::min(kTilesY, (int)std::floor((uy + radius_f) * 0.0625f) + 1);
        if (tx0 >= tx1 || ty0 >= ty1) continue;

        float op = opacity[idx];
        if (op < (1.0f / 255.0f)) continue;

        uint32_t key = 0;
        std::memcpy(&key, &vz, sizeof(key));
        splats.push_back({ { ux, uy }, { c * inv_det, -b * inv_det, a * inv_det, op }, color[idx], { tx0, ty0, tx1, ty1 }, key, (uint32_t)idx });
    }

    std::stable_sort(splats.begin(), splats.end(), [](const CpuSplat& a, const CpuSplat& b) {
        return a.key < b.key;
    });

    std::vector<std::vector<int>> tile_bins(kNumTiles);
    for (int i = 0; i < (int)splats.size(); ++i) {
        Int4 bb = splats[i].bbox;
        for (int ty = bb.y; ty < bb.w; ++ty) {
            for (int tx = bb.x; tx < bb.z; ++tx) {
                tile_bins[ty * kTilesX + tx].push_back(i);
            }
        }
    }

    out_rgb.assign(kWidth * kHeight * 3, 0.0f);
    for (int ty = 0; ty < kTilesY; ++ty) {
        for (int tx = 0; tx < kTilesX; ++tx) {
            const auto& bin = tile_bins[ty * kTilesX + tx];
            for (int ly = 0; ly < kTileSize; ++ly) {
                int py = ty * kTileSize + ly;
                if (py >= kHeight) continue;
                float py_c = (float)py + 0.5f;
                for (int lx = 0; lx < kTileSize; ++lx) {
                    int px = tx * kTileSize + lx;
                    if (px >= kWidth) continue;
                    float px_c = (float)px + 0.5f;
                    float T = 1.0f, cr = 0.0f, cg = 0.0f, cb = 0.0f;
                    for (int si : bin) {
                        const CpuSplat& sp = splats[si];
                        float dx = sp.xy.x - px_c;
                        float dy = sp.xy.y - py_c;
                        float power = -0.5f * (sp.conic_op.x * dx * dx + sp.conic_op.z * dy * dy) - sp.conic_op.y * dx * dy;
                        if (power > 0.0f) continue;
                        float alpha = std::min(0.99f, sp.conic_op.w * std::exp(power));
                        if (alpha < (1.0f / 255.0f)) continue;
                        float test_T = T * (1.0f - alpha);
                        if (test_T < 0.0001f) break;
                        float w = alpha * T;
                        cr += sp.rgb.x * w;
                        cg += sp.rgb.y * w;
                        cb += sp.rgb.z * w;
                        T = test_T;
                    }
                    int pidx = (py * kWidth + px) * 3;
                    out_rgb[pidx + 0] = std::min(1.0f, std::max(0.0f, cr + T * kBgR));
                    out_rgb[pidx + 1] = std::min(1.0f, std::max(0.0f, cg + T * kBgG));
                    out_rgb[pidx + 2] = std::min(1.0f, std::max(0.0f, cb + T * kBgB));
                }
            }
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    const char* tb_env = std::getenv("CUDA_A770_TESTBED");
    std::string out_png = (tb_env && tb_env[0] != '\0')
        ? (std::string(tb_env) + "\\results\\frontier_3dgs_faiss\\3dgs_native_256.png")
        : "3dgs_native_256.png";
    int bench_iters = 100;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--out") == 0) out_png = argv[++i];
        else if (std::strcmp(argv[i], "--iters") == 0) bench_iters = std::max(5, std::atoi(argv[++i]));
    }

    std::printf("=== Native C++/NVRTC CUDA 3D Gaussian Splatting Rasterizer ===\n");
    std::printf("  Gaussians: %d | Resolution: %dx%d | Tiles: %dx%d (%d)\n",
                kNumGaussians, kWidth, kHeight, kTilesX, kTilesY, kNumTiles);

    CHECK_CU(cuInit(0));

    // Compile live NVRTC kernels -> OpenCL -> DG2 binary
    nvrtcProgram prog = nullptr;
    if (nvrtcCreateProgram(&prog, k3dgsNvrtcSource, "rasterizer_3dgs.cu", 0, nullptr, nullptr) != NVRTC_SUCCESS_VAL) {
        std::fprintf(stderr, "[FAIL] nvrtcCreateProgram\n");
        return 1;
    }
    const char* opts[] = { "--gpu-architecture=compute_86" };
    auto t_comp0 = std::chrono::steady_clock::now();
    nvrtcResult nr = nvrtcCompileProgram(prog, 1, opts);
    if (nr != NVRTC_SUCCESS_VAL) {
        size_t lsz = 0;
        nvrtcGetProgramLogSize(prog, &lsz);
        std::string log(lsz, '\0');
        if (lsz > 1) nvrtcGetProgramLog(prog, &log[0]);
        std::fprintf(stderr, "[FAIL] nvrtcCompileProgram:\n%s\n", log.c_str());
        nvrtcDestroyProgram(&prog);
        return 1;
    }
    size_t ptx_sz = 0;
    nvrtcGetPTXSize(prog, &ptx_sz);
    std::string ptx(ptx_sz, '\0');
    nvrtcGetPTX(prog, &ptx[0]);
    nvrtcDestroyProgram(&prog);

    CUmodule mod = nullptr;
    CHECK_CU(cuModuleLoadData(&mod, ptx.c_str()));
    auto t_comp1 = std::chrono::steady_clock::now();
    double compile_ms = std::chrono::duration<double, std::milli>(t_comp1 - t_comp0).count();

    CUfunction fn_pre = nullptr, fn_hist = nullptr, fn_scan = nullptr,
               fn_scatter = nullptr, fn_bin = nullptr, fn_rast = nullptr;
    CHECK_CU(cuModuleGetFunction(&fn_pre, mod, "preprocess_gaussians"));
    CHECK_CU(cuModuleGetFunction(&fn_hist, mod, "radix_hist"));
    CHECK_CU(cuModuleGetFunction(&fn_scan, mod, "radix_scan"));
    CHECK_CU(cuModuleGetFunction(&fn_scatter, mod, "radix_scatter"));
    CHECK_CU(cuModuleGetFunction(&fn_bin, mod, "bin_tiles"));
    CHECK_CU(cuModuleGetFunction(&fn_rast, mod, "rasterize_tiles"));
    std::printf("  NVRTC + ocloc compile: %.2f ms (PTX %zu bytes)\n", compile_ms, ptx_sz);

    // Build 32,768-Gaussian scene
    std::vector<Float4> h_pos, h_scale, h_quat, h_color;
    std::vector<float> h_opacity;
    build_scene(h_pos, h_scale, h_quat, h_color, h_opacity);

    // Allocate GPU buffers
    void *d_pos = nullptr, *d_scale = nullptr, *d_quat = nullptr, *d_color = nullptr, *d_op = nullptr;
    void *d_xy = nullptr, *d_conic = nullptr, *d_rgb = nullptr, *d_bbox = nullptr;
    void *d_keys0 = nullptr, *d_keys1 = nullptr, *d_vals0 = nullptr, *d_vals1 = nullptr;
    void *d_bhist = nullptr, *d_boff = nullptr;
    void *d_tile_lists = nullptr, *d_tile_counts = nullptr, *d_out_rgb = nullptr;

    CHECK_CUDA(cudaMalloc(&d_pos, kNumGaussians * sizeof(Float4)));
    CHECK_CUDA(cudaMalloc(&d_scale, kNumGaussians * sizeof(Float4)));
    CHECK_CUDA(cudaMalloc(&d_quat, kNumGaussians * sizeof(Float4)));
    CHECK_CUDA(cudaMalloc(&d_color, kNumGaussians * sizeof(Float4)));
    CHECK_CUDA(cudaMalloc(&d_op, kNumGaussians * sizeof(float)));

    CHECK_CUDA(cudaMalloc(&d_xy, kNumGaussians * sizeof(Float2)));
    CHECK_CUDA(cudaMalloc(&d_conic, kNumGaussians * sizeof(Float4)));
    CHECK_CUDA(cudaMalloc(&d_rgb, kNumGaussians * sizeof(Float4)));
    CHECK_CUDA(cudaMalloc(&d_bbox, kNumGaussians * sizeof(Int4)));

    CHECK_CUDA(cudaMalloc(&d_keys0, kNumGaussians * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_keys1, kNumGaussians * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_vals0, kNumGaussians * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_vals1, kNumGaussians * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_bhist, 256 * kRadixBlocks * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_boff, 256 * kRadixBlocks * sizeof(uint32_t)));

    CHECK_CUDA(cudaMalloc(&d_tile_lists, (size_t)kNumTiles * kMaxPerTile * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_tile_counts, kNumTiles * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_out_rgb, (size_t)kWidth * kHeight * 3 * sizeof(float)));

    CHECK_CUDA(cudaMemcpy(d_pos, h_pos.data(), kNumGaussians * sizeof(Float4), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_scale, h_scale.data(), kNumGaussians * sizeof(Float4), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_quat, h_quat.data(), kNumGaussians * sizeof(Float4), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_color, h_color.data(), kNumGaussians * sizeof(Float4), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_op, h_opacity.data(), kNumGaussians * sizeof(float), cudaMemcpyHostToDevice));

    // Identity rotation + z-offset camera
    float R_cam[9] = {
        1.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 1.0f
    };
    float t_cam[3] = { 0.0f, 0.0f, 4.35f };

    auto launch_frame = [&](const float R[9], const float t[3], bool full_pipeline) -> int {
        int n = kNumGaussians, w = kWidth, h = kHeight, tx = kTilesX, ty = kTilesY;
        float fx = kFx, fy = kFy, cx = kCx, cy = kCy;
        float r00 = R[0], r01 = R[1], r02 = R[2];
        float r10 = R[3], r11 = R[4], r12 = R[5];
        float r20 = R[6], r21 = R[7], r22 = R[8];
        float txc = t[0], tyc = t[1], tzc = t[2];
        int nblocks = kRadixBlocks;
        int max_pt = kMaxPerTile;
        float bgr = kBgR, bgg = kBgG, bgb = kBgB;

        if (full_pipeline) {
            void* pre_args[] = {
                &d_pos, &d_scale, &d_quat, &d_color, &d_op,
                &d_xy, &d_conic, &d_rgb, &d_bbox, &d_keys0, &d_vals0,
                &n, &w, &h, &tx, &ty, &fx, &fy, &cx, &cy,
                &r00, &r01, &r02, &r10, &r11, &r12, &r20, &r21, &r22,
                &txc, &tyc, &tzc
            };
            if (cuLaunchKernel(fn_pre, (kNumGaussians + 255) / 256, 1, 1, 256, 1, 1, 0, nullptr, pre_args, nullptr) != 0)
                return 1;

            // 4-pass 8-bit stable radix sort (ping-pong keys0/vals0 <-> keys1/vals1)
            void* kin = d_keys0; void* vin = d_vals0;
            void* kout = d_keys1; void* vout = d_vals1;
            for (int pass = 0; pass < 4; ++pass) {
                int shift = pass * 8;
                void* hist_args[] = { &kin, &d_bhist, &shift, &nblocks };
                if (cuLaunchKernel(fn_hist, kRadixBlocks, 1, 1, 256, 1, 1, 0, nullptr, hist_args, nullptr) != 0)
                    return 1;
                void* scan_args[] = { &d_bhist, &d_boff, &nblocks };
                if (cuLaunchKernel(fn_scan, 1, 1, 1, 256, 1, 1, 0, nullptr, scan_args, nullptr) != 0)
                    return 1;
                void* scat_args[] = { &kin, &vin, &d_boff, &kout, &vout, &shift, &nblocks };
                if (cuLaunchKernel(fn_scatter, kRadixBlocks, 1, 1, 256, 1, 1, 0, nullptr, scat_args, nullptr) != 0)
                    return 1;
                std::swap(kin, kout);
                std::swap(vin, vout);
            }

            // After 4 passes, result is back in d_keys0 / d_vals0
            void* bin_args[] = { &d_keys0, &d_vals0, &d_bbox, &d_tile_lists, &d_tile_counts, &n, &tx, &max_pt };
            if (cuLaunchKernel(fn_bin, kNumTiles, 1, 1, 256, 1, 1, 0, nullptr, bin_args, nullptr) != 0)
                return 1;
        }

        void* rast_args[] = { &d_tile_lists, &d_tile_counts, &d_xy, &d_conic, &d_rgb, &d_out_rgb,
                              &w, &h, &tx, &max_pt, &bgr, &bgg, &bgb };
        if (cuLaunchKernel(fn_rast, kNumTiles, 1, 1, 256, 1, 1, 0, nullptr, rast_args, nullptr) != 0)
            return 1;
        return 0;
    };

    // Warmup + accuracy frame
    if (launch_frame(R_cam, t_cam, true) != 0) return 1;
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> h_gpu_rgb((size_t)kWidth * kHeight * 3);
    std::vector<int> h_tile_counts(kNumTiles);
    CHECK_CUDA(cudaMemcpy(h_gpu_rgb.data(), d_out_rgb, h_gpu_rgb.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_tile_counts.data(), d_tile_counts, kNumTiles * sizeof(int), cudaMemcpyDeviceToHost));

    int64_t total_tile_instances = 0;
    int max_tile_occ = 0;
    for (int c : h_tile_counts) {
        total_tile_instances += c;
        if (c > max_tile_occ) max_tile_occ = c;
    }

    // Save PNG directly from GPU output
    if (!save_rgb_png(out_png, kWidth, kHeight, h_gpu_rgb)) {
        std::fprintf(stderr, "[FAIL] Failed to write PNG: %s\n", out_png.c_str());
        return 1;
    }

    // CPU exact reference comparison
    auto t_cpu0 = std::chrono::steady_clock::now();
    std::vector<float> h_cpu_rgb;
    render_cpu_reference(h_pos, h_scale, h_quat, h_color, h_opacity, R_cam, t_cam, h_cpu_rgb);
    auto t_cpu1 = std::chrono::steady_clock::now();
    double cpu_ms = std::chrono::duration<double, std::milli>(t_cpu1 - t_cpu0).count();

    double sum_abs = 0.0, sum_sq = 0.0, max_abs = 0.0;
    for (size_t i = 0; i < h_gpu_rgb.size(); ++i) {
        double d = std::fabs((double)h_gpu_rgb[i] - (double)h_cpu_rgb[i]);
        sum_abs += d;
        sum_sq += d * d;
        if (d > max_abs) max_abs = d;
    }
    double mae = sum_abs / (double)h_gpu_rgb.size();
    double mse = sum_sq / (double)h_gpu_rgb.size();
    double psnr = (mse <= 1e-18) ? 180.0 : (10.0 * std::log10(1.0 / mse));

    // Benchmark 1: Full end-to-end GPU pipeline (preprocess + 4-pass radix sort + tile bin + rasterize)
    for (int i = 0; i < 5; ++i) launch_frame(R_cam, t_cam, true);
    CHECK_CUDA(cudaDeviceSynchronize());

    auto t_full0 = std::chrono::steady_clock::now();
    for (int i = 0; i < bench_iters; ++i) {
        float ang = 0.02f * (float)i;
        float ca = std::cos(ang), sa = std::sin(ang);
        float R_rot[9] = { ca, 0.0f, sa, 0.0f, 1.0f, 0.0f, -sa, 0.0f, ca };
        if (launch_frame(R_rot, t_cam, true) != 0) return 1;
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    auto t_full1 = std::chrono::steady_clock::now();
    double full_ms = std::chrono::duration<double, std::milli>(t_full1 - t_full0).count() / (double)bench_iters;
    double full_fps = 1000.0 / full_ms;
    double full_msplats = (double)kNumGaussians / (full_ms * 1000.0);

    // Benchmark 2: Standalone __shared__ rasterizer kernel
    if (launch_frame(R_cam, t_cam, true) != 0) return 1;
    CHECK_CUDA(cudaDeviceSynchronize());
    int rast_iters = bench_iters * 2;
    auto t_r0 = std::chrono::steady_clock::now();
    for (int i = 0; i < rast_iters; ++i) {
        if (launch_frame(R_cam, t_cam, false) != 0) return 1;
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    auto t_r1 = std::chrono::steady_clock::now();
    double rast_ms = std::chrono::duration<double, std::milli>(t_r1 - t_r0).count() / (double)rast_iters;
    double rast_fps = 1000.0 / rast_ms;
    double rast_msplats = (double)kNumGaussians / (rast_ms * 1000.0);
    double rast_minst = (double)total_tile_instances / (rast_ms * 1000.0);

    // Cleanup GPU memory
    cudaFree(d_pos); cudaFree(d_scale); cudaFree(d_quat); cudaFree(d_color); cudaFree(d_op);
    cudaFree(d_xy); cudaFree(d_conic); cudaFree(d_rgb); cudaFree(d_bbox);
    cudaFree(d_keys0); cudaFree(d_keys1); cudaFree(d_vals0); cudaFree(d_vals1);
    cudaFree(d_bhist); cudaFree(d_boff);
    cudaFree(d_tile_lists); cudaFree(d_tile_counts); cudaFree(d_out_rgb);
    cuModuleUnload(mod);

    bool ok = (mae < 1e-3 && psnr > 65.0);
    std::printf("  Tile instances: %lld (max/tile=%d)\n", (long long)total_tile_instances, max_tile_occ);
    std::printf("  GPU vs CPU: MAE=%.3e | MaxAE=%.3e | PSNR=%.2f dB (cpu_ref=%.1f ms)\n",
                mae, max_abs, psnr, cpu_ms);
    std::printf("  Full E2E Pipeline (pre+radix+bin+rast): %.3f ms/frame | %.2f FPS | %.2f M splats/s\n",
                full_ms, full_fps, full_msplats);
    std::printf("  Rasterizer Kernel Only (__shared__):    %.3f ms/frame | %.2f FPS | %.2f M splats/s (%.2f M tile-inst/s)\n",
                rast_ms, rast_fps, rast_msplats, rast_minst);
    std::printf("  Saved PNG: %s\n", out_png.c_str());
    std::string out_png_json = out_png;
    std::replace(out_png_json.begin(), out_png_json.end(), '\\', '/');
    std::printf("JSON_METRICS={\"status\":\"%s\",\"num_gaussians\":%d,\"width\":%d,\"height\":%d,"
                "\"compile_ms\":%.3f,\"cpu_ref_ms\":%.3f,\"mae\":%.6e,\"max_abs_err\":%.6e,"
                "\"psnr_db\":%.3f,\"tile_instances\":%lld,\"max_tile_occ\":%d,"
                "\"full_frame_ms\":%.4f,\"full_fps\":%.2f,\"full_m_splats_per_s\":%.2f,"
                "\"rast_frame_ms\":%.4f,\"rast_fps\":%.2f,\"rast_m_splats_per_s\":%.2f,"
                "\"rast_m_tile_inst_per_s\":%.2f,\"png_path\":\"%s\"}\n",
                ok ? "PASS" : "FAIL", kNumGaussians, kWidth, kHeight,
                compile_ms, cpu_ms, mae, max_abs, psnr,
                (long long)total_tile_instances, max_tile_occ,
                full_ms, full_fps, full_msplats,
                rast_ms, rast_fps, rast_msplats, rast_minst,
                out_png_json.c_str());
    std::printf("  [%s] app_3dgs_rasterizer\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
