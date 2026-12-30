#pragma once
#include <stdint.h>

#ifdef A770_ESIMD_BRIDGE_EXPORTS
#define A770_ESIMD_API __declspec(dllexport)
#else
#define A770_ESIMD_API __declspec(dllimport)
#endif

#define A770_ESIMD_OK 0
#define A770_ESIMD_UNSUPPORTED 1
#define A770_ESIMD_ERR_INVALID (-1)
#define A770_ESIMD_ERR_NOT_INIT (-2)
#define A770_ESIMD_ERR_INTERNAL (-3)
#define A770_ESIMD_ERR_CTX_MISMATCH (-4)

#ifdef __cplusplus
extern "C" {
#endif

A770_ESIMD_API int a770_esimd_init(int device_index);
A770_ESIMD_API int a770_esimd_is_ready(void);
A770_ESIMD_API void a770_esimd_dump_diagnostics(void);

A770_ESIMD_API int a770_esimd_rmsnorm_f16(void* stream, const void* x, const void* w, void* out,
                                         int64_t rows, int64_t cols, float eps);
A770_ESIMD_API int a770_esimd_rmsnorm_bf16(void* stream, const void* x, const void* w, void* out,
                                          int64_t rows, int64_t cols, float eps);

A770_ESIMD_API int a770_esimd_fused_add_rmsnorm_f16(void* stream, const void* x, const void* residual,
                                                   const void* w, void* y_sum_out, void* norm_out,
                                                   int64_t rows, int64_t cols, float eps);
A770_ESIMD_API int a770_esimd_fused_add_rmsnorm_bf16(void* stream, const void* x, const void* residual,
                                                    const void* w, void* y_sum_out, void* norm_out,
                                                    int64_t rows, int64_t cols, float eps);

A770_ESIMD_API int a770_esimd_layernorm_f16(void* stream, const void* x, const void* w, const void* b,
                                           void* out, int64_t rows, int64_t cols, float eps);
A770_ESIMD_API int a770_esimd_layernorm_bf16(void* stream, const void* x, const void* w, const void* b,
                                            void* out, int64_t rows, int64_t cols, float eps);
A770_ESIMD_API int a770_esimd_layernorm_f32(void* stream, const void* x, const void* w, const void* b,
                                           void* out, int64_t rows, int64_t cols, float eps);

A770_ESIMD_API int a770_esimd_softmax_f16(void* stream, const void* x, void* out, int64_t rows, int64_t cols);
A770_ESIMD_API int a770_esimd_softmax_bf16(void* stream, const void* x, void* out, int64_t rows, int64_t cols);

A770_ESIMD_API int a770_esimd_gemv_f16(void* stream, const void* w_nk, const void* x, void* y,
                                      int64_t rows, int64_t n, int64_t k);
A770_ESIMD_API int a770_esimd_gemv_bf16(void* stream, const void* w_nk, const void* x, void* y,
                                       int64_t rows, int64_t n, int64_t k);

A770_ESIMD_API int a770_esimd_rope_f16(void* stream, void* q, void* k, int64_t seq_len,
                                      int num_heads_q, int num_heads_kv, int head_dim, int rotary_dim,
                                      int start_pos, float theta);

A770_ESIMD_API int a770_esimd_sdpa_decode_f16(void* stream, const void* q, const void* k_cache,
                                             const void* v_cache, void* out, int64_t batch,
                                             int num_heads, int num_kv_heads, int head_dim,
                                             int seq_len, int max_seq_len, float scale);
A770_ESIMD_API int a770_esimd_sdpa_decode_bf16(void* stream, const void* q, const void* k_cache,
                                              const void* v_cache, void* out, int64_t batch,
                                              int num_heads, int num_kv_heads, int head_dim,
                                              int seq_len, int max_seq_len, float scale);

#ifdef __cplusplus
}
#endif
