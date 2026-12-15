#pragma once

#include <cstdint>
#include <cstddef>

namespace pv {

class ThreadPool;

// Quantization block size (32 elements = two 128-bit NEON int8 vectors = 2 sdot instructions)
constexpr int kQuantBlock = 32;

// Dynamic quantized activation vector: split SoA for 16-byte aligned NEON loads.
// For length K (multiple of 32):
//   scales: float[K / 32]
//   qs:     int8_t[K] (aligned 64)
struct QuantActQ8 {
    float* scales;
    int8_t* qs;
};

// Packed 4-row weight tile layout for Q8_0 (NR=4 rows, K multiple of 32):
// For each tile t = 0 .. (N/4 - 1), and each block b = 0 .. (K/32 - 1):
//   float scales[4]     (16 bytes, or fp16x4 = 8 bytes -> we store fp16[4] + 128B int8 = 136B, OR
//                        separate arrays: scales[tile][block][4] (fp16) & qs[tile][block][4][32] (64B aligned!))
// Using separate scale & data streams keeps every int8 weight load strictly 64-byte aligned!
struct PackedQ8Matrix {
    int rows;               // N (padded to multiple of 4)
    int cols;               // K (multiple of 32)
    const uint16_t* scales; // IEEE fp16[ (rows/4) * (cols/32) * 4 ]
    const int8_t* qs;       // int8[ (rows/4) * (cols/32) * 4 * 32 ] (64-byte aligned)
    const float* bias;      // optional float[rows] or nullptr
};

// Packed 4-row weight tile layout for Q4_0 (symmetric signed [-8..+7], stored as uint8 + 8):
// Each 32-element block takes 16 bytes: low nibble = elems 0..15, high nibble = elems 16..31.
// 4 rows x 16 bytes = 64 bytes = EXACTLY ONE ARM64 CACHE LINE!
struct PackedQ4Matrix {
    int rows;               // N (padded to multiple of 4)
    int cols;               // K (multiple of 32)
    const uint16_t* scales; // IEEE fp16[ (rows/4) * (cols/32) * 4 ]
    const uint8_t* qs;      // uint8[ (rows/4) * (cols/32) * 4 * 16 ] (64-byte aligned)
    const float* bias;      // optional float[rows] or nullptr
};

// --- Offline/test packers (from row-major FP32 [N, K]) ---
void pack_q8_0(const float* src_fp32, int rows, int cols, uint16_t* out_scales, int8_t* out_qs);
void pack_q4_0(const float* src_fp32, int rows, int cols, uint16_t* out_scales, uint8_t* out_qs);
void pack_q4_0_k4x4(const float* src_fp32, int rows, int cols, uint16_t* out_scales, uint8_t* out_qs);

// --- Activation quantization & fused norms ---
void quantize_row_q8_0(const float* x, int K, float* out_scales, int8_t* out_qs);

// Fused RMSNorm(x) * gamma -> float out (optional) AND dynamic Q8_0 activation in one pass!
void rmsnorm_f32(const float* x, const float* gamma, float eps, int K, float* out);
void rmsnorm_quantize_q8_0(const float* x, const float* gamma, float eps, int K,
                           float* out_scales, int8_t* out_qs);

// Standard LayerNorm(x) * gamma + beta -> float out, and fused + Q8_0 quantize
void layernorm_f32(const float* x, const float* gamma, const float* beta, float eps, int K, float* out);
void layernorm_quantize_q8_0(const float* x, const float* gamma, const float* beta, float eps, int K,
                             float* out_scales, int8_t* out_qs);
// Fused x[i] += res_scale * res[i], followed by LayerNorm + Q8_0 quantize in one cache pass!
void add_residual_layernorm_quantize_q8_0(float* x, const float* res, float res_scale,
                                          const float* gamma, const float* beta, float eps, int K,
                                          float* out_scales, int8_t* out_qs);

// --- ARMv8.2-A NEON sdot GEMV & Tiled GEMM ---
// Single-token GEMV: y[N] = W[N, K] * x_q8[K] (+ bias)
void gemv_q8_0(const PackedQ8Matrix& W, const QuantActQ8& x, float* y, ThreadPool* pool = nullptr);
void gemv_q4_0(const PackedQ4Matrix& W, const QuantActQ8& x, float* y, ThreadPool* pool = nullptr);
void gemv_q4_0_k4x4(const PackedQ4Matrix& W, const QuantActQ8& x, float* y, ThreadPool* pool = nullptr);

// Fused parallel GEMV + argmax (zero write-out of 32k vocab logits to DRAM!)
int gemv_argmax_q8_0(const PackedQ8Matrix& W, const QuantActQ8& x, ThreadPool* pool = nullptr);
int gemv_argmax_q4_0(const PackedQ4Matrix& W, const QuantActQ8& x, ThreadPool* pool = nullptr);

// Multi-token GEMM: Y[M, N] = X_q8[M, K] * W^T[N, K] (+ bias)
// Uses 4x4 tiled sdot micro-kernel (4x weight reuse across 4 tokens!)
void gemm_q8_0(const PackedQ8Matrix& W, const float* x_scales, const int8_t* x_qs,
               int M, float* Y, ThreadPool* pool = nullptr);
void gemm_q4_0(const PackedQ4Matrix& W, const float* x_scales, const int8_t* x_qs,
               int M, float* Y, ThreadPool* pool = nullptr);
// Tensor G2 flagship micro-kernel: 4x4 K-interleaved signed Q4_0 + vdotq_laneq_s32 + packed X + MC=32/KC=1024
void gemm_q4_0_k4x4(const PackedQ4Matrix& W, const float* x_scales, const int8_t* x_qs,
                    int M, float* Y, ThreadPool* pool = nullptr);

// --- Activation, RoPE, Softmax, Attention ---
void silu_mul_f32(const float* gate, const float* up, int n, float* out);
void gelu_f32(const float* x, int n, float* out);
void softmax_f32(float* x, int n);

// Partial RoPE (interleaved pairs (x[2i], x[2i+1]) for 2i < rotary_dim)
void rope_partial_f32(float* qk, int num_heads, int head_dim, int rotary_dim,
                      int pos, float theta = 10000.0f);
void rope_partial_cached_f32(float* qk, int num_heads, int head_dim, int rotary_dim,
                             const float* cos_row, const float* sin_row);

// Native FP16 NEON scaled dot-product attention for single query decoding (1 x head_dim against KV[len, head_dim])
void sdpa_decode_fp16(const float* q, const uint16_t* k_cache_fp16, const uint16_t* v_cache_fp16,
                      int kv_len, int head_dim, float scale, float* out, float* scratch_scores);

// Conversion helpers (NEON FP32 <-> FP16)
void f32_to_f16_vec(const float* src, uint16_t* dst, int n);
void f16_to_f32_vec(const uint16_t* src, float* dst, int n);

}  // namespace pv
