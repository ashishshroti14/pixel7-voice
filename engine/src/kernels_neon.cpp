#include "kernels_neon.h"
#include "thread_pool.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace pv {

namespace {

inline uint16_t float_to_fp16_scalar(float f) {
#if defined(__aarch64__)
    __fp16 h = static_cast<__fp16>(f);
    uint16_t bits;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
#else
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int exp = static_cast<int>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = (x >> 13) & 0x3FFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
#endif
}

inline float fp16_to_float_scalar(uint16_t bits) {
#if defined(__aarch64__)
    __fp16 h;
    std::memcpy(&h, &bits, sizeof(bits));
    return static_cast<float>(h);
#else
    uint32_t sign = (static_cast<uint32_t>(bits) & 0x8000u) << 16;
    uint32_t exp = (bits >> 10) & 0x1Fu;
    uint32_t mant = bits & 0x3FFu;
    uint32_t out = 0;
    if (exp == 0) {
        out = sign;
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &out, 4);
    return f;
#endif
}

#if defined(__aarch64__)
inline float32x4_t load_fp16x4_as_f32(const uint16_t* p) {
    float16x4_t h = vld1_f16(reinterpret_cast<const __fp16*>(p));
    return vcvt_f32_f16(h);
}

// Fast horizontal sum of 4 int32x4 accumulators into a single int32x4 [sum0, sum1, sum2, sum3]
inline int32x4_t hsum4_s32(int32x4_t a0, int32x4_t a1, int32x4_t a2, int32x4_t a3) {
    int32x4_t p01 = vpaddq_s32(a0, a1);
    int32x4_t p23 = vpaddq_s32(a2, a3);
    return vpaddq_s32(p01, p23);
}

// Fast 4-wide NEON expf (Cephes/Schraudolph minimax degree-5 polynomial, rel err < 2e-7)
inline float32x4_t fast_exp_f32x4(float32x4_t x) {
    const float32x4_t lo = vdupq_n_f32(-88.0f);
    const float32x4_t hi = vdupq_n_f32(88.0f);
    x = vmaxq_f32(vminq_f32(x, hi), lo);
    const float32x4_t log2e = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693359375f);
    const float32x4_t ln2_lo = vdupq_n_f32(-2.12194440e-4f);
    float32x4_t fx = vmlaq_f32(vdupq_n_f32(0.5f), x, log2e);
    int32x4_t k = vcvtmq_s32_f32(fx);
    float32x4_t kf = vcvtq_f32_s32(k);
    float32x4_t r = vfmsq_f32(vfmsq_f32(x, kf, ln2_hi), kf, ln2_lo);
    float32x4_t p = vdupq_n_f32(1.9875691500e-4f);
    p = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), p, r);
    p = vfmaq_f32(r, vmulq_f32(r, r), p);
    p = vaddq_f32(p, vdupq_n_f32(1.0f));
    int32x4_t pow2k = vshlq_n_s32(vaddq_s32(k, vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(pow2k));
}

// Compute 8 * sum(x_qs[b*32..b*32+31]) for algebraic zero-sub Q4_0 sdot kernel!
inline void compute_q4_x_offsets(const int8_t* x_qs, int nb, int32_t* out_8x_sums) {
    const int8x16_t ones = vdupq_n_s8(1);
    for (int b = 0; b < nb; ++b) {
        const int8_t* xb = x_qs + b * kQuantBlock;
        int32x4_t s = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(xb), ones), vld1q_s8(xb + 16), ones);
        out_8x_sums[b] = vaddvq_s32(s) * 8;
    }
}
#endif

}  // namespace

void f32_to_f16_vec(const float* src, uint16_t* dst, int n) {
    int i = 0;
#if defined(__aarch64__)
    for (; i + 8 <= n; i += 8) {
        float16x4_t lo = vcvt_f16_f32(vld1q_f32(src + i));
        float16x4_t hi = vcvt_f16_f32(vld1q_f32(src + i + 4));
        vst1q_f16(reinterpret_cast<__fp16*>(dst + i), vcombine_f16(lo, hi));
    }
#endif
    for (; i < n; ++i) dst[i] = float_to_fp16_scalar(src[i]);
}

void f16_to_f32_vec(const uint16_t* src, float* dst, int n) {
    int i = 0;
#if defined(__aarch64__)
    for (; i + 8 <= n; i += 8) {
        float16x8_t h = vld1q_f16(reinterpret_cast<const __fp16*>(src + i));
        vst1q_f32(dst + i, vcvt_f32_f16(vget_low_f16(h)));
        vst1q_f32(dst + i + 4, vcvt_f32_f16(vget_high_f16(h)));
    }
#endif
    for (; i < n; ++i) dst[i] = fp16_to_float_scalar(src[i]);
}

void pack_q8_0(const float* src_fp32, int rows, int cols, uint16_t* out_scales, int8_t* out_qs) {
    const int nb = cols / kQuantBlock;
    const int ntiles = rows / 4;
    for (int t = 0; t < ntiles; ++t) {
        for (int b = 0; b < nb; ++b) {
            uint16_t* sc_dst = out_scales + (static_cast<size_t>(t) * nb + b) * 4;
            int8_t* q_dst = out_qs + (static_cast<size_t>(t) * nb + b) * (4 * kQuantBlock);
            for (int r = 0; r < 4; ++r) {
                const float* row = src_fp32 + static_cast<size_t>(t * 4 + r) * cols + b * kQuantBlock;
                float amax = 0.0f;
                for (int k = 0; k < kQuantBlock; ++k) {
                    float a = std::fabs(row[k]);
                    if (a > amax) amax = a;
                }
                float scale = amax / 127.0f;
                float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
                sc_dst[r] = float_to_fp16_scalar(scale);
                int8_t* dst = q_dst + r * kQuantBlock;
                for (int k = 0; k < kQuantBlock; ++k) {
                    int v = static_cast<int>(std::lrintf(row[k] * inv));
                    dst[k] = static_cast<int8_t>(std::clamp(v, -127, 127));
                }
            }
        }
    }
}

void pack_q4_0(const float* src_fp32, int rows, int cols, uint16_t* out_scales, uint8_t* out_qs) {
    const int nb = cols / kQuantBlock;
    const int ntiles = rows / 4;
    for (int t = 0; t < ntiles; ++t) {
        for (int b = 0; b < nb; ++b) {
            uint16_t* sc_dst = out_scales + (static_cast<size_t>(t) * nb + b) * 4;
            uint8_t* q_dst = out_qs + (static_cast<size_t>(t) * nb + b) * (4 * 16);
            for (int r = 0; r < 4; ++r) {
                const float* row = src_fp32 + static_cast<size_t>(t * 4 + r) * cols + b * kQuantBlock;
                float amax = 0.0f;
                for (int k = 0; k < kQuantBlock; ++k) {
                    float a = std::fabs(row[k]);
                    if (a > amax) amax = a;
                }
                // Symmetric range [-8, +7], scale = amax / 7.5f gives lower MSE than / 7.0f
                float scale = amax / 7.0f;
                float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
                sc_dst[r] = float_to_fp16_scalar(scale);
                uint8_t* dst = q_dst + r * 16;
                for (int k = 0; k < 16; ++k) {
                    int lo = std::clamp(static_cast<int>(std::lrintf(row[k] * inv)), -8, 7) + 8;
                    int hi = std::clamp(static_cast<int>(std::lrintf(row[k + 16] * inv)), -8, 7) + 8;
                    dst[k] = static_cast<uint8_t>((lo & 0x0F) | ((hi & 0x0F) << 4));
                }
            }
        }
    }
}

void quantize_row_q8_0(const float* x, int K, float* out_scales, int8_t* out_qs) {
    const int nb = K / kQuantBlock;
    for (int b = 0; b < nb; ++b) {
        const float* xb = x + b * kQuantBlock;
        int8_t* qb = out_qs + b * kQuantBlock;
#if defined(__aarch64__)
        float32x4_t vmax0 = vabsq_f32(vld1q_f32(xb + 0));
        float32x4_t vmax1 = vabsq_f32(vld1q_f32(xb + 4));
        float32x4_t vmax2 = vabsq_f32(vld1q_f32(xb + 8));
        float32x4_t vmax3 = vabsq_f32(vld1q_f32(xb + 12));
        vmax0 = vmaxq_f32(vmax0, vabsq_f32(vld1q_f32(xb + 16)));
        vmax1 = vmaxq_f32(vmax1, vabsq_f32(vld1q_f32(xb + 20)));
        vmax2 = vmaxq_f32(vmax2, vabsq_f32(vld1q_f32(xb + 24)));
        vmax3 = vmaxq_f32(vmax3, vabsq_f32(vld1q_f32(xb + 28)));
        float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(vmax0, vmax1), vmaxq_f32(vmax2, vmax3)));
        float scale = amax / 127.0f;
        float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        out_scales[b] = scale;
        float32x4_t vinv = vdupq_n_f32(inv);
        for (int k = 0; k < 32; k += 16) {
            int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + k + 0), vinv));
            int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + k + 4), vinv));
            int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + k + 8), vinv));
            int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + k + 12), vinv));
            int16x8_t s01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
            int16x8_t s23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
            vst1q_s8(qb + k, vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)));
        }
#else
        float amax = 0.0f;
        for (int k = 0; k < 32; ++k) amax = std::max(amax, std::fabs(xb[k]));
        float scale = amax / 127.0f;
        float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        out_scales[b] = scale;
        for (int k = 0; k < 32; ++k) {
            qb[k] = static_cast<int8_t>(std::clamp(static_cast<int>(std::lrintf(xb[k] * inv)), -127, 127));
        }
#endif
    }
}

void rmsnorm_f32(const float* x, const float* gamma, float eps, int K, float* out) {
    float sum_sq = 0.0f;
#if defined(__aarch64__)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 8 <= K; i += 8) {
        float32x4_t v0 = vld1q_f32(x + i);
        float32x4_t v1 = vld1q_f32(x + i + 4);
        acc0 = vfmaq_f32(acc0, v0, v0);
        acc1 = vfmaq_f32(acc1, v1, v1);
    }
    sum_sq = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < K; ++i) sum_sq += x[i] * x[i];
#else
    for (int i = 0; i < K; ++i) sum_sq += x[i] * x[i];
#endif
    float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(K) + eps);
#if defined(__aarch64__)
    float32x4_t vr = vdupq_n_f32(inv_rms);
    int j = 0;
    for (; j + 8 <= K; j += 8) {
        float32x4_t v0 = vmulq_f32(vmulq_f32(vld1q_f32(x + j), vr), vld1q_f32(gamma + j));
        float32x4_t v1 = vmulq_f32(vmulq_f32(vld1q_f32(x + j + 4), vr), vld1q_f32(gamma + j + 4));
        vst1q_f32(out + j, v0);
        vst1q_f32(out + j + 4, v1);
    }
    for (; j < K; ++j) out[j] = x[j] * inv_rms * gamma[j];
#else
    for (int j = 0; j < K; ++j) out[j] = x[j] * inv_rms * gamma[j];
#endif
}

void rmsnorm_quantize_q8_0(const float* x, const float* gamma, float eps, int K,
                           float* out_scales, int8_t* out_qs) {
    float sum_sq = 0.0f;
#if defined(__aarch64__)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (int i = 0; i < K; i += 8) {
        float32x4_t v0 = vld1q_f32(x + i);
        float32x4_t v1 = vld1q_f32(x + i + 4);
        acc0 = vfmaq_f32(acc0, v0, v0);
        acc1 = vfmaq_f32(acc1, v1, v1);
    }
    sum_sq = vaddvq_f32(vaddq_f32(acc0, acc1));
#else
    for (int i = 0; i < K; ++i) sum_sq += x[i] * x[i];
#endif
    const float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(K) + eps);
    const int nb = K / kQuantBlock;
    alignas(64) float tmp[kQuantBlock];
    for (int b = 0; b < nb; ++b) {
        const float* xb = x + b * kQuantBlock;
        const float* gb = gamma + b * kQuantBlock;
#if defined(__aarch64__)
        float32x4_t vr = vdupq_n_f32(inv_rms);
        float32x4_t vmax = vdupq_n_f32(0.0f);
        for (int k = 0; k < 32; k += 4) {
            float32x4_t v = vmulq_f32(vmulq_f32(vld1q_f32(xb + k), vr), vld1q_f32(gb + k));
            vst1q_f32(tmp + k, v);
            vmax = vmaxq_f32(vmax, vabsq_f32(v));
        }
        float amax = vmaxvq_f32(vmax);
        float scale = amax / 127.0f;
        float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        out_scales[b] = scale;
        float32x4_t vinv = vdupq_n_f32(inv);
        int8_t* qb = out_qs + b * kQuantBlock;
        for (int k = 0; k < 32; k += 16) {
            int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(tmp + k + 0), vinv));
            int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(tmp + k + 4), vinv));
            int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(tmp + k + 8), vinv));
            int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(tmp + k + 12), vinv));
            int16x8_t s01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
            int16x8_t s23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
            vst1q_s8(qb + k, vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)));
        }
#else
        float amax = 0.0f;
        for (int k = 0; k < 32; ++k) {
            tmp[k] = xb[k] * inv_rms * gb[k];
            amax = std::max(amax, std::fabs(tmp[k]));
        }
        float scale = amax / 127.0f;
        float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        out_scales[b] = scale;
        int8_t* qb = out_qs + b * kQuantBlock;
        for (int k = 0; k < 32; ++k) {
            qb[k] = static_cast<int8_t>(std::clamp(static_cast<int>(std::lrintf(tmp[k] * inv)), -127, 127));
        }
#endif
    }
}

void layernorm_f32(const float* x, const float* gamma, const float* beta, float eps, int K, float* out) {
#if defined(__aarch64__)
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 16 <= K; i += 16) {
        s0 = vaddq_f32(s0, vld1q_f32(x + i + 0));
        s1 = vaddq_f32(s1, vld1q_f32(x + i + 4));
        s2 = vaddq_f32(s2, vld1q_f32(x + i + 8));
        s3 = vaddq_f32(s3, vld1q_f32(x + i + 12));
    }
    float mean = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    for (; i < K; ++i) mean += x[i];
    mean /= static_cast<float>(K);

    float32x4_t vmean = vdupq_n_f32(mean);
    float32x4_t v0 = vdupq_n_f32(0.0f), v1 = vdupq_n_f32(0.0f);
    float32x4_t v2 = vdupq_n_f32(0.0f), v3 = vdupq_n_f32(0.0f);
    i = 0;
    for (; i + 16 <= K; i += 16) {
        float32x4_t d0 = vsubq_f32(vld1q_f32(x + i + 0), vmean);
        float32x4_t d1 = vsubq_f32(vld1q_f32(x + i + 4), vmean);
        float32x4_t d2 = vsubq_f32(vld1q_f32(x + i + 8), vmean);
        float32x4_t d3 = vsubq_f32(vld1q_f32(x + i + 12), vmean);
        v0 = vfmaq_f32(v0, d0, d0);
        v1 = vfmaq_f32(v1, d1, d1);
        v2 = vfmaq_f32(v2, d2, d2);
        v3 = vfmaq_f32(v3, d3, d3);
    }
    float var = vaddvq_f32(vaddq_f32(vaddq_f32(v0, v1), vaddq_f32(v2, v3)));
    for (; i < K; ++i) {
        float d = x[i] - mean;
        var += d * d;
    }
    float inv_std = 1.0f / std::sqrt(var / static_cast<float>(K) + eps);
    float32x4_t vinv = vdupq_n_f32(inv_std);
    i = 0;
    if (gamma && beta) {
        for (; i + 8 <= K; i += 8) {
            float32x4_t r0 = vfmaq_f32(vld1q_f32(beta + i + 0), vmulq_f32(vsubq_f32(vld1q_f32(x + i + 0), vmean), vinv), vld1q_f32(gamma + i + 0));
            float32x4_t r1 = vfmaq_f32(vld1q_f32(beta + i + 4), vmulq_f32(vsubq_f32(vld1q_f32(x + i + 4), vmean), vinv), vld1q_f32(gamma + i + 4));
            vst1q_f32(out + i + 0, r0);
            vst1q_f32(out + i + 4, r1);
        }
    } else if (gamma) {
        for (; i + 8 <= K; i += 8) {
            vst1q_f32(out + i + 0, vmulq_f32(vmulq_f32(vsubq_f32(vld1q_f32(x + i + 0), vmean), vinv), vld1q_f32(gamma + i + 0)));
            vst1q_f32(out + i + 4, vmulq_f32(vmulq_f32(vsubq_f32(vld1q_f32(x + i + 4), vmean), vinv), vld1q_f32(gamma + i + 4)));
        }
    } else {
        for (; i + 8 <= K; i += 8) {
            vst1q_f32(out + i + 0, vmulq_f32(vsubq_f32(vld1q_f32(x + i + 0), vmean), vinv));
            vst1q_f32(out + i + 4, vmulq_f32(vsubq_f32(vld1q_f32(x + i + 4), vmean), vinv));
        }
    }
    for (; i < K; ++i) {
        float v = (x[i] - mean) * inv_std;
        if (gamma) v *= gamma[i];
        if (beta) v += beta[i];
        out[i] = v;
    }
#else
    float mean = 0.0f;
    for (int i = 0; i < K; ++i) mean += x[i];
    mean /= static_cast<float>(K);
    float var = 0.0f;
    for (int i = 0; i < K; ++i) {
        float d = x[i] - mean;
        var += d * d;
    }
    float inv_std = 1.0f / std::sqrt(var / static_cast<float>(K) + eps);
    for (int i = 0; i < K; ++i) {
        float v = (x[i] - mean) * inv_std;
        if (gamma) v *= gamma[i];
        if (beta) v += beta[i];
        out[i] = v;
    }
#endif
}

static inline void layernorm_quantize_from_stats_neon(const float* x, float mean, float inv_std,
                                                      const float* gamma, const float* beta, int K,
                                                      float* out_scales, int8_t* out_qs) {
    const int nb = K / kQuantBlock;
    alignas(64) float tmp[kQuantBlock];
#if defined(__aarch64__)
    const float32x4_t vmean = vdupq_n_f32(mean);
    const float32x4_t vstd = vdupq_n_f32(inv_std);
    for (int b = 0; b < nb; ++b) {
        const int off = b * kQuantBlock;
        const float* xb = x + off;
        float32x4_t vmax0 = vdupq_n_f32(0.0f), vmax1 = vdupq_n_f32(0.0f);
        if (gamma && beta) {
            const float* gb = gamma + off;
            const float* bb = beta + off;
            for (int k = 0; k < 32; k += 8) {
                float32x4_t r0 = vfmaq_f32(vld1q_f32(bb + k + 0), vmulq_f32(vsubq_f32(vld1q_f32(xb + k + 0), vmean), vstd), vld1q_f32(gb + k + 0));
                float32x4_t r1 = vfmaq_f32(vld1q_f32(bb + k + 4), vmulq_f32(vsubq_f32(vld1q_f32(xb + k + 4), vmean), vstd), vld1q_f32(gb + k + 4));
                vst1q_f32(tmp + k + 0, r0);
                vst1q_f32(tmp + k + 4, r1);
                vmax0 = vmaxq_f32(vmax0, vabsq_f32(r0));
                vmax1 = vmaxq_f32(vmax1, vabsq_f32(r1));
            }
        } else if (gamma) {
            const float* gb = gamma + off;
            for (int k = 0; k < 32; k += 8) {
                float32x4_t r0 = vmulq_f32(vmulq_f32(vsubq_f32(vld1q_f32(xb + k + 0), vmean), vstd), vld1q_f32(gb + k + 0));
                float32x4_t r1 = vmulq_f32(vmulq_f32(vsubq_f32(vld1q_f32(xb + k + 4), vmean), vstd), vld1q_f32(gb + k + 4));
                vst1q_f32(tmp + k + 0, r0);
                vst1q_f32(tmp + k + 4, r1);
                vmax0 = vmaxq_f32(vmax0, vabsq_f32(r0));
                vmax1 = vmaxq_f32(vmax1, vabsq_f32(r1));
            }
        } else {
            for (int k = 0; k < 32; k += 8) {
                float32x4_t r0 = vmulq_f32(vsubq_f32(vld1q_f32(xb + k + 0), vmean), vstd);
                float32x4_t r1 = vmulq_f32(vsubq_f32(vld1q_f32(xb + k + 4), vmean), vstd);
                vst1q_f32(tmp + k + 0, r0);
                vst1q_f32(tmp + k + 4, r1);
                vmax0 = vmaxq_f32(vmax0, vabsq_f32(r0));
                vmax1 = vmaxq_f32(vmax1, vabsq_f32(r1));
            }
        }
        float amax = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
        float scale = amax / 127.0f;
        float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        out_scales[b] = scale;
        float32x4_t vinv = vdupq_n_f32(inv);
        int8_t* qb = out_qs + off;
        for (int k = 0; k < 32; k += 16) {
            int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(tmp + k + 0), vinv));
            int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(tmp + k + 4), vinv));
            int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(tmp + k + 8), vinv));
            int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(tmp + k + 12), vinv));
            int16x8_t s01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
            int16x8_t s23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
            vst1q_s8(qb + k, vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)));
        }
    }
#else
    for (int b = 0; b < nb; ++b) {
        float amax = 0.0f;
        const int off = b * kQuantBlock;
        for (int k = 0; k < kQuantBlock; ++k) {
            float v = (x[off + k] - mean) * inv_std;
            if (gamma) v *= gamma[off + k];
            if (beta) v += beta[off + k];
            tmp[k] = v;
            amax = std::max(amax, std::fabs(v));
        }
        float scale = amax / 127.0f;
        float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        out_scales[b] = scale;
        int8_t* qb = out_qs + off;
        for (int k = 0; k < kQuantBlock; ++k) {
            qb[k] = static_cast<int8_t>(std::clamp(static_cast<int>(std::lrintf(tmp[k] * inv)), -127, 127));
        }
    }
#endif
}

void layernorm_quantize_q8_0(const float* x, const float* gamma, const float* beta, float eps, int K,
                             float* out_scales, int8_t* out_qs) {
#if defined(__aarch64__)
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
    for (int i = 0; i < K; i += 16) {
        s0 = vaddq_f32(s0, vld1q_f32(x + i + 0));
        s1 = vaddq_f32(s1, vld1q_f32(x + i + 4));
        s2 = vaddq_f32(s2, vld1q_f32(x + i + 8));
        s3 = vaddq_f32(s3, vld1q_f32(x + i + 12));
    }
    float mean = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3))) / static_cast<float>(K);
    float32x4_t vmean = vdupq_n_f32(mean);
    float32x4_t v0 = vdupq_n_f32(0.0f), v1 = vdupq_n_f32(0.0f);
    float32x4_t v2 = vdupq_n_f32(0.0f), v3 = vdupq_n_f32(0.0f);
    for (int i = 0; i < K; i += 16) {
        float32x4_t d0 = vsubq_f32(vld1q_f32(x + i + 0), vmean);
        float32x4_t d1 = vsubq_f32(vld1q_f32(x + i + 4), vmean);
        float32x4_t d2 = vsubq_f32(vld1q_f32(x + i + 8), vmean);
        float32x4_t d3 = vsubq_f32(vld1q_f32(x + i + 12), vmean);
        v0 = vfmaq_f32(v0, d0, d0);
        v1 = vfmaq_f32(v1, d1, d1);
        v2 = vfmaq_f32(v2, d2, d2);
        v3 = vfmaq_f32(v3, d3, d3);
    }
    float var = vaddvq_f32(vaddq_f32(vaddq_f32(v0, v1), vaddq_f32(v2, v3)));
    float inv_std = 1.0f / std::sqrt(var / static_cast<float>(K) + eps);
#else
    float mean = 0.0f;
    for (int i = 0; i < K; ++i) mean += x[i];
    mean /= static_cast<float>(K);
    float var = 0.0f;
    for (int i = 0; i < K; ++i) {
        float d = x[i] - mean;
        var += d * d;
    }
    float inv_std = 1.0f / std::sqrt(var / static_cast<float>(K) + eps);
#endif
    layernorm_quantize_from_stats_neon(x, mean, inv_std, gamma, beta, K, out_scales, out_qs);
}

void add_residual_layernorm_quantize_q8_0(float* x, const float* res, float res_scale,
                                          const float* gamma, const float* beta, float eps, int K,
                                          float* out_scales, int8_t* out_qs) {
#if defined(__aarch64__)
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
    if (res_scale == 1.0f) {
        for (int i = 0; i < K; i += 16) {
            float32x4_t x0 = vaddq_f32(vld1q_f32(x + i + 0), vld1q_f32(res + i + 0));
            float32x4_t x1 = vaddq_f32(vld1q_f32(x + i + 4), vld1q_f32(res + i + 4));
            float32x4_t x2 = vaddq_f32(vld1q_f32(x + i + 8), vld1q_f32(res + i + 8));
            float32x4_t x3 = vaddq_f32(vld1q_f32(x + i + 12), vld1q_f32(res + i + 12));
            vst1q_f32(x + i + 0, x0);
            vst1q_f32(x + i + 4, x1);
            vst1q_f32(x + i + 8, x2);
            vst1q_f32(x + i + 12, x3);
            s0 = vaddq_f32(s0, x0);
            s1 = vaddq_f32(s1, x1);
            s2 = vaddq_f32(s2, x2);
            s3 = vaddq_f32(s3, x3);
        }
    } else {
        float32x4_t vrs = vdupq_n_f32(res_scale);
        for (int i = 0; i < K; i += 16) {
            float32x4_t x0 = vfmaq_f32(vld1q_f32(x + i + 0), vld1q_f32(res + i + 0), vrs);
            float32x4_t x1 = vfmaq_f32(vld1q_f32(x + i + 4), vld1q_f32(res + i + 4), vrs);
            float32x4_t x2 = vfmaq_f32(vld1q_f32(x + i + 8), vld1q_f32(res + i + 8), vrs);
            float32x4_t x3 = vfmaq_f32(vld1q_f32(x + i + 12), vld1q_f32(res + i + 12), vrs);
            vst1q_f32(x + i + 0, x0);
            vst1q_f32(x + i + 4, x1);
            vst1q_f32(x + i + 8, x2);
            vst1q_f32(x + i + 12, x3);
            s0 = vaddq_f32(s0, x0);
            s1 = vaddq_f32(s1, x1);
            s2 = vaddq_f32(s2, x2);
            s3 = vaddq_f32(s3, x3);
        }
    }
    float mean = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3))) / static_cast<float>(K);
    float32x4_t vmean = vdupq_n_f32(mean);
    float32x4_t v0 = vdupq_n_f32(0.0f), v1 = vdupq_n_f32(0.0f);
    float32x4_t v2 = vdupq_n_f32(0.0f), v3 = vdupq_n_f32(0.0f);
    for (int i = 0; i < K; i += 16) {
        float32x4_t d0 = vsubq_f32(vld1q_f32(x + i + 0), vmean);
        float32x4_t d1 = vsubq_f32(vld1q_f32(x + i + 4), vmean);
        float32x4_t d2 = vsubq_f32(vld1q_f32(x + i + 8), vmean);
        float32x4_t d3 = vsubq_f32(vld1q_f32(x + i + 12), vmean);
        v0 = vfmaq_f32(v0, d0, d0);
        v1 = vfmaq_f32(v1, d1, d1);
        v2 = vfmaq_f32(v2, d2, d2);
        v3 = vfmaq_f32(v3, d3, d3);
    }
    float var = vaddvq_f32(vaddq_f32(vaddq_f32(v0, v1), vaddq_f32(v2, v3)));
    float inv_std = 1.0f / std::sqrt(var / static_cast<float>(K) + eps);
#else
    float mean = 0.0f;
    for (int i = 0; i < K; ++i) {
        x[i] += res_scale * res[i];
        mean += x[i];
    }
    mean /= static_cast<float>(K);
    float var = 0.0f;
    for (int i = 0; i < K; ++i) {
        float d = x[i] - mean;
        var += d * d;
    }
    float inv_std = 1.0f / std::sqrt(var / static_cast<float>(K) + eps);
#endif
    layernorm_quantize_from_stats_neon(x, mean, inv_std, gamma, beta, K, out_scales, out_qs);
}

// ============================================================================
// Hand-tuned ARMv8.2-A NEON `sdot` GEMV (Q8_0 x Q8_0)
// ============================================================================
void gemv_q8_0(const PackedQ8Matrix& W, const QuantActQ8& x, float* y, ThreadPool* pool) {
    const int ntiles = W.rows / 4;
    const int nb = W.cols / kQuantBlock;

    auto kernel = [&](int t_start, int t_end) {
        for (int t = t_start; t < t_end; ++t) {
            const uint16_t* sc_ptr = W.scales + (static_cast<size_t>(t) * nb) * 4;
            const int8_t* w_ptr = W.qs + (static_cast<size_t>(t) * nb) * (4 * kQuantBlock);
            const int row0 = t * 4;
#if defined(__aarch64__)
            float32x4_t sum = W.bias ? vld1q_f32(W.bias + row0) : vdupq_n_f32(0.0f);
            for (int b = 0; b < nb; ++b) {
                __builtin_prefetch(w_ptr + 256, 0, 0);
                const int8_t* xb = x.qs + b * kQuantBlock;
                int8x16_t x0 = vld1q_s8(xb);
                int8x16_t x1 = vld1q_s8(xb + 16);

                int32x4_t a0 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(w_ptr + 0),   x0);
                int32x4_t a1 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(w_ptr + 32),  x0);
                int32x4_t a2 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(w_ptr + 64),  x0);
                int32x4_t a3 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(w_ptr + 96),  x0);

                a0 = vdotq_s32(a0, vld1q_s8(w_ptr + 16),  x1);
                a1 = vdotq_s32(a1, vld1q_s8(w_ptr + 48),  x1);
                a2 = vdotq_s32(a2, vld1q_s8(w_ptr + 80),  x1);
                a3 = vdotq_s32(a3, vld1q_s8(w_ptr + 112), x1);

                int32x4_t dots = hsum4_s32(a0, a1, a2, a3);
                float32x4_t wsc = load_fp16x4_as_f32(sc_ptr);
                float32x4_t sc = vmulq_f32(wsc, vdupq_n_f32(x.scales[b]));
                sum = vfmaq_f32(sum, vcvtq_f32_s32(dots), sc);

                w_ptr += 128;
                sc_ptr += 4;
            }
            vst1q_f32(y + row0, sum);
#else
            float sum[4] = {0, 0, 0, 0};
            if (W.bias) {
                for (int r = 0; r < 4; ++r) sum[r] = W.bias[row0 + r];
            }
            for (int b = 0; b < nb; ++b) {
                __builtin_prefetch(w_ptr + 256, 0, 0);
                const int8_t* xb = x.qs + b * kQuantBlock;
                float xs = x.scales[b];
                for (int r = 0; r < 4; ++r) {
                    int32_t acc = 0;
                    const int8_t* wr = w_ptr + r * 32;
                    for (int k = 0; k < 32; ++k) acc += static_cast<int32_t>(wr[k]) * xb[k];
                    sum[r] += static_cast<float>(acc) * fp16_to_float_scalar(sc_ptr[r]) * xs;
                }
                w_ptr += 128;
                sc_ptr += 4;
            }
            std::memcpy(y + row0, sum, sizeof(sum));
#endif
        }
    };

    if (pool && ntiles >= 8) {
        pool->parallel_for(ntiles, 4, kernel);
    } else {
        kernel(0, ntiles);
    }
}

// ============================================================================
// Hand-tuned ARMv8.2-A NEON `sdot` GEMV (Q4_0 x Q8_0)
// Uses algebraic zero-sub trick: sum((w_u - 8) * x) = sum(w_u * x) - 8*sum(x)
// Eliminates all 8 vsubq_s8 instructions from the inner loop + prefetches L1/L2!
// ============================================================================
void gemv_q4_0(const PackedQ4Matrix& W, const QuantActQ8& x, float* y, ThreadPool* pool) {
    const int ntiles = W.rows / 4;
    const int nb = W.cols / kQuantBlock;

#if defined(__aarch64__)
    int32_t x_off_stack[256];
    std::vector<int32_t> x_off_heap;
    int32_t* x_off = x_off_stack;
    if (nb > 256) {
        x_off_heap.resize(static_cast<size_t>(nb));
        x_off = x_off_heap.data();
    }
    compute_q4_x_offsets(x.qs, nb, x_off);
#endif

    auto kernel = [&](int t_start, int t_end) {
#if defined(__aarch64__)
        const uint8x16_t mask0f = vdupq_n_u8(0x0F);
#endif
        for (int t = t_start; t < t_end; ++t) {
            const uint16_t* sc_ptr = W.scales + (static_cast<size_t>(t) * nb) * 4;
            const uint8_t* w_ptr = W.qs + (static_cast<size_t>(t) * nb) * 64;
            const int row0 = t * 4;
#if defined(__aarch64__)
            float32x4_t sum = W.bias ? vld1q_f32(W.bias + row0) : vdupq_n_f32(0.0f);
            for (int b = 0; b < nb; ++b) {
                __builtin_prefetch(w_ptr + 256, 0, 0);
                const int8_t* xb = x.qs + b * kQuantBlock;
                int8x16_t x0 = vld1q_s8(xb);
                int8x16_t x1 = vld1q_s8(xb + 16);

                uint8x16_t raw0 = vld1q_u8(w_ptr + 0);
                uint8x16_t raw1 = vld1q_u8(w_ptr + 16);
                uint8x16_t raw2 = vld1q_u8(w_ptr + 32);
                uint8x16_t raw3 = vld1q_u8(w_ptr + 48);

                int32x4_t a0 = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(raw0, mask0f)), x0);
                int32x4_t a1 = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(raw1, mask0f)), x0);
                int32x4_t a2 = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(raw2, mask0f)), x0);
                int32x4_t a3 = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(raw3, mask0f)), x0);

                a0 = vdotq_s32(a0, vreinterpretq_s8_u8(vshrq_n_u8(raw0, 4)), x1);
                a1 = vdotq_s32(a1, vreinterpretq_s8_u8(vshrq_n_u8(raw1, 4)), x1);
                a2 = vdotq_s32(a2, vreinterpretq_s8_u8(vshrq_n_u8(raw2, 4)), x1);
                a3 = vdotq_s32(a3, vreinterpretq_s8_u8(vshrq_n_u8(raw3, 4)), x1);

                int32x4_t dots = vsubq_s32(hsum4_s32(a0, a1, a2, a3), vdupq_n_s32(x_off[b]));
                float32x4_t sc = vmulq_f32(load_fp16x4_as_f32(sc_ptr), vdupq_n_f32(x.scales[b]));
                sum = vfmaq_f32(sum, vcvtq_f32_s32(dots), sc);

                w_ptr += 64;
                sc_ptr += 4;
            }
            vst1q_f32(y + row0, sum);
#else
            float sum[4] = {0, 0, 0, 0};
            if (W.bias) {
                for (int r = 0; r < 4; ++r) sum[r] = W.bias[row0 + r];
            }
            for (int b = 0; b < nb; ++b) {
                __builtin_prefetch(w_ptr + 256, 0, 0);
                const int8_t* xb = x.qs + b * kQuantBlock;
                float xs = x.scales[b];
                for (int r = 0; r < 4; ++r) {
                    int32_t acc = 0;
                    const uint8_t* wr = w_ptr + r * 16;
                    for (int k = 0; k < 16; ++k) {
                        int lo = static_cast<int>(wr[k] & 0x0F) - 8;
                        int hi = static_cast<int>(wr[k] >> 4) - 8;
                        acc += lo * xb[k] + hi * xb[k + 16];
                    }
                    sum[r] += static_cast<float>(acc) * fp16_to_float_scalar(sc_ptr[r]) * xs;
                }
                w_ptr += 64;
                sc_ptr += 4;
            }
            std::memcpy(y + row0, sum, sizeof(sum));
#endif
        }
    };

    if (pool && ntiles >= 8) {
        pool->parallel_for(ntiles, 4, kernel);
    } else {
        kernel(0, ntiles);
    }
}

int gemv_argmax_q8_0(const PackedQ8Matrix& W, const QuantActQ8& x, ThreadPool* pool) {
    const int ntiles = W.rows / 4;
    const int nb = W.cols / kQuantBlock;
    // Per-chunk reduction into tiny stack array (at most 128 chunks for 32768 rows with grain 64 tiles = 256 rows)
    constexpr int kTileGrain = 64;
    const int nchunks = (ntiles + kTileGrain - 1) / kTileGrain;
    std::vector<float> best_v(static_cast<size_t>(nchunks), -1e30f);
    std::vector<int> best_i(static_cast<size_t>(nchunks), 0);

    auto run_chunk = [&](int c0, int c1) {
        for (int c = c0; c < c1; ++c) {
            int t0 = c * kTileGrain;
            int t1 = std::min(ntiles, t0 + kTileGrain);
            float bv = -1e30f;
            int bi = t0 * 4;
            for (int t = t0; t < t1; ++t) {
                const uint16_t* sc_ptr = W.scales + (static_cast<size_t>(t) * nb) * 4;
                const int8_t* w_ptr = W.qs + (static_cast<size_t>(t) * nb) * 128;
                const int row0 = t * 4;
                alignas(16) float out4[4];
#if defined(__aarch64__)
                float32x4_t sum = W.bias ? vld1q_f32(W.bias + row0) : vdupq_n_f32(0.0f);
                for (int b = 0; b < nb; ++b) {
                    __builtin_prefetch(w_ptr + 512, 0, 0);
                    const int8_t* xb = x.qs + b * kQuantBlock;
                    int8x16_t x0 = vld1q_s8(xb), x1 = vld1q_s8(xb + 16);
                    int32x4_t a0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w_ptr + 0), x0), vld1q_s8(w_ptr + 16), x1);
                    int32x4_t a1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w_ptr + 32), x0), vld1q_s8(w_ptr + 48), x1);
                    int32x4_t a2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w_ptr + 64), x0), vld1q_s8(w_ptr + 80), x1);
                    int32x4_t a3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w_ptr + 96), x0), vld1q_s8(w_ptr + 112), x1);
                    sum = vfmaq_f32(sum, vcvtq_f32_s32(hsum4_s32(a0, a1, a2, a3)),
                                    vmulq_f32(load_fp16x4_as_f32(sc_ptr), vdupq_n_f32(x.scales[b])));
                    w_ptr += 128;
                    sc_ptr += 4;
                }
                vst1q_f32(out4, sum);
#else
                PackedQ8Matrix sub{4, W.cols, sc_ptr, w_ptr, W.bias ? W.bias + row0 : nullptr};
                gemv_q8_0(sub, x, out4, nullptr);
#endif
                for (int r = 0; r < 4; ++r) {
                    if (out4[r] > bv) { bv = out4[r]; bi = row0 + r; }
                }
            }
            best_v[c] = bv;
            best_i[c] = bi;
        }
    };
    if (pool && nchunks >= 2) pool->parallel_for(nchunks, 1, run_chunk);
    else run_chunk(0, nchunks);

    float gv = best_v[0];
    int gi = best_i[0];
    for (int c = 1; c < nchunks; ++c) {
        if (best_v[c] > gv) { gv = best_v[c]; gi = best_i[c]; }
    }
    return gi;
}

int gemv_argmax_q4_0(const PackedQ4Matrix& W, const QuantActQ8& x, ThreadPool* pool) {
    const int ntiles = W.rows / 4;
    const int nb = W.cols / kQuantBlock;
    constexpr int kTileGrain = 64;
    const int nchunks = (ntiles + kTileGrain - 1) / kTileGrain;
    std::vector<float> best_v(static_cast<size_t>(nchunks), -1e30f);
    std::vector<int> best_i(static_cast<size_t>(nchunks), 0);

#if defined(__aarch64__)
    int32_t x_off_stack[256];
    std::vector<int32_t> x_off_heap;
    int32_t* x_off = x_off_stack;
    if (nb > 256) { x_off_heap.resize(static_cast<size_t>(nb)); x_off = x_off_heap.data(); }
    compute_q4_x_offsets(x.qs, nb, x_off);
#endif

    auto run_chunk = [&](int c0, int c1) {
#if defined(__aarch64__)
        const uint8x16_t mask0f = vdupq_n_u8(0x0F);
#endif
        for (int c = c0; c < c1; ++c) {
            int t0 = c * kTileGrain;
            int t1 = std::min(ntiles, t0 + kTileGrain);
            float bv = -1e30f;
            int bi = t0 * 4;
            for (int t = t0; t < t1; ++t) {
                const uint16_t* sc_ptr = W.scales + (static_cast<size_t>(t) * nb) * 4;
                const uint8_t* w_ptr = W.qs + (static_cast<size_t>(t) * nb) * 64;
                const int row0 = t * 4;
                alignas(16) float out4[4];
#if defined(__aarch64__)
                float32x4_t sum = W.bias ? vld1q_f32(W.bias + row0) : vdupq_n_f32(0.0f);
                for (int b = 0; b < nb; ++b) {
                    __builtin_prefetch(w_ptr + 256, 0, 0);
                    const int8_t* xb = x.qs + b * kQuantBlock;
                    int8x16_t x0 = vld1q_s8(xb), x1 = vld1q_s8(xb + 16);
                    uint8x16_t r0 = vld1q_u8(w_ptr + 0), r1 = vld1q_u8(w_ptr + 16);
                    uint8x16_t r2 = vld1q_u8(w_ptr + 32), r3 = vld1q_u8(w_ptr + 48);
                    int32x4_t a0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(r0, mask0f)), x0), vreinterpretq_s8_u8(vshrq_n_u8(r0, 4)), x1);
                    int32x4_t a1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(r1, mask0f)), x0), vreinterpretq_s8_u8(vshrq_n_u8(r1, 4)), x1);
                    int32x4_t a2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(r2, mask0f)), x0), vreinterpretq_s8_u8(vshrq_n_u8(r2, 4)), x1);
                    int32x4_t a3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(r3, mask0f)), x0), vreinterpretq_s8_u8(vshrq_n_u8(r3, 4)), x1);
                    int32x4_t dots = vsubq_s32(hsum4_s32(a0, a1, a2, a3), vdupq_n_s32(x_off[b]));
                    sum = vfmaq_f32(sum, vcvtq_f32_s32(dots),
                                    vmulq_f32(load_fp16x4_as_f32(sc_ptr), vdupq_n_f32(x.scales[b])));
                    w_ptr += 64;
                    sc_ptr += 4;
                }
                vst1q_f32(out4, sum);
#else
                PackedQ4Matrix sub{4, W.cols, sc_ptr, w_ptr, W.bias ? W.bias + row0 : nullptr};
                gemv_q4_0(sub, x, out4, nullptr);
#endif
                for (int r = 0; r < 4; ++r) {
                    if (out4[r] > bv) { bv = out4[r]; bi = row0 + r; }
                }
            }
            best_v[c] = bv;
            best_i[c] = bi;
        }
    };
    if (pool && nchunks >= 2) pool->parallel_for(nchunks, 1, run_chunk);
    else run_chunk(0, nchunks);

    float gv = best_v[0];
    int gi = best_i[0];
    for (int c = 1; c < nchunks; ++c) {
        if (best_v[c] > gv) { gv = best_v[c]; gi = best_i[c]; }
    }
    return gi;
}

// ============================================================================
// Hand-tuned Tensor G2 MR=8 x NR=4 Tiled ARMv8.2-A NEON `sdot` GEMM
// - 8x weight reuse per 4-row tile (fits in 26/32 NEON registers, zero spills)
// - Algebraic Q4 zero-offset subtraction eliminates 8x vsubq_s8 in inner loop
// - MC=32/64 L1/L2 activation blocking + L1 stream prefetch (prfm)
// - Zero-overhead inline MR=4 / MR=1 epilogue (fixes odd-M tail recomputation)
// ============================================================================
void gemm_q8_0(const PackedQ8Matrix& W, const float* x_scales, const int8_t* x_qs,
               int M, float* Y, ThreadPool* pool) {
    if (M == 1) {
        QuantActQ8 x{const_cast<float*>(x_scales), const_cast<int8_t*>(x_qs)};
        gemv_q8_0(W, x, Y, pool);
        return;
    }
    const int ntiles = W.rows / 4;
    const int nb = W.cols / kQuantBlock;
    constexpr int MC = 64;
    const size_t stride_q = static_cast<size_t>(W.cols);
    const size_t stride_b = static_cast<size_t>(nb);
    const size_t stride_y = static_cast<size_t>(W.rows);
    const uint16_t* const W_scales = W.scales;
    const int8_t* const W_qs = W.qs;
    const float* const W_bias = W.bias;

    auto kernel = [=](int t_start, int t_end) {
        for (int m0 = 0; m0 < M; m0 += MC) {
            const int m_end = std::min(M, m0 + MC);
            for (int t = t_start; t < t_end; ++t) {
                const int row0 = t * 4;
                const uint16_t* sc_base = W_scales + (static_cast<size_t>(t) * nb) * 4;
                const int8_t* w_base = W_qs + (static_cast<size_t>(t) * nb) * 128;

                int m = m0;
#if defined(__aarch64__)
                const int32x4_t vzero = vdupq_n_s32(0);
                const float32x4_t bias_v = W_bias ? vld1q_f32(W_bias + row0) : vdupq_n_f32(0.0f);

                // Main MR=8 x NR=4 micro-kernel (16 independent row ptrs -> dual-pipe parallel loads, zero spills!)
                for (; m + 8 <= m_end; m += 8) {
                    float32x4_t s0 = bias_v, s1 = bias_v, s2 = bias_v, s3 = bias_v;
                    float32x4_t s4 = bias_v, s5 = bias_v, s6 = bias_v, s7 = bias_v;
                    const uint16_t* sc_ptr = sc_base;
                    const int8_t* w_ptr = w_base;

                    const float* xs0 = x_scales + static_cast<size_t>(m + 0) * stride_b;
                    const float* xs1 = x_scales + static_cast<size_t>(m + 1) * stride_b;
                    const float* xs2 = x_scales + static_cast<size_t>(m + 2) * stride_b;
                    const float* xs3 = x_scales + static_cast<size_t>(m + 3) * stride_b;
                    const float* xs4 = x_scales + static_cast<size_t>(m + 4) * stride_b;
                    const float* xs5 = x_scales + static_cast<size_t>(m + 5) * stride_b;
                    const float* xs6 = x_scales + static_cast<size_t>(m + 6) * stride_b;
                    const float* xs7 = x_scales + static_cast<size_t>(m + 7) * stride_b;

                    const int8_t* xq0 = x_qs + static_cast<size_t>(m + 0) * stride_q;
                    const int8_t* xq1 = x_qs + static_cast<size_t>(m + 1) * stride_q;
                    const int8_t* xq2 = x_qs + static_cast<size_t>(m + 2) * stride_q;
                    const int8_t* xq3 = x_qs + static_cast<size_t>(m + 3) * stride_q;
                    const int8_t* xq4 = x_qs + static_cast<size_t>(m + 4) * stride_q;
                    const int8_t* xq5 = x_qs + static_cast<size_t>(m + 5) * stride_q;
                    const int8_t* xq6 = x_qs + static_cast<size_t>(m + 6) * stride_q;
                    const int8_t* xq7 = x_qs + static_cast<size_t>(m + 7) * stride_q;

                    for (int b = 0; b < nb; ++b) {
                        __builtin_prefetch(w_ptr + 384, 0, 3);
                        int8x16_t w00 = vld1q_s8(w_ptr + 0),   w01 = vld1q_s8(w_ptr + 16);
                        int8x16_t w10 = vld1q_s8(w_ptr + 32),  w11 = vld1q_s8(w_ptr + 48);
                        int8x16_t w20 = vld1q_s8(w_ptr + 64),  w21 = vld1q_s8(w_ptr + 80);
                        int8x16_t w30 = vld1q_s8(w_ptr + 96),  w31 = vld1q_s8(w_ptr + 112);
                        float32x4_t wsc = load_fp16x4_as_f32(sc_ptr);
                        const int off = b * kQuantBlock;

                        auto step = [&](const int8_t* xq, float xs, float32x4_t& s) {
                            int8x16_t a = vld1q_s8(xq + off), b2 = vld1q_s8(xq + off + 16);
                            int32x4_t d = hsum4_s32(
                                vdotq_s32(vdotq_s32(vzero, w00, a), w01, b2),
                                vdotq_s32(vdotq_s32(vzero, w10, a), w11, b2),
                                vdotq_s32(vdotq_s32(vzero, w20, a), w21, b2),
                                vdotq_s32(vdotq_s32(vzero, w30, a), w31, b2));
                            s = vfmaq_f32(s, vcvtq_f32_s32(d), vmulq_n_f32(wsc, xs));
                        };
                        step(xq0, xs0[b], s0); step(xq1, xs1[b], s1);
                        step(xq2, xs2[b], s2); step(xq3, xs3[b], s3);
                        step(xq4, xs4[b], s4); step(xq5, xs5[b], s5);
                        step(xq6, xs6[b], s6); step(xq7, xs7[b], s7);

                        w_ptr += 128;
                        sc_ptr += 4;
                    }
                    float* y_ptr = Y + static_cast<size_t>(m) * stride_y + row0;
                    vst1q_f32(y_ptr + 0 * stride_y, s0);
                    vst1q_f32(y_ptr + 1 * stride_y, s1);
                    vst1q_f32(y_ptr + 2 * stride_y, s2);
                    vst1q_f32(y_ptr + 3 * stride_y, s3);
                    vst1q_f32(y_ptr + 4 * stride_y, s4);
                    vst1q_f32(y_ptr + 5 * stride_y, s5);
                    vst1q_f32(y_ptr + 6 * stride_y, s6);
                    vst1q_f32(y_ptr + 7 * stride_y, s7);
                }

                // MR=4 epilogue
                for (; m + 4 <= m_end; m += 4) {
                    float32x4_t s0 = bias_v, s1 = bias_v, s2 = bias_v, s3 = bias_v;
                    const uint16_t* sc_ptr = sc_base;
                    const int8_t* w_ptr = w_base;
                    const float* xs0 = x_scales + static_cast<size_t>(m + 0) * stride_b;
                    const float* xs1 = x_scales + static_cast<size_t>(m + 1) * stride_b;
                    const float* xs2 = x_scales + static_cast<size_t>(m + 2) * stride_b;
                    const float* xs3 = x_scales + static_cast<size_t>(m + 3) * stride_b;
                    const int8_t* xq0 = x_qs + static_cast<size_t>(m + 0) * stride_q;
                    const int8_t* xq1 = x_qs + static_cast<size_t>(m + 1) * stride_q;
                    const int8_t* xq2 = x_qs + static_cast<size_t>(m + 2) * stride_q;
                    const int8_t* xq3 = x_qs + static_cast<size_t>(m + 3) * stride_q;

                    for (int b = 0; b < nb; ++b) {
                        int8x16_t w00 = vld1q_s8(w_ptr + 0),   w01 = vld1q_s8(w_ptr + 16);
                        int8x16_t w10 = vld1q_s8(w_ptr + 32),  w11 = vld1q_s8(w_ptr + 48);
                        int8x16_t w20 = vld1q_s8(w_ptr + 64),  w21 = vld1q_s8(w_ptr + 80);
                        int8x16_t w30 = vld1q_s8(w_ptr + 96),  w31 = vld1q_s8(w_ptr + 112);
                        float32x4_t wsc = load_fp16x4_as_f32(sc_ptr);
                        const int off = b * kQuantBlock;

                        auto step = [&](const int8_t* xq, float xs, float32x4_t& s) {
                            int8x16_t a = vld1q_s8(xq + off), b2 = vld1q_s8(xq + off + 16);
                            int32x4_t d = hsum4_s32(
                                vdotq_s32(vdotq_s32(vzero, w00, a), w01, b2),
                                vdotq_s32(vdotq_s32(vzero, w10, a), w11, b2),
                                vdotq_s32(vdotq_s32(vzero, w20, a), w21, b2),
                                vdotq_s32(vdotq_s32(vzero, w30, a), w31, b2));
                            s = vfmaq_f32(s, vcvtq_f32_s32(d), vmulq_n_f32(wsc, xs));
                        };
                        step(xq0, xs0[b], s0); step(xq1, xs1[b], s1);
                        step(xq2, xs2[b], s2); step(xq3, xs3[b], s3);
                        w_ptr += 128;
                        sc_ptr += 4;
                    }
                    float* y_ptr = Y + static_cast<size_t>(m) * stride_y + row0;
                    vst1q_f32(y_ptr + 0 * stride_y, s0);
                    vst1q_f32(y_ptr + 1 * stride_y, s1);
                    vst1q_f32(y_ptr + 2 * stride_y, s2);
                    vst1q_f32(y_ptr + 3 * stride_y, s3);
                }
#endif
                // Tail tokens (< 4)
                for (; m < m_end; ++m) {
                    const float* xs = x_scales + static_cast<size_t>(m) * stride_b;
                    const int8_t* xq = x_qs + static_cast<size_t>(m) * stride_q;
                    const uint16_t* sc_ptr = sc_base;
                    const int8_t* w_ptr = w_base;
#if defined(__aarch64__)
                    float32x4_t s = bias_v;
                    for (int b = 0; b < nb; ++b) {
                        const int off = b * kQuantBlock;
                        int8x16_t a = vld1q_s8(xq + off), b2 = vld1q_s8(xq + off + 16);
                        int32x4_t d = hsum4_s32(
                            vdotq_s32(vdotq_s32(vzero, vld1q_s8(w_ptr + 0), a), vld1q_s8(w_ptr + 16), b2),
                            vdotq_s32(vdotq_s32(vzero, vld1q_s8(w_ptr + 32), a), vld1q_s8(w_ptr + 48), b2),
                            vdotq_s32(vdotq_s32(vzero, vld1q_s8(w_ptr + 64), a), vld1q_s8(w_ptr + 80), b2),
                            vdotq_s32(vdotq_s32(vzero, vld1q_s8(w_ptr + 96), a), vld1q_s8(w_ptr + 112), b2));
                        s = vfmaq_f32(s, vcvtq_f32_s32(d), vmulq_n_f32(load_fp16x4_as_f32(sc_ptr), xs[b]));
                        w_ptr += 128;
                        sc_ptr += 4;
                    }
                    vst1q_f32(Y + static_cast<size_t>(m) * stride_y + row0, s);
#else
                    float s[4] = {0, 0, 0, 0};
                    if (W_bias) for (int r = 0; r < 4; ++r) s[r] = W_bias[row0 + r];
                    for (int b = 0; b < nb; ++b) {
                        const int off = b * kQuantBlock;
                        for (int r = 0; r < 4; ++r) {
                            int32_t acc = 0;
                            const int8_t* wr = w_ptr + r * 32;
                            for (int k = 0; k < 32; ++k) acc += static_cast<int32_t>(wr[k]) * xq[off + k];
                            s[r] += static_cast<float>(acc) * fp16_to_float_scalar(sc_ptr[r]) * xs[b];
                        }
                        w_ptr += 128;
                        sc_ptr += 4;
                    }
                    std::memcpy(Y + static_cast<size_t>(m) * stride_y + row0, s, sizeof(s));
#endif
                }
            }
        }
    };

    if (pool && ntiles >= 8) {
        pool->parallel_for(ntiles, 4, kernel);
    } else {
        kernel(0, ntiles);
    }
}

void gemm_q4_0(const PackedQ4Matrix& W, const float* x_scales, const int8_t* x_qs,
               int M, float* Y, ThreadPool* pool) {
    if (M == 1) {
        QuantActQ8 x{const_cast<float*>(x_scales), const_cast<int8_t*>(x_qs)};
        gemv_q4_0(W, x, Y, pool);
        return;
    }
    const int ntiles = W.rows / 4;
    const int nb = W.cols / kQuantBlock;
    constexpr int MC = 64;
    const size_t stride_q = static_cast<size_t>(W.cols);
    const size_t stride_b = static_cast<size_t>(nb);
    const size_t stride_y = static_cast<size_t>(W.rows);
    const uint16_t* const W_scales = W.scales;
    const uint8_t* const W_qs = W.qs;
    const float* const W_bias = W.bias;

    auto kernel = [=](int t_start, int t_end) {
#if defined(__aarch64__)
        const uint8x16_t mask0f = vdupq_n_u8(0x0F);
        const int8x16_t zp8 = vdupq_n_s8(8);
        const int32x4_t vzero = vdupq_n_s32(0);
#endif
        for (int m0 = 0; m0 < M; m0 += MC) {
            const int m_end = std::min(M, m0 + MC);
            for (int t = t_start; t < t_end; ++t) {
                const int row0 = t * 4;
                const uint16_t* sc_base = W_scales + (static_cast<size_t>(t) * nb) * 4;
                const uint8_t* w_base = W_qs + (static_cast<size_t>(t) * nb) * 64;

                int m = m0;
#if defined(__aarch64__)
                const float32x4_t bias_v = W_bias ? vld1q_f32(W_bias + row0) : vdupq_n_f32(0.0f);

                // Main Tensor G2 MR=8 x NR=4 micro-kernel:
                // Unpack & subtract zp=8 ONCE per block + 16 independent row ptrs (dual-pipe parallel loads!)
                for (; m + 8 <= m_end; m += 8) {
                    float32x4_t s0 = bias_v, s1 = bias_v, s2 = bias_v, s3 = bias_v;
                    float32x4_t s4 = bias_v, s5 = bias_v, s6 = bias_v, s7 = bias_v;
                    const uint16_t* sc_ptr = sc_base;
                    const uint8_t* w_ptr = w_base;

                    const float* xs0 = x_scales + static_cast<size_t>(m + 0) * stride_b;
                    const float* xs1 = x_scales + static_cast<size_t>(m + 1) * stride_b;
                    const float* xs2 = x_scales + static_cast<size_t>(m + 2) * stride_b;
                    const float* xs3 = x_scales + static_cast<size_t>(m + 3) * stride_b;
                    const float* xs4 = x_scales + static_cast<size_t>(m + 4) * stride_b;
                    const float* xs5 = x_scales + static_cast<size_t>(m + 5) * stride_b;
                    const float* xs6 = x_scales + static_cast<size_t>(m + 6) * stride_b;
                    const float* xs7 = x_scales + static_cast<size_t>(m + 7) * stride_b;

                    const int8_t* xq0 = x_qs + static_cast<size_t>(m + 0) * stride_q;
                    const int8_t* xq1 = x_qs + static_cast<size_t>(m + 1) * stride_q;
                    const int8_t* xq2 = x_qs + static_cast<size_t>(m + 2) * stride_q;
                    const int8_t* xq3 = x_qs + static_cast<size_t>(m + 3) * stride_q;
                    const int8_t* xq4 = x_qs + static_cast<size_t>(m + 4) * stride_q;
                    const int8_t* xq5 = x_qs + static_cast<size_t>(m + 5) * stride_q;
                    const int8_t* xq6 = x_qs + static_cast<size_t>(m + 6) * stride_q;
                    const int8_t* xq7 = x_qs + static_cast<size_t>(m + 7) * stride_q;

                    for (int b = 0; b < nb; ++b) {
                        __builtin_prefetch(w_ptr + 256, 0, 3);
                        uint8x16_t r0 = vld1q_u8(w_ptr + 0),  r1 = vld1q_u8(w_ptr + 16);
                        uint8x16_t r2 = vld1q_u8(w_ptr + 32), r3 = vld1q_u8(w_ptr + 48);
                        int8x16_t w00 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(r0, mask0f)), zp8);
                        int8x16_t w01 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(r0, 4)), zp8);
                        int8x16_t w10 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(r1, mask0f)), zp8);
                        int8x16_t w11 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(r1, 4)), zp8);
                        int8x16_t w20 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(r2, mask0f)), zp8);
                        int8x16_t w21 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(r2, 4)), zp8);
                        int8x16_t w30 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(r3, mask0f)), zp8);
                        int8x16_t w31 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(r3, 4)), zp8);
                        float32x4_t wsc = load_fp16x4_as_f32(sc_ptr);
                        const int off = b * kQuantBlock;

                        auto step = [&](const int8_t* xq, float xs, float32x4_t& s) {
                            int8x16_t a = vld1q_s8(xq + off), b2 = vld1q_s8(xq + off + 16);
                            int32x4_t d = hsum4_s32(
                                vdotq_s32(vdotq_s32(vzero, w00, a), w01, b2),
                                vdotq_s32(vdotq_s32(vzero, w10, a), w11, b2),
                                vdotq_s32(vdotq_s32(vzero, w20, a), w21, b2),
                                vdotq_s32(vdotq_s32(vzero, w30, a), w31, b2));
                            s = vfmaq_f32(s, vcvtq_f32_s32(d), vmulq_n_f32(wsc, xs));
                        };
                        step(xq0, xs0[b], s0); step(xq1, xs1[b], s1);
                        step(xq2, xs2[b], s2); step(xq3, xs3[b], s3);
                        step(xq4, xs4[b], s4); step(xq5, xs5[b], s5);
                        step(xq6, xs6[b], s6); step(xq7, xs7[b], s7);

                        w_ptr += 64;
                        sc_ptr += 4;
                    }
                    float* y_ptr = Y + static_cast<size_t>(m) * stride_y + row0;
                    vst1q_f32(y_ptr + 0 * stride_y, s0);
                    vst1q_f32(y_ptr + 1 * stride_y, s1);
                    vst1q_f32(y_ptr + 2 * stride_y, s2);
                    vst1q_f32(y_ptr + 3 * stride_y, s3);
                    vst1q_f32(y_ptr + 4 * stride_y, s4);
                    vst1q_f32(y_ptr + 5 * stride_y, s5);
                    vst1q_f32(y_ptr + 6 * stride_y, s6);
                    vst1q_f32(y_ptr + 7 * stride_y, s7);
                }

                // MR=4 epilogue
                for (; m + 4 <= m_end; m += 4) {
                    float32x4_t s0 = bias_v, s1 = bias_v, s2 = bias_v, s3 = bias_v;
                    const uint16_t* sc_ptr = sc_base;
                    const uint8_t* w_ptr = w_base;

                    const float* xs0 = x_scales + static_cast<size_t>(m + 0) * stride_b;
                    const float* xs1 = x_scales + static_cast<size_t>(m + 1) * stride_b;
                    const float* xs2 = x_scales + static_cast<size_t>(m + 2) * stride_b;
                    const float* xs3 = x_scales + static_cast<size_t>(m + 3) * stride_b;
                    const int8_t* xq0 = x_qs + static_cast<size_t>(m + 0) * stride_q;
                    const int8_t* xq1 = x_qs + static_cast<size_t>(m + 1) * stride_q;
                    const int8_t* xq2 = x_qs + static_cast<size_t>(m + 2) * stride_q;
                    const int8_t* xq3 = x_qs + static_cast<size_t>(m + 3) * stride_q;

                    for (int b = 0; b < nb; ++b) {
                        uint8x16_t r0 = vld1q_u8(w_ptr + 0),  r1 = vld1q_u8(w_ptr + 16);
                        uint8x16_t r2 = vld1q_u8(w_ptr + 32), r3 = vld1q_u8(w_ptr + 48);
                        int8x16_t w00 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(r0, mask0f)), zp8);
                        int8x16_t w01 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(r0, 4)), zp8);
                        int8x16_t w10 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(r1, mask0f)), zp8);
                        int8x16_t w11 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(r1, 4)), zp8);
                        int8x16_t w20 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(r2, mask0f)), zp8);
                        int8x16_t w21 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(r2, 4)), zp8);
                        int8x16_t w30 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(r3, mask0f)), zp8);
                        int8x16_t w31 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(r3, 4)), zp8);
                        float32x4_t wsc = load_fp16x4_as_f32(sc_ptr);
                        const int off = b * kQuantBlock;

                        auto step = [&](const int8_t* xq, float xs, float32x4_t& s) {
                            int8x16_t a = vld1q_s8(xq + off), b2 = vld1q_s8(xq + off + 16);
                            int32x4_t d = hsum4_s32(
                                vdotq_s32(vdotq_s32(vzero, w00, a), w01, b2),
                                vdotq_s32(vdotq_s32(vzero, w10, a), w11, b2),
                                vdotq_s32(vdotq_s32(vzero, w20, a), w21, b2),
                                vdotq_s32(vdotq_s32(vzero, w30, a), w31, b2));
                            s = vfmaq_f32(s, vcvtq_f32_s32(d), vmulq_n_f32(wsc, xs));
                        };
                        step(xq0, xs0[b], s0); step(xq1, xs1[b], s1);
                        step(xq2, xs2[b], s2); step(xq3, xs3[b], s3);

                        w_ptr += 64;
                        sc_ptr += 4;
                    }
                    float* y_ptr = Y + static_cast<size_t>(m) * stride_y + row0;
                    vst1q_f32(y_ptr + 0 * stride_y, s0);
                    vst1q_f32(y_ptr + 1 * stride_y, s1);
                    vst1q_f32(y_ptr + 2 * stride_y, s2);
                    vst1q_f32(y_ptr + 3 * stride_y, s3);
                }

                // Inline MR=1 tail epilogue (fixes odd-M tail bug with zero extra passes!)
                for (; m < m_end; ++m) {
                    float32x4_t s = bias_v;
                    const uint16_t* sc_ptr = sc_base;
                    const uint8_t* w_ptr = w_base;
                    const float* xs = x_scales + static_cast<size_t>(m) * stride_b;
                    const int8_t* xq = x_qs + static_cast<size_t>(m) * stride_q;
                    for (int b = 0; b < nb; ++b) {
                        const int off = b * kQuantBlock;
                        int8x16_t a = vld1q_s8(xq + off), b2 = vld1q_s8(xq + off + 16);
                        uint8x16_t r0 = vld1q_u8(w_ptr + 0),  r1 = vld1q_u8(w_ptr + 16);
                        uint8x16_t r2 = vld1q_u8(w_ptr + 32), r3 = vld1q_u8(w_ptr + 48);
                        int32x4_t d = hsum4_s32(
                            vdotq_s32(vdotq_s32(vzero, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(r0, mask0f)), zp8), a),
                                      vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(r0, 4)), zp8), b2),
                            vdotq_s32(vdotq_s32(vzero, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(r1, mask0f)), zp8), a),
                                      vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(r1, 4)), zp8), b2),
                            vdotq_s32(vdotq_s32(vzero, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(r2, mask0f)), zp8), a),
                                      vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(r2, 4)), zp8), b2),
                            vdotq_s32(vdotq_s32(vzero, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(r3, mask0f)), zp8), a),
                                      vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(r3, 4)), zp8), b2));
                        s = vfmaq_f32(s, vcvtq_f32_s32(d), vmulq_n_f32(load_fp16x4_as_f32(sc_ptr), xs[b]));
                        w_ptr += 64;
                        sc_ptr += 4;
                    }
                    vst1q_f32(Y + static_cast<size_t>(m) * stride_y + row0, s);
                }
#else
                for (; m < m_end; ++m) {
                    QuantActQ8 x{const_cast<float*>(x_scales + static_cast<size_t>(m) * stride_b),
                                 const_cast<int8_t*>(x_qs + static_cast<size_t>(m) * stride_q)};
                    PackedQ4Matrix sub{4, static_cast<int>(stride_q), sc_base, w_base, W_bias ? W_bias + row0 : nullptr};
                    gemv_q4_0(sub, x, Y + static_cast<size_t>(m) * stride_y + row0, nullptr);
                }
#endif
            }
        }
    };

    if (pool && ntiles >= 8) {
        pool->parallel_for(ntiles, 4, kernel);
    } else {
        kernel(0, ntiles);
    }
}

void silu_mul_f32(const float* gate, const float* up, int n, float* out) {
    int i = 0;
#if defined(__aarch64__)
    const float32x4_t one = vdupq_n_f32(1.0f);
    for (; i + 4 <= n; i += 4) {
        float32x4_t g = vld1q_f32(gate + i);
        float32x4_t u = vld1q_f32(up + i);
        float32x4_t sig = vdivq_f32(g, vaddq_f32(one, fast_exp_f32x4(vnegq_f32(g))));
        vst1q_f32(out + i, vmulq_f32(sig, u));
    }
#endif
    for (; i < n; ++i) {
        float g = gate[i];
        out[i] = (g / (1.0f + std::exp(-g))) * up[i];
    }
}

void gelu_f32(const float* x, int n, float* out) {
    // Fast NEON sigmoid-tanh accurate GELU (max abs err < 3e-4 vs exact erff)
    int i = 0;
#if defined(__aarch64__)
    // Using 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    // where tanh(z) = 1 - 2 / (exp(2z) + 1)
    const float32x4_t one = vdupq_n_f32(1.0f);
    const float32x4_t k2_s2pi = vdupq_n_f32(1.5957691216057308f);  // 2 * sqrt(2/pi)
    const float32x4_t k_cube = vdupq_n_f32(0.044715f);
    for (; i + 4 <= n; i += 4) {
        float32x4_t v = vld1q_f32(x + i);
        float32x4_t v3 = vmulq_f32(vmulq_f32(v, v), v);
        float32x4_t two_z = vmulq_f32(k2_s2pi, vfmaq_f32(v, k_cube, v3));
        float32x4_t sig = vdivq_f32(one, vaddq_f32(one, fast_exp_f32x4(vnegq_f32(two_z))));
        vst1q_f32(out + i, vmulq_f32(v, sig));
    }
#endif
    constexpr float kInvSqrt2 = 0.7071067811865475f;
    for (; i < n; ++i) {
        float v = x[i];
        out[i] = 0.5f * v * (1.0f + std::erff(v * kInvSqrt2));
    }
}

void softmax_f32(float* x, int n) {
    if (n <= 0) return;
    float mx = x[0];
#if defined(__aarch64__)
    int mi = 0;
    if (n >= 8) {
        float32x4_t vmax0 = vld1q_f32(x + 0);
        float32x4_t vmax1 = vld1q_f32(x + 4);
        mi = 8;
        for (; mi + 8 <= n; mi += 8) {
            vmax0 = vmaxq_f32(vmax0, vld1q_f32(x + mi));
            vmax1 = vmaxq_f32(vmax1, vld1q_f32(x + mi + 4));
        }
        mx = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
    }
    for (; mi < n; ++mi) if (x[mi] > mx) mx = x[mi];
#else
    for (int i = 1; i < n; ++i) if (x[i] > mx) mx = x[i];
#endif
    float sum = 0.0f;
    int i = 0;
#if defined(__aarch64__)
    float32x4_t vmx = vdupq_n_f32(mx);
    float32x4_t vsum0 = vdupq_n_f32(0.0f), vsum1 = vdupq_n_f32(0.0f);
    for (; i + 8 <= n; i += 8) {
        float32x4_t e0 = fast_exp_f32x4(vsubq_f32(vld1q_f32(x + i), vmx));
        float32x4_t e1 = fast_exp_f32x4(vsubq_f32(vld1q_f32(x + i + 4), vmx));
        vst1q_f32(x + i, e0);
        vst1q_f32(x + i + 4, e1);
        vsum0 = vaddq_f32(vsum0, e0);
        vsum1 = vaddq_f32(vsum1, e1);
    }
    for (; i + 4 <= n; i += 4) {
        float32x4_t e = fast_exp_f32x4(vsubq_f32(vld1q_f32(x + i), vmx));
        vst1q_f32(x + i, e);
        vsum0 = vaddq_f32(vsum0, e);
    }
    sum = vaddvq_f32(vaddq_f32(vsum0, vsum1));
#endif
    for (; i < n; ++i) {
        x[i] = std::exp(x[i] - mx);
        sum += x[i];
    }
    float inv = 1.0f / sum;
#if defined(__aarch64__)
    float32x4_t vinv = vdupq_n_f32(inv);
    int j = 0;
    for (; j + 8 <= n; j += 8) {
        vst1q_f32(x + j, vmulq_f32(vld1q_f32(x + j), vinv));
        vst1q_f32(x + j + 4, vmulq_f32(vld1q_f32(x + j + 4), vinv));
    }
    for (; j + 4 <= n; j += 4) vst1q_f32(x + j, vmulq_f32(vld1q_f32(x + j), vinv));
    for (; j < n; ++j) x[j] *= inv;
#else
    for (int j = 0; j < n; ++j) x[j] *= inv;
#endif
}

void rope_partial_f32(float* qk, int num_heads, int head_dim, int rotary_dim, int pos, float theta) {
    // MoonshineStreaming uses interleaved rotary pairs: (x[2i], x[2i+1]) for 2i < rotary_dim
    const int half = rotary_dim / 2;
    for (int i = 0; i < half; ++i) {
        float freq = 1.0f / std::pow(theta, static_cast<float>(2 * i) / static_cast<float>(rotary_dim));
        float angle = static_cast<float>(pos) * freq;
        float c = std::cos(angle);
        float s = std::sin(angle);
        for (int h = 0; h < num_heads; ++h) {
            float* hp = qk + h * head_dim;
            float x0 = hp[2 * i];
            float x1 = hp[2 * i + 1];
            hp[2 * i]     = x0 * c - x1 * s;
            hp[2 * i + 1] = x1 * c + x0 * s;
        }
    }
}

void rope_partial_cached_f32(float* qk, int num_heads, int head_dim, int rotary_dim,
                             const float* cos_row, const float* sin_row) {
    const int half = rotary_dim / 2;
    for (int h = 0; h < num_heads; ++h) {
        float* hp = qk + h * head_dim;
        for (int i = 0; i < half; ++i) {
            float c = cos_row[i];
            float s = sin_row[i];
            float x0 = hp[2 * i];
            float x1 = hp[2 * i + 1];
            hp[2 * i]     = x0 * c - x1 * s;
            hp[2 * i + 1] = x1 * c + x0 * s;
        }
    }
}

void sdpa_decode_fp16(const float* q, const uint16_t* k_cache_fp16, const uint16_t* v_cache_fp16,
                      int kv_len, int head_dim, float scale, float* out, float* scratch_scores) {
#if defined(__aarch64__)
    // Compute attention logits Q . K_t using NEON FP16->FP32 FMA
    for (int t = 0; t < kv_len; ++t) {
        const __fp16* kt = reinterpret_cast<const __fp16*>(k_cache_fp16 + static_cast<size_t>(t) * head_dim);
        float32x4_t acc0 = vdupq_n_f32(0.0f);
        float32x4_t acc1 = vdupq_n_f32(0.0f);
        int d = 0;
        for (; d + 8 <= head_dim; d += 8) {
            float16x8_t kh = vld1q_f16(kt + d);
            acc0 = vfmaq_f32(acc0, vld1q_f32(q + d),     vcvt_f32_f16(vget_low_f16(kh)));
            acc1 = vfmaq_f32(acc1, vld1q_f32(q + d + 4), vcvt_f32_f16(vget_high_f16(kh)));
        }
        float dot = vaddvq_f32(vaddq_f32(acc0, acc1));
        for (; d < head_dim; ++d) dot += q[d] * static_cast<float>(kt[d]);
        scratch_scores[t] = dot * scale;
    }
    softmax_f32(scratch_scores, kv_len);

    std::memset(out, 0, sizeof(float) * static_cast<size_t>(head_dim));
    for (int t = 0; t < kv_len; ++t) {
        const float w = scratch_scores[t];
        if (w < 1e-7f) continue;
        float32x4_t vw = vdupq_n_f32(w);
        const __fp16* vt = reinterpret_cast<const __fp16*>(v_cache_fp16 + static_cast<size_t>(t) * head_dim);
        int d = 0;
        for (; d + 8 <= head_dim; d += 8) {
            float16x8_t vh = vld1q_f16(vt + d);
            float32x4_t o0 = vfmaq_f32(vld1q_f32(out + d),     vcvt_f32_f16(vget_low_f16(vh)), vw);
            float32x4_t o1 = vfmaq_f32(vld1q_f32(out + d + 4), vcvt_f32_f16(vget_high_f16(vh)), vw);
            vst1q_f32(out + d, o0);
            vst1q_f32(out + d + 4, o1);
        }
        for (; d < head_dim; ++d) out[d] += w * static_cast<float>(vt[d]);
    }
#else
    for (int t = 0; t < kv_len; ++t) {
        const uint16_t* kt = k_cache_fp16 + static_cast<size_t>(t) * head_dim;
        float dot = 0.0f;
        for (int d = 0; d < head_dim; ++d) dot += q[d] * fp16_to_float_scalar(kt[d]);
        scratch_scores[t] = dot * scale;
    }
    softmax_f32(scratch_scores, kv_len);
    std::memset(out, 0, sizeof(float) * static_cast<size_t>(head_dim));
    for (int t = 0; t < kv_len; ++t) {
        float w = scratch_scores[t];
        const uint16_t* vt = v_cache_fp16 + static_cast<size_t>(t) * head_dim;
        for (int d = 0; d < head_dim; ++d) out[d] += w * fp16_to_float_scalar(vt[d]);
    }
#endif
}

// ============================================================================
// Tensor G2 Flagship Q4_0_K4X4: 4x4 K-Interleaved Signed Nibbles + vdotq_laneq_s32
// + Packed X Panel + MC=32 / KC=1024 L1D Blocking
//
// Weight layout per 4-row x 32-col tile (64 bytes = 1 ARM64 cache line):
//   8 K-groups g=0..7 (each g covers k=4g..4g+3 across 4 output rows = 16 signed int4 weights).
//   Byte p*16 + r*4 + c (p=0..3, r=0..3, c=0..3):
//     low  nibble (bits 0..3) = signed int4 [-8..+7] for g = 2*p
//     high nibble (bits 4..7) = signed int4 [-8..+7] for g = 2*p + 1
// On ARM64 NEON:
//   w_even = vshrq_n_s8(vshlq_n_s8(raw, 4), 4)
//   w_odd  = vshrq_n_s8(raw, 4)   (1 single sshr instruction, zero mask/sub!)
//   acc    = vdotq_laneq_s32(acc, w_g, x_vec, lane)  (ZERO hsum4_s32 addp!)
// ============================================================================
void pack_q4_0_k4x4(const float* src_fp32, int rows, int cols, uint16_t* out_scales, uint8_t* out_qs) {
    const int ntiles = rows / 4;
    const int nb = cols / kQuantBlock;
    for (int t = 0; t < ntiles; ++t) {
        for (int b = 0; b < nb; ++b) {
            uint16_t* sc_dst = out_scales + (static_cast<size_t>(t) * nb + b) * 4;
            uint8_t* q_dst = out_qs + (static_cast<size_t>(t) * nb + b) * 64;
            int8_t q4[4][32];
            for (int r = 0; r < 4; ++r) {
                const float* row = src_fp32 + static_cast<size_t>(t * 4 + r) * cols + b * kQuantBlock;
                float max_pos = 0.0f, max_neg = 0.0f;
                for (int k = 0; k < kQuantBlock; ++k) {
                    if (row[k] > max_pos) max_pos = row[k];
                    if (-row[k] > max_neg) max_neg = -row[k];
                }
                float scale = std::max(max_pos / 7.0f, max_neg / 8.0f);
                sc_dst[r] = float_to_fp16_scalar(scale);
                float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
                for (int k = 0; k < kQuantBlock; ++k) {
                    int v = static_cast<int>(std::lrintf(row[k] * inv));
                    if (v < -8) v = -8;
                    if (v > 7) v = 7;
                    q4[r][k] = static_cast<int8_t>(v);
                }
            }
            for (int p = 0; p < 4; ++p) {
                uint8_t* dst16 = q_dst + p * 16;
                const int k_even = (2 * p) * 4;
                const int k_odd = (2 * p + 1) * 4;
                for (int r = 0; r < 4; ++r) {
                    for (int c = 0; c < 4; ++c) {
                        uint8_t lo = static_cast<uint8_t>(q4[r][k_even + c]) & 0x0F;
                        uint8_t hi = static_cast<uint8_t>(q4[r][k_odd + c]) & 0x0F;
                        dst16[r * 4 + c] = static_cast<uint8_t>(lo | (hi << 4));
                    }
                }
            }
        }
    }
}

void gemv_q4_0_k4x4(const PackedQ4Matrix& W, const QuantActQ8& x, float* y, ThreadPool* pool) {
    const int ntiles = W.rows / 4;
    const int nb = W.cols / kQuantBlock;
    const uint16_t* const W_scales = W.scales;
    const uint8_t* const W_qs = W.qs;
    const float* const W_bias = W.bias;
    const float* const x_scales = x.scales;
    const int8_t* const x_qs = x.qs;

    auto kernel = [=](int t_start, int t_end) {
        for (int t = t_start; t < t_end; ++t) {
            const uint16_t* sc_ptr = W_scales + (static_cast<size_t>(t) * nb) * 4;
            const uint8_t* w_ptr = W_qs + (static_cast<size_t>(t) * nb) * 64;
            const int row0 = t * 4;
#if defined(__aarch64__)
            float32x4_t sum = W_bias ? vld1q_f32(W_bias + row0) : vdupq_n_f32(0.0f);
            for (int b = 0; b < nb; ++b) {
                __builtin_prefetch(w_ptr + 256, 0, 3);
                const int8_t* xb = x_qs + b * kQuantBlock;
                int8x16_t a = vld1q_s8(xb);
                int8x16_t b2 = vld1q_s8(xb + 16);

                int8x16_t r0 = vreinterpretq_s8_u8(vld1q_u8(w_ptr + 0));
                int8x16_t r1 = vreinterpretq_s8_u8(vld1q_u8(w_ptr + 16));
                int8x16_t r2 = vreinterpretq_s8_u8(vld1q_u8(w_ptr + 32));
                int8x16_t r3 = vreinterpretq_s8_u8(vld1q_u8(w_ptr + 48));

                int32x4_t acc0 = vdupq_n_s32(0), acc1 = vdupq_n_s32(0);
                acc0 = vdotq_laneq_s32(acc0, vshrq_n_s8(vshlq_n_s8(r0, 4), 4), a,  0);
                acc1 = vdotq_laneq_s32(acc1, vshrq_n_s8(r0, 4),                a,  1);
                acc0 = vdotq_laneq_s32(acc0, vshrq_n_s8(vshlq_n_s8(r1, 4), 4), a,  2);
                acc1 = vdotq_laneq_s32(acc1, vshrq_n_s8(r1, 4),                a,  3);
                acc0 = vdotq_laneq_s32(acc0, vshrq_n_s8(vshlq_n_s8(r2, 4), 4), b2, 0);
                acc1 = vdotq_laneq_s32(acc1, vshrq_n_s8(r2, 4),                b2, 1);
                acc0 = vdotq_laneq_s32(acc0, vshrq_n_s8(vshlq_n_s8(r3, 4), 4), b2, 2);
                acc1 = vdotq_laneq_s32(acc1, vshrq_n_s8(r3, 4),                b2, 3);

                float32x4_t sc = vmulq_n_f32(load_fp16x4_as_f32(sc_ptr), x_scales[b]);
                sum = vfmaq_f32(sum, vcvtq_f32_s32(vaddq_s32(acc0, acc1)), sc);
                w_ptr += 64;
                sc_ptr += 4;
            }
            vst1q_f32(y + row0, sum);
#else
            float sum[4] = {0, 0, 0, 0};
            if (W_bias) for (int r = 0; r < 4; ++r) sum[r] = W_bias[row0 + r];
            for (int b = 0; b < nb; ++b) {
                const int8_t* xb = x_qs + b * kQuantBlock;
                float xs = x_scales[b];
                int32_t acc[4] = {0, 0, 0, 0};
                for (int p = 0; p < 4; ++p) {
                    const uint8_t* src16 = w_ptr + p * 16;
                    const int ke = (2 * p) * 4;
                    const int ko = (2 * p + 1) * 4;
                    for (int r = 0; r < 4; ++r) {
                        for (int c = 0; c < 4; ++c) {
                            uint8_t byte = src16[r * 4 + c];
                            int8_t lo = static_cast<int8_t>(byte << 4) >> 4;
                            int8_t hi = static_cast<int8_t>(byte) >> 4;
                            acc[r] += static_cast<int32_t>(lo) * xb[ke + c] + static_cast<int32_t>(hi) * xb[ko + c];
                        }
                    }
                }
                for (int r = 0; r < 4; ++r) sum[r] += static_cast<float>(acc[r]) * fp16_to_float_scalar(sc_ptr[r]) * xs;
                w_ptr += 64;
                sc_ptr += 4;
            }
            std::memcpy(y + row0, sum, sizeof(sum));
#endif
        }
    };

    if (pool && ntiles >= 8) {
        pool->parallel_for(ntiles, 4, kernel);
    } else {
        kernel(0, ntiles);
    }
}

void gemm_q4_0_k4x4(const PackedQ4Matrix& W, const float* x_scales, const int8_t* x_qs,
                    int M, float* Y, ThreadPool* pool) {
    if (M == 1) {
        QuantActQ8 x{const_cast<float*>(x_scales), const_cast<int8_t*>(x_qs)};
        gemv_q4_0_k4x4(W, x, Y, pool);
        return;
    }
    const int ntiles = W.rows / 4;
    const int nb = W.cols / kQuantBlock;
    const size_t stride_q = static_cast<size_t>(W.cols);
    const size_t stride_b = static_cast<size_t>(nb);
    const size_t stride_y = static_cast<size_t>(W.rows);
    const uint16_t* const W_scales = W.scales;
    const uint8_t* const W_qs = W.qs;
    const float* const W_bias = W.bias;

    // Pack X into cache-friendly MR=8 contiguous panels: [ng8, nb, 8, 32] + scales [ng8, nb, 8]
    // Eliminates 14 GP row pointers (zero GPR spills!), kills K=4096 4-way L1D set aliasing,
    // and turns 8 strided scale loads into 2 contiguous float32x4_t vector loads!
    const int ng8 = M / 8;
    const int m_rem_start = ng8 * 8;
    thread_local std::vector<int8_t> px_qs_buf;
    thread_local std::vector<float> px_sc_buf;
    int8_t* px_qs_ptr = nullptr;
    float* px_sc_ptr = nullptr;
    if (ng8 > 0) {
        px_qs_buf.resize(static_cast<size_t>(ng8) * nb * 256);
        px_sc_buf.resize(static_cast<size_t>(ng8) * nb * 8);
        px_qs_ptr = px_qs_buf.data();
        px_sc_ptr = px_sc_buf.data();

        auto pack_x = [=](int g0, int g1) {
            for (int g = g0; g < g1; ++g) {
                const int m_base = g * 8;
                int8_t* dst_q_g = px_qs_ptr + static_cast<size_t>(g) * nb * 256;
                float* dst_s_g = px_sc_ptr + static_cast<size_t>(g) * nb * 8;
                for (int b = 0; b < nb; ++b) {
                    int8_t* dq = dst_q_g + static_cast<size_t>(b) * 256;
                    float* ds = dst_s_g + static_cast<size_t>(b) * 8;
                    const int koff = b * kQuantBlock;
                    for (int r = 0; r < 8; ++r) {
                        std::memcpy(dq + r * 32, x_qs + static_cast<size_t>(m_base + r) * stride_q + koff, 32);
                        ds[r] = x_scales[static_cast<size_t>(m_base + r) * stride_b + b];
                    }
                }
            }
        };
        if (pool && ng8 >= 4 && nb >= 32) {
            pool->parallel_for(ng8, 1, pack_x);
        } else {
            pack_x(0, ng8);
        }
    }

    // MC = 32 (4 groups of 8) x KC = 1024 (32 blocks) -> exact 32 KB X working set = 50% of Cortex-X1 64 KB L1D!
    constexpr int kGroupsPerMC = 4;  // 4 * 8 = 32 tokens
    constexpr int kBlocksPerKC = 32; // 32 * 32 = 1024 K-elements

    auto kernel = [=](int t_start, int t_end) {
        // 1. Main MR=8 packed-X path with MC=32 / KC=1024 blocking
        for (int g0 = 0; g0 < ng8; g0 += kGroupsPerMC) {
            const int g_end = std::min(ng8, g0 + kGroupsPerMC);
            for (int b0 = 0; b0 < nb; b0 += kBlocksPerKC) {
                const int b_end = std::min(nb, b0 + kBlocksPerKC);
                const bool first_k = (b0 == 0);
                for (int t = t_start; t < t_end; ++t) {
                    const int row0 = t * 4;
                    const uint16_t* sc_k0 = W_scales + (static_cast<size_t>(t) * nb + b0) * 4;
                    const uint8_t* w_k0 = W_qs + (static_cast<size_t>(t) * nb + b0) * 64;
#if defined(__aarch64__)
                    const float32x4_t bias_v = (first_k && W_bias) ? vld1q_f32(W_bias + row0) : vdupq_n_f32(0.0f);
                    for (int g = g0; g < g_end; ++g) {
                        const int m = g * 8;
                        float* y_ptr = Y + static_cast<size_t>(m) * stride_y + row0;
                        float32x4_t s0, s1, s2, s3, s4, s5, s6, s7;
                        if (first_k) {
                            s0 = s1 = s2 = s3 = s4 = s5 = s6 = s7 = bias_v;
                        } else {
                            s0 = vld1q_f32(y_ptr + 0 * stride_y); s1 = vld1q_f32(y_ptr + 1 * stride_y);
                            s2 = vld1q_f32(y_ptr + 2 * stride_y); s3 = vld1q_f32(y_ptr + 3 * stride_y);
                            s4 = vld1q_f32(y_ptr + 4 * stride_y); s5 = vld1q_f32(y_ptr + 5 * stride_y);
                            s6 = vld1q_f32(y_ptr + 6 * stride_y); s7 = vld1q_f32(y_ptr + 7 * stride_y);
                        }
                        const uint16_t* sc_ptr = sc_k0;
                        const uint8_t* w_ptr = w_k0;
                        const int8_t* xp = px_qs_ptr + (static_cast<size_t>(g) * nb + b0) * 256;
                        const float* sp = px_sc_ptr + (static_cast<size_t>(g) * nb + b0) * 8;

                        const int32x4_t vzero = vdupq_n_s32(0);
                        for (int b = b0; b < b_end; ++b) {
                            __builtin_prefetch(w_ptr + 256, 0, 3);
                            // Half 1 (k = 0..15): 4 weight regs + 8 independent SDOT accumulators -> 100% dual-pipe ILP!
                            int8x16_t r0 = vreinterpretq_s8_u8(vld1q_u8(w_ptr + 0));
                            int8x16_t r1 = vreinterpretq_s8_u8(vld1q_u8(w_ptr + 16));
                            int8x16_t w0 = vshrq_n_s8(vshlq_n_s8(r0, 4), 4);
                            int8x16_t w1 = vshrq_n_s8(r0, 4);
                            int8x16_t w2 = vshrq_n_s8(vshlq_n_s8(r1, 4), 4);
                            int8x16_t w3 = vshrq_n_s8(r1, 4);

                            int8x16_t x0 = vld1q_s8(xp + 0 * 32);
                            int8x16_t x1 = vld1q_s8(xp + 1 * 32);
                            int8x16_t x2 = vld1q_s8(xp + 2 * 32);
                            int8x16_t x3 = vld1q_s8(xp + 3 * 32);
                            int32x4_t a0 = vdotq_laneq_s32(vzero, w0, x0, 0);
                            int32x4_t a1 = vdotq_laneq_s32(vzero, w0, x1, 0);
                            int32x4_t a2 = vdotq_laneq_s32(vzero, w0, x2, 0);
                            int32x4_t a3 = vdotq_laneq_s32(vzero, w0, x3, 0);
                            a0 = vdotq_laneq_s32(a0, w1, x0, 1);
                            a1 = vdotq_laneq_s32(a1, w1, x1, 1);
                            a2 = vdotq_laneq_s32(a2, w1, x2, 1);
                            a3 = vdotq_laneq_s32(a3, w1, x3, 1);
                            a0 = vdotq_laneq_s32(a0, w2, x0, 2);
                            a1 = vdotq_laneq_s32(a1, w2, x1, 2);
                            a2 = vdotq_laneq_s32(a2, w2, x2, 2);
                            a3 = vdotq_laneq_s32(a3, w2, x3, 2);
                            a0 = vdotq_laneq_s32(a0, w3, x0, 3);
                            a1 = vdotq_laneq_s32(a1, w3, x1, 3);
                            a2 = vdotq_laneq_s32(a2, w3, x2, 3);
                            a3 = vdotq_laneq_s32(a3, w3, x3, 3);

                            x0 = vld1q_s8(xp + 4 * 32);
                            x1 = vld1q_s8(xp + 5 * 32);
                            x2 = vld1q_s8(xp + 6 * 32);
                            x3 = vld1q_s8(xp + 7 * 32);
                            int32x4_t a4 = vdotq_laneq_s32(vzero, w0, x0, 0);
                            int32x4_t a5 = vdotq_laneq_s32(vzero, w0, x1, 0);
                            int32x4_t a6 = vdotq_laneq_s32(vzero, w0, x2, 0);
                            int32x4_t a7 = vdotq_laneq_s32(vzero, w0, x3, 0);
                            a4 = vdotq_laneq_s32(a4, w1, x0, 1);
                            a5 = vdotq_laneq_s32(a5, w1, x1, 1);
                            a6 = vdotq_laneq_s32(a6, w1, x2, 1);
                            a7 = vdotq_laneq_s32(a7, w1, x3, 1);
                            a4 = vdotq_laneq_s32(a4, w2, x0, 2);
                            a5 = vdotq_laneq_s32(a5, w2, x1, 2);
                            a6 = vdotq_laneq_s32(a6, w2, x2, 2);
                            a7 = vdotq_laneq_s32(a7, w2, x3, 2);
                            a4 = vdotq_laneq_s32(a4, w3, x0, 3);
                            a5 = vdotq_laneq_s32(a5, w3, x1, 3);
                            a6 = vdotq_laneq_s32(a6, w3, x2, 3);
                            a7 = vdotq_laneq_s32(a7, w3, x3, 3);

                            // Half 2 (k = 16..31): reuse w0..w3 registers (25/32 NEON regs, zero spills!)
                            r0 = vreinterpretq_s8_u8(vld1q_u8(w_ptr + 32));
                            r1 = vreinterpretq_s8_u8(vld1q_u8(w_ptr + 48));
                            w0 = vshrq_n_s8(vshlq_n_s8(r0, 4), 4);
                            w1 = vshrq_n_s8(r0, 4);
                            w2 = vshrq_n_s8(vshlq_n_s8(r1, 4), 4);
                            w3 = vshrq_n_s8(r1, 4);

                            x0 = vld1q_s8(xp + 0 * 32 + 16);
                            x1 = vld1q_s8(xp + 1 * 32 + 16);
                            x2 = vld1q_s8(xp + 2 * 32 + 16);
                            x3 = vld1q_s8(xp + 3 * 32 + 16);
                            a0 = vdotq_laneq_s32(a0, w0, x0, 0);
                            a1 = vdotq_laneq_s32(a1, w0, x1, 0);
                            a2 = vdotq_laneq_s32(a2, w0, x2, 0);
                            a3 = vdotq_laneq_s32(a3, w0, x3, 0);
                            a0 = vdotq_laneq_s32(a0, w1, x0, 1);
                            a1 = vdotq_laneq_s32(a1, w1, x1, 1);
                            a2 = vdotq_laneq_s32(a2, w1, x2, 1);
                            a3 = vdotq_laneq_s32(a3, w1, x3, 1);
                            a0 = vdotq_laneq_s32(a0, w2, x0, 2);
                            a1 = vdotq_laneq_s32(a1, w2, x1, 2);
                            a2 = vdotq_laneq_s32(a2, w2, x2, 2);
                            a3 = vdotq_laneq_s32(a3, w2, x3, 2);
                            a0 = vdotq_laneq_s32(a0, w3, x0, 3);
                            a1 = vdotq_laneq_s32(a1, w3, x1, 3);
                            a2 = vdotq_laneq_s32(a2, w3, x2, 3);
                            a3 = vdotq_laneq_s32(a3, w3, x3, 3);

                            x0 = vld1q_s8(xp + 4 * 32 + 16);
                            x1 = vld1q_s8(xp + 5 * 32 + 16);
                            x2 = vld1q_s8(xp + 6 * 32 + 16);
                            x3 = vld1q_s8(xp + 7 * 32 + 16);
                            a4 = vdotq_laneq_s32(a4, w0, x0, 0);
                            a5 = vdotq_laneq_s32(a5, w0, x1, 0);
                            a6 = vdotq_laneq_s32(a6, w0, x2, 0);
                            a7 = vdotq_laneq_s32(a7, w0, x3, 0);
                            a4 = vdotq_laneq_s32(a4, w1, x0, 1);
                            a5 = vdotq_laneq_s32(a5, w1, x1, 1);
                            a6 = vdotq_laneq_s32(a6, w1, x2, 1);
                            a7 = vdotq_laneq_s32(a7, w1, x3, 1);
                            a4 = vdotq_laneq_s32(a4, w2, x0, 2);
                            a5 = vdotq_laneq_s32(a5, w2, x1, 2);
                            a6 = vdotq_laneq_s32(a6, w2, x2, 2);
                            a7 = vdotq_laneq_s32(a7, w2, x3, 2);
                            a4 = vdotq_laneq_s32(a4, w3, x0, 3);
                            a5 = vdotq_laneq_s32(a5, w3, x1, 3);
                            a6 = vdotq_laneq_s32(a6, w3, x2, 3);
                            a7 = vdotq_laneq_s32(a7, w3, x3, 3);

                            float32x4_t wsc = load_fp16x4_as_f32(sc_ptr);
                            float32x4_t sv0 = vld1q_f32(sp);
                            float32x4_t sv1 = vld1q_f32(sp + 4);
                            s0 = vfmaq_f32(s0, vcvtq_f32_s32(a0), vmulq_laneq_f32(wsc, sv0, 0));
                            s1 = vfmaq_f32(s1, vcvtq_f32_s32(a1), vmulq_laneq_f32(wsc, sv0, 1));
                            s2 = vfmaq_f32(s2, vcvtq_f32_s32(a2), vmulq_laneq_f32(wsc, sv0, 2));
                            s3 = vfmaq_f32(s3, vcvtq_f32_s32(a3), vmulq_laneq_f32(wsc, sv0, 3));
                            s4 = vfmaq_f32(s4, vcvtq_f32_s32(a4), vmulq_laneq_f32(wsc, sv1, 0));
                            s5 = vfmaq_f32(s5, vcvtq_f32_s32(a5), vmulq_laneq_f32(wsc, sv1, 1));
                            s6 = vfmaq_f32(s6, vcvtq_f32_s32(a6), vmulq_laneq_f32(wsc, sv1, 2));
                            s7 = vfmaq_f32(s7, vcvtq_f32_s32(a7), vmulq_laneq_f32(wsc, sv1, 3));

                            w_ptr += 64;
                            sc_ptr += 4;
                            xp += 256;
                            sp += 8;
                        }
                        vst1q_f32(y_ptr + 0 * stride_y, s0); vst1q_f32(y_ptr + 1 * stride_y, s1);
                        vst1q_f32(y_ptr + 2 * stride_y, s2); vst1q_f32(y_ptr + 3 * stride_y, s3);
                        vst1q_f32(y_ptr + 4 * stride_y, s4); vst1q_f32(y_ptr + 5 * stride_y, s5);
                        vst1q_f32(y_ptr + 6 * stride_y, s6); vst1q_f32(y_ptr + 7 * stride_y, s7);
                    }
#else
                    for (int g = g0; g < g_end; ++g) {
                        for (int r = 0; r < 8; ++r) {
                            const int m = g * 8 + r;
                            if (first_k) {
                                QuantActQ8 x1{const_cast<float*>(x_scales + static_cast<size_t>(m) * stride_b),
                                              const_cast<int8_t*>(x_qs + static_cast<size_t>(m) * stride_q)};
                                PackedQ4Matrix sub{4, static_cast<int>(stride_q),
                                                   W_scales + (static_cast<size_t>(t) * nb) * 4,
                                                   W_qs + (static_cast<size_t>(t) * nb) * 64,
                                                   W_bias ? W_bias + row0 : nullptr};
                                gemv_q4_0_k4x4(sub, x1, Y + static_cast<size_t>(m) * stride_y + row0, nullptr);
                            }
                        }
                    }
#endif
                }
            }
        }

        // 2. Remainder tokens [m_rem_start .. M) (< 8 tokens: MR=4 + MR=1 inline epilogue)
        if (m_rem_start < M) {
            for (int t = t_start; t < t_end; ++t) {
                const int row0 = t * 4;
                const uint16_t* sc_base = W_scales + (static_cast<size_t>(t) * nb) * 4;
                const uint8_t* w_base = W_qs + (static_cast<size_t>(t) * nb) * 64;
                int m = m_rem_start;
#if defined(__aarch64__)
                const float32x4_t bias_v = W_bias ? vld1q_f32(W_bias + row0) : vdupq_n_f32(0.0f);
                for (; m + 4 <= M; m += 4) {
                    float32x4_t s0 = bias_v, s1 = bias_v, s2 = bias_v, s3 = bias_v;
                    const uint16_t* sc_ptr = sc_base;
                    const uint8_t* w_ptr = w_base;
                    const float* xs0 = x_scales + static_cast<size_t>(m + 0) * stride_b;
                    const float* xs1 = x_scales + static_cast<size_t>(m + 1) * stride_b;
                    const float* xs2 = x_scales + static_cast<size_t>(m + 2) * stride_b;
                    const float* xs3 = x_scales + static_cast<size_t>(m + 3) * stride_b;
                    const int8_t* xq0 = x_qs + static_cast<size_t>(m + 0) * stride_q;
                    const int8_t* xq1 = x_qs + static_cast<size_t>(m + 1) * stride_q;
                    const int8_t* xq2 = x_qs + static_cast<size_t>(m + 2) * stride_q;
                    const int8_t* xq3 = x_qs + static_cast<size_t>(m + 3) * stride_q;
                    for (int b = 0; b < nb; ++b) {
                        __builtin_prefetch(w_ptr + 256, 0, 3);
                        int8x16_t r0 = vreinterpretq_s8_u8(vld1q_u8(w_ptr + 0));
                        int8x16_t r1 = vreinterpretq_s8_u8(vld1q_u8(w_ptr + 16));
                        int8x16_t r2 = vreinterpretq_s8_u8(vld1q_u8(w_ptr + 32));
                        int8x16_t r3 = vreinterpretq_s8_u8(vld1q_u8(w_ptr + 48));
                        int8x16_t w0 = vshrq_n_s8(vshlq_n_s8(r0, 4), 4), w1 = vshrq_n_s8(r0, 4);
                        int8x16_t w2 = vshrq_n_s8(vshlq_n_s8(r1, 4), 4), w3 = vshrq_n_s8(r1, 4);
                        int8x16_t w4 = vshrq_n_s8(vshlq_n_s8(r2, 4), 4), w5 = vshrq_n_s8(r2, 4);
                        int8x16_t w6 = vshrq_n_s8(vshlq_n_s8(r3, 4), 4), w7 = vshrq_n_s8(r3, 4);
                        float32x4_t wsc = load_fp16x4_as_f32(sc_ptr);
                        const int off = b * kQuantBlock;
                        auto step4 = [&](const int8_t* xq, float xs, float32x4_t& s) {
                            int8x16_t a = vld1q_s8(xq + off), b2 = vld1q_s8(xq + off + 16);
                            int32x4_t acc = vdupq_n_s32(0);
                            acc = vdotq_laneq_s32(acc, w0, a, 0); acc = vdotq_laneq_s32(acc, w1, a, 1);
                            acc = vdotq_laneq_s32(acc, w2, a, 2); acc = vdotq_laneq_s32(acc, w3, a, 3);
                            acc = vdotq_laneq_s32(acc, w4, b2, 0); acc = vdotq_laneq_s32(acc, w5, b2, 1);
                            acc = vdotq_laneq_s32(acc, w6, b2, 2); acc = vdotq_laneq_s32(acc, w7, b2, 3);
                            s = vfmaq_f32(s, vcvtq_f32_s32(acc), vmulq_n_f32(wsc, xs));
                        };
                        step4(xq0, xs0[b], s0); step4(xq1, xs1[b], s1);
                        step4(xq2, xs2[b], s2); step4(xq3, xs3[b], s3);
                        w_ptr += 64; sc_ptr += 4;
                    }
                    float* yp = Y + static_cast<size_t>(m) * stride_y + row0;
                    vst1q_f32(yp + 0 * stride_y, s0); vst1q_f32(yp + 1 * stride_y, s1);
                    vst1q_f32(yp + 2 * stride_y, s2); vst1q_f32(yp + 3 * stride_y, s3);
                }
                for (; m < M; ++m) {
                    float32x4_t s = bias_v;
                    const uint16_t* sc_ptr = sc_base;
                    const uint8_t* w_ptr = w_base;
                    const float* xs = x_scales + static_cast<size_t>(m) * stride_b;
                    const int8_t* xq = x_qs + static_cast<size_t>(m) * stride_q;
                    for (int b = 0; b < nb; ++b) {
                        const int off = b * kQuantBlock;
                        int8x16_t a = vld1q_s8(xq + off), b2 = vld1q_s8(xq + off + 16);
                        int8x16_t r0 = vreinterpretq_s8_u8(vld1q_u8(w_ptr + 0));
                        int8x16_t r1 = vreinterpretq_s8_u8(vld1q_u8(w_ptr + 16));
                        int8x16_t r2 = vreinterpretq_s8_u8(vld1q_u8(w_ptr + 32));
                        int8x16_t r3 = vreinterpretq_s8_u8(vld1q_u8(w_ptr + 48));
                        int32x4_t acc = vdupq_n_s32(0);
                        acc = vdotq_laneq_s32(acc, vshrq_n_s8(vshlq_n_s8(r0, 4), 4), a,  0);
                        acc = vdotq_laneq_s32(acc, vshrq_n_s8(r0, 4),                a,  1);
                        acc = vdotq_laneq_s32(acc, vshrq_n_s8(vshlq_n_s8(r1, 4), 4), a,  2);
                        acc = vdotq_laneq_s32(acc, vshrq_n_s8(r1, 4),                a,  3);
                        acc = vdotq_laneq_s32(acc, vshrq_n_s8(vshlq_n_s8(r2, 4), 4), b2, 0);
                        acc = vdotq_laneq_s32(acc, vshrq_n_s8(r2, 4),                b2, 1);
                        acc = vdotq_laneq_s32(acc, vshrq_n_s8(vshlq_n_s8(r3, 4), 4), b2, 2);
                        acc = vdotq_laneq_s32(acc, vshrq_n_s8(r3, 4),                b2, 3);
                        s = vfmaq_f32(s, vcvtq_f32_s32(acc), vmulq_n_f32(load_fp16x4_as_f32(sc_ptr), xs[b]));
                        w_ptr += 64; sc_ptr += 4;
                    }
                    vst1q_f32(Y + static_cast<size_t>(m) * stride_y + row0, s);
                }
#else
                for (; m < M; ++m) {
                    QuantActQ8 x1{const_cast<float*>(x_scales + static_cast<size_t>(m) * stride_b),
                                  const_cast<int8_t*>(x_qs + static_cast<size_t>(m) * stride_q)};
                    PackedQ4Matrix sub{4, static_cast<int>(stride_q), sc_base, w_base, W_bias ? W_bias + row0 : nullptr};
                    gemv_q4_0_k4x4(sub, x1, Y + static_cast<size_t>(m) * stride_y + row0, nullptr);
                }
#endif
            }
        }
    };

    if (pool && ntiles >= 8) {
        pool->parallel_for(ntiles, 4, kernel);
    } else {
        kernel(0, ntiles);
    }
}

}  // namespace pv
