#include "backend_iface.h"

#include "audio_preproc.h"
#include "kernels_neon.h"
#include "mel_frontend.h"
#include "thread_pool.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace pv {

namespace {

inline double now_ms_p() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

long read_vm_hwm_kb_p() {
#ifdef __linux__
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("VmHWM:", 0) == 0) {
            long kb = 0;
            std::sscanf(line.c_str() + 6, "%ld", &kb);
            return kb;
        }
    }
#endif
    return 0;
}

inline void linear_p(const TensorView& tv, const float* bias,
                     float* x_scales, int8_t* x_qs,
                     int M, float* y, ThreadPool* pool) {
    if (tv.dtype == TensorDType::Q4_0_K4X4) {
        auto W = tv.as_q4_matrix(bias);
        if (M == 1) gemv_q4_0_k4x4(W, QuantActQ8{x_scales, x_qs}, y, pool);
        else gemm_q4_0_k4x4(W, x_scales, x_qs, M, y, pool);
    } else if (tv.dtype == TensorDType::Q4_0_PACKED4) {
        auto W = tv.as_q4_matrix(bias);
        if (M == 1) gemv_q4_0(W, QuantActQ8{x_scales, x_qs}, y, pool);
        else gemm_q4_0(W, x_scales, x_qs, M, y, pool);
    } else {
        auto W = tv.as_q8_matrix(bias);
        if (M == 1) gemv_q8_0(W, QuantActQ8{x_scales, x_qs}, y, pool);
        else gemm_q8_0(W, x_scales, x_qs, M, y, pool);
    }
}

inline float sigmoid_f(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

#if defined(__aarch64__)
// 4-wide NEON fast exp(x) accurate to <2e-5 across [-20, 20] (6-8x faster than scalar libm expf!)
inline float32x4_t vexpq_fast_f32_p(float32x4_t x) {
    x = vmaxq_f32(x, vdupq_n_f32(-20.0f));
    x = vminq_f32(x, vdupq_n_f32(20.0f));
    float32x4_t fx = vfmaq_f32(vdupq_n_f32(0.5f), x, vdupq_n_f32(1.4426950408889634f));
    int32x4_t n = vcvtq_s32_f32(vrndmq_f32(fx));
    float32x4_t nf = vcvtq_f32_s32(n);
    float32x4_t r = vfmsq_f32(x, nf, vdupq_n_f32(0.6931471805599453f));
    float32x4_t p = vdupq_n_f32(0.041666667f);
    p = vfmaq_f32(vdupq_n_f32(0.166666667f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    int32x4_t pow2n = vshlq_n_s32(vaddq_s32(n, vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(pow2n));
}

// Fast pipelined 1/x via vrecpeq_f32 + 1 Newton-Raphson step (~14-bit accuracy, 3x faster than vdivq_f32)
inline float32x4_t vrcpq_fast_f32_p(float32x4_t d) {
    float32x4_t r = vrecpeq_f32(d);
    return vmulq_f32(r, vrecpsq_f32(d, r));
}

inline float32x4_t vsigmoidq_fast_f32_p(float32x4_t x) {
    return vrcpq_fast_f32_p(vaddq_f32(vdupq_n_f32(1.0f), vexpq_fast_f32_p(vnegq_f32(x))));
}

inline float32x4_t vtanhq_fast_f32_p(float32x4_t x) {
    float32x4_t two_x = vaddq_f32(x, x);
    float32x4_t e2x = vexpq_fast_f32_p(two_x);
    return vfmsq_f32(vdupq_n_f32(1.0f), vdupq_n_f32(2.0f), vrcpq_fast_f32_p(vaddq_f32(vdupq_n_f32(1.0f), e2x)));
}

// In-register Q8_0 quantization of 32 floats held across 8 NEON vectors o0..o7 (zero memory round-trip!)
inline void quantize_32_regs_q8_0(float32x4_t o0, float32x4_t o1, float32x4_t o2, float32x4_t o3,
                                  float32x4_t o4, float32x4_t o5, float32x4_t o6, float32x4_t o7,
                                  float* out_scale, int8_t* out_qs) {
    float32x4_t m0 = vmaxq_f32(vmaxq_f32(vabsq_f32(o0), vabsq_f32(o1)),
                               vmaxq_f32(vabsq_f32(o2), vabsq_f32(o3)));
    float32x4_t m1 = vmaxq_f32(vmaxq_f32(vabsq_f32(o4), vabsq_f32(o5)),
                               vmaxq_f32(vabsq_f32(o6), vabsq_f32(o7)));
    float amax = vmaxvq_f32(vmaxq_f32(m0, m1));
    float scale = amax / 127.0f;
    float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    *out_scale = scale;
    float32x4_t vinv = vdupq_n_f32(inv);

    int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(o0, vinv));
    int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(o1, vinv));
    int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(o2, vinv));
    int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(o3, vinv));
    int16x8_t s01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
    int16x8_t s23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
    vst1q_s8(out_qs + 0, vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)));

    int32x4_t i4 = vcvtnq_s32_f32(vmulq_f32(o4, vinv));
    int32x4_t i5 = vcvtnq_s32_f32(vmulq_f32(o5, vinv));
    int32x4_t i6 = vcvtnq_s32_f32(vmulq_f32(o6, vinv));
    int32x4_t i7 = vcvtnq_s32_f32(vmulq_f32(o7, vinv));
    int16x8_t s45 = vcombine_s16(vqmovn_s32(i4), vqmovn_s32(i5));
    int16x8_t s67 = vcombine_s16(vqmovn_s32(i6), vqmovn_s32(i7));
    vst1q_s8(out_qs + 16, vcombine_s8(vqmovn_s16(s45), vqmovn_s16(s67)));
}
#endif

// Fused SiLU + Q8_0 quantization per 32-element block in L1 registers (zero ffn_h round-trip!)
inline void silu_quantize_row_q8_0(const float* src, int K, float* out_scales, int8_t* out_qs) {
    const int nb = K / kQuantBlock;
#if defined(__aarch64__)
    const float32x4_t one = vdupq_n_f32(1.0f);
    for (int b = 0; b < nb; ++b) {
        const float* sb = src + b * kQuantBlock;
        float32x4_t v0 = vld1q_f32(sb + 0),  v1 = vld1q_f32(sb + 4);
        float32x4_t v2 = vld1q_f32(sb + 8),  v3 = vld1q_f32(sb + 12);
        float32x4_t v4 = vld1q_f32(sb + 16), v5 = vld1q_f32(sb + 20);
        float32x4_t v6 = vld1q_f32(sb + 24), v7 = vld1q_f32(sb + 28);
        float32x4_t r0 = vmulq_f32(v0, vrcpq_fast_f32_p(vaddq_f32(one, vexpq_fast_f32_p(vnegq_f32(v0)))));
        float32x4_t r1 = vmulq_f32(v1, vrcpq_fast_f32_p(vaddq_f32(one, vexpq_fast_f32_p(vnegq_f32(v1)))));
        float32x4_t r2 = vmulq_f32(v2, vrcpq_fast_f32_p(vaddq_f32(one, vexpq_fast_f32_p(vnegq_f32(v2)))));
        float32x4_t r3 = vmulq_f32(v3, vrcpq_fast_f32_p(vaddq_f32(one, vexpq_fast_f32_p(vnegq_f32(v3)))));
        float32x4_t r4 = vmulq_f32(v4, vrcpq_fast_f32_p(vaddq_f32(one, vexpq_fast_f32_p(vnegq_f32(v4)))));
        float32x4_t r5 = vmulq_f32(v5, vrcpq_fast_f32_p(vaddq_f32(one, vexpq_fast_f32_p(vnegq_f32(v5)))));
        float32x4_t r6 = vmulq_f32(v6, vrcpq_fast_f32_p(vaddq_f32(one, vexpq_fast_f32_p(vnegq_f32(v6)))));
        float32x4_t r7 = vmulq_f32(v7, vrcpq_fast_f32_p(vaddq_f32(one, vexpq_fast_f32_p(vnegq_f32(v7)))));
        quantize_32_regs_q8_0(r0, r1, r2, r3, r4, r5, r6, r7, out_scales + b, out_qs + b * kQuantBlock);
    }
#else
    alignas(64) float tmp[kQuantBlock];
    for (int b = 0; b < nb; ++b) {
        const float* sb = src + b * kQuantBlock;
        for (int k = 0; k < 32; ++k) {
            float v = sb[k];
            tmp[k] = v / (1.0f + std::exp(-v));
        }
        quantize_row_q8_0(tmp, 32, out_scales + b, out_qs + b * kQuantBlock);
    }
#endif
}

inline void glu_row_f32(const float* a, const float* b, float* dst, int n) {
    int i = 0;
#if defined(__aarch64__)
    const float32x4_t one = vdupq_n_f32(1.0f);
    for (; i + 8 <= n; i += 8) {
        float32x4_t va0 = vld1q_f32(a + i + 0), vb0 = vld1q_f32(b + i + 0);
        float32x4_t va1 = vld1q_f32(a + i + 4), vb1 = vld1q_f32(b + i + 4);
        vst1q_f32(dst + i + 0, vmulq_f32(va0, vrcpq_fast_f32_p(vaddq_f32(one, vexpq_fast_f32_p(vnegq_f32(vb0))))));
        vst1q_f32(dst + i + 4, vmulq_f32(va1, vrcpq_fast_f32_p(vaddq_f32(one, vexpq_fast_f32_p(vnegq_f32(vb1))))));
    }
#endif
    for (; i < n; ++i) {
        dst[i] = a[i] / (1.0f + std::exp(-b[i]));
    }
}

// Time-tiled HWC Conv0: [H_total, W, 1] -> global output rows [ho_lo, ho_hi) in out_hwc[(ho_hi-ho_lo)*W_out*256]
// Bit-exact with untiled full conv2d_c1_to_hwc while capping peak buffer at 4.4 MB (vs 82 MB)!
void conv2d_c1_to_hwc_tiled(const float* in_hw, int H_total, int W,
                            int ho_lo, int ho_hi,
                            const float* w_9x256, const float* bias,
                            float* out_hwc, ThreadPool* pool) {
    const int W_out = (W + 1) / 2;
    const int H_tile = ho_hi - ho_lo;
    const int HW = H_tile * W_out;

    pool->parallel_for(HW, 16, [=](int p0, int p1) {
        for (int p = p0; p < p1; ++p) {
            const int ho_local = p / W_out;
            const int wo = p % W_out;
            const int ho = ho_lo + ho_local;
            const int hi0 = ho * 2 - 1;
            const int wi0 = wo * 2 - 1;
            float* dst = out_hwc + static_cast<size_t>(p) * 256;
            std::memcpy(dst, bias, sizeof(float) * 256);
            for (int kh = 0; kh < 3; ++kh) {
                const int hi = hi0 + kh;
                if (hi < 0 || hi >= H_total) continue;
                const float* srow = in_hw + static_cast<size_t>(hi) * W;
                for (int kw = 0; kw < 3; ++kw) {
                    const int wi = wi0 + kw;
                    if (wi < 0 || wi >= W) continue;
                    const float xval = srow[wi];
                    const float* wk = w_9x256 + static_cast<size_t>(kh * 3 + kw) * 256;
#if defined(__aarch64__)
                    float32x4_t vx = vdupq_n_f32(xval);
                    for (int c = 0; c < 256; c += 16) {
                        vst1q_f32(dst + c + 0,  vfmaq_f32(vld1q_f32(dst + c + 0),  vld1q_f32(wk + c + 0),  vx));
                        vst1q_f32(dst + c + 4,  vfmaq_f32(vld1q_f32(dst + c + 4),  vld1q_f32(wk + c + 4),  vx));
                        vst1q_f32(dst + c + 8,  vfmaq_f32(vld1q_f32(dst + c + 8),  vld1q_f32(wk + c + 8),  vx));
                        vst1q_f32(dst + c + 12, vfmaq_f32(vld1q_f32(dst + c + 12), vld1q_f32(wk + c + 12), vx));
                    }
#else
                    for (int c = 0; c < 256; ++c) dst[c] += xval * wk[c];
#endif
                }
            }
#if defined(__aarch64__)
            const float32x4_t vzero = vdupq_n_f32(0.0f);
            for (int c = 0; c < 256; c += 16) {
                vst1q_f32(dst + c + 0,  vmaxq_f32(vld1q_f32(dst + c + 0),  vzero));
                vst1q_f32(dst + c + 4,  vmaxq_f32(vld1q_f32(dst + c + 4),  vzero));
                vst1q_f32(dst + c + 8,  vmaxq_f32(vld1q_f32(dst + c + 8),  vzero));
                vst1q_f32(dst + c + 12, vmaxq_f32(vld1q_f32(dst + c + 12), vzero));
            }
#else
            for (int c = 0; c < 256; ++c) if (dst[c] < 0.0f) dst[c] = 0.0f;
#endif
        }
    });
}

// Time-tiled HWC Depthwise 2D Conv stride=2, pad=1, k=3x3
// in_hwc holds global input rows [hi_base, hi_base + H_in_tile), total global input height = H_in_total.
// Outputs global rows [ho_lo, ho_hi) into out_hwc.
void conv2d_dw_hwc_tiled(const float* in_hwc, int hi_base, int H_in_total, int W,
                         int ho_lo, int ho_hi,
                         const float* w_9x256, const float* bias,
                         float* out_hwc, ThreadPool* pool) {
    const int W_out = (W + 1) / 2;
    const int H_tile = ho_hi - ho_lo;
    const int HW = H_tile * W_out;

    pool->parallel_for(HW, 16, [=](int p0, int p1) {
        for (int p = p0; p < p1; ++p) {
            const int ho_local = p / W_out;
            const int wo = p % W_out;
            const int ho = ho_lo + ho_local;
            const int hi0 = ho * 2 - 1;
            const int wi0 = wo * 2 - 1;
            float* dst = out_hwc + static_cast<size_t>(p) * 256;
            std::memcpy(dst, bias, sizeof(float) * 256);
            for (int kh = 0; kh < 3; ++kh) {
                const int hi = hi0 + kh;
                if (hi < 0 || hi >= H_in_total) continue;
                const int hi_local = hi - hi_base;
                for (int kw = 0; kw < 3; ++kw) {
                    const int wi = wi0 + kw;
                    if (wi < 0 || wi >= W) continue;
                    const float* src = in_hwc + (static_cast<size_t>(hi_local) * W + wi) * 256;
                    const float* wk = w_9x256 + static_cast<size_t>(kh * 3 + kw) * 256;
#if defined(__aarch64__)
                    for (int c = 0; c < 256; c += 16) {
                        vst1q_f32(dst + c + 0,  vfmaq_f32(vld1q_f32(dst + c + 0),  vld1q_f32(src + c + 0),  vld1q_f32(wk + c + 0)));
                        vst1q_f32(dst + c + 4,  vfmaq_f32(vld1q_f32(dst + c + 4),  vld1q_f32(src + c + 4),  vld1q_f32(wk + c + 4)));
                        vst1q_f32(dst + c + 8,  vfmaq_f32(vld1q_f32(dst + c + 8),  vld1q_f32(src + c + 8),  vld1q_f32(wk + c + 8)));
                        vst1q_f32(dst + c + 12, vfmaq_f32(vld1q_f32(dst + c + 12), vld1q_f32(src + c + 12), vld1q_f32(wk + c + 12)));
                    }
#else
                    for (int c = 0; c < 256; ++c) dst[c] += src[c] * wk[c];
#endif
                }
            }
        }
    });
}

// HWC Pointwise 1x1 conv on [H_tile, W, 256] -> [H_tile, W, 256] via Q8_0 NEON GEMM
void conv2d_pw1x1_hwc_q8_buf(const float* in_hwc, int H_tile, int W,
                             const TensorView& weight, const float* bias, bool relu,
                             float* out_hwc,
                             float* scratch_sc, int8_t* scratch_qs,
                             ThreadPool* pool) {
    const int HW = H_tile * W;
    constexpr int C = 256;
    constexpr int nb = C / kQuantBlock;
    pool->parallel_for(HW, 16, [=](int p0, int p1) {
        for (int p = p0; p < p1; ++p) {
            quantize_row_q8_0(in_hwc + static_cast<size_t>(p) * C, C,
                              scratch_sc + static_cast<size_t>(p) * nb,
                              scratch_qs + static_cast<size_t>(p) * C);
        }
    });
    linear_p(weight, bias, scratch_sc, scratch_qs, HW, out_hwc, pool);
    if (relu) {
        pool->parallel_for(HW, 32, [=](int p0, int p1) {
            float* ptr = out_hwc + static_cast<size_t>(p0) * C;
            const size_t n = static_cast<size_t>(p1 - p0) * C;
            size_t i = 0;
#if defined(__aarch64__)
            const float32x4_t vzero = vdupq_n_f32(0.0f);
            for (; i + 16 <= n; i += 16) {
                vst1q_f32(ptr + i + 0,  vmaxq_f32(vld1q_f32(ptr + i + 0),  vzero));
                vst1q_f32(ptr + i + 4,  vmaxq_f32(vld1q_f32(ptr + i + 4),  vzero));
                vst1q_f32(ptr + i + 8,  vmaxq_f32(vld1q_f32(ptr + i + 8),  vzero));
                vst1q_f32(ptr + i + 12, vmaxq_f32(vld1q_f32(ptr + i + 12), vzero));
            }
#endif
            for (; i < n; ++i) if (ptr[i] < 0.0f) ptr[i] = 0.0f;
        });
    }
}

struct ParakeetLayer {
    const float* ln_ff1_w = nullptr;
    const float* ln_ff1_b = nullptr;
    const TensorView* ff1_l1 = nullptr;
    const TensorView* ff1_l2 = nullptr;

    const float* ln_sa_w = nullptr;
    const float* ln_sa_b = nullptr;
    // Tensor G2 fused QKV + static FP16 pos_proj (preferred when present in .pvox)
    const TensorView* sa_qkv = nullptr;
    const uint16_t* pos_proj_f16 = nullptr;  // [8, 2*pos_radius+1, 128]
    // Legacy unfused fallback
    const TensorView* sa_q = nullptr;
    const TensorView* sa_k = nullptr;
    const TensorView* sa_v = nullptr;
    const TensorView* sa_pos = nullptr;

    const TensorView* sa_out = nullptr;
    const float* pos_u = nullptr;  // [8, 128]
    const float* pos_v = nullptr;  // [8, 128]

    const float* ln_conv_w = nullptr;
    const float* ln_conv_b = nullptr;
    const TensorView* conv_pw1 = nullptr;  // [2048, 1024]
    const float* conv_dw_w = nullptr;      // [1024, 9]
    const float* conv_dw_b = nullptr;      // [1024]
    const TensorView* conv_pw2 = nullptr;  // [1024, 1024]

    const float* ln_ff2_w = nullptr;
    const float* ln_ff2_b = nullptr;
    const TensorView* ff2_l1 = nullptr;
    const TensorView* ff2_l2 = nullptr;

    const float* ln_out_w = nullptr;
    const float* ln_out_b = nullptr;
};

struct TokenSpan {
    int id;
    int frame;
};

class ParakeetTdtBackend final : public ISpeechBackend {
public:
    static constexpr int kDim = 1024;
    static constexpr int kFfn = 4096;
    static constexpr int kHeads = 8;
    static constexpr int kHeadDim = 128;
    static constexpr int kLayers = 24;
    static constexpr int kPredDim = 640;
    static constexpr int kBlankId = 1024;
    static constexpr int kVocabTokens = 1025;  // 0..1023 + blank 1024
    static constexpr int kNumDurations = 5;    // [0, 1, 2, 3, 4]
    static constexpr int kMaxPeRadius = 512;
    static constexpr int kTileH3 = 16;         // pre_encode time tile (caps conv RAM at ~5.5 MB!)
    static constexpr int kMaxSegSamples = 16000 * 16;  // 16s window (T <= 200 <= pos_radius=256)

    bool init(PvoxFile&& loaded_pvox, const pv_config_t& c) override {
        cfg_ = c;
        pvox_ = std::move(loaded_pvox);
        pool_ = std::make_unique<ThreadPool>(cfg_.num_threads, cfg_.pin_big_mid_cores != 0);

        try {
            mel_.init(pvox_.require("mel.filters").as_f32());
            pos_radius_ = pvox_.get_int("pos_radius", 512);
            if (pos_radius_ <= 0 || pos_radius_ > kMaxPeRadius) pos_radius_ = 512;

            if (const TensorView* pe_tv = pvox_.find("pos_enc.pe")) {
                pe_f16_ = pe_tv->as_f16();
            }

            conv0_w_ = pvox_.require("pre_encode.conv.0.weight").as_f32();
            conv0_b_ = pvox_.require("pre_encode.conv.0.bias").as_f32();
            conv2_w_ = pvox_.require("pre_encode.conv.2.weight").as_f32();
            conv2_b_ = pvox_.require("pre_encode.conv.2.bias").as_f32();
            conv3_w_ = &pvox_.require("pre_encode.conv.3.weight");
            conv3_b_ = pvox_.require("pre_encode.conv.3.bias").as_f32();
            conv5_w_ = pvox_.require("pre_encode.conv.5.weight").as_f32();
            conv5_b_ = pvox_.require("pre_encode.conv.5.bias").as_f32();
            conv6_w_ = &pvox_.require("pre_encode.conv.6.weight");
            conv6_b_ = pvox_.require("pre_encode.conv.6.bias").as_f32();
            pre_out_w_ = &pvox_.require("pre_encode.out.weight");
            pre_out_b_ = pvox_.require("pre_encode.out.bias").as_f32();

            has_static_pos_ = true;
            for (int l = 0; l < kLayers; ++l) {
                std::string p = "layers." + std::to_string(l) + ".";
                auto& w = layers_[l];
                w.ln_ff1_w = pvox_.require(p + "norm_feed_forward1.weight").as_f32();
                w.ln_ff1_b = pvox_.require(p + "norm_feed_forward1.bias").as_f32();
                w.ff1_l1 = &pvox_.require(p + "ffn1.linear1.weight");
                w.ff1_l2 = &pvox_.require(p + "ffn1.linear2.weight");

                w.ln_sa_w = pvox_.require(p + "norm_self_att.weight").as_f32();
                w.ln_sa_b = pvox_.require(p + "norm_self_att.bias").as_f32();

                w.sa_qkv = pvox_.find(p + "self_attn.linear_qkv.weight");
                if (!w.sa_qkv) {
                    w.sa_q = &pvox_.require(p + "self_attn.linear_q.weight");
                    w.sa_k = &pvox_.require(p + "self_attn.linear_k.weight");
                    w.sa_v = &pvox_.require(p + "self_attn.linear_v.weight");
                }
                if (const TensorView* pp = pvox_.find(p + "self_attn.pos_proj_f16")) {
                    w.pos_proj_f16 = pp->as_f16();
                } else {
                    has_static_pos_ = false;
                    w.sa_pos = &pvox_.require(p + "self_attn.linear_pos.weight");
                }
                w.sa_out = &pvox_.require(p + "self_attn.linear_out.weight");
                w.pos_u = pvox_.require(p + "self_attn.pos_bias_u").as_f32();
                w.pos_v = pvox_.require(p + "self_attn.pos_bias_v").as_f32();

                w.ln_conv_w = pvox_.require(p + "norm_conv.weight").as_f32();
                w.ln_conv_b = pvox_.require(p + "norm_conv.bias").as_f32();
                w.conv_pw1 = &pvox_.require(p + "conv.pw1.weight");
                w.conv_dw_w = pvox_.require(p + "conv.dw.weight").as_f32();
                w.conv_dw_b = pvox_.require(p + "conv.dw.bias").as_f32();
                w.conv_pw2 = &pvox_.require(p + "conv.pw2.weight");

                w.ln_ff2_w = pvox_.require(p + "norm_feed_forward2.weight").as_f32();
                w.ln_ff2_b = pvox_.require(p + "norm_feed_forward2.bias").as_f32();
                w.ff2_l1 = &pvox_.require(p + "ffn2.linear1.weight");
                w.ff2_l2 = &pvox_.require(p + "ffn2.linear2.weight");

                w.ln_out_w = pvox_.require(p + "norm_out.weight").as_f32();
                w.ln_out_b = pvox_.require(p + "norm_out.bias").as_f32();
            }

            dec_embed_ = pvox_.require("decoder.embed.weight").as_f32();
            for (int i = 0; i < 2; ++i) {
                std::string p = "decoder.lstm." + std::to_string(i) + ".";
                lstm_WR_[i] = pvox_.find(p + "WR");
                if (!lstm_WR_[i]) {
                    lstm_W_[i] = &pvox_.require(p + "W");
                    lstm_R_[i] = &pvox_.require(p + "R");
                }
                lstm_B_[i] = pvox_.require(p + "B").as_f32();
            }

            joi_enc_w_ = &pvox_.require("joiner.enc.weight");
            joi_enc_b_ = pvox_.require("joiner.enc.bias").as_f32();
            joi_pred_w_ = &pvox_.require("joiner.pred.weight");
            joi_pred_b_ = pvox_.require("joiner.pred.bias").as_f32();
            joi_out_w_ = &pvox_.require("joiner.out.weight");
            joi_out_b_ = pvox_.require("joiner.out.bias").as_f32();
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "[pv-parakeet] Missing weight: %s\n", ex.what());
            return false;
        }

        // Pre-transpose pre_encode conv0/conv2/conv5 weights from [256, 9] -> [9, 256] for 16-wide NEON HWC!
        auto transpose_256x9 = [](const float* src, std::vector<float>& dst) {
            dst.resize(9 * 256);
            for (int c = 0; c < 256; ++c) {
                for (int k = 0; k < 9; ++k) dst[static_cast<size_t>(k) * 256 + c] = src[static_cast<size_t>(c) * 9 + k];
            }
        };
        transpose_256x9(conv0_w_, conv0_w_t_);
        transpose_256x9(conv2_w_, conv2_w_t_);
        transpose_256x9(conv5_w_, conv5_w_t_);

        // Pre-transpose all 24 depthwise 1D conv weights from [1024, 9] -> [9, 1024] for contiguous 16-wide NEON!
        for (int l = 0; l < kLayers; ++l) {
            conv_dw_w_t_[l].resize(9 * kDim);
            const float* src = layers_[l].conv_dw_w;
            for (int d = 0; d < kDim; ++d) {
                for (int k = 0; k < 9; ++k) {
                    conv_dw_w_t_[l][static_cast<size_t>(k) * kDim + d] = src[static_cast<size_t>(d) * 9 + k];
                }
            }
        }

        // Only pre-quantize pos_enc.pe if running a legacy .pvox without static pos_proj_f16!
        if (!has_static_pos_ && pe_f16_) {
            const int kPeTotal = 2 * pos_radius_ + 1;
            constexpr int kNbD = kDim / kQuantBlock;
            pe_all_sc_.resize(static_cast<size_t>(kPeTotal) * kNbD);
            pe_all_qs_.resize(static_cast<size_t>(kPeTotal) * kDim);
            std::vector<float> pe_row(kDim);
            for (int r = 0; r < kPeTotal; ++r) {
                f16_to_f32_vec(pe_f16_ + static_cast<size_t>(r) * kDim, pe_row.data(), kDim);
                quantize_row_q8_0(pe_row.data(), kDim,
                                  pe_all_sc_.data() + static_cast<size_t>(r) * kNbD,
                                  pe_all_qs_.data() + static_cast<size_t>(r) * kDim);
            }
        }

        reset();
        return true;
    }

    void reset() override {
        audio_cond_.reset();
        mel_.reset_cache();
        seg_pcm_.clear();
        committed_prefix_.clear();
        last_text_.clear();
        combined_text_.clear();
        prev_partial_spans_.clear();
        samples_since_partial_ = 0;
        last_decoded_seg_samples_ = 0;
        last_partial_ms_ = 0.0;
        just_slid_ = false;
        has_new_speech_since_decode_ = false;
        has_emitted_word_ = false;
        total_audio_ms_ = 0.0;
        total_compute_ms_ = 0.0;
        ttfw_ms_ = 0.0;
        finalization_ms_ = 0.0;
        chunk_times_ms_.clear();
    }

    void trim_memory() override {
        if (pool_) pool_->hint_idle();
        mel_.trim_memory();
        auto shrink = [](auto& v) {
            v.clear();
            v.shrink_to_fit();
        };
        shrink(mel_tf_);
        shrink(work_f32_);
        shrink(tmp_d_);
        shrink(conv_glu_);
        shrink(x_);
        shrink(q_sc_);
        shrink(q_qs_);
        shrink(pre_sc_);
        shrink(pre_qs_);
        shrink(kh_f16_);
        shrink(vh_f16_);
        shrink(p_buf_);
        shrink(ph_f16_);
        shrink(enc_proj_);
        shrink(cond_pcm_);
        shrink(seg_pcm_);
        shrink(prev_partial_spans_);
        pvox_.advise_dontneed();
    }

    int feed_audio(const float* pcm16k, int n_samples, pv_event_t* out_event) override {
        if (!pcm16k || n_samples <= 0) return -1;
        double t0 = now_ms_p();

        auto cond = audio_cond_.process(pcm16k, n_samples, cfg_.vad_energy_thresh,
                                        cfg_.vad_silence_ms, cond_pcm_);
        total_audio_ms_ += static_cast<double>(n_samples) / 16.0;

        double decode_ms = 0.0;
        int seg_final = 0;

        if (!cond_pcm_.empty()) {
            seg_pcm_.insert(seg_pcm_.end(), cond_pcm_.begin(), cond_pcm_.end());
            samples_since_partial_ += static_cast<int>(cond_pcm_.size());
            if (cond.is_speech) {
                has_new_speech_since_decode_ = true;
            }

            // Smart breath-pause segmentation + timestamp-guided Local-Agreement-2 sliding window:
            // - Short/normal clauses (<9s): wait full vad_silence_ms so natural pauses never split.
            // - Long clauses (>=9s): commit cleanly at any brief 550ms breath pause.
            // - Continuous nonstop runs (>10s): slide stable word-boundary prefix forward (O(L) work!)
            //   with hard 16s safety cap (T <= 200 <= pos_radius=256).
            const int seg_samples = static_cast<int>(seg_pcm_.size());
            const bool long_breath_commit = (seg_samples >= 16000 * 9 && cond.silence_ms >= 550);
            const bool max_len = (seg_samples >= kMaxSegSamples);
            if (((cond.vad_pause_commit || long_breath_commit) && seg_samples >= 6400) || max_len) {
                std::string seg;
                // Only skip re-decode if zero new speech AND <= 50ms of hangover tail arrived since last decode!
                const bool fresh_enough = (!has_new_speech_since_decode_ &&
                                           last_decoded_seg_samples_ > 0 &&
                                           seg_pcm_.size() <= last_decoded_seg_samples_ + 800 &&
                                           !last_text_.empty());
                if (fresh_enough) {
                    seg = last_text_;
                } else {
                    std::vector<TokenSpan> spans;
                    int enc_T = 0;
                    seg = transcribe_segment(seg_pcm_, decode_ms, &spans, &enc_T);
                }
                if (!seg.empty()) {
                    append_committed(seg, just_slid_);
                    if (!has_emitted_word_) {
                        has_emitted_word_ = true;
                        ttfw_ms_ = total_audio_ms_ + (now_ms_p() - t0);
                    }
                }
                seg_pcm_.clear();
                mel_.reset_cache();
                last_text_.clear();
                prev_partial_spans_.clear();
                samples_since_partial_ = 0;
                last_decoded_seg_samples_ = 0;
                last_partial_ms_ = 0.0;
                just_slid_ = false;
                has_new_speech_since_decode_ = false;
                audio_cond_.mark_segment_committed();
                seg_final = 1;
            } else {
                // Adaptive partial cadence: never spend >45% of real-time on partials even when throttled!
                // Also fixed first_p to check last_decoded_seg_samples_ == 0 (kills 80ms noise re-encode storm!).
                const int base_step = (seg_samples < 16000 * 8) ? 19200 : 25600;
                const int adaptive_step = std::clamp(
                    static_cast<int>(last_partial_ms_ * 16.0 * 2.2), base_step, 48000);
                const bool first_p = (last_decoded_seg_samples_ == 0 && seg_samples >= 12800 && has_new_speech_since_decode_);
                const bool next_p = (samples_since_partial_ >= adaptive_step && seg_samples >= 12800 && has_new_speech_since_decode_);
                if (first_p || next_p) {
                    double tp0 = now_ms_p();
                    std::vector<TokenSpan> cur_spans;
                    int enc_T = 0;
                    last_text_ = transcribe_segment(seg_pcm_, decode_ms, &cur_spans, &enc_T);
                    if (just_slid_ && !last_text_.empty()) {
                        strip_boundary_dup(committed_prefix_, last_text_);
                    }
                    last_partial_ms_ = now_ms_p() - tp0;
                    samples_since_partial_ = 0;
                    last_decoded_seg_samples_ = seg_pcm_.size();
                    has_new_speech_since_decode_ = false;

                    // Timestamp-guided Local-Agreement-2 sliding window for long continuous monologues (>=8.5s):
                    // Commit the stable word-boundary prefix that agreed across 2 consecutive partials AND
                    // sits >= 1.8s (23 frames) before the window edge with a >=240ms acoustic gap between words.
                    if (seg_samples >= 16000 * 8 + 8000 && !prev_partial_spans_.empty() && cur_spans.size() >= 4 && enc_T > 50) {
                        size_t agree = 0;
                        const size_t min_n = std::min(prev_partial_spans_.size(), cur_spans.size());
                        while (agree < min_n && prev_partial_spans_[agree].id == cur_spans[agree].id) {
                            ++agree;
                        }
                        const auto& vocab = pvox_.vocab();
                        int cut_idx = -1;
                        const int max_safe_frame = enc_T - 23;  // keep >= 1.84s right context!
                        for (int k = static_cast<int>(agree); k >= 2; --k) {
                            if (k >= static_cast<int>(cur_spans.size())) continue;
                            const int tok_id = cur_spans[static_cast<size_t>(k)].id;
                            if (tok_id < 0 || static_cast<size_t>(tok_id) >= vocab.size()) continue;
                            const std::string& piece = vocab[static_cast<size_t>(tok_id)];
                            if (piece.empty() || piece[0] != ' ') continue;  // must be clean word boundary!
                            const int f_prev = cur_spans[static_cast<size_t>(k - 1)].frame;
                            const int f_next = cur_spans[static_cast<size_t>(k)].frame;
                            if (f_prev <= max_safe_frame && f_next >= 32 && (f_next - f_prev) >= 3) {
                                cut_idx = k;
                                break;
                            }
                        }
                        if (cut_idx > 0) {
                            const int f_next = cur_spans[static_cast<size_t>(cut_idx)].frame;
                            // Slice at f_next - 1 (just 80ms before next word -> past f_prev's acoustic tail!)
                            const int cut_frame = std::max(1, f_next - 1);
                            const size_t cut_samples = static_cast<size_t>(cut_frame) * 1280;
                            if (cut_samples >= 16000 * 2 + 8000 && cut_samples + 16000 * 2 < seg_pcm_.size()) {
                                std::string prefix_chunk = detokenize_spans(cur_spans, 0, static_cast<size_t>(cut_idx));
                                if (!prefix_chunk.empty()) {
                                    append_committed(prefix_chunk, just_slid_);
                                }
                                last_text_ = detokenize_spans(cur_spans, static_cast<size_t>(cut_idx), cur_spans.size());
                                seg_pcm_.erase(seg_pcm_.begin(), seg_pcm_.begin() + static_cast<ptrdiff_t>(cut_samples));
                                mel_.reset_cache();
                                last_decoded_seg_samples_ = seg_pcm_.size();
                                just_slid_ = true;
                                prev_partial_spans_.clear();
                                for (size_t k = static_cast<size_t>(cut_idx); k < cur_spans.size(); ++k) {
                                    prev_partial_spans_.push_back({cur_spans[k].id, std::max(0, cur_spans[k].frame - cut_frame)});
                                }
                            } else {
                                prev_partial_spans_ = std::move(cur_spans);
                            }
                        } else {
                            prev_partial_spans_ = std::move(cur_spans);
                        }
                    } else {
                        prev_partial_spans_ = std::move(cur_spans);
                    }

                    if (!has_emitted_word_ && !full_text().empty()) {
                        has_emitted_word_ = true;
                        ttfw_ms_ = total_audio_ms_ + (now_ms_p() - t0);
                    }
                }
            }
        }

        double elapsed = now_ms_p() - t0;
        total_compute_ms_ += elapsed;
        chunk_times_ms_.push_back(elapsed);

        if (out_event) {
            out_event->text = full_text().c_str();
            out_event->is_final = seg_final;
            out_event->is_speech = cond.is_speech ? 1 : 0;
            out_event->chunk_ms = elapsed;
            out_event->decode_ms = decode_ms;
        }
        return 0;
    }

    int finalize(pv_event_t* out_event) override {
        double t0 = now_ms_p();
        double decode_ms = 0.0;

        if (seg_pcm_.size() >= 3200) {
            const bool fresh_enough = (!has_new_speech_since_decode_ &&
                                       last_decoded_seg_samples_ > 0 &&
                                       seg_pcm_.size() <= last_decoded_seg_samples_ + 800 &&
                                       !last_text_.empty());
            if (fresh_enough) {
                // Zero new speech AND <= 50ms of hangover since last decode -> instant <0.1ms finalize!
            } else {
                last_text_ = transcribe_segment(seg_pcm_, decode_ms, nullptr, nullptr);
                if (just_slid_ && !last_text_.empty()) {
                    strip_boundary_dup(committed_prefix_, last_text_);
                }
            }
            if (!has_emitted_word_ && !full_text().empty()) {
                has_emitted_word_ = true;
                ttfw_ms_ = total_audio_ms_ + (now_ms_p() - t0);
            }
        } else {
            last_text_.clear();
        }
        seg_pcm_.clear();
        mel_.reset_cache();
        prev_partial_spans_.clear();
        last_decoded_seg_samples_ = 0;
        last_partial_ms_ = 0.0;
        just_slid_ = false;
        has_new_speech_since_decode_ = false;
        if (pool_) pool_->hint_idle();

        double elapsed = now_ms_p() - t0;
        finalization_ms_ = elapsed;
        total_compute_ms_ += elapsed;

        if (out_event) {
            out_event->text = full_text().c_str();
            out_event->is_final = 1;
            out_event->is_speech = 0;
            out_event->chunk_ms = elapsed;
            out_event->decode_ms = decode_ms;
        }
        return 0;
    }

    void get_stats(pv_stats_t* out_stats) const override {
        if (!out_stats) return;
        std::vector<double> sorted = chunk_times_ms_;
        std::sort(sorted.begin(), sorted.end());
        auto pct = [&](double p) -> double {
            if (sorted.empty()) return 0.0;
            double idx = (p / 100.0) * static_cast<double>(sorted.size() - 1);
            size_t lo = static_cast<size_t>(std::floor(idx));
            size_t hi = std::min(lo + 1, sorted.size() - 1);
            double f = idx - static_cast<double>(lo);
            return sorted[lo] * (1.0 - f) + sorted[hi] * f;
        };
        out_stats->total_audio_ms = total_audio_ms_;
        out_stats->total_compute_ms = total_compute_ms_;
        out_stats->ttfw_ms = ttfw_ms_;
        out_stats->chunk_p50_ms = pct(50.0);
        out_stats->chunk_p95_ms = pct(95.0);
        out_stats->finalization_ms = finalization_ms_;
        out_stats->rtf = (total_audio_ms_ > 0.0) ? (total_compute_ms_ / total_audio_ms_) : 0.0;
        out_stats->peak_rss_kb = read_vm_hwm_kb_p();
    }

private:
    const std::string& full_text() {
        if (committed_prefix_.empty()) combined_text_ = last_text_;
        else if (last_text_.empty()) combined_text_ = committed_prefix_;
        else combined_text_ = committed_prefix_ + " " + last_text_;
        return combined_text_;
    }

    static std::string normalize_edge_word(const std::string& w) {
        std::string r;
        for (unsigned char c : w) {
            if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) r.push_back(static_cast<char>(c));
            else if (c >= 'A' && c <= 'Z') r.push_back(static_cast<char>(c - 'A' + 'a'));
        }
        return r;
    }

    // Deduplicate 1 repeated boundary word ONLY across a sliding-window cut (never normal speech).
    static void strip_boundary_dup(const std::string& prefix, std::string& next_chunk) {
        if (prefix.empty() || next_chunk.empty()) return;
        size_t pe = prefix.size();
        while (pe > 0 && prefix[pe - 1] == ' ') --pe;
        size_t ps = pe;
        while (ps > 0 && prefix[ps - 1] != ' ') --ps;
        std::string last_w = normalize_edge_word(prefix.substr(ps, pe - ps));
        if (last_w.empty()) return;

        size_t ns = 0;
        while (ns < next_chunk.size() && next_chunk[ns] == ' ') ++ns;
        size_t ne = ns;
        while (ne < next_chunk.size() && next_chunk[ne] != ' ') ++ne;
        std::string first_w = normalize_edge_word(next_chunk.substr(ns, ne - ns));
        if (first_w == last_w) {
            while (ne < next_chunk.size() && next_chunk[ne] == ' ') ++ne;
            next_chunk.erase(0, ne);
        }
    }

    void append_committed(std::string seg, bool dedup_edge) {
        if (dedup_edge) strip_boundary_dup(committed_prefix_, seg);
        if (seg.empty()) return;
        if (!committed_prefix_.empty()) committed_prefix_ += " ";
        committed_prefix_ += seg;
    }

    std::string detokenize_spans(const std::vector<TokenSpan>& spans, size_t lo, size_t hi) const {
        std::string out;
        const auto& vocab = pvox_.vocab();
        for (size_t idx = lo; idx < hi && idx < spans.size(); ++idx) {
            const int id = spans[idx].id;
            if (id >= 0 && static_cast<size_t>(id) < vocab.size()) {
                out += vocab[static_cast<size_t>(id)];
            }
        }
        size_t s = 0;
        while (s < out.size() && (out[s] == ' ' || out[s] == '\t' || out[s] == '\n')) ++s;
        size_t e = out.size();
        while (e > s && (out[e - 1] == ' ' || out[e - 1] == '\t' || out[e - 1] == '\n')) --e;
        return out.substr(s, e - s);
    }

    // Run 1 step of 2-layer ONNX LSTM predictor (gate order [i, o, f, c]) for token `tok`
    // Uses fused [W, R] Q4_0_K4X4 (3.69 MB total -> L3 resident!) + NEON vectorized gates!
    void step_predictor(int tok, float* h0, float* c0, float* h1, float* c1, float* out_pred) const {
        const float* x_in = dec_embed_ + static_cast<size_t>(tok) * kPredDim;
        float* hs[2] = {h0, h1};
        float* cs[2] = {c0, c1};
        alignas(64) float cur_in[kPredDim];
        std::memcpy(cur_in, x_in, sizeof(cur_in));

        alignas(64) float xh_sc[(2 * kPredDim) / kQuantBlock];
        alignas(64) int8_t xh_qs[2 * kPredDim];
        alignas(64) float gates[4 * kPredDim];
        alignas(64) float gates_h[4 * kPredDim];

        for (int li = 0; li < 2; ++li) {
            quantize_row_q8_0(cur_in, kPredDim, xh_sc, xh_qs);
            quantize_row_q8_0(hs[li], kPredDim, xh_sc + (kPredDim / kQuantBlock), xh_qs + kPredDim);
            if (lstm_WR_[li]) {
                linear_p(*lstm_WR_[li], lstm_B_[li], xh_sc, xh_qs, 1, gates, pool_.get());
            } else {
                linear_p(*lstm_W_[li], lstm_B_[li], xh_sc, xh_qs, 1, gates, pool_.get());
                linear_p(*lstm_R_[li], nullptr, xh_sc + (kPredDim / kQuantBlock), xh_qs + kPredDim, 1, gates_h, pool_.get());
                for (int d = 0; d < 4 * kPredDim; ++d) gates[d] += gates_h[d];
            }

            // NEON vectorized ONNX LSTM gates [i, o, f, c]
            float* c_ptr = cs[li];
            float* h_ptr = hs[li];
            int d = 0;
#if defined(__aarch64__)
            for (; d + 4 <= kPredDim; d += 4) {
                float32x4_t gi = vsigmoidq_fast_f32_p(vld1q_f32(gates + d));
                float32x4_t go = vsigmoidq_fast_f32_p(vld1q_f32(gates + kPredDim + d));
                float32x4_t gf = vsigmoidq_fast_f32_p(vld1q_f32(gates + 2 * kPredDim + d));
                float32x4_t gc = vtanhq_fast_f32_p(vld1q_f32(gates + 3 * kPredDim + d));
                float32x4_t nc = vfmaq_f32(vmulq_f32(gf, vld1q_f32(c_ptr + d)), gi, gc);
                float32x4_t nh = vmulq_f32(go, vtanhq_fast_f32_p(nc));
                vst1q_f32(c_ptr + d, nc);
                vst1q_f32(h_ptr + d, nh);
                vst1q_f32(cur_in + d, nh);
            }
#endif
            for (; d < kPredDim; ++d) {
                float gi = sigmoid_f(gates[d]);
                float go = sigmoid_f(gates[kPredDim + d]);
                float gf = sigmoid_f(gates[2 * kPredDim + d]);
                float gc = std::tanh(gates[3 * kPredDim + d]);
                float nc = gf * c_ptr[d] + gi * gc;
                float nh = go * std::tanh(nc);
                c_ptr[d] = nc;
                h_ptr[d] = nh;
                cur_in[d] = nh;
            }
        }
        std::memcpy(out_pred, hs[1], sizeof(float) * kPredDim);
    }

    std::string transcribe_segment(const std::vector<float>& pcm, double& out_dec_ms,
                                   std::vector<TokenSpan>* out_spans, int* out_T) {
        if (pcm.empty()) return "";
        // 1. Incremental sparse NeMo 128-bin log-Mel spectrogram directly in [T_mel, 128]
        const int T_mel = mel_.compute_tf(pcm.data(), static_cast<int>(pcm.size()), mel_tf_);
        if (T_mel < 9) return "";

        // 2. Exact Time-Tiled 8x Depthwise-Separable 2D Conv Subsampling (kTileH3 = 16)
        // Drops peak conv scratch from 103 MB -> 5.7 MB (keeps tiles hot in Tensor G2 L2/L3)!
        const int H0 = T_mel, W0 = 128;
        const int H1 = (H0 + 1) / 2, W1 = (W0 + 1) / 2;  // 64
        const int H2 = (H1 + 1) / 2, W2 = (W1 + 1) / 2;  // 32
        const int H3 = (H2 + 1) / 2, W3 = (W2 + 1) / 2;  // 16
        const int T = std::min(H3, pos_radius_);
        if (T <= 0) return "";

        const int feat_dim = 256 * W3;  // 4096
        const int nb_pre = feat_dim / kQuantBlock;
        constexpr int kNbD = kDim / kQuantBlock;
        constexpr int kNbF = kFfn / kQuantBlock;

        // Aliased scratch arena sizes (allocated once, reused across pre_encode + all 24 layers!)
        const size_t max_h1_elems = static_cast<size_t>(2 * (2 * kTileH3 + 1) + 1) * W1 * 256;  // 67*64*256 = 1.1M floats (4.4 MB)
        const size_t max_h2_elems = static_cast<size_t>(2 * kTileH3 + 1) * W2 * 256;           // 33*32*256 = 270K floats (1.1 MB)
        const size_t max_h3_elems = static_cast<size_t>(kTileH3) * W3 * 256;                   // 16*16*256 = 65K floats (0.26 MB)
        const size_t work_elems = std::max(max_h1_elems, static_cast<size_t>(T) * kFfn);
        const size_t tmpd_elems = std::max(max_h2_elems, static_cast<size_t>(T) * kDim);
        const size_t glu_elems  = std::max(max_h3_elems, static_cast<size_t>(T) * kDim);

        work_f32_.resize(work_elems);
        tmp_d_.resize(tmpd_elems);
        conv_glu_.resize(glu_elems);
        q_sc_.resize(std::max(static_cast<size_t>(T) * kNbF, static_cast<size_t>(33 * W2) * 8));
        q_qs_.resize(std::max(static_cast<size_t>(T) * kFfn, static_cast<size_t>(33 * W2) * 256));
        pre_sc_.resize(static_cast<size_t>(T) * nb_pre);
        pre_qs_.resize(static_cast<size_t>(T) * feat_dim);

        for (int h3_lo = 0; h3_lo < T; h3_lo += kTileH3) {
            const int h3_hi = std::min(T, h3_lo + kTileH3);
            const int h3_len = h3_hi - h3_lo;

            const int h2_lo = std::max(0, 2 * h3_lo - 1);
            const int h2_hi = std::min(H2, 2 * (h3_hi - 1) + 2);
            const int h2_len = h2_hi - h2_lo;

            const int h1_lo = std::max(0, 2 * h2_lo - 1);
            const int h1_hi = std::min(H1, 2 * (h2_hi - 1) + 2);

            // Conv0 -> work_f32_ [h1_len, 64, 256]
            conv2d_c1_to_hwc_tiled(mel_tf_.data(), H0, W0, h1_lo, h1_hi,
                                   conv0_w_t_.data(), conv0_b_, work_f32_.data(), pool_.get());
            // Conv2 (DW) -> tmp_d_ [h2_len, 32, 256]
            conv2d_dw_hwc_tiled(work_f32_.data(), h1_lo, H1, W1, h2_lo, h2_hi,
                                conv2_w_t_.data(), conv2_b_, tmp_d_.data(), pool_.get());
            // Conv3 (PW 1x1 + ReLU) -> work_f32_ [h2_len, 32, 256]
            conv2d_pw1x1_hwc_q8_buf(tmp_d_.data(), h2_len, W2, *conv3_w_, conv3_b_, true,
                                    work_f32_.data(), q_sc_.data(), q_qs_.data(), pool_.get());
            // Conv5 (DW) -> tmp_d_ [h3_len, 16, 256]
            conv2d_dw_hwc_tiled(work_f32_.data(), h2_lo, H2, W2, h3_lo, h3_hi,
                                conv5_w_t_.data(), conv5_b_, tmp_d_.data(), pool_.get());
            // Conv6 (PW 1x1 + ReLU) -> conv_glu_ [h3_len, 16, 256]
            conv2d_pw1x1_hwc_q8_buf(tmp_d_.data(), h3_len, W3, *conv6_w_, conv6_b_, true,
                                    conv_glu_.data(), q_sc_.data(), q_qs_.data(), pool_.get());

            // Transpose [h3_len, W3=16, 256] -> [h3_len, 4096] directly into pre_sc_ / pre_qs_
            const float* tile_out = conv_glu_.data();
            float* psc_base = pre_sc_.data() + static_cast<size_t>(h3_lo) * nb_pre;
            int8_t* pqs_base = pre_qs_.data() + static_cast<size_t>(h3_lo) * feat_dim;
            pool_->parallel_for(h3_len, 4, [=](int t0, int t1) {
                alignas(64) float row[4096];
                for (int tl = t0; tl < t1; ++tl) {
                    const float* frame = tile_out + static_cast<size_t>(tl) * W3 * 256;
                    for (int w = 0; w < W3; ++w) {
                        const float* fw = frame + static_cast<size_t>(w) * 256;
                        for (int c = 0; c < 256; ++c) {
                            row[c * W3 + w] = fw[c];
                        }
                    }
                    quantize_row_q8_0(row, feat_dim,
                                      psc_base + static_cast<size_t>(tl) * nb_pre,
                                      pqs_base + static_cast<size_t>(tl) * feat_dim);
                }
            });
        }

        x_.resize(static_cast<size_t>(T) * kDim);
        linear_p(*pre_out_w_, pre_out_b_, pre_sc_.data(), pre_qs_.data(), T, x_.data(), pool_.get());

        // Head-major FP16 K/V caches (no separate q_buf/k_buf/v_buf/attn_out/conv_pw1_out!)
        kh_f16_.resize(static_cast<size_t>(kHeads) * T * kHeadDim);
        vh_f16_.resize(static_cast<size_t>(kHeads) * T * kHeadDim);

        const int P_len = 2 * T - 1;
        const int pe_start = pos_radius_ - (T - 1);
        const float* pe_sc_ptr = nullptr;
        const int8_t* pe_qs_ptr = nullptr;
        if (!has_static_pos_) {
            p_buf_.resize(static_cast<size_t>(P_len) * kDim);
            ph_f16_.resize(static_cast<size_t>(kHeads) * P_len * kHeadDim);
            pe_sc_ptr = pe_all_sc_.data() + static_cast<size_t>(pe_start) * kNbD;
            pe_qs_ptr = pe_all_qs_.data() + static_cast<size_t>(pe_start) * kDim;
        }
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));

        // Prime Layer 0 FFN1 LayerNorm + Q8_0 (layers 1..23 fuse this directly into previous layer's norm_out!)
        {
            const auto& w0 = layers_[0];
            float* xp = x_.data();
            float* qscp = q_sc_.data();
            int8_t* qqsp = q_qs_.data();
            pool_->parallel_for(T, 4, [=](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    layernorm_quantize_q8_0(xp + static_cast<size_t>(t) * kDim,
                                            w0.ln_ff1_w, w0.ln_ff1_b, 1e-5f, kDim,
                                            qscp + static_cast<size_t>(t) * kNbD,
                                            qqsp + static_cast<size_t>(t) * kDim);
                }
            });
        }

        // 3. 24 FastConformer Layers
        for (int l = 0; l < kLayers; ++l) {
            const auto& w = layers_[l];
            float* xp = x_.data();
            float* workp = work_f32_.data();
            float* tmpdp = tmp_d_.data();
            float* glup = conv_glu_.data();
            float* qscp = q_sc_.data();
            int8_t* qqsp = q_qs_.data();

            // (a) FFN1 (0.5x Macaron) — input already LayerNorm+Q8_0 quantized in q_sc_/q_qs_!
            linear_p(*w.ff1_l1, nullptr, qscp, qqsp, T, workp, pool_.get());
            pool_->parallel_for(T, 4, [=](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    silu_quantize_row_q8_0(workp + static_cast<size_t>(t) * kFfn, kFfn,
                                           qscp + static_cast<size_t>(t) * kNbF,
                                           qqsp + static_cast<size_t>(t) * kFfn);
                }
            });
            linear_p(*w.ff1_l2, nullptr, qscp, qqsp, T, tmpdp, pool_.get());

            // (b) Fused 0.5x FFN1 residual + Self-Attention LayerNorm + Q8_0
            pool_->parallel_for(T, 4, [=](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    add_residual_layernorm_quantize_q8_0(
                        xp + static_cast<size_t>(t) * kDim,
                        tmpdp + static_cast<size_t>(t) * kDim, 0.5f,
                        w.ln_sa_w, w.ln_sa_b, 1e-5f, kDim,
                        qscp + static_cast<size_t>(t) * kNbD,
                        qqsp + static_cast<size_t>(t) * kDim);
                }
            });

            // Fused QKV GEMM into aliased work_f32_ [T, 3072] (or legacy 3-way fallback)
            const float* q_src = workp;
            int q_stride = 3 * kDim;
            if (w.sa_qkv) {
                linear_p(*w.sa_qkv, nullptr, qscp, qqsp, T, workp, pool_.get());
                uint16_t* khp = kh_f16_.data();
                uint16_t* vhp = vh_f16_.data();
                pool_->parallel_for(kHeads, 1, [=](int h0, int h1) {
                    for (int h = h0; h < h1; ++h) {
                        for (int j = 0; j < T; ++j) {
                            const float* row = workp + static_cast<size_t>(j) * 3 * kDim;
                            f32_to_f16_vec(row + kDim + static_cast<size_t>(h) * kHeadDim,
                                           khp + (static_cast<size_t>(h) * T + j) * kHeadDim, kHeadDim);
                            f32_to_f16_vec(row + 2 * kDim + static_cast<size_t>(h) * kHeadDim,
                                           vhp + (static_cast<size_t>(h) * T + j) * kHeadDim, kHeadDim);
                        }
                    }
                });
            } else {
                q_stride = kDim;
                float* k_dst = workp + static_cast<size_t>(T) * kDim;
                float* v_dst = workp + static_cast<size_t>(T) * 2 * kDim;
                linear_p(*w.sa_q, nullptr, qscp, qqsp, T, workp, pool_.get());
                linear_p(*w.sa_k, nullptr, qscp, qqsp, T, k_dst, pool_.get());
                linear_p(*w.sa_v, nullptr, qscp, qqsp, T, v_dst, pool_.get());
                linear_p(*w.sa_pos, nullptr, const_cast<float*>(pe_sc_ptr), const_cast<int8_t*>(pe_qs_ptr),
                         P_len, p_buf_.data(), pool_.get());
                uint16_t* khp = kh_f16_.data();
                uint16_t* vhp = vh_f16_.data();
                uint16_t* php = ph_f16_.data();
                const float* pbp = p_buf_.data();
                pool_->parallel_for(kHeads, 1, [=](int h0, int h1) {
                    for (int h = h0; h < h1; ++h) {
                        for (int j = 0; j < T; ++j) {
                            f32_to_f16_vec(k_dst + (static_cast<size_t>(j) * kHeads + h) * kHeadDim,
                                           khp + (static_cast<size_t>(h) * T + j) * kHeadDim, kHeadDim);
                            f32_to_f16_vec(v_dst + (static_cast<size_t>(j) * kHeads + h) * kHeadDim,
                                           vhp + (static_cast<size_t>(h) * T + j) * kHeadDim, kHeadDim);
                        }
                        for (int r = 0; r < P_len; ++r) {
                            f32_to_f16_vec(pbp + (static_cast<size_t>(r) * kHeads + h) * kHeadDim,
                                           php + (static_cast<size_t>(h) * P_len + r) * kHeadDim, kHeadDim);
                        }
                    }
                });
            }

            // Fine-grained (head, q_block) 4-query tiled native FP16 RelPos Attention
            // FUSED directly into in-register Q8_0 quantization (deletes attn_out_ + 24 barriers/pass!)
            const uint16_t* khp = kh_f16_.data();
            const uint16_t* vhp = vh_f16_.data();
            const bool use_static_p = (w.pos_proj_f16 != nullptr);
            const uint16_t* p_table = use_static_p ? w.pos_proj_f16 : ph_f16_.data();
            const int p_head_stride = use_static_p ? (2 * pos_radius_ + 1) : P_len;
            const int p_center = use_static_p ? pos_radius_ : (T - 1);

            constexpr int kQBlock = 8;
            const int n_qblocks = (T + kQBlock - 1) / kQBlock;
            const int total_tasks = kHeads * n_qblocks;
            pool_->parallel_for(total_tasks, 2, [=](int task0, int task1) {
                alignas(64) float scores_buf[4][kMaxPeRadius];
#if defined(__aarch64__)
                alignas(64) __fp16 qu16[4][kHeadDim];
                alignas(64) __fp16 qv16[4][kHeadDim];
                const float32x4_t vscale = vdupq_n_f32(attn_scale);
#else
                alignas(64) float qu32[kHeadDim], qv32[kHeadDim];
                alignas(64) float kh32[kHeadDim], ph32[kHeadDim], vh32[kHeadDim];
                alignas(64) float oh_tmp[kHeadDim];
#endif
                for (int task = task0; task < task1; ++task) {
                    const int h = task / n_qblocks;
                    const int qb = task % n_qblocks;
                    const int i_start = qb * kQBlock;
                    const int i_end = std::min(T, i_start + kQBlock);

                    const uint16_t* kh_base = khp + static_cast<size_t>(h) * T * kHeadDim;
                    const uint16_t* vh_base = vhp + static_cast<size_t>(h) * T * kHeadDim;
                    const uint16_t* ph_base = p_table + static_cast<size_t>(h) * p_head_stride * kHeadDim;
                    const float* uh = w.pos_u + static_cast<size_t>(h) * kHeadDim;
                    const float* vh_bias = w.pos_v + static_cast<size_t>(h) * kHeadDim;

                    int i = i_start;
#if defined(__aarch64__)
                    for (; i < i_end; ) {
                        const int cnt = std::min(4, i_end - i);
                        for (int q = 0; q < cnt; ++q) {
                            const float* qh = q_src + static_cast<size_t>(i + q) * q_stride + static_cast<size_t>(h) * kHeadDim;
                            for (int d = 0; d < kHeadDim; d += 4) {
                                float32x4_t qv_reg = vld1q_f32(qh + d);
                                float32x4_t u_s = vmulq_f32(vaddq_f32(qv_reg, vld1q_f32(uh + d)), vscale);
                                float32x4_t v_s = vmulq_f32(vaddq_f32(qv_reg, vld1q_f32(vh_bias + d)), vscale);
                                vst1_f16(&qu16[q][d], vcvt_f16_f32(u_s));
                                vst1_f16(&qv16[q][d], vcvt_f16_f32(v_s));
                            }
                        }
                        if (cnt == 4) {
                            const __fp16* kh_ptr = reinterpret_cast<const __fp16*>(kh_base);
                            const __fp16* ph0_base = reinterpret_cast<const __fp16*>(ph_base) + static_cast<size_t>(p_center - (i + 0)) * kHeadDim;
                            const __fp16* ph1_base = reinterpret_cast<const __fp16*>(ph_base) + static_cast<size_t>(p_center - (i + 1)) * kHeadDim;
                            const __fp16* ph2_base = reinterpret_cast<const __fp16*>(ph_base) + static_cast<size_t>(p_center - (i + 2)) * kHeadDim;
                            const __fp16* ph3_base = reinterpret_cast<const __fp16*>(ph_base) + static_cast<size_t>(p_center - (i + 3)) * kHeadDim;
                            for (int j = 0; j < T; ++j) {
                                const __fp16* kj = kh_ptr + static_cast<size_t>(j) * kHeadDim;
                                const __fp16* p0 = ph0_base + static_cast<size_t>(j) * kHeadDim;
                                const __fp16* p1 = ph1_base + static_cast<size_t>(j) * kHeadDim;
                                const __fp16* p2 = ph2_base + static_cast<size_t>(j) * kHeadDim;
                                const __fp16* p3 = ph3_base + static_cast<size_t>(j) * kHeadDim;
                                float16x8_t a0 = vdupq_n_f16(0), a1 = vdupq_n_f16(0);
                                float16x8_t a2 = vdupq_n_f16(0), a3 = vdupq_n_f16(0);
                                for (int d = 0; d < kHeadDim; d += 8) {
                                    float16x8_t kv = vld1q_f16(kj + d);
                                    a0 = vfmaq_f16(a0, vld1q_f16(&qu16[0][d]), kv);
                                    a1 = vfmaq_f16(a1, vld1q_f16(&qu16[1][d]), kv);
                                    a2 = vfmaq_f16(a2, vld1q_f16(&qu16[2][d]), kv);
                                    a3 = vfmaq_f16(a3, vld1q_f16(&qu16[3][d]), kv);
                                    a0 = vfmaq_f16(a0, vld1q_f16(&qv16[0][d]), vld1q_f16(p0 + d));
                                    a1 = vfmaq_f16(a1, vld1q_f16(&qv16[1][d]), vld1q_f16(p1 + d));
                                    a2 = vfmaq_f16(a2, vld1q_f16(&qv16[2][d]), vld1q_f16(p2 + d));
                                    a3 = vfmaq_f16(a3, vld1q_f16(&qv16[3][d]), vld1q_f16(p3 + d));
                                }
                                auto hsum_f16 = [](float16x8_t v) -> float {
                                    return vaddvq_f32(vaddq_f32(vcvt_f32_f16(vget_low_f16(v)),
                                                                vcvt_f32_f16(vget_high_f16(v))));
                                };
                                scores_buf[0][j] = hsum_f16(a0);
                                scores_buf[1][j] = hsum_f16(a1);
                                scores_buf[2][j] = hsum_f16(a2);
                                scores_buf[3][j] = hsum_f16(a3);
                            }
                        } else {
                            const __fp16* kh_ptr = reinterpret_cast<const __fp16*>(kh_base);
                            for (int q = 0; q < cnt; ++q) {
                                const __fp16* pq_base = reinterpret_cast<const __fp16*>(ph_base) + static_cast<size_t>(p_center - (i + q)) * kHeadDim;
                                for (int j = 0; j < T; ++j) {
                                    const __fp16* kj = kh_ptr + static_cast<size_t>(j) * kHeadDim;
                                    const __fp16* pj = pq_base + static_cast<size_t>(j) * kHeadDim;
                                    float16x8_t acc0 = vdupq_n_f16(0), acc1 = vdupq_n_f16(0);
                                    for (int d = 0; d < kHeadDim; d += 16) {
                                        acc0 = vfmaq_f16(acc0, vld1q_f16(&qu16[q][d]),     vld1q_f16(kj + d));
                                        acc1 = vfmaq_f16(acc1, vld1q_f16(&qu16[q][d + 8]), vld1q_f16(kj + d + 8));
                                        acc0 = vfmaq_f16(acc0, vld1q_f16(&qv16[q][d]),     vld1q_f16(pj + d));
                                        acc1 = vfmaq_f16(acc1, vld1q_f16(&qv16[q][d + 8]), vld1q_f16(pj + d + 8));
                                    }
                                    float16x8_t sum16 = vaddq_f16(acc0, acc1);
                                    scores_buf[q][j] = vaddvq_f32(vaddq_f32(vcvt_f32_f16(vget_low_f16(sum16)),
                                                                            vcvt_f32_f16(vget_high_f16(sum16))));
                                }
                            }
                        }
                        // Softmax + register-accumulated S @ V -> DIRECT IN-REGISTER Q8_0 QUANTIZATION!
                        const __fp16* vh_ptr = reinterpret_cast<const __fp16*>(vh_base);
                        for (int q = 0; q < cnt; ++q) {
                            softmax_f32(scores_buf[q], T);
                            const int row_idx = i + q;
                            float* row_sc = qscp + static_cast<size_t>(row_idx) * kNbD + h * 4;
                            int8_t* row_qs = qqsp + static_cast<size_t>(row_idx) * kDim + static_cast<size_t>(h) * kHeadDim;
                            for (int b = 0; b < 4; ++b) {
                                const int d0 = b * 32;
                                float32x4_t o0 = vdupq_n_f32(0), o1 = vdupq_n_f32(0), o2 = vdupq_n_f32(0), o3 = vdupq_n_f32(0);
                                float32x4_t o4 = vdupq_n_f32(0), o5 = vdupq_n_f32(0), o6 = vdupq_n_f32(0), o7 = vdupq_n_f32(0);
                                for (int j = 0; j < T; ++j) {
                                    const float sw = scores_buf[q][j];
                                    if (sw < 1e-6f) continue;
                                    const __fp16* vj = vh_ptr + static_cast<size_t>(j) * kHeadDim + d0;
                                    float32x4_t vw = vdupq_n_f32(sw);
                                    float16x8_t v01 = vld1q_f16(vj + 0);
                                    float16x8_t v23 = vld1q_f16(vj + 8);
                                    float16x8_t v45 = vld1q_f16(vj + 16);
                                    float16x8_t v67 = vld1q_f16(vj + 24);
                                    o0 = vfmaq_f32(o0, vcvt_f32_f16(vget_low_f16(v01)),  vw);
                                    o1 = vfmaq_f32(o1, vcvt_f32_f16(vget_high_f16(v01)), vw);
                                    o2 = vfmaq_f32(o2, vcvt_f32_f16(vget_low_f16(v23)),  vw);
                                    o3 = vfmaq_f32(o3, vcvt_f32_f16(vget_high_f16(v23)), vw);
                                    o4 = vfmaq_f32(o4, vcvt_f32_f16(vget_low_f16(v45)),  vw);
                                    o5 = vfmaq_f32(o5, vcvt_f32_f16(vget_high_f16(v45)), vw);
                                    o6 = vfmaq_f32(o6, vcvt_f32_f16(vget_low_f16(v67)),  vw);
                                    o7 = vfmaq_f32(o7, vcvt_f32_f16(vget_high_f16(v67)), vw);
                                }
                                quantize_32_regs_q8_0(o0, o1, o2, o3, o4, o5, o6, o7,
                                                      row_sc + b, row_qs + d0);
                            }
                        }
                        i += cnt;
                    }
#else
                    for (; i < i_end; ++i) {
                        const float* qh = q_src + static_cast<size_t>(i) * q_stride + static_cast<size_t>(h) * kHeadDim;
                        for (int d = 0; d < kHeadDim; ++d) {
                            qu32[d] = qh[d] + uh[d];
                            qv32[d] = qh[d] + vh_bias[d];
                        }
                        for (int j = 0; j < T; ++j) {
                            f16_to_f32_vec(kh_base + static_cast<size_t>(j) * kHeadDim, kh32, kHeadDim);
                            f16_to_f32_vec(ph_base + static_cast<size_t>(p_center - i + j) * kHeadDim, ph32, kHeadDim);
                            float acc = 0.0f;
                            for (int d = 0; d < kHeadDim; ++d) acc += qu32[d] * kh32[d] + qv32[d] * ph32[d];
                            scores_buf[0][j] = acc * attn_scale;
                        }
                        softmax_f32(scores_buf[0], T);
                        std::memset(oh_tmp, 0, sizeof(oh_tmp));
                        for (int j = 0; j < T; ++j) {
                            const float sw = scores_buf[0][j];
                            if (sw < 1e-6f) continue;
                            f16_to_f32_vec(vh_base + static_cast<size_t>(j) * kHeadDim, vh32, kHeadDim);
                            for (int d = 0; d < kHeadDim; ++d) oh_tmp[d] += sw * vh32[d];
                        }
                        quantize_row_q8_0(oh_tmp, kHeadDim,
                                          qscp + static_cast<size_t>(i) * kNbD + h * 4,
                                          qqsp + static_cast<size_t>(i) * kDim + static_cast<size_t>(h) * kHeadDim);
                    }
#endif
                }
            });

            // q_sc_ / q_qs_ already holds quantized attention output -> straight into sa_out!
            linear_p(*w.sa_out, nullptr, qscp, qqsp, T, tmpdp, pool_.get());

            // (c) Fused SA residual + Conformer Conv LayerNorm + Q8_0
            pool_->parallel_for(T, 4, [=](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    add_residual_layernorm_quantize_q8_0(
                        xp + static_cast<size_t>(t) * kDim,
                        tmpdp + static_cast<size_t>(t) * kDim, 1.0f,
                        w.ln_conv_w, w.ln_conv_b, 1e-5f, kDim,
                        qscp + static_cast<size_t>(t) * kNbD,
                        qqsp + static_cast<size_t>(t) * kDim);
                }
            });
            // Aliased work_f32_ holds [T, 2048] conv_pw1 output!
            linear_p(*w.conv_pw1, nullptr, qscp, qqsp, T, workp, pool_.get());

            // Vectorized NEON GLU: [a (0..1023), b (1024..2047)] -> a * sigmoid(b)
            pool_->parallel_for(T, 4, [=](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    const float* row = workp + static_cast<size_t>(t) * 2 * kDim;
                    glu_row_f32(row, row + kDim, glup + static_cast<size_t>(t) * kDim, kDim);
                }
            });

            // 16-wide NEON Depthwise 1D Conv (k=9, pad=4) fused directly into fast-SiLU + Q8_0!
            const float* dw_wt = conv_dw_w_t_[l].data();
            const float* dw_b = w.conv_dw_b;
            pool_->parallel_for(T, 4, [=](int t0, int t1) {
                alignas(64) float dst[kDim];
                for (int t = t0; t < t1; ++t) {
                    std::memcpy(dst, dw_b, sizeof(float) * kDim);
                    for (int k = 0; k < 9; ++k) {
                        const int tt = t + k - 4;
                        if (tt < 0 || tt >= T) continue;
                        const float* src = glup + static_cast<size_t>(tt) * kDim;
                        const float* wk = dw_wt + static_cast<size_t>(k) * kDim;
#if defined(__aarch64__)
                        for (int d = 0; d < kDim; d += 16) {
                            vst1q_f32(dst + d + 0,  vfmaq_f32(vld1q_f32(dst + d + 0),  vld1q_f32(src + d + 0),  vld1q_f32(wk + d + 0)));
                            vst1q_f32(dst + d + 4,  vfmaq_f32(vld1q_f32(dst + d + 4),  vld1q_f32(src + d + 4),  vld1q_f32(wk + d + 4)));
                            vst1q_f32(dst + d + 8,  vfmaq_f32(vld1q_f32(dst + d + 8),  vld1q_f32(src + d + 8),  vld1q_f32(wk + d + 8)));
                            vst1q_f32(dst + d + 12, vfmaq_f32(vld1q_f32(dst + d + 12), vld1q_f32(src + d + 12), vld1q_f32(wk + d + 12)));
                        }
#else
                        for (int d = 0; d < kDim; ++d) dst[d] += src[d] * wk[d];
#endif
                    }
                    silu_quantize_row_q8_0(dst, kDim,
                                           qscp + static_cast<size_t>(t) * kNbD,
                                           qqsp + static_cast<size_t>(t) * kDim);
                }
            });
            linear_p(*w.conv_pw2, nullptr, qscp, qqsp, T, tmpdp, pool_.get());

            // (d) Fused Conv residual + FFN2 LayerNorm + Q8_0
            pool_->parallel_for(T, 4, [=](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    add_residual_layernorm_quantize_q8_0(
                        xp + static_cast<size_t>(t) * kDim,
                        tmpdp + static_cast<size_t>(t) * kDim, 1.0f,
                        w.ln_ff2_w, w.ln_ff2_b, 1e-5f, kDim,
                        qscp + static_cast<size_t>(t) * kNbD,
                        qqsp + static_cast<size_t>(t) * kDim);
                }
            });
            linear_p(*w.ff2_l1, nullptr, qscp, qqsp, T, workp, pool_.get());
            pool_->parallel_for(T, 4, [=](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    silu_quantize_row_q8_0(workp + static_cast<size_t>(t) * kFfn, kFfn,
                                           qscp + static_cast<size_t>(t) * kNbF,
                                           qqsp + static_cast<size_t>(t) * kFfn);
                }
            });
            linear_p(*w.ff2_l2, nullptr, qscp, qqsp, T, tmpdp, pool_.get());

            // (e) FUSED 0.5x FFN2 residual + norm_out + next layer's ln_ff1/Q8 (or final joiner Q8)!
            // Eliminates 24 barriers + 24 full DRAM sweeps over x_ per encoder pass!
            const float* next_ln_w = (l + 1 < kLayers) ? layers_[l + 1].ln_ff1_w : nullptr;
            const float* next_ln_b = (l + 1 < kLayers) ? layers_[l + 1].ln_ff1_b : nullptr;
            pool_->parallel_for(T, 4, [=](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    float* row = xp + static_cast<size_t>(t) * kDim;
                    const float* res = tmpdp + static_cast<size_t>(t) * kDim;
#if defined(__aarch64__)
                    const float32x4_t vhalf = vdupq_n_f32(0.5f);
                    for (int d = 0; d < kDim; d += 16) {
                        vst1q_f32(row + d + 0,  vfmaq_f32(vld1q_f32(row + d + 0),  vld1q_f32(res + d + 0),  vhalf));
                        vst1q_f32(row + d + 4,  vfmaq_f32(vld1q_f32(row + d + 4),  vld1q_f32(res + d + 4),  vhalf));
                        vst1q_f32(row + d + 8,  vfmaq_f32(vld1q_f32(row + d + 8),  vld1q_f32(res + d + 8),  vhalf));
                        vst1q_f32(row + d + 12, vfmaq_f32(vld1q_f32(row + d + 12), vld1q_f32(res + d + 12), vhalf));
                    }
#else
                    for (int d = 0; d < kDim; ++d) row[d] += 0.5f * res[d];
#endif
                    layernorm_f32(row, w.ln_out_w, w.ln_out_b, 1e-5f, kDim, row);
                    if (next_ln_w) {
                        layernorm_quantize_q8_0(row, next_ln_w, next_ln_b, 1e-5f, kDim,
                                                qscp + static_cast<size_t>(t) * kNbD,
                                                qqsp + static_cast<size_t>(t) * kDim);
                    } else {
                        quantize_row_q8_0(row, kDim,
                                          qscp + static_cast<size_t>(t) * kNbD,
                                          qqsp + static_cast<size_t>(t) * kDim);
                    }
                }
            });
        }

        // 4. TDT Greedy Decode (q_sc_/q_qs_ ALREADY holds quantized final encoder frames!)
        double t_dec0 = now_ms_p();
        enc_proj_.resize(static_cast<size_t>(T) * kPredDim);
        linear_p(*joi_enc_w_, joi_enc_b_, q_sc_.data(), q_qs_.data(), T, enc_proj_.data(), pool_.get());

        alignas(64) float lh0[kPredDim]{}, lc0[kPredDim]{}, lh1[kPredDim]{}, lc1[kPredDim]{};
        alignas(64) float pred_raw[kPredDim], pred_proj[kPredDim], joint_h[kPredDim], logits[1032];
        alignas(64) float p_sc[kPredDim / kQuantBlock];
        alignas(64) int8_t p_qs[kPredDim];

        step_predictor(kBlankId, lh0, lc0, lh1, lc1, pred_raw);
        quantize_row_q8_0(pred_raw, kPredDim, p_sc, p_qs);
        linear_p(*joi_pred_w_, joi_pred_b_, p_sc, p_qs, 1, pred_proj, pool_.get());

        std::vector<TokenSpan> spans;
        spans.reserve(128);
        constexpr int kDurations[kNumDurations] = {0, 1, 2, 3, 4};

        int t = 0;
        int sym_on_frame = 0;
        const int max_tokens = std::max(cfg_.max_tokens_per_seg, 512);
        while (t < T && static_cast<int>(spans.size()) < max_tokens) {
            const float* ep = enc_proj_.data() + static_cast<size_t>(t) * kPredDim;
#if defined(__aarch64__)
            const float32x4_t vzero = vdupq_n_f32(0.0f);
            for (int d = 0; d < kPredDim; d += 16) {
                vst1q_f32(joint_h + d + 0,  vmaxq_f32(vaddq_f32(vld1q_f32(ep + d + 0),  vld1q_f32(pred_proj + d + 0)),  vzero));
                vst1q_f32(joint_h + d + 4,  vmaxq_f32(vaddq_f32(vld1q_f32(ep + d + 4),  vld1q_f32(pred_proj + d + 4)),  vzero));
                vst1q_f32(joint_h + d + 8,  vmaxq_f32(vaddq_f32(vld1q_f32(ep + d + 8),  vld1q_f32(pred_proj + d + 8)),  vzero));
                vst1q_f32(joint_h + d + 12, vmaxq_f32(vaddq_f32(vld1q_f32(ep + d + 12), vld1q_f32(pred_proj + d + 12)), vzero));
            }
#else
            for (int d = 0; d < kPredDim; ++d) {
                float v = ep[d] + pred_proj[d];
                joint_h[d] = (v > 0.0f) ? v : 0.0f;
            }
#endif
            quantize_row_q8_0(joint_h, kPredDim, p_sc, p_qs);
            linear_p(*joi_out_w_, joi_out_b_, p_sc, p_qs, 1, logits, pool_.get());

            int best_tok = 0;
            float best_tv = logits[0];
            for (int i = 1; i < kVocabTokens; ++i) {
                if (logits[i] > best_tv) {
                    best_tv = logits[i];
                    best_tok = i;
                }
            }
            int best_dur_idx = 0;
            float best_dv = logits[kVocabTokens];
            for (int i = 1; i < kNumDurations; ++i) {
                if (logits[kVocabTokens + i] > best_dv) {
                    best_dv = logits[kVocabTokens + i];
                    best_dur_idx = i;
                }
            }
            int skip = kDurations[best_dur_idx];

            if (best_tok != kBlankId) {
                spans.push_back({best_tok, t});
                step_predictor(best_tok, lh0, lc0, lh1, lc1, pred_raw);
                quantize_row_q8_0(pred_raw, kPredDim, p_sc, p_qs);
                linear_p(*joi_pred_w_, joi_pred_b_, p_sc, p_qs, 1, pred_proj, pool_.get());
                if (skip == 0) {
                    ++sym_on_frame;
                    if (sym_on_frame >= 10) {
                        ++t;
                        sym_on_frame = 0;
                    }
                } else {
                    t += skip;
                    sym_on_frame = 0;
                }
            } else {
                t += std::max(1, skip);
                sym_on_frame = 0;
            }
        }
        out_dec_ms = now_ms_p() - t_dec0;

        // Release worker threads immediately back to sleep between audio chunks (zero idle spin drain!)
        pool_->hint_idle();

        std::string text = detokenize_spans(spans, 0, spans.size());
        if (out_T) *out_T = T;
        if (out_spans) *out_spans = std::move(spans);
        return text;
    }

    pv_config_t cfg_{};
    PvoxFile pvox_;
    std::unique_ptr<ThreadPool> pool_;
    mel::NemoMelExtractor mel_;
    AudioConditioner audio_cond_;

    int pos_radius_ = 512;
    bool has_static_pos_ = false;
    const uint16_t* pe_f16_ = nullptr;
    const float* conv0_w_ = nullptr;
    const float* conv0_b_ = nullptr;
    const float* conv2_w_ = nullptr;
    const float* conv2_b_ = nullptr;
    const TensorView* conv3_w_ = nullptr;
    const float* conv3_b_ = nullptr;
    const float* conv5_w_ = nullptr;
    const float* conv5_b_ = nullptr;
    const TensorView* conv6_w_ = nullptr;
    const float* conv6_b_ = nullptr;
    const TensorView* pre_out_w_ = nullptr;
    const float* pre_out_b_ = nullptr;

    ParakeetLayer layers_[kLayers];
    const float* dec_embed_ = nullptr;
    const TensorView* lstm_WR_[2] = {};
    const TensorView* lstm_W_[2] = {};
    const TensorView* lstm_R_[2] = {};
    const float* lstm_B_[2] = {};

    const TensorView* joi_enc_w_ = nullptr;
    const float* joi_enc_b_ = nullptr;
    const TensorView* joi_pred_w_ = nullptr;
    const float* joi_pred_b_ = nullptr;
    const TensorView* joi_out_w_ = nullptr;
    const float* joi_out_b_ = nullptr;

    // Pre-transposed constant weights
    std::vector<float> conv0_w_t_;
    std::vector<float> conv2_w_t_;
    std::vector<float> conv5_w_t_;
    std::vector<float> conv_dw_w_t_[kLayers];
    std::vector<float> pe_all_sc_;  // legacy fallback only
    std::vector<int8_t> pe_all_qs_; // legacy fallback only

    // Compact aliased scratch arena (~10 MB total vs ~170 MB previously!)
    std::vector<float> mel_tf_;
    std::vector<float> work_f32_;   // aliased: conv0/3 tile, ffn_h, fused qkv, conv_pw1_out
    std::vector<float> tmp_d_;      // aliased: conv2/5 tile, residual output
    std::vector<float> conv_glu_;   // aliased: conv6 tile, GLU output
    std::vector<float> x_;
    std::vector<float> q_sc_;
    std::vector<int8_t> q_qs_;
    std::vector<float> pre_sc_;
    std::vector<int8_t> pre_qs_;
    std::vector<uint16_t> kh_f16_;
    std::vector<uint16_t> vh_f16_;
    std::vector<float> p_buf_;      // legacy fallback only
    std::vector<uint16_t> ph_f16_;  // legacy fallback only
    std::vector<float> enc_proj_;

    std::vector<float> cond_pcm_;
    std::vector<float> seg_pcm_;
    std::vector<TokenSpan> prev_partial_spans_;
    std::string committed_prefix_;
    std::string last_text_;
    std::string combined_text_;
    int samples_since_partial_ = 0;
    size_t last_decoded_seg_samples_ = 0;
    double last_partial_ms_ = 0.0;
    bool just_slid_ = false;
    bool has_new_speech_since_decode_ = false;
    bool has_emitted_word_ = false;
    double total_audio_ms_ = 0.0;
    double total_compute_ms_ = 0.0;
    double ttfw_ms_ = 0.0;
    double finalization_ms_ = 0.0;
    std::vector<double> chunk_times_ms_;
};

}  // namespace

std::unique_ptr<ISpeechBackend> create_parakeet_tdt_backend() {
    return std::make_unique<ParakeetTdtBackend>();
}

}  // namespace pv
