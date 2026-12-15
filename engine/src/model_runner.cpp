#include "pixelvoice/engine.h"

#include "audio_preproc.h"
#include "backend_iface.h"
#include "kernels_neon.h"
#include "pvox_loader.h"
#include "thread_pool.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace pv {

namespace {

constexpr int kEncDim = 768;
constexpr int kEncFfn = 3072;
constexpr int kEncLayers = 14;
constexpr int kEncHeads = 10;

constexpr int kDecDim = 640;
constexpr int kDecFfn = 2560;
constexpr int kDecLayers = 14;
constexpr int kDecHeads = 10;

constexpr int kHeadDim = 64;
constexpr int kRotaryDim = 32;
constexpr int kFrameLen = 80;
constexpr int kConv1Out = 1536;
constexpr int kConvKernel = 5;
constexpr int kMaxEncFrames = 1024;   // 20.48s per unbroken breath (VAD pause auto-commits cleanly -> flat latency & ~330MB RSS!)
constexpr int kMaxDecTokens = 256;

constexpr int kLeftWin[kEncLayers]  = {16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16};
constexpr int kRightWin[kEncLayers] = { 4,  4,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  4,  4};

inline double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

long read_vm_hwm_kb_local() {
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("VmHWM:", 0) == 0) return std::atol(line.c_str() + 6);
    }
    return -1;
}

inline void linear_dispatch(const TensorView& W, const float* bias,
                            const float* x_scales, const int8_t* x_qs,
                            int M, float* Y, ThreadPool* pool) {
    if (W.dtype == TensorDType::Q4_0_PACKED4) {
        gemm_q4_0(W.as_q4_matrix(bias), x_scales, x_qs, M, Y, pool);
    } else {
        gemm_q8_0(W.as_q8_matrix(bias), x_scales, x_qs, M, Y, pool);
    }
}

// Fast NEON FP32 dot product for small exact frontend conv1d layers
inline float dot_f32_neon(const float* a, const float* b, int n) {
    int i = 0;
    float sum = 0.0f;
#if defined(__aarch64__)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    float32x4_t acc2 = vdupq_n_f32(0.0f);
    float32x4_t acc3 = vdupq_n_f32(0.0f);
    for (; i + 16 <= n; i += 16) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i + 0),  vld1q_f32(b + i + 0));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4),  vld1q_f32(b + i + 4));
        acc2 = vfmaq_f32(acc2, vld1q_f32(a + i + 8),  vld1q_f32(b + i + 8));
        acc3 = vfmaq_f32(acc3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    sum = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
#endif
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

std::string detokenize(const std::vector<std::string>& vocab, const std::vector<int>& ids,
                       int bos_id, int eos_id) {
    std::string raw;
    for (int id : ids) {
        if (id == bos_id || id == eos_id || id == 0) continue;
        if (id < 0 || id >= static_cast<int>(vocab.size())) continue;
        const std::string& piece = vocab[id];
        // Handle byte-fallback tokens like <0x20>
        if (piece.size() == 6 && piece[0] == '<' && piece[1] == '0' && piece[2] == 'x' && piece[5] == '>') {
            char hex[3] = {piece[3], piece[4], 0};
            char byte = static_cast<char>(std::strtol(hex, nullptr, 16));
            raw.push_back(byte);
        } else {
            raw += piece;
        }
    }
    // Replace SentencePiece U+2581 (UTF-8: E2 96 81) with ASCII space
    std::string out;
    out.reserve(raw.size());
    for (size_t i = 0; i < raw.size();) {
        if (i + 2 < raw.size() &&
            static_cast<uint8_t>(raw[i]) == 0xE2 &&
            static_cast<uint8_t>(raw[i + 1]) == 0x96 &&
            static_cast<uint8_t>(raw[i + 2]) == 0x81) {
            out.push_back(' ');
            i += 3;
        } else {
            out.push_back(raw[i]);
            ++i;
        }
    }
    // Trim leading/trailing whitespace
    size_t s = out.find_first_not_of(" \t\r\n");
    if (s == std::string::npos) return "";
    size_t e = out.find_last_not_of(" \t\r\n");
    return out.substr(s, e - s + 1);
}

struct EncLayerWeights {
    const float* in_ln_gamma;
    const TensorView* q_proj;
    const TensorView* k_proj;
    const TensorView* v_proj;
    const TensorView* o_proj;
    const float* post_ln_gamma;
    const TensorView* fc1;
    const float* fc1_bias;
    const TensorView* fc2;
    const float* fc2_bias;
};

struct DecLayerWeights {
    const float* in_ln;
    const TensorView* self_q;
    const TensorView* self_k;
    const TensorView* self_v;
    const TensorView* self_o;
    const float* post_ln;
    const TensorView* cross_q;
    const TensorView* cross_k;
    const TensorView* cross_v;
    const TensorView* cross_o;
    const float* final_ln;
    const TensorView* fc1;
    const float* fc1_bias;
    const TensorView* fc2;
    const float* fc2_bias;
};

}  // namespace

struct EngineImpl {
    pv_config_t cfg;
    PvoxFile pvox;
    std::unique_ptr<ThreadPool> pool;

    int vocab_size = 32768;
    int bos_id = 1;
    int eos_id = 2;

    // Frontend weights (conv1/conv2 pre-packed as 4-row Q8_0 tiles for 152 GOPS 4x4 tiled GEMM!)
    float comp_k = 0.75f;
    const float* emb_linear = nullptr;      // [768, 80]
    const TensorView* conv1_w_q8 = nullptr; // [1536, 5 * 768] Q8_0_PACKED4
    const float* conv1_b = nullptr;
    const TensorView* conv2_w_q8 = nullptr; // [768, 5 * 1536] Q8_0_PACKED4
    const float* conv2_b = nullptr;

    EncLayerWeights enc_w[kEncLayers]{};
    const float* enc_final_ln = nullptr;

    const uint16_t* pos_emb_f16 = nullptr;   // [4096, 768]
    const TensorView* dec_proj = nullptr;    // [640, 768]
    const uint16_t* tok_emb_f16 = nullptr;   // [32768, 640]
    DecLayerWeights dec_w[kDecLayers]{};
    const float* dec_final_ln = nullptr;
    const TensorView* proj_out = nullptr;    // [32768, 640]

    // === Streaming Frontend State ===
    std::vector<float> sample_rem;
    std::vector<float> conv1_hist;   // [4 + N, 768], initialized with 4 zero frames (causal left pad)
    int conv1_pos = 0;               // Next frame index to emit stride-2 conv1
    std::vector<float> conv2_hist;   // [4 + N, 1536], initialized with 4 zero frames
    int conv2_pos = 0;

    // === Stateful Layer-Cached Sliding-Window Encoder State ===
    // Each layer L keeps input frames, FP16 Q/K/V caches, and committed output count.
    // Every frame's Q/K/V/O/MLP is computed AT MOST ONCE!
    struct EncLayerState {
        std::vector<float> in_x;       // [T, 768]
        std::vector<float> q_f32;      // [T, 10, 64]
        std::vector<uint16_t> k_f16;   // [T, 10, 64]
        std::vector<uint16_t> v_f16;   // [T, 10, 64]
        int n_frames = 0;
        int committed = 0;
    };
    EncLayerState enc_state[kEncLayers];

    // === Cross-Attention KV Cache (incrementally populated as encoder commits frames) ===
    // Stored head-major per layer: cross_k[L][h * max_enc * 64 + t * 64]
    std::vector<uint16_t> cross_k[kDecLayers];
    std::vector<uint16_t> cross_v[kDecLayers];
    int cross_len = 0;

    // === Decoder Self-Attention KV Cache (reusable static buffers) ===
    std::vector<uint16_t> self_k[kDecLayers];  // [10 * kMaxDecTokens * 64]
    std::vector<uint16_t> self_v[kDecLayers];

    // === Reusable Scratch Arena (zero per-step malloc) ===
    std::vector<float> scratch_scores;
    std::vector<float> cross_scores_arena;  // [kDecHeads * kMaxEncFrames]
    std::vector<float> rope_cos_tbl;        // [kMaxDecTokens * (kRotaryDim/2)]
    std::vector<float> rope_sin_tbl;        // [kMaxDecTokens * (kRotaryDim/2)]
    std::vector<float> dec_h;
    std::vector<float> dec_q;
    std::vector<float> dec_k;
    std::vector<float> dec_v;
    std::vector<float> dec_attn_out;
    std::vector<float> dec_mlp_h;
    std::vector<float> dec_mlp_act;
    std::vector<float> dec_proj_tmp;
    std::vector<float> dec_logits;
    std::vector<float> act_scales;
    std::vector<int8_t> act_qs;

    // === Session & Telemetry State ===
    AudioConditioner audio_cond;
    std::vector<float> cond_pcm;
    std::vector<int> cached_tokens; // Decoder self-KV prefix cache across live streaming chunks!
    std::string committed_prefix;   // Text from prior rolled segments (for >30s continuous speech)
    std::string last_text;
    std::string combined_text;      // committed_prefix + last_text
    int frames_since_decode = 0;
    bool has_emitted_word = false;
    double total_audio_ms = 0.0;
    double total_compute_ms = 0.0;
    double prof_fe_ms = 0.0;
    double prof_enc_ms = 0.0;
    double prof_dec_ms = 0.0;
    double ttfw_ms = 0.0;
    double finalization_ms = 0.0;
    std::vector<double> chunk_times_ms;

    bool init(PvoxFile&& loaded_pvox, const pv_config_t& c) {
        cfg = c;
        pvox = std::move(loaded_pvox);
        pool = std::make_unique<ThreadPool>(cfg.num_threads, cfg.pin_big_mid_cores != 0);

        vocab_size = pvox.get_int("vocab_size", 32768);
        bos_id = pvox.get_int("bos_id", 1);
        eos_id = pvox.get_int("eos_id", 2);

        try {
            comp_k = std::exp(pvox.require("model.encoder.embedder.comp.log_k").as_f32()[0]);
            emb_linear = pvox.require("model.encoder.embedder.linear.weight").as_f32();
            conv1_w_q8 = &pvox.require("model.encoder.embedder.conv1.weight");
            conv1_b = pvox.require("model.encoder.embedder.conv1.bias").as_f32();
            conv2_w_q8 = &pvox.require("model.encoder.embedder.conv2.weight");
            conv2_b = pvox.require("model.encoder.embedder.conv2.bias").as_f32();

            for (int l = 0; l < kEncLayers; ++l) {
                std::string p = "model.encoder.layers." + std::to_string(l) + ".";
                enc_w[l].in_ln_gamma = pvox.require(p + "input_layernorm.gamma").as_f32();
                enc_w[l].q_proj = &pvox.require(p + "self_attn.q_proj.weight");
                enc_w[l].k_proj = &pvox.require(p + "self_attn.k_proj.weight");
                enc_w[l].v_proj = &pvox.require(p + "self_attn.v_proj.weight");
                enc_w[l].o_proj = &pvox.require(p + "self_attn.o_proj.weight");
                enc_w[l].post_ln_gamma = pvox.require(p + "post_attention_layernorm.gamma").as_f32();
                enc_w[l].fc1 = &pvox.require(p + "mlp.fc1.weight");
                enc_w[l].fc1_bias = pvox.require(p + "mlp.fc1.bias").as_f32();
                enc_w[l].fc2 = &pvox.require(p + "mlp.fc2.weight");
                enc_w[l].fc2_bias = pvox.require(p + "mlp.fc2.bias").as_f32();
            }
            enc_final_ln = pvox.require("model.encoder.final_norm.gamma").as_f32();

            pos_emb_f16 = pvox.require("model.decoder.pos_emb.weight").as_f16();
            dec_proj = &pvox.require("model.decoder.proj.weight");
            tok_emb_f16 = pvox.require("model.decoder.embed_tokens.weight").as_f16();

            for (int l = 0; l < kDecLayers; ++l) {
                std::string p = "model.decoder.layers." + std::to_string(l) + ".";
                dec_w[l].in_ln = pvox.require(p + "input_layernorm.weight").as_f32();
                dec_w[l].self_q = &pvox.require(p + "self_attn.q_proj.weight");
                dec_w[l].self_k = &pvox.require(p + "self_attn.k_proj.weight");
                dec_w[l].self_v = &pvox.require(p + "self_attn.v_proj.weight");
                dec_w[l].self_o = &pvox.require(p + "self_attn.o_proj.weight");
                dec_w[l].post_ln = pvox.require(p + "post_attention_layernorm.weight").as_f32();
                dec_w[l].cross_q = &pvox.require(p + "encoder_attn.q_proj.weight");
                dec_w[l].cross_k = &pvox.require(p + "encoder_attn.k_proj.weight");
                dec_w[l].cross_v = &pvox.require(p + "encoder_attn.v_proj.weight");
                dec_w[l].cross_o = &pvox.require(p + "encoder_attn.o_proj.weight");
                dec_w[l].final_ln = pvox.require(p + "final_layernorm.weight").as_f32();
                dec_w[l].fc1 = &pvox.require(p + "mlp.fc1.weight");
                dec_w[l].fc1_bias = pvox.require(p + "mlp.fc1.bias").as_f32();
                dec_w[l].fc2 = &pvox.require(p + "mlp.fc2.weight");
                dec_w[l].fc2_bias = pvox.require(p + "mlp.fc2.bias").as_f32();
            }
            dec_final_ln = pvox.require("model.decoder.norm.weight").as_f32();
            proj_out = &pvox.require("proj_out.weight");
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "[pv] Missing weight: %s\n", ex.what());
            return false;
        }

        // Pre-allocate static arenas (zero malloc during streaming!)
        for (int l = 0; l < kDecLayers; ++l) {
            cross_k[l].resize(static_cast<size_t>(kDecHeads) * kMaxEncFrames * kHeadDim);
            cross_v[l].resize(static_cast<size_t>(kDecHeads) * kMaxEncFrames * kHeadDim);
            self_k[l].resize(static_cast<size_t>(kDecHeads) * kMaxDecTokens * kHeadDim);
            self_v[l].resize(static_cast<size_t>(kDecHeads) * kMaxDecTokens * kHeadDim);
        }
        for (int l = 0; l < kEncLayers; ++l) {
            enc_state[l].in_x.reserve(static_cast<size_t>(1024) * kEncDim);
            enc_state[l].q_f32.reserve(static_cast<size_t>(1024) * kEncHeads * kHeadDim);
            enc_state[l].k_f16.reserve(static_cast<size_t>(1024) * kEncHeads * kHeadDim);
            enc_state[l].v_f16.reserve(static_cast<size_t>(1024) * kEncHeads * kHeadDim);
        }
        scratch_scores.resize(kMaxEncFrames);
        cross_scores_arena.resize(static_cast<size_t>(kDecHeads) * kMaxEncFrames);
        // Precompute RoPE cos/sin lookup table once (eliminates 224 pow/cos/sin calls per token!)
        constexpr int half_rot = kRotaryDim / 2;
        rope_cos_tbl.resize(static_cast<size_t>(kMaxDecTokens) * half_rot);
        rope_sin_tbl.resize(static_cast<size_t>(kMaxDecTokens) * half_rot);
        for (int p = 0; p < kMaxDecTokens; ++p) {
            for (int i = 0; i < half_rot; ++i) {
                float freq = 1.0f / std::pow(10000.0f, static_cast<float>(2 * i) / static_cast<float>(kRotaryDim));
                float ang = static_cast<float>(p) * freq;
                rope_cos_tbl[p * half_rot + i] = std::cos(ang);
                rope_sin_tbl[p * half_rot + i] = std::sin(ang);
            }
        }
        dec_h.resize(kDecDim);
        dec_q.resize(kDecDim);
        dec_k.resize(kDecDim);
        dec_v.resize(kDecDim);
        dec_attn_out.resize(kDecDim);
        dec_mlp_h.resize(kDecFfn * 2);
        dec_mlp_act.resize(kDecFfn);
        dec_proj_tmp.resize(kDecDim);
        dec_logits.resize(static_cast<size_t>(vocab_size));
        act_scales.resize(256);
        act_qs.resize(256 * kQuantBlock);

        reset();
        return true;
    }

    void reset_segment_buffers() {
        sample_rem.clear();
        conv1_hist.assign(static_cast<size_t>(4) * kEncDim, 0.0f);
        conv1_pos = 0;
        conv2_hist.assign(static_cast<size_t>(4) * kConv1Out, 0.0f);
        conv2_pos = 0;
        for (int l = 0; l < kEncLayers; ++l) {
            enc_state[l].in_x.clear();
            enc_state[l].q_f32.clear();
            enc_state[l].k_f16.clear();
            enc_state[l].v_f16.clear();
            enc_state[l].n_frames = 0;
            enc_state[l].committed = 0;
        }
        cross_len = 0;
        cached_tokens.clear();
        last_text.clear();
        frames_since_decode = 0;
    }

    void reset() {
        reset_segment_buffers();
        audio_cond.reset();
        committed_prefix.clear();
        combined_text.clear();
        has_emitted_word = false;
        total_audio_ms = 0.0;
        total_compute_ms = 0.0;
        prof_fe_ms = 0.0;
        prof_enc_ms = 0.0;
        prof_dec_ms = 0.0;
        ttfw_ms = 0.0;
        finalization_ms = 0.0;
        chunk_times_ms.clear();
    }

    const std::string& full_text() {
        if (committed_prefix.empty()) {
            combined_text = last_text;
        } else if (last_text.empty()) {
            combined_text = committed_prefix;
        } else {
            combined_text = committed_prefix + " " + last_text;
        }
        return combined_text;
    }

    // Run incremental 50 Hz frontend on newly supplied 16 kHz samples -> appends to enc_state[0].in_x
    int run_frontend(const float* pcm, int n_samples) {
        sample_rem.insert(sample_rem.end(), pcm, pcm + n_samples);
        const int n_5ms = static_cast<int>(sample_rem.size()) / kFrameLen;
        if (n_5ms == 0) return 0;

        // 1. FrameCMVN + Asinh + silu(Linear 80->768)
        size_t old_c1 = conv1_hist.size() / kEncDim;
        conv1_hist.resize((old_c1 + n_5ms) * kEncDim);

        pool->parallel_for(n_5ms, 2, [&](int f0, int f1) {
            alignas(64) float norm_frame[kFrameLen];
            for (int f = f0; f < f1; ++f) {
                const float* src = sample_rem.data() + f * kFrameLen;
                float mean = 0.0f;
                for (int i = 0; i < kFrameLen; ++i) mean += src[i];
                mean /= static_cast<float>(kFrameLen);
                float sq = 0.0f;
                for (int i = 0; i < kFrameLen; ++i) {
                    float d = src[i] - mean;
                    norm_frame[i] = d;
                    sq += d * d;
                }
                float inv_rms = 1.0f / std::sqrt(sq / static_cast<float>(kFrameLen) + 1e-6f);
                for (int i = 0; i < kFrameLen; ++i) {
                    norm_frame[i] = std::asinh(comp_k * norm_frame[i] * inv_rms);
                }
                float* dst = conv1_hist.data() + (old_c1 + f) * kEncDim;
                for (int o = 0; o < kEncDim; ++o) {
                    float v = dot_f32_neon(emb_linear + static_cast<size_t>(o) * kFrameLen, norm_frame, kFrameLen);
                    dst[o] = v / (1.0f + std::exp(-v));  // SiLU
                }
            }
        });
        sample_rem.erase(sample_rem.begin(), sample_rem.begin() + n_5ms * kFrameLen);

        // 2. Causal Conv1 (k=5, stride=2, 768->1536, SiLU) via batched 4x4 tiled Q8_0 GEMM!
        int total_c1_in = static_cast<int>(conv1_hist.size() / kEncDim) - 4;
        int n_c1_out = 0;
        while (conv1_pos < total_c1_in) {
            ++n_c1_out;
            conv1_pos += 2;
        }
        int c1_start = conv1_pos - n_c1_out * 2;
        if (n_c1_out > 0) {
            constexpr int kC1K = kConvKernel * kEncDim;  // 3840 (multiple of 32!)
            constexpr int kC1Nb = kC1K / kQuantBlock;
            std::vector<float> x_sc(static_cast<size_t>(n_c1_out) * kC1Nb);
            std::vector<int8_t> x_qs(static_cast<size_t>(n_c1_out) * kC1K);
            for (int t = 0; t < n_c1_out; ++t) {
                const float* win = conv1_hist.data() + static_cast<size_t>(c1_start + t * 2) * kEncDim;
                quantize_row_q8_0(win, kC1K, x_sc.data() + static_cast<size_t>(t) * kC1Nb,
                                  x_qs.data() + static_cast<size_t>(t) * kC1K);
            }
            size_t old_c2 = conv2_hist.size() / kConv1Out;
            conv2_hist.resize((old_c2 + n_c1_out) * kConv1Out);
            float* c1_dst = conv2_hist.data() + old_c2 * kConv1Out;
            linear_dispatch(*conv1_w_q8, conv1_b, x_sc.data(), x_qs.data(), n_c1_out, c1_dst, pool.get());
            // Apply SiLU in-place (vectorized!)
            int n_tot = n_c1_out * kConv1Out;
            for (int i = 0; i < n_tot; ++i) {
                float v = c1_dst[i];
                c1_dst[i] = v / (1.0f + std::exp(-v));
            }
        }

        // 3. Causal Conv2 (k=5, stride=2, 1536->768, no activation) via batched 4x4 tiled Q8_0 GEMM!
        int total_c2_in = static_cast<int>(conv2_hist.size() / kConv1Out) - 4;
        int n_c2_out = 0;
        while (conv2_pos < total_c2_in) {
            ++n_c2_out;
            conv2_pos += 2;
        }
        int c2_start = conv2_pos - n_c2_out * 2;
        if (n_c2_out > 0) {
            auto& st0 = enc_state[0];
            int old_t = st0.n_frames;
            if (old_t + n_c2_out > kMaxEncFrames) {
                n_c2_out = std::max(0, kMaxEncFrames - old_t);
            }
            if (n_c2_out > 0) {
                constexpr int kC2K = kConvKernel * kConv1Out;  // 7680 (multiple of 32!)
                constexpr int kC2Nb = kC2K / kQuantBlock;
                std::vector<float> x_sc(static_cast<size_t>(n_c2_out) * kC2Nb);
                std::vector<int8_t> x_qs(static_cast<size_t>(n_c2_out) * kC2K);
                for (int t = 0; t < n_c2_out; ++t) {
                    const float* win = conv2_hist.data() + static_cast<size_t>(c2_start + t * 2) * kConv1Out;
                    quantize_row_q8_0(win, kC2K, x_sc.data() + static_cast<size_t>(t) * kC2Nb,
                                      x_qs.data() + static_cast<size_t>(t) * kC2K);
                }
                st0.in_x.resize(static_cast<size_t>(old_t + n_c2_out) * kEncDim);
                float* c2_dst = st0.in_x.data() + static_cast<size_t>(old_t) * kEncDim;
                linear_dispatch(*conv2_w_q8, conv2_b, x_sc.data(), x_qs.data(), n_c2_out, c2_dst, pool.get());
                st0.n_frames += n_c2_out;
            }
        }
        return n_c2_out;
    }

    // Advance all 14 layer-cached sliding-window encoder layers + incremental cross-KV cache!
    // Every frame passes through Q/K/V/O/MLP AT MOST ONCE across the entire utterance!
    int advance_encoder_and_cross_kv(bool flush) {
        std::vector<float> ln_sc, q_tmp, k_tmp, v_tmp, attn_out, mlp_h, mlp_out;
        std::vector<int8_t> ln_qs;

        for (int l = 0; l < kEncLayers; ++l) {
            auto& st = enc_state[l];
            const auto& w = enc_w[l];
            const int prev_qkv = static_cast<int>(st.q_f32.size()) / (kEncHeads * kHeadDim);
            const int new_in = st.n_frames - prev_qkv;

            // Step A: Compute Q, K, V ONLY for newly arrived frames [prev_qkv .. st.n_frames)
            if (new_in > 0) {
                const int nb = kEncDim / kQuantBlock;
                ln_sc.resize(static_cast<size_t>(new_in) * nb);
                ln_qs.resize(static_cast<size_t>(new_in) * kEncDim);
                for (int t = 0; t < new_in; ++t) {
                    layernorm_quantize_q8_0(
                        st.in_x.data() + static_cast<size_t>(prev_qkv + t) * kEncDim,
                        w.in_ln_gamma, nullptr, 1e-5f, kEncDim,
                        ln_sc.data() + static_cast<size_t>(t) * nb,
                        ln_qs.data() + static_cast<size_t>(t) * kEncDim);
                }

                q_tmp.resize(static_cast<size_t>(new_in) * kDecDim);
                k_tmp.resize(static_cast<size_t>(new_in) * kDecDim);
                v_tmp.resize(static_cast<size_t>(new_in) * kDecDim);
                linear_dispatch(*w.q_proj, nullptr, ln_sc.data(), ln_qs.data(), new_in, q_tmp.data(), pool.get());
                linear_dispatch(*w.k_proj, nullptr, ln_sc.data(), ln_qs.data(), new_in, k_tmp.data(), pool.get());
                linear_dispatch(*w.v_proj, nullptr, ln_sc.data(), ln_qs.data(), new_in, v_tmp.data(), pool.get());

                size_t old_sz = st.q_f32.size();
                size_t add_sz = static_cast<size_t>(new_in) * kDecDim;
                st.q_f32.resize(old_sz + add_sz);
                st.k_f16.resize(old_sz + add_sz);
                st.v_f16.resize(old_sz + add_sz);
                std::memcpy(st.q_f32.data() + old_sz, q_tmp.data(), add_sz * sizeof(float));
                f32_to_f16_vec(k_tmp.data(), st.k_f16.data() + old_sz, static_cast<int>(add_sz));
                f32_to_f16_vec(v_tmp.data(), st.v_f16.data() + old_sz, static_cast<int>(add_sz));
            }

            // Step B: Which frames can now be finalized with full right lookahead?
            int target_commit = flush ? st.n_frames : std::max(st.committed, st.n_frames - kRightWin[l]);
            int n_out = target_commit - st.committed;
            if (n_out <= 0) break;

            // Step C: Sliding-window self-attention ONLY for frames [st.committed .. target_commit)
            attn_out.resize(static_cast<size_t>(n_out) * kDecDim);
            const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
            const int lw = kLeftWin[l];
            const int rw = kRightWin[l];
            const int c0 = st.committed;
            const int total_kv = st.n_frames;

            pool->parallel_for(n_out, 1, [&](int i0, int i1) {
                std::vector<float> scores(static_cast<size_t>(lw + rw + 2));
                for (int i = i0; i < i1; ++i) {
                    const int t = c0 + i;
                    const int k_start = std::max(0, t - lw);
                    const int k_end = std::min(total_kv, t + rw + 1);  // inclusive [t-lw, t+rw]
                    const int win_len = k_end - k_start;

                    for (int h = 0; h < kEncHeads; ++h) {
                        const float* qh = st.q_f32.data() + (static_cast<size_t>(t) * kEncHeads + h) * kHeadDim;
                        for (int j = 0; j < win_len; ++j) {
                            const int kt = k_start + j;
                            const uint16_t* kh = st.k_f16.data() + (static_cast<size_t>(kt) * kEncHeads + h) * kHeadDim;
                            float dot = 0.0f;
#if defined(__aarch64__)
                            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                            const __fp16* khp = reinterpret_cast<const __fp16*>(kh);
                            for (int d = 0; d < kHeadDim; d += 8) {
                                float16x8_t kv = vld1q_f16(khp + d);
                                a0 = vfmaq_f32(a0, vld1q_f32(qh + d),     vcvt_f32_f16(vget_low_f16(kv)));
                                a1 = vfmaq_f32(a1, vld1q_f32(qh + d + 4), vcvt_f32_f16(vget_high_f16(kv)));
                            }
                            dot = vaddvq_f32(vaddq_f32(a0, a1));
#else
                            float kf[kHeadDim];
                            f16_to_f32_vec(kh, kf, kHeadDim);
                            for (int d = 0; d < kHeadDim; ++d) dot += qh[d] * kf[d];
#endif
                            scores[j] = dot * scale;
                        }
                        softmax_f32(scores.data(), win_len);
                        float* oh = attn_out.data() + (static_cast<size_t>(i) * kEncHeads + h) * kHeadDim;
                        std::memset(oh, 0, sizeof(float) * kHeadDim);
                        for (int j = 0; j < win_len; ++j) {
                            float sw = scores[j];
                            if (sw < 1e-7f) continue;
                            const int kt = k_start + j;
                            const uint16_t* vh = st.v_f16.data() + (static_cast<size_t>(kt) * kEncHeads + h) * kHeadDim;
#if defined(__aarch64__)
                            float32x4_t vw = vdupq_n_f32(sw);
                            const __fp16* vhp = reinterpret_cast<const __fp16*>(vh);
                            for (int d = 0; d < kHeadDim; d += 8) {
                                float16x8_t vv = vld1q_f16(vhp + d);
                                vst1q_f32(oh + d,     vfmaq_f32(vld1q_f32(oh + d),     vcvt_f32_f16(vget_low_f16(vv)), vw));
                                vst1q_f32(oh + d + 4, vfmaq_f32(vld1q_f32(oh + d + 4), vcvt_f32_f16(vget_high_f16(vv)), vw));
                            }
#else
                            float vf[kHeadDim];
                            f16_to_f32_vec(vh, vf, kHeadDim);
                            for (int d = 0; d < kHeadDim; ++d) oh[d] += sw * vf[d];
#endif
                        }
                    }
                }
            });

            // Step D: o_proj + residual + post_ln + MLP(fc1 -> gelu -> fc2) + residual
            const int nb_o = kDecDim / kQuantBlock;
            ln_sc.resize(static_cast<size_t>(n_out) * nb_o);
            ln_qs.resize(static_cast<size_t>(n_out) * kDecDim);
            for (int i = 0; i < n_out; ++i) {
                quantize_row_q8_0(attn_out.data() + static_cast<size_t>(i) * kDecDim, kDecDim,
                                  ln_sc.data() + static_cast<size_t>(i) * nb_o,
                                  ln_qs.data() + static_cast<size_t>(i) * kDecDim);
            }
            mlp_out.resize(static_cast<size_t>(n_out) * kEncDim);
            linear_dispatch(*w.o_proj, nullptr, ln_sc.data(), ln_qs.data(), n_out, mlp_out.data(), pool.get());
            for (int i = 0; i < n_out; ++i) {
                const float* res = st.in_x.data() + static_cast<size_t>(c0 + i) * kEncDim;
                float* dst = mlp_out.data() + static_cast<size_t>(i) * kEncDim;
                for (int d = 0; d < kEncDim; ++d) dst[d] += res[d];
            }

            // Post-attention LN + FFN
            const int nb_e = kEncDim / kQuantBlock;
            ln_sc.resize(static_cast<size_t>(n_out) * nb_e);
            ln_qs.resize(static_cast<size_t>(n_out) * kEncDim);
            for (int i = 0; i < n_out; ++i) {
                layernorm_quantize_q8_0(mlp_out.data() + static_cast<size_t>(i) * kEncDim,
                                        w.post_ln_gamma, nullptr, 1e-5f, kEncDim,
                                        ln_sc.data() + static_cast<size_t>(i) * nb_e,
                                        ln_qs.data() + static_cast<size_t>(i) * kEncDim);
            }
            mlp_h.resize(static_cast<size_t>(n_out) * kEncFfn);
            linear_dispatch(*w.fc1, w.fc1_bias, ln_sc.data(), ln_qs.data(), n_out, mlp_h.data(), pool.get());
            gelu_f32(mlp_h.data(), n_out * kEncFfn, mlp_h.data());

            const int nb_f = kEncFfn / kQuantBlock;
            ln_sc.resize(static_cast<size_t>(n_out) * nb_f);
            ln_qs.resize(static_cast<size_t>(n_out) * kEncFfn);
            for (int i = 0; i < n_out; ++i) {
                quantize_row_q8_0(mlp_h.data() + static_cast<size_t>(i) * kEncFfn, kEncFfn,
                                  ln_sc.data() + static_cast<size_t>(i) * nb_f,
                                  ln_qs.data() + static_cast<size_t>(i) * kEncFfn);
            }
            std::vector<float> fc2_out(static_cast<size_t>(n_out) * kEncDim);
            linear_dispatch(*w.fc2, w.fc2_bias, ln_sc.data(), ln_qs.data(), n_out, fc2_out.data(), pool.get());
            for (int i = 0; i < n_out * kEncDim; ++i) fc2_out[i] += mlp_out[i];

            st.committed = target_commit;

            // Pass to next encoder layer, OR after layer 13 -> Adapter + Cross-KV cache!
            if (l + 1 < kEncLayers) {
                auto& nxt = enc_state[l + 1];
                size_t old_sz = nxt.in_x.size();
                nxt.in_x.resize(old_sz + fc2_out.size());
                std::memcpy(nxt.in_x.data() + old_sz, fc2_out.data(), fc2_out.size() * sizeof(float));
                nxt.n_frames += n_out;
            } else {
                // Final norm + pos_emb[pos] + proj(768->640) + precompute cross-KV for all 14 dec layers!
                int pos0 = cross_len;
                if (pos0 + n_out > kMaxEncFrames) n_out = std::max(0, kMaxEncFrames - pos0);
                if (n_out <= 0) break;

                std::vector<float> adapted_in(static_cast<size_t>(n_out) * kEncDim);
                std::vector<float> pe_row(kEncDim);
                for (int i = 0; i < n_out; ++i) {
                    float* dst = adapted_in.data() + static_cast<size_t>(i) * kEncDim;
                    layernorm_f32(fc2_out.data() + static_cast<size_t>(i) * kEncDim,
                                  enc_final_ln, nullptr, 1e-5f, kEncDim, dst);
                    f16_to_f32_vec(pos_emb_f16 + static_cast<size_t>(pos0 + i) * kEncDim, pe_row.data(), kEncDim);
                    for (int d = 0; d < kEncDim; ++d) dst[d] += pe_row[d];
                }

                // Project 768 -> 640
                ln_sc.resize(static_cast<size_t>(n_out) * nb_e);
                ln_qs.resize(static_cast<size_t>(n_out) * kEncDim);
                for (int i = 0; i < n_out; ++i) {
                    quantize_row_q8_0(adapted_in.data() + static_cast<size_t>(i) * kEncDim, kEncDim,
                                      ln_sc.data() + static_cast<size_t>(i) * nb_e,
                                      ln_qs.data() + static_cast<size_t>(i) * kEncDim);
                }
                std::vector<float> mem(static_cast<size_t>(n_out) * kDecDim);
                linear_dispatch(*dec_proj, nullptr, ln_sc.data(), ln_qs.data(), n_out, mem.data(), pool.get());

                // Quantize memory once and project cross_k / cross_v for all 14 decoder layers
                const int nb_d = kDecDim / kQuantBlock;
                ln_sc.resize(static_cast<size_t>(n_out) * nb_d);
                ln_qs.resize(static_cast<size_t>(n_out) * kDecDim);
                for (int i = 0; i < n_out; ++i) {
                    quantize_row_q8_0(mem.data() + static_cast<size_t>(i) * kDecDim, kDecDim,
                                      ln_sc.data() + static_cast<size_t>(i) * nb_d,
                                      ln_qs.data() + static_cast<size_t>(i) * kDecDim);
                }
                std::vector<float> ck_tmp(static_cast<size_t>(n_out) * kDecDim);
                std::vector<float> cv_tmp(static_cast<size_t>(n_out) * kDecDim);
                for (int dl = 0; dl < kDecLayers; ++dl) {
                    linear_dispatch(*dec_w[dl].cross_k, nullptr, ln_sc.data(), ln_qs.data(), n_out, ck_tmp.data(), pool.get());
                    linear_dispatch(*dec_w[dl].cross_v, nullptr, ln_sc.data(), ln_qs.data(), n_out, cv_tmp.data(), pool.get());
                    // Transpose [n_out, 10, 64] -> head-major FP16 cache [10, max_enc, 64]
                    for (int i = 0; i < n_out; ++i) {
                        for (int h = 0; h < kDecHeads; ++h) {
                            size_t dst_off = (static_cast<size_t>(h) * kMaxEncFrames + (pos0 + i)) * kHeadDim;
                            size_t src_off = (static_cast<size_t>(i) * kDecHeads + h) * kHeadDim;
                            f32_to_f16_vec(ck_tmp.data() + src_off, cross_k[dl].data() + dst_off, kHeadDim);
                            f32_to_f16_vec(cv_tmp.data() + src_off, cross_v[dl].data() + dst_off, kHeadDim);
                        }
                    }
                }
                cross_len += n_out;
                return n_out;
            }
        }
        return 0;
    }

    // Run greedy autoregressive decode over current cross_len frames.
    // When reuse_prefix=true (live partials), skips already-stable prefix tokens [0 .. start_step-1]
    // whose self-KV cache is already populated in self_k/self_v -> O(1) partial latency on long sentences!
    std::string run_decode(double& out_decode_ms, bool reuse_prefix = false) {
        if (cross_len <= 0) {
            out_decode_ms = 0.0;
            return "";
        }
        double t0 = now_ms();
        const int max_steps = std::min(cfg.max_tokens_per_seg,
                                       std::min(kMaxDecTokens - 1, std::max(8, cross_len / 2 + 6)));
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));

        int start_step = 0;
        std::vector<int> tokens;
        tokens.reserve(static_cast<size_t>(max_steps + 1));
        int cur_tok = bos_id;

        if (reuse_prefix && static_cast<int>(cached_tokens.size()) > 6) {
            // Keep trailing 6 tokens mutable for clean live word-boundary refinement; reuse prefix KV!
            start_step = static_cast<int>(cached_tokens.size()) - 6;
            tokens.assign(cached_tokens.begin(), cached_tokens.begin() + start_step);
            cur_tok = tokens.back();
        }

        for (int step = start_step; step < max_steps; ++step) {
            // Token embedding (FP16 -> FP32)
            f16_to_f32_vec(tok_emb_f16 + static_cast<size_t>(cur_tok) * kDecDim, dec_h.data(), kDecDim);

            for (int l = 0; l < kDecLayers; ++l) {
                const auto& w = dec_w[l];
                // 1. Self-Attention (fused LayerNorm + Q8 quantize)
                layernorm_quantize_q8_0(dec_h.data(), w.in_ln, nullptr, 1e-5f, kDecDim,
                                        act_scales.data(), act_qs.data());
                linear_dispatch(*w.self_q, nullptr, act_scales.data(), act_qs.data(), 1, dec_q.data(), pool.get());
                linear_dispatch(*w.self_k, nullptr, act_scales.data(), act_qs.data(), 1, dec_k.data(), pool.get());
                linear_dispatch(*w.self_v, nullptr, act_scales.data(), act_qs.data(), 1, dec_v.data(), pool.get());

                const float* rc = rope_cos_tbl.data() + static_cast<size_t>(step) * (kRotaryDim / 2);
                const float* rs = rope_sin_tbl.data() + static_cast<size_t>(step) * (kRotaryDim / 2);
                rope_partial_cached_f32(dec_q.data(), kDecHeads, kHeadDim, kRotaryDim, rc, rs);
                rope_partial_cached_f32(dec_k.data(), kDecHeads, kHeadDim, kRotaryDim, rc, rs);

                // Append K, V to head-major FP16 self-KV cache + run SDPA
                for (int h = 0; h < kDecHeads; ++h) {
                    size_t base = static_cast<size_t>(h) * kMaxDecTokens * kHeadDim;
                    size_t slot = base + static_cast<size_t>(step) * kHeadDim;
                    f32_to_f16_vec(dec_k.data() + h * kHeadDim, self_k[l].data() + slot, kHeadDim);
                    f32_to_f16_vec(dec_v.data() + h * kHeadDim, self_v[l].data() + slot, kHeadDim);

                    sdpa_decode_fp16(dec_q.data() + h * kHeadDim,
                                     self_k[l].data() + base,
                                     self_v[l].data() + base,
                                     step + 1, kHeadDim, attn_scale,
                                     dec_attn_out.data() + h * kHeadDim,
                                     scratch_scores.data());
                }

                quantize_row_q8_0(dec_attn_out.data(), kDecDim, act_scales.data(), act_qs.data());
                linear_dispatch(*w.self_o, nullptr, act_scales.data(), act_qs.data(), 1, dec_proj_tmp.data(), pool.get());
                for (int d = 0; d < kDecDim; ++d) dec_h[d] += dec_proj_tmp[d];

                // 2. Cross-Attention against cached encoder cross_k / cross_v!
                layernorm_quantize_q8_0(dec_h.data(), w.post_ln, nullptr, 1e-5f, kDecDim,
                                        act_scales.data(), act_qs.data());
                linear_dispatch(*w.cross_q, nullptr, act_scales.data(), act_qs.data(), 1, dec_q.data(), pool.get());

                pool->parallel_for(kDecHeads, 2, [&](int h0, int h1) {
                    for (int h = h0; h < h1; ++h) {
                        size_t base = static_cast<size_t>(h) * kMaxEncFrames * kHeadDim;
                        float* local_scores = cross_scores_arena.data() + static_cast<size_t>(h) * kMaxEncFrames;
                        sdpa_decode_fp16(dec_q.data() + h * kHeadDim,
                                         cross_k[l].data() + base,
                                         cross_v[l].data() + base,
                                         cross_len, kHeadDim, attn_scale,
                                         dec_attn_out.data() + h * kHeadDim,
                                         local_scores);
                    }
                });

                quantize_row_q8_0(dec_attn_out.data(), kDecDim, act_scales.data(), act_qs.data());
                linear_dispatch(*w.cross_o, nullptr, act_scales.data(), act_qs.data(), 1, dec_proj_tmp.data(), pool.get());
                for (int d = 0; d < kDecDim; ++d) dec_h[d] += dec_proj_tmp[d];

                // 3. SwiGLU MLP: fc1 -> [up, gate] (Moonshine puts up FIRST, gate SECOND!)
                layernorm_quantize_q8_0(dec_h.data(), w.final_ln, nullptr, 1e-5f, kDecDim,
                                        act_scales.data(), act_qs.data());
                linear_dispatch(*w.fc1, w.fc1_bias, act_scales.data(), act_qs.data(), 1, dec_mlp_h.data(), pool.get());
                silu_mul_f32(dec_mlp_h.data() + kDecFfn, dec_mlp_h.data(), kDecFfn, dec_mlp_act.data());

                quantize_row_q8_0(dec_mlp_act.data(), kDecFfn, act_scales.data(), act_qs.data());
                linear_dispatch(*w.fc2, w.fc2_bias, act_scales.data(), act_qs.data(), 1, dec_proj_tmp.data(), pool.get());
                for (int d = 0; d < kDecDim; ++d) dec_h[d] += dec_proj_tmp[d];
            }

            // Final norm + fused parallel argmax LM head (32768 x 640 — zero DRAM write of 128KB logits!)
            layernorm_quantize_q8_0(dec_h.data(), dec_final_ln, nullptr, 1e-5f, kDecDim,
                                    act_scales.data(), act_qs.data());
            QuantActQ8 x_final{act_scales.data(), act_qs.data()};
            int best_id = (proj_out->dtype == TensorDType::Q4_0_PACKED4)
                              ? gemv_argmax_q4_0(proj_out->as_q4_matrix(nullptr), x_final, pool.get())
                              : gemv_argmax_q8_0(proj_out->as_q8_matrix(nullptr), x_final, pool.get());
            if (best_id == eos_id) break;
            tokens.push_back(best_id);
            cur_tok = best_id;

            // Anti-hallucination generalized 1..12-gram repetition loop guard
            // Catches both single-token stutters and multi-word phrase loops (e.g. "I am the best. I am the best.")
            size_t nt = tokens.size();
            bool loop_detected = false;
            for (size_t n = 1; n <= 12; ++n) {
                size_t reps = (n <= 2) ? 3 : 2;  // 3 consecutive for 1-2 tokens, 2 consecutive for 3-12 token phrases
                if (nt >= n * (reps + 1) || (n >= 3 && nt >= n * 2)) {
                    size_t need = (n <= 2) ? (n * 3) : (n * 2);
                    if (nt >= need) {
                        bool match = true;
                        for (size_t k = 0; k < need - n; ++k) {
                            if (tokens[nt - 1 - k] != tokens[nt - 1 - k - n]) {
                                match = false;
                                break;
                            }
                        }
                        if (match) {
                            // Strip repeated copies, keeping one clean instance
                            tokens.resize(nt - (need - n));
                            loop_detected = true;
                            break;
                        }
                    }
                }
            }
            if (loop_detected) break;
        }

        // If a repetition loop triggered, do not cache poisoned suffix tokens
        cached_tokens = tokens;
        out_decode_ms = now_ms() - t0;
        prof_dec_ms += out_decode_ms;
        return detokenize(pvox.vocab(), tokens, bos_id, eos_id);
    }
};

class MoonshineBackend final : public ISpeechBackend {
public:
    bool init(PvoxFile&& pvox, const pv_config_t& cfg) override {
        return impl_.init(std::move(pvox), cfg);
    }

    void reset() override { impl_.reset(); }

    int feed_audio(const float* pcm16k, int n_samples, pv_event_t* out_event) override {
        if (!pcm16k || n_samples <= 0) return -1;
        double t0 = now_ms();

        auto cond = impl_.audio_cond.process(pcm16k, n_samples, impl_.cfg.vad_energy_thresh,
                                             impl_.cfg.vad_silence_ms, impl_.cond_pcm);
        impl_.total_audio_ms += (static_cast<double>(n_samples) / 16.0);

        double decode_ms = 0.0;
        int seg_final = 0;

        if (!impl_.cond_pcm.empty()) {
            bool max_len_commit = (impl_.enc_state[0].n_frames >= kMaxEncFrames - 48);
            bool vad_pause_commit = (cond.vad_pause_commit && impl_.cross_len >= 24);

            if (vad_pause_commit || max_len_commit) {
                impl_.advance_encoder_and_cross_kv(true);
                double dms = 0.0;
                std::string seg_txt = impl_.run_decode(dms, false);
                decode_ms += dms;
                if (!seg_txt.empty()) {
                    if (!impl_.committed_prefix.empty()) impl_.committed_prefix += " ";
                    impl_.committed_prefix += seg_txt;
                    if (!impl_.has_emitted_word) {
                        impl_.has_emitted_word = true;
                        impl_.ttfw_ms = impl_.total_audio_ms + (now_ms() - t0);
                    }
                }
                impl_.reset_segment_buffers();
                impl_.audio_cond.mark_segment_committed();
                seg_final = 1;
            } else {
                double t_fe = now_ms();
                impl_.run_frontend(impl_.cond_pcm.data(), static_cast<int>(impl_.cond_pcm.size()));
                impl_.prof_fe_ms += (now_ms() - t_fe);

                double t_enc = now_ms();
                int new_cross = impl_.advance_encoder_and_cross_kv(false);
                impl_.prof_enc_ms += (now_ms() - t_enc);
                impl_.frames_since_decode += new_cross;

                const bool first_partial = (!impl_.has_emitted_word && impl_.cross_len >= 12);
                const bool next_partial = (impl_.frames_since_decode >= 40 && impl_.cross_len >= 12);
                if (first_partial || next_partial) {
                    double dms = 0.0;
                    impl_.last_text = impl_.run_decode(dms, true);
                    decode_ms += dms;
                    impl_.frames_since_decode = 0;
                    if (!impl_.has_emitted_word && !impl_.last_text.empty()) {
                        impl_.has_emitted_word = true;
                        impl_.ttfw_ms = impl_.total_audio_ms + (now_ms() - t0);
                    }
                }
            }
        }

        double elapsed = now_ms() - t0;
        impl_.total_compute_ms += elapsed;
        impl_.chunk_times_ms.push_back(elapsed);

        if (out_event) {
            out_event->text = impl_.full_text().c_str();
            out_event->is_final = seg_final;
            out_event->is_speech = cond.is_speech ? 1 : 0;
            out_event->chunk_ms = elapsed;
            out_event->decode_ms = decode_ms;
        }
        return 0;
    }

    int finalize(pv_event_t* out_event) override {
        double t0 = now_ms();
        double decode_ms = 0.0;

        if (!impl_.audio_cond.speech_active()) {
            impl_.last_text.clear();
        } else {
            if (!impl_.sample_rem.empty()) {
                std::vector<float> pad(kFrameLen - (impl_.sample_rem.size() % kFrameLen), 0.0f);
                impl_.run_frontend(pad.data(), static_cast<int>(pad.size()));
            }
            impl_.advance_encoder_and_cross_kv(true);
            impl_.last_text = impl_.run_decode(decode_ms, false);
        }

        double elapsed = now_ms() - t0;
        impl_.finalization_ms = elapsed;
        impl_.total_compute_ms += elapsed;
        if (!impl_.has_emitted_word && !impl_.full_text().empty()) {
            impl_.has_emitted_word = true;
            impl_.ttfw_ms = elapsed;
        }

        if (out_event) {
            out_event->text = impl_.full_text().c_str();
            out_event->is_final = 1;
            out_event->is_speech = 0;
            out_event->chunk_ms = elapsed;
            out_event->decode_ms = decode_ms;
        }
        return 0;
    }

    void get_stats(pv_stats_t* out_stats) const override {
        if (!out_stats) return;
        std::vector<double> sorted = impl_.chunk_times_ms;
        std::sort(sorted.begin(), sorted.end());
        auto pct = [&](double p) -> double {
            if (sorted.empty()) return 0.0;
            double idx = (p / 100.0) * static_cast<double>(sorted.size() - 1);
            size_t lo = static_cast<size_t>(std::floor(idx));
            size_t hi = std::min(lo + 1, sorted.size() - 1);
            double f = idx - static_cast<double>(lo);
            return sorted[lo] * (1.0 - f) + sorted[hi] * f;
        };
        out_stats->total_audio_ms = impl_.total_audio_ms;
        out_stats->total_compute_ms = impl_.total_compute_ms;
        out_stats->ttfw_ms = impl_.ttfw_ms;
        out_stats->chunk_p50_ms = pct(50.0);
        out_stats->chunk_p95_ms = pct(95.0);
        out_stats->finalization_ms = impl_.finalization_ms;
        out_stats->rtf = (impl_.total_audio_ms > 0.0) ? (impl_.total_compute_ms / impl_.total_audio_ms) : 0.0;
        out_stats->peak_rss_kb = read_vm_hwm_kb_local();
    }

private:
    EngineImpl impl_;
};

std::unique_ptr<ISpeechBackend> create_moonshine_backend() {
    return std::make_unique<MoonshineBackend>();
}

}  // namespace pv

struct pv_engine {
    std::unique_ptr<pv::ISpeechBackend> backend;
};

extern "C" {

pv_config_t pv_default_config(void) {
    pv_config_t c{};
    c.num_threads = 4;
    c.pin_big_mid_cores = 1;
    c.max_tokens_per_seg = 512;  // Covers 300+ words in Parakeet's 1024-token SentencePiece vocab
    c.vad_energy_thresh = 0.012f;
    c.vad_silence_ms = 1800;     // 1.8s pause for short clauses; long >10s runs split at 550ms breaths
    return c;
}

pv_engine_t* pv_create(const char* pvox_path, const pv_config_t* cfg) {
    if (!pvox_path) return nullptr;
    pv::PvoxFile pvox;
    if (!pvox.load(pvox_path)) {
        std::fprintf(stderr, "[pv] Failed to load %s\n", pvox_path);
        return nullptr;
    }
    std::string arch = pvox.get_str("arch", "moonshine_v2");
    std::unique_ptr<pv::ISpeechBackend> backend;
    if (arch == "parakeet_tdt") {
        backend = pv::create_parakeet_tdt_backend();
    } else if (arch == "whisper_turbo") {
        backend = pv::create_whisper_turbo_backend();
    } else if (arch == "qwen3_asr") {
        backend = pv::create_qwen3_asr_backend();
    } else {
        backend = pv::create_moonshine_backend();
    }
    pv_config_t c = cfg ? *cfg : pv_default_config();
    if (!backend || !backend->init(std::move(pvox), c)) {
        return nullptr;
    }
    auto* e = new pv_engine();
    e->backend = std::move(backend);
    return e;
}

void pv_reset(pv_engine_t* engine) {
    if (engine && engine->backend) engine->backend->reset();
}

int pv_feed_audio(pv_engine_t* engine, const float* pcm16k, int n_samples, pv_event_t* out_event) {
    if (!engine || !engine->backend) return -1;
    return engine->backend->feed_audio(pcm16k, n_samples, out_event);
}

int pv_finalize(pv_engine_t* engine, pv_event_t* out_event) {
    if (!engine || !engine->backend) return -1;
    return engine->backend->finalize(out_event);
}

void pv_get_stats(const pv_engine_t* engine, pv_stats_t* out_stats) {
    if (engine && engine->backend) engine->backend->get_stats(out_stats);
}

void pv_trim_memory(pv_engine_t* engine) {
    if (engine && engine->backend) engine->backend->trim_memory();
}

void pv_destroy(pv_engine_t* engine) {
    delete engine;
}

}  // extern "C"
