#include "backend_iface.h"

#include "audio_preproc.h"
#include "devanagari_romanizer.h"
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

inline double now_ms_q() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

long read_vm_hwm_kb_q() {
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

inline void linear_q(const TensorView& tv, const float* bias,
                     float* x_scales, int8_t* x_qs,
                     int M, float* y, ThreadPool* pool) {
    if (tv.dtype == TensorDType::Q4_0_PACKED4) {
        auto W = tv.as_q4_matrix(bias);
        if (M == 1) gemv_q4_0(W, QuantActQ8{x_scales, x_qs}, y, pool);
        else gemm_q4_0(W, x_scales, x_qs, M, y, pool);
    } else {
        auto W = tv.as_q8_matrix(bias);
        if (M == 1) gemv_q8_0(W, QuantActQ8{x_scales, x_qs}, y, pool);
        else gemm_q8_0(W, x_scales, x_qs, M, y, pool);
    }
}

inline void gelu_inplace_q(float* x, int n) {
    constexpr float kInvSqrt2 = 0.7071067811865475244f;
    for (int i = 0; i < n; ++i) {
        float v = x[i];
        x[i] = 0.5f * v * (1.0f + std::erff(v * kInvSqrt2));
    }
}

inline void rmsnorm_inplace_q(float* x, const float* w, float eps, int n) {
    float ss = 0.0f;
    for (int i = 0; i < n; ++i) ss += x[i] * x[i];
    float inv = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
    for (int i = 0; i < n; ++i) x[i] = x[i] * inv * w[i];
}

inline void rmsnorm_quantize_q8_q(const float* x, const float* w, float eps, int n,
                                  float* out_scales, int8_t* out_qs) {
    alignas(64) float tmp[4096];
    float ss = 0.0f;
    for (int i = 0; i < n; ++i) ss += x[i] * x[i];
    float inv = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
    for (int i = 0; i < n; ++i) tmp[i] = x[i] * inv * w[i];
    quantize_row_q8_0(tmp, n, out_scales, out_qs);
}

// Fast exact single-row dequantization from Q4_0_PACKED4 tied embed_tokens [vocab, 1024]
inline void dequant_q4_row(const PackedQ4Matrix& W, int row, float* out) {
    const int nb = W.cols / kQuantBlock;
    const int tile = row >> 2;
    const int lane = row & 3;
    for (int b = 0; b < nb; ++b) {
        size_t sc_idx = (static_cast<size_t>(tile) * nb + b) * 4 + lane;
        float sc = 0.0f;
        f16_to_f32_vec(W.scales + sc_idx, &sc, 1);
        const uint8_t* p = W.qs + sc_idx * 16;
        float* dst = out + b * 32;
        for (int j = 0; j < 16; ++j) {
            uint8_t byte = p[j];
            dst[j] = static_cast<float>(static_cast<int>(byte & 0x0F) - 8) * sc;
            dst[j + 16] = static_cast<float>(static_cast<int>(byte >> 4) - 8) * sc;
        }
    }
}

// Half-split RoPE matching Qwen3 apply_rotary_pos_emb (rotate_half)
inline void apply_rope_half_q(float* vec, int head_dim, int pos, float rope_theta) {
    const int half = head_dim / 2;
    for (int i = 0; i < half; ++i) {
        float inv_freq = std::pow(rope_theta, -2.0f * static_cast<float>(i) / static_cast<float>(head_dim));
        float ang = static_cast<float>(pos) * inv_freq;
        float c = std::cos(ang);
        float s = std::sin(ang);
        float x0 = vec[i];
        float x1 = vec[i + half];
        vec[i] = x0 * c - x1 * s;
        vec[i + half] = x1 * c + x0 * s;
    }
}

struct QwenAudioLayer {
    const float* sa_ln_w = nullptr;
    const float* sa_ln_b = nullptr;
    const TensorView* q_w = nullptr;
    const float* q_b = nullptr;
    const TensorView* k_w = nullptr;
    const float* k_b = nullptr;
    const TensorView* v_w = nullptr;
    const float* v_b = nullptr;
    const TensorView* o_w = nullptr;
    const float* o_b = nullptr;
    const float* fn_ln_w = nullptr;
    const float* fn_ln_b = nullptr;
    const TensorView* fc1_w = nullptr;
    const float* fc1_b = nullptr;
    const TensorView* fc2_w = nullptr;
    const float* fc2_b = nullptr;
};

struct QwenTextLayer {
    const float* in_ln_w = nullptr;
    const TensorView* q_w = nullptr;
    const TensorView* k_w = nullptr;
    const TensorView* v_w = nullptr;
    const TensorView* o_w = nullptr;
    const float* q_norm_w = nullptr;
    const float* k_norm_w = nullptr;
    const float* post_ln_w = nullptr;
    const TensorView* gate_w = nullptr;
    const TensorView* up_w = nullptr;
    const TensorView* down_w = nullptr;
};

class Qwen3AsrBackend final : public ISpeechBackend {
public:
    static constexpr int kMaxSeq = 512;
    static constexpr int kMaxSegSamples = 16000 * 24;

    bool init(PvoxFile&& loaded_pvox, const pv_config_t& c) override {
        cfg_ = c;
        pvox_ = std::move(loaded_pvox);
        pool_ = std::make_unique<ThreadPool>(cfg_.num_threads, cfg_.pin_big_mid_cores != 0);

        a_dim_ = pvox_.get_int("audio_d_model", 896);
        a_layers_ = pvox_.get_int("audio_layers", 18);
        a_heads_ = pvox_.get_int("audio_heads", 14);
        a_hdim_ = a_dim_ / a_heads_;
        a_ffn_ = pvox_.get_int("audio_ffn", 3584);
        a_ds_ = pvox_.get_int("audio_ds_hidden", 480);
        a_n_win_ = pvox_.get_int("audio_n_window", 50);
        a_n_win_infer_ = pvox_.get_int("audio_n_window_infer", 800);
        a_mels_ = pvox_.get_int("audio_mels", 128);

        t_dim_ = pvox_.get_int("text_hidden", 1024);
        t_ffn_ = pvox_.get_int("text_ffn", 3072);
        t_layers_ = pvox_.get_int("text_layers", 28);
        t_heads_ = pvox_.get_int("text_heads", 16);
        t_kv_heads_ = pvox_.get_int("text_kv_heads", 8);
        t_hdim_ = pvox_.get_int("text_head_dim", 128);
        t_rope_theta_ = static_cast<float>(pvox_.get_int("text_rope_theta", 1000000));
        eos_id_ = pvox_.get_int("eos_id", 151645);
        asr_text_id_ = pvox_.get_int("asr_text_id", 151704);
        romanize_ = (pvox_.get_int("romanize", 1) != 0);

        a_w_.resize(static_cast<size_t>(a_layers_));
        t_w_.resize(static_cast<size_t>(t_layers_));
        kv_k_.resize(static_cast<size_t>(t_layers_));
        kv_v_.resize(static_cast<size_t>(t_layers_));

        try {
            mel_.init(pvox_.require("mel.filters").as_f32(), a_mels_);

            const std::string ap = "thinker.audio_tower.";
            conv1_w_ = pvox_.require(ap + "conv2d1.weight").as_f32();
            conv1_b_ = pvox_.require(ap + "conv2d1.bias").as_f32();
            conv2_w_ = &pvox_.require(ap + "conv2d2.weight");
            conv2_b_ = pvox_.require(ap + "conv2d2.bias").as_f32();
            conv3_w_ = &pvox_.require(ap + "conv2d3.weight");
            conv3_b_ = pvox_.require(ap + "conv2d3.bias").as_f32();
            conv_out_w_ = &pvox_.require(ap + "conv_out.weight");

            for (int l = 0; l < a_layers_; ++l) {
                std::string p = ap + "layers." + std::to_string(l) + ".";
                auto& w = a_w_[static_cast<size_t>(l)];
                w.sa_ln_w = pvox_.require(p + "self_attn_layer_norm.weight").as_f32();
                w.sa_ln_b = pvox_.require(p + "self_attn_layer_norm.bias").as_f32();
                w.q_w = &pvox_.require(p + "self_attn.q_proj.weight");
                w.q_b = pvox_.require(p + "self_attn.q_proj.bias").as_f32();
                w.k_w = &pvox_.require(p + "self_attn.k_proj.weight");
                w.k_b = pvox_.require(p + "self_attn.k_proj.bias").as_f32();
                w.v_w = &pvox_.require(p + "self_attn.v_proj.weight");
                w.v_b = pvox_.require(p + "self_attn.v_proj.bias").as_f32();
                w.o_w = &pvox_.require(p + "self_attn.out_proj.weight");
                w.o_b = pvox_.require(p + "self_attn.out_proj.bias").as_f32();
                w.fn_ln_w = pvox_.require(p + "final_layer_norm.weight").as_f32();
                w.fn_ln_b = pvox_.require(p + "final_layer_norm.bias").as_f32();
                w.fc1_w = &pvox_.require(p + "fc1.weight");
                w.fc1_b = pvox_.require(p + "fc1.bias").as_f32();
                w.fc2_w = &pvox_.require(p + "fc2.weight");
                w.fc2_b = pvox_.require(p + "fc2.bias").as_f32();
            }

            ln_post_w_ = pvox_.require(ap + "ln_post.weight").as_f32();
            ln_post_b_ = pvox_.require(ap + "ln_post.bias").as_f32();
            proj1_w_ = &pvox_.require(ap + "proj1.weight");
            proj1_b_ = pvox_.require(ap + "proj1.bias").as_f32();
            proj2_w_ = &pvox_.require(ap + "proj2.weight");
            proj2_b_ = pvox_.require(ap + "proj2.bias").as_f32();

            const std::string tp = "thinker.model.";
            embed_q4_ = &pvox_.require(tp + "embed_tokens.weight");
            text_norm_w_ = pvox_.require(tp + "norm.weight").as_f32();

            for (int l = 0; l < t_layers_; ++l) {
                std::string p = tp + "layers." + std::to_string(l) + ".";
                auto& w = t_w_[static_cast<size_t>(l)];
                w.in_ln_w = pvox_.require(p + "input_layernorm.weight").as_f32();
                w.q_w = &pvox_.require(p + "self_attn.q_proj.weight");
                w.k_w = &pvox_.require(p + "self_attn.k_proj.weight");
                w.v_w = &pvox_.require(p + "self_attn.v_proj.weight");
                w.o_w = &pvox_.require(p + "self_attn.o_proj.weight");
                w.q_norm_w = pvox_.require(p + "self_attn.q_norm.weight").as_f32();
                w.k_norm_w = pvox_.require(p + "self_attn.k_norm.weight").as_f32();
                w.post_ln_w = pvox_.require(p + "post_attention_layernorm.weight").as_f32();
                w.gate_w = &pvox_.require(p + "mlp.gate_proj.weight");
                w.up_w = &pvox_.require(p + "mlp.up_proj.weight");
                w.down_w = &pvox_.require(p + "mlp.down_proj.weight");
            }
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "[pv-qwen3-asr] Missing weight: %s\n", ex.what());
            return false;
        }

        // Precompute SinusoidsPositionEmbedding [64, a_dim_] matching Qwen3ASRAudioEncoder
        sin_pos_.resize(static_cast<size_t>(64) * a_dim_);
        const int half = a_dim_ / 2;
        const float log_inc = std::log(10000.0f) / static_cast<float>(half - 1);
        for (int pos = 0; pos < 64; ++pos) {
            float* row = sin_pos_.data() + static_cast<size_t>(pos) * a_dim_;
            for (int i = 0; i < half; ++i) {
                float ang = static_cast<float>(pos) * std::exp(-log_inc * static_cast<float>(i));
                row[i] = std::sin(ang);
                row[i + half] = std::cos(ang);
            }
        }

        for (int l = 0; l < t_layers_; ++l) {
            kv_k_[static_cast<size_t>(l)].resize(static_cast<size_t>(t_kv_heads_) * kMaxSeq * t_hdim_);
            kv_v_[static_cast<size_t>(l)].resize(static_cast<size_t>(t_kv_heads_) * kMaxSeq * t_hdim_);
        }
        reset();
        return true;
    }

    void reset() override {
        audio_cond_.reset();
        seg_pcm_.clear();
        committed_prefix_.clear();
        last_text_.clear();
        combined_text_.clear();
        samples_since_partial_ = 0;
        has_emitted_word_ = false;
        total_audio_ms_ = 0.0;
        total_compute_ms_ = 0.0;
        ttfw_ms_ = 0.0;
        finalization_ms_ = 0.0;
        chunk_times_ms_.clear();
    }

    int feed_audio(const float* pcm16k, int n_samples, pv_event_t* out_event) override {
        if (!pcm16k || n_samples <= 0) return -1;
        double t0 = now_ms_q();

        auto cond = audio_cond_.process(pcm16k, n_samples, cfg_.vad_energy_thresh,
                                        cfg_.vad_silence_ms, cond_pcm_);
        total_audio_ms_ += static_cast<double>(n_samples) / 16.0;

        double decode_ms = 0.0;
        int seg_final = 0;

        if (!cond_pcm_.empty()) {
            seg_pcm_.insert(seg_pcm_.end(), cond_pcm_.begin(), cond_pcm_.end());
            samples_since_partial_ += static_cast<int>(cond_pcm_.size());

            bool max_len = (static_cast<int>(seg_pcm_.size()) >= kMaxSegSamples);
            if ((cond.vad_pause_commit && seg_pcm_.size() >= 8000) || max_len) {
                std::string seg = transcribe_segment(seg_pcm_, decode_ms);
                if (!seg.empty()) {
                    if (!committed_prefix_.empty()) committed_prefix_ += " ";
                    committed_prefix_ += seg;
                    if (!has_emitted_word_) {
                        has_emitted_word_ = true;
                        ttfw_ms_ = total_audio_ms_ + (now_ms_q() - t0);
                    }
                }
                seg_pcm_.clear();
                last_text_.clear();
                samples_since_partial_ = 0;
                audio_cond_.mark_segment_committed();
                seg_final = 1;
            } else if ((last_text_.empty() && seg_pcm_.size() >= 25600) ||
                       (!last_text_.empty() && samples_since_partial_ >= 40000)) {
                last_text_ = transcribe_segment(seg_pcm_, decode_ms);
                samples_since_partial_ = 0;
                if (!has_emitted_word_ && !full_text().empty()) {
                    has_emitted_word_ = true;
                    ttfw_ms_ = total_audio_ms_ + (now_ms_q() - t0);
                }
            }
        }

        double elapsed = now_ms_q() - t0;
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
        double t0 = now_ms_q();
        double decode_ms = 0.0;

        if (seg_pcm_.size() >= 3200) {
            last_text_ = transcribe_segment(seg_pcm_, decode_ms);
            if (!has_emitted_word_ && !full_text().empty()) {
                has_emitted_word_ = true;
                ttfw_ms_ = total_audio_ms_ + (now_ms_q() - t0);
            }
        } else {
            last_text_.clear();
        }
        seg_pcm_.clear();

        double elapsed = now_ms_q() - t0;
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
        out_stats->peak_rss_kb = read_vm_hwm_kb_q();
    }

private:
    const std::string& full_text() {
        if (committed_prefix_.empty()) combined_text_ = last_text_;
        else if (last_text_.empty()) combined_text_ = committed_prefix_;
        else combined_text_ = committed_prefix_ + " " + last_text_;
        return combined_text_;
    }

    // Batched 2D Conv (3x3, stride=2, pad=1, C -> C) via im2col + Q8_0 NEON GEMM
    void run_conv2d_s2_q8(const float* in_hwc, int H, int W, int C,
                          const TensorView& weight, const float* bias,
                          std::vector<float>& out_hwc, int& outH, int& outW) {
        outH = (H - 1) / 2 + 1;
        outW = (W - 1) / 2 + 1;
        const int M = outH * outW;
        const int K = 9 * C;
        const int nb = K / kQuantBlock;

        std::vector<float> sc(static_cast<size_t>(M) * nb);
        std::vector<int8_t> qs(static_cast<size_t>(M) * K);

        pool_->parallel_for(M, 8, [&](int m0, int m1) {
            std::vector<float> col(static_cast<size_t>(K));
            for (int m = m0; m < m1; ++m) {
                int oh = m / outW;
                int ow = m % outW;
                int idx = 0;
                for (int kh = 0; kh < 3; ++kh) {
                    int ih = oh * 2 + kh - 1;
                    for (int kw = 0; kw < 3; ++kw) {
                        int iw = ow * 2 + kw - 1;
                        float* dst = col.data() + static_cast<size_t>(idx) * C;
                        if (ih < 0 || ih >= H || iw < 0 || iw >= W) {
                            std::memset(dst, 0, sizeof(float) * C);
                        } else {
                            std::memcpy(dst, in_hwc + (static_cast<size_t>(ih) * W + iw) * C, sizeof(float) * C);
                        }
                        ++idx;
                    }
                }
                quantize_row_q8_0(col.data(), K,
                                  sc.data() + static_cast<size_t>(m) * nb,
                                  qs.data() + static_cast<size_t>(m) * K);
            }
        });

        out_hwc.resize(static_cast<size_t>(M) * C);
        linear_q(weight, bias, sc.data(), qs.data(), M, out_hwc.data(), pool_.get());
        gelu_inplace_q(out_hwc.data(), static_cast<int>(out_hwc.size()));
    }

    // Encode PCM -> [T_total, 1024] audio embeddings
    void encode_audio(const std::vector<float>& pcm, std::vector<float>& out_embeds, int& out_T) {
        const int L = std::min(3000, std::max(16, static_cast<int>(pcm.size()) / 160));
        std::vector<float> mel_cf;  // [128, L]
        mel_.compute(pcm.data(), static_cast<int>(pcm.size()), L, mel_cf);

        const int chunk_w = a_n_win_ * 2;  // 100
        const int C = a_ds_;               // 480
        const int D = a_dim_;              // 896

        std::vector<float> enc_x;
        int total_T = 0;

        for (int start = 0; start < L; start += chunk_w) {
            int cw = std::min(chunk_w, L - start);
            // conv2d1: [1, 128, cw] -> [H1=64, W1, C=480] (spatial-first [H1*W1, C])
            int H1 = (a_mels_ - 1) / 2 + 1;
            int W1 = (cw - 1) / 2 + 1;
            std::vector<float> c1(static_cast<size_t>(H1) * W1 * C);
            pool_->parallel_for(H1 * W1, 16, [&](int p0, int p1) {
                float patch[9];
                for (int p = p0; p < p1; ++p) {
                    int oh = p / W1;
                    int ow = p % W1;
                    int kidx = 0;
                    for (int kh = 0; kh < 3; ++kh) {
                        int ih = oh * 2 + kh - 1;
                        for (int kw = 0; kw < 3; ++kw) {
                            int iw = ow * 2 + kw - 1;
                            patch[kidx++] = (ih >= 0 && ih < a_mels_ && iw >= 0 && iw < cw)
                                                ? mel_cf[static_cast<size_t>(ih) * L + (start + iw)]
                                                : 0.0f;
                        }
                    }
                    float* dst = c1.data() + static_cast<size_t>(p) * C;
                    for (int oc = 0; oc < C; ++oc) {
                        const float* wk = conv1_w_ + static_cast<size_t>(oc) * 9;
                        float acc = conv1_b_[oc];
                        for (int j = 0; j < 9; ++j) acc += wk[j] * patch[j];
                        dst[oc] = acc;
                    }
                }
            });
            gelu_inplace_q(c1.data(), static_cast<int>(c1.size()));

            int H2 = 0, W2 = 0, H3 = 0, W3 = 0;
            std::vector<float> c2, c3;
            run_conv2d_s2_q8(c1.data(), H1, W1, C, *conv2_w_, conv2_b_, c2, H2, W2);
            run_conv2d_s2_q8(c2.data(), H2, W2, C, *conv3_w_, conv3_b_, c3, H3, W3);

            // Permute [H3, W3, C] -> [W3, C, H3] -> [W3, C*H3=7680] matching PyTorch permute(0,3,1,2)
            const int K_out = C * H3;
            const int nb_out = K_out / kQuantBlock;
            std::vector<float> co_sc(static_cast<size_t>(W3) * nb_out);
            std::vector<int8_t> co_qs(static_cast<size_t>(W3) * K_out);
            std::vector<float> row_tmp(static_cast<size_t>(K_out));
            for (int t = 0; t < W3; ++t) {
                for (int c = 0; c < C; ++c) {
                    for (int f = 0; f < H3; ++f) {
                        row_tmp[static_cast<size_t>(c) * H3 + f] =
                            c3[(static_cast<size_t>(f) * W3 + t) * C + c];
                    }
                }
                quantize_row_q8_0(row_tmp.data(), K_out,
                                  co_sc.data() + static_cast<size_t>(t) * nb_out,
                                  co_qs.data() + static_cast<size_t>(t) * K_out);
            }
            std::vector<float> chunk_emb(static_cast<size_t>(W3) * D);
            linear_q(*conv_out_w_, nullptr, co_sc.data(), co_qs.data(), W3, chunk_emb.data(), pool_.get());

            // Add SinusoidsPositionEmbedding[0..W3-1] per chunk
            for (int t = 0; t < W3; ++t) {
                float* dst = chunk_emb.data() + static_cast<size_t>(t) * D;
                const float* pos = sin_pos_.data() + static_cast<size_t>(t) * D;
                for (int d = 0; d < D; ++d) dst[d] += pos[d];
            }
            enc_x.insert(enc_x.end(), chunk_emb.begin(), chunk_emb.end());
            total_T += W3;
        }

        // 18 Audio Encoder Transformer Layers (windowed bidirectional attention, window = 13 * 8 = 104)
        const int T = total_T;
        const int F = a_ffn_;
        const int H = a_heads_;
        const int HD = a_hdim_;
        const int nb_d = D / kQuantBlock;
        const int nb_f = F / kQuantBlock;
        const int win_after = 13 * std::max(1, a_n_win_infer_ / (a_n_win_ * 2));
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));

        std::vector<float> q_sc(static_cast<size_t>(T) * nb_f);
        std::vector<int8_t> q_qs(static_cast<size_t>(T) * F);
        std::vector<float> q_buf(static_cast<size_t>(T) * D);
        std::vector<float> k_buf(static_cast<size_t>(T) * D);
        std::vector<float> v_buf(static_cast<size_t>(T) * D);
        std::vector<uint16_t> kh_f16(static_cast<size_t>(H) * T * HD);
        std::vector<uint16_t> vh_f16(static_cast<size_t>(H) * T * HD);
        std::vector<float> attn_out(static_cast<size_t>(T) * D);
        std::vector<float> proj_buf(static_cast<size_t>(T) * D);
        std::vector<float> ffn_buf(static_cast<size_t>(T) * F);

        for (int l = 0; l < a_layers_; ++l) {
            const auto& w = a_w_[static_cast<size_t>(l)];
            pool_->parallel_for(T, 4, [&](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    layernorm_quantize_q8_0(enc_x.data() + static_cast<size_t>(t) * D,
                                            w.sa_ln_w, w.sa_ln_b, 1e-5f, D,
                                            q_sc.data() + static_cast<size_t>(t) * nb_d,
                                            q_qs.data() + static_cast<size_t>(t) * D);
                }
            });
            linear_q(*w.q_w, w.q_b, q_sc.data(), q_qs.data(), T, q_buf.data(), pool_.get());
            linear_q(*w.k_w, w.k_b, q_sc.data(), q_qs.data(), T, k_buf.data(), pool_.get());
            linear_q(*w.v_w, w.v_b, q_sc.data(), q_qs.data(), T, v_buf.data(), pool_.get());

            pool_->parallel_for(H, 2, [&](int h0, int h1) {
                for (int h = h0; h < h1; ++h) {
                    for (int t = 0; t < T; ++t) {
                        size_t src = (static_cast<size_t>(t) * H + h) * HD;
                        size_t dst = (static_cast<size_t>(h) * T + t) * HD;
                        f32_to_f16_vec(k_buf.data() + src, kh_f16.data() + dst, HD);
                        f32_to_f16_vec(v_buf.data() + src, vh_f16.data() + dst, HD);
                    }
                }
            });

            pool_->parallel_for(T, 2, [&](int t0, int t1) {
                std::vector<float> scores(static_cast<size_t>(win_after));
                for (int t = t0; t < t1; ++t) {
                    int w_start = (t / win_after) * win_after;
                    int w_len = std::min(win_after, T - w_start);
                    for (int h = 0; h < H; ++h) {
                        const float* qh = q_buf.data() + (static_cast<size_t>(t) * H + h) * HD;
                        const uint16_t* kh = kh_f16.data() + (static_cast<size_t>(h) * T + w_start) * HD;
                        const uint16_t* vh = vh_f16.data() + (static_cast<size_t>(h) * T + w_start) * HD;
                        float* oh = attn_out.data() + (static_cast<size_t>(t) * H + h) * HD;
                        sdpa_decode_fp16(qh, kh, vh, w_len, HD, attn_scale, oh, scores.data());
                    }
                }
            });

            pool_->parallel_for(T, 4, [&](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    quantize_row_q8_0(attn_out.data() + static_cast<size_t>(t) * D, D,
                                      q_sc.data() + static_cast<size_t>(t) * nb_d,
                                      q_qs.data() + static_cast<size_t>(t) * D);
                }
            });
            linear_q(*w.o_w, w.o_b, q_sc.data(), q_qs.data(), T, proj_buf.data(), pool_.get());
            for (size_t i = 0; i < enc_x.size(); ++i) enc_x[i] += proj_buf[i];

            pool_->parallel_for(T, 4, [&](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    layernorm_quantize_q8_0(enc_x.data() + static_cast<size_t>(t) * D,
                                            w.fn_ln_w, w.fn_ln_b, 1e-5f, D,
                                            q_sc.data() + static_cast<size_t>(t) * nb_d,
                                            q_qs.data() + static_cast<size_t>(t) * D);
                }
            });
            linear_q(*w.fc1_w, w.fc1_b, q_sc.data(), q_qs.data(), T, ffn_buf.data(), pool_.get());
            pool_->parallel_for(T, 4, [&](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    float* row = ffn_buf.data() + static_cast<size_t>(t) * F;
                    gelu_inplace_q(row, F);
                    quantize_row_q8_0(row, F,
                                      q_sc.data() + static_cast<size_t>(t) * nb_f,
                                      q_qs.data() + static_cast<size_t>(t) * F);
                }
            });
            linear_q(*w.fc2_w, w.fc2_b, q_sc.data(), q_qs.data(), T, proj_buf.data(), pool_.get());
            for (size_t i = 0; i < enc_x.size(); ++i) enc_x[i] += proj_buf[i];
        }

        // ln_post -> proj1 -> GELU -> proj2 -> [T, t_dim_=1024]
        pool_->parallel_for(T, 4, [&](int t0, int t1) {
            for (int t = t0; t < t1; ++t) {
                layernorm_quantize_q8_0(enc_x.data() + static_cast<size_t>(t) * D,
                                        ln_post_w_, ln_post_b_, 1e-5f, D,
                                        q_sc.data() + static_cast<size_t>(t) * nb_d,
                                        q_qs.data() + static_cast<size_t>(t) * D);
            }
        });
        linear_q(*proj1_w_, proj1_b_, q_sc.data(), q_qs.data(), T, proj_buf.data(), pool_.get());
        pool_->parallel_for(T, 4, [&](int t0, int t1) {
            for (int t = t0; t < t1; ++t) {
                float* row = proj_buf.data() + static_cast<size_t>(t) * D;
                gelu_inplace_q(row, D);
                quantize_row_q8_0(row, D,
                                  q_sc.data() + static_cast<size_t>(t) * nb_d,
                                  q_qs.data() + static_cast<size_t>(t) * D);
            }
        });
        out_embeds.resize(static_cast<size_t>(T) * t_dim_);
        linear_q(*proj2_w_, proj2_b_, q_sc.data(), q_qs.data(), T, out_embeds.data(), pool_.get());
        out_T = T;
    }

    std::string transcribe_segment(const std::vector<float>& pcm, double& out_dec_ms) {
        if (pcm.empty()) return "";

        // 1. Audio Encoder
        std::vector<float> audio_embeds;
        int T_aud = 0;
        encode_audio(pcm, audio_embeds, T_aud);
        if (T_aud <= 0) return "";

        // 2. Build Qwen3 prompt embeddings:
        //    <|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|>[AUDIO]<|audio_end|><|im_end|>\n<|im_start|>assistant\n
        static constexpr int kPrefix[9] = {151644, 8948, 198, 151645, 198, 151644, 872, 198, 151669};
        static constexpr int kSuffix[6] = {151670, 151645, 198, 151644, 77091, 198};

        const int S = 9 + T_aud + 6;
        if (S >= kMaxSeq - 8) return "";

        auto emb_mat = embed_q4_->as_q4_matrix(nullptr);
        const int D = t_dim_;      // 1024
        const int F = t_ffn_;      // 3072
        const int H = t_heads_;    // 16
        const int KVH = t_kv_heads_; // 8
        const int HD = t_hdim_;    // 128
        const int Q_DIM = H * HD;  // 2048
        const int KV_DIM = KVH * HD; // 1024
        const int nb_d = D / kQuantBlock;
        const int nb_q = Q_DIM / kQuantBlock;
        const int nb_f = F / kQuantBlock;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));

        std::vector<float> x(static_cast<size_t>(S) * D);
        for (int i = 0; i < 9; ++i) dequant_q4_row(emb_mat, kPrefix[i], x.data() + static_cast<size_t>(i) * D);
        std::memcpy(x.data() + static_cast<size_t>(9) * D, audio_embeds.data(),
                    static_cast<size_t>(T_aud) * D * sizeof(float));
        for (int i = 0; i < 6; ++i) {
            dequant_q4_row(emb_mat, kSuffix[i], x.data() + static_cast<size_t>(9 + T_aud + i) * D);
        }

        // 3. Batched Qwen3-0.6B Prefill over all S tokens
        double t_dec0 = now_ms_q();
        std::vector<float> q_sc(static_cast<size_t>(S) * nb_f);
        std::vector<int8_t> q_qs(static_cast<size_t>(S) * F);
        std::vector<float> q_buf(static_cast<size_t>(S) * Q_DIM);
        std::vector<float> k_buf(static_cast<size_t>(S) * KV_DIM);
        std::vector<float> v_buf(static_cast<size_t>(S) * KV_DIM);
        std::vector<float> attn_out(static_cast<size_t>(S) * Q_DIM);
        std::vector<float> o_buf(static_cast<size_t>(S) * D);
        std::vector<float> gate_buf(static_cast<size_t>(S) * F);
        std::vector<float> up_buf(static_cast<size_t>(S) * F);

        for (int l = 0; l < t_layers_; ++l) {
            auto li = static_cast<size_t>(l);
            const auto& w = t_w_[li];

            pool_->parallel_for(S, 4, [&](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    rmsnorm_quantize_q8_q(x.data() + static_cast<size_t>(t) * D, w.in_ln_w, 1e-6f, D,
                                          q_sc.data() + static_cast<size_t>(t) * nb_d,
                                          q_qs.data() + static_cast<size_t>(t) * D);
                }
            });
            linear_q(*w.q_w, nullptr, q_sc.data(), q_qs.data(), S, q_buf.data(), pool_.get());
            linear_q(*w.k_w, nullptr, q_sc.data(), q_qs.data(), S, k_buf.data(), pool_.get());
            linear_q(*w.v_w, nullptr, q_sc.data(), q_qs.data(), S, v_buf.data(), pool_.get());

            // q_norm, k_norm, RoPE, and populate KV cache
            pool_->parallel_for(S, 4, [&](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    for (int h = 0; h < H; ++h) {
                        float* qh = q_buf.data() + (static_cast<size_t>(t) * H + h) * HD;
                        rmsnorm_inplace_q(qh, w.q_norm_w, 1e-6f, HD);
                        apply_rope_half_q(qh, HD, t, t_rope_theta_);
                    }
                    for (int h = 0; h < KVH; ++h) {
                        float* kh = k_buf.data() + (static_cast<size_t>(t) * KVH + h) * HD;
                        rmsnorm_inplace_q(kh, w.k_norm_w, 1e-6f, HD);
                        apply_rope_half_q(kh, HD, t, t_rope_theta_);
                        size_t slot = (static_cast<size_t>(h) * kMaxSeq + t) * HD;
                        f32_to_f16_vec(kh, kv_k_[li].data() + slot, HD);
                        f32_to_f16_vec(v_buf.data() + (static_cast<size_t>(t) * KVH + h) * HD,
                                       kv_v_[li].data() + slot, HD);
                    }
                }
            });

            // Causal GQA SDPA (q_h -> kv_h = q_h / (H / KVH))
            const int gqa_rep = H / KVH;
            pool_->parallel_for(S, 2, [&](int t0, int t1) {
                std::vector<float> scores(static_cast<size_t>(S));
                for (int t = t0; t < t1; ++t) {
                    for (int h = 0; h < H; ++h) {
                        int kvh = h / gqa_rep;
                        const float* qh = q_buf.data() + (static_cast<size_t>(t) * H + h) * HD;
                        const uint16_t* kh = kv_k_[li].data() + static_cast<size_t>(kvh) * kMaxSeq * HD;
                        const uint16_t* vh = kv_v_[li].data() + static_cast<size_t>(kvh) * kMaxSeq * HD;
                        float* oh = attn_out.data() + (static_cast<size_t>(t) * H + h) * HD;
                        sdpa_decode_fp16(qh, kh, vh, t + 1, HD, attn_scale, oh, scores.data());
                    }
                }
            });

            pool_->parallel_for(S, 4, [&](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    quantize_row_q8_0(attn_out.data() + static_cast<size_t>(t) * Q_DIM, Q_DIM,
                                      q_sc.data() + static_cast<size_t>(t) * nb_q,
                                      q_qs.data() + static_cast<size_t>(t) * Q_DIM);
                }
            });
            linear_q(*w.o_w, nullptr, q_sc.data(), q_qs.data(), S, o_buf.data(), pool_.get());
            for (size_t i = 0; i < x.size(); ++i) x[i] += o_buf[i];

            // SwiGLU MLP
            pool_->parallel_for(S, 4, [&](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    rmsnorm_quantize_q8_q(x.data() + static_cast<size_t>(t) * D, w.post_ln_w, 1e-6f, D,
                                          q_sc.data() + static_cast<size_t>(t) * nb_d,
                                          q_qs.data() + static_cast<size_t>(t) * D);
                }
            });
            linear_q(*w.gate_w, nullptr, q_sc.data(), q_qs.data(), S, gate_buf.data(), pool_.get());
            linear_q(*w.up_w, nullptr, q_sc.data(), q_qs.data(), S, up_buf.data(), pool_.get());
            pool_->parallel_for(S, 4, [&](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    float* g = gate_buf.data() + static_cast<size_t>(t) * F;
                    const float* u = up_buf.data() + static_cast<size_t>(t) * F;
                    for (int i = 0; i < F; ++i) {
                        float gv = g[i];
                        g[i] = (gv / (1.0f + std::exp(-gv))) * u[i];
                    }
                    quantize_row_q8_0(g, F,
                                      q_sc.data() + static_cast<size_t>(t) * nb_f,
                                      q_qs.data() + static_cast<size_t>(t) * F);
                }
            });
            linear_q(*w.down_w, nullptr, q_sc.data(), q_qs.data(), S, o_buf.data(), pool_.get());
            for (size_t i = 0; i < x.size(); ++i) x[i] += o_buf[i];
        }

        // 4. Autoregressive Decode
        std::vector<float> h(static_cast<size_t>(D));
        std::memcpy(h.data(), x.data() + static_cast<size_t>(S - 1) * D, sizeof(float) * D);

        std::vector<float> dq(static_cast<size_t>(Q_DIM)), dk(static_cast<size_t>(KV_DIM)),
            dv(static_cast<size_t>(KV_DIM)), da(static_cast<size_t>(Q_DIM)),
            do_v(static_cast<size_t>(D)), dg(static_cast<size_t>(F)), du(static_cast<size_t>(F));
        std::vector<float> asc(static_cast<size_t>(nb_f));
        std::vector<int8_t> aqs(static_cast<size_t>(F));
        std::vector<float> scores(kMaxSeq);

        std::vector<int> generated;
        generated.reserve(128);
        int max_gen = std::min(cfg_.max_tokens_per_seg, kMaxSeq - S - 2);
        const int gqa_rep = H / KVH;

        for (int step = 0; step < max_gen; ++step) {
            rmsnorm_quantize_q8_q(h.data(), text_norm_w_, 1e-6f, D, asc.data(), aqs.data());
            int next_tok = gemv_argmax_q4_0(emb_mat, QuantActQ8{asc.data(), aqs.data()}, pool_.get());
            if (next_tok == eos_id_ || next_tok == 151643 || next_tok < 0) break;

            generated.push_back(next_tok);

            // 1..40-gram loop guard
            size_t nt = generated.size();
            bool loop = false;
            for (size_t n = 1; n <= 40; ++n) {
                size_t need = (n <= 2) ? (n * 3) : (n * 2);
                if (nt >= need) {
                    bool match = true;
                    for (size_t k = 0; k < need - n; ++k) {
                        if (generated[nt - 1 - k] != generated[nt - 1 - k - n]) {
                            match = false;
                            break;
                        }
                    }
                    if (match) {
                        generated.resize(nt - (need - n));
                        loop = true;
                        break;
                    }
                }
            }
            if (loop) break;

            // Step next token through 28 Qwen3 layers
            int pos = S + step;
            dequant_q4_row(emb_mat, next_tok, h.data());
            for (int l = 0; l < t_layers_; ++l) {
                auto li = static_cast<size_t>(l);
                const auto& w = t_w_[li];

                rmsnorm_quantize_q8_q(h.data(), w.in_ln_w, 1e-6f, D, asc.data(), aqs.data());
                linear_q(*w.q_w, nullptr, asc.data(), aqs.data(), 1, dq.data(), pool_.get());
                linear_q(*w.k_w, nullptr, asc.data(), aqs.data(), 1, dk.data(), pool_.get());
                linear_q(*w.v_w, nullptr, asc.data(), aqs.data(), 1, dv.data(), pool_.get());

                for (int hd = 0; hd < KVH; ++hd) {
                    float* kh = dk.data() + hd * HD;
                    rmsnorm_inplace_q(kh, w.k_norm_w, 1e-6f, HD);
                    apply_rope_half_q(kh, HD, pos, t_rope_theta_);
                    size_t slot = (static_cast<size_t>(hd) * kMaxSeq + pos) * HD;
                    f32_to_f16_vec(kh, kv_k_[li].data() + slot, HD);
                    f32_to_f16_vec(dv.data() + hd * HD, kv_v_[li].data() + slot, HD);
                }

                for (int hd = 0; hd < H; ++hd) {
                    float* qh = dq.data() + hd * HD;
                    rmsnorm_inplace_q(qh, w.q_norm_w, 1e-6f, HD);
                    apply_rope_half_q(qh, HD, pos, t_rope_theta_);
                    int kvh = hd / gqa_rep;
                    const uint16_t* kbase = kv_k_[li].data() + static_cast<size_t>(kvh) * kMaxSeq * HD;
                    const uint16_t* vbase = kv_v_[li].data() + static_cast<size_t>(kvh) * kMaxSeq * HD;
                    sdpa_decode_fp16(qh, kbase, vbase, pos + 1, HD, attn_scale, da.data() + hd * HD, scores.data());
                }

                quantize_row_q8_0(da.data(), Q_DIM, asc.data(), aqs.data());
                linear_q(*w.o_w, nullptr, asc.data(), aqs.data(), 1, do_v.data(), pool_.get());
                for (int d = 0; d < D; ++d) h[static_cast<size_t>(d)] += do_v[static_cast<size_t>(d)];

                rmsnorm_quantize_q8_q(h.data(), w.post_ln_w, 1e-6f, D, asc.data(), aqs.data());
                linear_q(*w.gate_w, nullptr, asc.data(), aqs.data(), 1, dg.data(), pool_.get());
                linear_q(*w.up_w, nullptr, asc.data(), aqs.data(), 1, du.data(), pool_.get());
                for (int i = 0; i < F; ++i) {
                    float gv = dg[static_cast<size_t>(i)];
                    dg[static_cast<size_t>(i)] = (gv / (1.0f + std::exp(-gv))) * du[static_cast<size_t>(i)];
                }
                quantize_row_q8_0(dg.data(), F, asc.data(), aqs.data());
                linear_q(*w.down_w, nullptr, asc.data(), aqs.data(), 1, do_v.data(), pool_.get());
                for (int d = 0; d < D; ++d) h[static_cast<size_t>(d)] += do_v[static_cast<size_t>(d)];
            }
        }
        out_dec_ms = now_ms_q() - t_dec0;

        // Strip Qwen3-ASR header tokens up to and including <asr_text> (151704)
        size_t start_idx = 0;
        for (size_t i = 0; i < generated.size(); ++i) {
            if (generated[i] == asr_text_id_) {
                start_idx = i + 1;
                break;
            }
        }

        std::string out;
        const auto& vocab = pvox_.vocab();
        for (size_t i = start_idx; i < generated.size(); ++i) {
            int id = generated[i];
            if (id >= 0 && static_cast<size_t>(id) < vocab.size()) {
                out += vocab[static_cast<size_t>(id)];
            }
        }

        if (romanize_) {
            out = romanizer::to_roman_hinglish(out);
        }

        size_t s = 0;
        while (s < out.size() && (out[s] == ' ' || out[s] == '\t' || out[s] == '\n')) ++s;
        size_t e = out.size();
        while (e > s && (out[e - 1] == ' ' || out[e - 1] == '\t' || out[e - 1] == '\n')) --e;
        return out.substr(s, e - s);
    }

    pv_config_t cfg_{};
    PvoxFile pvox_;
    std::unique_ptr<ThreadPool> pool_;
    mel::WhisperMelExtractor mel_;
    AudioConditioner audio_cond_;

    int a_dim_ = 896, a_layers_ = 18, a_heads_ = 14, a_hdim_ = 64, a_ffn_ = 3584;
    int a_ds_ = 480, a_n_win_ = 50, a_n_win_infer_ = 800, a_mels_ = 128;
    int t_dim_ = 1024, t_ffn_ = 3072, t_layers_ = 28, t_heads_ = 16, t_kv_heads_ = 8, t_hdim_ = 128;
    float t_rope_theta_ = 1000000.0f;
    int eos_id_ = 151645, asr_text_id_ = 151704;
    bool romanize_ = true;

    const float* conv1_w_ = nullptr;
    const float* conv1_b_ = nullptr;
    const TensorView* conv2_w_ = nullptr;
    const float* conv2_b_ = nullptr;
    const TensorView* conv3_w_ = nullptr;
    const float* conv3_b_ = nullptr;
    const TensorView* conv_out_w_ = nullptr;
    std::vector<float> sin_pos_;
    std::vector<QwenAudioLayer> a_w_;
    const float* ln_post_w_ = nullptr;
    const float* ln_post_b_ = nullptr;
    const TensorView* proj1_w_ = nullptr;
    const float* proj1_b_ = nullptr;
    const TensorView* proj2_w_ = nullptr;
    const float* proj2_b_ = nullptr;

    const TensorView* embed_q4_ = nullptr;
    const float* text_norm_w_ = nullptr;
    std::vector<QwenTextLayer> t_w_;
    std::vector<std::vector<uint16_t>> kv_k_;
    std::vector<std::vector<uint16_t>> kv_v_;

    std::vector<float> cond_pcm_;
    std::vector<float> seg_pcm_;
    std::string committed_prefix_;
    std::string last_text_;
    std::string combined_text_;
    int samples_since_partial_ = 0;
    bool has_emitted_word_ = false;
    double total_audio_ms_ = 0.0;
    double total_compute_ms_ = 0.0;
    double ttfw_ms_ = 0.0;
    double finalization_ms_ = 0.0;
    std::vector<double> chunk_times_ms_;
};

}  // namespace

std::unique_ptr<ISpeechBackend> create_qwen3_asr_backend() {
    return std::make_unique<Qwen3AsrBackend>();
}

}  // namespace pv
