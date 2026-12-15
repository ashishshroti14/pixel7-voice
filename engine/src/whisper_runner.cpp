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

inline double now_ms_w() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

long read_vm_hwm_kb_w() {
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

inline void linear_w(const TensorView& tv, const float* bias,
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

inline void gelu_exact_inplace(float* x, int n) {
    constexpr float kInvSqrt2 = 0.7071067811865475244f;
    for (int i = 0; i < n; ++i) {
        float v = x[i];
        x[i] = 0.5f * v * (1.0f + std::erff(v * kInvSqrt2));
    }
}

struct WhisperEncLayer {
    const float* sa_ln_w = nullptr;
    const float* sa_ln_b = nullptr;
    const TensorView* q_w = nullptr;
    const float* q_b = nullptr;
    const TensorView* k_w = nullptr;  // Whisper k_proj has no bias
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

struct WhisperDecLayer {
    const float* sa_ln_w = nullptr;
    const float* sa_ln_b = nullptr;
    const TensorView* sq_w = nullptr;
    const float* sq_b = nullptr;
    const TensorView* sk_w = nullptr;
    const TensorView* sv_w = nullptr;
    const float* sv_b = nullptr;
    const TensorView* so_w = nullptr;
    const float* so_b = nullptr;

    const float* ca_ln_w = nullptr;
    const float* ca_ln_b = nullptr;
    const TensorView* cq_w = nullptr;
    const float* cq_b = nullptr;
    const TensorView* ck_w = nullptr;
    const TensorView* cv_w = nullptr;
    const float* cv_b = nullptr;
    const TensorView* co_w = nullptr;
    const float* co_b = nullptr;

    const float* fn_ln_w = nullptr;
    const float* fn_ln_b = nullptr;
    const TensorView* fc1_w = nullptr;
    const float* fc1_b = nullptr;
    const TensorView* fc2_w = nullptr;
    const float* fc2_b = nullptr;
};

// Generic bare-metal NEON Whisper backend supporting Base (512/6/6/80), Small (768/12/12/80),
// Medium (1024/24/24/80), and Large-v3-Turbo (1280/32/4/128).
class WhisperTurboBackend final : public ISpeechBackend {
public:
    static constexpr int kMaxEncFrames = 1500;
    static constexpr int kMaxDecTokens = 256;
    static constexpr int kMaxSegSamples = 16000 * 28;  // 28s max segment

    bool init(PvoxFile&& loaded_pvox, const pv_config_t& c) override {
        cfg_ = c;
        pvox_ = std::move(loaded_pvox);
        pool_ = std::make_unique<ThreadPool>(cfg_.num_threads, cfg_.pin_big_mid_cores != 0);

        d_model_ = pvox_.get_int("d_model", 1280);
        d_ff_ = pvox_.get_int("ffn_dim", d_model_ * 4);
        n_heads_ = pvox_.get_int("encoder_heads", d_model_ / 64);
        head_dim_ = d_model_ / n_heads_;
        enc_layers_ = pvox_.get_int("encoder_layers", 32);
        dec_layers_ = pvox_.get_int("decoder_layers", 4);
        n_mels_ = pvox_.get_int("num_mel_bins", 128);

        eos_id_ = pvox_.get_int("eos_id", 50257);
        sot_id_ = pvox_.get_int("sot_id", 50258);
        lang_id_ = pvox_.get_int("en_id", 50259);
        transcribe_id_ = pvox_.get_int("transcribe_id", 50360);
        notimestamps_id_ = pvox_.get_int("notimestamps_id", 50364);
        romanize_devanagari_ = (pvox_.get_int("romanize", 0) != 0);

        enc_w_.resize(static_cast<size_t>(enc_layers_));
        dec_w_.resize(static_cast<size_t>(dec_layers_));
        self_k_.resize(static_cast<size_t>(dec_layers_));
        self_v_.resize(static_cast<size_t>(dec_layers_));
        cross_k_.resize(static_cast<size_t>(dec_layers_));
        cross_v_.resize(static_cast<size_t>(dec_layers_));

        try {
            mel_.init(pvox_.require("mel.filters").as_f32(), n_mels_);
            conv1_w_ = &pvox_.require("model.encoder.conv1.weight");
            conv1_b_ = pvox_.require("model.encoder.conv1.bias").as_f32();
            conv2_w_ = &pvox_.require("model.encoder.conv2.weight");
            conv2_b_ = pvox_.require("model.encoder.conv2.bias").as_f32();
            enc_pos_f16_ = pvox_.require("model.encoder.embed_positions.weight").as_f16();
            enc_ln_w_ = pvox_.require("model.encoder.layer_norm.weight").as_f32();
            enc_ln_b_ = pvox_.require("model.encoder.layer_norm.bias").as_f32();

            for (int l = 0; l < enc_layers_; ++l) {
                std::string p = "model.encoder.layers." + std::to_string(l) + ".";
                auto& w = enc_w_[static_cast<size_t>(l)];
                w.sa_ln_w = pvox_.require(p + "self_attn_layer_norm.weight").as_f32();
                w.sa_ln_b = pvox_.require(p + "self_attn_layer_norm.bias").as_f32();
                w.q_w = &pvox_.require(p + "self_attn.q_proj.weight");
                w.q_b = pvox_.require(p + "self_attn.q_proj.bias").as_f32();
                w.k_w = &pvox_.require(p + "self_attn.k_proj.weight");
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

            tok_emb_f16_ = pvox_.require("model.decoder.embed_tokens.weight").as_f16();
            dec_pos_f16_ = pvox_.require("model.decoder.embed_positions.weight").as_f16();
            dec_ln_w_ = pvox_.require("model.decoder.layer_norm.weight").as_f32();
            dec_ln_b_ = pvox_.require("model.decoder.layer_norm.bias").as_f32();
            proj_out_ = &pvox_.require("proj_out.weight");

            for (int l = 0; l < dec_layers_; ++l) {
                std::string p = "model.decoder.layers." + std::to_string(l) + ".";
                auto& w = dec_w_[static_cast<size_t>(l)];
                w.sa_ln_w = pvox_.require(p + "self_attn_layer_norm.weight").as_f32();
                w.sa_ln_b = pvox_.require(p + "self_attn_layer_norm.bias").as_f32();
                w.sq_w = &pvox_.require(p + "self_attn.q_proj.weight");
                w.sq_b = pvox_.require(p + "self_attn.q_proj.bias").as_f32();
                w.sk_w = &pvox_.require(p + "self_attn.k_proj.weight");
                w.sv_w = &pvox_.require(p + "self_attn.v_proj.weight");
                w.sv_b = pvox_.require(p + "self_attn.v_proj.bias").as_f32();
                w.so_w = &pvox_.require(p + "self_attn.out_proj.weight");
                w.so_b = pvox_.require(p + "self_attn.out_proj.bias").as_f32();

                w.ca_ln_w = pvox_.require(p + "encoder_attn_layer_norm.weight").as_f32();
                w.ca_ln_b = pvox_.require(p + "encoder_attn_layer_norm.bias").as_f32();
                w.cq_w = &pvox_.require(p + "encoder_attn.q_proj.weight");
                w.cq_b = pvox_.require(p + "encoder_attn.q_proj.bias").as_f32();
                w.ck_w = &pvox_.require(p + "encoder_attn.k_proj.weight");
                w.cv_w = &pvox_.require(p + "encoder_attn.v_proj.weight");
                w.cv_b = pvox_.require(p + "encoder_attn.v_proj.bias").as_f32();
                w.co_w = &pvox_.require(p + "encoder_attn.out_proj.weight");
                w.co_b = pvox_.require(p + "encoder_attn.out_proj.bias").as_f32();

                w.fn_ln_w = pvox_.require(p + "final_layer_norm.weight").as_f32();
                w.fn_ln_b = pvox_.require(p + "final_layer_norm.bias").as_f32();
                w.fc1_w = &pvox_.require(p + "fc1.weight");
                w.fc1_b = pvox_.require(p + "fc1.bias").as_f32();
                w.fc2_w = &pvox_.require(p + "fc2.weight");
                w.fc2_b = pvox_.require(p + "fc2.bias").as_f32();
            }
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "[pv-whisper] Missing weight: %s\n", ex.what());
            return false;
        }

        for (int l = 0; l < dec_layers_; ++l) {
            self_k_[static_cast<size_t>(l)].resize(static_cast<size_t>(n_heads_) * kMaxDecTokens * head_dim_);
            self_v_[static_cast<size_t>(l)].resize(static_cast<size_t>(n_heads_) * kMaxDecTokens * head_dim_);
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
        double t0 = now_ms_w();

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
                        ttfw_ms_ = total_audio_ms_ + (now_ms_w() - t0);
                    }
                }
                seg_pcm_.clear();
                last_text_.clear();
                samples_since_partial_ = 0;
                audio_cond_.mark_segment_committed();
                seg_final = 1;
            } else if (enc_layers_ <= 12 &&
                       ((last_text_.empty() && seg_pcm_.size() >= 19200) ||
                        (!last_text_.empty() && samples_since_partial_ >= 28800))) {
                // Fast Whisper Base/Small models can emit smooth live partial previews!
                last_text_ = transcribe_segment(seg_pcm_, decode_ms);
                samples_since_partial_ = 0;
                if (!has_emitted_word_ && !full_text().empty()) {
                    has_emitted_word_ = true;
                    ttfw_ms_ = total_audio_ms_ + (now_ms_w() - t0);
                }
            }
        }

        double elapsed = now_ms_w() - t0;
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
        double t0 = now_ms_w();
        double decode_ms = 0.0;

        if (seg_pcm_.size() >= 3200) {
            last_text_ = transcribe_segment(seg_pcm_, decode_ms);
            if (!has_emitted_word_ && !full_text().empty()) {
                has_emitted_word_ = true;
                ttfw_ms_ = total_audio_ms_ + (now_ms_w() - t0);
            }
        } else {
            last_text_.clear();
        }
        seg_pcm_.clear();

        double elapsed = now_ms_w() - t0;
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
        out_stats->peak_rss_kb = read_vm_hwm_kb_w();
    }

private:
    const std::string& full_text() {
        if (committed_prefix_.empty()) combined_text_ = last_text_;
        else if (last_text_.empty()) combined_text_ = committed_prefix_;
        else combined_text_ = committed_prefix_ + " " + last_text_;
        return combined_text_;
    }

    std::string transcribe_segment(const std::vector<float>& pcm, double& out_dec_ms) {
        if (pcm.empty()) return "";
        const int D = d_model_;
        const int F = d_ff_;
        const int H = n_heads_;
        const int HD = head_dim_;
        const int MELS = n_mels_;

        // For compact Whisper Base/Small models (enc_layers <= 12), use full 3000 frames?
        // Wait: Whisper Base positional embeddings are trained on 30s (3000 mel frames -> 1500 enc frames).
        // Let's test dynamic vs 3000 via pvox metadata "full_ctx" (default 1 for <=6 enc layers, 0 for large).
        int actual_mel = static_cast<int>(pcm.size()) / 160;
        int full_ctx = pvox_.get_int("full_ctx", 0);
        int target_mel = full_ctx
                             ? 3000
                             : std::min(3000, std::max(384, ((actual_mel + 160 + 31) / 32) * 32));
        std::vector<float> mel_cf;  // [MELS, target_mel]
        mel_.compute(pcm.data(), static_cast<int>(pcm.size()), target_mel, mel_cf);

        // 1. Conv1 (MELS -> D, k=3, s=1, pad=1) via batched Q8_0 GEMM (padded to /32)
        const int c1_k_raw = 3 * MELS;
        const int c1_k = ((c1_k_raw + 31) / 32) * 32;
        const int c1_nb = c1_k / kQuantBlock;
        std::vector<float> c1_sc(static_cast<size_t>(target_mel) * c1_nb);
        std::vector<int8_t> c1_qs(static_cast<size_t>(target_mel) * c1_k);
        pool_->parallel_for(target_mel, 8, [&](int t0, int t1) {
            std::vector<float> win(static_cast<size_t>(c1_k), 0.0f);
            for (int t = t0; t < t1; ++t) {
                for (int k = 0; k < 3; ++k) {
                    int tt = t + k - 1;
                    float* dst = win.data() + static_cast<size_t>(k) * MELS;
                    if (tt < 0 || tt >= target_mel) {
                        std::memset(dst, 0, sizeof(float) * MELS);
                    } else {
                        for (int m = 0; m < MELS; ++m) {
                            dst[m] = mel_cf[static_cast<size_t>(m) * target_mel + tt];
                        }
                    }
                }
                quantize_row_q8_0(win.data(), c1_k,
                                  c1_sc.data() + static_cast<size_t>(t) * c1_nb,
                                  c1_qs.data() + static_cast<size_t>(t) * c1_k);
            }
        });
        std::vector<float> h1(static_cast<size_t>(target_mel) * D);
        linear_w(*conv1_w_, conv1_b_, c1_sc.data(), c1_qs.data(), target_mel, h1.data(), pool_.get());
        gelu_exact_inplace(h1.data(), static_cast<int>(h1.size()));

        // 2. Conv2 (D -> D, k=3, s=2, pad=1) via batched Q8_0 GEMM -> [T_enc, D]
        const int T = target_mel / 2;
        const int c2_k = 3 * D;
        const int c2_nb = c2_k / kQuantBlock;
        std::vector<float> c2_sc(static_cast<size_t>(T) * c2_nb);
        std::vector<int8_t> c2_qs(static_cast<size_t>(T) * c2_k);
        pool_->parallel_for(T, 4, [&](int t0, int t1) {
            std::vector<float> win(static_cast<size_t>(c2_k));
            for (int t = t0; t < t1; ++t) {
                for (int k = 0; k < 3; ++k) {
                    int tt = t * 2 + k - 1;
                    float* dst = win.data() + static_cast<size_t>(k) * D;
                    if (tt < 0 || tt >= target_mel) {
                        std::memset(dst, 0, sizeof(float) * D);
                    } else {
                        std::memcpy(dst, h1.data() + static_cast<size_t>(tt) * D, sizeof(float) * D);
                    }
                }
                quantize_row_q8_0(win.data(), c2_k,
                                  c2_sc.data() + static_cast<size_t>(t) * c2_nb,
                                  c2_qs.data() + static_cast<size_t>(t) * c2_k);
            }
        });
        std::vector<float> x(static_cast<size_t>(T) * D);
        linear_w(*conv2_w_, conv2_b_, c2_sc.data(), c2_qs.data(), T, x.data(), pool_.get());
        gelu_exact_inplace(x.data(), static_cast<int>(x.size()));

        // Add sinusoidal positional embeddings [T, D]
        std::vector<float> pos_row(static_cast<size_t>(D));
        for (int t = 0; t < T; ++t) {
            f16_to_f32_vec(enc_pos_f16_ + static_cast<size_t>(t) * D, pos_row.data(), D);
            float* xt = x.data() + static_cast<size_t>(t) * D;
            for (int d = 0; d < D; ++d) xt[d] += pos_row[static_cast<size_t>(d)];
        }

        // 3. Encoder Transformer Layers
        const int nb_d = D / kQuantBlock;
        const int nb_f = F / kQuantBlock;
        std::vector<float> q_sc(static_cast<size_t>(T) * nb_f);
        std::vector<int8_t> q_qs(static_cast<size_t>(T) * F);
        std::vector<float> q_buf(static_cast<size_t>(T) * D);
        std::vector<float> k_buf(static_cast<size_t>(T) * D);
        std::vector<float> v_buf(static_cast<size_t>(T) * D);
        std::vector<uint16_t> kh_f16(static_cast<size_t>(H) * T * HD);
        std::vector<uint16_t> vh_f16(static_cast<size_t>(H) * T * HD);
        std::vector<float> attn_out(static_cast<size_t>(T) * D);
        std::vector<float> proj_out_buf(static_cast<size_t>(T) * D);
        std::vector<float> ffn_buf(static_cast<size_t>(T) * F);
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));

        for (int l = 0; l < enc_layers_; ++l) {
            const auto& w = enc_w_[static_cast<size_t>(l)];
            pool_->parallel_for(T, 4, [&](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    layernorm_quantize_q8_0(x.data() + static_cast<size_t>(t) * D,
                                            w.sa_ln_w, w.sa_ln_b, 1e-5f, D,
                                            q_sc.data() + static_cast<size_t>(t) * nb_d,
                                            q_qs.data() + static_cast<size_t>(t) * D);
                }
            });
            linear_w(*w.q_w, w.q_b, q_sc.data(), q_qs.data(), T, q_buf.data(), pool_.get());
            linear_w(*w.k_w, nullptr, q_sc.data(), q_qs.data(), T, k_buf.data(), pool_.get());
            linear_w(*w.v_w, w.v_b, q_sc.data(), q_qs.data(), T, v_buf.data(), pool_.get());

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
                std::vector<float> scores(static_cast<size_t>(T));
                for (int t = t0; t < t1; ++t) {
                    for (int h = 0; h < H; ++h) {
                        const float* qh = q_buf.data() + (static_cast<size_t>(t) * H + h) * HD;
                        const uint16_t* kh = kh_f16.data() + static_cast<size_t>(h) * T * HD;
                        const uint16_t* vh = vh_f16.data() + static_cast<size_t>(h) * T * HD;
                        float* oh = attn_out.data() + (static_cast<size_t>(t) * H + h) * HD;
                        sdpa_decode_fp16(qh, kh, vh, T, HD, attn_scale, oh, scores.data());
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
            linear_w(*w.o_w, w.o_b, q_sc.data(), q_qs.data(), T, proj_out_buf.data(), pool_.get());
            for (size_t i = 0; i < x.size(); ++i) x[i] += proj_out_buf[i];

            pool_->parallel_for(T, 4, [&](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    layernorm_quantize_q8_0(x.data() + static_cast<size_t>(t) * D,
                                            w.fn_ln_w, w.fn_ln_b, 1e-5f, D,
                                            q_sc.data() + static_cast<size_t>(t) * nb_d,
                                            q_qs.data() + static_cast<size_t>(t) * D);
                }
            });
            linear_w(*w.fc1_w, w.fc1_b, q_sc.data(), q_qs.data(), T, ffn_buf.data(), pool_.get());
            pool_->parallel_for(T, 4, [&](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    float* row = ffn_buf.data() + static_cast<size_t>(t) * F;
                    gelu_exact_inplace(row, F);
                    quantize_row_q8_0(row, F,
                                      q_sc.data() + static_cast<size_t>(t) * nb_f,
                                      q_qs.data() + static_cast<size_t>(t) * F);
                }
            });
            linear_w(*w.fc2_w, w.fc2_b, q_sc.data(), q_qs.data(), T, proj_out_buf.data(), pool_.get());
            for (size_t i = 0; i < x.size(); ++i) x[i] += proj_out_buf[i];
        }

        // Final encoder LayerNorm + cross-KV projections for all decoder layers
        pool_->parallel_for(T, 4, [&](int t0, int t1) {
            for (int t = t0; t < t1; ++t) {
                layernorm_quantize_q8_0(x.data() + static_cast<size_t>(t) * D,
                                        enc_ln_w_, enc_ln_b_, 1e-5f, D,
                                        q_sc.data() + static_cast<size_t>(t) * nb_d,
                                        q_qs.data() + static_cast<size_t>(t) * D);
            }
        });

        for (int dl = 0; dl < dec_layers_; ++dl) {
            auto idx = static_cast<size_t>(dl);
            cross_k_[idx].resize(static_cast<size_t>(H) * T * HD);
            cross_v_[idx].resize(static_cast<size_t>(H) * T * HD);
            linear_w(*dec_w_[idx].ck_w, nullptr, q_sc.data(), q_qs.data(), T, k_buf.data(), pool_.get());
            linear_w(*dec_w_[idx].cv_w, dec_w_[idx].cv_b, q_sc.data(), q_qs.data(), T, v_buf.data(), pool_.get());
            for (int h = 0; h < H; ++h) {
                for (int t = 0; t < T; ++t) {
                    size_t src = (static_cast<size_t>(t) * H + h) * HD;
                    size_t dst = (static_cast<size_t>(h) * T + t) * HD;
                    f32_to_f16_vec(k_buf.data() + src, cross_k_[idx].data() + dst, HD);
                    f32_to_f16_vec(v_buf.data() + src, cross_v_[idx].data() + dst, HD);
                }
            }
        }

        // 4. Autoregressive Whisper Decoder
        double t_dec0 = now_ms_w();
        const int prompt[4] = {sot_id_, lang_id_, transcribe_id_, notimestamps_id_};
        std::vector<int> generated;
        generated.reserve(128);

        std::vector<float> h(static_cast<size_t>(D)), dq(static_cast<size_t>(D)),
            dk(static_cast<size_t>(D)), dv(static_cast<size_t>(D)),
            da(static_cast<size_t>(D)), dp(static_cast<size_t>(D)), df(static_cast<size_t>(F));
        std::vector<float> asc(static_cast<size_t>(nb_f));
        std::vector<int8_t> aqs(static_cast<size_t>(F));
        std::vector<float> s_scores(kMaxDecTokens);
        std::vector<float> c_scores(static_cast<size_t>(H) * T);

        int max_gen = std::min(cfg_.max_tokens_per_seg, kMaxDecTokens - 6);
        int cur_tok = prompt[0];
        for (int step = 0; step < 4 + max_gen; ++step) {
            if (step < 4) cur_tok = prompt[step];
            f16_to_f32_vec(tok_emb_f16_ + static_cast<size_t>(cur_tok) * D, h.data(), D);
            f16_to_f32_vec(dec_pos_f16_ + static_cast<size_t>(step) * D, dp.data(), D);
            for (int d = 0; d < D; ++d) h[static_cast<size_t>(d)] += dp[static_cast<size_t>(d)];

            for (int l = 0; l < dec_layers_; ++l) {
                auto li = static_cast<size_t>(l);
                const auto& w = dec_w_[li];
                // Self-attention
                layernorm_quantize_q8_0(h.data(), w.sa_ln_w, w.sa_ln_b, 1e-5f, D, asc.data(), aqs.data());
                linear_w(*w.sq_w, w.sq_b, asc.data(), aqs.data(), 1, dq.data(), pool_.get());
                linear_w(*w.sk_w, nullptr, asc.data(), aqs.data(), 1, dk.data(), pool_.get());
                linear_w(*w.sv_w, w.sv_b, asc.data(), aqs.data(), 1, dv.data(), pool_.get());

                for (int hd = 0; hd < H; ++hd) {
                    size_t base = static_cast<size_t>(hd) * kMaxDecTokens * HD;
                    size_t slot = base + static_cast<size_t>(step) * HD;
                    f32_to_f16_vec(dk.data() + hd * HD, self_k_[li].data() + slot, HD);
                    f32_to_f16_vec(dv.data() + hd * HD, self_v_[li].data() + slot, HD);
                    sdpa_decode_fp16(dq.data() + hd * HD,
                                     self_k_[li].data() + base,
                                     self_v_[li].data() + base,
                                     step + 1, HD, attn_scale,
                                     da.data() + hd * HD, s_scores.data());
                }
                quantize_row_q8_0(da.data(), D, asc.data(), aqs.data());
                linear_w(*w.so_w, w.so_b, asc.data(), aqs.data(), 1, dp.data(), pool_.get());
                for (int d = 0; d < D; ++d) h[static_cast<size_t>(d)] += dp[static_cast<size_t>(d)];

                // Cross-attention
                layernorm_quantize_q8_0(h.data(), w.ca_ln_w, w.ca_ln_b, 1e-5f, D, asc.data(), aqs.data());
                linear_w(*w.cq_w, w.cq_b, asc.data(), aqs.data(), 1, dq.data(), pool_.get());
                pool_->parallel_for(H, 2, [&](int h0, int h1) {
                    for (int hd = h0; hd < h1; ++hd) {
                        size_t base = static_cast<size_t>(hd) * T * HD;
                        sdpa_decode_fp16(dq.data() + hd * HD,
                                         cross_k_[li].data() + base,
                                         cross_v_[li].data() + base,
                                         T, HD, attn_scale,
                                         da.data() + hd * HD,
                                         c_scores.data() + static_cast<size_t>(hd) * T);
                    }
                });
                quantize_row_q8_0(da.data(), D, asc.data(), aqs.data());
                linear_w(*w.co_w, w.co_b, asc.data(), aqs.data(), 1, dp.data(), pool_.get());
                for (int d = 0; d < D; ++d) h[static_cast<size_t>(d)] += dp[static_cast<size_t>(d)];

                // FFN
                layernorm_quantize_q8_0(h.data(), w.fn_ln_w, w.fn_ln_b, 1e-5f, D, asc.data(), aqs.data());
                linear_w(*w.fc1_w, w.fc1_b, asc.data(), aqs.data(), 1, df.data(), pool_.get());
                gelu_exact_inplace(df.data(), F);
                quantize_row_q8_0(df.data(), F, asc.data(), aqs.data());
                linear_w(*w.fc2_w, w.fc2_b, asc.data(), aqs.data(), 1, dp.data(), pool_.get());
                for (int d = 0; d < D; ++d) h[static_cast<size_t>(d)] += dp[static_cast<size_t>(d)];
            }

            if (step < 3) continue;

            layernorm_quantize_q8_0(h.data(), dec_ln_w_, dec_ln_b_, 1e-5f, D, asc.data(), aqs.data());
            int best_id = eos_id_;
            if (generated.empty()) {
                std::vector<float> logits(static_cast<size_t>(proj_out_->shape[0]));
                linear_w(*proj_out_, nullptr, asc.data(), aqs.data(), 1, logits.data(), pool_.get());
                logits[220] = -1e30f;
                logits[eos_id_] = -1e30f;
                float best_v = -1e30f;
                for (int i = 0; i <= eos_id_; ++i) {
                    if (logits[static_cast<size_t>(i)] > best_v) {
                        best_v = logits[static_cast<size_t>(i)];
                        best_id = i;
                    }
                }
            } else {
                QuantActQ8 xf{asc.data(), aqs.data()};
                best_id = (proj_out_->dtype == TensorDType::Q4_0_PACKED4)
                              ? gemv_argmax_q4_0(proj_out_->as_q4_matrix(nullptr), xf, pool_.get())
                              : gemv_argmax_q8_0(proj_out_->as_q8_matrix(nullptr), xf, pool_.get());
            }

            if (best_id >= eos_id_) break;
            generated.push_back(best_id);
            cur_tok = best_id;

            // Generalized 1..40-gram loop guard (catches full-sentence Whisper repeats on short audio_ctx)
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
                        // If a full-sentence repeat started with a space-prefixed copy of token 0,
                        // trim the orphan trailing token right after sentence-ending punctuation.
                        if (n >= 4 && generated.size() >= 2) {
                            const auto& prev_piece = pvox_.vocab()[static_cast<size_t>(generated[generated.size() - 2])];
                            if (!prev_piece.empty()) {
                                char last_c = prev_piece.back();
                                if (last_c == '.' || last_c == '?' || last_c == '!') {
                                    generated.pop_back();
                                }
                            }
                        }
                        loop = true;
                        break;
                    }
                }
            }
            if (loop) break;
        }
        out_dec_ms = now_ms_w() - t_dec0;

        std::string out;
        const auto& vocab = pvox_.vocab();
        for (int id : generated) {
            if (id >= 0 && static_cast<size_t>(id) < vocab.size()) {
                out += vocab[static_cast<size_t>(id)];
            }
        }
        if (romanize_devanagari_) {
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

    int d_model_ = 1280, d_ff_ = 5120, n_heads_ = 20, head_dim_ = 64;
    int enc_layers_ = 32, dec_layers_ = 4, n_mels_ = 128;
    int eos_id_ = 50257, sot_id_ = 50258, lang_id_ = 50259, transcribe_id_ = 50360, notimestamps_id_ = 50364;
    bool romanize_devanagari_ = false;

    const TensorView* conv1_w_ = nullptr;
    const float* conv1_b_ = nullptr;
    const TensorView* conv2_w_ = nullptr;
    const float* conv2_b_ = nullptr;
    const uint16_t* enc_pos_f16_ = nullptr;
    const float* enc_ln_w_ = nullptr;
    const float* enc_ln_b_ = nullptr;
    std::vector<WhisperEncLayer> enc_w_;

    const uint16_t* tok_emb_f16_ = nullptr;
    const uint16_t* dec_pos_f16_ = nullptr;
    const float* dec_ln_w_ = nullptr;
    const float* dec_ln_b_ = nullptr;
    const TensorView* proj_out_ = nullptr;
    std::vector<WhisperDecLayer> dec_w_;

    std::vector<std::vector<uint16_t>> self_k_;
    std::vector<std::vector<uint16_t>> self_v_;
    std::vector<std::vector<uint16_t>> cross_k_;
    std::vector<std::vector<uint16_t>> cross_v_;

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

std::unique_ptr<ISpeechBackend> create_whisper_turbo_backend() {
    return std::make_unique<WhisperTurboBackend>();
}

}  // namespace pv
