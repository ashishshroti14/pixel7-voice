#pragma once

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace pv {

// Shared live-microphone audio conditioning + 480 ms pre-roll ring buffer + adaptive VAD.
// Eliminates clipped opening syllables ("Can"/"Model"/"Latency"), handheld mic DC/handling rumble,
// and mid-sentence breath fragmentation across all PixelVoice engines (Moonshine, Parakeet, Whisper).
class AudioConditioner {
public:
    static constexpr int kSampleRate = 16000;
    static constexpr int kPreRollSamples = 7680;  // 480 ms pre-roll at 16 kHz

    void reset() {
        hpf_x1_ = 0.0f;
        hpf_y1_ = 0.0f;
        noise_floor_rms_ = 0.008f;
        noise_floor_init_ = false;
        agc_gain_ = 1.0f;
        speech_active_ = false;
        speech_chunks_ = 0;
        silence_samples_ = 0;
        preroll_ring_.assign(kPreRollSamples, 0.0f);
        preroll_pos_ = 0;
        preroll_filled_ = 0;
    }

    struct ChunkOutcome {
        bool is_speech = false;
        bool speech_just_started = false;
        bool vad_pause_commit = false;
        float rms = 0.0f;
        int silence_ms = 0;
    };

    // Conditions raw PCM16k into `out_pcm` (HPF + gentle speech-only AGC + pre-roll prepend on onset).
    // When `speech_active` is false and chunk is still silent, stores chunk in pre-roll ring and leaves `out_pcm` empty.
    ChunkOutcome process(const float* pcm16k,
                         int n_samples,
                         float base_vad_thresh,
                         int vad_silence_ms,
                         std::vector<float>& out_pcm) {
        out_pcm.clear();
        ChunkOutcome res{};
        if (!pcm16k || n_samples <= 0) return res;

        // 1. 1st-order ~80 Hz high-pass filter (removes DC offset & phone handling rumble)
        tmp_.resize(static_cast<size_t>(n_samples));
        double sq = 0.0;
        float x1 = hpf_x1_;
        float y1 = hpf_y1_;
        constexpr float kAlpha = 0.969f;
        for (int i = 0; i < n_samples; ++i) {
            float x0 = pcm16k[i];
            float y0 = x0 - x1 + kAlpha * y1;
            x1 = x0;
            y1 = y0;
            tmp_[i] = y0;
            sq += static_cast<double>(y0) * y0;
        }
        hpf_x1_ = x1;
        hpf_y1_ = y1;

        float rms = static_cast<float>(std::sqrt(sq / n_samples));
        res.rms = rms;

        // 2. Time-invariant adaptive ambient noise-floor tracking:
        //    - Freezes upward adaptation while speech_active_ is true so continuous talking NEVER
        //      drives eff_thresh up and truncates softer words.
        //    - Adapts smoothly downward anytime rms dips, and slowly upward during non-speech
        //      periods so steady fan/AC/AGC ambient hum converges without locking is_speech=true.
        const float dt_ms = (static_cast<float>(n_samples) * 1000.0f) / static_cast<float>(kSampleRate);
        if (!noise_floor_init_) {
            noise_floor_rms_ = std::min(rms, 0.030f);
            noise_floor_init_ = true;
        } else if (rms < noise_floor_rms_) {
            const float a = 1.0f - std::exp(-dt_ms / 220.0f);
            noise_floor_rms_ = (1.0f - a) * noise_floor_rms_ + a * rms;
        } else if (!speech_active_) {
            const float tau_ms = (rms < noise_floor_rms_ * 2.0f) ? 1400.0f : 3500.0f;
            const float a = 1.0f - std::exp(-dt_ms / tau_ms);
            noise_floor_rms_ = (1.0f - a) * noise_floor_rms_ + a * std::min(rms, 0.090f);
        } else if (silence_samples_ >= (kSampleRate / 2)) {
            // Only after >=500ms of non-speech inside an active segment, allow gentle tracking
            const float a = 1.0f - std::exp(-dt_ms / 2500.0f);
            noise_floor_rms_ = (1.0f - a) * noise_floor_rms_ + a * std::min(rms, 0.090f);
        }
        const float eff_thresh = std::max(base_vad_thresh,
                                          std::min(0.095f, noise_floor_rms_ * 2.15f));
        res.is_speech = (rms >= eff_thresh);

        // 3. Smooth peak-safe speech gain envelope (zero 80ms click steps, soft tanh ceiling)
        float target_gain = 1.0f;
        if (res.is_speech && rms > 1e-4f && rms < 0.070f) {
            target_gain = std::min(2.4f, 0.075f / rms);
        }
        const float prev_gain = agc_gain_;
        const float agc_alpha = 1.0f - std::exp(-dt_ms / (target_gain > prev_gain ? 180.0f : 60.0f));
        agc_gain_ = prev_gain + agc_alpha * (target_gain - prev_gain);
        if (std::fabs(agc_gain_ - 1.0f) > 0.02f || std::fabs(prev_gain - 1.0f) > 0.02f) {
            const float inv_n = 1.0f / static_cast<float>(n_samples);
            for (int i = 0; i < n_samples; ++i) {
                float g = prev_gain + (agc_gain_ - prev_gain) * (static_cast<float>(i) * inv_n);
                float v = tmp_[i] * g;
                tmp_[i] = (std::fabs(v) > 0.85f) ? std::tanh(v) : v;
            }
        }

        if (!speech_active_) {
            if (!res.is_speech) {
                // Keep rolling 480 ms pre-roll buffer while waiting for speech onset
                push_preroll(tmp_.data(), n_samples);
                silence_samples_ += n_samples;
                return res;
            }
            // Speech just started! Prepend full buffered pre-roll (up to 480 ms) before current chunk
            // so weak opening consonants ("C-", "M-", "La-") are NEVER clipped!
            speech_active_ = true;
            res.speech_just_started = true;
            speech_chunks_ = 1;
            silence_samples_ = 0;

            out_pcm.reserve(static_cast<size_t>(preroll_filled_ + n_samples));
            drain_preroll(out_pcm);
            out_pcm.insert(out_pcm.end(), tmp_.begin(), tmp_.end());
            return res;
        }

        // Speech segment is active
        out_pcm.assign(tmp_.begin(), tmp_.end());
        if (res.is_speech) {
            speech_chunks_++;
            silence_samples_ = 0;
            res.silence_ms = 0;
        } else {
            silence_samples_ += n_samples;
            res.silence_ms = (silence_samples_ * 1000) / kSampleRate;
            const int sil_need = (vad_silence_ms > 0 ? vad_silence_ms : 1100) * (kSampleRate / 1000);
            if (silence_samples_ >= sil_need) {
                res.vad_pause_commit = true;
            }
        }
        return res;
    }

    void mark_segment_committed() {
        speech_active_ = false;
        speech_chunks_ = 0;
        silence_samples_ = 0;
        preroll_pos_ = 0;
        preroll_filled_ = 0;
    }

    bool speech_active() const { return speech_active_; }

private:
    void push_preroll(const float* data, int n) {
        for (int i = 0; i < n; ++i) {
            preroll_ring_[preroll_pos_] = data[i];
            preroll_pos_ = (preroll_pos_ + 1) % kPreRollSamples;
            if (preroll_filled_ < kPreRollSamples) preroll_filled_++;
        }
    }

    void drain_preroll(std::vector<float>& dst) {
        if (preroll_filled_ <= 0) return;
        int start = (preroll_pos_ - preroll_filled_ + kPreRollSamples) % kPreRollSamples;
        int first = std::min(preroll_filled_, kPreRollSamples - start);
        dst.insert(dst.end(), preroll_ring_.begin() + start, preroll_ring_.begin() + start + first);
        if (first < preroll_filled_) {
            int rem = preroll_filled_ - first;
            dst.insert(dst.end(), preroll_ring_.begin(), preroll_ring_.begin() + rem);
        }
        preroll_pos_ = 0;
        preroll_filled_ = 0;
    }

    float hpf_x1_ = 0.0f;
    float hpf_y1_ = 0.0f;
    float noise_floor_rms_ = 0.008f;
    bool noise_floor_init_ = false;
    float agc_gain_ = 1.0f;
    bool speech_active_ = false;
    int speech_chunks_ = 0;
    int silence_samples_ = 0;
    std::vector<float> preroll_ring_;
    int preroll_pos_ = 0;
    int preroll_filled_ = 0;
    std::vector<float> tmp_;
};

}  // namespace pv
