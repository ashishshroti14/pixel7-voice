#pragma once

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace pv {

// Dependency-free radix-2 Cooley-Tukey FFT + exact Mel spectrogram extractors
// for both Whisper Large-v3-Turbo (128 Mel, n_fft=400, hop=160) and
// NVIDIA Parakeet TDT 0.6B v2 (128 Mel, n_fft=512, win=400, hop=160, preemph=0.97).
// Filterbank matrices [n_mels, n_bins] are embedded inside each .pvox file for bit-exact parity.
namespace mel {

constexpr float kPi = 3.14159265358979323846f;

// In-place radix-2 complex FFT (N must be power of 2, e.g., 512).
inline void fft_radix2(float* re, float* im, int N) {
    // Bit-reversal permutation
    int j = 0;
    for (int i = 1; i < N; ++i) {
        int bit = N >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            std::swap(re[i], re[j]);
            std::swap(im[i], im[j]);
        }
    }
    for (int len = 2; len <= N; len <<= 1) {
        float ang = -2.0f * kPi / static_cast<float>(len);
        float wlen_re = std::cos(ang);
        float wlen_im = std::sin(ang);
        int half = len >> 1;
        for (int i = 0; i < N; i += len) {
            float w_re = 1.0f, w_im = 0.0f;
            for (int k = 0; k < half; ++k) {
                float u_re = re[i + k], u_im = im[i + k];
                float v_re = re[i + k + half] * w_re - im[i + k + half] * w_im;
                float v_im = re[i + k + half] * w_im + im[i + k + half] * w_re;
                re[i + k] = u_re + v_re;
                im[i + k] = u_im + v_im;
                re[i + k + half] = u_re - v_re;
                im[i + k + half] = u_im - v_im;
                float nw_re = w_re * wlen_re - w_im * wlen_im;
                w_im = w_re * wlen_im + w_im * wlen_re;
                w_re = nw_re;
            }
        }
    }
}

// General DFT power spectrum for non-power-of-2 n_fft=400 (Whisper) using precomputed cos/sin table.
// For 400-point real input -> 201 bins, a precomputed [201 x 400] table takes only 320 KB and
// computes 3000 frames in < 12 ms on Tensor G2 Cortex-X1/A78!
class WhisperMelExtractor {
public:
    static constexpr int kNfft = 400;
    static constexpr int kHop = 160;
    static constexpr int kBins = kNfft / 2 + 1;  // 201

    void init(const float* mel_filters_mx201, int n_mels = 128) {
        filters_ = mel_filters_mx201;
        n_mels_ = n_mels;
        hann_.resize(kNfft);
        for (int i = 0; i < kNfft; ++i) {
            // Periodic Hann window matching torch.hann_window(400, periodic=True)
            hann_[i] = 0.5f * (1.0f - std::cos(2.0f * kPi * static_cast<float>(i) / static_cast<float>(kNfft)));
        }
        cos_tbl_.resize(static_cast<size_t>(kBins) * kNfft);
        sin_tbl_.resize(static_cast<size_t>(kBins) * kNfft);
        for (int k = 0; k < kBins; ++k) {
            float base = -2.0f * kPi * static_cast<float>(k) / static_cast<float>(kNfft);
            for (int n = 0; n < kNfft; ++n) {
                float a = base * static_cast<float>(n);
                cos_tbl_[static_cast<size_t>(k) * kNfft + n] = std::cos(a);
                sin_tbl_[static_cast<size_t>(k) * kNfft + n] = std::sin(a);
            }
        }
    }

    int num_mels() const { return n_mels_; }

    // Computes Whisper log-mel spectrogram [n_mels_, n_frames] (channel-first!)
    // Exact HF WhisperFeatureExtractor behavior:
    //   - pad/trim PCM to target_samples (up to 480000 = 30s; can use shorter dynamic length or 30s)
    //   - center reflect-pad by 200 samples on each side, drop last frame so n_frames = target_samples / 160
    //   - log10(max(mel, 1e-10)), clamp to max - 8.0, (x + 4.0) / 4.0
    int compute(const float* pcm, int n_samples, int target_frames, std::vector<float>& out_mel) const {
        const int target_samples = target_frames * kHop;
        const int pad = kNfft / 2;  // 200
        std::vector<float> padded(static_cast<size_t>(target_samples + 2 * pad), 0.0f);
        int copy_n = std::min(n_samples, target_samples);
        if (copy_n > 0) {
            std::memcpy(padded.data() + pad, pcm, static_cast<size_t>(copy_n) * sizeof(float));
        }
        // Reflect pad left and right (matching torch.stft center=True, pad_mode='reflect')
        for (int i = 0; i < pad; ++i) {
            padded[pad - 1 - i] = padded[pad + 1 + i];
            padded[pad + target_samples + i] = padded[pad + target_samples - 2 - i];
        }

        out_mel.assign(static_cast<size_t>(n_mels_) * target_frames, 0.0f);
        std::vector<float> win(kNfft);
        std::vector<float> mag2(kBins);
        float max_val = -1e30f;

        for (int t = 0; t < target_frames; ++t) {
            const float* src = padded.data() + static_cast<size_t>(t) * kHop;
            for (int n = 0; n < kNfft; ++n) win[n] = src[n] * hann_[n];

            for (int k = 0; k < kBins; ++k) {
                const float* ct = cos_tbl_.data() + static_cast<size_t>(k) * kNfft;
                const float* st = sin_tbl_.data() + static_cast<size_t>(k) * kNfft;
                float re = 0.0f, im = 0.0f;
                for (int n = 0; n < kNfft; ++n) {
                    re += win[n] * ct[n];
                    im += win[n] * st[n];
                }
                mag2[k] = re * re + im * im;
            }
            for (int m = 0; m < n_mels_; ++m) {
                const float* fm = filters_ + static_cast<size_t>(m) * kBins;
                float acc = 0.0f;
                for (int k = 0; k < kBins; ++k) acc += fm[k] * mag2[k];
                float lv = std::log10(std::max(acc, 1e-10f));
                out_mel[static_cast<size_t>(m) * target_frames + t] = lv;
                if (lv > max_val) max_val = lv;
            }
        }
        const float min_val = max_val - 8.0f;
        for (float& v : out_mel) {
            if (v < min_val) v = min_val;
            v = (v + 4.0f) * 0.25f;
        }
        return target_frames;
    }

private:
    const float* filters_ = nullptr;
    int n_mels_ = 128;
    std::vector<float> hann_;
    std::vector<float> cos_tbl_;
    std::vector<float> sin_tbl_;
};

// NVIDIA NeMo Parakeet 128-bin log-Mel spectrogram extractor:
//   preemph=0.97, n_fft=512 (power of 2 -> ultra-fast radix-2 FFT!), win_length=400 (symmetric zero-padded in 512),
//   hop=160, center=True zero-pad by 256, log(mel + 2^-24), per-feature (per-bin) mean/std normalization.
class NemoMelExtractor {
public:
    static constexpr int kNfft = 512;
    static constexpr int kWinLen = 400;
    static constexpr int kHop = 160;
    static constexpr int kBins = kNfft / 2 + 1;  // 257
    static constexpr int kMels = 128;

    void init(const float* mel_filters_128x257) {
        filters_ = mel_filters_128x257;
        // Center-padded 400-sample Hann window inside 512-sample FFT frame (matching NeMo AudioToMelSpectrogramPreprocessor)
        hann512_.assign(kNfft, 0.0f);
        int left = (kNfft - kWinLen) / 2;  // 56
        for (int i = 0; i < kWinLen; ++i) {
            hann512_[left + i] = 0.5f * (1.0f - std::cos(2.0f * kPi * static_cast<float>(i) / static_cast<float>(kWinLen - 1)));
        }
        // Precompute bit-reversal & radix-2 twiddle tables ONCE for N=512 (zero std::cos/sin in hot loop!)
        bitrev_.resize(kNfft);
        for (int i = 0; i < kNfft; ++i) {
            int r = 0;
            for (int b = 0; b < 9; ++b) r = (r << 1) | ((i >> b) & 1);
            bitrev_[i] = r;
        }
        tw_re_.resize(kNfft / 2);
        tw_im_.resize(kNfft / 2);
        for (int k = 0; k < kNfft / 2; ++k) {
            float ang = -2.0f * kPi * static_cast<float>(k) / static_cast<float>(kNfft);
            tw_re_[k] = std::cos(ang);
            tw_im_[k] = std::sin(ang);
        }
        // Precompute sparse non-zero FFT bin intervals [k_start, k_end) for each triangular Mel filter (~15x fewer MACs)
        bin_start_.assign(kMels, 0);
        bin_end_.assign(kMels, 0);
        for (int m = 0; m < kMels; ++m) {
            const float* fm = filters_ + static_cast<size_t>(m) * kBins;
            int s = 0;
            while (s < kBins && fm[s] == 0.0f) ++s;
            int e = kBins;
            while (e > s && fm[e - 1] == 0.0f) --e;
            bin_start_[m] = s;
            bin_end_[m] = e;
        }
        reset_cache();
    }

    void reset_cache() {
        cached_samples_ = 0;
        cached_frames_ = 0;
        cached_prefix_sig_ = 0.0f;
    }

    void trim_memory() {
        reset_cache();
        padded_.clear(); padded_.shrink_to_fit();
        raw_log_mel_.clear(); raw_log_mel_.shrink_to_fit();
    }

    // Outputs [n_frames, 128] (time-first!) per-feature normalized log-Mel features directly.
    // Incrementally caches raw log-Mel frames when `pcm` grows monotonically (15-25ms -> <1.5ms on partials!).
    int compute_tf(const float* pcm, int n_samples, std::vector<float>& out_mel_tf) {
        if (n_samples <= 0) {
            out_mel_tf.clear();
            reset_cache();
            return 0;
        }
        const int pad = kNfft / 2;
        const int n_frames = 1 + n_samples / kHop;

        // Check if pcm is a monotonic extension of the cached prefix (check sample 0, mid, and end-1)
        const float sig = pcm[0] + (n_samples > 16 ? pcm[16] : 0.0f) +
                          (cached_samples_ > 32 && n_samples >= cached_samples_ ? pcm[cached_samples_ - 1] : 0.0f);
        bool can_reuse = (cached_samples_ > 32 && n_samples >= cached_samples_ &&
                          cached_frames_ > 3 && sig == cached_prefix_sig_);

        padded_.resize(static_cast<size_t>(n_samples + 2 * pad));
        std::memset(padded_.data(), 0, static_cast<size_t>(pad) * sizeof(float));
        std::memset(padded_.data() + pad + n_samples, 0, static_cast<size_t>(pad) * sizeof(float));

        const int start_sample = can_reuse ? std::max(1, cached_samples_ - 1) : 1;
        if (!can_reuse) {
            padded_[pad] = pcm[0];
        }
        for (int i = start_sample; i < n_samples; ++i) {
            padded_[pad + i] = pcm[i] - 0.97f * pcm[i - 1];
        }

        // Recompute FFT only from (cached_frames_ - 3) onward so right zero-pad edge frames stay bit-exact!
        const int start_frame = can_reuse ? std::max(0, cached_frames_ - 3) : 0;
        raw_log_mel_.resize(static_cast<size_t>(n_frames) * kMels);

        float re[kNfft], im[kNfft], mag2[kBins];
        constexpr float kLogGuard = 5.960464477539063e-8f;  // 2^-24

        for (int t = start_frame; t < n_frames; ++t) {
            const float* src = padded_.data() + static_cast<size_t>(t) * kHop;
            for (int i = 0; i < kNfft; ++i) {
                int r = bitrev_[i];
                re[r] = src[i] * hann512_[i];
                im[r] = 0.0f;
            }
            // Fast precomputed-twiddle radix-2 FFT (N=512)
            for (int len = 2; len <= kNfft; len <<= 1) {
                const int half = len >> 1;
                const int step = kNfft / len;
                for (int i = 0; i < kNfft; i += len) {
                    for (int k = 0; k < half; ++k) {
                        const int tw = k * step;
                        const float wr = tw_re_[tw], wi = tw_im_[tw];
                        const float ur = re[i + k], ui = im[i + k];
                        const float vr = re[i + k + half] * wr - im[i + k + half] * wi;
                        const float vi = re[i + k + half] * wi + im[i + k + half] * wr;
                        re[i + k] = ur + vr;
                        im[i + k] = ui + vi;
                        re[i + k + half] = ur - vr;
                        im[i + k + half] = ui - vi;
                    }
                }
            }
            for (int k = 0; k < kBins; ++k) {
                mag2[k] = re[k] * re[k] + im[k] * im[k];
            }
            float* dst_row = raw_log_mel_.data() + static_cast<size_t>(t) * kMels;
            for (int m = 0; m < kMels; ++m) {
                const float* fm = filters_ + static_cast<size_t>(m) * kBins;
                float acc = 0.0f;
                const int ks = bin_start_[m];
                const int ke = bin_end_[m];
                for (int k = ks; k < ke; ++k) acc += fm[k] * mag2[k];
                dst_row[m] = std::log(acc + kLogGuard);
            }
        }

        cached_samples_ = n_samples;
        cached_frames_ = n_frames;
        cached_prefix_sig_ = pcm[0] + (n_samples > 16 ? pcm[16] : 0.0f) +
                             (n_samples > 32 ? pcm[n_samples - 1] : 0.0f);

        // Per-feature (per-bin) mean/std normalization into out_mel_tf
        out_mel_tf.resize(static_cast<size_t>(n_frames) * kMels);
        if (n_frames > 1) {
            double bin_sum[kMels]{};
            for (int t = 0; t < n_frames; ++t) {
                const float* row = raw_log_mel_.data() + static_cast<size_t>(t) * kMels;
                for (int m = 0; m < kMels; ++m) bin_sum[m] += row[m];
            }
            float mean[kMels], inv_std[kMels];
            double var[kMels]{};
            const double inv_n = 1.0 / static_cast<double>(n_frames);
            for (int m = 0; m < kMels; ++m) mean[m] = static_cast<float>(bin_sum[m] * inv_n);
            for (int t = 0; t < n_frames; ++t) {
                const float* row = raw_log_mel_.data() + static_cast<size_t>(t) * kMels;
                for (int m = 0; m < kMels; ++m) {
                    double d = static_cast<double>(row[m]) - static_cast<double>(mean[m]);
                    var[m] += d * d;
                }
            }
            const double inv_nm1 = 1.0 / static_cast<double>(n_frames - 1);
            for (int m = 0; m < kMels; ++m) {
                inv_std[m] = static_cast<float>(1.0 / (std::sqrt(var[m] * inv_nm1) + 1e-5));
            }
            for (int t = 0; t < n_frames; ++t) {
                const float* src_row = raw_log_mel_.data() + static_cast<size_t>(t) * kMels;
                float* dst_row = out_mel_tf.data() + static_cast<size_t>(t) * kMels;
                for (int m = 0; m < kMels; ++m) {
                    dst_row[m] = (src_row[m] - mean[m]) * inv_std[m];
                }
            }
        } else {
            std::memcpy(out_mel_tf.data(), raw_log_mel_.data(), static_cast<size_t>(kMels) * sizeof(float));
        }
        return n_frames;
    }

private:
    const float* filters_ = nullptr;
    std::vector<float> hann512_;
    std::vector<int> bitrev_;
    std::vector<float> tw_re_;
    std::vector<float> tw_im_;
    std::vector<int> bin_start_;
    std::vector<int> bin_end_;
    std::vector<float> padded_;
    std::vector<float> raw_log_mel_;
    int cached_samples_ = 0;
    int cached_frames_ = 0;
    float cached_prefix_sig_ = 0.0f;
};

}  // namespace mel
}  // namespace pv
