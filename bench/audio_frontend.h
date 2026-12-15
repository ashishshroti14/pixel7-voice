#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

#ifdef __linux__
#include <sched.h>
#endif

namespace bench {

// Pin calling thread (and all future child threads spawned by ORT/pthreads) to Tensor G2 cpu4..7.
inline void pin_process_to_g2_big_mid() {
#ifdef __linux__
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int c = 4; c <= 7; ++c) CPU_SET(c, &set);
    sched_setaffinity(0, sizeof(set), &set);
#endif
}

inline long read_vm_hwm_kb() {
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("VmHWM:", 0) == 0) {
            return std::atol(line.c_str() + 6);
        }
    }
    return -1;
}

inline double read_max_cpu_temp_c() {
    double mx = -1.0;
    for (int z = 0; z < 40; ++z) {
        std::string tp = "/sys/class/thermal/thermal_zone" + std::to_string(z) + "/type";
        std::string vp = "/sys/class/thermal/thermal_zone" + std::to_string(z) + "/temp";
        std::ifstream ft(tp);
        std::string kind;
        if (!std::getline(ft, kind)) continue;
        if (kind.find("BIG") != std::string::npos || kind.find("MID") != std::string::npos ||
            kind.find("cpu") != std::string::npos || kind.find("soc") != std::string::npos ||
            kind.find("skin") != std::string::npos) {
            std::ifstream fv(vp);
            long milli = 0;
            if (fv >> milli) {
                double c = (milli > 1000) ? (milli / 1000.0) : static_cast<double>(milli);
                if (c > mx && c < 120.0) mx = c;
            }
        }
    }
    return mx;
}

inline bool load_wav16_mono(const std::string& path, std::vector<float>& out_pcm) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::vector<uint8_t> data((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (data.size() < 44 || std::memcmp(data.data(), "RIFF", 4) != 0) return false;
    size_t pos = 12;
    while (pos + 8 <= data.size()) {
        uint32_t sz = 0;
        std::memcpy(&sz, data.data() + pos + 4, 4);
        if (std::memcmp(data.data() + pos, "data", 4) == 0) {
            size_t avail = std::min(static_cast<size_t>(sz), data.size() - (pos + 8));
            size_t n = avail / 2;
            out_pcm.resize(n);
            const int16_t* s = reinterpret_cast<const int16_t*>(data.data() + pos + 8);
            for (size_t i = 0; i < n; ++i) out_pcm[i] = static_cast<float>(s[i]) / 32768.0f;
            return true;
        }
        pos += 8 + sz + (sz & 1u);
    }
    return false;
}

inline float compute_rms(const float* x, size_t n) {
    if (n == 0) return 0.0f;
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) s += static_cast<double>(x[i]) * x[i];
    return static_cast<float>(std::sqrt(s / static_cast<double>(n)));
}

inline double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    double idx = (p / 100.0) * static_cast<double>(v.size() - 1);
    size_t lo = static_cast<size_t>(std::floor(idx));
    size_t hi = std::min(lo + 1, v.size() - 1);
    double frac = idx - static_cast<double>(lo);
    return v[lo] * (1.0 - frac) + v[hi] * frac;
}

// ============================================================================
// Exact NeMo AudioToMelSpectrogramPreprocessor (16 kHz, 128 mels, 512 FFT)
// Matches Parakeet TDT 0.6B v2 & Parakeet Realtime EOU 120M
// ============================================================================
class NemoMelExtractor {
public:
    static constexpr int kSampleRate = 16000;
    static constexpr int kWinLen = 400;   // 25 ms
    static constexpr int kHopLen = 160;   // 10 ms
    static constexpr int kNfft = 512;
    static constexpr int kBins = kNfft / 2 + 1;  // 257
    static constexpr int kNMels = 128;

    explicit NemoMelExtractor(bool per_feature_norm = true, float preemph = 0.97f)
        : per_feature_norm_(per_feature_norm), preemph_(preemph) {
        init_window();
        init_mel_bank();
    }

    // Returns [kNMels, num_frames] row-major (feature-major, matching NeMo [B, 128, T])
    std::vector<float> compute(const float* pcm, size_t n_samples, int& out_frames) const {
        // Center-pad by kNfft/2 (256 samples) like PyTorch/NeMo stft(center=True)
        const int pad = kNfft / 2;
        std::vector<float> sig(n_samples + 2 * pad, 0.0f);
        // Apply pre-emphasis: y[t] = x[t] - 0.97 * x[t-1]
        if (n_samples > 0) {
            sig[pad] = pcm[0];
            for (size_t i = 1; i < n_samples; ++i) {
                sig[pad + i] = pcm[i] - preemph_ * pcm[i - 1];
            }
        }
        int num_frames = (sig.size() >= static_cast<size_t>(kNfft))
                             ? static_cast<int>((sig.size() - kNfft) / kHopLen + 1)
                             : 0;
        out_frames = num_frames;
        if (num_frames <= 0) return {};

        std::vector<float> mel(static_cast<size_t>(kNMels) * num_frames, 0.0f);
        std::vector<float> re(kNfft), im(kNfft), pwr(kBins);

        for (int t = 0; t < num_frames; ++t) {
            const int start = t * kHopLen;
            std::fill(re.begin(), re.end(), 0.0f);
            std::fill(im.begin(), im.end(), 0.0f);
            // Center window of length 400 inside 512 FFT frame (offset 56)
            const int win_off = (kNfft - kWinLen) / 2;
            for (int i = 0; i < kWinLen; ++i) {
                re[win_off + i] = sig[start + win_off + i] * hann_[i];
            }
            fft512(re.data(), im.data());
            for (int k = 0; k < kBins; ++k) {
                pwr[k] = re[k] * re[k] + im[k] * im[k];
            }
            for (int m = 0; m < kNMels; ++m) {
                double acc = 0.0;
                const float* fb = mel_fb_.data() + static_cast<size_t>(m) * kBins;
                for (int k = 0; k < kBins; ++k) acc += static_cast<double>(fb[k]) * pwr[k];
                mel[static_cast<size_t>(m) * num_frames + t] = static_cast<float>(std::log(acc + 5.9604645e-8));
            }
        }

        if (per_feature_norm_ && num_frames > 1) {
            for (int m = 0; m < kNMels; ++m) {
                float* row = mel.data() + static_cast<size_t>(m) * num_frames;
                double mean = 0.0;
                for (int t = 0; t < num_frames; ++t) mean += row[t];
                mean /= num_frames;
                double var = 0.0;
                for (int t = 0; t < num_frames; ++t) {
                    double d = row[t] - mean;
                    var += d * d;
                }
                double inv_std = 1.0 / (std::sqrt(var / (num_frames - 1)) + 1e-5);
                for (int t = 0; t < num_frames; ++t) {
                    row[t] = static_cast<float>((row[t] - mean) * inv_std);
                }
            }
        }
        return mel;
    }

private:
    bool per_feature_norm_;
    float preemph_;
    std::vector<float> hann_;
    std::vector<float> mel_fb_;

    void init_window() {
        hann_.resize(kWinLen);
        constexpr double kTwoPi = 6.28318530717958647692;
        for (int i = 0; i < kWinLen; ++i) {
            hann_[i] = static_cast<float>(0.5 - 0.5 * std::cos(kTwoPi * i / kWinLen));
        }
    }

    static double hz_to_mel_slaney(double hz) {
        constexpr double f_min = 0.0;
        constexpr double f_sp = 200.0 / 3.0;
        constexpr double min_log_hz = 1000.0;
        constexpr double min_log_mel = (min_log_hz - f_min) / f_sp;
        constexpr double logstep = 0.06875177742094912;  // ln(6.4) / 27
        return (hz >= min_log_hz) ? (min_log_mel + std::log(hz / min_log_hz) / logstep) : ((hz - f_min) / f_sp);
    }

    static double mel_to_hz_slaney(double mel) {
        constexpr double f_min = 0.0;
        constexpr double f_sp = 200.0 / 3.0;
        constexpr double min_log_hz = 1000.0;
        constexpr double min_log_mel = (min_log_hz - f_min) / f_sp;
        constexpr double logstep = 0.06875177742094912;
        return (mel >= min_log_mel) ? (min_log_hz * std::exp(logstep * (mel - min_log_mel))) : (f_min + f_sp * mel);
    }

    void init_mel_bank() {
        mel_fb_.assign(static_cast<size_t>(kNMels) * kBins, 0.0f);
        double min_mel = hz_to_mel_slaney(0.0);
        double max_mel = hz_to_mel_slaney(kSampleRate / 2.0);
        std::vector<double> mel_pts(kNMels + 2);
        for (int i = 0; i < kNMels + 2; ++i) {
            mel_pts[i] = mel_to_hz_slaney(min_mel + (max_mel - min_mel) * i / (kNMels + 1));
        }
        std::vector<double> fft_freqs(kBins);
        for (int k = 0; k < kBins; ++k) {
            fft_freqs[k] = (static_cast<double>(kSampleRate) / kNfft) * k;
        }
        for (int m = 0; m < kNMels; ++m) {
            double f_left = mel_pts[m];
            double f_center = mel_pts[m + 1];
            double f_right = mel_pts[m + 2];
            double enorm = 2.0 / (f_right - f_left);
            for (int k = 0; k < kBins; ++k) {
                double f = fft_freqs[k];
                double w = 0.0;
                if (f >= f_left && f <= f_center) {
                    w = (f - f_left) / (f_center - f_left);
                } else if (f > f_center && f <= f_right) {
                    w = (f_right - f) / (f_right - f_center);
                }
                mel_fb_[static_cast<size_t>(m) * kBins + k] = static_cast<float>(w * enorm);
            }
        }
    }

    static void fft512(float* re, float* im) {
        // In-place radix-2 Cooley-Tukey FFT for N=512
        constexpr int N = 512;
        for (int i = 1, j = 0; i < N; ++i) {
            int bit = N >> 1;
            for (; j & bit; bit >>= 1) j ^= bit;
            j ^= bit;
            if (i < j) {
                std::swap(re[i], re[j]);
                std::swap(im[i], im[j]);
            }
        }
        constexpr double kPi = 3.14159265358979323846;
        for (int len = 2; len <= N; len <<= 1) {
            double ang = -2.0 * kPi / len;
            float wlen_r = static_cast<float>(std::cos(ang));
            float wlen_i = static_cast<float>(std::sin(ang));
            for (int i = 0; i < N; i += len) {
                float wr = 1.0f, wi = 0.0f;
                int half = len >> 1;
                for (int j = 0; j < half; ++j) {
                    float ur = re[i + j], ui = im[i + j];
                    float vr = re[i + j + half] * wr - im[i + j + half] * wi;
                    float vi = re[i + j + half] * wi + im[i + j + half] * wr;
                    re[i + j] = ur + vr;
                    im[i + j] = ui + vi;
                    re[i + j + half] = ur - vr;
                    im[i + j + half] = ui - vi;
                    float nwr = wr * wlen_r - wi * wlen_i;
                    wi = wr * wlen_i + wi * wlen_r;
                    wr = nwr;
                }
            }
        }
    }
};

inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (static_cast<unsigned char>(c) >= 0x20) out += c;
    }
    return out;
}

}  // namespace bench
