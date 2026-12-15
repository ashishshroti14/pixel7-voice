#pragma once

#include <atomic>
#include <cstdint>
#include <vector>

struct AAudioStreamStruct;
typedef struct AAudioStreamStruct AAudioStream;

namespace pv_android {

// Lock-free Single-Producer Single-Consumer ring buffer for 16 kHz mono float PCM.
class AudioRingBuffer {
public:
    explicit AudioRingBuffer(size_t capacity_pow2 = 65536)
        : buf_(capacity_pow2), mask_(capacity_pow2 - 1) {}

    size_t write(const float* data, size_t n) {
        size_t w = write_idx_.load(std::memory_order_relaxed);
        size_t r = read_idx_.load(std::memory_order_acquire);
        size_t avail = buf_.size() - (w - r);
        size_t to_write = (n < avail) ? n : avail;
        for (size_t i = 0; i < to_write; ++i) {
            buf_[(w + i) & mask_] = data[i];
        }
        write_idx_.store(w + to_write, std::memory_order_release);
        return to_write;
    }

    size_t read(float* out, size_t max_n) {
        size_t r = read_idx_.load(std::memory_order_relaxed);
        size_t w = write_idx_.load(std::memory_order_acquire);
        size_t avail = w - r;
        size_t to_read = (max_n < avail) ? max_n : avail;
        for (size_t i = 0; i < to_read; ++i) {
            out[i] = buf_[(r + i) & mask_];
        }
        read_idx_.store(r + to_read, std::memory_order_release);
        return to_read;
    }

    size_t available() const {
        return write_idx_.load(std::memory_order_acquire) - read_idx_.load(std::memory_order_relaxed);
    }

    void clear() {
        read_idx_.store(write_idx_.load(std::memory_order_acquire), std::memory_order_release);
    }

private:
    std::vector<float> buf_;
    size_t mask_;
    alignas(64) std::atomic<size_t> write_idx_{0};
    alignas(64) std::atomic<size_t> read_idx_{0};
};

class AAudioCapture {
public:
    AAudioCapture() = default;
    ~AAudioCapture();

    // device_id: AudioDeviceInfo.id of built-in mic (or 0 for default built-in).
    bool start(int32_t built_in_device_id = 0);
    void stop();

    size_t read_samples(float* out, size_t max_n) { return ring_.read(out, max_n); }
    size_t available_samples() const { return ring_.available(); }
    float last_rms() const { return last_rms_.load(std::memory_order_relaxed); }
    bool is_disconnected() const { return disconnected_.load(std::memory_order_acquire); }

private:
    static int data_callback(AAudioStream* stream, void* user_data, void* audio_data, int32_t num_frames);
    static void error_callback(AAudioStream* stream, void* user_data, int32_t error);

    AAudioStream* stream_ = nullptr;
    AudioRingBuffer ring_{131072};  // 8.19s @ 16 kHz (never overflows even under thermal bursts)
    std::atomic<float> last_rms_{0.0f};
    std::atomic<bool> running_{false};
    std::atomic<bool> disconnected_{false};
    float hpf_x1_ = 0.0f;
    float hpf_y1_ = 0.0f;
};

}  // namespace pv_android
