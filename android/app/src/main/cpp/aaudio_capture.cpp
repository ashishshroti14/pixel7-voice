#include "aaudio_capture.h"

#include <aaudio/AAudio.h>
#include <android/log.h>
#include <cmath>

#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "PixelVoiceAudio", __VA_ARGS__)
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "PixelVoiceAudio", __VA_ARGS__)

namespace pv_android {

AAudioCapture::~AAudioCapture() {
    stop();
}

int AAudioCapture::data_callback(AAudioStream* /*stream*/, void* user_data, void* audio_data, int32_t num_frames) {
    auto* self = static_cast<AAudioCapture*>(user_data);
    if (!self->running_.load(std::memory_order_relaxed)) {
        return AAUDIO_CALLBACK_RESULT_STOP;
    }
    const auto* samples = static_cast<const float*>(audio_data);
    if (num_frames > 0 && samples) {
        self->ring_.write(samples, static_cast<size_t>(num_frames));
        // Compute ~80 Hz HPF-filtered RMS so DC offset / phone handling / low hum never stall auto-stop
        double sq = 0.0;
        float x1 = self->hpf_x1_;
        float y1 = self->hpf_y1_;
        constexpr float kAlpha = 0.969f;
        for (int32_t i = 0; i < num_frames; ++i) {
            float x0 = samples[i];
            float y0 = x0 - x1 + kAlpha * y1;
            x1 = x0;
            y1 = y0;
            sq += static_cast<double>(y0) * y0;
        }
        self->hpf_x1_ = x1;
        self->hpf_y1_ = y1;
        self->last_rms_.store(static_cast<float>(std::sqrt(sq / num_frames)), std::memory_order_relaxed);
    }
    return AAUDIO_CALLBACK_RESULT_CONTINUE;
}

void AAudioCapture::error_callback(AAudioStream* /*stream*/, void* user_data, int32_t error) {
    auto* self = static_cast<AAudioCapture*>(user_data);
    LOGE("AAudio stream error/disconnect: %s (%d)", AAudio_convertResultToText(error), error);
    self->disconnected_.store(true, std::memory_order_release);
    self->running_.store(false, std::memory_order_release);
}

bool AAudioCapture::start(int32_t built_in_device_id) {
    stop();
    ring_.clear();
    hpf_x1_ = 0.0f;
    hpf_y1_ = 0.0f;
    last_rms_.store(0.0f, std::memory_order_relaxed);
    disconnected_.store(false, std::memory_order_release);

    AAudioStreamBuilder* builder = nullptr;
    if (AAudio_createStreamBuilder(&builder) != AAUDIO_OK || !builder) {
        LOGE("Failed to create AAudioStreamBuilder");
        return false;
    }

    AAudioStreamBuilder_setDirection(builder, AAUDIO_DIRECTION_INPUT);
    AAudioStreamBuilder_setSampleRate(builder, 16000);
    AAudioStreamBuilder_setChannelCount(builder, 1);
    AAudioStreamBuilder_setFormat(builder, AAUDIO_FORMAT_PCM_FLOAT);
    AAudioStreamBuilder_setPerformanceMode(builder, AAUDIO_PERFORMANCE_MODE_LOW_LATENCY);
    AAudioStreamBuilder_setInputPreset(builder, AAUDIO_INPUT_PRESET_VOICE_RECOGNITION);
    AAudioStreamBuilder_setSharingMode(builder, AAUDIO_SHARING_MODE_SHARED);
    if (built_in_device_id > 0) {
        AAudioStreamBuilder_setDeviceId(builder, built_in_device_id);
    }
    AAudioStreamBuilder_setDataCallback(builder, &AAudioCapture::data_callback, this);
    AAudioStreamBuilder_setErrorCallback(builder, &AAudioCapture::error_callback, this);

    aaudio_result_t res = AAudioStreamBuilder_openStream(builder, &stream_);
    AAudioStreamBuilder_delete(builder);
    if (res != AAUDIO_OK || !stream_) {
        LOGE("AAudio openStream failed: %s", AAudio_convertResultToText(res));
        stream_ = nullptr;
        return false;
    }

    const int32_t actual_sr = AAudioStream_getSampleRate(stream_);
    if (actual_sr != 16000) {
        LOGE("AAudio sample rate mismatch: got %d (expected 16000)", actual_sr);
    }

    running_.store(true, std::memory_order_release);
    res = AAudioStream_requestStart(stream_);
    if (res != AAUDIO_OK) {
        LOGE("AAudio requestStart failed: %s", AAudio_convertResultToText(res));
        stop();
        return false;
    }
    LOGI("AAudio started: sr=%d ch=%d deviceId=%d",
         actual_sr,
         AAudioStream_getChannelCount(stream_),
         AAudioStream_getDeviceId(stream_));
    return true;
}

void AAudioCapture::stop() {
    running_.store(false, std::memory_order_release);
    if (stream_) {
        AAudioStream_requestStop(stream_);
        AAudioStream_close(stream_);
        stream_ = nullptr;
    }
}

}  // namespace pv_android
