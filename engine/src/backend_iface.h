#pragma once

#include "pixelvoice/engine.h"
#include "pvox_loader.h"

#include <memory>

namespace pv {

class ISpeechBackend {
public:
    virtual ~ISpeechBackend() = default;
    virtual bool init(PvoxFile&& pvox, const pv_config_t& cfg) = 0;
    virtual void reset() = 0;
    virtual int feed_audio(const float* pcm16k, int n_samples, pv_event_t* out_event) = 0;
    virtual int finalize(pv_event_t* out_event) = 0;
    virtual void get_stats(pv_stats_t* out_stats) const = 0;
    virtual void trim_memory() {}
};

std::unique_ptr<ISpeechBackend> create_moonshine_backend();
std::unique_ptr<ISpeechBackend> create_parakeet_tdt_backend();
std::unique_ptr<ISpeechBackend> create_whisper_turbo_backend();
std::unique_ptr<ISpeechBackend> create_qwen3_asr_backend();

}  // namespace pv
