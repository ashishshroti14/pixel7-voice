#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct pv_engine pv_engine_t;

typedef struct {
    int num_threads;          // Default 4 (pinned to Tensor G2 cpu4..7)
    int pin_big_mid_cores;    // 1 = pin to cpu4..7 (0xF0), 0 = OS default
    int max_tokens_per_seg;   // Guard against runaway decoder loops (default 128)
    float vad_energy_thresh;  // RMS threshold below which audio is silence (default 0.008f)
    int vad_silence_ms;       // Silence duration to finalize segment (default 600 ms)
} pv_config_t;

typedef struct {
    const char* text;         // Null-terminated UTF-8 string (valid until next engine call)
    int is_final;             // 1 if utterance/clause stabilized & committed, 0 if partial
    int is_speech;            // 1 if VAD detects active speech
    double chunk_ms;          // Inference time for this chunk in milliseconds
    double decode_ms;         // Decoder time for this step in milliseconds
} pv_event_t;

typedef struct {
    double total_audio_ms;
    double total_compute_ms;
    double ttfw_ms;
    double chunk_p50_ms;
    double chunk_p95_ms;
    double finalization_ms;
    double rtf;
    long peak_rss_kb;
} pv_stats_t;

pv_config_t pv_default_config(void);
pv_engine_t* pv_create(const char* pvox_path, const pv_config_t* cfg);
void pv_reset(pv_engine_t* engine);
int pv_feed_audio(pv_engine_t* engine, const float* pcm16k, int n_samples, pv_event_t* out_event);
int pv_finalize(pv_engine_t* engine, pv_event_t* out_event);
void pv_get_stats(const pv_engine_t* engine, pv_stats_t* out_stats);
void pv_trim_memory(pv_engine_t* engine);
void pv_destroy(pv_engine_t* engine);

#ifdef __cplusplus
}
#endif
