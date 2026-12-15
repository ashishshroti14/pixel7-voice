#include "pixelvoice/engine.h"
#include "../../bench/audio_frontend.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

struct ManifestClip {
    std::string id;
    std::string bucket;
    std::string wav;
};

std::string extract_json_str(const std::string& line, const std::string& key) {
    std::string pat = "\"" + key + "\":";
    size_t pos = line.find(pat);
    if (pos == std::string::npos) return "";
    pos = line.find('"', pos + pat.size());
    if (pos == std::string::npos) return "";
    size_t end = line.find('"', pos + 1);
    return (end == std::string::npos) ? "" : line.substr(pos + 1, end - pos - 1);
}

std::vector<ManifestClip> load_manifest(const std::string& path) {
    std::vector<ManifestClip> clips;
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        ManifestClip c{extract_json_str(line, "id"),
                       extract_json_str(line, "bucket"),
                       extract_json_str(line, "wav")};
        if (!c.id.empty() && !c.wav.empty()) clips.push_back(std::move(c));
    }
    return clips;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "Usage: pv_bench <model.pvox> <eval_dir> <out.json> [label]\n");
        return 1;
    }
    std::string pvox_path = argv[1];
    std::string eval_dir = argv[2];
    std::string out_json = argv[3];
    std::string label = (argc >= 5) ? argv[4] : "pixelvoice-neon";

    pv_config_t cfg = pv_default_config();
    pv_engine_t* eng = pv_create(pvox_path.c_str(), &cfg);
    if (!eng) {
        std::fprintf(stderr, "Failed to initialize engine from %s\n", pvox_path.c_str());
        return 1;
    }

    auto clips = load_manifest(eval_dir + "/manifest.jsonl");
    std::vector<double> all_chunks_ms, all_ttfw_ms, all_final_ms;
    double total_audio_ms = 0.0, total_compute_ms = 0.0;
    double thermal_slowdown_pct = 0.0;
    double temp_start = bench::read_max_cpu_temp_c();

    std::ofstream out(out_json);
    out << "{\n";
    out << "  \"model\": \"moonshine-v2-medium\",\n";
    out << "  \"backend\": \"" << bench::json_escape(label) << "\",\n";
    out << "  \"is_streaming\": true,\n";
    out << "  \"has_punctuation\": true,\n";
    out << "  \"clips\": [\n";

    constexpr int kChunkSamples = 2560;  // 160 ms at 16 kHz

    for (size_t idx = 0; idx < clips.size(); ++idx) {
        const auto& c = clips[idx];
        std::vector<float> pcm;
        if (!bench::load_wav16_mono(eval_dir + "/" + c.wav, pcm)) {
            std::fprintf(stderr, "Skip unreadable WAV: %s\n", c.wav.c_str());
            continue;
        }

        pv_reset(eng);
        std::vector<double> clip_chunks;
        pv_event_t ev{};

        const bool is_thermal = (c.bucket == "thermal");
        for (size_t off = 0; off < pcm.size(); off += kChunkSamples) {
            int take = static_cast<int>(std::min<size_t>(kChunkSamples, pcm.size() - off));
            pv_feed_audio(eng, pcm.data() + off, take, &ev);
            clip_chunks.push_back(ev.chunk_ms);
            if (is_thermal) {
                // Pace 60s thermal soak at true 1x live mic cadence (160ms/chunk) instead of 5x burst!
                double chunk_audio_ms = static_cast<double>(take) / 16.0;
                double sleep_ms = chunk_audio_ms - ev.chunk_ms;
                if (sleep_ms > 1.0) {
                    std::this_thread::sleep_for(std::chrono::microseconds(static_cast<int64_t>(sleep_ms * 1000.0)));
                }
            }
        }
        pv_finalize(eng, &ev);
        std::string final_text = ev.text ? ev.text : "";

        pv_stats_t st{};
        pv_get_stats(eng, &st);

        if (is_thermal) {
            // Honest thermal drift: measure ONLY inference-triggering chunks (> 5 ms), comparing
            // late vs early mean latency instead of non-inference 11 us memcpy p50!
            std::vector<double> infer_chunks;
            for (double ms : clip_chunks) {
                if (ms > 5.0) infer_chunks.push_back(ms);
            }
            if (infer_chunks.size() >= 6) {
                size_t k = std::max<size_t>(3, infer_chunks.size() / 4);
                double early_sum = 0.0, late_sum = 0.0;
                for (size_t i = 0; i < k; ++i) early_sum += infer_chunks[i];
                for (size_t i = infer_chunks.size() - k; i < infer_chunks.size(); ++i) late_sum += infer_chunks[i];
                double early_mean = early_sum / static_cast<double>(k);
                double late_mean = late_sum / static_cast<double>(k);
                if (early_mean > 0.0) thermal_slowdown_pct = ((late_mean - early_mean) / early_mean) * 100.0;
                std::printf("  [thermal 60s @ 1x live | %zu infer chunks] early_mean=%.1fms late_mean=%.1fms drift=%+.1f%%\n",
                            infer_chunks.size(), early_mean, late_mean, thermal_slowdown_pct);
            }
        } else if (c.bucket != "silence") {
            all_chunks_ms.insert(all_chunks_ms.end(), clip_chunks.begin(), clip_chunks.end());
            all_ttfw_ms.push_back(st.ttfw_ms);
            all_final_ms.push_back(st.finalization_ms);
            total_audio_ms += st.total_audio_ms;
            total_compute_ms += st.total_compute_ms;
        }

        std::printf("[%2zu/%zu] %-14s (%5.1fms fin | RTF %.3f): %s\n",
                    idx + 1, clips.size(), c.id.c_str(), st.finalization_ms, st.rtf, final_text.c_str());
        std::fflush(stdout);

        out << "    {\"id\": \"" << c.id << "\", \"bucket\": \"" << c.bucket
            << "\", \"text\": \"" << bench::json_escape(final_text)
            << "\", \"final_ms\": " << st.finalization_ms
            << ", \"rtf\": " << st.rtf << "}"
            << (idx + 1 < clips.size() ? "," : "") << "\n";
    }

    double temp_end = bench::read_max_cpu_temp_c();
    long hwm_kb = bench::read_vm_hwm_kb();
    double rtf = (total_audio_ms > 0.0) ? (total_compute_ms / total_audio_ms) : 0.0;

    out << "  ],\n";
    out << "  \"summary\": {\n";
    out << "    \"ttfw_p50_ms\": " << bench::percentile(all_ttfw_ms, 50.0) << ",\n";
    out << "    \"chunk_p50_ms\": " << bench::percentile(all_chunks_ms, 50.0) << ",\n";
    out << "    \"chunk_p95_ms\": " << bench::percentile(all_chunks_ms, 95.0) << ",\n";
    out << "    \"finalization_p50_ms\": " << bench::percentile(all_final_ms, 50.0) << ",\n";
    out << "    \"rtf\": " << rtf << ",\n";
    out << "    \"peak_rss_mb\": " << (static_cast<double>(hwm_kb) / 1024.0) << ",\n";
    out << "    \"thermal_slowdown_pct\": " << thermal_slowdown_pct << ",\n";
    out << "    \"temp_start_c\": " << temp_start << ",\n";
    out << "    \"temp_end_c\": " << temp_end << "\n";
    out << "  }\n";
    out << "}\n";

    pv_destroy(eng);
    std::printf("Saved PixelVoice benchmark JSON -> %s (Peak RSS %.1f MB, RTF %.4f)\n",
                out_json.c_str(), hwm_kb / 1024.0, rtf);
    return 0;
}
