#include "audio_frontend.h"
#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

inline double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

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

// Load tokens.txt / vocab.txt (either "<token> <id>" or line-indexed "<token>")
std::vector<std::string> load_tokens_txt(const std::string& path) {
    std::vector<std::string> vocab;
    std::ifstream f(path);
    std::string line;
    int idx = 0;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        size_t sp = line.rfind(' ');
        if (sp != std::string::npos) {
            std::string tok = line.substr(0, sp);
            int id = std::atoi(line.c_str() + sp + 1);
            if (id >= static_cast<int>(vocab.size())) vocab.resize(static_cast<size_t>(id + 1));
            vocab[id] = tok;
        } else {
            if (idx >= static_cast<int>(vocab.size())) vocab.resize(static_cast<size_t>(idx + 1));
            vocab[idx] = line;
        }
        ++idx;
    }
    return vocab;
}

std::string spm_decode(const std::vector<std::string>& vocab, const std::vector<int>& ids,
                       int blank_id = -1, int bos_id = -1, int eos_id = -1) {
    std::string raw;
    for (int id : ids) {
        if (id == blank_id || id == bos_id || id == eos_id || id < 0 || id >= static_cast<int>(vocab.size()))
            continue;
        const std::string& p = vocab[id];
        if (p == "<blk>" || p == "<unk>" || p == "<EOU>" || p == "<EOB>" || p == "<pad>") continue;
        if (p.size() == 6 && p[0] == '<' && p[1] == '0' && p[2] == 'x' && p[5] == '>') {
            char hex[3] = {p[3], p[4], 0};
            raw.push_back(static_cast<char>(std::strtol(hex, nullptr, 16)));
        } else {
            raw += p;
        }
    }
    std::string out;
    out.reserve(raw.size());
    for (size_t i = 0; i < raw.size();) {
        if (i + 2 < raw.size() &&
            static_cast<uint8_t>(raw[i]) == 0xE2 &&
            static_cast<uint8_t>(raw[i + 1]) == 0x96 &&
            static_cast<uint8_t>(raw[i + 2]) == 0x81) {
            out.push_back(' ');
            i += 3;
        } else {
            out.push_back(raw[i]);
            ++i;
        }
    }
    size_t s = out.find_first_not_of(" \t\r\n");
    if (s == std::string::npos) return "";
    size_t e = out.find_last_not_of(" \t\r\n");
    return out.substr(s, e - s + 1);
}

Ort::SessionOptions make_g2_session_opts(int threads) {
    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(threads);
    opts.SetInterOpNumThreads(1);
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    opts.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
    return opts;
}

std::vector<std::string> get_input_names(const Ort::Session& s) {
    Ort::AllocatorWithDefaultOptions alloc;
    std::vector<std::string> res;
    size_t n = s.GetInputCount();
    for (size_t i = 0; i < n; ++i) res.emplace_back(s.GetInputNameAllocated(i, alloc).get());
    return res;
}

std::vector<std::string> get_output_names(const Ort::Session& s) {
    Ort::AllocatorWithDefaultOptions alloc;
    std::vector<std::string> res;
    size_t n = s.GetOutputCount();
    for (size_t i = 0; i < n; ++i) res.emplace_back(s.GetOutputNameAllocated(i, alloc).get());
    return res;
}

struct ClipResult {
    std::string text;
    double ttfw_ms = 0.0;
    double final_ms = 0.0;
    double compute_ms = 0.0;
    double audio_ms = 0.0;
    std::vector<double> chunk_ms;
};

// ============================================================================
// Runner 1: Moonshine v2 Streaming Medium (Masterx 5-graph ONNX INT8)
// ============================================================================
class Moonshine5GraphRunner {
public:
    Moonshine5GraphRunner(Ort::Env& env, const std::string& dir, int threads)
        : mem_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
        auto opts = make_g2_session_opts(threads);
        frontend_ = std::make_unique<Ort::Session>(env, (dir + "/frontend.onnx").c_str(), opts);
        encoder_  = std::make_unique<Ort::Session>(env, (dir + "/encoder_int8.onnx").c_str(), opts);
        adapter_  = std::make_unique<Ort::Session>(env, (dir + "/adapter_int8.onnx").c_str(), opts);
        cross_kv_ = std::make_unique<Ort::Session>(env, (dir + "/cross_kv_int8.onnx").c_str(), opts);
        decoder_  = std::make_unique<Ort::Session>(env, (dir + "/decoder_kv_int8.onnx").c_str(), opts);
        vocab_ = load_tokens_txt(dir + "/vocab_flat.txt");
    }

    ClipResult run_clip(const std::vector<float>& pcm) {
        ClipResult res;
        res.audio_ms = pcm.size() / 16.0;
        if (bench::compute_rms(pcm.data(), pcm.size()) < 0.012f) {
            res.chunk_ms.push_back(0.5);
            return res;
        }

        auto fe_in = get_input_names(*frontend_);
        auto fe_out = get_output_names(*frontend_);
        auto enc_in = get_input_names(*encoder_);
        auto enc_out = get_output_names(*encoder_);
        auto adp_in = get_input_names(*adapter_);
        auto adp_out = get_output_names(*adapter_);
        auto ckv_in = get_input_names(*cross_kv_);
        auto ckv_out = get_output_names(*cross_kv_);
        auto dec_in = get_input_names(*decoder_);
        auto dec_out = get_output_names(*decoder_);

        auto to_c = [](const std::vector<std::string>& v) {
            std::vector<const char*> p;
            for (auto& s : v) p.push_back(s.c_str());
            return p;
        };

        // Carried frontend state
        std::vector<float> sample_buf(79, 0.0f);
        int64_t sample_len = 0;
        std::vector<float> conv1_buf(768 * 4, 0.0f);
        std::vector<float> conv2_buf(1536 * 4, 0.0f);
        int64_t frame_count = 0;

        std::vector<float> all_feats;  // [T_feat, 768]
        int total_feats = 0;
        int stable_enc = 0;
        std::vector<float> all_memory; // [T_mem, 640]
        constexpr int kLeftCtx = 224;
        constexpr int kLookahead = 16;
        constexpr int kChunk = 2560;   // 160 ms (4 * 640)

        double total_compute = 0.0;
        bool emitted = false;
        int frames_since_dec = 0;

        auto run_decode_mem = [&](const std::vector<float>& mem_flat, int mem_frames) -> std::string {
            if (mem_frames <= 0) return "";
            std::vector<int64_t> m_shape = {1, mem_frames, 640};
            auto m_ten = Ort::Value::CreateTensor<float>(mem_, const_cast<float*>(mem_flat.data()), mem_flat.size(), m_shape.data(), m_shape.size());
            auto ckv_in_c = to_c(ckv_in);
            auto ckv_out_c = to_c(ckv_out);
            auto ckv_res = cross_kv_->Run(Ort::RunOptions{nullptr}, ckv_in_c.data(), &m_ten, 1, ckv_out_c.data(), ckv_out_c.size());

            // Extract k_cross, v_cross
            auto dec_in_c = to_c(dec_in);
            auto dec_out_c = to_c(dec_out);

            std::vector<float> k_self;
            std::vector<float> v_self;
            int64_t past_len = 0;
            std::vector<int> tokens;
            int64_t cur_tok = 1;  // BOS
            int max_steps = std::min(128, std::max(8, mem_frames / 2 + 6));

            for (int step = 0; step < max_steps; ++step) {
                std::vector<int64_t> tok_shape = {1, 1};
                std::vector<int64_t> kv_shape = {14, 1, 10, past_len, 64};
                auto t_tok = Ort::Value::CreateTensor<int64_t>(mem_, &cur_tok, 1, tok_shape.data(), tok_shape.size());
                auto t_ks = Ort::Value::CreateTensor<float>(mem_, k_self.data(), k_self.size(), kv_shape.data(), kv_shape.size());
                auto t_vs = Ort::Value::CreateTensor<float>(mem_, v_self.data(), v_self.size(), kv_shape.data(), kv_shape.size());

                // Build inputs matching decoder_kv input order
                std::vector<Ort::Value> d_inputs;
                d_inputs.reserve(dec_in.size());
                for (const auto& name : dec_in) {
                    if (name.find("token") != std::string::npos || name.find("input_id") != std::string::npos) {
                        d_inputs.push_back(Ort::Value::CreateTensor<int64_t>(mem_, &cur_tok, 1, tok_shape.data(), tok_shape.size()));
                    } else if (name.find("k_self") != std::string::npos || (name.find("self") != std::string::npos && name.find("k") != std::string::npos)) {
                        d_inputs.push_back(Ort::Value::CreateTensor<float>(mem_, k_self.data(), k_self.size(), kv_shape.data(), kv_shape.size()));
                    } else if (name.find("v_self") != std::string::npos || (name.find("self") != std::string::npos && name.find("v") != std::string::npos)) {
                        d_inputs.push_back(Ort::Value::CreateTensor<float>(mem_, v_self.data(), v_self.size(), kv_shape.data(), kv_shape.size()));
                    } else if (name.find("k_cross") != std::string::npos || (name.find("cross") != std::string::npos && name.find("k") != std::string::npos)) {
                        auto sh = ckv_res[0].GetTensorTypeAndShapeInfo().GetShape();
                        size_t cnt = ckv_res[0].GetTensorTypeAndShapeInfo().GetElementCount();
                        d_inputs.push_back(Ort::Value::CreateTensor<float>(mem_, ckv_res[0].GetTensorMutableData<float>(), cnt, sh.data(), sh.size()));
                    } else if (name.find("v_cross") != std::string::npos || (name.find("cross") != std::string::npos && name.find("v") != std::string::npos)) {
                        auto sh = ckv_res[1].GetTensorTypeAndShapeInfo().GetShape();
                        size_t cnt = ckv_res[1].GetTensorTypeAndShapeInfo().GetElementCount();
                        d_inputs.push_back(Ort::Value::CreateTensor<float>(mem_, ckv_res[1].GetTensorMutableData<float>(), cnt, sh.data(), sh.size()));
                    }
                }
                auto d_out = decoder_->Run(Ort::RunOptions{nullptr}, dec_in_c.data(), d_inputs.data(), d_inputs.size(), dec_out_c.data(), dec_out_c.size());

                const float* logits = d_out[0].GetTensorData<float>();
                size_t vocab_n = d_out[0].GetTensorTypeAndShapeInfo().GetElementCount();
                int best = 0;
                float best_v = logits[0];
                for (size_t v = 1; v < vocab_n; ++v) {
                    if (logits[v] > best_v) { best_v = logits[v]; best = static_cast<int>(v); }
                }
                if (best == 2) break;  // EOS
                tokens.push_back(best);
                cur_tok = best;

                // Copy updated k_self, v_self
                size_t ks_n = d_out[1].GetTensorTypeAndShapeInfo().GetElementCount();
                size_t vs_n = d_out[2].GetTensorTypeAndShapeInfo().GetElementCount();
                k_self.assign(d_out[1].GetTensorData<float>(), d_out[1].GetTensorData<float>() + ks_n);
                v_self.assign(d_out[2].GetTensorData<float>(), d_out[2].GetTensorData<float>() + vs_n);
                past_len += 1;
            }
            return spm_decode(vocab_, tokens, 0, 1, 2);
        };

        auto fe_in_c = to_c(fe_in);
        auto fe_out_c = to_c(fe_out);
        auto enc_in_c = to_c(enc_in);
        auto enc_out_c = to_c(enc_out);
        auto adp_in_c = to_c(adp_in);
        auto adp_out_c = to_c(adp_out);

        for (size_t off = 0; off < pcm.size(); off += kChunk) {
            double t0 = now_ms();
            size_t raw_take = std::min<size_t>(kChunk, pcm.size() - off);
            // Pad tail to multiple of 640
            size_t padded = ((raw_take + 639) / 640) * 640;
            std::vector<float> chunk(padded, 0.0f);
            std::memcpy(chunk.data(), pcm.data() + off, raw_take * sizeof(float));

            std::vector<int64_t> sh_a = {1, static_cast<int64_t>(padded)};
            std::vector<int64_t> sh_sb = {1, 79};
            std::vector<int64_t> sh_1 = {1};
            std::vector<int64_t> sh_c1 = {1, 768, 4};
            std::vector<int64_t> sh_c2 = {1, 1536, 4};

            std::vector<Ort::Value> fin;
            fin.push_back(Ort::Value::CreateTensor<float>(mem_, chunk.data(), chunk.size(), sh_a.data(), sh_a.size()));
            fin.push_back(Ort::Value::CreateTensor<float>(mem_, sample_buf.data(), sample_buf.size(), sh_sb.data(), sh_sb.size()));
            fin.push_back(Ort::Value::CreateTensor<int64_t>(mem_, &sample_len, 1, sh_1.data(), sh_1.size()));
            fin.push_back(Ort::Value::CreateTensor<float>(mem_, conv1_buf.data(), conv1_buf.size(), sh_c1.data(), sh_c1.size()));
            fin.push_back(Ort::Value::CreateTensor<float>(mem_, conv2_buf.data(), conv2_buf.size(), sh_c2.data(), sh_c2.size()));
            fin.push_back(Ort::Value::CreateTensor<int64_t>(mem_, &frame_count, 1, sh_1.data(), sh_1.size()));

            auto fout = frontend_->Run(Ort::RunOptions{nullptr}, fe_in_c.data(), fin.data(), fin.size(), fe_out_c.data(), fe_out_c.size());
            auto f_sh = fout[0].GetTensorTypeAndShapeInfo().GetShape();
            int new_f = static_cast<int>(f_sh[1]);
            const float* f_ptr = fout[0].GetTensorData<float>();
            all_feats.insert(all_feats.end(), f_ptr, f_ptr + static_cast<size_t>(new_f) * 768);
            total_feats += new_f;

            // Update frontend states
            std::memcpy(sample_buf.data(), fout[1].GetTensorData<float>(), sample_buf.size() * sizeof(float));
            sample_len = fout[2].GetTensorData<int64_t>()[0];
            std::memcpy(conv1_buf.data(), fout[3].GetTensorData<float>(), conv1_buf.size() * sizeof(float));
            std::memcpy(conv2_buf.data(), fout[4].GetTensorData<float>(), conv2_buf.size() * sizeof(float));
            frame_count = fout[5].GetTensorData<int64_t>()[0];

            // Incremental encoder on [max(0, stable_enc - 224) .. total_feats)
            int target_stable = std::max(stable_enc, total_feats - kLookahead);
            if (target_stable > stable_enc) {
                int win_start = std::max(0, stable_enc - kLeftCtx);
                int win_len = total_feats - win_start;
                std::vector<int64_t> e_sh = {1, win_len, 768};
                auto e_in = Ort::Value::CreateTensor<float>(mem_, all_feats.data() + static_cast<size_t>(win_start) * 768,
                                                            static_cast<size_t>(win_len) * 768, e_sh.data(), e_sh.size());
                auto e_out = encoder_->Run(Ort::RunOptions{nullptr}, enc_in_c.data(), &e_in, 1, enc_out_c.data(), enc_out_c.size());

                int take_n = target_stable - stable_enc;
                int rel_off = stable_enc - win_start;
                std::vector<float> slice(static_cast<size_t>(take_n) * 768);
                std::memcpy(slice.data(), e_out[0].GetTensorData<float>() + static_cast<size_t>(rel_off) * 768, slice.size() * sizeof(float));

                // Adapter
                std::vector<int64_t> a_sh = {1, take_n, 768};
                int64_t pos_off = stable_enc;
                std::vector<Ort::Value> ain;
                ain.push_back(Ort::Value::CreateTensor<float>(mem_, slice.data(), slice.size(), a_sh.data(), a_sh.size()));
                ain.push_back(Ort::Value::CreateTensor<int64_t>(mem_, &pos_off, 1, sh_1.data(), sh_1.size()));
                auto a_out = adapter_->Run(Ort::RunOptions{nullptr}, adp_in_c.data(), ain.data(), ain.size(), adp_out_c.data(), adp_out_c.size());
                const float* mp = a_out[0].GetTensorData<float>();
                all_memory.insert(all_memory.end(), mp, mp + static_cast<size_t>(take_n) * 640);
                stable_enc = target_stable;
                frames_since_dec += take_n;
            }

            if (frames_since_dec >= 16 && stable_enc >= 8) {
                std::string partial = run_decode_mem(all_memory, stable_enc);
                frames_since_dec = 0;
                if (!emitted && !partial.empty()) {
                    emitted = true;
                    res.ttfw_ms = (static_cast<double>(off + raw_take) / 16.0) + (now_ms() - t0);
                }
            }
            double dt = now_ms() - t0;
            res.chunk_ms.push_back(dt);
            total_compute += dt;
        }

        // Finalize remaining lookahead frames + final decode
        double tf0 = now_ms();
        if (total_feats > stable_enc) {
            int win_start = std::max(0, stable_enc - kLeftCtx);
            int win_len = total_feats - win_start;
            std::vector<int64_t> e_sh = {1, win_len, 768};
            auto e_in = Ort::Value::CreateTensor<float>(mem_, all_feats.data() + static_cast<size_t>(win_start) * 768,
                                                        static_cast<size_t>(win_len) * 768, e_sh.data(), e_sh.size());
            auto e_out = encoder_->Run(Ort::RunOptions{nullptr}, enc_in_c.data(), &e_in, 1, enc_out_c.data(), enc_out_c.size());
            int take_n = total_feats - stable_enc;
            int rel_off = stable_enc - win_start;
            std::vector<float> slice(static_cast<size_t>(take_n) * 768);
            std::memcpy(slice.data(), e_out[0].GetTensorData<float>() + static_cast<size_t>(rel_off) * 768, slice.size() * sizeof(float));
            std::vector<int64_t> a_sh = {1, take_n, 768};
            std::vector<int64_t> sh_1 = {1};
            int64_t pos_off = stable_enc;
            std::vector<Ort::Value> ain;
            ain.push_back(Ort::Value::CreateTensor<float>(mem_, slice.data(), slice.size(), a_sh.data(), a_sh.size()));
            ain.push_back(Ort::Value::CreateTensor<int64_t>(mem_, &pos_off, 1, sh_1.data(), sh_1.size()));
            auto a_out = adapter_->Run(Ort::RunOptions{nullptr}, adp_in_c.data(), ain.data(), ain.size(), adp_out_c.data(), adp_out_c.size());
            const float* mp = a_out[0].GetTensorData<float>();
            all_memory.insert(all_memory.end(), mp, mp + static_cast<size_t>(take_n) * 640);
            stable_enc = total_feats;
        }
        res.text = run_decode_mem(all_memory, stable_enc);
        res.final_ms = now_ms() - tf0;
        total_compute += res.final_ms;
        if (!emitted && !res.text.empty()) res.ttfw_ms = res.final_ms;
        res.compute_ms = total_compute;
        return res;
    }

private:
    Ort::MemoryInfo mem_;
    std::unique_ptr<Ort::Session> frontend_, encoder_, adapter_, cross_kv_, decoder_;
    std::vector<std::string> vocab_;
};

// ============================================================================
// Runner 2: Parakeet TDT 0.6B v2 INT8 (sherpa-onnx NeMo FastConformer-TDT)
// ============================================================================
class ParakeetTdtRunner {
public:
    ParakeetTdtRunner(Ort::Env& env, const std::string& dir, int threads)
        : mem_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)),
          mel_(true, 0.97f) {
        auto opts = make_g2_session_opts(threads);
        encoder_ = std::make_unique<Ort::Session>(env, (dir + "/encoder.int8.onnx").c_str(), opts);
        decoder_ = std::make_unique<Ort::Session>(env, (dir + "/decoder.int8.onnx").c_str(), opts);
        joiner_  = std::make_unique<Ort::Session>(env, (dir + "/joiner.int8.onnx").c_str(), opts);
        vocab_   = load_tokens_txt(dir + "/tokens.txt");
        blank_id_ = static_cast<int>(vocab_.size()) - 1;
    }

    ClipResult run_clip(const std::vector<float>& pcm) {
        ClipResult res;
        res.audio_ms = pcm.size() / 16.0;
        if (bench::compute_rms(pcm.data(), pcm.size()) < 0.012f) {
            res.chunk_ms.push_back(0.5);
            return res;
        }

        auto to_c = [](const std::vector<std::string>& v) {
            std::vector<const char*> p;
            for (auto& s : v) p.push_back(s.c_str());
            return p;
        };
        auto enc_in = get_input_names(*encoder_), enc_out = get_output_names(*encoder_);
        auto dec_in = get_input_names(*decoder_), dec_out = get_output_names(*decoder_);
        auto jn_in  = get_input_names(*joiner_),  jn_out  = get_output_names(*joiner_);
        auto enc_in_c = to_c(enc_in), enc_out_c = to_c(enc_out);
        auto dec_in_c = to_c(dec_in), dec_out_c = to_c(dec_out);
        auto jn_in_c  = to_c(jn_in),  jn_out_c  = to_c(jn_out);

        // Process utterance in max 15s windows (handles 60s thermal clip cleanly!)
        constexpr size_t kWinSamples = 15 * 16000;
        std::string full_txt;
        double total_c = 0.0;
        for (size_t off = 0; off < pcm.size(); off += kWinSamples) {
            double t0 = now_ms();
            size_t len = std::min<size_t>(kWinSamples, pcm.size() - off);
            int n_frames = 0;
            auto mel = mel_.compute(pcm.data() + off, len, n_frames);
            if (n_frames < 8) continue;

            std::vector<int64_t> m_sh = {1, 128, n_frames};
            int64_t l_val = n_frames;
            std::vector<int64_t> l_sh = {1};
            std::vector<Ort::Value> ein;
            ein.push_back(Ort::Value::CreateTensor<float>(mem_, mel.data(), mel.size(), m_sh.data(), m_sh.size()));
            ein.push_back(Ort::Value::CreateTensor<int64_t>(mem_, &l_val, 1, l_sh.data(), l_sh.size()));
            auto eout = encoder_->Run(Ort::RunOptions{nullptr}, enc_in_c.data(), ein.data(), ein.size(), enc_out_c.data(), enc_out_c.size());

            auto eo_sh = eout[0].GetTensorTypeAndShapeInfo().GetShape();  // [1, D, T_enc]
            int D = static_cast<int>(eo_sh[1]);
            int T_enc = static_cast<int>(eout[1].GetTensorData<int64_t>()[0]);
            const float* enc_ptr = eout[0].GetTensorData<float>();

            // LSTM decoder state [2, 1, 640] (input index 2 = states.1, index 3 = onnx::Slice_3)
            auto dec_sh2 = decoder_->GetInputTypeInfo(2).GetTensorTypeAndShapeInfo().GetShape();
            int n_layers = static_cast<int>(dec_sh2[0]);
            int hid = static_cast<int>(dec_sh2[2]);
            std::vector<float> h_st(static_cast<size_t>(n_layers) * hid, 0.0f);
            std::vector<float> c_st(static_cast<size_t>(n_layers) * hid, 0.0f);
            std::vector<int64_t> st_sh = {n_layers, 1, hid};
            std::vector<int64_t> y_sh = {1, 1};
            std::vector<int64_t> yl_sh = {1};

            auto run_dec = [&](int32_t tok, std::vector<float>& h, std::vector<float>& c, std::vector<float>& out_d) {
                int32_t y_val = tok;
                int32_t yl_val = 1;
                std::vector<Ort::Value> din;
                din.push_back(Ort::Value::CreateTensor<int32_t>(mem_, &y_val, 1, y_sh.data(), y_sh.size()));
                din.push_back(Ort::Value::CreateTensor<int32_t>(mem_, &yl_val, 1, yl_sh.data(), yl_sh.size()));
                din.push_back(Ort::Value::CreateTensor<float>(mem_, h.data(), h.size(), st_sh.data(), st_sh.size()));
                din.push_back(Ort::Value::CreateTensor<float>(mem_, c.data(), c.size(), st_sh.data(), st_sh.size()));
                auto dout = decoder_->Run(Ort::RunOptions{nullptr}, dec_in_c.data(), din.data(), din.size(), dec_out_c.data(), dec_out_c.size());
                size_t dn = dout[0].GetTensorTypeAndShapeInfo().GetElementCount();
                out_d.assign(dout[0].GetTensorData<float>(), dout[0].GetTensorData<float>() + dn);
                std::memcpy(h.data(), dout[2].GetTensorData<float>(), h.size() * sizeof(float));
                std::memcpy(c.data(), dout[3].GetTensorData<float>(), c.size() * sizeof(float));
            };

            std::vector<float> dec_vec;
            run_dec(blank_id_, h_st, c_st, dec_vec);

            std::vector<int> tokens;
            std::vector<float> enc_frame(static_cast<size_t>(D));
            std::vector<int64_t> ef_sh = {1, D, 1};
            std::vector<int64_t> df_sh = {1, hid, 1};

            int t = 0;
            int emitted_at_t = 0;
            const int num_tokens = static_cast<int>(vocab_.size());
            while (t < T_enc) {
                for (int d = 0; d < D; ++d) enc_frame[d] = enc_ptr[static_cast<size_t>(d) * eo_sh[2] + t];
                std::vector<Ort::Value> jin;
                jin.push_back(Ort::Value::CreateTensor<float>(mem_, enc_frame.data(), enc_frame.size(), ef_sh.data(), ef_sh.size()));
                jin.push_back(Ort::Value::CreateTensor<float>(mem_, dec_vec.data(), dec_vec.size(), df_sh.data(), df_sh.size()));
                auto jout = joiner_->Run(Ort::RunOptions{nullptr}, jn_in_c.data(), jin.data(), jin.size(), jn_out_c.data(), jn_out_c.size());
                const float* logits = jout[0].GetTensorData<float>();
                size_t total_out = jout[0].GetTensorTypeAndShapeInfo().GetElementCount();
                int num_dur = static_cast<int>(total_out) - num_tokens;

                int best_tok = 0;
                for (int v = 1; v < num_tokens; ++v) if (logits[v] > logits[best_tok]) best_tok = v;
                int dur = 1;
                if (num_dur > 0) {
                    int best_d = 0;
                    for (int d = 1; d < num_dur; ++d) if (logits[num_tokens + d] > logits[num_tokens + best_d]) best_d = d;
                    dur = best_d;  // TDT durations [0, 1, 2, 3, 4]
                }

                if (best_tok != blank_id_) {
                    tokens.push_back(best_tok);
                    run_dec(best_tok, h_st, c_st, dec_vec);
                    emitted_at_t++;
                    if (dur == 0 && emitted_at_t >= 5) dur = 1;
                } else {
                    if (dur == 0) dur = 1;
                }
                if (dur > 0) {
                    t += dur;
                    emitted_at_t = 0;
                }
            }
            double dt = now_ms() - t0;
            res.chunk_ms.push_back(dt);
            res.final_ms = dt;
            if (off == 0) res.ttfw_ms = dt;
            total_c += dt;
            std::string seg = spm_decode(vocab_, tokens, blank_id_);
            if (!seg.empty()) {
                if (!full_txt.empty()) full_txt += " ";
                full_txt += seg;
            }
        }
        res.text = full_txt;
        res.compute_ms = total_c;
        return res;
    }

private:
    Ort::MemoryInfo mem_;
    bench::NemoMelExtractor mel_;
    std::unique_ptr<Ort::Session> encoder_, decoder_, joiner_;
    std::vector<std::string> vocab_;
    int blank_id_ = 1024;
};

// ============================================================================
// Runner 3: Parakeet Realtime EOU 120M INT8 (cache-aware 160ms streaming RNNT)
// ============================================================================
class ParakeetEouRunner {
public:
    ParakeetEouRunner(Ort::Env& env, const std::string& dir, int threads)
        : mem_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)),
          mel_(false, 0.97f) {  // config.json normalize_type="" -> per_feature_norm=false
        auto opts = make_g2_session_opts(threads);
        encoder_ = std::make_unique<Ort::Session>(env, (dir + "/encoder-model.int8.onnx").c_str(), opts);
        dj_      = std::make_unique<Ort::Session>(env, (dir + "/decoder_joint-model.int8.onnx").c_str(), opts);
        vocab_   = load_tokens_txt(dir + "/vocab.txt");
        blank_id_ = static_cast<int>(vocab_.size()) - 1;
        for (size_t i = 0; i < vocab_.size(); ++i) {
            if (vocab_[i] == "<blk>") { blank_id_ = static_cast<int>(i); break; }
        }
    }

    ClipResult run_clip(const std::vector<float>& pcm) {
        ClipResult res;
        res.audio_ms = pcm.size() / 16.0;
        if (bench::compute_rms(pcm.data(), pcm.size()) < 0.012f) {
            res.chunk_ms.push_back(0.5);
            return res;
        }
        auto to_c = [](const std::vector<std::string>& v) {
            std::vector<const char*> p;
            for (auto& s : v) p.push_back(s.c_str());
            return p;
        };
        auto enc_in = get_input_names(*encoder_), enc_out = get_output_names(*encoder_);
        auto dj_in  = get_input_names(*dj_),      dj_out  = get_output_names(*dj_);
        auto enc_in_c = to_c(enc_in), enc_out_c = to_c(enc_out);
        auto dj_in_c  = to_c(dj_in),  dj_out_c  = to_c(dj_out);

        int n_frames = 0;
        auto mel = mel_.compute(pcm.data(), pcm.size(), n_frames);
        if (n_frames < 8) return res;

        std::vector<float> cache_ch(1 * 17 * 70 * 512, 0.0f);
        std::vector<float> cache_tm(1 * 17 * 512 * 8, 0.0f);
        int64_t cache_len = 0;
        std::vector<float> h(640, 0.0f), c(640, 0.0f);
        int32_t prev_tok = blank_id_;
        std::vector<int> tokens;
        bool emitted = false;
        double total_c = 0.0;

        constexpr int kShift = 16;  // 160 ms
        for (int start = 0; start < n_frames; start += kShift) {
            double t0 = now_ms();
            int end = std::min(n_frames, start + kShift);
            int pre = std::max(0, start - 9);
            int c_len = end - pre;
            if (c_len < 4) continue;

            std::vector<float> chunk_mel(static_cast<size_t>(128) * c_len);
            for (int m = 0; m < 128; ++m) {
                std::memcpy(chunk_mel.data() + static_cast<size_t>(m) * c_len,
                            mel.data() + static_cast<size_t>(m) * n_frames + pre,
                            static_cast<size_t>(c_len) * sizeof(float));
            }
            std::vector<int64_t> m_sh = {1, 128, c_len};
            int64_t l_val = c_len;
            std::vector<int64_t> l_sh = {1};
            std::vector<int64_t> cc_sh = {1, 17, 70, 512};
            std::vector<int64_t> ct_sh = {1, 17, 512, 8};

            std::vector<Ort::Value> ein;
            ein.push_back(Ort::Value::CreateTensor<float>(mem_, chunk_mel.data(), chunk_mel.size(), m_sh.data(), m_sh.size()));
            ein.push_back(Ort::Value::CreateTensor<int64_t>(mem_, &l_val, 1, l_sh.data(), l_sh.size()));
            ein.push_back(Ort::Value::CreateTensor<float>(mem_, cache_ch.data(), cache_ch.size(), cc_sh.data(), cc_sh.size()));
            ein.push_back(Ort::Value::CreateTensor<float>(mem_, cache_tm.data(), cache_tm.size(), ct_sh.data(), ct_sh.size()));
            ein.push_back(Ort::Value::CreateTensor<int64_t>(mem_, &cache_len, 1, l_sh.data(), l_sh.size()));

            auto eout = encoder_->Run(Ort::RunOptions{nullptr}, enc_in_c.data(), ein.data(), ein.size(), enc_out_c.data(), enc_out_c.size());
            auto eo_sh = eout[0].GetTensorTypeAndShapeInfo().GetShape();  // [1, 512, T_e]
            int T_e = static_cast<int>(eout[1].GetTensorData<int64_t>()[0]);
            const float* ep = eout[0].GetTensorData<float>();

            std::memcpy(cache_ch.data(), eout[2].GetTensorData<float>(), cache_ch.size() * sizeof(float));
            std::memcpy(cache_tm.data(), eout[3].GetTensorData<float>(), cache_tm.size() * sizeof(float));
            cache_len = eout[4].GetTensorData<int64_t>()[0];

            std::vector<float> ef(512);
            std::vector<int64_t> ef_sh = {1, 512, 1}, y_sh = {1, 1}, yl_sh = {1}, st_sh = {1, 1, 640};
            for (int t = 0; t < T_e; ++t) {
                for (int d = 0; d < 512; ++d) ef[d] = ep[static_cast<size_t>(d) * eo_sh[2] + t];
                for (int sym = 0; sym < 5; ++sym) {
                    int32_t yl = 1;
                    std::vector<Ort::Value> jin;
                    jin.push_back(Ort::Value::CreateTensor<float>(mem_, ef.data(), ef.size(), ef_sh.data(), ef_sh.size()));
                    jin.push_back(Ort::Value::CreateTensor<int32_t>(mem_, &prev_tok, 1, y_sh.data(), y_sh.size()));
                    jin.push_back(Ort::Value::CreateTensor<int32_t>(mem_, &yl, 1, yl_sh.data(), yl_sh.size()));
                    jin.push_back(Ort::Value::CreateTensor<float>(mem_, h.data(), h.size(), st_sh.data(), st_sh.size()));
                    jin.push_back(Ort::Value::CreateTensor<float>(mem_, c.data(), c.size(), st_sh.data(), st_sh.size()));
                    auto jout = dj_->Run(Ort::RunOptions{nullptr}, dj_in_c.data(), jin.data(), jin.size(), dj_out_c.data(), dj_out_c.size());
                    const float* logits = jout[0].GetTensorData<float>();
                    size_t V = jout[0].GetTensorTypeAndShapeInfo().GetElementCount();
                    int best = 0;
                    for (size_t v = 1; v < V; ++v) if (logits[v] > logits[best]) best = static_cast<int>(v);
                    if (best == blank_id_) break;
                    tokens.push_back(best);
                    prev_tok = best;
                    std::memcpy(h.data(), jout[2].GetTensorData<float>(), h.size() * sizeof(float));
                    std::memcpy(c.data(), jout[3].GetTensorData<float>(), c.size() * sizeof(float));
                    if (!emitted) {
                        emitted = true;
                        res.ttfw_ms = (end * 10.0) + (now_ms() - t0);
                    }
                }
            }
            double dt = now_ms() - t0;
            res.chunk_ms.push_back(dt);
            res.final_ms = dt;
            total_c += dt;
        }
        res.text = spm_decode(vocab_, tokens, blank_id_);
        res.compute_ms = total_c;
        return res;
    }

private:
    Ort::MemoryInfo mem_;
    bench::NemoMelExtractor mel_;
    std::unique_ptr<Ort::Session> encoder_, dj_;
    std::vector<std::string> vocab_;
    int blank_id_ = 1026;
};

}  // namespace

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "Usage: ort_bench <moonshine_streaming|parakeet_tdt|parakeet_eou> <model_dir> <eval_dir> <out.json> [threads]\n");
        return 1;
    }
    std::string mode = argv[1];
    std::string model_dir = argv[2];
    std::string eval_dir = argv[3];
    std::string out_json = argv[4];
    int threads = (argc >= 6) ? std::atoi(argv[5]) : 4;

    // Pin entire process + ORT child worker threads strictly to Tensor G2 cpu4..7 (A78+X1)!
    bench::pin_process_to_g2_big_mid();

    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "ort_bench");
    auto clips = load_manifest(eval_dir + "/manifest.jsonl");

    std::unique_ptr<Moonshine5GraphRunner> ms_runner;
    std::unique_ptr<ParakeetTdtRunner> pk_runner;
    std::unique_ptr<ParakeetEouRunner> eou_runner;
    bool is_streaming = true;
    bool has_punct = true;
    std::string model_name = mode;

    if (mode == "moonshine_streaming") {
        ms_runner = std::make_unique<Moonshine5GraphRunner>(env, model_dir, threads);
        model_name = "moonshine-v2-medium";
        is_streaming = true;
        has_punct = true;
    } else if (mode == "parakeet_tdt") {
        pk_runner = std::make_unique<ParakeetTdtRunner>(env, model_dir, threads);
        model_name = "parakeet-tdt-0.6b-v2";
        is_streaming = false;
        has_punct = true;
    } else if (mode == "parakeet_eou") {
        eou_runner = std::make_unique<ParakeetEouRunner>(env, model_dir, threads);
        model_name = "parakeet-realtime-eou-120m";
        is_streaming = true;
        has_punct = false;
    } else {
        std::fprintf(stderr, "Unknown mode: %s\n", mode.c_str());
        return 1;
    }

    std::vector<double> all_chunks, all_ttfw, all_final;
    double total_audio = 0.0, total_compute = 0.0, thermal_drift = 0.0;
    double temp_start = bench::read_max_cpu_temp_c();

    std::ofstream out(out_json);
    out << "{\n";
    out << "  \"model\": \"" << model_name << "\",\n";
    out << "  \"backend\": \"ort-1.32-int8-g2pin\",\n";
    out << "  \"is_streaming\": " << (is_streaming ? "true" : "false") << ",\n";
    out << "  \"has_punctuation\": " << (has_punct ? "true" : "false") << ",\n";
    out << "  \"clips\": [\n";

    for (size_t i = 0; i < clips.size(); ++i) {
        const auto& c = clips[i];
        std::vector<float> pcm;
        if (!bench::load_wav16_mono(eval_dir + "/" + c.wav, pcm)) continue;
        ClipResult r = ms_runner ? ms_runner->run_clip(pcm)
                                 : (pk_runner ? pk_runner->run_clip(pcm) : eou_runner->run_clip(pcm));

        if (c.bucket == "thermal") {
            if (r.chunk_ms.size() > 80) {
                double e = 0, l = 0;
                for (size_t k = 5; k < 36; ++k) e += r.chunk_ms[k];
                for (size_t k = r.chunk_ms.size() - 31; k < r.chunk_ms.size(); ++k) l += r.chunk_ms[k];
                e /= 31.0; l /= 31.0;
                if (e > 0) thermal_drift = ((l - e) / e) * 100.0;
            } else if (r.chunk_ms.size() >= 4) {
                double e = r.chunk_ms.front(), l = r.chunk_ms.back();
                if (e > 0) thermal_drift = ((l - e) / e) * 100.0;
            }
        } else if (c.bucket != "silence") {
            all_chunks.insert(all_chunks.end(), r.chunk_ms.begin(), r.chunk_ms.end());
            all_ttfw.push_back(r.ttfw_ms);
            all_final.push_back(r.final_ms);
            total_audio += r.audio_ms;
            total_compute += r.compute_ms;
        }

        double clip_rtf = (r.audio_ms > 0) ? (r.compute_ms / r.audio_ms) : 0.0;
        std::printf("[%2zu/%zu] %-14s (%5.1fms fin | RTF %.3f): %s\n",
                    i + 1, clips.size(), c.id.c_str(), r.final_ms, clip_rtf, r.text.c_str());
        std::fflush(stdout);

        out << "    {\"id\": \"" << c.id << "\", \"bucket\": \"" << c.bucket
            << "\", \"text\": \"" << bench::json_escape(r.text)
            << "\", \"final_ms\": " << r.final_ms << ", \"rtf\": " << clip_rtf << "}"
            << (i + 1 < clips.size() ? "," : "") << "\n";
    }

    double temp_end = bench::read_max_cpu_temp_c();
    long hwm_kb = bench::read_vm_hwm_kb();
    double rtf = (total_audio > 0) ? (total_compute / total_audio) : 0.0;

    out << "  ],\n";
    out << "  \"summary\": {\n";
    out << "    \"ttfw_p50_ms\": " << bench::percentile(all_ttfw, 50.0) << ",\n";
    out << "    \"chunk_p50_ms\": " << bench::percentile(all_chunks, 50.0) << ",\n";
    out << "    \"chunk_p95_ms\": " << bench::percentile(all_chunks, 95.0) << ",\n";
    out << "    \"finalization_p50_ms\": " << bench::percentile(all_final, 50.0) << ",\n";
    out << "    \"rtf\": " << rtf << ",\n";
    out << "    \"peak_rss_mb\": " << (static_cast<double>(hwm_kb) / 1024.0) << ",\n";
    out << "    \"thermal_slowdown_pct\": " << thermal_drift << ",\n";
    out << "    \"temp_start_c\": " << temp_start << ",\n";
    out << "    \"temp_end_c\": " << temp_end << "\n";
    out << "  }\n";
    out << "}\n";
    std::printf("Saved ORT benchmark -> %s (Peak RSS %.1f MB, RTF %.4f)\n",
                out_json.c_str(), hwm_kb / 1024.0, rtf);
    return 0;
}
