#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "kernels_neon.h"

namespace pv {

enum class TensorDType : uint32_t {
    FP32 = 0,
    FP16 = 1,
    Q8_0_PACKED4 = 2,  // PackedQ8Matrix: scales[fp16] followed by 64B-aligned int8 qs
    Q4_0_PACKED4 = 3,  // PackedQ4Matrix: scales[fp16] followed by 64B-aligned uint8 qs
    INT32 = 4,
    Q4_0_K4X4 = 5,     // Tensor G2 4x4 K-interleaved signed Q4_0 for vdotq_laneq_s32
};

struct TensorView {
    std::string name;
    TensorDType dtype = TensorDType::FP32;
    std::vector<int32_t> shape;
    uint64_t data_offset = 0;   // byte offset from file start (64B aligned)
    uint64_t data_bytes = 0;
    uint64_t scale_offset = 0;  // byte offset of fp16 scales for packed quantized matrices
    uint64_t scale_bytes = 0;
    const uint8_t* base = nullptr;

    const float* as_f32() const { return reinterpret_cast<const float*>(base + data_offset); }
    const uint16_t* as_f16() const { return reinterpret_cast<const uint16_t*>(base + data_offset); }
    const int8_t* as_i8() const { return reinterpret_cast<const int8_t*>(base + data_offset); }
    const uint8_t* as_u8() const { return base + data_offset; }
    const uint16_t* scales_f16() const { return reinterpret_cast<const uint16_t*>(base + scale_offset); }

    PackedQ8Matrix as_q8_matrix(const float* bias = nullptr) const {
        if (shape.size() < 2) return PackedQ8Matrix{0, 0, nullptr, nullptr, bias};
        return PackedQ8Matrix{shape[0], shape[1], scales_f16(), as_i8(), bias};
    }
    PackedQ4Matrix as_q4_matrix(const float* bias = nullptr) const {
        if (shape.size() < 2) return PackedQ4Matrix{0, 0, nullptr, nullptr, bias};
        return PackedQ4Matrix{shape[0], shape[1], scales_f16(), as_u8(), bias};
    }
};

// Memory-mapped .pvox binary container:
//   [0..7]   magic "PVOX0001"
//   [8..15]  uint64 json_meta_len (contains model hyperparams + tensor table + vocab pieces)
//   [16..]   UTF-8 JSON metadata
//   [padded to 64B] raw 64-byte aligned tensor payloads
class PvoxFile {
public:
    PvoxFile() = default;
    ~PvoxFile();

    PvoxFile(const PvoxFile&) = delete;
    PvoxFile& operator=(const PvoxFile&) = delete;
    PvoxFile(PvoxFile&& other) noexcept;
    PvoxFile& operator=(PvoxFile&& other) noexcept;

    bool load(const std::string& path);
    void close();
    void advise_dontneed() const;

    const TensorView* find(const std::string& name) const;
    const TensorView& require(const std::string& name) const;

    const std::string& meta_json() const { return meta_json_; }
    const std::vector<std::string>& vocab() const { return vocab_; }
    size_t file_bytes() const { return file_size_; }

    // Simple integer/string lookups parsed from meta_json header
    int get_int(const std::string& key, int fallback = 0) const;
    std::string get_str(const std::string& key, const std::string& fallback = "") const;

private:
    bool parse_header();

    int fd_ = -1;
    const uint8_t* mapped_ = nullptr;
    bool is_mmap_ = false;
    size_t file_size_ = 0;
    std::string meta_json_;
    std::unordered_map<std::string, TensorView> tensors_;
    std::vector<std::string> vocab_;
    std::unordered_map<std::string, std::string> kv_meta_;
};

}  // namespace pv
