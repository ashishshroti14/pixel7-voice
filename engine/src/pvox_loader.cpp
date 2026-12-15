#include "pvox_loader.h"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#ifdef __ANDROID__
#include <android/log.h>
#define PVOX_LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "PixelVoiceJNI", __VA_ARGS__)
#else
#define PVOX_LOGE(...) do { std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); } while (0)
#endif

#ifdef __linux__
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#else
#include <fstream>
#endif

namespace pv {

namespace {

// Minimal dependency-free parser for our deterministic .pvox header format.
// Header layout after "PVOX0001" (8 bytes):
//   uint32 version (1)
//   uint32 num_kv
//   uint32 num_vocab
//   uint32 num_tensors
//   repeated kv:      uint32 klen, bytes k, uint32 vlen, bytes v
//   repeated vocab:   uint32 slen, bytes s
//   repeated tensors: uint32 nlen, bytes name, uint32 dtype, uint32 ndim, int32[ndim] shape,
//                     uint64 data_offset, uint64 data_bytes, uint64 scale_offset, uint64 scale_bytes
struct BinReader {
    const uint8_t* p;
    const uint8_t* end;

    bool read_bytes(void* dst, size_t n) {
        if (static_cast<size_t>(end - p) < n) return false;
        std::memcpy(dst, p, n);
        p += n;
        return true;
    }
    bool read_u32(uint32_t& out) { return read_bytes(&out, 4); }
    bool read_i32(int32_t& out) { return read_bytes(&out, 4); }
    bool read_u64(uint64_t& out) { return read_bytes(&out, 8); }
    bool read_str(std::string& out) {
        uint32_t len = 0;
        if (!read_u32(len)) return false;
        if (static_cast<size_t>(end - p) < len) return false;
        out.assign(reinterpret_cast<const char*>(p), len);
        p += len;
        return true;
    }
};

}  // namespace

PvoxFile::~PvoxFile() {
    close();
}

PvoxFile::PvoxFile(PvoxFile&& other) noexcept {
    *this = std::move(other);
}

PvoxFile& PvoxFile::operator=(PvoxFile&& other) noexcept {
    if (this != &other) {
        close();
        fd_ = other.fd_;
        mapped_ = other.mapped_;
        is_mmap_ = other.is_mmap_;
        file_size_ = other.file_size_;
        meta_json_ = std::move(other.meta_json_);
        tensors_ = std::move(other.tensors_);
        vocab_ = std::move(other.vocab_);
        kv_meta_ = std::move(other.kv_meta_);
        other.fd_ = -1;
        other.mapped_ = nullptr;
        other.is_mmap_ = false;
        other.file_size_ = 0;
    }
    return *this;
}

bool PvoxFile::load(const std::string& path) {
    close();
#ifdef __linux__
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        PVOX_LOGE("pvox open(%s) failed: errno=%d (%s)", path.c_str(), errno, std::strerror(errno));
        return false;
    }
    struct stat st{};
    if (::fstat(fd_, &st) != 0 || st.st_size < 32) {
        PVOX_LOGE("pvox fstat(%s) failed: size=%lld errno=%d", path.c_str(), (long long)st.st_size, errno);
        close();
        return false;
    }
    file_size_ = static_cast<size_t>(st.st_size);
    void* ptr = ::mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (ptr != MAP_FAILED) {
        ::madvise(ptr, file_size_, MADV_SEQUENTIAL);
        mapped_ = static_cast<const uint8_t*>(ptr);
        is_mmap_ = true;
    } else {
        PVOX_LOGE("pvox mmap(%s) failed: errno=%d (%s), falling back to read()", path.c_str(), errno, std::strerror(errno));
        auto* buf = new uint8_t[file_size_];
        size_t got = 0;
        while (got < file_size_) {
            ssize_t r = ::read(fd_, buf + got, file_size_ - got);
            if (r <= 0) {
                PVOX_LOGE("pvox read(%s) failed at %zu/%zu: errno=%d", path.c_str(), got, file_size_, errno);
                delete[] buf;
                close();
                return false;
            }
            got += static_cast<size_t>(r);
        }
        mapped_ = buf;
        is_mmap_ = false;
    }
#else
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    file_size_ = static_cast<size_t>(f.tellg());
    f.seekg(0);
    auto* buf = new uint8_t[file_size_];
    if (!f.read(reinterpret_cast<char*>(buf), static_cast<std::streamsize>(file_size_))) {
        delete[] buf;
        return false;
    }
    mapped_ = buf;
    is_mmap_ = false;
#endif
    if (!parse_header()) {
        PVOX_LOGE("pvox parse_header(%s) failed (size=%zu)", path.c_str(), file_size_);
        return false;
    }
    return true;
}

void PvoxFile::advise_dontneed() const {
#ifdef __linux__
    if (mapped_ && is_mmap_ && file_size_ > 0) {
        ::madvise(const_cast<uint8_t*>(mapped_), file_size_, MADV_DONTNEED);
    }
#endif
}

void PvoxFile::close() {
#ifdef __linux__
    if (mapped_) {
        if (is_mmap_) {
            ::munmap(const_cast<uint8_t*>(mapped_), file_size_);
        } else {
            delete[] mapped_;
        }
        mapped_ = nullptr;
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
#else
    delete[] mapped_;
    mapped_ = nullptr;
#endif
    is_mmap_ = false;
    file_size_ = 0;
    tensors_.clear();
    vocab_.clear();
    kv_meta_.clear();
}

bool PvoxFile::parse_header() {
    if (!mapped_ || file_size_ < 24) return false;
    if (std::memcmp(mapped_, "PVOX0001", 8) != 0) return false;

    BinReader r{mapped_ + 8, mapped_ + file_size_};
    uint32_t version = 0, num_kv = 0, num_vocab = 0, num_tensors = 0;
    if (!r.read_u32(version) || version != 1) return false;
    if (!r.read_u32(num_kv) || !r.read_u32(num_vocab) || !r.read_u32(num_tensors)) return false;

    for (uint32_t i = 0; i < num_kv; ++i) {
        std::string k, v;
        if (!r.read_str(k) || !r.read_str(v)) return false;
        kv_meta_[std::move(k)] = std::move(v);
    }

    vocab_.reserve(num_vocab);
    for (uint32_t i = 0; i < num_vocab; ++i) {
        std::string s;
        if (!r.read_str(s)) return false;
        vocab_.push_back(std::move(s));
    }

    tensors_.reserve(num_tensors);
    for (uint32_t i = 0; i < num_tensors; ++i) {
        TensorView tv;
        uint32_t dtype_u32 = 0, ndim = 0;
        if (!r.read_str(tv.name) || !r.read_u32(dtype_u32) || !r.read_u32(ndim)) return false;
        tv.dtype = static_cast<TensorDType>(dtype_u32);
        tv.shape.resize(ndim);
        for (uint32_t d = 0; d < ndim; ++d) {
            if (!r.read_i32(tv.shape[d])) return false;
        }
        if (!r.read_u64(tv.data_offset) || !r.read_u64(tv.data_bytes) ||
            !r.read_u64(tv.scale_offset) || !r.read_u64(tv.scale_bytes)) {
            return false;
        }
        if (tv.data_offset > file_size_ || tv.data_bytes > file_size_ - tv.data_offset ||
            tv.scale_offset > file_size_ || tv.scale_bytes > file_size_ - tv.scale_offset) {
            return false;
        }
        tv.base = mapped_;
        tensors_[tv.name] = std::move(tv);
    }
    return true;
}

const TensorView* PvoxFile::find(const std::string& name) const {
    auto it = tensors_.find(name);
    return (it == tensors_.end()) ? nullptr : &it->second;
}

const TensorView& PvoxFile::require(const std::string& name) const {
    const TensorView* tv = find(name);
    if (!tv) {
        throw std::runtime_error("Missing required tensor in .pvox: " + name);
    }
    return *tv;
}

int PvoxFile::get_int(const std::string& key, int fallback) const {
    auto it = kv_meta_.find(key);
    return (it == kv_meta_.end()) ? fallback : std::atoi(it->second.c_str());
}

std::string PvoxFile::get_str(const std::string& key, const std::string& fallback) const {
    auto it = kv_meta_.find(key);
    return (it == kv_meta_.end()) ? fallback : it->second;
}

}  // namespace pv
