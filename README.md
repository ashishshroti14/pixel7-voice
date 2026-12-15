# PixelVoice — Bare-Metal ARMv8.2-A NEON Offline Voice Dictation for Pixel 7 Pro

A **100% offline, UPI/banking-safe** Android voice dictation engine and minimal Voice IME built from scratch in **C++20 + ARMv8.2-A NEON (`+dotprod+fp16`) intrinsics** with **zero third-party ML frameworks** (no PyTorch, no ONNX Runtime, no TFLite, no llama.cpp, no FFTW).

All four supported speech architectures (**NVIDIA Parakeet TDT 0.6B v2**, **Moonshine v2**, **Whisper**, and **Qwen3-ASR**) compile into a single **`1.41 MB`** stripped Cortex-X1-tuned ThinLTO ARM64 library (`libpixelvoice_jni.so`) that hits **`397.1 GOPS`** on Google Tensor G2's 4-core (`2× Cortex-X1 + 2× Cortex-A78`) INT8 `SDOT` pipeline.

---

## Highlights

- **Strict Offline & UPI-Safe Security Model:**
  - Only two Android permissions: `RECORD_AUDIO` and `VIBRATE`.
  - **Zero `INTERNET` permission** (enforced at build time via `aapt2` security gate).
  - **Zero `AccessibilityService`** and **zero `SYSTEM_ALERT_WINDOW`** overlays — passes strict Indian UPI / banking app anti-fraud checks while leaving Gboard untouched as your default keyboard.
- **Minimal Material You Voice Dock (~136 dp):**
  - Centered voice-reactive breathing Mic Orb with a circular auto-stop countdown arc (`2.5s` / `4s` / `Manual`) that commits cleanly and snaps straight back to Gboard automatically.
  - Synchronized `onMicReady()` haptic cue (prevents dropped opening words while `AAudio` warms up).
  - Context-aware punctuation (automatically strips trailing periods in Search/URL/short single-line fields).
  - 1-tap Undo Last Sentence (`↶`), 1-letter tap/hold-repeat Backspace (`⌫`), smart Send/Enter (`↵`), and conservative sub-millisecond filler-word cleanup (`uh`, `um`, `erm`, stutters).
- **Bare-Metal Tensor G2 NEON Engine (`engine/`):**
  - Custom 64-byte-aligned `.pvox` binary format `mmap`'d straight from F2FS flash (`MADV_SEQUENTIAL` + `MADV_DONTNEED` idle eviction via `pv_trim_memory`).
  - Tensor G2 flagship `Q4_0_K4X4` 4×4 K-interleaved signed int4 `vdotq_laneq_s32` GEMM/GEMV micro-kernel (8-way SDOT ILP, packed `MR=8` `X` panels, `MC=32/KC=1024` L1D blocking, **`397.1 GOPS`** measured on `[4096×1024, M=96]`).
  - Time-tiled HWC 2D conv subsampling (`kTileH3=16`, drops Peak RSS from `573 MB` → **`377 MB`**), fused QKV (`[3072, 1024]`), precomputed static FP16 `pos_proj_f16` (zero runtime `sa_pos` GEMM), fused in-register `S@V → Q8_0`, fused layer-boundary norms, incremental log-Mel cache, and timestamp-guided Local-Agreement-2 sliding window (`O(L)` 60s+ monologues).
  - Adaptive `cntvct_el0` work-stealing `ThreadPool` pinned to Tensor G2's **2× Cortex-X1 (`cpu6..7`) + 2× Cortex-A78 (`cpu4..5`)**, excluding Cortex-A55 (`cpu0..3`).
  - Native `AAudio` capture (disconnect callback + 16 kHz validation) + 480 ms circular pre-roll + 80 Hz HPF + soft-ceiling AGC + speech-frozen adaptive VAD.

---

## Pixel 7 Pro On-Device Benchmarks (35-Clip Suite, Tensor G2)

Full reports: [`docs/benchmarks/final-report.md`](docs/benchmarks/final-report.md) and [`docs/benchmarks/tier2-bakeoff.md`](docs/benchmarks/tier2-bakeoff.md).

| Engine (Pixel 7 Pro, `cpu4..7`) | Overall WER | Chunk p95 | Finalize p50 | RTF | Peak RAM |
|---|---:|---:|---:|---:|---:|
| **Parakeet TDT 0.6B v2 (Tensor G2 `Q4_0_K4X4` + Tiled Streaming, shipped)** | **9.44%** (`8.67%` on `q4_0` weights) | **230.9–266.8 ms** | **282.1 ms** (`162–385 ms` live) | **0.204–0.262** (`0.342` on 62s soak) | **377.3 MB** |
| Parakeet TDT 0.6B v2 (Prior v1 Tensor G2 NEON `Q4_0`) | 8.86% | 252.1 ms | 582.0 ms (`164–420 ms` live) | 0.354 (`0.807` on 62s soak) | 573.3 MB |
| Parakeet TDT 0.6B v2 (Prior Generic NEON `Q4_0`) | 8.86% | 289.8 ms | 715.0 ms | 0.406 | 554.6 MB |
| Moonshine v2 Medium (Our NEON `Q4_0`) | 10.79% | 87.9 ms | 128.9 ms | 0.208 | 344.7 MB |
| Parakeet TDT 0.6B v2 (ONNX Runtime 1.32 INT8) | 9.06% | 1,655.8 ms | 763.2 ms | 0.440 | 1,136.3 MB |
| Whisper Large-v3-Turbo (Our NEON `Q4_0`) | 26.40% | — | 3.5–14.5 s | 1.075 | 619.9 MB |

- **62-second continuous monologue (`thermal_60s`):** `RTF 0.342` (2.36× faster than prior `0.807`), `245.7 ms` finalize (6.16× faster than prior `1,514 ms`), **zero dropped sentences & zero duplicate words**.

---

## Repository Structure

```text
engine/
  include/pixelvoice/engine.h   # C ABI
  src/kernels_neon.{h,cpp}      # ARMv8.2-A NEON Q4_0/Q8_0 SDOT GEMM/GEMV + FP16 SDPA
  src/thread_pool.{h,cpp}       # Lock-free chunk-stealing pool pinned to cpu4..7
  src/audio_preproc.h           # 480ms pre-roll, 80Hz HPF, AGC, adaptive VAD
  src/mel_frontend.h            # Radix-2 FFT + NeMo & Whisper Mel extractors
  src/pvox_loader.{h,cpp}       # 64B-aligned zero-copy mmap .pvox loader
  src/parakeet_runner.cpp       # NVIDIA Parakeet TDT 0.6B v2 FastConformer + LSTM + TDT
  src/model_runner.cpp          # Moonshine v2 Streaming backend + pv_create dispatcher
  src/whisper_runner.cpp        # Generic Whisper (Base/Small/Medium/Large-v3-Turbo)
  src/qwen3_asr_runner.cpp      # Experimental Qwen3-ASR (Srota Hinglish) backend
  src/devanagari_romanizer.h    # <0.02ms Devanagari -> Roman Hinglish transliterator
android/
  app/src/main/cpp/             # Native AAudio capture + JNI bridge
  app/src/main/java/com/pixelvoice/
    engine/VoiceEngine.kt       # Single-model F2FS extraction, lifecycle & live mic loop
    ime/VoiceOnlyImeService.kt  # Minimal Material You auto-stop Voice Dock
    ime/BreathingOrbView.kt     # Voice-reactive orb + circular countdown arc
    ime/ImeTextHelper.kt        # Context-aware punctuation, filler cleaner & word delete
tools/
  convert_parakeet_pvox.py      # Clean FP32 ONNX -> Q4_0 .pvox packer
  convert_whisper_pvox.py       # Whisper safetensors -> Q4_0 .pvox packer
  convert_qwen3_asr_pvox.py     # Qwen3-ASR BF16 safetensors -> Q4_0 .pvox packer
  convert_pvox.py               # Moonshine v2 -> Q4_0/Q8_0 .pvox packer
```

---

## Building From Source

1. Pack the model weights into `.pvox` (not tracked in git):
   ```bash
   python tools/convert_parakeet_pvox.py --model-dir <parakeet_fp32_dir> --out android/app/src/main/assets/pixelvoice.pvox --quant q4_k4x4
   ```
2. Compile `libpixelvoice_jni.so` (NDK r27c, `-march=armv8.2-a+dotprod+fp16`), run Kotlin unit tests, assemble release APK, and run the offline/UPI-safe permission gate:
   ```powershell
   .\scripts\build_apk.ps1
   ```
3. Install onto a Pixel 7 Pro via TLS Wireless Debugging:
   ```powershell
   .\scripts\install_pixelvoice.ps1
   ```

---

## License & Attribution

- Source code: **Apache License 2.0** ([`LICENSE`](LICENSE)).
- Pre-trained model weights (e.g., NVIDIA Parakeet TDT 0.6B v2, **CC-BY-4.0**) are not committed to this repository; see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
