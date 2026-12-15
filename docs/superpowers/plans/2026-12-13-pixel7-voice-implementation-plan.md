# Pixel 7 Pro Ultra-Fast On-Device Voice Dictation — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Empirically benchmark SOTA English streaming ASR models on the user's Pixel 7 Pro (Tensor G2), build the fastest possible bare-metal C++20 ARMv8.2-A NEON (`sdot` + `fp16`) inference engine for the winning architecture, and ship it inside a strictly offline Android floating-overlay dictation app that leaves Gboard completely untouched.

**Architecture:** Two-phase empirical systems project. Phase 1 constructs a deterministic mixed-speech eval suite (real human + Indian English + tech TTS + noisy clips) and benchmarks Moonshine v2 Streaming Medium/Small and Parakeet TDT 0.6B v2 / Realtime EOU 120M directly on the Pixel 7 Pro over TLS Wi-Fi ADB, then builds a zero-allocation, memory-mapped (`.pvox`) C++20 NEON `sdot`/`fp16` engine pinned to Tensor G2's `cpu4..7` (2× A78 + 2× X1) cores (with a Mali-G710 Vulkan FP16 probe if encoder-bound). Phase 2 wraps `libpixelvoice.so` + low-latency native `AAudio` capture in an Android 17 (SDK 37) offline APK featuring a draggable floating mic pill (`AccessibilityService` append-only injection) plus an automatic 1-tap Gboard-matched Voice-Only IME fallback (`WRITE_SECURE_SETTINGS`).

**Tech Stack:** C++20, ARMv8.2-A NEON intrinsics (`+dotprod+fp16`), Android NDK r27c, CMake + Ninja, ONNX Runtime Android `arm64-v8a` (Phase 1 baseline), Vulkan 1.4 compute (optional probe), Python 3.12 (`uv`, `safetensors`, `numpy`, `onnxruntime`, `jiwer`, `soundfile`), Kotlin + Android SDK 37 + Gradle, `AAudio`, TLS Wi-Fi ADB.

**Spec:** [2026-12-13-pixel7-voice-dictation-design.md](../specs/2026-12-13-pixel7-voice-dictation-design.md)

## Global Constraints
- Target silicon: Pixel 7 Pro (`cheetah`), Android 17 (SDK 37), `arm64-v8a`, `-march=armv8.2-a+dotprod+fp16` (no `i8mm`/`bf16`/`sve`).
- Compute thread affinity strictly pinned to `cpu4..7` (`0xF0` = 2× A78 + 2× X1); never run compute threads on `cpu0..3` (A55).
- Hard gates: chunk p95 ≤ 100 ms (or finalization ≤ 250 ms for chunked models), RTF ≤ 0.35, 60 s thermal slowdown ≤ 15%, Peak RSS ≤ 450 MB (or ≤ 700 MB exception only if ≥ 1.5% WER better on real+Indian English with 3-min idle `munmap`).
- Custom NEON engine numerical gate: cosine similarity ≥ 0.999 vs FP32 reference per kernel; end-to-end WER delta ≤ +0.3% absolute.
- Android app strictly offline: **zero `INTERNET` permission** in `AndroidManifest.xml`; built-in Pixel 7 Pro mic only (no Bluetooth SCO/LE routing); pure punctuated raw ASR output (no LLM rewriter).
- ADB security: TLS Wireless Debugging strictly over private hotspot `192.168.137.0/24`; never `adb tcpip 5555`.

## Review Focus
1. **Stale/rotated Wi-Fi ADB port mid-run:** TLS Wireless Debugging rotates ports when toggled/slept; `scripts/adb_pixel.ps1` must auto-discover live `_adb-tls-connect._tcp` endpoints via mDNS and verify device responsiveness before running benchmarks (tested in Task 1).
2. **Silent / pure-noise audio chunks causing decoder hallucination loops:** Streaming encoder-decoder models (Moonshine) can emit repetitive tokens on pure silence if KV state isn't gated by VAD or max-token cap; test silent + fan-noise-only clips in Tasks 3 & 4 to guarantee empty output and bounded decode steps.
3. **Long continuous utterance (>30 s) exceeding sliding-window / KV-cache ring bounds:** Verify static KV/window ring buffer wraparound and segment reset cleanly on a 60 s continuous audio stream without out-of-bounds reads or latency blowup (tested in Task 4).
4. **Floating pill text injection into pre-populated EditText with mid-string cursor:** Ensure `AccessibilityService` preserves text before and after the cursor selection rather than overwriting the whole field (tested in Task 5 & 6).
5. **Blocked Accessibility field (e.g., Termux / read-only node) fallback:** Verify restricted field detection cleanly invokes `WRITE_SECURE_SETTINGS` IME switch to Voice-Only IME and restores Gboard via `switchToPreviousInputMethod()` on stop (tested in Task 5 & 6).

---

### Task 1: Repo, Android NDK r27c, & Pixel 7 Pro ADB Cross-Compile Harness

**Files:**
- Create: `scripts/adb_pixel.ps1`
- Create: `bench/smoke_g2.cpp`
- Create: `bench/CMakeLists.txt`

**Interfaces:**
- Produces: `scripts/adb_pixel.ps1` (`Get-PixelSerial`, `Invoke-PixelShell`, `Push-PixelFile`), NDK r27c at `%LOCALAPPDATA%\Android\Sdk\ndk\27.2.12479018`, verified `aarch64-linux-android31-clang++` build of ARMv8.2-A `+dotprod+fp16` binaries.

- [ ] **Step 1:** Initialize git repo in `<repo-root>`, add `.gitignore` (ignoring model weights, `.venv`, build dirs, APK artifacts), and commit the design spec + plan.
- [ ] **Step 2:** Download & extract Android NDK r27c (Windows x86_64) into `%LOCALAPPDATA%\Android\Sdk\ndk\27.2.12479018` and verify `aarch64-linux-android31-clang++ --version`.
- [ ] **Step 3:** Create `scripts/adb_pixel.ps1` that connects to the live Pixel 7 Pro TLS endpoint on `192.168.137.0/24` (via mDNS or explicit port fallback) and handles Windows adb daemon lifecycle cleanly.
- [ ] **Step 4:** Write `bench/smoke_g2.cpp` that verifies `sched_setaffinity(0xF0)` pins threads to `cpu4..7`, executes `vdotq_s32` (`sdot`) and `vfmaq_f16` (`fp16`) micro-loops, and prints achieved GOPS + `VmHWM`.
- [ ] **Step 5:** Cross-compile `smoke_g2` with NDK r27c (`-O3 -march=armv8.2-a+dotprod+fp16`), push to `/data/local/tmp/asr_bench/smoke_g2` on Pixel 7 Pro, execute, and verify exit code 0 + valid GOPS output.
- [ ] **Step 6:** Commit Task 1 files.

---

### Task 2: Deterministic Mixed Speech Eval Suite & Scoring Harness

**Files:**
- Create: `tools/pyproject.toml`
- Create: `tools/build_eval_suite.py`
- Create: `tools/score_eval.py`
- Create: `tools/tests/test_score_eval.py`

**Interfaces:**
- Produces: `eval_suite/manifest.jsonl` (30+ clips, 16 kHz mono PCM WAVs across `human_clean`, `human_other`, `indian_en`, `tech_tts`, `noisy`, plus `silence_only` anti-hallucination clip and `long_60s` thermal clip), pushed to `/data/local/tmp/asr_bench/eval/`; `score_eval.py` computing bucket WER, combined score, punctuation F1, and Section 5.3 gate pass/fail.

- [ ] **Step 1:** Create Python 3.12 `uv` venv in `tools/.venv` with `numpy`, `scipy`, `soundfile`, `jiwer`, `huggingface_hub`, `onnxruntime`, `safetensors`, `edge-tts`, `pytest`.
- [ ] **Step 2:** Write `tools/tests/test_score_eval.py` testing WER normalization, bucket aggregation, 50/50 combined score, punctuation F1, and hard-gate pass/fail logic (including the 450–700 MB accuracy exception rule).
- [ ] **Step 3:** Implement `tools/score_eval.py` and verify `pytest tools/tests/test_score_eval.py` passes.
- [ ] **Step 4:** Implement and run `tools/build_eval_suite.py` to fetch real LibriSpeech `test-clean`/`test-other` + Indian-English `en_in` clips, synthesize tech/jargon/numbers/fast-rate TTS clips, mix 12 dB SNR fan/ambient noise clips, plus a 3 s silence clip and 60 s continuous speech clip. Verify every WAV is 16 kHz mono 16-bit PCM.
- [ ] **Step 5:** Push `eval_suite/` to `/data/local/tmp/asr_bench/eval/` on Pixel 7 Pro via ADB and verify file count/checksums.
- [ ] **Step 6:** Commit Task 2 files.

---

### Task 3: Phase 1 On-Device Multi-Model Bake-Off (Pixel 7 Pro Baselines)

**Files:**
- Create: `tools/download_models.py`
- Create: `bench/ort_bench.cpp`
- Create: `bench/CMakeLists.txt` (updated)
- Create: `tools/run_bakeoff.py`
- Create: `docs/benchmarks/phase1-bakeoff.md`

**Interfaces:**
- Consumes: `/data/local/tmp/asr_bench/eval/manifest.jsonl`, `score_eval.py`.
- Produces: On-device JSON benchmark results + `docs/benchmarks/phase1-bakeoff.md` comparing `moonshine-streaming-medium` (INT8), `moonshine-streaming-small` (INT8), `parakeet-tdt-0.6b-v2` (INT8 + Q4 probe), and `parakeet-realtime-eou-120m` (INT8) on Pixel 7 Pro, plus host reference accuracy and empirical winner selection.

- [ ] **Step 1:** Download ONNX Runtime Android `arm64-v8a` prebuilt C++ headers + `libonnxruntime.so` into `third_party/onnxruntime-android/`.
- [ ] **Step 2:** Write and run `tools/download_models.py` to fetch candidate ONNX models + `moonshine-ai/moonshine-streaming-medium` raw `safetensors` + tokenizers into `models/` (gitignored), inspecting exact tensor names/shapes.
- [ ] **Step 3:** Implement `bench/ort_bench.cpp` supporting:
  - Moonshine v2 incremental streaming split graphs (`frontend`, `encoder`, `adapter`, `cross_kv`, `decoder_kv`) with 80–160 ms chunk streaming, max-token silence guard, and `cpu4..7` affinity pinning
  - Parakeet TDT / EOU transducer streaming/chunked runner (mel-filterbank frontend + encoder + decoder + joiner) with `cpu4..7` affinity pinning
  - Telemetry: per-clip transcript, TTFW (ms), chunk p50/p95 (ms), finalization (ms), RTF, `VmHWM` Peak RSS (MB), and 60 s thermal slowdown + `/sys/class/thermal` temp delta
- [ ] **Step 4:** Cross-compile `ort_bench`, push binary + models to `/data/local/tmp/asr_bench/` on Pixel 7 Pro, and run `tools/run_bakeoff.py` across all candidates on the full eval suite (including silence anti-hallucination and 60 s thermal test).
- [ ] **Step 5:** Score all transcripts with `tools/score_eval.py`, write `docs/benchmarks/phase1-bakeoff.md`, and lock the empirical Phase 1 winner for bare-metal kernel optimization.
- [ ] **Step 6:** Commit Task 3 code and benchmark report.

---

### Task 4: Bare-Metal Tensor G2 C++20 / ARMv8.2-A NEON (`sdot` + `fp16`) Engine (`libpixelvoice`)

**Files:**
- Create: `tools/convert_pvox.py`
- Create: `engine/include/pixelvoice/engine.h`
- Create: `engine/src/pvox_loader.h`, `engine/src/pvox_loader.cpp`
- Create: `engine/src/thread_pool.h`, `engine/src/thread_pool.cpp`
- Create: `engine/src/kernels_neon.h`, `engine/src/kernels_neon.cpp`
- Create: `engine/src/model_runner.cpp`
- Create: `engine/src/vulkan_probe.cpp` *(conditional: only if encoder is bottleneck)*
- Create: `engine/tests/test_kernels.cpp`
- Create: `engine/CMakeLists.txt`
- Create: `docs/benchmarks/phase1-custom-kernels.md`

**Interfaces:**
- Consumes: Winning model's raw weights (`safetensors`) and tokenizer.
- Produces: `.pvox` quantized packed weight binary (`Q8_0` and `Q4_0` variants), `libpixelvoice.so` with C API (`pv_create`, `pv_reset`, `pv_feed_audio`, `pv_poll_partial`, `pv_finalize`, `pv_destroy`), verified on Pixel 7 Pro with kernel unit tests + full eval suite benchmark proving speedup vs ONNX Runtime.

- [ ] **Step 1:** Write `tools/convert_pvox.py` to convert the winning model's `safetensors` into 64-byte-aligned memory-mapped `.pvox` format with pre-interleaved (packed) `Q8_0` (32-elem blocks) and `Q4_0` (packed nibbles + FP16 scale) linear weights + FP16 embeddings/convs/norms + embedded tokenizer table.
- [ ] **Step 2:** Write `engine/tests/test_kernels.cpp` testing every custom kernel against pure FP32 reference implementations:
  - `gemv_q8_0_q8_0_sdot` & `gemm_q8_0_q8_0_sdot` (cosine sim ≥ 0.9999)
  - `gemv_q4_0_q8_0_sdot` & `gemm_q4_0_q8_0_sdot` (cosine sim ≥ 0.995)
  - `rmsnorm_quantize_q8_0_fused`, `rope_inplace_f32`, `swiglu_f32`, `conv1d_f16`, `sdpa_sliding_window_f16`
  - Silence anti-hallucination guard & 60 s ring-buffer wraparound test
- [ ] **Step 3:** Implement `engine/src/thread_pool.cpp` (4-thread pool pinned to `cpu4..7` with `0xF0` affinity, spin-then-futex wake, X1-weighted work partitioning) and `engine/src/kernels_neon.cpp` (hand-tuned ARMv8.2-A `vdotq_s32` 4×1/4×4 unrolled micro-kernels, `vfmaq_f16` attention/conv, fused L1 RMSNorm+quantize).
- [ ] **Step 4:** Cross-compile `test_kernels`, run on Pixel 7 Pro via ADB, and verify 100% pass with tight FP32 agreement.
- [ ] **Step 5:** Implement `engine/src/pvox_loader.cpp` (`mmap` loader) and `engine/src/model_runner.cpp` (zero-alloc static arena, sliding-window encoder + KV-cached decoder / transducer runner matching exact numerical trace of PyTorch/ONNX reference) + C API in `engine/include/pixelvoice/engine.h`.
- [ ] **Step 6:** Run native `pv_bench` on Pixel 7 Pro across the entire eval suite + 60 s thermal stress test (`Q8_0` and `Q4_0`), profile per-layer timings (frontend, encoder, cross-KV, decoder), and iterate on hotspot kernels (including Mali-G710 Vulkan FP16 probe if encoder dominates >60% and exceeds budget) until latency, WER delta (≤ +0.3%), RAM, and thermal gates are crushed.
- [ ] **Step 7:** Document exact ONNX vs. Custom NEON `Q8_0`/`Q4_0` speedup in `docs/benchmarks/phase1-custom-kernels.md` and commit.

---

### Task 5: Android Live Dictation App (`PixelVoice`) — Native Audio, Floating Pill, & Voice-Only IME

**Files:**
- Create: `android/settings.gradle.kts`, `android/build.gradle.kts`, `android/gradle.properties`
- Create: `android/app/build.gradle.kts`
- Create: `android/app/src/main/AndroidManifest.xml` *(zero `INTERNET` permission)*
- Create: `android/app/src/main/cpp/CMakeLists.txt`, `android/app/src/main/cpp/jni_bridge.cpp`, `android/app/src/main/cpp/aaudio_capture.cpp`
- Create: `android/app/src/main/java/com/pixelvoice/engine/VoiceEngine.kt`
- Create: `android/app/src/main/java/com/pixelvoice/overlay/FloatingPillService.kt`
- Create: `android/app/src/main/java/com/pixelvoice/overlay/DictationTileService.kt`
- Create: `android/app/src/main/java/com/pixelvoice/accessibility/DictationAccessibilityService.kt`
- Create: `android/app/src/main/java/com/pixelvoice/ime/VoiceOnlyImeService.kt`
- Create: `android/app/src/main/java/com/pixelvoice/ui/MainActivity.kt`
- Create: `android/app/src/main/java/com/pixelvoice/ui/SmokeTestActivity.kt`
- Create: `android/app/src/test/java/com/pixelvoice/accessibility/TextInsertionTest.kt`

**Interfaces:**
- Consumes: `engine/` (`libpixelvoice`) compiled into APK `arm64-v8a` JNI library + `.pvox` weight file.
- Produces: Installable release/debug `arm64-v8a` APK (`com.pixelvoice`) with zero `INTERNET` permission, `AAudio` built-in mic streaming, draggable floating mic pill + Quick Settings tile, cursor-preserving `AccessibilityService` injector, and 1-tap `WRITE_SECURE_SETTINGS` Voice-Only IME fallback that snaps back to Gboard.

- [ ] **Step 1:** Scaffold Gradle Kotlin Android project (`compileSdk = 37`, `targetSdk = 36/37`, `minSdk = 31`, `abiFilters += "arm64-v8a"`, JDK 21) with Gradle wrapper and link `engine/` via `externalNativeBuild.cmake`.
- [ ] **Step 2:** Write unit tests (`TextInsertionTest.kt`) covering mid-string cursor preservation, empty field insertion, space-joining between clauses, and blocked-node fallback trigger.
- [ ] **Step 3:** Implement native `aaudio_capture.cpp` (`AAUDIO_PERFORMANCE_MODE_LOW_LATENCY`, `AAUDIO_INPUT_PRESET_VOICE_RECOGNITION`, built-in phone mic, 16 kHz mono, lock-free SPSC ring buffer) + `jni_bridge.cpp` (including a debug/test WAV-feed hook for automated end-to-end ADB testing and 10-min/3-min idle `munmap` lifecycle).
- [ ] **Step 4:** Implement `DictationAccessibilityService.kt` (cursor-preserving append-only injection + blocked-field detection + `WRITE_SECURE_SETTINGS` 1-tap switch to `VoiceOnlyImeService`), `FloatingPillService.kt` (draggable Material You dark pill with live waveform + live partial preview inside pill + Stop/Cancel/Backspace + `FOREGROUND_SERVICE_TYPE_MICROPHONE`), `DictationTileService.kt`, and `VoiceOnlyImeService.kt` (Gboard-matched dark voice sheet with `InputConnection.setComposingText`/`commitText` + automatic `switchToPreviousInputMethod()` snap-back to Gboard).
- [ ] **Step 5:** Implement `MainActivity.kt` (clean permission onboarding checklist + model status + live self-test button) and `SmokeTestActivity.kt` (dedicated pre-populated `EditText` target for automated ADB verification).
- [ ] **Step 6:** Run unit tests (`./gradlew testDebugUnitTest`) and assemble release/debug APK (`./gradlew assembleRelease`), then verify `aapt2 dump permissions` reports **zero `INTERNET` permission**.
- [ ] **Step 7:** Commit Task 5 files.

---

### Task 6: On-Device APK Deployment, End-to-End ADB Verification, & Final Report

**Files:**
- Create: `scripts/install_pixelvoice.ps1`
- Create: `docs/benchmarks/final-report.md`

**Interfaces:**
- Produces: Installed `com.pixelvoice` APK + `.pvox` weights on the Pixel 7 Pro, granted `WRITE_SECURE_SETTINGS` + permissions, verified end-to-end ADB injection test passing, and final concise report.

- [ ] **Step 1:** Write and run `scripts/install_pixelvoice.ps1` to install the APK on the Pixel 7 Pro via ADB, push the winning `.pvox` weights into app-private storage, grant `android.permission.WRITE_SECURE_SETTINGS` and `RECORD_AUDIO`, and verify installation.
- [ ] **Step 2:** Run automated end-to-end ADB smoke test: launch `SmokeTestActivity`, trigger the debug WAV-feed dictation intent through `FloatingPillService` → `libpixelvoice.so` → live text injection into `EditText` (testing mid-string cursor insertion), and assert via `uiautomator dump` / test broadcast that the exact transcribed text landed in the field within latency budget.
- [ ] **Step 3:** Compile `docs/benchmarks/final-report.md` summarizing all measured Pixel 7 Pro numbers (ONNX baselines vs custom ARMv8.2-A NEON engine across WER, TTFW, chunk p50/p95, RTF, Peak RSS, 60 s thermals) + exact setup steps for the user (enabling Overlay + Accessibility once in Settings, plus reminder to turn off Wireless Debugging).
- [ ] **Step 4:** Final git commit and present concise mobile-friendly results to the user.
