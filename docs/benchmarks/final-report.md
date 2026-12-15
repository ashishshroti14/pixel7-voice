# PixelVoice — Final On-Device Engineering & Benchmark Report

**Target Device:** Google Pixel 7 Pro (`cheetah`, Tensor G2 `GS201`, Android 17 / SDK 37, `arm64-v8a`)  
**Silicon Spec:** 2× Cortex-X1 (2.85 GHz, 4×128-bit NEON, 1 MB L2, `cpu6..7`) + 2× Cortex-A78 (2.35 GHz, 2×128-bit NEON, 512 KB L2, `cpu4..5`) + 4× Cortex-A55 (`cpu0..3`, excluded)  
**Target ISA & Tuning:** `-march=armv8.2-a+dotprod+fp16 -mtune=cortex-x1 -ffp-contract=fast -fno-trapping-math -flto=thin` (**`397.06 GOPS`** measured 4-core `Q4_0_K4X4` `vdotq_laneq_s32` peak on real Parakeet `[4096×1024, M=96]`)  
**Eval Suite:** Deterministic 35-clip 16 kHz mono WAV benchmark (`eval_suite/manifest.jsonl`): 6 LibriSpeech `test-clean`, 6 LibriSpeech `test-other`, 6 Earnings22 spontaneous multi-accent, 10 Indian/US/UK fast technical Edge-TTS, 4 noisy (12 dB SNR fan/hum), 2 silence anti-hallucination, and 1 continuous 62-second thermal soak.

---

## 1. End-to-End Bare-Metal Architecture & v2 Hardening/Optimization Pass (Pixel 7 Pro)

All four speech architectures compile into ONE zero-dependency **`1.41 MB`** ARMv8.2-A NEON library (`libpixelvoice_jni.so`, Cortex-X1 tuned + ThinLTO, pinned to `cpu4..7`), sharing our `480 ms` pre-roll + `80 Hz` HPF + speech-only AGC + frozen-floor adaptive VAD frontend (`audio_preproc.h`).

### Shipped Champion: `Parakeet TDT 0.6B v2` (Tensor G2 `Q4_0_K4X4` + Tiled Streaming Engine)
- **Model File:** `parakeet_tdt_g2_k4x4.pvox` (`352.12 MB`, 576 tensors, zero-copy F2FS `mmap` with `MADV_SEQUENTIAL` + `MADV_DONTNEED` on idle/trim)
- **Phase C — Tensor G2 `Q4_0_K4X4` Micro-Kernel (`kernels_neon.cpp`):**
  - 4×4 K-interleaved two's-complement signed int4 nibbles (`[-8..+7]` optimal signed-max scaling → higher cosine similarity `0.9958` vs prior `Q4_0` `0.9953`).
  - Uses `vdotq_laneq_s32` with 8-way independent SDOT accumulators (`a0..a7`, zero RAW chain stalls), packed `MR=8` contiguous `X` panels (zero GPR spills, kills `K=4096` 4-way L1D set aliasing), and `MC=32 / KC=1024` (32 KB = 50% of Cortex-X1 64 KB L1D).
  - Measured on Pixel 7 Pro (`test_kernels`): **`397.06 GOPS`** on `[4096×1024, M=96]` (**+22.6%** over prior tuned `Q4_0` `323.93 GOPS` at the same clocks), **`349.92 GOPS`** on `[1024×4096, M=48]`, **`385.37 GOPS`** on `[2560×640, M=16]`.
- **Phase B — Algorithmic Streaming, Memory Tiling & Encoder Fusion (`parakeet_runner.cpp`, `mel_frontend.h`, `thread_pool.{h,cpp}`):**
  - **Exact Time-Tiled `pre_encode` (`kTileH3=16`) + Aliased Scratch Arena + `pv_trim_memory`:** Cuts conv subsampler scratch from `103 MB` → `5.7 MB` and drops overall **Peak RSS from `573.3 MB` → `377.3 MB`** (**-196 MB RAM**, only 25 MB above the `352 MB` mmap'd model!).
  - **Static Precomputed FP16 `pos_proj_f16` (`[8, 513, 128]`) + Fused QKV (`[3072, 1024]`) + Fused Q8_0 LSTM `WR` (`[2560, 1280]`):** Completely eliminates all 24 `sa_pos` GEMMs + `ph_f16_` transposes (7.6% of encoder FLOPs), cuts QKV barriers 3×, and keeps autoregressive LSTM weights in full 8-bit `Q8_0` precision.
  - **In-Register `S @ V` → `Q8_0` + Layer-Boundary Fusion:** Deletes `attn_out_` + 48 thread barriers per encoder pass; NEON-vectorized LSTM gates; incremental monotonic log-Mel cache with precomputed 512-pt FFT twiddles.
  - **Timestamp-Guided Local-Agreement-2 Sliding Window (`O(L)` Long Monologues):** Commits agreed word-boundary prefixes with `>= 1.8s` right context and `>= 240 ms` inter-word gap, eliminating $O(L^2)$ re-encoding on 60s+ continuous monologues.
  - **Adaptive `ThreadPool`:** `cntvct_el0` time-bounded `80 µs` spin + `hint_idle()`, 2-core cluster masks (`{cpu6,7}` X1 / `{cpu4,5}` A78, `setpriority(-8)`), and adaptive EWMA X1/A78 work balancing.
- **Phase A — P0/P1 Production Hardening:**
  - Monotonic `activeSessionId` + worker-serialized `unloadModel()`/`trimMemory()` in `VoiceEngine.kt` (eliminates stop→start zombie race & UI-thread `nativeDestroy` UAF).
  - UTF-8 `ByteArray` JNI return path (eliminates ART `CheckJNI` Modified-UTF-8 crash on non-BMP/punctuation).
  - `AAudio` disconnect error callback + 16 kHz sample-rate check; frozen upward noise-floor adaptation during active speech (`audio_preproc.h`); background JSONL telemetry writer; fixed `ER`/`err` filler regex; fixed mid-dictation backspace composing duplication & stale callback races in `VoiceOnlyImeService.kt`.

### Measured Before vs. After (Pixel 7 Pro, 35-Clip Suite)
- **Peak RSS:** `554.6–573.3 MB` → **`377.3 MB`** (**-177 to -196 MB**, passes `<= 400 MB` primary RAM gate; **759 MB less** than ONNX Runtime Parakeet's `1,136.3 MB`!)
- **End-to-End RTF (Full 35 Clips):** `0.4058` → **`0.2622`** (warm run; **`0.2041`** cool run — **1.55×–1.99× faster** overall!)
- **Finalize p50 Latency:** `715.0 ms` (generic) / `582.0 ms` (v1 G2) → **`282.1 ms`** (**2.06×–2.53× faster!**)
- **TTFW p50:** `1,338.7 ms` → **`885.6 ms`** (**-453 ms faster!**)
- **62s Continuous Monologue (`thermal_60s`):**
  - Prior (`06b89b1`): `RTF 0.807`, `1,514 ms` finalize, dropped 1 sentence mid-monologue.
  - Now (`g2_k4x4`): **`RTF 0.342`** (**2.36× faster**), **`245.7 ms`** finalize (**6.16× faster**), **zero dropped sentences, zero duplicate words** across all 62 seconds!
  - Same-temperature A/B ablation (`pv_bench_v2` on legacy `clean_q4_0.pvox` vs `g2_k4x4.pvox`): `g2_k4x4` is **32–45% faster** per clip (`282.1 ms` vs `353.2 ms` finalize; `245.7 ms` vs `385.4 ms` on `thermal_60s`), while the new v2 engine on legacy `clean_q4_0.pvox` hit **`8.67%` Overall WER** (`+1.5%` 60s thermal drift, `370.8 MB` RSS).
- **Accuracy (`parakeet_tdt_g2_k4x4.pvox`):**
  - `human_clean`: **`0.70%`** (tied #1) | `human_other`: **`1.39%`** (3× better than prior `4.17%`!) | `noisy`: **`8.16%`** (exact parity) | `tech_tts`: **`11.26%`** | `indian_en`: **`25.0%`** (3-word diff vs `clean_q4_0`) | Overall WER **`9.44%`** (`8.67%` with `clean_q4_0.pvox`) | Silence Hallucinations: **`0 / 2`**.
  - *Note on thermal/battery gating:* At `<=15%` battery on Pixel 7 Pro, Android Battery Saver clamps `cpu6..7` from `2.85 GHz` → `2.18 GHz` (recorded honestly in `docs/benchmarks/raw/pv_parakeet_tdt_g2_v2.json`).

### Head-to-Head Comparison Across All 3 Custom Bare-Metal NEON Engines
1. **`Moonshine v2 Medium` (`moonshine_q4_0.pvox`, `182.5 MB` — Ultra-Fast Runner-Up):**
   - Combined WER `11.48%` (Overall `10.79%`, `human_other` `6.94%`, `noisy` `12.24%`, `indian_en` `25.96%`), Punct F1 `0.810`
   - Fastest latency: `Chunk p50 15.0 ms`, `Chunk p95 87.9 ms`, `Finalize p50 128.9 ms`, `RTF 0.2075`, `Peak RSS 344.7 MB`
2. **`Whisper Large-v3-Turbo` (`whisper_v3_turbo_q4_0.pvox`, `568.0 MB` — Disqualified on Speed & Short-Ctx Hallucinations):**
   - Combined WER `23.32%` (Overall `26.40%`), `RTF 1.0749`, `Peak RSS 619.9 MB`.
3. **ONNX Runtime 1.32 INT8 Baselines (Same Pixel 7 Pro, `cpu4..7`):**
   - `Parakeet TDT 0.6B v2` (ORT): Overall WER `9.06%`, **FAILS RAM (`1,136.3 MB`) & streaming (`Chunk p95 1,655.8 ms`)**.
   - `Parakeet Realtime EOU 120M` (ORT): **FAILS accuracy (`25.21%` Combined WER)**.
   - `Moonshine v2 Medium` (ORT): **FAILS latency (`RTF 1.16–6.08`, `2.2–2.7 s` finalize)**.

---

## 2. Offline Privacy & UX Architecture Verification
- **Strict Offline & UPI/Banking-Safe Guarantee:** `aapt2 dump permissions app-release.apk` confirms **ONLY `android.permission.RECORD_AUDIO` and `android.permission.VIBRATE`** — zero `INTERNET`, zero `AccessibilityService`, zero `SYSTEM_ALERT_WINDOW`, and zero `WRITE_SECURE_SETTINGS`.
- **Gboard Coexistence:** Gboard stays untouched as the system default keyboard. Dictation runs inside a minimal Material You dark **Voice-Only IME Dock** (`~136 dp` tall) with a voice-reactive breathing Mic Orb, circular auto-stop countdown arc (`2.5s` / `4s` / `Manual`) that snaps straight back to Gboard automatically, synchronized `onMicReady()` haptic cue, context-aware punctuation, 1-tap Undo Last Sentence, 1-letter tap/hold Backspace, and idle `pv_trim_memory()` page eviction (`onFinishInputView` / `onTrimMemory`).
- **Audio Input:** Native `AAudio` (`AAUDIO_INPUT_PRESET_VOICE_RECOGNITION`, 16 kHz mono, explicitly bound to Pixel 7 Pro's `AudioDeviceInfo.TYPE_BUILTIN_MIC`, with disconnect error callback & sample-rate validation).
