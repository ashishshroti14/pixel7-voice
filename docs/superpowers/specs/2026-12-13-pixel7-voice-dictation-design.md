# Pixel 7 Pro Ultra-Fast On-Device Voice Dictation — Design Spec

**Date:** 2026-12-13  
**Target Device:** Google Pixel 7 Pro (`cheetah`), Android 17 (SDK 37), `arm64-v8a`  
**Project Root:** `<repo-root>`

---

## 1. Intent & Why

The user wants the **fastest and most accurate 100% offline live English voice dictation** possible on their Pixel 7 Pro for everyday text input across any app—without giving up their existing **Gboard** typing layout or relying on the internet.

Because real-world mobile performance depends heavily on how a specific model architecture interacts with Google Tensor G2's memory bandwidth, cache hierarchy, and big/mid/little core topology, we will **not** guess the fastest stack on paper. Instead, we will run an automated, hands-free **on-device benchmark bake-off over Wi-Fi ADB** using deterministic audio (real human speech + synthetic technical dictation + noisy clips), build custom Tensor G2 kernels for the winning architecture, and ship it inside a zero-network Android floating-overlay dictation app that leaves Gboard completely untouched.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- **Ultra-low live latency:** Word-by-word (or ultra-snappy) live streaming dictation with target **Time-to-First-Word (TTFW) ≤ 250 ms** and **streaming chunk p95 latency ≤ 100 ms** on Pixel 7 Pro.
- **High English accuracy:** Best-in-class on-device English WER (benchmarked against Whisper Large v3 host-side as a reference ceiling), covering general English, Indian-English accents, technical/programming vocabulary, numbers, and automatic punctuation & capitalization directly from raw ASR output (no separate post-processing/rewriter LLM stage).
- **Real Tensor G2 optimization:** Exploit Tensor G2's actual hardware capabilities (ARMv8.2-A `sdot` INT8 dot-product, native NEON `fp16`, big/mid core pinning, static memory arenas; plus Mali-G710 Vulkan FP16 where it empirically helps) and prove every speedup with on-device measurements.
- **Zero-touch Gboard coexistence:** Dictate directly into any app's active text field via a draggable floating mic overlay while Gboard stays completely untouched, with automatic 1-tap fallback to a Gboard-matched Voice-Only IME (via one-time ADB `WRITE_SECURE_SETTINGS` grant) for apps where Accessibility text injection is restricted.
- **100% offline & private:** The Android app requests **no `INTERNET` permission**; all audio stays in RAM and never touches the network.
- **Automated hands-free evaluation:** All model comparisons, kernel benchmarks, and WER/latency/thermal checks run automatically on the Pixel 7 Pro via ADB without manual voice recording.

### Non-Goals
- Rebuilding a full typing keyboard (Gboard swipe, autocorrect, emoji, clipboard, themes).
- Multilingual / Hindi / Hinglish code-switching (English-only scope for v1).
- Second-stage LLM text rewriting, spoken coding-syntax commands (e.g., turning *"camel case foo bar"* into `fooBar`), or spoken self-correction erasure.
- Bluetooth headset / earbud microphone capture (built-in Pixel 7 Pro mic only for v1 to keep 16 kHz audio clean and TTFW ≤ 250 ms).
- Long-form meeting transcription, speaker diarization, or audio file import UI.
- Cloud fallback or hybrid online/offline decoding.
- Supporting older 32-bit (`armeabi-v7a`) devices or non-Pixel SoCs (Qualcomm QNN / MediaTek NeuroPilot).

### Anti-Goals (Failure even if it technically works)
- **Slow 30-second batch feel:** Any pipeline that makes the user wait >500 ms after finishing a phrase before text appears fails the "live dictation" bar.
- **Thermal throttling / battery drain:** Running hot on Mali GPU or spinning all 8 cores continuously until clocks throttle down during a 2-minute dictation session.
- **Background OOM kills (`lmkd`):** Holding >700 MB permanently resident when Android's 12 GB RAM already has heavy app/swap pressure.
- **Overfitting to clean TTS:** Picking a winner purely on clean synthetic voices that then collapses on real accented or noisy human speech.
- **Breaking Gboard:** Forcing the user to abandon Gboard's typing layout.

---

## 3. Verified Hardware & Environment Constraints (Ground Truth)

Probed directly from a Pixel 7 Pro over TLS Wireless Debugging (`192.168.137.0/24`):
- **Device & OS:** Pixel 7 Pro (`cheetah`), **Android 17 (SDK 37)**, `arm64-v8a`.
- **SoC (Google Tensor G2) CPU Topology:**
  - `cpu0–3`: 4× Cortex-A55 (`0xd05`), max 1.803 GHz *(avoid for compute threads — causes straggler stalls)*
  - `cpu4–5`: 2× Cortex-A78 (`0xd41`), max 2.348 GHz *(mid compute cores)*
  - `cpu6–7`: 2× Cortex-X1 (`0xd44`), max 2.850 GHz *(prime compute cores)*
- **Verified CPU ISA Features:** `fp asimd aes pmull sha1 sha2 crc32 atomics fphp asimdhp asimdrdm lrcpc dcpop asimddp`
  - Has **ARMv8.2-A INT8 dot-product (`sdot`/`udot`)** and **native FP16 NEON (`fmla` fp16x8)**.
  - Does **NOT** have `i8mm`, `bf16`, or `sve`. Exact compiler target: `-march=armv8.2-a+dotprod+fp16`.
- **GPU:** ARM **Mali-G710 MP7** (`/vendor/lib64/hw/vulkan.mali.so`, **Vulkan 1.4**, native FP16 compute; `/vendor/lib64/libOpenCL-pixel.so` also present).
- **Edge TPU / NPU:** `/vendor/lib64/libedgetpu_*` are internal vendor/system services; no public third-party compiler exists for Tensor G2's TPU, and NNAPI is deprecated on Android 15+. We treat CPU NEON (big+mid cores) and Mali-G710 Vulkan as our real programmable accelerators.
- **Memory & Storage:** 11.47 GB RAM (active swap pressure observed in normal phone use → target resident working set **≤ 350 MB** for the winning streaming engine); 119 GB free on `/data`.
- **ADB Transport Constraint:** Strict TLS Wireless Debugging over a private Windows Mobile Hotspot (`192.168.137.0/24`). Never use legacy `adb tcpip 5555` or shared/public Wi-Fi. Turn off Wireless Debugging when finished.
- **Host Toolchain:** Windows 11 with `adb`, `cmake`, `ninja`, `git`, Python 3.11/3.12/3.14, `uv`, Android SDK (`build-tools` up to 36.0.0). Android NDK (r27+) and Gradle wrapper will be installed during implementation.

---

## 4. Approaches Considered & Selected

### Approaches Evaluated
1. **Moonshine v2 Streaming Medium (245M) + Custom C++20 ARMv8.2 NEON Engine**
   - Sliding-window streaming encoder + KV-cached decoder; ~6.6% Open ASR WER, true incremental streaming, ~160–250 MB RAM, cool thermals. Higher upfront C++ kernel effort.
2. **Parakeet TDT 0.6B v2 (600M) + Hybrid Mali-G710 Vulkan & NEON Engine**
   - FastConformer + TDT; ~6.0% Open ASR WER (highest raw English accuracy), but non-streaming natively (chunked VAD bursts), ~500–750 MB RAM, higher thermal/battery draw.
3. **Moonshine v2 Medium on Tuned ONNX Runtime / XNNPACK**
   - Fastest to ship, same accuracy, ~120–200 ms chunk latency, but leaves significant Tensor G2 speed and memory efficiency on the table.

*(Whisper was dropped because its fixed 30-second window makes it structurally poor for low-latency live dictation. Rebuilding a Gboard clone was dropped because it detracts from transcription speed and isn't needed.)*

### Selected Approach (User-Directed Benchmark-First Hybrid)
**Two-phase empirical engineering workflow:**
1. **Phase 1 (On-Device Multi-Model & Kernel Bake-Off):** Benchmark the top candidate models (`moonshine-streaming-medium`, `moonshine-streaming-small`, `parakeet-tdt-0.6b-v2`, and `parakeet-realtime-eou-120m`) head-to-head directly on the Pixel 7 Pro using a deterministic mixed speech eval suite. First establish clean tuned ONNX/XNNPACK baselines pinned to `cpu4..7`, then build and benchmark **custom C++20 ARMv8.2-A NEON (`sdot` + `fp16`) kernels** (and probe **Mali-G710 Vulkan FP16** if an encoder-heavy candidate wins) to push the winning architecture to the physical speed limit of Tensor G2.
2. **Phase 2 (Floating Overlay Android Dictation App):** Wrap the empirically fastest, highest-accuracy custom C++ engine into a lightweight, zero-internet Android app featuring a **draggable floating mic pill + `AccessibilityService` live text injection** (keeping Gboard 100% untouched) plus an optional 1-tap Gboard-matched **Voice-Only IME** fallback for apps that block Accessibility injection.

---

## 5. Detailed Design

### Phase 1: Automated On-Device Bake-Off & Custom Tensor G2 Kernels

#### 5.1 Deterministic Mixed Eval Suite
To avoid clean-TTS bias, we build a small, reproducible 16 kHz mono PCM WAV suite (~25–35 clips, ~3–5 minutes total audio) pushed to `/data/local/tmp/asr_bench/eval/`:
1. **Real Human Speech — Clean & Hard (~10 clips):** Slices from open English benchmarks (e.g., LibriSpeech `test-clean` and `test-other`).
2. **Real Indian-English Speech (~8 clips):** Clips from open Indian-English speech datasets (e.g., Google FLEURS `en_in` or equivalent open CC-BY/public corpus).
3. **Synthetic TTS Technical & Dictation Stress Suite (~10 clips):** Generated offline/via TTS across multiple voices & speaking speeds (1.0× and 1.35×) covering coding/engineering dictation (camelCase, flags, numbers, URLs, emails, punctuation, rapid self-corrections).
4. **Noisy Real-World Robustness (~5 clips):** Subset of the above mixed with realistic fan / AC / cafe ambient noise at ~10–15 dB SNR.

Every WAV is fed into each candidate engine as a **simulated live microphone stream** (80 ms / 160 ms PCM frames) via a native CLI harness (`asr_bench`) running on the Pixel 7 Pro over ADB.

#### 5.2 Candidate Models & Quantization
| Candidate | Params | Streaming Style | Quantization Targets |
| :--- | :--- | :--- | :--- |
| **Moonshine v2 Streaming Medium** | 245M | True incremental (sliding-window enc + KV dec) | INT8 (`Q8_0`), INT4 (`Q4_0`/hybrid) |
| **Moonshine v2 Streaming Small** | 123M | True incremental | INT8 (`Q8_0`) *(speed reference)* |
| **Parakeet TDT 0.6B v2** | 600M | VAD + local-agreement chunked re-decode | INT4 (`Q4_0`, RAM-compliant candidate) + INT8 *(unconstrained accuracy reference)* |
| **Parakeet Realtime EOU 120M** | 120M | Cache-aware streaming RNNT | INT8 *(streaming latency reference; raw unpunctuated)* |

*(Host-side **Whisper Large v3** is evaluated on the same eval suite strictly as an accuracy reference ceiling—not an on-device candidate or hard pass/fail gate.)*

#### 5.3 Metrics & Winner Selection Policy
Each model + backend run outputs a structured JSON report from the Pixel 7 Pro:
- **Accuracy:** Overall WER + per-bucket WER (Human, Indian-English, Tech/Jargon, Noisy) computed host-side with `jiwer` on normalized text, plus punctuation/capitalization F1 for models with native punctuation. *(Pure raw ASR output is evaluated—no extra LLM rewriter stage. Unpunctuated models like Parakeet EOU 120M are only eligible if they beat punctuated candidates by a wide enough latency/accuracy margin to justify adding a tiny deterministic punctuator.)*
- **Speed:**
  - **TTFW (ms):** Time from first speech frame to first emitted word.
  - **Chunk Latency p50 / p95 (ms):** Compute time per incremental audio chunk (must stay well below chunk duration!).
  - **Finalization Latency (ms):** Delay from end-of-speech (VAD silence) to final committed text.
  - **RTF:** Total compute time / total audio duration.
- **Efficiency:**
  - **Peak RSS (MB)** via `/proc/self/status` (`VmHWM`).
  - **60-Second Thermal Stability:** Ratio of chunk latency at second 55–60 vs. second 0–5 under continuous streaming, plus `/sys/class/thermal/thermal_zone*` skin/CPU temperature delta.

**Hard Gates & Decision Rule for the Winning Engine *(Our Engineering Call)*:**
1. **Latency Gate:** Chunk p95 latency ≤ 100 ms (for true streaming models) or finalization ≤ 250 ms (for chunked models), and RTF ≤ 0.35.
2. **Thermal Gate:** 60-second continuous streaming slowdown ≤ 15%.
3. **RAM Gate & Tie-Breaker:** Primary target **Peak RSS ≤ 450 MB** (keeping Moonshine v2 Medium INT8/Q4 and Parakeet 0.6B Q4 eligible). Among candidates passing all gates, pick the **lowest combined WER (50% general/tech/noisy + 50% real human & Indian-English)** with native punctuation, breaking close ties (within 0.5% WER) in favor of lower TTFW and true incremental streaming.
4. **Accuracy-Exception Rule:** If an unconstrained candidate (450–700 MB RSS, e.g., Parakeet 0.6B INT8) clears the latency and thermal gates AND beats the best ≤ 450 MB candidate by **≥ 1.5% absolute WER** on real human + Indian-English speech, allow it with an aggressive **3-minute idle `munmap`** policy to avoid `lmkd` pressure. If no candidate clears every soft aspiration (e.g., matching Whisper Large v3 on every bucket), ship the strongest gate-passing winner rather than stalling.

#### 5.4 Custom Tensor G2 Native Engine (`libpixelvoice.so`)
Once the winning model architecture is selected from Phase 1 baselines, we build a standalone, zero-dependency C++20 inference engine compiled with Android NDK clang (`-O3 -march=armv8.2-a+dotprod+fp16 -ffast-math` scoped safely outside softmax/norm):
- **Weight Format (`.pvox`):** Custom 64-byte-aligned memory-mapped (`mmap`) binary weight file converted offline from the winning model's weights. Supports per-group symmetric INT8 (`Q8_0`, 32-element blocks) and INT4 (`Q4_0`, packed nibbles with FP16 scales) so weights load instantaneously with minimal page faults.
- **Custom ARMv8.2-A NEON Kernels:**
  - **Q8_0 / Q4_0 × Q8_0 GEMV & Tiled GEMM using `vdotq_s32` (`sdot`)**: Unrolled 4×4 / 4×1 micro-kernels tuned for Cortex-X1's 4-wide NEON pipelines and 64 KB L1d / 1 MB L2 cache, with weight pre-interleaving (packing) at offline conversion time so inference reads strictly sequentially with zero scatter/gather.
  - **Native FP16 NEON (`float16x8_t`) Attention & Convolutions:** Sliding-window attention QK^T and PV matmuls + 50 Hz audio frontend convs in FP16 with FP32 accumulation where precision matters (softmax, RMSNorm/LayerNorm).
  - **Fused Elementwise Ops:** Fused RMSNorm + Linear input quantize (`fp32 -> int8` on the fly inside L1 cache), fused RoPE rotation, fused SwiGLU/GELU activation.
- **Zero-Allocation Execution:** Single statically sized arena buffer + pre-allocated ring/linear KV cache; zero `malloc`/`free` during streaming steps.
- **Tensor G2 Thread Pool & Core Pinning:** Lightweight spin-then-futex 4-thread pool pinned explicitly to `cpu4, cpu5, cpu6, cpu7` (2× A78 + 2× X1, affinity mask `0xF0`) using `sched_setaffinity`, with asymmetrical work-stealing or 60/40 static split (X1 gets slightly larger tile share than A78 to eliminate barrier wait!).
- **Optional Mali-G710 Vulkan FP16 Probe:** If profiling shows the encoder accounts for >60% of latency and exceeds our 100 ms budget, we benchmark a minimal Vulkan 1.4 FP16 compute shader for encoder matmuls and adopt it *only* if it improves both latency AND 60-second thermal behavior over CPU NEON.
- **Numerical Correctness Gate:** Every custom NEON kernel is verified against a pure FP32 reference implementation (max abs diff / cosine similarity ≥ 0.999 for FP16/Q8_0) and end-to-end WER delta vs. FP32 baseline must be ≤ +0.3% absolute WER.

---

### Phase 2: Android Live Dictation Overlay App (`PixelVoice`)

#### 5.5 UX & Gboard Coexistence (User-Directed)
Gboard remains the user's active typing keyboard at all times. `PixelVoice` provides two complementary input surfaces:

1. **Primary: Draggable Floating Mic Pill + `AccessibilityService` Live Injection**
   - A compact, Material You / dark-themed floating pill (`SYSTEM_ALERT_WINDOW`) that sits unobtrusively near the edge of the screen (snaps to screen edge when idle, draggable anywhere, toggleable via a **Quick Settings Tile** so it's out of the way whenever not wanted).
   - **Tap pill to start dictating:** Mic activates (`AAudio` 16 kHz mono, `VOICE_RECOGNITION` preset, built-in phone mic only), pill expands cleanly to show live audio waveform + **instant 80–160 ms streaming partial text preview inside the pill** + Stop/Cancel/Backspace buttons.
   - **Clean append-only committed injection *(Our Engineering Call)*:** Because Android's `AccessibilityService` has no `setComposingText()` API, unstable 80 ms partials render live inside the floating pill (zero flicker, never corrupts WhatsApp/Slack/Gmail rich text, mentions, scroll, or cursor), while **stabilized clauses / finalized utterances** are cleanly appended at the active cursor in the target app's focused `AccessibilityNodeInfo` (`ACTION_SET_TEXT` preserving prefix/suffix around selection, or transient paste fallback where required).
   - **Tap again (or auto-stop after configurable silence):** Commits final punctuated text and returns pill to compact idle state.

2. **Automatic 1-Tap Fallback: Gboard-Matched Voice-Only IME Panel**
   - Some apps (e.g., Termux, terminal emulators, certain custom WebViews) restrict `AccessibilityNodeInfo` text writes.
   - With a one-time **`adb shell pm grant <pkg> android.permission.WRITE_SECURE_SETTINGS`** (user-approved, zero root), when the floating pill detects a focused input that rejects Accessibility writes, it can switch directly in 1 tap into `PixelVoice`'s **Voice-Only `InputMethodService`** styled to match Gboard's dark voice-typing sheet (compact mic button, live waveform, backspace, send/enter, and automatic snap-back to Gboard via `switchToPreviousInputMethod()` on stop).
   - In Voice-Only IME mode, native `InputConnection.setComposingText()` streams live underlined partials directly inside the input field and `commitText()` locks in final punctuation—working reliably in *every* Android text input.

#### 5.6 Audio & Streaming State Machine
- **Audio Capture:** Native C++ `AAudio` (`AAUDIO_PERFORMANCE_MODE_LOW_LATENCY`, `AAUDIO_INPUT_PRESET_VOICE_RECOGNITION`, 16 kHz, mono, `int16` → normalized `float32`, **built-in Pixel 7 Pro microphone only** — no Bluetooth SCO/LE routing or `BLUETOOTH_CONNECT` permission, keeping TTFW ≤ 250 ms and clean 16 kHz audio even when earbuds are paired) writing into a lock-free SPSC ring buffer.
- **VAD + Streaming Coordination:** Lightweight Silero/energy+neural VAD (or model-native streaming window) detects speech start/end, avoids burning CPU during silence, and triggers clean utterance finalization + punctuation.
- **Lifecycle & RAM Policy:**
  - Model weights are `mmap`'d once when dictation starts and kept warm for a configurable idle timeout (default **10 minutes**, or **3 minutes** if the 450–700 MB accuracy-exception tier wins), then unmapped cleanly if unused so the app never fights Android's `lmkd` or drains idle battery.
  - **Android 17 (SDK 37) Compliance:** Uses `FOREGROUND_SERVICE_TYPE_MICROPHONE` while actively recording, explicit in-app setup checklist guiding the user to grant `RECORD_AUDIO`, "Display over other apps", and the Accessibility Service (plus optional one-time ADB `WRITE_SECURE_SETTINGS` grant verified by our install script), and **zero `INTERNET` permission** in `AndroidManifest.xml`.

#### 5.7 End-to-End Verification Plan
1. **Kernel Unit Tests (on Pixel 7 Pro):** Native GoogleTest/C++ test binary executed via `adb shell` verifying every NEON `sdot`/`fp16`/fused kernel against FP32 reference outputs.
2. **Bake-Off Report:** Reproducible Markdown + JSON benchmark report saved in the repo showing measured WER (overall + per-bucket), TTFW, p50/p95 chunk latency, RTF, Peak RSS, and 60 s thermal delta across all tested models and backends on the Pixel 7 Pro.
3. **APK Build & Device Smoke Tests:** Build debug/release `arm64-v8a` APK, install via `adb install`, verify offline manifest (no `INTERNET` permission), run an automated ADB-driven dictation injection test using a built-in debug test-audio hook (feeds a WAV through the full Android service → native engine → Accessibility/IME text commit path into a test EditText activity and verifies the exact transcribed string appears in the input field!).

---

## 6. Decisions Made vs. Left to the Builder

### Decided by User
- **Language:** English live dictation.
- **Target hardware:** Google Pixel 7 Pro (Tensor G2), tested directly over private hotspot Wi-Fi ADB.
- **Methodology:** Automated multi-option experiment/bake-off using non-manual speech audio (augmented with real human/accented + noisy clips alongside synthetic TTS).
- **UX direction:** Keep real Gboard untouched; use a floating overlay + automatic 1-tap fallback to Gboard-matched Voice-Only IME via one-time ADB `WRITE_SECURE_SETTINGS` grant.
- **Output scope:** Pure punctuated raw ASR output (no extra LLM rewriter / coding-syntax post-processor).
- **Microphone source:** Built-in Pixel 7 Pro microphone only (no Bluetooth SCO/LE routing).

### Engineering Calls We Made (Check While Reading)
- **RAM gate & tie-breaker:** Include INT4 (`Q4_0`) for Parakeet TDT 0.6B v2 so it can compete under the primary **≤ 450 MB RSS** gate (with INT8 as an unconstrained accuracy reference and Whisper Large v3 host-side as a reference ceiling). Allow a 450–700 MB exception only if a candidate beats the best ≤ 450 MB model by ≥ 1.5% absolute WER on real + Indian English speech (paired with 3-min idle `munmap`).
- **Flicker-free Accessibility text injection:** In Floating Pill mode, render instant 80–160 ms streaming words inside the pill and append stabilized clauses/final utterances into the target field (avoiding destructive full-field rewrites on every chunk). In Voice-Only IME fallback mode, stream live underlined partials directly in the field via `InputConnection.setComposingText()`.
- **Zero `INTERNET` permission:** Model weights are bundled or pushed cleanly via ADB into app-private storage so the app itself stays strictly offline.
- **Custom kernel scope:** Build the custom C++20 ARMv8.2-A NEON (`sdot` + `fp16`) engine specifically for the Phase 1 bake-off winner (plus optional Mali-G710 Vulkan FP16 probe only if encoder compute is the bottleneck).

### Left to the Builder
- Exact CMake/Gradle build layout, NDK version selection (r27+), and JNI bridge boilerplate.
- Exact micro-kernel register blocking (`4×4` vs `6×4` vs `8×2`) and X1/A78 static tile-split ratio (tuned empirically on Pixel 7 Pro).
- Exact Accessibility text-diff cursor preservation edge cases (handling apps that only support `ACTION_SET_TEXT` vs clipboard paste fallback).
- Visual polish of the floating pill animation, waveform bar, and Quick Settings tile icon.
