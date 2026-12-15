# Pixel 7 Pro (Tensor G2) On-Device ASR Bake-Off Report

Measured directly on **Pixel 7 Pro (`cheetah`, Android 17 / SDK 37)** with all compute threads pinned to `cpu4..7` (2× Cortex-A78 + 2× Cortex-X1, `-march=armv8.2-a+dotprod+fp16`).

## Summary Results

### parakeet-realtime-eou-120m — `ort-1.32-int8-g2pin` [FAIL]
- **Combined WER:** `25.21%` (Human+Indian: `16.85%`, Tech+Noisy: `33.57%`, Overall: `21.77%`)
- **Buckets:** human_clean: `2.8%`, human_other: `20.83%`, indian_en: `26.92%`, noisy: `34.69%`, tech_tts: `32.45%`
- **Punctuation F1:** `0.0` | **Silence Hallucinations:** `0`
- **Latency:** TTFW p50 `707.6 ms` | Chunk p50 `86.8 ms` | Chunk p95 `115.9 ms` | Finalize p50 `87.0 ms`
- **Throughput & Efficiency:** RTF `0.5459` | Peak RSS `255.4 MB` | 60s Thermal Drift `-4.6%`

### parakeet-tdt-0.6b-v2 — `ort-1.32-int8-g2pin` [FAIL]
- **Combined WER:** `8.35%` (Human+Indian: `8.71%`, Tech+Noisy: `8.0%`, Overall: `9.06%`)
- **Buckets:** human_clean: `0.7%`, human_other: `1.39%`, indian_en: `24.04%`, noisy: `4.08%`, tech_tts: `11.92%`
- **Punctuation F1:** `0.783` | **Silence Hallucinations:** `0`
- **Latency:** TTFW p50 `763.2 ms` | Chunk p50 `763.2 ms` | Chunk p95 `1655.8 ms` | Finalize p50 `763.2 ms`
- **Throughput & Efficiency:** RTF `0.1372` | Peak RSS `1136.3 MB` | 60s Thermal Drift `-84.0%`

### moonshine-v2-medium — `pixelvoice-final-q4` [FAIL]
- **Combined WER:** `11.48%` (Human+Indian: `11.2%`, Tech+Noisy: `11.75%`, Overall: `10.79%`)
- **Buckets:** human_clean: `0.7%`, human_other: `6.94%`, indian_en: `25.96%`, noisy: `12.24%`, tech_tts: `11.26%`
- **Punctuation F1:** `0.81` | **Silence Hallucinations:** `0`
- **Latency:** TTFW p50 `839.6 ms` | Chunk p50 `16.5 ms` | Chunk p95 `114.6 ms` | Finalize p50 `144.1 ms`
- **Throughput & Efficiency:** RTF `0.2405` | Peak RSS `344.7 MB` | 60s Thermal Drift `-5.7%`

### moonshine-v2-medium — `pixelvoice-v2-q4` [FAIL]
- **Combined WER:** `44.25%` (Human+Indian: `11.06%`, Tech+Noisy: `77.44%`, Overall: `37.38%`)
- **Buckets:** human_clean: `0.7%`, human_other: `5.56%`, indian_en: `26.92%`, noisy: `71.43%`, tech_tts: `83.44%`
- **Punctuation F1:** `0.506` | **Silence Hallucinations:** `0`
- **Latency:** TTFW p50 `1008.1 ms` | Chunk p50 `17.2 ms` | Chunk p95 `122.7 ms` | Finalize p50 `83.2 ms`
- **Throughput & Efficiency:** RTF `0.2758` | Peak RSS `430.7 MB` | 60s Thermal Drift `155.9%`

### moonshine-v2-medium — `pixelvoice-v4-q4` [FAIL]
- **Combined WER:** `11.48%` (Human+Indian: `11.2%`, Tech+Noisy: `11.75%`, Overall: `10.79%`)
- **Buckets:** human_clean: `0.7%`, human_other: `6.94%`, indian_en: `25.96%`, noisy: `12.24%`, tech_tts: `11.26%`
- **Punctuation F1:** `0.81` | **Silence Hallucinations:** `0`
- **Latency:** TTFW p50 `1165.8 ms` | Chunk p50 `15.0 ms` | Chunk p95 `87.9 ms` | Finalize p50 `128.9 ms`
- **Throughput & Efficiency:** RTF `0.2075` | Peak RSS `345.0 MB` | 60s Thermal Drift `25.0%`

### moonshine-v2-medium — `pixelvoice-v4-q4hybrid` [FAIL]
- **Combined WER:** `11.15%` (Human+Indian: `11.2%`, Tech+Noisy: `11.09%`, Overall: `10.4%`)
- **Buckets:** human_clean: `0.7%`, human_other: `6.94%`, indian_en: `25.96%`, noisy: `12.24%`, tech_tts: `9.93%`
- **Punctuation F1:** `0.818` | **Silence Hallucinations:** `0`
- **Latency:** TTFW p50 `1181.9 ms` | Chunk p50 `21.4 ms` | Chunk p95 `128.2 ms` | Finalize p50 `192.5 ms`
- **Throughput & Efficiency:** RTF `0.3036` | Peak RSS `354.6 MB` | 60s Thermal Drift `15.8%`

### moonshine-v2-medium — `pixelvoice-v4-q8` [FAIL]
- **Combined WER:** `10.57%` (Human+Indian: `10.74%`, Tech+Noisy: `10.4%`, Overall: `10.21%`)
- **Buckets:** human_clean: `0.7%`, human_other: `5.56%`, indian_en: `25.96%`, noisy: `10.2%`, tech_tts: `10.6%`
- **Punctuation F1:** `0.772` | **Silence Hallucinations:** `0`
- **Latency:** TTFW p50 `1224.7 ms` | Chunk p50 `26.4 ms` | Chunk p95 `226.7 ms` | Finalize p50 `322.7 ms`
- **Throughput & Efficiency:** RTF `0.4689` | Peak RSS `453.2 MB` | 60s Thermal Drift `82.3%`

### moonshine-v2-medium — `pixelvoice-v5-q4` [FAIL]
- **Combined WER:** `11.48%` (Human+Indian: `11.2%`, Tech+Noisy: `11.75%`, Overall: `10.79%`)
- **Buckets:** human_clean: `0.7%`, human_other: `6.94%`, indian_en: `25.96%`, noisy: `12.24%`, tech_tts: `11.26%`
- **Punctuation F1:** `0.81` | **Silence Hallucinations:** `0`
- **Latency:** TTFW p50 `841.6 ms` | Chunk p50 `15.7 ms` | Chunk p95 `104.8 ms` | Finalize p50 `133.4 ms`
- **Throughput & Efficiency:** RTF `0.2275` | Peak RSS `345.1 MB` | 60s Thermal Drift `-15.0%`

## Empirical Winner
- No run passed all strict gates; inspect individual gate flags in raw JSON.
