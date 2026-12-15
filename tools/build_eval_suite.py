"""Build the deterministic mixed 16 kHz mono PCM WAV eval suite for Pixel 7 Pro."""

from __future__ import annotations

import asyncio
import io
import json
import math
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import edge_tts
import numpy as np
import requests
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "eval_suite"
SR = 16000


def to_mono_16k(audio: np.ndarray, sr: int) -> np.ndarray:
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = audio.astype(np.float32)
    if sr != SR:
        g = math.gcd(sr, SR)
        audio = resample_poly(audio, SR // g, sr // g).astype(np.float32)
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    if peak > 0.98:
        audio = audio * (0.95 / peak)
    return audio


def write_wav16(path: Path, audio: np.ndarray) -> float:
    audio = np.clip(audio, -1.0, 1.0)
    sf.write(str(path), audio, SR, subtype="PCM_16")
    return round(len(audio) / SR, 3)


def decode_audio_bytes(raw: bytes, ext: str = ".wav") -> tuple[np.ndarray, int]:
    try:
        data, sr = sf.read(io.BytesIO(raw), dtype="float32")
        return data, sr
    except Exception:
        # Fallback via PyAV (handles MP3/M4A/Opus cleanly without system ffmpeg)
        import av

        container = av.open(io.BytesIO(raw))
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="flt", layout="mono", rate=SR)
        chunks = []
        for frame in container.decode(stream):
            for rframe in resampler.resample(frame):
                arr = rframe.to_ndarray()
                chunks.append(arr.reshape(-1))
        for rframe in resampler.resample(None):
            chunks.append(rframe.to_ndarray().reshape(-1))
        container.close()
        return np.concatenate(chunks).astype(np.float32), SR


def fetch_hf_rows(dataset: str, config: str, split: str, length: int, offset: int = 0) -> list[dict[str, Any]]:
    url = (
        f"https://datasets-server.huggingface.co/rows"
        f"?dataset={dataset}&config={config}&split={split}&offset={offset}&length={length}"
    )
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    return [row["row"] for row in r.json().get("rows", [])]


def fetch_human_bucket(
    bucket: str,
    sources: list[tuple[str, str, str, str, str]],
    target_count: int,
    records: list[dict[str, Any]],
) -> int:
    """Try HF datasets-server sources in order: (dataset, config, split, audio_col, text_col)."""
    collected = 0
    for dataset, config, split, audio_col, text_col in sources:
        if collected >= target_count:
            break
        try:
            rows = fetch_hf_rows(dataset, config, split, length=target_count * 2)
        except Exception as e:
            print(f"[warn] HF fetch failed for {dataset}/{config}/{split}: {e}")
            continue
        for idx, row in enumerate(rows):
            if collected >= target_count:
                break
            text = str(row.get(text_col, "")).strip()
            audio_info = row.get(audio_col)
            if not text or not audio_info:
                continue
            src_url = audio_info[0]["src"] if isinstance(audio_info, list) else audio_info.get("src")
            if not src_url:
                continue
            try:
                raw = requests.get(src_url, timeout=30).content
                wav, sr = decode_audio_bytes(raw)
                wav = to_mono_16k(wav, sr)
                dur = len(wav) / SR
                if dur < 1.5 or dur > 18.0:
                    continue
                cid = f"{bucket}_{collected+1:02d}"
                out_wav = OUT_DIR / f"{cid}.wav"
                dur_s = write_wav16(out_wav, wav)
                records.append(
                    {
                        "id": cid,
                        "bucket": bucket,
                        "wav": f"{cid}.wav",
                        "duration_s": dur_s,
                        "reference": text,
                        "source": f"{dataset}/{config}/{split}#{idx}",
                    }
                )
                collected += 1
                print(f"  [ok] {cid} ({dur_s:.2f}s) from {dataset}: {text[:60]}...")
            except Exception as e:
                print(f"  [skip] {dataset}#{idx}: {e}")
    return collected


TECH_PROMPTS: list[tuple[str, str, str]] = [
    (
        "en-IN-PrabhatNeural",
        "+0%",
        "Please check the server logs at 192.168.137.227 and verify why the build failed.",
    ),
    (
        "en-IN-NeerjaNeural",
        "+0%",
        "We should pin the four worker threads to cores four through seven on Tensor G2.",
    ),
    (
        "en-US-AndrewNeural",
        "+0%",
        "Can you open CMakeLists and enable ARMv8.2 dot product and FP16 optimizations?",
    ),
    (
        "en-GB-RyanNeural",
        "+25%",
        "The quantized model runs in sixty five milliseconds per chunk with zero heap allocations!",
    ),
    (
        "en-IN-PrabhatNeural",
        "+30%",
        "After running pytest, push the release APK over wireless ADB and inspect the thermal zone.",
    ),
    (
        "en-US-AriaNeural",
        "+0%",
        "Schedule a reminder for December 13, 2026 at 9:30 AM to review pull request 418.",
    ),
    (
        "en-IN-NeerjaNeural",
        "+25%",
        "Make sure the Android manifest does not request internet permission, keep everything completely offline.",
    ),
    (
        "en-US-AndrewNeural",
        "+30%",
        "Wait, why is the memory footprint four hundred megabytes? Let's switch the linear layers to four-bit blocks.",
    ),
    (
        "en-GB-SoniaNeural",
        "+0%",
        "Open WhatsApp, tap the floating microphone pill, and dictate a quick reply without leaving Gboard.",
    ),
    (
        "en-IN-PrabhatNeural",
        "+15%",
        "Our benchmark compares Moonshine Streaming Medium against Parakeet TDT 0.6B on Pixel 7 Pro.",
    ),
]


async def synth_edge_tts(voice: str, rate: str, text: str) -> np.ndarray:
    comm = edge_tts.Communicate(text=text, voice=voice, rate=rate)
    buf = bytearray()
    async for chunk in comm.stream():
        if chunk["type"] == "audio":
            buf.extend(chunk["data"])
    wav, sr = decode_audio_bytes(bytes(buf), ext=".mp3")
    return to_mono_16k(wav, sr)


def add_ambient_noise(wav: np.ndarray, snr_db: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    white = rng.standard_normal(len(wav)).astype(np.float32)
    # Shape into realistic AC / fan pink-ish spectrum + 60 Hz hum
    freqs = np.fft.rfftfreq(len(white), d=1.0 / SR)
    spec = np.fft.rfft(white)
    shaping = 1.0 / np.maximum(freqs, 40.0) ** 0.65
    noise = np.fft.irfft(spec * shaping, n=len(white)).astype(np.float32)
    t = np.arange(len(wav), dtype=np.float32) / SR
    noise += 0.15 * np.std(noise) * np.sin(2.0 * np.pi * 100.0 * t).astype(np.float32)

    sig_rms = float(np.sqrt(np.mean(wav**2)) + 1e-9)
    noise_rms = float(np.sqrt(np.mean(noise**2)) + 1e-9)
    target_noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
    mixed = wav + noise * (target_noise_rms / noise_rms)
    peak = float(np.max(np.abs(mixed)))
    if peak > 0.98:
        mixed *= 0.95 / peak
    return mixed.astype(np.float32)


async def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []

    print("=== 1. Fetching real human clean speech (LibriSpeech test-clean) ===")
    fetch_human_bucket(
        "human_clean",
        [
            ("openslr/librispeech_asr", "clean", "test", "audio", "text"),
            ("hf-internal-testing/librispeech_asr_dummy", "clean", "validation", "audio", "text"),
        ],
        target_count=6,
        records=records,
    )

    print("=== 2. Fetching real human challenging speech (LibriSpeech test-other) ===")
    fetch_human_bucket(
        "human_other",
        [
            ("openslr/librispeech_asr", "other", "test", "audio", "text"),
        ],
        target_count=6,
        records=records,
    )

    print("=== 3. Fetching real Indian-English human speech ===")
    n_ind = fetch_human_bucket(
        "indian_en",
        [
            ("google/fleurs", "en_in", "test", "audio", "transcription"),
            ("ai4bharat/Svarah", "default", "test", "audio_filepath", "text"),
            ("ylacombe/english_dialects", "indian_male", "train", "audio", "text"),
            ("ylacombe/english_dialects", "indian_female", "train", "audio", "text"),
        ],
        target_count=8,
        records=records,
    )
    print(f"  Collected {n_ind} real Indian-English clips.")

    print("=== 4. Synthesizing technical & multi-accent fast TTS stress clips ===")
    for i, (voice, rate, text) in enumerate(TECH_PROMPTS, start=1):
        wav = await synth_edge_tts(voice, rate, text)
        cid = f"tech_tts_{i:02d}"
        dur_s = write_wav16(OUT_DIR / f"{cid}.wav", wav)
        records.append(
            {
                "id": cid,
                "bucket": "tech_tts",
                "wav": f"{cid}.wav",
                "duration_s": dur_s,
                "reference": text,
                "source": f"edge-tts/{voice}/{rate}",
            }
        )
        print(f"  [ok] {cid} ({dur_s:.2f}s) {voice} {rate}")

    print("=== 5. Generating 12 dB SNR noisy real-world clips ===")
    candidates_for_noise = []
    for b in ("human_other", "indian_en", "tech_tts"):
        matches = [r for r in records if r["bucket"] == b]
        candidates_for_noise.extend(matches[:2])
    for i, src in enumerate(candidates_for_noise[:5], start=1):
        wav, _ = sf.read(str(OUT_DIR / src["wav"]), dtype="float32")
        noisy = add_ambient_noise(wav, snr_db=12.0, seed=100 + i)
        cid = f"noisy_{i:02d}"
        dur_s = write_wav16(OUT_DIR / f"{cid}.wav", noisy)
        records.append(
            {
                "id": cid,
                "bucket": "noisy",
                "wav": f"{cid}.wav",
                "duration_s": dur_s,
                "reference": src["reference"],
                "source": f"noisy12dB({src['id']})",
            }
        )
        print(f"  [ok] {cid} ({dur_s:.2f}s) from {src['id']}")

    print("=== 6. Generating silence & room-noise anti-hallucination clips ===")
    sil_zero = np.zeros(SR * 3, dtype=np.float32)
    dur_s = write_wav16(OUT_DIR / "silence_01.wav", sil_zero)
    records.append({"id": "silence_01", "bucket": "silence", "wav": "silence_01.wav", "duration_s": dur_s, "reference": "", "source": "digital_zero"})

    rng = np.random.default_rng(42)
    room = (rng.standard_normal(SR * 3).astype(np.float32)) * 0.008  # ~-42 dBFS low room noise
    dur_s = write_wav16(OUT_DIR / "silence_02.wav", room)
    records.append({"id": "silence_02", "bucket": "silence", "wav": "silence_02.wav", "duration_s": dur_s, "reference": "", "source": "room_noise_only"})

    print("=== 7. Building 60-second continuous thermal stress clip ===")
    thermal_parts = []
    total_samples = 0
    pause = np.zeros(int(0.25 * SR), dtype=np.float32)
    speech_recs = [r for r in records if r["bucket"] in ("human_clean", "indian_en", "tech_tts")]
    idx = 0
    while total_samples < 62 * SR and speech_recs:
        rec = speech_recs[idx % len(speech_recs)]
        w, _ = sf.read(str(OUT_DIR / rec["wav"]), dtype="float32")
        thermal_parts.append(w)
        thermal_parts.append(pause)
        total_samples += len(w) + len(pause)
        idx += 1
    thermal_wav = np.concatenate(thermal_parts)[: 62 * SR]
    dur_s = write_wav16(OUT_DIR / "thermal_60s.wav", thermal_wav)
    records.append({"id": "thermal_60s", "bucket": "thermal", "wav": "thermal_60s.wav", "duration_s": dur_s, "reference": "", "source": "concat_60s"})

    manifest_path = OUT_DIR / "manifest.jsonl"
    manifest_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    print(f"\nDone! Built {len(records)} clips -> {manifest_path}")


if __name__ == "__main__":
    asyncio.run(main())
