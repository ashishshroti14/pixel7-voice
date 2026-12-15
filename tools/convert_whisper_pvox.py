"""Convert HuggingFace openai/whisper-large-v3-turbo (model.safetensors) to packed Q4_0 / Q8_0 .pvox."""

from __future__ import annotations

import argparse
import json
import math
import struct
import time
from pathlib import Path

import numpy as np
from safetensors import safe_open

from convert_pvox import (
    DTYPE_FP16,
    DTYPE_FP32,
    DTYPE_Q4_0_PACKED4,
    DTYPE_Q8_0_PACKED4,
    pack_q4_0_4row,
    pack_q8_0_4row,
)


def gpt2_bytes_to_unicode() -> dict[str, int]:
    """Exact inverse of OpenAI GPT-2 / Whisper byte-level BPE unicode table."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def load_whisper_vocab(tok_json: Path, vocab_size: int = 51866) -> list[bytes]:
    """Decode every Whisper BPE token piece directly to raw UTF-8 bytes so C++ detokenizer is trivial."""
    tok = json.loads(tok_json.read_text(encoding="utf-8"))
    u2b = gpt2_bytes_to_unicode()
    id_to_raw: list[bytes] = [b""] * vocab_size
    for piece, tid in tok["model"]["vocab"].items():
        if 0 <= tid < 50257:
            raw = bytes([u2b[ch] for ch in piece if ch in u2b])
            id_to_raw[tid] = raw
    # Special tokens (>= 50257) map to empty bytes so they never leak into output text
    return id_to_raw


def slaney_mel_filters(sr: int = 16000, n_fft: int = 400, n_mels: int = 128) -> np.ndarray:
    """Exact Slaney-normalized Mel filterbank matching OpenAI Whisper / HF WhisperFeatureExtractor [128, 201]."""
    f_min = 0.0
    f_max = sr / 2.0
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = math.log(6.4) / 27.0

    def hz_to_mel(hz: float) -> float:
        if hz >= min_log_hz:
            return min_log_mel + math.log(hz / min_log_hz) / logstep
        return (hz - f_min) / f_sp

    def mel_to_hz(m: float) -> float:
        if m >= min_log_mel:
            return min_log_hz * math.exp(logstep * (m - min_log_mel))
        return f_min + f_sp * m

    n_bins = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, f_max, n_bins, dtype=np.float64)
    m_min, m_max = hz_to_mel(f_min), hz_to_mel(f_max)
    m_pts = np.linspace(m_min, m_max, n_mels + 2)
    f_pts = np.array([mel_to_hz(float(m)) for m in m_pts], dtype=np.float64)

    filters = np.zeros((n_mels, n_bins), dtype=np.float64)
    for m in range(n_mels):
        f_l, f_c, f_r = f_pts[m], f_pts[m + 1], f_pts[m + 2]
        lower = (fft_freqs - f_l) / (f_c - f_l)
        upper = (f_r - fft_freqs) / (f_r - f_c)
        enorm = 2.0 / (f_r - f_l)
        filters[m] = np.maximum(0.0, np.minimum(lower, upper)) * enorm
    return filters.astype(np.float32)


def pack_conv1d_q8(w3d: np.ndarray) -> tuple[int, list[int], bytes, bytes]:
    """Pack Conv1d [C_out, C_in, K] -> [C_out, pad32(K * C_in)] (time-major window layout!) into Q8_0_PACKED4."""
    c_out, c_in, k = w3d.shape
    # Transpose to [C_out, K, C_in] so sliding window [t-1, t, t+1] x C_in is contiguous in memory!
    w2d = np.ascontiguousarray(w3d.transpose(0, 2, 1)).reshape(c_out, k * c_in)
    pad_k = ((w2d.shape[1] + 31) // 32) * 32 - w2d.shape[1]
    if pad_k > 0:
        w2d = np.pad(w2d, ((0, 0), (0, pad_k)), mode="constant", constant_values=0.0)
    sc, qs = pack_q8_0_4row(w2d)
    return DTYPE_Q8_0_PACKED4, [c_out, w2d.shape[1]], qs, sc


def convert_whisper(raw_dir: Path, out_pvox: Path, quant: str = "q4_0", lang: str = "en") -> None:
    t0 = time.time()
    cfg = json.loads((raw_dir / "config.json").read_text(encoding="utf-8"))
    gc_path = raw_dir / "generation_config.json"
    gc = json.loads(gc_path.read_text(encoding="utf-8")) if gc_path.exists() else {}
    st_path = raw_dir / "model.safetensors"
    vocab_bytes = load_whisper_vocab(raw_dir / "tokenizer.json", int(cfg["vocab_size"]))

    pack_lin = pack_q4_0_4row if quant == "q4_0" else pack_q8_0_4row
    lin_dtype = DTYPE_Q4_0_PACKED4 if quant == "q4_0" else DTYPE_Q8_0_PACKED4

    entries: list[tuple[str, int, list[int], bytes, bytes]] = []

    # Embed exact Slaney Mel filterbank [128, 201] FP32
    mel_fb = slaney_mel_filters(16000, 400, int(cfg["num_mel_bins"]))
    entries.append(("mel.filters", DTYPE_FP32, list(mel_fb.shape), np.ascontiguousarray(mel_fb).tobytes(), b""))

    with safe_open(str(st_path), framework="numpy") as f:
        keys = sorted(f.keys())
        print(f"Converting {len(keys)} Whisper Large-v3-Turbo tensors -> {out_pvox} (quant={quant})...")

        for name in keys:
            arr = f.get_tensor(name)

            # 1. Conv1 & Conv2 -> Q8_0_PACKED4 [C_out, K*C_in] (exact multiple of 32!)
            if name in ("model.encoder.conv1.weight", "model.encoder.conv2.weight"):
                dt, shp, dbytes, sbytes = pack_conv1d_q8(arr.astype(np.float32))
                entries.append((name, dt, shp, dbytes, sbytes))
                continue

            # 2. Embeddings -> FP16
            if name in (
                "model.encoder.embed_positions.weight",
                "model.decoder.embed_positions.weight",
                "model.decoder.embed_tokens.weight",
            ):
                f16 = np.ascontiguousarray(arr.astype(np.float16))
                entries.append((name, DTYPE_FP16, list(f16.shape), f16.tobytes(), b""))

                # Also create tied LM head proj_out [50260, 1280] (covers 0..50257 inclusive, padded to /4,
                # eliminating timestamp/special token emissions >= 50258!)
                if name == "model.decoder.embed_tokens.weight":
                    lm_f32 = arr[:50258].astype(np.float32)  # 0..50257 (50257 = eos)
                    pad_rows = np.zeros((2, lm_f32.shape[1]), dtype=np.float32)  # 50258 -> 50260 (div by 4)
                    lm_pad = np.vstack([lm_f32, pad_rows])
                    sc, qs = pack_lin(lm_pad)
                    entries.append(("proj_out.weight", lin_dtype, list(lm_pad.shape), qs, sc))
                continue

            # 3. 2D Linear weights (encoder + decoder attn/MLP) -> Q4_0_PACKED4 or Q8_0_PACKED4
            if arr.ndim == 2 and name.endswith(".weight"):
                w_f32 = arr.astype(np.float32)
                if w_f32.shape[0] % 4 == 0 and w_f32.shape[1] % 32 == 0:
                    sc, qs = pack_lin(w_f32)
                    entries.append((name, lin_dtype, list(w_f32.shape), qs, sc))
                    continue

            # 4. All LayerNorm weights/biases & linear/conv biases -> FP32
            f32 = np.ascontiguousarray(arr.astype(np.float32))
            entries.append((name, DTYPE_FP32, list(f32.shape), f32.tobytes(), b""))

    lang_to_id = gc.get("lang_to_id", {})
    lang_tok = f"<|{lang}|>"
    lang_id = int(lang_to_id.get(lang_tok, 50276 if lang == "hi" else 50259))
    eos_id = int(gc.get("eos_token_id", 50257))
    sot_id = int(gc.get("decoder_start_token_id", 50258))
    transcribe_id = int(gc.get("task_to_id", {}).get("transcribe", 50360 if int(cfg["vocab_size"]) >= 51866 else 50359))
    notimestamps_id = int(gc.get("no_timestamps_token_id", 50364 if int(cfg["vocab_size"]) >= 51866 else 50363))

    kv_meta = {
        "arch": "whisper_turbo",
        "quant": quant,
        "d_model": str(cfg["d_model"]),
        "encoder_layers": str(cfg["encoder_layers"]),
        "decoder_layers": str(cfg["decoder_layers"]),
        "encoder_heads": str(cfg["encoder_attention_heads"]),
        "decoder_heads": str(cfg["decoder_attention_heads"]),
        "ffn_dim": str(cfg["encoder_ffn_dim"]),
        "num_mel_bins": str(cfg["num_mel_bins"]),
        "vocab_size": str(cfg["vocab_size"]),
        "eos_id": str(eos_id),
        "sot_id": str(sot_id),
        "en_id": str(lang_id),
        "lang": lang,
        "transcribe_id": str(transcribe_id),
        "notimestamps_id": str(notimestamps_id),
    }

    # Write binary .pvox (vocab entries written as raw UTF-8 bytes directly!)
    out_pvox.parent.mkdir(parents=True, exist_ok=True)
    header = bytearray()
    header += b"PVOX0001"
    header += struct.pack("<IIII", 1, len(kv_meta), len(vocab_bytes), len(entries))
    for k, v in kv_meta.items():
        kb, vb = k.encode("utf-8"), v.encode("utf-8")
        header += struct.pack("<I", len(kb)) + kb + struct.pack("<I", len(vb)) + vb
    for vb in vocab_bytes:
        header += struct.pack("<I", len(vb)) + vb

    # Pre-calculate aligned tensor table size
    table_entries_meta = []
    for name, dtype, shape, dbytes, sbytes in entries:
        nb = name.encode("utf-8")
        table_entries_meta.append((nb, dtype, shape, dbytes, sbytes))

    table_size = 0
    for nb, _, shape, _, _ in table_entries_meta:
        table_size += 4 + len(nb) + 8 + 4 * len(shape) + 32

    def align64(x: int) -> int:
        return (x + 63) & ~63

    cur_off = align64(len(header) + table_size)
    table = bytearray()
    payload_plan: list[tuple[int, bytes]] = []
    for nb, dtype, shape, dbytes, sbytes in table_entries_meta:
        d_off = cur_off
        payload_plan.append((d_off, dbytes))
        cur_off = align64(cur_off + len(dbytes))
        if sbytes:
            s_off = cur_off
            payload_plan.append((s_off, sbytes))
            cur_off = align64(cur_off + len(sbytes))
        else:
            s_off = 0
        table += struct.pack("<I", len(nb)) + nb
        table += struct.pack("<II", dtype, len(shape))
        for dim in shape:
            table += struct.pack("<i", int(dim))
        table += struct.pack("<QQQQ", d_off, len(dbytes), s_off, len(sbytes))

    with out_pvox.open("wb") as wf:
        wf.write(header)
        wf.write(table)
        pos = len(header) + len(table)
        for off, blob in payload_plan:
            if off > pos:
                wf.write(b"\x00" * (off - pos))
            wf.write(blob)
            pos = off + len(blob)

    mb = out_pvox.stat().st_size / (1024 * 1024)
    print(f"Wrote {out_pvox} ({mb:.2f} MB, {len(entries)} tensors) in {time.time() - t0:.1f}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--quant", choices=["q4_0", "q8_0"], default="q4_0")
    ap.add_argument("--lang", default="en")
    args = ap.parse_args()
    convert_whisper(args.raw_dir, args.out, args.quant, args.lang)


if __name__ == "__main__":
    main()
