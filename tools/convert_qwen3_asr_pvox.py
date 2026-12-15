"""Convert HuggingFace Qwen3-ASR-0.6B / Srota (moorlee/qwen3-asr-0.6b-hinglish) to packed Q4_0 .pvox."""

from __future__ import annotations

import argparse
import json
import struct
import time
from pathlib import Path

import numpy as np

from convert_pvox import (
    DTYPE_FP16,
    DTYPE_FP32,
    DTYPE_Q4_0_PACKED4,
    DTYPE_Q8_0_PACKED4,
    pack_q4_0_4row,
    pack_q8_0_4row,
)
from convert_whisper_pvox import gpt2_bytes_to_unicode, slaney_mel_filters


def load_qwen3_vocab(tok_json: Path, vocab_size: int) -> list[bytes]:
    """Decode every Qwen3 byte-level BPE token directly to raw UTF-8 bytes for trivial C++ detokenization."""
    tok = json.loads(tok_json.read_text(encoding="utf-8"))
    u2b = gpt2_bytes_to_unicode()
    id_to_raw: list[bytes] = [b""] * vocab_size
    for piece, tid in tok["model"]["vocab"].items():
        if 0 <= tid < vocab_size:
            raw = bytes([u2b[ch] for ch in piece if ch in u2b])
            id_to_raw[tid] = raw
    # Keep added special tokens mapped to empty bytes so they never leak into output text
    return id_to_raw


def pack_conv2d_q8(w4d: np.ndarray) -> tuple[int, list[int], bytes, bytes]:
    """Pack Conv2d [C_out, C_in, KH, KW] -> [C_out, KH*KW*C_in] (spatial-first [kh, kw, cin]!) into Q8_0_PACKED4."""
    c_out, c_in, kh, kw = w4d.shape
    w2d = np.ascontiguousarray(w4d.transpose(0, 2, 3, 1)).reshape(c_out, kh * kw * c_in)
    sc, qs = pack_q8_0_4row(w2d)
    return DTYPE_Q8_0_PACKED4, [c_out, w2d.shape[1]], qs, sc


def convert_qwen3_asr(raw_dir: Path, out_pvox: Path, quant: str = "q4_0", romanize: int = 1) -> None:
    t0 = time.time()
    cfg = json.loads((raw_dir / "config.json").read_text(encoding="utf-8"))
    tc = cfg["thinker_config"]
    ac = tc["audio_config"]
    xc = tc["text_config"]

    vocab_size = int(xc["vocab_size"])
    vocab_bytes = load_qwen3_vocab(raw_dir / "tokenizer.json", vocab_size)

    pack_lin = pack_q4_0_4row if quant == "q4_0" else pack_q8_0_4row
    lin_dtype = DTYPE_Q4_0_PACKED4 if quant == "q4_0" else DTYPE_Q8_0_PACKED4

    entries: list[tuple[str, int, list[int], bytes, bytes]] = []

    # 1. Embed exact Whisper 128-bin Slaney Mel filterbank [128, 201] FP32
    mel_fb = slaney_mel_filters(16000, 400, int(ac["num_mel_bins"]))
    entries.append(("mel.filters", DTYPE_FP32, list(mel_fb.shape), np.ascontiguousarray(mel_fb).tobytes(), b""))

    # 2. Stream BF16/FP32 safetensors directly in pure numpy (zero PyTorch dependency!)
    st_path = raw_dir / "model.safetensors"
    with st_path.open("rb") as sf:
        hlen = struct.unpack("<Q", sf.read(8))[0]
        hdr = json.loads(sf.read(hlen).decode("utf-8"))
        data_base = 8 + hlen
        keys = sorted(k for k in hdr.keys() if k != "__metadata__")
        print(f"Converting {len(keys)} Qwen3-ASR tensors -> {out_pvox} (quant={quant})...")

        for idx, name in enumerate(keys):
            meta = hdr[name]
            shape = tuple(meta["shape"])
            dtype_str = meta["dtype"]
            o0, o1 = meta["data_offsets"]
            sf.seek(data_base + o0)
            raw_bytes = sf.read(o1 - o0)
            if dtype_str == "BF16":
                u16 = np.frombuffer(raw_bytes, dtype=np.uint16)
                arr = (u16.astype(np.uint32) << 16).view(np.float32).reshape(shape)
            elif dtype_str == "F16":
                arr = np.frombuffer(raw_bytes, dtype=np.float16).astype(np.float32).reshape(shape)
            else:
                arr = np.frombuffer(raw_bytes, dtype=np.float32).copy().reshape(shape)

            # conv2d1 [480, 1, 3, 3] -> keep FP32 (tiny 4,320 weights!)
            if name.endswith("audio_tower.conv2d1.weight"):
                f32 = np.ascontiguousarray(arr, dtype=np.float32)
                entries.append((name, DTYPE_FP32, list(f32.shape), f32.tobytes(), b""))
                continue

            # conv2d2, conv2d3 [480, 480, 3, 3] -> Q8_0_PACKED4 [480, 4320] for batched NEON GEMM!
            if name.endswith("audio_tower.conv2d2.weight") or name.endswith("audio_tower.conv2d3.weight"):
                dt, shp, dbytes, sbytes = pack_conv2d_q8(arr)
                entries.append((name, dt, shp, dbytes, sbytes))
                continue

            # Tied embed_tokens / lm_head [151936, 1024] -> pack ONCE in Q4_0_PACKED4 (85.5 MB!)
            # Used for both fast token row dequantization AND parallel gemv_argmax_q4_0!
            if name.endswith("model.embed_tokens.weight"):
                sc, qs = pack_q4_0_4row(arr)
                entries.append((name, DTYPE_Q4_0_PACKED4, list(arr.shape), qs, sc))
                continue

            # Skip redundant lm_head.weight if tied and present
            if name.endswith("lm_head.weight"):
                continue

            # All 2D linear weights (audio encoder + projector + 28 Qwen3 decoder layers) -> Q4_0 / Q8_0
            if arr.ndim == 2 and name.endswith(".weight"):
                if arr.shape[0] % 4 == 0 and arr.shape[1] % 32 == 0:
                    sc, qs = pack_lin(arr)
                    entries.append((name, lin_dtype, list(arr.shape), qs, sc))
                    continue

            # All norms (LayerNorm / RMSNorm / q_norm / k_norm) and biases -> FP32
            f32 = np.ascontiguousarray(arr, dtype=np.float32)
            entries.append((name, DTYPE_FP32, list(f32.shape), f32.tobytes(), b""))

            if (idx + 1) % 100 == 0:
                print(f"  packed {idx + 1}/{len(keys)} tensors ({time.time() - t0:.1f}s)...")

    kv_meta = {
        "arch": "qwen3_asr",
        "quant": quant,
        "romanize": str(romanize),
        "audio_d_model": str(ac["d_model"]),
        "audio_layers": str(ac["encoder_layers"]),
        "audio_heads": str(ac["encoder_attention_heads"]),
        "audio_ffn": str(ac["encoder_ffn_dim"]),
        "audio_ds_hidden": str(ac["downsample_hidden_size"]),
        "audio_n_window": str(ac["n_window"]),
        "audio_n_window_infer": str(ac["n_window_infer"]),
        "audio_mels": str(ac["num_mel_bins"]),
        "text_hidden": str(xc["hidden_size"]),
        "text_ffn": str(xc["intermediate_size"]),
        "text_layers": str(xc["num_hidden_layers"]),
        "text_heads": str(xc["num_attention_heads"]),
        "text_kv_heads": str(xc["num_key_value_heads"]),
        "text_head_dim": str(xc["head_dim"]),
        "text_rope_theta": str(xc["rope_theta"]),
        "vocab_size": str(vocab_size),
        "eos_id": str(cfg.get("eos_token_id", 151645)),
        "asr_text_id": "151704",
    }

    # Write 64-byte aligned binary .pvox
    out_pvox.parent.mkdir(parents=True, exist_ok=True)
    header = bytearray()
    header += b"PVOX0001"
    header += struct.pack("<IIII", 1, len(kv_meta), len(vocab_bytes), len(entries))
    for k, v in kv_meta.items():
        kb, vb = k.encode("utf-8"), v.encode("utf-8")
        header += struct.pack("<I", len(kb)) + kb + struct.pack("<I", len(vb)) + vb
    for vb in vocab_bytes:
        header += struct.pack("<I", len(vb)) + vb

    table_meta = [(n.encode("utf-8"), dt, shp, db, sb) for n, dt, shp, db, sb in entries]
    table_size = sum(4 + len(nb) + 8 + 4 * len(shp) + 32 for nb, _, shp, _, _ in table_meta)

    def align64(x: int) -> int:
        return (x + 63) & ~63

    cur_off = align64(len(header) + table_size)
    table = bytearray()
    payload_plan: list[tuple[int, bytes]] = []
    for nb, dt, shp, db, sb in table_meta:
        d_off = cur_off
        payload_plan.append((d_off, db))
        cur_off = align64(cur_off + len(db))
        if sb:
            s_off = cur_off
            payload_plan.append((s_off, sb))
            cur_off = align64(cur_off + len(sb))
        else:
            s_off = 0
        table += struct.pack("<I", len(nb)) + nb
        table += struct.pack("<II", dt, len(shp))
        for dim in shp:
            table += struct.pack("<i", int(dim))
        table += struct.pack("<QQQQ", d_off, len(db), s_off, len(sb))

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
    ap.add_argument("--romanize", type=int, default=1)
    args = ap.parse_args()
    convert_qwen3_asr(args.raw_dir, args.out, args.quant, args.romanize)


if __name__ == "__main__":
    main()
