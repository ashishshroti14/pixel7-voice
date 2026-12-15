"""Convert Moonshine v2 Streaming safetensors into 64-byte-aligned .pvox binary format.

Packs linear weights into 4-row cache-line tiles (Q8_0 or Q4_0) for ARMv8.2-A NEON `sdot`,
pre-adds MoonshineStreamingLayerNorm's unit_offset (+1.0) into encoder gammas,
keeps frontend convs/norms in FP32 and token/pos embeddings in FP16,
and embeds the full UTF-8 vocabulary directly inside the .pvox header.
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np
from safetensors import safe_open

DTYPE_FP32 = 0
DTYPE_FP16 = 1
DTYPE_Q8_0_PACKED4 = 2
DTYPE_Q4_0_PACKED4 = 3
DTYPE_INT32 = 4
DTYPE_Q4_0_K4X4 = 5
BLOCK = 32


def pack_q8_0_4row(w: np.ndarray) -> tuple[bytes, bytes]:
    """Pack [N, K] float32 weight into 4-row tiles of Q8_0 (fp16 scales + 64B-aligned int8)."""
    assert w.ndim == 2
    N, K = w.shape
    assert N % 4 == 0 and K % BLOCK == 0, f"Shape {(N, K)} must be multiple of (4, 32)"
    ntiles = N // 4
    nb = K // BLOCK
    # Reshape to [ntiles, 4, nb, 32] -> transpose to [ntiles, nb, 4, 32]
    t = w.reshape(ntiles, 4, nb, BLOCK).transpose(0, 2, 1, 3)
    amax = np.max(np.abs(t), axis=-1)  # [ntiles, nb, 4]
    scales = (amax / 127.0).astype(np.float32)
    inv = np.where(scales > 0.0, 1.0 / scales, 0.0)
    qs = np.clip(np.rint(t * inv[..., None]), -127, 127).astype(np.int8)
    scales_f16 = scales.astype(np.float16)
    return scales_f16.tobytes(), qs.tobytes()


def pack_q4_0_4row(w: np.ndarray) -> tuple[bytes, bytes]:
    """Pack [N, K] float32 weight into 4-row tiles of Q4_0 (1 cache line = 64B per 4x32 tile)."""
    assert w.ndim == 2
    N, K = w.shape
    assert N % 4 == 0 and K % BLOCK == 0, f"Shape {(N, K)} must be multiple of (4, 32)"
    ntiles = N // 4
    nb = K // BLOCK
    t = w.reshape(ntiles, 4, nb, BLOCK).transpose(0, 2, 1, 3)
    amax = np.max(np.abs(t), axis=-1)  # [ntiles, nb, 4]
    scales = (amax / 7.0).astype(np.float32)
    inv = np.where(scales > 0.0, 1.0 / scales, 0.0)
    q = np.clip(np.rint(t * inv[..., None]), -8, 7).astype(np.int16) + 8  # [0..15]
    lo = q[..., :16].astype(np.uint8)
    hi = q[..., 16:].astype(np.uint8)
    packed = (lo & 0x0F) | ((hi & 0x0F) << 4)  # [ntiles, nb, 4, 16]
    scales_f16 = scales.astype(np.float16)
    return scales_f16.tobytes(), packed.tobytes()


def pack_q4_0_k4x4(w: np.ndarray) -> tuple[bytes, bytes]:
    """Pack [N, K] float32 weight into Tensor G2 4x4 K-interleaved signed Q4_0 for vdotq_laneq_s32.

    Uses optimal signed-max scaling [-8..+7] (100% of int4 dynamic range) and packs pairs of
    4x4 K-groups (g=2p, g=2p+1) as two's-complement low/high nibbles (64B = 1 ARM64 cache line).
    """
    assert w.ndim == 2
    N, K = w.shape
    assert N % 4 == 0 and K % BLOCK == 0, f"Shape {(N, K)} must be multiple of (4, 32)"
    ntiles = N // 4
    nb = K // BLOCK
    t = w.reshape(ntiles, 4, nb, BLOCK).transpose(0, 2, 1, 3)  # [ntiles, nb, 4, 32]
    max_pos = np.max(np.maximum(t, 0.0), axis=-1) / 7.0
    max_neg = np.max(np.maximum(-t, 0.0), axis=-1) / 8.0
    scales = np.maximum(max_pos, max_neg).astype(np.float32)  # [ntiles, nb, 4]
    inv = np.where(scales > 0.0, 1.0 / scales, 0.0)
    q = np.clip(np.rint(t * inv[..., None]), -8, 7).astype(np.int8)  # [ntiles, nb, 4, 32]
    # Reorder [ntiles, nb, 4, 8, 4] -> [ntiles, nb, 8, 4, 4] -> pairs [ntiles, nb, 4, 2, 16]
    qg = q.reshape(ntiles, nb, 4, 8, 4).transpose(0, 1, 3, 2, 4).reshape(ntiles, nb, 4, 2, 16)
    lo = qg[..., 0, :].astype(np.uint8) & 0x0F
    hi = qg[..., 1, :].astype(np.uint8) & 0x0F
    packed = (lo | (hi << 4)).astype(np.uint8)  # [ntiles, nb, 4, 16] = 64B/tile
    scales_f16 = scales.astype(np.float16)
    return scales_f16.tobytes(), packed.tobytes()


def load_vocab_from_tokenizer_json(tok_path: Path, vocab_size: int) -> list[str]:
    tok = json.loads(tok_path.read_text(encoding="utf-8"))
    model_vocab = tok.get("model", {}).get("vocab", {})
    pieces = [""] * vocab_size
    if isinstance(model_vocab, dict):
        for piece, idx in model_vocab.items():
            if 0 <= idx < vocab_size:
                pieces[idx] = piece
    elif isinstance(model_vocab, list):
        for idx, item in enumerate(model_vocab):
            if idx < vocab_size:
                pieces[idx] = item[0] if isinstance(item, list) else str(item)
    for added in tok.get("added_tokens", []):
        idx = added.get("id", -1)
        if 0 <= idx < vocab_size:
            pieces[idx] = added.get("content", "")
    return pieces


def should_quantize(name: str, shape: tuple[int, ...]) -> bool:
    if len(shape) != 2:
        return False
    if "embedder" in name or "embed_tokens" in name or "pos_emb" in name:
        return False
    return shape[0] % 4 == 0 and shape[1] % BLOCK == 0


def convert(model_dir: Path, out_path: Path, quant: str) -> None:
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    enc_cfg = cfg["encoder_config"]
    vocab_size = int(cfg["vocab_size"])
    vocab = load_vocab_from_tokenizer_json(model_dir / "tokenizer.json", vocab_size)

    kv_meta = {
        "arch": "moonshine_streaming",
        "quant": quant,
        "enc_dim": str(enc_cfg["hidden_size"]),
        "enc_ffn": str(enc_cfg["intermediate_size"]),
        "enc_layers": str(enc_cfg["num_hidden_layers"]),
        "enc_heads": str(enc_cfg["num_attention_heads"]),
        "dec_dim": str(cfg["hidden_size"]),
        "dec_ffn": str(cfg["intermediate_size"]),
        "dec_layers": str(cfg["num_hidden_layers"]),
        "dec_heads": str(cfg["num_attention_heads"]),
        "head_dim": str(cfg["head_dim"]),
        "rotary_dim": str(int(cfg["head_dim"] * cfg["rope_parameters"]["partial_rotary_factor"])),
        "rope_theta": str(cfg["rope_parameters"]["rope_theta"]),
        "vocab_size": str(vocab_size),
        "bos_id": str(cfg["bos_token_id"]),
        "eos_id": str(cfg["eos_token_id"]),
        "max_pos": str(cfg["max_position_embeddings"]),
        "frame_len": str(int(round(enc_cfg["sample_rate"] * enc_cfg["frame_ms"] / 1000.0))),
        "sliding_windows": json.dumps(enc_cfg["sliding_windows"]),
    }

    tensor_entries: list[dict] = []
    blobs: list[bytes] = []

    with safe_open(str(model_dir / "model.safetensors"), framework="numpy", device="cpu") as f:
        keys = sorted(f.keys())
        for name in keys:
            arr = f.get_tensor(name).astype(np.float32)

            # Pre-apply MoonshineStreamingLayerNorm's unit_offset (+1.0) on encoder gammas!
            if name.startswith("model.encoder.") and name.endswith(".gamma"):
                arr = arr + 1.0

            # Pre-transpose & Q8_0-pack frontend causal conv1/conv2 [C_out, C_in, K] -> [C_out, K * C_in]
            # Cuts frontend weight DRAM traffic by 16x (4x smaller Q8 + 4x4 tiled GEMM reuse)!
            if name in ("model.encoder.embedder.conv1.weight", "model.encoder.embedder.conv2.weight"):
                co, ci, k = arr.shape
                arr_2d = np.ascontiguousarray(arr.transpose(0, 2, 1).reshape(co, k * ci))
                sc_bytes, data_bytes = pack_q8_0_4row(arr_2d)
                tensor_entries.append({
                    "name": name, "dtype": DTYPE_Q8_0_PACKED4, "shape": [co, k * ci],
                    "data_blob": len(blobs), "data_bytes": len(data_bytes),
                    "scale_blob": len(blobs) + 1, "scale_bytes": len(sc_bytes),
                })
                blobs.append(data_bytes)
                blobs.append(sc_bytes)
                continue

            shape = list(arr.shape)
            if should_quantize(name, arr.shape):
                # Keep proj_out (LM head) and decoder proj at Q8_0 in q4_hybrid, or Q4_0 in pure q4_0
                use_q4 = (quant == "q4_0") or (quant == "q4_hybrid" and name != "proj_out.weight" and name != "model.decoder.proj.weight")
                if use_q4:
                    sc_bytes, data_bytes = pack_q4_0_4row(arr)
                    dtype = DTYPE_Q4_0_PACKED4
                else:
                    sc_bytes, data_bytes = pack_q8_0_4row(arr)
                    dtype = DTYPE_Q8_0_PACKED4
                tensor_entries.append({
                    "name": name, "dtype": dtype, "shape": shape,
                    "data_blob": len(blobs), "data_bytes": len(data_bytes),
                    "scale_blob": len(blobs) + 1, "scale_bytes": len(sc_bytes),
                })
                blobs.append(data_bytes)
                blobs.append(sc_bytes)
            elif name in ("model.decoder.embed_tokens.weight", "model.decoder.pos_emb.weight"):
                data_bytes = arr.astype(np.float16).tobytes()
                tensor_entries.append({
                    "name": name, "dtype": DTYPE_FP16, "shape": shape,
                    "data_blob": len(blobs), "data_bytes": len(data_bytes),
                    "scale_blob": -1, "scale_bytes": 0,
                })
                blobs.append(data_bytes)
            else:
                # Frontend convs/linear, biases, layernorms stay FP32 (tiny total size, exact precision)
                data_bytes = arr.astype(np.float32).tobytes()
                tensor_entries.append({
                    "name": name, "dtype": DTYPE_FP32, "shape": shape,
                    "data_blob": len(blobs), "data_bytes": len(data_bytes),
                    "scale_blob": -1, "scale_bytes": 0,
                })
                blobs.append(data_bytes)

    # First pass: compute exact header byte length so we can compute 64-byte aligned offsets
    def build_header(offsets: list[tuple[int, int]]) -> bytes:
        parts = [b"PVOX0001", struct.pack("<IIII", 1, len(kv_meta), len(vocab), len(tensor_entries))]
        for k, v in kv_meta.items():
            kb, vb = k.encode("utf-8"), v.encode("utf-8")
            parts.append(struct.pack("<I", len(kb)) + kb + struct.pack("<I", len(vb)) + vb)
        for p in vocab:
            pb = p.encode("utf-8")
            parts.append(struct.pack("<I", len(pb)) + pb)
        for idx, te in enumerate(tensor_entries):
            nb = te["name"].encode("utf-8")
            d_off, s_off = offsets[idx]
            shape_pack = struct.pack(f"<{len(te['shape'])}i", *te["shape"])
            parts.append(
                struct.pack("<I", len(nb)) + nb +
                struct.pack("<II", te["dtype"], len(te["shape"])) +
                shape_pack +
                struct.pack("<QQQQ", d_off, te["data_bytes"], s_off, te["scale_bytes"])
            )
        return b"".join(parts)

    dummy_offsets = [(0, 0)] * len(tensor_entries)
    hdr_len = len(build_header(dummy_offsets))
    cur = (hdr_len + 63) & ~63

    blob_offsets: list[int] = []
    for b in blobs:
        cur = (cur + 63) & ~63
        blob_offsets.append(cur)
        cur += len(b)

    real_offsets: list[tuple[int, int]] = []
    for te in tensor_entries:
        d_off = blob_offsets[te["data_blob"]]
        s_off = blob_offsets[te["scale_blob"]] if te["scale_blob"] >= 0 else 0
        real_offsets.append((d_off, s_off))

    header = build_header(real_offsets)
    assert len(header) == hdr_len

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as out:
        out.write(header)
        pos = len(header)
        for idx, b in enumerate(blobs):
            target = blob_offsets[idx]
            if target > pos:
                out.write(b"\x00" * (target - pos))
                pos = target
            out.write(b)
            pos += len(b)

    mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Wrote {out_path} ({mb:.2f} MB, quant={quant}, {len(tensor_entries)} tensors)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--quant", choices=["q8_0", "q4_0", "q4_hybrid"], default="q4_hybrid")
    args = ap.parse_args()
    convert(args.model_dir, args.out, args.quant)


if __name__ == "__main__":
    main()
