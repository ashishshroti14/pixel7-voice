"""Convert clean FP32 Parakeet TDT 0.6B v2 (encoder-model.onnx + decoder_joint-model.onnx + vocab.txt)
or INT8 ONNX to bare-metal Q4_0 / Q8_0 .pvox with zero double-quantization error."""

from __future__ import annotations

import argparse
import math
import struct
import time
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

from convert_pvox import (
    DTYPE_FP16,
    DTYPE_FP32,
    DTYPE_Q4_0_K4X4,
    DTYPE_Q4_0_PACKED4,
    DTYPE_Q8_0_PACKED4,
    pack_q4_0_4row,
    pack_q4_0_k4x4,
    pack_q8_0_4row,
)


def slaney_nemo_mel_filters(sr: int = 16000, n_fft: int = 512, n_mels: int = 128) -> np.ndarray:
    f_min, f_max = 0.0, sr / 2.0
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = math.log(6.4) / 27.0

    def hz_to_mel(hz: float) -> float:
        return min_log_mel + math.log(hz / min_log_hz) / logstep if hz >= min_log_hz else (hz - f_min) / f_sp

    def mel_to_hz(m: float) -> float:
        return min_log_hz * math.exp(logstep * (m - min_log_mel)) if m >= min_log_mel else f_min + f_sp * m

    n_bins = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, f_max, n_bins, dtype=np.float64)
    m_pts = np.linspace(hz_to_mel(f_min), hz_to_mel(f_max), n_mels + 2)
    f_pts = np.array([mel_to_hz(float(m)) for m in m_pts], dtype=np.float64)

    filters = np.zeros((n_mels, n_bins), dtype=np.float64)
    for m in range(n_mels):
        f_l, f_c, f_r = f_pts[m], f_pts[m + 1], f_pts[m + 2]
        lower = (fft_freqs - f_l) / (f_c - f_l)
        upper = (f_r - fft_freqs) / (f_r - f_c)
        filters[m] = np.maximum(0.0, np.minimum(lower, upper)) * (2.0 / (f_r - f_l))
    return filters.astype(np.float32)


class OnnxExtractor:
    def __init__(self, onnx_path: Path):
        self.model = onnx.load(str(onnx_path))
        self.inits: dict[str, np.ndarray] = {
            init.name: numpy_helper.to_array(init) for init in self.model.graph.initializer
        }
        self.node_by_out: dict[str, onnx.NodeProto] = {}
        for n in self.model.graph.node:
            for o in n.output:
                self.node_by_out[o] = n

    def get_tensor(self, name: str) -> np.ndarray:
        if name in self.inits:
            return self.inits[name]
        if name in self.node_by_out and self.node_by_out[name].op_type == "Constant":
            for a in self.node_by_out[name].attribute:
                if a.name == "value":
                    return numpy_helper.to_array(a.t)
        raise KeyError(f"Tensor not found: {name}")

    def find_conv_w_b(self, node_substr: str) -> tuple[np.ndarray, np.ndarray | None]:
        for n in self.model.graph.node:
            if n.op_type == "Conv" and node_substr in n.name:
                w = self.get_tensor(n.input[1]).astype(np.float32)
                b = self.get_tensor(n.input[2]).astype(np.float32) if len(n.input) > 2 and n.input[2] else None
                return w, b
        raise KeyError(f"No Conv matching '{node_substr}'")

    def find_matmul_w(self, node_substr: str) -> np.ndarray:
        for n in self.model.graph.node:
            if n.op_type == "MatMul" and node_substr in n.name:
                return self.get_tensor(n.input[1]).astype(np.float32)
        raise KeyError(f"No MatMul matching '{node_substr}'")

    def find_pos_enc_pe(self) -> np.ndarray:
        for n in self.model.graph.node:
            if n.op_type == "Slice" and "/pos_enc/Slice" in n.name:
                return self.get_tensor(n.input[0]).astype(np.float32)
        raise KeyError("pos_enc Slice not found")


def load_parakeet_vocab(tokens_txt: Path) -> list[bytes]:
    pairs: list[tuple[int, str]] = []
    for line in tokens_txt.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.rsplit(" ", 1)
        if len(parts) == 2:
            pairs.append((int(parts[1]), parts[0]))
    max_id = max(i for i, _ in pairs)
    vocab = [b""] * (max_id + 1)
    for idx, piece in pairs:
        vocab[idx] = piece.replace("\u2581", " ").encode("utf-8")
    return vocab


def write_pvox_raw_vocab(out_pvox: Path, kv_meta: dict[str, str], vocab_bytes: list[bytes],
                         entries: list[tuple[str, int, list[int], bytes, bytes]]) -> None:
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
    plan: list[tuple[int, bytes]] = []
    for nb, dt, shp, db, sb in table_meta:
        d_off = cur_off
        plan.append((d_off, db))
        cur_off = align64(cur_off + len(db))
        if sb:
            s_off = cur_off
            plan.append((s_off, sb))
            cur_off = align64(cur_off + len(sb))
        else:
            s_off = 0
        table += struct.pack("<I", len(nb)) + nb + struct.pack("<II", dt, len(shp))
        for d in shp:
            table += struct.pack("<i", int(d))
        table += struct.pack("<QQQQ", d_off, len(db), s_off, len(sb))

    with out_pvox.open("wb") as wf:
        wf.write(header)
        wf.write(table)
        pos = len(header) + len(table)
        for off, blob in plan:
            if off > pos:
                wf.write(b"\x00" * (off - pos))
            wf.write(blob)
            pos = off + len(blob)


def convert_parakeet_fp32(model_dir: Path, out_pvox: Path, quant: str = "q4_k4x4") -> None:
    t0 = time.time()
    is_g2 = (quant == "q4_k4x4")
    if is_g2:
        pack_lin = pack_q4_0_k4x4
        lin_dt = DTYPE_Q4_0_K4X4
    elif quant == "q4_0":
        pack_lin = pack_q4_0_4row
        lin_dt = DTYPE_Q4_0_PACKED4
    else:
        pack_lin = pack_q8_0_4row
        lin_dt = DTYPE_Q8_0_PACKED4

    entries: list[tuple[str, int, list[int], bytes, bytes]] = []

    def add_f32(name: str, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr.astype(np.float32))
        entries.append((name, DTYPE_FP32, list(a.shape), a.tobytes(), b""))

    def add_f16(name: str, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr.astype(np.float16))
        entries.append((name, DTYPE_FP16, list(a.shape), a.tobytes(), b""))

    def add_lin(name: str, w_out_in: np.ndarray, force_q8: bool = False) -> None:
        w = np.ascontiguousarray(w_out_in.astype(np.float32))
        if force_q8:
            sc, qs = pack_q8_0_4row(w)
            entries.append((name, DTYPE_Q8_0_PACKED4, list(w.shape), qs, sc))
        else:
            sc, qs = pack_lin(w)
            entries.append((name, lin_dt, list(w.shape), qs, sc))

    add_f32("mel.filters", slaney_nemo_mel_filters(16000, 512, 128))

    print(f"Loading clean FP32 Parakeet TDT encoder from {model_dir} (mode={quant})...", flush=True)
    enc = OnnxExtractor(model_dir / "encoder-model.onnx")

    pe_full = enc.find_pos_enc_pe()
    pe_2d = pe_full[0] if pe_full.ndim == 3 else pe_full
    center = pe_2d.shape[0] // 2
    pos_radius = 256 if is_g2 else 512  # 256 covers up to T=256 (~20.5s window), zero sa_pos GEMM!
    pe_slice = pe_2d[center - pos_radius : center + pos_radius + 1].astype(np.float32)
    if not is_g2:
        add_f16("pos_enc.pe", pe_slice)

    # Pre-encode convs: pack 1x1 pointwise conv.3 & conv.6 [256, 256] into Q8_0_PACKED4 for 8x faster NEON GEMM!
    for idx in (0, 2, 3, 5, 6):
        w, b = enc.find_conv_w_b(f"/pre_encode/conv/conv.{idx}/Conv")
        if idx in (3, 6):
            add_lin(f"pre_encode.conv.{idx}.weight", w[:, :, 0, 0], force_q8=True)
        else:
            add_f32(f"pre_encode.conv.{idx}.weight", w)
        add_f32(f"pre_encode.conv.{idx}.bias", b if b is not None else enc.get_tensor(f"pre_encode.conv.{idx}.bias"))

    add_lin("pre_encode.out.weight", enc.find_matmul_w("/pre_encode/out/MatMul").T, force_q8=True)
    add_f32("pre_encode.out.bias", enc.get_tensor("pre_encode.out.bias"))

    for l in range(24):
        lp = f"layers.{l}."
        npref = f"/layers.{l}/"
        for ln_name in ("norm_feed_forward1", "norm_self_att", "norm_conv", "norm_feed_forward2", "norm_out"):
            add_f32(lp + ln_name + ".weight", enc.get_tensor(lp + ln_name + ".weight"))
            add_f32(lp + ln_name + ".bias", enc.get_tensor(lp + ln_name + ".bias"))
        add_f32(lp + "self_attn.pos_bias_u", enc.get_tensor(lp + "self_attn.pos_bias_u"))
        add_f32(lp + "self_attn.pos_bias_v", enc.get_tensor(lp + "self_attn.pos_bias_v"))

        add_lin(lp + "ffn1.linear1.weight", enc.find_matmul_w(npref + "feed_forward1/linear1/MatMul").T)
        add_lin(lp + "ffn1.linear2.weight", enc.find_matmul_w(npref + "feed_forward1/linear2/MatMul").T)

        if is_g2:
            # Fuse Q, K, V into one [3072, 1024] GEMM (-48 barriers/pass, 3x fewer X reads!)
            wq = enc.find_matmul_w(npref + "self_attn/linear_q/MatMul").T
            wk = enc.find_matmul_w(npref + "self_attn/linear_k/MatMul").T
            wv = enc.find_matmul_w(npref + "self_attn/linear_v/MatMul").T
            add_lin(lp + "self_attn.linear_qkv.weight", np.vstack([wq, wk, wv]))

            # Precompute exact FP32->FP16 head-major static pos_proj [8, 2*R+1, 128] (ZERO sa_pos GEMM!)
            wpos = enc.find_matmul_w(npref + "self_attn/linear_pos/MatMul")  # [1024, 1024]
            p_proj = (pe_slice @ wpos).reshape(2 * pos_radius + 1, 8, 128).transpose(1, 0, 2)
            add_f16(lp + "self_attn.pos_proj_f16", p_proj)
            add_lin(lp + "self_attn.linear_out.weight", enc.find_matmul_w(npref + "self_attn/linear_out/MatMul").T)
        else:
            for proj in ("linear_q", "linear_k", "linear_v", "linear_pos", "linear_out"):
                add_lin(lp + f"self_attn.{proj}.weight", enc.find_matmul_w(npref + f"self_attn/{proj}/MatMul").T)

        pw1, _ = enc.find_conv_w_b(npref + "conv/pointwise_conv1/Conv")
        add_lin(lp + "conv.pw1.weight", pw1[:, :, 0])
        dw, dw_b = enc.find_conv_w_b(npref + "conv/depthwise_conv/Conv")
        add_f32(lp + "conv.dw.weight", dw[:, 0, :])
        add_f32(lp + "conv.dw.bias", dw_b)
        pw2, _ = enc.find_conv_w_b(npref + "conv/pointwise_conv2/Conv")
        add_lin(lp + "conv.pw2.weight", pw2[:, :, 0])

        add_lin(lp + "ffn2.linear1.weight", enc.find_matmul_w(npref + "feed_forward2/linear1/MatMul").T)
        add_lin(lp + "ffn2.linear2.weight", enc.find_matmul_w(npref + "feed_forward2/linear2/MatMul").T)

    print("Extracting clean FP32 Parakeet TDT LSTM predictor + joiner...", flush=True)
    dj = OnnxExtractor(model_dir / "decoder_joint-model.onnx")
    add_f32("decoder.embed.weight", dj.get_tensor("decoder.prediction.embed.weight"))

    lstm_nodes = [n for n in dj.model.graph.node if n.op_type == "LSTM"]
    assert len(lstm_nodes) == 2
    for li, ln in enumerate(lstm_nodes):
        # Standard ONNX FP32 LSTM has W [1, 4H, D] and R [1, 4H, H] (already [out, in]!)
        w_f32 = dj.get_tensor(ln.input[1])[0]
        r_f32 = dj.get_tensor(ln.input[2])[0]
        b_all = dj.get_tensor(ln.input[3])[0].astype(np.float32)
        b_sum = b_all[:2560] + b_all[2560:]
        if is_g2:
            # Fuse [W, R] into single [2560, 1280] Q8_0_PACKED4 GEMV (zero autoregressive predictor drift, halves barriers!)
            wr = np.hstack([w_f32, r_f32])
            add_lin(f"decoder.lstm.{li}.WR", wr, force_q8=True)
        else:
            add_lin(f"decoder.lstm.{li}.W", w_f32, force_q8=True)
            add_lin(f"decoder.lstm.{li}.R", r_f32, force_q8=True)
        add_f32(f"decoder.lstm.{li}.B", b_sum)

    w_enc = dj.find_matmul_w("/joint/enc/MatMul").T
    w_pred = dj.find_matmul_w("/joint/pred/MatMul").T
    w_out = dj.find_matmul_w("/joint/joint_net/joint_net.2/MatMul").T
    w_out_pad = np.vstack([w_out, np.zeros((2, w_out.shape[1]), dtype=np.float32)])
    b_out_pad = np.concatenate([dj.get_tensor("joint.joint_net.2.bias").astype(np.float32), np.zeros(2, dtype=np.float32)])

    add_lin("joiner.enc.weight", w_enc, force_q8=True)
    add_f32("joiner.enc.bias", dj.get_tensor("joint.enc.bias"))
    add_lin("joiner.pred.weight", w_pred, force_q8=True)
    add_f32("joiner.pred.bias", dj.get_tensor("joint.pred.bias"))
    add_lin("joiner.out.weight", w_out_pad, force_q8=True)
    add_f32("joiner.out.bias", b_out_pad)

    vocab_file = model_dir / "vocab.txt"
    if not vocab_file.exists():
        vocab_file = model_dir / "tokens.txt"
    vocab_bytes = load_parakeet_vocab(vocab_file)
    kv_meta = {
        "arch": "parakeet_tdt",
        "quant": quant,
        "source": "fp32_clean",
        "d_model": "1024",
        "num_layers": "24",
        "num_heads": "8",
        "ffn_dim": "4096",
        "pred_dim": "640",
        "vocab_size": "1025",
        "blank_id": "1024",
        "num_durations": "5",
        "pos_radius": str(pos_radius),
    }
    write_pvox_raw_vocab(out_pvox, kv_meta, vocab_bytes, entries)
    mb = out_pvox.stat().st_size / (1024 * 1024)
    print(f"Wrote CLEAN FP32->{quant} {out_pvox} ({mb:.2f} MB, {len(entries)} tensors) in {time.time() - t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--quant", choices=["q4_k4x4", "q4_0", "q8_0"], default="q4_k4x4")
    args = ap.parse_args()
    convert_parakeet_fp32(args.model_dir, args.out, args.quant)


if __name__ == "__main__":
    main()
