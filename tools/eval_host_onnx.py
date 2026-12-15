"""Host-side ONNX Runtime accuracy & numerical verification across all Phase 1 ASR candidates."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = Path(os.environ.get("PIXELVOICE_CACHE_DIR", str(ROOT / "models")))
EVAL_DIR = ROOT / "eval_suite"
SR = 16000


def load_vocab_from_tok_json(path: Path) -> list[str]:
    tok = json.loads(path.read_text(encoding="utf-8"))
    mv = tok.get("model", {}).get("vocab", {})
    max_id = max(mv.values()) if isinstance(mv, dict) else len(mv) - 1
    for a in tok.get("added_tokens", []):
        max_id = max(max_id, int(a["id"]))
    pieces = [""] * (max_id + 1)
    if isinstance(mv, dict):
        for p, i in mv.items():
            pieces[int(i)] = p
    else:
        for i, item in enumerate(mv):
            pieces[i] = item[0] if isinstance(item, list) else str(item)
    for a in tok.get("added_tokens", []):
        pieces[int(a["id"])] = a["content"]
    return pieces


def load_tokens_txt(path: Path) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    vocab: list[str] = []
    for idx, line in enumerate(lines):
        if " " in line:
            tok, id_s = line.rsplit(" ", 1)
            tid = int(id_s)
            if tid >= len(vocab):
                vocab.extend([""] * (tid + 1 - len(vocab)))
            vocab[tid] = tok
        else:
            vocab.append(line)
    return vocab


def spm_decode(vocab: list[str], ids: list[int], skip: set[int]) -> str:
    parts = []
    for i in ids:
        if i in skip or i < 0 or i >= len(vocab):
            continue
        p = vocab[i]
        if p in ("<blk>", "<unk>", "<EOU>", "<EOB>", "<pad>"):
            continue
        if len(p) == 6 and p.startswith("<0x") and p.endswith(">"):
            parts.append(chr(int(p[3:5], 16)))
        else:
            parts.append(p)
    return "".join(parts).replace("\u2581", " ").strip()


def compute_nemo_mel(pcm: np.ndarray, per_feature_norm: bool = True, preemph: float = 0.97) -> np.ndarray:
    """Exact NeMo 128-mel log spectrogram matching C++ bench::NemoMelExtractor."""
    n_fft, win_len, hop, n_mels = 512, 400, 160, 128
    # Pre-emphasis
    y = np.empty_like(pcm, dtype=np.float32)
    y[0] = pcm[0]
    if len(pcm) > 1:
        y[1:] = pcm[1:] - preemph * pcm[:-1]
    pad = n_fft // 2
    sig = np.pad(y, (pad, pad), mode="constant")
    n_frames = (len(sig) - n_fft) // hop + 1
    if n_frames <= 0:
        return np.zeros((1, n_mels, 0), dtype=np.float32)

    hann = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(win_len) / win_len)).astype(np.float32)
    win_full = np.zeros(n_fft, dtype=np.float32)
    off = (n_fft - win_len) // 2
    win_full[off : off + win_len] = hann

    # Slaney mel filterbank
    def hz2mel(hz: float) -> float:
        f_sp, min_log_hz = 200.0 / 3.0, 1000.0
        min_log_mel = min_log_hz / f_sp
        logstep = math.log(6.4) / 27.0
        return min_log_mel + math.log(hz / min_log_hz) / logstep if hz >= min_log_hz else hz / f_sp

    def mel2hz(mel: float) -> float:
        f_sp, min_log_hz = 200.0 / 3.0, 1000.0
        min_log_mel = min_log_hz / f_sp
        logstep = math.log(6.4) / 27.0
        return min_log_hz * math.exp(logstep * (mel - min_log_mel)) if mel >= min_log_mel else mel * f_sp

    mels = np.linspace(hz2mel(0.0), hz2mel(SR / 2.0), n_mels + 2)
    hz_pts = np.array([mel2hz(m) for m in mels])
    freqs = np.linspace(0.0, SR / 2.0, n_fft // 2 + 1)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(n_mels):
        fl, fc, fr = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        enorm = 2.0 / (fr - fl)
        up = (freqs - fl) / (fc - fl)
        dn = (fr - freqs) / (fr - fc)
        fb[m] = np.maximum(0.0, np.minimum(up, dn)) * enorm

    frames = np.lib.stride_tricks.as_strided(
        sig,
        shape=(n_frames, n_fft),
        strides=(sig.strides[0] * hop, sig.strides[0]),
    )
    spec = np.fft.rfft(frames * win_full[None, :], axis=-1)
    pwr = (spec.real**2 + spec.imag**2).astype(np.float32)
    mel = np.log(pwr @ fb.T + 5.9604645e-8).T.astype(np.float32)  # [128, T]
    if per_feature_norm and n_frames > 1:
        mean = mel.mean(axis=1, keepdims=True)
        std = mel.std(axis=1, ddof=1, keepdims=True) + 1e-5
        mel = (mel - mean) / std
    return mel[None, :, :]


def eval_moonshine_medium(manifest: list[dict[str, Any]], model_dir: Path) -> dict[str, Any]:
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    fe = ort.InferenceSession(str(model_dir / "frontend.onnx"), so, providers=["CPUExecutionProvider"])
    enc = ort.InferenceSession(str(model_dir / "encoder_int8.onnx"), so, providers=["CPUExecutionProvider"])
    adp = ort.InferenceSession(str(model_dir / "adapter_int8.onnx"), so, providers=["CPUExecutionProvider"])
    ckv = ort.InferenceSession(str(model_dir / "cross_kv_int8.onnx"), so, providers=["CPUExecutionProvider"])
    dec = ort.InferenceSession(str(model_dir / "decoder_kv_int8.onnx"), so, providers=["CPUExecutionProvider"])
    vocab = load_vocab_from_tok_json(model_dir / "tokenizer.json")

    fe_in = [i.name for i in fe.get_inputs()]
    enc_in = [i.name for i in enc.get_inputs()]
    adp_in = [i.name for i in adp.get_inputs()]
    ckv_in = [i.name for i in ckv.get_inputs()]
    dec_in = [i.name for i in dec.get_inputs()]

    clips_out = []
    for item in manifest:
        if item["bucket"] == "thermal":
            continue
        wav, _ = sf.read(str(EVAL_DIR / item["wav"]), dtype="float32")
        if float(np.sqrt(np.mean(wav**2))) < 0.012:
            clips_out.append({"id": item["id"], "bucket": item["bucket"], "text": ""})
            continue

        # Pad to multiple of 640
        pad = (-len(wav)) % 640
        if pad:
            wav = np.pad(wav, (0, pad))
        sample_buf = np.zeros((1, 79), dtype=np.float32)
        sample_len = np.array([0], dtype=np.int64)
        conv1_buf = np.zeros((1, 768, 4), dtype=np.float32)
        conv2_buf = np.zeros((1, 1536, 4), dtype=np.float32)
        frame_count = np.array([0], dtype=np.int64)

        feats, sample_buf, sample_len, conv1_buf, conv2_buf, frame_count = fe.run(
            None,
            dict(zip(fe_in, [wav[None, :], sample_buf, sample_len, conv1_buf, conv2_buf, frame_count])),
        )
        encoded = enc.run(None, {enc_in[0]: feats})[0]
        mem = adp.run(None, {adp_in[0]: encoded, adp_in[1]: np.array([0], dtype=np.int64)})[0]
        k_cross, v_cross = ckv.run(None, {ckv_in[0]: mem})

        k_self = np.zeros((14, 1, 10, 0, 64), dtype=np.float32)
        v_self = np.zeros((14, 1, 10, 0, 64), dtype=np.float32)
        tok = np.array([[1]], dtype=np.int64)
        ids = []
        max_steps = min(128, max(8, mem.shape[1] // 2 + 6))
        for _ in range(max_steps):
            feed = {}
            for name in dec_in:
                nl = name.lower()
                if "token" in nl or "input_id" in nl:
                    feed[name] = tok
                elif "self" in nl and "k" in nl:
                    feed[name] = k_self
                elif "self" in nl and "v" in nl:
                    feed[name] = v_self
                elif "cross" in nl and "k" in nl:
                    feed[name] = k_cross
                elif "cross" in nl and "v" in nl:
                    feed[name] = v_cross
            logits, k_self, v_self = dec.run(None, feed)
            nxt = int(np.argmax(logits[0, -1]))
            if nxt == 2:
                break
            ids.append(nxt)
            tok = np.array([[nxt]], dtype=np.int64)
        txt = spm_decode(vocab, ids, {0, 1, 2})
        print(f"  [moonshine-med] {item['id']:14s}: {txt}")
        clips_out.append({"id": item["id"], "bucket": item["bucket"], "text": txt})

    return {"model": "moonshine-v2-medium", "backend": "host-ort-int8", "is_streaming": True, "has_punctuation": True, "clips": clips_out, "summary": {}}


def eval_parakeet_tdt(manifest: list[dict[str, Any]], model_dir: Path) -> dict[str, Any]:
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    enc = ort.InferenceSession(str(model_dir / "encoder.int8.onnx"), so, providers=["CPUExecutionProvider"])
    dec = ort.InferenceSession(str(model_dir / "decoder.int8.onnx"), so, providers=["CPUExecutionProvider"])
    jn = ort.InferenceSession(str(model_dir / "joiner.int8.onnx"), so, providers=["CPUExecutionProvider"])
    vocab = load_tokens_txt(model_dir / "tokens.txt")
    blank = len(vocab) - 1

    enc_in = [i.name for i in enc.get_inputs()]
    dec_in = [i.name for i in dec.get_inputs()]
    jn_in = [i.name for i in jn.get_inputs()]
    dec_st_shape = dec.get_inputs()[2].shape
    n_layers, hid = int(dec_st_shape[0]), int(dec_st_shape[2])

    clips_out = []
    for item in manifest:
        if item["bucket"] == "thermal":
            continue
        wav, _ = sf.read(str(EVAL_DIR / item["wav"]), dtype="float32")
        if float(np.sqrt(np.mean(wav**2))) < 0.012:
            clips_out.append({"id": item["id"], "bucket": item["bucket"], "text": ""})
            continue
        mel = compute_nemo_mel(wav, per_feature_norm=True)
        e_out, e_len = enc.run(None, {enc_in[0]: mel, enc_in[1]: np.array([mel.shape[2]], dtype=np.int64)})
        T_enc = int(e_len[0])

        h = np.zeros((n_layers, 1, hid), dtype=np.float32)
        c = np.zeros((n_layers, 1, hid), dtype=np.float32)

        def run_dec(tok_id: int):
            nonlocal h, c
            # Exact input order from onnx_signatures.json: targets, target_length, states.1, onnx::Slice_3
            feed = {
                dec_in[0]: np.array([[tok_id]], dtype=np.int32),
                dec_in[1]: np.array([1], dtype=np.int32),
                dec_in[2]: h,
                dec_in[3]: c,
            }
            out = dec.run(None, feed)
            # Exact output order: outputs, prednet_lengths, states (h), 162 (c)
            h, c = out[2], out[3]
            return out[0]

        dec_vec = run_dec(blank)
        ids = []
        t = 0
        emitted = 0
        while t < T_enc:
            ef = e_out[:, :, t : t + 1]
            logits = jn.run(None, {jn_in[0]: ef, jn_in[1]: dec_vec})[0].reshape(-1)
            tok = int(np.argmax(logits[: len(vocab)]))
            dur = int(np.argmax(logits[len(vocab) :])) if len(logits) > len(vocab) else 1
            if tok != blank:
                ids.append(tok)
                dec_vec = run_dec(tok)
                emitted += 1
                if dur == 0 and emitted >= 5:
                    dur = 1
            else:
                if dur == 0:
                    dur = 1
            if dur > 0:
                t += dur
                emitted = 0
        txt = spm_decode(vocab, ids, {blank})
        print(f"  [parakeet-tdt ] {item['id']:14s}: {txt}")
        clips_out.append({"id": item["id"], "bucket": item["bucket"], "text": txt})

    return {"model": "parakeet-tdt-0.6b-v2", "backend": "host-ort-int8", "is_streaming": False, "has_punctuation": True, "clips": clips_out, "summary": {}}


def eval_parakeet_eou(manifest: list[dict[str, Any]], model_dir: Path) -> dict[str, Any]:
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    enc = ort.InferenceSession(str(model_dir / "encoder-model.int8.onnx"), so, providers=["CPUExecutionProvider"])
    dj = ort.InferenceSession(str(model_dir / "decoder_joint-model.int8.onnx"), so, providers=["CPUExecutionProvider"])
    vocab = load_tokens_txt(model_dir / "vocab.txt")
    # Find blank id (usually last token or '<blk>')
    blank = next((i for i, v in enumerate(vocab) if v == "<blk>"), len(vocab) - 1)
    enc_in = [i.name for i in enc.get_inputs()]
    dj_in = [i.name for i in dj.get_inputs()]
    print("  [eou] enc_in:", [(i.name, i.shape) for i in enc.get_inputs()])
    print("  [eou] dj_in :", [(i.name, i.shape) for i in dj.get_inputs()])

    clips_out = []
    for item in manifest:
        if item["bucket"] == "thermal":
            continue
        wav, _ = sf.read(str(EVAL_DIR / item["wav"]), dtype="float32")
        if float(np.sqrt(np.mean(wav**2))) < 0.012:
            clips_out.append({"id": item["id"], "bucket": item["bucket"], "text": ""})
            continue
        # EOU config has normalize_type="" / "NA" -> per_feature_norm=False
        mel = compute_nemo_mel(wav, per_feature_norm=False)
        T_total = mel.shape[2]
        # Exact shapes from onnx_signatures.json: [B=1, 17, 70, 512] and [B=1, 17, 512, 8]
        cache_ch = np.zeros((1, 17, 70, 512), dtype=np.float32)
        cache_tm = np.zeros((1, 17, 512, 8), dtype=np.float32)
        cache_len = np.array([0], dtype=np.int64)
        h = np.zeros((1, 1, 640), dtype=np.float32)
        c = np.zeros((1, 1, 640), dtype=np.float32)
        prev_tok = blank
        ids = []

        # Stream in 16-frame chunks (160 ms) with 9-frame pre-encode cache overlap
        chunk_shift = 16
        for start in range(0, T_total, chunk_shift):
            end = min(T_total, start + chunk_shift)
            pre_start = max(0, start - 9)
            chunk_mel = mel[:, :, pre_start:end]
            if chunk_mel.shape[2] < 4:
                continue
            e_feed = {
                enc_in[0]: chunk_mel,
                enc_in[1]: np.array([chunk_mel.shape[2]], dtype=np.int64),
                enc_in[2]: cache_ch,
                enc_in[3]: cache_tm,
                enc_in[4]: cache_len,
            }
            e_out = enc.run(None, e_feed)
            enc_hid, enc_len = e_out[0], int(e_out[1][0])
            cache_ch, cache_tm, cache_len = e_out[2], e_out[3], e_out[4]

            for t in range(enc_len):
                ef = enc_hid[:, :, t : t + 1]
                for _ in range(5):
                    # Exact 5 inputs: encoder_outputs, targets, target_length, input_states_1, input_states_2
                    dj_feed = {
                        dj_in[0]: ef,
                        dj_in[1]: np.array([[prev_tok]], dtype=np.int32),
                        dj_in[2]: np.array([1], dtype=np.int32),
                        dj_in[3]: h,
                        dj_in[4]: c,
                    }
                    dj_out = dj.run(None, dj_feed)
                    logits = dj_out[0].reshape(-1)
                    tok = int(np.argmax(logits))
                    if tok == blank:
                        break
                    ids.append(tok)
                    prev_tok = tok
                    h, c = dj_out[2], dj_out[3]
        txt = spm_decode(vocab, ids, {blank})
        print(f"  [parakeet-eou ] {item['id']:14s}: {txt}")
        clips_out.append({"id": item["id"], "bucket": item["bucket"], "text": txt})

    return {"model": "parakeet-realtime-eou-120m", "backend": "host-ort-int8", "is_streaming": True, "has_punctuation": False, "clips": clips_out, "summary": {}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["moonshine", "parakeet", "eou", "all"], default="all")
    args = ap.parse_args()
    manifest = [json.loads(l) for l in (EVAL_DIR / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    out_dir = ROOT / "docs" / "benchmarks" / "host_verify"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.model in ("moonshine", "all"):
        res = eval_moonshine_medium(manifest, MODELS_DIR / "moonshine_v2_medium_onnx")
        (out_dir / "moonshine_host.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    if args.model in ("parakeet", "all"):
        res = eval_parakeet_tdt(manifest, MODELS_DIR / "parakeet_tdt_06b_v2_int8")
        (out_dir / "parakeet_host.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    if args.model in ("eou", "all"):
        res = eval_parakeet_eou(manifest, MODELS_DIR / "parakeet_eou_120m_onnx")
        (out_dir / "eou_host.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
