"""Download Phase 1 candidate ASR models + inspect ONNX I/O signatures."""

from __future__ import annotations

import json
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"

DOWNLOADS: dict[str, tuple[str, list[str]]] = {
    "moonshine_v2_medium_onnx": (
        "Masterx/moonshine-streaming-medium-ONNX",
        [
            "frontend.onnx",
            "encoder_int8.onnx",
            "adapter_int8.onnx",
            "cross_kv_int8.onnx",
            "decoder_kv_int8.onnx",
            "streaming_config.json",
            "config.json",
            "tokenizer.json",
        ],
    ),
    "moonshine_v2_small_onnx": (
        "Immortalizer/moonshine-streaming-small-onnx",
        [
            "encoder_model_quantized.onnx",
            "decoder_model_merged_quantized.onnx",
            "tokenizer.json",
        ],
    ),
    "parakeet_eou_120m_onnx": (
        "CHRV/parakeet_realtime_eou_120m-v1-onnx",
        [
            "encoder-model.int8.onnx",
            "decoder_joint-model.int8.onnx",
            "config.json",
            "vocab.txt",
        ],
    ),
    "parakeet_tdt_06b_v2_int8": (
        "csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8",
        [
            "encoder.int8.onnx",
            "decoder.int8.onnx",
            "joiner.int8.onnx",
            "tokens.txt",
        ],
    ),
    "moonshine_v2_medium_raw": (
        "moonshine-ai/moonshine-streaming-medium",
        [
            "config.json",
            "generation_config.json",
            "tokenizer.json",
            "model.safetensors",
        ],
    ),
}


def inspect_onnx(path: Path) -> dict:
    import onnxruntime as ort

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return {
        "file": path.name,
        "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
        "inputs": [{"name": i.name, "shape": i.shape, "type": i.type} for i in sess.get_inputs()],
        "outputs": [{"name": o.name, "shape": o.shape, "type": o.type} for o in sess.get_outputs()],
    }


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None, help="Subset of model keys to download")
    args = ap.parse_args()

    keys = args.only if args.only else list(DOWNLOADS.keys())
    summary = {}
    for key in keys:
        repo_id, files = DOWNLOADS[key]
        out_dir = MODELS_DIR / key
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n=== Downloading {key} from {repo_id} ===")
        onnx_info = []
        for fname in files:
            p = Path(
                hf_hub_download(
                    repo_id=repo_id,
                    filename=fname,
                    local_dir=str(out_dir),
                )
            )
            mb = p.stat().st_size / (1024 * 1024)
            print(f"  [ok] {fname} ({mb:.2f} MB)")
            if fname.endswith(".onnx"):
                try:
                    onnx_info.append(inspect_onnx(p))
                except Exception as e:
                    onnx_info.append({"file": fname, "error": str(e)})
        summary[key] = onnx_info

    (MODELS_DIR / "onnx_signatures.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved ONNX signature inventory to {MODELS_DIR / 'onnx_signatures.json'}")


if __name__ == "__main__":
    main()
