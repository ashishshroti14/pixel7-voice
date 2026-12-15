"""Download clean FP16/FP32 weights for Whisper Large-v3-Turbo and Parakeet TDT 0.6B v2 onto E: cache."""

from __future__ import annotations

import os
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download

CACHE_ROOT = Path(os.environ.get("PIXELVOICE_CACHE_DIR", str(Path(__file__).resolve().parent.parent / "models")))
if "HF_HOME" not in os.environ:
    os.environ["HF_HOME"] = str(CACHE_ROOT / ".hf_home")


def download_whisper_turbo() -> None:
    dst = CACHE_ROOT / "whisper_v3_turbo_raw"
    dst.mkdir(parents=True, exist_ok=True)
    repo = "openai/whisper-large-v3-turbo"
    files = ["config.json", "tokenizer.json", "preprocessor_config.json", "model.safetensors"]
    print(f"=== Downloading {repo} -> {dst} ===", flush=True)
    for fn in files:
        p = hf_hub_download(repo_id=repo, filename=fn, local_dir=str(dst))
        sz = Path(p).stat().st_size / (1024 * 1024)
        print(f"  [ok] {fn} ({sz:.1f} MB)", flush=True)


def download_parakeet_tdt_fp32() -> None:
    dst = CACHE_ROOT / "parakeet_tdt_06b_v2_fp32"
    dst.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    # Check nvidia/parakeet-tdt-0.6b-v2 (.nemo tar archive containing model_weights.ckpt + model_config.yaml + tokenizer.vocab)
    # and istupakov/parakeet-tdt-0.6b-v2-onnx (clean FP32 ONNX)
    for repo in ["istupakov/parakeet-tdt-0.6b-v2-onnx", "nvidia/parakeet-tdt-0.6b-v2"]:
        try:
            rfiles = api.list_repo_files(repo)
            print(f"Repo {repo} files ({len(rfiles)}): {rfiles[:20]}", flush=True)
        except Exception as e:
            print(f"Repo {repo} check error: {e}", flush=True)

    # Prefer nvidia/parakeet-tdt-0.6b-v2 (.nemo = clean PyTorch FP32 checkpoint + YAML config + vocab)
    # OR istupakov/parakeet-tdt-0.6b-v2-onnx (clean FP32 ONNX without needing NeMo/PyTorch!)
    # Check if istupakov has encoder-model.onnx + decoder_joint-model.onnx + vocab.txt
    rfiles = api.list_repo_files("istupakov/parakeet-tdt-0.6b-v2-onnx")
    wanted = [f for f in rfiles if f in {
        "encoder-model.onnx", "encoder-model.onnx.data",
        "decoder_joint-model.onnx", "decoder_joint-model.onnx.data",
        "vocab.txt", "config.json", "nemo128.onnx"
    }]
    if "encoder-model.onnx" in wanted and "decoder_joint-model.onnx" in wanted:
        print(f"=== Downloading clean FP32 Parakeet TDT from istupakov/parakeet-tdt-0.6b-v2-onnx -> {dst} ===", flush=True)
        for fn in wanted:
            p = hf_hub_download(repo_id="istupakov/parakeet-tdt-0.6b-v2-onnx", filename=fn, local_dir=str(dst))
            sz = Path(p).stat().st_size / (1024 * 1024)
            print(f"  [ok] {fn} ({sz:.1f} MB)", flush=True)
    else:
        print("=== Downloading nvidia/parakeet-tdt-0.6b-v2 .nemo archive ===", flush=True)
        p = hf_hub_download(repo_id="nvidia/parakeet-tdt-0.6b-v2", filename="parakeet-tdt-0.6b-v2.nemo", local_dir=str(dst))
        print(f"  [ok] {p}", flush=True)


if __name__ == "__main__":
    download_whisper_turbo()
    download_parakeet_tdt_fp32()
    print("=== ALL TIER-2 MODEL DOWNLOADS COMPLETE ===", flush=True)
