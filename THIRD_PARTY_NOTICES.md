# Third-Party Notices & Model Licenses

The PixelVoice source code in this repository is licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE)).

Pre-trained model weights are **not** stored in this git repository and remain governed by their respective upstream licenses when downloaded or converted into `.pvox` format:

1. **NVIDIA Parakeet TDT 0.6B v2** (`nvidia/parakeet-tdt-0.6b-v2`)
   - License: **CC-BY-4.0** (NVIDIA Corporation)
   - Upstream: https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2
2. **Useful Sensors Moonshine v2** (optional backend)
   - License: MIT / Moonshine Community License (check upstream model card)
3. **OpenAI Whisper** (optional backend)
   - License: **MIT** (OpenAI)
4. **Qwen3-ASR** (optional experimental backend)
   - License: **Apache-2.0** (Alibaba Cloud / Qwen Team)
5. **AndroidX & Material Components for Android**
   - License: **Apache-2.0** (Google LLC)
6. **Evaluation Audio Corpora** (fetched locally by `tools/build_eval_suite.py`, not redistributed here)
   - LibriSpeech (`test-clean`, `test-other`): **CC-BY-4.0**
   - Earnings-22: **CC-BY-SA-4.0**
