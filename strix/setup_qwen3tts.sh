#!/usr/bin/env bash
# Qwen3-TTS 0.6B for the agent's recorded voices (default voice: Emma, bundled in agent/voices).
# Downloads Qwen/Qwen3-TTS-12Hz-0.6B-Base (~2.4 GB, once) and converts it with our patched llama.cpp so the mmproj keeps
# the speech-tokenizer encoder needed for cloning (ggml-org's prebuilt mmproj lacks it). run_agent.sh picks the GGUFs up.
set -euo pipefail
cd "$(dirname "$0")/.."
HF=models/tts_eval/qwen3-tts-0.6b-base
O=models/qwen3tts
mkdir -p "$O"
[[ -f $HF/model.safetensors ]] || .venv/bin/hf download Qwen/Qwen3-TTS-12Hz-0.6B-Base --local-dir "$HF"
[[ -f $O/qwen3-tts-0.6b-q8_0.gguf ]] || .venv/bin/python third_party/llama.cpp/convert_hf_to_gguf.py "$HF" --outtype q8_0 --outfile $O/qwen3-tts-0.6b-q8_0.gguf
[[ -f $O/mmproj-qwen3-tts-0.6b-q8_0.gguf ]] || .venv/bin/python third_party/llama.cpp/convert_hf_to_gguf.py "$HF" --mmproj --outtype q8_0 --outfile $O/mmproj-qwen3-tts-0.6b-q8_0.gguf
echo "Qwen3-TTS ready in $O"
