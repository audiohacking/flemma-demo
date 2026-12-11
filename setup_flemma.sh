#!/usr/bin/env bash
# FLEMMA: real-time AI video call on AMD Strix Halo (Ryzen AI Max+ 395 / Radeon 8060S, gfx1151). Needs `uv`, git, curl.
# Creates ./.venv (Python 3.12 + TheRock ROCm nightly torch), builds llama.cpp (+ streaming Qwen3-TTS patch) and
# whisper.cpp for HIP, applies the AVTR-1 ROCm port, and fetches every model from its public source, one download at
# a time. Idempotent: re-running skips what is already there.
# Downloads (first run): Qwen3-VL-30B-A3B Q4_K_M + mmproj ~19 GB, Whisper large-v3-turbo q8 0.8 GB, Kokoro 0.3 GB,
# AVTR-1 + LivePortrait (Ditto) ONNX ~3 GB, Qwen3-TTS GGUFs ~1.2 GB  => ~24 GB.
set -euo pipefail
cd "$(dirname "$0")"
ROCM_INDEX=https://rocm.nightlies.amd.com/v2/gfx1151/
TORCH_PINS=(torch==2.10.0+rocm7.13.0a20260513 torchvision==0.25.0+rocm7.13.0a20260513 torchaudio==2.10.0+rocm7.13.0a20260513 triton==3.6.0+rocm7.13.0a20260513)
[[ -d .venv ]] || uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --index-url "$ROCM_INDEX" "${TORCH_PINS[@]}"
printf '%s\n' "${TORCH_PINS[@]}" > .venv/torch-constraints.txt
uv pip install --python .venv/bin/python -r requirements-flemma.txt -c .venv/torch-constraints.txt \
    --extra-index-url "$ROCM_INDEX" --index-strategy unsafe-best-match
source ./strix_env.sh
ROOT=$(rocm-sdk path --root)
PY=.venv/bin/python
HF=.venv/bin/hf
export PATH=$PWD/.venv/bin:$PATH                       # cmake + ninja from the venv

clone() {  # dir url commit patch
  [[ -d $1/.git ]] || git clone "$2" "$1"
  if [[ -z $(git -C "$1" status --porcelain --untracked-files=no) ]]; then
    git -C "$1" checkout -q "$3"
    [[ -n ${4:-} ]] && git -C "$1" apply "$PWD/$4"
  fi
  return 0
}
hip_build() {  # dir target extra-flags...
  local d=$1 t=$2; shift 2
  [[ -x $d/build-hip/bin/$t ]] && return 0
  cmake -S "$d" -B "$d/build-hip" -G Ninja -DGGML_HIP=ON -DGPU_TARGETS=gfx1151 -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER="$ROOT/lib/llvm/bin/clang" -DCMAKE_CXX_COMPILER="$ROOT/lib/llvm/bin/clang++" \
    -DCMAKE_PREFIX_PATH="$ROOT" "$@"
  cmake --build "$d/build-hip" -j "$(nproc)" --target "$t"
}
mkdir -p third_party models/llm models/whisper models/avtr1/v1 models/qwen3tts
clone third_party/llama.cpp https://github.com/ggml-org/llama.cpp 03ab4fa strix/llama.cpp-qwen3tts-stream.patch
hip_build third_party/llama.cpp llama-server -DLLAMA_CURL=OFF -DGGML_HIP_ROCWMMA_FATTN=OFF -DLLAMA_BUILD_TESTS=OFF
clone third_party/whisper.cpp https://github.com/ggml-org/whisper.cpp 1cffd26
hip_build third_party/whisper.cpp whisper-server -DWHISPER_BUILD_TESTS=OFF -DWHISPER_BUILD_SERVER=ON
clone third_party/avtr-1 https://github.com/avaturn-live/avtr-1 eb1e5a8 strix/avtr-1-rocm.patch

# ---- models (sequential) ----
get() { [[ -f $3/$(basename "$2") ]] || $HF download "$1" "$2" --local-dir "$3"; }
get Qwen/Qwen3-VL-30B-A3B-Instruct-GGUF Qwen3VL-30B-A3B-Instruct-Q4_K_M.gguf models/llm
get Qwen/Qwen3-VL-30B-A3B-Instruct-GGUF mmproj-Qwen3VL-30B-A3B-Instruct-Q8_0.gguf models/llm
get ggerganov/whisper.cpp ggml-large-v3-turbo-q8_0.bin models/whisper
[[ -f models/kokoro/kokoro-v1_0.pth ]] || $HF download hexgrad/Kokoro-82M --local-dir models/kokoro
# AVTR-1: motion model, HuBERT, MODNet, avatars from audiohacking's public bucket; LivePortrait nets from Ditto
A=models/avtr1/v1
curl -sf "https://huggingface.co/api/buckets/audiohacking/avtr-1-bucket/tree?recursive=true" |
  $PY -c "import json,sys; print('\n'.join(x['path'] for x in json.load(sys.stdin) if x['type']=='file'))" |
  while read -r f; do
    [[ -f $A/$f ]] || { mkdir -p "$(dirname "$A/$f")"; curl -fL --retry 3 -o "$A/$f" "https://huggingface.co/buckets/audiohacking/avtr-1-bucket/resolve/$f"; }
  done
for n in appearance_extractor motion_extractor landmark106 landmark203 insightface_det blaze_face face_mesh; do
  [[ -f $A/renderer_runtime_artifacts/$n.onnx ]] || { $HF download digital-avatar/ditto-talkinghead "ditto_onnx/$n.onnx" --local-dir models/.ditto
    mv "models/.ditto/ditto_onnx/$n.onnx" "$A/renderer_runtime_artifacts/"; }
done
for n in decoder warp_network warp_network_ori stitch_network; do
  [[ -f $A/build_artifacts/$n.onnx ]] || { $HF download digital-avatar/ditto-talkinghead "ditto_onnx/$n.onnx" --local-dir models/.ditto
    mv "models/.ditto/ditto_onnx/$n.onnx" "$A/build_artifacts/"; }
done
[[ -e models/avtr1/main ]] || ln -s v1 models/avtr1/main
# Qwen3-TTS (Emma's voice): prebuilt GGUFs from audiohacking/flemma, else download + convert locally
for f in qwen3-tts-0.6b-q8_0.gguf mmproj-qwen3-tts-0.6b-q8_0.gguf; do
  [[ -f models/qwen3tts/$f ]] || $HF download audiohacking/flemma "qwen3tts/$f" --local-dir models || true
done
[[ -f models/qwen3tts/mmproj-qwen3-tts-0.6b-q8_0.gguf ]] || strix/setup_qwen3tts.sh
echo "FLEMMA ready: ./run_agent.sh  ->  https://<this machine's LAN IP>:7860"
