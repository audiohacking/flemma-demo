#!/usr/bin/env bash
# The model servers FLEMMA needs only during a call: LLM brain, (vision captioner), Whisper STT, Qwen3-TTS.
# agent_app.py starts this when a call begins and stops it shortly after the call ends, so with nobody in a call the
# GPU does nothing (the weights stay in RAM as page cache: a restart takes ~3 s). Runs until killed.
# Expects the environment run_agent.sh sets up (strix_env.sh, ROCM_ROOT, AGENT_LLM, ...).
set -uo pipefail
cd "$(dirname "$0")"
ROCM_ROOT=${ROCM_ROOT:-$(rocm-sdk path --root)}
AGENT_LLM=${AGENT_LLM:-models/llm/Qwen3VL-30B-A3B-Instruct-Q4_K_M.gguf}
AGENT_MMPROJ=${AGENT_MMPROJ-models/llm/mmproj-Qwen3VL-30B-A3B-Instruct-Q8_0.gguf}
VISION_LLM=${VISION_LLM:-models/llm/LFM2.5-VL-1.6B-Q8_0.gguf}
VISION_MMPROJ=${VISION_MMPROJ:-models/llm/mmproj-LFM2.5-VL-1.6b-Q8_0.gguf}
WHISPER_MODEL=${WHISPER_MODEL:-models/whisper/ggml-large-v3-turbo-q8_0.bin}
QWEN_TTS_GGUF=${QWEN_TTS_GGUF:-models/qwen3tts/qwen3-tts-0.6b-q8_0.gguf}
QWEN_TTS_MMPROJ=${QWEN_TTS_MMPROJ:-models/qwen3tts/mmproj-qwen3-tts-0.6b-q8_0.gguf}
LLAMA=third_party/llama.cpp/build-hip/bin
mkdir -p logs

pids=()
cleanup() { for p in "${pids[@]}"; do kill "$p" 2>/dev/null || true; done; wait; }
trap 'cleanup; exit 0' INT TERM

mm=()
[[ -n "$AGENT_MMPROJ" && -f "$AGENT_MMPROJ" ]] && mm=(--mmproj "$AGENT_MMPROJ")
LD_LIBRARY_PATH=$ROCM_ROOT/lib:$PWD/$LLAMA \
  $LLAMA/llama-server -m "$AGENT_LLM" "${mm[@]}" -ngl 999 -fa on -c 16384 --jinja \
  --host 127.0.0.1 --port 8090 --parallel 2 --cache-reuse 256 > logs/llama-server.log 2>&1 &
pids+=($!)
if [[ ${#mm[@]} == 0 && -n "$VISION_LLM" && -f "$VISION_LLM" && -f "$VISION_MMPROJ" ]]; then
  LD_LIBRARY_PATH=$ROCM_ROOT/lib:$PWD/$LLAMA \
    $LLAMA/llama-server -m "$VISION_LLM" --mmproj "$VISION_MMPROJ" -ngl 999 -fa on \
    -c 4096 --host 127.0.0.1 --port 8093 --parallel 1 > logs/vision-server.log 2>&1 &
  pids+=($!)
fi
LD_LIBRARY_PATH=$ROCM_ROOT/lib:$PWD/third_party/whisper.cpp/build-hip/bin \
  third_party/whisper.cpp/build-hip/bin/whisper-server -m "$WHISPER_MODEL" -l en -fa -nt \
  --host 127.0.0.1 --port 8091 > logs/whisper-server.log 2>&1 &
pids+=($!)
# Qwen3-TTS 0.6B (voice cloning for recorded voices); tts_server.py falls back to Kokoro without it
if [[ -f $QWEN_TTS_GGUF && -f $QWEN_TTS_MMPROJ ]]; then
  LD_LIBRARY_PATH=$ROCM_ROOT/lib:$PWD/$LLAMA \
    $LLAMA/llama-server -m "$QWEN_TTS_GGUF" --mmproj "$QWEN_TTS_MMPROJ" -ngl 999 -fa off \
    --temp 0.9 --top-k 50 --host 127.0.0.1 --port 8095 > logs/qwen-tts-server.log 2>&1 &
  pids+=($!)
fi
wait -n "${pids[@]}"   # one died: stop the rest (agent_app restarts the set on the next call)
cleanup
