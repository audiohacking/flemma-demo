#!/usr/bin/env bash
# FLEMMA: a real-time AI video call. Everything runs on the Strix Halo GPU:
#   llama.cpp HIP (Qwen3-VL brain that sees the camera) + whisper.cpp HIP (STT) + tts_server.py (Qwen3-TTS / Kokoro)
#   + agent_app.py (Silero VAD, AVTR-1 avatar).
#   ./run_agent.sh                         # https://<lan-ip>:7860
#   AGENT_LLM=models/llm/LFM2-8B-A1B-Q4_K_M.gguf AGENT_MMPROJ= ./run_agent.sh    # faster text-only brain
#   WHISPER_MODEL=models/whisper/ggml-base.en.bin ./run_agent.sh                   # faster, less accurate STT
# HTTPS is mandatory (browsers only expose the mic on secure origins): self-signed cert in .cache/tls.
set -euo pipefail
cd "$(dirname "$0")"
source ./strix_env.sh
ROCM_ROOT=$(rocm-sdk path --root)
AGENT_LLM=${AGENT_LLM:-models/llm/Qwen3VL-30B-A3B-Instruct-Q4_K_M.gguf}     # multimodal brain: sees the camera
AGENT_MMPROJ=${AGENT_MMPROJ-models/llm/mmproj-Qwen3VL-30B-A3B-Instruct-Q8_0.gguf}   # AGENT_MMPROJ= for a text-only brain
# text-only brain (AGENT_MMPROJ=): a small VLM captions the camera instead
VISION_LLM=${VISION_LLM:-models/llm/LFM2.5-VL-1.6B-Q8_0.gguf}
VISION_MMPROJ=${VISION_MMPROJ:-models/llm/mmproj-LFM2.5-VL-1.6b-Q8_0.gguf}
WHISPER_MODEL=${WHISPER_MODEL:-models/whisper/ggml-large-v3-turbo-q8_0.bin}
export LOCAL_LLM_NAME="${LOCAL_LLM_NAME:-$(basename "$AGENT_LLM" .gguf) (local GPU)}"
export FLEMMA_PORT=${FLEMMA_PORT:-7860}
mkdir -p logs

# The GPU idles only while at most 9 hardware queues exist machine-wide; from 10 on its queue scheduler time-slices
# forever (100% busy, ~35 W, fans) even with nothing to run. HIP opens up to 4 per process by default; 1 caps every
# process at its minimum (2: compute + utility) with the same TTS and avatar speed. The stack still has 5 GPU processes.
export GPU_MAX_HW_QUEUES=${GPU_MAX_HW_QUEUES:-1}
mm=()
if [[ -n "$AGENT_MMPROJ" && -f "$AGENT_MMPROJ" ]]; then mm=(--mmproj "$AGENT_MMPROJ"); export AGENT_VISION_DIRECT=1
else export AGENT_VISION_DIRECT=0; fi
# web search: local SearXNG meta-search (many engines, no keys/accounts/cookies), localhost only. AGENT_SEARCH=0 disables.
if [[ ${AGENT_SEARCH:-1} == 1 ]] && command -v podman >/dev/null; then
  podman unshare rm -rf logs/searxng; mkdir -p logs/searxng; cp searxng/settings.yml logs/searxng/   # container chowns its copy
  podman run -d --replace --name agent-searxng -e SEARXNG_SECRET="$(openssl rand -hex 24)" -p 127.0.0.1:8094:8080 -v "$PWD/logs/searxng:/etc/searxng:Z" \
    docker.io/searxng/searxng:latest > logs/searxng.log 2>&1 && export AGENT_SEARCH_URL=http://127.0.0.1:8094 \
    || export AGENT_SEARCH_URL=
else export AGENT_SEARCH_URL=; fi
pids=()
cleanup() { for p in "${pids[@]}"; do kill "$p" 2>/dev/null || true; done; }
trap cleanup EXIT INT TERM

LD_LIBRARY_PATH=$ROCM_ROOT/lib:$PWD/third_party/llama.cpp/build-hip/bin \
  third_party/llama.cpp/build-hip/bin/llama-server -m "$AGENT_LLM" "${mm[@]}" -ngl 999 -fa on -c 16384 --jinja \
  --host 127.0.0.1 --port 8090 --parallel 2 --cache-reuse 256 > logs/llama-server.log 2>&1 &
pids+=($!)
if [[ $AGENT_VISION_DIRECT == 0 && -n "$VISION_LLM" && -f "$VISION_LLM" && -f "$VISION_MMPROJ" ]]; then
  LD_LIBRARY_PATH=$ROCM_ROOT/lib:$PWD/third_party/llama.cpp/build-hip/bin \
    third_party/llama.cpp/build-hip/bin/llama-server -m "$VISION_LLM" --mmproj "$VISION_MMPROJ" -ngl 999 -fa on \
    -c 4096 --host 127.0.0.1 --port 8093 --parallel 1 > logs/vision-server.log 2>&1 &
  pids+=($!)
fi
LD_LIBRARY_PATH=$ROCM_ROOT/lib:$PWD/third_party/whisper.cpp/build-hip/bin \
  third_party/whisper.cpp/build-hip/bin/whisper-server -m "$WHISPER_MODEL" -l en -fa -nt \
  --host 127.0.0.1 --port 8091 > logs/whisper-server.log 2>&1 &
pids+=($!)
# Qwen3-TTS 0.6B (voice cloning for recorded voices), llama.cpp on the GPU; tts_server.py falls back to Kokoro without it
QWEN_TTS_GGUF=${QWEN_TTS_GGUF:-models/qwen3tts/qwen3-tts-0.6b-q8_0.gguf}
QWEN_TTS_MMPROJ=${QWEN_TTS_MMPROJ:-models/qwen3tts/mmproj-qwen3-tts-0.6b-q8_0.gguf}
if [[ -f $QWEN_TTS_GGUF && -f $QWEN_TTS_MMPROJ ]]; then
  LD_LIBRARY_PATH=$ROCM_ROOT/lib:$PWD/third_party/llama.cpp/build-hip/bin \
    third_party/llama.cpp/build-hip/bin/llama-server -m "$QWEN_TTS_GGUF" --mmproj "$QWEN_TTS_MMPROJ" -ngl 999 -fa off \
    --temp 0.9 --top-k 50 --host 127.0.0.1 --port 8095 > logs/qwen-tts-server.log 2>&1 &
  pids+=($!)
fi
python tts_server.py > logs/tts-server.log 2>&1 &
pids+=($!)

if [[ -z "${FLEMMA_SSL_CERT:-}" ]]; then
    tls=.cache/tls; mkdir -p "$tls"
    san="DNS:localhost,DNS:$(hostname),IP:127.0.0.1"
    for ip in $(hostname -I); do san+=",IP:$ip"; done
    if [[ ! -f $tls/cert.pem || "$(cat $tls/san 2>/dev/null)" != "$san" ]]; then
        openssl req -x509 -newkey rsa:2048 -nodes -days 825 -keyout $tls/key.pem -out $tls/cert.pem \
            -subj "/CN=flemma" -addext "subjectAltName=$san" 2>/dev/null
        echo "$san" > $tls/san
    fi
    export FLEMMA_SSL_CERT=$tls/cert.pem FLEMMA_SSL_KEY=$tls/key.pem
fi
for i in $(seq 180); do curl -sf http://127.0.0.1:8090/health >/dev/null && curl -sf http://127.0.0.1:8092/health >/dev/null && break; sleep 1; done
for ip in $(hostname -I); do [[ $ip == *:* ]] || echo "FLEMMA: https://$ip:$FLEMMA_PORT  (LLM: $LOCAL_LLM_NAME)"; done
python agent_app.py &
pids+=($!)
wait -n "${pids[@]}"   # if any of the three services dies, stop them all
