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
# process at its minimum (2: compute + utility) with the same TTS and avatar speed.
export GPU_MAX_HW_QUEUES=${GPU_MAX_HW_QUEUES:-1}
if [[ -n "$AGENT_MMPROJ" && -f "$AGENT_MMPROJ" ]]; then export AGENT_VISION_DIRECT=1
else export AGENT_VISION_DIRECT=0; fi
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
export ROCM_ROOT AGENT_LLM AGENT_MMPROJ VISION_LLM VISION_MMPROJ WHISPER_MODEL
SLEEP_CODE=75   # agent_app.py exits with this after AGENT_UNLOAD_S (default 1 h) without a call

pids=()
cleanup() {
  for p in "${pids[@]}"; do kill "$p" 2>/dev/null || true; done
  wait 2>/dev/null || true; pids=()
  [[ ${AGENT_SEARCH_URL:-} ]] && podman stop -t 5 agent-searxng >/dev/null 2>&1 || true
}
trap 'cleanup; exit 0' INT TERM

while true; do
  # web search: local SearXNG meta-search (many engines, no keys/accounts/cookies), localhost only. AGENT_SEARCH=0 disables.
  if [[ ${AGENT_SEARCH:-1} == 1 ]] && command -v podman >/dev/null; then
    podman unshare rm -rf logs/searxng; mkdir -p logs/searxng; cp searxng/settings.yml logs/searxng/   # container chowns its copy
    podman run -d --replace --name agent-searxng -e SEARXNG_SECRET="$(openssl rand -hex 24)" -p 127.0.0.1:8094:8080 -v "$PWD/logs/searxng:/etc/searxng:Z" \
      docker.io/searxng/searxng:latest > logs/searxng.log 2>&1 && export AGENT_SEARCH_URL=http://127.0.0.1:8094 \
      || export AGENT_SEARCH_URL=
  else export AGENT_SEARCH_URL=; fi

  # the model servers (LLM, Whisper, Qwen3-TTS) run only during calls: agent_app.py starts gpu_servers.sh when a call
  # begins and stops it ~30 s after the last one ends, so the GPU is idle with nobody in a call.
  # AGENT_GPU_ON_DEMAND=0 keeps them running all the time instead (no ~3 s wait when a call starts).
  if [[ ${AGENT_GPU_ON_DEMAND:-1} == 0 ]]; then ./gpu_servers.sh & pids+=($!); fi
  python tts_server.py > logs/tts-server.log 2>&1 &
  pids+=($!)
  for i in $(seq 180); do curl -sf http://127.0.0.1:8092/health >/dev/null && break; sleep 1; done
  for ip in $(hostname -I); do [[ $ip == *:* ]] || echo "FLEMMA: https://$ip:$FLEMMA_PORT  (LLM: $LOCAL_LLM_NAME)"; done
  python agent_app.py &
  app=$!; pids+=($app)
  rc=0; wait -n -p done "${pids[@]}" || rc=$?   # if any service dies, stop them all
  [[ ${done:-} == "$app" ]] || rc=1
  cleanup
  [[ $rc == "$SLEEP_CODE" ]] || exit 1
  # asleep: nothing of FLEMMA is loaded; a tiny standby page (no GPU) wakes everything when someone opens it
  echo "FLEMMA: asleep (no call for ${AGENT_UNLOAD_S:-3600} s): nothing loaded; open the page to wake it"
  python agent/standby.py || exit 1
done
