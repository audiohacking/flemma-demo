# FLEMMA

> Nel parlato perugino la "flemma" e' prendersela comoda e non farsi mettere fretta da nessuno

<img width="519" height="348" alt="image" src="https://github.com/user-attachments/assets/c95aafa8-b8e3-4fbb-9a52-678aa54e58b9" />

**A real-time, face-to-face AI video call that runs entirely on one AMD Strix Halo** (Ryzen AI Max+ 395, Radeon 8060S,
gfx1151). No cloud, no API keys: hearing, thinking, seeing, speaking and the talking face are all generated live on the
laptop's integrated GPU, served to any browser on the LAN.

Meet **Flemma**: an Emma clone that talks, listens, sees and answers with her local brain

| | Model | Runs on |
|---|---|---|
| Ears | Whisper large-v3-turbo (whisper.cpp HIP) + Silero VAD | GPU |
| Brain + eyes | Qwen3-VL-30B-A3B Q4_K_M (llama.cpp HIP) | GPU |
| Voice | Qwen3-TTS 0.6B voice cloning, streamed (patched llama.cpp HIP); Kokoro-82M for stock voices | GPU |
| Face | AVTR-1 (talking + listening motion) with LivePortrait rendering, ported to ROCm | GPU |
| Web search | local SearXNG (no keys, no accounts) | — |

## Requirements

* AMD Strix Halo** _(Ryzen AI Max+ 395, Radeon 8060S, gfx1151)_

## Run

```bash
./setup_flemma.sh    # venv (TheRock ROCm torch for gfx1151), llama.cpp + whisper.cpp HIP builds, AVTR-1 ROCm port, ~24 GB of models
./run_agent.sh       # https://<lan-ip>:7860  (self-signed cert: accept it once; mic + camera need HTTPS)
```

### Start, stop, idle

* **Start:** `./run_agent.sh` from the repo root (keep it running in a terminal, `tmux`, or
  `nohup ./run_agent.sh > logs/agent_run.log 2>&1 &`). The avatar warms up for about 2 minutes, then the page is ready.
* **Stop:** Ctrl+C (or `kill` the `run_agent.sh` pid). It stops every server it started, including the SearXNG container.
* **No call = no GPU work:** the LLM, Whisper and Qwen3-TTS servers start when a call begins (about 3 s) and stop
  30 s after it ends (`AGENT_GPU_IDLE_S`; `AGENT_GPU_ON_DEMAND=0` keeps them always on). A call nobody speaks in
  ends after 3 minutes (`AGENT_IDLE_END_S`).
* **Sleep after an hour:** with no call for `AGENT_UNLOAD_S` seconds (default 3600, `0` = never) everything unloads
  and only a tiny standby page stays on port 7860. Opening the page wakes FLEMMA; tabs left open don't.

### Characters

Defaults: Cloned **Emma**. Pick a different preset or add your own characters/voices in seconds.

The point of FLEMMA is squeezing a full conversational avatar into one 120 W APU. Highlights:

- **Avatar renderer:** fp16 everywhere; per-layer choice between a Triton implicit-GEMM conv3d and MIOpen 2-D convs
  over depth slices (measured on gfx1151), face decoder at 384 px, MIOpen kernels benchmarked once and cached,
  motion model on WMMA (fp16 weights + autocast). Idle/listening at the full 25 fps.
- **Voice:** Qwen3-TTS streaming in llama.cpp with an exact chunked codec (carried state), on-device sampling for the
  code predictor, q8 encoder; ~0.4 RTF while the avatar renders.
- Patches: `strix/llama.cpp-qwen3tts-stream.patch` (llama.cpp 03ab4fa), `strix/avtr-1-rocm.patch` (AVTR-1 eb1e5a8).

## Licenses

Code: Apache-2.0. Model weights keep their own licenses:
AVTR-1 is PolyForm Noncommercial and the InsightFace detectors are non-commercial research only, so **FLEMMA as a whole
is for non-commercial use**. Qwen3-VL / Qwen3-TTS: Apache-2.0; Whisper: MIT; Kokoro: Apache-2.0.
