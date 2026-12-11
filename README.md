# FLEMMA

> Nel parlato perugino "flemma" indica chi se la prende comoda senza farsi mettere fretta da nessuno, cascasse il mondo.

<img width="519" height="348" alt="image" src="https://github.com/user-attachments/assets/c95aafa8-b8e3-4fbb-9a52-678aa54e58b9" />

**A real-time, face-to-face AI video call that runs entirely on one AMD Strix Halo** (Ryzen AI Max+ 395, Radeon 8060S,
gfx1151). No cloud, no API keys: hearing, thinking, seeing, speaking and the talking face are all generated live on the
laptop's integrated GPU, served to any browser on the LAN. It's slower than Emma (hence _flemma_)

Meet **Emma**: she listens while you talk (nods, reacts), answers in her own cloned voice, sees you through the camera,
can be interrupted mid-sentence, and can search the web.

| | Model | Runs on |
|---|---|---|
| Ears | Whisper large-v3-turbo (whisper.cpp HIP) + Silero VAD | GPU |
| Brain + eyes | Qwen3-VL-30B-A3B Q4_K_M (llama.cpp HIP) | GPU |
| Voice | Qwen3-TTS 0.6B voice cloning, streamed (patched llama.cpp HIP); Kokoro-82M for stock voices | GPU |
| Face | AVTR-1 (talking + listening motion) with LivePortrait rendering, ported to ROCm | GPU |
| Web search | local SearXNG (no keys, no accounts) | — |

## Run

```bash
./setup_flemma.sh    # venv (TheRock ROCm torch for gfx1151), llama.cpp + whisper.cpp HIP builds, AVTR-1 ROCm port, ~24 GB of models
./run_agent.sh       # https://<lan-ip>:7860  (self-signed cert: accept it once; mic + camera need HTTPS)
```

Defaults: character **Emma** (`agent/characters/emma.png`) and her recorded voice (`agent/voices/my_emma.*`, cloned by
Qwen3-TTS). Add your own characters and voices from the page.

## Models

Weights that exist nowhere else (Qwen3-TTS GGUFs converted with the speech-tokenizer encoder needed for cloning) are on
[huggingface.co/audiohacking/flemma](https://huggingface.co/audiohacking/flemma). Everything else is fetched from its
original public source by `setup_flemma.sh`: Qwen3-VL GGUF (Qwen), Whisper (ggerganov), Kokoro (hexgrad), AVTR-1
([audiohacking/avtr-1-bucket](https://huggingface.co/buckets/audiohacking/avtr-1-bucket)) and LivePortrait ONNX
(digital-avatar/ditto-talkinghead).

## Strix Halo work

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
