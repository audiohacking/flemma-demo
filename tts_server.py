"""Text-to-speech on the GPU, as its own process (POST /tts, POST /tts_stream -> 16 kHz float32 PCM).

Stock voices: Kokoro-82M. Recorded voices: Qwen3-TTS 0.6B voice cloning with the transcript of the recording ("ICL",
which copies delivery and emotion, not just timbre), served by llama.cpp (llama-server --mmproj, HIP) on QWEN_TTS_URL.
The GGUFs are converted locally from Qwen/Qwen3-TTS-12Hz-0.6B-Base so the mmproj keeps the speech-tokenizer encoder
that ICL needs (the ggml-org mmproj lacks it):
  python third_party/llama.cpp/convert_hf_to_gguf.py <hf dir> --outtype q8_0 --outfile models/qwen3tts/qwen3-tts-0.6b-q8_0.gguf
  python third_party/llama.cpp/convert_hf_to_gguf.py <hf dir> --mmproj --outtype q8_0 --outfile models/qwen3tts/mmproj-qwen3-tts-0.6b-q8_0.gguf
Our llama.cpp is patched for this (strix/llama.cpp-qwen3tts-stream.patch):
- the codec decodes exactly the frames it is given and carries its state (KV + conv tails) between calls, so it
  streams 3-frame then 6-frame chunks with no padding: audio matches a one-pass reference decode (corr 0.9995)
- code predictor: in-place KV writes and shared index/mask tensors (bit-identical, fewer kernels), sampled at the
  reference temperature 0.9; HIP graph cache keyed per selected sub-graph
"""
import base64
import io
import os
import shutil
import re
import threading
import time

import httpx
import soundfile as sf

import numpy as np
import torch
import torchaudio.functional as AF
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel

torch.backends.cudnn.enabled = False
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
KOKORO_DIR = os.environ.get("KOKORO_DIR", "models/kokoro")
DEFAULT_VOICE = os.environ.get("KOKORO_VOICE", "af_heart")


def _instance_norm_native(self, x):
    mean = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, keepdim=True, unbiased=False)
    y = (x - mean) * torch.rsqrt(var + self.eps)
    if self.affine:
        y = y * self.weight[:, None] + self.bias[:, None]
    return y


from kokoro import KModel, KPipeline  # noqa: E402

model = KModel(repo_id="hexgrad/Kokoro-82M", config=os.path.join(KOKORO_DIR, "config.json"),
               model=os.path.join(KOKORO_DIR, "kokoro-v1_0.pth")).to("cuda").eval()
for mod in model.modules():
    if isinstance(mod, torch.nn.InstanceNorm1d):
        mod.forward = _instance_norm_native.__get__(mod)
import sys  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agent.fast_conv1d import install as _fast_conv1d  # noqa: E402

_fast_conv1d(model)   # channels-last shifted-GEMM convs: ~2x faster TTS, same audio (corr 0.99998)
pipes = {c: KPipeline(lang_code=c, repo_id="hexgrad/Kokoro-82M", model=model) for c in "ab"}
voices = {}
lock = threading.Lock()
VOICES = sorted(f[:-3] for f in os.listdir(os.path.join(KOKORO_DIR, "voices")) if f.endswith(".pt"))
# custom voices: Kokoro voice packs made from a short recording (inno-kokoro clone tuner), named "my_<name>"
CUSTOM_DIR = os.environ.get("KOKORO_CUSTOM_DIR", "models/kokoro_custom")
TUNER_WEIGHTS = os.environ.get("KOKORO_TUNER", "models/kokoro_tuner/model.safetensors")
os.makedirs(CUSTOM_DIR, exist_ok=True)
for f in sorted(os.listdir(CUSTOM_DIR)):
    if f.endswith(".pt"):
        voices[f[:-3]] = torch.load(os.path.join(CUSTOM_DIR, f), weights_only=True)
_tuner = None
# recorded voices for Qwen3-TTS: <vid>.wav (24 kHz) + <vid>.txt (its transcript)
QWEN_URL = os.environ.get("QWEN_TTS_URL", "http://127.0.0.1:8095")
QWEN_DIR = os.environ.get("QWEN_VOICE_DIR", "models/qwen3tts_voices")
WHISPER_URL = os.environ.get("WHISPER_URL", "http://127.0.0.1:8091/inference")
os.makedirs(QWEN_DIR, exist_ok=True)
# voices shipped with the repo (agent/voices: Emma's recorded voice, the default) are installed on first run
BUNDLED_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "agent", "voices")
for f in sorted(os.listdir(BUNDLED_DIR)) if os.path.isdir(BUNDLED_DIR) else []:
    if f.endswith(".wav") and not os.path.exists(os.path.join(QWEN_DIR, f)):
        for ext in (".wav", ".txt"):
            shutil.copy(os.path.join(BUNDLED_DIR, f[:-4] + ext), QWEN_DIR)
qvoices = {}


def _load_qvoice(vid):
    with open(os.path.join(QWEN_DIR, vid + ".wav"), "rb") as f:
        wav = base64.b64encode(f.read()).decode()
    with open(os.path.join(QWEN_DIR, vid + ".txt"), encoding="utf-8") as f:
        qvoices[vid] = (wav, f.read().strip())


for f in sorted(os.listdir(QWEN_DIR)):
    if f.endswith(".wav") and os.path.exists(os.path.join(QWEN_DIR, f[:-4] + ".txt")):
        _load_qvoice(f[:-4])


def qwen_up():
    try:
        return httpx.get(QWEN_URL + "/health", timeout=1).status_code == 200
    except httpx.HTTPError:
        return False


def custom_voices():
    return sorted(set(v for v in voices if v.startswith("my_")) | set(qvoices))


def _resample_stream(chunks):
    """24 kHz float32 chunks -> 16 kHz, seamless across chunk edges (48-sample overlap both sides), on the GPU."""
    carry, first = np.zeros(0, np.float32), True
    for c in chunks:
        buf = np.concatenate([carry, c])
        if len(buf) < 192:
            carry = buf
            continue
        y = AF.resample(torch.from_numpy(buf).to("cuda"), 24000, 16000).cpu().numpy()
        a, b = (0 if first else 48), len(buf) - 48
        yield y[a * 2 // 3: b * 2 // 3]
        carry, first = buf[-96:], False
    if len(carry):
        y = AF.resample(torch.from_numpy(carry).to("cuda"), 24000, 16000).cpu().numpy()
        yield y[(0 if first else 48) * 2 // 3:]


def qwen_stream(text, vid):
    """Streams 16 kHz float32 audio of `text` in the recorded voice `vid` (Qwen3-TTS ICL clone)."""
    wav, ref_text = qvoices[vid]
    body = {"input": text, "lang": "en", "speaker_ref_b64": wav, "speaker_ref_text": ref_text,
            "response_format": "pcm", "stream": True}

    def raw():
        rest = b""
        with httpx.stream("POST", QWEN_URL + "/tts", json=body, timeout=60) as r:
            r.raise_for_status()
            for c in r.iter_bytes():
                c = rest + c
                n = len(c) // 4 * 4
                rest = c[n:]
                if n:
                    yield np.frombuffer(c[:n], np.float32)

    for y in _resample_stream(raw()):
        yield np.clip(y, -1, 1).astype(np.float32)


def synth(text, voice):
    if voice in qvoices:
        parts = list(qwen_stream(text, voice))
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
    if not (voice in voices and voice.startswith("my_")):
        voice = voice if voice in VOICES and voice[0] in "ab" else DEFAULT_VOICE
    if voice not in voices:
        voices[voice] = torch.load(os.path.join(KOKORO_DIR, "voices", f"{voice}.pt"), weights_only=True)
    lang = "a" if voice.startswith("my_") else voice[0]     # custom voices speak American English
    with lock, torch.no_grad():
        parts = [r.audio for r in pipes[lang](text, voice=voices[voice], speed=1.0) if r.audio is not None]
        if not parts:
            return np.zeros(0, dtype=np.float32)
        a = torch.cat(parts).to("cuda")
        return AF.resample(a, 24000, 16000).clamp(-1, 1).cpu().numpy().astype(np.float32)


t0 = time.time()
for w in ("Hi.", "Warming up the voice.", "This is a slightly longer sentence to warm up every kernel path."):
    synth(w, DEFAULT_VOICE)
print(f"kokoro ready in {time.time() - t0:.1f}s", flush=True)

app = FastAPI()


class Req(BaseModel):
    text: str
    voice: str = DEFAULT_VOICE


@app.post("/tts")
def tts(req: Req):
    return Response(synth(req.text, req.voice).tobytes(), media_type="application/octet-stream")


@app.post("/tts_stream")
def tts_stream(req: Req):
    """Like /tts, but the body streams: recorded (Qwen3-TTS) voices in ~0.3 s pieces, Kokoro voices in one piece."""
    if req.voice in qvoices:
        return StreamingResponse((y.tobytes() for y in qwen_stream(req.text, req.voice)), media_type="application/octet-stream")
    return Response(synth(req.text, req.voice).tobytes(), media_type="application/octet-stream")


@app.get("/voices")
def list_voices():
    return {"stock": VOICES, "custom": custom_voices()}


@app.post("/enroll")
async def enroll_voice(request: Request, name: str, sr: int):
    """Raw mono float32 PCM (5-30 s of one person speaking) -> a new Kokoro voice "my_<name>". GPU, ~0.1 s."""
    global _tuner
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:24]
    if not slug:
        return JSONResponse({"error": "Give the voice a name."}, status_code=400)
    wav = np.frombuffer(await request.body(), dtype=np.float32)
    dur = len(wav) / max(sr, 1)
    if not 8000 <= sr <= 48000 or dur < 5:
        return JSONResponse({"error": f"The recording is {dur:.1f} s; it needs at least 5 s of speech (10-20 s is best)."},
                            status_code=400)
    wav = wav[: 30 * sr]
    if float(np.sqrt(np.mean(wav ** 2))) < 0.005:
        return JSONResponse({"error": "The recording is (almost) silent."}, status_code=400)
    vid = "my_" + slug
    if qwen_up():
        return _enroll_qwen(vid, wav, sr)
    from inno_kokoro.enroll import Tuner, enroll

    with lock:
        if _tuner is None:
            _tuner = Tuner(TUNER_WEIGHTS, device="cuda", check_update=False, backend="torch")
        try:
            pack, weights = enroll(wav, sr, _tuner, return_pt=True)
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=400)
    torch.save(pack, os.path.join(CUSTOM_DIR, vid + ".pt"))
    voices[vid] = pack
    print(f"enrolled voice {vid} from {dur:.1f} s, blend {weights}", flush=True)
    return {"voice": vid, "seconds": round(min(dur, 30), 1)}


def _enroll_qwen(vid, wav, sr):
    """Keeps up to ~15 s (cut at the quietest moment after 8 s), transcribed by whisper: the clone continues from it."""
    w = AF.resample(torch.from_numpy(wav.copy()).to("cuda"), sr, 24000).clamp(-1, 1).cpu().numpy()
    if len(w) > 15 * 24000:
        hop = 480
        e = np.sqrt(np.mean(w[8 * 24000: 15 * 24000 // hop * hop].reshape(-1, hop) ** 2, axis=1))
        w = w[: 8 * 24000 + int(np.argmin(e)) * hop + hop // 2]
    w = w / max(1e-3, float(np.abs(w).max())) * 0.9
    w16 = AF.resample(torch.from_numpy(w).to("cuda"), 24000, 16000).cpu().numpy()
    b = io.BytesIO()
    sf.write(b, w16, 16000, format="WAV", subtype="PCM_16")
    r = httpx.post(WHISPER_URL, files={"file": ("ref.wav", b.getvalue(), "audio/wav")},
                   data={"response_format": "json", "temperature": "0.0"}, timeout=30)
    text = re.sub(r"\[[^\]]*\]|\([^)]*\)", "", r.json().get("text", "")).strip()
    if len(re.findall(r"\w+", text)) < 3:
        return JSONResponse({"error": "Couldn't make out the words in the recording; speak clearly, one person only."},
                            status_code=400)
    sf.write(os.path.join(QWEN_DIR, vid + ".wav"), w, 24000, subtype="PCM_16")
    with open(os.path.join(QWEN_DIR, vid + ".txt"), "w", encoding="utf-8") as f:
        f.write(text)
    _load_qvoice(vid)
    if vid in voices:      # an older Kokoro pack of the same name is replaced
        voices.pop(vid)
        try:
            os.remove(os.path.join(CUSTOM_DIR, vid + ".pt"))
        except FileNotFoundError:
            pass
    print(f"enrolled Qwen3-TTS voice {vid} from {len(w) / 24000:.1f} s: {text!r}", flush=True)
    return {"voice": vid, "seconds": round(len(w) / 24000, 1), "engine": "qwen3-tts", "transcript": text}


@app.delete("/voice/{vid}")
def delete_voice(vid: str):
    if not vid.startswith("my_") or (vid not in voices and vid not in qvoices):
        return JSONResponse({"error": "not a custom voice"}, status_code=404)
    voices.pop(vid, None)
    qvoices.pop(vid, None)
    for path in (os.path.join(CUSTOM_DIR, vid + ".pt"), os.path.join(QWEN_DIR, vid + ".wav"), os.path.join(QWEN_DIR, vid + ".txt")):
        try:
            os.remove(path)
        except FileNotFoundError:
            pass
    return {"ok": True}


@app.get("/health")
def health():
    return {"ok": True}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("TTS_PORT", "8092")), log_level="warning")
