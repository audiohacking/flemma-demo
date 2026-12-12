"""AVTR-1 live avatar for the agent: talks with the agent's TTS audio and *listens* to the user's microphone.

The avatar of agent_app.py (start / end / say / finish_reply / interrupt /
speaking / playback_end_wall / set_avatar), plus ``listen(pcm)`` which feeds the user's mic into AVTR-1's
listen track so the face reacts (nods, expressions) while the user is talking.

Real time on the Strix Halo: AVTR-1 emits 5-frame (200 ms) chunks. The motion model runs every chunk (cheap);
the LivePortrait renderer is the expensive part (~50 ms/frame here), so each chunk renders only as many of its
5 frames as the GPU budget allows (measured, adaptive) and holds the rendered frames in between. Audio is
always complete, lip-sync stays on the rendered frames, and playback never drifts.
"""
from __future__ import annotations

import io
import json
import os
import queue
import struct
import sys
import threading
import time
from collections import defaultdict, deque

import cv2
import numpy as np
import torch
from loguru import logger

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "third_party", "avtr-1", "src"))
os.environ.setdefault("AVTR1_LOCAL_STORAGE", os.path.join(ROOT, "models", "avtr1"))
os.environ.setdefault("AVTR1_SKIP_DOWNLOAD", "1")
# motion model: fp16 weights + autocast (norms in fp32) puts its GEMMs on gfx11 WMMA: 47 -> 37 ms per chunk,
# motion within 0.002 of fp32. AVTR1_MOTION_AMP= (empty) restores fp32.
os.environ.setdefault("AVTR1_MOTION_AMP", "fp16")
os.environ.setdefault("AVTR1_MOTION_DTYPE", os.environ["AVTR1_MOTION_AMP"] or "fp32")
os.environ.setdefault("AVTR1_FAST_FLOW", "1")  # fused/exact flow decoder (third_party/avtr-1 runtime/fast_flow.py)

SR = 16000
DATA_DIR = os.environ.get("FLEMMA_DATA", os.path.join(ROOT, "data"))
FPS = 25
MAGIC = b"FHv1"
CHUNK = 5                                     # frames per AVTR-1 chunk
STEP = CHUNK * SR // FPS                      # 3200 samples = 200 ms
DEFAULT_PRESET = os.environ.get("AVTR1_AVATAR", "emma")
DEFAULT_BG = os.environ.get("AVTR1_BG", "minimal_office")
LEAD_S = float(os.environ.get("AVTR1_LEAD_S", "0.45"))       # how far rendering may run ahead of playback
OUT_W = int(os.environ.get("AVTR1_OUT_W", "960"))             # frames sent to the browser (16:9)
JPEG_QUALITY = int(os.environ.get("AVTR1_JPEG_QUALITY", "92"))
MAX_K = int(os.environ.get("AVTR1_MAX_FRAMES", "5"))
# audio first: while the reply's speech is arriving slower than it plays (TTS starved by the GPU), render at most
# this many frames per chunk so the voice gets the GPU back; 0 disables
STARVED_K = int(os.environ.get("AVTR1_STARVED_FRAMES", "2"))          # rendered frames per chunk, upper bound
PROFILE = os.environ.get("AVTR1_PROFILE") == "1"                # log per-stage render timings
# the face decoder's own resolution: 512 = the stock decoder (matches the fp32 reference). 384 (48x48 features)
# saves ~45% decoder time but visibly ghosts the irises and smears lashes: do not use it by default.
FACE_RES = int(os.environ.get("AVTR1_FACE_RES", "512"))
BUDGET = float(os.environ.get("AVTR1_BUDGET", "0.92"))        # fraction of the 200 ms chunk the GPU may use
# framing of the built-in characters (measured with AVTR-1's face detector over all 18): face centred, slightly
# above the middle, face box ~half the frame height. Uploaded photos are placed the same way.
FRAME_W, FRAME_H = 1280, 720
FACE_CX, FACE_CY, FACE_H = 0.50, 0.44, 0.50
CUSTOM = "photo"                               # character id of the user's uploaded portrait
ORIGINAL_BG = "original"
EXTRA_DIR = os.path.join(ROOT, "agent", "characters")   # our own built-in characters (plain photos, cut out at startup)                       # background id: keep the photo's own background
# overlap chunk N+1's motion (high-priority stream) with chunk N's rendering: 1.2x avatar throughput under TTS load,
# frames identical. OFF by default: the avatar then keeps the GPU busy and starves the TTS (RTF 0.6 -> 0.8-1.08,
# choppy speech in a live test). Audio comes first; 1 = opt in.
PIPELINE = os.environ.get("AVTR1_PIPELINE", "0") == "1"
CFG_LISTEN = float(os.environ.get("AVTR1_CFG_LISTEN", "3.0"))    # active-listening strength (AVTR-1 default 2.0)
ODE_STEPS = int(os.environ.get("AVTR1_ODE_STEPS", "3"))       # flow-matching steps (model default 5 = 4 network calls)


def now():
    return time.time()


def _pick(k: int) -> list[int]:
    """Evenly spaced frame indices to render out of the 5 in a chunk (always includes the middle-ish frames)."""
    return {1: [2], 2: [1, 3], 3: [0, 2, 4], 4: [0, 1, 3, 4], 5: [0, 1, 2, 3, 4]}[k]


class Avtr1Avatar:
    backend = "avtr1"

    def __init__(self):
        self.cmds = queue.Queue()
        self.out = queue.Queue(maxsize=8)
        self.lock = threading.Lock()
        self.speech = np.zeros(0, dtype=np.float32)       # agent speech waiting to be rendered
        self.speech_done = True
        self.mic = deque(maxlen=SR * 2)                   # latest user mic audio (listen track)
        self.session = None                               # (sid, send_fn, on_rendered)
        self.media_t = 0.0
        self.t0 = 0.0
        self.avatar_jpg = None
        self.custom = None                                # the user's framed portrait (see _frame_upload)
        self.extras = {}                                  # name -> framed portrait, from agent/characters/
        self.note = ""
        self.was_speech = False
        self.ready = threading.Event()
        self.stats = deque(maxlen=50)
        self.k = 2
        self._prof = defaultdict(float)
        self.frame_ms = 60.0                              # EMA of renderer cost per frame
        self.motion_ms = 80.0                             # EMA of motion model cost per chunk
        self.fps = FPS
        threading.Thread(target=self._loop, daemon=True, name="avtr1").start()
        threading.Thread(target=self._encode_loop, daemon=True, name="encode").start()

    # ---- control (any thread) ----
    def start(self, sid, send_fn, on_rendered):
        with self.lock:
            if self.session is not None and self.session[0] != sid:
                return False
            self.session = (sid, send_fn, on_rendered)
            self.speech = np.zeros(0, dtype=np.float32)
            self.speech_done = True
            self.mic.clear()
            self.media_t, self.t0 = 0.0, now()
        self.cmds.put(("reset", None, None))
        return True

    def end(self, sid):
        with self.lock:
            if self.session and self.session[0] == sid:
                self.session = None

    def say(self, audio: np.ndarray, final: bool):
        with self.lock:
            self.speech = np.concatenate([self.speech, audio.astype(np.float32)])
            self.speech_done = final

    def finish_reply(self):
        with self.lock:
            self.speech_done = True

    def interrupt(self):
        with self.lock:
            # end with an 80 ms fade-out, not a cut mid-word (a hard cut clicks)
            n = min(len(self.speech), SR * 8 // 100)
            self.speech = (self.speech[:n] * np.linspace(1.0, 0.0, n, dtype=np.float32)) if n else np.zeros(0, np.float32)
            self.speech_done = True

    def listen(self, pcm: np.ndarray):
        with self.lock:
            self.mic.extend(pcm.tolist())

    def speaking(self):
        with self.lock:
            return len(self.speech) > 0 or not self.speech_done

    def playback_end_wall(self):
        with self.lock:
            return self.t0 + self.media_t + 0.35

    def set_avatar(self, path, face_crop=False):
        """A user-uploaded portrait: framed like the built-in characters, then loaded. Returns the preview JPEG
        (or an Exception); ``self.note`` holds advice about the photo, if any."""
        done = queue.Queue()
        self.cmds.put(("upload", (path, face_crop), done))
        res = done.get()
        if isinstance(res, Exception):
            return res
        bg = ORIGINAL_BG if res["full"] else (self.bg if self.bg != ORIGINAL_BG else DEFAULT_BG)
        self.note = res["note"]
        self.custom = res
        out = self._load(self._flatten_preset(CUSTOM, bg))
        if not isinstance(out, Exception):
            self.preset, self.bg = CUSTOM, bg
        return out

    def _load(self, path):
        done = queue.Queue()
        self.cmds.put(("avatar", path, done))
        return done.get()

    # ---- built-in characters ----
    def presets(self):
        if not self.ready.is_set():
            return {"characters": [], "backgrounds": []}
        chars = sorted(p.stem for p in self.presets_dir.glob("*.png"))
        bgs = sorted(p.stem for p in self.bg_dir.glob("*.png"))
        chars = sorted(chars + list(self.extras))
        if self.custom:
            chars = [CUSTOM] + chars
        cur = self._photo(self.preset)
        if cur and cur["full"]:
            bgs = [ORIGINAL_BG] + bgs
        return {"characters": chars, "backgrounds": bgs, "character": self.preset, "background": self.bg}

    def preset_thumb(self, name, bg=None):
        """Small JPEG of a character over a background, for the picker."""
        path = self._flatten_preset(name, bg or self.bg)
        im = cv2.imread(path, cv2.IMREAD_COLOR)
        h, w = im.shape[:2]
        im = cv2.resize(im, (240, 240 * h // w), interpolation=cv2.INTER_AREA)
        return cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()

    def set_preset(self, name, bg=None):
        bg = bg or self.bg
        if bg == ORIGINAL_BG and not (self._photo(name) and self._photo(name)["full"]):
            bg = DEFAULT_BG if self.bg == ORIGINAL_BG else self.bg
        p = self.presets()
        if name not in p["characters"] or (bg not in p["backgrounds"] and bg != ORIGINAL_BG):
            return ValueError("unknown character or background")
        res = self._load(self._flatten_preset(name, bg))
        if not isinstance(res, Exception):
            self.preset, self.bg = name, bg
        return res

    # ---- GPU worker ----
    def _loop(self):
        t = now()
        from avtr1_renderer.avatar_loader import AvatarLoader
        from avtr1_renderer.avtr1_artifact_manager import get_artifact_manager
        from avtr1_renderer.frame_sink import pack_frames
        from avtr1_renderer.pipeline import Pipeline
        from avtr1_renderer.renderer import render_chunk
        from avtr1_renderer.types import Chunk, RenderOptions

        self._Chunk, self._pack, self._render = Chunk, pack_frames, render_chunk
        self.pipe, _ = Pipeline.from_artifacts(avatar_ids=[])
        mgr = get_artifact_manager()
        self.presets_dir = mgr.get_artifact_path("reference_frames")
        self.bg_dir = mgr.get_artifact_path("backgrounds")
        self.loader = AvatarLoader(
            engine_files={n: mgr.get_artifact_path(n) for n in
                          ("insightface_det", "landmark106", "landmark203", "appearance_extractor", "motion_extractor")},
            mask_template_path=mgr.get_artifact_path("pasteback_mask"), out_h=720, out_w=1280, max_dim=1280)
        # how strongly the user's voice drives her listening face (nods, smiles, brows): model default 2.0
        self.opts = RenderOptions(pixel_format="yuv_i420", bg_id=DEFAULT_BG, cfg_other_audio=CFG_LISTEN)
        self.dec_small = self._small_decoder(mgr) if FACE_RES != 512 else None
        mg = self.pipe._motion_generator
        mg.n_ode_steps = ODE_STEPS
        self.window = (mg.chunk_size + mg.future_size) * mg.frame_len + mg.audio_shift   # 6480 samples
        import glob
        for f in sorted(glob.glob(os.path.join(EXTRA_DIR, "*.png")) + glob.glob(os.path.join(EXTRA_DIR, "*.jpg"))):
            try:
                self.extras[os.path.splitext(os.path.basename(f))[0]] = self._frame_upload(f, face_crop=False)
            except Exception as e:
                logger.warning(f"character {f} skipped: {e}")
        self.preset = DEFAULT_PRESET if DEFAULT_PRESET in self.extras or \
            (self.presets_dir / f"{DEFAULT_PRESET}.png").exists() else "elena"
        ph = self._photo(self.preset)
        # one of our own photo characters starts on its own background (Emma: her grey studio) unless AVTR1_BG is set
        self.bg = ORIGINAL_BG if ph and ph["full"] and "AVTR1_BG" not in os.environ else DEFAULT_BG
        self._load_avatar(self._flatten_preset(self.preset, self.bg))
        # warm-up: compile every engine at the shapes used live (k = 1..MAX_K rendered frames). Twice, synced: with
        # MIOPEN_FIND_MODE=NORMAL the calls around a shape's first use (while MIOpen benchmarks solvers) return
        # wrong results on gfx1151; afterwards every call is correct. None of these frames is ever shown.
        for _ in range(2):
            for k in range(1, MAX_K + 1):
                self._render_chunk(np.zeros(self.window, np.float32), np.zeros(self.window, np.float32), k)
                torch.cuda.synchronize()
        # measure steady-state cost (the warm-up above included compilation)
        t1 = now()
        self._render_chunk(np.zeros(self.window, np.float32), np.zeros(self.window, np.float32), 2)
        self.motion_ms, self.frame_ms = self._last_motion_ms, self._last_frame_ms
        self._adapt()
        self._reset()
        torch.cuda.synchronize()
        logger.info(f"AVTR-1 ready in {now() - t:.1f}s (frame {self.frame_ms:.0f} ms, motion {self.motion_ms:.0f} ms)")
        self.ready.set()
        self._pending = None
        self._sm = torch.cuda.Stream(priority=-1)    # motion: high priority, short kernels
        self._sr = torch.cuda.Stream(priority=0)     # frames
        while True:
            if self._pending is not None and not self.cmds.empty():
                self._emit_pending()
            try:
                cmd, arg, done = self.cmds.get_nowait()
                if cmd == "reset":
                    self._reset()
                elif cmd == "upload":
                    try:
                        done.put(self._frame_upload(*arg))
                    except Exception as e:
                        logger.exception("photo import failed")
                        done.put(e)
                elif cmd == "avatar":
                    try:
                        done.put(self._load_avatar(arg))
                    except Exception as e:
                        logger.exception("avatar load failed")
                        done.put(e)
                continue
            except queue.Empty:
                pass
            with self.lock:
                sess = self.session
                ahead = self.media_t - (now() - self.t0)
                has_speech = len(self.speech) > 0
                # render when enough speech is buffered, or the reply is complete, or playback is about to run dry
                # (a late TTS sentence must not freeze the video: pad with silence and keep going)
                go = sess and ahead < LEAD_S and (len(self.speech) >= self.window or self.speech_done
                                                  or not has_speech or ahead < 0.08)
                if go:
                    sp = self.speech[: self.window]
                    if len(sp) < self.window:
                        sp = np.concatenate([sp, np.zeros(self.window - len(sp), np.float32)])
                    played = self.speech[:STEP]
                    mid = has_speech and not self.speech_done
                    gap = (STEP - len(played)) / SR if mid and len(played) < STEP else 0.0   # audible chop
                    starved = mid and len(self.speech) < self.window + STEP   # TTS not keeping ahead
                    if len(played) < STEP:
                        played = np.concatenate([played, np.zeros(STEP - len(played), np.float32)])
                    self.speech = self.speech[STEP:]
                    mic = np.asarray(self.mic, dtype=np.float32)
                    ls = mic[-self.window:] if len(mic) >= self.window else \
                        np.concatenate([np.zeros(self.window - len(mic), np.float32), mic])
                    cut = has_speech and not self.was_speech
                    if ahead < -0.2 or cut:
                        # playback ran dry, or a reply starts: restart the clock so the reply plays right away
                        # (the browser drops the idle video it still had queued when it sees `cut`)
                        self.t0 = now() - self.media_t
                    self.was_speech = has_speech
                    self.media_t += STEP / SR
                    last = has_speech and len(self.speech) == 0 and self.speech_done
                else:
                    sess = None
            if not sess:
                if self._pending is not None:
                    self._emit_pending()
                time.sleep(0.004)
                continue
            t = now()
            meta = (sess, played, has_speech, cut, last)
            if gap:
                logger.info(f"AVTR-1: speech gap: TTS late, {gap * 1000:.0f} ms of silence padded mid-reply")
            if PIPELINE:
                try:
                    motions = self._motion(sp, ls)                  # overlaps the pending chunk's frames
                    job = self._render_async(motions, self._k(starved), t)
                except Exception:
                    logger.exception("AVTR-1 chunk failed; continuing")
                    time.sleep(0.05)
                    continue
                if self._pending is not None:
                    self._emit_pending()
                self._pending = (job, meta)
                continue
            try:
                frames = self._render_chunk(sp, ls, self._k(starved))
            except Exception:
                logger.exception("AVTR-1 chunk failed; continuing")
                time.sleep(0.05)
                continue
            self._emit(frames, (now() - t) * 1000, meta)

    def _emit(self, frames, gen_ms, meta):
        sess, played, has_speech, cut, last = meta
        self.stats.append(gen_ms)
        self._adapt()
        self.out.put((sess, played, frames, gen_ms, has_speech, cut))
        if last:
            sess[2]()

    def _emit_pending(self):
        job, meta = self._pending
        self._pending = None
        try:
            frames = self._finish(job)
        except Exception:
            logger.exception("AVTR-1 chunk failed; continuing")
            return
        self._emit(frames, (now() - job["t"]) * 1000, meta)

    def _k(self, starved):
        """Frames to render this chunk: fewer while the voice is falling behind (audio first)."""
        return min(self.k, STARVED_K) if starved and STARVED_K > 0 else self.k

    def _adapt(self):
        """Pick how many of the chunk's 5 frames to render so one chunk fits in BUDGET * 200 ms."""
        budget = BUDGET * 1000 * CHUNK / FPS
        if PIPELINE:   # motion runs alongside the previous chunk's frames: a chunk costs max(motion, frames)
            k = int(max(1, min(MAX_K, budget // max(self.frame_ms, 1)))) if self.motion_ms < budget else 1
        else:
            k = int(max(1, min(MAX_K, (budget - self.motion_ms) // max(self.frame_ms, 1))))
        if k != self.k:
            logger.info(f"AVTR-1: rendering {k}/5 frames per chunk (frame {self.frame_ms:.0f} ms, "
                        f"motion {self.motion_ms:.0f} ms)")
            self.k = k

    def _reset(self):
        self.state = None
        self.held = None

    def _photo(self, name):
        return self.custom if name == CUSTOM else self.extras.get(name)

    def _flatten_preset(self, name, bg):
        """RGBA preset portrait composited over a background -> RGB file (no per-frame matting needed)."""
        ph = self._photo(name)
        if ph:
            src, tag = ph["path"], ph["id"]
            if bg == ORIGINAL_BG:
                return ph["photo"]
        else:
            src, tag = str(self.presets_dir / f"{name}.png"), name
        out = os.path.join(DATA_DIR, "agent", f"preset_{tag}_{bg}.png")
        if not os.path.exists(out):
            os.makedirs(os.path.dirname(out), exist_ok=True)
            fg = cv2.imread(src, cv2.IMREAD_UNCHANGED)
            back = cv2.imread(str(self.bg_dir / f"{bg}.png"), cv2.IMREAD_COLOR)
            back = cv2.resize(back, (fg.shape[1], fg.shape[0]), interpolation=cv2.INTER_AREA)
            if fg.shape[2] == 4:
                a = fg[:, :, 3:].astype(np.float32) / 255.0
                fg = (fg[:, :, :3] * a + back * (1 - a)).astype(np.uint8)
            cv2.imwrite(out, fg)
        return out

    @torch.no_grad()
    def _frame_upload(self, path, face_crop=True):
        """Turn any portrait photo into a frame like the built-in characters, without distorting it:
        upright (EXIF), face found with AVTR-1's detector, uniformly scaled and placed at the presets' face position
        and size in a 1280x720 frame. If the photo fills that frame it keeps its own background; otherwise the person
        is cut out (the PNG's alpha, else AVTR-1's MODNet matting) so any background can go behind them."""
        import hashlib

        from PIL import Image, ImageOps

        from avtr1_renderer.components.face_detection import detect_faces
        from avtr1_renderer.components.matting import matte_chunk

        im = ImageOps.exif_transpose(Image.open(path))
        has_alpha = im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info)
        arr = np.asarray(im.convert("RGBA" if has_alpha else "RGB"))
        if max(arr.shape[:2]) > 2560:                                   # huge camera photos: detector input
            f = 2560 / max(arr.shape[:2])
            arr = cv2.resize(arr, (round(arr.shape[1] * f), round(arr.shape[0] * f)), interpolation=cv2.INTER_AREA)
        if has_alpha and arr[:, :, 3].min() > 250:                     # "RGBA" but fully opaque: a normal photo
            arr, has_alpha = np.ascontiguousarray(arr[:, :, :3]), False
        rgb = arr[:, :, :3].astype(np.float64)
        alpha = arr[:, :, 3].astype(np.float32) / 255.0 if has_alpha else None
        det_in = rgb if alpha is None else rgb * alpha[..., None] + 200.0 * (1 - alpha[..., None])
        faces, _ = detect_faces(det_in, det=self.loader.det)
        if len(faces) == 0:     # the detector misses faces that fill the whole picture: retry with a margin
            pad = max(det_in.shape[:2]) // 2
            padded = cv2.copyMakeBorder(det_in, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(200, 200, 200))
            faces, _ = detect_faces(padded, det=self.loader.det)
            if len(faces):
                faces = faces.copy()
                faces[:, :4] -= pad
        if len(faces) == 0:
            raise ValueError("No face found. Use a photo where one face is clearly visible, facing the camera.")
        b = faces[np.argmax((faces[:, 2] - faces[:, 0]) * (faces[:, 3] - faces[:, 1]))]
        fh = float(b[3] - b[1])
        notes = []
        if len(faces) > 1:
            notes.append("several faces found: using the largest")
        if fh < 120:
            notes.append(f"the face is small in this photo ({fh:.0f} px tall), so it will look soft; "
                         "a closer or higher-resolution photo works better")

        # uniform scale (no stretching) + translation to the presets' face placement
        fcx, fcy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        sc = FACE_H * FRAME_H / fh
        ty_face = FACE_CY * FRAME_H
        # a portrait is cut off at the bottom (chest/shoulders): that edge must sit on the frame's bottom edge, or
        # the body ends in mid-air. Move the photo down a little, then zoom in a little if still needed.
        below = arr.shape[0] - fcy                                     # source px from face centre to photo bottom
        if ty_face + below * sc < FRAME_H:
            ty_face = min(FRAME_H - below * sc, (FACE_CY + 0.12) * FRAME_H)
            if ty_face + below * sc < FRAME_H:
                sc = min((FRAME_H - ty_face) / below, sc * 1.6)
        cx, cy = fcx * sc, fcy * sc
        tx, ty = FACE_CX * FRAME_W - cx, ty_face - cy
        if not face_crop:     # toggle off: the whole photo, scaled evenly to fit the frame, centred
            sc = min(FRAME_W / arr.shape[1], FRAME_H / arr.shape[0])
            tx, ty = (FRAME_W - arr.shape[1] * sc) / 2, FRAME_H - arr.shape[0] * sc
        big = cv2.resize(arr, (max(1, round(arr.shape[1] * sc)), max(1, round(arr.shape[0] * sc))),
                         interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_CUBIC)
        M = np.float32([[1, 0, tx], [0, 1, ty]])
        canvas = cv2.warpAffine(big, M, (FRAME_W, FRAME_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        valid = cv2.warpAffine(np.ones(big.shape[:2], np.float32), M, (FRAME_W, FRAME_H), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        # the head and shoulders around the face must come from the photo, or the crop shows a hard edge
        y0, y1 = int(FACE_CY * FRAME_H - 0.95 * FACE_H * FRAME_H), int(FACE_CY * FRAME_H + 0.9 * FACE_H * FRAME_H)
        x0, x1 = int(FACE_CX * FRAME_W - 0.6 * FACE_H * FRAME_H), int(FACE_CX * FRAME_W + 0.6 * FACE_H * FRAME_H)
        head = valid[max(0, y0):y1, max(0, x0):x1].mean()
        if face_crop and head < 0.75:
            raise ValueError("The photo is cropped too tightly: part of the head is missing. Use one that shows the "
                             "whole head with some space around it.")
        if face_crop and head < 0.97:
            notes.append("the photo is cropped tightly around the face; one showing the whole head with some space "
                         "around it looks better")
        full = alpha is None and valid.mean() > 0.995
        rgb_c = canvas[:, :, :3]
        if alpha is not None:
            a = canvas[:, :, 3].astype(np.float32) / 255.0 * valid
        else:                         # cut-out for other backgrounds (a full photo also keeps its own as "original")
            t = torch.from_numpy(rgb_c).cuda().permute(2, 0, 1)[None].float() / 255.0
            a = matte_chunk(t, modnet=self.pipe._matting)[0, 0].float().cpu().numpy() * valid
        uid = hashlib.sha1(arr.tobytes()[:1 << 20] + bytes(str(arr.shape), "ascii")).hexdigest()[:10]
        base = os.path.join(DATA_DIR, "agent", f"photo_{uid}")
        os.makedirs(os.path.dirname(base), exist_ok=True)
        import glob
        for old in glob.glob(os.path.join(DATA_DIR, "agent", f"preset_photo_{uid}_*.png")):
            os.remove(old)                                   # composites of an earlier framing of this photo
        bgr = cv2.cvtColor(rgb_c, cv2.COLOR_RGB2BGR)
        photo = base + "_original.png"
        cv2.imwrite(photo, bgr)
        cut = base + "_cut.png"
        if a is not None:
            cv2.imwrite(cut, np.dstack([bgr, (np.clip(a, 0, 1) * 255).astype(np.uint8)]))
        else:
            cv2.imwrite(cut, bgr)
        logger.info(f"photo import: {im.size} face {fh:.0f}px scale {sc:.2f} full={full} notes={notes}")
        return {"id": f"photo_{uid}", "path": cut, "photo": photo, "full": full,
                "note": "; ".join(notes).capitalize() + "." if notes else ""}

    def _load_avatar(self, path):
        av = self.loader.load(path, avatar_id=os.path.basename(path))
        self.avatar = av
        self._reset()
        src = (av.source.clamp(0, 1) * 255).byte().permute(1, 2, 0).cpu().numpy()
        ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(src, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
        self.avatar_jpg = jpg.tobytes()
        return self.avatar_jpg

    @torch.no_grad()
    def _motion(self, speech, listen):
        """This chunk's motion on the high-priority stream (all 5 frames), synced so the host can hand it on."""
        mg = self.pipe._motion_generator
        if self.state is None:
            self.state = mg.initial_state(self.avatar)
        t = now()
        with torch.cuda.stream(self._sm):
            motions, self.state = mg.generate_chunk(self._Chunk(audio_speech=speech, audio_listen=listen),
                                                    self.avatar, self.state, self.opts)
        self._sm.synchronize()
        self._last_motion_ms = (now() - t) * 1000
        self.motion_ms = 0.8 * self.motion_ms + 0.2 * self._last_motion_ms
        return motions

    @torch.no_grad()
    def _render_async(self, motions, k, t):
        """Queue k frames on the render stream and their download into pinned memory; returns without waiting."""
        from avtr1_renderer.components.liveportrait.motion_stitch import MotionFrame
        idx = _pick(k)
        sr = self._sr
        with torch.cuda.stream(sr):
            for x in (motions.R, motions.exp):
                x.record_stream(sr)                     # made on the motion stream, read here
            sub = MotionFrame(R=motions.R[idx], exp=motions.exp[idx])
            e0 = torch.cuda.Event(enable_timing=True); e0.record(sr)
            rgb = self._render_frames(sub, self.pipe._backgrounds[self.opts.bg_id])
            if OUT_W and rgb.shape[-1] != OUT_W:
                rgb = torch.nn.functional.interpolate(rgb, size=(OUT_W * rgb.shape[-2] // rgb.shape[-1], OUT_W),
                                                      mode="bilinear", antialias=True, align_corners=False)
            img = (rgb.clamp(0, 1) * 255).to(torch.uint8).permute(0, 2, 3, 1).contiguous()
            host = torch.empty(img.shape, dtype=torch.uint8, pin_memory=True)
            host.copy_(img, non_blocking=True)
            e1 = torch.cuda.Event(enable_timing=True); e1.record(sr)
        return {"idx": idx, "img": img, "host": host, "e0": e0, "e1": e1, "t": t}

    def _finish(self, job):
        job["e1"].synchronize()
        self._last_frame_ms = job["e0"].elapsed_time(job["e1"]) / len(job["idx"])
        self.frame_ms = 0.8 * self.frame_ms + 0.2 * self._last_frame_ms
        img = job["host"].numpy()
        return [(i, img[n]) for n, i in enumerate(job["idx"])]

    @torch.no_grad()
    def _render_chunk(self, speech, listen, k):
        p = self.pipe
        mg = p._motion_generator
        if self.state is None:
            self.state = mg.initial_state(self.avatar)
        t = now()
        motions, self.state = mg.generate_chunk(self._Chunk(audio_speech=speech, audio_listen=listen),
                                                self.avatar, self.state, self.opts)
        torch.cuda.synchronize()
        t1 = now()
        idx = _pick(k)
        from avtr1_renderer.components.liveportrait.motion_stitch import MotionFrame

        sub = MotionFrame(R=motions.R[idx], exp=motions.exp[idx])
        bg = p._backgrounds[self.opts.bg_id]
        rgb = self._render_frames(sub, bg)
        tp = now()
        if OUT_W and rgb.shape[-1] != OUT_W:
            rgb = torch.nn.functional.interpolate(rgb, size=(OUT_W * rgb.shape[-2] // rgb.shape[-1], OUT_W),
                                                  mode="bilinear", antialias=True, align_corners=False)
        img = (rgb.clamp(0, 1) * 255).to(torch.uint8).permute(0, 2, 3, 1).contiguous().cpu().numpy()
        t2 = now()
        if PROFILE:
            self._prof["motion"] += (t1 - t) * 1000
            self._prof["resize+download"] += (t2 - tp) * 1000
            self._prof["frames"] += len(idx)
            self._prof["chunks"] += 1
            if self._prof["chunks"] % 25 == 0:
                c, f = self._prof["chunks"], self._prof["frames"]
                logger.info("AVTR-1 profile: motion %.1f ms/chunk | per frame: " % (self._prof["motion"] / c) + ", ".join(
                    f"{k} {v / f:.1f} ms" for k, v in self._prof.items() if k not in ("motion", "frames", "chunks")))
                self._prof = defaultdict(float)
        self._last_motion_ms = (t1 - t) * 1000
        self._last_frame_ms = (t2 - t1) * 1000 / len(idx)
        self.motion_ms = 0.8 * self.motion_ms + 0.2 * self._last_motion_ms
        self.frame_ms = 0.8 * self.frame_ms + 0.2 * self._last_frame_ms
        # only the rendered frames go out, with their slot in the chunk; the browser blends between them
        return [(i, img[n]) for n, i in enumerate(idx)]

    def _small_decoder(self, mgr):
        """AVTR-1's SPADE decoder at FACE_RES: its convolutions are size-agnostic, only the Resize nodes that fit the
        conditioning map to each stage carry the 64/128/256 sizes. Rewrite those once, cache the ONNX."""
        import onnx
        from onnx import numpy_helper
        from avtr1_renderer.avtr1_artifact_manager import find_engine_or_onnx
        from avtr1_renderer.models.decoder import DecoderInput, DecoderOutput
        from avtr1_renderer.runtime.torch_engine import TorchEngine
        side = FACE_RES // 8
        out = os.path.join(ROOT, "models", "avtr1", "strix", f"decoder_{FACE_RES}.onnx")
        if not os.path.exists(out):
            m = onnx.load(str(find_engine_or_onnx("decoder", "decoder_onnx")))
            inits, done = {i.name: i for i in m.graph.initializer}, set()
            for n in m.graph.node:
                if n.op_type != "Resize":
                    continue
                for name in n.input[1:]:
                    a = numpy_helper.to_array(inits[name]) if name in inits else None
                    if a is not None and name not in done and a.dtype == np.int64 and a.size == 4:
                        b = a.copy()
                        b[2:] = a[2:] * side // 64
                        inits[name].CopyFrom(numpy_helper.from_array(b, name))
                        done.add(name)
            os.makedirs(os.path.dirname(out), exist_ok=True)
            onnx.save(m, out)
        logger.info(f"AVTR-1: face decoder at {FACE_RES} px ({side}x{side} features)")
        return TorchEngine.from_onnx(out, DecoderInput, DecoderOutput, batch1=True, half=True)

    def _render_frames(self, sub, bg):
        """renderer.render_chunk, with the decoder at FACE_RES; per-stage timings with AVTR1_PROFILE=1."""
        from avtr1_renderer.components.liveportrait.motion_stitch import motion_stitch
        from avtr1_renderer.components.putback import putback_chunk
        from avtr1_renderer.models.decoder import DecoderInput, DecoderOutput
        from avtr1_renderer.models.warp import WarpInput
        p, av, n = self.pipe, self.avatar, len(sub)

        def lap(name, t0):
            if not PROFILE:
                return t0
            torch.cuda.synchronize()
            t1 = now()
            self._prof[name] += (t1 - t0) * 1000
            return t1

        t = now()
        x_s, x_d_all = motion_stitch(av.kp_info, sub, stitch=p._stitch)
        t = lap("stitch", t)
        f_s_b = av.f_s.expand(n, -1, -1, -1, -1).contiguous()
        warped = p._warp(WarpInput(feature_3d=f_s_b, kp_source=x_s.expand_as(x_d_all).contiguous(),
                                   kp_driving=x_d_all.contiguous())).out
        t = lap("warp", t)
        if self.dec_small is not None:
            side = FACE_RES // 8
            feat = torch.nn.functional.interpolate(warped, size=(side, side), mode="bilinear", antialias=True,
                                                   align_corners=False)
            faces = torch.cat([self.dec_small._run([feat[i: i + 1]])[0] for i in range(n)])
        else:
            faces = torch.empty((n, 3, 512, 512), dtype=torch.float32, device="cuda")
            slot = DecoderOutput(output=faces[0:1])
            for i in range(n):
                slot.output = faces[i: i + 1]
                p._decoder(DecoderInput(feature=warped[i: i + 1]), out=slot)
        faces.clamp_(0.0, 1.0)
        t = lap("decoder", t)
        rgb, _ = putback_chunk(faces, av, bg, matting=p._matting)
        lap("putback", t)
        return rgb

    def _encode_loop(self):
        seq = 0
        while True:
            (sid, send, _), audio, frames, gen_ms, is_speech, cut = self.out.get()
            jpgs = [cv2.imencode(".jpg", cv2.cvtColor(f, cv2.COLOR_RGB2BGR),
                                 [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])[1].tobytes() for _, f in frames]
            pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()
            header = json.dumps({"seq": seq, "fps": FPS, "sr": SR, "sizes": [len(j) for j in jpgs], "idx": [i for i, _ in frames],
                                 "audio_bytes": len(pcm), "gen_ms": round(gen_ms), "speech": is_speech, "cut": cut,
                                 "k": self.k}).encode()
            seq += 1
            send(MAGIC + struct.pack("<I", len(header)) + header + pcm + b"".join(jpgs))
