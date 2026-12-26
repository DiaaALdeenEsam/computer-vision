"""Web interface: the same pipeline (T1-T5) in a browser page.

    python -m ar_wordsearch --web --words words.txt        # opens http://localhost:8000
    python -m ar_wordsearch --web --port 8080 --no-browser

The terminal app (python -m ar_wordsearch --source 0 --words words.txt) is
unchanged; this is a second way to use the SAME code: PaperTracker (T1-T4),
ARRenderer (T5) and the T1 preprocessing functions.

How it works
  The browser plays the source (uploaded image / video, or the camera via
  getUserMedia), sends one JPEG frame at a time to the server, and shows
  what comes back: the frame with the AR lines drawn by ARRenderer, the
  information of this frame (state, FPS, grid, words, letters, stage times,
  events) and, on request, the effect of every T1 filter / threshold on the
  same frame. One request at a time per page, so the tracker sees the frames
  in order, exactly like the live loop.

Only the Python standard library (http.server) is used: no extra package.
The server listens on 127.0.0.1 by default (camera access in the browser
needs localhost or https).

API (all POST bodies are raw image bytes unless stated)
  GET  /                          page
  GET  /api/config                default words, choices for the settings
  POST /api/settings?sid=         JSON {words, denoise, threshold, mirror, smooth, degrade, debug}
  POST /api/frame?sid=&views=0|1  one video / camera frame -> result JSON
  POST /api/image?sid=&views=0|1  a still image: fresh tracker, run until TRACK
  POST /api/video?sid=            upload a video file (decoded here by OpenCV: any codec)
  POST /api/video_next?sid=&views=&t=   next frame of it (t = seconds: real-time mode
                                  skips to that time; no t = every frame in order)
  POST /api/action?sid=&do=       reset | reread
  POST /api/snapshot?sid=         save the raw image to snapshots/
  POST /api/report?sid=           save a performance report to results/
"""

from __future__ import annotations

import base64
import json
import os
import tempfile
import threading
import time
import uuid
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from .app import draw_occluded
from .ar import ARRenderer
from .grid import build_grid, draw_grid_overlay, draw_warped_debug, find_quad_candidates
from .preprocess import (Preprocessor, PreprocessConfig, add_gaussian_noise, add_motion_blur,
                         add_salt_pepper, add_uneven_illumination, binarize_adaptive,
                         binarize_otsu, blur_score, clahe, denoise, downscale,
                         normalize_background, psnr, to_gray)
from .reader import LetterReader
from .search import parse_words
from .auto import auto_enhance
from .grid import GridConfig, GridDetector
from .arabic import ArabicReader, parse_arabic_words   # B1
from .solver import PuzzleSolver, draw_letters_warped
from .timing import FPSCounter, StageTimer
from .tracker import STATE_COLORS, PaperTracker, State

ROOT = Path(__file__).resolve().parents[1]
STATIC = Path(__file__).resolve().parent / "web_static"
FILTERS = ["none", "gaussian", "median", "bilateral"]
THRESHOLDS = ["bgnorm", "adaptive", "otsu"]
DEGRADES = ["none", "gaussian_noise", "salt_pepper", "motion_blur", "uneven_light"]
MAX_BODY = 1024 * 1024 * 1024        # 1 GB (uploaded videos)
STILL_MAX_FRAMES = 60          # a still image: updates until TRACK (LOCK 3 + READ 5 + ...)
STILL_MAX_WIDTH = 1920         # bigger photos are shrunk (cells are warped to 48 px anyway)
SESSION_IDLE_S = 30 * 60

_reader = None
_reader_lock = threading.Lock()


def shared_reader() -> LetterReader:
    """The templates are loaded once and shared by every page (read-only)."""
    global _reader
    with _reader_lock:
        if _reader is None:
            _reader = LetterReader()
        return _reader


def bgr_hex(c) -> str:
    b, g, r = (int(v) for v in c)
    return f"#{r:02x}{g:02x}{b:02x}"


def jpeg_data_url(img: np.ndarray, quality: int = 85) -> str:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def decode_image(data: bytes) -> np.ndarray | None:
    if not data:
        return None
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


# ================================================================ T1 test input

def degrade_frame(frame: np.ndarray, kind: str, seed: int = 0) -> np.ndarray:
    """Add a known defect ON PURPOSE (same functions as the T1 experiment),
    to see what the filters and the tracker do with it."""
    if kind == "gaussian_noise":
        return add_gaussian_noise(frame, 25.0, seed)
    if kind == "motion_blur":
        return add_motion_blur(frame, 15, 0.0)
    if kind == "salt_pepper":
        return cv2.cvtColor(add_salt_pepper(to_gray(frame), 0.05, seed), cv2.COLOR_GRAY2BGR)
    if kind == "uneven_light":
        return cv2.cvtColor(add_uneven_illumination(to_gray(frame), 0.6), cv2.COLOR_GRAY2BGR)
    return frame


def filter_views(frame: np.ndarray, cfg: PreprocessConfig, clean: np.ndarray | None = None
                 ) -> list[dict]:
    """The effect of every T1 filter and threshold on THIS frame.

    Computed on the same downscaled copy as the pipeline (cfg.detect_width):
    that is where T2 filters and thresholds, so the views show what it sees.
    For each view: time, Laplacian sharpness (smoothing lowers it), and when a
    defect was added on purpose, the PSNR of the input and of each noise
    filter against the frame without it (the clean reference, as in T1).
    The defect is added to the FULL frame (like sensor noise), so the
    downscale to detect_width already averages part of it away."""
    small, _ = downscale(frame, cfg.detect_width)
    gray = to_gray(small)
    ref = None
    if clean is not None:
        ref = to_gray(downscale(clean, cfg.detect_width)[0])
    views = []

    def add(key, title, img, ms, kind="gray", note="", with_psnr=False):
        info = {"ms": round(ms, 2)}
        if kind == "gray":
            info["sharpness"] = round(blur_score(img), 1)
            # PSNR only where it means something: input and noise filters vs the clean frame
            # (CLAHE / background normalization change the brightness on purpose)
            if with_psnr and ref is not None and ref.shape == img.shape:
                v = psnr(ref, img)
                info["psnr"] = round(v, 2) if np.isfinite(v) else 99.0
        else:
            info["ink_pct"] = round(100.0 * float((img > 0).mean()), 1)
        views.append({"key": key, "title": title, "kind": kind, "note": note, **info,
                      "img": jpeg_data_url(img, 80)})

    add("input", "Input (gray)", gray, 0.0, note="what T2 receives", with_psnr=True)
    for m in ("gaussian", "median", "bilateral"):
        t0 = time.perf_counter()
        out = denoise(gray, m, cfg.denoise_ksize)
        add(f"denoise_{m}", f"{m.capitalize()} filter (k={cfg.denoise_ksize})", out,
            (time.perf_counter() - t0) * 1000, note="used" if cfg.denoise == m else "",
            with_psnr=True)

    base = denoise(gray, cfg.denoise, cfg.denoise_ksize)       # what the pipeline thresholds
    t0 = time.perf_counter()
    out = clahe(base)
    add("clahe", "CLAHE (contrast)", out, (time.perf_counter() - t0) * 1000,
        note="used" if cfg.use_clahe else "")
    t0 = time.perf_counter()
    norm = normalize_background(base)
    add("bgnorm_gray", "Background normalization", norm, (time.perf_counter() - t0) * 1000)

    for key, title, fn in (
            ("otsu", "Otsu threshold", lambda g: binarize_otsu(g)),
            ("adaptive", "Adaptive threshold", lambda g: binarize_adaptive(g, cfg.adaptive_block,
                                                                           cfg.adaptive_c)),
            ("bgnorm", "Background norm + Otsu", lambda g: binarize_otsu(normalize_background(g)))):
        t0 = time.perf_counter()
        out = fn(base)
        add(key, title, out, (time.perf_counter() - t0) * 1000, kind="binary",
            note="used" if cfg.threshold == key else "")

    # T2 on the pipeline's binary image: every convex quadrilateral candidate
    pipe_bin = {"otsu": binarize_otsu(base), "adaptive": binarize_adaptive(
        base, cfg.adaptive_block, cfg.adaptive_c)}.get(cfg.threshold)
    if pipe_bin is None:
        pipe_bin = binarize_otsu(normalize_background(base))
    t0 = time.perf_counter()
    quads = find_quad_candidates(pipe_bin)
    ms = (time.perf_counter() - t0) * 1000
    cand = cv2.cvtColor(pipe_bin, cv2.COLOR_GRAY2BGR)
    for i, q in enumerate(quads):
        cv2.polylines(cand, [q.astype(np.int32)], True, (0, 200, 0) if i else (0, 140, 255), 2)
    views.append({"key": "quads", "title": "Contours: convex quadrilaterals (T2)", "kind": "color",
                  "note": f"{len(quads)} candidates", "ms": round(ms, 2), "img": jpeg_data_url(cand, 80)})
    return views


# ===================================================================== session

class Session:
    """Everything one open page needs: its own tracker, renderer and stats."""

    def __init__(self, defaults: dict, words_text: str):
        self.lock = threading.Lock()
        self.pre = Preprocessor(PreprocessConfig(detect_width=defaults["detect_width"],
                                                 denoise=defaults["denoise"],
                                                 threshold=defaults["threshold"]))
        self.mirror = defaults["mirror"]
        self.smooth = defaults["smooth"]
        self.free_path = defaults.get("free_path", False)       # B2
        self.degrade = "none"
        self.debug = False
        self.touched = time.time()
        self.cap = None                  # uploaded video (server-side decoding)
        self.video_path = None
        self.arabic = False                                     # B1
        ar_file = ROOT / "data" / "words_ar.txt"
        self.words_ar = ar_file.read_text(encoding="utf-8") if ar_file.is_file() else ""
        self.last_solution = None
        self.repair = False
        self.auto = True            # live frames (camera / video) only
        self.set_words(words_text)

    # ------------------------------------------------------------ settings
    def set_words(self, text: str):
        self.words_text = text
        if self.arabic:                                         # B1
            self.words, self.dups = parse_arabic_words(self.words_ar)
            reader = ArabicReader()
        else:
            self.words, self.dups = parse_words(text)
            reader = shared_reader()
        fp = self.free_path
        # Arabic worksheets are often smaller than the 8x8 of the English spec
        det = GridDetector(GridConfig(min_size=6)) if self.arabic else None
        self.tracker = PaperTracker(det=det, solver=PuzzleSolver(reader, self.words, self.dups,
                                                 free_path=fp), pre=self.pre)
        self.ar = ARRenderer(self.words, smoothing=self.smooth, free_path=fp)
        self.new_run()

    def new_run(self):
        """New source (file / camera): fresh timing, log and stats."""
        self.tracker.reset()
        self.ar.reset()
        self.tracker.stats = {k: 0 for k in self.tracker.stats}
        self.fps = FPSCounter()
        self.timer = StageTimer()
        self.log = deque(maxlen=60)
        self.t0 = time.perf_counter()
        self.found_at = None
        self.changes, self.search_to_track = [], []
        self.source = ""
        self.rebuilds0 = self.ar.rebuilds

    def apply(self, s: dict) -> dict:
        if "denoise" in s and s["denoise"] in FILTERS:
            self.pre.cfg.denoise = s["denoise"]
        if "threshold" in s and s["threshold"] in THRESHOLDS:
            self.pre.cfg.threshold = s["threshold"]
        if "degrade" in s and s["degrade"] in DEGRADES:
            self.degrade = s["degrade"]
        if "mirror" in s:
            self.mirror = bool(s["mirror"])
        if "debug" in s:
            self.debug = bool(s["debug"])
        if "smooth" in s and bool(s["smooth"]) != self.smooth:
            self.smooth = bool(s["smooth"])
            self.ar.smoothing = self.smooth
            self.ar.reset()
        if "words" in s and s["words"] != self.words_text:
            self.set_words(str(s["words"]))
        if "arabic" in s or "words_ar" in s:                    # B1
            new = (bool(s.get("arabic", self.arabic)), str(s.get("words_ar", self.words_ar)))
            if new != (self.arabic, self.words_ar):
                self.arabic, self.words_ar = new
                self.set_words(self.words_text)
        if "auto" in s:
            self.auto = bool(s["auto"])
        if "repair" in s:
            self.repair = bool(s["repair"])
        if "free_path" in s and bool(s["free_path"]) != self.free_path:   # B2 button
            self.free_path = bool(s["free_path"])
            self.set_words(self.words_text)
        if s.get("new_run"):
            self.new_run()
            self.source = str(s.get("source", ""))[:200]
        return {"words": self.words, "duplicates": self.dups,
                **({"words_ar": self.words_ar} if self.arabic else {})}

    def action(self, what: str):
        now = time.perf_counter() - self.t0
        if what == "reset":
            self.tracker.reset()
            self.ar.reset()
            self.log.append((round(now, 2), "reset -> SEARCH"))
        elif what == "next_path" and self.free_path:            # B2: key n
            alt = self.ar.next_alternative(self.last_solution)
            self.log.append((round(now, 2), f"path alternative {alt + 1}"))
        elif what == "reread":
            self.tracker.force_read()
            self.log.append((round(now, 2), "read again"))

    # --------------------------------------------------------------- video
    def open_video(self, data: bytes, name: str) -> dict:
        """The uploaded video is decoded HERE (OpenCV/FFmpeg): browsers cannot
        play mp4v files such as the ones written by OpenCV."""
        self.close_video()
        suffix = Path(name).suffix.lower() if Path(name).suffix else ".mp4"
        fd, path = tempfile.mkstemp(prefix="arws_", suffix=suffix[:8])
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            cap.release()
            os.unlink(path)
            raise ValueError("OpenCV cannot open this video")
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = fps if 1 <= fps <= 120 else 30.0      # MediaRecorder WebM reports 1000
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.cap, self.video_path, self.video_fps, self.video_idx = cap, path, fps, 0
        self.video_n = n if n > 0 else 0
        self.new_run()
        self.source = name[:200]
        return {"fps": round(fps, 2), "frames": self.video_n,
                "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}

    def next_video_frame(self, t: float | None) -> np.ndarray | None:
        if self.cap is None:
            return None
        if t is not None:                            # real time: skip to the frame of time t
            target = int(t * self.video_fps)
            while self.video_idx < target:
                if not self.cap.grab():
                    return None
                self.video_idx += 1
        ok, frame = self.cap.read()
        if not ok:
            return None
        self.video_idx += 1
        if frame.shape[1] > 1280:                    # the project's resolution
            frame = cv2.resize(frame, (1280, round(frame.shape[0] * 1280 / frame.shape[1])),
                               interpolation=cv2.INTER_AREA)
        return frame

    def close_video(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        if self.video_path:
            try:
                os.unlink(self.video_path)
            except OSError:
                pass
            self.video_path = None

    # ------------------------------------------------------------- process
    def process(self, frame: np.ndarray, views: bool = False, still: bool = False) -> dict:
        self.touched = time.time()
        t_req = time.perf_counter()
        timer = self.timer
        if self.mirror:
            frame = cv2.flip(frame, 1)
        clean = None
        if self.degrade != "none":
            clean = frame
            with timer("degrade"):
                frame = degrade_frame(frame, self.degrade, seed=self.tracker.stats["frames"])

        # repair the FULL frame (letters are read from it, not from the filtered small copy)
        work = frame
        if self.repair and self.degrade == "salt_pepper":
            work = cv2.medianBlur(frame, 3)
        elif self.repair and self.degrade == "gaussian_noise":
            work = cv2.bilateralFilter(frame, 7, 50, 7)
        if self.auto and not still:
            with timer("auto"):
                work = auto_enhance(work)[0]

        events = []
        if still:                     # a photo: start over, run on the same image until TRACK
            self.tracker.reset()
            alt = self.ar.alt                                    # B2: keep the chosen path
            self.ar.reset()
            self.ar.alt = alt
            for i in range(STILL_MAX_FRAMES):
                out = self.tracker.update(work, timer)
                events += out.events
                if out.state == State.TRACK or (out.state == State.SEARCH and i >= 2):
                    break
            out.events = events
        else:
            out = self.tracker.update(work, timer)
            events = out.events
        self._log_events(events)
        self.last_solution = out.solution

        with timer("draw"):
            display = self.ar.render(frame, out, self.fps.fps, status_bar=not self.arabic)   # B1: cv2 has no Arabic text
            if self.debug and out.grid is not None:
                draw_occluded(display, out.grid, out.occluded)
                draw_grid_overlay(display, out.grid, show_cells=True)
                if out.points is not None:
                    for (x, y), inl in zip(out.points, out.inliers):
                        cv2.circle(display, (int(x), int(y)), 2,
                                   (0, 255, 0) if inl else (0, 0, 255), -1)
        with timer("encode"):
            frame_url = jpeg_data_url(display, 85)
        self.fps.tick()

        res = self.info(out, frame)
        res["frame"] = frame_url
        if views:
            with timer("views"):
                res["views"] = filter_views(frame, self.pre.cfg, clean)
                res["grid_views"] = self.grid_views(frame, out)
        res["server_ms"] = round((time.perf_counter() - t_req) * 1000, 1)
        return res

    def _log_events(self, events):
        for e in events:
            t = time.perf_counter() - self.t0
            self.log.append((round(t, 2), e))
            head = e.split(" -> ")[0]
            if " -> " in e and head in {s.value for s in State}:
                self.changes.append((round(t, 3), self.tracker.stats["frames"], e))
                if e.startswith("SEARCH -> LOCK"):
                    self.found_at = t
                elif "-> TRACK" in e and self.found_at is not None:
                    self.search_to_track.append(round(t - self.found_at, 3))
                    self.found_at = None

    def grid_views(self, frame, out) -> list[dict]:
        """The warped grid with the cell map / 8 neighbours, and the letters read."""
        if out.grid is None:
            return []
        g = build_grid(to_gray(frame), out.grid.corners, out.grid.rows, out.grid.cols)
        res = [{"key": "warped", "title": f"Perspective warp {g.rows}x{g.cols} + neighbours",
                "img": jpeg_data_url(draw_warped_debug(g, (g.rows // 2, g.cols // 2)), 85)}]
        if out.solution is not None:
            res.append({"key": "letters", "title": "Letters read (green sure / orange unsure)",
                        "img": jpeg_data_url(draw_letters_warped(g, out.solution), 85)})
        return res

    def info(self, out, frame) -> dict:
        tr, st = self.tracker, self.tracker.stats
        h, w = frame.shape[:2]
        sol = out.solution
        res = {
            "state": out.state.value,
            "state_color": bgr_hex(STATE_COLORS[out.state]),
            "fps": round(self.fps.fps, 1),
            "resolution": [w, h],
            "frames": st["frames"],
            "full_detection_pct": round(100.0 * st["full_detections"] / max(st["frames"], 1), 1),
            "full_detection": bool(out.full_detection),
            "votes": int(tr.n_votes),
            "voted": bool(out.voted),
            "reproj_px": round(float(out.reproj_error), 2),
            "speed_px": round(float(out.speed), 2),
            "blur": None if out.blur is None else round(float(out.blur), 3),
            "occluded": 0 if out.occluded is None else int(out.occluded.sum()),
            "grid": None if out.grid is None else {"rows": out.grid.rows, "cols": out.grid.cols},
            "settings": {"denoise": self.pre.cfg.denoise, "threshold": self.pre.cfg.threshold,
                         "mirror": self.mirror, "smooth": self.smooth, "degrade": self.degrade,
                         "debug": self.debug},
            "stages_ms": {k: round(v, 2) for k, v in self.timer.ema_ms.items()},
            "events": [f"[{t:7.2f}s] {e}" for t, e in list(self.log)[-20:]][::-1],
            "new_events": list(out.events),
            "search_to_track_s": self.search_to_track[-1] if self.search_to_track else None,
            "overlay_rebuilds": self.ar.rebuilds - self.rebuilds0,
            "solution": None,
        }
        words = []
        found = {wr.word: wr for wr in sol.words} if sol is not None else {}
        for wd in self.words:
            wr = found.get(wd)
            item = {"word": wd, "color": bgr_hex(self.ar.colors[wd]),
                    "status": "pending" if wr is None else wr.status}
            if wr is not None and wr.matches:
                m = wr.matches[0]
                item.update(start=list(m.start), direction=m.direction, count=len(wr.matches),
                            substitutions=[[r, c, a, b] for r, c, a, b in m.substitutions],
                            palindrome=wr.palindrome)
            words.append(item)
        res["words"] = words
        res["duplicates"] = self.dups
        if sol is not None:
            res["solution"] = {
                "orientation_deg": sol.orientation * 90,
                "letters": sol.letters,
                "mean_confidence": round(float(sol.mean_confidence), 3),
                "found": sol.n_found,
                "total": len(sol.words),
                "low_confidence": [
                    {"cell": [r, c], "letter": rd.letter, "confidence": round(float(rd.confidence), 2),
                     "top3": [[L, round(float(s), 2)] for L, s in rd.top3]}
                    for _, r, c, rd in sol.low_confidence_cells(5)],
                "uncertain_cells": [[r, c] for r, row in enumerate(sol.readings)
                                    for c, rd in enumerate(row) if rd.uncertain],
            }
        return res

    def report(self) -> dict:
        tr, sol = self.tracker, self.tracker.solution
        return {
            "source": self.source or "web",
            "kind": "web",
            "settings": dict(vars(self.pre.cfg), mirror=self.mirror, smooth=self.smooth,
                             degrade=self.degrade),
            "tracker": dict(tr.stats),
            "full_detection_frac": round(tr.stats["full_detections"] / max(tr.stats["frames"], 1), 4),
            "last_state": tr.state.value,
            "last_solution": None if sol is None else {
                "orientation_deg": sol.orientation * 90, "letters": sol.letters,
                "words": {x.word: x.status for x in sol.words}},
            "fps": self.fps.summary(),
            "stages_ms": self.timer.summary(),
            "overlay_rebuilds": self.ar.rebuilds - self.rebuilds0,
            "search_to_track_s": self.search_to_track,
            "state_changes": self.changes,
            "note": "web page: the FPS includes the browser <-> server round trip",
        }


# ====================================================================== server

class WebApp:
    def __init__(self, args):
        self.defaults = {
            "detect_width": getattr(args, "detect_width", 640),
            "denoise": getattr(args, "denoise", "bilateral"),
            "threshold": getattr(args, "threshold", "bgnorm"),
            "mirror": bool(getattr(args, "mirror", False)),
            "smooth": not getattr(args, "no_smooth", False),
            "free_path": bool(getattr(args, "free_path", False)),      # B2
        }
        words_file = getattr(args, "words", None)
        if not words_file and (ROOT / "data" / "examples" / "words.txt").is_file():
            words_file = ROOT / "data" / "examples" / "words.txt"
        self.words_text = Path(words_file).read_text(encoding="utf-8") if words_file else ""
        self.snap_dir = Path(getattr(args, "snapshot_dir", "snapshots"))
        self.results_dir = Path(getattr(args, "results_dir", "results"))
        self.verbose = bool(getattr(args, "verbose", False))
        self.sessions: dict[str, Session] = {}
        self.lock = threading.Lock()

    def session(self, sid: str) -> Session:
        with self.lock:
            now = time.time()
            for k in [k for k, s in self.sessions.items() if now - s.touched > SESSION_IDLE_S]:
                self.sessions.pop(k).close_video()
            if sid not in self.sessions:
                self.sessions[sid] = Session(self.defaults, self.words_text)
            return self.sessions[sid]

    def config(self) -> dict:
        return {"words": self.words_text, "filters": FILTERS, "thresholds": THRESHOLDS,
                "degrades": DEGRADES, "defaults": self.defaults, "session": uuid.uuid4().hex}


class Handler(BaseHTTPRequestHandler):
    server_version = "ARWordSearch/1.0"

    @property
    def app(self) -> WebApp:
        return self.server.app

    def log_message(self, fmt, *a):
        if self.app.verbose:
            super().log_message(fmt, *a)

    # ------------------------------------------------------------- replies
    def _send(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200):
        self._send(code, json.dumps(obj).encode("utf-8"), "application/json; charset=utf-8")

    def _error(self, code: int, msg: str):
        self._json({"error": msg}, code)

    def _body(self) -> bytes:
        n = int(self.headers.get("Content-Length") or 0)
        if n > MAX_BODY:
            raise ValueError(f"body too large ({n} bytes)")
        return self.rfile.read(n) if n else b""

    # ---------------------------------------------------------------- GET
    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            path = "/static/index.html"
        if path.startswith("/static/"):
            name = path[len("/static/"):]
            f = STATIC / name
            # only plain files directly inside web_static (no '..', no sub folders)
            if "/" in name or "\\" in name or name.startswith(".") or not f.is_file():
                return self._error(404, "not found")
            ctype = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                     ".css": "text/css; charset=utf-8"}.get(f.suffix, "application/octet-stream")
            return self._send(200, f.read_bytes(), ctype)
        if path == "/api/config":
            return self._json(self.app.config())
        self._error(404, "not found")

    # --------------------------------------------------------------- POST
    def do_POST(self):
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        sid = q.get("sid", "")
        if not sid or len(sid) > 64:
            return self._error(400, "missing sid")
        try:
            body = self._body()
        except ValueError as e:
            return self._error(413, str(e))
        sess = self.app.session(sid)
        try:
            with sess.lock:
                return self._route(url.path, q, body, sess)
        except Exception as e:                       # keep the server alive, tell the page
            import traceback
            traceback.print_exc()
            return self._error(500, f"{type(e).__name__}: {e}")

    def _route(self, path, q, body, sess: Session):
        if path == "/api/settings":
            try:
                s = json.loads(body or b"{}")
            except json.JSONDecodeError:
                return self._error(400, "bad JSON")
            return self._json(sess.apply(s))
        if path == "/api/action":
            sess.action(q.get("do", ""))
            return self._json({"ok": True})
        if path == "/api/report":
            rep = sess.report()
            self.app.results_dir.mkdir(parents=True, exist_ok=True)
            p = self.app.results_dir / f"perf_web_{time.strftime('%Y%m%d_%H%M%S')}.json"
            p.write_text(json.dumps(rep, indent=2))
            print(f"[web] report {p}")
            return self._json({"path": str(p), "report": rep})

        views = q.get("views") == "1"
        if path == "/api/video":
            try:
                return self._json(sess.open_video(body, q.get("name", "video.mp4")))
            except ValueError as e:
                return self._error(400, str(e))
        if path == "/api/video_next":
            t = q.get("t")
            frame = sess.next_video_frame(float(t) if t not in (None, "") else None)
            if frame is None:
                sess.close_video()
                return self._json({"end": True})
            res = sess.process(frame, views=views)
            res.update(end=False, index=sess.video_idx, total=sess.video_n,
                       video_fps=round(sess.video_fps, 2))
            return self._json(res)

        img = decode_image(body)
        if img is None:
            return self._error(400, "not an image")
        if path == "/api/snapshot":
            self.app.snap_dir.mkdir(parents=True, exist_ok=True)
            p = self.app.snap_dir / f"snap_{time.strftime('%Y%m%d_%H%M%S')}_{int(time.time() * 1000) % 1000:03d}.png"
            cv2.imwrite(str(p), img)                 # the raw frame, no overlay (like key 's')
            print(f"[web] snapshot {p}")
            return self._json({"path": str(p)})
        if path == "/api/frame":
            return self._json(sess.process(img, views=views))
        if path == "/api/image":
            if img.shape[1] > STILL_MAX_WIDTH:
                img = cv2.resize(img, (STILL_MAX_WIDTH, round(img.shape[0] * STILL_MAX_WIDTH / img.shape[1])),
                                 interpolation=cv2.INTER_AREA)
            return self._json(sess.process(img, views=views, still=True))
        return self._error(404, "unknown endpoint")


def make_server(args, host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    srv = ThreadingHTTPServer((host, port), Handler)
    srv.daemon_threads = True
    srv.app = WebApp(args)
    return srv


def serve(args) -> None:
    host, port = getattr(args, "host", "127.0.0.1"), getattr(args, "port", 8000)
    srv = make_server(args, host, port)
    shared_reader()                                  # load the templates before the first frame
    url = f"http://{'localhost' if host in ('127.0.0.1', '0.0.0.0') else host}:{srv.server_address[1]}"
    print(f"[web] AR Word Search on {url}   (Ctrl+C to stop)")
    if host not in ("127.0.0.1", "localhost"):
        print("[web] note: browsers allow the camera only on localhost or https")
    if not getattr(args, "no_browser", False):
        import webbrowser
        threading.Timer(0.5, webbrowser.open, (url,)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[web] stopped")
    finally:
        srv.server_close()


if __name__ == "__main__":
    import sys

    from .__main__ import parse_args
    serve(parse_args(sys.argv[1:]))
