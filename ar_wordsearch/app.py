"""Live loop: capture -> tracker (T1-T4) -> AR drawing (T5) -> show -> keys.

    python -m ar_wordsearch --source 0 --words words.txt
    python -m ar_wordsearch --source 0 --words words.txt --mirror --debug
    python -m ar_wordsearch --source demo.mp4 --words words.txt --record out.mp4

Keys
  q / ESC : quit (a performance report is saved in results/)
  SPACE/p : pause / resume (processing keeps running on the frozen frame)
  n       : next image (image-folder sources)
  s       : save a snapshot (the raw frame, no overlay) to snapshots/
  d       : debug mode on/off: info panel, stage times, tracked points, grid
            outline, binary image, "Warped grid" + "Letters read" windows
  f       : cycle the noise filter  (none/gaussian/median/bilateral)
  t       : cycle the threshold     (bgnorm/adaptive/otsu)
  m       : mirror on/off
  r       : read the letters again (new votes) and print the full report
  x       : reset (back to SEARCH, forget the paper)
  h       : HUD: full (pipeline, live checks, event log, words) -> compact -> off
  (debug) click a cell in the "Warped grid" window to show its 8 neighbours
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

from .ar import ARRenderer
from .hud import HUD
from .grid import build_grid, cell_polygons, draw_grid_overlay, draw_warped_debug
from .preprocess import Preprocessor, PreprocessConfig, to_gray
from .reader import LetterReader
from .search import load_words
from .solver import PuzzleSolver, draw_letters_warped, format_report
from .timing import FPSCounter, StageTimer
from .auto import auto_enhance
from .tracker import STATE_COLORS, PaperTracker, State
from .video_source import VideoSource

STATE_NAMES = {s.value for s in State}
FILTERS = ["none", "gaussian", "median", "bilateral"]
THRESHOLDS = ["bgnorm", "adaptive", "otsu"]
WINDOW = "AR Word Search"
WARP_WINDOW = "Warped grid"
LETTERS_WINDOW = "Letters read"


def draw_info_panel(img, lines, origin=(10, 10), font_scale=0.55, align="left"):
    """Semi-transparent black box with text lines, drawn in place.
    align="right": origin[0] is the distance from the right edge."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    line_h = int(26 * font_scale / 0.55)
    width = max(cv2.getTextSize(t, font, font_scale, 1)[0][0] for t, _ in lines) + 20
    height = line_h * len(lines) + 12
    x0, y0 = origin
    if align == "right":
        x0 = max(img.shape[1] - width - x0, 0)
    x1, y1 = min(x0 + width, img.shape[1]), min(y0 + height, img.shape[0])
    roi = img[y0:y1, x0:x1]
    cv2.addWeighted(roi, 0.35, np.zeros_like(roi), 0.65, 0, dst=roi)
    for i, (text, color) in enumerate(lines):
        cv2.putText(img, text, (x0 + 10, y0 + 6 + line_h * (i + 1) - 6),
                    font, font_scale, color, 1, cv2.LINE_AA)


def paste_inset(display, inset, width_frac=0.33, margin=10, side="right"):
    """Put a small view (e.g. the binary image) in a bottom corner."""
    h, w = display.shape[:2]
    iw = int(w * width_frac)
    ih = int(inset.shape[0] * iw / inset.shape[1])
    if inset.ndim == 2:
        inset = cv2.cvtColor(inset, cv2.COLOR_GRAY2BGR)
    inset = cv2.resize(inset, (iw, ih), interpolation=cv2.INTER_AREA)
    y0, x0 = h - ih - margin, (w - iw - margin) if side == "right" else 10
    display[y0:y0 + ih, x0:x0 + iw] = inset
    cv2.rectangle(display, (x0 - 1, y0 - 1), (x0 + iw, y0 + ih), (0, 200, 255), 1)


def draw_state(img, state: State):
    """The current state, big, at the top centre (required by T4)."""
    text = state.value
    font = cv2.FONT_HERSHEY_DUPLEX
    (tw, th), _ = cv2.getTextSize(text, font, 1.0, 2)
    x = (img.shape[1] - tw) // 2
    cv2.rectangle(img, (x - 14, 8), (x + tw + 14, 20 + th), (0, 0, 0), -1)
    cv2.putText(img, text, (x, 14 + th), font, 1.0, STATE_COLORS[state], 2, cv2.LINE_AA)


def draw_occluded(img, grid, occluded):
    """Cells hidden by a hand/pen: red, semi-transparent."""
    if grid is None or occluded is None or not occluded.any():
        return
    polys = cell_polygons(grid)
    layer = img.copy()
    for r, c in zip(*np.nonzero(occluded)):
        cv2.fillConvexPoly(layer, polys[r, c].astype(np.int32), (0, 0, 255))
    cv2.addWeighted(layer, 0.35, img, 0.65, 0, dst=img)


class Recorder:
    """--record: writes the displayed frames to a video file.

    The video must play at the speed of the live demo: for a camera the
    frame rate is the loop's real FPS, measured on the first `probe` frames
    (kept in memory and written afterwards); for a file it is the file's FPS.
    A writer that cannot be opened disables recording with a clear message
    instead of silently producing an empty file."""

    def __init__(self, path: str, fps_hint: float, live: bool, probe: int = 15):
        self.path, self.fps_hint, self.live, self.probe = str(path), fps_hint, live, probe
        self.writer, self.buffer, self.frames, self.fps = None, [], 0, 0.0
        self.failed = None                       # error message, if any

    def _open(self, size, loop_fps: float) -> bool:
        if self.live and loop_fps > 0:
            fps = loop_fps
        else:
            fps = self.fps_hint if self.fps_hint > 0 else 30.0
        self.fps = round(float(fps), 2)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.writer = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, size)
        if not self.writer.isOpened():
            self.failed = f"cannot write {self.path} (codec / path?) - recording disabled"
            print(f"[record] ERROR: {self.failed}")
            self.writer.release()
            p = Path(self.path)
            if p.is_file() and p.stat().st_size == 0:    # no empty file left behind
                p.unlink()
            self.writer, self.buffer = None, []
            return False
        return True

    def write(self, frame, loop_fps: float = 0.0) -> None:
        if self.failed:
            return
        if self.writer is None:
            if self.live and len(self.buffer) < self.probe:
                self.buffer.append(frame.copy())
                return
            if not self._open((frame.shape[1], frame.shape[0]), loop_fps):
                return
            for f in self.buffer:
                self.writer.write(f)
            self.frames += len(self.buffer)
            self.buffer = []
        self.writer.write(frame)
        self.frames += 1

    def close(self, loop_fps: float = 0.0) -> None:
        if self.writer is None and self.buffer and not self.failed:     # run shorter than the probe
            buf, self.buffer = self.buffer, []
            if self._open((buf[0].shape[1], buf[0].shape[0]), loop_fps):
                for f in buf:
                    self.writer.write(f)
                self.frames += len(buf)
        if self.writer is not None:
            self.writer.release()
            print(f"[record] {self.path}  ({self.frames} frames at {self.fps} fps)")


def run(args) -> dict:
    src = VideoSource(args.source, args.width, args.height, loop=args.loop,
                      backend=getattr(args, "backend", "auto"))
    pre = Preprocessor(PreprocessConfig(detect_width=args.detect_width,
                                        denoise=args.denoise, threshold=args.threshold))
    words, dups = load_words(args.words) if args.words else ([], [])
    if args.words:
        print(f"[words] {len(words)}: {words}" + (f"  (duplicates ignored: {dups})" if dups else ""))
    free_path = getattr(args, "free_path", False)
    tracker = PaperTracker(PuzzleSolver(LetterReader(), words, dups, free_path=free_path), pre)
    ar = ARRenderer(words, smoothing=not args.no_smooth, free_path=free_path)
    hud = HUD()
    writer = Recorder(args.record, src.fps, src.is_live) if args.record else None
    fps = FPSCounter()
    timer = StageTimer()
    snap_dir, out_dir = Path(args.snapshot_dir), Path(args.results_dir)

    paused, debug, mirror = False, args.debug, args.mirror
    t_start, found_at = time.perf_counter(), None
    changes, search_to_track = [], []          # state changes (t, frame, text); SEARCH->TRACK times
    frame, need_new = None, True
    selected = {"cell": None}
    warp_window_open = False
    last = {"grid": None}
    last_state, last_solution = None, None

    def on_warp_click(event, x, y, flags, param):
        g = last["grid"]
        if event == cv2.EVENT_LBUTTONDOWN and g is not None:
            r, c = y // g.cell_px, x // g.cell_px
            if 0 <= r < g.rows and 0 <= c < g.cols:
                selected["cell"] = (r, c)

    print(f"[source] {src}  live={src.is_live}  resolution={src.resolution or 'n/a'}")
    if src.is_live:
        w, h = src.resolution
        print(f"[camera] backend={src.backend}  fourcc={src.fourcc}  {w}x{h}  "
              f"measured capture {src.measured_fps:.1f} fps  (tried: {', '.join(src.camera_log)})")
        if src.measured_fps < 15:
            print("[camera] WARNING: the camera itself delivers < 15 fps; try --backend msmf / dshow, "
                  "more light (auto-exposure slows the camera down) or another camera")
    try:
        while True:
            # ---------------------------------------------------- 1. capture
            if need_new:
                with timer("capture"):
                    ok, new = src.read()
                if not ok:
                    if frame is None:
                        print("[source] no frames")
                    break
                frame = cv2.flip(new, 1) if mirror else new
                need_new = not src.is_still        # still images: same image until 'n'

            # ---------------------------------------------------- 2. T1-T4
            work = frame
            if src.is_live:                               # automatic filter + contrast
                with timer("auto"):
                    work = auto_enhance(frame)[0]
            out = tracker.update(work, timer)
            for e in out.events:
                t = time.perf_counter() - t_start
                print(f"[{tracker.stats['frames']:6d} {t:7.2f}s] {e}")
                hud.push(t, e)
                if " -> " in e and e.split(" -> ")[0] in STATE_NAMES:
                    changes.append((round(t, 3), tracker.stats["frames"], e))
                    if e.startswith("SEARCH -> LOCK"):
                        found_at = t
                    elif "-> TRACK" in e and found_at is not None:
                        search_to_track.append(round(t - found_at, 3))
                        print(f"[timing] grid found -> TRACK in {t - found_at:.2f} s")
                        found_at = None
            if out.solution is not None and out.solution is not last_solution and words:
                if args.verbose or last_solution is None:
                    print(format_report(out.solution))
                last_solution = out.solution

            # ---------------------------------------------------- 3. draw (T5)
            with timer("draw"):
                fps_val = fps.fps
                display = ar.render(frame, out, fps_val, status_bar=False)   # AR lines
                hud.draw(display, out, tracker, words, ar.colors, fps_val,
                         time.perf_counter() - t_start,
                         {"paused": paused, "mirror": mirror, "record": writer is not None,
                          "still_name": src.current_name if src.is_still else None},
                         show_log=not debug)
                if debug:
                    h, w = frame.shape[:2]
                    st = tracker.stats
                    lines = [
                        (f"FPS: {fps_val:5.1f}  (median)", (0, 255, 0) if fps_val >= 15 else (0, 0, 255)),
                        (f"Frame: {w}x{h}   filter {pre.cfg.denoise}  thr {pre.cfg.threshold}",
                         (255, 255, 255)),
                        (f"full detection: {st['full_detections']}/{st['frames']} frames "
                         f"({st['full_detections'] / max(st['frames'], 1):.0%})", (255, 255, 255)),
                    ]
                    if out.grid is not None:
                        lines.append((f"GRID {out.grid.rows}x{out.grid.cols}  reproj {out.reproj_error:.2f}px"
                                      f"  speed {out.speed:.1f}px", (0, 255, 0)))
                    if out.solution is not None and words:
                        sol = out.solution
                        lines.append((f"rot {sol.orientation * 90}  votes {tracker.n_votes}  "
                                      f"overlay rebuilds {ar.rebuilds}", (0, 255, 255)))
                    if out.occluded is not None and out.occluded.any():
                        lines.append((f"occluded cells: {int(out.occluded.sum())}", (0, 0, 255)))
                    for name, ms in timer.ema_ms.items():
                        lines.append((f"  {name:<11}{ms:6.2f} ms", (200, 200, 200)))
                    if paused:
                        lines.append(("PAUSED", (0, 200, 255)))
                    if src.is_still:
                        lines.append((f"{src.current_name}  [n]=next", (0, 200, 255)))
                    if out.grid is not None:
                        draw_occluded(display, out.grid, out.occluded)
                        draw_grid_overlay(display, out.grid, show_cells=True)
                    if out.points is not None:
                        for (x, y), inl in zip(out.points, out.inliers):
                            cv2.circle(display, (int(x), int(y)), 2, (0, 255, 0) if inl else (0, 0, 255), -1)
                    # right column (the HUD's event log is hidden in debug mode)
                    draw_info_panel(display, lines, origin=(10, 56 * display.shape[1] // 1280),
                                    align="right")
                    if hud.mode == "off":
                        draw_state(display, out.state)
                    data = pre(frame)                         # only for the debug inset
                    paste_inset(display, data["small_bin"], width_frac=0.22, margin=90, side="left")
                elif hud.mode == "off" and (paused or src.is_still):
                    draw_info_panel(display, [("PAUSED" if paused else f"{src.current_name}  [n]=next",
                                               (0, 200, 255))])
            if writer is not None:
                writer.write(display, fps.fps)

            # ---------------------------------------------------- 4. show + keys
            if not args.no_display:
                cv2.imshow(WINDOW, display)
                if debug and out.grid is not None:
                    g = build_grid(to_gray(frame), out.grid.corners, out.grid.rows, out.grid.cols)
                    last["grid"] = g
                    sel = selected["cell"]
                    if sel is None or sel[0] >= g.rows or sel[1] >= g.cols:
                        sel = selected["cell"] = (g.rows // 2, g.cols // 2)
                    cv2.imshow(WARP_WINDOW, draw_warped_debug(g, sel))
                    if out.solution is not None:
                        cv2.imshow(LETTERS_WINDOW, draw_letters_warped(g, out.solution))
                    if not warp_window_open:
                        cv2.setMouseCallback(WARP_WINDOW, on_warp_click)
                        warp_window_open = True
                elif warp_window_open and not debug:
                    for wnd in (WARP_WINDOW, LETTERS_WINDOW):
                        try:
                            cv2.destroyWindow(wnd)
                        except cv2.error:
                            pass
                    warp_window_open = False
                key = cv2.waitKey(1) & 0xFF
            else:
                key = 255
            fps.tick()
            last_state = out.state

            now = time.perf_counter() - t_start
            if key in (ord("q"), 27):
                break
            elif key in (ord(" "), ord("p")):
                paused = not paused
                hud.note(now, "pause" if paused else "resume")
                need_new = not paused and not src.is_still
                fps.reset_clock()
            elif key == ord("n") and free_path:           # B2: next alternative path
                alt = ar.next_alternative(out.solution)
                hud.note(now, f"path alternative {alt + 1}/{ar.n_alternatives(out.solution)}")
            elif (key == ord("]") or (key == ord("n") and not free_path)) and src.is_still:
                need_new = True                           # next image of a folder
            elif key == ord("s"):
                snap_dir.mkdir(parents=True, exist_ok=True)
                name = snap_dir / f"snap_{time.strftime('%Y%m%d_%H%M%S')}_{src.frame_index:05d}.png"
                cv2.imwrite(str(name), frame)          # raw frame, no overlay
                print(f"[snapshot] {name}")
                hud.note(now, f"snapshot {name.name}")
            elif key == ord("d"):
                debug = not debug
            elif key == ord("h"):
                print(f"[hud] {hud.cycle_mode()}")
            elif key == ord("f"):
                pre.cfg.denoise = FILTERS[(FILTERS.index(pre.cfg.denoise) + 1) % len(FILTERS)]
                hud.note(now, f"filter {pre.cfg.denoise}")
            elif key == ord("t"):
                pre.cfg.threshold = THRESHOLDS[(THRESHOLDS.index(pre.cfg.threshold) + 1) % len(THRESHOLDS)]
                hud.note(now, f"threshold {pre.cfg.threshold}")
            elif key == ord("m"):
                mirror = not mirror
                hud.note(now, f"mirror {'on' if mirror else 'off'}")
            elif key == ord("r"):
                tracker.force_read()
                last_solution = None
                hud.note(now, "read again")
            elif key == ord("x"):
                tracker.reset()
                ar.reset()
                hud.reset()
                last_solution = None
                hud.note(now, "reset -> SEARCH")
                print("[reset]")

            if paused:
                need_new = False
            if args.max_frames and tracker.stats["frames"] >= args.max_frames:
                break
    finally:
        src.release()
        if writer is not None:
            writer.close(fps.fps)
        if not args.no_display:
            cv2.destroyAllWindows()

    # ---------------------------------------------------- 5. performance report
    sol = tracker.solution
    report = {
        "source": args.source,
        "kind": src.kind,
        "settings": vars(pre.cfg),
        "tracker": dict(tracker.stats),
        "full_detection_frac": round(tracker.stats["full_detections"] / max(tracker.stats["frames"], 1), 4),
        "last_state": None if last_state is None else last_state.value,
        "last_solution": None if sol is None else {
            "orientation_deg": sol.orientation * 90, "letters": sol.letters,
            "words": {x.word: x.status for x in sol.words}},
        "fps": fps.summary(),
        "stages_ms": timer.summary(),
        "overlay_rebuilds": ar.rebuilds,
        "search_to_track_s": search_to_track,     # grid first found (SEARCH->LOCK) -> TRACK
        "state_changes": changes,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"perf_{time.strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report["fps"], indent=2))
    print(f"[report] {path}")
    return report
