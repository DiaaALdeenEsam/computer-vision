"""On-video HUD: every test case of the application stays visible on the frame.

The console log is invisible in a demo video, so the HUD puts the whole test
picture ON the video (and therefore into --record):

  top     PIPELINE  SEARCH - LOCK - READ - TRACK | LOST, the active stage
          filled in its colour, with its own progress (still frames, votes,
          lost countdown); flags on the right (FPS vs 15, REC, MIRROR, PAUSED)
  left    CHECKS    a fixed list of the robustness cases (grid, motion,
          sharpness, soft camera, occlusion, drift, paper, lost, lock check).
          ALL cases are always listed; a case lights up while it happens and
          stays lit for `hold` seconds after a one-frame event, so it can be
          seen in the video. Idle cases stay dim: the viewer sees what was
          NOT triggered too.
  right   EVENT LOG the last events with their time, newest on top
  bottom  WORDS     found (line colour), uncertain (dashed, '?'), not found
                    (struck out), with a legend of the three statuses

Look: flat dark bands, 1 px hairlines, square markers, no rounded chips.
Key 'h' cycles: full -> compact (pipeline + words) -> off (AR lines only).
"""

from __future__ import annotations

from collections import deque

import cv2
import numpy as np

from .tracker import STATE_COLORS, State, TrackOutput

FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_B = cv2.FONT_HERSHEY_DUPLEX

BG = np.array((14, 14, 14), np.float32)          # band colour (BGR)
HAIR = (78, 78, 78)                               # hairlines
TEXT = (236, 236, 236)
DIM = (120, 120, 120)
FAINT = (70, 70, 70)
OK = (90, 210, 90)
WARN = (0, 175, 255)
ALERT = (70, 70, 240)
USER = (230, 200, 140)
LEVEL_COLOR = {"ok": OK, "warn": WARN, "alert": ALERT, "idle": FAINT}

PIPELINE = [State.SEARCH, State.LOCK, State.READ, State.TRACK]
MODES = ("full", "compact", "off")

# the robustness cases, always listed (key, label)
CHECKS = [("grid", "GRID"), ("motion", "MOTION"), ("sharp", "SHARPNESS"),
          ("soft", "SOFT CAMERA"), ("occl", "OCCLUSION"), ("drift", "DRIFT"),
          ("paper", "PAPER"), ("lost", "LOST / BACK"), ("lock", "LOCK CHECK")]


# ------------------------------------------------------------------ drawing
def _shade(img, x0, y0, x1, y1, alpha=0.78):
    h, w = img.shape[:2]
    x0, y0, x1, y1 = max(int(x0), 0), max(int(y0), 0), min(int(x1), w), min(int(y1), h)
    if x1 <= x0 or y1 <= y0:
        return
    roi = img[y0:y1, x0:x1]
    roi[:] = (roi.astype(np.float32) * (1 - alpha) + BG * alpha).astype(np.uint8)


def _text(img, s, x, y, scale, color, thick=1, font=FONT):
    cv2.putText(img, s, (int(x), int(y)), font, scale, color, thick, cv2.LINE_AA)


def _tw(s, scale, thick=1, font=FONT) -> int:
    return cv2.getTextSize(s, font, scale, thick)[0][0]


def _fit(s, width, scale, font=FONT) -> str:
    """Cut a text to `width` px (Hershey fonts have no ellipsis glyph)."""
    if _tw(s, scale, font=font) <= width:
        return s
    while s and _tw(s + "..", scale, font=font) > width:
        s = s[:-1]
    return s + ".."


def _ink_on(color) -> tuple:
    """Black or white text on a filled block, whichever reads better."""
    b, g, r = color
    return (12, 12, 12) if 0.114 * b + 0.587 * g + 0.299 * r > 110 else (245, 245, 245)


def _mix(c1, c2, t):
    return tuple(int(a * (1 - t) + b * t) for a, b in zip(c1, c2))


def _ticks(img, x, y, w, h, done, total, color):
    """Segmented progress: `total` cells, `done` filled."""
    total = max(int(total), 1)
    if total > 10:                                   # long countdowns: one continuous bar
        cv2.rectangle(img, (x, y), (x + w, y + h), FAINT, 1)
        cv2.rectangle(img, (x, y), (x + int(w * min(done / total, 1.0)), y + h), color, -1)
        return
    gap = 2
    seg = (w - gap * (total - 1)) / total
    for i in range(total):
        a = int(x + i * (seg + gap))
        b = int(x + i * (seg + gap) + seg)
        if i < done:
            cv2.rectangle(img, (a, y), (b, y + h), color, -1)
        else:
            cv2.rectangle(img, (a, y), (b, y + h), FAINT, 1)


# ------------------------------------------------------------------ events
def classify(event: str):
    """Event text -> (log colour, latched check or None).
    A latched check is (key, level, detail)."""
    e = event
    if " -> " in e and e.split(" -> ")[0] in {s.value for s in State}:
        new = e.split(" -> ")[1].split(" ")[0]
        color = STATE_COLORS.get(State(new), TEXT) if new in {s.value for s in State} else TEXT
        if "tracking failed" in e:
            return color, ("lost", "alert", "tracking failed")
        if "not found in time" in e:
            return color, ("lost", "alert", "gave up -> SEARCH")
        if "same paper" in e:
            return color, ("paper", "ok", "same paper, results kept")
        if "different paper" in e:
            return color, ("paper", "alert", "different paper -> read")
        if "paper replaced" in e:
            return color, ("paper", "alert", "replaced -> read again")
        if "does not look like a grid" in e:
            return color, ("lock", "alert", "false grid rejected")
        if "found again" in e:
            return color, ("lost", "ok", "found again")
        return color, None
    if e.startswith("blurred frame"):
        return WARN, ("sharp", "alert", "blurred frame, not read")
    if e.startswith("image too blurred"):
        return ALERT, ("sharp", "alert", "too blurred: closer / light")
    if e.startswith("soft camera"):
        return WARN, ("soft", "warn", "soft image accepted")
    if e.startswith("drift corrected"):
        return DIM, ("drift", "ok", e.replace("drift ", ""))
    if e.startswith("pose corrected"):
        return WARN, ("drift", "warn", "flow slipped, re-snapped")
    if e.startswith("re-detected"):
        return WARN, ("lost", "warn", "weak flow, re-detected")
    if e.startswith("only "):
        return WARN, ("lost", "warn", "weak: " + e)
    if e.startswith("lock not confirmed"):
        return WARN, ("lock", "warn", "not confirmed, wait")
    if e.startswith("tracked pose was off"):
        return WARN, ("lock", "warn", "pose off, use detection")
    if e.startswith("letters changed"):
        return OK, None
    return TEXT, None


class HUD:
    def __init__(self, hold: float = 2.0, log_size: int = 7, mode: str = "full"):
        self.hold = hold
        self.log = deque(maxlen=log_size)       # (t, text, colour)
        self.latch = {}                         # key -> (t, level, detail)
        self.mode = mode
        self.last_blur = None                   # (t, value) last measured edge blur

    # ---------------------------------------------------------------- input
    def cycle_mode(self) -> str:
        self.mode = MODES[(MODES.index(self.mode) + 1) % len(MODES)]
        return self.mode

    def push(self, t: float, event: str):
        color, latch = classify(event)
        self.log.appendleft((t, event, color))
        if latch is not None:
            key, level, detail = latch
            self.latch[key] = (t, level, detail)

    def note(self, t: float, text: str):
        """A user action (key) in the log."""
        self.log.appendleft((t, "[key] " + text, USER))

    def reset(self):
        self.latch.clear()
        self.last_blur = None

    # ---------------------------------------------------------------- checks
    def _latched(self, key, now):
        v = self.latch.get(key)
        if v is not None and now - v[0] <= self.hold:
            return v[1], v[2]
        return None

    def checks(self, out: TrackOutput, tracker, now: float) -> list[tuple[str, str, str]]:
        """(label, level, detail) for every case, active or not."""
        cfg = tracker.cfg
        st = out.state
        rows = []
        g = out.grid
        cell = None
        if g is not None:
            cell = float(np.linalg.norm(g.corners[1] - g.corners[0]) / max(g.cols, 1))
        if out.blur is not None:
            self.last_blur = (now, out.blur)

        for key, label in CHECKS:
            lat = self._latched(key, now)
            level, detail = "idle", "-"
            if key == "grid":
                if g is not None and st != State.LOST:
                    level, detail = "ok", f"{g.rows}x{g.cols}  cell {cell:.0f}px"
                elif st == State.LOST:
                    level, detail = "alert", "paper not visible"
                else:
                    detail = "searching frame"
            elif key == "motion":
                if g is not None and st != State.LOST:
                    still = max(cfg.still_speed, cfg.still_cells * cell)
                    if out.speed > cfg.fast_cells * cell:
                        level, detail = "alert", f"fast {out.speed:.0f} px/f (aliasing risk)"
                    elif out.speed > still:
                        level, detail = "warn", f"moving {out.speed:.1f} px/f"
                    else:
                        level, detail = "ok", f"still {out.speed:.1f} px/f"
            elif key == "sharp":
                if lat is not None:
                    level, detail = lat
                elif self.last_blur is not None and now - self.last_blur[0] <= self.hold:
                    b = self.last_blur[1]
                    ok = b <= tracker.read_limit
                    level = "ok" if ok else "warn"
                    detail = f"blur {b:.2f} {'<=' if ok else '>'} {tracker.read_limit:.2f}"
                else:
                    detail = "measured in READ"
            elif key == "soft":
                if tracker.read_limit > cfg.read_max_blur + 1e-6:
                    level, detail = "warn", f"limit {cfg.read_max_blur:.2f} -> {tracker.read_limit:.2f}"
                elif lat is not None:
                    level, detail = lat
                else:
                    detail = "normal camera"
            elif key == "occl":
                if out.occluded is not None and out.occluded.any():
                    n, total = int(out.occluded.sum()), out.occluded.size
                    level, detail = "warn", f"{n}/{total} cells covered"
                elif st == State.TRACK:
                    level, detail = "ok", "grid clear"
            elif key == "lost":
                if st == State.LOST:
                    level = "alert"
                    detail = f"retry {tracker.lost_for}/{cfg.lost_timeout}"
                elif lat is not None:
                    level, detail = lat
            elif lat is not None:
                level, detail = lat
            rows.append((label, level, detail))
        return rows

    # ---------------------------------------------------------------- draw
    def draw(self, img, out: TrackOutput, tracker, words, colors, fps: float, now: float,
             flags: dict | None = None, show_log: bool = True) -> None:
        if self.mode == "off":
            return
        h, w = img.shape[:2]
        s = float(np.clip(w / 1280.0, 0.55, 1.6))
        flags = flags or {}
        top = self._draw_pipeline(img, out, tracker, words, fps, s, flags)
        bottom = self._draw_words(img, out, words, colors, s)
        if self.mode == "full":
            self._draw_checks(img, out, tracker, now, s, top)
            if show_log:
                self._draw_log(img, now, s, top, bottom)

    def _draw_pipeline(self, img, out, tracker, words, fps, s, flags) -> int:
        h, w = img.shape[:2]
        H = int(46 * s)
        _shade(img, 0, 0, w, H)
        cv2.line(img, (0, H), (w, H), HAIR, 1)
        cfg, st = tracker.cfg, out.state
        fs = 0.58 * s
        pad = int(10 * s)
        x = int(14 * s)
        yb = int(H * 0.62)
        idx = PIPELINE.index(st) if st in PIPELINE else -1
        node_box = None
        for i, node in enumerate(PIPELINE + [State.LOST]):
            if node == State.LOST:                           # branch, apart from the chain
                x += int(10 * s)
                cv2.line(img, (x, int(9 * s)), (x, H - int(9 * s)), HAIR, 1)
                x += int(14 * s)
            tw = _tw(node.value, fs, 1, FONT_B)
            x0, x1 = x, x + tw + 2 * pad
            y0, y1 = int(9 * s), H - int(13 * s)
            if node == st:
                col = STATE_COLORS[node]
                cv2.rectangle(img, (x0, y0), (x1, y1), col, -1)
                _text(img, node.value, x0 + pad, yb, fs, _ink_on(col), 1, FONT_B)
                node_box = (x0, x1)
            elif node != State.LOST and i < idx:
                cv2.rectangle(img, (x0, y0), (x1, y1), DIM, 1)
                _text(img, node.value, x0 + pad, yb, fs, TEXT, 1, FONT_B)
            else:
                cv2.rectangle(img, (x0, y0), (x1, y1), FAINT, 1)
                _text(img, node.value, x0 + pad, yb, fs, DIM, 1, FONT_B)
            x = x1
            if node in PIPELINE[:-1]:                        # connector to the next stage
                gap = int(16 * s)
                cv2.line(img, (x, (y0 + y1) // 2), (x + gap, (y0 + y1) // 2),
                         TEXT if i < idx else FAINT, 1, cv2.LINE_AA)
                x += gap

        # progress of the active stage (under its block) + a sentence
        prog, note = None, ""
        if st == State.SEARCH:
            note = "looking for the grid frame"
        elif st == State.LOCK:
            prog = (min(tracker.still, cfg.lock_frames), cfg.lock_frames)
            note = f"hold still {prog[0]}/{prog[1]}"
        elif st == State.READ:
            prog = (min(tracker.n_votes, cfg.read_votes), cfg.read_votes)
            note = f"reading, votes {prog[0]}/{prog[1]}"
        elif st == State.TRACK:
            sol = tracker.solution
            nf = sol.n_found if sol is not None else 0
            note = f"tracking, {nf}/{len(words)} words" if words else "tracking"
        elif st == State.LOST:
            prog = (min(tracker.lost_for, cfg.lost_timeout), cfg.lost_timeout)
            note = f"lost, retry {prog[0]}/{prog[1]}"
        if prog is not None and node_box is not None:
            _ticks(img, node_box[0], H - int(9 * s), node_box[1] - node_box[0], max(int(4 * s), 2),
                   prog[0], prog[1], STATE_COLORS[st])

        # right: flags + FPS
        xr = w - int(14 * s)
        fps_txt = f"{fps:4.1f} FPS"
        fcol = OK if fps >= 15 else ALERT
        xr -= _tw(fps_txt, 0.62 * s, 1, FONT_B)
        _text(img, fps_txt, xr, yb, 0.62 * s, fcol, 1, FONT_B)
        mn = "min 15"
        _text(img, mn, xr, H - int(4 * s), 0.34 * s, DIM)
        items = []
        if flags.get("paused"):
            items.append(("PAUSED", WARN))
        if flags.get("mirror"):
            items.append(("MIRROR", TEXT))
        if flags.get("record"):
            items.append(("REC", ALERT))
        if flags.get("still_name"):
            items.append((flags["still_name"] + " [n]", DIM))
        sf = 0.48 * s
        for txt, col in items:
            tw = _tw(txt, sf)
            xr -= tw + int(22 * s)
            if txt == "REC":
                cv2.circle(img, (xr - int(8 * s), yb - int(5 * s)), max(int(5 * s), 3), ALERT, -1, cv2.LINE_AA)
            elif txt in ("PAUSED", "MIRROR"):
                cv2.rectangle(img, (xr - int(6 * s), int(12 * s)), (xr + tw + int(6 * s), H - int(13 * s)),
                              col, 1)
            _text(img, txt, xr, yb, sf, col)

        # sentence between the chain and the flags
        xs = x + int(18 * s)
        room = xr - int(20 * s) - xs
        if room > 60 and note:
            _text(img, _fit(note, room, 0.5 * s), xs, yb, 0.5 * s, TEXT)
        return H

    def _draw_checks(self, img, out, tracker, now, s, top):
        rows = self.checks(out, tracker, now)
        W = int(292 * s)
        rh = int(23 * s)
        x0, y0 = int(10 * s), top + int(10 * s)
        y1 = y0 + int(26 * s) + rh * len(rows) + int(6 * s)
        if y1 > img.shape[0] - 10:
            return
        _shade(img, x0, y0, x0 + W, y1)
        cv2.rectangle(img, (x0, y0), (x0 + W, y1), HAIR, 1)
        active = sum(lv != "idle" for _, lv, _ in rows)
        _text(img, "LIVE CHECKS", x0 + int(10 * s), y0 + int(17 * s), 0.42 * s, DIM)
        cnt = f"{active}/{len(rows)} active"
        _text(img, cnt, x0 + W - int(10 * s) - _tw(cnt, 0.38 * s), y0 + int(17 * s), 0.38 * s, DIM)
        cv2.line(img, (x0, y0 + int(24 * s)), (x0 + W, y0 + int(24 * s)), HAIR, 1)
        lab_w = int(104 * s)
        for i, (label, level, detail) in enumerate(rows):
            y = y0 + int(26 * s) + i * rh
            col = LEVEL_COLOR[level]
            m = max(int(9 * s), 5)
            mx, my = x0 + int(10 * s), y + (rh - m) // 2
            if level == "idle":
                cv2.rectangle(img, (mx, my), (mx + m, my + m), FAINT, 1)
            else:
                cv2.rectangle(img, (mx, my), (mx + m, my + m), col, -1)
                cv2.line(img, (x0 + 1, y + 3), (x0 + 1, y + rh - 3), col, max(int(3 * s), 2))
            ty = y + rh // 2 + int(5 * s)
            _text(img, label, mx + m + int(9 * s), ty, 0.42 * s, TEXT if level != "idle" else DIM)
            dx = mx + m + int(9 * s) + lab_w
            _text(img, _fit(detail, x0 + W - int(8 * s) - dx, 0.42 * s), dx, ty, 0.42 * s,
                  col if level != "idle" else FAINT)

    def _draw_log(self, img, now, s, top, bottom):
        if not self.log:
            return
        h, w = img.shape[:2]
        W = int(390 * s)
        rh = int(21 * s)
        x1 = w - int(10 * s)
        x0 = x1 - W
        y0 = top + int(10 * s)
        n = len(self.log)
        y1 = y0 + int(26 * s) + rh * n + int(6 * s)
        if y1 > bottom - 10 or x0 < int(320 * s):
            return
        _shade(img, x0, y0, x1, y1)
        cv2.rectangle(img, (x0, y0), (x1, y1), HAIR, 1)
        _text(img, "EVENT LOG", x0 + int(10 * s), y0 + int(17 * s), 0.42 * s, DIM)
        cv2.line(img, (x0, y0 + int(24 * s)), (x1, y0 + int(24 * s)), HAIR, 1)
        tcol = int(62 * s)
        for i, (t, text, col) in enumerate(self.log):
            y = y0 + int(26 * s) + i * rh + rh // 2 + int(5 * s)
            fade = min(i / max(len(self.log), 1) * 0.8 + (0.25 if now - t > 4 else 0), 0.85)
            _text(img, f"{t:6.1f}s", x0 + int(8 * s), y, 0.38 * s, _mix(DIM, FAINT, fade))
            _text(img, _fit(text, W - tcol - int(16 * s), 0.42 * s), x0 + int(8 * s) + tcol, y,
                  0.42 * s, _mix(col, FAINT, fade))

    def _draw_words(self, img, out, words, colors, s) -> int:
        h, w = img.shape[:2]
        fs = 0.56 * s
        rh = int(30 * s)
        label_w = int(118 * s)
        legend_w = int(150 * s)
        x_start, x_end = int(14 * s) + label_w, w - int(14 * s) - legend_w
        results = None if out.solution is None else {r.word: r for r in out.solution.words}

        # lay the words out first (to know how many rows the band needs)
        items, x, row = [], x_start, 0
        for wd in words:
            r = None if results is None else results.get(wd)
            status = "pending" if r is None else r.status
            text = wd + ("?" if status == "uncertain" else "")
            iw = int(14 * s) + _tw(text, fs, 1, FONT_B) + int(20 * s)
            if x + iw > x_end and x > x_start:
                x, row = x_start, row + 1
            items.append((x, row, wd, text, status))
            x += iw
        nrows = max(row + 1, 2) if words else 1
        H = int(16 * s) + rh * nrows
        y0 = h - H
        _shade(img, 0, y0, w, h)
        cv2.line(img, (0, y0), (w, y0), HAIR, 1)

        if not words:
            _text(img, "no word list  (--words words.txt)", int(14 * s), y0 + int(28 * s), 0.55 * s, DIM)
            return y0
        nf = 0 if results is None else sum(results[wd].found for wd in words if wd in results)
        _text(img, "WORDS", int(14 * s), y0 + int(22 * s), 0.42 * s, DIM)
        big = f"{nf}/{len(words)}" if results is not None else f"--/{len(words)}"
        _text(img, big, int(14 * s), y0 + int(54 * s), 0.95 * s, TEXT, 2, FONT_B)
        cv2.line(img, (x_start - int(14 * s), y0 + int(8 * s)), (x_start - int(14 * s), h - int(8 * s)), HAIR, 1)

        for x, row, wd, text, status in items:
            y = y0 + int(8 * s) + row * rh
            cy = y + rh // 2
            m = max(int(10 * s), 6)
            tx = x + m + int(8 * s)
            ty = cy + int(6 * s)
            col = colors.get(wd, TEXT)
            tw = _tw(text, fs, 1, FONT_B)
            if status == "found":
                cv2.rectangle(img, (x, cy - m // 2), (x + m, cy + m // 2), col, -1)
                _text(img, text, tx, ty, fs, TEXT, 1, FONT_B)
                cv2.line(img, (tx, ty + int(5 * s)), (tx + tw, ty + int(5 * s)), col, max(int(3 * s), 2))
            elif status == "uncertain":
                cv2.rectangle(img, (x, cy - m // 2), (x + m, cy + m // 2), col, 1)
                _text(img, text, tx, ty, fs, WARN, 1, FONT_B)
                d = max(int(6 * s), 3)
                for a in range(tx, tx + tw, 2 * d):
                    cv2.line(img, (a, ty + int(5 * s)), (min(a + d, tx + tw), ty + int(5 * s)), col,
                             max(int(3 * s), 2))
            elif status == "not_found":
                cv2.line(img, (x, cy - m // 2), (x + m, cy + m // 2), ALERT, max(int(2 * s), 1), cv2.LINE_AA)
                cv2.line(img, (x, cy + m // 2), (x + m, cy - m // 2), ALERT, max(int(2 * s), 1), cv2.LINE_AA)
                _text(img, text, tx, ty, fs, DIM, 1, FONT_B)
                cv2.line(img, (tx - 2, cy + int(1 * s)), (tx + tw + 2, cy + int(1 * s)), ALERT, 1, cv2.LINE_AA)
            else:                                            # not read yet
                cv2.rectangle(img, (x, cy - m // 2), (x + m, cy + m // 2), FAINT, 1)
                _text(img, text, tx, ty, fs, DIM, 1, FONT_B)

        # legend of the three statuses
        lx = w - int(14 * s) - legend_w + int(14 * s)
        cv2.line(img, (lx - int(14 * s), y0 + int(8 * s)), (lx - int(14 * s), h - int(8 * s)), HAIR, 1)
        m = max(int(8 * s), 5)
        for i, (name, kind) in enumerate([("found", "f"), ("uncertain ?", "u"), ("not found", "n")]):
            cy = y0 + int(18 * s) + i * int(17 * s)
            if kind == "f":
                cv2.rectangle(img, (lx, cy - m // 2), (lx + m, cy + m // 2), TEXT, -1)
            elif kind == "u":
                cv2.rectangle(img, (lx, cy - m // 2), (lx + m, cy + m // 2), WARN, 1)
            else:
                cv2.line(img, (lx, cy - m // 2), (lx + m, cy + m // 2), ALERT, 1, cv2.LINE_AA)
                cv2.line(img, (lx, cy + m // 2), (lx + m, cy - m // 2), ALERT, 1, cv2.LINE_AA)
            _text(img, name, lx + m + int(8 * s), cy + int(4 * s), 0.38 * s, DIM)
        return y0
