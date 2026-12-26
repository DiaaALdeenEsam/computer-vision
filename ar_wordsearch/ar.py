"""T5: AR projection - lines drawn ON the paper in the live video.

1. Overlay layer (built only when the results change)
   A canvas with the size of the warped grid (cols x rows cells of `ar_cell`
   px, ORIGINAL cell order = the tracker's corner order). For every found
   word: a thick semi-transparent line through the cell centres, first
   letter -> last letter, round ends, its own colour. "Uncertain" words
   (tolerant search) are dashed. Stored as colour + alpha.

2. Projection (every frame)
   H_canvas->frame = getPerspectiveTransform(canvas corners -> grid corners),
   i.e. the INVERSE of the T2 homography (same thing, at the canvas scale).
   Only the bounding box of the grid in the frame is warped (fast), then
   blended: frame = frame*(1-a) + colour*a. The lines follow the paper at
   any rotation and tilt because they are drawn in the paper's own plane.

3. Pose smoothing
   The 4 corners go through a One-Euro filter: strong smoothing when the
   paper is still (removes jitter), little smoothing when it moves (no lag).
   The filter is reset when the pose jumps (re-detection, new paper).
   min_cutoff=0.3 Hz, beta=1.0 were chosen by the T5 experiment: jitter on a
   still paper 0.075 -> 0.010 px/frame, error while moving 0.33 -> 0.38 px
   (beta=0.03 lagged by 2.4 px).

4. Occlusion
   Where the tracker found the hand (cells by NCC, refined to pixels around
   them) the alpha is 0 with a soft edge, so the lines stop at the hand
   instead of being drawn on it.

5. Status bar (on the frame itself)
   FOUND n/m + one chip per word in its line colour, NOT FOUND chips in grey
   with a red border, current state and FPS.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from .tracker import STATE_COLORS, State, TrackOutput

# BGR, distinct and readable (same colours for lines and chips)
PALETTE = [(60, 76, 231), (219, 152, 52), (96, 174, 39), (18, 156, 243), (182, 89, 155),
           (156, 160, 22), (133, 61, 233), (34, 126, 230), (80, 127, 0), (171, 71, 0),
           (0, 84, 211), (122, 160, 22)]
NOT_FOUND_BG = (120, 120, 120)
NOT_FOUND_BORDER = (60, 60, 230)


# ============================================================ One-Euro filter
class OneEuroFilter:
    """Adaptive low-pass filter (Casiez et al., 2012).

    cutoff = min_cutoff + beta * |speed|. Slow signal -> low cutoff -> strong
    smoothing (no jitter). Fast signal -> high cutoff -> follows quickly
    (no lag). Works on any numpy array (here the 4x2 corners)."""

    def __init__(self, freq=30.0, min_cutoff=1.0, beta=0.03, d_cutoff=1.0):
        self.freq, self.min_cutoff, self.beta, self.d_cutoff = freq, min_cutoff, beta, d_cutoff
        self.x = self.dx = None

    @staticmethod
    def _alpha(cutoff, freq):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau * freq)

    def reset(self):
        self.x = self.dx = None

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, np.float64)
        if self.x is None:
            self.x, self.dx = x.copy(), np.zeros_like(x)
            return x.astype(np.float32)
        dx = (x - self.x) * self.freq
        a_d = self._alpha(self.d_cutoff, self.freq)
        self.dx = a_d * dx + (1 - a_d) * self.dx
        cutoff = self.min_cutoff + self.beta * np.abs(self.dx)
        a = self._alpha(cutoff, self.freq)
        self.x = a * x + (1 - a) * self.x
        return self.x.astype(np.float32)


# ============================================================== overlay layer
def _round_line(color_img, alpha_img, p1, p2, color, thick, alpha):
    p1 = (int(round(p1[0] * 16)), int(round(p1[1] * 16)))   # sub-pixel (shift=4)
    p2 = (int(round(p2[0] * 16)), int(round(p2[1] * 16)))
    cv2.line(color_img, p1, p2, color, thick, cv2.LINE_AA, shift=4)
    cv2.line(alpha_img, p1, p2, alpha, thick, cv2.LINE_AA, shift=4)
    r = max(16, (thick // 2) * 16)                           # radius, sub-pixel units
    for p in (p1, p2):                                       # round ends
        cv2.circle(color_img, p, r, color, -1, cv2.LINE_AA, shift=4)
        cv2.circle(alpha_img, p, r, alpha, -1, cv2.LINE_AA, shift=4)


MARK = (45, 45, 45)                      # dark: visible on white paper AND on the colour line


def _is_straight(cells) -> bool:
    steps = {(b[0] - a[0], b[1] - a[1]) for a, b in zip(cells, cells[1:])}
    return len(steps) <= 1


def _draw_path(color_img, alpha_img, cells, ar_cell, col, thick, alpha):
    """B2: polyline through the cell centres (round joints and ends), then a
    "1" disc on the first letter and an arrow head on the last one, so the
    reading direction is clear even where the path turns."""
    pts = [((c + 0.5) * ar_cell, (r + 0.5) * ar_cell) for r, c in cells]
    for p0, p1 in zip(pts, pts[1:]):
        _round_line(color_img, alpha_img, p0, p1, col, thick, alpha)
    a_mark = 235
    # start: disc with the number 1
    s = tuple(int(round(v * 16)) for v in pts[0])
    rad = max(16, int(ar_cell * 0.30 * 16))
    cv2.circle(color_img, s, rad, MARK, -1, cv2.LINE_AA, shift=4)
    cv2.circle(alpha_img, s, rad, a_mark, -1, cv2.LINE_AA, shift=4)
    (tw, th), _ = cv2.getTextSize("1", cv2.FONT_HERSHEY_SIMPLEX, ar_cell / 60.0, 1)
    org = (int(pts[0][0] - tw / 2), int(pts[0][1] + th / 2))
    cv2.putText(color_img, "1", org, cv2.FONT_HERSHEY_SIMPLEX, ar_cell / 60.0,
                (255, 255, 255), 1, cv2.LINE_AA)
    # end: arrow head pointing along the last segment
    (x0, y0), (x1, y1) = pts[-2], pts[-1]
    ang = math.atan2(y1 - y0, x1 - x0)
    L = ar_cell * 0.36
    tip = (x1 + math.cos(ang) * L * 0.2, y1 + math.sin(ang) * L * 0.2)
    left = (tip[0] - math.cos(ang - 0.5) * L, tip[1] - math.sin(ang - 0.5) * L)
    right = (tip[0] - math.cos(ang + 0.5) * L, tip[1] - math.sin(ang + 0.5) * L)
    tri = np.array([[round(v * 16) for v in q] for q in (tip, left, right)], np.int32)
    cv2.fillConvexPoly(color_img, tri, MARK, cv2.LINE_AA, shift=4)
    cv2.fillConvexPoly(alpha_img, tri, a_mark, cv2.LINE_AA, shift=4)


def build_overlay(rows: int, cols: int, words, colors: dict, ar_cell: int = 40,
                  alpha: float = 0.5, free_path: bool = False,
                  alt: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Colour (H x W x 3 uint8) and alpha (H x W float32 0..1) of all lines,
    in the warped-grid canvas (ORIGINAL cell order).

    free_path (B2): a word may have several paths; ONE is drawn per word
    (index `alt`, wrapping), as a polyline with start / end markers. Without
    it every occurrence is drawn as a straight line (classic puzzle)."""
    W, H = cols * ar_cell, rows * ar_cell
    color = np.zeros((H, W, 3), np.uint8)
    a8 = np.zeros((H, W), np.uint8)
    thick = int(ar_cell * 0.62)
    for wr in words:
        if not wr.found:
            continue
        col = colors[wr.word]
        matches = [wr.matches[alt % len(wr.matches)]] if free_path else wr.matches
        for m in matches:
            if free_path and len(m.cells) > 1:
                _draw_path(color, a8, m.cells, ar_cell, col, thick, int(255 * alpha))
                continue
            (r0, c0), (r1, c1) = m.cells[0], m.cells[-1]
            p0 = ((c0 + 0.5) * ar_cell, (r0 + 0.5) * ar_cell)
            p1 = ((c1 + 0.5) * ar_cell, (r1 + 0.5) * ar_cell)
            if m.exact:
                _round_line(color, a8, p0, p1, col, thick, int(255 * alpha))
            else:                                            # uncertain: dashed
                # dash and gap in pixels; the round ends add `t/2` on both
                # sides of every dash, so the gap must be wider than `t`
                t = int(thick * 0.8)
                length = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
                ux, uy = ((p1[0] - p0[0]) / length, (p1[1] - p0[1]) / length) if length else (0, 0)
                dash, gap = 0.35 * ar_cell, 0.35 * ar_cell + t
                pos = 0.0
                while pos <= length + 1e-6:
                    end = min(pos + dash, length)
                    _round_line(color, a8, (p0[0] + ux * pos, p0[1] + uy * pos),
                                (p0[0] + ux * end, p0[1] + uy * end), col, t, int(255 * alpha * 0.85))
                    pos += dash + gap
    return color, a8.astype(np.float32) / 255.0


def occlusion_alpha(occluded: np.ndarray | None, ar_cell: int,
                    pixels: np.ndarray | None = None) -> np.ndarray | None:
    """1 where lines may be drawn, 0 on the hand, soft edge in between.
    Uses the pixel mask of the tracker if there is one (follows the outline
    of the fingers), else whole occluded cells."""
    if occluded is None or not occluded.any():
        return None
    rows, cols = occluded.shape
    size = (cols * ar_cell, rows * ar_cell)
    if pixels is not None:
        m = 1.0 - cv2.resize(pixels, size, interpolation=cv2.INTER_LINEAR)
        k = (ar_cell // 6) | 1
    else:
        m = cv2.resize((~occluded).astype(np.float32), size, interpolation=cv2.INTER_NEAREST)
        k = (ar_cell // 3) | 1
    return cv2.GaussianBlur(np.clip(m, 0, 1), (k, k), 0)


def project_overlay(frame: np.ndarray, color: np.ndarray, alpha: np.ndarray,
                    corners: np.ndarray) -> None:
    """Warp the canvas onto the paper (inverse homography) and blend, in place.
    Only the grid's bounding box is warped (much cheaper than the full frame)."""
    H, W = alpha.shape
    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    fh, fw = frame.shape[:2]
    x0, y0 = np.floor(corners.min(axis=0)).astype(int)
    x1, y1 = np.ceil(corners.max(axis=0)).astype(int)
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, fw), min(y1, fh)
    if x1 <= x0 or y1 <= y0:
        return
    Hm = cv2.getPerspectiveTransform(src, np.float32(corners) - np.float32([x0, y0]))
    size = (x1 - x0, y1 - y0)
    col_w = cv2.warpPerspective(color, Hm, size, flags=cv2.INTER_LINEAR)
    a_w = cv2.warpPerspective(alpha, Hm, size, flags=cv2.INTER_LINEAR)[..., None]
    roi = frame[y0:y1, x0:x1]
    roi[:] = (roi * (1 - a_w) + col_w * a_w).astype(np.uint8)


def reprojection_error(corners_drawn: np.ndarray, corners_true: np.ndarray) -> float:
    """Mean distance (px) between where the canvas corners are drawn and
    where the grid corners really are (T5 accuracy measure)."""
    return float(np.linalg.norm(np.float32(corners_drawn) - np.float32(corners_true), axis=1).mean())


# ================================================================ status bar
def _chip(img, x, y, text, bg, border=None, h=30):
    font, fs = cv2.FONT_HERSHEY_DUPLEX, 0.62
    (tw, th), _ = cv2.getTextSize(text, font, fs, 1)
    w = tw + 22
    if x + w > img.shape[1] - 10:
        return None
    cv2.rectangle(img, (x, y), (x + w, y + h), bg, -1, cv2.LINE_AA)
    if border is not None:
        cv2.rectangle(img, (x, y), (x + w, y + h), border, 2, cv2.LINE_AA)
    cv2.putText(img, text, (x + 11, y + (h + th) // 2), font, fs, (255, 255, 255), 1, cv2.LINE_AA)
    return x + w + 8


def draw_status_bar(img: np.ndarray, words: list[str], results, colors: dict,
                    state: State, fps: float) -> None:
    """Bar at the bottom of the frame (drawn on the video itself).

    Used by ARRenderer.render(status_bar=True): the experiments' AR images
    (results/t5_example_*_ar.png) and t5 speed run. The live app passes
    status_bar=False and draws the richer HUD (hud.py) instead."""
    h, w = img.shape[:2]
    bar_h = 92 if words else 46
    y0 = h - bar_h
    band = img[y0:h]
    cv2.addWeighted(band, 0.25, np.full_like(band, (60, 38, 22)), 0.75, 0, dst=band)
    font = cv2.FONT_HERSHEY_DUPLEX
    # right: state + FPS
    st = f"{state.value}"
    (sw, _), _ = cv2.getTextSize(st, font, 0.75, 2)
    cv2.putText(img, st, (w - sw - 130, y0 + 30), font, 0.75, STATE_COLORS[state], 2, cv2.LINE_AA)
    cv2.putText(img, f"{fps:4.1f} FPS", (w - 115, y0 + 30), font, 0.65,
                (0, 255, 0) if fps >= 15 else (0, 0, 255), 1, cv2.LINE_AA)
    if not words:
        cv2.putText(img, "no word list (--words)", (16, y0 + 30), font, 0.65, (220, 220, 220), 1, cv2.LINE_AA)
        return
    status = {} if results is None else {r.word: r for r in results}
    found = [wd for wd in words if wd in status and status[wd].found]
    missing = [wd for wd in words if wd not in found]
    label = f"FOUND {len(found)}/{len(words)}" if results is not None else "READING..."
    cv2.putText(img, label, (16, y0 + 31), font, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
    x = 190
    for wd in found:
        text = wd + ("?" if status[wd].status == "uncertain" else "")
        x = _chip(img, x, y0 + 10, text, colors[wd])
        if x is None:
            break
    if results is not None and missing:
        cv2.putText(img, "NOT FOUND", (16, y0 + 74), font, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
        x = 190
        for wd in missing:
            x = _chip(img, x, y0 + 52, wd, NOT_FOUND_BG, NOT_FOUND_BORDER)
            if x is None:
                break


# ================================================================== renderer
class ARRenderer:
    """Keeps the overlay (rebuilt only when the results change) and the
    pose filter; draws one frame."""

    def __init__(self, words: list[str], ar_cell: int = 40, alpha: float = 0.5,
                 smoothing: bool = True, min_cutoff: float = 0.3, beta: float = 1.0,
                 pixel_occlusion: bool = True, free_path: bool = False):
        self.words = words
        self.free_path = free_path        # B2: draw one bent path per word
        self.alt = 0                      # B2: which alternative path is shown
        self.colors = {wd: PALETTE[i % len(PALETTE)] for i, wd in enumerate(words)}
        self.ar_cell, self.alpha = ar_cell, alpha
        self.pixel_occlusion = pixel_occlusion
        self.smoothing = smoothing
        self.filter = OneEuroFilter(min_cutoff=min_cutoff, beta=beta)
        self._key = None
        self._layer = None
        self.rebuilds = 0
        self.last_corners = None          # corners used for drawing (after smoothing)

    def reset(self):
        self.filter.reset()
        self._key = self._layer = None
        self.alt = 0

    def _result_key(self, out: TrackOutput):
        sol, g = out.solution, out.grid
        return (g.rows, g.cols, self.alt,
                tuple((w.word, w.status, tuple(tuple(m.cells) for m in w.matches))
                      for w in sol.words))

    @staticmethod
    def n_alternatives(solution) -> int:
        """Largest number of paths of any word (1 = nothing to cycle)."""
        return max((len(w.matches) for w in solution.words), default=1) if solution else 1

    def next_alternative(self, solution=None) -> int:
        """Key `n`: show the next path of the words that have several."""
        n = self.n_alternatives(solution)
        self.alt = (self.alt + 1) % max(n, 1)
        return self.alt

    def smooth(self, corners: np.ndarray, cell_px: float) -> np.ndarray:
        if not self.smoothing:
            return corners
        if self.filter.x is not None:
            jump = float(np.linalg.norm(corners - self.filter.x, axis=1).max())
            if jump > 0.5 * cell_px:                     # re-detection / new paper
                self.filter.reset()
        return self.filter(corners)

    def render(self, frame: np.ndarray, out: TrackOutput, fps: float, status_bar: bool = True):
        """Draw AR lines + status bar on a copy of the frame."""
        img = frame.copy()
        self.last_corners = None
        if out.grid is not None and out.state in (State.TRACK, State.READ, State.LOCK):
            cell = np.linalg.norm(out.grid.corners[1] - out.grid.corners[0]) / out.grid.cols
            corners = self.smooth(out.grid.corners, cell)
            self.last_corners = corners
            if out.solution is not None and out.state == State.TRACK:
                key = self._result_key(out)
                if key != self._key:                     # results changed -> rebuild
                    self._layer = build_overlay(out.grid.rows, out.grid.cols, out.solution.words,
                                                self.colors, self.ar_cell, self.alpha,
                                                self.free_path, self.alt)
                    self._key = key
                    self.rebuilds += 1
                color, alpha = self._layer
                occ = occlusion_alpha(out.occluded, self.ar_cell,
                                      out.occlusion_pixels if self.pixel_occlusion else None)
                project_overlay(img, color, alpha if occ is None else alpha * occ, corners)
        else:
            self.filter.reset()
        if status_bar:
            draw_status_bar(img, self.words, None if out.solution is None else out.solution.words,
                            self.colors, out.state, fps)
        return img
