"""T2: Grid detection, perspective transform, row/column count, cell map.

Pipeline (GridDetector.detect):

  small_bin (T1, 640 px wide, ink = 255)
     |
  1. candidates   : contours -> approxPolyDP -> keep CONVEX QUADRILATERALS
     |
  2. for each candidate (cheap, on the small image):
        order corners -> warp to a canonical square -> trim the black frame
        -> projection profiles -> estimate rows & cols (comb score)
     pick the candidate whose rows AND columns are most regular
     (NOT the largest one: the paper edge is also a quadrilateral)
     |
  3. corners -> full-resolution coordinates -> cornerSubPix
     |
  4. Homography H (frame -> warped grid with SQUARE cells) and H_inv
     |
  5. cell map: (row, col), centre in the frame (via H_inv), 8 neighbours
     |
  6. rejection: no candidate / not regular / too few letters -> "no grid"
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .preprocess import binarize_otsu, normalize_background

# 8 directions: name -> (d_row, d_col). Used by the neighbour map now and by
# the word search (T3) later.
DIRECTIONS = {
    "E": (0, 1), "SE": (1, 1), "S": (1, 0), "SW": (1, -1),
    "W": (0, -1), "NW": (-1, -1), "N": (-1, 0), "NE": (-1, 1),
}


# =============================================================== data classes

@dataclass
class Cell:
    row: int
    col: int
    center: tuple[float, float]               # (x, y) in the FULL frame
    neighbors: dict[str, tuple[int, int]]     # direction -> (row, col)


@dataclass
class GridResult:
    found: bool
    reason: str = ""                          # why it was rejected (if not found)
    corners: np.ndarray | None = None         # 4x2 float32, full-frame coords
    rows: int = 0
    cols: int = 0
    cell_px: int = 0                          # cell size in the warped image
    H: np.ndarray | None = None               # frame  -> warped
    H_inv: np.ndarray | None = None           # warped -> frame
    warped_gray: np.ndarray | None = None     # grid with square cells (full res)
    warped_bin: np.ndarray | None = None      # binary of the above (ink = 255)
    cells: list[list[Cell]] = field(default_factory=list)
    score: float = 0.0                        # regularity score (0..1)
    candidates: list[np.ndarray] = field(default_factory=list)  # debug (small coords)
    row_profile: np.ndarray | None = None     # debug
    col_profile: np.ndarray | None = None     # debug
    frame_corners: np.ndarray | None = None   # inner edge of the frame (4x2)
    pads: tuple[float, float] = (0.0, 0.0)    # margin frame->letters (rows, cols) in cells

    def cell(self, r: int, c: int) -> Cell:
        return self.cells[r][c]


@dataclass
class GridConfig:
    min_size: int = 8              # grid size range from the project spec
    max_size: int = 16
    min_area_frac: float = 0.01    # candidate must cover >= 1% of the image
    max_candidates: int = 8
    canon: int = 384               # size of the canonical warp used for scoring
    min_score: float = 0.45        # regularity needed to accept a grid
    min_filled: float = 0.85       # fraction of cells that must contain ink
    cell_px: int = 48              # cell size in the final warp (for T3)
    refine: str = "lines"          # 'lines' (edge fit) | 'subpix' | 'none'


# ================================================================ geometry

def order_corners(pts: np.ndarray) -> np.ndarray:
    """Return the 4 points clockwise (on screen), starting from the point
    nearest the image's top-left corner (smallest x + y).

    Why not the classic "min(x+y)=TL, max(x+y)=BR, min(y-x)=TR ..." trick?
    It breaks near 45 degrees of rotation (two points get the same label).
    Sorting by angle around the centre always gives a valid clockwise order,
    whatever the rotation. Which corner is the *real* top-left of the puzzle
    (the paper can be upside down) is decided in T3 by trying 4 rotations.
    """
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])   # y down -> clockwise
    pts = pts[np.argsort(ang)]
    start = int(np.argmin(pts.sum(axis=1)))
    return np.roll(pts, -start, axis=0)


def find_quad_candidates(binary: np.ndarray, min_area_frac=0.01, max_cands=8) -> list[np.ndarray]:
    """Contours -> polygons with 4 vertices that are convex and big enough."""
    h, w = binary.shape[:2]
    min_area = min_area_frac * h * w
    # RETR_LIST: we want inner contours too (the inside edge of the frame)
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    quads = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue
        quads.append((area, order_corners(approx)))
    quads.sort(key=lambda t: -t[0])
    return [q for _, q in quads[:max_cands]]


def quad_to_rect_h(quad: np.ndarray, w: int, h: int) -> np.ndarray:
    dst = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    return cv2.getPerspectiveTransform(np.float32(quad), dst)


def map_points(pts, H) -> np.ndarray:
    return cv2.perspectiveTransform(np.float32(pts).reshape(-1, 1, 2), H).reshape(-1, 2)


# ============================================================ grid counting

def trim_frame(bin_img: np.ndarray, ink_frac=0.5, max_frac=0.15) -> tuple[int, int, int, int]:
    """Remove the black frame lines at the borders of a warped binary image.
    A row/column belongs to the frame if more than half of it is ink.
    Returns (top, bottom, left, right) = the inner region."""
    h, w = bin_img.shape
    rows = (bin_img > 0).mean(axis=1)
    cols = (bin_img > 0).mean(axis=0)

    def first_clear(p, limit):
        i = 0
        while i < limit and p[i] > ink_frac:
            i += 1
        return i

    top = first_clear(rows, int(h * max_frac))
    bottom = h - first_clear(rows[::-1], int(h * max_frac))
    left = first_clear(cols, int(w * max_frac))
    right = w - first_clear(cols[::-1], int(w * max_frac))
    return top, bottom, left, right


def remove_grid_lines(bin_img: np.ndarray) -> np.ndarray:
    """Erase ruled lines between the cells (worksheet tables): they put ink on
    the cell BORDERS and would break the comb score. A line is a run longer
    than a third of the grid, far longer than any letter stroke."""
    h, w = bin_img.shape
    thick = cv2.dilate(bin_img, np.ones((3, 3), np.uint8))      # join broken thin lines
    lines = cv2.morphologyEx(thick, cv2.MORPH_OPEN, np.ones((1, w // 3), np.uint8))
    lines |= cv2.morphologyEx(thick, cv2.MORPH_OPEN, np.ones((h // 3, 1), np.uint8))
    return bin_img & ~cv2.dilate(lines, np.ones((3, 3), np.uint8))


def _window_mean(p: np.ndarray, positions: np.ndarray, half: float, cs=None) -> np.ndarray:
    """Mean of profile p around each position (+- half). Uses a cumulative sum
    (computed once per profile) so it is O(1) per position."""
    L = len(p)
    if cs is None:
        cs = np.concatenate([[0.0], np.cumsum(p)])
    a = np.clip(np.floor(positions - half).astype(int), 0, L - 1)
    b = np.clip(np.ceil(positions + half).astype(int) + 1, 1, L)
    b = np.maximum(b, a + 1)
    return (cs[b] - cs[a]) / (b - a)


def comb_parts(p: np.ndarray, n: int, pad: float = 0.0, cs=None) -> tuple[float, float]:
    """Mean ink at the n cell CENTRES and at the cell BORDERS (or in the
    margin, if the margin has more ink)."""
    L = len(p)
    if cs is None:
        cs = np.concatenate([[0.0], np.cumsum(p)])
    s = L / (n + 2 * pad)                  # cell size in profile samples
    a = pad * s
    k = np.arange(n)
    centers = _window_mean(p, a + (k + 0.5) * s, 0.12 * s, cs)
    borders = _window_mean(p, a + k[1:] * s, 0.12 * s, cs)
    low = float(borders.mean())
    if pad > 0:
        # the margin must be empty: its ink can only make the score WORSE.
        # (Averaging the empty margin into `low` would reward any margin.)
        m = max(1, int(a))
        margin_ink = max(cs[m] / m, (cs[L] - cs[L - m]) / m)
        low = max(low, margin_ink)
    return float(centers.mean()), low


def comb_score(p: np.ndarray, n: int, pad: float = 0.0) -> float:
    """How well profile p fits n equal cells (plus a margin of `pad` cells on
    both sides).

    Picture a comb: if there really are n cells, the ink profile is HIGH at
    the n cell centres and LOW at the n-1 borders between cells (the gaps
    between letters). score = (centres - borders) / centres, in [~-1, 1].
    """
    c, b = comb_parts(p, n, pad)
    return 0.0 if c < 1e-6 else (c - b) / c


def estimate_count(p: np.ndarray, n_min=8, n_max=16, pads=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5)):
    """Try every grid size and margin; return (n, pad, score).

    The choice uses the ABSOLUTE contrast (centres - borders) / mean(p),
    not the relative score: if the truth is 16, testing 8 can also give a
    relative score of ~1 (its "borders" are real gaps), but its "centres"
    also fall on gaps, so its absolute contrast is much lower.
    The returned score is the relative one (0..1, easy to threshold).
    """
    mean = float(p.mean()) + 1e-6
    cs = np.concatenate([[0.0], np.cumsum(p)])
    best, best_key = (0, 0.0, -1.0), -1e9
    for n in range(n_min, n_max + 1):
        for pad in pads:
            c, b = comb_parts(p, n, pad, cs)
            # small preference for NO margin: with short letters, margin 0 and
            # 0.1 fit almost equally well, and a false margin shifts every cell
            key = (c - b) / mean * (1.0 - 0.1 * pad)
            if key > best_key + 1e-9:
                best_key = key
                best = (n, pad, 0.0 if c < 1e-6 else (c - b) / c)
    return best


# ================================================================ detector

class GridDetector:
    def __init__(self, cfg: GridConfig | None = None):
        self.cfg = cfg or GridConfig()

    # ------------------------------------------------- step 2: score one quad
    def _evaluate(self, quad: np.ndarray, small_bin: np.ndarray) -> dict | None:
        S = self.cfg.canon
        Hc = quad_to_rect_h(quad, S, S)
        warp = cv2.warpPerspective(small_bin, Hc, (S, S), flags=cv2.INTER_LINEAR)
        warp = (warp > 127).astype(np.uint8) * 255
        t, b, l, r = trim_frame(warp)
        inner = remove_grid_lines(warp[t:b, l:r])
        if inner.shape[0] < S // 3 or inner.shape[1] < S // 3:
            return None
        row_p = (inner > 0).mean(axis=1)      # ink per row    -> number of rows
        col_p = (inner > 0).mean(axis=0)      # ink per column -> number of cols
        rows, rpad, rs = estimate_count(row_p, self.cfg.min_size, self.cfg.max_size)
        cols, cpad, cs = estimate_count(col_p, self.cfg.min_size, self.cfg.max_size)
        # inner edge of the frame (frame lines trimmed), in small-image coords
        inner_q = np.float32([[l, t], [r, t], [r, b], [l, b]])
        return {
            "score": min(rs, cs),             # BOTH directions must be regular
            "rows": rows, "cols": cols, "rpad": rpad, "cpad": cpad,
            "corners_small": map_points(inner_q, np.linalg.inv(Hc)),
            "row_profile": row_p, "col_profile": col_p,
        }

    # ---------------------------------------------------- step 3: sub-pixel
    @staticmethod
    def _refine_subpix(gray: np.ndarray, corners: np.ndarray, win: int) -> np.ndarray:
        """OpenCV cornerSubPix. Kept for comparison only: on a thin frame
        line the window sees both edges of the line and the corner drifts to
        the middle of the line (see the T2 experiment)."""
        pts = corners.reshape(-1, 1, 2).astype(np.float32).copy()
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
        cv2.cornerSubPix(gray, pts, (win, win), (-1, -1), crit)
        pts = pts.reshape(-1, 2)
        moved = np.linalg.norm(pts - corners, axis=1)
        return np.where(moved[:, None] <= win, pts, corners).astype(np.float32)

    def _refine(self, gray: np.ndarray, corners: np.ndarray, search: float) -> np.ndarray:
        method = self.cfg.refine
        if method == "lines":
            return refine_corners_by_edges(gray, corners, search)
        if method == "subpix":
            return self._refine_subpix(gray, corners, max(3, int(round(search))))
        return corners

    # ------------------------------------------------------------- main API
    def detect(self, pre: dict, timer=None) -> GridResult:
        """pre = output of Preprocessor (T1)."""
        cfg = self.cfg
        t = timer or _NullTimer()

        with t("candidates"):
            quads = find_quad_candidates(pre["small_bin"], cfg.min_area_frac, cfg.max_candidates)
        if not quads:
            return GridResult(False, "no quadrilateral")

        with t("select"):
            evals = [e for e in (self._evaluate(q, pre["small_bin"]) for q in quads) if e]
        if not evals:
            return GridResult(False, "no regular grid", candidates=quads)
        best = max(evals, key=lambda e: e["score"])
        if best["score"] < cfg.min_score:
            return GridResult(False, f"not regular ({best['score']:.2f})",
                              candidates=quads, score=best["score"])

        with t("warp"):
            rows, cols, cp = best["rows"], best["cols"], cfg.cell_px
            # a) refine the corners of the FRAME's inner edge (a real edge)
            frame_c = best["corners_small"] / pre["scale"]          # -> full frame
            frame_c = self._refine(pre["full_gray"], frame_c, 2.5 / pre["scale"])
            # b) remove the margin (if any) between frame and letters: in the
            #    frame's own rectangle the letter area is an inset rectangle
            corners = inset_corners(frame_c, rows, cols, best["rpad"], best["cpad"])
            res = build_grid(pre["full_gray"], corners, rows, cols, cp)

        with t("cells"):
            filled = self._filled_fraction(res.warped_bin, rows, cols, cp)
            if filled < cfg.min_filled:
                return GridResult(False, f"too few letters ({filled:.0%})",
                                  candidates=quads, score=best["score"])
        res.score, res.candidates = best["score"], quads
        res.row_profile, res.col_profile = best["row_profile"], best["col_profile"]
        res.frame_corners = frame_c          # inner edge of the frame (tracked in T4)
        res.pads = (best["rpad"], best["cpad"])
        return res

    @staticmethod
    def _filled_fraction(warped_bin, rows, cols, cp) -> float:
        """Fraction of cells whose central area contains some ink."""
        m = cp // 4
        cells = warped_bin.reshape(rows, cp, cols, cp)[:, m:cp - m, :, m:cp - m]
        ink = (cells > 0).mean(axis=(1, 3))
        return float((ink > 0.03).mean())


# ======================================================= sub-pixel corners

def refine_corners_by_edges(gray: np.ndarray, corners: np.ndarray, search: float = 5.0,
                            samples: int = 40) -> np.ndarray:
    """Sub-pixel corners from the INNER EDGE of the black frame.

    For each side of the quadrilateral:
      - take `samples` points along the side,
      - at each point read the intensity across the side (along the normal,
        +-search px, bilinear interpolation, 0.25 px steps),
      - the frame edge is where the intensity drops most steeply
        (white paper -> black frame); a parabola through the 3 samples around
        the steepest point gives the edge position with sub-pixel accuracy,
      - fit a straight line through these edge points (cv2.fitLine with the
        Huber distance, so a few bad points do not pull the line).
    Each corner = intersection of its two side lines.
    40 points per side average out the noise -> much better than 1 corner.
    """
    c = np.float32(corners)
    centre = c.mean(axis=0)
    g = gray.astype(np.float32)
    offs = np.arange(-search, search + 0.25, 0.25, dtype=np.float32)
    lines = []
    for i in range(4):
        p0, p1 = c[i], c[(i + 1) % 4]
        d = (p1 - p0) / (np.linalg.norm(p1 - p0) + 1e-9)
        n = np.float32([-d[1], d[0]])
        if np.dot((p0 + p1) / 2 - centre, n) < 0:   # make the normal point OUT
            n = -n
        t = np.linspace(0.08, 0.92, samples, dtype=np.float32)
        base = p0[None] + t[:, None] * (p1 - p0)[None]
        pts = base[:, None, :] + offs[None, :, None] * n[None, None, :]
        prof = cv2.remap(g, pts[..., 0], pts[..., 1], cv2.INTER_LINEAR)  # samples x offsets
        grad = np.diff(prof, axis=1)                  # going outward
        j = np.argmin(grad, axis=1)                   # steepest white -> black
        strength = -grad[np.arange(samples), j]
        jc = np.clip(j, 1, grad.shape[1] - 2)
        y0, y1, y2 = (grad[np.arange(samples), jc - 1], grad[np.arange(samples), jc],
                      grad[np.arange(samples), jc + 1])
        den = y0 - 2 * y1 + y2
        safe = np.where(np.abs(den) > 1e-6, den, 1.0)
        sub = np.where(np.abs(den) > 1e-6, 0.5 * (y0 - y2) / safe, 0.0)
        off = offs[0] + (jc + 0.5 + np.clip(sub, -1, 1)) * 0.25
        edge = base + off[:, None] * n[None]
        good = strength > 0.5 * np.median(strength)   # drop weak / missing edges
        if good.sum() < 5:
            return c                                   # cannot refine this side
        vx, vy, x0, y0 = cv2.fitLine(edge[good], cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append((np.float32([x0, y0]), np.float32([vx, vy])))
    out = []
    for i in range(4):                     # corner i is on side i-1 and side i
        (pa, da), (pb, db) = lines[i - 1], lines[i]
        A = np.array([[da[0], -db[0]], [da[1], -db[1]]], np.float64)
        if abs(np.linalg.det(A)) < 1e-6:
            return c
        s_ = np.linalg.solve(A, (pb - pa).astype(np.float64))
        out.append(pa + s_[0] * da)
    out = np.float32(out)
    if np.max(np.linalg.norm(out - c, axis=1)) > 2 * search:   # sanity check
        return c
    return out


# ============================================== grid from known corners (T4)

def build_grid(full_gray: np.ndarray, corners: np.ndarray, rows: int, cols: int,
               cp: int = 48, warp: bool = True) -> GridResult:
    """GridResult from 4 corners whose grid size is already known.

    Used by detect() and by the tracker (T4): when the paper is TRACKED its
    corners come from the optical flow, so we only need H, H_inv and the
    cell map (cheap). The warped images (needed only to READ letters) are
    built when warp=True."""
    corners = np.float32(corners).reshape(4, 2)
    W, Hh = cols * cp, rows * cp                             # square cells
    H = quad_to_rect_h(corners, W, Hh)
    H_inv = np.linalg.inv(H)
    warped = warped_bin = None
    if warp:
        warped = cv2.warpPerspective(full_gray, H, (W, Hh), flags=cv2.INTER_LINEAR)
        ksize = (cp // 2) | 1               # bigger than a letter stroke
        warped_bin = binarize_otsu(normalize_background(warped, ksize))
    return GridResult(True, "", corners, rows, cols, cp, H, H_inv, warped, warped_bin,
                      build_cells(rows, cols, cp, H_inv))


def inset_corners(frame_c: np.ndarray, rows: int, cols: int, rpad: float, cpad: float) -> np.ndarray:
    """Letter-area corners from the frame's inner corners and the margin
    (in cells) between frame and letters (in the frame's rectified space)."""
    if rpad <= 0 and cpad <= 0:
        return np.float32(frame_c)
    fw, fh = cols + 2 * cpad, rows + 2 * rpad                      # in cells
    Hf_inv = np.linalg.inv(quad_to_rect_h(frame_c, fw, fh))
    inset = np.float32([[cpad, rpad], [fw - cpad, rpad], [fw - cpad, fh - rpad], [cpad, fh - rpad]])
    return map_points(inset, Hf_inv)


def align_corners(new: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, int]:
    """Re-order `new` (a cyclic shift, both clockwise) so that corner i is the
    one closest to ref[i]. detect() always starts at the corner nearest the
    image top-left; the tracker must keep ITS corner order, otherwise the
    cell numbering (and every letter read) would turn by 90 degrees.
    Returns (aligned corners, shift). An odd shift swaps rows and cols."""
    errs = [np.linalg.norm(np.roll(new, -k, 0) - ref, axis=1).mean() for k in range(4)]
    k = int(np.argmin(errs))
    return np.roll(new, -k, 0).astype(np.float32), k


def cell_polygons(res: GridResult) -> np.ndarray:
    """Corners of every cell in the frame: array rows x cols x 4 x 2
    (for drawing occluded cells, T4/T5)."""
    cp = res.cell_px
    ys, xs = np.mgrid[0:res.rows + 1, 0:res.cols + 1]
    pts = map_points(np.stack([xs * cp, ys * cp], -1).reshape(-1, 2), res.H_inv)
    pts = pts.reshape(res.rows + 1, res.cols + 1, 2)
    return np.stack([pts[:-1, :-1], pts[:-1, 1:], pts[1:, 1:], pts[1:, :-1]], axis=2)


# ================================================================ cell map

def build_cells(rows: int, cols: int, cp: int, H_inv: np.ndarray) -> list[list[Cell]]:
    """For every cell: its (row, col), its centre in the camera frame and its
    eight neighbours. Centres are computed in the warped image, where they
    are simply ((c + 0.5) * cp, (r + 0.5) * cp), then mapped back with H_inv."""
    rr, cc = np.mgrid[0:rows, 0:cols]
    centres_w = np.stack([(cc + 0.5) * cp, (rr + 0.5) * cp], axis=-1).reshape(-1, 2)
    centres = map_points(centres_w, H_inv).reshape(rows, cols, 2)
    grid = []
    for r in range(rows):
        line = []
        for c in range(cols):
            nb = {d: (r + dr, c + dc) for d, (dr, dc) in DIRECTIONS.items()
                  if 0 <= r + dr < rows and 0 <= c + dc < cols}
            line.append(Cell(r, c, (float(centres[r, c, 0]), float(centres[r, c, 1])), nb))
        grid.append(line)
    return grid


# =============================================================== drawing

def draw_grid_overlay(img: np.ndarray, res: GridResult, show_cells=True) -> None:
    if not res.found:
        return
    pts = res.corners.astype(np.int32)
    cv2.polylines(img, [pts], True, (0, 255, 0), 2, cv2.LINE_AA)
    for i, (x, y) in enumerate(res.corners):
        cv2.circle(img, (int(x), int(y)), 6, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.putText(img, str(i), (int(x) + 8, int(y) - 8), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 0, 255), 2, cv2.LINE_AA)
    if show_cells:
        for line in res.cells:
            for cell in line:
                cv2.circle(img, (int(cell.center[0]), int(cell.center[1])), 2,
                           (255, 200, 0), -1, cv2.LINE_AA)


def draw_warped_debug(res: GridResult, sel: tuple[int, int] | None = None) -> np.ndarray:
    """Warped grid with cell lines; the selected cell (orange) and its 8
    neighbours (green) like the figure in the project description."""
    cp = res.cell_px
    view = cv2.cvtColor(res.warped_gray, cv2.COLOR_GRAY2BGR)
    for r in range(1, res.rows):
        cv2.line(view, (0, r * cp), (res.cols * cp, r * cp), (200, 120, 0), 1)
    for c in range(1, res.cols):
        cv2.line(view, (c * cp, 0), (c * cp, res.rows * cp), (200, 120, 0), 1)
    if sel is not None:
        r, c = sel
        for (nr, nc) in res.cells[r][c].neighbors.values():
            cv2.rectangle(view, (nc * cp + 2, nr * cp + 2), ((nc + 1) * cp - 2, (nr + 1) * cp - 2),
                          (0, 200, 0), 2)
        cv2.rectangle(view, (c * cp + 1, r * cp + 1), ((c + 1) * cp - 1, (r + 1) * cp - 1),
                      (0, 140, 255), 3)
        cv2.putText(view, f"({r},{c})", (c * cp + 3, r * cp + 14), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, (0, 140, 255), 1, cv2.LINE_AA)
    return view


class _NullTimer:
    def __call__(self, name):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False
