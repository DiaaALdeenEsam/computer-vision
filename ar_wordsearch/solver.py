"""T3 (part 3): read the grid in the right orientation and search the words.

Orientation: after the warp (T2) the grid can be turned by 0/90/180/270
degrees (T2's corner 0 is just "the corner nearest the image top-left").
Letters like N S Z H O X look almost the same upside down, so the reader's
confidence alone is NOT reliable for 180 degrees. We try the 4 rotations
and keep the one in which the SEARCH FINDS THE MOST WORDS; confidence only
breaks ties.

Rotation bookkeeping: rotating the grid by k*90 (np.rot90) moves cell
contents AND turns every glyph by the same k*90. idx = np.rot90(arange(R*C)
.reshape(R, C), k) tells, for each cell of the rotated grid, which ORIGINAL
cell it came from. Results are converted back to ORIGINAL cells, so T5 can
draw them with the T2 cell centres.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .grid import GridResult
from .preprocess import edge_blur_ratio
from .reader import LetterReader, Reading
from .path_search import PathSearch
from .search import WordResult, WordSearch


@dataclass
class SolveResult:
    orientation: int                         # k: grid was turned by k*90 deg CCW
    letters: list[str]                       # letter rows in READING orientation
    readings: list[list[Reading]]            # same shape as letters
    words: list[WordResult]                  # cells in ORIGINAL grid coordinates
    orientation_scores: list[tuple[int, int, float]] = field(default_factory=list)
    mean_confidence: float = 0.0
    time_ms: float = 0.0
    blur_ratio: float = 0.0                  # edge blur of the warped grid
    feature_scale: float = 1.0               # weight given to holes/aspect/stems

    @property
    def n_found(self) -> int:
        return sum(w.found for w in self.words)

    def low_confidence_cells(self, n: int = 5):
        """The n least confident cells (reading orientation) with top-3."""
        flat = [(rd.confidence, r, c, rd) for r, row in enumerate(self.readings)
                for c, rd in enumerate(row)]
        return sorted(flat, key=lambda t: t[0])[:n]


class PuzzleSolver:
    def __init__(self, reader: LetterReader, words: list[str], duplicates: list[str] = (),
                 free_path: bool = False):
        self.reader = reader
        self.words = words
        self.duplicates = list(duplicates)
        # B2: a word may bend (each next letter = any of the 8 neighbours)
        self.free_path = free_path

    # ---------------------------------------------------------------- scoring
    def score_grid(self, grid: GridResult, orientations=(0, 1, 2, 3)) -> dict:
        """Letter scores of every cell, for each orientation k.
        Returns {"scores": {k: (R*C) x 26 array in ORIGINAL cell order},
                 "blur": edge blur ratio, "fscale": feature weight}.
        Empty cells have all scores = -1. These arrays can be AVERAGED over
        several frames (T4 voting) and then given to solve_scores()."""
        if not grid.found or grid.warped_bin is None:
            # never pass None to OpenCV: some builds crash instead of raising
            raise ValueError(f"needs a detected grid with warped images ({grid.reason})")
        R, C = grid.rows, grid.cols
        masks = self.reader.cell_glyphs(grid.warped_bin, R, C, grid.cell_px)
        blur = edge_blur_ratio(grid.warped_gray, grid.cell_px // 2)
        fscale = self.reader.feature_scale(blur)
        base_idx = np.arange(R * C).reshape(R, C)
        scores = {}
        for k in orientations:
            sk = self.reader.score_masks(masks, k, fscale)     # in mask (= original) order
            scores[k] = sk
        return {"scores": scores, "blur": blur, "fscale": fscale, "shape": (R, C),
                "base_idx": base_idx}

    # ---------------------------------------------------------------- solving
    def solve_scores(self, scores: dict, shape: tuple[int, int], blur: float = 0.0,
                     fscale: float = 1.0, t0: float | None = None) -> SolveResult:
        """Choose the orientation (most words, then confidence) and search."""
        t0 = time.perf_counter() if t0 is None else t0
        R, C = shape
        base_idx = np.arange(R * C).reshape(R, C)
        trials = []
        for k, sk in scores.items():
            flat = self.reader.to_readings(sk)
            idx = np.rot90(base_idx, k)                       # rotated pos -> original
            readings = [[flat[i] for i in row] for row in idx]
            letters = ["".join(rd.letter for rd in row) for row in readings]
            if self.free_path:
                # one Trie + backtracking pass gives the count AND the paths
                ws = PathSearch(letters, readings)
                results = ws.solve(self.words, self.duplicates)
                n_found = sum(r.found for r in results)
            else:
                ws = WordSearch(letters, readings)
                results = None
                n_found = sum(bool(ws.find_exact(w)) for w in self.words)
            conf = float(np.mean([rd.confidence for rd in flat]))
            trials.append((n_found, conf, k, idx, letters, readings, ws, results))

        # most words first, then highest mean confidence
        n_found, conf, k, idx, letters, readings, ws, results = max(
            trials, key=lambda t: (t[0], t[1]))
        # no word found exactly in ANY rotation: the orientation is unknown
        # (e.g. a mirrored image), so letter substitutions would only build
        # false words -> no tolerant search
        if results is None:
            results = ws.solve(self.words, self.duplicates, tolerant=n_found > 0)
        for res in results:                                   # -> ORIGINAL cells
            for m in res.matches:
                m.reading_cells = list(m.cells)
                m.cells = [divmod(int(idx[r, c]), C) for r, c in m.cells]
                m.substitutions = [(*divmod(int(idx[r, c]), C), a, b)
                                   for r, c, a, b in m.substitutions]
        return SolveResult(k, letters, readings, results,
                           [(t[2], t[0], round(t[1], 3)) for t in trials],
                           conf, (time.perf_counter() - t0) * 1000, blur, fscale)

    def solve(self, grid: GridResult, orientations=(0, 1, 2, 3)) -> SolveResult:
        t0 = time.perf_counter()
        sc = self.score_grid(grid, orientations)
        return self.solve_scores(sc["scores"], sc["shape"], sc["blur"], sc["fscale"], t0)


# ======================================================================= drawing
# Simple drawing for T3 (T5 replaces it with the real AR overlay).
PALETTE = [(60, 76, 231), (219, 152, 52), (113, 204, 46), (15, 196, 241), (182, 89, 155),
           (156, 188, 26), (147, 60, 236), (34, 126, 230), (94, 73, 52), (0, 140, 255)]


def draw_solution_simple(img, grid: GridResult, sol: SolveResult) -> None:
    """A line from the first to the last letter of every found word, through
    the cell centres (T2 cell map). Dashed look for 'uncertain' words."""
    for i, wr in enumerate(sol.words):
        color = PALETTE[i % len(PALETTE)]
        for m in wr.matches:
            pts = [grid.cells[r][c].center for r, c in m.cells]
            pts = [(int(x), int(y)) for x, y in pts]
            for p1, p2 in zip(pts, pts[1:]):                 # polyline (bent words too)
                cv2.line(img, p1, p2, color, 6 if m.exact else 2, cv2.LINE_AA)
            cv2.circle(img, pts[0], 6, color, -1, cv2.LINE_AA)


def draw_letters_warped(grid: GridResult, sol: SolveResult) -> np.ndarray:
    """Warped grid with the letter read in every cell: green = confident,
    orange = uncertain, red = empty/unreadable. Shown in READING orientation."""
    cp = grid.cell_px
    view = cv2.cvtColor(np.rot90(grid.warped_gray, sol.orientation), cv2.COLOR_GRAY2BGR)
    view = (view * 0.45 + 140).astype(np.uint8)                 # faded background
    for r, row in enumerate(sol.readings):
        for c, rd in enumerate(row):
            color = (0, 0, 220) if rd.letter == "?" else (0, 140, 255) if rd.uncertain else (0, 150, 0)
            cv2.putText(view, rd.letter if rd.letter.isascii() else "", (c * cp + cp // 2 - 9, r * cp + cp // 2 + 9),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
            cv2.putText(view, f"{rd.confidence:.2f}", (c * cp + 2, (r + 1) * cp - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1, cv2.LINE_AA)
    if any(not rd.letter.isascii() for row in sol.readings for rd in row):   # B1
        from .arabic import draw_letters
        draw_letters(view, sol.readings, cp)
    return view


def format_report(sol: SolveResult) -> str:
    lines = [f"orientation: {sol.orientation * 90} deg   (words found per rotation: "
             f"{[(k * 90, n) for k, n, _ in sol.orientation_scores]})",
             f"mean confidence {sol.mean_confidence:.3f}   edge blur {sol.blur_ratio:.2f}"
             f"   feature weight {sol.feature_scale:.2f}   {sol.time_ms:.1f} ms", ""]
    lines += ["   " + " ".join(row) for row in sol.letters]
    lines.append("")
    for wr in sol.words:
        if not wr.found:
            lines.append(f"  {wr.word:12s} NOT FOUND")
            continue
        for m in wr.matches:
            extra = "" if m.exact else "  substituted (grid cell): " + ", ".join(
                f"({r},{c}) {a}->{b}" for r, c, a, b in m.substitutions)
            lines.append(f"  {wr.word:12s} {wr.status:9s} start {m.start} dir {m.direction}{extra}")
        if len(wr.matches) > 1:
            lines.append(f"  {'':12s} (appears {len(wr.matches)} times)")
    lines.append("  low-confidence cells: " + ", ".join(
        f"({r},{c}) {rd.letter} {[(L, round(s, 2)) for L, s in rd.top3]}"
        for _, r, c, rd in sol.low_confidence_cells(5)))
    return "\n".join(lines)
