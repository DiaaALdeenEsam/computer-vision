"""T3 (part 1): Letter reader - Template Matching only (no ML, no OCR).

For every cell of the warped grid (T2):
  1. isolate the letter with Connected Components (ignore specks and pieces
     of neighbouring letters),
  2. normalise it: crop to its bounding box, scale to fit a 32x32 box
     (aspect ratio kept, so 'I' stays thin), centre, light blur,
  3. compare with every template (26 letters x several fonts) using
     Normalized Cross-Correlation (NCC, = cv2.TM_CCOEFF_NORMED),
  4. second features for similar letters: number of HOLES and ASPECT RATIO,
  5. return the letter, a confidence and the best 3 candidates.

All cells are matched at once as one matrix product (fast), and for the 4
rotations at once (needed for the orientation step).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
GLYPH = 32                      # size of a normalised glyph
TEMPLATES_PATH = Path(__file__).with_name("templates") / "templates.npz"


# ================================================================ glyph tools

def extract_glyph(cell_bin: np.ndarray, center_frac: float = 0.3,
                  min_area_frac: float = 0.012) -> np.ndarray | None:
    """Return the binary mask of the letter in a cell crop (ink = 255),
    cropped to its bounding box, or None if the cell is empty.

    A component belongs to the letter if it is big enough (not noise) and
    the centre of its bounding box is near the centre of the crop (pieces
    of neighbouring letters sit at the edges of the crop).
    """
    h, w = cell_bin.shape
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cell_bin, connectivity=8)
    cy, cx = h / 2, w / 2
    keep = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < min_area_frac * h * w:
            continue
        bx, by = x + bw / 2, y + bh / 2
        if abs(bx - cx) <= center_frac * w and abs(by - cy) <= center_frac * h:
            keep.append(i)
    if not keep:
        return None
    mask = np.isin(labels, keep).astype(np.uint8) * 255
    ys, xs = np.nonzero(mask)
    return mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def normalize_glyph(mask: np.ndarray, size: int = GLYPH) -> np.ndarray:
    """Fit the glyph into (size-4)x(size-4) keeping its aspect ratio,
    centre it on a size x size canvas, blur a little (tolerates small
    differences in stroke width / position). Returns float32 in [0, 1]."""
    h, w = mask.shape
    box = size - 4
    s = box / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    small = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((size, size), np.float32)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = small / 255.0
    return cv2.GaussianBlur(canvas, (3, 3), 0)


def count_holes(mask: np.ndarray, min_frac: float = 0.01) -> int:
    """Number of holes (A=1, B=2, O=1, C=0 ...): inner contours of the
    letter that are not tiny. The mask is padded so outer contours close."""
    m = cv2.copyMakeBorder(mask, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=0)
    contours, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return 0
    min_area = min_frac * mask.shape[0] * mask.shape[1]
    return int(sum(1 for c, h in zip(contours, hier[0])
                   if h[3] != -1 and cv2.contourArea(c) >= min_area))


def aspect_ratio(mask: np.ndarray) -> float:
    return mask.shape[1] / mask.shape[0]          # width / height


def stems(mask: np.ndarray, band: float = 0.18) -> tuple[float, float]:
    """Vertical strokes on the left / right side: fraction of the glyph's
    height that has ink in the leftmost / rightmost `band` of its width.
    K, H, N, M, B, D... have a full left stem (~1.0); X, V, Y, A only touch
    the sides at the ends (~0.3). Separates K from X, H from X, etc."""
    h, w = mask.shape
    b = max(1, int(round(band * w)))
    ink = mask > 0
    return float(ink[:, :b].any(axis=1).mean()), float(ink[:, w - b:].any(axis=1).mean())


def remove_border_lines(binary: np.ndarray, cell_px: int) -> np.ndarray:
    """Delete components that touch the border of the warped grid and are
    longer than a cell: remains of the frame line (a slightly curved page or
    a corner error of 1-2 px puts them inside the outer cells). No letter
    is longer than one cell."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    H, W = binary.shape
    out = binary.copy()
    for i in range(1, n):
        x, y, w, h, _ = stats[i]
        touches = x == 0 or y == 0 or x + w >= W or y + h >= H
        if touches and max(w, h) > 1.1 * cell_px:
            out[labels == i] = 0
    return out


def _znorm(v: np.ndarray) -> np.ndarray:
    """Zero mean, unit norm rows -> a dot product is the NCC."""
    v = v - v.mean(axis=-1, keepdims=True)
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


# ================================================================ data classes

@dataclass
class Reading:
    letter: str                                  # '?' = empty / unreadable cell
    confidence: float                            # final score of the best letter
    margin: float                                # best - second best letter
    top3: list[tuple[str, float]] = field(default_factory=list)

    @property
    def uncertain(self) -> bool:
        return self.letter == "?" or self.confidence < 0.6 or self.margin < 0.05


@dataclass
class ReaderConfig:
    hole_weight: float = 0.12       # penalty per EXTRA hole (more than the template)
    missing_hole_factor: float = 0.25   # a MISSING hole costs only 25% of that
    aspect_weight: float = 0.10     # penalty per unit of |log(aspect ratio)|
    stem_weight: float = 0.15       # penalty per unit of left/right stem difference
    use_features: bool = True       # holes + aspect + stems (second features)
    # features are trusted fully on sharp images and not at all on blurred
    # ones (holes fill in, stems smear): weight 1 below sharp_blur, 0 above
    # max_blur, linear in between (edge_blur_ratio of the warped grid)
    sharp_blur: float = 0.94
    max_blur: float = 1.02
    crop_margin: float = 0.12       # extra context around a cell (fraction)


# ===================================================================== reader

class LetterReader:
    def __init__(self, cfg: ReaderConfig | None = None, path: Path = TEMPLATES_PATH):
        self.cfg = cfg or ReaderConfig()
        if not Path(path).exists():
            raise FileNotFoundError(f"{path} missing - run tools/make_templates.py")
        d = np.load(path)
        self.glyphs = d["glyphs"].astype(np.float32) / 255.0     # N x 32 x 32
        self.labels = d["labels"]                                # N (index 0..25)
        self.holes = d["holes"]                                  # N
        self.aspect = d["aspect"]                                # N
        self.stems = d["stems"]                                  # N x 2
        self.fonts = list(d["fonts"])
        self.T = _znorm(self.glyphs.reshape(len(self.glyphs), -1))   # N x 1024

    # -------------------------------------------------------------- cells
    def cell_glyphs(self, warped_bin: np.ndarray, rows: int, cols: int, cp: int):
        """Extract the letter mask of every cell (row-major list, None = empty)."""
        m = int(round(self.cfg.crop_margin * cp))
        clean = remove_border_lines(warped_bin, cp)
        padded = cv2.copyMakeBorder(clean, m, m, m, m, cv2.BORDER_CONSTANT, value=0)
        masks = []
        for r in range(rows):
            for c in range(cols):
                crop = padded[r * cp:(r + 1) * cp + 2 * m, c * cp:(c + 1) * cp + 2 * m]
                masks.append(extract_glyph(crop))
        return masks

    # -------------------------------------------------------------- scoring
    def feature_scale(self, blur_ratio: float | None) -> float:
        if blur_ratio is None:
            return 1.0
        c = self.cfg
        return float(np.clip((c.max_blur - blur_ratio) / (c.max_blur - c.sharp_blur), 0.0, 1.0))

    def score_masks(self, masks: list, rotation: int = 0, feature_scale: float = 1.0) -> np.ndarray:
        """Score every mask against every letter. Returns M x 26 scores
        (best over fonts), -1 for empty cells. `rotation` = number of
        90-degree CCW turns applied to each glyph before matching."""
        M = len(masks)
        out = np.full((M, 26), -1.0, np.float32)
        idx = [i for i, mk in enumerate(masks) if mk is not None]
        if not idx:
            return out
        rot = [np.ascontiguousarray(np.rot90(masks[i], rotation)) for i in idx]
        G = np.stack([normalize_glyph(m).ravel() for m in rot])
        ncc = _znorm(G) @ self.T.T                                   # K x N
        if self.cfg.use_features and feature_scale > 0:
            c = self.cfg
            fs = feature_scale
            holes = np.array([count_holes(m) for m in rot])          # rotation-invariant
            asp = np.array([aspect_ratio(m) for m in rot])
            stm = np.array([stems(m) for m in rot])                   # K x 2
            # ASYMMETRIC: blur / low resolution can FILL a hole (B -> 0 holes)
            # but can never CREATE one. So "more holes than the template" is
            # strong evidence against it; "fewer holes" is only weak evidence.
            d = holes[:, None] - self.holes[None, :]
            ncc = ncc - fs * c.hole_weight * (np.maximum(d, 0) + c.missing_hole_factor * np.maximum(-d, 0))
            ncc = ncc - fs * c.aspect_weight * np.abs(np.log(asp[:, None] / self.aspect[None, :]))
            ncc = ncc - fs * c.stem_weight * np.abs(stm[:, None, :] - self.stems[None, :, :]).sum(-1)
        # best template of each letter
        per_letter = np.full((len(idx), 26), -np.inf, np.float32)
        for li in range(26):
            per_letter[:, li] = ncc[:, self.labels == li].max(axis=1)
        out[idx] = per_letter
        return out

    @staticmethod
    def to_readings(scores: np.ndarray) -> list[Reading]:
        res = []
        for s in scores:
            if s.max() <= -1.0:
                res.append(Reading("?", 0.0, 0.0, []))
                continue
            order = np.argsort(-s)[:3]
            top3 = [(LETTERS[i], float(s[i])) for i in order]
            res.append(Reading(top3[0][0], top3[0][1], top3[0][1] - top3[1][1], top3))
        return res

    # -------------------------------------------------------------- single glyph
    def read_mask(self, mask: np.ndarray | None) -> Reading:
        return self.to_readings(self.score_masks([mask]))[0]
