"""Generate a printable Word Search sheet (PNG) + its words.txt.

    python experiments/make_test_sheet.py --size 12 --out data/sheet_12.png

Used (a) to print and hold in front of the camera, and (b) as a CLEAN
reference image for the T1 experiments (we know exactly what it looks like,
so we can add noise/blur on purpose and measure how much a filter recovers).
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import numpy as np

DIRS = [(0, 1), (1, 0), (1, 1), (-1, 1), (0, -1), (-1, 0), (-1, -1), (1, -1)]
DEFAULT_WORDS = ["CAMERA", "PIXEL", "VISION", "FILTER", "CORNER",
                 "MATRIX", "NOISE", "EDGE", "WARP", "TRACK"]
FONTS = [cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX]


def place_words(n, words, rng):
    grid = [[None] * n for _ in range(n)]
    placed = []
    for word in words:
        if len(word) > n:
            continue
        for _ in range(500):
            dr, dc = rng.choice(DIRS)
            r, c = rng.randrange(n), rng.randrange(n)
            cells = [(r + dr * i, c + dc * i) for i in range(len(word))]
            if all(0 <= rr < n and 0 <= cc < n and grid[rr][cc] in (None, ch)
                   for (rr, cc), ch in zip(cells, word)):
                for (rr, cc), ch in zip(cells, word):
                    grid[rr][cc] = ch
                placed.append(word)
                break
    for r in range(n):
        for c in range(n):
            if grid[r][c] is None:
                grid[r][c] = chr(rng.randrange(65, 91))
    return grid, placed


def render_sheet(grid, cell=70, margin=60, frame=8, font=cv2.FONT_HERSHEY_SIMPLEX,
                 title="WORD SEARCH", words=None, font_path=None):
    """Draw the sheet. Returns (image, inner_corners).

    inner_corners = the 4 corners of the letter area (= inner edge of the
    black frame), order TL, TR, BR, BL. They are the ground truth for T2.
    """
    rows, cols = len(grid), len(grid[0])
    gw, gh = cols * cell, rows * cell
    words_h = 50 if words else 0
    H = gh + 2 * frame + 2 * margin + 60 + words_h
    W = gw + 2 * frame + 2 * margin
    img = np.full((H, W), 255, np.uint8)
    cv2.putText(img, title, (margin, 45), cv2.FONT_HERSHEY_DUPLEX, 1.2, 0, 2, cv2.LINE_AA)
    x0, y0 = margin + frame, margin + 60 + frame          # top-left of letter area
    # frame = black rectangle, then white letter area on top of it
    cv2.rectangle(img, (x0 - frame, y0 - frame), (x0 + gw + frame - 1, y0 + gh + frame - 1), 0, -1)
    cv2.rectangle(img, (x0, y0), (x0 + gw - 1, y0 + gh - 1), 255, -1)
    if font_path:   # TrueType font (needs Pillow; only for experiments)
        from PIL import Image, ImageDraw, ImageFont
        pil = Image.fromarray(img)
        d = ImageDraw.Draw(pil)
        f = ImageFont.truetype(str(font_path), int(cell * 0.6))
        try:                      # variable fonts default to their THINNEST weight
            f.set_variation_by_name("Bold")
        except Exception:
            pass
        for r in range(rows):
            for c in range(cols):
                ch = grid[r][c]
                bx0, by0, bx1, by1 = d.textbbox((0, 0), ch, font=f)
                cx = x0 + c * cell + cell / 2
                cy = y0 + r * cell + cell / 2
                d.text((cx - (bx1 - bx0) / 2 - bx0, cy - (by1 - by0) / 2 - by0), ch, font=f, fill=0)
        img = np.array(pil)
    scale = cell / 50.0
    thick = max(2, cell // 14)            # bold letters, like printed puzzles
    for r in range(rows) if not font_path else []:
        for c in range(cols):
            ch = grid[r][c]
            (tw, th), _ = cv2.getTextSize(ch, font, scale, thick)
            cx = x0 + c * cell + cell // 2
            cy = y0 + r * cell + cell // 2
            cv2.putText(img, ch, (cx - tw // 2, cy + th // 2), font, scale, 0, thick, cv2.LINE_AA)
    if words:   # printed word list under the grid (must be ignored by T2)
        cv2.putText(img, "  ".join(words), (margin, y0 + gh + frame + 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, 0, 2, cv2.LINE_AA)
    corners = np.float32([[x0, y0], [x0 + gw, y0], [x0 + gw, y0 + gh], [x0, y0 + gh]])
    return img, corners


def render(grid, **kw):
    """Image only (kept for the T1 experiment)."""
    return render_sheet(grid, **kw)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=12)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="data/sheet_12.png")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    grid, placed = place_words(args.size, DEFAULT_WORDS, rng)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    words = placed[:8] + ["ZEBRA"]            # one word that is NOT in the grid
    cv2.imwrite(str(out), render(grid, words=words))
    (out.parent / "words.txt").write_text("\n".join(words) + "\n")
    (out.with_suffix(".grid.txt")).write_text("\n".join("".join(r) for r in grid) + "\n")
    print(f"saved {out}  ({args.size}x{args.size}), words: {words}")


if __name__ == "__main__":
    main()
