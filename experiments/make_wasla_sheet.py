"""B2: printable "Wasla" sheet - words that BEND (every next letter = any of the 8
neighbours, no cell used twice).

    python experiments/make_wasla_sheet.py --size 12 --out data/wasla_12.png

Writes the sheet, data/wasla_12.words.txt (the list + one word that is NOT in the grid)
and data/wasla_12.grid.txt (the true letters, for the tests / experiments).
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_test_sheet import render                      # noqa: E402

WORDS = ["CAMERA", "PIXEL", "VISION", "FILTER", "CORNER", "MATRIX", "KERNEL", "EDGE"]
NEIGH = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def random_walk(n, length, free, rng, tries=200):
    """A self-avoiding walk of `length` cells on the free cells; None if stuck."""
    for _ in range(tries):
        r, c = rng.randrange(n), rng.randrange(n)
        if (r, c) not in free:
            continue
        path = [(r, c)]
        while len(path) < length:
            opts = [(r + dr, c + dc) for dr, dc in NEIGH
                    if (r + dr, c + dc) in free and (r + dr, c + dc) not in path]
            if not opts:
                break
            r, c = rng.choice(opts)
            path.append((r, c))
        if len(path) == length:
            return path
    return None


def place_bent_words(n, words, rng):
    """Plant every word along a random self-avoiding path; words never share a cell
    (so the planted paths are unambiguous). Returns (grid, {word: path})."""
    grid = [[None] * n for _ in range(n)]
    free = {(r, c) for r in range(n) for c in range(n)}
    placed = {}
    for w in words:
        path = random_walk(n, len(w), free, rng)
        if path is None:
            continue
        for (r, c), ch in zip(path, w):
            grid[r][c] = ch
            free.discard((r, c))
        placed[w] = path
    for r in range(n):
        for c in range(n):
            if grid[r][c] is None:
                grid[r][c] = chr(rng.randrange(65, 91))
    return grid, placed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=12)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--out", default="data/wasla_12.png")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    grid, placed = place_bent_words(args.size, WORDS, rng)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    words = list(placed) + ["ZEBRA"]                    # ZEBRA is NOT in the grid
    cv2.imwrite(str(out), render(grid, words=words))
    out.with_suffix(".words.txt").write_text("\n".join(words) + "\n")
    out.with_suffix(".grid.txt").write_text("\n".join("".join(r) for r in grid) + "\n")
    print(f"saved {out}  ({args.size}x{args.size}), words: {words}")
    for w, p in placed.items():
        print(f"  {w:8s} {p}")


if __name__ == "__main__":
    main()
