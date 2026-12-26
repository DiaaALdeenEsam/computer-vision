"""T3 experiments: letter reading, similar letters, orientation, word search.

    python experiments/t3_reader_experiment.py
    python experiments/t3_reader_experiment.py --font a.ttf --font b.otf   # own held-out fonts

Data
  A. the two real examples (data/examples) x 12 rotations x 5 conditions
     (clean, noise, motion blur, uneven light, half size)
  B. synthetic sheets printed with fonts that are NOT in the templates
     (Inter, Fira Sans, Roboto, Open Sans, Montserrat, OpenCV Hershey;
     on Windows: Segoe UI, Calibri, Trebuchet, Candara, Bahnschrift - see
     experiments/fonts.py; the fonts really used are listed in the summary)

For every image: grid (T2) -> solver (T3), with and without the second
features (holes / aspect / stems). Measured:
  - letter accuracy + confusion matrix (results/t3_confusion.csv/.png)
  - orientation chosen correctly (reading = ground truth grid)
  - words: correct / missed / FALSE (claimed but not in the grid)
  - errors with their top-3 candidates (results/t3_errors.png)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from ar_wordsearch.grid import GridDetector  # noqa: E402
from ar_wordsearch.preprocess import (Preprocessor, add_motion_blur,  # noqa: E402
                                      add_uneven_illumination)
from ar_wordsearch.reader import LETTERS, LetterReader, ReaderConfig  # noqa: E402
from ar_wordsearch.search import WordSearch, load_words  # noqa: E402
from ar_wordsearch.solver import PuzzleSolver  # noqa: E402
from fonts import held_out_fonts  # noqa: E402
from synth import make_scene  # noqa: E402

EX = ROOT / "data" / "examples"
OUT = ROOT / "results"
SYMBOLS = LETTERS + "?"


def conditions(img):
    gray_light = lambda im: cv2.merge([add_uneven_illumination(ch, 0.6) for ch in cv2.split(im)])  # noqa: E731
    yield "clean", img
    yield "noise", np.clip(img + np.random.default_rng(0).normal(0, 12, img.shape), 0, 255).astype(np.uint8)
    yield "motion_blur", add_motion_blur(img, 7, 30)
    yield "uneven_light", gray_light(img)
    yield "half_size", cv2.resize(cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA),
                                  (img.shape[1], img.shape[0]))


def build_cases(fonts: dict):
    """(name, image, truth_grid, words)"""
    words, _ = load_words(EX / "words.txt")
    for img_name, grid_name in (("example_1.png", "example_1.grid.txt"),
                                ("example_2.jpg", "example_2.grid.txt")):
        img = cv2.imread(str(EX / img_name))
        truth = (EX / grid_name).read_text().split()
        if img.shape[0] > img.shape[1]:            # portrait scan -> camera-like frame
            s = 680 / img.shape[0]
            small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            canvas = np.full((720, 1280, 3), (70, 100, 130), np.uint8)
            y0, x0 = (720 - small.shape[0]) // 2, (1280 - small.shape[1]) // 2
            canvas[y0:y0 + small.shape[0], x0:x0 + small.shape[1]] = small
            img = canvas
        h, w = img.shape[:2]
        for ang in range(0, 360, 30):
            M = cv2.getRotationMatrix2D((w / 2, h / 2), ang + 3, 0.85)
            rot = cv2.warpAffine(img, M, (w, h), borderValue=(70, 100, 130))
            for cond, im in conditions(rot):
                yield f"{img_name}|rot{ang + 3}|{cond}", "real", im, truth, words
    for fi, (font, path) in enumerate(fonts.items()):
        for s in range(4):
            seed = 100 + fi * 10 + s
            rng = np.random.default_rng(seed)
            frame, _, grid, placed = make_scene(int(rng.integers(8, 17)), angle=float(rng.uniform(0, 360)),
                                                tilt=float(rng.uniform(0, 0.3)), fill=0.7,
                                                seed=seed, font_path=path, with_words=True)
            truth = ["".join(r) for r in grid]
            yield f"{font}|seed{seed}", "held_out_font", frame, truth, placed[:8] + ["ROBOT"]


def evaluate(solver, reader, grid, truth, words, errors, case):
    s = solver.solve(grid)
    pred = np.array([list(r) for r in s.letters])
    tru = np.array([list(r) for r in truth])
    if pred.shape != tru.shape:
        return None
    correct_orient = float((pred == tru).mean()) > 0.5
    true_found = {w for w in words if WordSearch(truth).find_exact(w)}
    claimed = {w.word for w in s.words if w.found}
    row = {"letter_acc": float((pred == tru).mean()), "orientation_ok": correct_orient,
           "words_true": len(true_found), "words_correct": len(claimed & true_found),
           "words_missed": len(true_found - claimed), "words_false": len(claimed - true_found),
           "uncertain": sum(w.status == "uncertain" for w in s.words), "time_ms": s.time_ms,
           "pairs": list(zip(tru.ravel(), pred.ravel()))}
    if errors is not None and correct_orient:
        R, C = grid.rows, grid.cols
        masks = reader.cell_glyphs(grid.warped_bin, R, C, grid.cell_px)
        idx = np.rot90(np.arange(R * C).reshape(R, C), s.orientation)
        for r, c in zip(*np.nonzero(pred != tru)):
            m = masks[idx[r, c]]
            if m is not None:
                m = np.rot90(m, s.orientation)
            errors.append((case, tru[r, c], s.readings[r][c], m))
    return row


def error_montage(errors, path, n=20):
    tiles = []
    for case, true, rd, m in errors[:n]:
        tile = np.full((120, 300), 255, np.uint8)
        if m is not None:
            g = cv2.resize(255 - m, (int(80 * m.shape[1] / max(m.shape)), int(80 * m.shape[0] / max(m.shape))),
                           interpolation=cv2.INTER_NEAREST)
            tile[10:10 + g.shape[0], 10:10 + g.shape[1]] = g
        cv2.putText(tile, f"true {true}  read {rd.letter}", (100, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, 0, 1)
        for i, (L, sc) in enumerate(rd.top3):
            cv2.putText(tile, f"{i + 1}. {L} {sc:.2f}", (100, 55 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 60, 1)
        cv2.rectangle(tile, (0, 0), (299, 119), 180, 1)
        tiles.append(tile)
    if not tiles:
        return
    while len(tiles) % 4:
        tiles.append(np.full((120, 300), 255, np.uint8))
    cv2.imwrite(str(path), np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))


def confusion_png(cm, path):
    n = len(SYMBOLS)
    cell = 22
    img = np.full(((n + 1) * cell, (n + 1) * cell, 3), 255, np.uint8)
    rows = cm.sum(axis=1, keepdims=True)
    norm = np.where(rows > 0, cm / np.maximum(rows, 1), 0)
    for i in range(n):
        cv2.putText(img, SYMBOLS[i], (4, (i + 2) * cell - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        cv2.putText(img, SYMBOLS[i], ((i + 1) * cell + 5, cell - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        for j in range(n):
            v = norm[i, j]
            if cm[i, j] == 0:
                continue
            color = (int(255 * (1 - v)), int(255 * (1 - v)), 255) if i != j else \
                    (int(255 * (1 - v)), 200, int(255 * (1 - v)))
            x, y = (j + 1) * cell, (i + 1) * cell
            cv2.rectangle(img, (x, y), (x + cell - 1, y + cell - 1), color, -1)
            if i != j:
                cv2.putText(img, str(cm[i, j]), (x + 2, y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1)
    cv2.imwrite(str(path), cv2.resize(img, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_NEAREST))


def main(argv=None):
    ap = argparse.ArgumentParser(description="T3 reader experiments")
    ap.add_argument("--font", action="append", default=[],
                    help="held-out font file (repeat); default: experiments/fonts.py list")
    args = ap.parse_args(argv)
    fonts = held_out_fonts(args.font)
    OUT.mkdir(exist_ok=True)
    pre, det = Preprocessor(), GridDetector()
    readers = {"with_features": LetterReader(),
               "template_only": LetterReader(ReaderConfig(use_features=False))}
    rows, errors = [], []
    cm = {k: np.zeros((27, 27), int) for k in readers}
    for case, kind, img, truth, words in build_cases(fonts):
        grid = det.detect(pre(img))
        if not grid.found:
            rows.append({"case": case, "kind": kind, "variant": "-", "grid_found": False})
            continue
        for variant, reader in readers.items():
            solver = PuzzleSolver(reader, words)
            r = evaluate(solver, reader, grid, truth, words,
                         errors if variant == "with_features" else None, case)
            if r is None:
                rows.append({"case": case, "kind": kind, "variant": variant, "grid_found": True,
                             "size_ok": False})
                continue
            for t, p in r.pop("pairs"):
                cm[variant][SYMBOLS.index(t), SYMBOLS.index(p)] += 1
            rows.append({"case": case, "kind": kind, "variant": variant, "grid_found": True,
                         "size_ok": True, **{k: (round(v, 4) if isinstance(v, float) else v)
                                             for k, v in r.items()}})
        print(case, {k: rows[-1].get(k) for k in ("letter_acc", "words_correct", "words_false")})

    keys = sorted({k for r in rows for k in r})
    with (OUT / "t3_cases.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    with (OUT / "t3_confusion.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["true\\read"] + list(SYMBOLS))
        for i, s in enumerate(SYMBOLS):
            w.writerow([s] + list(cm["with_features"][i]))
    confusion_png(cm["with_features"], OUT / "t3_confusion.png")
    error_montage(errors, OUT / "t3_errors.png")

    def summ(sel):
        sel = [r for r in sel if r.get("size_ok")]
        if not sel:
            return {}
        return {"cases": len(sel),
                "letter_acc": round(float(np.mean([r["letter_acc"] for r in sel])), 4),
                "orientation_ok": round(float(np.mean([r["orientation_ok"] for r in sel])), 4),
                "words_correct/true": f"{sum(r['words_correct'] for r in sel)}/{sum(r['words_true'] for r in sel)}",
                "words_false": sum(r["words_false"] for r in sel),
                "words_uncertain": sum(r["uncertain"] for r in sel),
                "solve_ms_median": round(float(np.median([r["time_ms"] for r in sel])), 1)}

    def pairs(c, n=10):
        off = [(int(c[i, j] + c[j, i]), SYMBOLS[i] + "/" + SYMBOLS[j])
               for i in range(27) for j in range(i + 1, 27) if c[i, j] + c[j, i] > 0]
        return dict((p, k) for k, p in sorted(off, reverse=True)[:n])

    summary = {"grid_not_found": sum(1 for r in rows if not r.get("grid_found"))}
    for variant in readers:
        for kind in ("real", "held_out_font"):
            summary[f"{variant}|{kind}"] = summ([r for r in rows if r["variant"] == variant
                                                 and r["kind"] == kind])
        summary[f"{variant}|most_confused_pairs"] = pairs(cm[variant])
    conds = sorted({r["case"].split("|")[-1] for r in rows if r.get("kind") == "real"})
    summary["with_features|real_by_condition"] = {
        c: summ([r for r in rows if r["variant"] == "with_features" and r["kind"] == "real"
                 and r["case"].endswith("|" + c)]).get("letter_acc") for c in conds}
    summary["held_out_fonts_used"] = {f: p for f, p in fonts.items()}
    summary["with_features|held_out_by_font"] = {
        f: summ([r for r in rows if r["variant"] == "with_features" and r["case"].startswith(f + "|")]
                ).get("letter_acc") for f in fonts}
    summary["errors_analysed"] = [{"case": c, "true": t, "read": rd.letter,
                                   "top3": [(L, round(s, 3)) for L, s in rd.top3]}
                                  for c, t, rd, _ in errors[:15]]
    (OUT / "t3_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
