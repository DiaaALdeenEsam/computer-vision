"""Reading accuracy on real photos (T1.8 live testing).

    python experiments/eval_snapshots.py --images snapshots/example_1 \
        --truth data/examples/example_1.grid.txt --words data/examples/words.txt

For every image: T2 (grid) + T3 (reader, orientation, search), compared with
the hand-typed letter grid. Reported per image: grid found, rows/cols,
letter accuracy, words found / false, orientation, edge blur ratio, and the
misread cells with their top-3 candidates.
Output: results/snapshots_eval.csv (one row per image) and .json (+ details).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ar_wordsearch.grid import GridDetector  # noqa: E402
from ar_wordsearch.preprocess import Preprocessor  # noqa: E402
from ar_wordsearch.reader import LetterReader  # noqa: E402
from ar_wordsearch.search import WordSearch, load_words  # noqa: E402
from ar_wordsearch.solver import PuzzleSolver  # noqa: E402

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def list_images(paths) -> list[Path]:
    out = []
    for p in map(Path, paths):
        if p.is_dir():
            out += sorted(q for q in p.rglob("*") if q.suffix.lower() in IMAGE_EXTS)
        elif p.suffix.lower() in IMAGE_EXTS:
            out.append(p)
    return out


def read_image(path: Path):
    # imdecode + fromfile: works with non-ASCII paths on Windows
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def evaluate_image(img, truth: list[str], words: list[str], pre=None, det=None, solver=None) -> dict:
    """T2 + T3 on one image, compared with the truth grid (list of row strings)."""
    pre = pre or Preprocessor()
    det = det or GridDetector()
    solver = solver or PuzzleSolver(LetterReader(), words)
    grid = det.detect(pre(img))
    row = {"grid_found": grid.found, "reason": grid.reason, "rows": grid.rows, "cols": grid.cols,
           "size_ok": False, "letter_acc": None, "orientation_deg": None, "blur_ratio": None,
           "words_true": None, "words_found": None, "words_false": None, "words_uncertain": None,
           "misread": []}
    if not grid.found:
        return row
    s = solver.solve(grid)
    true_found = {w for w in words if WordSearch(truth).find_exact(w)}
    claimed = {w.word for w in s.words if w.found}
    row.update(orientation_deg=s.orientation * 90, blur_ratio=round(float(s.blur_ratio), 3),
               words_true=len(true_found), words_found=len(claimed & true_found),
               words_false=len(claimed - true_found),
               words_uncertain=sum(w.status == "uncertain" for w in s.words))
    pred = np.array([list(r) for r in s.letters])
    tru = np.array([list(r) for r in truth])
    if pred.shape != tru.shape:
        return row
    row["size_ok"] = True
    row["letter_acc"] = round(float((pred == tru).mean()), 4)
    for r, c in zip(*np.nonzero(pred != tru)):
        rd = s.readings[r][c]
        row["misread"].append({"cell": [int(r), int(c)], "true": str(tru[r, c]), "read": rd.letter,
                               "top3": [[L, round(sc, 3)] for L, sc in rd.top3]})
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--images", nargs="+", required=True, help="image files or folders")
    ap.add_argument("--truth", required=True, help="letter grid, one row per line")
    ap.add_argument("--words", default=str(ROOT / "data" / "examples" / "words.txt"))
    ap.add_argument("--out", default=str(ROOT / "results" / "snapshots_eval"),
                    help="output path without extension (.csv and .json are written)")
    args = ap.parse_args(argv)

    truth = Path(args.truth).read_text().split()
    words, _ = load_words(args.words)
    files = list_images(args.images)
    if not files:
        sys.exit(f"no images in {args.images}")
    pre, det = Preprocessor(), GridDetector()
    solver = PuzzleSolver(LetterReader(), words)
    rows = []
    for f in files:
        img = read_image(f)
        r = {"image": str(f), **(evaluate_image(img, truth, words, pre, det, solver) if img is not None
                                 else {"grid_found": False, "reason": "unreadable file", "misread": []})}
        rows.append(r)
        print(f.name, {k: r.get(k) for k in ("grid_found", "rows", "cols", "letter_acc",
                                             "words_found", "words_false", "orientation_deg", "blur_ratio")})

    ok = [r for r in rows if r.get("size_ok")]
    summary = {
        "images": len(rows),
        "grid_found": sum(bool(r.get("grid_found")) for r in rows),
        "size_ok": len(ok),
        "letter_acc_mean": round(float(np.mean([r["letter_acc"] for r in ok])), 4) if ok else None,
        "letter_acc_min": min((r["letter_acc"] for r in ok), default=None),
        "words_found/true": f"{sum(r['words_found'] for r in ok)}/{sum(r['words_true'] for r in ok)}" if ok else None,
        "words_false": sum(r["words_false"] or 0 for r in rows if r.get("grid_found")),
        "misread_total": sum(len(r["misread"]) for r in rows),
        "truth": args.truth, "words": words,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["image", "grid_found", "reason", "rows", "cols", "size_ok", "letter_acc", "orientation_deg",
              "blur_ratio", "words_true", "words_found", "words_false", "words_uncertain", "misread"]
    with out.with_suffix(".csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({**r, "misread": " ".join(f"({m['cell'][0]},{m['cell'][1]}){m['true']}->{m['read']}"
                                                 f"[{'/'.join(f'{L}{s:.2f}' for L, s in m['top3'])}]"
                                                 for m in r["misread"])})
    out.with_suffix(".json").write_text(json.dumps({"summary": summary, "images": rows}, indent=2))
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
