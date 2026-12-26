"""T2 experiments: grid detection accuracy on synthetic scenes with ground truth.

    python experiments/t2_grid_experiment.py
    python experiments/t2_grid_experiment.py --images snapshots/   # + your snapshots

Measures, over grid size x rotation x tilt x distance:
  - detection rate and rows/cols accuracy
  - corner error (px) for 3 corner refinements: none / cornerSubPix / edge lines
  - false positives on frames WITHOUT a grid (text page, empty table)
  - time per frame of the grid stage
With --images it also runs the detector on real snapshots and saves an
annotated copy of each (no ground truth there: check them by eye).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from ar_wordsearch.grid import (GridConfig, GridDetector, draw_grid_overlay,  # noqa: E402
                                draw_warped_debug)
from ar_wordsearch.preprocess import Preprocessor  # noqa: E402
from synth import background, make_scene, text_page_scene  # noqa: E402


def corner_error(found: np.ndarray, true: np.ndarray) -> float:
    """Mean distance between corners, after the best cyclic alignment
    (our corner 0 is 'nearest to the image top-left', not the sheet's TL)."""
    return float(min(np.linalg.norm(np.roll(found, k, 0) - true, axis=1).mean()
                     for k in range(4)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", nargs="*")
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args()
    out = Path(args.out)
    (out / "t2_samples").mkdir(parents=True, exist_ok=True)

    pre = Preprocessor()
    dets = {m: GridDetector(GridConfig(refine=m)) for m in ("lines", "subpix", "none")}
    rows_out = []
    i = 0
    for size in (8, 10, 12, 14, 16):
        for angle in range(0, 360, 45):
            for tilt in (0.0, 0.2, 0.4):
                for fill in (0.4, 0.65, 0.95):
                    i += 1
                    frame, true, _ = make_scene(size, angle=angle + 7, tilt=tilt,
                                                fill=fill, seed=i)
                    data = pre(frame)
                    t0 = time.perf_counter()
                    res = dets["lines"].detect(data)
                    ms = (time.perf_counter() - t0) * 1000
                    h, w = frame.shape[:2]
                    visible = bool(np.all((true[:, 0] >= 5) & (true[:, 0] < w - 5) &
                                          (true[:, 1] >= 5) & (true[:, 1] < h - 5)))
                    row = {"size": size, "angle": angle + 7, "tilt": tilt, "fill": fill,
                           "grid_visible": visible,
                           "found": res.found, "rows": res.rows, "cols": res.cols,
                           "size_ok": res.found and res.rows == size and res.cols == size,
                           "time_ms": round(ms, 2), "reason": res.reason}
                    if res.found:
                        row["corner_err_lines"] = round(corner_error(res.corners, true), 3)
                        # cell size in the frame, to relate errors to the scale
                        row["cell_px_frame"] = round(float(np.linalg.norm(
                            true[1] - true[0]) / size), 1)
                        if i % 3 == 0:                 # comparison on a subset
                            for m in ("subpix", "none"):
                                r2 = dets[m].detect(data)
                                if r2.found:
                                    row[f"corner_err_{m}"] = round(corner_error(r2.corners, true), 3)
                    rows_out.append(row)
                    if i in (5, 77, 200):
                        vis = frame.copy()
                        draw_grid_overlay(vis, res)
                        cv2.imwrite(str(out / "t2_samples" / f"scene_{i}.png"), vis)
                        if res.found:
                            cv2.imwrite(str(out / "t2_samples" / f"warped_{i}.png"),
                                        draw_warped_debug(res, (5, 6)))

    negatives = []
    for s in range(10):
        for kind, frame in (("text_page", text_page_scene(s, angle=s * 20)),
                            ("empty_table", background(seed=s)),
                            ("blank_paper", make_scene(12, angle=s * 30, seed=s, blank=True)[0])):
            res = dets["lines"].detect(pre(frame))
            negatives.append({"kind": kind, "seed": s, "false_positive": res.found,
                              "reason": res.reason})

    keys = sorted({k for r in rows_out for k in r})
    rows_csv = rows_out
    with (out / "t2_grid.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows_csv)
    with (out / "t2_negatives.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(negatives[0].keys()))
        w.writeheader()
        w.writerows(negatives)

    def agg(rows, key):
        vals = [r[key] for r in rows if key in r]
        return {"mean": round(float(np.mean(vals)), 3), "median": round(float(np.median(vals)), 3),
                "max": round(float(np.max(vals)), 3), "n": len(vals)} if vals else None

    def rate(rows, cond):
        return round(sum(cond(r) for r in rows) / max(1, len(rows)), 4)

    hidden = [r for r in rows_out if not r["grid_visible"]]
    rows_out_all, rows_out = rows_out, [r for r in rows_out if r["grid_visible"]]
    summary = {
        "scenes": len(rows_out_all),
        "scenes_grid_partly_outside_frame": len(hidden),
        "rejected_when_partly_outside": rate(hidden, lambda r: not r["found"]),
        "scenes_grid_visible": len(rows_out),
        "detection_rate": rate(rows_out, lambda r: r["found"]),
        "size_accuracy": rate(rows_out, lambda r: r["size_ok"]),
        "size_accuracy_by_grid": {s: rate([r for r in rows_out if r["size"] == s],
                                          lambda r: r["size_ok"]) for s in (8, 10, 12, 14, 16)},
        "size_accuracy_by_tilt": {t: rate([r for r in rows_out if r["tilt"] == t],
                                          lambda r: r["size_ok"]) for t in (0.0, 0.2, 0.4)},
        "size_accuracy_by_fill": {f: rate([r for r in rows_out if r["fill"] == f],
                                          lambda r: r["size_ok"]) for f in (0.4, 0.65, 0.95)},
        "corner_error_px": {m: agg(rows_out, f"corner_err_{m}") for m in ("lines", "subpix", "none")},
        "time_ms": agg(rows_out, "time_ms"),
        "false_positive_rate": rate(negatives, lambda r: r["false_positive"]),
        "failures": [r for r in rows_out if not r["size_ok"]][:15],
    }

    if args.images:
        real = []
        for item in args.images:
            p = Path(item)
            files = sorted(list(p.glob("*.png")) + list(p.glob("*.jpg"))) if p.is_dir() else [p]
            for fp in files:
                frame = cv2.imdecode(np.fromfile(str(fp), np.uint8), cv2.IMREAD_COLOR)
                if frame is None:
                    continue
                res = dets["lines"].detect(pre(frame))
                vis = frame.copy()
                draw_grid_overlay(vis, res)
                cv2.imwrite(str(out / "t2_samples" / f"real_{fp.stem}.png"), vis)
                real.append({"image": fp.name, "found": res.found, "rows": res.rows,
                             "cols": res.cols, "score": round(res.score, 3), "reason": res.reason})
        summary["real_snapshots"] = real

    (out / "t2_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "failures"}, indent=2))
    print("failures (grid visible):", len([r for r in rows_out if not r["size_ok"]]))
    for r in summary["failures"]:
        print("  ", r)


if __name__ == "__main__":
    main()
