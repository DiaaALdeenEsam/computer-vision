"""T5 experiments: AR projection accuracy, smoothing, occlusion, speed.

    python experiments/t5_ar_experiment.py

1. Projection accuracy = reprojection error at the grid corners: where the
   overlay canvas corners are DRAWN (pose after smoothing) vs where the grid
   corners REALLY are (ground truth of the synthetic video). Also at the
   cell centres (where the lines start/end).
2. Smoothing: jitter on a still paper (frame-to-frame motion of the drawn
   corners, should be 0) and lag on a moving paper, with and without the
   One-Euro filter.
3. Occlusion: share of the line pixels that land ON the hand, with no mask /
   cell mask / pixel mask; and share of the visible line removed by mistake.
4. Speed of the whole pipeline (T1-T5) per 1280x720 frame.
5. AR images of the two real examples (compare with the supplied solutions).

Frames are streamed (the T4 scenario generators): one 1280x720 frame in
memory at a time, so it runs in a few hundred MB.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from ar_wordsearch.ar import ARRenderer, build_overlay, occlusion_alpha, project_overlay  # noqa: E402
from ar_wordsearch.reader import LetterReader  # noqa: E402
from ar_wordsearch.search import load_words  # noqa: E402
from ar_wordsearch.solver import PuzzleSolver  # noqa: E402
from ar_wordsearch.tracker import PaperTracker, State  # noqa: E402
from t4_tracking_experiment import hand_at, nth_frame, sc_motion, sc_occlusion, sc_static  # noqa: E402
from video_synth import background, sheet_example1  # noqa: E402

OUT = ROOT / "results"
READER = LetterReader()


def aligned(found, truth):
    """Our corner order vs the truth order (cyclic shift)."""
    k = min(range(4), key=lambda k: np.linalg.norm(np.roll(found, k, 0) - truth, axis=1).mean())
    return np.roll(found, k, 0)


def cell_centres(corners, rows, cols):
    W, H = cols, rows
    Hm = cv2.getPerspectiveTransform(np.float32([[0, 0], [W, 0], [W, H], [0, H]]), np.float32(corners))
    c = np.float32([[x + 0.5, y + 0.5] for y in range(rows) for x in range(cols)])
    return cv2.perspectiveTransform(c.reshape(-1, 1, 2), Hm).reshape(-1, 2)


def projection_run(frames, words, smoothing):
    tr = PaperTracker(PuzzleSolver(READER, words))
    ar = ARRenderer(words, smoothing=smoothing)
    errs, cerrs, moves, prev = [], [], [], None
    for fr, tc, info in frames:
        o = tr.update(fr)
        ar.render(fr, o, 30.0, status_bar=False)
        if o.state == State.TRACK and ar.last_corners is not None and tc is not None:
            d = aligned(ar.last_corners, tc)
            errs.append(float(np.linalg.norm(d - tc, axis=1).mean()))
            n = o.grid.rows
            cerrs.append(float(np.linalg.norm(cell_centres(d, n, n) - cell_centres(tc, n, n), axis=1).mean()))
            if prev is not None:
                moves.append(float(np.linalg.norm(d - prev, axis=1).mean()))
            prev = d
        else:
            prev = None
    return {"corner_err_mean": round(float(np.mean(errs)), 3),
            "corner_err_p95": round(float(np.percentile(errs, 95)), 3),
            "corner_err_max": round(float(np.max(errs)), 3),
            "cell_centre_err_mean": round(float(np.mean(cerrs)), 3),
            "frame_to_frame_motion_mean": round(float(np.mean(moves)), 4),
            "frames": len(errs)}


def occlusion_run(frames, sheet):
    """Share of line pixels on the hand, for 3 masking modes, same tracking."""
    tr = PaperTracker(PuzzleSolver(READER, sheet.words))
    res = {m: {"on_hand": 0.0, "potential": 0.0, "lost_visible": 0.0, "visible": 0.0}
           for m in ("none", "cells", "pixels")}
    for i, (fr, tc, info) in enumerate(frames):
        o = tr.update(fr)
        cov = info.get("_cov")
        if o.state != State.TRACK or o.solution is None or cov is None or not cov.any():
            continue
        hand = hand_at(i)                          # same hand as drawn in the frame
        color, alpha = build_overlay(o.grid.rows, o.grid.cols, o.solution.words,
                                     {w: (255, 255, 255) for w in sheet.words}, 40, 1.0)
        base = None
        for mode in ("none", "cells", "pixels"):
            if mode == "none":
                a = alpha
            elif mode == "cells":
                occ = occlusion_alpha(o.occluded, 40)
                a = alpha if occ is None else alpha * occ
            else:
                occ = occlusion_alpha(o.occluded, 40, o.occlusion_pixels)
                a = alpha if occ is None else alpha * occ
            img = np.zeros(fr.shape[:2] + (3,), np.uint8)
            project_overlay(img, np.full_like(color, 255), a, o.grid.corners)
            drawn = img[..., 0].astype(np.float32) / 255
            if mode == "none":
                base = drawn
            on = hand > 127
            res[mode]["on_hand"] += float(drawn[on].sum())
            res[mode]["potential"] += float(base[on].sum())
            res[mode]["lost_visible"] += float((base - drawn)[~on].clip(0).sum())
            res[mode]["visible"] += float(base[~on].sum())
    return {m: {"line_on_hand_%": round(100 * v["on_hand"] / max(v["potential"], 1), 2),
                "visible_line_removed_%": round(100 * v["lost_visible"] / max(v["visible"], 1), 2)}
            for m, v in res.items()}


def main():
    OUT.mkdir(exist_ok=True)
    bg = background(1)
    ex1 = sheet_example1()
    summary = {}

    print("projection accuracy / smoothing ...")
    for name, scenario in (("static", sc_static), ("motion", sc_motion)):
        summary[f"projection_{name}"] = {          # each run renders its own frames
            "smoothed": projection_run(scenario(ex1, bg), ex1.words, True),
            "raw": projection_run(scenario(ex1, bg), ex1.words, False)}
        print(name, summary[f"projection_{name}"])

    print("occlusion ...")
    summary["occlusion"] = occlusion_run(sc_occlusion(ex1, bg), ex1)
    print(summary["occlusion"])

    print("speed ...")
    words, dups = load_words(ROOT / "data/examples/words.txt")
    tr = PaperTracker(PuzzleSolver(READER, words, dups))
    ar = ARRenderer(words)
    times = []
    for fr, tc, info in sc_motion(ex1, bg):
        t0 = time.perf_counter()
        o = tr.update(fr)
        ar.render(fr, o, 30.0)
        times.append((time.perf_counter() - t0) * 1000)
    summary["speed_T1_T5"] = {"ms_median": round(float(np.median(times)), 2),
                              "fps_median": round(1000 / float(np.median(times)), 1),
                              "ms_p95": round(float(np.percentile(times, 95)), 2),
                              "overlay_rebuilds": ar.rebuilds, "frames": len(times)}
    print(summary["speed_T1_T5"])

    print("examples ...")
    for name in ("example_1.png", "example_2.jpg"):
        img = cv2.imread(str(ROOT / "data/examples" / name))
        tr = PaperTracker(PuzzleSolver(READER, words, dups))
        ar = ARRenderer(words)
        for _ in range(12):
            o = tr.update(img)
        cv2.imwrite(str(OUT / f"t5_{Path(name).stem}_ar.png"), ar.render(img, o, 30.0))
        summary[f"example_{name}"] = {"state": o.state.value, "found": o.solution.n_found,
                                      "words": {w.word: w.status for w in o.solution.words}}
    cv2.imwrite(str(OUT / "t5_occlusion_frame.png"), nth_frame(sc_occlusion(ex1, bg), 150))

    (OUT / "t5_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
