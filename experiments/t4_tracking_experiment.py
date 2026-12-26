"""T4 experiments: tracking, state machine, voting, occlusion, limits.

    python experiments/t4_tracking_experiment.py [--sweeps] [--font sheet_font.ttf]

The generated 12x12 sheets use a font that is not a template font: Inter
Bold, or on Windows Segoe UI Bold (experiments/fonts.py), or --font.
Scenarios are generators: one frame in memory at a time.

Videos are synthetic (experiments/video_synth.py) so that the true corners,
letters and hand-covered cells are known in every frame.

Scenarios (tracker = full T4 pipeline):
  static        paper still 300 frames        -> % frames with full detection (<= 20 %)
  motion        rotate 180 deg + move + tilt  -> corner error, states, letters
  occlusion     a hand covers up to ~35 % of cells and leaves -> tracking kept?,
                occluded-cell detection, letters still right
  lighting      moving shadow + brightness from 100 % to 55 %
  fast_blur     fast shakes with motion blur  -> no letters read from blurred frames
  replace       a different sheet is put in place of the first -> detected, new words
  lost          paper leaves the image and comes back

Single-image sweeps (T2 + T3):
  cell size     scale the sheet down: smallest cell (px) with correct reading
  tilt          tilt the paper away from the camera: largest angle that works
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from ar_wordsearch.grid import GridDetector  # noqa: E402
from ar_wordsearch.preprocess import Preprocessor  # noqa: E402
from ar_wordsearch.reader import LetterReader  # noqa: E402
from ar_wordsearch.solver import PuzzleSolver  # noqa: E402
from ar_wordsearch.tracker import PaperTracker, State  # noqa: E402
from fonts import sheet_font  # noqa: E402
from video_synth import (background, cells_covered, hand_mask, pose_h, render,  # noqa: E402
                         sheet_example1, sheet_generated, true_corners)

OUT = ROOT / "results"
READER = LetterReader()


def corner_err(found, truth):
    return float(min(np.linalg.norm(np.roll(found, k, 0) - truth, axis=1).mean() for k in range(4)))


def letters_ok(sol, sheet):
    return sol is not None and sol.letters == sheet.grid


def run(name, frames, sheet_at, words, extra=None):
    """frames: list of (frame, true_corners or None, info dict)."""
    tr = PaperTracker(PuzzleSolver(READER, words))
    rows = []
    for i, (fr, tc, info) in enumerate(frames):
        t0 = time.perf_counter()
        o = tr.update(fr)
        ms = (time.perf_counter() - t0) * 1000
        r = {"i": i, "state": o.state.value, "ms": ms, "full_det": o.full_detection,
             "voted": o.voted, "blur": o.blur, "events": o.events, **info}
        if o.grid is not None and tc is not None:
            r["corner_err"] = corner_err(o.grid.corners, tc)
        sheet = sheet_at(i)
        r["letters_ok"] = letters_ok(o.solution, sheet) if o.solution is not None else None
        r["words"] = None if o.solution is None else o.solution.n_found
        if extra:
            extra(r, o, tr, i)
        rows.append(r)
    return rows, tr.stats


def summarize(rows, stats):
    err = [r["corner_err"] for r in rows if r.get("corner_err") is not None
           and r["state"] in ("READ", "TRACK", "LOCK")]
    states = {}
    for r in rows:
        states[r["state"]] = states.get(r["state"], 0) + 1
    return {"frames": len(rows),
            "states": states,
            "full_detection_frac": round(stats["full_detections"] / len(rows), 3),
            "votes": stats["votes"],
            "corner_err_mean": round(float(np.mean(err)), 3) if err else None,
            "corner_err_p95": round(float(np.percentile(err, 95)), 3) if err else None,
            "ms_median": round(float(np.median([r["ms"] for r in rows])), 1),
            "fps_median": round(1000 / float(np.median([r["ms"] for r in rows])), 1),
            "letters_ok_frac": round(float(np.mean([r["letters_ok"] for r in rows
                                                    if r["letters_ok"] is not None])), 3)
            if any(r["letters_ok"] is not None for r in rows) else None,
            "events": [f'{r["i"]}: {e}' for r in rows for e in r["events"]][:25]}


# ===================================================================== scenarios
def sc_static(sheet, bg):
    Hm = pose_h(sheet, height=0.8, angle=12, tilt_x=10)
    tc = true_corners(sheet, Hm)
    for i in range(300):
        yield render(sheet, Hm, bg, seed=i), tc, {}


def sc_motion(sheet, bg):
    for i in range(320):
        t = min(max((i - 40) / 220, 0), 1)
        Hm = pose_h(sheet, cx=640 + 130 * np.sin(2 * np.pi * t), cy=360 + 40 * np.sin(4 * np.pi * t),
                    height=0.8 + 0.12 * np.sin(2 * np.pi * t), angle=180 * t,
                    tilt_x=25 * np.sin(2 * np.pi * t), tilt_y=15 * np.sin(4 * np.pi * t))
        yield render(sheet, Hm, bg, seed=i), true_corners(sheet, Hm), {}


def hand_at(i, max_cover=1.0):
    """Hand mask of frame i of sc_occlusion (None = no hand).
    0-40 no hand | 40-100 hand slides in | 100-180 stays (moves a bit) | 180-240 out"""
    if i < 40 or i >= 240:
        return None
    if i < 100:
        p = (i - 40) / 60
    elif i < 180:
        p = 1.0
    else:
        p = 1 - (i - 180) / 60
    p *= max_cover
    cx = 1150 - 380 * p + (10 * np.sin(i / 6) if 100 <= i < 180 else 0)
    cy = 760 - 330 * p
    return hand_mask(cx, cy, 190, angle=-35)


def nth_frame(frames, n):
    return next(itertools.islice(frames, n, None))[0]


def sc_occlusion(sheet, bg, max_cover=1.0):
    """Hand comes in from the bottom-right, covers cells, stays, leaves."""
    Hm = pose_h(sheet, height=0.85, angle=-8, tilt_x=12)
    tc = true_corners(sheet, Hm)
    R = len(sheet.grid)
    for i in range(260):
        hand = hand_at(i, max_cover)
        fr = render(sheet, Hm, bg, hand=hand, seed=i)
        cov = cells_covered(sheet, Hm, hand, R, R) if hand is not None else np.zeros((R, R), bool)
        yield fr, tc, {"covered_frac": float(cov.mean()), "_cov": cov}


def sc_lighting(sheet, bg):
    Hm = pose_h(sheet, height=0.8, angle=5)
    tc = true_corners(sheet, Hm)
    for i in range(240):
        gain = 1.0 - 0.45 * min(i / 160, 1)
        shadow = (200 + 5 * i, 300 + 100 * np.sin(i / 30), 160, 0.55)
        yield render(sheet, Hm, bg, shadow=shadow, gain=gain, seed=i), tc, {"gain": gain}


def sc_fast_blur(sheet, bg):
    x = 640.0
    for i in range(240):
        shaking = 60 <= i < 140
        v = 28 * np.sin(i / 3) if shaking else 0.0
        x += v
        x = float(np.clip(x, 450, 830))
        Hm = pose_h(sheet, cx=x, height=0.8, angle=10)
        yield (render(sheet, Hm, bg, blur_vec=(abs(v), 0), seed=i), true_corners(sheet, Hm),
               {"blurred": abs(v) > 3})


def sc_replace(sheet_a, sheet_b, bg):
    Hm_a = pose_h(sheet_a, height=0.8, angle=6)
    Hm_b = pose_h(sheet_b, height=0.8, angle=6)
    for i in range(260):
        if i < 120:
            yield render(sheet_a, Hm_a, bg, seed=i), true_corners(sheet_a, Hm_a), {"sheet": "A"}
        else:   # the new sheet is put down in the same place (no motion, same size)
            yield render(sheet_b, Hm_b, bg, seed=i), true_corners(sheet_b, Hm_b), {"sheet": "B"}


def sc_lost(sheet, bg):
    for i in range(260):
        if i < 60:
            cx = 640
        elif i < 100:
            cx = 640 + (i - 60) * 30            # leaves to the right
        elif i < 150:
            cx = 2400                           # gone
        elif i < 190:
            cx = 2400 - (i - 150) * 44          # comes back
        else:
            cx = 640
        Hm = pose_h(sheet, cx=cx, height=0.8, angle=4)
        tc = true_corners(sheet, Hm)
        visible = bool(np.all((tc[:, 0] > 5) & (tc[:, 0] < 1275)))
        yield render(sheet, Hm, bg, seed=i), tc if visible else None, {"visible": visible}


# ======================================================================= sweeps
def sweep_cell_size(sheets, bg):
    pre, det = Preprocessor(), GridDetector()
    res = []
    for name, sheet in sheets.items():
        n = len(sheet.grid)
        for height in np.arange(0.9, 0.14, -0.05):
            Hm = pose_h(sheet, height=float(height), angle=7)
            tc = true_corners(sheet, Hm)
            cell = float(np.linalg.norm(tc[1] - tc[0]) / n)
            accs, words_ok = [], []
            for s in range(3):
                g = det.detect(pre(render(sheet, Hm, bg, seed=s)))
                if not g.found or (g.rows, g.cols) != (n, n):
                    accs.append(0.0)
                    words_ok.append(False)
                    continue
                sol = PuzzleSolver(READER, sheet.words).solve(g)
                accs.append(float(np.mean(np.array([list(r) for r in sol.letters]) ==
                                          np.array([list(r) for r in sheet.grid]))))
                words_ok.append(all_words_right(sol, sheet))
            res.append({"sheet": name, "cell_px": round(cell, 1), "letter_acc": round(float(np.mean(accs)), 4),
                        "all_words_right": all(words_ok)})
    return res


def sweep_tilt(sheets, bg):
    pre, det = Preprocessor(), GridDetector()
    res = []
    for name, sheet in sheets.items():
        n = len(sheet.grid)
        for axis in ("tilt_x", "tilt_y"):
            for ang in range(0, 81, 5):
                Hm = pose_h(sheet, height=0.75, angle=5, **{axis: float(ang)})
                g = det.detect(pre(render(sheet, Hm, bg, seed=ang)))
                acc, words, ok = 0.0, 0, False
                if g.found and (g.rows, g.cols) == (n, n):
                    sol = PuzzleSolver(READER, sheet.words).solve(g)
                    acc = float(np.mean(np.array([list(r) for r in sol.letters]) ==
                                        np.array([list(r) for r in sheet.grid])))
                    words, ok = sol.n_found, all_words_right(sol, sheet)
                res.append({"sheet": name, "axis": axis, "tilt_deg": ang, "found": g.found,
                            "letter_acc": round(acc, 4), "words": words, "all_words_right": ok})
    return res


def all_words_right(sol, sheet) -> bool:
    """Every word that is in the grid found, and no word that is not."""
    from ar_wordsearch.search import WordSearch
    truth = {w for w in sheet.words if WordSearch(sheet.grid).find_exact(w)}
    return {w.word for w in sol.words if w.found} == truth


def limit(rows, key, ok=lambda r: r["all_words_right"], smaller_is_harder=True):
    """Hardest value that still works (all words right), per sheet; all
    easier values must work too."""
    out = {}
    for name in sorted({r["sheet"] for r in rows}):
        sel = sorted([r for r in rows if r["sheet"] == name], key=lambda r: r[key],
                     reverse=smaller_is_harder)
        best = None
        for r in sel:
            if not ok(r):
                break
            best = r[key]
        out[name] = best
    return out


# ========================================================================= main
def main(argv=None):
    OUT.mkdir(exist_ok=True)
    ap = argparse.ArgumentParser(description="T4 tracking experiments")
    ap.add_argument("--sweeps", action="store_true", help="only the cell-size and tilt sweeps (faster)")
    ap.add_argument("--font", help="font file for the generated sheets (default: experiments/fonts.py)")
    args = ap.parse_args(argv)
    font_name, font = sheet_font(args.font)
    if args.sweeps:
        bg = background(1)
        sheets = {"example_1 (10x10, Arial-like)": sheet_example1(),
                  f"generated 12x12 ({font_name})": sheet_generated(12, seed=5, font_path=font)}
        cs, tl = sweep_cell_size(sheets, bg), sweep_tilt(sheets, bg)
        res = {"smallest_cell_px_all_words": limit(cs, "cell_px"),
               "smallest_cell_px_letters_99pct": limit(cs, "cell_px", ok=lambda r: r["letter_acc"] >= 0.99),
               "max_tilt_deg_all_words": {ax: limit([r for r in tl if r["axis"] == ax], "tilt_deg",
                                                    smaller_is_harder=False) for ax in ("tilt_x", "tilt_y")},
               "cell_size_sweep": cs, "tilt_sweep": tl}
        (OUT / "t4_sweeps.json").write_text(json.dumps(res, indent=2))
        print(json.dumps({k: v for k, v in res.items() if "sweep" not in k}, indent=2))
        for r in cs:
            print(r)
        return
    bg = background(1)
    ex1 = sheet_example1()
    gen_a = sheet_generated(12, seed=5, font_path=font)
    gen_b = sheet_generated(12, seed=9, font_path=font)
    summary = {"generated_sheet_font": font_name}

    print("static ...")
    rows, st = run("static", sc_static(ex1, bg), lambda i: ex1, ex1.words)
    summary["static"] = summarize(rows, st)

    print("motion ...")
    rows, st = run("motion", sc_motion(ex1, bg), lambda i: ex1, ex1.words)
    summary["motion"] = summarize(rows, st)

    print("occlusion ...")
    occ_stats = {"tp": 0, "fp": 0, "fn": 0}
    lost_during_hand = []

    def occ_extra(r, o, tr, i):
        cov = r.pop("_cov", None)
        if o.occluded is not None and cov is not None and o.state == State.TRACK:
            pred = o.occluded
            occ_stats["tp"] += int((pred & cov).sum())
            occ_stats["fp"] += int((pred & ~cov).sum())
            occ_stats["fn"] += int((~pred & cov).sum())
        if r["covered_frac"] > 0 and o.state not in (State.TRACK,):
            lost_during_hand.append((i, o.state.value))
    rows, st = run("occlusion", sc_occlusion(ex1, bg), lambda i: ex1, ex1.words, occ_extra)
    s = summarize(rows, st)
    s["max_covered_frac"] = round(max(r["covered_frac"] for r in rows), 3)
    p = occ_stats["tp"] / max(1, occ_stats["tp"] + occ_stats["fp"])
    rc = occ_stats["tp"] / max(1, occ_stats["tp"] + occ_stats["fn"])
    s["occluded_cells_precision"], s["occluded_cells_recall"] = round(p, 3), round(rc, 3)
    s["frames_not_tracking_while_hand"] = len(lost_during_hand)
    err_hand = [r["corner_err"] for r in rows if r["covered_frac"] > 0 and "corner_err" in r]
    s["corner_err_with_hand_mean"] = round(float(np.mean(err_hand)), 3) if err_hand else None
    summary["occlusion"] = s
    cv2.imwrite(str(OUT / "t4_occlusion_frame.png"), nth_frame(sc_occlusion(ex1, bg), 150))

    # heavier hand: how much cover before tracking is lost?
    heavy = {}
    for cover in (1.3, 1.6, 1.9):
        rows, st = run("occl", sc_occlusion(ex1, bg, cover), lambda i: ex1, ex1.words,
                       lambda r, o, tr, i: r.pop("_cov", None))
        heavy[f"max_cover {max(r['covered_frac'] for r in rows):.0%}"] = {
            "frames_not_TRACK_with_hand": sum(1 for r in rows if r["covered_frac"] > 0 and r["state"] != "TRACK"),
            "corner_err_mean": summarize(rows, st)["corner_err_mean"]}
    summary["occlusion_heavier"] = heavy

    print("lighting ...")
    rows, st = run("lighting", sc_lighting(ex1, bg), lambda i: ex1, ex1.words)
    summary["lighting"] = summarize(rows, st)

    print("fast blur ...")
    rows, st = run("blur", sc_fast_blur(ex1, bg), lambda i: ex1, ex1.words)
    s = summarize(rows, st)
    s["votes_from_blurred_frames"] = sum(1 for r in rows if r["voted"] and r["blurred"])
    s["blurred_frames"] = sum(1 for r in rows if r["blurred"])
    summary["fast_blur"] = s

    print("replace ...")
    rows, st = run("replace", sc_replace(gen_a, gen_b, bg), lambda i: gen_a if i < 120 else gen_b,
                   gen_a.words)
    s = summarize(rows, st)
    after = [r for r in rows if r["i"] >= 120]
    first_ok = next((r["i"] for r in after if r["letters_ok"]), None)
    s["frames_until_new_letters"] = None if first_ok is None else first_ok - 120
    s["letters_ok_at_end"] = rows[-1]["letters_ok"]
    summary["replace"] = s

    print("lost ...")
    rows, st = run("lost", sc_lost(ex1, bg), lambda i: ex1, ex1.words)
    s = summarize(rows, st)
    back = next((r["i"] for r in rows if r["i"] >= 150 and r["state"] == "TRACK"), None)
    s["back_to_TRACK_at"] = back
    s["re_read_needed"] = any("different paper" in e for r in rows for e in r["events"])
    summary["lost"] = s

    print("sweeps ...")
    sheets = {"example_1 (10x10, Arial-like)": ex1, f"generated 12x12 ({font_name})": gen_a}
    cs = sweep_cell_size(sheets, bg)
    tl = sweep_tilt(sheets, bg)
    summary["smallest_cell_px_all_words"] = limit(cs, "cell_px")
    summary["smallest_cell_px_letters_99pct"] = limit(cs, "cell_px", ok=lambda r: r["letter_acc"] >= 0.99)
    summary["cell_size_sweep"] = cs
    summary["max_tilt_deg_all_words"] = {
        ax: limit([r for r in tl if r["axis"] == ax], "tilt_deg", smaller_is_harder=False)
        for ax in ("tilt_x", "tilt_y")}
    summary["tilt_sweep"] = tl

    (OUT / "t4_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    short = {k: v for k, v in summary.items() if k not in ("cell_size_sweep", "tilt_sweep")}
    print(json.dumps(short, indent=2, default=str))


if __name__ == "__main__":
    main()
