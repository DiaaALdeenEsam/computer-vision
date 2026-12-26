"""B2 experiment: free-path (Wasla) search.   python experiments/b2_path_experiment.py

 1. correctness : the planted path of every word is among the returned paths
 2. time        : 16x16 grid + 10 words, many random grids (budget: 1 frame = 66 ms at 15 FPS)
 3. false words : how often a word that is NOT planted is "found" in random letters
 4. end to end  : printed-like sheet -> grid -> reader -> path search -> AR drawing
 Results: results/b2_summary.json, results/b2_samples/*.png
"""

from __future__ import annotations

import json
import random
import statistics as st
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from make_test_sheet import render                                    # noqa: E402
from make_wasla_sheet import place_bent_words                         # noqa: E402

from ar_wordsearch.ar import ARRenderer                               # noqa: E402
from ar_wordsearch.path_search import PathSearch, turns               # noqa: E402
from ar_wordsearch.reader import LetterReader                         # noqa: E402
from ar_wordsearch.solver import PuzzleSolver                         # noqa: E402
from ar_wordsearch.tracker import PaperTracker                        # noqa: E402

OUT = ROOT / "results"
WORDS10 = ["CAMERA", "PIXEL", "VISION", "FILTER", "CORNER", "MATRIX", "KERNEL", "EDGE",
           "LAPLACE", "HOUGH"]


def ms(f, *a):
    t = time.perf_counter()
    r = f(*a)
    return r, (time.perf_counter() - t) * 1000


def correctness(n_grids=60):
    rng = random.Random(1)
    total = ok = 0
    extra = []
    for i in range(n_grids):
        n = rng.choice([8, 10, 12, 14, 16])
        grid, placed = place_bent_words(n, WORDS10, rng)
        letters = ["".join(r) for r in grid]
        res = PathSearch(letters).search(list(placed))
        for w, path in placed.items():
            total += 1
            paths = [tuple(p) for p in res[w]]
            ok += tuple(path) in paths
            extra.append(len(paths) - 1)
    return {"grids": n_grids, "words": total, "true_path_found": ok,
            "recall": round(ok / total, 4), "mean_extra_paths": round(st.mean(extra), 3),
            "max_extra_paths": max(extra)}


def timing(n_grids=200):
    rng = random.Random(2)
    t_all, nodes = [], []
    for _ in range(n_grids):
        grid, _ = place_bent_words(16, WORDS10, rng)
        ps = PathSearch(["".join(r) for r in grid])
        _, t = ms(ps.search, WORDS10)
        t_all.append(t)
        nodes.append(ps.stats.nodes)
    # worst case for backtracking: one repeated letter and words made of it
    runs = []
    for _ in range(9):                                   # median: one slow run is noise
        bad = PathSearch(["A" * 16] * 16)
        _, t = ms(bad.search, ["AAAAAA", "AAAAA", "AAAAAAA"])
        runs.append(t)
    t_bad = st.median(runs)
    t_all.sort()
    return {"grid": "16x16", "words": len(WORDS10), "runs": n_grids,
            "median_ms": round(st.median(t_all), 2), "p95_ms": round(t_all[int(0.95 * n_grids)], 2),
            "max_ms": round(t_all[-1], 2), "median_nodes": int(st.median(nodes)),
            "frame_budget_ms_at_15fps": 66.7,
            "worst_case_all_A": {"ms": round(t_bad, 1), "nodes": bad.stats.nodes,
                                 "truncated": bad.stats.truncated}}


def false_words(n_grids=300):
    """Random letters, the word is NOT planted: how often is it still 'found'?"""
    rng = random.Random(3)
    rows = {}
    for length in (4, 5, 6, 7):
        words = ["".join(rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ") for _ in range(length))
                 for _ in range(10)]
        hit = tests = 0
        for _ in range(n_grids):
            n = rng.choice([8, 12, 16])
            letters = ["".join(rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ") for _ in range(n))
                       for _ in range(n)]
            res = PathSearch(letters).search(words)
            for w in words:
                tests += 1
                hit += bool(res[w])
        rows[length] = {"tests": tests, "false_found": hit, "rate": round(hit / tests, 4)}
    return rows


def rotate(img, k):
    return np.rot90(img, k).copy() if k else img


def expected_cells(path, n, k):
    """Cells of a planted path as the tracker names them when the picture was turned
    by k * 90 degrees (np.rot90): the tracker's cell (0,0) is the corner nearest the
    image's top-left."""
    for _ in range(k):                         # one np.rot90: (r, c) -> (n-1-c, r)
        path = [(n - 1 - c, r) for r, c in path]
    return path


def end_to_end():
    rng = random.Random(3)
    grid, placed = place_bent_words(12, WORDS10[:8], rng)
    words = list(placed) + ["ZEBRA"]
    sheet = render(grid, words=words)
    sheet = cv2.cvtColor(sheet, cv2.COLOR_GRAY2BGR)
    h, w = sheet.shape[:2]
    # a camera-like view: smaller sheet, tilted, on a grey table
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[260, 120], [1050, 170], [1010, 690], [330, 640]])
    M = cv2.getPerspectiveTransform(src, dst)
    scene = cv2.warpPerspective(sheet, M, (1280, 760), borderValue=(90, 110, 130))
    reader = LetterReader()
    out_dir = OUT / "b2_samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = {}
    for name, img, k in [("flat", sheet, 0), ("tilted", scene, 0),
                         ("tilted_rot90", rotate(scene, 1), 1),
                         ("tilted_rot180", rotate(scene, 2), 2)]:
        tr = PaperTracker(PuzzleSolver(reader, words, [], free_path=True))
        ar = ARRenderer(words, free_path=True)
        o = None
        for _ in range(14):
            o = tr.update(img)
        row = {"state": o.state.name}
        if o.solution is not None:
            res = {wr.word: wr for wr in o.solution.words}
            planted_ok = 0
            for wd, true_path in placed.items():
                true_path = expected_cells(true_path, 12, k)
                got = [tuple(m.cells) for m in res[wd].matches] if res[wd].found else []
                planted_ok += any(tuple(true_path) == g or tuple(true_path[::-1]) == g
                                  for g in got)
            row.update(found=sum(r.found for r in o.solution.words), words=len(words),
                       true_paths_found=planted_ok, planted=len(placed),
                       zebra_found=res["ZEBRA"].found,
                       orientation_deg=o.solution.orientation * 90,
                       bent_words=sum(turns(list(res[wd].matches[0].cells)) > 0
                                      for wd in placed if res[wd].found),
                       search_ms=round(o.solution.time_ms, 1))
            cv2.imwrite(str(out_dir / f"{name}.png"), ar.render(img, o, 30.0))
            if ar.n_alternatives(o.solution) > 1:
                ar.next_alternative(o.solution)
                cv2.imwrite(str(out_dir / f"{name}_alt.png"), ar.render(img, o, 30.0))
        rows[name] = row
    return rows


def main():
    OUT.mkdir(exist_ok=True)
    summary = {"correctness": correctness(), "timing": timing(),
               "false_words": false_words(), "end_to_end": end_to_end()}
    (OUT / "b2_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
