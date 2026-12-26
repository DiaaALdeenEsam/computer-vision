"""T1 experiments: noise filters, thresholds, motion blur.

    python experiments/t1_preprocessing_experiment.py                # generated sheet
    python experiments/t1_preprocessing_experiment.py --images snapshots/

Idea: start from a CLEAN image, damage it on purpose in a known way, apply
each method, and compare the result to the clean original.

  Exp 1  noise (Gaussian / salt&pepper)  x  filter (Gaussian/Median/Bilateral)
         -> PSNR, time per 1280x720 frame, ink-F1 after thresholding
  Exp 2  uneven lighting  x  threshold (Otsu / Adaptive / CLAHE / BG-norm)
         -> ink-F1
  Exp 3  synthetic motion blur (length, angle)
         -> sharpness score, PSNR, ink-F1

  Exp 4  noise x filter -> READING accuracy with the T3 reader (letters
         compared with the truth grid; generated sheet + the 2 examples)

ink-F1 compares the binary image to the binary of the clean image (1.0 =
same pixels are ink). Exp 4 measures the real reading accuracy.

Outputs go to results/: CSV per experiment + t1_summary.json + sample images.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from ar_wordsearch import preprocess as P          # noqa: E402
from make_test_sheet import DEFAULT_WORDS, place_words, render  # noqa: E402

FILTER_CONFIGS = [("none", 0), ("gaussian", 3), ("gaussian", 5), ("median", 3),
                  ("median", 5), ("bilateral", 5), ("bilateral", 9)]
NOISES = [("gaussian_s15", lambda g: P.add_gaussian_noise(g, 15)),
          ("gaussian_s30", lambda g: P.add_gaussian_noise(g, 30)),
          ("salt_pepper_5%", lambda g: P.add_salt_pepper(g, 0.05))]


def load_clean_images(args) -> list[tuple[str, np.ndarray]]:
    if args.images:
        paths = []
        for item in args.images:
            p = Path(item)
            paths += sorted(p.glob("*.png")) + sorted(p.glob("*.jpg")) if p.is_dir() else [p]
        imgs = []
        for p in paths:
            img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                imgs.append((p.name, img))
        return imgs
    # no images given: generate a clean sheet, scaled so a cell is ~38 px
    # (about what a 12x12 grid looks like in a 720p camera frame)
    grid, _ = place_words(12, DEFAULT_WORDS, random.Random(1))
    sheet = render(grid)
    sheet = cv2.resize(sheet, None, fx=0.55, fy=0.55, interpolation=cv2.INTER_AREA)
    return [("generated_sheet_12x12", sheet)]


def ground_truth(clean: np.ndarray) -> np.ndarray:
    """Ink mask of the CLEAN image with a plain fixed threshold. The clean
    image is (almost) pure black-on-white, so this is a neutral reference that
    favours none of the methods being compared."""
    return np.where(clean < 128, 255, 0).astype(np.uint8)


def time_ms(fn, img, repeats=15) -> float:
    fn(img)                                   # warm-up
    t = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn(img)
        t.append((time.perf_counter() - t0) * 1000)
    return float(np.median(t))


def exp_filters(images, frame_720p, samples_dir):
    rows = []
    for name, clean in images:
        ref_bin = ground_truth(clean)
        for noise_name, noise_fn in NOISES:
            noisy = noise_fn(clean)
            for method, k in FILTER_CONFIGS:
                out = P.denoise(noisy, method, k) if method != "none" else noisy
                rows.append({
                    "image": name, "noise": noise_name,
                    "filter": f"{method}{k if k else ''}",
                    "psnr_db": round(P.psnr(clean, out), 2),
                    "ink_f1": round(P.ink_f1(ref_bin, P.binarize_adaptive(out)), 4),
                })
                if name == images[0][0]:
                    cv2.imwrite(str(samples_dir / f"filter_{noise_name}_{method}{k}.png"), out)
    # timing on a real-size frame (1280x720) - same for every image
    timing = {}
    for method, k in FILTER_CONFIGS:
        if method == "none":
            continue
        timing[f"{method}{k}"] = round(time_ms(lambda g: P.denoise(g, method, k), frame_720p), 3)
    for r in rows:
        r["time_ms_720p"] = timing.get(r["filter"], 0.0)
    return rows, timing


def reading_cases() -> list[tuple[str, np.ndarray, list[str], list[str]]]:
    """Images whose letters are known: (name, clean gray, truth rows, words).
    The generated 12x12 sheet + the two supplied examples."""
    from ar_wordsearch.search import load_words
    grid, placed = place_words(12, DEFAULT_WORDS, random.Random(1))
    sheet = cv2.resize(render(grid), None, fx=0.55, fy=0.55, interpolation=cv2.INTER_AREA)
    cases = [("generated_sheet_12x12", sheet, ["".join(r) for r in grid], list(DEFAULT_WORDS))]
    ex = ROOT / "data" / "examples"
    words, _ = load_words(ex / "words.txt")
    for img_name, grid_name in (("example_1.png", "example_1.grid.txt"),
                                ("example_2.jpg", "example_2.grid.txt")):
        g = cv2.imread(str(ex / img_name), cv2.IMREAD_GRAYSCALE)
        if g.shape[1] > 1280:                     # camera-like size (cell ~30-40 px)
            g = cv2.resize(g, None, fx=1280 / g.shape[1], fy=1280 / g.shape[1], interpolation=cv2.INTER_AREA)
        cases.append((img_name, g, (ex / grid_name).read_text().split(), words))
    return cases


def read_letters(gray, truth, words, det, pre, solver) -> tuple[float, int, int]:
    """T2 + T3 on a gray image -> (letter accuracy, words correct, words false).
    No grid / wrong size -> accuracy 0."""
    from ar_wordsearch.search import WordSearch
    grid = det.detect(pre(gray))
    if not grid.found or (grid.rows, grid.cols) not in ((len(truth), len(truth[0])), (len(truth[0]), len(truth))):
        return 0.0, 0, 0
    s = solver.solve(grid)
    pred, tru = np.array([list(r) for r in s.letters]), np.array([list(r) for r in truth])
    acc = float((pred == tru).mean()) if pred.shape == tru.shape else 0.0
    true_found = {w for w in words if WordSearch(truth).find_exact(w)}
    claimed = {w.word for w in s.words if w.found}
    return acc, len(claimed & true_found), len(claimed - true_found)


def exp_filters_reading(cases, seeds=(0, 1, 2)):
    """Effect of each noise filter on READING accuracy (T3 reader).

    noisy image -> filter applied to the WHOLE image -> T2 + T3 -> letters
    compared with the truth grid. Note: in the live app the filter is applied
    only to the downscaled detection copy (T2); the reader warps the
    unfiltered full frame. This experiment measures what the filter would do
    if it were applied before reading."""
    from ar_wordsearch.grid import GridDetector
    from ar_wordsearch.preprocess import Preprocessor
    from ar_wordsearch.reader import LetterReader
    from ar_wordsearch.solver import PuzzleSolver
    det, pre, reader = GridDetector(), Preprocessor(), LetterReader()
    rows = []
    for name, clean, truth, words in cases:
        solver = PuzzleSolver(reader, words)
        acc0, wc0, _ = read_letters(clean, truth, words, det, pre, solver)
        rows.append({"image": name, "noise": "clean", "seed": 0, "filter": "none",
                     "letter_acc": round(acc0, 4), "words_correct": wc0, "words_false": 0})
        for noise_name, noise_fn in NOISES:
            for seed in seeds:
                noisy = noise_with_seed(noise_name, clean, seed)
                for method, k in FILTER_CONFIGS:
                    out = P.denoise(noisy, method, k) if method != "none" else noisy
                    acc, wc, wf = read_letters(out, truth, words, det, pre, solver)
                    rows.append({"image": name, "noise": noise_name, "seed": seed,
                                 "filter": f"{method}{k if k else ''}", "letter_acc": round(acc, 4),
                                 "words_correct": wc, "words_false": wf})
    return rows


def noise_with_seed(noise_name, img, seed):
    if noise_name == "gaussian_s15":
        return P.add_gaussian_noise(img, 15, seed=seed)
    if noise_name == "gaussian_s30":
        return P.add_gaussian_noise(img, 30, seed=seed)
    return P.add_salt_pepper(img, 0.05, seed=seed)


def exp_thresholds(images, frame_small, samples_dir):
    methods = {
        "otsu": P.binarize_otsu,
        "adaptive": P.binarize_adaptive,
        "clahe+otsu": lambda g: P.binarize_otsu(P.clahe(g)),
        "clahe+adaptive": lambda g: P.binarize_adaptive(P.clahe(g)),
        "bgnorm+otsu": lambda g: P.binarize_otsu(P.normalize_background(g)),
    }
    lightings = {
        "uniform": lambda g: g,
        "gradient": lambda g: P.add_uneven_illumination(g, 0.6, shadow=False),
        "gradient+shadow": lambda g: P.add_uneven_illumination(g, 0.6, shadow=True),
        "strong_gradient+shadow": lambda g: P.add_uneven_illumination(g, 0.8, shadow=True),
    }
    rows = []
    for name, clean in images:
        ref_bin = ground_truth(clean)
        for light_name, light_fn in lightings.items():
            lit = light_fn(clean)
            for m_name, m_fn in methods.items():
                out = m_fn(lit)
                rows.append({"image": name, "lighting": light_name, "method": m_name,
                             "ink_f1": round(P.ink_f1(ref_bin, out), 4)})
                if name == images[0][0] and light_name == "gradient+shadow":
                    cv2.imwrite(str(samples_dir / f"thresh_{m_name}.png"), out)
            if name == images[0][0]:
                cv2.imwrite(str(samples_dir / f"lighting_{light_name}.png"), lit)
    # timing on the downscaled detection copy (640x360), where it runs live
    timing = {m: round(time_ms(fn, frame_small), 3) for m, fn in methods.items()}
    for r in rows:
        r["time_ms_640x360"] = timing[r["method"]]
    return rows, timing


def exp_motion_blur(images, samples_dir):
    rows = []
    for name, clean in images:
        ref_bin = ground_truth(clean)
        for angle in (0, 45, 90):
            for length in (1, 3, 5, 9, 15, 25):
                blurred = P.add_motion_blur(clean, length, angle)
                rows.append({
                    "image": name, "angle_deg": angle, "length_px": length,
                    "sharpness": round(P.blur_score(blurred), 1),
                    "psnr_db": round(P.psnr(clean, blurred), 2),
                    "ink_f1": round(P.ink_f1(ref_bin, P.binarize_adaptive(blurred)), 4),
                })
                if name == images[0][0] and angle == 0:
                    cv2.imwrite(str(samples_dir / f"motion_blur_{length:02d}px.png"), blurred)
    return rows


def write_csv(path: Path, rows: list[dict]):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def mean_by(rows, keys, value):
    groups: dict = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r[value])
    return {" | ".join(map(str, k)): round(float(np.mean(v)), 4) for k, v in groups.items()}


def sum_by(rows, keys, value):
    groups: dict = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r[value])
    return {" | ".join(map(str, k)): float(np.sum(v)) for k, v in groups.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", nargs="*", help="clean images or folders (default: generated sheet)")
    ap.add_argument("--no-reading", action="store_true",
                    help="skip the reading-accuracy experiment (T3 reader, ~1 min)")
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args()

    out = Path(args.out)
    samples = out / "t1_samples"
    samples.mkdir(parents=True, exist_ok=True)
    images = load_clean_images(args)
    if not images:
        sys.exit("no images loaded")
    cv2.imwrite(str(samples / "clean.png"), images[0][1])
    frame_720p = cv2.resize(images[0][1], (1280, 720))

    f_rows, timing = exp_filters(images, frame_720p, samples)
    t_rows, t_timing = exp_thresholds(images, cv2.resize(frame_720p, (640, 360)), samples)
    m_rows = exp_motion_blur(images, samples)
    r_rows = [] if args.no_reading else exp_filters_reading(reading_cases())
    if r_rows:
        write_csv(out / "t1_filters_reading.csv", r_rows)
    write_csv(out / "t1_noise_filters.csv", f_rows)
    write_csv(out / "t1_thresholds.csv", t_rows)
    write_csv(out / "t1_motion_blur.csv", m_rows)

    summary = {
        "images": [n for n, _ in images],
        "filters_psnr_db": mean_by(f_rows, ["noise", "filter"], "psnr_db"),
        "filters_ink_f1": mean_by(f_rows, ["noise", "filter"], "ink_f1"),
        "filters_time_ms_1280x720": timing,
        "thresholds_ink_f1": mean_by(t_rows, ["lighting", "method"], "ink_f1"),
        "thresholds_time_ms_640x360": t_timing,
        "motion_blur_sharpness": mean_by(m_rows, ["length_px"], "sharpness"),
        "motion_blur_ink_f1": mean_by(m_rows, ["length_px"], "ink_f1"),
    }
    if r_rows:
        summary["filters_reading"] = {
            "images": sorted({r["image"] for r in r_rows}),
            "note": "filter applied to the whole image before T2+T3 (live app: detection copy only); "
                    "mean over images and noise seeds",
            "letter_acc": mean_by(r_rows, ["noise", "filter"], "letter_acc"),
            "words_correct": mean_by(r_rows, ["noise", "filter"], "words_correct"),
            "words_false_total": {k: int(v) for k, v in
                                  sum_by(r_rows, ["noise", "filter"], "words_false").items()},
        }
    (out / "t1_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"\nresults written to {out}")


if __name__ == "__main__":
    main()
