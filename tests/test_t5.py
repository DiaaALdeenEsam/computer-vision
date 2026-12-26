"""Unit tests for T5 (AR overlay, projection, smoothing, status bar, app).
python -m pytest -q"""

from pathlib import Path

import cv2
import numpy as np

from ar_wordsearch.__main__ import parse_args
from ar_wordsearch.app import run
from ar_wordsearch.ar import (ARRenderer, OneEuroFilter, build_overlay, draw_status_bar,
                              occlusion_alpha, project_overlay)
from ar_wordsearch.search import Match, WordResult
from ar_wordsearch.tracker import State

EX = Path(__file__).resolve().parents[1] / "data" / "examples"


def word(w, cells, exact=True):
    return WordResult(w, "found" if exact else "uncertain", [Match(w, cells, "E", exact)])


# --------------------------------------------------------------- smoothing
def test_one_euro_removes_jitter_on_still_signal():
    rng = np.random.default_rng(0)
    f = OneEuroFilter(min_cutoff=0.3, beta=1.0)
    raw = [np.float32([[100, 100]]) + rng.normal(0, 0.05, (1, 2)) for _ in range(200)]   # real jitter ~0.05 px
    out = [f(x) for x in raw]
    jitter_raw = np.mean([np.linalg.norm(raw[i] - raw[i - 1]) for i in range(100, 200)])
    jitter_out = np.mean([np.linalg.norm(out[i] - out[i - 1]) for i in range(100, 200)])
    assert jitter_out < 0.35 * jitter_raw


def test_one_euro_follows_motion():
    f = OneEuroFilter(min_cutoff=0.3, beta=1.0)
    for i in range(60):
        y = f(np.float32([[i * 5.0, 0]]))                      # 5 px per frame
    assert abs(y[0, 0] - 59 * 5) < 2.0                          # small lag


# ----------------------------------------------------------------- overlay
def test_overlay_line_on_cell_centres_only_found_words():
    words = [word("ABC", [(1, 1), (1, 2), (1, 3)]),
             WordResult("XYZ", "not_found", [])]
    color, alpha = build_overlay(5, 5, words, {"ABC": (0, 0, 255), "XYZ": (0, 255, 0)}, 40, 0.5)
    assert alpha.shape == (200, 200) and color.shape == (200, 200, 3)
    for c in (1, 2, 3):                                         # centres of the word cells
        assert abs(alpha[60, c * 40 + 20] - 0.5) < 0.02
    assert alpha[180, 180] == 0                                 # elsewhere nothing
    assert alpha[60, 20 - 15] == 0 or alpha[60, 5] == 0         # line ends near first centre
    assert tuple(color[60, 100]) == (0, 0, 255)                # line colour (centre of the line)


def test_uncertain_word_is_dashed():
    color, alpha = build_overlay(1, 8, [word("ABCDEFGH", [(0, c) for c in range(8)], exact=False)],
                                 {"ABCDEFGH": (255, 0, 0)}, 40, 0.5)
    row = alpha[20]
    gaps = np.sum((row[1:] == 0) & (row[:-1] > 0))
    assert gaps >= 3                                            # several dashes


def test_occlusion_alpha():
    occ = np.zeros((4, 4), bool)
    occ[1, 2] = True
    a = occlusion_alpha(occ, 40)
    assert a[60, 100] < 0.05 and a[150, 20] > 0.95
    assert occlusion_alpha(np.zeros((4, 4), bool), 40) is None


def test_project_overlay_identity_and_blend():
    frame = np.full((100, 100, 3), 100, np.uint8)
    color = np.zeros((50, 50, 3), np.uint8)
    color[:] = (0, 0, 255)
    alpha = np.zeros((50, 50), np.float32)
    alpha[20:30, 20:30] = 1.0
    project_overlay(frame, color, alpha, np.float32([[0, 0], [50, 0], [50, 50], [0, 50]]))
    assert tuple(frame[25, 25]) == (0, 0, 255)                  # fully covered
    assert tuple(frame[5, 5]) == (100, 100, 100)                # alpha 0: unchanged
    assert tuple(frame[80, 80]) == (100, 100, 100)              # outside the grid


def test_status_bar_draws():
    img = np.zeros((720, 1280, 3), np.uint8)
    res = [word("CAT", [(0, 0), (0, 1), (0, 2)]), WordResult("DOG", "not_found", [])]
    draw_status_bar(img, ["CAT", "DOG"], res, {"CAT": (0, 0, 255), "DOG": (0, 255, 0)}, State.TRACK, 30)
    assert img[650:, :].sum() > 0 and img[:600].sum() == 0      # only the bottom band
    img2 = np.zeros((720, 1280, 3), np.uint8)
    draw_status_bar(img2, [], None, {}, State.SEARCH, 10)
    assert img2[680:].sum() > 0


# ------------------------------------------------------------ end to end
def test_renderer_rebuilds_only_on_change_and_app_runs(tmp_path):
    args = parse_args(["--source", str(EX / "example_2.jpg"), "--words", str(EX / "words.txt"),
                       "--no-display", "--max-frames", "15", "--results-dir", str(tmp_path),
                       "--record", str(tmp_path / "demo.mp4")])
    rep = run(args)
    assert rep["last_state"] == "TRACK"
    words = rep["last_solution"]["words"]
    assert words.pop("ROBOT") == "not_found" and all(v == "found" for v in words.values())
    assert rep["overlay_rebuilds"] == 1                         # results did not change
    assert rep["full_detection_frac"] <= 0.5
    cap = cv2.VideoCapture(str(tmp_path / "demo.mp4"))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) >= 10


def test_renderer_draws_on_paper():
    from ar_wordsearch.reader import LetterReader
    from ar_wordsearch.search import load_words
    from ar_wordsearch.solver import PuzzleSolver
    from ar_wordsearch.tracker import PaperTracker
    words, d = load_words(EX / "words.txt")
    img = cv2.imread(str(EX / "example_1.png"))
    tr = PaperTracker(PuzzleSolver(LetterReader(), words, d))
    ar = ARRenderer(words)
    for _ in range(12):
        o = tr.update(img)
    out = ar.render(img, o, 30.0, status_bar=False)
    # CAMERA is on row 4 (0-based), cells 0..5 -> the middle of that row changed colour
    y = int(250 + 4.5 * 104)
    assert np.abs(out[y, 150:700].astype(int) - img[y, 150:700].astype(int)).sum() > 0
    assert np.array_equal(out[1500:1700], img[1500:1700])      # below the grid: untouched
    assert np.allclose(ar.last_corners, o.grid.corners, atol=0.5)
