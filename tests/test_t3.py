"""Unit tests for T3 (letter reader, search engine, solver).  python -m pytest -q"""

from pathlib import Path

import cv2
import numpy as np
import pytest

from ar_wordsearch.grid import GridDetector
from ar_wordsearch.preprocess import Preprocessor
from ar_wordsearch.reader import (LetterReader, Reading, count_holes, extract_glyph,
                                  remove_border_lines, stems)
from ar_wordsearch.search import WordSearch, load_words
from ar_wordsearch.solver import PuzzleSolver

EX = Path(__file__).resolve().parents[1] / "data" / "examples"
READER = LetterReader()


def letter_cell(ch, size=96, font=cv2.FONT_HERSHEY_DUPLEX, thick=6):
    img = np.zeros((size, size), np.uint8)
    (tw, th), _ = cv2.getTextSize(ch, font, 2.4, thick)
    cv2.putText(img, ch, ((size - tw) // 2, (size + th) // 2), font, 2.4, 255, thick, cv2.LINE_AA)
    return (img > 127).astype(np.uint8) * 255


# ----------------------------------------------------------- glyph features
@pytest.mark.parametrize("ch,holes", [("B", 2), ("A", 1), ("O", 1), ("D", 1), ("C", 0), ("X", 0)])
def test_count_holes(ch, holes):
    assert count_holes(extract_glyph(letter_cell(ch))) == holes


def test_stems_separate_k_from_x():
    k_left, _ = stems(extract_glyph(letter_cell("K")))
    x_left, _ = stems(extract_glyph(letter_cell("X")))
    assert k_left > 0.9 and x_left < 0.6


def test_extract_ignores_specks_and_neighbours():
    cell = letter_cell("T")
    cell[2:5, 2:5] = 255                     # speck
    cell[:, -6:] = 255                       # piece of the next letter at the edge
    g = extract_glyph(cell)
    assert g is not None and g.shape[1] < 80
    assert extract_glyph(np.zeros((60, 60), np.uint8)) is None


def test_remove_border_lines():
    b = np.zeros((96, 96), np.uint8)
    b[0:3, :] = 255                          # frame residue along the top
    b[40:60, 40:50] = 255                    # a letter
    out = remove_border_lines(b, 48)
    assert out[:3].sum() == 0 and out[40:60, 40:50].all()


# ------------------------------------------------------------------ reader
def test_reader_reads_alphabet():
    wrong = [ch for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
             if READER.read_mask(extract_glyph(letter_cell(ch))).letter != ch]
    assert len(wrong) <= 2, wrong            # Hershey is NOT one of the template fonts


def test_reading_top3_and_empty():
    rd = READER.read_mask(extract_glyph(letter_cell("E")))
    assert len(rd.top3) == 3 and rd.top3[0][0] == rd.letter
    assert rd.top3[0][1] >= rd.top3[1][1] >= rd.top3[2][1]
    empty = READER.read_mask(None)
    assert empty.letter == "?" and empty.uncertain


# ------------------------------------------------------------------ search
GRID = ["CATXX",
        "XXXXA",
        "LEVEL",
        "XXXXX",
        "TACXX"]


def test_eight_directions():
    g = ["ABC", "DEF", "GHI"]
    ws = WordSearch(g)
    expect = {"ABC": "E", "CBA": "W", "ADG": "S", "GDA": "N", "AEI": "SE",
              "IEA": "NW", "GEC": "NE", "CEG": "SW"}
    for word, d in expect.items():
        m = ws.find_exact(word)
        assert len(m) == 1 and m[0].direction == d, word


def test_repeated_word_and_cells():
    ms = WordSearch(GRID).find_exact("CAT")
    assert len(ms) == 2                       # CAT (row 0) and TAC reversed (row 4)
    assert {m.cells[0] for m in ms} == {(0, 0), (4, 2)}
    assert all(len(m.cells) == 3 for m in ms)


def test_palindrome_reported_once():
    ms = WordSearch(GRID).find_exact("LEVEL")
    assert len(ms) == 1


def test_intersecting_words_share_cells():
    g = ["XCXX", "CATX", "XRXX", "XXXX"]
    ws = WordSearch(g)
    a, b = ws.find_exact("CAT")[0], ws.find_exact("CAR")[0]
    assert set(a.cells) & set(b.cells) == {(1, 1)}


def test_load_words(tmp_path):
    p = tmp_path / "w.txt"
    p.write_text("camera\n\n# comment\nEdge \nCAMERA\nx\npixel-2\n", encoding="utf-8")
    words, dups = load_words(p)
    assert words == ["CAMERA", "EDGE", "PIXEL"] and dups == ["CAMERA"]


# --------------------------------------------------------- tolerant search
def readings_for(grid, overrides):
    rows = []
    for r, line in enumerate(grid):
        rows.append([overrides.get((r, c), Reading(ch, 0.95, 0.3, [(ch, 0.95), ("Z", 0.6), ("Y", 0.5)]))
                     for c, ch in enumerate(line)])
    return rows


def test_tolerant_finds_with_close_second():
    g = ["CAMFRA", "XXXXXX"]                  # E misread as F
    rd = readings_for(g, {(0, 3): Reading("F", 0.70, 0.02, [("F", 0.70), ("E", 0.68), ("P", 0.6)])})
    res = WordSearch(g, rd).solve(["CAMERA"])[0]
    assert res.status == "uncertain"
    assert res.matches[0].substitutions == [(0, 3, "F", "E")]


def test_tolerant_rejects_confident_cell():
    g = ["CAMFRA", "XXXXXX"]
    rd = readings_for(g, {(0, 3): Reading("F", 0.95, 0.30, [("F", 0.95), ("E", 0.65), ("P", 0.6)])})
    assert WordSearch(g, rd).solve(["CAMERA"])[0].status == "not_found"


def test_tolerant_rejects_far_candidate():
    g = ["CAMFRA", "XXXXXX"]
    rd = readings_for(g, {(0, 3): Reading("F", 0.70, 0.02, [("F", 0.70), ("P", 0.69), ("E", 0.50)])})
    assert WordSearch(g, rd).solve(["CAMERA"])[0].status == "not_found"


def test_tolerant_short_word_one_substitution_only():
    g = ["RXBYT", "XXXXX"]                     # ROBOT would need 2 of 5 letters
    unsure = lambda read, want: Reading(read, 0.6, 0.01, [(read, 0.6), (want, 0.59), ("Z", 0.4)])  # noqa: E731
    rd = readings_for(g, {(0, 1): unsure("X", "O"), (0, 3): unsure("Y", "O")})
    assert WordSearch(g, rd).solve(["ROBOT"])[0].status == "not_found"


def test_solver_refuses_missing_grid():
    from ar_wordsearch.grid import GridResult
    with pytest.raises(ValueError):
        PuzzleSolver(READER, ["CAT"]).solve(GridResult(False, "no quadrilateral"))


# ------------------------------------------------------------- solver (real)
@pytest.mark.parametrize("image,grid,angle", [("example_1.png", "example_1.grid.txt", 0),
                                              ("example_2.jpg", "example_2.grid.txt", 0),
                                              ("example_2.jpg", "example_2.grid.txt", 90),
                                              ("example_2.jpg", "example_2.grid.txt", 180),
                                              ("example_1.png", "example_1.grid.txt", 200)])
def test_solver_examples(image, grid, angle):
    img = cv2.imread(str(EX / image))
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 0.85)
    img = cv2.warpAffine(img, M, (w, h), borderValue=(70, 100, 130))
    words, dups = load_words(EX / "words.txt")
    g = GridDetector().detect(Preprocessor()(img))
    assert g.found, g.reason
    sol = PuzzleSolver(READER, words, dups).solve(g)
    truth = (EX / grid).read_text().split()
    acc = np.mean(np.array([list(r) for r in sol.letters]) == np.array([list(r) for r in truth]))
    assert acc >= 0.99
    status = {w.word: w.status for w in sol.words}
    assert status.pop("ROBOT") == "not_found"            # never claim a missing word
    assert all(s == "found" for s in status.values()), status
    # cells are ORIGINAL grid cells -> letters on them spell the word
    for wr in sol.words:
        for m in wr.matches:
            assert [truth[r][c] for r, c in m.reading_cells] == list(wr.word)
