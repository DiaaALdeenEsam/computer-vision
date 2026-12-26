"""Unit tests for B2 (free-path / Wasla words).  python -m pytest tests/test_b2.py -q"""

import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

from make_test_sheet import render                                     # noqa: E402
from make_wasla_sheet import place_bent_words                          # noqa: E402

from ar_wordsearch.__main__ import parse_args                          # noqa: E402
from ar_wordsearch.app import run                                      # noqa: E402
from ar_wordsearch.ar import ARRenderer, build_overlay                 # noqa: E402
from ar_wordsearch.path_search import PathSearch, Trie, direction_name, turns  # noqa: E402
from ar_wordsearch.reader import LetterReader                          # noqa: E402
from ar_wordsearch.search import WordSearch                            # noqa: E402
from ar_wordsearch.solver import PuzzleSolver                          # noqa: E402
from ar_wordsearch.tracker import PaperTracker                         # noqa: E402

NEIGH = {(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)} - {(0, 0)}


def assert_valid_path(word, letters, path):
    assert len(path) == len(word) and len(set(path)) == len(path)        # no cell twice
    for (r, c), ch in zip(path, word):
        assert letters[r][c] == ch
    for a, b in zip(path, path[1:]):
        assert (b[0] - a[0], b[1] - a[1]) in NEIGH                         # 8-neighbours


# ------------------------------------------------------------------- trie
def test_trie_prefixes():
    t = Trie(["CAMERA", "CAMP", "EDGE"])
    assert t.has_prefix("CAM") and t.has_prefix("EDG") and not t.has_prefix("CAN")
    assert t.root.children["E"].children["D"].children["G"].children["E"].word == "EDGE"


# ---------------------------------------------------------- bent word found
def test_bent_word_is_found_and_path_is_valid():
    letters = ["CAX",
               "XMX",
               "XER"]                      # C A / M / E R : turns twice
    paths = PathSearch(letters).search(["CAMER"])["CAMER"]
    assert paths, "the bent word must be found"
    for p in paths:
        assert_valid_path("CAMER", letters, p)
    assert turns(paths[0]) > 0 and direction_name(paths[0]) == "PATH"


def test_cell_is_never_used_twice():
    letters = ["AB",
               "XX"]                       # ABA needs a second A: there is only one
    assert PathSearch(letters).search(["ABA"])["ABA"] == []


def test_wrong_prefix_is_not_a_word():
    letters = ["CAT", "XXX", "XXX"]
    assert PathSearch(letters).search(["CAR"])["CAR"] == []


# ------------------------------------------------- classic placement still works
def test_straight_word_has_compass_direction_and_matches_classic_search():
    rng = random.Random(5)
    letters = ["".join(rng.choice("QWZJ") for _ in range(8)) for _ in range(8)]
    letters[2] = letters[2][:1] + "EDGE" + letters[2][5:]
    straight = WordSearch(letters).find_exact("EDGE")[0]
    first = PathSearch(letters).find_exact("EDGE")[0]          # straightest path first
    assert first.cells == straight.cells and first.direction == "E"


def test_straightest_path_is_listed_first():
    letters = ["EDGE",                      # straight
               "XXXX",
               "XXXX"]
    letters[1] = "XDGX"
    letters[2] = "XXEX"                     # other paths exist (bent)
    ps = PathSearch(letters).search(["EDGE"])["EDGE"]
    assert len(ps) >= 1 and turns(ps[0]) == 0
    assert all(turns(a) <= turns(b) for a, b in zip(ps, ps[1:]))


def test_several_paths_are_all_returned():
    letters = ["AB",
               "BA"]                        # AB: (0,0)->(0,1), (0,0)->(1,0), (1,1)->(0,1), (1,1)->(1,0)
    assert len(PathSearch(letters).search(["AB"])["AB"]) == 4


def test_palindrome_is_reported_once_per_path():
    letters = ["LEV",
               "XXE",
               "XXL"]                       # LEVEL: L E V E L along a bent path
    ps = PathSearch(letters).search(["LEVEL"])["LEVEL"]
    assert len(ps) == 1


def test_budget_flag_and_time_on_the_worst_case_grid():
    ps = PathSearch(["A" * 16] * 16)
    ps.search(["AAAAAA", "AAAAAAA"])
    assert ps.stats.truncated and ps.stats.nodes <= ps.max_nodes + 5


def test_planted_paths_are_always_found():
    rng = random.Random(11)
    for _ in range(15):
        n = rng.choice([8, 12, 16])
        grid, placed = place_bent_words(n, ["CAMERA", "PIXEL", "VISION", "EDGE", "KERNEL"], rng)
        letters = ["".join(r) for r in grid]
        res = PathSearch(letters).search(list(placed))
        for w, p in placed.items():
            assert tuple(p) in [tuple(q) for q in res[w]]


# ----------------------------------------------------------------- drawing
def _word(w, paths):
    from ar_wordsearch.search import Match, WordResult
    return WordResult(w, "found", [Match(w, p, direction_name(p)) for p in paths])


def test_overlay_draws_the_polyline_through_the_turn():
    bent = [(0, 0), (0, 1), (1, 1), (2, 1)]          # right, then down
    colors = {"CAMERA": (0, 0, 255)}
    col, al = build_overlay(3, 3, [_word("CAMERA", [bent])], colors, 40, 0.5, free_path=True)
    for r, c in bent:                                 # every cell centre is covered
        assert al[int((r + 0.5) * 40), int((c + 0.5) * 40)] > 0.3
    assert al[int(2.5 * 40), int(0.5 * 40)] == 0      # a cell off the path is not
    straight = build_overlay(3, 3, [_word("CAMERA", [bent])], colors, 40, 0.5, free_path=False)
    assert straight[1][int(1.5 * 40), int(1.5 * 40)] == 0   # classic mode: first->last line only


def test_overlay_draws_only_the_selected_alternative():
    p1, p2 = [(0, 0), (0, 1), (0, 2)], [(2, 0), (2, 1), (2, 2)]
    w = [_word("ABC", [p1, p2])]
    colors = {"ABC": (255, 0, 0)}
    a0 = build_overlay(3, 3, w, colors, 40, 0.5, True, 0)[1]
    a1 = build_overlay(3, 3, w, colors, 40, 0.5, True, 1)[1]
    assert a0[20, 60] > 0 and a0[100, 60] == 0
    assert a1[100, 60] > 0 and a1[20, 60] == 0


def test_next_alternative_cycles_and_changes_cache_key():
    class Sol:
        words = [_word("ABC", [[(0, 0), (0, 1), (0, 2)], [(1, 0), (1, 1), (1, 2)],
                               [(2, 0), (2, 1), (2, 2)]])]
    ar = ARRenderer(["ABC"], free_path=True)
    assert [ar.next_alternative(Sol) for _ in range(4)] == [1, 2, 0, 1]
    ar.reset()
    assert ar.alt == 0
    assert ARRenderer.n_alternatives(None) == 1


# -------------------------------------------------------------- end to end
def _wasla_scene():
    rng = random.Random(3)
    grid, placed = place_bent_words(12, ["CAMERA", "PIXEL", "VISION", "FILTER", "CORNER",
                                         "MATRIX", "KERNEL", "EDGE"], rng)
    sheet = cv2.cvtColor(render(grid, words=list(placed) + ["ZEBRA"]), cv2.COLOR_GRAY2BGR)
    h, w = sheet.shape[:2]
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]),
                                    np.float32([[260, 120], [1050, 170], [1010, 690], [330, 640]]))
    return cv2.warpPerspective(sheet, M, (1280, 760), borderValue=(90, 110, 130)), placed


def test_solver_free_path_reads_bent_words_from_a_tilted_sheet():
    scene, placed = _wasla_scene()
    words = list(placed) + ["ZEBRA"]
    tr = PaperTracker(PuzzleSolver(LetterReader(), words, [], free_path=True))
    for _ in range(14):
        o = tr.update(scene)
    res = {w.word: w for w in o.solution.words}
    assert all(res[w].found for w in placed) and not res["ZEBRA"].found
    assert any(turns(list(res[w].matches[0].cells)) > 0 for w in placed)


def test_cli_free_path_runs_the_whole_app(tmp_path):
    scene, placed = _wasla_scene()
    img = tmp_path / "scene.png"
    cv2.imwrite(str(img), scene)
    wf = tmp_path / "words.txt"
    wf.write_text("\n".join(list(placed) + ["ZEBRA"]) + "\n")
    args = parse_args(["--source", str(img), "--words", str(wf), "--no-display", "--free-path",
                       "--max-frames", "15", "--results-dir", str(tmp_path)])
    assert args.free_path
    rep = run(args)
    sol = rep["last_solution"]["words"]
    assert rep["last_state"] == "TRACK"
    assert sol.pop("ZEBRA") == "not_found" and all(v == "found" for v in sol.values())
