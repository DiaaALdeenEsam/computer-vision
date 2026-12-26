"""On-video HUD (hud.py): draws in every state without crashing, shows the
three word statuses, wraps long word lists, works with no grid / no words."""

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from ar_wordsearch.hud import CHECKS, HUD, classify
from ar_wordsearch.reader import LetterReader
from ar_wordsearch.search import WordResult, load_words
from ar_wordsearch.solver import PuzzleSolver
from ar_wordsearch.tracker import PaperTracker, State, TrackOutput

EX = Path(__file__).resolve().parents[1] / "data" / "examples"
WORDS = load_words(EX / "words.txt")[0]
COLORS = {w: (40 + 20 * i, 200, 255 - 20 * i) for i, w in enumerate(WORDS)}


@pytest.fixture(scope="module")
def tracked():
    """A real tracker in TRACK on example_1 (8 found, ROBOT not found)."""
    tr = PaperTracker(PuzzleSolver(LetterReader(), WORDS))
    frame = cv2.imread(str(EX / "example_1.png"))
    for _ in range(12):
        out = tr.update(frame)
    assert out.state == State.TRACK and out.solution is not None
    return tr, out, frame


def canvas(h=720, w=1280):
    return np.full((h, w, 3), 128, np.uint8)


def band(img, y0, y1):
    """Pixels of a horizontal band that the HUD changed from the grey canvas."""
    return np.any(img[y0:y1] != 128, axis=2)


# ------------------------------------------------------------- no crash
@pytest.mark.parametrize("mode", ["full", "compact"])
@pytest.mark.parametrize("size", [(720, 1280), (480, 640), (1080, 1920), (240, 320)])
def test_draws_in_every_mode_and_size(tracked, mode, size):
    tr, out, _ = tracked
    img = canvas(*size)
    HUD(mode=mode).draw(img, out, tr, WORDS, COLORS, 30.0, 1.0,
                        {"paused": True, "mirror": True, "record": True, "still_name": "x.png"})
    assert band(img, 0, 10).any() and band(img, size[0] - 10, size[0]).any()   # top + bottom bands


def test_off_mode_draws_nothing(tracked):
    tr, out, _ = tracked
    img = canvas()
    HUD(mode="off").draw(img, out, tr, WORDS, COLORS, 30.0, 1.0)
    assert not band(img, 0, 720).any()


def test_mode_cycles_full_compact_off():
    h = HUD()
    assert [h.cycle_mode(), h.cycle_mode(), h.cycle_mode()] == ["compact", "off", "full"]


@pytest.mark.parametrize("state", list(State))
def test_no_grid_in_every_state(tracked, state):
    tr, _, _ = tracked
    img = canvas()
    HUD().draw(img, TrackOutput(state=state), tr, WORDS, COLORS, 12.0, 0.5)
    assert band(img, 0, 10).any()


def test_no_grid_shows_searching_and_lost(tracked):
    tr, _, _ = tracked
    h = HUD()
    rows = dict((lab, (lev, det)) for lab, lev, det in h.checks(TrackOutput(state=State.SEARCH), tr, 0.0))
    assert rows["GRID"] == ("idle", "searching frame")
    rows = dict((lab, (lev, det)) for lab, lev, det in h.checks(TrackOutput(state=State.LOST), tr, 0.0))
    assert rows["GRID"] == ("alert", "paper not visible") and rows["LOST / BACK"][0] == "alert"


def test_no_word_list(tracked):
    tr, out, _ = tracked
    img = canvas()
    HUD().draw(img, out, tr, [], {}, 30.0, 1.0)
    assert band(img, 700, 720).any()


def test_all_cases_always_listed(tracked):
    tr, out, _ = tracked
    rows = HUD().checks(out, tr, 1.0)
    assert [r[0] for r in rows] == [label for _, label in CHECKS]
    assert dict((r[0], r[1]) for r in rows)["GRID"] == "ok"


# ------------------------------------------------------- word statuses
def with_statuses(out, statuses):
    words = [WordResult(w, s) for w, s in statuses.items()]
    return replace(out, solution=replace(out.solution, words=words))


def word_band(tr, out, words, colors=COLORS, w=1280):
    img = canvas(720, w)
    y0 = HUD(mode="compact")._draw_words(img, out, words, colors, w / 1280)
    return img, y0


def test_found_uncertain_not_found_look_different(tracked):
    tr, out, _ = tracked
    st = {"CAMERA": "found", "PIXEL": "uncertain", "KERNEL": "not_found"}
    o = with_statuses(out, st)
    img, y0 = word_band(tr, o, list(st), {w: (0, 0, 255) for w in st})
    sub = img[y0:]
    red = np.all(sub == (0, 0, 255), axis=2)            # word colour: underline / box
    warn_text = np.any(sub != sub[0, 0], axis=2)
    cols = np.nonzero(red.any(axis=0))[0]
    assert red.sum() > 0 and warn_text.any()
    # found = solid underline, uncertain = dashed: the found word has the longest red run
    runs = [len(r) for r in np.split(cols, np.nonzero(np.diff(cols) > 1)[0] + 1)]
    assert max(runs) > 3 * min(runs)


def test_found_count_shown(tracked, monkeypatch):
    tr, out, _ = tracked
    import ar_wordsearch.hud as hud
    texts = []
    monkeypatch.setattr(hud, "_text", lambda img, s, *a, **k: texts.append(s))
    o = with_statuses(out, {"CAMERA": "found", "PIXEL": "uncertain", "KERNEL": "not_found"})
    word_band(tr, o, ["CAMERA", "PIXEL", "KERNEL"])
    assert "2/3" in texts                 # uncertain counts as found (shown with '?')
    assert "PIXEL?" in texts and "KERNEL" in texts
    texts.clear()
    word_band(tr, TrackOutput(state=State.READ), ["CAMERA", "PIXEL"])
    assert "--/2" in texts                # nothing read yet


def test_long_word_list_wraps_inside_the_frame(tracked):
    tr, out, _ = tracked
    long_list = [f"WORD{chr(65 + i % 26)}{chr(65 + i // 26)}LONGER" for i in range(60)]
    o = replace(out, solution=replace(out.solution, words=[WordResult(w, "found") for w in long_list]))
    _, y_short = word_band(tr, out, WORDS)
    img, y_long = word_band(tr, o, long_list, {})
    assert y_long < y_short                     # more rows, taller band
    assert 0 < y_long < 720                     # band still inside the frame
    assert not np.any(img[:, -2:] == (0, 0, 255))   # nothing drawn past the right edge


# ------------------------------------------------------------ event log
def test_events_are_classified_and_latched(tracked):
    tr, out, _ = tracked
    for e in out.events + ["TRACK -> LOST (tracking failed)", "paper replaced (93% differ)",
                           "drift corrected (0.2 px)", "something unknown"]:
        color, latch = classify(e)
        assert len(color) == 3
    h = HUD(hold=2.0)
    h.push(1.0, "drift corrected (0.2 px)")
    lit = dict((r[0], r[1]) for r in h.checks(out, tr, 1.5))
    dim = dict((r[0], r[1]) for r in h.checks(out, tr, 5.0))
    assert lit["DRIFT"] != "idle" and dim["DRIFT"] == "idle"
    assert h.log[0][1].startswith("drift")
