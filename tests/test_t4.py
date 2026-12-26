"""Unit tests for T4 (tracking, state machine, voting, occlusion).
Short synthetic videos (experiments/video_synth.py).  python -m pytest -q"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

from ar_wordsearch.grid import align_corners, inset_corners  # noqa: E402
from ar_wordsearch.reader import LetterReader  # noqa: E402
from ar_wordsearch.solver import PuzzleSolver  # noqa: E402
from ar_wordsearch.tracker import PaperTracker, State  # noqa: E402
from video_synth import (background, cells_covered, hand_mask, pose_h, render,  # noqa: E402
                         sheet_example1, sheet_generated, true_corners)

READER = LetterReader()
BG = background(1)
EX1 = sheet_example1()


def tracker(words):
    return PaperTracker(PuzzleSolver(READER, words))


def corner_err(found, truth):
    return min(np.linalg.norm(np.roll(found, k, 0) - truth, axis=1).mean() for k in range(4))


# ----------------------------------------------------------------- helpers
def test_align_corners_cyclic():
    ref = np.float32([[0, 0], [10, 0], [10, 10], [0, 10]])
    new = np.roll(ref, 1, 0) + 0.3
    al, k = align_corners(new, ref)
    assert np.allclose(al, ref + 0.3) and k == 1      # odd shift -> rows/cols swap


def test_inset_corners():
    fr = np.float32([[0, 0], [120, 0], [120, 120], [0, 120]])
    ins = inset_corners(fr, 10, 10, 0.5, 0.5)                     # 11 cells wide, 0.5 margin
    assert np.allclose(ins[0], [120 / 11 * 0.5] * 2, atol=1e-3)
    assert np.allclose(inset_corners(fr, 10, 10, 0, 0), fr)


# --------------------------------------------------------- state machine
def test_states_static_paper():
    tr = tracker(EX1.words)
    Hm = pose_h(EX1, height=0.8, angle=12, tilt_x=10)
    seen = []
    for i in range(90):
        o = tr.update(render(EX1, Hm, BG, seed=i))
        seen.append(o.state)
    order = [s for i, s in enumerate(seen) if i == 0 or s != seen[i - 1]]
    assert order == [State.LOCK, State.READ, State.TRACK]
    assert seen.index(State.TRACK) <= 15
    assert tr.solution.letters == EX1.grid
    assert tr.stats["full_detections"] / tr.stats["frames"] <= 0.2       # project limit
    assert corner_err(o.grid.corners, true_corners(EX1, Hm)) < 1.0


def test_no_grid_stays_search():
    tr = tracker(EX1.words)
    for i in range(10):
        o = tr.update(BG)
    assert o.state == State.SEARCH and o.grid is None


def test_rotation_past_45_keeps_cells():
    """T2 renumbers corners when the paper passes 45 deg; tracking must not."""
    tr = tracker(EX1.words)
    for i in range(110):
        ang = 0 if i < 20 else min((i - 20) * 1.2, 100)
        Hm = pose_h(EX1, height=0.75, angle=ang)
        o = tr.update(render(EX1, Hm, BG, seed=i))
    assert o.state == State.TRACK
    assert corner_err(o.grid.corners, true_corners(EX1, Hm)) < 1.0
    sol = o.solution
    # every found word: its ORIGINAL cells, seen in the current pose, are on its letters
    truth = EX1.grid
    for wr in sol.words:
        for m in wr.matches:
            assert [truth[r][c] for r, c in m.reading_cells] == list(wr.word)


# ---------------------------------------------------------------- occlusion
def test_hand_does_not_break_tracking():
    tr = tracker(EX1.words)
    Hm = pose_h(EX1, height=0.85, angle=-8)
    tc = true_corners(EX1, Hm)
    tp = fn = fp = 0
    for i in range(70):
        hand = hand_mask(850, 420, 190, -35) if i >= 30 else None
        o = tr.update(render(EX1, Hm, BG, hand=hand, seed=i))
        if hand is not None and i >= 40:
            assert o.state == State.TRACK
            assert corner_err(o.grid.corners, tc) < 1.0
            cov = cells_covered(EX1, Hm, hand, 10, 10)
            assert cov.mean() > 0.1
            tp += int((o.occluded & cov).sum())
            fn += int((~o.occluded & cov).sum())
            fp += int((o.occluded & ~cov).sum())
    assert tp / (tp + fn) > 0.7 and tp / max(1, tp + fp) > 0.9


# ------------------------------------------------------------------- votes
def test_blurred_frames_are_not_read():
    tr = tracker(EX1.words)
    Hm = pose_h(EX1, height=0.8)
    for i in range(30):
        o = tr.update(render(EX1, Hm, BG, blur_vec=(12, 0), seed=i))   # still but blurred
        assert not o.voted
    assert o.state in (State.READ, State.LOCK, State.SEARCH)
    assert tr.solution is None


def test_paper_replaced():
    a = sheet_generated(12, seed=5)
    b = sheet_generated(12, seed=9)
    tr = tracker(a.words)
    Ha, Hb = pose_h(a, height=0.8, angle=6), pose_h(b, height=0.8, angle=6)
    for i in range(40):
        tr.update(render(a, Ha, BG, seed=i))
    assert tr.solution is not None
    for i in range(40, 90):
        o = tr.update(render(b, Hb, BG, seed=i))
    assert tr.stats["replaced"] == 1
    assert o.state == State.TRACK
    acc = np.mean(np.array([list(r) for r in tr.solution.letters]) == np.array([list(r) for r in b.grid]))
    assert acc >= 0.98                        # Hershey font: not one of the template fonts
    from ar_wordsearch.search import WordSearch
    truth_b = {w for w in a.words if WordSearch(b.grid).find_exact(w)}
    assert {w.word for w in tr.solution.words if w.found} == truth_b       # found or uncertain


def test_paper_replaced_other_size():
    """A 12x12 sheet put where a 10x10 one was: read with ITS size, not the old one."""
    b = sheet_generated(12, seed=3)
    tr = tracker(EX1.words)
    Ha, Hb = pose_h(EX1, height=0.8, angle=6), pose_h(b, height=0.8, angle=6)
    for i in range(40):
        tr.update(render(EX1, Ha, BG, seed=i))
    assert (tr.rows, tr.cols) == (10, 10) and tr.solution is not None
    for i in range(40, 100):
        o = tr.update(render(b, Hb, BG, seed=i))
    assert tr.stats["replaced"] == 1
    assert o.state == State.TRACK and (tr.rows, tr.cols) == (12, 12)
    assert corner_err(o.grid.corners, true_corners(b, Hb)) < 1.0
    from ar_wordsearch.search import WordSearch
    truth_b = {w for w in EX1.words if WordSearch(b.grid).find_exact(w)}
    assert {w.word for w in tr.solution.words if w.found} == truth_b


# ------------------------------------------------ B3: soft camera (READ dead-end)
def soft(frame, sigma):
    """A webcam that is slightly out of focus + JPEG (MJPG) compression."""
    import cv2
    f = cv2.GaussianBlur(frame, (0, 0), sigma)
    return cv2.imdecode(cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 80])[1], cv2.IMREAD_COLOR)


def run_events(tr, frames):
    events, o = [], None
    for f in frames:
        o = tr.update(f)
        events += o.events
    return o, events


def test_soft_camera_is_read_not_stuck_in_read():
    # edge blur of every still frame ~1.03-1.06 > 1.0: before the fix READ never ended
    tr = tracker(EX1.words)
    Hm = pose_h(EX1, height=0.8, angle=3)
    o, events = run_events(tr, [soft(render(EX1, Hm, BG, seed=i), 1.3) for i in range(60)])
    assert o.state == State.TRACK and tr.solution.n_found == 8
    warn = [e for e in events if e.startswith("soft camera image")]
    assert len(warn) == 1 and "edge blur of" in warn[0]          # once, with the values seen
    assert 5 <= tr.stats["votes"]                                # several votes still needed
    assert sum("blurred frame" in e for e in events) <= 1        # no per-frame spam


def test_soft_camera_moving_paper_is_not_read():
    # the relative limit may only use STILL frames: a soft image of a moving paper gives no votes
    tr = tracker(EX1.words)
    for i in range(60):
        Hm = pose_h(EX1, cx=500 + 6 * i, height=0.8, angle=3)       # 6 px/frame
        o = tr.update(soft(render(EX1, Hm, BG, seed=i), 1.3))
        assert not o.voted
    assert tr.solution is None


def test_too_blurred_still_paper_is_never_read():
    # real blur stays protected: far above the soft limit -> no votes, one warning
    tr = tracker(EX1.words)
    Hm = pose_h(EX1, height=0.8, angle=3)
    o, events = run_events(tr, [soft(render(EX1, Hm, BG, seed=i), 2.6) for i in range(60)])
    assert tr.stats["votes"] == 0 and tr.solution is None
    assert sum(e.startswith("image too blurred") for e in events) == 1


# ------------------------------------------------ B4: key 'r' right after LOST
def test_force_read_after_lost_does_not_crash():
    tr = tracker(EX1.words)
    Hm = pose_h(EX1, height=0.8, angle=5)
    for i in range(12):
        tr.update(render(EX1, Hm, BG, seed=i))
    assert tr.state == State.TRACK
    for i in range(5):
        tr.update(BG.copy())                         # paper gone
    o = tr.update(render(EX1, Hm, BG, seed=50))      # back: LOCK, same-paper check pending
    assert o.state == State.LOCK
    tr.force_read()                                  # key 'r' -> crashed (rot90 with None)
    for i in range(20):
        o = tr.update(render(EX1, Hm, BG, seed=60 + i))
    assert o.state == State.TRACK and tr.solution.n_found == 8


# ------------------------------------------------ B5: paper held in the hand
def tremor_frames(amp, n=120, seed=0):
    rng = np.random.default_rng(seed)
    for i in range(n):
        d = rng.normal(0, amp, 2)
        Hm = pose_h(EX1, cx=640 + d[0] + 3 * amp * np.sin(i / 9), cy=360 + d[1], height=0.8,
                    angle=5 + 0.1 * amp * np.sin(i / 7))
        yield render(EX1, Hm, BG, seed=i)


def test_hand_tremor_is_read():
    # ~3 px/frame of tremor (cell 41 px): before the fix LOCK never ended (limit 2 px)
    tr = tracker(EX1.words)
    for f in tremor_frames(2.5):
        o = tr.update(f)
    assert o.state == State.TRACK and tr.solution.n_found == 8
    assert tr.solution.letters == EX1.grid
