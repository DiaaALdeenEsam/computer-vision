"""Unit tests for T2 (grid detection).  Run:  python -m pytest -q"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

from ar_wordsearch.grid import (DIRECTIONS, GridDetector, build_cells, comb_score,  # noqa: E402
                                estimate_count, map_points, order_corners, trim_frame)
from ar_wordsearch.preprocess import Preprocessor  # noqa: E402
from synth import background, make_scene, text_page_scene  # noqa: E402

PRE = Preprocessor()
DET = GridDetector()


def corner_error(found, true):
    return min(np.linalg.norm(np.roll(found, k, 0) - true, axis=1).mean() for k in range(4))


# ------------------------------------------------------------ corner order
@pytest.mark.parametrize("angle", [0, 30, 45, 90, 180, 270, 315])
def test_order_corners_clockwise_any_rotation(angle):
    sq = np.float32([[0, 0], [100, 0], [100, 100], [0, 100]]) - 50
    a = np.deg2rad(angle)
    R = np.float32([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    pts = sq @ R.T + 200
    shuffled = pts[[2, 0, 3, 1]]
    out = order_corners(shuffled)
    # same set of points
    assert sorted(map(tuple, np.round(out, 3))) == sorted(map(tuple, np.round(pts, 3)))
    # clockwise on screen (y down) -> positive signed area
    x, y = out[:, 0], out[:, 1]
    assert 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) > 0
    # starts at the corner nearest the image top-left
    assert np.argmin(out.sum(axis=1)) == 0


# ---------------------------------------------------------- counting
def synthetic_profile(n, pad=0.0, L=400, letter=0.7):
    s = L / (n + 2 * pad)
    x = np.arange(L)
    pos = (x - pad * s) / s
    inside = (pos >= 0) & (pos < n)
    frac = pos - np.floor(pos)
    return (inside & (np.abs(frac - 0.5) < letter / 2)).astype(float) * 0.3


@pytest.mark.parametrize("n", range(8, 17))
def test_estimate_count_exact(n):
    got, _, score = estimate_count(synthetic_profile(n))
    assert got == n and score > 0.9


@pytest.mark.parametrize("n,pad", [(8, 0.3), (12, 0.5), (16, 0.2)])
def test_estimate_count_with_margin(n, pad):
    got, gpad, _ = estimate_count(synthetic_profile(n, pad))
    assert got == n and abs(gpad - pad) <= 0.1


def test_16_not_confused_with_8():
    p = synthetic_profile(16)
    assert comb_score(p, 16) > 0.9
    assert estimate_count(p)[0] == 16


def test_trim_frame():
    img = np.zeros((100, 100), np.uint8)
    img[:4, :] = img[-4:, :] = img[:, :4] = img[:, -4:] = 255
    assert trim_frame(img) == (4, 96, 4, 96)


# ----------------------------------------------------------- cell map
def test_cells_and_neighbours():
    H_inv = np.eye(3)
    cells = build_cells(10, 12, 40, H_inv)
    assert len(cells) == 10 and len(cells[0]) == 12
    assert cells[5][6].center == (6.5 * 40, 5.5 * 40)
    assert len(cells[5][6].neighbors) == 8
    assert cells[5][6].neighbors["NE"] == (4, 7)
    assert len(cells[0][0].neighbors) == 3            # corner cell
    assert len(cells[0][5].neighbors) == 5            # edge cell
    assert set(DIRECTIONS) == {"N", "NE", "E", "SE", "S", "SW", "W", "NW"}


# ---------------------------------------------------- full detection
@pytest.mark.parametrize("size,angle,tilt", [(8, 0, 0), (10, 33, 0.2), (12, 45, 0),
                                             (14, 160, 0.35), (16, 290, 0.1)])
def test_detect_synthetic(size, angle, tilt):
    frame, true, _ = make_scene(size, angle=angle, tilt=tilt, seed=size)
    res = DET.detect(PRE(frame))
    assert res.found, res.reason
    assert (res.rows, res.cols) == (size, size)
    assert corner_error(res.corners, true) < 1.0          # sub-pixel refinement
    # homography round trip: corners -> warped rectangle -> back
    W, H = res.cols * res.cell_px, res.rows * res.cell_px
    assert np.allclose(map_points(res.corners, res.H), [[0, 0], [W, 0], [W, H], [0, H]], atol=1e-2)
    assert np.allclose(map_points(map_points(res.corners, res.H), res.H_inv), res.corners, atol=1e-2)
    assert res.warped_gray.shape == (H, W)


def test_non_square_grid():
    frame, _, _ = make_scene(10, cols=14, angle=20, seed=3)
    res = DET.detect(PRE(frame))
    assert res.found and (res.rows, res.cols) == (10, 14)


@pytest.mark.parametrize("frame_fn", [lambda: text_page_scene(1),
                                      lambda: background(seed=2),
                                      lambda: make_scene(12, seed=4, blank=True)[0]])
def test_rejection(frame_fn):
    assert not DET.detect(PRE(frame_fn())).found
