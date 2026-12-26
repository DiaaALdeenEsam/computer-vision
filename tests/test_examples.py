"""Tests on the two real example images supplied with the project
(data/examples/).  Run:  python -m pytest -q"""

from pathlib import Path

import cv2
import numpy as np
import pytest

from ar_wordsearch.grid import GridDetector
from ar_wordsearch.preprocess import Preprocessor

EX = Path(__file__).resolve().parents[1] / "data" / "examples"
PRE, DET = Preprocessor(), GridDetector()


def load(name):
    img = cv2.imread(str(EX / name))
    assert img is not None, f"missing {name}"
    return img


def truth_grid(name):
    return (EX / name).read_text().split()


@pytest.mark.parametrize("image,grid", [("example_1.png", "example_1.grid.txt"),
                                        ("example_2.jpg", "example_2.grid.txt")])
def test_example_grid_size(image, grid):
    g = truth_grid(grid)
    res = DET.detect(PRE(load(image)))
    assert res.found, res.reason
    assert (res.rows, res.cols) == (len(g), len(g[0]))


def test_example_1_corners_on_frame():
    # inner edge of the frame measured from the pixels: x 100..1140, y 250..1290
    res = DET.detect(PRE(load("example_1.png")))
    true = np.float32([[100, 250], [1140, 250], [1140, 1290], [100, 1290]])
    assert np.abs(res.corners - true).max() < 1.5


@pytest.mark.parametrize("angle", [0, 45, 90, 135, 180, 270, 330])
def test_example_2_rotated(angle):
    img = load("example_2.jpg")
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 0.8)
    rot = cv2.warpAffine(img, M, (w, h), borderValue=(70, 100, 130))
    res = DET.detect(PRE(rot))
    assert res.found and (res.rows, res.cols) == (12, 12)
