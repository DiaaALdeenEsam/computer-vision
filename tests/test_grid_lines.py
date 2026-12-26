"""T2: worksheets with ruled lines between the cells, straight and tilted."""
import cv2
import numpy as np
import pytest

from ar_wordsearch.grid import GridDetector
from ar_wordsearch.preprocess import Preprocessor


def sheet(n, thick, angle=0, tilt=0.0, seed=1):
    rng = np.random.default_rng(seed)
    cp, o = 60, 100
    size = n * cp
    im = np.full((size + 2 * o, size + 2 * o), 255, np.uint8)
    for r in range(n):
        for c in range(n):
            cv2.putText(im, chr(65 + rng.integers(26)), (o + c * cp + 16, o + r * cp + 44),
                        0, 1.3, 0, 3, cv2.LINE_AA)
    if thick:
        for i in range(1, n):
            cv2.line(im, (o + i * cp, o), (o + i * cp, o + size), 0, thick)
            cv2.line(im, (o, o + i * cp), (o + size, o + i * cp), 0, thick)
    cv2.rectangle(im, (o, o), (o + size, o + size), 0, 5)
    h = im.shape[0]
    src = np.float32([[0, 0], [h, 0], [h, h], [0, h]])
    dst = src.copy()
    dst[0, 0] += tilt * h / 2
    dst[1, 0] -= tilt * h / 2
    im = cv2.warpPerspective(im, cv2.getPerspectiveTransform(src, dst), (h, h), borderValue=255)
    R = cv2.getRotationMatrix2D((h / 2, h / 2), angle, 0.7)
    return cv2.cvtColor(cv2.warpAffine(im, R, (h, h), borderValue=255), cv2.COLOR_GRAY2BGR)


@pytest.mark.parametrize("n", [8, 10, 12, 16])
@pytest.mark.parametrize("thick", [0, 2, 4])
@pytest.mark.parametrize("angle,tilt", [(0, 0.0), (33, 0.2), (90, 0.3)])
def test_grid_size_with_and_without_lines(n, thick, angle, tilt):
    res = GridDetector().detect(Preprocessor()(sheet(n, thick, angle, tilt)))
    assert res.found, res.reason
    assert (res.rows, res.cols) == (n, n)
