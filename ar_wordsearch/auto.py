"""Live mode: measure each frame and apply only the fix it needs.

impulse (salt & pepper) noise -> median 3 | grain (Gaussian noise) -> bilateral 5
low contrast -> linear stretch.  A clean frame is returned unchanged.
Rotation and tilt need no step here: the homography of T2 rectifies the grid and
the 4 orientations are tried when reading.
"""
import cv2
import numpy as np

_K = np.float32([[1, -2, 1], [-2, 4, -2], [1, -2, 1]])
NOISE_SIGMA, IMPULSE_FRAC, MIN_RANGE = 7.0, 0.01, 110


def auto_enhance(frame):
    """-> (frame for reading, list of applied fixes)."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    crop = gray[max(h // 2 - 200, 0):h // 2 + 200, max(w // 2 - 200, 0):w // 2 + 200]
    out, done = frame, []
    diff = cv2.absdiff(crop, cv2.medianBlur(crop, 3))
    if np.mean((diff > 60) & ((crop < 10) | (crop > 245))) > IMPULSE_FRAC:
        out, done = cv2.medianBlur(out, 3), ["median"]
    else:   # the median of the response ignores letter edges (they are a minority)
        sigma = np.median(np.abs(cv2.filter2D(crop, cv2.CV_32F, _K))) / (0.6745 * 6)
        if sigma > NOISE_SIGMA:
            out, done = cv2.bilateralFilter(out, 5, 50, 5), ["bilateral"]
    lo, hi = np.percentile(gray[::4, ::4], (1, 99))
    if 10 < hi - lo < MIN_RANGE:
        out = cv2.convertScaleAbs(out, alpha=220.0 / (hi - lo), beta=20 - lo * 220.0 / (hi - lo))
        done.append("contrast")
    return out, done
