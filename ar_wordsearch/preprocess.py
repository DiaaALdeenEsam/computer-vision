"""Image preprocessing for T1.

Two groups of functions:
  1. Used by the live pipeline: to_gray, downscale, denoise, clahe,
     binarize_otsu / binarize_adaptive, normalize_background, blur_score.
  2. Used by the experiments: psnr and functions that *degrade* a clean
     image on purpose (noise, motion blur, uneven lighting) so we can
     measure how well each filter / threshold recovers it.

Convention: binary images have INK = 255 (white) and PAPER = 0, because
contours and connected components treat white as the object.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# =========================================================== basic conversions

def to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def downscale(img: np.ndarray, max_width: int = 640) -> tuple[np.ndarray, float]:
    """Shrink so that width <= max_width. Returns (small, scale).

    scale = small / original, so a point (x, y) found in the small image is at
    (x / scale, y / scale) in the full frame. Grid detection (T2) runs on the
    small image (4x fewer pixels at 640 vs 1280 -> much faster); letter
    reading (T3) uses the full frame.
    INTER_AREA is the correct interpolation for shrinking (it averages pixels,
    so it also removes some noise and does not create aliasing).
    """
    h, w = img.shape[:2]
    if w <= max_width:
        return img, 1.0
    scale = max_width / w
    small = cv2.resize(img, (max_width, round(h * scale)),
                       interpolation=cv2.INTER_AREA)
    return small, scale


# ================================================================ noise filters

def denoise(gray: np.ndarray, method: str = "gaussian", ksize: int = 5) -> np.ndarray:
    """method: 'none' | 'gaussian' | 'median' | 'bilateral'.

    gaussian  : weighted average of neighbours. Fast, good for sensor
                (Gaussian) noise, but also blurs letter edges.
    median    : replaces each pixel by the median of its neighbourhood.
                Best for salt-and-pepper noise; keeps edges sharp.
    bilateral : averages only neighbours that are close in position AND in
                intensity -> smooths flat paper but keeps letter edges.
                Best edges, but by far the slowest.
    """
    if method == "none":
        return gray
    if method == "gaussian":
        return cv2.GaussianBlur(gray, (ksize, ksize), 0)
    if method == "median":
        return cv2.medianBlur(gray, ksize)
    if method == "bilateral":
        # d = neighbourhood diameter; sigmaColor = how different intensities
        # may be and still get averaged; sigmaSpace = spatial reach.
        return cv2.bilateralFilter(gray, ksize, 50, 50)
    raise ValueError(f"unknown denoise method: {method}")


# ============================================================ lighting / contrast

_CLAHE_CACHE: dict = {}


def clahe(gray: np.ndarray, clip: float = 2.0, tiles: int = 8) -> np.ndarray:
    """Contrast Limited Adaptive Histogram Equalization: equalizes contrast
    per tile, so a dark corner and a bright corner both get good contrast."""
    key = (clip, tiles)
    if key not in _CLAHE_CACHE:
        _CLAHE_CACHE[key] = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles))
    return _CLAHE_CACHE[key].apply(gray)


def normalize_background(gray: np.ndarray, ksize: int = 31) -> np.ndarray:
    """Estimate the paper (background) brightness with a large morphological
    closing (removes the dark thin letters), then divide by it. Result: paper
    becomes uniformly white even under a shadow or a light gradient."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    return cv2.divide(gray, background, scale=255)


# =================================================================== thresholds

def binarize_otsu(gray: np.ndarray) -> np.ndarray:
    """ONE global threshold, chosen automatically (Otsu) to best separate the
    two histogram peaks (ink / paper). Fails when lighting is uneven, because
    no single value can be right for both the bright and the dark side."""
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return binary


def binarize_adaptive(gray: np.ndarray, block: int = 31, c: int = 10) -> np.ndarray:
    """A DIFFERENT threshold for every pixel = (mean of its block x block
    neighbourhood) - c. Handles gradients and shadows. block should be
    larger than a letter stroke (odd number); c removes paper texture."""
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                 cv2.THRESH_BINARY_INV, block, c)


# ===================================================================== metrics

def psnr(reference: np.ndarray, test: np.ndarray) -> float:
    """Peak Signal-to-Noise Ratio in dB: 10*log10(255^2 / MSE).
    Higher = closer to the reference. inf when identical."""
    mse = np.mean((reference.astype(np.float64) - test.astype(np.float64)) ** 2)
    if mse == 0:
        return float("inf")
    return float(10.0 * np.log10(255.0 ** 2 / mse))


def blur_score(gray: np.ndarray) -> float:
    """Variance of the Laplacian: sharp images have strong edges -> high
    variance; blurred images -> low. Used later (T4) to skip blurred frames."""
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def edge_blur_ratio(gray: np.ndarray, ksize: int = 25) -> float:
    """Blur of the LETTER EDGES, independent of contrast and lighting.

    After background normalisation and a contrast stretch, a sharp print is
    almost only black or white; blur creates a band of grey pixels around
    every stroke. ratio = grey pixels / ink pixels.
      sharp ~0.77-0.93 | half resolution ~1.02-1.10 | motion blur > 1.2
    (The Laplacian variance of T1 also grows with contrast and noise, so it
    cannot compare two different images.)
    """
    n = normalize_background(gray, ksize | 1).astype(np.float32)
    lo, hi = np.percentile(n, 2), np.percentile(n, 98)
    n = np.clip((n - lo) / max(hi - lo, 1.0) * 255, 0, 255)
    ink = np.count_nonzero(n < 128)
    mid = np.count_nonzero((n > 50) & (n < 205))
    return float(mid / max(ink, 1))


def ink_f1(reference_bin: np.ndarray, test_bin: np.ndarray) -> float:
    """F1 score of ink pixels between two binary images (1.0 = identical).
    Used as a stand-in for 'reading accuracy' until the letter reader (T3)
    exists."""
    ref = reference_bin > 0
    tst = test_bin > 0
    tp = np.count_nonzero(ref & tst)
    fp = np.count_nonzero(~ref & tst)
    fn = np.count_nonzero(ref & ~tst)
    if tp == 0:
        return 0.0
    return float(2 * tp / (2 * tp + fp + fn))


# ============================================= synthetic degradations (experiments)

def add_gaussian_noise(gray: np.ndarray, sigma: float = 20.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noisy = gray.astype(np.float32) + rng.normal(0, sigma, gray.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def add_salt_pepper(gray: np.ndarray, amount: float = 0.05, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = gray.copy()
    r = rng.random(gray.shape)
    out[r < amount / 2] = 0
    out[r > 1 - amount / 2] = 255
    return out


def motion_blur_kernel(length: int, angle_deg: float = 0.0) -> np.ndarray:
    """A line of 1s of the given length and angle, normalized to sum 1.
    Convolving with it = averaging along the motion direction."""
    length = max(1, int(length))
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1.0
    if angle_deg:
        center = ((length - 1) / 2, (length - 1) / 2)
        rot = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
        k = cv2.warpAffine(k, rot, (length, length))
    return k / k.sum()


def add_motion_blur(img: np.ndarray, length: int = 15, angle_deg: float = 0.0) -> np.ndarray:
    if length <= 1:
        return img.copy()
    return cv2.filter2D(img, -1, motion_blur_kernel(length, angle_deg))


def add_uneven_illumination(gray: np.ndarray, strength: float = 0.6,
                            shadow: bool = True) -> np.ndarray:
    """Multiply by a left-to-right brightness gradient (+ optional soft
    shadow blob) to simulate a lamp on one side / a hand's shadow."""
    h, w = gray.shape
    xs = np.linspace(1.0, 1.0 - strength, w, dtype=np.float32)
    light = np.tile(xs, (h, 1))
    if shadow:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx, cy, r = w * 0.35, h * 0.6, min(h, w) * 0.25
        blob = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r * r)))
        light *= 1.0 - 0.45 * blob
    return np.clip(gray.astype(np.float32) * light, 0, 255).astype(np.uint8)


# ============================================================ live preprocessor

@dataclass
class PreprocessConfig:
    detect_width: int = 640        # width of the downscaled copy for T2
    denoise: str = "bilateral"     # chosen from the T1 experiment (see README)
    denoise_ksize: int = 5
    use_clahe: bool = False        # CLAHE did not help thresholding in T1 exp.
    threshold: str = "bgnorm"      # 'bgnorm' (background norm + Otsu) | 'adaptive' | 'otsu'
    adaptive_block: int = 31
    adaptive_c: int = 10


class Preprocessor:
    """Runs the T1 preprocessing on every frame and returns everything the
    next tasks need:

      full        : original BGR frame (T3 reads letters from here)
      full_gray   : gray version of the full frame
      small       : downscaled BGR copy (T2 detects the grid here)
      small_gray  : cleaned gray of the small copy
      small_bin   : binary (ink=255) of the small copy
      scale       : small / full
      sharpness   : blur_score of small_gray
    """

    def __init__(self, cfg: PreprocessConfig | None = None):
        self.cfg = cfg or PreprocessConfig()

    def __call__(self, frame: np.ndarray, timer=None) -> dict:
        c = self.cfg
        t = timer or _null_timer
        with t("downscale"):
            small, scale = downscale(frame, c.detect_width)
            small_gray = to_gray(small)
        with t("denoise"):
            small_gray = denoise(small_gray, c.denoise, c.denoise_ksize)
        with t("contrast"):
            if c.use_clahe:
                small_gray = clahe(small_gray)
        with t("threshold"):
            if c.threshold == "otsu":
                small_bin = binarize_otsu(small_gray)
            elif c.threshold == "bgnorm":
                small_bin = binarize_otsu(normalize_background(small_gray))
            else:
                small_bin = binarize_adaptive(small_gray, c.adaptive_block, c.adaptive_c)
        return {
            "full": frame,
            "full_gray": to_gray(frame),
            "small": small,
            "small_gray": small_gray,
            "small_bin": small_bin,
            "scale": scale,
            "sharpness": blur_score(small_gray),
        }


class _NullTimer:
    def __call__(self, name):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


_null_timer = _NullTimer()
