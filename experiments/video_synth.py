"""Synthetic camera videos with ground truth, for T4 (tracking) experiments.

A sheet (real scan example_1.png, or a generated sheet) is placed in 3D:
rotated around the camera axis (angle), tilted away from the camera
(tilt_x / tilt_y in DEGREES) and projected with a pinhole camera (f=1000 px).
For every frame we know the true corners of the letter area.

Extras: hand (skin-coloured palm + fingers, covers cells), moving shadow,
brightness change, motion blur along the motion, sensor noise.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from make_test_sheet import DEFAULT_WORDS, place_words, render_sheet

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / "data" / "examples"
W, H, F = 1280, 720, 1000.0


@dataclass
class Sheet:
    img: np.ndarray              # BGR
    corners: np.ndarray          # letter area corners in the sheet image (TL,TR,BR,BL)
    grid: list[str]              # true letters
    words: list[str]


def sheet_example1() -> Sheet:
    img = cv2.imread(str(EX / "example_1.png"))
    corners = np.float32([[100, 250], [1140, 250], [1140, 1290], [100, 1290]])
    grid = (EX / "example_1.grid.txt").read_text().split()
    words = (EX / "words.txt").read_text().split()
    return Sheet(img, corners, grid, words)


def sheet_generated(n=12, seed=0, font_path=None, words=None) -> Sheet:
    rng = random.Random(seed)
    grid, placed = place_words(n, words or DEFAULT_WORDS, rng)
    img, corners = render_sheet(grid, words=placed[:6], font_path=font_path)
    return Sheet(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), corners,
                 ["".join(r) for r in grid], placed[:8] + ["ROBOT"])


def background(seed=0):
    rng = np.random.default_rng(seed)
    base = np.array([80, 105, 135], np.float32)
    img = np.ones((H, W, 3), np.float32) * base
    grain = cv2.resize(rng.normal(0, 18, (H // 4, W // 40, 1)).astype(np.float32), (W, H))
    img += grain[..., None] if grain.ndim == 2 else grain
    return np.clip(img, 0, 255).astype(np.uint8)


def pose_h(sheet: Sheet, cx=W / 2, cy=H / 2, height=0.75, angle=0.0, tilt_x=0.0, tilt_y=0.0):
    """Homography sheet image -> frame. height = sheet height / frame height
    when the sheet faces the camera; angle = in-plane rotation (deg);
    tilt_x / tilt_y = rotation of the paper away from the camera (deg)."""
    sh, sw = sheet.img.shape[:2]
    s = height * H / sh
    X = np.float32([[0, 0], [sw, 0], [sw, sh], [0, sh]]) - [sw / 2, sh / 2]
    P = np.hstack([X * s, np.zeros((4, 1))])                     # on the plane z=0
    ax, ay, az = np.deg2rad([tilt_x, tilt_y, angle])
    Rx = np.array([[1, 0, 0], [0, np.cos(ax), -np.sin(ax)], [0, np.sin(ax), np.cos(ax)]])
    Ry = np.array([[np.cos(ay), 0, np.sin(ay)], [0, 1, 0], [-np.sin(ay), 0, np.cos(ay)]])
    Rz = np.array([[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1]])
    Pc = P @ (Rx @ Ry @ Rz).T + [0, 0, F]
    img_pts = F * Pc[:, :2] / Pc[:, 2:3] + [cx, cy]
    src = np.float32([[0, 0], [sw, 0], [sw, sh], [0, sh]])
    return cv2.getPerspectiveTransform(src, img_pts.astype(np.float32))


def true_corners(sheet: Sheet, Hm) -> np.ndarray:
    return cv2.perspectiveTransform(sheet.corners.reshape(-1, 1, 2), Hm).reshape(-1, 2)


def hand_mask(cx, cy, size, angle=0.0) -> np.ndarray:
    """A palm with 4 fingers (filled), size = palm width in px."""
    m = np.zeros((H, W), np.uint8)
    a = np.deg2rad(angle)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])

    def tr(pts):
        return (np.array(pts, np.float32) @ R.T + [cx, cy]).astype(np.int32)

    s = size
    cv2.fillPoly(m, [tr([[-s / 2, 0], [s / 2, 0], [s * 0.45, s * 1.6], [-s * 0.45, s * 1.6]])], 255)
    cv2.ellipse(m, tuple(tr([[0, 0]])[0]), (int(s / 2), int(s * 0.45)), angle, 0, 360, 255, -1)
    for i, fx in enumerate((-0.36, -0.12, 0.12, 0.36)):
        length = s * (0.75 + 0.2 * (i in (1, 2)))
        cv2.line(m, tuple(tr([[fx * s, 0]])[0]), tuple(tr([[fx * s, -length]])[0]), 255,
                 int(s * 0.2), cv2.LINE_AA)
    return m


def render(sheet: Sheet, Hm, bg, hand=None, shadow=None, gain=1.0, blur_vec=(0, 0),
           noise=4.0, seed=0) -> np.ndarray:
    frame = bg.copy()
    sh, sw = sheet.img.shape[:2]
    warped = cv2.warpPerspective(sheet.img, Hm, (W, H), flags=cv2.INTER_AREA)
    mask = cv2.warpPerspective(np.full((sh, sw), 255, np.uint8), Hm, (W, H))
    frame[mask > 127] = warped[mask > 127]
    f = frame.astype(np.float32) * gain
    if shadow is not None:                          # (cx, cy, radius, strength)
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        cx, cy, r, k = shadow
        f *= (1 - k * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r * r)))[..., None]
    if hand is not None:
        hm = cv2.GaussianBlur(hand, (5, 5), 0).astype(np.float32)[..., None] / 255
        skin = np.empty_like(f)
        skin[:] = (120, 150, 205)
        shade = cv2.GaussianBlur(hand, (61, 61), 0).astype(np.float32)[..., None] / 255
        f = f * (1 - hm) + skin * (0.75 + 0.25 * shade) * hm
    f = np.clip(f, 0, 255).astype(np.uint8)
    L = int(round(np.hypot(*blur_vec)))
    if L > 1:                                       # motion blur along the motion
        k = np.zeros((L, L), np.float32)
        k[L // 2, :] = 1
        ang = np.degrees(np.arctan2(blur_vec[1], blur_vec[0]))
        k = cv2.warpAffine(k, cv2.getRotationMatrix2D(((L - 1) / 2, (L - 1) / 2), ang, 1), (L, L))
        f = cv2.filter2D(f, -1, k / k.sum())
    if noise:
        f = np.clip(f + np.random.default_rng(seed).normal(0, noise, f.shape), 0, 255).astype(np.uint8)
    return f


def cells_covered(sheet: Sheet, Hm, hand, rows, cols, thr=0.3) -> np.ndarray:
    """Ground truth: which cells (sheet orientation) are covered > thr by the hand."""
    Hinv = np.linalg.inv(Hm)
    out = np.zeros((rows, cols), bool)
    c = sheet.corners
    for r in range(rows):
        for cc in range(cols):
            u0, v0 = cc / cols, r / rows
            pts = []
            for du in np.linspace(0.1, 0.9, 5):
                for dv in np.linspace(0.1, 0.9, 5):
                    u, v = u0 + du / cols, v0 + dv / rows
                    top = c[0] + (c[1] - c[0]) * u
                    bot = c[3] + (c[2] - c[3]) * u
                    pts.append(top + (bot - top) * v)
            fp = cv2.perspectiveTransform(np.float32(pts).reshape(-1, 1, 2), Hm).reshape(-1, 2)
            inside = [(0 <= x < W and 0 <= y < H and hand[int(y), int(x)] > 0) for x, y in fp]
            out[r, cc] = np.mean(inside) > thr
    _ = Hinv
    return out
