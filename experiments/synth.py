"""Synthetic camera scenes with known ground truth (for T2 tests/experiments).

make_scene(rows=12, angle=30, tilt=0.2, fill=0.6) returns
    frame (1280x720 BGR), true_corners (4x2, letter area, sheet's TL,TR,BR,BL), grid
"""

from __future__ import annotations

import random

import cv2
import numpy as np

from make_test_sheet import DEFAULT_WORDS, place_words, render_sheet


def background(w=1280, h=720, seed=0):
    rng = np.random.default_rng(seed)
    base = np.array([90, 110, 135], np.float32)              # wooden table colour
    img = np.ones((h, w, 3), np.float32) * base
    img += cv2.resize(rng.normal(0, 25, (h // 20, w // 20, 3)).astype(np.float32), (w, h))
    img *= np.linspace(1.15, 0.8, w, dtype=np.float32)[None, :, None]   # light gradient
    return np.clip(img, 0, 255).astype(np.uint8)


def make_scene(rows=12, cols=None, angle=0.0, tilt=0.0, fill=0.6, noise=6.0,
               seed=0, w=1280, h=720, blank=False, font_path=None, with_words=False):
    """angle: rotation in degrees; tilt: 0..0.5 (top edge shorter -> paper
    leaning away); fill: sheet height as a fraction of the frame height."""
    cols = cols or rows
    rng = random.Random(seed)
    grid, placed = place_words(max(rows, cols), DEFAULT_WORDS, rng)
    grid = [row[:cols] for row in grid[:rows]]
    sheet, inner = render_sheet(grid, words=placed[:6], font_path=font_path)
    sheet = cv2.cvtColor(sheet, cv2.COLOR_GRAY2BGR)
    sh, sw = sheet.shape[:2]

    # destination quad: scaled, tilted rectangle, rotated around the centre
    s = fill * h / sh
    hw, hh = sw * s / 2, sh * s / 2
    dst = np.float32([[-hw * (1 - tilt), -hh], [hw * (1 - tilt), -hh], [hw, hh], [-hw, hh]])
    a = np.deg2rad(angle)
    R = np.float32([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    dst = dst @ R.T + np.float32([w / 2 + rng.uniform(-60, 60), h / 2 + rng.uniform(-30, 30)])
    src = np.float32([[0, 0], [sw, 0], [sw, sh], [0, sh]])
    M = cv2.getPerspectiveTransform(src, dst)

    frame = background(w, h, seed)
    if not blank:
        warped = cv2.warpPerspective(sheet, M, (w, h))
        mask = cv2.warpPerspective(np.full((sh, sw), 255, np.uint8), M, (w, h))
        frame[mask > 0] = warped[mask > 0]
    if noise:
        n = np.random.default_rng(seed).normal(0, noise, frame.shape)
        frame = np.clip(frame + n, 0, 255).astype(np.uint8)
    true = cv2.perspectiveTransform(inner.reshape(-1, 1, 2), M).reshape(-1, 2)
    if with_words:      # words placed in the grid (check with a search if cols < rows)
        return frame, true, grid, placed
    return frame, true, grid


def text_page_scene(seed=0, w=1280, h=720, angle=10):
    """A page of ordinary text (must be REJECTED by T2)."""
    rng = random.Random(seed)
    page = np.full((900, 700), 255, np.uint8)
    cv2.rectangle(page, (30, 30), (670, 870), 0, 6)          # even with a border!
    words = ["THE", "VISION", "IMAGE", "A", "SYSTEM", "OF", "AND", "CAMERA", "IS", "PAPER"]
    for y in range(90, 850, 36):
        line, x = "", 60
        while True:
            wd = rng.choice(words)
            if x + len(line + wd) * 16 > 640:
                break
            line += wd + " "
        cv2.putText(page, line, (60, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 0, 2, cv2.LINE_AA)
    page = cv2.cvtColor(page, cv2.COLOR_GRAY2BGR)
    frame = background(w, h, seed)
    M = cv2.getRotationMatrix2D((350, 450), angle, 0.7)
    M[:, 2] += [w / 2 - 350, h / 2 - 450]
    warped = cv2.warpAffine(page, M, (w, h))
    mask = cv2.warpAffine(np.full(page.shape[:2], 255, np.uint8), M, (w, h))
    frame[mask > 0] = warped[mask > 0]
    return frame
