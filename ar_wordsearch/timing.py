"""Speed measurement: FPS counter (median) and per-stage timers."""

from __future__ import annotations

import time
from collections import deque
from contextlib import contextmanager

import numpy as np


class FPSCounter:
    """Measures the time between consecutive frames.

    The project requires >= 15 FPS as a *median*, so we report the median
    (robust to a few slow frames) and also keep every frame time to save a
    full report at the end of the run.
    """

    def __init__(self, window: int = 30):
        self._recent = deque(maxlen=window)   # for the on-screen number
        self.all_dt: list[float] = []         # for the final report
        self._last: float | None = None

    def tick(self) -> None:
        now = time.perf_counter()
        if self._last is not None:
            dt = now - self._last
            self._recent.append(dt)
            self.all_dt.append(dt)
        self._last = now

    def reset_clock(self) -> None:
        """Call after a pause so the pause is not counted as one slow frame."""
        self._last = None

    @property
    def fps(self) -> float:
        if not self._recent:
            return 0.0
        return 1.0 / max(float(np.median(self._recent)), 1e-9)

    def summary(self) -> dict:
        if not self.all_dt:
            return {"frames": 0}
        fps = 1.0 / np.maximum(np.array(self.all_dt), 1e-9)
        return {
            "frames": len(self.all_dt) + 1,
            "fps_median": round(float(np.median(fps)), 2),
            "fps_mean": round(float(np.mean(fps)), 2),
            "fps_p10": round(float(np.percentile(fps, 10)), 2),  # slow frames
            "frame_ms_median": round(float(np.median(self.all_dt)) * 1000, 2),
        }


class StageTimer:
    """Times named pipeline stages.

        with timer("preprocess"):
            ...
    Displayed values are smoothed (exponential moving average) so the
    numbers on screen do not flicker; all raw samples are kept for reports.
    """

    def __init__(self, alpha: float = 0.1):
        self.alpha = alpha
        self.ema_ms: dict[str, float] = {}
        self.samples: dict[str, list[float]] = {}

    @contextmanager
    def __call__(self, name: str):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            ms = (time.perf_counter() - t0) * 1000.0
            self.samples.setdefault(name, []).append(ms)
            prev = self.ema_ms.get(name)
            self.ema_ms[name] = ms if prev is None else \
                (1 - self.alpha) * prev + self.alpha * ms

    def summary(self) -> dict:
        return {name: {"median_ms": round(float(np.median(v)), 3),
                       "mean_ms": round(float(np.mean(v)), 3),
                       "max_ms": round(float(np.max(v)), 3)}
                for name, v in self.samples.items()}
