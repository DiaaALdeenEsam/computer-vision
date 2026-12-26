"""VideoSource: one class, one interface, three kinds of input.

    VideoSource("0")            -> webcam number 0
    VideoSource("demo.mp4")     -> video file
    VideoSource("snapshots/")   -> folder of images (sorted by name)
    VideoSource("sheet.png")    -> a single image

Every kind is used the same way:

    with VideoSource("0") as src:
        while True:
            ok, frame = src.read()
            if not ok:
                break
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
BACKENDS = {"msmf": cv2.CAP_MSMF, "dshow": cv2.CAP_DSHOW, "any": cv2.CAP_ANY}
GOOD_FPS = 20.0                  # a backend this fast is kept without trying others


def camera_backend_order(choice: str = "auto", os_name: str = os.name) -> list[str]:
    """Backends to try, in order. auto = MSMF then DirectShow on Windows."""
    if choice != "auto":
        return [choice]
    return ["msmf", "dshow"] if os_name == "nt" else ["any"]


def fourcc_str(value) -> str:
    """FOURCC code as 4 characters ('MJPG', 'YUY2'), or hex if not printable."""
    v = int(value) & 0xFFFFFFFF
    s = "".join(chr((v >> 8 * i) & 0xFF) for i in range(4))
    return s if s.isprintable() and s.strip() else f"0x{v:08x}"


def measure_capture_fps(cap, n: int = 15, warmup: int = 3) -> float:
    """Frames per second the camera really delivers (cap.read() only)."""
    for _ in range(warmup):
        cap.read()
    ok, t0 = 0, time.perf_counter()
    for _ in range(n):
        ok += bool(cap.read()[0])
    dt = time.perf_counter() - t0
    return ok / dt if ok and dt > 0 else 0.0


class VideoSource:
    measure_frames = 15           # frames read at start-up to measure the camera FPS

    def __init__(self, source, width: int = 1280, height: int = 720,
                 loop: bool = False, backend: str = "auto"):
        """
        source : str | int
            camera index ("0", "1", ...), video path, image path, or image folder.
        width, height : requested camera resolution (cameras only).
        loop : restart a video file / image folder when it ends.
        backend : cameras only: 'auto' | 'msmf' | 'dshow' | 'any'.
        """
        self.source = str(source)
        self.loop = loop
        self.frame_index = 0          # number of frames returned so far
        self._cap = None              # cv2.VideoCapture for camera/video
        self._images: list[Path] = [] # file list for image folder
        self._img_pos = 0
        self.backend_choice = backend
        self.backend = None           # camera backend actually used
        self.fourcc = None            # camera pixel format actually delivered
        self.measured_fps = 0.0       # camera FPS measured at start-up
        self.camera_log: list[str] = []

        if self.source.isdigit():
            self.kind = "camera"
            self._open_camera(int(self.source), width, height)
        elif os.path.isdir(self.source):
            self.kind = "images"
            self._images = sorted(p for p in Path(self.source).iterdir()
                                  if p.suffix.lower() in IMAGE_EXTS)
            if not self._images:
                raise IOError(f"No images found in folder: {self.source}")
        elif Path(self.source).suffix.lower() in IMAGE_EXTS:
            if not os.path.isfile(self.source):
                raise IOError(f"Image not found: {self.source}")
            self.kind = "images"
            self._images = [Path(self.source)]
        else:
            if not os.path.isfile(self.source):
                raise IOError(f"Video not found: {self.source}")
            self.kind = "video"
            self._cap = cv2.VideoCapture(self.source)
            if not self._cap.isOpened():
                raise IOError(f"Cannot open video: {self.source}")

    # ------------------------------------------------------------------ camera
    def _configure(self, cap, width: int, height: int) -> None:
        # MJPG lets many USB webcams deliver 1280x720 at 30 FPS (raw YUYV is
        # often limited to ~8-10 FPS at that size). Some drivers ignore it:
        # that is why the capture FPS is MEASURED below, not assumed.
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)        # always the newest frame

    def _open_camera(self, index: int, width: int, height: int) -> None:
        """Open the camera with the first backend that delivers frames fast.

        Windows, --backend auto: Media Foundation (MSMF) first, DirectShow as
        fallback. Measured on our laptop webcam at 1280x720: DirectShow gave
        YUY2 at 8 FPS (MJPG request ignored), MSMF 33 FPS. A backend that
        opens but delivers < GOOD_FPS is kept only if no other one is faster.
        """
        tried = []                                   # (name, fps) per backend
        best = None
        order = camera_backend_order(self.backend_choice)
        for i, name in enumerate(order):
            cap = cv2.VideoCapture(index, BACKENDS[name])
            if not cap.isOpened():
                cap.release()
                self.camera_log.append(f"{name}: cannot open")
                continue
            self._configure(cap, width, height)
            fps = measure_capture_fps(cap, self.measure_frames)
            self.camera_log.append(f"{name}: {fps:.1f} fps")
            tried.append((name, fps))
            if fps > 0 and (best is None or fps > best[1]):
                best = (name, fps)
            if fps >= GOOD_FPS or i == len(order) - 1:
                if best is not None and best[0] == name:
                    self._set_camera(cap, name, fps)
                    return
            cap.release()                            # cameras are exclusive: close before the next try
        if best is None:
            raise IOError(f"Cannot open camera {index} ({'; '.join(self.camera_log) or 'no backend'})")
        # the best backend was not the last one tried: open it again
        cap = cv2.VideoCapture(index, BACKENDS[best[0]])
        self._configure(cap, width, height)
        fps = measure_capture_fps(cap, self.measure_frames)
        self._set_camera(cap, best[0], fps)

    def _set_camera(self, cap, name: str, fps: float) -> None:
        self._cap = cap
        self.backend = name
        self.fourcc = fourcc_str(cap.get(cv2.CAP_PROP_FOURCC))
        self.measured_fps = fps

    # ------------------------------------------------------------------ API
    @property
    def is_live(self) -> bool:
        return self.kind == "camera"

    @property
    def is_still(self) -> bool:
        """True for image sources (the app then steps through them by key)."""
        return self.kind == "images"

    @property
    def fps(self) -> float:
        """FPS of the source, 0 when unknown. Cameras: the MEASURED capture
        FPS (DirectShow reports -1, MSMF a nominal 30 whatever it delivers)."""
        if self.kind == "camera" and self.measured_fps > 0:
            return float(self.measured_fps)
        if self._cap is not None:
            v = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)
            return v if v > 0 else 0.0
        return 0.0

    @property
    def resolution(self) -> tuple[int, int]:
        if self._cap is not None:
            return (int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                    int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        return (0, 0)

    def __len__(self) -> int:
        if self.kind == "images":
            return len(self._images)
        if self.kind == "video":
            return int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        return 0  # live camera: unknown / infinite

    @property
    def current_name(self) -> str:
        """File name of the last image returned (useful for logs)."""
        if self.kind == "images" and self._img_pos > 0:
            return self._images[self._img_pos - 1].name
        return f"frame_{self.frame_index:06d}"

    def read(self) -> tuple[bool, np.ndarray | None]:
        """Return (ok, BGR frame). ok=False means the source has ended."""
        if self.kind == "images":
            if self._img_pos >= len(self._images):
                if not self.loop:
                    return False, None
                self._img_pos = 0
            path = self._images[self._img_pos]
            self._img_pos += 1
            # imdecode+fromfile also works with non-ASCII (e.g. Arabic) paths
            frame = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8),
                                 cv2.IMREAD_COLOR)
            if frame is None:
                return self.read()          # skip unreadable file
        else:
            ok, frame = self._cap.read()
            if not ok and self.kind == "video" and self.loop:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self._cap.read()
            if not ok:
                return False, None
        self.frame_index += 1
        return True, frame

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    # context manager + iterator ------------------------------------------
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()

    def __iter__(self):
        while True:
            ok, frame = self.read()
            if not ok:
                return
            yield frame

    def __repr__(self) -> str:
        return f"VideoSource(kind={self.kind!r}, source={self.source!r})"
