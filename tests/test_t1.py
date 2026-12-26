"""Unit tests for T1.  Run:  python -m pytest -q"""

import time

import cv2
import numpy as np
import pytest

from ar_wordsearch import preprocess as P
from ar_wordsearch.timing import FPSCounter, StageTimer
from ar_wordsearch.video_source import VideoSource


# ------------------------------------------------------------------ helpers
def letters_image(h=240, w=320):
    img = np.full((h, w), 255, np.uint8)
    for i, ch in enumerate("ABCDE"):
        cv2.putText(img, ch, (20 + i * 55, 140), cv2.FONT_HERSHEY_SIMPLEX, 2, 0, 4)
    return img


# ------------------------------------------------------------- VideoSource
def test_image_folder_same_interface(tmp_path):
    for i in range(3):
        cv2.imwrite(str(tmp_path / f"{i}.png"), np.full((50, 60, 3), i * 50, np.uint8))
    (tmp_path / "notes.txt").write_text("ignored")
    with VideoSource(str(tmp_path)) as src:
        assert src.kind == "images" and len(src) == 3
        frames = list(src)
    assert len(frames) == 3
    assert frames[0].shape == (50, 60, 3)
    assert frames[2][0, 0, 0] == 100          # sorted by name


def test_image_folder_loop(tmp_path):
    cv2.imwrite(str(tmp_path / "a.png"), np.zeros((10, 10, 3), np.uint8))
    src = VideoSource(str(tmp_path), loop=True)
    assert all(src.read()[0] for _ in range(5))


def test_video_file(tmp_path):
    path = str(tmp_path / "v.avi")
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 20, (64, 48))
    for i in range(10):
        vw.write(np.full((48, 64, 3), i * 20, np.uint8))
    vw.release()
    with VideoSource(path) as src:
        assert src.kind == "video"
        n = sum(1 for _ in src)
    assert n == 10


def test_missing_source():
    with pytest.raises(IOError):
        VideoSource("does_not_exist.mp4")


# ------------------------------------------------ camera backend (B1, fake camera)
class FakeCap:
    """Stands in for cv2.VideoCapture: `speeds` = frame time (s) per backend id,
    None = cannot open."""
    speeds: dict = {}
    opened: list = []

    def __init__(self, index, backend=None):
        self.backend = backend
        self.dt = self.speeds.get(backend)
        FakeCap.opened.append(backend)

    def isOpened(self):
        return self.dt is not None

    def set(self, *a):
        return True

    def get(self, prop):
        if prop == cv2.CAP_PROP_FOURCC:
            return cv2.VideoWriter_fourcc(*"MJPG")
        return {cv2.CAP_PROP_FRAME_WIDTH: 1280, cv2.CAP_PROP_FRAME_HEIGHT: 720}.get(prop, 0)

    def read(self):
        time.sleep(self.dt)
        return True, np.zeros((720, 1280, 3), np.uint8)

    def release(self):
        pass


def _fake_camera(monkeypatch, speeds):
    from ar_wordsearch import video_source as vs
    FakeCap.speeds, FakeCap.opened = speeds, []
    monkeypatch.setattr(vs.cv2, "VideoCapture", FakeCap)
    real_order = vs.camera_backend_order                 # behave like Windows on any OS
    monkeypatch.setattr(vs, "camera_backend_order", lambda choice="auto": real_order(choice, "nt"))
    monkeypatch.setattr(VideoSource, "measure_frames", 5)


def test_backend_order():
    from ar_wordsearch.video_source import camera_backend_order, fourcc_str
    assert camera_backend_order("auto", "nt") == ["msmf", "dshow"]
    assert camera_backend_order("auto", "posix") == ["any"]
    assert camera_backend_order("dshow", "nt") == ["dshow"]
    assert fourcc_str(cv2.VideoWriter_fourcc(*"YUY2")) == "YUY2"
    assert fourcc_str(22) == "0x00000016"


def test_camera_auto_keeps_fast_msmf(monkeypatch):
    _fake_camera(monkeypatch, {cv2.CAP_MSMF: 0.01, cv2.CAP_DSHOW: 0.01})
    src = VideoSource("0")
    assert src.backend == "msmf" and src.fourcc == "MJPG"
    assert src.measured_fps > 40
    assert FakeCap.opened == [cv2.CAP_MSMF]            # DirectShow not even tried


def test_camera_auto_falls_back_to_dshow(monkeypatch):
    _fake_camera(monkeypatch, {cv2.CAP_MSMF: None, cv2.CAP_DSHOW: 0.01})
    src = VideoSource("0")
    assert src.backend == "dshow" and "msmf: cannot open" in src.camera_log


def test_camera_slow_msmf_tries_dshow_and_keeps_faster(monkeypatch):
    # the bug: a slow backend (8 fps) was used without measuring
    _fake_camera(monkeypatch, {cv2.CAP_MSMF: 0.01, cv2.CAP_DSHOW: 0.12})
    monkeypatch.setattr("ar_wordsearch.video_source.GOOD_FPS", 200.0)   # msmf "too slow" too
    src = VideoSource("0")
    assert src.backend == "msmf"                       # reopened: it was the faster one
    assert FakeCap.opened == [cv2.CAP_MSMF, cv2.CAP_DSHOW, cv2.CAP_MSMF]


def test_camera_forced_backend(monkeypatch):
    _fake_camera(monkeypatch, {cv2.CAP_MSMF: 0.01, cv2.CAP_DSHOW: 0.01})
    assert VideoSource("0", backend="dshow").backend == "dshow"


def test_camera_none_works(monkeypatch):
    _fake_camera(monkeypatch, {cv2.CAP_MSMF: None, cv2.CAP_DSHOW: None})
    with pytest.raises(IOError, match="cannot open"):
        VideoSource("0")


# ---------------------------------------------------------------- timing
def test_fps_counter_median():
    fps = FPSCounter()
    for _ in range(6):
        fps.tick()
        time.sleep(0.02)
    assert 25 < fps.fps < 55
    assert fps.summary()["frames"] == 6


def test_stage_timer():
    t = StageTimer()
    with t("a"):
        time.sleep(0.01)
    assert t.samples["a"][0] >= 9


# ------------------------------------------------------------ preprocessing
def test_downscale_keeps_aspect_and_scale():
    img = np.zeros((720, 1280, 3), np.uint8)
    small, s = P.downscale(img, 640)
    assert small.shape[:2] == (360, 640) and s == 0.5
    same, s2 = P.downscale(small, 1000)
    assert same is small and s2 == 1.0


def test_psnr():
    a = letters_image()
    assert P.psnr(a, a) == float("inf")
    b = P.add_gaussian_noise(a, 20)
    ours = P.psnr(a, b)
    assert abs(ours - cv2.PSNR(a, b)) < 1e-6      # matches OpenCV


@pytest.mark.parametrize("method", ["gaussian", "median", "bilateral"])
def test_filters_improve_psnr(method):
    clean = letters_image()
    noisy = P.add_gaussian_noise(clean, 25)
    assert P.psnr(clean, P.denoise(noisy, method, 5)) > P.psnr(clean, noisy)


def test_median_best_for_salt_pepper():
    clean = letters_image()
    noisy = P.add_salt_pepper(clean, 0.05)
    scores = {m: P.psnr(clean, P.denoise(noisy, m, 5)) for m in ("gaussian", "median")}
    assert scores["median"] > scores["gaussian"]


def test_binary_ink_is_white():
    b = P.binarize_adaptive(letters_image())
    assert set(np.unique(b)) <= {0, 255}
    assert np.count_nonzero(b) < b.size * 0.5      # ink is the minority


def test_adaptive_beats_otsu_under_uneven_light():
    clean = letters_image()
    ref = P.binarize_adaptive(clean)
    lit = P.add_uneven_illumination(clean, 0.8, shadow=True)
    assert P.ink_f1(ref, P.binarize_adaptive(lit)) > P.ink_f1(ref, P.binarize_otsu(lit))


def test_motion_blur_kernel_and_sharpness():
    k = P.motion_blur_kernel(15, 30)
    assert abs(k.sum() - 1) < 1e-5
    img = letters_image()
    assert P.blur_score(P.add_motion_blur(img, 15)) < P.blur_score(img)


def test_preprocessor_outputs():
    frame = cv2.cvtColor(cv2.resize(letters_image(), (1280, 720)), cv2.COLOR_GRAY2BGR)
    out = P.Preprocessor()(frame)
    assert out["small"].shape[:2] == (360, 640)
    assert out["small_bin"].shape == (360, 640)
    assert out["full"] is frame and out["scale"] == 0.5
