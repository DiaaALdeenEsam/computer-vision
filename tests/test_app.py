"""Tests for the live loop helpers (app.py) - fixes found in the audit."""

import cv2
import numpy as np

from ar_wordsearch.app import Recorder


def frames(n, h=72, w=128):
    return [np.full((h, w, 3), (i * 10) % 255, np.uint8) for i in range(n)]


def video_info(path):
    cap = cv2.VideoCapture(str(path))
    n, fps = cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return n, fps


# ------------------------------------------------------------------ B2: --record
def test_record_unknown_source_fps(tmp_path):
    # DirectShow reports CAP_PROP_FPS = -1: the writer got fps=-1 -> 0-byte file
    path = tmp_path / "out.mp4"
    rec = Recorder(path, fps_hint=-1.0, live=False)
    for f in frames(20):
        rec.write(f)
    rec.close()
    n, fps = video_info(path)
    assert n == 20 and fps == 30


def test_record_live_uses_loop_fps(tmp_path):
    path = tmp_path / "live.mp4"
    rec = Recorder(path, fps_hint=30.0, live=True, probe=10)
    for f in frames(25):
        rec.write(f, loop_fps=12.5)          # the app really ran at 12.5 fps
    rec.close(12.5)
    n, fps = video_info(path)
    assert n == 25 and abs(fps - 12.5) < 0.1


def test_record_short_live_run(tmp_path):
    path = tmp_path / "short.mp4"
    rec = Recorder(path, fps_hint=0, live=True, probe=15)
    for f in frames(5):
        rec.write(f, loop_fps=20)
    rec.close(20)
    assert video_info(path)[0] == 5


def test_record_creates_missing_folder(tmp_path):
    path = tmp_path / "new" / "dir" / "out.mp4"
    rec = Recorder(path, fps_hint=25, live=False)
    rec.write(frames(1)[0])
    rec.close()
    assert path.exists() and path.stat().st_size > 0


def test_record_unwritable_path_is_reported_not_silent(tmp_path, capsys):
    rec = Recorder(tmp_path, fps_hint=25, live=False)     # a folder, not a file
    rec.write(frames(1)[0])
    rec.close()
    assert rec.failed and "ERROR" in capsys.readouterr().out


# ------------------------------------------------------------------ T5.3: --mirror
def run_app_on(img, tmp_path, *extra):
    from pathlib import Path

    from ar_wordsearch.__main__ import parse_args
    from ar_wordsearch.app import run
    src = tmp_path / "frame.png"
    cv2.imwrite(str(src), img)
    words = Path(__file__).resolve().parents[1] / "data" / "examples" / "words.txt"
    args = parse_args(["--source", str(src), "--words", str(words), "--no-display",
                       "--max-frames", "40", "--results-dir", str(tmp_path / "res"), *extra])
    return run(args)


def mirrored_example_2():
    from pathlib import Path
    ex = Path(__file__).resolve().parents[1] / "data" / "examples" / "example_2.jpg"
    return cv2.flip(cv2.imread(str(ex)), 1)          # what a mirroring webcam delivers


def test_mirror_option_reads_a_mirrored_camera_image(tmp_path):
    rep = run_app_on(mirrored_example_2(), tmp_path, "--mirror")
    words = rep["last_solution"]["words"]
    assert rep["last_state"] == "TRACK"
    assert sum(s == "found" for s in words.values()) == 8 and words["ROBOT"] == "not_found"


def test_mirrored_image_without_mirror_reports_no_word(tmp_path):
    # mirrored letters cannot be read: no word may be claimed, not even "uncertain"
    rep = run_app_on(mirrored_example_2(), tmp_path)
    words = rep["last_solution"]["words"]
    assert all(s == "not_found" for s in words.values()), words


# ------------------------------------------------- --record with a bad extension
def test_record_bad_extension_leaves_no_empty_file(tmp_path, capsys):
    # 'demo_test.mp' (typo for .mp4): the writer cannot open; it used to leave
    # a 0-byte file next to the error message
    path = tmp_path / "demo_test.mp"
    rec = Recorder(path, fps_hint=30, live=False)
    for f in frames(5):
        rec.write(f)
    rec.close()
    assert rec.failed and "ERROR" in capsys.readouterr().out
    assert not path.exists()
