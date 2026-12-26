"""Web interface (ar_wordsearch/web.py): the same pipeline behind HTTP.
python -m pytest -q tests/test_web.py"""

import json
import sys
import threading
import urllib.error
import urllib.request
from argparse import Namespace
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

from ar_wordsearch.__main__ import parse_args  # noqa: E402
from ar_wordsearch.search import load_words, parse_words  # noqa: E402
from ar_wordsearch.web import Session, degrade_frame, filter_views, make_server  # noqa: E402
from ar_wordsearch.preprocess import PreprocessConfig  # noqa: E402

EX1 = ROOT / "data" / "examples" / "example_1.png"
WORDS = ROOT / "data" / "examples" / "words.txt"
DEFAULTS = {"detect_width": 640, "denoise": "bilateral", "threshold": "bgnorm",
            "mirror": False, "smooth": True}


def example_words():
    return WORDS.read_text(encoding="utf-8")


# ------------------------------------------------------------------ words / CLI
def test_parse_words_same_rules_as_file():
    text = WORDS.read_text(encoding="utf-8")
    assert parse_words(text) == load_words(WORDS)
    assert parse_words("camera\n# comment\nCamera\n x \npix-el\n") == (["CAMERA", "PIXEL"], ["CAMERA"])


def test_cli_terminal_mode_unchanged():
    a = parse_args(["--source", "0", "--words", "words.txt"])
    assert not a.web and a.source == "0"
    w = parse_args(["--web", "--port", "8123", "--no-browser"])
    assert w.web and w.port == 8123 and w.no_browser


# ------------------------------------------------------------------ session
def test_still_image_reaches_track_with_words():
    s = Session(DEFAULTS, example_words())
    res = s.process(cv2.imread(str(EX1)), views=True, still=True)
    assert res["state"] == "TRACK"
    assert res["grid"] == {"rows": 10, "cols": 10}
    st = {w["word"]: w["status"] for w in res["words"]}
    assert st["ROBOT"] == "not_found"
    assert sum(v == "found" for v in st.values()) == 8
    assert res["solution"]["letters"] == (ROOT / "data/examples/example_1.grid.txt").read_text().split()
    assert res["frame"].startswith("data:image/jpeg;base64,")
    keys = {v["key"] for v in res["views"]}
    assert {"input", "denoise_gaussian", "denoise_median", "denoise_bilateral", "clahe",
            "otsu", "adaptive", "bgnorm", "quads"} <= keys
    used = [v["key"] for v in res["views"] if v["note"] == "used"]
    assert used == ["denoise_bilateral", "bgnorm"]                 # the pipeline's settings
    assert [v["key"] for v in res["grid_views"]] == ["warped", "letters"]
    json.dumps(res)                                                # JSON-serialisable


def test_blank_image_stays_search():
    s = Session(DEFAULTS, example_words())
    res = s.process(np.full((720, 1280, 3), 200, np.uint8), still=True)
    assert res["state"] == "SEARCH" and res["grid"] is None and res["solution"] is None


def test_settings_change_pipeline_and_words():
    s = Session(DEFAULTS, example_words())
    r = s.apply({"denoise": "median", "threshold": "otsu", "degrade": "motion_blur",
                 "mirror": True, "words": "pixel\nedge\npixel\n", "bogus": 1})
    assert r == {"words": ["PIXEL", "EDGE"], "duplicates": ["PIXEL"]}
    assert s.pre.cfg.denoise == "median" and s.pre.cfg.threshold == "otsu"
    assert s.degrade == "motion_blur" and s.mirror
    s.apply({"denoise": "not-a-filter"})
    assert s.pre.cfg.denoise == "median"                           # unknown values ignored


def test_filter_views_psnr_only_with_reference():
    img = cv2.imread(str(EX1))
    v = filter_views(img, PreprocessConfig())
    assert all("psnr" not in x for x in v)
    noisy = degrade_frame(img, "salt_pepper")
    v = filter_views(noisy, PreprocessConfig(), clean=img)
    psnr = {x["key"]: x["psnr"] for x in v if "psnr" in x}
    # PSNR only for the input and the noise filters (not CLAHE / normalization / binary)
    assert set(psnr) == {"input", "denoise_gaussian", "denoise_median", "denoise_bilateral"}
    assert all(10 < p < 60 for p in psnr.values())
    clean = {x["key"]: x for x in filter_views(img, PreprocessConfig())}
    assert clean["input"]["sharpness"] > clean["denoise_gaussian"]["sharpness"]   # smoothing


# ------------------------------------------------------------------ HTTP
@pytest.fixture()
def server(tmp_path):
    args = Namespace(words=str(WORDS), detect_width=640, denoise="bilateral", threshold="bgnorm",
                     mirror=False, no_smooth=False, snapshot_dir=str(tmp_path / "snaps"),
                     results_dir=str(tmp_path / "res"), verbose=False)
    srv = make_server(args, "127.0.0.1", 0)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", tmp_path
    srv.shutdown()
    srv.server_close()


def http(url, data=None, ctype="application/octet-stream"):
    req = urllib.request.Request(url, data=data, method="POST" if data is not None else "GET",
                                 headers={"Content-Type": ctype})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            body = r.read()
            return r.status, (json.loads(body) if "json" in r.headers["Content-Type"] else body)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def test_http_page_and_static(server):
    base, _ = server
    code, body = http(base + "/")
    assert code == 200 and b"AR Word Search" in body
    for f in ("app.js", "style.css"):
        assert http(base + "/static/" + f)[0] == 200
    assert http(base + "/static/../web.py")[0] == 404
    assert http(base + "/static/%2e%2e%5cweb.py")[0] == 404
    code, cfg = http(base + "/api/config")
    assert code == 200 and "CAMERA" in cfg["words"] and cfg["session"]


def test_http_image_snapshot_report(server):
    base, tmp = server
    data = EX1.read_bytes()
    code, res = http(base + "/api/image?sid=t1&views=0", data)
    assert code == 200 and res["state"] == "TRACK" and res["solution"]["found"] == 8
    assert "views" not in res
    code, res = http(base + "/api/snapshot?sid=t1", data)
    assert code == 200 and Path(res["path"]).is_file()
    code, res = http(base + "/api/report?sid=t1", b"")
    assert code == 200 and Path(res["path"]).is_file() and res["report"]["kind"] == "web"
    assert http(base + "/api/image?sid=t1", b"not an image")[0] == 400
    assert http(base + "/api/image", data)[0] == 400                       # no session id


def test_http_uploaded_video_every_frame(server, tmp_path):
    from video_synth import background, pose_h, render, sheet_example1
    sheet, bg = sheet_example1(), background(1)
    Hm = pose_h(sheet, height=0.8, angle=8)
    path = tmp_path / "clip.mp4"                       # mp4v: browsers cannot play it, OpenCV can
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (1280, 720))
    for i in range(25):
        vw.write(render(sheet, Hm, bg, seed=i))
    vw.release()
    base, _ = server
    code, meta = http(base + "/api/video?sid=v1&name=clip.mp4", path.read_bytes())
    assert code == 200 and meta["frames"] == 25 and meta["width"] == 1280
    states, n = [], 0
    while True:
        code, res = http(base + "/api/video_next?sid=v1&views=0", b"")
        assert code == 200
        if res["end"]:
            break
        n += 1
        states.append(res["state"])
    assert n == 25 and states[-1] == "TRACK"
    assert res == {"end": True}
