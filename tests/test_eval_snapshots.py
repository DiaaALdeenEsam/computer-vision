"""experiments/eval_snapshots.py: per-image reading report against a truth grid."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

import eval_snapshots as ev  # noqa: E402

EX = ROOT / "data" / "examples"
TRUTH = (EX / "example_1.grid.txt").read_text().split()
WORDS = ev.load_words(EX / "words.txt")[0]


def test_example_scan_is_read_exactly():
    r = ev.evaluate_image(cv2.imread(str(EX / "example_1.png")), TRUTH, WORDS)
    assert r["grid_found"] and (r["rows"], r["cols"]) == (10, 10)
    assert r["letter_acc"] == 1.0 and r["misread"] == []
    assert r["words_found"] == r["words_true"] == 8 and r["words_false"] == 0
    assert r["blur_ratio"] is not None


def test_wrong_truth_lists_misread_cells_with_top3():
    bad = [TRUTH[0][:3] + ("Q" if TRUTH[0][3] != "Q" else "Z") + TRUTH[0][4:]] + TRUTH[1:]
    r = ev.evaluate_image(cv2.imread(str(EX / "example_1.png")), bad, WORDS)
    assert len(r["misread"]) == 1
    m = r["misread"][0]
    assert m["cell"] == [0, 3] and m["read"] == TRUTH[0][3] and len(m["top3"]) == 3


def test_no_grid_is_reported_not_crashed():
    r = ev.evaluate_image(np.full((720, 1280, 3), 255, np.uint8), TRUTH, WORDS)
    assert r["grid_found"] is False and r["letter_acc"] is None


def test_main_writes_csv_and_json(tmp_path):
    folder = tmp_path / "shots"
    folder.mkdir()
    img = cv2.imread(str(EX / "example_1.png"))
    cv2.imwrite(str(folder / "a.png"), img)
    cv2.imwrite(str(folder / "b_upside_down.png"), cv2.rotate(img, cv2.ROTATE_180))
    out = tmp_path / "res" / "snapshots_eval"
    s = ev.main(["--images", str(folder), "--truth", str(EX / "example_1.grid.txt"),
                 "--words", str(EX / "words.txt"), "--out", str(out)])
    assert s["images"] == 2 and s["size_ok"] == 2 and s["words_false"] == 0
    data = json.loads(out.with_suffix(".json").read_text())
    assert {Path(r["image"]).name for r in data["images"]} == {"a.png", "b_upside_down.png"}
    assert out.with_suffix(".csv").read_text().count("\n") == 3
