"""Letter templates: the shipped set is the merged 16-font set, reproducible
with tools/make_templates.py --merge, and contains none of the held-out fonts."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "experiments"))

from ar_wordsearch.reader import LETTERS, TEMPLATES_PATH, LetterReader  # noqa: E402

LINUX = TEMPLATES_PATH.with_name("templates_linux.npz")


def small_set(fonts, offset=0):
    n = len(fonts)
    return {"glyphs": np.full((2 * n, 32, 32), offset, np.uint8), "labels": np.tile([0, 1], n),
            "holes": np.zeros(2 * n, int), "aspect": np.ones(2 * n, np.float32),
            "stems": np.zeros((2 * n, 2), np.float32), "font_idx": np.repeat(np.arange(n), 2),
            "fonts": np.array(fonts)}


def test_merge_sets_shifts_font_index_and_keeps_names():
    import make_templates as mt
    m = mt.merge_sets(small_set(["A (a)", "B (b)"]), small_set(["C (c)"], offset=7))
    assert list(m["fonts"]) == ["A (a)", "B (b)", "C (c)"]
    assert list(m["font_idx"]) == [0, 0, 1, 1, 2, 2]
    assert m["glyphs"].shape == (6, 32, 32) and m["glyphs"][-1].max() == 7


def test_merge_refuses_a_font_twice():
    import make_templates as mt
    with pytest.raises(ValueError):
        mt.merge_sets(small_set(["A (a)"]), small_set(["A (a)"]))


def test_shipped_templates_are_the_merged_16_fonts():
    d = np.load(TEMPLATES_PATH)
    assert len(d["fonts"]) == 16 and list(d["merged_from"]) == ["templates_linux.npz"]
    assert list(d["fonts"][8:]) == list(np.load(LINUX)["fonts"])
    counts = np.bincount(d["labels"], minlength=26)
    assert len(counts) == len(LETTERS) and (counts == 16).all()          # every letter in every font
    assert LetterReader().glyphs.shape[0] == 16 * 26


@pytest.mark.skipif(not Path("C:/Windows/Fonts/arialbd.ttf").exists(), reason="Windows template fonts")
def test_merged_set_is_reproducible(tmp_path):
    import make_templates as mt
    out = mt.main(["--merge", str(LINUX), "--out", str(tmp_path / "t.npz")])
    new, shipped = np.load(out), np.load(TEMPLATES_PATH)
    for k in ("glyphs", "labels", "holes", "font_idx", "fonts", "merged_from"):
        assert np.array_equal(new[k], shipped[k]), k
    assert np.allclose(new["aspect"], shipped["aspect"]) and np.allclose(new["stems"], shipped["stems"])


def test_held_out_fonts_are_not_in_the_templates():
    """Experiments test on fonts the reader has never seen: none of them may be a template."""
    import fonts
    held_out = {Path(p).stem.lower() for ps in fonts.HELD_OUT_CANDIDATES.values() for p in ps}
    held_out |= {"segoe", "calibri", "trebuchet", "candara", "bahnschrift", "hershey", "inter",
                 "fira", "roboto", "opensans", "montserrat"}
    for name in np.load(TEMPLATES_PATH)["fonts"]:
        low = str(name).lower().replace(" ", "")
        assert not any(h.replace(" ", "") in low for h in held_out), name
