"""Experiment helpers (experiments/): they must run on any OS and give sane numbers."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "tools"))

import t1_preprocessing_experiment as t1  # noqa: E402


# ------------------------------------------------------------- T1.5 reading
def test_reading_cases_have_truth_grids():
    cases = t1.reading_cases()
    assert [c[0] for c in cases] == ["generated_sheet_12x12", "example_1.png", "example_2.jpg"]
    for name, gray, truth, words in cases:
        assert gray.ndim == 2 and len(truth) in (10, 12) and words


def test_clean_examples_are_read_exactly():
    from ar_wordsearch.grid import GridDetector
    from ar_wordsearch.preprocess import Preprocessor
    from ar_wordsearch.reader import LetterReader
    from ar_wordsearch.solver import PuzzleSolver
    det, pre, reader = GridDetector(), Preprocessor(), LetterReader()
    for name, gray, truth, words in t1.reading_cases()[1:]:
        acc, wc, wf = t1.read_letters(gray, truth, words, det, pre, PuzzleSolver(reader, words))
        assert acc == 1.0 and wf == 0, name


def test_hershey_sheet_errors_are_only_r_p_and_q_o():
    """The generated sheet is printed in OpenCV Hershey (not a template font):
    clean, its only errors are R read as P and Q read as O (close second)."""
    import numpy as np
    from ar_wordsearch.grid import GridDetector
    from ar_wordsearch.preprocess import Preprocessor
    from ar_wordsearch.reader import LetterReader
    from ar_wordsearch.solver import PuzzleSolver
    name, gray, truth, words = t1.reading_cases()[0]
    s = PuzzleSolver(LetterReader(), words).solve(GridDetector().detect(Preprocessor()(gray)))
    pred, tru = np.array([list(r) for r in s.letters]), np.array([list(r) for r in truth])
    errors = {(t, p) for t, p in zip(tru[pred != tru], pred[pred != tru])}
    assert errors <= {("R", "P"), ("Q", "O")}


def test_filters_reading_rows_for_every_noise_and_filter():
    case = t1.reading_cases()[1:2]                         # example_1 only (fast)
    rows = t1.exp_filters_reading(case, seeds=(0,))
    combos = {(r["noise"], r["filter"]) for r in rows}
    assert ("clean", "none") in combos
    assert len(combos) == 1 + len(t1.NOISES) * len(t1.FILTER_CONFIGS)
    assert all(0.0 <= r["letter_acc"] <= 1.0 and r["words_false"] == 0 for r in rows)


# ------------------------------------------------------- portability: fonts
def test_held_out_fonts_exist_on_this_machine():
    import fonts
    used = fonts.held_out_fonts()
    assert len(used) >= 2 and used[fonts.HERSHEY] is None
    assert all(Path(p).is_file() for p in used.values() if p is not None)


def test_held_out_fonts_are_not_template_fonts():
    import fonts
    from make_templates import TEMPLATE_FONTS  # tools/
    template_files = {Path(p).name.lower() for ps in TEMPLATE_FONTS.values() for p in ps}
    for ps in fonts.HELD_OUT_CANDIDATES.values():
        assert not {Path(p).name.lower() for p in ps} & template_files


def test_font_option_replaces_the_default_list(tmp_path):
    import fonts
    import pytest
    own = next(p for p in fonts.held_out_fonts().values() if p)
    assert set(fonts.held_out_fonts([own])) == {Path(own).stem, fonts.HERSHEY}
    with pytest.raises(FileNotFoundError):
        fonts.held_out_fonts([str(tmp_path / "missing.ttf")])


def test_t3_and_t4_accept_font_option():
    import inspect

    import t3_reader_experiment as t3
    import t4_tracking_experiment as t4
    for mod in (t3, t4):
        src = inspect.getsource(mod)
        assert "/usr/share/fonts" not in src, mod.__name__
        assert '"--font"' in src, mod.__name__


# ----------------------------------------------- t5: frames are streamed
def test_t4_scenarios_are_generators():
    import inspect

    import t4_tracking_experiment as t4
    for name in ("sc_static", "sc_motion", "sc_occlusion", "sc_lighting", "sc_fast_blur",
                 "sc_replace", "sc_lost"):
        assert inspect.isgeneratorfunction(getattr(t4, name)), name   # no list of 300 frames


def test_streamed_scenario_memory_does_not_grow_with_frames():
    import tracemalloc

    import t4_tracking_experiment as t4
    from video_synth import background, sheet_example1
    ex1, bg = sheet_example1(), background(1)

    def peak(n):
        tracemalloc.start()
        for i, _ in enumerate(t4.sc_occlusion(ex1, bg)):
            if i == n:
                break
        pk = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        return pk
    # one frame = 1280x720x3 = 2.8 MB: holding 60 more frames would add > 160 MB
    assert peak(65) - peak(5) < 20e6


def test_hand_path_is_shared_by_t4_and_t5():
    import t4_tracking_experiment as t4
    import t5_ar_experiment as t5
    assert t4.hand_at(10) is None and t4.hand_at(250) is None
    assert t4.hand_at(140).shape == (720, 1280)
    assert not hasattr(t5, "hand_mask") or t5.hand_mask is t4.hand_mask


def test_t4_labels_name_the_font_really_used():
    import inspect

    import t4_tracking_experiment as t4
    assert "(Inter)" not in inspect.getsource(t4.main)
