# AI Log

## B2 – Free-path words (Wasla style)

**Assistant used:** Claude (Anthropic)

**What we asked for:** `path_search.py` (Trie + backtracking), polyline drawing with start / end
markers in `ar.py`, `--free-path` and key `n`, the Wasla sheet generator, the B2 experiment and tests.

**Problems found while testing (and how they were fixed):**
- the unit test showed the DFS kept visiting nodes after the budget was spent -> the loops stop at once.
- the first end-to-end check reported 0 paths for the rotated sheet: the test compared with the
  un-rotated cell names, not the code -> the experiment now maps the planted cells to the rotation.
- worst case (grid of one letter) took 180 ms -> node budget lowered from 400 000 to 60 000 (about 26 ms).

**What we accepted / changed / rejected:**
- (fill in)

**What we verified ourselves:**
- (fill in: printed Wasla sheet in front of the webcam, key n, hand over the path)

## T1 – Video Pipeline and Preprocessing

**Assistant used:** Claude (Anthropic)

**What we asked for:** a structure for the package, the `VideoSource` class, FPS/stage timing,
the preprocessing functions and the experiment script for filters / thresholds / motion blur.

**What we accepted:**
- (fill in: which files/functions you kept as they are)

**What we changed or rejected:**
- (fill in: e.g. changed default filter after testing on our own snapshots)

**What we verified ourselves:**
- ran the unit tests, ran the app on our webcam, re-ran the experiments on our snapshots.

## T2 – Grid Detection and Perspective Transform

**Assistant used:** Claude (Anthropic)

**What we asked for:** grid detection (`grid.py`), row/column counting, sub-pixel corners,
cell map, rejection, synthetic test scenes and the T2 experiment.

**Problems found while testing (and how they were fixed):**
- `cornerSubPix` increased the corner error (≈4 px) on the thin frame line → replaced by
  edge-line fitting (≈0.3 px); `cornerSubPix` kept only for comparison.
- the relative comb score could not tell 8 from 16 → N is chosen by absolute contrast.
- on the supplied `example_1.png` a false margin of 0.1 cell was detected (≈10 px shift) →
  margin made a penalty only + tie-break towards no margin; corner refinement moved before
  the margin inset. Checked against the frame edge measured from the pixels.

**What we accepted / changed / rejected:**
- (fill in)

**What we verified ourselves:**
- (fill in: tests, webcam run, our snapshots)

## T3 – Letter Recognition and Word Search

**Assistant used:** Claude (Anthropic)

**What we asked for:** template-matching reader (`reader.py`), template builder
(`tools/make_templates.py`), search engine (`search.py`), orientation + solver (`solver.py`),
T3 experiment and tests.

**Problems found while testing (and how they were fixed):**
- K/X confusion on `example_2` → added the left/right stem feature.
- frame remains inside the outer cells → `remove_border_lines`.
- the holes feature made blurred images worse → asymmetric holes penalty and feature weight
  controlled by a new edge-blur measure (`edge_blur_ratio`).
- the tolerant search reported ROBOT (not in the grid) on a blurred frame → stricter rule
  (close second only, one substitution per 4 letters). Verified: 0 false words in 288 runs.
- `solve()` on a frame without a grid crashed OpenCV (segfault on `None`) → explicit check.
- evaluation on fonts that are NOT in the templates, to avoid measuring on the training fonts.

**What we accepted / changed / rejected:**
- (fill in)

**What we verified ourselves:**
- (fill in)

## T4 – Tracking and Robustness

**Assistant used:** Claude (Anthropic)

**What we asked for:** state machine + tracking (`tracker.py`), refactor of `grid.py`
(`build_grid`, `align_corners`, `inset_corners`, `cell_polygons`) and `solver.py`
(`score_grid` / `solve_scores` for voting), synthetic video generator, T4 experiment, tests,
app integration (state display, occluded cells, keys r / x).

**Problems found while testing (and how they were fixed):**
- optical-flow drift (7 px after 200 frames) → snap the predicted corners to the frame edge.
- aliasing at fast motion (flow slipped by whole cells and looked consistent) → detection must
  confirm the pose before reading, a detection after fast motion, bad-warp guard in READ.
- background points dragging the pose → features only inside the grid.
- the tilt limit first looked like 20° (Inter) because one wrong letter in one image broke a
  "≥ 99 % letters" rule → the limit uses "all words right" and reports letters separately.

**What we accepted / changed / rejected:**
- (fill in)

**What we verified ourselves:**
- (fill in)

## T5 – AR Projection and Final Integration

**Assistant used:** Claude (Anthropic)

**What we asked for:** `ar.py` (overlay layer, projection, One-Euro smoothing, occlusion alpha,
status bar), app integration (`--record`, `--no-smooth`, clean display / debug mode, reset),
T5 experiment, tests, final README.

**Problems found while testing (and how they were fixed):**
- smoothing made the lines lag 2.4 px behind a moving paper → One-Euro parameters chosen
  from a measured grid (jitter 7.5× lower, lag ≈ 0.05 px).
- lines still visible on fingers with a per-cell mask (13 % of the line on the hand) → pixel
  mask around occluded cells (2 %); a covered cell's own brightness gain made skin look like
  darker paper → gain taken from the visible neighbour cells.
- dashed lines were not dashed (the round ends filled the gaps) → gaps include the end caps.
- a missing camera printed a traceback → clear error message.

**What we accepted / changed / rejected:**
- (fill in)

**What we verified ourselves:**
- (fill in)
