# Real-Time AR Word Search Solver

Classical Computer Vision only (Python + OpenCV + NumPy) — no machine learning, no OCR.
Damascus University, Faculty of Informatics Engineering — Computer Vision course project.

The camera sees a printed word-search sheet; the program finds the grid, reads the letters,
searches the words in 8 directions and draws a coloured line over every word **on the paper
itself** in the live video, while the paper is moved, turned, tilted or partly covered by a hand.

```
camera ─► T1 preprocess ─► T2 grid + homography ─► T3 letters + search ─► T4 tracking ─► T5 AR
          (filters,         (frame, corners,         (template matching,     (state machine,    (overlay,
           thresholds,       rows/cols, cells)        orientation, words)     optical flow,      projection,
           FPS, timing)                                                       votes, occlusion)  status bar)
```

## Setup

```bash
python -m venv venv
venv\Scripts\activate          # Windows   (Linux/Mac: source venv/bin/activate)
pip install -r requirements.txt
python tools/make_templates.py # once: letter templates from YOUR system fonts (needs Pillow)
python -m pytest -q            # 158 unit tests
```

## Run

```bash
python -m ar_wordsearch --source 0 --words words.txt               # the application (webcam 0)
python -m ar_wordsearch --source 0 --words words.txt --mirror      # webcam that mirrors the image
python -m ar_wordsearch --source 0 --words words.txt --debug       # with debug mode
python -m ar_wordsearch --source demo.mp4 --words words.txt --record out.mp4   # file + record
python -m ar_wordsearch --source data/examples/example_2.jpg --words words.txt # still image
python -m ar_wordsearch --source snapshots/ --words words.txt      # image folder ([n] = next)
```

Print `data/examples/example_1.png` (or any word search with a black frame) and hold it in
front of the camera. Options: `--width/--height` (camera, default 1280×720), `--detect-width`
(default 640), `--denoise`, `--threshold`, `--no-smooth`, `--record`, `--verbose`,
`--no-display`, `--max-frames`.

| Key | Action |
|---|---|
| `q` / `Esc` | quit (a performance report is saved in `results/perf_*.json`) |
| `x` | **reset**: back to SEARCH, forget the paper |
| `h` | **HUD**: full (pipeline, live checks, event log, words) → compact (pipeline + words) → off |
| `d` | **debug mode**: info panel, stage times, tracked points, grid outline, occluded cells, binary image, "Warped grid" + "Letters read" windows |
| `r` | read the paper again (new votes) and print the full report |
| `Space` / `p` | pause / resume |
| `s` | save snapshot (raw frame) to `snapshots/` |
| `m` | mirror on/off |
| `f` / `t` | cycle noise filter / threshold (live comparison) |
| `n` | next image (image-folder source); with `--free-path`: next alternative path (then `]` = next image) |
| mouse (debug) | click a cell in "Warped grid" → its 8 neighbours |

### Web page (optional, same pipeline)

```bash
python -m ar_wordsearch --web --words words.txt     # opens http://localhost:8000
python -m ar_wordsearch --web --port 8080 --no-browser
```

The terminal app above is unchanged; the web page is a second front end on the SAME code
(`PaperTracker`, `ARRenderer`, the T1 functions), served by `ar_wordsearch/web.py` with the
Python standard library only (no extra package). In the page you can:

- **upload** an image (read as a still: run until TRACK) or a video (decoded by OpenCV on the
  server, so `mp4v` files work too; every frame in order, or at real-time speed);
- **use the camera** (browser `getUserMedia`, 1280×720), **take a photo** or **record a video**
  and then analyse / download it; record the AR output (`.webm`); save raw snapshots to
  `snapshots/` and a performance report to `results/perf_web_*.json`;
- see the **information** of every frame: state (SEARCH→…→LOST), FPS, grid size, votes,
  full-detection %, reprojection error, edge blur, occluded cells, words (found / uncertain /
  not found, start cell and direction), the letter matrix with unsure cells, the 5 least
  confident cells with their top-3, time of every stage, event log;
- see the **effect of the filters** on the current frame, at the pipeline's detection
  resolution: Gaussian / median / bilateral (time, sharpness, PSNR when a defect is added on
  purpose), CLAHE, background normalization, Otsu / adaptive / bgnorm thresholds, the convex
  quadrilateral candidates of T2, the warped grid with a cell's 8 neighbours, the letters read;
- change the noise filter, threshold, mirror, smoothing, debug overlay, add a test defect
  (noise, salt & pepper, motion blur, uneven light) and edit the word list, live.

Same keys as the terminal app: `Space` pause, `r` read again, `x` reset, `s` snapshot,
`d` debug, `f` / `t` cycle filter / threshold, `m` mirror. The FPS shown includes the
browser ↔ server round trip. The camera needs `localhost` (or https).

## Project layout

```
ar_wordsearch/
  __main__.py      command line (python -m ar_wordsearch ...)
  app.py           live loop: capture -> tracker -> AR -> show -> keys (+ record, report)
  video_source.py  VideoSource: camera / video / image folder, same interface
  timing.py        FPSCounter (median FPS), StageTimer (ms per stage)
  preprocess.py    filters, thresholds, CLAHE, metrics, synthetic degradations
  grid.py          T2: grid frame, corners, homography, rows/cols, cell map
  reader.py        T3: letter reader (connected components + template matching + features)
  search.py        T3: word search (8 directions, repeats, palindromes, tolerant search)
  solver.py        T3: orientation (4 rotations, by words found) + search, drawing, report
  tracker.py       T4: state machine, optical-flow tracking, voting, occlusion, replacement
  ar.py            T5: overlay layer, projection, One-Euro smoothing, occlusion alpha, status bar
  hud.py           on-video HUD: state pipeline, live test checks, event log, word statuses
  web.py           web page server (--web): upload / camera / info / filter views
  web_static/      the page (index.html, app.js, style.css)
  templates/       26 letters x 8 fonts (built by tools/make_templates.py)
tools/
  make_templates.py               render the templates from TrueType fonts (needs Pillow)
experiments/
  make_test_sheet.py              printable test sheet + words.txt
  t1_preprocessing_experiment.py  filter / threshold / motion-blur experiments
  synth.py                        synthetic camera scenes with ground truth
  t2_grid_experiment.py           grid detection accuracy experiment
  t3_reader_experiment.py         reading accuracy, confusion matrix, orientation, words
  video_synth.py                  synthetic 3D videos with ground truth (hand, shadow, blur)
  t4_tracking_experiment.py       tracking scenarios + cell-size and tilt limits
  t5_ar_experiment.py             projection accuracy, smoothing, occlusion, speed
data/examples/                    supplied example images, words.txt, hand-typed letter grids
words.txt                         the example word list (for the one-command run)
tests/                            unit tests (python -m pytest -q)
```

## B2 (bonus) – free-path words, "Wasla" style

A word may BEND: every next letter is any of the 8 neighbours of the previous one, and a
cell is never used twice in the same path.

```bash
python experiments/make_wasla_sheet.py --size 12 --out data/wasla_12.png   # printable sheet
python -m ar_wordsearch --source 0 --words data/wasla_12.words.txt --free-path
python experiments/b2_path_experiment.py                                   # numbers below
python -m pytest tests/test_b2.py -q
```

- `path_search.py`: all words go into one **Trie**; a **backtracking** DFS starts from every
  cell that begins a word and extends a path only while the letters read so far are still a
  prefix of some word (a wrong path is cut after 1-2 letters); a cell already in the path is
  skipped. One pass finds every word. A node budget (60 000 nodes) bounds the worst case.
- Several paths: all are returned, the straightest first (fewest turns); the app draws ONE
  per word, key `n` shows the next alternative.
- `ar.py`: the overlay draws a **polyline** through the cell centres (round joints), a dark disc
  with **1** on the first letter and an **arrow head** on the last one; it is projected with the
  same inverse homography as T5, so it stays on the paper. Occlusion works as before.
- `solver.py`: with `--free-path` the orientation (4 rotations) is chosen by the number of words
  found with the free-path search; the tolerant search of T3 is not used (exact letters only).

Results (`results/b2_summary.json`, `results/b2_samples/`):

| Experiment | Result |
|---|---|
| planted path found (60 random grids 8x8..16x16, 593 words) | 593 / 593 |
| search time, 16x16 + 10 words, 200 grids | median 0.3 ms, p95 0.5 ms (frame budget at 15 FPS: 66 ms) |
| worst case (grid of one letter, budget hit) | about 26 ms median, `stats.truncated = True` |
| end to end (sheet 12x12, tilted, rotated 0 / 90 / 180) | 8 / 8 planted paths found, ZEBRA never found |
| false words in random letters (word not planted) | 4 letters 6.0 %, 5 letters 1.7 %, 6 letters 0.4 %, 7 letters 0.1 % |

Limits: the free path finds more spurious words than the straight search, mostly for SHORT words
(4 letters: 6 %), so the word list should hold words of 5+ letters; the start disc hides the first
letter of a path; a path that is cut by the node budget is flagged but not reported on screen.

## T1 – Video pipeline and preprocessing

`VideoSource` reads a camera, a video file, one image or an image folder with the same
`read()` interface; the loop shows the median FPS and the time of every stage, with keys to
quit, pause and save snapshots. Grid detection works on a 640-px copy, letters are read from
the full frame.

### T1 experiments

```bash
python experiments/make_test_sheet.py --out data/sheet_12.png
python experiments/t1_preprocessing_experiment.py                 # generated sheet
python experiments/t1_preprocessing_experiment.py --images snapshots/   # your snapshots
```

Method: damage a clean image on purpose (noise, uneven light, motion blur), apply each
method, compare with the clean image. Metrics: **PSNR** (dB), **time** (ms), and **ink-F1**
(agreement of the binary image with the clean ink mask), and **reading accuracy** with the T3
reader (Exp 4). All numbers: `results/t1_summary.json` (Windows laptop, 2026-12-15).

Results on the generated 12×12 sheet (cell ≈ 38 px):

| Noise | Best filter (ink-F1) | Notes |
|---|---|---|
| Gaussian σ=15 | bilateral9 (0.947), bilateral5 (0.938) | Gaussian blur *lowers* PSNR here: it blurs thin letter edges |
| Gaussian σ=30 | bilateral9 (0.930), bilateral5 (0.881) | bilateral9 is 7× slower than bilateral5 |
| Salt & pepper 5% | median3 (0.908) | bilateral cannot remove isolated outliers |

Filter time on 1280×720: gaussian5 0.054 ms, median3 0.112 ms, bilateral5 0.492 ms,
bilateral9 3.411 ms. **Choice:** bilateral (d=5) on the downscaled 640×360 copy (0.88 ms median
in the app, `results/perf_20261215_163711.json`).

**Reading accuracy per filter** (Exp 4, `results/t1_filters_reading.csv`): noisy image → filter →
T2 + T3 → letters vs the truth grid; mean over the generated sheet + the 2 examples, 3 noise seeds.

| Noise | none | gaussian3 | median3 | median5 | bilateral5 | bilateral9 |
|---|---|---|---|---|---|---|
| clean | 97.69 % | | | | | |
| Gaussian σ=15 | 97.53 % | 96.53 % | 97.45 % | 93.75 % | 97.84 % | **98.46 %** |
| Gaussian σ=30 | 98.19 % | 96.99 % | 97.99 % | 94.21 % | 98.38 % | **98.69 %** |
| Salt & pepper 5% | 96.46 % | 97.27 % | **97.76 %** | 95.14 % | 96.27 % | 96.43 % |

0 false words in every case. The reader barely depends on the filter (it binarises the warped
grid itself); median5 is the worst everywhere. The "clean" 97.69 % is not 100 % because the
generated sheet is printed in OpenCV Hershey, not a template font (R read as P, Q as O); both
examples are read at 100 %. In the live app the filter is applied to the detection copy only.

| Lighting | Otsu | Adaptive | BG-norm + Otsu |
|---|---|---|---|
| uniform | 0.99 | 0.92 | 0.99 |
| gradient | 0.37 | 0.93 | 0.99 |
| strong gradient + shadow | 0.24 | 0.94 | 0.99 |

**Choice:** background normalization + Otsu (3.018 ms at 640×360). CLAHE did not help.

Motion blur: ink-F1 falls from 0.91 (1 px) to 0.78 (5 px) and 0.58 (15 px); the sharpness
score (Laplacian variance) falls with it → used in T4 to skip blurred frames.

Speed: T1 alone was not measured separately. The whole app (T1–T5, `--no-display`) on a
1280×720 video runs at a median **39.52 FPS** (p10 35.78; `results/perf_20261215_163711.json`).
Requirement: ≥ 15.

> Re-run the experiments on your own ~10 snapshots and update these tables.

## T2 – Grid detection and perspective transform

1. **Candidates**: contours of the binary image (`RETR_LIST`, so the inner edge of the frame
   is included) → `approxPolyDP` → keep convex quadrilaterals covering ≥ 1 % of the image.
2. **Choice**: each candidate is warped to a 384×384 square, the frame lines are trimmed, and
   the ink **projection profiles** give the number of rows and columns (comb score, below).
   The candidate whose rows *and* columns are most regular wins — not the largest one
   (the paper edge is also a quadrilateral but contains a title and a word list).
3. **Corner order**: clockwise, starting from the corner nearest the image's top-left; works at
   any rotation (the sum/difference trick fails near 45°). The real "up" is decided in T3.
4. **Sub-pixel corners**: 40 edge points per side (steepest white→black step, parabola fit),
   `fitLine` (Huber), corner = intersection of two side lines.
5. **Homography** `H` (frame → grid with square 48 px cells, `getPerspectiveTransform` +
   `warpPerspective`) and `H_inv`.
6. **Cell map**: row, column, centre in the frame (`H_inv`), 8 neighbours.
7. **Rejection** → "no grid": no quadrilateral / not regular (score < 0.45) / < 85 % of cells
   contain ink.

**Counting rows/columns (comb score).** For N cells the profile should be high at the N cell
centres and low at the N−1 borders. Every N in 8..16 and a margin of 0–0.5 cells are tried;
N is chosen by the absolute contrast (centres − borders)/mean, because the relative score
(centres − borders)/centres can be ≈1 for both 8 and 16 on a 16×16 grid.

### Results (synthetic scenes, `experiments/t2_grid_experiment.py`)

360 scenes: sizes 8–16 × 8 rotations × 3 tilts × 3 distances, noise σ=6, textured background.

| Metric | Result |
|---|---|
| Detection + correct rows/cols (grid fully visible, 322 scenes) | **100 %** |
| Grid partly outside the frame (38 scenes) | 84 % rejected, rest detected correctly |
| False positives (text page, empty table, blank paper; 30 frames) | **0 %** |
| Corner error – edge-line fit | **0.32 px** mean (max 0.62) |
| Corner error – no refinement | 1.38 px |
| Corner error – `cornerSubPix` | 2.18 px (worse: the window sees both edges of the thin frame line) |
| Grid stage time | 18.925 ms median (`results/t2_summary.json`); 18.0 ms in the app (Windows laptop, 2026-12-15) |

The app runs the full detection on only 2.49 % of the frames once tracking (T4):
`results/perf_20261215_163711.json`.

### Real examples (`data/examples/`, supplied with the project)

| Image | Grid | Detected | Corner check | Rotated 0–345° (step 15°) × clean/noise/blur |
|---|---|---|---|---|
| `example_1.png` (flat scan) | 10×10 | 10×10 | < 0.6 px from the frame measured in pixels | 72/72 |
| `example_2.jpg` (photo, perspective) | 12×12 | 12×12 | visually exact (every letter centred in its cell) | 72/72 |

`example_*.grid.txt` = letter matrices typed by hand (verified: the search finds 8/9 words,
ROBOT missing, as in the supplied solutions). They are the ground truth for T3.

Two fixes came from the real examples:
- the margin search was biased towards a margin (empty margin was averaged into the "border"
  value) → the margin is now only a penalty, and margin 0 wins near-ties;
- corners are now refined on the frame edge first, and the margin is applied afterwards in the
  frame's rectified space (refinement needs a real edge).

> Re-run with your snapshots: `python experiments/t2_grid_experiment.py --images snapshots/`
> (annotated copies go to `results/t2_samples/real_*.png`).

## T3 – Letter recognition and word search

**Reader** (`reader.py`), for every cell of the warped grid (48×48 px):
1. Clean the binary grid: remove components that touch the grid border and are longer than a
   cell (remains of the frame line).
2. **Connected components** in the cell (+12 % context): keep components that are not specks and
   whose bounding-box centre is near the cell centre (pieces of neighbours are at the edges).
3. **Normalise**: crop to the bounding box, fit in 28×28 keeping the aspect ratio (so `I` stays
   thin), centre on 32×32, light Gaussian blur.
4. **Template matching**: NCC (zero-mean, unit-norm dot product = `TM_CCOEFF_NORMED`) against
   26 letters × 8 fonts; a letter's score is its best font. All cells × 4 rotations are scored
   in one matrix product.
5. **Second features** for similar letters, as penalties:
   - **holes** (A,D,O,P,Q,R = 1, B = 2) — *asymmetric*: blur can fill a hole but never create one,
     so a missing hole costs only 25 % of an extra hole;
   - **aspect ratio** (I, L, J vs wide letters);
   - **left/right stems** (K has a full left stem, X does not; also H/X/N).
   Their weight follows the **edge blur ratio** of the grid (grey edge pixels / ink pixels after
   contrast normalisation): full weight when sharp (≤ 0.94), none when blurred (≥ 1.02), because
   on blurred glyphs holes and stems are not measurable.
6. Output per cell: letter, confidence, margin to the second letter, **top-3 candidates**;
   a cell is *uncertain* if confidence < 0.6 or margin < 0.05.

Templates: `tools/make_templates.py` renders A–Z in 8 fonts (Arial, Arial Bold, Arial Narrow Bold,
Verdana Bold, Tahoma Bold, Consolas Bold, Courier New Bold, Times Bold — or the Linux
equivalents) and passes them through the same `extract_glyph` + `normalize_glyph` as the cells.

**Orientation** (`solver.py`): read with the 4 rotations (0/90/180/270), run the search for each,
keep the rotation that **finds the most words**; mean confidence only breaks ties. (At 180°
the confidence stays high because N S Z H O X look the same; 0.73–0.77 vs 0.91–0.95 in an
earlier run, not in a result file.)

**Search** (`search.py`): lines in the 4 forward directions, search the word and its reverse
(= 8 directions). Returns every occurrence (start cell, direction, cells); a palindrome on the
same cells is reported once; crossing words share cells. Word file: upper-cased, A–Z only,
blank/`#` lines skipped, duplicates reported.

**Tolerant search**: only if the exact search fails. A different letter is accepted only on an
*uncertain* cell, only if the word's letter is in that cell's top-3 **and** within 0.08 of the
letter read, and at most one substitution per 4 letters (max 2). Result: "found (uncertain)".

### Results (`experiments/t3_reader_experiment.py`)

144 images: the 2 real examples × 12 rotations × 5 conditions, plus 24 synthetic sheets in 6
fonts that are **not** in the templates. On Linux these are Inter, Fira Sans, Roboto, Open Sans,
Montserrat and Hershey; on Windows `experiments/fonts.py` uses Segoe UI, Calibri, Trebuchet,
Candara, Bahnschrift and Hershey (or `--font`). Numbers: `results/t3_summary.json`,
`results/t3_cases.csv` (Windows laptop, 2026-12-15).

| Condition | Letters (features) | Letters (templates only) | Words found | False words |
|---|---|---|---|---|
| clean | **100 %** | 99.32 % | 192/192 | 0 |
| Gaussian noise σ=12 | **99.92 %** | 98.76 % | 192/192 | 0 |
| uneven light | **100 %** | 99.09 % | 192/192 | 0 |
| half resolution | 99.92 % | 99.92 % | 192/192 | 0 |
| motion blur 7 px | 86.69 % | 86.69 % | 133/192 | 0 |
| held-out fonts | **99.19 %** | 99.11 % | 192/192 | 0 |

Orientation correct in **100 %** of the images. No word that is not in the grid was ever
reported (ROBOT in the examples). Solve time (read ×4 rotations + search): 54.2 ms median on
the real images, 72.7 ms on the held-out sheets.

Most confused pairs (`results/t3_confusion.png`): E/S 67, F/P 42, B/E 33, G/O 29, N/R 21 — almost
all from motion-blurred images (`results/t3_errors.png`: in nearly every error the true letter is the
2nd candidate with a small gap). With the features, K/X fell from 81 to 19 and D/O from 50 to 18.
→ T4 must not read blurred frames.

What the experiments changed:
- K read as X on `example_2` → **stems** feature;
- frame remains merged with letters in the outer cells → `remove_border_lines`;
- holes feature *hurt* on blurred images (B→G, R→N) → **asymmetric** holes + weight by edge blur;
- tolerant search built ROBOT from a blurred frame (Y→T with a 0.24 gap) → close-second rule
  and one substitution per 4 letters;
- Montserrat (variable font) defaulted to its Thin weight → hairline letters are a limit of
  the grid detection (not regular enough); tested with Bold.

## T4 – Tracking and robustness

**State machine** (`tracker.py`, shown at the top of the video):

| State | What happens | Leaves when |
|---|---|---|
| SEARCH | full detection (T2) every frame | grid found → LOCK |
| LOCK | the grid is tracked, no reading yet | still for 3 frames **and** one detection agrees with the tracked pose → READ |
| READ | letters read from sharp + still frames only; scores averaged (voting) | 5 votes → orientation + search → TRACK |
| TRACK | optical flow only; occlusion map; a vote every 20 frames; search again only if the letter matrix changes | tracking fails → LOST; another paper → READ |
| LOST | full detection to find the paper again | same paper → TRACK (old results); new paper → READ; 30 frames → SEARCH |

**Pose tracking**: ~250 `goodFeaturesToTrack` points inside the grid →
`calcOpticalFlowPyrLK` (forward-backward check, 1 px) → frame-to-frame homography with
`findHomography(RANSAC, 3 px)` → predicted frame corners → **snapped** to the real inner edge of
the frame with the T2 edge-line fit (< 1 ms). Without snapping, flow errors added up to 7 px in
200 frames; with it the error stays ≈ 0.3 px. Re-detection: when < 20 inliers, reprojection
error > 2 px, every 30 frames when still (drift check), and right after fast motion.
Because the corners are *tracked*, corner 0 stays the same physical corner: cell numbering and
orientation stay valid when the paper is turned past 45° (T2 alone renumbers the corners).

**Temporal stability**: a frame is read only if the paper is still (< 2 px/frame) and the grid
is sharp (edge blur ratio ≤ 1.0, the measure from T3). Every cell's 26 letter scores are
averaged over frames (votes); the search runs again only if the voted letter matrix changes.
**Paper replaced**: a periodic reading where > 50 % of the confident, visible cells disagree with
the votes → read again.

**Occlusion**: after READ every cell's look is stored (16×16 px, zero-mean, unit-norm). In TRACK
the NCC of every cell with its reference (smoothed) < 0.5 → occluded. NCC ignores brightness
and contrast changes (shadow, lamp) but not a hand that replaces the letter. Occluded cells get
no votes, and RANSAC drops the tracked points on the hand.

### Results (`experiments/t4_tracking_experiment.py`, synthetic 3D videos with ground truth)

Numbers: `results/t4_summary.json` (Windows laptop, 2026-12-15; generated sheets in `segoeuib (for Inter Bold)`).

| Scenario | Result |
|---|---|
| static paper, 300 frames | full detection in **3.7 %** of frames (limit 20 %); corner error 0.241 px |
| rotate 180° + move + tilt ±25° | corner error **0.328 px** (p95 0.53); never lost; letters right in 100 % of frames |
| hand covering up to 33 % of cells | tracking **never lost**; corner error 0.308 px; occluded cells precision 99.9 %, recall 88.5 % |
| hand covering 56% / 61% of cells | still tracking every frame (0.317 / 0.325 px) |
| moving shadow + brightness down to 55 % | corner error 0.242 px; letters 100 % |
| fast shaking with motion blur (75 blurred frames) | **0 votes from blurred frames**; lost once, recovered; corner error 3.354 px mean (p95 10.486) while shaking; letters 98 % in every frame (2 cells D read as O, 0.881 vs 0.875, already before the shaking), so the strict "whole grid right" score is 0.0 |
| another sheet put in the same place | detected after 8 frames, new letters after 13; whole grid right in 96.8 % of frames. Unit test `test_paper_replaced` (Hershey sheet) fails with the Windows templates: 97.2 % < 98 % (3× R read as P, 1× Q as O); 99.3 % with the Linux templates |
| paper leaves the image and comes back | back to TRACK (see "limits") |
| speed (tracker only) | 8.4–12.0 ms per frame (83.2–119.7 fps); whole app on a 1280×720 video: **39.52 fps** without display (`results/perf_20261215_163711.json`) |

**Limits measured** (single frames, T2+T3):

| | example_1 (Arial-like) | generated 12×12 (segoeuib (for Inter Bold)) |
|---|---|---|
| smallest cell with all words right | **25.6 px** | **18.6 px** |
| smallest cell with ≥ 99 % letters | 29.9 px | 23.2 px |
| largest tilt, all words right (around x / y) | **60° / 60°** | **65° / 60°** |

Below ~13 px per cell the reading collapses, below ~9 px the grid is not found; at 70° tilt the
grid is not found.

What the experiments changed:
- drift of the flow (7 px / 200 frames in an earlier run, no result file) → corners snapped to the frame edge every frame;
- (earlier run, no result file) a paper entering at 44 px/frame made the flow **alias by whole cells** (cell ≈ 34 px: it saw
  44 − 34 = 10 px) and the wrong pose looked consistent (letters repeat) → one detection must
  confirm the pose before READ; a detection right after any fast motion; READ gives up if the
  warp is "blurrier" than any real blur (it is not a grid);
- background points pulled the homography to "no motion" → points only inside the grid.

## T5 – AR projection and final integration

1. **Overlay layer** (`ar.py`): a canvas the size of the warped grid (40 px per cell, the
   tracker's cell order). Every found word: a thick (0.62 cell) semi-transparent (α = 0.5)
   line through the cell centres from the first to the last letter, round ends, its own colour;
   *uncertain* words (tolerant search) dashed. Rebuilt **only when the results change**
   (once in 320 frames in the experiment).
2. **Projection**: `getPerspectiveTransform(canvas corners → grid corners)` = the inverse
   homography at canvas scale; only the grid's bounding box is warped, then
   `frame = frame·(1−α) + colour·α`. Everything is drawn on the camera frame itself.
   `--mirror` flips a mirrored webcam image back before processing (mirrored letters cannot be read).
3. **Pose smoothing**: the 4 corners pass a **One-Euro filter** (adaptive low-pass: strong
   smoothing when still, almost none when moving); reset on pose jumps.
4. **Occlusion**: cells found occluded by the tracker (NCC) are refined to **pixels** around
   them (difference to the reference look, brightness gain taken from the visible neighbour
   cells); the line's alpha is 0 there, so lines stop at the hand.
5. **Status bar** on the frame: `FOUND n/m` + a chip per word in its line colour, `NOT FOUND`
   chips grey with a red border, the state and the FPS.

### Results (`experiments/t5_ar_experiment.py`)

**Projection accuracy** = reprojection error at the grid corners (drawn vs true, px),
`results/t5_summary.json` (Windows laptop, 2026-12-15):

| Video | raw pose | smoothed pose |
|---|---|---|
| still paper — error | 0.241 | **0.236** |
| still paper — jitter (frame-to-frame motion of the drawing) | 0.0723 | **0.0096** (7.5× less) |
| moving (rotate 180°, tilt ±25°) — error mean / p95 | 0.323 / 0.528 | **0.376 / 0.499** |
| error at the cell centres (line ends), moving | 0.292 | 0.325 |

β = 1.0, min_cutoff = 0.3 Hz. The comparison with the first setting (β = 0.03, 2.4 px lag)
and the grid of 16 settings come from an earlier run and are not in `t5_summary.json`.

**Occlusion** (hand over ~33 % of the cells, 200 frames):

| Mask | line drawn on the hand | visible line removed by mistake |
|---|---|---|
| none | 100 % | 0 % |
| whole cells | 13.19 % | 3.97 % |
| **cells + pixels** | **1.96 %** | 4.34 % |

**Speed**: whole pipeline T1–T5 on 1280×720 (synthetic video): **15.71 ms median (63.7 fps)**,
p95 22.45 ms (Windows laptop, 2026-12-15), no GPU. The app on a 1280×720 video: 39.52 fps without display
(`results/perf_20261215_163711.json`); 29.41 fps with display on the 720×1280 phone video
(`results/perf_20261215_160944.json`). Requirement: ≥ 15 fps.

**Real examples**: `example_1.png` and `example_2.jpg` → 8/9 words, ROBOT not found, lines on
the same words as the supplied solutions (`results/t5_example_*_ar.png`).

## Deliverables checklist

| Item | Status |
|---|---|
| Python package, README, requirements.txt, unit tests | ✅ `ar_wordsearch/`, this file, 158 tests (1 fails: `test_paper_replaced`, see T4) |
| One command | ✅ `python -m ar_wordsearch --source 0 --words words.txt` (debug mode `d`, reset `x`) |
| Measurements (JSON/CSV) | ✅ run the 5 experiment scripts → `results/` |
| Snapshots (~10, live camera) | ⬜ record them with `s` while showing a printed sheet, then `python experiments/eval_snapshots.py --images snapshots/example_1 --truth data/examples/example_1.grid.txt` |
| Report PDF (3–5 pages) | ⬜ use the tables of this README + your snapshots |
| Demo video 2–4 min (live camera) | ⬜ `--record demo.mp4` or a screen recording |
| AI_LOG.md | ⬜ fill in what you accepted / changed / verified |

## B1 - Arabic letters

```bash
python -m ar_wordsearch.arabic        # once: Arabic templates from this PC fonts
python experiments/b1_arabic.py        # test sheet (data/arabic_sheet.png) + results/b1_*.csv
python -m ar_wordsearch --web --words words.txt   # then press the Arabic mode button
```

Body and dots are split with Connected Components, the body is template-matched, the dot count
and side choose the letter. Accuracy figures are synthetic (same fonts as the templates), not
camera tests. Arabic words are not drawn as text on the video; they are listed on the page.
