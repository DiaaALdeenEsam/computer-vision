"""T4: Tracking and robustness - a 5-state machine around T1-T3.

    SEARCH --grid found--> LOCK --paper still--> READ --enough votes--> TRACK
       ^                    |                     |                       |
       |                    +--- lost -----------+------ lost ---------> LOST
       +----------------------- not re-found in time ----------------------+

SEARCH  full detection (T2) on every frame until a grid is found.
LOCK    the grid is TRACKED (no new detection) and we wait until the paper
        is still for a few frames: reading a moving paper gives bad letters.
READ    letters are read only from SHARP and STILL frames; the letter scores
        of every cell are AVERAGED over several frames (voting). The
        orientation is chosen once, at the end of READ (most words found).
TRACK   only optical flow: Lucas-Kanade on ~250 points + findHomography with
        RANSAC gives the paper pose in every frame. Full detection only to
        correct drift (every `redetect_every` frames) or when tracking is
        weak. A few extra votes keep improving the letters; the search is
        run again ONLY if the letter matrix changes. Occluded cells (hand,
        pen) are detected by comparing every cell with its reference look.
        Most letters differ -> another paper: full detection, adopt ITS grid
        size and corners, then READ (not found -> SEARCH).
LOST   tracking failed: try to find the grid again for `lost_timeout`
        frames. Same paper (letters agree) -> back to TRACK with the old
        results; otherwise -> SEARCH.

Pose from optical flow + edge snapping
  - points: cv2.goodFeaturesToTrack inside the grid (letters + frame are
    full of corners), tracked with calcOpticalFlowPyrLK;
  - forward-backward check: track each point back to the previous frame,
    drop it if it does not come back within `fb_thresh` px;
  - previous points -> current points give the frame-to-frame homography
    (RANSAC drops points on a moving hand); it PREDICTS the frame corners;
  - the prediction is SNAPPED to the real inner edge of the frame with the
    T2 edge-line fit (40 points per side, < 1 ms). Without this, small flow
    errors add up frame after frame (we measured 7 px drift in 200 frames).
    If the edge is hidden (hand on the frame) or moves too far, the
    prediction is kept.
  - Reprojection error = median distance of the inliers after H.
    Too few inliers / large error -> re-detect.
Because the corners are tracked (not re-detected), corner 0 stays the same
physical corner, so cell numbering and orientation stay valid while the
paper is turned (T2 alone renumbers corners when the paper passes 45 deg).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import cv2
import numpy as np

from .grid import (GridDetector, GridResult, align_corners, build_grid, inset_corners,
                   refine_corners_by_edges)
from .preprocess import Preprocessor, edge_blur_ratio, to_gray
from .solver import PuzzleSolver, SolveResult


class State(Enum):
    SEARCH = "SEARCH"
    LOCK = "LOCK"
    READ = "READ"
    TRACK = "TRACK"
    LOST = "LOST"


STATE_COLORS = {State.SEARCH: (0, 200, 255), State.LOCK: (255, 200, 0), State.READ: (255, 0, 255),
                State.TRACK: (0, 220, 0), State.LOST: (0, 0, 255)}


@dataclass
class TrackerConfig:
    # optical flow
    max_points: int = 250
    min_points: int = 20          # fewer good points -> tracking lost
    refill_frac: float = 0.5      # add new points when < 50% of the initial remain
    fb_thresh: float = 1.0        # forward-backward error (px)
    ransac_thresh: float = 3.0    # px
    max_reproj: float = 2.0       # median inlier error (px) above -> re-detect
    snap_search: float = 4.0      # edge search range around the predicted corners (px)
    snap_max: float = 3.0         # accept the snapped corners if they moved <= this
    # states
    lock_frames: int = 3          # still frames needed before reading
    still_speed: float = 2.0      # max corner speed (px/frame) to call it still ...
    still_cells: float = 0.1      # ... or 0.1 cell/frame if larger (hand tremor, B5)
    still_window: int = 3         # median speed of the last frames (one jitter spike ok)
    read_votes: int = 5           # frames averaged in READ
    read_max_blur: float = 1.0    # edge_blur_ratio above -> do not read this frame
    # soft camera (B3): if NO still frame is sharper than read_max_blur, the
    # camera itself is soft (focus, low resolution, JPEG). After `soft_after`
    # STILL frames the limit becomes (sharpest still frame seen) * (1 + soft_tol),
    # never above soft_max_blur: measured on synthetic sheets, single-frame
    # reading stays >= ~0.9 up to an edge blur of 1.10 and collapses above
    # ~1.15 (12 px motion blur gives >= 1.34).
    soft_after: int = 10
    soft_tol: float = 0.03
    soft_max_blur: float = 1.10
    verify_every: int = 20        # TRACK: one more vote every N frames
    redetect_every: int = 30      # TRACK: drift correction (full detection)
    drift_accept: float = 6.0     # larger correction = the flow had slipped (reported)
    lost_timeout: int = 30        # LOST: frames to try before SEARCH
    verify_tol: float = 0.2       # LOCK->READ: detection must agree within 0.2 cell
    bad_warp_blur: float = 1.5    # READ: blur this high is not blur, the grid is wrong
    bad_warp_frames: int = 3
    fast_cells: float = 0.25      # motion > 1/4 cell per frame can alias (letters repeat)
    # occlusion / paper replacement
    occ_cell: int = 16            # cell size of the small comparison warp
    occ_ncc: float = 0.5          # cell NCC with its reference below -> occluded
    replaced_frac: float = 0.5    # confident cells that disagree -> new paper
    same_paper_frac: float = 0.7  # LOST: cells that agree -> same paper


@dataclass
class TrackOutput:
    state: State
    grid: GridResult | None = None            # current pose (warped images only if read)
    solution: SolveResult | None = None
    occluded: np.ndarray | None = None        # rows x cols bool (original cell order)
    occlusion_pixels: np.ndarray | None = None  # (rows*16) x (cols*16) float 0..1 (hand pixels)
    points: np.ndarray | None = None          # tracked points (N x 2)
    inliers: np.ndarray | None = None         # N bool
    reproj_error: float = 0.0
    speed: float = 0.0                        # corner speed (px/frame)
    blur: float | None = None                 # edge blur of the grid (when measured)
    full_detection: bool = False              # T2 ran on this frame
    snapped: bool = False                     # corners snapped to the frame edge
    voted: bool = False                       # letters were read on this frame
    events: list[str] = field(default_factory=list)


class PaperTracker:
    def __init__(self, solver: PuzzleSolver, pre: Preprocessor | None = None,
                 det: GridDetector | None = None, cfg: TrackerConfig | None = None):
        self.solver, self.pre = solver, pre or Preprocessor()
        self.det, self.cfg = det or GridDetector(), cfg or TrackerConfig()
        self.stats = {"frames": 0, "full_detections": 0, "votes": 0, "searches": 0,
                      "lost": 0, "replaced": 0, **{s.value: 0 for s in State}}
        self.reset()

    # ================================================================ state
    def reset(self):
        self.state = State.SEARCH
        self.rows = self.cols = 0
        self.pads = (0.0, 0.0)
        self.frame_c = None             # inner corners of the frame (tracked, 4x2)
        self.corners = None             # letter-area corners (from frame_c + pads)
        self._pending_check = False
        self.prev_gray = None
        self.pts = None                 # tracked points (previous frame)
        self.n_init = 0
        self.still = 0                  # consecutive still frames
        self._speeds = []               # corner speed of the last still_window tracked frames
        self.bad_warp = 0               # READ: consecutive frames with an impossible blur
        self.fast_motion = False        # moved > fast_cells per frame since the last check
        self.since_verify = self.since_redetect = self.lost_for = 0
        self._clear_reading()

    def force_read(self):
        """Key 'r': read the paper again from scratch (keeps tracking it)."""
        if self.state in (State.TRACK, State.READ, State.LOCK) and self.corners is not None:
            self._clear_reading()           # also cancels a pending same-paper check (B4)
            self.still = 0
            self.state = State.LOCK

    def _clear_reading(self):
        self._pending_check = False     # LOST -> LOCK: compare with the old votes (needs them)
        self.vote_sum = None            # {k: (R*C) x 26} summed letter scores
        self.vote_cnt = None            # (R*C) number of votes per cell
        self.n_votes = 0
        self.orientation = None
        self.solution = None
        self.letters = None
        self.occ_ref = None             # reference look of every cell
        self.occ_ref_raw = None         # reference small warp (for the pixel mask)
        self.occ_ncc = None             # smoothed NCC per cell
        self.read_limit = self.cfg.read_max_blur   # blur limit for votes (raised for a soft camera)
        self._still_blurs = []          # READ: blur of still frames that were too soft
        self._blur_warned = False       # each warning is printed once per reading
        self._soft_warned = False
        self._too_blurred_warned = False

    def _set_state(self, s: State, out: TrackOutput, why: str = ""):
        if s != self.state:
            out.events.append(f"{self.state.value} -> {s.value}" + (f" ({why})" if why else ""))
        self.state = s
        out.state = s

    # ========================================================= optical flow
    def _set_frame(self, frame_c: np.ndarray):
        self.frame_c = np.float32(frame_c)
        self.corners = inset_corners(self.frame_c, self.rows, self.cols, *self.pads).astype(np.float32)

    def _init_points(self, gray: np.ndarray, corners: np.ndarray, keep: np.ndarray | None = None):
        """New features inside the grid (slightly enlarged so the frame line
        is included). `keep` = points that are already tracked."""
        c = corners.mean(axis=0)
        # only INSIDE the grid: points on the static background would pull
        # the homography towards "no motion"
        poly = ((corners - c) * 0.98 + c).astype(np.int32)
        mask = np.zeros_like(gray)
        cv2.fillConvexPoly(mask, poly, 255)
        if keep is not None:
            for x, y in keep.reshape(-1, 2):
                cv2.circle(mask, (int(x), int(y)), 6, 0, -1)
        side = np.sqrt(cv2.contourArea(corners.astype(np.float32)))
        min_dist = max(4, int(side / 40))
        need = self.cfg.max_points - (0 if keep is None else len(keep))
        new = cv2.goodFeaturesToTrack(gray, max(need, 1), 0.01, min_dist, mask=mask, blockSize=5)
        new = np.zeros((0, 2), np.float32) if new is None else new.reshape(-1, 2)
        pts = new if keep is None else np.vstack([keep.reshape(-1, 2), new])
        self.pts = pts.astype(np.float32)
        self.n_init = len(self.pts)

    def _track(self, gray: np.ndarray, out: TrackOutput) -> bool:
        """Move the corners with the optical flow. False = tracking failed."""
        cfg = self.cfg
        if self.pts is None or len(self.pts) < cfg.min_points:
            return False
        lk = dict(winSize=(21, 21), maxLevel=3,
                  criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))
        p0 = self.pts.reshape(-1, 1, 2)
        p1, st1, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, p0, None, **lk)
        p0r, st2, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev_gray, p1, None, **lk)
        fb = np.linalg.norm(p0.reshape(-1, 2) - p0r.reshape(-1, 2), axis=1)
        good = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb < cfg.fb_thresh)
        if good.sum() < cfg.min_points:
            out.events.append(f"only {good.sum()} points")
            return False
        ref, cur = p0.reshape(-1, 2)[good], p1.reshape(-1, 2)[good]       # frame -> frame
        H, inl = cv2.findHomography(ref, cur, cv2.RANSAC, cfg.ransac_thresh)
        if H is None:
            return False
        inl = inl.ravel().astype(bool)
        err = np.linalg.norm(cv2.perspectiveTransform(ref[inl].reshape(-1, 1, 2), H).reshape(-1, 2)
                             - cur[inl], axis=1)
        out.reproj_error = float(np.median(err)) if len(err) else 99.0
        out.points, out.inliers = cur, inl
        if inl.sum() < cfg.min_points:
            out.events.append(f"only {inl.sum()} inliers")
            return False
        pred = cv2.perspectiveTransform(self.frame_c.reshape(-1, 1, 2), H).reshape(-1, 2)
        # snap the predicted frame corners to the real frame edge
        snapped = refine_corners_by_edges(gray, pred, search=cfg.snap_search)
        moved = float(np.linalg.norm(snapped - pred, axis=1).max())
        out.snapped = 0 < moved <= cfg.snap_max
        new_frame = snapped if out.snapped else pred
        old = self.corners.copy()
        # keep only inliers (points on a moving hand are dropped by RANSAC)
        self.pts = cur[inl]
        self._set_frame(new_frame)
        out.speed = float(np.linalg.norm(self.corners - old, axis=1).mean())
        self._speeds = (self._speeds + [out.speed])[-cfg.still_window:]
        if len(self.pts) < cfg.refill_frac * self.n_init:       # refill
            self._init_points(gray, self.corners, keep=self.pts)
        return out.reproj_error <= cfg.max_reproj

    # ============================================================ detection
    def _detect(self, frame, out: TrackOutput, timer) -> GridResult:
        out.full_detection = True
        self.stats["full_detections"] += 1
        data = self.pre(frame, timer)
        with _t(timer, "grid"):
            return self.det.detect(data, timer)

    def _adopt(self, g: GridResult, gray, out: TrackOutput, align_to=None):
        """Start tracking a detected grid (optionally keeping our corner order)."""
        frame_c, rows, cols, (rp, cpd) = g.frame_corners, g.rows, g.cols, g.pads
        if align_to is not None:
            frame_c, k = align_corners(frame_c, align_to)
            if k % 2:
                rows, cols, rp, cpd = cols, rows, cpd, rp
        self.rows, self.cols, self.pads = rows, cols, (rp, cpd)
        self._speeds = []                       # a new pose: no motion history
        self._set_frame(frame_c)
        self._init_points(gray, self.corners)

    # ============================================================== reading
    def _vote(self, grid: GridResult, occluded: np.ndarray | None, out: TrackOutput,
              orientations) -> np.ndarray:
        """Read the letters of this frame and add them to the vote.
        Returns the letter scores of this frame (for the replacement check)."""
        sc = self.solver.score_grid(grid, orientations)
        n = self.rows * self.cols
        if self.vote_sum is None:
            self.vote_sum = {k: np.zeros((n, getattr(self.solver.reader, "n_letters", 26)), np.float32) for k in (0, 1, 2, 3)}
            self.vote_cnt = np.zeros(n, np.float32)
        valid = sc["scores"][orientations[0]].max(axis=1) > -1          # non-empty
        if occluded is not None:
            valid &= ~occluded.ravel()                                  # not under a hand
        for k in orientations:
            self.vote_sum[k][valid] += sc["scores"][k][valid]
        self.vote_cnt[valid] += 1
        self.n_votes += 1
        self.stats["votes"] += 1
        out.voted, out.blur = True, sc["blur"]
        self.last_blur = (sc["blur"], sc["fscale"])
        return sc["scores"][orientations[0]]

    def _mean_scores(self, orientations) -> dict:
        cnt = np.maximum(self.vote_cnt, 1)[:, None]
        empty = self.vote_cnt == 0
        res = {}
        for k in orientations:
            m = self.vote_sum[k] / cnt
            m[empty] = -1.0
            res[k] = m
        return res

    def _solve_votes(self, out: TrackOutput):
        """Letters from the averaged votes; the search runs again only if the
        letter matrix changed."""
        ks = (0, 1, 2, 3) if self.orientation is None else (self.orientation,)
        sol = self.solver.solve_scores(self._mean_scores(ks), (self.rows, self.cols),
                                       *getattr(self, "last_blur", (0.0, 1.0)))
        if self.letters is not None and sol.letters == self.letters:
            return                                                       # nothing new
        if self.letters is not None:
            out.events.append("letters changed -> search again")
        self.orientation = sol.orientation
        self.solution, self.letters = sol, sol.letters

    def _letters_of(self, scores: np.ndarray) -> np.ndarray:
        """Letter index + confidence per cell from one frame's scores."""
        return scores.argmax(axis=1), scores.max(axis=1)

    def _disagreement(self, scores: np.ndarray, occluded) -> tuple[float, int]:
        """Fraction of confidently read, visible cells whose letter differs
        from the voted letter (high -> another paper)."""
        mean = self._mean_scores((self.orientation,))[self.orientation]
        cur, conf = self._letters_of(scores)
        ref, rconf = self._letters_of(mean)
        ok = (conf > 0.6) & (rconf > 0.6)
        if occluded is not None:
            ok &= ~occluded.ravel()
        n = int(ok.sum())
        return (float((cur[ok] != ref[ok]).mean()) if n else 0.0), n

    # ============================================================ occlusion
    def _cell_looks(self, gray: np.ndarray, grid: GridResult) -> np.ndarray:
        """Every cell as a small zero-mean unit-norm vector (16x16 px)."""
        oc = self.cfg.occ_cell
        S = np.diag([oc / grid.cell_px, oc / grid.cell_px, 1.0])
        small = cv2.warpPerspective(gray, S @ grid.H, (grid.cols * oc, grid.rows * oc),
                                    flags=cv2.INTER_AREA)
        self._small = small.astype(np.float32)               # kept for the pixel mask
        v = small.reshape(grid.rows, oc, grid.cols, oc).transpose(0, 2, 1, 3)
        v = v.reshape(grid.rows * grid.cols, -1).astype(np.float32)
        v -= v.mean(axis=1, keepdims=True)
        return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-6)

    def _occlusion_pixels(self, occ: np.ndarray) -> np.ndarray | None:
        """Pixel mask of the hand, only in occluded cells and their neighbours.

        Cell NCC says WHERE the hand is (and ignores shadows); pixels say its
        exact outline, so a thin finger over half a cell also hides the line.
        Brightness gain (current/reference, the paper's level): measured in
        the VISIBLE cells (75th percentile) and spread to the occluded ones
        from their visible neighbours (normalized convolution) - inside a
        covered cell the "paper level" would be the skin itself. Lighting
        changes slowly in space, a hand does not. A pixel differs if
        |cur - gain*ref| > 25 % of the paper level."""
        if occ is None or not occ.any() or self.occ_ref_raw is None:
            return None
        oc, R, C = self.cfg.occ_cell, self.rows, self.cols
        cur, ref = self._small, self.occ_ref_raw
        ratio = (cur / np.maximum(ref, 1)).reshape(R, oc, C, oc).transpose(0, 2, 1, 3).reshape(R, C, -1)
        gain = np.percentile(ratio, 75, axis=2).astype(np.float32)       # per cell
        vis = (~occ).astype(np.float32)
        if vis.sum() > 0:
            num = cv2.blur(gain * vis, (5, 5), borderType=cv2.BORDER_REPLICATE)
            den = cv2.blur(vis, (5, 5), borderType=cv2.BORDER_REPLICATE)
            fill = np.where(den > 1e-3, num / np.maximum(den, 1e-3), np.median(gain[occ == 0]))
            gain = np.where(occ, fill, gain)
        # neighbours of the hand are often half covered: use the spread gain there too
        near = cv2.dilate(occ.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        if vis.sum() > 0:
            gain = np.where(near, np.minimum(gain, fill) if np.ndim(fill) else gain, gain)
        gain_px = cv2.resize(gain.astype(np.float32), (C * oc, R * oc), interpolation=cv2.INTER_NEAREST)
        paper = np.percentile(ref, 90)
        changed = np.abs(cur - gain_px * ref) > 0.25 * paper * np.maximum(gain_px, 0.3)
        region = cv2.dilate(occ.astype(np.uint8), np.ones((3, 3), np.uint8))
        region = cv2.resize(region, (C * oc, R * oc), interpolation=cv2.INTER_NEAREST).astype(bool)
        m = (changed & region).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        m = cv2.dilate(m, np.ones((3, 3), np.uint8))                    # small safety margin
        return np.maximum(m.astype(np.float32),
                          cv2.resize(occ.astype(np.float32), (C * oc, R * oc),
                                     interpolation=cv2.INTER_NEAREST))  # whole occluded cells too

    def _occlusion(self, gray, grid) -> np.ndarray | None:
        """NCC of every cell with its reference look (taken after READ).
        NCC ignores brightness/contrast changes (shadow, lamp), but a hand
        or pen replaces the letter's pattern -> low NCC -> occluded."""
        if self.occ_ref is None:
            return None
        ncc = (self._cell_looks(gray, grid) * self.occ_ref).sum(axis=1)
        self.occ_ncc = ncc if self.occ_ncc is None else 0.5 * self.occ_ncc + 0.5 * ncc
        return (self.occ_ncc < self.cfg.occ_ncc).reshape(grid.rows, grid.cols)

    # ================================================================= main
    def update(self, frame: np.ndarray, timer=None) -> TrackOutput:
        cfg = self.cfg
        self.stats["frames"] += 1
        gray = to_gray(frame)
        out = TrackOutput(self.state)

        # ------------------------------------------------ move the paper
        tracked = False
        if self.state in (State.LOCK, State.READ, State.TRACK):
            with _t(timer, "track"):
                tracked = self._track(gray, out)
            if not tracked:
                # try one full detection before declaring the paper lost
                g = self._detect(frame, out, timer)
                if g.found and (g.rows, g.cols) in ((self.rows, self.cols), (self.cols, self.rows)):
                    self._adopt(g, gray, out, align_to=self.frame_c)
                    tracked = True
                    out.events.append("re-detected")
                else:
                    self.stats["lost"] += 1
                    self._set_state(State.LOST, out, "tracking failed")
                    self.lost_for = 0
                    self.still = 0

        # ------------------------------------------------ state actions
        if self.state in (State.SEARCH, State.LOST):
            g = self._detect(frame, out, timer)
            if self.state == State.SEARCH:
                self.stats["searches"] += 1
                if g.found:
                    self._clear_reading()
                    self._adopt(g, gray, out)
                    self.still = 0
                    self._set_state(State.LOCK, out, f"grid {g.rows}x{g.cols}")
            else:                                                   # LOST
                self.lost_for += 1
                if g.found and self.solution is not None and \
                        (g.rows, g.cols) in ((self.rows, self.cols), (self.cols, self.rows)):
                    self._adopt(g, gray, out, align_to=self.frame_c)
                    self.still = 0
                    self._set_state(State.LOCK, out, "found again, check same paper")
                    self._pending_check = True
                elif g.found and self.solution is None:
                    self._clear_reading()
                    self._adopt(g, gray, out)
                    self._set_state(State.LOCK, out, "found again")
                elif self.lost_for >= cfg.lost_timeout:
                    # event first: reset() already sets SEARCH, so the change would not be reported
                    self._set_state(State.SEARCH, out, "not found in time")
                    self.reset()

        elif self.state == State.LOCK:
            self.still = self.still + 1 if self._is_still(out) else 0
            if self.still >= cfg.lock_frames:
                if getattr(self, "_pending_check", False):          # back from LOST
                    self._pending_check = False
                    self._check_same_paper(frame, gray, out)
                elif self._verify_lock(frame, gray, out, timer):
                    self.bad_warp = 0
                    self._set_state(State.READ, out, "paper still")

        elif self.state == State.READ:
            self.still = self.still + 1 if self._is_still(out) else 0
            if self.still >= 1:
                grid = build_grid(gray, self.corners, self.rows, self.cols, self.det.cfg.cell_px)
                blur = edge_blur_ratio(grid.warped_gray, grid.cell_px // 2)
                out.blur = blur
                if blur > self.read_limit:
                    self.bad_warp = self.bad_warp + 1 if blur > cfg.bad_warp_blur else 0
                    if self.bad_warp >= cfg.bad_warp_frames:
                        # a still paper cannot be THAT blurred: the pose is wrong
                        self._set_state(State.SEARCH, out, "warp does not look like a grid")
                        self.reset()                # also clears the reading
                        self.prev_gray = gray
                        return out
                    if self.still >= cfg.lock_frames and blur <= cfg.bad_warp_blur:
                        self._soft_camera(blur, out)       # may raise read_limit
                if blur <= self.read_limit:
                    self.bad_warp = 0
                    with _t(timer, "read"):
                        self._vote(grid, None, out, (0, 1, 2, 3))
                elif not self._blur_warned:
                    self._blur_warned = True
                    out.events.append(f"blurred frame ({blur:.2f} > {self.read_limit:.2f}): not read "
                                      "(shown once)")
            if self.n_votes >= cfg.read_votes:
                with _t(timer, "search"):
                    self._solve_votes(out)
                self.occ_ref = self._cell_looks(gray, build_grid(
                    gray, self.corners, self.rows, self.cols, self.det.cfg.cell_px, warp=False))
                self.occ_ref_raw = self._small.copy()
                self.occ_ncc = None
                self.since_verify = self.since_redetect = 0
                self._set_state(State.TRACK, out, f"{self.solution.n_found} words")

        elif self.state == State.TRACK:
            self.since_verify += 1
            self.since_redetect += 1
            cell = np.linalg.norm(self.corners[1] - self.corners[0]) / max(self.cols, 1)
            if out.speed > cfg.fast_cells * cell:
                self.fast_motion = True
            if self.fast_motion and self._is_still(out):
                # the flow may have slipped by whole cells during fast motion:
                # check with a detection as soon as the paper is still
                self.since_redetect = cfg.redetect_every
                self.fast_motion = False
            grid0 = build_grid(gray, self.corners, self.rows, self.cols, self.det.cfg.cell_px,
                               warp=False)
            with _t(timer, "occlusion"):
                occ = self._occlusion(gray, grid0)
                out.occlusion_pixels = self._occlusion_pixels(occ)
            out.occluded = occ
            # drift correction: a full detection now and then (static scene: 1 in 30)
            if self.since_redetect >= cfg.redetect_every and self._is_still(out):
                self.since_redetect = 0
                g = self._detect(frame, out, timer)
                if g.found and (g.rows, g.cols) in ((self.rows, self.cols), (self.cols, self.rows)):
                    al, _ = align_corners(g.frame_corners, self.frame_c)
                    d = float(np.linalg.norm(al - self.frame_c, axis=1).mean())
                    # T2 is more reliable than accumulated flow: always adopt it
                    # (same grid size, corner order aligned to ours)
                    self._set_frame(al)
                    self._init_points(gray, self.corners)
                    if d <= cfg.drift_accept:
                        out.events.append(f"drift corrected ({d:.1f} px)")
                    else:
                        out.events.append(f"pose corrected ({d:.1f} px, flow had slipped)")
                        self.occ_ncc = None
            # one more vote now and then (sharp + still frames only)
            if self.since_verify >= cfg.verify_every and self._is_still(out):
                grid = build_grid(gray, self.corners, self.rows, self.cols, self.det.cfg.cell_px)
                blur = edge_blur_ratio(grid.warped_gray, grid.cell_px // 2)
                out.blur = blur
                if blur <= self.read_limit:
                    self.since_verify = 0
                    with _t(timer, "read"):
                        scores = self._score_only(grid)
                    frac, n = self._disagreement(scores, occ)
                    if n >= 0.3 * self.rows * self.cols and frac > cfg.replaced_frac:
                        self.stats["replaced"] += 1
                        self._paper_replaced(frame, gray, out, timer, frac)
                    else:
                        self._add_scores(scores, occ, out)
                        with _t(timer, "search"):
                            self._solve_votes(out)

        # ------------------------------------------------ output
        self.prev_gray = gray
        out.state = self.state
        self.stats[self.state.value] += 1
        if self.corners is not None and self.state != State.SEARCH:
            out.grid = build_grid(gray, self.corners, self.rows, self.cols,
                                  self.det.cfg.cell_px, warp=False)
        out.solution = self.solution if self.state in (State.TRACK, State.LOST) else None
        return out

    # ---------------------------------------------------------------- helpers
    def _is_still(self, out: TrackOutput) -> bool:
        """Still enough to read: median corner speed of the last frames below
        max(still_speed px, still_cells x cell size) per frame, and no single
        jump above twice that. A fixed 2 px never let a hand-held paper (tremor
        ~3 px/frame at 40 px cells) leave LOCK. Blurred frames are still
        rejected by the blur check in READ / TRACK."""
        cfg = self.cfg
        cell = np.linalg.norm(self.corners[1] - self.corners[0]) / max(self.cols, 1)
        limit = max(cfg.still_speed, cfg.still_cells * cell)
        recent = self._speeds or [out.speed]
        return float(np.median(recent)) <= limit and out.speed <= 2 * limit

    def _soft_camera(self, blur: float, out: TrackOutput):
        """READ, still frame too soft for read_max_blur. When EVERY still frame
        is that soft, the camera is soft, not the paper moving: accept the
        frames close to the sharpest one seen (relative limit). Motion blur
        cannot enter: only frames counted as still (>= lock_frames) are used,
        and the limit never exceeds soft_max_blur. Votes still needed: read_votes."""
        cfg = self.cfg
        self._still_blurs.append(blur)
        if len(self._still_blurs) < cfg.soft_after:
            return
        b = np.array(self._still_blurs)
        lo = float(b.min())
        if lo > cfg.soft_max_blur:
            if not self._too_blurred_warned:
                self._too_blurred_warned = True
                out.events.append(f"image too blurred to read: edge blur of {len(b)} still frames "
                                  f"{lo:.2f}..{float(b.max()):.2f} (limit {cfg.soft_max_blur:.2f}); "
                                  "move the camera closer, add light or refocus")
            return
        limit = min(lo * (1 + cfg.soft_tol), cfg.soft_max_blur)
        if limit > self.read_limit:
            if not self._soft_warned:
                self._soft_warned = True
                out.events.append(f"soft camera image: edge blur of {len(b)} still frames "
                                  f"{lo:.2f}..{float(b.max()):.2f} (median {float(np.median(b)):.2f}) "
                                  f"> {cfg.read_max_blur:.2f}; reading still frames with blur <= {limit:.2f}")
            self.read_limit = limit

    def _verify_lock(self, frame, gray, out, timer) -> bool:
        """Before reading: one full detection must agree with the tracked
        pose. A fast paper can make the flow slip by whole cells (letters are
        a repeating pattern) and still look consistent."""
        g = self._detect(frame, out, timer)
        if not g.found or (g.rows, g.cols) not in ((self.rows, self.cols), (self.cols, self.rows)):
            out.events.append("lock not confirmed by detection")
            self.still = 0
            return False
        al, _ = align_corners(g.frame_corners, self.frame_c)
        cell = np.linalg.norm(self.corners[1] - self.corners[0]) / max(self.cols, 1)
        d = float(np.linalg.norm(al - self.frame_c, axis=1).mean())
        if d > self.cfg.verify_tol * cell:
            out.events.append(f"tracked pose was off by {d:.1f} px -> use detection")
            self._adopt(g, gray, out, align_to=self.frame_c)
            self.still = 0
            return False
        return True

    def _paper_replaced(self, frame, gray, out, timer, frac: float):
        """TRACK: the letters changed, so another sheet lies here. It may have
        another grid size or margins: the old rows/cols/corners must not be
        kept. Detect it again (T2) and read it with its own geometry."""
        self._clear_reading()
        self.still = 0
        g = self._detect(frame, out, timer)
        if not g.found:
            self._set_state(State.SEARCH, out, f"paper replaced ({frac:.0%} differ), not found")
            self.reset()
            return
        old = (self.rows, self.cols)
        self._adopt(g, gray, out, align_to=self.frame_c)
        size = "" if (self.rows, self.cols) == old else f", now {self.rows}x{self.cols}"
        self._set_state(State.READ, out, f"paper replaced ({frac:.0%} differ{size})")

    def _score_only(self, grid) -> np.ndarray:
        sc = self.solver.score_grid(grid, (self.orientation,))
        self.last_blur = (sc["blur"], sc["fscale"])
        return sc["scores"][self.orientation]

    def _add_scores(self, scores, occluded, out):
        valid = scores.max(axis=1) > -1
        if occluded is not None:
            valid &= ~occluded.ravel()
        self.vote_sum[self.orientation][valid] += scores[valid]
        self.vote_cnt[valid] += 1
        self.n_votes += 1
        self.stats["votes"] += 1
        out.voted = True

    def _check_same_paper(self, frame, gray, out):
        """Back from LOST: is it the same paper? (compare one reading with the votes)"""
        if self.orientation is None or self.vote_sum is None:      # nothing to compare with
            self._clear_reading()
            self._set_state(State.READ, out, "read again")
            return
        grid = build_grid(gray, self.corners, self.rows, self.cols, self.det.cfg.cell_px)
        scores = self._score_only(grid)
        frac, n = self._disagreement(scores, None)
        if n >= 0.3 * self.rows * self.cols and frac <= 1 - self.cfg.same_paper_frac:
            self.occ_ncc = None
            self.occ_ref = self._cell_looks(gray, build_grid(
                gray, self.corners, self.rows, self.cols, self.det.cfg.cell_px, warp=False))
            self.occ_ref_raw = self._small.copy()
            self._set_state(State.TRACK, out, "same paper")
        else:
            self._clear_reading()
            self._set_state(State.READ, out, "different paper")


class _NullCtx:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _t(timer, name):
    return timer(name) if timer is not None else _NullCtx()
