"""Stitch ByteTrack id fragments back into one id per physical player.

`src/tracking.py` hands a brand-new track id to any player who is lost and
reacquired -- a pile occlusion, a missed detection at low confidence -- with
no memory of the id that player had a moment before. `scripts/evaluate.py`
already measures the cost of that as "identity churn": 8.7% of frames where
the labelled carrier's track id changes although the physical carrier did
not. This module recovers some of that by matching a track's exit (position,
velocity, box size) against every other track's entry, purely from the boxes
already in `per_frame`. The geometric matching itself needs no video decode,
unlike camera/ball/team; an optional referee-swap veto (see `stitch`'s
`video` argument) does a handful of targeted seeks, only for pairs that
already passed the geometric gate, not a full-clip decode.

Re-identification never needs to reach across a camera cut: a fresh tracker
runs per shot (see scripts/harvest_video.py:track_shot), so every id already
belongs to exactly one shot.

A wrong merge is worse than a churned id: it corrupts two different players'
trajectories into one, and the harvested label sequence along with it. Every
threshold below is chosen to be conservative for that reason -- see the
docstring on `stitch`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

REF_FPS = 60.0
MAX_GAP_S = 0.35       # longest occlusion bridged
EXIT_WIN = 5            # frames used to estimate velocity at a segment edge
BASE_TOL_PX = 45.0      # @720p; positional slack at zero elapsed gap
SPEED_TOL_PX = 1.2      # @720p px per gap-frame; slack for non-constant velocity
SIZE_RATIO_MAX = 1.3    # reject a merge across an implausible scale jump
GAP_PENALTY = 0.02      # tie-breaks the assignment toward shorter gaps
INFEASIBLE = 1e6

# Chosen empirically against a manual audit (scripts/audit_reid.py) on the 4
# demo clips, not against downstream accuracy (the same rule src/tracking.py
# follows for its own detection threshold, and for the same reason: tuning a
# merge gate against the metric it's meant to protect would hide exactly the
# failures the gate exists to catch). The looser defaults these replaced
# (gap 0.5s, tol 60px, ratio 1.5) accepted two confirmed wrong merges in a 9
# -merge sample: one across teams (a red jersey merged with the referee) and
# one within a team (two different red-jersey players, 2 frames apart, in a
# crowd). Tightening to these values removes the cross-team case entirely.
# The same-team case survives every setting short of one so strict it also
# discards ~85% of the correct merges (tol 30px/gap 0.25s) -- geometry alone
# cannot reliably tell two similarly-positioned teammates apart; that needs
# an appearance signal finer than team colour (team.py's two clusters can't
# distinguish teammates from each other), which is not implemented here. See
# the plan this module implements for the audit trail.

# The cross-team case in that same audit was specifically a red jersey merged
# with the on-field referee, and it recurred in a second, independent clip
# (also a white/red swap) once looked for -- a systematic failure, not a
# one-off. The referee is a low-saturation, near-white/grey figure next to
# saturated jersey colours, which is exactly what src/team.py's own hue+sat
# sampling already measures; reusing it here (see `_veto_referee_swap`) is
# cheap because it only runs on the handful of pairs that already passed the
# geometric gate above, not a full-clip decode.
REF_SAT_MAX = 45.0      # below this mean saturation, a box reads as referee-grey
JERSEY_SAT_MIN = 60.0   # above this, a box reads as a real (saturated) jersey


@dataclass
class Segment:
    tid: int
    t0: int
    t1: int
    p0: np.ndarray
    p1: np.ndarray
    v_in: np.ndarray
    v_out: np.ndarray
    h0: float
    h1: float
    frames: dict = field(default_factory=dict)   # t -> (x1,y1,x2,y2), for the audit script


def _bottom_centre(box):
    x1, y1, x2, y2 = box
    return np.array([(x1 + x2) / 2.0, y2], dtype=np.float64)


def build_segments(per_frame):
    """One Segment per raw track id, built from the raw (unfiltered) boxes.

    Deliberately built before `tracking.MIN_TRACK_LEN` drops short tracks: a
    run of several 2-frame fragments is exactly what needs stitching, and the
    length filter should see the merged, canonical tracks, not the fragments.
    """
    by_tid = {}
    for t, boxes in enumerate(per_frame):
        for tid, box in boxes.items():
            by_tid.setdefault(tid, {})[t] = tuple(box)

    segments = {}
    for tid, frames in by_tid.items():
        ts = sorted(frames)
        t0, t1 = ts[0], ts[-1]
        p0, p1 = _bottom_centre(frames[t0]), _bottom_centre(frames[t1])
        h0 = frames[t0][3] - frames[t0][1]
        h1 = frames[t1][3] - frames[t1][1]

        head = ts[:min(EXIT_WIN, len(ts))]
        tail = ts[-min(EXIT_WIN, len(ts)):]
        if len(head) >= 2 and head[-1] > head[0]:
            v_in = (_bottom_centre(frames[head[-1]]) - _bottom_centre(frames[head[0]])) \
                / (head[-1] - head[0])
        else:
            v_in = np.zeros(2)
        if len(tail) >= 2 and tail[-1] > tail[0]:
            v_out = (_bottom_centre(frames[tail[-1]]) - _bottom_centre(frames[tail[0]])) \
                / (tail[-1] - tail[0])
        else:
            v_out = np.zeros(2)

        segments[tid] = Segment(tid, t0, t1, p0, p1, v_in, v_out, h0, h1, frames)
    return segments


def _cost(a, b, gap, space):
    """INFEASIBLE if hard-gated out, else a nonnegative, comparable cost."""
    if a.h1 <= 0 or b.h0 <= 0:
        return INFEASIBLE
    ratio = a.h1 / b.h0
    if not (1.0 / SIZE_RATIO_MAX <= ratio <= SIZE_RATIO_MAX):
        return INFEASIBLE
    predicted = a.p1 + a.v_out * gap
    dist = float(np.linalg.norm(predicted - b.p0))
    tol = (BASE_TOL_PX + SPEED_TOL_PX * gap) * space
    if dist > tol:
        return INFEASIBLE
    return dist / tol


def candidate_matrix(segments, sc, max_gap_s=MAX_GAP_S):
    """Returns (tail_ids, head_ids, cost) -- cost[i, j] for tail i preceding head j."""
    fps = sc["frames"] * REF_FPS
    max_gap = max_gap_s * fps
    space = sc["space"]

    tail_ids = sorted(segments, key=lambda tid: segments[tid].t1)
    head_ids = sorted(segments, key=lambda tid: segments[tid].t0)
    cost = np.full((len(tail_ids), len(head_ids)), INFEASIBLE)

    for i, ta in enumerate(tail_ids):
        a = segments[ta]
        for j, tb in enumerate(head_ids):
            if tb == ta:
                continue
            b = segments[tb]
            gap = b.t0 - a.t1 - 1
            if gap < 0 or gap > max_gap:
                continue
            c = _cost(a, b, gap, space)
            if c < INFEASIBLE:
                cost[i, j] = c + GAP_PENALTY * gap * sc["frames"]
    return tail_ids, head_ids, cost


def solve_matching(tail_ids, head_ids, cost):
    """Min-cost tail->head pairing; drops any pair left at INFEASIBLE cost."""
    if not tail_ids or not head_ids:
        return []
    rows, cols = linear_sum_assignment(cost)
    return [(tail_ids[r], head_ids[c]) for r, c in zip(rows, cols)
            if cost[r, c] < INFEASIBLE]


class _UnionFind:
    def __init__(self, items):
        self.parent = {x: x for x in items}

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[ra] = rb


def _veto_referee_swap(segments, pairs, video, frame_a):
    """Drop any pair where one side reads as referee-grey and the other as a
    saturated jersey. Silently a no-op if `video` can't be opened -- same
    "degrade gracefully without it" contract as ball/team's video dependency.
    """
    if not video or not Path(video).is_file():
        return pairs

    import cv2
    from . import team

    cap = cv2.VideoCapture(str(video))
    kept = []
    for tail_tid, head_tid in pairs:
        a, b = segments[tail_tid], segments[head_tid]
        veto = False
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_a + a.t1)
        ok_a, frame_a_img = cap.read()
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_a + b.t0)
        ok_b, frame_b_img = cap.read()
        if ok_a and ok_b:
            ra = team._jersey_hsv(frame_a_img, a.frames[a.t1])
            rb = team._jersey_hsv(frame_b_img, b.frames[b.t0])
            if ra is not None and rb is not None:
                _, sat_a = ra
                _, sat_b = rb
                a_ref, b_ref = sat_a < REF_SAT_MAX, sat_b < REF_SAT_MAX
                a_jersey, b_jersey = sat_a > JERSEY_SAT_MIN, sat_b > JERSEY_SAT_MIN
                veto = (a_ref and b_jersey) or (b_ref and a_jersey)
        if not veto:
            kept.append((tail_tid, head_tid))
    cap.release()
    return kept


def find_merges(per_frame, sc, max_gap_s=MAX_GAP_S, video=None, frame_a=0):
    """(segments, accepted (tail_tid, head_tid) pairs) -- the matching, with
    no bail-out check applied yet. Split out from `stitch` so an audit tool
    can render exactly the pairs the matcher accepted, independent of the
    disjointness safety check.
    """
    segments = build_segments(per_frame)
    tail_ids, head_ids, cost = candidate_matrix(segments, sc, max_gap_s)
    pairs = solve_matching(tail_ids, head_ids, cost)
    pairs = _veto_referee_swap(segments, pairs, video, frame_a)
    return segments, pairs


def stitch(per_frame, sc, max_gap_s=MAX_GAP_S, video=None, frame_a=0):
    """{original_tid: canonical_tid} for every track id seen in `per_frame`.

    A merge candidate must pass a tight geometric gate (Section "Gating" in
    the plan this implements): the tail segment's extrapolated exit position
    must land within a resolution-scaled tolerance of the head segment's
    start, well under `evaluate.JUMP_PX` (the threshold the rest of the
    codebase uses to mean "a different player"), and the two segments' box
    heights must be within a plausible scale ratio of each other. Conflicts
    among multiple plausible pairings are resolved by a single min-cost
    assignment (Hungarian) over the whole shot rather than greedily, so one
    locally-good pair can't block a better global pairing near a pile.

    Every accepted merge group is asserted to be a time-ordered, pairwise
    disjoint chain of segments -- guaranteed by construction (each segment is
    used as a tail at most once and a head at most once), but checked
    explicitly: a bad merge is worse than a churned id, so if the assertion
    ever fails for a shot, that shot's stitching is discarded (identity
    mapping) rather than risk a corrupted trajectory.
    """
    segments, pairs = find_merges(per_frame, sc, max_gap_s, video=video, frame_a=frame_a)

    uf = _UnionFind(segments.keys())
    for a, b in pairs:
        uf.union(a, b)

    groups = {}
    for tid in segments:
        groups.setdefault(uf.find(tid), []).append(tid)

    for members in groups.values():
        if len(members) < 2:
            continue
        ordered = sorted(members, key=lambda tid: segments[tid].t0)
        for prev, nxt in zip(ordered, ordered[1:]):
            if segments[prev].t1 >= segments[nxt].t0:
                return {tid: tid for tid in segments}   # bail out: identity mapping

    return {tid: min(members) for members in groups.values() for tid in members}


def apply_map(per_frame, labels, mapping):
    """Rewrite `per_frame`'s track-id keys and `labels`' track-id values."""
    new_per_frame = [
        {mapping.get(tid, tid): box for tid, box in boxes.items()}
        for boxes in per_frame
    ]
    new_labels = [None if tid is None else mapping.get(tid, tid) for tid in labels]
    return new_per_frame, new_labels
