"""Team assignment from jersey colour, so pursuit can be split from blocking.

Team id is only meaningful within one shot: cluster 0 in this shot has nothing
to do with cluster 0 in the next, since it is assigned by whichever side
k-means happens to visit first. It is never fed to a model as a raw label for
that reason. `src/features.py` only asks "is this other player on the same
team as the candidate, or not" -- a question invariant to which side got the
0 -- and uses that to separate two things `carrier.convergence` currently
lumps together: a defence actually pursuing the ball carrier, and a teammate
running alongside him for an unrelated reason (blocking, trailing the play).
"""

from __future__ import annotations

from collections import defaultdict

import cv2
import numpy as np

TURF_LO = (35, 60, 40)
TURF_HI = (100, 255, 255)
SKIN_LO = (3, 35, 125)
SKIN_HI = (28, 175, 230)

SAMPLE_STRIDE = 5   # frames between colour samples per track
MIN_SAMPLES = 3      # tracks with fewer usable samples are assigned, not fit


def _jersey_hsv(frame, box):
    """Median hue/saturation of one player's torso.

    The torso band -- above the pants, below the helmet -- carries the jersey
    colour with the least contamination. Turf, skin and near-black/near-white
    pixels (numbers, padding, shadow) are masked out first; on a small crop
    a single stray patch of turf otherwise dominates the median.
    """
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    y2t = y1 + 0.55 * max(y2 - y1, 1)
    x1, y1 = max(0, int(x1) + 2), max(0, int(y1) + 2)
    x2, y2t = min(w, int(x2) - 2), min(h, int(y2t))
    crop = frame[y1:y2t, x1:x2]
    if crop.size == 0 or min(crop.shape[:2]) < 4:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    turf = cv2.inRange(hsv, TURF_LO, TURF_HI) > 0
    skin = cv2.inRange(hsv, SKIN_LO, SKIN_HI) > 0
    v = hsv[..., 2]
    keep = (~turf) & (~skin) & (v > 25) & (v < 250)
    if keep.sum() < 6:
        return None
    hue = hsv[..., 0][keep].astype(np.float64)
    sat = hsv[..., 1][keep].astype(np.float64)
    # Hue is circular (red sits at both 0 and 180); average as unit vectors
    # so a red jersey doesn't cancel against itself.
    ang = hue * (2 * np.pi / 180.0)
    mean_ang = np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())
    return float((np.degrees(mean_ang) / 2.0) % 180.0), float(np.median(sat))


def track_colours(video, per_frame, frame_a=0, stride=SAMPLE_STRIDE):
    """Per-track (hue, saturation) samples, one decode pass over the shot."""
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_a))
    samples = defaultdict(list)
    for t, boxes in enumerate(per_frame):
        ok, frame = cap.read()
        if not ok:
            break
        if t % stride != 0:
            continue
        for tid, box in boxes.items():
            hs = _jersey_hsv(frame, box)
            if hs is not None:
                samples[tid].append(hs)
    cap.release()
    return dict(samples)


def _circular_feat(samples):
    hues = np.array([h for h, _ in samples])
    sats = np.array([s for _, s in samples])
    ang = hues * (2 * np.pi / 180.0)
    return np.array([np.cos(ang).mean(), np.sin(ang).mean(), sats.mean() / 255.0])


def assign_teams(samples, k=2, seed=0):
    """Track id -> 0/1, clustering tracks by median jersey colour.

    Represented as a point on the unit circle (cos, sin of 2*hue) plus mean
    saturation, so ordinary k-means -- which assumes Euclidean distance -- does
    not fracture one team across the hue wrap-around the way clustering on the
    raw degree would.
    """
    tids = [tid for tid, s in samples.items() if len(s) >= MIN_SAMPLES]
    if len(tids) < 2:
        return {tid: 0 for tid in samples}

    from sklearn.cluster import KMeans

    X = np.array([_circular_feat(samples[tid]) for tid in tids])
    labels = KMeans(n_clusters=min(k, len(tids)), n_init=8,
                     random_state=seed).fit_predict(X)
    out = {tid: int(lab) for tid, lab in zip(tids, labels)}

    # Tracks too short to cluster reliably still need a team, or every
    # downstream split silently drops them: assign to the nearest centroid.
    if len(tids) < len(samples):
        centres = np.array([X[labels == c].mean(axis=0) for c in np.unique(labels)])
        for tid, s in samples.items():
            if tid in out or not s:
                continue
            f = _circular_feat(s)
            out[tid] = int(np.argmin(np.linalg.norm(centres - f, axis=1)))
    return out


def load_or_detect(shot, cache_dir, video):
    """Attach shot['team'] from cache/team.pkl, computing it if needed."""
    import pickle
    from pathlib import Path

    cache_dir = Path(cache_dir)
    pkl = cache_dir / "team.pkl"
    k = shot["meta"]["shot"]
    if pkl.exists():
        with open(pkl, "rb") as fh:
            all_teams = pickle.load(fh)
        shot["team"] = all_teams.get(k, {})
        return shot["team"]

    video = Path(video)
    if not video.is_file():
        shot["team"] = {}
        return shot["team"]
    samples = track_colours(video, shot["d"]["per_frame"], shot["d"]["frame_a"])
    shot["team"] = assign_teams(samples)
    return shot["team"]
