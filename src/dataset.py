"""Loading harvested caches, with each clip's own scale attached.

There is more than one source now: 1280x720 at 60fps from the Xbox Live Arcade
re-release, and 1356x1016 at 30fps from the 1997 arcade original. Every
threshold in this project was read off the first of those, so a loader that
hands back raw arrays invites each caller to re-derive the conversion and get
it slightly differently. `load` attaches the factors to the shot instead.

A "shot" from a six-second clip with no camera cut is the whole clip. That is
the correct unit either way: it is the span over which track identities mean
anything.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np

from . import evaluate as ev, tracking

# Ablation switch for the camera-motion correction, so "does it help?" is a
# measurement rather than a belief. Set by scripts via set_camera().
NO_CAMERA = False


def set_camera(enabled):
    global NO_CAMERA
    NO_CAMERA = not enabled


# Ablation switch for track re-identification (src/reid.py), same rationale
# as NO_CAMERA. On by default: unlike camera/ball/team, it needs no video
# decode and no cache file, so there is no reason not to run it.
NO_REID = False


def set_reid(enabled):
    global NO_REID
    NO_REID = not enabled


def load(cache, source=None):
    """Read one harvested cache into a list of shot dicts."""
    cache = Path(cache)
    idx = json.loads((cache / "index.json").read_text())
    green = np.load(cache / "frame_stats.npz")["green"]

    fps = idx["fps"]
    h = idx.get("height", 720)
    w = idx.get("width", 1280)
    sc = ev.scales(h, fps)

    # Camera motion is optional and additive: a cache harvested before
    # scripts/estimate_camera.py existed loads and behaves exactly as before.
    balls = {}
    ball_pkl = cache / "ball_evidence.pkl"
    if ball_pkl.exists():
        with open(ball_pkl, "rb") as fh:
            balls = pickle.load(fh)

    cams = {}
    cam_pkl = cache / "camera.pkl"
    if cam_pkl.exists():
        with open(cam_pkl, "rb") as fh:
            cams = pickle.load(fh)

    teams = {}
    team_pkl = cache / "team.pkl"
    if team_pkl.exists():
        with open(team_pkl, "rb") as fh:
            teams = pickle.load(fh)

    video_path = resolve_video({"video": idx.get("video")}, cache) if not NO_REID else None

    shots = []
    for meta in idx["shots"]:
        with open(cache / f"shot{meta['shot']:02d}.pkl", "rb") as fh:
            d = pickle.load(fh)

        # Stitch ByteTrack id fragments back into one id per physical player
        # before anything downstream keys off track id -- trajectories,
        # labels, team/ball colour sampling all read `per_frame`/`labels`
        # through this point onward. The geometric matching needs no video
        # decode (pure geometry over already-loaded boxes), so unlike
        # camera/ball/team it is computed inline rather than cached; the
        # referee-swap veto inside it does a handful of targeted seeks on
        # `video_path` if that file happens to be resolvable, and is a no-op
        # (not an error) if it isn't.
        if not NO_REID:
            from . import reid
            mapping = reid.stitch(d["per_frame"], sc,
                                  video=video_path, frame_a=d["frame_a"])
            d["per_frame"], d["labels"] = reid.apply_map(
                d["per_frame"], d["labels"], mapping)

        n = len(d["per_frame"])
        cam = cams.get(meta["shot"]) if not NO_CAMERA else None
        pos, vel = tracking.build_trajectories(d["per_frame"], fps=fps, cam=cam)

        # The live-play gate is thresholded on mean player speed, so deriving
        # it from the *corrected* velocities would make the set of scored
        # frames depend on whether the correction is switched on -- and the
        # camera ablation would then be comparing two different test sets. It
        # was: 3,787 frames against 3,660. The gate therefore always uses raw
        # screen-space velocity, so the evaluation domain is fixed and only
        # the features under test change.
        _, vel_raw = tracking.build_trajectories(d["per_frame"], fps=fps)
        mask = ev.live_mask(green, vel_raw, n, d["frame_a"],
                            scale=sc["speed"], frames_scale=sc["frames"])
        shots.append({
            "key": f"{source or cache.name}:{meta['shot']:02d}",
            "source": source or cache.name,
            "meta": meta, "d": d, "pos": pos, "vel": vel, "mask": mask,
            "n": n, "fps": fps, "w": w, "h": h, "sc": sc, "cam": cam,
            "ball_ev": balls.get(meta["shot"], {}),
            "team": teams.get(meta["shot"], {}),
            "video": idx.get("video"),
            "cache": str(cache),
        })
    return shots


def load_many(specs):
    """specs: {source_name: cache_path}. Returns one flat list of shots."""
    out = []
    for name, path in specs.items():
        out.extend(load(path, source=name))
    return out


def labelled_live(shot):
    return sum(1 for t in range(shot["n"])
               if shot["mask"][t] and shot["d"]["labels"][t] is not None)


MIN_CANDIDATES = 3


def scored_mask(shot):
    """The frames every number in this project is computed over.

    Live play, a harvested label, and at least `MIN_CANDIDATES` players to
    choose between. The last condition exists because "pick the carrier from
    two tracked players" is a different and much easier question than the one
    being asked, and including those frames flatters a method without telling
    anyone anything -- but it has to be applied to the baselines and to the
    model alike, or their accuracies are quoted over different footage and are
    not comparable. They were not, at first: the baseline table covered 483
    arcade frames at chance 0.32 while the model table covered 328 at chance
    0.16, and the two were being read side by side.
    """
    out = np.zeros(shot["n"], bool)
    for t in range(shot["n"]):
        if not shot["mask"][t] or shot["d"]["labels"][t] is None:
            continue
        out[t] = len(candidates(shot, t)) >= MIN_CANDIDATES
    return out


def candidates(shot, t):
    """The tracks a method may choose between on frame `t`.

    Every predictor, the feature builder and the chance rate must agree on
    this set, or the headline lift is wrong. They did not agree at first: the
    chance rate counted every detection box while the predictors ranked only
    tracks that survived the minimum-length filter, which on the arcade clips
    meant dividing by roughly twice as many candidates as anything was
    actually choosing among.
    """
    pos, vel = shot["pos"], shot["vel"]
    boxes = shot["d"]["per_frame"][t]
    return [tid for tid in pos
            if t in pos[tid] and t in vel.get(tid, {}) and tid in boxes]


def resolve_video(shot, cache=None):
    p = Path(shot.get("video") or "")
    if p.is_file():
        return p
    root = Path(__file__).resolve().parents[1]
    for cand in (root / p, Path(cache) / p.name if cache and p.name else None):
        if cand is not None and cand.is_file():
            return cand
    return p


def ensure_ball(shot, cache):
    """Detect the ball for this shot and store it on the shot and in the cache."""
    from . import ball
    video = resolve_video(shot, cache)
    return ball.load_or_detect(shot, cache, video)


def ensure_team(shot, cache):
    """Cluster this shot's tracks into teams and store on the shot and cache."""
    from . import team
    video = resolve_video(shot, cache)
    return team.load_or_detect(shot, cache, video)
