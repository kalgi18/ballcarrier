"""Per-candidate features for the carrier question, in two separable groups.

The split is the experiment. The project's claim is that possession is
recoverable from *trajectories alone*, so trajectory features are kept strictly
apart from features that describe where the camera has put a player on screen.
Mixed together they would produce one accuracy number that could not be
attributed, and a broadcast camera that follows the ball leaks the answer
through framing -- the "nearest frame centre" baseline already scores well
above chance on nothing else.

Trained separately, the two groups answer two different questions: how much the
motion actually carries, and how much the camera was telling us all along.

Every feature is z-normalised within its frame. The absolute scale of speed or
convergence depends on how far the camera has zoomed, which changes shot to
shot; the ranking among players on one frame does not.
"""

from __future__ import annotations

import numpy as np

from . import carrier

NEAR_R = 150.0     # px at 720p, radius counted as "in the pile"
LOOKBACK = 12      # frames at 60fps (~0.2s) for displacement and acceleration
REF_FPS = 60.0     # LOOKBACK is a duration, so it is rescaled for 30fps clips

WINDOW = 30        # frames at 60fps (~0.5s) for the time-averaged features

TRAJ = ["conv", "speed", "sep", "accel", "disp", "n_near", "d_nearest",
        "closing", "speed_rank", "conv_rank",
        "speed_avg", "conv_avg", "sep_avg", "near_avg"]
POS = ["x_norm", "y_norm", "d_centre", "box_h", "box_area", "y_rank",
       "h_rank"]

# Appearance evidence: does the football appear to be in this player's hands?
# Kept as its own group so its contribution is attributable, exactly as the
# trajectory/position split is.
BALL = ["ball_score", "ball_rank"]

# Team evidence: `carrier.convergence` sums approach velocity from every other
# visible player, which mixes two different things -- a defence actually
# pursuing the carrier, and a teammate running alongside him (a lead blocker,
# a trailing receiver) for reasons that have nothing to do with tackling him.
# Splitting by team should sharpen convergence into what it was meant to
# measure. Kept as its own group, same rationale as BALL: zero when no
# team.pkl exists for the shot, so it degrades to a no-op rather than an error.
TEAM = ["opp_conv", "team_conv", "opp_near", "team_near", "opp_sep", "opp_closing"]


def _z(vals):
    a = np.asarray(vals, dtype=np.float64)
    return (a - a.mean()) / (a.std() + 1e-6)


def _rank(vals):
    """Fractional rank in [0, 1]; scale-free by construction."""
    a = np.asarray(vals, dtype=np.float64)
    order = a.argsort().argsort().astype(np.float64)
    return order / max(len(a) - 1, 1)


def _history(tid, t, window, pos, vel, present, near_r):
    """Time-averages of the motion cues over the preceding ~half second.

    A single frame cannot distinguish a carrier from a lead blocker: both are
    fast, both are ahead of the pack, and on any given frame they look alike.
    What separates them is that the defence has been converging on one of them
    for the last half second and not on the other. Averaging over a window is
    the cheapest way to give a per-frame classifier access to that, short of a
    sequence model.
    """
    ts = [u for u in range(max(t - window, 0), t + 1)
          if u in pos[tid] and u in vel.get(tid, {})]
    if not ts:
        return 0.0, 0.0, 0.0, 0.0

    sp = np.mean([np.linalg.norm(vel[tid][u]) for u in ts])

    # Convergence and separation are only meaningful against the other players
    # visible at the time, so they are recomputed per sampled frame rather than
    # smoothed after the fact. Sampled, not exhaustive: it is an average.
    step = max(len(ts) // 4, 1)
    sub = ts[::step]
    cv, sepv, nearv = [], [], []
    for u in sub:
        others = [j for j in present
                  if u in pos.get(j, {}) and u in vel.get(j, {})]
        if len(others) < 2:
            continue
        cv.append(convergence_at(tid, u, pos, vel, others))
        pts = np.array([pos[j][u] for j in others])
        sepv.append(float(np.linalg.norm(pos[tid][u] - pts.mean(axis=0))))
        d = np.linalg.norm(pts - pos[tid][u], axis=1)
        nearv.append(float((d[d > 1e-6] < near_r).sum()))
    return (float(sp),
            float(np.mean(cv)) if cv else 0.0,
            float(np.mean(sepv)) if sepv else 0.0,
            float(np.mean(nearv)) if nearv else 0.0)


def convergence_at(tid, t, pos, vel, present):
    return carrier.convergence(tid, t, pos, vel, present)


def _team_row(tid, t, p_i, present, pos, vel, team, near_r):
    """Convergence, crowding and closing speed, split into own-team/opponent.

    `team` is empty on a shot with no team.pkl, and a track missing from it
    (too short to classify) reads as `None` -- either way it falls out of
    both `opp` and `mate`, so the row is all zeros rather than an error.
    """
    own = team.get(tid) if team else None
    if own is None:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    opp = [tj for tj in present if tj != tid and team.get(tj) not in (None, own)]
    mate = [tj for tj in present if tj != tid and team.get(tj) == own]

    def _near(ids):
        if not ids:
            return 0.0
        pts = np.array([pos[j][t] for j in ids])
        return float((np.linalg.norm(pts - p_i, axis=1) < near_r).sum())

    def _sep(ids):
        if not ids:
            return 0.0
        pts = np.array([pos[j][t] for j in ids])
        return float(np.linalg.norm(p_i - pts.mean(axis=0)))

    closing = 0.0
    for tj in opp:
        delta = p_i - pos[tj][t]
        dist = float(np.linalg.norm(delta))
        if dist < 1e-6 or dist > 2 * near_r:
            continue
        closing = max(closing, float(np.dot(vel[tj][t], delta / dist)))

    return (carrier.convergence(tid, t, pos, vel, opp) if opp else 0.0,
            carrier.convergence(tid, t, pos, vel, mate) if mate else 0.0,
            _near(opp), _near(mate), _sep(opp), closing)


def frame_features(t, present, pos, vel, per_frame, w=1280.0, h=720.0,
                   lookback=LOOKBACK, window=WINDOW, team=None):
    """Feature rows for every candidate visible on frame `t`.

    Returns (track_ids, traj_matrix, pos_matrix, team_matrix).
    """
    near_r = NEAR_R * (h / 720.0)
    p = {tid: pos[tid][t] for tid in present}
    v = {tid: vel[tid][t] for tid in present}
    pts = np.array([p[tid] for tid in present])
    centroid = pts.mean(axis=0)

    conv, speed, sep, accel, disp, n_near, d_near, closing = ([] for _ in range(8))
    sp_avg, cv_avg, sep_avg, near_avg = ([] for _ in range(4))
    x_norm, y_norm, d_centre, box_h, box_area = ([] for _ in range(5))
    opp_conv, team_conv, opp_near, team_near, opp_sep, opp_closing = (
        [] for _ in range(6))

    for tid in present:
        conv.append(carrier.convergence(tid, t, pos, vel, present))
        speed.append(float(np.linalg.norm(v[tid])))
        sep.append(float(np.linalg.norm(p[tid] - centroid)))

        t0 = t - lookback
        if t0 in pos[tid]:
            disp.append(float(np.linalg.norm(p[tid] - pos[tid][t0])))
        else:
            disp.append(0.0)
        if t0 in vel.get(tid, {}):
            accel.append(float(np.linalg.norm(v[tid] - vel[tid][t0])))
        else:
            accel.append(0.0)

        d = np.linalg.norm(pts - p[tid], axis=1)
        d = d[d > 1e-6]
        n_near.append(float((d < near_r).sum()))
        d_near.append(float(d.min()) if len(d) else 0.0)

        rate = 0.0
        for tj in present:
            if tj == tid:
                continue
            delta = p[tid] - p[tj]
            dist = float(np.linalg.norm(delta))
            if dist < 1e-6 or dist > 2 * near_r:
                continue
            rate = max(rate, float(np.dot(v[tj], delta / dist)))
        closing.append(rate)

        a, b, c_, d_ = _history(tid, t, window, pos, vel, present, near_r)
        sp_avg.append(a); cv_avg.append(b); sep_avg.append(c_); near_avg.append(d_)

        x1, y1, x2, y2 = per_frame[t][tid]
        x_norm.append(float(((x1 + x2) / 2) / w))
        y_norm.append(float(y2 / h))
        d_centre.append(float(abs((x1 + x2) / 2 - w / 2) / (w / 2)))
        box_h.append(float(y2 - y1))
        box_area.append(float((x2 - x1) * (y2 - y1)))

        a, b, c_, d_, e_, f_ = _team_row(
            tid, t, p[tid], present, pos, vel, team or {}, near_r)
        opp_conv.append(a); team_conv.append(b)
        opp_near.append(c_); team_near.append(d_)
        opp_sep.append(e_); opp_closing.append(f_)

    traj = np.column_stack([
        _z(conv), _z(speed), _z(sep), _z(accel), _z(disp),
        _z(n_near), _z(d_near), _z(closing),
        _rank(speed), _rank(conv),
        _z(sp_avg), _z(cv_avg), _z(sep_avg), _z(near_avg),
    ])
    posm = np.column_stack([
        np.asarray(x_norm), np.asarray(y_norm), np.asarray(d_centre),
        _z(box_h), _z(box_area), _rank(y_norm), _rank(box_h),
    ])
    teamm = np.column_stack([
        _z(opp_conv), _z(team_conv), _z(opp_near), _z(team_near),
        _z(opp_sep), _z(opp_closing),
    ])
    return list(present), traj, posm, teamm


def build_dataset(pos, vel, per_frame, labels, mask, n, shot_id,
                  w=1280.0, h=720.0, fps=REF_FPS, ball=None, team=None):
    """Flatten a shot into candidate rows, keeping frame grouping intact.

    `group` records which frame each row came from, because the prediction is
    an argmax *within a frame*, not an independent decision per row -- the
    evaluation and the training objective both need that structure.
    """
    lookback = max(int(round(LOOKBACK * fps / REF_FPS)), 2)
    window = max(int(round(WINDOW * fps / REF_FPS)), 4)
    X_t, X_p, X_b, X_tm, y, group, tids = [], [], [], [], [], [], []
    for t in range(n):
        if not mask[t] or labels[t] is None:
            continue
        present = [tid for tid in pos
                   if t in pos[tid] and t in vel.get(tid, {})
                   and tid in per_frame[t]]
        if len(present) < 3 or labels[t] not in present:
            continue
        ids, traj, posm, teamm = frame_features(
            t, present, pos, vel, per_frame,
            w=w, h=h, lookback=lookback, window=window, team=team,
        )
        X_t.append(traj)
        X_p.append(posm)
        X_tm.append(teamm)
        row = (ball or {}).get(t, {})
        bs = np.array([float(row.get(i, 0.0)) for i in ids])
        X_b.append(np.column_stack([_z(bs), _rank(bs)]))
        y.append(np.array([1 if i == labels[t] else 0 for i in ids]))
        group.append(np.full(len(ids), t))
        tids.append(np.array(ids))
    if not X_t:
        return (np.zeros((0, len(TRAJ))), np.zeros((0, len(POS))),
                np.zeros(0), np.zeros(0), np.zeros(0),
                np.zeros((0, len(BALL))), np.zeros((0, len(TEAM))))
    return (np.vstack(X_t), np.vstack(X_p), np.concatenate(y),
            np.concatenate(group), np.concatenate(tids), np.vstack(X_b),
            np.vstack(X_tm))
