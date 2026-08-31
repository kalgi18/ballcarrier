"""Overlay rendering.

Carrier errors are obvious to a football-literate viewer within seconds and
nearly invisible in an accuracy table, so the overlay is a first-class output
rather than a debugging convenience.
"""

from __future__ import annotations

import cv2
import numpy as np

C_OTHER = (150, 140, 130)
C_CARRIER = (26, 118, 184)
C_TEXT = (245, 246, 244)
C_PANEL = (34, 40, 36)

C_TEAM = {0: (60, 170, 250), 1: (210, 90, 60)}   # BGR: amber vs slate blue
C_UNKNOWN = (120, 120, 120)                       # too short a track to classify


def _panel(canvas, x, y, w, h, alpha=0.78):
    roi = canvas[y:y + h, x:x + w]
    if roi.size:
        roi[:] = (roi * (1 - alpha) + np.array(C_PANEL) * alpha).astype(np.uint8)


def render_teams(video, per_frame, team, out_path, fps, frame_a=0):
    """Draw every tracked player's box in its team's colour.

    `team` is a track id -> 0/1 map for one shot (see src/team.py). A track
    absent from it -- too short-lived to sample enough jersey colour -- is
    drawn in a third, neutral colour rather than guessed into a team, so the
    video shows what the classifier actually knows rather than papering over
    it.
    """
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_a))
    ok, frame = cap.read()
    if not ok:
        cap.release()
        return
    h, w = frame.shape[:2]
    s = h / 720.0
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (w, h))

    t = 0
    while ok:
        canvas = frame.copy()
        boxes = per_frame[t] if t < len(per_frame) else {}
        for tid, (x1, y1, x2, y2) in boxes.items():
            p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
            tm = team.get(tid)
            col = C_TEAM.get(tm, C_UNKNOWN)
            cv2.rectangle(canvas, p1, p2, col, max(int(2 * s), 2))
            cv2.putText(canvas, f"#{tid}", (p1[0], max(p1[1] - 4, 12)),
                        cv2.FONT_HERSHEY_DUPLEX, 0.45 * s, col, 1, cv2.LINE_AA)

        pw, ph = int(230 * s), int(70 * s)
        _panel(canvas, int(10 * s), int(10 * s), pw, ph)
        cv2.putText(canvas, "team (jersey colour)", (int(20 * s), int(32 * s)),
                    cv2.FONT_HERSHEY_DUPLEX, 0.45 * s, C_TEXT, 1, cv2.LINE_AA)
        cv2.rectangle(canvas, (int(20 * s), int(42 * s)),
                      (int(36 * s), int(54 * s)), C_TEAM[0], -1)
        cv2.putText(canvas, "team A", (int(42 * s), int(53 * s)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42 * s, C_TEXT, 1, cv2.LINE_AA)
        cv2.rectangle(canvas, (int(120 * s), int(42 * s)),
                      (int(136 * s), int(54 * s)), C_TEAM[1], -1)
        cv2.putText(canvas, "team B", (int(142 * s), int(53 * s)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42 * s, C_TEXT, 1, cv2.LINE_AA)

        writer.write(canvas)
        t += 1
        ok, frame = cap.read()

    cap.release()
    writer.release()


def render(frames, per_frame, path, scores, out_path, fps):
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    for t, frame in enumerate(frames):
        canvas = frame.copy()
        carrier = path[t] if t < len(path) else None

        for tid, (x1, y1, x2, y2) in per_frame[t].items():
            p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
            if tid == carrier:
                cv2.rectangle(canvas, p1, p2, C_CARRIER, 3)
                label = f"CARRIER #{tid}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 0.5, 1)
                cv2.rectangle(canvas, (p1[0], p1[1] - th - 8),
                              (p1[0] + tw + 8, p1[1]), C_CARRIER, -1)
                cv2.putText(canvas, label, (p1[0] + 4, p1[1] - 5),
                            cv2.FONT_HERSHEY_DUPLEX, 0.5, C_TEXT, 1, cv2.LINE_AA)
            else:
                cv2.rectangle(canvas, p1, p2, C_OTHER, 1)

        panel = canvas[8:96, 8:250]
        panel[:] = (panel * 0.25 + np.array(C_PANEL) * 0.75).astype(np.uint8)
        cv2.putText(canvas, "carrier score (trajectory only)", (16, 26),
                    cv2.FONT_HERSHEY_DUPLEX, 0.4, C_TEXT, 1, cv2.LINE_AA)

        top = sorted(scores[t].items(), key=lambda kv: -kv[1])[:3] if t < len(scores) else []
        if not top:
            cv2.putText(canvas, "pre-snap - carrier undefined", (16, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, C_OTHER, 1, cv2.LINE_AA)
        for i, (tid, s) in enumerate(top):
            col = C_CARRIER if tid == carrier else C_OTHER
            cv2.putText(canvas, f"#{tid:<4} {s:+.2f}", (16, 48 + i * 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)

        writer.write(canvas)
    writer.release()
