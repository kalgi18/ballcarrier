"""Render before/after pairs for every merge src/reid.py accepts.

No ground-truth track-identity label exists anywhere in this project -- only
per-frame carrier labels -- so a reduced churn number cannot by itself tell a
correct stitch from a wrong one that merged two different players who
happened to be near each other. Looking is the only check. Mirrors
scripts/audit_changes.py: each row is one accepted merge, the tail segment's
last frame and the head segment's first frame, side by side, at native
resolution.

    python scripts/audit_reid.py --video v.mp4 --cache data/interim/arcade/clip1
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import evaluate as ev, reid  # noqa: E402

W, H = 420, 420
ROWS = 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", default=None,
                    help="default: <cache>/audit_reid")
    args = ap.parse_args()

    cache = Path(args.cache)
    idx = json.loads((cache / "index.json").read_text())
    fps, h = idx["fps"], idx.get("height", 720)
    sc = ev.scales(h, fps)
    out = Path(args.out) if args.out else cache / "audit_reid"
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(args.video))

    def draw(frame_a, t, box, tag):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_a + t)
        ok, frame = cap.read()
        if not ok:
            return np.zeros((H, W, 3), np.uint8)
        x1, y1, x2, y2 = [int(v) for v in box]
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        fh, fw = frame.shape[:2]
        ox = int(np.clip(cx - W / 2, 0, fw - W))
        oy = int(np.clip(cy - H / 2, 0, fh - H))
        tile = frame[oy:oy + H, ox:ox + W].copy()
        cv2.putText(tile, tag, (8, 24), 0, 0.55, (0, 255, 255), 2)
        return tile

    rows, page, n_merges = [], 0, 0
    for meta in idx["shots"]:
        with open(cache / f"shot{meta['shot']:02d}.pkl", "rb") as fh:
            d = pickle.load(fh)
        segments, pairs = reid.find_merges(d["per_frame"], sc,
                                           video=args.video, frame_a=d["frame_a"])

        for tail_tid, head_tid in pairs:
            n_merges += 1
            a, b = segments[tail_tid], segments[head_tid]
            gap_s = (b.t0 - a.t1 - 1) / fps
            before = draw(d["frame_a"], a.t1, a.frames[a.t1],
                         f"s{meta['shot']} tail #{tail_tid} end "
                         f"{(d['frame_a']+a.t1)/fps:.2f}s")
            after = draw(d["frame_a"], b.t0, b.frames[b.t0],
                        f"head #{head_tid} start "
                        f"{(d['frame_a']+b.t0)/fps:.2f}s  gap {gap_s:.2f}s")
            rows.append(np.hstack([before, after]))
            if len(rows) == ROWS:
                cv2.imwrite(str(out / f"page{page}.png"), np.vstack(rows))
                rows, page = [], page + 1
    cap.release()

    if rows:
        cv2.imwrite(str(out / f"page{page}.png"), np.vstack(rows))
        page += 1
    print(f"{n_merges} accepted merges -> {page} pages in {out}")


if __name__ == "__main__":
    main()
