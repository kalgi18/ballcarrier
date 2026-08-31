"""Cluster tracked players into two teams by jersey colour, and cache it.

One decode pass per shot, sampling every `team.SAMPLE_STRIDE` frames -- the
same shape as scripts/ball_evidence.py, and for the same reason: the per-crop
work (an HSV threshold and a median) is trivial next to the video decode, so
there is nothing to gain from being cleverer about which frames to read.

Writes team.pkl: {shot: {track_id: 0 or 1}}.

    python scripts/team_detect.py --cache data/interim/arcade/clip1
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import dataset, team  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", nargs="+", required=True)
    ap.add_argument("--video", default=None)
    args = ap.parse_args()

    for cache in args.cache:
        cache = Path(cache)
        shots = dataset.load(cache)
        idx = json.loads((cache / "index.json").read_text())

        video = Path(args.video) if args.video else None
        if video is None or not video.is_file():
            video = dataset.resolve_video({"video": idx.get("video")}, cache)
        if not Path(video).is_file():
            print(f"{cache.name}: video not found ({video})")
            continue

        out, t0 = {}, time.time()
        for sh in shots:
            k = sh["meta"]["shot"]
            samples = team.track_colours(video, sh["d"]["per_frame"],
                                          sh["d"]["frame_a"])
            labels = team.assign_teams(samples)
            out[k] = labels
            sizes = {c: sum(1 for v in labels.values() if v == c)
                     for c in set(labels.values())}
            print(f"{cache.name} shot{k:02d}: {len(labels)} tracks classified, "
                  f"team sizes {sizes}")

        with open(cache / "team.pkl", "wb") as fh:
            pickle.dump(out, fh)
        print(f"  wrote {cache / 'team.pkl'}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
