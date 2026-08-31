"""Render a video with every tracked player's box drawn in its team's colour.

Reads team.pkl (written by scripts/team_detect.py); does not touch the model
or the carrier question at all -- this is a visual check of the team
classifier by itself, the same role scripts/audit_sample.py plays for labels.

    python scripts/render_teams.py --cache data/interim/arcade/clip1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import dataset, render  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", nargs="+", required=True)
    ap.add_argument("--video", default=None)
    ap.add_argument("--out", default=None,
                    help="output mp4 (single --cache only). Default: "
                         "<cache>/team_overlay.mp4")
    args = ap.parse_args()

    for cache in args.cache:
        cache = Path(cache)
        shots = dataset.load(cache)
        video = Path(args.video) if args.video else None
        if video is None or not video.is_file():
            video = dataset.resolve_video(shots[0], cache) if shots else None
        if not video or not Path(video).is_file():
            print(f"{cache.name}: video not found ({video})")
            continue

        for sh in shots:
            k = sh["meta"]["shot"]
            out = Path(args.out) if (args.out and len(args.cache) == 1) else \
                cache / f"team_overlay{'' if len(shots) == 1 else f'_shot{k:02d}'}.mp4"
            render.render_teams(video, sh["d"]["per_frame"], sh["team"],
                                out, sh["fps"], frame_a=sh["d"]["frame_a"])
            n_classified = sum(1 for tid in {t for f in sh["d"]["per_frame"]
                                             for t in f} if tid in sh["team"])
            print(f"{cache.name} shot{k:02d}: wrote {out} "
                  f"({n_classified} tracks classified)")


if __name__ == "__main__":
    main()
