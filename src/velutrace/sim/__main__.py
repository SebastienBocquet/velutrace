"""Command line: ``python -m velutrace.sim <run|live> scenario.yaml [options]``."""

from __future__ import annotations

import argparse
import sys

from .loop import run_batch, run_live
from .scenario import load_scenario


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="velutrace.sim", description="Hornet departure simulator, with the tracker in the loop.")
    sub = parser.add_subparsers(dest="mode", required=True)

    batch = sub.add_parser("run", help="run as fast as possible and write results")
    batch.add_argument("scenario")
    batch.add_argument("--out", default="out/run")
    batch.add_argument("--video", action="store_true", help="also write run.mp4 with overlays")
    batch.add_argument("--video-scale", type=float, default=0.5)
    batch.add_argument("--no-truth", action="store_true", help="hide the true nest bearings in the video")
    batch.add_argument("--duration", type=float, help="override the scenario duration (s)")
    batch.add_argument("--seed", type=int, help="override the random seed")

    live = sub.add_parser("live", help="real time, with a window and a command console")
    live.add_argument("scenario")
    live.add_argument("--scale", type=float, default=0.6)
    live.add_argument("--fast", action="store_true", help="do not wait for real time")
    live.add_argument("--duration", type=float)

    args = parser.parse_args(argv)
    scenario = load_scenario(args.scenario)
    if args.duration:
        scenario.duration_s = args.duration
    if args.mode == "run":
        if args.seed is not None:
            scenario.seed = args.seed
        run_batch(scenario, args.out, args.video, args.video_scale, not args.no_truth)
        print(open(f"{args.out}/report.md", encoding="utf-8").read())
    else:
        run_live(scenario, args.scale, not args.fast)
    return 0


if __name__ == "__main__":
    sys.exit(main())
