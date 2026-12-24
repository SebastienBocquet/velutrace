"""Compare station layouts (camera and bait heights) with normal and low departures.

Usage::

    python examples/compare_layouts.py [--duration 180] [--jobs 2] [--out out/layouts]

Prints a Markdown table and writes it to ``<out>/layouts.md``.
"""

from __future__ import annotations

import argparse
import itertools
import json
from multiprocessing import Pool
from pathlib import Path

from velutrace.sim import LoopRunner, scenario_from_dict

# Every layout uses the same bait unit (25 x 25 x 30 cm box on a 3 cm post) and only
# changes heights and offsets. Values not given here are the StationConfig defaults.
LAYOUTS = {
    "camera above the unit": {"camera_height_m": 0.90, "bait_height_m": 0.50, "bait_offset_m": 0.25},
    "camera beside, 10 cm below the unit": {"camera_height_m": 0.40, "bait_height_m": 0.50, "bait_offset_m": 0.30},
    "unit raised to 1.5 m, camera on the ground": {},
}

DEPARTURES = {
    "normal (climb 15-40 deg)": {},
    "low (climb 0-5 deg, no rise)": {"climb_deg": [0.0, 5.0], "orientation_rise_m": [0.0, 0.1]},
}


def base_scenario(duration: float) -> dict:
    return {
        "duration_s": duration,
        "seed": 11,
        "camera": {"yaw_deg": 20.0},
        "nests": [
            {"bearing_deg": 60.0, "distance_m": 150.0, "workers": 10},
            {"bearing_deg": 250.0, "distance_m": 300.0, "workers": 10},
        ],
        "bees": {"rate_per_min": 0.0},
        "birds": {"rate_per_min": 0.3},
    }


def run_one(args):
    layout, departures, duration = args
    data = base_scenario(duration)
    data["station"] = LAYOUTS[layout]
    data["hornet"] = DEPARTURES[departures]
    runner = LoopRunner(scenario_from_dict(data))
    while runner.step() is not None:
        pass
    result = runner.score()
    result.pop("matched")
    return layout, departures, result


def fmt(x, pattern="{:.1f}"):
    return "n/a" if x is None else pattern.format(x)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--duration", type=float, default=180.0)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--out", default="out/layouts")
    args = parser.parse_args()

    jobs = [(lay, dep, args.duration) for lay, dep in itertools.product(LAYOUTS, DEPARTURES)]
    with Pool(args.jobs) as pool:
        results = pool.map(run_one, jobs)

    lines = [
        "| Layout | Departures | Found | Median error | 90 % error | Directions found (true: 60, 250) | Range |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for layout, departures, r in results:
        dirs = ", ".join(f"{d['bearing']:.0f} ({d['count']})" for d in r["directions_hornets"]) or "none"
        lines.append(
            f"| {layout} | {departures} | {r['hornet_departures_found']}/{r['hornet_departures_true']} | "
            f"{fmt(r['single_error_median_deg'])} deg | {fmt(r['single_error_p90_deg'])} deg | {dirs} | "
            f"{fmt(r['detection_range_median_m'])} m |"
        )
    table = "\n".join(lines)
    print(table)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "layouts.md").write_text(table + "\n", encoding="utf-8")
    (out / "layouts.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
