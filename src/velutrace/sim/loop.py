"""Running the station software against the simulator ("simulation in the loop").

The loop feeds every simulated frame to the real tracking code
(:class:`velutrace.station.SkyTracker`), exactly as the station would with its camera.
The simulator's ground truth is used only afterwards, to score the result.

Two ways to run:

* batch: as fast as possible, writes results (and optionally a video);
* live: real time, with a window and a command console.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import os
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from velutrace.station import FisheyeCamera, SkyTracker, find_directions
from velutrace.station.analysis import angle_diff_deg
from velutrace.station.calibrate import yaw_from_sun

from .scenario import Scenario
from .simulator import SimSource, Simulator

COLOURS = {"departure": (60, 200, 60), "arrival": (200, 140, 40), "other": (120, 120, 120)}


class LoopRunner:
    """Simulator + tracker + scoring."""

    def __init__(self, scenario: Scenario):
        self.sc = scenario
        self.sim = Simulator(scenario)
        self.source = SimSource(self.sim)
        cam = scenario.camera
        assumed = FisheyeCamera(cam.width, cam.height, cam.fov_deg, scenario.tracker.assumed_yaw_deg)
        self.tracker = SkyTracker(assumed)
        self.tracks = {}            # track_id -> (track, summary)
        self.calibrated_yaw = None
        self.start_utc = dt.datetime.fromisoformat(scenario.site.start_utc)
        self.timing = []

    # ------------------------------------------------------------------ one frame

    def step(self):
        """Process one frame. Returns (t, frame) or None at the end."""
        got = self.source.read()
        if got is None:
            for track, summary, _ in self.tracker.finish():
                self.tracks[track.track_id] = (track, summary)
            return None
        t, frame = got
        if self.sim.paused:
            return t, frame          # time is frozen: nothing new to analyse
        for event in self.source.last_events:
            self.tracker.log.add_baitcam_event(event)
        if self.sc.tracker.calibrate_from_sun and self.calibrated_yaw is None and t >= 0.5:
            yaw = yaw_from_sun(frame, self.tracker.camera, self.sc.site.latitude, self.sc.site.longitude,
                               self.start_utc + dt.timedelta(seconds=t))
            if yaw is not None:
                self.calibrated_yaw = yaw
                self.tracker.set_yaw(yaw)
        start = time.perf_counter()
        for track, summary, _ in self.tracker.process(t, frame):
            self.tracks[track.track_id] = (track, summary)
        self.timing.append(time.perf_counter() - start)
        return t, frame

    # ------------------------------------------------------------------ drawing

    def overlay(self, frame: np.ndarray, t: float, scale: float = 1.0, truth: bool = True) -> np.ndarray:
        """Colour image with tracks, detections, bearings and status text."""
        img = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        cam = self.tracker.camera
        centre = (int(cam.cx), int(cam.cy))

        def ray(bearing, colour, thickness, length_deg=85.0):
            # Point at zenith angle length_deg in the given azimuth, with the tracker's camera model.
            a, z = math.radians(bearing), math.radians(length_deg)
            d = np.array([[math.sin(z) * math.sin(a), math.sin(z) * math.cos(a), math.cos(z)]])
            u, v, _, _ = cam.world_to_pixel(d)
            cv2.line(img, centre, (int(u[0]), int(v[0])), colour, thickness, cv2.LINE_AA)

        if truth:
            for nest in self.sim.world.nests:
                ray(nest.bearing_deg, (0, 0, 255), 1)
        hornets = [d.bearing_deg for d in self.tracker.log.departures if d.species == "asian_hornet"]
        for b in hornets[-30:]:
            ray(b, (60, 200, 60), 1, 60.0)
        for direction in find_directions(hornets):
            ray(direction.bearing_deg, (0, 230, 255), 3)
        for track in self.tracker.tracker.active:
            if len(track) >= 2:
                pts = np.array([track.us, track.vs], np.int32).T
                cv2.polylines(img, [pts], False, (255, 200, 0), 1, cv2.LINE_AA)
        for det in self.tracker.last_detections:
            cv2.circle(img, (int(det.u), int(det.v)), 8, (0, 160, 255), 1, cv2.LINE_AA)
        if scale != 1.0:
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        lines = [f"t = {t:6.1f} s   hornet departures: {len(hornets)}"]
        for direction in find_directions(hornets)[:3]:
            lines.append(f"direction {direction.bearing_deg:5.1f} +/- {direction.uncertainty_deg:4.1f} deg "
                         f"({direction.count})")
        if self.calibrated_yaw is not None:
            lines.append(f"yaw from sun: {self.calibrated_yaw:.1f} deg")
        for i, text in enumerate(lines):
            cv2.putText(img, text, (10, 22 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        return img

    # ------------------------------------------------------------------ scoring

    def _agent_of(self, track) -> int | None:
        """Which simulated agent produced this track (majority of nearby true positions)."""
        votes = Counter()
        for t, u, v in zip(track.times, track.us, track.vs):
            index = int(round(t / self.sim.dt))
            if index >= len(self.sim.truth_frames):
                continue
            best, best_d = None, 6.0
            for agent, _kind, tu, tv in self.sim.truth_frames[index]:
                d = math.hypot(tu - u, tv - v)
                if d < best_d:
                    best, best_d = agent, d
            if best is not None:
                votes[best] += 1
        return votes.most_common(1)[0][0] if votes else None

    def score(self) -> dict:
        """Compare the tracker's departures with the simulator's ground truth."""
        # Departures that started in the last seconds of the run had no time to be seen whole.
        truth = [e for e in self.sim.world.truth if e["t"] < self.sim.t - 8.0]
        by_agent = {}
        for e in self.sim.world.truth:
            by_agent.setdefault(e["agent"], []).append(e)

        matched, false_departures, ranges = [], 0, []
        seen = set()
        for dep in self.tracker.log.departures:
            agents = [self._agent_of(self.tracks[i][0]) for i in dep.track_ids if i in self.tracks]
            agents = [a for a in agents if a is not None]
            agent = Counter(agents).most_common(1)[0][0] if agents else None
            candidates = [e for e in by_agent.get(agent, []) if e["t"] - 1.0 <= dep.t_start <= e["t"] + 30.0]
            if not candidates:
                false_departures += 1
                continue
            truth_dep = max(candidates, key=lambda e: e["t"])
            key = (truth_dep["agent"], truth_dep["t"])
            if key in seen:
                continue
            seen.add(key)
            flight = truth_dep.get("flight")
            if flight is not None:
                track = self.tracks[dep.track_ids[-1]][0]
                p = flight.position_at(min(track.times[-1], flight.t_end))
                if p is not None:
                    ranges.append(float(np.linalg.norm(p)))
            matched.append({
                "t": truth_dep["t"], "kind": truth_dep["kind"], "species_reported": dep.species,
                "estimated": dep.bearing_deg, "ground_bearing": truth_dep["ground_bearing"],
                "nest_bearing": truth_dep["nest_bearing"],
                "error_vs_track": angle_diff_deg(dep.bearing_deg, truth_dep["ground_bearing"]),
                "error_vs_nest": angle_diff_deg(dep.bearing_deg, truth_dep["nest_bearing"]),
            })

        hornet_truth = [e for e in truth if e["kind"] == "hornet"]
        cutoff = self.sim.t - 8.0
        hornet_found = [m for m in matched if m["kind"] == "hornet" and m["t"] < cutoff]
        errors = np.array([abs(m["error_vs_track"]) for m in hornet_found]) if hornet_found else np.array([])
        reported_hornets = [d.bearing_deg for d in self.tracker.log.departures if d.species == "asian_hornet"]
        all_bearings = [d.bearing_deg for d in self.tracker.log.departures]

        def compare(directions):
            rows = []
            for d in directions:
                nest = min(self.sim.world.nests, key=lambda n: abs(angle_diff_deg(d.bearing_deg, n.bearing_deg)))
                rows.append({"bearing": d.bearing_deg, "uncertainty": d.uncertainty_deg, "count": d.count,
                             "spread": d.spread_deg, "closest_nest": nest.bearing_deg,
                             "error": angle_diff_deg(d.bearing_deg, nest.bearing_deg)})
            return rows

        true_yaw = self.sim.camera.yaw_deg
        return {
            "duration_s": self.sim.t,
            "frames": self.sim.frame_index,
            "tracker_ms_per_frame": 1000 * float(np.mean(self.timing)) if self.timing else None,
            "true_yaw": true_yaw,
            "calibrated_yaw": self.calibrated_yaw,
            "yaw_error": None if self.calibrated_yaw is None else angle_diff_deg(self.calibrated_yaw, true_yaw),
            "hornet_departures_true": len(hornet_truth),
            "hornet_departures_found": len(hornet_found),
            "bee_departures_found": sum(1 for m in matched if m["kind"] == "bee"),
            "false_departures": false_departures,
            "single_error_median_deg": float(np.median(errors)) if errors.size else None,
            "single_error_p90_deg": float(np.percentile(errors, 90)) if errors.size else None,
            "detection_range_median_m": float(np.median(ranges)) if ranges else None,
            "directions_hornets": compare(find_directions(reported_hornets)),
            "directions_all": compare(find_directions(all_bearings)),
            "nests": [{"bearing": n.bearing_deg, "distance": n.distance_m, "workers": n.workers}
                      for n in self.sim.world.nests],
            "matched": matched,
        }


# --------------------------------------------------------------------------- outputs


def write_report(result: dict, messages: list[str], path: Path) -> None:
    """Write a short Markdown report of one run."""
    def f(x, fmt="{:.1f}"):
        return "n/a" if x is None else fmt.format(x)

    lines = [
        "# Simulation report", "",
        f"- Duration: {result['duration_s']:.0f} s ({result['frames']} frames)",
        f"- Tracker time per frame: {f(result['tracker_ms_per_frame'])} ms",
        f"- Camera yaw: true {result['true_yaw']:.1f} deg, from the sun {f(result['calibrated_yaw'])} deg "
        f"(error {f(result['yaw_error'])} deg)",
        f"- Hornet departures: {result['hornet_departures_found']} found out of {result['hornet_departures_true']}",
        f"- Bee departures also tracked: {result['bee_departures_found']}; false departures: {result['false_departures']}",
        f"- Single-departure bearing error: median {f(result['single_error_median_deg'])} deg, "
        f"90th percentile {f(result['single_error_p90_deg'])} deg",
        f"- Median distance at which a departing hornet was lost: {f(result['detection_range_median_m'])} m",
        "", "## Directions (departures tagged 'asian_hornet' by the bait camera)", "",
        "| Estimated bearing | 95 % half-width | Departures | Closest true nest | Error |",
        "| --- | --- | --- | --- | --- |",
    ]
    for d in result["directions_hornets"]:
        lines.append(f"| {d['bearing']:.1f} deg | {d['uncertainty']:.1f} deg | {d['count']} | "
                     f"{d['closest_nest']:.0f} deg | {d['error']:+.1f} deg |")
    lines += ["", "## Directions (all departures, without the bait camera)", "",
              "| Estimated bearing | 95 % half-width | Departures |", "| --- | --- | --- |"]
    for d in result["directions_all"]:
        lines.append(f"| {d['bearing']:.1f} deg | {d['uncertainty']:.1f} deg | {d['count']} |")
    if messages:
        lines += ["", "## Commands applied", ""] + [f"- `{m}`" for m in messages]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_batch(scenario: Scenario, out_dir: str | Path, video: bool = False, video_scale: float = 0.5,
              truth_overlay: bool = True, progress: bool = True) -> dict:
    """Run a scenario as fast as possible and write the results to ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    runner = LoopRunner(scenario)
    writer = None
    last_print = 0.0
    while True:
        got = runner.step()
        if got is None:
            break
        t, frame = got
        if video:
            img = runner.overlay(frame, t, video_scale, truth_overlay)
            if writer is None:
                writer = cv2.VideoWriter(str(out / "run.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                         scenario.camera.fps, (img.shape[1], img.shape[0]))
            writer.write(img)
        if progress and t - last_print >= 10.0:
            last_print = t
            print(f"  t = {t:5.0f} s, departures so far: {len(runner.tracker.log.departures)}", file=sys.stderr)
    if writer is not None:
        writer.release()
    result = runner.score()
    with open(out / "events.jsonl", "w", encoding="utf-8") as fh:
        for dep in runner.tracker.log.departures:
            fh.write(json.dumps({"type": "departure", "t_start": round(dep.t_start, 3), "t_end": round(dep.t_end, 3),
                                 "bearing_deg": round(dep.bearing_deg, 2), "spread_deg": round(dep.spread_deg, 2),
                                 "species": dep.species, "n_points": dep.n_points}) + "\n")
    summary = {k: v for k, v in result.items() if k != "matched"}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "matched.json").write_text(json.dumps(result["matched"], indent=2), encoding="utf-8")
    write_report(result, runner.sim.messages, out / "report.md")
    return result


def run_live(scenario: Scenario, scale: float = 0.6, realtime: bool = True) -> dict:
    """Run with a window and a console. Type commands in the terminal (``help`` for the list).

    Keys in the window: space = pause/resume, h = hornet, b = bee, n = bird,
    c = more clouds, v = fewer clouds, q = quit.
    """
    runner = LoopRunner(scenario)
    sim = runner.sim
    has_display = sys.platform in ("win32", "darwin") or bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))

    def console():
        print("Type commands ('help' for the list, 'stop' to end):")
        for line in sys.stdin:
            sim.command(line.strip())

    threading.Thread(target=console, daemon=True).start()
    printed = 0
    clouds = scenario.sky.cloud_cover
    keys = {ord("h"): "spawn hornet", ord("b"): "spawn bee", ord("n"): "spawn bird", ord("q"): "stop"}
    wall_start = time.perf_counter()
    while True:
        got = runner.step()
        if got is None:
            break
        t, frame = got
        while printed < len(sim.messages):
            print(sim.messages[printed])
            printed += 1
        if has_display:
            cv2.imshow("hornet simulator", runner.overlay(frame, t, scale))
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                sim.command("resume" if sim.paused else "pause")
            elif key in (ord("c"), ord("v")):
                clouds = min(1.0, max(0.0, clouds + (0.2 if key == ord("c") else -0.2)))
                sim.command(f"clouds {clouds:.1f}")
            elif key in keys:
                sim.command(keys[key])
        if realtime and not sim.paused:
            delay = wall_start + t - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
        if sim.paused:
            time.sleep(0.03)
            wall_start = time.perf_counter() - t
    if has_display:
        cv2.destroyAllWindows()
    result = runner.score()
    print(json.dumps({k: v for k, v in result.items() if k != "matched"}, indent=2))
    return result
