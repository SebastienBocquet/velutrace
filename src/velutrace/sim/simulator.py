"""The simulator: world + renderer + commands, advanced one frame at a time.

Typical use::

    sim = Simulator(load_scenario("scenarios/default.yaml"))
    while (frame := sim.step()) is not None:
        t, image, baitcam_events = frame

Commands (see :mod:`velutrace.sim.commands`) can be sent at any time with
:meth:`Simulator.command`, from the scenario timeline, a console or a GUI.
"""

from __future__ import annotations

import queue

import numpy as np

from velutrace.station.camera import FisheyeCamera

from .commands import apply_command
from .render import SkyRenderer
from .scenario import Scenario
from .world import World


class Simulator:
    """Produces camera frames and bait-camera events for a scenario."""

    def __init__(self, scenario: Scenario):
        self.sc = scenario
        self.rng = np.random.default_rng(scenario.seed)
        cam = scenario.camera
        self.camera = FisheyeCamera(cam.width, cam.height, cam.fov_deg, cam.yaw_deg,
                                    cam.tilt_deg, cam.tilt_azimuth_deg)
        self.world = World(scenario, self.rng)
        self.renderer = SkyRenderer(scenario, self.camera, self.rng)
        self.wind_speed = scenario.wind.speed
        self.dt = 1.0 / cam.fps
        self.frame_index = 0
        self.t = 0.0
        self.duration = scenario.duration_s
        self.paused = False
        self.stopped = False
        self.truth_frames: list[list[tuple]] = []   # per frame: (agent_id, kind, u, v)
        self._commands: queue.Queue[str] = queue.Queue()
        self._timeline = sorted(scenario.events, key=lambda e: e["t"])
        self.messages: list[str] = []

    # ------------------------------------------------------------------ commands

    def command(self, text: str) -> None:
        """Queue a command; it is applied before the next frame (thread-safe)."""
        self._commands.put(text)

    def _apply_pending(self) -> None:
        while self._timeline and self._timeline[0]["t"] <= self.t:
            self._commands.put(self._timeline.pop(0)["cmd"])
        while not self._commands.empty():
            text = self._commands.get()
            reply = apply_command(self, text)
            self.messages.append(f"[{self.t:7.2f} s] {text} -> {reply}")

    # ------------------------------------------------------------------ stepping

    def step(self):
        """Advance one frame. Returns (t, frame, baitcam_events) or None at the end."""
        self._apply_pending()
        if self.stopped or self.t >= self.duration:
            return None
        if self.paused:
            return self.t, self.last_frame, []
        events = self.world.advance(self.t)
        objects = self.world.objects_at(self.t)
        frame = self.renderer.render(self.t, objects, self.wind_speed)
        self._record_truth(objects)
        self.last_frame = frame
        t = self.t
        self.frame_index += 1
        self.t = self.frame_index * self.dt
        return t, frame, events

    def _record_truth(self, objects) -> None:
        rows = []
        if objects:
            pts = np.array([p for _, p in objects])
            u, v, _, vis = self.camera.world_to_pixel(pts)
            for (flight, _), ui, vi, ok in zip(objects, u, v, vis):
                if ok:
                    rows.append((flight.agent_id, flight.kind, float(ui), float(vi)))
        self.truth_frames.append(rows)


class SimSource:
    """Frame source for the tracker (same interface as a real camera).

    Bait-camera events from the last frame are kept in ``last_events``.
    """

    def __init__(self, simulator: Simulator):
        self.sim = simulator
        self.last_events: list[dict] = []

    def read(self):
        out = self.sim.step()
        if out is None:
            return None
        t, frame, self.last_events = out
        return t, frame
