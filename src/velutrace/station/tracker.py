"""Linking detections from frame to frame into tracks.

Each track predicts where its object will be in the next frame (constant
velocity) and takes the nearest detection inside a search radius. This simple
method works because the sky is mostly empty: there are rarely more than a
few objects at once.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .detector import Detection


@dataclass
class TrackerConfig:
    """Tuning values for :class:`Tracker`."""

    gate_px: float = 30.0          # base search radius around the prediction
    gate_speed_factor: float = 0.6  # search radius grows with the object's speed (px per frame)
    max_missed: int = 8            # frames without a detection before a track ends
    alpha: float = 0.7             # position correction weight
    beta: float = 0.3              # velocity correction weight


@dataclass
class Track:
    """A sequence of detections that belong to one moving object."""

    track_id: int
    times: list[float] = field(default_factory=list)
    us: list[float] = field(default_factory=list)
    vs: list[float] = field(default_factory=list)
    contrasts: list[float] = field(default_factory=list)
    pos: np.ndarray = field(default_factory=lambda: np.zeros(2))
    vel: np.ndarray = field(default_factory=lambda: np.zeros(2))  # pixels per frame
    missed: int = 0

    def add(self, t: float, det: Detection) -> None:
        self.times.append(t)
        self.us.append(det.u)
        self.vs.append(det.v)
        self.contrasts.append(det.contrast)

    def __len__(self) -> int:
        return len(self.times)


class Tracker:
    """Builds tracks from per-frame detections."""

    def __init__(self, config: TrackerConfig | None = None):
        self.cfg = config or TrackerConfig()
        self.active: list[Track] = []
        self._next_id = 1

    def update(self, t: float, detections: list[Detection]) -> list[Track]:
        """Add one frame of detections. Returns the tracks that ended at this frame."""
        unused = list(range(len(detections)))
        points = np.array([[d.u, d.v] for d in detections]) if detections else np.zeros((0, 2))

        # Greedy association, fastest-moving tracks first (they are the hardest to keep).
        for track in sorted(self.active, key=lambda tr: -float(np.hypot(*tr.vel))):
            predicted = track.pos + track.vel
            if not unused:
                track.missed += 1
                track.pos = predicted
                continue
            candidates = points[unused]
            dist = np.hypot(*(candidates - predicted).T)
            best = int(np.argmin(dist))
            gate = self.cfg.gate_px + self.cfg.gate_speed_factor * float(np.hypot(*track.vel))
            if dist[best] <= gate:
                index = unused.pop(best)
                measured = points[index]
                residual = measured - predicted
                track.pos = predicted + self.cfg.alpha * residual
                track.vel = track.vel + self.cfg.beta * residual
                track.missed = 0
                track.add(t, detections[index])
            else:
                track.missed += 1
                track.pos = predicted

        for index in unused:
            det = detections[index]
            track = Track(track_id=self._next_id, pos=np.array([det.u, det.v]))
            self._next_id += 1
            track.add(t, det)
            self.active.append(track)

        finished = [tr for tr in self.active if tr.missed > self.cfg.max_missed]
        self.active = [tr for tr in self.active if tr.missed <= self.cfg.max_missed]
        return finished

    def flush(self) -> list[Track]:
        """End all active tracks (call at the end of a recording)."""
        finished, self.active = self.active, []
        return finished
