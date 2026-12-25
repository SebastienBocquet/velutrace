"""From tracks to departure bearings and nest directions.

Steps:

1. :func:`classify_track` decides whether a track is a departure (an insect
   flying away from the bait), an arrival, or something else (a bird, noise).
2. :class:`DepartureLog` merges pieces of the same flight, attaches the
   species reported by the bait camera, and keeps the bearings.
3. :func:`find_directions` groups bearings into clusters (one per nest) and
   gives a mean direction with an uncertainty for each.

Circular statistics are needed because bearings wrap around: the mean of
350 and 10 degrees is 0, not 180.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .camera import FisheyeCamera
from .tracker import Track


# --------------------------------------------------------------------------- circular statistics


def circular_mean_deg(angles_deg, weights=None) -> tuple[float, float]:
    """Return (mean direction in degrees 0..360, mean resultant length 0..1)."""
    a = np.radians(np.asarray(angles_deg, dtype=float))
    w = np.ones_like(a) if weights is None else np.asarray(weights, dtype=float)
    s, c = float((w * np.sin(a)).sum()), float((w * np.cos(a)).sum())
    total = float(w.sum())
    if total <= 0:
        return float("nan"), 0.0
    return math.degrees(math.atan2(s, c)) % 360.0, math.hypot(s, c) / total


def angle_diff_deg(a: float, b: float) -> float:
    """Signed difference a - b, wrapped to -180..180 degrees."""
    return (a - b + 180.0) % 360.0 - 180.0


def circular_std_deg(resultant_length: float) -> float:
    """Circular standard deviation (degrees) from the mean resultant length."""
    r = min(max(resultant_length, 1e-9), 1.0)
    return math.degrees(math.sqrt(-2.0 * math.log(r)))


# --------------------------------------------------------------------------- track classification


@dataclass
class AnalysisConfig:
    """Rules that turn a track into a departure or an arrival."""

    min_points: int = 8               # shorter tracks are ignored
    near_zenith_deg: float = 45.0     # a departure must pass at least this close to the zenith
    min_outward_deg: float = 15.0     # ... and then move at least this much toward the horizon
    tail_window_deg: float = 25.0   # bearing from points within this of the track's outermost zenith
    crossing_deg: float = 30.0      # tracks that come in AND go out by this much are crossings
    bearing_from_zenith_deg: float = 20.0  # only points farther than this from the zenith give the bearing
    max_spread_deg: float = 15.0      # azimuth spread allowed on the bearing points
    max_turn_deg: float = 8.0         # azimuth change allowed between the two halves of these points
    merge_gap_s: float = 1.0          # a piece starting less than this after another one ends,
    merge_px: float = 80.0            # ... less than this from where it ended,
    merge_angle_deg: float = 20.0     # ... with a bearing this close, continues the same flight
    baitcam_window_s: float = 4.0     # a bait-camera event this long before a departure is linked to it


@dataclass
class TrackSummary:
    """Result of :func:`classify_track`."""

    kind: str                  # "departure", "arrival" or "other"
    bearing_deg: float = float("nan")
    spread_deg: float = float("nan")
    t_start: float = 0.0
    t_end: float = 0.0
    n_points: int = 0
    max_zenith_deg: float = 0.0


def classify_track(track: Track, camera: FisheyeCamera, cfg: AnalysisConfig) -> TrackSummary:
    """Decide what kind of flight a track is, and measure its bearing."""
    summary = TrackSummary(kind="other", t_start=track.times[0], t_end=track.times[-1], n_points=len(track))
    if len(track) < cfg.min_points:
        return summary
    azimuth, zenith = camera.pixel_to_direction(track.us, track.vs)
    summary.max_zenith_deg = float(zenith.max())
    i_min = int(np.argmin(zenith))
    z_min = float(zenith[i_min])
    if z_min > cfg.near_zenith_deg:
        return summary  # never close to the zenith: a bird or plane crossing the sky

    after = zenith[i_min:]
    before = zenith[: i_min + 1]
    outward = float(after[-1] - z_min)
    inward = float(before[0] - z_min)
    if min(outward, inward) >= cfg.crossing_deg:
        return summary  # straight across the sky: a bird, or a high flight
    if outward >= cfg.min_outward_deg and outward >= inward:
        kind, part = "departure", slice(i_min, None)
    elif inward >= cfg.min_outward_deg:
        kind, part = "arrival", slice(0, i_min + 1)
    else:
        return summary

    az, zen = azimuth[part], zenith[part]
    # Use the outer end of the track only: near the bait the insect circles.
    far = zen >= max(cfg.bearing_from_zenith_deg, float(zen.max()) - cfg.tail_window_deg)
    if far.sum() < 3:
        return summary
    # Points far from the zenith say most about the direction: weight by sin(zenith).
    mean, length = circular_mean_deg(az[far], weights=np.sin(np.radians(zen[far])))
    spread = circular_std_deg(length)
    if spread > cfg.max_spread_deg:
        return summary
    # The insect must fly straight on these points: compare the two halves.
    a_far = az[far]
    half = len(a_far) // 2
    turn = angle_diff_deg(circular_mean_deg(a_far[half:])[0], circular_mean_deg(a_far[:half])[0])
    if abs(turn) > cfg.max_turn_deg:
        return summary
    summary.kind = kind
    summary.bearing_deg = mean
    summary.spread_deg = spread
    return summary


# --------------------------------------------------------------------------- departures log


@dataclass
class Departure:
    """One insect flight away from the bait."""

    t_start: float
    t_end: float
    bearing_deg: float
    spread_deg: float
    n_points: int
    species: str = "unknown"   # from the bait camera, when linked
    track_ids: list[int] = field(default_factory=list)
    end_uv: tuple[float, float] = (math.nan, math.nan)   # last image position, for merging pieces


class DepartureLog:
    """Collects departures, merges fragments, links bait-camera events."""

    def __init__(self, cfg: AnalysisConfig):
        self.cfg = cfg
        self.departures: list[Departure] = []
        self.arrivals: list[TrackSummary] = []
        self.baitcam_events: list[dict] = []

    def add_baitcam_event(self, event: dict) -> None:
        """Record an event from the bait camera ({"t", "type", "species", ...})."""
        self.baitcam_events.append(event)

    def add(self, track: Track, summary: TrackSummary) -> Departure | None:
        """Add a classified track. Returns the departure it created or extended."""
        if summary.kind == "arrival":
            self.arrivals.append(summary)
            return None
        if summary.kind != "departure":
            return None
        for dep in reversed(self.departures[-5:]):
            # Another piece of the same flight starts after this one ends, close to where it ended.
            gap = summary.t_start - dep.t_end
            close_in_time = -0.05 <= gap <= self.cfg.merge_gap_s
            close_in_image = math.hypot(track.us[0] - dep.end_uv[0], track.vs[0] - dep.end_uv[1]) <= self.cfg.merge_px
            close_in_angle = abs(angle_diff_deg(summary.bearing_deg, dep.bearing_deg)) <= self.cfg.merge_angle_deg
            if close_in_time and close_in_image and close_in_angle:
                # Keep the bearing of the longer piece.
                if summary.n_points > dep.n_points:
                    dep.bearing_deg, dep.spread_deg = summary.bearing_deg, summary.spread_deg
                dep.n_points += summary.n_points
                dep.t_end = summary.t_end
                dep.end_uv = (track.us[-1], track.vs[-1])
                dep.track_ids.append(track.track_id)
                return dep
        dep = Departure(
            t_start=summary.t_start, t_end=summary.t_end, bearing_deg=summary.bearing_deg,
            spread_deg=summary.spread_deg, n_points=summary.n_points, track_ids=[track.track_id],
            end_uv=(track.us[-1], track.vs[-1]),
        )
        dep.species = self._species_for(dep.t_start)
        self.departures.append(dep)
        return dep

    def _species_for(self, t_start: float) -> str:
        """Species of the latest bait-camera departure shortly before ``t_start``."""
        best = None
        for ev in self.baitcam_events:
            if ev.get("type") != "departure":
                continue
            lag = t_start - ev["t"]
            if 0.0 <= lag <= self.cfg.baitcam_window_s and (best is None or ev["t"] > best["t"]):
                best = ev
        return best["species"] if best else "unknown"


# --------------------------------------------------------------------------- nest directions


@dataclass
class Direction:
    """A cluster of departures that probably lead to the same nest."""

    bearing_deg: float
    uncertainty_deg: float     # approximate 95 % half-width of the mean
    spread_deg: float          # circular standard deviation of single departures
    count: int


def find_directions(bearings_deg, min_share: float = 0.15, kappa: float = 25.0) -> list[Direction]:
    """Group bearings into clusters and summarise each one.

    A smoothed histogram on the circle is built (von Mises kernel); each peak
    holding at least ``min_share`` of the departures becomes a direction.
    """
    b = np.asarray(bearings_deg, dtype=float)
    if b.size == 0:
        return []
    grid = np.arange(360.0)
    density = np.exp(kappa * np.cos(np.radians(grid[:, None] - b[None, :]))).sum(axis=1)
    peaks = [i for i in range(360) if density[i] >= density[i - 1] and density[i] > density[(i + 1) % 360]]
    centres = sorted(peaks, key=lambda i: -density[i])
    if not centres:
        centres = [int(np.argmax(density))]
    labels = np.array([min(centres, key=lambda c: abs(angle_diff_deg(x, c))) for x in b])
    directions = []
    for c in centres:
        members = b[labels == c]
        if members.size < max(2, min_share * b.size):
            continue
        mean, length = circular_mean_deg(members)
        spread = circular_std_deg(length)
        directions.append(Direction(mean, 1.96 * spread / math.sqrt(members.size), spread, int(members.size)))
    return sorted(directions, key=lambda d: -d.count)
