"""The simulated world: hornets, bees and birds flying around the station.

Positions are in metres, east-north-up, with the camera lens at the origin.
The ground is at ``-camera_height_m``. The bait position comes from the
station layout (:class:`~velutrace.sim.scenario.StationConfig`). A departing
insect makes a few loops above the bait, then flies away in a straight line,
climbing to its cruise height.

Each flight is computed in advance as a list of positions (one per frame)
when it starts; the renderer only looks positions up.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .scenario import NestConfig, Scenario

MAX_RANGE_M = 60.0      # flights are computed until they are this far away


def wind_vector(speed: float, from_deg: float) -> np.ndarray:
    """Horizontal wind velocity (east, north) in m/s, from a meteorological direction."""
    to = math.radians(from_deg + 180.0)
    return np.array([speed * math.sin(to), speed * math.cos(to)])


def _unit(bearing_deg: float) -> np.ndarray:
    b = math.radians(bearing_deg)
    return np.array([math.sin(b), math.cos(b)])


@dataclass
class Flight:
    """A precomputed flight path."""

    agent_id: int
    kind: str                  # "hornet", "bee" or "bird"
    times: np.ndarray          # absolute times, seconds
    positions: np.ndarray      # (N, 3) metres
    size_m: float
    level: int
    info: dict = field(default_factory=dict)

    @property
    def t_end(self) -> float:
        return float(self.times[-1])

    def position_at(self, t: float) -> np.ndarray | None:
        if t < self.times[0] or t > self.times[-1]:
            return None
        return np.array([np.interp(t, self.times, self.positions[:, k]) for k in range(3)])


def _departure_path(
    rng: np.random.Generator,
    bait: np.ndarray,
    heading_deg: float,
    speed: float,
    climb_deg: float,
    cruise_z: float,
    drift: np.ndarray,
    orientation_s: float,
    rise_m: float,
    weave_m: float,
    dt: float,
) -> tuple[np.ndarray, float]:
    """Positions of an insect leaving the bait. Returns (positions, ground-track bearing).

    ``bait`` is the take-off point and ``cruise_z`` the cruise height, both
    relative to the lens.
    """
    pts = []

    # 1. Short orientation loops above the bait.
    n = max(1, int(orientation_s / dt))
    omega = 2 * math.pi * rng.uniform(1.0, 2.0) * rng.choice([-1, 1])
    for i in range(n):
        s = i / n
        rho = 0.05 + 0.25 * s
        ang = omega * i * dt
        pts.append(bait + np.array([rho * math.sin(ang), rho * math.cos(ang), rise_m * s]))
    start = pts[-1].copy() if pts else bait.copy()

    # 2. Straight departure: climb, then cruise, with some weaving and wind drift.
    direction = _unit(heading_deg)
    side = np.array([-direction[1], direction[0]])
    gamma = math.radians(climb_deg)
    pos = start.copy()
    weave_hz = rng.uniform(1.0, 2.0)
    tau = 0.0
    while math.hypot(pos[0], pos[1]) < MAX_RANGE_M and tau < 30.0:
        climbing = pos[2] < cruise_z
        horiz_speed = speed * (math.cos(gamma) if climbing else 1.0)
        pos[:2] += (horiz_speed * direction + drift) * dt
        pos[2] += (speed * math.sin(gamma) if climbing else 0.0) * dt
        tau += dt
        weave = weave_m * math.sin(2 * math.pi * weave_hz * tau) * min(1.0, tau)
        pts.append(np.array([pos[0] + weave * side[0], pos[1] + weave * side[1], pos[2]]))
    track = pos[:2] - start[:2]
    ground_bearing = math.degrees(math.atan2(track[0], track[1])) % 360.0
    return np.array(pts), ground_bearing


class World:
    """All agents and their flights. Call :meth:`advance` once per frame."""

    def __init__(self, scenario: Scenario, rng: np.random.Generator):
        self.sc = scenario
        self.rng = rng
        self.dt = 1.0 / scenario.camera.fps
        self.wind = wind_vector(scenario.wind.speed, scenario.wind.from_deg)
        st = scenario.station
        self.ground_z = -st.camera_height_m
        # Insects take off from the corridor exit, on the side of the unit.
        b = _unit(st.bait_bearing_deg) * st.bait_offset_m + _unit(st.exit_bearing_deg) * (0.5 * st.unit_width_m + 0.02)
        self.bait = np.array([b[0], b[1], st.bait_height_m - st.camera_height_m + 0.02])
        self.nests: list[NestConfig] = list(scenario.nests)
        self.flights: list[Flight] = []
        self.hornets: list[dict] = []        # state of each hornet worker
        self.truth: list[dict] = []          # true departures, for scoring
        self.baitcam_out: list[dict] = []    # bait-camera events not yet delivered
        self._next_id = 1
        for nest_index, nest in enumerate(self.nests):
            self._add_workers(nest_index, nest.workers, t_now=0.0)
        self.bee_rate = scenario.bees.rate_per_min
        self.bird_rate = scenario.birds.rate_per_min
        self._next_bee_out = self._poisson_next(0.0, self.bee_rate)
        self._next_bee_in = self._poisson_next(0.0, self.bee_rate)
        self._next_bird = self._poisson_next(0.0, self.bird_rate)

    # ------------------------------------------------------------------ helpers

    def _new_id(self) -> int:
        self._next_id += 1
        return self._next_id - 1

    def _uniform(self, pair) -> float:
        return float(self.rng.uniform(pair[0], pair[1]))

    def _poisson_next(self, t: float, rate_per_min: float) -> float:
        if rate_per_min <= 0:
            return math.inf
        return t + float(self.rng.exponential(60.0 / rate_per_min))

    def _add_workers(self, nest_index: int, count: int, t_now: float) -> None:
        for _ in range(count):
            self.hornets.append({
                "id": self._new_id(), "nest": nest_index, "state": "feeding",
                "until": t_now + self._uniform([2.0, self.sc.hornet.feed_s[1]]),
            })

    def _baitcam(self, t: float, kind: str, true_species: str, agent_id: int) -> None:
        cfg = self.sc.baitcam
        if not cfg.enabled or self.rng.random() < cfg.miss_rate:
            return
        species = true_species
        if self.rng.random() > cfg.species_accuracy:
            species = "bee" if true_species == "asian_hornet" else "asian_hornet"
        self.baitcam_out.append({"t": t, "type": kind, "species": species, "agent": agent_id})

    # ------------------------------------------------------------------ flights

    def hornet_departure(self, t: float, agent_id: int, nest_bearing: float, nest_index: int | None) -> Flight:
        h = self.sc.hornet
        heading = nest_bearing + float(self.rng.normal(0.0, h.heading_sigma_deg))
        speed = self._uniform(h.airspeed_m_s)
        drift = (1.0 - h.wind_compensation) * self.wind
        pts, ground = _departure_path(
            self.rng, self.bait, heading, speed, self._uniform(h.climb_deg),
            self._uniform(h.cruise_height_m) + self.ground_z, drift, self._uniform(h.orientation_s),
            self._uniform(h.orientation_rise_m), h.weave_m, self.dt,
        )
        times = t + np.arange(len(pts)) * self.dt
        flight = Flight(agent_id, "hornet", times, pts, h.size_m, h.level,
                        {"direction": "out", "nest": nest_index, "ground_bearing": ground})
        self.flights.append(flight)
        self.truth.append({"agent": agent_id, "kind": "hornet", "t": t, "nest": nest_index,
                           "nest_bearing": nest_bearing % 360.0, "ground_bearing": ground,
                           "speed": speed, "flight": flight})
        self._baitcam(t, "departure", "asian_hornet", agent_id)
        return flight

    def hornet_arrival(self, t: float, agent_id: int, nest_bearing: float) -> Flight:
        """Flight from far away back to the bait, starting at time ``t``."""
        h = self.sc.hornet
        heading = nest_bearing + float(self.rng.normal(0.0, h.heading_sigma_deg))
        pts, _ = _departure_path(
            self.rng, self.bait, heading, self._uniform(h.airspeed_m_s), self._uniform(h.climb_deg),
            self._uniform(h.cruise_height_m) + self.ground_z, np.zeros(2), 0.3,
            self._uniform(h.orientation_rise_m), h.weave_m, self.dt,
        )
        pts = pts[::-1]
        times = t + np.arange(len(pts)) * self.dt
        flight = Flight(agent_id, "hornet", times, pts, h.size_m, h.level, {"direction": "in"})
        self.flights.append(flight)
        return flight

    def bee_flight(self, t: float, outgoing: bool) -> Flight:
        b = self.sc.bees
        agent_id = self._new_id()
        heading = b.apiary_bearing_deg + float(self.rng.normal(0.0, b.bearing_sigma_deg))
        pts, ground = _departure_path(
            self.rng, self.bait, heading, self._uniform(b.speed_m_s), 30.0,
            self._uniform([1.0, 2.5]) + self.ground_z, np.zeros(2), self._uniform([0.2, 0.5]),
            self._uniform([0.1, 0.5]), 0.05, self.dt,
        )
        if outgoing:
            times = t + np.arange(len(pts)) * self.dt
            self._baitcam(t, "departure", "bee", agent_id)
            self.truth.append({"agent": agent_id, "kind": "bee", "t": t, "nest": None,
                               "nest_bearing": b.apiary_bearing_deg % 360.0, "ground_bearing": ground})
        else:
            pts = pts[::-1]
            times = t + np.arange(len(pts)) * self.dt
        flight = Flight(agent_id, "bee", times, pts, b.size_m, b.level,
                        {"direction": "out" if outgoing else "in"})
        self.flights.append(flight)
        return flight

    def bird_flight(self, t: float) -> Flight:
        cfg = self.sc.birds
        heading = self.rng.uniform(0, 360)
        offset = self.rng.uniform(-40, 40)
        height = self.rng.uniform(15, 60) + self.ground_z
        speed = self.rng.uniform(8, 15)
        d, side = _unit(heading), _unit(heading + 90)
        s = np.arange(-150.0, 150.0, speed * self.dt)
        pts = np.column_stack([s * d[0] + offset * side[0], s * d[1] + offset * side[1], np.full_like(s, height)])
        flight = Flight(self._new_id(), "bird", t + np.arange(len(pts)) * self.dt, pts, cfg.size_m, cfg.level)
        self.flights.append(flight)
        return flight

    # ------------------------------------------------------------------ changes from commands

    def set_wind(self, speed: float, from_deg: float) -> None:
        self.wind = wind_vector(speed, from_deg)

    def add_nest(self, bearing_deg: float, distance_m: float, workers: int, t_now: float) -> int:
        self.nests.append(NestConfig(bearing_deg=bearing_deg, distance_m=distance_m, workers=workers,
                                     name=f"nest-{len(self.nests) + 1}"))
        self._add_workers(len(self.nests) - 1, workers, t_now)
        return len(self.nests) - 1

    def remove_nest(self, index: int) -> None:
        self.hornets = [h for h in self.hornets if h["nest"] != index]

    # ------------------------------------------------------------------ time step

    def advance(self, t: float) -> list[dict]:
        """Move the world to time ``t``. Returns the bait-camera events due by then."""
        h = self.sc.hornet
        for hornet in self.hornets:
            if t < hornet["until"]:
                continue
            nest = self.nests[hornet["nest"]]
            if hornet["state"] == "feeding":
                flight = self.hornet_departure(t, hornet["id"], nest.bearing_deg, hornet["nest"])
                speed = self._uniform(h.airspeed_m_s)
                round_trip = 2 * nest.distance_m / speed + self._uniform(h.nest_s)
                hornet["state"] = "away"
                hornet["until"] = max(t + round_trip, flight.t_end + 1.0)
            else:
                flight = self.hornet_arrival(t, hornet["id"], nest.bearing_deg)
                self._baitcam(flight.t_end, "arrival", "asian_hornet", hornet["id"])
                hornet["state"] = "feeding"
                hornet["until"] = flight.t_end + self._uniform(h.feed_s)
        while t >= self._next_bee_out:
            self.bee_flight(self._next_bee_out, outgoing=True)
            self._next_bee_out = self._poisson_next(self._next_bee_out, self.bee_rate)
        while t >= self._next_bee_in:
            self.bee_flight(self._next_bee_in, outgoing=False)
            self._next_bee_in = self._poisson_next(self._next_bee_in, self.bee_rate)
        while t >= self._next_bird:
            self.bird_flight(self._next_bird)
            self._next_bird = self._poisson_next(self._next_bird, self.bird_rate)

        self.flights = [f for f in self.flights if f.t_end >= t]
        due = [e for e in self.baitcam_out if e["t"] <= t]
        self.baitcam_out = [e for e in self.baitcam_out if e["t"] > t]
        return due

    def objects_at(self, t: float) -> list[tuple[Flight, np.ndarray]]:
        """All flying objects and their positions at time ``t``."""
        out = []
        for f in self.flights:
            p = f.position_at(t)
            if p is not None:
                out.append((f, p))
        return out
