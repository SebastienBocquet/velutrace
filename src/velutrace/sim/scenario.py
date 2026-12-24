"""Scenario: the description of one simulated session.

A scenario is a YAML file. Every value has a default, so a file only needs
the values that differ. See ``scenarios/default.yaml`` for a commented example.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class CameraConfig:
    """The real (true) camera. The tracker does not know these values."""

    width: int = 1088
    height: int = 1088
    fov_deg: float = 180.0
    fps: float = 60.0
    yaw_deg: float = 0.0            # azimuth the top of the image points to
    tilt_deg: float = 0.0           # optical axis angle from vertical
    tilt_azimuth_deg: float = 0.0   # direction of the tilt
    noise_sigma: float = 2.0        # sensor noise, grey levels
    blur_sigma_px: float = 0.6      # optical blur (lens + sensor)


@dataclass
class StationConfig:
    """Layout of the station. Heights are above the ground, in metres.

    The camera lens is the origin of the simulated world. The bait unit is a
    box (bait, marking corridor, bait camera) on a vertical post. Insects
    leave through the exit of the corridor, on one side of the box. Seen from
    below, the box and the post hide part of the sky.
    """

    camera_height_m: float = 0.10
    bait_height_m: float = 1.50       # bottom of the bait unit
    bait_offset_m: float = 0.30       # horizontal distance from the lens to the centre of the unit
    bait_bearing_deg: float = 200.0   # direction of the unit seen from the camera
    unit_width_m: float = 0.25        # the unit is a box with a square base of this width
    unit_height_m: float = 0.30
    exit_bearing_deg: float = 90.0    # direction the corridor exit faces
    pole_diameter_m: float = 0.03     # post under the unit, down to the ground (0 = none)


@dataclass
class SiteConfig:
    """Where and when the session happens (used for the sun position)."""

    latitude: float = 44.84
    longitude: float = -0.58
    start_utc: str = "2027-09-15T13:00:00"


@dataclass
class SkyConfig:
    """Look of the sky and of the surrounding trees, in grey levels (0..255)."""

    zenith_level: int = 165
    horizon_level: int = 200
    cloud_cover: float = 0.3          # 0 = clear, 1 = overcast
    cloud_level: int = 225
    cloud_drift_px_s: list = field(default_factory=lambda: [3.0, 1.0])
    sun: bool = True
    trees: float = 0.5                # how much of the rim is covered by tree crowns (0..1)
    tree_level: int = 45
    tree_sway_deg: float = 0.25       # crowns swaying in the wind (rotation amplitude)
    obstacles_deg: float = 2.0        # mean elevation of distant obstacles (hedges, houses) above the horizon
    obstacle_level: int = 70          # grey level of these obstacles
    ground_level: int = 80            # grey level of the ground, seen only by lenses wider than 180 degrees


@dataclass
class WindConfig:
    speed: float = 2.0       # m/s, near the ground
    from_deg: float = 270.0  # direction the wind blows FROM (meteorological convention)


@dataclass
class NestConfig:
    bearing_deg: float = 0.0
    distance_m: float = 300.0
    workers: int = 4          # hornets of this nest that visit the bait
    name: str = ""


@dataclass
class HornetConfig:
    """Flight behaviour of hornet workers. Pairs are (min, max) ranges."""

    size_m: float = 0.0175            # diameter of a disc with the same dark area (body + blurred wings)
    level: int = 50                   # grey level of the silhouette against the sky
    airspeed_m_s: list = field(default_factory=lambda: [3.5, 6.0])
    climb_deg: list = field(default_factory=lambda: [15.0, 40.0])
    cruise_height_m: list = field(default_factory=lambda: [4.0, 10.0])  # above the ground
    heading_sigma_deg: float = 15.0   # scatter of single departures around the true direction
    wind_compensation: float = 0.8    # 1 = fully corrects wind drift, 0 = drifts with the wind
    weave_m: float = 0.15             # side-to-side weaving amplitude
    orientation_s: list = field(default_factory=lambda: [0.3, 1.5])  # short loops before leaving
    orientation_rise_m: list = field(default_factory=lambda: [0.3, 0.8])  # height gained during the loops
    feed_s: list = field(default_factory=lambda: [20.0, 60.0])       # time spent at the bait
    nest_s: list = field(default_factory=lambda: [20.0, 90.0])       # time spent at the nest


@dataclass
class BeeConfig:
    """Honey bees from the nearby apiary that also visit the bait."""

    rate_per_min: float = 2.0
    apiary_bearing_deg: float = 30.0
    bearing_sigma_deg: float = 20.0
    size_m: float = 0.008
    level: int = 60
    speed_m_s: list = field(default_factory=lambda: [5.0, 7.0])


@dataclass
class BirdConfig:
    rate_per_min: float = 0.5
    size_m: float = 0.25
    level: int = 40


@dataclass
class BaitCamConfig:
    """Simulated bait camera: reports which species leaves the bait, and when."""

    enabled: bool = True
    species_accuracy: float = 0.97
    miss_rate: float = 0.03


@dataclass
class TrackerSettings:
    """What the tracker is told about the camera (it may be wrong on purpose)."""

    assumed_yaw_deg: float = 0.0
    calibrate_from_sun: bool = True


@dataclass
class Scenario:
    duration_s: float = 120.0
    seed: int = 1
    camera: CameraConfig = field(default_factory=CameraConfig)
    station: StationConfig = field(default_factory=StationConfig)
    site: SiteConfig = field(default_factory=SiteConfig)
    sky: SkyConfig = field(default_factory=SkyConfig)
    wind: WindConfig = field(default_factory=WindConfig)
    nests: list = field(default_factory=lambda: [NestConfig(bearing_deg=230.0, distance_m=400.0)])
    hornet: HornetConfig = field(default_factory=HornetConfig)
    bees: BeeConfig = field(default_factory=BeeConfig)
    birds: BirdConfig = field(default_factory=BirdConfig)
    baitcam: BaitCamConfig = field(default_factory=BaitCamConfig)
    tracker: TrackerSettings = field(default_factory=TrackerSettings)
    events: list = field(default_factory=list)   # scripted commands: [{"t": 30, "cmd": "wind 5 0"}]


_NESTED = {
    "camera": CameraConfig, "station": StationConfig, "site": SiteConfig, "sky": SkyConfig, "wind": WindConfig,
    "hornet": HornetConfig, "bees": BeeConfig, "birds": BirdConfig, "baitcam": BaitCamConfig,
    "tracker": TrackerSettings,
}


def _build(cls, data: dict):
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"Unknown keys for {cls.__name__}: {sorted(unknown)}")
    return cls(**data)


def scenario_from_dict(data: dict) -> Scenario:
    """Build a :class:`Scenario` from a plain dictionary (for example parsed YAML)."""
    data = dict(data or {})
    kwargs = {}
    for key, cls in _NESTED.items():
        if key in data:
            kwargs[key] = _build(cls, data.pop(key) or {})
    if "nests" in data:
        kwargs["nests"] = [_build(NestConfig, n) for n in data.pop("nests") or []]
    kwargs.update(data)
    return _build(Scenario, kwargs)


def load_scenario(path: str | Path) -> Scenario:
    """Read a scenario YAML file."""
    with open(path, encoding="utf-8") as fh:
        return scenario_from_dict(yaml.safe_load(fh))
