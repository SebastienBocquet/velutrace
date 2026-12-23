"""Fast unit tests: camera model, angles, sun position, commands, scenario loading."""

import datetime as dt

import numpy as np
import pytest

from velutrace.sim import Simulator, scenario_from_dict
from velutrace.sim.commands import apply_command
from velutrace.station import FisheyeCamera
from velutrace.station.analysis import angle_diff_deg, circular_mean_deg, find_directions
from velutrace.station.sun import solar_position


@pytest.mark.parametrize("yaw,tilt", [(0, 0), (37, 0), (200, 5)])
def test_camera_round_trip(yaw, tilt):
    cam = FisheyeCamera(1088, 1088, 180, yaw, tilt, 120)
    rng = np.random.default_rng(0)
    az = rng.uniform(0, 360, 200)
    ze = rng.uniform(0, 80, 200)
    a, z = np.radians(az), np.radians(ze)
    dirs = np.stack([np.sin(z) * np.sin(a), np.sin(z) * np.cos(a), np.cos(z)], axis=1)
    u, v, _, visible = cam.world_to_pixel(dirs * 10.0)
    assert visible.all()
    if tilt == 0:
        # pixel_to_direction ignores the tilt, so the exact inverse is checked without it.
        az2, ze2 = cam.pixel_to_direction(u, v)
        assert np.max(np.abs(ze2 - ze)) < 1e-6
        errors = [abs(angle_diff_deg(a2, a1)) for a2, a1, z in zip(az2, az, ze) if z > 1]
        assert max(errors) < 1e-6


def test_north_is_up_and_east_is_left_when_yaw_is_zero():
    # Looking up at the sky, the image is a sky map: north up, east on the left.
    cam = FisheyeCamera(1000, 1000, 180, 0)
    u, v, _, _ = cam.world_to_pixel(np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0]]))
    assert v[0] < cam.cy and abs(u[0] - cam.cx) < 1e-6   # north: above the centre
    assert u[1] < cam.cx and abs(v[1] - cam.cy) < 1e-6   # east: left of the centre


def test_circular_mean_wraps_around_north():
    mean, length = circular_mean_deg([350, 10])
    assert abs(angle_diff_deg(mean, 0)) < 1e-9
    assert length > 0.98
    assert angle_diff_deg(350, 10) == pytest.approx(-20)


def test_find_directions_separates_two_groups():
    rng = np.random.default_rng(1)
    bearings = np.concatenate([rng.normal(230, 15, 30), rng.normal(95, 15, 20)]) % 360
    found = sorted(d.bearing_deg for d in find_directions(bearings))
    assert len(found) == 2
    assert abs(angle_diff_deg(found[0], 95)) < 8
    assert abs(angle_diff_deg(found[1], 230)) < 8


def test_sun_position_is_plausible():
    # Bordeaux, September equinox, solar noon is about 12:02 UTC.
    az, el = solar_position(44.84, -0.58, dt.datetime(2027, 9, 22, 12, 2))
    assert abs(angle_diff_deg(az, 180)) < 3
    assert el == pytest.approx(90 - 44.84, abs=1.5)
    az, el = solar_position(44.84, -0.58, dt.datetime(2027, 9, 22, 6, 0))
    assert el < 5 and 80 < az < 100


def test_commands_change_the_world():
    sim = Simulator(scenario_from_dict({"duration_s": 5, "camera": {"width": 256, "height": 256}}))
    assert "added" in apply_command(sim, "nest add 45 300 2")
    assert len(sim.world.nests) == 2
    assert "wind 5" in apply_command(sim, "wind 5 90")
    assert apply_command(sim, "yaw 12").startswith("real camera yaw")
    assert sim.camera.yaw_deg == 12
    assert "unknown" in apply_command(sim, "fly to the moon")
    assert "error" in apply_command(sim, "wind fast")


def test_scenario_rejects_unknown_keys():
    with pytest.raises((KeyError, TypeError, ValueError)):
        scenario_from_dict({"camra": {}})
