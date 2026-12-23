"""Short simulation with the tracker in the loop (about one minute of computing)."""

from velutrace.sim import LoopRunner, scenario_from_dict


def test_single_nest_bearing_and_sun_calibration():
    scenario = scenario_from_dict({
        "duration_s": 30,
        "seed": 3,
        "camera": {"yaw_deg": 25},
        "sky": {"cloud_cover": 0.0, "trees": 0.0},
        "nests": [{"bearing_deg": 140, "distance_m": 150, "workers": 6}],
        "bees": {"rate_per_min": 0},
        "birds": {"rate_per_min": 0},
    })
    runner = LoopRunner(scenario)
    while runner.step() is not None:
        pass
    result = runner.score()
    assert abs(result["yaw_error"]) < 2.0
    assert result["hornet_departures_found"] >= 2
    assert result["single_error_median_deg"] < 10.0
    assert result["false_departures"] <= 1
