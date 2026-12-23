"""velutrace.sim: simulator of an upward-looking sky camera next to a hornet bait.

It produces synthetic frames (hornets, bees, birds, clouds, sun, trees) and
bait-camera events, with the ground truth needed to score the tracker.
"""

from .loop import LoopRunner, run_batch, run_live
from .scenario import Scenario, load_scenario, scenario_from_dict
from .simulator import SimSource, Simulator

__all__ = ["LoopRunner", "Scenario", "SimSource", "Simulator", "load_scenario", "run_batch", "run_live",
           "scenario_from_dict"]
