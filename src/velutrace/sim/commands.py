"""Text commands that change a running simulation.

The same commands work in three places: the ``events`` timeline of a
scenario file, the interactive console, and the keyboard shortcuts of the
live window. Angles are in degrees, distances in metres, speeds in m/s.

Commands
--------
``help``                              list commands
``status``                            time, wind, nests, number of flights
``wind <speed> <from_deg>``           change the wind (affects new flights)
``clouds <0..1>``                     change the cloud cover
``sun on|off``                        show or hide the sun
``nest add <bearing> <distance> [workers]``  add a nest
``nest remove <index>``               remove a nest (its hornets stop coming)
``nest list``                         list nests
``spawn hornet [bearing]``            one hornet leaves now (default: a random nest)
``spawn bee`` / ``spawn bird``        one bee departure / one bird crossing now
``bees <per_min>`` / ``birds <per_min>``  change the rates
``yaw <deg>``                         rotate the real camera (tests the sun calibration)
``pause`` / ``resume``                freeze or restart time
``stop``                              end the run
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .simulator import Simulator


def apply_command(sim: "Simulator", text: str) -> str:
    """Apply one command to the simulator and return a short reply."""
    words = text.strip().split()
    if not words:
        return ""
    name, args = words[0].lower(), words[1:]
    world = sim.world
    try:
        if name == "help":
            return __doc__.split("Commands\n--------\n", 1)[1]
        if name == "status":
            nests = ", ".join(f"#{i} {n.bearing_deg:.0f} deg {n.distance_m:.0f} m" for i, n in enumerate(world.nests))
            return (f"t={sim.t:.1f} s, wind {sim.wind_speed:.1f} m/s, flights {len(world.flights)}, "
                    f"hornets {len(world.hornets)}, nests: {nests}")
        if name == "wind":
            speed, from_deg = float(args[0]), float(args[1])
            world.set_wind(speed, from_deg)
            sim.wind_speed = speed
            return f"wind {speed} m/s from {from_deg} deg"
        if name == "clouds":
            sim.renderer.set_cloud_cover(float(args[0]))
            return f"cloud cover {sim.renderer.cloud_cover:.2f}"
        if name == "sun":
            sim.renderer.sun_on = args[0].lower() == "on"
            sim.renderer._sun_cache_t = -1e9
            return f"sun {'on' if sim.renderer.sun_on else 'off'}"
        if name == "nest":
            sub = args[0].lower()
            if sub == "add":
                workers = int(args[3]) if len(args) > 3 else 4
                index = world.add_nest(float(args[1]), float(args[2]), workers, sim.t)
                return f"nest #{index} added"
            if sub == "remove":
                world.remove_nest(int(args[1]))
                return f"nest #{args[1]} removed"
            if sub == "list":
                return "; ".join(f"#{i}: {n.bearing_deg:.0f} deg, {n.distance_m:.0f} m, {n.workers} workers"
                                 for i, n in enumerate(world.nests))
        if name == "spawn":
            what = args[0].lower()
            if what == "hornet":
                if len(args) > 1:
                    bearing, nest = float(args[1]), None
                else:
                    nest = int(sim.rng.integers(len(world.nests)))
                    bearing = world.nests[nest].bearing_deg
                world.hornet_departure(sim.t, world._new_id(), bearing, nest)
                return f"hornet leaving toward {bearing:.0f} deg"
            if what == "bee":
                world.bee_flight(sim.t, outgoing=True)
                return "bee leaving"
            if what == "bird":
                world.bird_flight(sim.t)
                return "bird crossing"
        if name == "bees":
            world.bee_rate = float(args[0])
            world._next_bee_out = world._poisson_next(sim.t, world.bee_rate)
            world._next_bee_in = world._poisson_next(sim.t, world.bee_rate)
            return f"bees {world.bee_rate}/min"
        if name == "birds":
            world.bird_rate = float(args[0])
            world._next_bird = world._poisson_next(sim.t, world.bird_rate)
            return f"birds {world.bird_rate}/min"
        if name == "yaw":
            sim.camera = sim.camera.with_yaw(float(args[0]))
            sim.renderer.camera = sim.camera
            sim.renderer.foreground = sim.renderer._make_foreground()
            sim.renderer._sun_cache_t = -1e9
            return f"real camera yaw {float(args[0]):.1f} deg"
        if name == "pause":
            sim.paused = True
            return "paused"
        if name == "resume":
            sim.paused = False
            return "running"
        if name in ("stop", "quit"):
            sim.stopped = True
            return "stopping"
    except (IndexError, ValueError) as exc:
        return f"error: {exc} (try 'help')"
    return f"unknown command '{text.strip()}' (try 'help')"
