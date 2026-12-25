# velutrace

Tools to find Asian hornet (*Vespa velutina*) nests from a bait station.

![The station in an apiary: a raised bait unit on a guyed post, and the sky camera on the ground next to it](docs/images/station-apiary.png)

- **See the station in 3D:** [hardware/velutrace-station.stl](hardware/velutrace-station.stl)
  (GitHub shows it in an interactive viewer). Details in [hardware/](hardware/).
- **What we work on now, and tasks you can take:** [docs/roadmap.md](docs/roadmap.md)

A small camera with a fisheye lens lies on the ground under a raised sugar
bait and looks straight up at the sky. Hornets that leave the bait fly home in an almost
straight line. The camera sees each one as a dark spot crossing the sky, and
the software measures the direction (bearing) in which it disappears. After
a few dozen departures, the average bearing points to the nest. Two stations
a few hundred metres apart give two lines; the nest is where they cross.

The Python package `velutrace` has two parts:

| Sub-package | What it is |
| --- | --- |
| `velutrace.station` | The station software: detection, tracking, bearing of each departure, grouping into nest directions, compass calibration from the sun. It reads frames from any *frame source*: a camera, a video file or the simulator. |
| `velutrace.sim` | A simulator of what the camera sees: hornets from one or more nests, bees, birds, moving clouds, swaying trees, the sun, image noise and wind. It also simulates the *bait camera*, which tells the species of each insect that leaves the bait. |

The station code does not know it is being simulated: it gets frames through
the same interface as on the real station ("simulation in the loop"). The
simulator keeps the true positions of all insects, and uses them only at the
end, to score the station code.

## Install

```bash
python -m pip install -e ".[dev]"      # numpy, opencv-python-headless, pyyaml, pytest
# For the live window, install the OpenCV build with GUI support instead:
python -m pip install opencv-python
```

## Run a scenario

```bash
python -m velutrace.sim run scenarios/default.yaml --out out/run1 --video
```

This runs as fast as the computer allows and writes to `out/run1`:

| File | Content |
| --- | --- |
| `report.md` | Summary: departures found, bearing errors, nest directions, compass calibration |
| `summary.json` | The same numbers, for scripts |
| `events.jsonl` | One line per departure, as the station would send it |
| `matched.json` | Each departure found, with its true bearing |
| `run.mp4` | (with `--video`) frames with tracks, bearings and true nest directions |

Options: `--duration 60` and `--seed 4` override the scenario values;
`--no-truth` hides the true nest directions in the video.

## Live mode: drive the simulation yourself

```bash
python -m velutrace.sim live scenarios/default.yaml
```

A window shows the camera image with the tracker output. Type commands in
the terminal while it runs, for example:

```text
spawn hornet 300        a hornet leaves now towards 300 degrees
nest add 45 250 5       a new nest 250 m away at 45 degrees, with 5 foraging workers
wind 6 0                strong north wind
clouds 0.8              overcast sky
yaw 90                  rotate the real camera (the tracker must recalibrate from the sun)
pause / resume
status
help
```

Keys in the window: `space` pause, `h` hornet, `b` bee, `n` bird,
`c`/`v` more/fewer clouds, `q` quit.

The same commands can be planned in a scenario file (`events:`), so a test
can be replayed exactly.

## Scenario files

A scenario is a YAML file. Every value has a default; a file only lists what
it changes. See `scenarios/default.yaml` (two nests, bees, birds, clouds,
trees, wind change) and `scenarios/calm_one_nest.yaml` (easy case). The
fields are defined in `src/velutrace/sim/scenario.py`; an unknown field is an
error, so typing mistakes are caught.

## Station layout

The `station:` section of a scenario sets the camera height, the height and
position of the bait unit (a box holding the bait, the marking corridor and
the bait camera), the side of the corridor exit, and the post. Seen from
below, the unit and the post hide part of the sky, and distant obstacles
(`sky.obstacles_deg`) hide the lowest degrees above the horizon.

The default layout raises the unit to 1.5 m and puts the camera on the
ground: a hornet that leaves horizontally then stays well above the camera's
horizon, in front of the sky. To compare layouts:

```bash
python examples/compare_layouts.py --duration 180
```

## Use from Python

```python
from velutrace.sim import LoopRunner, load_scenario

runner = LoopRunner(load_scenario("scenarios/default.yaml"))
while (frame := runner.step()) is not None:
    t, image = frame
    if t == 60.0:
        runner.sim.command("nest add 10 300 4")
result = runner.score()
print(result["directions_hornets"])
```

To run the station code on a real recording instead:

```python
from velutrace.station import FisheyeCamera, SkyTracker
from velutrace.station.source import VideoFileSource

tracker = SkyTracker(FisheyeCamera(1088, 1088, yaw_deg=0))
source = VideoFileSource("recording.mp4")
while (item := source.read()) is not None:
    tracker.process(*item)
tracker.finish()
```

## How the station code works

1. **Detection** (`src/velutrace/station/detector.py`). A pixel is a candidate when it is
   darker than the learned background, belongs to a small dark spot, and
   lies in front of bright sky. Areas that often change (cloud edges,
   leaves) need a stronger darkening.
2. **Tracking** (`src/velutrace/station/tracker.py`). Detections are linked from frame
   to frame with a simple position and speed predictor.
3. **Classification** (`src/velutrace/station/analysis.py`). A track that passes close
   to the zenith (straight up) and then moves away is a departure; the
   reverse is an arrival; a track that crosses the whole sky is a bird or a
   high insect. The bearing of a departure is the average direction of its
   outer end, which must be a straight stretch of flight. Pieces of the same flight are joined.
4. **Species** come from the bait camera: the departure is linked to the
   last insect that left the bait a few seconds before.
5. **Directions**. Bearings are grouped by peaks of a circular density;
   each group gives a direction, its 95 % uncertainty and its count.
6. **Compass**. The camera does not need to be aligned with north: the
   sun position in the image, the date, time and place give its rotation
   (`src/velutrace/station/calibrate.py`).

## Tests

```bash
python -m pytest -q
```

`tests/test_end_to_end.py` runs a 30-second simulation with the tracker in
the loop and checks the bearing error and the sun calibration.

## Simplifications in the simulator

The simulator is meant to test the software, not to predict field results.
Main simplifications: insects are dark discs; there is no motion blur (the
real camera uses a global shutter and a short exposure); clouds are a moving
texture; the hornet flight model (orientation loops, climb, straight flight
with wind drift) follows field descriptions but is not fitted to measured
tracks; the bait unit is an opaque box and its post a vertical cylinder.
Real recordings will be needed to tune the detector.

## Licence

Apache License 2.0, see [LICENSE](LICENSE).
