# Contributing

Thank you for helping. Anyone can contribute: code, field recordings,
hardware tests, or feedback from beekeepers.

## How to start

1. Read the README and run a scenario: `python -m velutrace.sim run scenarios/default.yaml --video`.
2. Pick an action in the [roadmap](docs/roadmap.md) or an issue labelled `good first issue`, or open an issue to describe what you want to do.
3. Work on a branch, open a pull request, and describe how you tested the change.

## Rules for code

- Code, comments, docstrings and documentation are in English, written so
  that non-native speakers can read them easily.
- Docstrings describe what the code does now, not its history (that is the
  role of Git).
- Explain each abbreviation the first time it appears.
- `python -m pytest -q` must pass. A change to the detector or the tracker
  should come with the numbers from `report.md` before and after.
- Do not copy code under a non-commercial or copyleft licence (for example
  CC BY-NC-SA or AGPL) into this repository: the project is under Apache 2.0.

## Field recordings

Real videos from a sky camera next to a bait are the most useful
contribution at this stage. Please give the date, time, place (to a few
kilometres), camera and lens, and if known the bearing of the nest.
Only film the sky: no people, no neighbours' windows.
