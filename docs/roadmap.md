# Roadmap and actions

This page says what the project works on now, in which order, and which
tasks are ready for a contributor to take.

## The question to answer first

The whole method rests on one idea that nobody has measured yet:

> Can a fisheye camera on the ground, next to a raised bait, measure the
> direction in which hornets fly home precisely enough to find the nest?

Everything else (the weatherproof box, the solar power, the marking
corridor, the guy cables) is ordinary engineering. It can wait until the
answer is known. So the first prototype is deliberately small and cheap.

## Minimal prototype

- A Raspberry Pi, a camera with a fisheye lens looking straight up, and a
  power bank.
- A cup of bait on a stool or a stake, about 1.5 m high, next to the camera.
- Video recorded on site for a few hours, then analysed at home with
  `velutrace.station` (the same code that runs in the simulator).
- Cost: about 150 €. One person can build it in a few weekends.

It does not need the 3D-printed box, the solar panel, the marking system or
the guy cables.

### What counts as a success

These targets are first guesses. The field data will tell whether they are
right.

| Measure | Target |
| --- | --- |
| Hornet departures that the tracker finds, at a busy bait | at least 20 per hour |
| Error of the average bearing, for a nest whose position is known | under 10 degrees |
| False departures (bees, birds, leaves, clouds) | under 1 in 5 |

## Timeline

Hornets hunt at apiaries mostly from early summer to late autumn, with a
peak at the end of summer. The field season sets the deadlines.

| Period | Goal |
| --- | --- |
| Now to March 2027 | Parts list and recording script ready. Partner apiaries found. Association created. |
| April to June 2027 | Minimal rig built and tested. First recordings, even with few hornets. |
| July to October 2027 | Recordings at two or more apiaries with a known nest nearby. Detector tuned on real video. Decision: does the method work? |
| Winter 2027–2028 | If yes: station version 1 (box, bait camera, marking, solar power) and a second station for triangulation. |
| 2028 season | Field trial with two stations, then about ten if funding allows. |

## Actions

Each action is a piece of work that one person can do on their own, from
start to end. Before you start one, open a GitHub issue with its number
(for example "A2 Recording script") and say that you take it.

| # | Action | Skills | Done when |
| --- | --- | --- | --- |
| A1 | **Parts list for the minimal rig.** Choose the board, the camera and fisheye lens, the power bank and a simple stand. Give prices and links. | Electronics, Raspberry Pi | A list in `docs/minimal-rig.md` with a total under about 200 €, and one person has built it. |
| A2 | **Recording script.** Record video with a timestamp on each frame, start and stop on a schedule, and write a small metadata file (date, place to a few kilometres, camera, lens). | Python, Raspberry Pi | The script runs for 4 hours on the minimal rig without stopping, and `VideoFileSource` can read its output. |
| A3 | **Hornet images.** Collect images and videos of *Vespa velutina* in flight against the sky, under a licence that allows use in an Apache 2.0 project (not CC BY-NC). | Searching, care with licences | A folder of at least 200 images with the source and licence of each. |
| A4 | **Detector on real video.** Run the tracker on the first recordings and tune the detector. | Python, image processing | `report.md` numbers before and after, and the changes merged with tests passing. |
| A5 | **Ground-truth protocol.** Describe how to know the true direction of a nest during a test: nests already found and reported, GPS and compass, distance. | Field work, beekeeping | A page `docs/field-protocol.md` that a beekeeper can follow alone. |
| A6 | **Partner apiaries.** Find at least two apiaries with hornet attacks and, ideally, a known nest within 1 km. | Contacts with beekeepers | Two apiaries that agree to host recordings in summer 2027. |
| A7 | **Energy budget.** Measure the power used by the board while it records and while it analyses video. Size the solar panel and battery for a station that runs alone. | Electronics, measurement | A table of measured watts and a proposed panel and battery size. |
| A8 | **Bait unit trial.** Print the marking corridor and test the bait camera that tells hornets from bees. | 3D printing, Python | Video from the bait camera with species found correctly for at least 9 insects in 10. |
| A9 | **Contributor outreach.** Write to engineering schools (student projects), fablabs (shared workshops) and beekeepers' associations. | Writing | A short message ready to send, and a list of places contacted. |
| A10 | **Association and funding.** Create a non-profit association (French "loi 1901") and prepare a small crowdfunding campaign for the minimal rigs. | Administration | The association exists and has a bank account; the campaign page is ready. |

A1, A2, A5 and A6 come first: without them there are no recordings in
summer 2027.

## How we work together

- **One action, one owner, one issue.** The owner writes progress and
  questions in the issue.
- **Questions and ideas** go to GitHub Discussions, not to private messages,
  so that everyone can read the answers.
- **Decisions.** The maintainer decides when there is a disagreement and
  reviews pull requests. Rules for code are in
  [CONTRIBUTING.md](../CONTRIBUTING.md).
- **Meetings.** At most one 30-minute video call a month, with notes in
  Discussions. Everything else is written.

## Safety in the field

- Never go near a nest. Nests are destroyed by trained professionals.
- Hornets defend the bait less than their nest, but a sting is still
  possible: wear a beekeeper's veil near the bait.
- The station design in [hardware/](../hardware/) is a concept. It has not
  been built or tested. Have a qualified person check it before anyone
  installs it.
