# Station hardware (concept)

![3D model of the station](../docs/images/station-model.png)

[`velutrace-station.stl`](velutrace-station.stl) is a 3D model of the
complete station. Open it on GitHub to turn it and zoom in the browser.
Sizes are in millimetres, with Z pointing up.

This is a concept design. It has not been built, tested or checked by an
engineer. Have a qualified person check it before anyone builds or installs
it. The [roadmap](../docs/roadmap.md) starts with a much simpler rig that
does not need this hardware.

## Main parts

| Part | Description |
| --- | --- |
| Post | Galvanised steel tube, 32 mm diameter, about 1.5 m above the ground, on a ground screw (a large screw-in foundation, no concrete). |
| Guy cables | Three steel cables, 3 mm, from a collar at 1.2 m to screw-in anchors. Turnbuckles (tensioners) are at the top, and yellow guards cover the lowest metre of each cable. |
| Bait unit | A 240 × 240 mm stack on top of the post. From bottom to top: the bait tray with a removable cup; the marking corridor, which hornets walk through to reach the bait; and the electronics hood with a sloping roof and a small solar panel. Four M5 stainless threaded rods clamp the three modules together. |
| Inside the hood | The bait camera above the feeding hole, a Raspberry Pi Zero 2 W, the marking pump, a 12.8 V lithium iron phosphate (LiFePO4) battery in a cradle with a strap, and a solar charge controller that stops charging below 0 °C and above 45 °C. |
| Sky camera | On a ground stake about 30 cm from the post: a printed housing with the fisheye camera and the computer that analyses the video, under a clear dome. A cable gland on the side faces the post. The power cable is not drawn yet. |

The printed parts are designed for PETG or ASA (outdoor plastics).

## Open questions

- **Energy.** A computer that analyses video all day uses more energy than
  the small solar panel in the model can give. Action A7 of the roadmap
  measures this.
- **Wind.** First estimates suggest the guy cables are needed, and that the
  anchors have little margin in very strong gusts (about 150 km/h) in soft
  ground.
- **Cable** from the bait unit to the sky camera: route, protection and
  water-tight entries.
