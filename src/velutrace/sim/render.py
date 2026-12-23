"""Drawing the sky camera image.

Layers, from back to front:

1. sky brightness gradient (drawn once);
2. clouds: a large noise texture that slides with the wind;
3. the sun and its glare;
4. flying objects (hornets, bees, birds), drawn as dark discs whose size and
   darkness follow from their distance; objects smaller than a pixel darken
   it only partly, which sets the real detection range;
5. tree crowns around the rim, swaying slightly;
6. optical blur and sensor noise.

The image is grey (one channel, uint8). Every full-frame operation uses OpenCV.
"""

from __future__ import annotations

import datetime as dt
import math

import cv2
import numpy as np

from velutrace.station.camera import FisheyeCamera
from velutrace.station.sun import solar_position

from .scenario import Scenario


def _noise_texture(rng: np.random.Generator, h: int, w: int, octaves=(8, 16, 32, 64)) -> np.ndarray:
    """Smooth random texture with values 0..1 (sum of resized random grids)."""
    acc = np.zeros((h, w), np.float32)
    total = 0.0
    for i, cells in enumerate(octaves):
        grid = rng.random((cells, cells)).astype(np.float32)
        layer = cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC)
        weight = 0.5**i
        acc += weight * layer
        total += weight
    acc /= total
    acc -= acc.min()
    return acc / max(acc.max(), 1e-6)


class SkyRenderer:
    """Builds one camera frame from the world state."""

    def __init__(self, scenario: Scenario, camera: FisheyeCamera, rng: np.random.Generator):
        self.sc = scenario
        self.camera = camera
        self.rng = rng
        cam = scenario.camera
        self.w, self.h = cam.width, cam.height
        zen = camera.zenith_map()
        self.lens_mask = (zen <= math.degrees(camera.theta_max)).astype(np.uint8) * 255

        sky = scenario.sky
        frac = (zen / 90.0) ** 2
        self.sky_base = np.clip(sky.zenith_level + (sky.horizon_level - sky.zenith_level) * frac, 0, 255).astype(np.uint8)

        # Clouds: a texture twice the image size, read with a moving offset.
        self.cloud_tex = _noise_texture(rng, 2 * self.h, 2 * self.w)
        self.cloud_offset = np.array([0.0, 0.0])
        self.set_cloud_cover(sky.cloud_cover)
        self.cloud_image = np.full((self.h, self.w), sky.cloud_level, np.uint8)

        self.trees = self._make_trees(sky.trees, sky.tree_level)
        self.start_utc = dt.datetime.fromisoformat(scenario.site.start_utc)
        self.sun_on = sky.sun
        self._sun_cache_t = -1e9
        self._sun_layer = None
        self._noise_pos, self._noise_neg = self._noise_bank(cam.noise_sigma)

    # ------------------------------------------------------------------ static layers

    def set_cloud_cover(self, cover: float) -> None:
        """Change the cloud cover (0 = clear sky, 1 = overcast)."""
        self.cloud_cover = float(min(max(cover, 0.0), 1.0))
        threshold = 1.0 - self.cloud_cover
        alpha = np.clip((self.cloud_tex - threshold) / 0.15 + (self.cloud_cover >= 0.999), 0.0, 1.0)
        self.cloud_alpha = alpha.astype(np.float32)

    def _make_trees(self, amount: float, level: int) -> np.ndarray:
        """Layer that is 255 (no effect) on the sky and ``level`` on tree crowns."""
        layer = np.full((self.h, self.w), 255, np.uint8)
        if amount <= 0:
            return layer
        cx, cy, r = self.camera.cx, self.camera.cy, self.camera.radius
        count = int(40 * amount)
        for _ in range(count):
            a = self.rng.uniform(0, 2 * math.pi)
            if self.rng.random() > amount:  # leave open gaps along the horizon
                continue
            dist = r * self.rng.uniform(0.92, 1.08)
            crown = r * self.rng.uniform(0.06, 0.16)
            centre = (int(cx + dist * math.cos(a)), int(cy + dist * math.sin(a)))
            cv2.circle(layer, centre, int(crown), int(level), -1, cv2.LINE_AA)
        # Small holes between leaves.
        holes = (self.rng.random((self.h // 4, self.w // 4)) > 0.93).astype(np.uint8) * 255
        holes = cv2.resize(holes, (self.w, self.h), interpolation=cv2.INTER_NEAREST)
        crowns = layer < 255
        layer[crowns & (holes > 0)] = 200
        return layer

    def _noise_bank(self, sigma: float, count: int = 8):
        """Precomputed noise frames, split into positive and negative parts (uint8)."""
        pos, neg = [], []
        for _ in range(count):
            n = self.rng.normal(0.0, sigma, (self.h, self.w)).astype(np.float32)
            pos.append(np.clip(n, 0, 255).astype(np.uint8))
            neg.append(np.clip(-n, 0, 255).astype(np.uint8))
        return pos, neg

    def _sun(self, t: float):
        """Sun glare layer (recomputed every 2 s), or None when hidden."""
        if not self.sun_on:
            return None
        if t - self._sun_cache_t < 2.0 and self._sun_layer is not None:
            return self._sun_layer
        self._sun_cache_t = t
        when = self.start_utc + dt.timedelta(seconds=t)
        az, el = solar_position(self.sc.site.latitude, self.sc.site.longitude, when)
        self._sun_layer = None
        if el <= 0:
            return None
        d = np.array([math.sin(math.radians(az)) * math.cos(math.radians(el)),
                      math.cos(math.radians(az)) * math.cos(math.radians(el)),
                      math.sin(math.radians(el))])
        u, v, _, vis = self.camera.world_to_pixel(d[None, :])
        if not vis[0]:
            return None
        small = np.zeros((self.h // 4, self.w // 4), np.uint8)
        cv2.circle(small, (int(u[0] / 4), int(v[0] / 4)), 3, 255, -1, cv2.LINE_AA)
        glare = cv2.GaussianBlur(small, (0, 0), 6)
        glare = cv2.resize(glare, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        core = np.zeros((self.h, self.w), np.uint8)
        cv2.circle(core, (int(u[0]), int(v[0])), 9, 255, -1, cv2.LINE_AA)
        self._sun_layer = cv2.max(cv2.convertScaleAbs(glare, alpha=1.5), core)
        self.sun_pixel = (float(u[0]), float(v[0]))
        return self._sun_layer

    # ------------------------------------------------------------------ objects

    def _draw_object(self, frame: np.ndarray, u: float, v: float, diameter_px: float, level: int) -> None:
        if not (1 <= u < self.w - 2 and 1 <= v < self.h - 2):
            return
        if diameter_px >= 1.5:
            shift = 4
            cv2.circle(frame, (int(u * 16), int(v * 16)), max(1, int(diameter_px * 8)), int(level), -1,
                       cv2.LINE_AA, shift)
            return
        # Smaller than a pixel: darken the 4 nearest pixels by the covered area.
        coverage = min(1.0, math.pi / 4.0 * diameter_px**2)
        x0, y0 = int(u), int(v)
        fx, fy = u - x0, v - y0
        for dy, wy in ((0, 1 - fy), (1, fy)):
            for dx, wx in ((0, 1 - fx), (1, fx)):
                weight = coverage * wx * wy
                old = float(frame[y0 + dy, x0 + dx])
                frame[y0 + dy, x0 + dx] = int(round(old - (old - level) * weight))

    # ------------------------------------------------------------------ frame

    def render(self, t: float, objects, wind_speed: float = 2.0) -> np.ndarray:
        """Return the grey frame at time ``t`` for the given (flight, position) list."""
        sky = self.sc.sky
        dt_frame = 1.0 / self.sc.camera.fps
        self.cloud_offset += np.array(sky.cloud_drift_px_s) * dt_frame
        ox = int(self.cloud_offset[0]) % self.w
        oy = int(self.cloud_offset[1]) % self.h
        alpha = self.cloud_alpha[oy : oy + self.h, ox : ox + self.w]
        frame = cv2.blendLinear(self.cloud_image, self.sky_base, alpha, 1.0 - alpha)

        sun = self._sun(t)
        if sun is not None:
            frame = cv2.max(frame, sun)

        if objects:
            pts = np.array([p for _, p in objects])
            u, v, _, vis = self.camera.world_to_pixel(pts)
            dist = np.linalg.norm(pts, axis=1)
            for (flight, _), ui, vi, di, ok in zip(objects, u, v, dist, vis):
                if ok and di > 0.05:
                    diameter = flight.size_m / di / self.camera.rad_per_pixel
                    self._draw_object(frame, float(ui), float(vi), diameter, flight.level)

        if sky.trees > 0:
            sway = sky.tree_sway_deg * math.sin(2 * math.pi * 0.4 * t) * min(1.0, wind_speed / 3.0)
            m = cv2.getRotationMatrix2D((self.camera.cx, self.camera.cy), sway, 1.0)
            trees = cv2.warpAffine(self.trees, m, (self.w, self.h), flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=255)
            frame = cv2.min(frame, trees)

        if self.sc.camera.blur_sigma_px > 0:
            frame = cv2.GaussianBlur(frame, (0, 0), self.sc.camera.blur_sigma_px)
        k = int(self.rng.integers(len(self._noise_pos)))
        frame = cv2.subtract(cv2.add(frame, self._noise_pos[k]), self._noise_neg[k])
        if sun is not None:
            frame = cv2.max(frame, cv2.compare(sun, 250, cv2.CMP_GE))  # keep the sun core saturated
        return cv2.bitwise_and(frame, self.lens_mask)
