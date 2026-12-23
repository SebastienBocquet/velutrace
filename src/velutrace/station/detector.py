"""Detection of small dark moving objects against the sky.

A pixel is a candidate insect when it is, at the same time:

* darker than a slowly updated background image (something moved there);
* part of a *small* dark spot ("black-hat" filter: the difference between
  the image and its morphological closing). Extended changes, such as the
  edge of a moving cloud, are removed by this test;
* in front of bright sky. Where the background itself is dark (trees,
  buildings) an insect cannot be seen as a silhouette, so these areas are
  ignored, as are pixels that keep changing (the "busy" map) and the sun.

Very dark spots (contrast above ``strong_contrast``) pass even when they are
larger than the black-hat window, so a hornet flying right over the lens is
still seen.

All per-pixel work is done with OpenCV on full frames, so it runs in real
time on a Raspberry Pi 5 for a ~1 megapixel image.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class DetectorConfig:
    """Tuning values for :class:`Detector`."""

    background_rate: float = 0.03   # weight of each new frame in the background (0..1)
    busy_rate: float = 0.01         # weight of each new frame in the "busy pixel" map
    threshold_sigma: float = 4.5    # detection threshold, in units of the noise level
    busy_sigma: float = 2.0         # a pixel is "busy" when its average change exceeds this many sigma
    min_contrast: float = 3.0       # never use a threshold below this (grey levels)
    saturation_level: int = 250     # pixels at or above this are treated as sun / glare
    max_zenith_deg: float = 88.0    # ignore the extreme rim of the lens
    min_sky_level: int = 110        # background darker than this is not sky (trees, roofs)
    blackhat_size: int = 9          # spots smaller than this (pixels) are "small"
    strong_contrast: float = 30.0   # darker than this (grey levels): kept whatever its size
    busy_gain: float = 1.5          # local threshold rise per grey level of average change
    warmup_frames: int = 30         # frames used to build the background before detecting


@dataclass
class Detection:
    """One candidate object in one frame."""

    u: float          # pixel column of the weighted centre
    v: float          # pixel row of the weighted centre
    area: int         # number of pixels above threshold
    contrast: float   # sum of the darkening, in grey levels x pixels


class Detector:
    """Finds dark moving blobs in successive grey frames."""

    def __init__(self, width: int, height: int, zenith_map_deg: np.ndarray, config: DetectorConfig | None = None):
        self.cfg = config or DetectorConfig()
        self.width = width
        self.height = height
        self.lens_mask = (zenith_map_deg <= self.cfg.max_zenith_deg).astype(np.uint8) * 255
        self.background: np.ndarray | None = None
        self.busy: np.ndarray | None = None
        self.noise_sigma = 2.0
        self.frames_seen = 0
        self._kernel = np.ones((3, 3), np.uint8)
        size = self.cfg.blackhat_size
        self._blackhat_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))

    def _estimate_noise(self, diff_abs: np.ndarray) -> None:
        """Update the global noise level from the median absolute change."""
        sample = diff_abs[::4, ::4][self.lens_mask[::4, ::4] > 0]
        if sample.size:
            mad = float(np.median(sample))
            self.noise_sigma = max(0.5, 0.8 * self.noise_sigma + 0.2 * 1.4826 * mad)

    def process(self, frame: np.ndarray) -> list[Detection]:
        """Feed one grey frame (uint8, H x W); return the detections in it."""
        if self.background is None:
            self.background = frame.astype(np.float32)
            self.busy = np.zeros_like(self.background)
        self.frames_seen += 1

        bg_u8 = cv2.convertScaleAbs(self.background)
        darker = cv2.subtract(bg_u8, frame)            # positive where the frame is darker
        change = cv2.absdiff(bg_u8, frame)
        if self.frames_seen % 15 == 1:
            self._estimate_noise(change)

        # Learn the background and the "busy" map. An insect stays on a pixel
        # for only a few frames, so it leaves almost no trace in either.
        cv2.accumulateWeighted(frame, self.background, self.cfg.background_rate)
        cv2.accumulateWeighted(change, self.busy, self.cfg.busy_rate)

        if self.frames_seen < self.cfg.warmup_frames:
            return []

        busy_limit = self.cfg.busy_sigma * self.noise_sigma
        quiet = cv2.compare(self.busy, busy_limit, cv2.CMP_LT)
        not_sun = cv2.compare(frame, self.cfg.saturation_level, cv2.CMP_LT)
        not_sun = cv2.erode(not_sun, self._kernel, iterations=6)
        sky = cv2.compare(bg_u8, self.cfg.min_sky_level, cv2.CMP_GE)
        sky = cv2.erode(sky, self._kernel, iterations=4)
        valid = cv2.bitwise_and(cv2.bitwise_and(quiet, not_sun), cv2.bitwise_and(sky, self.lens_mask))

        # Keep the darkening only where it forms a small spot, or is very strong.
        small = cv2.morphologyEx(frame, cv2.MORPH_BLACKHAT, self._blackhat_kernel)
        strong = cv2.compare(darker, self.cfg.strong_contrast, cv2.CMP_GE)
        candidate = cv2.max(cv2.min(darker, small), cv2.bitwise_and(darker, strong))
        # Raise the threshold where the image changes more often than noise alone
        # would explain (cloud edges, leaves). Pure noise gives about 0.8 sigma.
        excess = cv2.max(self.busy - self.noise_sigma, 0.0)
        candidate = cv2.subtract(candidate, cv2.convertScaleAbs(excess, alpha=self.cfg.busy_gain))

        # A 3x3 box filter adds up the light lost by an object smaller than a pixel.
        smooth = cv2.blur(candidate, (3, 3))
        threshold = max(self.cfg.min_contrast, self.cfg.threshold_sigma * self.noise_sigma / 3.0)
        _, binary = cv2.threshold(smooth, threshold, 255, cv2.THRESH_BINARY)
        binary = cv2.bitwise_and(binary, valid)
        # Join pieces of the same object that are one or two pixels apart.
        binary = cv2.dilate(binary, self._kernel)

        if cv2.countNonZero(binary) == 0:
            return []
        # Label only the part of the image that contains candidate pixels.
        x0, y0, w0, h0 = cv2.boundingRect(binary)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(binary[y0 : y0 + h0, x0 : x0 + w0], connectivity=8)
        detections: list[Detection] = []
        for label in range(1, count):
            x, y, w, h, area = stats[label]
            patch = darker[y0 + y : y0 + y + h, x0 + x : x0 + x + w].astype(np.float32)
            weights = patch * (labels[y : y + h, x : x + w] == label)
            total = float(weights.sum())
            if total <= 0:
                continue
            ys, xs = np.mgrid[y0 + y : y0 + y + h, x0 + x : x0 + x + w]
            detections.append(
                Detection(
                    u=float((weights * xs).sum() / total),
                    v=float((weights * ys).sum() / total),
                    area=int(area),
                    contrast=total,
                )
            )
        return detections
