"""Finding true north from the sun.

A magnetic compass is only accurate to about 5 to 10 degrees near metal and
electronics. The sun gives true north to better than 1 degree: its azimuth is
known from the date, time and place, and its position in the image gives the
camera's yaw.
"""

from __future__ import annotations

import datetime as dt
import math

import cv2
import numpy as np

from .camera import FisheyeCamera
from .sun import solar_position


def find_sun_pixel(frame: np.ndarray, saturation_level: int = 250, min_area: int = 20):
    """Return (u, v) of the largest saturated blob, or None if there is none."""
    _, binary = cv2.threshold(frame, saturation_level - 1, 255, cv2.THRESH_BINARY)
    count, _, stats, centroids = cv2.connectedComponentsWithStats(binary)
    if count <= 1:
        return None
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[best, cv2.CC_STAT_AREA] < min_area:
        return None
    return float(centroids[best][0]), float(centroids[best][1])


def yaw_from_sun(
    frame: np.ndarray,
    camera: FisheyeCamera,
    latitude: float,
    longitude: float,
    when_utc: dt.datetime,
    min_elevation_deg: float = 5.0,
) -> float | None:
    """Estimate the camera yaw (degrees) from the sun in one frame.

    ``camera`` gives the lens geometry; its own yaw is ignored. Returns None
    when the sun is too low or not found (clouds).
    """
    sun_az, sun_el = solar_position(latitude, longitude, when_utc)
    if sun_el < min_elevation_deg:
        return None
    pixel = find_sun_pixel(frame)
    if pixel is None:
        return None
    u, v = pixel
    image_angle = math.degrees(math.atan2(camera.cx - u, camera.cy - v))
    return (sun_az - image_angle) % 360.0
