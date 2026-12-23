"""Fisheye camera model for a camera that looks straight up at the sky.

The same model is used in two places:

* the simulator uses it with the *true* camera pose to draw objects;
* the tracker uses it with the *assumed* (calibrated) pose to turn pixels
  into compass bearings.

Conventions
-----------
* World frame: x = east, y = north, z = up, in metres. The camera is at the
  origin.
* Azimuth: degrees clockwise from true north (0 = north, 90 = east).
* Zenith angle (theta): angle between a direction and the camera's optical
  axis. 0 = straight up.
* Projection: equidistant fisheye, r = radius * theta / theta_max.
* Image orientation: the top of the image points to azimuth ``yaw_deg``.
  Because the camera looks *up*, the image is mirrored compared to a map:
  with ``yaw_deg = 0``, north is up and east is on the *left*, like a sky chart.
"""

from __future__ import annotations

import math

import numpy as np


def _rotation_about_axis(axis: np.ndarray, angle: float) -> np.ndarray:
    """Return the 3x3 rotation matrix for ``angle`` radians about ``axis`` (Rodrigues)."""
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    c, s = math.cos(angle), math.sin(angle)
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) * c + s * k + (1 - c) * np.outer(axis, axis)


class FisheyeCamera:
    """Equidistant fisheye camera pointing at the zenith.

    Args:
        width, height: image size in pixels.
        fov_deg: full field of view of the lens (180 = whole sky).
        yaw_deg: azimuth that the top of the image points to.
        tilt_deg: angle between the optical axis and the vertical.
        tilt_azimuth_deg: azimuth toward which the optical axis leans.
    """

    def __init__(
        self,
        width: int,
        height: int,
        fov_deg: float = 180.0,
        yaw_deg: float = 0.0,
        tilt_deg: float = 0.0,
        tilt_azimuth_deg: float = 0.0,
    ) -> None:
        self.width = width
        self.height = height
        self.cx = (width - 1) / 2.0
        self.cy = (height - 1) / 2.0
        self.radius = min(width, height) / 2.0
        self.theta_max = math.radians(fov_deg / 2.0)
        self.yaw_deg = yaw_deg
        self.tilt_deg = tilt_deg
        self.tilt_azimuth_deg = tilt_azimuth_deg
        beta = math.radians(tilt_azimuth_deg)
        # Axis in the horizontal plane, chosen so that rotating +z about it
        # moves the optical axis toward the tilt azimuth.
        axis = np.array([-math.cos(beta), math.sin(beta), 0.0])
        cam_to_world = _rotation_about_axis(axis, math.radians(tilt_deg))
        self._world_to_cam = cam_to_world.T
        self._cam_to_world = cam_to_world

    @property
    def rad_per_pixel(self) -> float:
        """Angular size of one pixel (radial direction), in radians."""
        return self.theta_max / self.radius

    def with_yaw(self, yaw_deg: float) -> "FisheyeCamera":
        """Return a copy of this camera with another yaw."""
        return FisheyeCamera(
            self.width, self.height, math.degrees(self.theta_max) * 2,
            yaw_deg, self.tilt_deg, self.tilt_azimuth_deg,
        )

    def world_to_pixel(self, points: np.ndarray):
        """Project world points (N, 3) into the image.

        Returns:
            u, v: pixel coordinates (float arrays).
            theta: zenith angle in the camera frame, in radians.
            visible: boolean array, True when the point is inside the lens field.
        """
        pts = np.atleast_2d(np.asarray(points, dtype=float))
        cam = pts @ self._world_to_cam.T
        horiz = np.hypot(cam[:, 0], cam[:, 1])
        theta = np.arctan2(horiz, cam[:, 2])
        azimuth = np.arctan2(cam[:, 0], cam[:, 1])
        alpha = azimuth - math.radians(self.yaw_deg)
        r = self.radius * theta / self.theta_max
        u = self.cx - r * np.sin(alpha)
        v = self.cy - r * np.cos(alpha)
        visible = theta <= self.theta_max
        return u, v, theta, visible

    def pixel_to_direction(self, u, v):
        """Convert pixel coordinates to world directions.

        Returns:
            azimuth_deg: compass bearing of the direction, 0 to 360.
            zenith_deg: angle from the vertical, in degrees.
        """
        u = np.asarray(u, dtype=float)
        v = np.asarray(v, dtype=float)
        dx = self.cx - u
        dy = self.cy - v
        r = np.hypot(dx, dy)
        theta = r / self.radius * self.theta_max
        alpha = np.arctan2(dx, dy) + math.radians(self.yaw_deg)
        cam = np.stack(
            [np.sin(theta) * np.sin(alpha), np.sin(theta) * np.cos(alpha), np.cos(theta)],
            axis=-1,
        )
        world = cam @ self._cam_to_world.T
        azimuth = np.degrees(np.arctan2(world[..., 0], world[..., 1])) % 360.0
        zenith = np.degrees(np.arctan2(np.hypot(world[..., 0], world[..., 1]), world[..., 2]))
        return azimuth, zenith

    def zenith_map(self) -> np.ndarray:
        """Return the zenith angle (degrees) of every pixel, ignoring tilt."""
        ys, xs = np.mgrid[0 : self.height, 0 : self.width]
        r = np.hypot(xs - self.cx, ys - self.cy)
        return np.degrees(r / self.radius * self.theta_max).astype(np.float32)
