"""Frame sources: where the tracker gets its images from.

The tracker only needs ``read()``, which returns ``(time_s, grey_frame)`` or
``None`` at the end. This is what lets the same tracking code run on:

* the simulator (``velutrace.sim.SimSource``),
* a recorded video (:class:`VideoFileSource`),
* the real camera on the station (:class:`PiCameraSource`).
"""

from __future__ import annotations

import time
from typing import Protocol

import cv2
import numpy as np


class FrameSource(Protocol):
    """Anything that delivers timestamped grey frames."""

    def read(self) -> tuple[float, np.ndarray] | None: ...


class VideoFileSource:
    """Reads a video file; time comes from the frame rate stored in the file."""

    def __init__(self, path: str):
        self.capture = cv2.VideoCapture(path)
        self.fps = self.capture.get(cv2.CAP_PROP_FPS) or 30.0
        self.index = 0

    def read(self):
        ok, frame = self.capture.read()
        if not ok:
            return None
        t = self.index / self.fps
        self.index += 1
        grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        return t, grey


class PiCameraSource:
    """Live frames from a Raspberry Pi camera through Picamera2.

    Only works on a Raspberry Pi with the ``picamera2`` package installed.
    Exposure is fixed (short) so that fast insects stay sharp.
    """

    def __init__(self, width: int = 1088, height: int = 1088, exposure_us: int = 1000):
        from picamera2 import Picamera2  # imported here: not available on a PC

        self.camera = Picamera2()
        config = self.camera.create_video_configuration(main={"size": (width, height), "format": "YUV420"})
        self.camera.configure(config)
        self.camera.set_controls({"ExposureTime": exposure_us, "AeEnable": False})
        self.camera.start()
        self.t0 = time.monotonic()
        self.height = height

    def read(self):
        frame = self.camera.capture_array("main")
        return time.monotonic() - self.t0, frame[: self.height]  # Y (luminance) plane only
