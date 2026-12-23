"""velutrace.station: measures the departure bearings of insects seen by an upward-looking fisheye camera."""

from .analysis import AnalysisConfig, DepartureLog, classify_track, find_directions
from .camera import FisheyeCamera
from .detector import Detector, DetectorConfig
from .tracker import Tracker, TrackerConfig


class SkyTracker:
    """Detector + tracker + classifier, fed one frame at a time.

    This is the whole on-station pipeline for the sky camera. It does not know
    whether frames come from the simulator, a file or the real camera.
    """

    def __init__(self, camera: FisheyeCamera, detector_cfg=None, tracker_cfg=None, analysis_cfg=None):
        self.camera = camera
        self.detector = Detector(camera.width, camera.height, camera.zenith_map(), detector_cfg)
        self.tracker = Tracker(tracker_cfg)
        self.analysis_cfg = analysis_cfg or AnalysisConfig()
        self.log = DepartureLog(self.analysis_cfg)
        self.last_detections = []

    def set_yaw(self, yaw_deg: float) -> None:
        """Use a new camera yaw (after a calibration) for all later tracks."""
        self.camera = self.camera.with_yaw(yaw_deg)

    def process(self, t: float, frame) -> list:
        """Process one frame. Returns ``(track, summary, departure)`` for each track that ended."""
        self.last_detections = self.detector.process(frame)
        return self._close(self.tracker.update(t, self.last_detections))

    def finish(self) -> list:
        """End all open tracks."""
        return self._close(self.tracker.flush())

    def _close(self, tracks) -> list:
        results = []
        for track in tracks:
            summary = classify_track(track, self.camera, self.analysis_cfg)
            departure = self.log.add(track, summary)
            results.append((track, summary, departure))
        return results


__all__ = [
    "AnalysisConfig", "DepartureLog", "Detector", "DetectorConfig", "FisheyeCamera",
    "SkyTracker", "Tracker", "TrackerConfig", "classify_track", "find_directions",
]
