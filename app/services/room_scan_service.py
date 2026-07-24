from datetime import UTC, datetime

import numpy as np

from app.ai.depth.depth_estimator import DepthEstimator
from app.ai.depth.plane_extraction import estimate_room_dimensions
from app.ai.sam2.segmenter import Sam2Segmenter
from app.ai.yolo.detector import YoloDetector
from app.schemas.ai.room_scan import RoomScanResult


class RoomScanService:
    """Ties together the detect -> segment -> depth -> plane-extraction
    stages of the pipeline into the single POST /ai/scan-room call.

    Model instances are constructed lazily (on first use, not at import
    time or __init__) and cached on the instance, since loading YOLO/
    SAM2/Depth Anything V2 checkpoints is expensive - a router shouldn't
    pay that cost on every request if it can reuse one service instance
    across requests (see the singleton pattern in routers/ai.py).
    """

    def __init__(self) -> None:
        self._detector: YoloDetector | None = None
        self._segmenter: Sam2Segmenter | None = None
        self._depth_estimator: DepthEstimator | None = None

    @property
    def detector(self) -> YoloDetector:
        if self._detector is None:
            self._detector = YoloDetector()
        return self._detector

    @property
    def segmenter(self) -> Sam2Segmenter:
        if self._segmenter is None:
            self._segmenter = Sam2Segmenter()
        return self._segmenter

    @property
    def depth_estimator(self) -> DepthEstimator:
        if self._depth_estimator is None:
            self._depth_estimator = DepthEstimator()
        return self._depth_estimator

    def scan(self, image: np.ndarray, *, horizontal_fov_degrees: float = 60.0) -> RoomScanResult:
        detection = self.detector.detect(image)
        segmentation = self.segmenter.segment(image, detection.objects)

        relative_depth_map, depth_summary = self.depth_estimator.estimate(image)
        # NOTE: room_dimensions below is computed from the UNCALIBRATED
        # relative depth map - see the metric-scale warning in
        # app/ai/depth/depth_estimator.py's module docstring. Calibrate
        # with calibrate_to_metric() before trusting these numbers, once
        # a reference distance (device height, ARKit/ARCore metric depth,
        # etc.) is available from the client.
        room_dimensions = estimate_room_dimensions(
            relative_depth_map, horizontal_fov_degrees=horizontal_fov_degrees
        )

        return RoomScanResult(
            scanned_at=datetime.now(UTC),
            detection=detection,
            segmentation=segmentation,
            depth_summary=depth_summary,
            room_dimensions=room_dimensions,
        )


_room_scan_service_singleton: RoomScanService | None = None


def get_room_scan_service() -> RoomScanService:
    """FastAPI dependency - returns one shared RoomScanService per
    process so model weights load once, not per-request."""
    global _room_scan_service_singleton
    if _room_scan_service_singleton is None:
        _room_scan_service_singleton = RoomScanService()
    return _room_scan_service_singleton
