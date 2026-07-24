from datetime import datetime

from pydantic import BaseModel, Field

from app.schemas.ai.depth import DepthMapSummary, RoomDimensionEstimate
from app.schemas.ai.detection import DetectionResult
from app.schemas.ai.segmentation import SegmentationResult


class RoomScanResult(BaseModel):
    """The full output of POST /ai/scan-room: detection + segmentation +
    depth/dimensions in one payload. This is what gets stored in
    SavedDesign.scan_result (as JSONB) so a saved design can be
    inspected/re-rendered later without re-running inference.
    """

    scanned_at: datetime
    detection: DetectionResult
    segmentation: SegmentationResult
    depth_summary: DepthMapSummary
    room_dimensions: RoomDimensionEstimate

    @property
    def furniture_labels(self) -> list[str]:
        return [obj.label.value for obj in self.detection.objects]


class RoomScanRequest(BaseModel):
    """Metadata accompanying the uploaded frame (sent as multipart form
    fields alongside the image file) - the image itself is a separate
    UploadFile parameter on the router, not part of this JSON body.
    """

    session_id: str | None = Field(
        default=None, description="Client-generated ID grouping frames from one AR session"
    )
    device_fov_degrees: float | None = Field(
        default=None, description="Camera field of view, improves depth-to-metric scaling if known"
    )
