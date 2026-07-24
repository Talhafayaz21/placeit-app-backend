import enum

from pydantic import BaseModel, Field


class SurfaceLabel(str, enum.Enum):
    FLOOR = "floor"
    WALL = "wall"
    CEILING = "ceiling"
    FURNITURE = "furniture"


class RLEMask(BaseModel):
    """COCO-style run-length encoding: `counts` alternates background/
    foreground run lengths in column-major order over a `size` = [h, w]
    grid. This is what pycocotools.mask / SAM2's mask_to_rle utilities
    natively produce, so the segmentation service can serialize masks
    straight from SAM2's output without re-encoding them.
    """

    size: tuple[int, int] = Field(description="[height, width] in pixels")
    counts: list[int]


class SegmentedRegion(BaseModel):
    label: SurfaceLabel
    mask: RLEMask
    confidence: float = Field(ge=0.0, le=1.0)
    area_px: int
    # Only populated for FURNITURE regions — links a mask back to the
    # YOLO detection it was seeded from.
    linked_detection_index: int | None = None


class SegmentationResult(BaseModel):
    image_width: int
    image_height: int
    regions: list[SegmentedRegion]
    inference_time_ms: float
