import enum

from pydantic import BaseModel, Field


class DetectableClass(str, enum.Enum):
    """The fixed set of classes the room-scan YOLO model is trained/
    configured to detect. Mapped to COCO/Ultralytics class names where
    they overlap; furniture-specific classes assume a fine-tuned model
    (see app/ai/yolo/detector.py's module docstring)."""

    SOFA = "sofa"
    CHAIR = "chair"
    TABLE = "table"
    TELEVISION = "television"
    BED = "bed"
    CABINET = "cabinet"
    PLANT = "plant"
    WINDOW = "window"
    DOOR = "door"
    LAPTOP = "laptop"
    PERSON = "person"


class BoundingBox(BaseModel):
    x1: float = Field(description="Left edge, pixels")
    y1: float = Field(description="Top edge, pixels")
    x2: float = Field(description="Right edge, pixels")
    y2: float = Field(description="Bottom edge, pixels")

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)

    @property
    def area(self) -> float:
        return max(0.0, self.width) * max(0.0, self.height)


class DetectedObject(BaseModel):
    label: DetectableClass
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: BoundingBox
    track_id: int | None = Field(
        default=None, description="Stable ID across frames if called on a video stream"
    )


class DetectionResult(BaseModel):
    image_width: int
    image_height: int
    objects: list[DetectedObject]
    inference_time_ms: float
