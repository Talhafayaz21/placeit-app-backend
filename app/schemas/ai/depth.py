from pydantic import BaseModel, Field


class DepthMapSummary(BaseModel):
    """We don't return the full dense depth map (H*W floats) over the API
    — that's megabytes per frame for no client benefit. This is the
    summary a client/other service actually needs; the dense map stays
    server-side, used only by plane extraction (see app/ai/depth/).
    """

    image_width: int
    image_height: int
    min_depth_m: float
    max_depth_m: float
    median_depth_m: float
    inference_time_ms: float


class WallDistance(BaseModel):
    direction: str = Field(description="e.g. 'front', 'left', 'right'")
    distance_m: float


class RoomDimensionEstimate(BaseModel):
    estimated_width_m: float
    estimated_length_m: float
    estimated_height_m: float
    wall_distances: list[WallDistance]
    free_floor_area_m2: float
    confidence: float = Field(
        ge=0.0, le=1.0, description="Heuristic confidence based on depth map coverage/variance"
    )
