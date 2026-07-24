import uuid

from pydantic import BaseModel, Field


class Plane(BaseModel):
    """A planar surface in room coordinates (meters), defined by a point
    on the plane and its unit normal — the standard point-normal plane
    representation, which is what app/ai/placement/plane_extraction.py
    fits via RANSAC over the depth point cloud.
    """

    point: tuple[float, float, float]
    normal: tuple[float, float, float]
    kind: str = Field(description="'floor' or 'wall'")
    # Convex hull of the plane's extent in its own 2D coordinate frame,
    # used for point-in-polygon containment checks during placement.
    boundary_points: list[tuple[float, float]]


class PlacementCandidate(BaseModel):
    product_id: uuid.UUID
    position_m: tuple[float, float, float] = Field(description="x, y, z in room coordinates")
    rotation_deg: float = Field(description="Rotation about the vertical (y) axis")
    scale: float = Field(default=1.0, gt=0)


class CollisionCheck(BaseModel):
    collides_with_index: int | None = Field(
        default=None, description="Index into the room's existing detected objects, if any"
    )
    overlap_ratio: float = Field(ge=0.0, le=1.0, default=0.0)
    blocks_door: bool = False
    blocks_walkway: bool = False


class PlacementResult(BaseModel):
    candidate: PlacementCandidate
    is_valid: bool
    collision: CollisionCheck
    transform_matrix: list[list[float]] = Field(
        description="4x4 row-major transform matrix (translation + Y-axis "
        "rotation + uniform scale) for the AR renderer to apply to the "
        "furniture's 3D model."
    )
    rejection_reason: str | None = None


class PlacementRequest(BaseModel):
    product_id: uuid.UUID
    desired_position_m: tuple[float, float] = Field(description="x, z on the floor plane")
    desired_rotation_deg: float = 0.0
