import uuid

from sqlalchemy.orm import Session

from app.ai.placement.placement_engine import validate_placement
from app.middleware.error_handler import NotFoundError, ValidationAppError
from app.repositories.product_repository import ProductRepository
from app.schemas.ai.placement import PlacementRequest, PlacementResult, Plane
from app.schemas.ai.room_scan import RoomScanResult


class PlacementService:
    """The "Placement Engine" stage exposed as a service: given an
    already-computed RoomScanResult (from RoomScanService) and a
    product from the catalog, decides whether a proposed placement is
    valid - fits on the floor, doesn't collide with existing furniture,
    doesn't block a door.

    ── Known gap, stated plainly ──────────────────────────────────────
    The room scan only gives us pixel bounding boxes + a relative depth
    map for existing objects, not their metric floor position directly.
    A complete implementation would back-project each detection's bbox
    center through the (calibrated) depth map, the same way
    camera_projection.unproject_depth_to_points does for the whole
    frame, to get a real (x, z) position and footprint per existing
    object. That per-object back-projection is NOT implemented yet -
    existing objects are passed through below with a fixed placeholder
    position/footprint, so collision checking runs end-to-end but is
    NOT yet trustworthy against real existing furniture. This is the
    next thing to build here, before relying on collision rejection in
    production.
    """

    def __init__(self, db: Session):
        self.db = db
        self.products = ProductRepository(db)

    def validate(
        self, request: PlacementRequest, room_scan: RoomScanResult, floor_plane: Plane
    ) -> PlacementResult:
        product = self.products.get_by_id(request.product_id)
        if product is None:
            raise NotFoundError("Product not found.")

        if not floor_plane.boundary_points:
            raise ValidationAppError(
                "Room scan has no floor plane - re-scan the room before placing furniture.",
                code="no_floor_plane",
            )

        existing_objects = room_scan.detection.objects
        # Placeholder positions/footprints - see class docstring.
        existing_positions_xz = [(0.0, 0.0) for _ in existing_objects]
        existing_footprints_m = [(0.5, 0.5) for _ in existing_objects]

        return validate_placement(
            product_id=product.id,
            product_width_m=float(product.width_m),
            product_depth_m=float(product.depth_m),
            desired_position_xz=request.desired_position_m,
            desired_rotation_deg=request.desired_rotation_deg,
            floor_plane=floor_plane,
            existing_objects=existing_objects,
            existing_object_positions_xz=existing_positions_xz,
            existing_object_footprints_m=existing_footprints_m,
        )
