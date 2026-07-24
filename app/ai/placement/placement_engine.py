import uuid

import numpy as np

from app.schemas.ai.detection import DetectedObject
from app.schemas.ai.placement import CollisionCheck, Plane, PlacementCandidate, PlacementResult


def build_transform_matrix(
    position_m: tuple[float, float, float], rotation_deg: float, scale: float
) -> list[list[float]]:
    """Builds a 4x4 row-major transform matrix combining translation,
    rotation about the vertical (Y) axis, and uniform scale - the
    standard model matrix an AR renderer (SceneKit/Filament/etc.) applies
    to place a 3D asset in the scene.
    """
    theta = np.radians(rotation_deg)
    cos_t, sin_t = np.cos(theta), np.sin(theta)

    rotation_scale = np.array(
        [
            [cos_t * scale, 0, sin_t * scale],
            [0, scale, 0],
            [-sin_t * scale, 0, cos_t * scale],
        ]
    )

    matrix = np.eye(4)
    matrix[:3, :3] = rotation_scale
    matrix[:3, 3] = position_m
    return matrix.tolist()


def _footprint_corners(
    center_xz: tuple[float, float], width_m: float, depth_m: float, rotation_deg: float
) -> np.ndarray:
    """Returns the 4 corners (in the x-z floor plane) of a product's
    rotated rectangular footprint, for overlap testing."""
    hw, hd = width_m / 2, depth_m / 2
    local_corners = np.array([[-hw, -hd], [hw, -hd], [hw, hd], [-hw, hd]])

    theta = np.radians(rotation_deg)
    rotation = np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]])
    return local_corners @ rotation.T + np.array(center_xz)


def _polygon_overlap_area(poly_a: np.ndarray, poly_b: np.ndarray) -> float:
    """Approximates overlap between two convex quadrilaterals using a
    coarse grid-sampling method rather than exact polygon clipping
    (Sutherland-Hodgman), trading a little precision for much simpler,
    dependency-free code. Accurate enough for a "does this collide"
    check; for pixel-perfect overlap percentages, swap in Shapely.
    """
    all_points = np.vstack([poly_a, poly_b])
    min_xy, max_xy = all_points.min(axis=0), all_points.max(axis=0)
    if np.any(max_xy - min_xy < 1e-6):
        return 0.0

    grid_n = 40
    xs = np.linspace(min_xy[0], max_xy[0], grid_n)
    zs = np.linspace(min_xy[1], max_xy[1], grid_n)
    grid_x, grid_z = np.meshgrid(xs, zs)
    sample_points = np.stack([grid_x.ravel(), grid_z.ravel()], axis=-1)

    in_a = _points_in_convex_polygon(sample_points, poly_a)
    in_b = _points_in_convex_polygon(sample_points, poly_b)
    overlap_fraction = np.mean(in_a & in_b)

    cell_area = (max_xy[0] - min_xy[0]) / grid_n * (max_xy[1] - min_xy[1]) / grid_n
    return float(overlap_fraction * len(sample_points) * cell_area)


def _points_in_convex_polygon(points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Vectorized point-in-convex-polygon test via the cross-product
    sign method: for a convex polygon (in either winding order), a
    point is inside iff the cross product of each edge with the vector
    to that point has the same sign for every edge."""
    n = len(polygon)
    if n < 3:
        return np.zeros(len(points), dtype=bool)

    signs = np.zeros((len(points), n))
    for i in range(n):
        p1, p2 = polygon[i], polygon[(i + 1) % n]
        edge = p2 - p1
        to_point = points - p1
        cross = edge[0] * to_point[:, 1] - edge[1] * to_point[:, 0]
        signs[:, i] = np.sign(cross)

    return np.all(signs >= 0, axis=1) | np.all(signs <= 0, axis=1)


def check_collision(
    candidate_footprint: np.ndarray,
    existing_objects: list[DetectedObject],
    existing_object_positions_xz: list[tuple[float, float]],
    existing_object_footprints_m: list[tuple[float, float]],
) -> CollisionCheck:
    """Tests a candidate placement's footprint against every existing
    detected object's estimated footprint on the floor plane.

    existing_object_positions_xz / existing_object_footprints_m are
    parallel lists to existing_objects (position and approximate
    width/depth in meters, derived from the detection + depth stage) -
    the detection schema itself only carries pixel bounding boxes, not
    metric size, so callers (the orchestrating service) pass the
    depth-derived metric estimates alongside it.
    """
    best_overlap = 0.0
    collision_index: int | None = None

    for i, (pos_xz, (obj_w, obj_d)) in enumerate(
        zip(existing_object_positions_xz, existing_object_footprints_m, strict=True)
    ):
        other_footprint = _footprint_corners(pos_xz, obj_w, obj_d, rotation_deg=0.0)
        overlap_area = _polygon_overlap_area(candidate_footprint, other_footprint)
        candidate_area = _polygon_area_shoelace(candidate_footprint)
        overlap_ratio = overlap_area / candidate_area if candidate_area > 0 else 0.0

        if overlap_ratio > best_overlap:
            best_overlap = overlap_ratio
            collision_index = i

    blocks_door = any(
        obj.label.value == "door" and best_overlap > 0.05 for obj in existing_objects
    )

    return CollisionCheck(
        collides_with_index=collision_index if best_overlap > 0.1 else None,
        overlap_ratio=round(best_overlap, 3),
        blocks_door=blocks_door,
        blocks_walkway=False,  # see placement_service.py for the walkway-clearance check,
        # which needs the full free-floor-area polygon, not just pairwise
        # object overlap, so it's computed one level up rather than here.
    )


def _polygon_area_shoelace(points: np.ndarray) -> float:
    x, y = points[:, 0], points[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))


def validate_placement(
    product_id: uuid.UUID,
    *,
    product_width_m: float,
    product_depth_m: float,
    desired_position_xz: tuple[float, float],
    desired_rotation_deg: float,
    floor_plane: Plane,
    existing_objects: list[DetectedObject],
    existing_object_positions_xz: list[tuple[float, float]],
    existing_object_footprints_m: list[tuple[float, float]],
) -> PlacementResult:
    """Ties footprint computation, floor-boundary containment, and
    collision detection together into a single valid/invalid decision -
    the "Placement Engine" stage of the pipeline.
    """
    candidate = PlacementCandidate(
        product_id=product_id,
        position_m=(desired_position_xz[0], floor_plane.point[1], desired_position_xz[1]),
        rotation_deg=desired_rotation_deg,
    )

    footprint = _footprint_corners(
        desired_position_xz, product_width_m, product_depth_m, desired_rotation_deg
    )

    floor_boundary = np.array(floor_plane.boundary_points)
    corners_inside = _points_in_convex_polygon(footprint, floor_boundary)
    fully_on_floor = bool(np.all(corners_inside)) if len(floor_boundary) >= 3 else True

    collision = check_collision(
        footprint, existing_objects, existing_object_positions_xz, existing_object_footprints_m
    )

    transform = build_transform_matrix(candidate.position_m, candidate.rotation_deg, candidate.scale)

    if not fully_on_floor:
        return PlacementResult(
            candidate=candidate,
            is_valid=False,
            collision=collision,
            transform_matrix=transform,
            rejection_reason="Placement extends outside the detected floor area.",
        )
    if collision.blocks_door:
        return PlacementResult(
            candidate=candidate,
            is_valid=False,
            collision=collision,
            transform_matrix=transform,
            rejection_reason="Placement blocks a doorway.",
        )
    if collision.collides_with_index is not None:
        return PlacementResult(
            candidate=candidate,
            is_valid=False,
            collision=collision,
            transform_matrix=transform,
            rejection_reason="Overlaps with existing furniture.",
        )

    return PlacementResult(
        candidate=candidate,
        is_valid=True,
        collision=collision,
        transform_matrix=transform,
        rejection_reason=None,
    )
