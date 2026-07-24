import numpy as np

from app.ai.depth.camera_projection import unproject_depth_to_points
from app.ai.depth.ransac_plane import FittedPlane, fit_plane_ransac
from app.schemas.ai.depth import RoomDimensionEstimate, WallDistance
from app.schemas.ai.placement import Plane

# A plane counts as "floor" if its normal is within this many degrees of
# straight up/down - real floors are never perfectly level (device tilt,
# depth noise), so this tolerates a reasonable margin without misreading
# a shallow wall as a floor.
_FLOOR_NORMAL_MAX_TILT_DEGREES = 20.0


def _angle_from_vertical_degrees(normal: np.ndarray) -> float:
    up = np.array([0.0, 1.0, 0.0])
    cos_angle = np.clip(abs(np.dot(normal, up)), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_angle)))


def _project_to_2d(points: np.ndarray, plane: FittedPlane) -> np.ndarray:
    """Projects 3D inlier points onto the plane's own 2D coordinate
    frame, so we can compute a boundary/area without the plane's
    orientation getting in the way."""
    normal = plane.normal
    arbitrary = np.array([1.0, 0.0, 0.0]) if abs(normal[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u_axis = np.cross(normal, arbitrary)
    u_axis /= np.linalg.norm(u_axis)
    v_axis = np.cross(normal, u_axis)

    centered = points - plane.point
    u = centered @ u_axis
    v = centered @ v_axis
    return np.stack([u, v], axis=-1)


def _polygon_area(points_2d: np.ndarray) -> float:
    """Shoelace formula over the convex hull of the 2D inlier points -
    a real (if approximate, since it hulls rather than exactly bounds
    an irregular room shape) floor area estimate."""
    if len(points_2d) < 3:
        return 0.0
    try:
        from scipy.spatial import ConvexHull

        hull = ConvexHull(points_2d)
        hull_points = points_2d[hull.vertices]
    except ImportError:
        # scipy not installed - fall back to the points' bounding box,
        # which overestimates area but never crashes. Install scipy for
        # an accurate hull-based estimate.
        min_u, min_v = points_2d.min(axis=0)
        max_u, max_v = points_2d.max(axis=0)
        return float((max_u - min_u) * (max_v - min_v))

    x, y = hull_points[:, 0], hull_points[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))


def _fit_floor_candidate(points: np.ndarray) -> FittedPlane | None:
    """Fits a floor plane, restricting the RANSAC search to points in the
    lower portion of the cloud (by camera-relative height) before
    fitting. Floors are always the lowest surface in a room scan, so
    this height prior stops a wall or distant backdrop - which can
    easily have more raw point support than the floor, especially near
    the horizon - from winning the unconstrained global RANSAC search.
    """
    y_values = points[:, 1]
    cutoff = np.percentile(y_values, 40)  # bottom 40% of points by height
    candidates = points[y_values <= cutoff]
    if len(candidates) < 50:
        candidates = points  # too little data to filter usefully - fall back to everything

    plane = fit_plane_ransac(
        candidates,
        distance_threshold=0.03,
        min_inliers=max(1, min(200, len(candidates) // 4)),
    )
    if plane is None:
        return None
    if _angle_from_vertical_degrees(plane.normal) > _FLOOR_NORMAL_MAX_TILT_DEGREES:
        return None
    return plane


def _full_cloud_inlier_mask(plane: FittedPlane, points: np.ndarray, *, threshold: float = 0.03) -> np.ndarray:
    """RANSAC's own inlier_mask is only valid for the (possibly
    height-filtered) subset it was fit against. To exclude floor points
    from the full cloud (for wall extraction) or compute the floor's
    true boundary, re-test every point in the FULL cloud against the
    fitted plane directly."""
    return np.abs(plane.signed_distance(points)) < threshold


def extract_floor_plane(points: np.ndarray) -> Plane | None:
    plane = _fit_floor_candidate(points)
    if plane is None:
        return None

    full_mask = _full_cloud_inlier_mask(plane, points)
    points_2d = _project_to_2d(points[full_mask], plane)
    try:
        from scipy.spatial import ConvexHull

        hull = ConvexHull(points_2d)
        boundary = [tuple(p) for p in points_2d[hull.vertices]]
    except ImportError:
        boundary = [tuple(p) for p in points_2d]

    return Plane(
        point=tuple(plane.point.tolist()),
        normal=tuple(plane.normal.tolist()),
        kind="floor",
        boundary_points=boundary,
    )


def extract_wall_planes(
    points: np.ndarray, *, floor_inlier_mask: np.ndarray | None, max_walls: int = 4
) -> list[Plane]:
    """Iteratively fits planes to whatever points remain after removing
    the floor and any previously-found wall's inliers, keeping planes
    whose normal is roughly horizontal (i.e. vertical surfaces)."""
    remaining = points
    if floor_inlier_mask is not None:
        remaining = points[~floor_inlier_mask]

    walls: list[Plane] = []
    for _ in range(max_walls):
        if len(remaining) < 200:
            break
        candidate = fit_plane_ransac(remaining, distance_threshold=0.04, min_inliers=150)
        if candidate is None:
            break

        tilt_from_vertical_wall = 90.0 - _angle_from_vertical_degrees(candidate.normal)
        if tilt_from_vertical_wall > 20.0:
            # Not wall-like (too close to horizontal) - stop, since
            # remaining points are unlikely to yield more walls either.
            break

        points_2d = _project_to_2d(remaining[candidate.inlier_mask], candidate)
        try:
            from scipy.spatial import ConvexHull

            hull = ConvexHull(points_2d)
            boundary = [tuple(p) for p in points_2d[hull.vertices]]
        except ImportError:
            boundary = [tuple(p) for p in points_2d]

        walls.append(
            Plane(
                point=tuple(candidate.point.tolist()),
                normal=tuple(candidate.normal.tolist()),
                kind="wall",
                boundary_points=boundary,
            )
        )
        remaining = remaining[~candidate.inlier_mask]

    return walls


def estimate_room_dimensions(
    depth_map: np.ndarray, *, horizontal_fov_degrees: float = 60.0
) -> RoomDimensionEstimate:
    """Ties the whole plane-extraction stage together: unprojects the
    depth map to a point cloud, fits the floor and wall planes, and
    derives room width/length/height + free floor area from them.
    """
    points = unproject_depth_to_points(depth_map, horizontal_fov_degrees=horizontal_fov_degrees)

    if len(points) < 200:
        return RoomDimensionEstimate(
            estimated_width_m=0.0,
            estimated_length_m=0.0,
            estimated_height_m=0.0,
            wall_distances=[],
            free_floor_area_m2=0.0,
            confidence=0.0,
        )

    floor_fitted = _fit_floor_candidate(points)
    floor = extract_floor_plane(points)

    floor_full_mask = (
        _full_cloud_inlier_mask(floor_fitted, points) if floor_fitted is not None else None
    )
    walls = extract_wall_planes(points, floor_inlier_mask=floor_full_mask)

    if floor is not None:
        floor_area = _polygon_area(np.array(floor.boundary_points))
        boundary = np.array(floor.boundary_points)
        width_m = float(boundary[:, 0].max() - boundary[:, 0].min()) if len(boundary) else 0.0
        length_m = float(boundary[:, 1].max() - boundary[:, 1].min()) if len(boundary) else 0.0
    else:
        floor_area, width_m, length_m = 0.0, 0.0, 0.0

    # Height: vertical extent of the full point cloud (floor to ceiling),
    # not just wall-plane extent, since ceiling is rarely well-sampled.
    height_m = float(points[:, 1].max() - points[:, 1].min())

    wall_distances = [
        WallDistance(direction=f"wall_{i}", distance_m=float(np.linalg.norm(w.point)))
        for i, w in enumerate(walls)
    ]

    n_floor_points = int(floor_full_mask.sum()) if floor_full_mask is not None else 0
    confidence = min(1.0, n_floor_points / max(len(points), 1) * 2) if floor is not None else 0.0

    return RoomDimensionEstimate(
        estimated_width_m=round(width_m, 2),
        estimated_length_m=round(length_m, 2),
        estimated_height_m=round(height_m, 2),
        wall_distances=wall_distances,
        free_floor_area_m2=round(floor_area, 2),
        confidence=round(confidence, 2),
    )
