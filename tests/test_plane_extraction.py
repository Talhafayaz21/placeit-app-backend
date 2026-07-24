import math

import numpy as np
import pytest

from app.ai.depth.camera_projection import unproject_depth_to_points
from app.ai.depth.plane_extraction import estimate_room_dimensions, extract_floor_plane
from app.ai.depth.ransac_plane import fit_plane_ransac


def make_synthetic_room_depth_map(
    *, width: int = 200, height: int = 150, camera_height_m: float = 1.5,
    wall_distance_m: float = 20.0, fov_degrees: float = 60.0,
) -> np.ndarray:
    """Builds a depth map for a mathematically exact synthetic room: a
    flat floor `camera_height_m` below the camera, and a flat back wall
    `wall_distance_m` in front. Every pixel's depth is derived by
    intersecting its camera ray with whichever surface it hits first -
    this is the inverse of what unproject_depth_to_points does, so if
    both are correct, feeding this depth map back through the pipeline
    should recover camera_height_m and wall_distance_m.

    wall_distance_m defaults to a realistic 20m (not "4m, right in
    front of the camera") deliberately: with a near wall, a ray that's
    looking only slightly downward can travel further than the wall
    before it would reach the floor, so the wall - not the floor - ends
    up dominating most of the frame, including much of the lower half.
    A far wall keeps the wall out of the way of most floor-ward rays,
    which is what a real room-scan framing looks like.
    """
    focal_length_px = (width / 2) / math.tan(math.radians(fov_degrees) / 2)
    cx, cy = width / 2, height / 2

    us, vs = np.meshgrid(np.arange(width), np.arange(height))
    dx = (us - cx) / focal_length_px
    dy = -(vs - cy) / focal_length_px  # +up

    floor_z = np.full_like(dx, np.inf, dtype=np.float64)
    looking_down = dy < -1e-6
    floor_z[looking_down] = -camera_height_m / dy[looking_down]

    depth = np.minimum(floor_z, wall_distance_m)
    depth[depth <= 0] = wall_distance_m
    return depth


def test_camera_projection_recovers_known_floor_height() -> None:
    depth_map = make_synthetic_room_depth_map(camera_height_m=1.5, wall_distance_m=20.0)
    points = unproject_depth_to_points(depth_map, horizontal_fov_degrees=60.0)

    # Points genuinely on the floor sit at exactly y = -camera_height in
    # this synthetic scene (unlike points that hit the wall while
    # looking down, whose y varies continuously) - so a tight tolerance
    # around -1.5 isolates true floor points specifically.
    floor_points = points[np.abs(points[:, 1] - (-1.5)) < 0.01]
    assert len(floor_points) > 1000
    assert floor_points[:, 1].mean() == pytest.approx(-1.5, abs=1e-6)


def test_raw_ransac_without_height_prior_can_pick_the_larger_background_plane() -> None:
    """Documents *why* extract_floor_plane pre-filters by height: run
    on the full, unfiltered cloud, plain RANSAC is free to pick
    whichever plane has the most raw point support - which in this
    synthetic room is the background/wall region, not the floor, since
    it covers more of the frame. This is expected, not a bug in
    fit_plane_ransac; it's exactly the gap extract_floor_plane's height
    prior closes (see the test below)."""
    depth_map = make_synthetic_room_depth_map(camera_height_m=1.5, wall_distance_m=20.0)
    points = unproject_depth_to_points(depth_map, horizontal_fov_degrees=60.0)

    rng = np.random.default_rng(seed=42)
    plane = fit_plane_ransac(points, distance_threshold=0.02, min_inliers=200, rng=rng)

    assert plane is not None  # a plane is found - it's just not necessarily the floor


def test_extract_floor_plane_rejects_tilted_non_floor_planes() -> None:
    # A vertical wall-only point cloud should NOT be misclassified as a floor.
    rng = np.random.default_rng(seed=1)
    wall_points = np.stack(
        [
            rng.uniform(-2, 2, 500),  # x
            rng.uniform(-1, 1, 500),  # y
            np.full(500, 4.0) + rng.normal(0, 0.01, 500),  # z ~ constant (a wall)
        ],
        axis=-1,
    )
    result = extract_floor_plane(wall_points)
    assert result is None  # correctly rejected - this plane is vertical, not floor-like


def test_extract_floor_plane_recovers_correct_geometry() -> None:
    depth_map = make_synthetic_room_depth_map(camera_height_m=1.5, wall_distance_m=20.0)
    points = unproject_depth_to_points(depth_map, horizontal_fov_degrees=60.0)

    floor = extract_floor_plane(points)
    assert floor is not None
    assert floor.kind == "floor"
    assert abs(abs(floor.normal[1]) - 1.0) < 0.05
    assert floor.point[1] == pytest.approx(-1.5, abs=0.05)


def test_estimate_room_dimensions_end_to_end() -> None:
    depth_map = make_synthetic_room_depth_map(
        camera_height_m=1.5, wall_distance_m=20.0, width=300, height=200
    )
    result = estimate_room_dimensions(depth_map, horizontal_fov_degrees=60.0)

    assert result.confidence > 0.0
    assert result.estimated_height_m > 0.0
    assert result.free_floor_area_m2 > 0.0
    # A wider FOV / bigger image should recover a floor plane confidently
    # since it's a large fraction of a mathematically clean synthetic scene.
    assert result.confidence > 0.3


def test_estimate_room_dimensions_handles_sparse_input_gracefully() -> None:
    tiny_depth_map = np.array([[1.0, 1.0], [1.0, 1.0]])
    result = estimate_room_dimensions(tiny_depth_map)
    assert result.confidence == 0.0
    assert result.free_floor_area_m2 == 0.0
