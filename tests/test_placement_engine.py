import uuid

import numpy as np
import pytest

from app.ai.placement.placement_engine import (
    _footprint_corners,
    _points_in_convex_polygon,
    _polygon_overlap_area,
    build_transform_matrix,
    validate_placement,
)
from app.schemas.ai.detection import BoundingBox, DetectableClass, DetectedObject
from app.schemas.ai.placement import Plane


def test_build_transform_matrix_identity_at_zero_rotation() -> None:
    matrix = np.array(build_transform_matrix((1.0, 0.0, 2.0), rotation_deg=0.0, scale=1.0))
    expected = np.eye(4)
    expected[:3, 3] = [1.0, 0.0, 2.0]
    assert np.allclose(matrix, expected)


def test_build_transform_matrix_90_degree_rotation() -> None:
    matrix = np.array(build_transform_matrix((0.0, 0.0, 0.0), rotation_deg=90.0, scale=1.0))
    # A 90-degree rotation about Y should map the +x basis vector to +/-z.
    x_axis_after = matrix[:3, 0]
    assert np.allclose(x_axis_after, [0.0, 0.0, -1.0], atol=1e-6)


def test_build_transform_matrix_scale_applied() -> None:
    matrix = np.array(build_transform_matrix((0.0, 0.0, 0.0), rotation_deg=0.0, scale=2.0))
    assert matrix[0, 0] == pytest.approx(2.0)
    assert matrix[1, 1] == pytest.approx(2.0)
    assert matrix[2, 2] == pytest.approx(2.0)


def test_footprint_corners_axis_aligned() -> None:
    corners = _footprint_corners((0.0, 0.0), width_m=2.0, depth_m=1.0, rotation_deg=0.0)
    xs = sorted(corners[:, 0])
    zs = sorted(corners[:, 1])
    assert xs[0] == pytest.approx(-1.0) and xs[-1] == pytest.approx(1.0)
    assert zs[0] == pytest.approx(-0.5) and zs[-1] == pytest.approx(0.5)


def test_points_in_convex_polygon() -> None:
    square = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    points = np.array([[0, 0], [0.9, 0.9], [1.5, 0], [-2, -2]])
    inside = _points_in_convex_polygon(points, square)
    assert inside.tolist() == [True, True, False, False]


def test_polygon_overlap_area_identical_squares() -> None:
    square_a = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    square_b = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    overlap = _polygon_overlap_area(square_a, square_b)
    assert overlap == pytest.approx(4.0, rel=0.05)  # 2x2 square = area 4


def test_polygon_overlap_area_non_overlapping_squares() -> None:
    square_a = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    square_b = np.array([[10, 10], [12, 10], [12, 12], [10, 12]])
    overlap = _polygon_overlap_area(square_a, square_b)
    assert overlap == pytest.approx(0.0, abs=0.01)


def _room_floor(size_m: float = 5.0) -> Plane:
    half = size_m / 2
    return Plane(
        point=(0.0, -1.5, 0.0),
        normal=(0.0, 1.0, 0.0),
        kind="floor",
        boundary_points=[(-half, -half), (half, -half), (half, half), (-half, half)],
    )


def test_validate_placement_accepts_clear_open_floor() -> None:
    result = validate_placement(
        product_id=uuid.uuid4(),
        product_width_m=1.0,
        product_depth_m=1.0,
        desired_position_xz=(0.0, 0.0),
        desired_rotation_deg=0.0,
        floor_plane=_room_floor(),
        existing_objects=[],
        existing_object_positions_xz=[],
        existing_object_footprints_m=[],
    )
    assert result.is_valid is True
    assert result.rejection_reason is None
    assert result.collision.collides_with_index is None


def test_validate_placement_rejects_position_outside_floor_boundary() -> None:
    result = validate_placement(
        product_id=uuid.uuid4(),
        product_width_m=1.0,
        product_depth_m=1.0,
        desired_position_xz=(100.0, 100.0),  # way outside the 5x5m room
        desired_rotation_deg=0.0,
        floor_plane=_room_floor(),
        existing_objects=[],
        existing_object_positions_xz=[],
        existing_object_footprints_m=[],
    )
    assert result.is_valid is False
    assert "floor" in result.rejection_reason.lower()


def test_validate_placement_rejects_collision_with_existing_furniture() -> None:
    existing_sofa = DetectedObject(
        label=DetectableClass.SOFA,
        confidence=0.9,
        bbox=BoundingBox(x1=0, y1=0, x2=100, y2=100),
    )
    result = validate_placement(
        product_id=uuid.uuid4(),
        product_width_m=1.0,
        product_depth_m=1.0,
        desired_position_xz=(0.0, 0.0),  # same spot as the existing sofa below
        desired_rotation_deg=0.0,
        floor_plane=_room_floor(),
        existing_objects=[existing_sofa],
        existing_object_positions_xz=[(0.0, 0.0)],
        existing_object_footprints_m=[(1.5, 1.5)],
    )
    assert result.is_valid is False
    assert result.collision.collides_with_index == 0
    assert "overlaps" in result.rejection_reason.lower()


def test_validate_placement_accepts_when_far_from_existing_furniture() -> None:
    existing_sofa = DetectedObject(
        label=DetectableClass.SOFA,
        confidence=0.9,
        bbox=BoundingBox(x1=0, y1=0, x2=100, y2=100),
    )
    result = validate_placement(
        product_id=uuid.uuid4(),
        product_width_m=0.5,
        product_depth_m=0.5,
        desired_position_xz=(2.0, 2.0),  # far corner, away from the sofa at origin
        desired_rotation_deg=0.0,
        floor_plane=_room_floor(),
        existing_objects=[existing_sofa],
        existing_object_positions_xz=[(0.0, 0.0)],
        existing_object_footprints_m=[(1.0, 1.0)],
    )
    assert result.is_valid is True
    assert result.collision.collides_with_index is None


def test_validate_placement_rejects_door_blocking() -> None:
    existing_door = DetectedObject(
        label=DetectableClass.DOOR,
        confidence=0.85,
        bbox=BoundingBox(x1=0, y1=0, x2=50, y2=100),
    )
    result = validate_placement(
        product_id=uuid.uuid4(),
        product_width_m=1.0,
        product_depth_m=1.0,
        desired_position_xz=(0.0, 0.0),  # directly in front of the door
        desired_rotation_deg=0.0,
        floor_plane=_room_floor(),
        existing_objects=[existing_door],
        existing_object_positions_xz=[(0.0, 0.0)],
        existing_object_footprints_m=[(0.8, 0.2)],
    )
    assert result.is_valid is False
    assert result.collision.blocks_door is True
    assert "door" in result.rejection_reason.lower()
