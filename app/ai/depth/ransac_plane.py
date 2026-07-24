from dataclasses import dataclass

import numpy as np


@dataclass
class FittedPlane:
    point: np.ndarray  # (3,) a point on the plane
    normal: np.ndarray  # (3,) unit normal
    inlier_mask: np.ndarray  # (N,) bool mask into the original point array

    def signed_distance(self, points: np.ndarray) -> np.ndarray:
        return (points - self.point) @ self.normal


def fit_plane_ransac(
    points: np.ndarray,
    *,
    distance_threshold: float = 0.03,
    n_iterations: int = 300,
    min_inliers: int = 50,
    rng: np.random.Generator | None = None,
) -> FittedPlane | None:
    """Fits a plane to `points` (N, 3) via RANSAC: repeatedly sample 3
    random points, form the plane through them, count inliers within
    `distance_threshold` meters, and keep the best-scoring plane.

    Returns None if fewer than `min_inliers` points support the best
    candidate plane found (e.g. the point cloud is too sparse/noisy).
    This is a from-scratch, dependency-free implementation (no
    Open3D/PCL) so it has zero extra install footprint beyond numpy.
    """
    if rng is None:
        rng = np.random.default_rng()

    n_points = points.shape[0]
    if n_points < 3:
        return None

    best_inlier_count = -1
    best_plane: FittedPlane | None = None

    for _ in range(n_iterations):
        sample_idx = rng.choice(n_points, size=3, replace=False)
        p0, p1, p2 = points[sample_idx]

        v1, v2 = p1 - p0, p2 - p0
        normal = np.cross(v1, v2)
        norm_length = np.linalg.norm(normal)
        if norm_length < 1e-8:
            continue  # degenerate (collinear) sample

        normal = normal / norm_length
        distances = np.abs((points - p0) @ normal)
        inlier_mask = distances < distance_threshold
        inlier_count = int(inlier_mask.sum())

        if inlier_count > best_inlier_count:
            best_inlier_count = inlier_count
            best_plane = FittedPlane(point=p0, normal=normal, inlier_mask=inlier_mask)

    if best_plane is None or best_inlier_count < min_inliers:
        return None

    # Refit using all inliers (not just the 3 sample points) via SVD for
    # a more stable final plane, then re-orient the normal to match the
    # RANSAC sample's orientation (least-squares normals have a sign
    # ambiguity - SVD alone can't tell "floor facing up" from "facing down").
    inlier_points = points[best_plane.inlier_mask]
    centroid = inlier_points.mean(axis=0)
    centered = inlier_points - centroid
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    refined_normal = vh[-1]
    if np.dot(refined_normal, best_plane.normal) < 0:
        refined_normal = -refined_normal

    return FittedPlane(
        point=centroid,
        normal=refined_normal / np.linalg.norm(refined_normal),
        inlier_mask=best_plane.inlier_mask,
    )
