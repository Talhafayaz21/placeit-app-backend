import math

import numpy as np


def unproject_depth_to_points(
    depth_map: np.ndarray,
    *,
    horizontal_fov_degrees: float = 60.0,
) -> np.ndarray:
    """Converts a dense depth map (H, W) in meters into an (N, 3) point
    cloud in camera coordinates, using a pinhole camera model.

    Camera coordinate convention: +x right, +y up, +z forward (away from
    the camera) - so floor points end up with the most negative y, and
    "forward" distance is z.

    horizontal_fov_degrees: the capturing device's horizontal field of
    view. On a real device this should come from ARKit/ARCore's camera
    intrinsics (passed in via RoomScanRequest.device_fov_degrees) rather
    than assumed, since it directly scales the metric accuracy of every
    downstream measurement (room dimensions, placement distances). 60°
    is a reasonable default for a typical phone rear camera if intrinsics
    aren't available.
    """
    height, width = depth_map.shape
    focal_length_px = (width / 2) / math.tan(math.radians(horizontal_fov_degrees) / 2)
    cx, cy = width / 2, height / 2

    us, vs = np.meshgrid(np.arange(width), np.arange(height))
    z = depth_map.astype(np.float64)

    x = (us - cx) * z / focal_length_px
    # Image v increases downward; camera y increases upward, so flip.
    y = -(vs - cy) * z / focal_length_px

    points = np.stack([x, y, z], axis=-1).reshape(-1, 3)
    # Drop invalid depth (zero/negative = no reading).
    return points[points[:, 2] > 0]
