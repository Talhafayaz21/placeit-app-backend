"""
Depth Anything V2 dense depth estimation.

── Honest status: UNVERIFIED ──────────────────────────────────────────
No GPU and no network access to HuggingFace Hub in this sandbox, so
this has never actually been run. Written against the real
`transformers` pipeline API for Depth Anything V2, not invented - but
treat it as a first draft to smoke-test on your GPU machine.

── Metric scale note ───────────────────────────────────────────────────
Depth Anything V2 (like most monocular depth models) predicts RELATIVE
depth by default - correct up-to-scale, not in real meters. The
"-hf" checkpoints on HuggingFace (e.g. depth-anything/Depth-Anything-V2-
Large-hf, the DEPTH_MODEL_ID default in Settings) output relative
depth. For the placement engine's metric reasoning (room dimensions in
meters, collision distances) to be correct, this needs to be converted
to metric depth using a known reference:

  - Best: use ARKit/ARCore's own LiDAR/depth API on-device when
    available (iPhone Pro models, some Android devices) - skip this
    module's monocular estimate entirely and use the device's own
    metric depth output.
  - Fallback: scale the relative depth map using a known real-world
    reference distance for at least one point (e.g. the camera height
    above the floor, entered by the user or assumed at ~1.2-1.5m), via
    `calibrate_to_metric()` below.

This module returns relative depth from the model directly; the
calibration step is separate and must be applied before
plane_extraction.estimate_room_dimensions produces trustworthy numbers.
"""

import time

import numpy as np

from app.core.config import get_settings
from app.schemas.ai.depth import DepthMapSummary


class DepthEstimator:
    def __init__(self, model_id: str | None = None, *, device: str | None = None):
        settings = get_settings()
        self.model_id = model_id or settings.DEPTH_MODEL_ID
        self.device = device or settings.AI_DEVICE

        from transformers import pipeline

        self._pipe = pipeline(
            task="depth-estimation",
            model=self.model_id,
            device=0 if self.device == "cuda" else -1,
        )

    def estimate(self, image: np.ndarray) -> tuple[np.ndarray, DepthMapSummary]:
        """image: (H, W, 3) RGB uint8 array. Returns the raw relative
        depth map (H, W) float array plus a summary - NOT yet
        calibrated to meters; see calibrate_to_metric() below."""
        from PIL import Image

        height, width = image.shape[:2]
        pil_image = Image.fromarray(image)

        start = time.perf_counter()
        result = self._pipe(pil_image)
        inference_time_ms = (time.perf_counter() - start) * 1000

        depth_map = np.array(result["depth"], dtype=np.float64)
        if depth_map.shape != (height, width):
            # The model may have processed at a different internal
            # resolution - resize the depth prediction back to the
            # original frame size so it aligns pixel-for-pixel with the
            # YOLO/SAM2 outputs from the same frame.
            depth_image = Image.fromarray(depth_map).resize((width, height), Image.BILINEAR)
            depth_map = np.array(depth_image, dtype=np.float64)

        summary = DepthMapSummary(
            image_width=width,
            image_height=height,
            min_depth_m=float(depth_map.min()),
            max_depth_m=float(depth_map.max()),
            median_depth_m=float(np.median(depth_map)),
            inference_time_ms=round(inference_time_ms, 2),
        )
        return depth_map, summary


def calibrate_to_metric(
    relative_depth_map: np.ndarray,
    *,
    reference_pixel: tuple[int, int],
    reference_distance_m: float,
) -> np.ndarray:
    """Rescales a relative depth map to approximate metric units, given
    one pixel whose real-world distance is known (e.g. the floor point
    directly below the camera, assumed at the camera's height above
    the floor). This is a simple single-point linear scale - it
    assumes the model's relative depth is correct up to a single global
    scale factor (true for most monocular depth models, including
    Depth Anything V2's relative-depth mode), not an affine (scale +
    offset) correction. If accuracy issues show up in practice, a
    least-squares fit against multiple known reference points (e.g.
    ARKit sparse feature points, if available) would be more robust
    than this single-point version.
    """
    row, col = reference_pixel
    reference_relative_value = relative_depth_map[row, col]
    if reference_relative_value <= 0:
        raise ValueError("Reference pixel has non-positive relative depth - can't calibrate from it.")

    scale_factor = reference_distance_m / reference_relative_value
    return relative_depth_map * scale_factor
