"""
SAM2 (Segment Anything 2) segmentation for floor/wall/ceiling/furniture.

── Honest status: UNVERIFIED ──────────────────────────────────────────
No GPU and no network access to Meta's model hub in this sandbox, so
this has never actually been run. Written against the real `sam2`
package API (SAM2ImagePredictor), not invented - but treat it as a
first draft to smoke-test on your GPU machine.

── Setup required before this runs ────────────────────────────────────
SAM2 isn't a normal pip package with wheels on PyPI. Install it from
source and download a checkpoint:

    pip install "git+https://github.com/facebookresearch/sam2.git"
    mkdir -p app/ai/sam2/weights
    curl -L -o app/ai/sam2/weights/sam2.1_hiera_large.pt \
        https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt

Adjust SAM2_CHECKPOINT_PATH / SAM2_CONFIG_PATH in Settings if you use a
different checkpoint size (small/base_plus/large trade speed for
quality - large is what's assumed above).

── How this is used in the pipeline ───────────────────────────────────
SAM2 segments *regions*, not semantic classes - it has no idea what
"floor" means. This module prompts it with point/box hints derived from
the YOLO detections and simple heuristics (the bottom-center strip of
the image is almost always floor in a room-scan framing) to get masks,
then labels each returned mask using those same heuristics. This is a
reasonable, common pattern for "prompted SAM as a semantic segmenter"
but is inherently heuristic - it will misfire on unusual room framings
until validated on device.
"""

import time

import numpy as np

from app.core.config import get_settings
from app.schemas.ai.detection import DetectedObject
from app.schemas.ai.segmentation import RLEMask, SegmentationResult, SegmentedRegion, SurfaceLabel


def _mask_to_rle(mask: np.ndarray) -> RLEMask:
    """Converts a boolean (H, W) mask to COCO-style RLE, column-major,
    matching pycocotools.mask's convention so downstream consumers
    (or a re-import into pycocotools) interpret it correctly."""
    flat = mask.T.flatten()  # column-major (Fortran order) via transpose+flatten
    counts: list[int] = []
    current_value = False
    run_length = 0
    for value in flat:
        if value == current_value:
            run_length += 1
        else:
            counts.append(run_length)
            current_value = value
            run_length = 1
    counts.append(run_length)
    return RLEMask(size=(mask.shape[0], mask.shape[1]), counts=counts)


class Sam2Segmenter:
    def __init__(self, checkpoint_path: str | None = None, config_path: str | None = None, *, device: str | None = None):
        settings = get_settings()
        self.checkpoint_path = checkpoint_path or settings.SAM2_CHECKPOINT_PATH
        self.config_path = config_path or settings.SAM2_CONFIG_PATH
        self.device = device or settings.AI_DEVICE

        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        sam2_model = build_sam2(self.config_path, self.checkpoint_path, device=self.device)
        self._predictor = SAM2ImagePredictor(sam2_model)

    def segment(
        self, image: np.ndarray, detections: list[DetectedObject]
    ) -> SegmentationResult:
        """image: (H, W, 3) RGB uint8 array, same frame the detections
        were produced from."""
        height, width = image.shape[:2]
        start = time.perf_counter()

        self._predictor.set_image(image)
        regions: list[SegmentedRegion] = []

        # --- Furniture: one prompted mask per YOLO detection, using its
        # bounding box as the SAM2 box prompt. ---
        for i, det in enumerate(detections):
            box = np.array([det.bbox.x1, det.bbox.y1, det.bbox.x2, det.bbox.y2])
            masks, scores, _ = self._predictor.predict(box=box, multimask_output=False)
            mask, score = masks[0].astype(bool), float(scores[0])

            regions.append(
                SegmentedRegion(
                    label=SurfaceLabel.FURNITURE,
                    mask=_mask_to_rle(mask),
                    confidence=score,
                    area_px=int(mask.sum()),
                    linked_detection_index=i,
                )
            )

        # --- Floor: point-prompt the bottom-center of the frame, which
        # is floor in the overwhelming majority of room-scan framings. ---
        floor_point = np.array([[width // 2, int(height * 0.9)]])
        floor_label = np.array([1])
        masks, scores, _ = self._predictor.predict(
            point_coords=floor_point, point_labels=floor_label, multimask_output=False
        )
        regions.append(
            SegmentedRegion(
                label=SurfaceLabel.FLOOR,
                mask=_mask_to_rle(masks[0].astype(bool)),
                confidence=float(scores[0]),
                area_px=int(masks[0].sum()),
            )
        )

        # --- Walls: point-prompt left/right-center strips. ---
        for x_frac, _ in [(0.05, "left"), (0.95, "right")]:
            wall_point = np.array([[int(width * x_frac), height // 2]])
            wall_label = np.array([1])
            masks, scores, _ = self._predictor.predict(
                point_coords=wall_point, point_labels=wall_label, multimask_output=False
            )
            regions.append(
                SegmentedRegion(
                    label=SurfaceLabel.WALL,
                    mask=_mask_to_rle(masks[0].astype(bool)),
                    confidence=float(scores[0]),
                    area_px=int(masks[0].sum()),
                )
            )

        # --- Ceiling: point-prompt top-center strip. ---
        ceiling_point = np.array([[width // 2, int(height * 0.05)]])
        masks, scores, _ = self._predictor.predict(
            point_coords=ceiling_point, point_labels=np.array([1]), multimask_output=False
        )
        regions.append(
            SegmentedRegion(
                label=SurfaceLabel.CEILING,
                mask=_mask_to_rle(masks[0].astype(bool)),
                confidence=float(scores[0]),
                area_px=int(masks[0].sum()),
            )
        )

        inference_time_ms = (time.perf_counter() - start) * 1000
        return SegmentationResult(
            image_width=width,
            image_height=height,
            regions=regions,
            inference_time_ms=round(inference_time_ms, 2),
        )
