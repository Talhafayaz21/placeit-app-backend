"""
YOLO furniture/room-object detector, with optional ByteTrack tracking
for consecutive frames from an AR camera session.

── Honest status: UNVERIFIED ──────────────────────────────────────────
This sandbox has no GPU and no network access to Ultralytics' model
hub, so this module has never actually been run. It's written against
the real `ultralytics` package API (not invented), but treat it as a
first draft to smoke-test on your GPU machine, not as proven-working
code.

── Model/class-mapping note ────────────────────────────────────────────
Stock YOLO11 (trained on COCO) recognizes "chair", "couch" (not "sofa"),
"tv" (not "television"), "bed", "laptop", "person" out of the box -
but COCO has no classes for "cabinet", "plant", "window", or "door".
To detect the full class list this app's schema defines
(DetectableClass in app/schemas/ai/detection.py), you need one of:

  1. Fine-tune YOLO11 on a furniture/interior dataset that includes
     those classes (e.g. a subset of Open Images, which has door/window/
     cabinet/houseplant categories), and point YOLO_WEIGHTS_PATH at the
     resulting .pt file (see app/ai/yolo/train.py), OR
  2. Run stock YOLO11 for the COCO-overlapping classes and a second,
     separate model/heuristic for the rest.

This module assumes option 1 (a fine-tuned checkpoint whose class names
match DetectableClass exactly) - _COCO_TO_DETECTABLE below is provided
as a fallback mapping ONLY for testing against a stock COCO checkpoint
during development, not for production class coverage.

── Usage ───────────────────────────────────────────────────────────────
    detector = YoloDetector()
    result = detector.detect(image)              # single frame, no tracking
    result = detector.track(image, persist=True)  # call once per AR frame;
                                                    # track_id stays stable
                                                    # across calls as long as
                                                    # the same object stays
                                                    # visible
"""

import time
from pathlib import Path

import numpy as np

from app.core.config import get_settings
from app.schemas.ai.detection import BoundingBox, DetectableClass, DetectedObject, DetectionResult

CLASS_MAPPING = {
    "Bed": DetectableClass.BED,
    "Bookcase": DetectableClass.CABINET,
    "Cabinet": DetectableClass.CABINET,
    "Chair": DetectableClass.CHAIR,
    "Chest of drawers": DetectableClass.CABINET,
    "Infant bed": DetectableClass.BED,
    "Sofa bed": DetectableClass.SOFA,
    "Stool": DetectableClass.CHAIR,
    "Table": DetectableClass.TABLE,
    "Wardrobe": DetectableClass.CABINET,
}


def map_class_name(class_name: str) -> DetectableClass | None:
    # 1. Exact match in CLASS_MAPPING keys
    if class_name in CLASS_MAPPING:
        return CLASS_MAPPING[class_name]

    # 2. Case-insensitive key match in CLASS_MAPPING
    for k, v in CLASS_MAPPING.items():
        if k.lower() == class_name.lower():
            return v

    # 3. Direct match with DetectableClass values (case-insensitive)
    try:
        return DetectableClass(class_name.lower())
    except ValueError:
        pass

    # 4. Fallback COCO mapping
    COCO_FALLBACK = {
        "couch": DetectableClass.SOFA,
        "tv": DetectableClass.TELEVISION,
        "dining table": DetectableClass.TABLE,
        "potted plant": DetectableClass.PLANT,
    }
    return COCO_FALLBACK.get(class_name.lower())


class YoloDetector:
    def __init__(self, weights_path: str | None = None, *, device: str | None = None):
        settings = get_settings()
        weights_path = weights_path or settings.YOLO_WEIGHTS_PATH
        self.device = device or settings.AI_DEVICE

        if not Path(weights_path).exists():
            raise FileNotFoundError(
                f"YOLO weights not found at {weights_path}. Train a YOLO11 "
                "checkpoint on the furniture class list (see app/ai/yolo/train.py "
                "and this module's docstring) and place it there, or update "
                "YOLO_WEIGHTS_PATH."
            )

        from ultralytics import YOLO

        self._model = YOLO(weights_path)
        self._model.to(self.device)

    def detect(self, image: np.ndarray, *, confidence_threshold: float = 0.4) -> DetectionResult:
        """Single-frame detection, no tracking. image: an (H, W, 3) RGB
        uint8 array (e.g. from cv2.imread, after converting BGR->RGB,
        or from PIL via np.array)."""
        start = time.perf_counter()
        results = self._model.predict(
            source=image, conf=confidence_threshold, device=self.device, verbose=False,
        )
        inference_time_ms = (time.perf_counter() - start) * 1000
        return self._parse_results(results, image, inference_time_ms)

    def track(
        self, image: np.ndarray, *, confidence_threshold: float = 0.4, persist: bool = True
    ) -> DetectionResult:
        """Detection + ByteTrack tracking for one frame in a sequence.
        Call this once per incoming AR camera frame (not per video
        file - the mobile app streams frames one at a time, so we
        track frame-by-frame with persist=True rather than pointing
        model.track() at a pre-recorded video path).

        track_id on each DetectedObject stays stable across calls for
        as long as ByteTrack can keep re-associating the same object;
        it resets if the object leaves frame and comes back, or after
        `reset_tracking()` is called.
        """
        start = time.perf_counter()
        results = self._model.track(
            source=image,
            conf=confidence_threshold,
            device=self.device,
            persist=persist,
            tracker="bytetrack.yaml",
            verbose=False,
        )
        inference_time_ms = (time.perf_counter() - start) * 1000
        return self._parse_results(results, image, inference_time_ms)

    def reset_tracking(self) -> None:
        """Clears ByteTrack's internal track history - call this when
        starting a new AR session so track IDs don't carry over from a
        previous, unrelated scan."""
        if hasattr(self._model, "predictor") and self._model.predictor is not None:
            self._model.predictor.trackers = None

    def benchmark(self, image: np.ndarray, *, n_runs: int = 50, warmup_runs: int = 5) -> dict:
        """Runs `detect()` repeatedly on the same image to measure
        steady-state inference latency, discarding `warmup_runs` calls
        first (the first few calls on a GPU are slower due to CUDA
        kernel compilation/caching warmup, and would skew the average).
        """
        for _ in range(warmup_runs):
            self.detect(image)

        timings_ms = []
        for _ in range(n_runs):
            result = self.detect(image)
            timings_ms.append(result.inference_time_ms)

        timings = np.array(timings_ms)
        return {
            "n_runs": n_runs,
            "mean_ms": float(timings.mean()),
            "median_ms": float(np.median(timings)),
            "p95_ms": float(np.percentile(timings, 95)),
            "min_ms": float(timings.min()),
            "max_ms": float(timings.max()),
            "fps": round(1000.0 / timings.mean(), 2) if timings.mean() > 0 else 0.0,
        }

    def _parse_results(self, results, image: np.ndarray, inference_time_ms: float) -> DetectionResult:
        height, width = image.shape[:2]
        objects: list[DetectedObject] = []

        if results:
            result = results[0]
            class_names = result.names
            for box in result.boxes:
                class_name = class_names[int(box.cls.item())]
                label = map_class_name(class_name)
                if label is None:
                    continue  # class not in our recognized furniture/room-object set

                x1, y1, x2, y2 = box.xyxy[0].tolist()
                objects.append(
                    DetectedObject(
                        label=label,
                        confidence=float(box.conf.item()),
                        bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
                        track_id=int(box.id.item()) if box.id is not None else None,
                    )
                )

        return DetectionResult(
            image_width=width,
            image_height=height,
            objects=objects,
            inference_time_ms=round(inference_time_ms, 2),
        )
