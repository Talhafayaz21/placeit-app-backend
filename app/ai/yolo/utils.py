import logging
import sys
from pathlib import Path

import cv2
import numpy as np

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


def get_logger(name: str) -> logging.Logger:
    """Standard logger for every file in this package - never use
    print() in the training/inference pipeline, so output is
    consistent, filterable, and redirectable to a file in production."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(_LOG_FORMAT))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


logger = get_logger(__name__)


def resolve_device(requested_device: str) -> str:
    """Validates the requested device against what's actually
    available, falling back to CPU with a warning rather than crashing
    if CUDA was requested but isn't available - this is the "CPU
    fallback" requirement: training/inference should degrade, not
    error out, on a machine without a GPU.
    """
    if requested_device == "cpu":
        return "cpu"  # no need to import torch at all for this trivial case

    import torch

    if not torch.cuda.is_available():
        logger.warning(
            "Device '%s' requested but CUDA is not available on this machine. "
            "Falling back to CPU - training will be significantly slower.",
            requested_device,
        )
        return "cpu"

    if "," in requested_device:
        # Multi-GPU: e.g. "0,1" - validate every requested index exists.
        requested_indices = [int(x) for x in requested_device.split(",")]
        available = torch.cuda.device_count()
        invalid = [i for i in requested_indices if i >= available]
        if invalid:
            raise ValueError(
                f"Requested GPU indices {invalid} but only {available} GPU(s) are available."
            )
        return requested_device

    return requested_device


def load_image_rgb(path: str | Path) -> np.ndarray:
    """Loads an image as an (H, W, 3) RGB uint8 array. OpenCV loads as
    BGR by default - every function in this pipeline (detector, SAM2,
    depth estimator) expects RGB, so the BGR->RGB conversion happens
    once, here, rather than being duplicated (or forgotten) in each
    caller."""
    image_bgr = cv2.imread(str(path))
    if image_bgr is None:
        raise FileNotFoundError(f"Could not read image at {path} - check the path and file format.")
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def save_image_rgb(image: np.ndarray, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), image_bgr)


# Fixed per-class colors (BGR, for cv2.rectangle/putText) so the same
# class always renders the same color across every image and run -
# makes it much easier to visually QA detections, especially in
# side-by-side before/after comparisons.
CLASS_COLORS: dict[str, tuple[int, int, int]] = {
    "chair": (66, 135, 245),
    "sofa": (245, 66, 197),
    "table": (66, 245, 236),
    "bed": (188, 66, 245),
    "television": (245, 173, 66),
    "cabinet": (140, 245, 66),
    "door": (245, 66, 66),
    "window": (66, 245, 111),
    "plant": (60, 179, 60),
    "laptop": (66, 90, 245),
    "person": (255, 255, 255),
}


def draw_detections(
    image: np.ndarray,
    boxes: list[tuple[str, float, tuple[float, float, float, float]]],
) -> np.ndarray:
    """Draws bounding boxes + "label confidence" text onto a copy of
    `image`. boxes: list of (label, confidence, (x1, y1, x2, y2)).
    Returns a new array - never mutates the input in place, so callers
    can still access the original frame afterward."""
    annotated = image.copy()
    for label, confidence, (x1, y1, x2, y2) in boxes:
        color = CLASS_COLORS.get(label, (200, 200, 200))
        pt1, pt2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(annotated, pt1, pt2, color, thickness=2)

        text = f"{label} {confidence:.2f}"
        (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(annotated, (pt1[0], pt1[1] - text_h - 6), (pt1[0] + text_w + 4, pt1[1]), color, -1)
        cv2.putText(
            annotated, text, (pt1[0] + 2, pt1[1] - 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA,
        )
    return annotated
