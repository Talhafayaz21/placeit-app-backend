"""
Evaluation script - runs ultralytics' validator against a held-out
split and reports precision, recall, mAP50, mAP50-95, F1, and the
confusion matrix.

── Honest status: UNVERIFIED ──────────────────────────────────────────
No GPU/torch/trained weights/dataset here. Written against the real
YOLO(...).val() API, which already computes all of these metrics
internally - this script's job is to extract and present them cleanly,
not recompute them from scratch.

── Usage ───────────────────────────────────────────────────────────────
    python -m app.ai.yolo.evaluate --weights app/ai/yolo/weights/best.pt --data app/ai/yolo/data.yaml
"""

import argparse
import json
from pathlib import Path

from app.ai.yolo.utils import get_logger, resolve_device

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained YOLO11 checkpoint.")
    parser.add_argument("--weights", type=str, required=True)
    parser.add_argument("--data", type=str, default="app/ai/yolo/data.yaml")
    parser.add_argument("--split", type=str, default="val", choices=["train", "val", "test"])
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--json-out", type=str, default=None)
    return parser.parse_args()


def compute_f1_score(precision: float, recall: float) -> float:
    """Standard F1 = harmonic mean of precision and recall. Extracted
    as a standalone function (rather than inlined in evaluate()) so
    it's independently testable without needing ultralytics/torch or a
    trained model."""
    if precision + recall <= 0:
        return 0.0
    return round(2 * precision * recall / (precision + recall), 4)


def evaluate(weights_path: str, data_yaml: str, *, split: str = "val", image_size: int = 640, device: str = "cuda") -> dict:
    """Returns a dict of per-class and aggregate metrics, plus the
    confusion matrix as a nested list (row = true class, col =
    predicted class, matching ultralytics' own convention)."""
    from ultralytics import YOLO

    resolved_device = resolve_device(device)
    model = YOLO(weights_path)

    logger.info("Evaluating %s on '%s' split (device=%s)", weights_path, split, resolved_device)
    metrics = model.val(data=data_yaml, split=split, imgsz=image_size, device=resolved_device)

    class_names = metrics.names
    per_class_metrics = {}
    for class_id, class_name in class_names.items():
        try:
            per_class_metrics[class_name] = {
                "precision": float(metrics.box.p[class_id]),
                "recall": float(metrics.box.r[class_id]),
                "map50": float(metrics.box.ap50[class_id]),
                "map50_95": float(metrics.box.ap[class_id]),
            }
        except (IndexError, AttributeError):
            # A class with zero instances in this split has no
            # per-class row - report it as all-zero rather than crashing.
            per_class_metrics[class_name] = {
                "precision": 0.0, "recall": 0.0, "map50": 0.0, "map50_95": 0.0,
            }

    precision = float(metrics.box.mp)
    recall = float(metrics.box.mr)
    f1 = compute_f1_score(precision, recall)

    confusion_matrix = (
        metrics.confusion_matrix.matrix.tolist() if metrics.confusion_matrix is not None else []
    )

    result = {
        "weights": weights_path,
        "split": split,
        "aggregate": {
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "map50": float(metrics.box.map50),
            "map50_95": float(metrics.box.map),
        },
        "per_class": per_class_metrics,
        "confusion_matrix": confusion_matrix,
        "confusion_matrix_class_order": list(class_names.values()),
    }

    logger.info(
        "Eval complete: precision=%.3f recall=%.3f F1=%.3f mAP50=%.3f mAP50-95=%.3f",
        precision, recall, f1, result["aggregate"]["map50"], result["aggregate"]["map50_95"],
    )
    return result


def main() -> None:
    args = parse_args()
    result = evaluate(args.weights, args.data, split=args.split, image_size=args.imgsz, device=args.device)

    output = json.dumps(result, indent=2)
    if args.json_out:
        Path(args.json_out).write_text(output)
        logger.info("Wrote evaluation results to %s", args.json_out)
    else:
        print(output)


if __name__ == "__main__":
    main()
