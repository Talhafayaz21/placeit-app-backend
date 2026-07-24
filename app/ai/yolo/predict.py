"""
Standalone inference script - load best.pt, run on an image or folder,
save annotated outputs, and print/return JSON results.

── Honest status: UNVERIFIED ──────────────────────────────────────────
No GPU, no torch, no trained weights in this sandbox. Written against
the real ultralytics YOLO(...).predict() API - smoke-test on your GPU
machine.

── Usage ───────────────────────────────────────────────────────────────
    python -m app.ai.yolo.predict --weights app/ai/yolo/weights/best.pt --source path/to/image.jpg
    python -m app.ai.yolo.predict --weights best.pt --source path/to/folder/ --save-dir out/
"""

import argparse
import json
from pathlib import Path

from app.ai.yolo.utils import draw_detections, get_logger, load_image_rgb, resolve_device, save_image_rgb

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run YOLO11 inference and save annotated results.")
    parser.add_argument("--weights", type=str, required=True, help="Path to a trained .pt checkpoint")
    parser.add_argument("--source", type=str, required=True, help="Image file or directory of images")
    parser.add_argument("--conf", type=float, default=0.4, help="Confidence threshold")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--save-dir", type=str, default="app/ai/yolo/runs/predict", help="Where to save annotated images")
    parser.add_argument("--json-out", type=str, default=None, help="Optional path to write results as JSON")
    return parser.parse_args()


def run_prediction(
    weights_path: str, source_path: str, *, confidence: float = 0.4, device: str = "cuda"
) -> list[dict]:
    """Runs inference over every image at `source_path` (a single file
    or a directory), returning one JSON-serializable dict per image:
    {"image_path": ..., "detections": [{"label", "confidence", "bbox"}]}.
    """
    from ultralytics import YOLO

    resolved_device = resolve_device(device)
    model = YOLO(weights_path)
    model.to(resolved_device)

    source = Path(source_path)
    image_paths = [source] if source.is_file() else sorted(
        p for p in source.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if not image_paths:
        raise FileNotFoundError(f"No images found at {source_path}")

    logger.info("Running inference on %d image(s) with weights=%s device=%s", len(image_paths), weights_path, resolved_device)

    results_json: list[dict] = []
    for image_path in image_paths:
        results = model.predict(source=str(image_path), conf=confidence, device=resolved_device, verbose=False)
        result = results[0]

        detections = []
        for box in result.boxes:
            label = result.names[int(box.cls.item())]
            confidence_score = float(box.conf.item())
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            detections.append(
                {
                    "label": label,
                    "confidence": round(confidence_score, 4),
                    "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                }
            )

        results_json.append({"image_path": str(image_path), "detections": detections})

    return results_json


def save_annotated_images(results_json: list[dict], save_dir: str) -> None:
    save_dir_path = Path(save_dir)
    for entry in results_json:
        image = load_image_rgb(entry["image_path"])
        boxes = [
            (d["label"], d["confidence"], (d["bbox"]["x1"], d["bbox"]["y1"], d["bbox"]["x2"], d["bbox"]["y2"]))
            for d in entry["detections"]
        ]
        annotated = draw_detections(image, boxes)
        out_path = save_dir_path / Path(entry["image_path"]).name
        save_image_rgb(annotated, out_path)
        logger.info("Saved annotated image to %s", out_path)


def main() -> None:
    args = parse_args()
    results_json = run_prediction(args.weights, args.source, confidence=args.conf, device=args.device)
    save_annotated_images(results_json, args.save_dir)

    output = json.dumps(results_json, indent=2)
    if args.json_out:
        Path(args.json_out).write_text(output)
        logger.info("Wrote JSON results to %s", args.json_out)
    else:
        print(output)


if __name__ == "__main__":
    main()
