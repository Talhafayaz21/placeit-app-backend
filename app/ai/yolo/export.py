"""
Export a trained checkpoint to deployment formats.

── Honest status: UNVERIFIED ──────────────────────────────────────────
No GPU/torch/trained weights here. Written against the real
YOLO(...).export() API - ultralytics implements all five target
formats internally; this script just exposes them via one CLI flag and
validates the request up front (e.g. TensorRT needs a CUDA device;
CoreML export works on any machine but the resulting .mlpackage only
runs on Apple hardware).

── Usage ───────────────────────────────────────────────────────────────
    python -m app.ai.yolo.export --weights best.pt --format onnx
    python -m app.ai.yolo.export --weights best.pt --format tensorrt --device cuda
    python -m app.ai.yolo.export --weights best.pt --format all   # every format below
"""

import argparse

from app.ai.yolo.utils import get_logger, resolve_device

logger = get_logger(__name__)

_SUPPORTED_FORMATS = {
    "torchscript": "torchscript",
    "onnx": "onnx",
    "tensorrt": "engine",  # ultralytics' internal format name for TensorRT
    "coreml": "coreml",
    "openvino": "openvino",
}

_GPU_ONLY_FORMATS = {"tensorrt"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export a trained YOLO11 checkpoint.")
    parser.add_argument("--weights", type=str, required=True)
    parser.add_argument(
        "--format", type=str, required=True,
        choices=[*_SUPPORTED_FORMATS.keys(), "all"],
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--half", action="store_true", help="Export with FP16 precision where supported")
    return parser.parse_args()


def export_model(
    weights_path: str, export_format: str, *, image_size: int = 640, device: str = "cuda", half: bool = False
) -> str:
    """Exports `weights_path` to `export_format`, returning the path to
    the exported artifact. Raises ValueError up front for an
    unsupported format or a GPU-only format requested on CPU, rather
    than letting ultralytics fail deep inside its own export code with
    a less obvious error."""
    if export_format not in _SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported export format '{export_format}'. Supported: {list(_SUPPORTED_FORMATS)}"
        )

    resolved_device = resolve_device(device)
    if export_format in _GPU_ONLY_FORMATS and resolved_device == "cpu":
        raise ValueError(
            f"Export format '{export_format}' requires a CUDA device, but resolved device is 'cpu'. "
            "Run this on a GPU machine, or choose a CPU-compatible format (onnx, torchscript, coreml, openvino)."
        )

    from ultralytics import YOLO

    model = YOLO(weights_path)
    ultralytics_format = _SUPPORTED_FORMATS[export_format]

    logger.info("Exporting %s to format '%s' (device=%s, half=%s)", weights_path, export_format, resolved_device, half)
    exported_path = model.export(format=ultralytics_format, imgsz=image_size, device=resolved_device, half=half)

    logger.info("Export complete: %s", exported_path)
    return str(exported_path)


def export_all_formats(
    weights_path: str, *, image_size: int = 640, device: str = "cuda", half: bool = False
) -> dict[str, str | None]:
    """Attempts every supported format, continuing past individual
    failures (e.g. TensorRT unavailable on this machine) rather than
    aborting the whole batch - returns None for any format that failed,
    with the failure logged."""
    results: dict[str, str | None] = {}
    for fmt in _SUPPORTED_FORMATS:
        try:
            results[fmt] = export_model(weights_path, fmt, image_size=image_size, device=device, half=half)
        except Exception:
            logger.exception("Export to format '%s' failed - skipping.", fmt)
            results[fmt] = None
    return results


def main() -> None:
    args = parse_args()
    if args.format == "all":
        results = export_all_formats(args.weights, image_size=args.imgsz, device=args.device, half=args.half)
        for fmt, path in results.items():
            status = path if path else "FAILED"
            logger.info("%-12s -> %s", fmt, status)
    else:
        export_model(args.weights, args.format, image_size=args.imgsz, device=args.device, half=args.half)


if __name__ == "__main__":
    main()
