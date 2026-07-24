import numpy as np

from app.ai.yolo.predict import save_annotated_images
from app.ai.yolo.utils import save_image_rgb


def test_save_annotated_images_writes_output_file(tmp_path) -> None:
    image_path = tmp_path / "test.jpg"
    save_image_rgb(np.zeros((100, 100, 3), dtype=np.uint8), image_path)

    results_json = [
        {
            "image_path": str(image_path),
            "detections": [
                {"label": "chair", "confidence": 0.9, "bbox": {"x1": 10, "y1": 10, "x2": 50, "y2": 50}}
            ],
        }
    ]
    save_dir = tmp_path / "out"
    save_annotated_images(results_json, str(save_dir))

    assert (save_dir / "test.jpg").exists()
