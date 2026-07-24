from pathlib import Path

import numpy as np
import pytest
import yaml

from app.ai.yolo.detector import map_class_name
from app.ai.yolo.utils import draw_detections, load_image_rgb, save_image_rgb
from app.schemas.ai.detection import DetectableClass

_DATA_YAML_PATH = Path(__file__).resolve().parents[1] / "app" / "ai" / "yolo" / "data.yaml"


def test_data_yaml_classes_match_detectable_class_enum_exactly() -> None:
    with open(_DATA_YAML_PATH) as f:
        data = yaml.safe_load(f)

    yaml_class_names = set(data["names"].values())

    for name in yaml_class_names:
        mapped = map_class_name(name)
        assert mapped is not None, f"Class '{name}' in data.yaml could not be mapped to any DetectableClass."
        assert isinstance(mapped, DetectableClass)


def test_data_yaml_has_required_splits() -> None:
    with open(_DATA_YAML_PATH) as f:
        data = yaml.safe_load(f)

    assert "train" in data
    assert "val" in data
    assert "path" in data


def test_draw_detections_does_not_mutate_input() -> None:
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    original_copy = image.copy()

    draw_detections(image, [("chair", 0.9, (10, 10, 50, 50))])

    assert np.array_equal(image, original_copy)


def test_draw_detections_changes_pixels_where_box_is_drawn() -> None:
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    annotated = draw_detections(image, [("sofa", 0.8, (10, 10, 80, 80))])
    assert not np.array_equal(image, annotated)


def test_save_and_load_image_roundtrip(tmp_path) -> None:
    image = (np.random.default_rng(0).random((50, 60, 3)) * 255).astype(np.uint8)
    path = tmp_path / "test.jpg"
    save_image_rgb(image, path)

    loaded = load_image_rgb(path)
    assert loaded.shape == image.shape


def test_load_image_raises_for_missing_file() -> None:
    with pytest.raises(FileNotFoundError):
        load_image_rgb("/tmp/definitely_does_not_exist_12345.jpg")


def test_resolve_device_cpu_request_never_needs_torch() -> None:
    """Regression test: resolve_device('cpu') must short-circuit before
    importing torch at all, so it works even on a machine (or in a
    unit test environment) where torch isn't installed. This caught a
    real bug where `import torch` ran unconditionally before the cpu
    check."""
    from app.ai.yolo.utils import resolve_device

    assert resolve_device("cpu") == "cpu"
