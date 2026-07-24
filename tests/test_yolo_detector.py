from app.ai.yolo.detector import map_class_name
from app.schemas.ai.detection import DetectableClass


def test_map_class_name_fine_tuned_names_match_directly() -> None:
    for detectable_class in DetectableClass:
        assert map_class_name(detectable_class.value) == detectable_class


def test_map_class_name_coco_fallback_mapping() -> None:
    assert map_class_name("couch") == DetectableClass.SOFA
    assert map_class_name("tv") == DetectableClass.TELEVISION
    assert map_class_name("dining table") == DetectableClass.TABLE
    assert map_class_name("potted plant") == DetectableClass.PLANT


def test_map_class_name_unrecognized_returns_none() -> None:
    assert map_class_name("bicycle") is None
    assert map_class_name("airplane") is None
