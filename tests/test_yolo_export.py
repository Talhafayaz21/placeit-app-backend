import pytest

from app.ai.yolo.export import export_model


def test_export_model_rejects_unsupported_format() -> None:
    with pytest.raises(ValueError, match="Unsupported export format"):
        export_model("fake.pt", "invalid_format")


def test_export_model_rejects_tensorrt_on_cpu() -> None:
    with pytest.raises(ValueError, match="requires a CUDA device"):
        export_model("fake.pt", "tensorrt", device="cpu")


def test_export_model_allows_cpu_compatible_formats_past_validation() -> None:
    # These should get past the up-front validation and only fail once
    # they try to actually import/use ultralytics - confirming the validation
    # logic itself doesn't wrongly block them.
    for fmt in ["onnx", "torchscript", "coreml", "openvino"]:
        with pytest.raises((ModuleNotFoundError, FileNotFoundError)):
            export_model("fake.pt", fmt, device="cpu")
