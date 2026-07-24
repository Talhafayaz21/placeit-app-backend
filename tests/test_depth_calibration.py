import numpy as np
import pytest

from app.ai.depth.depth_estimator import calibrate_to_metric


def test_calibrate_to_metric_scales_correctly() -> None:
    relative = np.array([[2.0, 4.0], [6.0, 8.0]])
    calibrated = calibrate_to_metric(relative, reference_pixel=(0, 0), reference_distance_m=1.5)

    assert calibrated[0, 0] == pytest.approx(1.5)
    # A linear rescale preserves ratios between all points.
    assert np.allclose(calibrated / calibrated[0, 0], relative / relative[0, 0])


def test_calibrate_to_metric_rejects_non_positive_reference() -> None:
    with pytest.raises(ValueError):
        calibrate_to_metric(np.array([[0.0]]), reference_pixel=(0, 0), reference_distance_m=1.0)

    with pytest.raises(ValueError):
        calibrate_to_metric(np.array([[-1.0]]), reference_pixel=(0, 0), reference_distance_m=1.0)
