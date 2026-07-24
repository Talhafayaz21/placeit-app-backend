import pytest

from app.ai.yolo.evaluate import compute_f1_score


def test_compute_f1_score_perfect() -> None:
    assert compute_f1_score(1.0, 1.0) == 1.0


def test_compute_f1_score_typical_values() -> None:
    # F1 = 2*0.8*0.6 / (0.8+0.6) = 0.96/1.4
    assert compute_f1_score(0.8, 0.6) == pytest.approx(0.6857, abs=1e-4)


def test_compute_f1_score_both_zero() -> None:
    assert compute_f1_score(0.0, 0.0) == 0.0


def test_compute_f1_score_one_sided() -> None:
    assert compute_f1_score(1.0, 0.0) == 0.0
    assert compute_f1_score(0.0, 1.0) == 0.0
