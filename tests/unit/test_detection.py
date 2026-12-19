"""Unit tests for domain values."""

import pytest

from yolo_live.domain.detection import ComputeDevice, Detection


def test_detection_accepts_valid_values() -> None:
    detection = Detection("person", 0.875, 10, 20, 100, 200)

    assert detection.confidence == 0.875


@pytest.mark.parametrize("confidence", [-0.1, 1.1, float("nan"), float("inf")])
def test_detection_rejects_invalid_confidence(confidence: float) -> None:
    with pytest.raises(ValueError):
        Detection("person", confidence, 0, 0, 10, 10)


def test_detection_rejects_invalid_box() -> None:
    with pytest.raises(ValueError, match="width"):
        Detection("person", 0.5, 0, 0, 0, 10)


def test_compute_device_rejects_inconsistent_torch_device() -> None:
    with pytest.raises(ValueError):
        ComputeDevice("cuda", "cpu", "NVIDIA GPU")
