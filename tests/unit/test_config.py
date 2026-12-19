"""Unit tests for centralized application defaults."""

from yolo_live.config import (
    DEFAULT_CAMERA_INDEX,
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_FRAME_HEIGHT,
    DEFAULT_FRAME_WIDTH,
    DEFAULT_MODEL_NAME,
)


def test_default_configuration_is_suitable_for_v1() -> None:
    assert DEFAULT_CAMERA_INDEX == 0
    assert DEFAULT_CONFIDENCE_THRESHOLD == 0.5
    assert DEFAULT_FRAME_WIDTH == 1280
    assert DEFAULT_FRAME_HEIGHT == 720
    assert DEFAULT_MODEL_NAME == "yolo11n.pt"
