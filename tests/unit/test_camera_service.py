"""Unit tests for the OpenCV camera boundary."""

from collections.abc import Iterable

import numpy as np
import pytest

import yolo_live.services.camera_service as camera_module
from yolo_live.services.camera_service import (
    CameraNotOpenError,
    CameraOpenError,
    CameraReadError,
    CameraReleaseError,
    CameraService,
)


class FakeCapture:
    def __init__(self, frames: Iterable[np.ndarray | None], opened: bool = True) -> None:
        self.frames = list(frames)
        self.opened = opened
        self.released = False
        self.properties: dict[int, float] = {}

    def isOpened(self) -> bool:
        return self.opened and not self.released

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self.frames:
            return False, None
        frame = self.frames.pop(0)
        return frame is not None, frame

    def release(self) -> None:
        self.released = True

    def set(self, property_id: int, value: float) -> bool:
        self.properties[property_id] = value
        return True


class RetryReleaseCapture(FakeCapture):
    def __init__(self) -> None:
        super().__init__([])
        self.release_attempts = 0

    def release(self) -> None:
        self.release_attempts += 1
        if self.release_attempts == 1:
            raise RuntimeError("temporary release failure")
        super().release()


def test_camera_service_opens_configures_and_reads() -> None:
    capture = FakeCapture([np.zeros((2, 3, 3), dtype=np.uint8)])
    service = CameraService(
        frame_width=640,
        frame_height=480,
        capture_factory=lambda _index: capture,
    )

    service.open()
    frame = service.read()

    assert service.is_open
    assert service.camera_index == 0
    assert frame.shape == (2, 3, 3)
    assert capture.properties
    service.close()
    assert capture.released


def test_default_capture_stays_open_after_factory_returns(monkeypatch: pytest.MonkeyPatch) -> None:
    capture = FakeCapture([np.zeros((2, 3, 3), dtype=np.uint8)])
    monkeypatch.setattr(camera_module, "_available_windows_backends", lambda: ((123, "Test"),))
    monkeypatch.setattr(camera_module.cv2, "VideoCapture", lambda _index, _backend: capture)

    service = CameraService()
    service.open()

    assert service.is_open
    assert not capture.released
    service.close()


def test_camera_service_reports_open_failure() -> None:
    service = CameraService(capture_factory=lambda _index: FakeCapture([], opened=False))

    with pytest.raises(CameraOpenError, match="Tried indices 0"):
        service.open()


def test_camera_service_tries_configured_indices() -> None:
    attempts: list[int] = []
    capture = FakeCapture([])

    def capture_factory(index: int) -> FakeCapture:
        attempts.append(index)
        return FakeCapture([], opened=index == 2) if index != 2 else capture

    service = CameraService(
        camera_indices=(0, 2),
        capture_factory=capture_factory,
    )

    service.open()

    assert attempts == [0, 2]
    assert service.camera_index == 2
    service.close()


def test_camera_service_reports_factory_failure() -> None:
    def failing_factory(_index: int) -> FakeCapture:
        raise RuntimeError("camera backend unavailable")

    service = CameraService(capture_factory=failing_factory)

    with pytest.raises(CameraOpenError, match="camera backend unavailable"):
        service.open()


def test_camera_service_requires_open_camera() -> None:
    service = CameraService(capture_factory=lambda _index: FakeCapture([]))

    with pytest.raises(CameraNotOpenError):
        service.read()


def test_camera_service_reports_invalid_frame() -> None:
    capture = FakeCapture([None])
    service = CameraService(capture_factory=lambda _index: capture)
    service.open()

    with pytest.raises(CameraReadError, match="no valid frame"):
        service.read()


def test_camera_service_retains_capture_after_release_failure() -> None:
    capture = RetryReleaseCapture()
    service = CameraService(capture_factory=lambda _index: capture)
    service.open()

    with pytest.raises(CameraReleaseError, match="temporary release failure"):
        service.close()

    assert service.is_open
    service.close()
    assert capture.released
    assert not service.is_open
