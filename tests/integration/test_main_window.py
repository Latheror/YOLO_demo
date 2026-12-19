"""Qt integration tests for the desktop window."""

from __future__ import annotations

from typing import ClassVar

import numpy as np
from PySide6.QtCore import QThread
from PySide6.QtGui import QImage
from pytestqt.qtbot import QtBot

from yolo_live.domain.detection import ComputeDevice, Detection, PerformanceMetrics
from yolo_live.ui.main_window import MainWindow
from yolo_live.ui.widgets.video_widget import VideoWidget


class FakeCameraService:
    def __init__(self) -> None:
        self.opened = False
        self.closed = False

    def open(self) -> None:
        self.opened = True

    def read(self) -> np.ndarray:
        if not self.opened:
            raise RuntimeError("camera is not open")
        return np.zeros((480, 640, 3), dtype=np.uint8)

    def close(self) -> None:
        self.closed = True
        self.opened = False


class FakeDetectionService:
    device = ComputeDevice("cpu", "cpu", "CPU")
    detections: ClassVar[list[Detection]] = [Detection("person", 0.9, 10, 20, 100, 80)]

    def __init__(self) -> None:
        self.loaded = False

    def load(self) -> None:
        self.loaded = True

    def detect(self, frame: np.ndarray, confidence: float) -> list[Detection]:
        return self.detections if confidence <= 0.9 else []


def _window(qtbot: QtBot) -> tuple[MainWindow, list[FakeCameraService]]:
    cameras: list[FakeCameraService] = []

    def camera_factory() -> FakeCameraService:
        camera = FakeCameraService()
        cameras.append(camera)
        return camera

    window = MainWindow(camera_factory, FakeDetectionService)
    qtbot.addWidget(window)
    window.show()
    return window, cameras


def _wait_until_running(qtbot: QtBot, window: MainWindow) -> None:
    qtbot.waitUntil(
        lambda: window.control_panel.camera_status.text() == "Running",
        timeout=2000,
    )


def _stop_window(qtbot: QtBot, window: MainWindow) -> None:
    window.control_panel.stop_button.click()
    qtbot.waitUntil(lambda: window._thread is None, timeout=2000)
    qtbot.waitUntil(lambda: not window.findChildren(QThread), timeout=2000)


def test_window_starts_in_a_clean_idle_state(qtbot: QtBot) -> None:
    window, _ = _window(qtbot)

    assert window.control_panel.start_button.isEnabled()
    assert not window.control_panel.stop_button.isEnabled()
    assert window.control_panel.camera_status.text() == "Stopped"
    assert window.control_panel.capture_fps.text() == "--"
    assert window.control_panel.inference_fps.text() == "--"
    assert window.control_panel.inference_ms.text() == "--"
    assert window.detection_panel.table.rowCount() == 0
    assert window._model_status.text() == "Model: idle"


def test_controls_emit_confidence_and_overlay_changes(qtbot: QtBot) -> None:
    window, _ = _window(qtbot)
    confidence_values: list[float] = []
    overlay_values: list[bool] = []
    window.control_panel.confidence_changed.connect(confidence_values.append)
    window.control_panel.show_boxes_changed.connect(overlay_values.append)

    window.control_panel.confidence_spin.setValue(0.8)
    window.control_panel.show_boxes.setChecked(False)

    assert confidence_values[-1] == 0.8
    assert overlay_values[-1] is False


def test_window_updates_detections_metrics_and_errors(qtbot: QtBot) -> None:
    window, _ = _window(qtbot)
    detections = [Detection("person", 0.875, 4, 8, 32, 24)]
    metrics = PerformanceMetrics(12.5, 10.0, 42.3)

    window._on_detections(detections)
    window._on_metrics(metrics)
    window._show_error("camera unavailable")

    class_item = window.detection_panel.table.item(0, 0)
    confidence_item = window.detection_panel.table.item(0, 1)
    box_item = window.detection_panel.table.item(0, 2)
    assert class_item is not None
    assert confidence_item is not None
    assert box_item is not None
    assert window.detection_panel.count_label.text() == "1 detection"
    assert class_item.text() == "person"
    assert confidence_item.text() == "87.5%"
    assert box_item.text() == "x 4, y 8, 32 x 24"
    assert window.control_panel.capture_fps.text() == "12.5"
    assert window.control_panel.inference_fps.text() == "10.0"
    assert window.control_panel.inference_ms.text() == "42.3 ms"
    assert window._message_status.text() == "Error: camera unavailable"


def test_video_widget_preserves_aspect_ratio_when_resized(qtbot: QtBot) -> None:
    widget = VideoWidget()
    qtbot.addWidget(widget)
    widget.resize(800, 400)
    widget.set_frame(np.zeros((480, 640, 3), dtype=np.uint8))

    target = widget._target_rect(QImage(640, 480, QImage.Format.Format_RGB888))

    assert target.width() == 533
    assert target.height() == 400
    assert target.left() == 133
    assert target.top() == 0


def test_window_supports_start_stop_start_and_close(qtbot: QtBot) -> None:
    window, cameras = _window(qtbot)

    window.control_panel.start_button.click()
    _wait_until_running(qtbot, window)
    assert window.control_panel.start_button.isEnabled() is False
    assert window.control_panel.stop_button.isEnabled() is True
    _stop_window(qtbot, window)
    assert cameras[0].closed

    window.control_panel.start_button.click()
    _wait_until_running(qtbot, window)
    assert len(cameras) == 2
    window.close()
    qtbot.waitUntil(lambda: not window.isVisible(), timeout=2000)
    qtbot.waitUntil(lambda: not window.findChildren(QThread), timeout=2000)
    assert cameras[1].closed
