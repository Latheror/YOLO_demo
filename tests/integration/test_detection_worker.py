"""Qt worker integration tests using simulated services."""

from __future__ import annotations

from collections.abc import Callable
from threading import Event
from typing import ClassVar

import numpy as np
from PySide6.QtCore import Qt, QThread, QTimer
from pytestqt.qtbot import QtBot

from yolo_live.domain.detection import ComputeDevice, Detection, PerformanceMetrics
from yolo_live.workers.detection_worker import DetectionWorker


class FakeCameraService:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.opened = False
        self.closed = False
        self.read_count = 0

    def open(self) -> None:
        if self.error is not None:
            raise self.error
        self.opened = True

    def read(self) -> np.ndarray:
        if not self.opened:
            raise RuntimeError("camera is not open")
        self.read_count += 1
        return np.zeros((8, 8, 3), dtype=np.uint8)

    def close(self) -> None:
        self.closed = True
        self.opened = False


class FakeDetectionService:
    device = ComputeDevice("cpu", "cpu", "CPU")
    detections: ClassVar[list[Detection]] = [Detection("person", 0.9, 1, 1, 3, 3)]

    def __init__(self, error: Exception | None = None, block: bool = False) -> None:
        self.error = error
        self.block = block
        self.loaded = False
        self.confidences: list[float] = []
        self.started = Event()
        self.release = Event()

    def load(self) -> None:
        self.loaded = True

    def detect(self, frame: np.ndarray, confidence: float) -> list[Detection]:
        self.confidences.append(confidence)
        self.started.set()
        if self.block:
            self.release.wait(timeout=2)
        if self.error is not None:
            raise self.error
        return self.detections


def _start_worker(
    camera: FakeCameraService,
    detection: FakeDetectionService,
    error_handler: Callable[[str], None] | None = None,
) -> tuple[QThread, DetectionWorker]:
    thread = QThread()
    worker = DetectionWorker(camera, detection)
    worker.moveToThread(thread)
    if error_handler is not None:
        worker.error_occurred.connect(error_handler)
    thread.started.connect(worker.start)
    worker.finished.connect(thread.quit, Qt.ConnectionType.DirectConnection)
    thread.finished.connect(worker.deleteLater)
    thread.start()
    return thread, worker


def _stop_worker(qtbot: QtBot, thread: QThread, worker: DetectionWorker) -> None:
    with qtbot.waitSignal(worker.finished, timeout=2000):
        worker.stop_requested.emit()
    qtbot.waitUntil(lambda: not thread.isRunning(), timeout=2000)
    assert not thread.isRunning()


def test_worker_starts_and_emits_frame_detections_and_metrics(qtbot: QtBot) -> None:
    camera = FakeCameraService()
    detection = FakeDetectionService()
    thread, worker = _start_worker(camera, detection)
    frames: list[np.ndarray] = []
    detections: list[list[Detection]] = []
    metrics: list[PerformanceMetrics] = []
    worker.frame_ready.connect(frames.append)
    worker.detections_ready.connect(detections.append)
    worker.metrics_ready.connect(metrics.append)

    qtbot.waitUntil(lambda: bool(frames and detections and metrics), timeout=2000)
    _stop_worker(qtbot, thread, worker)

    assert detection.loaded
    assert frames[0].shape == (8, 8, 3)
    assert detections[0] == detection.detections
    assert metrics[0].capture_fps > 0
    assert metrics[0].inference_fps > 0
    assert metrics[0].average_inference_ms >= 0
    assert camera.closed


def test_worker_updates_confidence_threshold(qtbot: QtBot) -> None:
    camera = FakeCameraService()
    detection = FakeDetectionService()
    thread, worker = _start_worker(camera, detection)

    qtbot.waitUntil(lambda: bool(detection.confidences), timeout=2000)
    worker.confidence_requested.emit(0.8)
    qtbot.waitUntil(lambda: 0.8 in detection.confidences, timeout=2000)
    _stop_worker(qtbot, thread, worker)


def test_worker_propagates_initialization_error_and_releases_camera(
    qtbot: QtBot,
) -> None:
    camera = FakeCameraService(error=RuntimeError("camera unavailable"))
    detection = FakeDetectionService()
    errors: list[str] = []
    thread, worker = _start_worker(camera, detection, errors.append)

    with qtbot.waitSignal(worker.finished, timeout=2000):
        pass
    qtbot.waitUntil(lambda: not thread.isRunning(), timeout=2000)
    assert not thread.isRunning()
    assert any("camera unavailable" in error for error in errors)
    assert camera.closed


def test_worker_propagates_inference_error_and_stops(qtbot: QtBot) -> None:
    camera = FakeCameraService()
    detection = FakeDetectionService(error=RuntimeError("inference failed"))
    errors: list[str] = []
    thread, worker = _start_worker(camera, detection, errors.append)

    with qtbot.waitSignal(worker.finished, timeout=2000):
        pass
    qtbot.waitUntil(lambda: not thread.isRunning(), timeout=2000)
    assert not thread.isRunning()
    assert any("inference failed" in error for error in errors)
    assert camera.closed


def test_worker_stop_waits_for_inference_then_releases_camera(qtbot: QtBot) -> None:
    camera = FakeCameraService()
    detection = FakeDetectionService(block=True)
    thread, worker = _start_worker(camera, detection)
    qtbot.waitUntil(detection.started.is_set, timeout=2000)

    worker.stop_requested.emit()
    QTimer.singleShot(50, detection.release.set)
    with qtbot.waitSignal(worker.finished, timeout=2000):
        pass
    qtbot.waitUntil(lambda: not thread.isRunning(), timeout=2000)
    assert not thread.isRunning()
    assert camera.closed


def test_worker_does_not_block_main_qt_thread(qtbot: QtBot) -> None:
    camera = FakeCameraService()
    detection = FakeDetectionService(block=True)
    thread, worker = _start_worker(camera, detection)
    qtbot.waitUntil(detection.started.is_set, timeout=2000)
    ticks: list[int] = []
    timer = QTimer()
    timer.setInterval(10)
    timer.timeout.connect(lambda: ticks.append(1))
    timer.start()

    qtbot.waitUntil(lambda: len(ticks) >= 3, timeout=1000)
    detection.release.set()
    _stop_worker(qtbot, thread, worker)
    timer.stop()

    assert len(ticks) >= 3
