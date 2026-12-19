"""Sequential camera and inference worker running outside the Qt UI thread."""

import time
from collections.abc import Callable
from typing import Protocol

import numpy as np
from PySide6.QtCore import QObject, QTimer, Signal, Slot

from yolo_live.domain.detection import ComputeDevice, Detection, PerformanceMetrics


class CameraWorkerService(Protocol):
    """Camera operations required by the worker."""

    def open(self) -> None:
        """Open the camera."""

    def read(self) -> np.ndarray:
        """Read one frame."""

    def close(self) -> None:
        """Release the camera."""


class DetectionWorkerService(Protocol):
    """Detection operations required by the worker."""

    @property
    def device(self) -> ComputeDevice:
        """Return the selected compute device."""

    def load(self) -> None:
        """Load the model."""

    def detect(self, frame: np.ndarray, confidence: float) -> list[Detection]:
        """Run detection for one frame."""


class _MetricsTracker:
    def __init__(self, clock: Callable[[], float] = time.perf_counter) -> None:
        self._clock = clock
        self._started_at = clock()
        self._capture_count = 0
        self._inference_count = 0
        self._inference_duration = 0.0

    def record_capture(self) -> None:
        self._capture_count += 1

    def record_inference(self, duration: float) -> None:
        self._inference_count += 1
        self._inference_duration += duration

    def snapshot(self) -> PerformanceMetrics:
        elapsed = max(self._clock() - self._started_at, 1e-9)
        average_inference_ms = (
            self._inference_duration / self._inference_count * 1000
            if self._inference_count
            else 0.0
        )
        return PerformanceMetrics(
            capture_fps=self._capture_count / elapsed,
            inference_fps=self._inference_count / elapsed,
            average_inference_ms=average_inference_ms,
        )


class DetectionWorker(QObject):
    """Own the camera/inference loop in a worker thread."""

    frame_ready = Signal(object)
    detections_ready = Signal(object)
    metrics_ready = Signal(object)
    status_changed = Signal(str)
    error_occurred = Signal(str)
    finished = Signal()
    stop_requested = Signal()
    confidence_requested = Signal(float)

    def __init__(
        self,
        camera_service: CameraWorkerService,
        detection_service: DetectionWorkerService,
        confidence: float = 0.5,
    ) -> None:
        super().__init__()
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("Worker confidence must be between 0 and 1.")
        self._camera_service = camera_service
        self._detection_service = detection_service
        self._confidence = confidence
        self._timer: QTimer | None = None
        self._metrics = _MetricsTracker()
        self._running = False
        self._started = False
        self._stop_requested = False
        self._finished_emitted = False
        self.stop_requested.connect(self.stop)
        self.confidence_requested.connect(self.set_confidence)

    @property
    def is_running(self) -> bool:
        """Return whether the worker has an active processing timer."""
        return self._running

    @Slot()
    def start(self) -> None:
        """Initialize services and start the sequential processing timer."""
        if self._started:
            return
        self._started = True
        self._stop_requested = False
        self._finished_emitted = False
        self.status_changed.emit("initializing")
        try:
            self._camera_service.open()
            self._detection_service.load()
        except Exception as error:
            self._report_error("Worker initialization failed", error)
            self._finish()
            return
        self.status_changed.emit(f"ready: {self._detection_service.device.display_name}")
        if self._detection_service.device.warning:
            self._report_error("Compute device warning", self._detection_service.device.warning)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._process_frame)
        self._timer.start(0)
        self._running = True
        self.status_changed.emit("running")

    @Slot(float)
    def set_confidence(self, confidence: float) -> None:
        """Update the threshold for the next frame processed by the worker."""
        if not 0.0 <= confidence <= 1.0:
            self._report_error(
                "Confidence update failed",
                ValueError("Confidence must be between 0 and 1."),
            )
            return
        self._confidence = confidence

    @Slot()
    def stop(self) -> None:
        """Stop after the current queued operation and release all resources."""
        self._stop_requested = True
        if self._running:
            self._finish()

    @Slot()
    def _process_frame(self) -> None:
        if self._stop_requested or not self._running:
            return
        try:
            frame = self._camera_service.read()
            self._metrics.record_capture()
            inference_started = time.perf_counter()
            detections = self._detection_service.detect(frame, self._confidence)
            self._metrics.record_inference(time.perf_counter() - inference_started)
        except Exception as error:
            self._report_error("Frame processing failed", error)
            self._finish()
            return
        self.frame_ready.emit(frame)
        self.detections_ready.emit(detections)
        self.metrics_ready.emit(self._metrics.snapshot())

    def _finish(self) -> None:
        if self._finished_emitted:
            return
        self._finished_emitted = True
        self._running = False
        if self._timer is not None:
            self._timer.stop()
            self._timer = None
        try:
            self._camera_service.close()
        except Exception as error:
            self._report_error("Camera release failed", error)
        self.status_changed.emit("stopped")
        self.finished.emit()

    def _report_error(self, context: str, error: Exception | str) -> None:
        self.error_occurred.emit(f"{context}: {error}")
