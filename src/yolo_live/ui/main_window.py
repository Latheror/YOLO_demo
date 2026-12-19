"""Main application window and Qt worker orchestration."""

from collections.abc import Callable, Sequence
from os import environ
from typing import cast

import numpy as np
from PySide6.QtCore import Qt, QThread
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from yolo_live.config import (
    DEFAULT_CAMERA_INDEX,
    DEFAULT_CAMERA_INDICES,
    DEFAULT_FRAME_HEIGHT,
    DEFAULT_FRAME_WIDTH,
    DEFAULT_MODEL_NAME,
)
from yolo_live.domain.detection import Detection, DevicePreference, PerformanceMetrics
from yolo_live.services.camera_service import CameraService
from yolo_live.services.detection_service import DetectionService
from yolo_live.ui.widgets.control_panel import ControlPanel
from yolo_live.ui.widgets.detection_panel import DetectionPanel
from yolo_live.ui.widgets.video_widget import VideoWidget
from yolo_live.workers.detection_worker import (
    CameraWorkerService,
    DetectionWorker,
    DetectionWorkerService,
)

CameraServiceFactory = Callable[[], CameraWorkerService]
DetectionServiceFactory = Callable[[], DetectionWorkerService]


def _create_camera_service() -> CameraService:
    return CameraService(
        camera_index=DEFAULT_CAMERA_INDEX,
        camera_indices=DEFAULT_CAMERA_INDICES,
        frame_width=DEFAULT_FRAME_WIDTH,
        frame_height=DEFAULT_FRAME_HEIGHT,
    )


def _create_detection_service() -> DetectionService:
    preference = environ.get("YOLO_LIVE_DEVICE", "auto").strip().lower()
    return DetectionService(
        model_name=DEFAULT_MODEL_NAME,
        device_preference=cast(DevicePreference, preference),
    )


class MainWindow(QMainWindow):
    """Coordinate presentation widgets and one worker session at a time."""

    def __init__(
        self,
        camera_service_factory: CameraServiceFactory | None = None,
        detection_service_factory: DetectionServiceFactory | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._camera_service_factory = camera_service_factory or _create_camera_service
        self._detection_service_factory = detection_service_factory or _create_detection_service
        self._thread: QThread | None = None
        self._worker: DetectionWorker | None = None
        self._closing = False
        self._last_error = False
        self._build_ui()
        self._apply_theme()
        self._connect_ui()
        self._set_idle_state()

    def _build_ui(self) -> None:
        self.setWindowTitle("YOLO Live Detection")
        self.setMinimumSize(1024, 640)
        self.resize(1360, 820)
        self.video_widget = VideoWidget()
        self.control_panel = ControlPanel()
        self.detection_panel = DetectionPanel()

        sidebar = QWidget()
        sidebar.setMinimumWidth(360)
        sidebar.setMaximumWidth(460)
        sidebar_layout = QVBoxLayout(sidebar)
        sidebar_layout.setContentsMargins(0, 0, 0, 0)
        sidebar_layout.setSpacing(16)
        sidebar_layout.addWidget(self.control_panel)
        sidebar_layout.addWidget(self.detection_panel, 1)

        central = QWidget()
        layout = QHBoxLayout(central)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(18)
        layout.addWidget(self.video_widget, 1)
        layout.addWidget(sidebar)
        self.setCentralWidget(central)

        self._model_status = QLabel("Model: idle")
        self._device_status = QLabel("Device: --")
        self._camera_status = QLabel("Camera: stopped")
        self._message_status = QLabel("Ready")
        status_bar = QStatusBar()
        status_bar.addWidget(self._message_status, 1)
        status_bar.addPermanentWidget(self._model_status)
        status_bar.addPermanentWidget(self._device_status)
        status_bar.addPermanentWidget(self._camera_status)
        self.setStatusBar(status_bar)

    def _apply_theme(self) -> None:
        self.setStyleSheet(
            """
			QMainWindow, QWidget { background: #171d23; color: #e5ebef; }
			QGroupBox {
				border: 1px solid #303a43;
				border-radius: 5px;
				margin-top: 10px;
				padding: 12px 10px 10px 10px;
				font-weight: 600;
			}
			QGroupBox::title {
				subcontrol-origin: margin;
				left: 10px;
				padding: 0 5px;
				color: #42c8a5;
			}
			QPushButton {
				min-height: 34px;
				border: 1px solid #3e4b55;
				border-radius: 4px;
				background: #25303a;
				color: #e5ebef;
				padding: 0 12px;
			}
			QPushButton:hover:enabled { background: #30404b; border-color: #42c8a5; }
			QPushButton:pressed:enabled { background: #1f2a31; }
			QPushButton:disabled { color: #6f7b84; background: #1b2228; }
			QDoubleSpinBox, QTableWidget {
				border: 1px solid #34414b;
				border-radius: 3px;
				background: #11171c;
				color: #e5ebef;
				padding: 4px;
			}
			QHeaderView::section {
				background: #222c34;
				color: #aab6bf;
				border: 0;
				padding: 5px;
			}
			QTableWidget { gridline-color: #29343d; }
			QStatusBar { background: #11171c; color: #9eabb4; }
			QCheckBox::indicator:checked { background: #42c8a5; border: 1px solid #42c8a5; }
			"""
        )

    def _connect_ui(self) -> None:
        self.control_panel.start_requested.connect(self._start_worker)
        self.control_panel.stop_requested.connect(self._request_stop)
        self.control_panel.confidence_changed.connect(self._update_confidence)
        self.control_panel.show_boxes_changed.connect(self.video_widget.set_show_boxes)

    def _start_worker(self) -> None:
        if self._thread is not None:
            return
        self._last_error = False
        self._message_status.setText("Initializing camera and model...")
        self.video_widget.clear("Loading model and connecting camera...")
        self.detection_panel.clear()
        self.control_panel.set_performance(None)
        self.control_panel.set_camera_state("Initializing", can_start=False, can_stop=True)
        self._camera_status.setText("Camera: initializing")
        self._model_status.setText("Model: loading")
        self._device_status.setText("Device: --")
        try:
            camera_service = self._camera_service_factory()
            detection_service = self._detection_service_factory()
            worker = DetectionWorker(
                camera_service,
                detection_service,
                self.control_panel.confidence_spin.value(),
            )
        except Exception as error:
            self._show_error(f"Unable to start worker: {error}")
            self._set_idle_state()
            return

        thread = QThread(self)
        worker.moveToThread(thread)
        worker.frame_ready.connect(self._on_frame)
        worker.detections_ready.connect(self._on_detections)
        worker.metrics_ready.connect(self._on_metrics)
        worker.status_changed.connect(self._on_worker_status)
        worker.error_occurred.connect(self._show_error)
        thread.started.connect(worker.start)
        worker.finished.connect(thread.quit, Qt.ConnectionType.DirectConnection)
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(self._on_thread_finished)
        thread.finished.connect(thread.deleteLater)
        self._thread = thread
        self._worker = worker
        thread.start()

    def _request_stop(self) -> None:
        worker = self._worker
        if worker is None:
            return
        self.control_panel.set_camera_state("Stopping", can_start=False, can_stop=False)
        self._camera_status.setText("Camera: stopping")
        self._message_status.setText("Stopping camera...")
        worker.stop_requested.emit()

    def _update_confidence(self, confidence: float) -> None:
        worker = self._worker
        if worker is not None:
            worker.confidence_requested.emit(confidence)

    def _on_frame(self, frame: object) -> None:
        if isinstance(frame, np.ndarray):
            self.video_widget.set_frame(frame)

    def _on_detections(self, detections: object) -> None:
        if isinstance(detections, Sequence) and all(
            isinstance(detection, Detection) for detection in detections
        ):
            typed_detections = tuple(detections)
            self.video_widget.set_detections(typed_detections)
            self.detection_panel.set_detections(typed_detections)

    def _on_metrics(self, metrics: object) -> None:
        if isinstance(metrics, PerformanceMetrics):
            self.control_panel.set_performance(metrics)

    def _on_worker_status(self, status: str) -> None:
        if status == "initializing":
            self._model_status.setText("Model: loading")
            return
        if status.startswith("ready: "):
            device = status.removeprefix("ready: ")
            self._model_status.setText("Model: ready")
            self._device_status.setText(f"Device: {device}")
            return
        if status == "running":
            self.control_panel.set_camera_state("Running", can_start=False, can_stop=True)
            self._camera_status.setText("Camera: running")
            self._message_status.setText("Live detection active")
            return
        if status == "stopped":
            self._camera_status.setText("Camera: stopped")

    def _on_thread_finished(self) -> None:
        self._thread = None
        self._worker = None
        self._set_idle_state()
        if self._closing:
            self._closing = False
            self.close()

    def _set_idle_state(self) -> None:
        self.control_panel.set_camera_state("Stopped", can_start=True, can_stop=False)
        self._camera_status.setText("Camera: stopped")
        if not self._last_error:
            self._message_status.setText("Ready")
        self.video_widget.clear()

    def _show_error(self, message: str) -> None:
        self._last_error = True
        self._message_status.setText(f"Error: {message}")

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._thread is not None and self._thread.isRunning():
            self._closing = True
            event.ignore()
            self._request_stop()
            return
        event.accept()
