"""Camera, detection and performance controls."""

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from yolo_live.domain.detection import PerformanceMetrics


class ControlPanel(QWidget):
    """Expose user controls without owning camera or detection logic."""

    start_requested = Signal()
    stop_requested = Signal()
    confidence_changed = Signal(float)
    show_boxes_changed = Signal(bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.start_button = QPushButton("Start")
        self.stop_button = QPushButton("Stop")
        self.camera_status = QLabel("Stopped")
        self.model_status = QLabel("Idle")
        self.device_status = QLabel("--")
        self.confidence_spin = QDoubleSpinBox()
        self.confidence_spin.setRange(0.0, 1.0)
        self.confidence_spin.setSingleStep(0.05)
        self.confidence_spin.setDecimals(2)
        self.confidence_spin.setValue(0.5)
        self.confidence_spin.setSuffix(" confidence")
        self.confidence_spin.setToolTip("Minimum confidence required for a detection")
        self.show_boxes = self._create_show_boxes()
        self.capture_fps = QLabel("--")
        self.inference_fps = QLabel("--")
        self.inference_ms = QLabel("--")
        self._build_layout()
        self._connect_signals()
        self.set_camera_state("Stopped", can_start=True, can_stop=False)

    def _create_show_boxes(self) -> QCheckBox:
        checkbox = QCheckBox("Show bounding boxes")
        checkbox.setChecked(True)
        return checkbox

    def _build_layout(self) -> None:
        camera_group = QGroupBox("Camera")
        camera_layout = QVBoxLayout(camera_group)
        camera_layout.addWidget(self._field_row("Status", self.camera_status))
        button_layout = QVBoxLayout()
        button_layout.setSpacing(6)
        button_layout.addWidget(self.start_button)
        button_layout.addWidget(self.stop_button)
        camera_layout.addLayout(button_layout)

        detection_group = QGroupBox("Detection")
        detection_layout = QFormLayout(detection_group)
        detection_layout.addRow("Confidence", self.confidence_spin)
        detection_layout.addRow("Overlays", self.show_boxes)

        performance_group = QGroupBox("Performance")
        performance_layout = QFormLayout(performance_group)
        performance_layout.addRow("Capture FPS", self.capture_fps)
        performance_layout.addRow("Inference FPS", self.inference_fps)
        performance_layout.addRow("Inference", self.inference_ms)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)
        layout.addWidget(camera_group)
        layout.addWidget(detection_group)
        layout.addWidget(performance_group)
        layout.addStretch(1)

    @staticmethod
    def _field_row(label: str, value: QLabel) -> QWidget:
        row = QWidget()
        layout = QFormLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addRow(label, value)
        return row

    def _connect_signals(self) -> None:
        self.start_button.clicked.connect(self.start_requested)
        self.stop_button.clicked.connect(self.stop_requested)
        self.confidence_spin.valueChanged.connect(self.confidence_changed)
        self.show_boxes.toggled.connect(self.show_boxes_changed)

    def set_camera_state(self, status: str, *, can_start: bool, can_stop: bool) -> None:
        self.camera_status.setText(status)
        self.start_button.setEnabled(can_start)
        self.stop_button.setEnabled(can_stop)

    def set_model_state(self, status: str, device: str = "--") -> None:
        self.model_status.setText(status)
        self.device_status.setText(device)

    def set_performance(self, metrics: PerformanceMetrics | None) -> None:
        if metrics is None:
            self.capture_fps.setText("--")
            self.inference_fps.setText("--")
            self.inference_ms.setText("--")
            return
        self.capture_fps.setText(f"{metrics.capture_fps:.1f}")
        self.inference_fps.setText(f"{metrics.inference_fps:.1f}")
        self.inference_ms.setText(f"{metrics.average_inference_ms:.1f} ms")
