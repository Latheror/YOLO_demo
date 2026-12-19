"""Live video surface with optional detection overlays."""

from collections.abc import Sequence

import cv2
import numpy as np
from PySide6.QtCore import QRect, QSize, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen
from PySide6.QtWidgets import QWidget

from yolo_live.domain.detection import Detection


class VideoWidget(QWidget):
    """Render the latest BGR frame while preserving its aspect ratio."""

    _background = QColor("#10151a")
    _accent = QColor("#42c8a5")
    _muted = QColor("#8e9aa5")

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._image: QImage | None = None
        self._detections: tuple[Detection, ...] = ()
        self._show_boxes = True
        self._placeholder = "Press Start to connect the camera"
        self.setMinimumSize(640, 360)
        self.setSizePolicy(
            self.sizePolicy().horizontalPolicy(),
            self.sizePolicy().verticalPolicy(),
        )

    def sizeHint(self) -> QSize:
        return QSize(960, 540)

    def set_frame(self, frame: np.ndarray) -> None:
        """Store a copied RGB image so the camera buffer can be reused safely."""
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.size == 0:
            return
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self._image = QImage(
            rgb_frame.data,
            rgb_frame.shape[1],
            rgb_frame.shape[0],
            rgb_frame.strides[0],
            QImage.Format.Format_RGB888,
        ).copy()
        self._placeholder = ""
        self.update()

    def set_detections(self, detections: Sequence[Detection]) -> None:
        """Update the overlays without affecting the detection pipeline."""
        normalized = tuple(detections)
        if normalized == self._detections:
            return
        self._detections = normalized
        self.update()

    def set_show_boxes(self, show_boxes: bool) -> None:
        """Toggle overlay rendering while keeping the video stream active."""
        if self._show_boxes == show_boxes:
            return
        self._show_boxes = show_boxes
        self.update()

    def clear(self, placeholder: str = "Press Start to connect the camera") -> None:
        """Clear the current image and overlays."""
        self._image = None
        self._detections = ()
        self._placeholder = placeholder
        self.update()

    def paintEvent(self, _event: object) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), self._background)
        if self._image is None:
            self._paint_placeholder(painter)
            return

        target = self._target_rect(self._image)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawImage(target, self._image)
        if self._show_boxes:
            self._paint_detections(painter, target, self._image.size())

    def _paint_placeholder(self, painter: QPainter) -> None:
        painter.setPen(self._muted)
        painter.setFont(QFont("Segoe UI", 12))
        painter.drawText(
            self.rect(),
            Qt.AlignmentFlag.AlignCenter,
            self._placeholder,
        )

    def _target_rect(self, image: QImage) -> QRect:
        scaled_size = image.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
        return QRect(
            (self.width() - scaled_size.width()) // 2,
            (self.height() - scaled_size.height()) // 2,
            scaled_size.width(),
            scaled_size.height(),
        )

    def _paint_detections(self, painter: QPainter, target: QRect, image_size: QSize) -> None:
        scale_x = target.width() / image_size.width()
        scale_y = target.height() / image_size.height()
        painter.setFont(QFont("Segoe UI", 9, QFont.Weight.DemiBold))
        for detection in self._detections:
            box = QRect(
                target.left() + round(detection.x * scale_x),
                target.top() + round(detection.y * scale_y),
                max(1, round(detection.width * scale_x)),
                max(1, round(detection.height * scale_y)),
            )
            painter.setPen(QPen(self._accent, 2))
            painter.drawRect(box)
            label = f"{detection.class_name}  {detection.confidence:.0%}"
            label_width = painter.fontMetrics().horizontalAdvance(label) + 12
            label_height = painter.fontMetrics().height() + 6
            label_top = max(target.top(), box.top() - label_height)
            label_rect = QRect(box.left(), label_top, label_width, label_height)
            painter.fillRect(label_rect, self._accent)
            painter.setPen(self._background)
            painter.drawText(
                label_rect,
                Qt.AlignmentFlag.AlignCenter,
                label,
            )
