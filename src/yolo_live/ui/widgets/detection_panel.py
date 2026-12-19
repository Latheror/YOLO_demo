"""Scrollable current-frame detection table."""

from collections.abc import Sequence

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHeaderView,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from yolo_live.domain.detection import Detection


class DetectionPanel(QWidget):
    """Display detections from the latest completed frame."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.count_label = QLabel("0 detections")
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(("Class", "Confidence", "Bounding box"))
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.ResizeMode.ResizeToContents
        )
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.addWidget(self.count_label)
        layout.addWidget(self.table, 1)
        self._last_detections: tuple[Detection, ...] = ()

    def set_detections(self, detections: Sequence[Detection]) -> None:
        normalized = tuple(detections)
        if normalized == self._last_detections:
            return
        self._last_detections = normalized
        suffix = "s" if len(normalized) != 1 else ""
        self.count_label.setText(f"{len(normalized)} detection{suffix}")
        self.table.setRowCount(len(normalized))
        for row, detection in enumerate(normalized):
            values = (
                detection.class_name,
                f"{detection.confidence:.1%}",
                (f"x {detection.x}, y {detection.y}, {detection.width} x {detection.height}"),
            )
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                if column == 1:
                    item.setTextAlignment(
                        Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                    )
                self.table.setItem(row, column, item)

    def clear(self) -> None:
        self._last_detections = ()
        self.count_label.setText("0 detections")
        self.table.setRowCount(0)
