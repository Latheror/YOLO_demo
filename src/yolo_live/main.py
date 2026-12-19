"""Application entry point."""

import sys

from PySide6.QtWidgets import QApplication, QStyleFactory

from yolo_live.ui.main_window import MainWindow


def main() -> None:
    """Start the desktop application."""
    application = QApplication(sys.argv)
    application.setApplicationName("YOLO Live Detection")
    application.setStyle(QStyleFactory.create("Fusion"))
    window = MainWindow()
    window.show()
    raise SystemExit(application.exec())


if __name__ == "__main__":
    main()
