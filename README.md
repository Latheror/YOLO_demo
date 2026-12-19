# YOLO Live Detection

Windows desktop application for displaying live webcam frames and YOLO object detections.

## Status

The Qt worker and desktop interface are implemented and tested. The application is ready for a local webcam test after installation.

## Planned features

- Live webcam preview with aspect-ratio preservation.
- COCO object detection with an Ultralytics YOLO model.
- Configurable confidence threshold.
- Optional bounding boxes and a current-frame detection list.
- Camera and inference performance metrics.
- CPU and CUDA device reporting.
- Automated tests without a physical webcam or GPU.

## Technology

- Python 3.11
- PySide6
- OpenCV
- Ultralytics YOLO
- PyTorch
- pytest, pytest-qt, Ruff and mypy

## Setup

See [docs/INSTALLATION.md](docs/INSTALLATION.md) for CPU and NVIDIA CUDA installation instructions.

The standard development setup is:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

## Development commands

```powershell
python -m pytest
ruff check .
ruff format --check .
python -m mypy
```

The same commands are available through the tasks in `.vscode/tasks.json`.

## Run the application

```powershell
python -m yolo_live.main
```

The first start may download the configured YOLO model. The interface opens with the camera stopped. Use `Start` to initialize the webcam and model, adjust the confidence threshold as needed, and use `Stop` before closing the window.

## Documentation

- [Installation](docs/INSTALLATION.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Development](docs/DEVELOPMENT.md)
- [Testing](docs/TESTING.md)
- [Documentation index](docs/README.md)