# YOLO Live Detection

Windows desktop application for displaying live webcam frames and YOLO object detections.

## Status

The Qt worker and desktop interface are implemented and tested. The application is ready for a local webcam test after installation.

## Features

- Live webcam preview with aspect-ratio preservation.
- COCO object detection with an Ultralytics YOLO model.
- Configurable confidence threshold.
- Optional bounding boxes and a current-frame detection list.
- Camera and inference performance metrics.
- CPU and CUDA device reporting.
- Automatic camera probing across indices 0 through 3 with DirectShow and Media Foundation.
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

For a clean CPU development environment, use:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade "pip<27"
python -m pip install "torch>=2.14,<2.17" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"
```

CUDA installation is documented separately in [docs/INSTALLATION.md](docs/INSTALLATION.md). Use a separate `.venv-cuda` environment; do not replace the CPU wheel in `.venv`.

The verified CUDA environment uses the official `cu130` wheels `torch==2.14.1+cu130` and `torchvision==0.29.1+cu130`. Use the `install-cuda`, `verify-cuda` and `run-cuda` tasks, or the commands in the installation guide.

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

The normal application mode is automatic: it uses CUDA after a real allocation and synchronization check, otherwise it uses CPU and displays a warning. Set `YOLO_LIVE_DEVICE=cuda` to make CUDA mandatory; initialization errors are then displayed instead of being silently downgraded to CPU.

The first start may download the configured YOLO model. The interface opens with the camera stopped. Use `Start` to initialize the webcam and model, adjust the confidence threshold as needed, and use `Stop` before closing the window.

When starting a session, the application tries camera indices `0`, `1`, `2` and `3`. Each index is probed with DirectShow and then Media Foundation when those OpenCV backends are available. If no camera opens, the error reports the attempted indices; also check Windows camera privacy permissions and applications that may already be using the device.

## Documentation

- [Installation](docs/INSTALLATION.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Development](docs/DEVELOPMENT.md)
- [Testing](docs/TESTING.md)
- [Documentation index](docs/README.md)