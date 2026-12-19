# Testing

The test suite uses pytest. Qt worker tests use pytest-qt and simulated services so they do not require a physical webcam, a downloaded model or a GPU.

Run all current tests with:

```powershell
python -m pytest
```

Focused commands:

```powershell
python -m pytest tests/unit
python -m pytest tests/integration
```

The current suite covers the package layout, domain validation, camera lifecycle, model loading, result conversion, input validation, inference errors, CUDA fallback and the asynchronous worker lifecycle. Worker tests verify signals, confidence updates, error propagation, normal and in-flight stops, camera release and main-thread responsiveness. Tests inject fake camera/model/runtime objects, so they do not download weights or require a physical webcam or GPU.

UI integration tests cover initial state, controls, detection and metric rendering, error display, aspect-ratio resizing and Start/Stop/Start/close lifecycle behavior using simulated services.

## Local model measurement

A local CPU measurement was run with `yolo11n.pt`, a fixed black BGR frame at 640x480, five warm-up inferences and twenty measured inferences. The active environment used the CPU PyTorch wheel on the development machine:

| Measurement | Result |
| --- | ---: |
| Mean inference time | 28.95 ms |
| Median inference time | 26.09 ms |
| Minimum | 21.28 ms |
| Maximum | 47.62 ms |

This is model inference time only. It does not represent end-to-end application FPS, webcam capture latency, image conversion time or UI painting time. It is a local reference measurement rather than a performance guarantee for another machine, input image or PyTorch device.