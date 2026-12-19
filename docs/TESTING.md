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