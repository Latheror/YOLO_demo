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

The current suite covers the package layout, domain validation, camera lifecycle, model loading, result conversion, input validation, inference errors, automatic CUDA fallback, explicit CUDA failures and the asynchronous worker lifecycle. Worker tests verify signals, confidence updates, error propagation, normal and in-flight stops, camera release and main-thread responsiveness. Tests inject fake camera/model/runtime objects, so they do not download weights or require a physical webcam or GPU.

UI integration tests cover initial state, controls, detection and metric rendering, error display, aspect-ratio resizing and Start/Stop/Start/close lifecycle behavior using simulated services.

## RTX 5080 validation and benchmark

A real validation was run on the RTX 5080 using `.venv-cuda`, `torch 2.14.1+cu130`, `torchvision 0.29.1+cu130`, CUDA runtime `13.0` and `yolo11n.pt`. `torch.cuda.is_available()` returned `True`, the device name was `NVIDIA GeForce RTX 5080`, compute capability was `(12, 0)`, a synchronized CUDA tensor operation returned `20.0`, and the synchronized YOLO inference results used `cuda:0`. `nvidia-smi` reported 2999 MiB used out of 16303 MiB during the run.

The comparison used the same model, fixed black BGR frame at 640x480, confidence `0.5`, five warm-up inferences and thirty measured inferences per device. CUDA was synchronized before and after every measured inference:

| Device | Mean | Median | Minimum | Maximum |
| --- | ---: | ---: | ---: | ---: |
| CPU (`torch 2.14.1+cu130`, forced CPU) | 19.520 ms | 19.481 ms | 18.648 ms | 20.451 ms |
| RTX 5080 (`cuda:0`) | 8.262 ms | 7.853 ms | 6.420 ms | 11.101 ms |

The measured mean speedup was `2.36x` on this run. The Ultralytics `DetectionPredictor` backend and result tensors were verified on `cuda:0`; the top-level `YOLO.model` reference remains a CPU-side wrapper in this Ultralytics version and is not the predictor backend used for inference.

These timings measure model inference only. They do not represent end-to-end application FPS, webcam capture latency, image conversion time or UI painting time. They are a local reference measurement, not a performance guarantee for another machine, input image or PyTorch device.