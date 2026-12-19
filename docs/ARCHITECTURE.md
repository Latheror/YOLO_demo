# Architecture

The V1 uses a small layered structure rather than a general-purpose framework.

```mermaid
flowchart LR
    UI[PySide6 UI]
    Worker[DetectionWorker in QThread]
    Camera[CameraService]
    Detection[DetectionService]
    Model[Ultralytics YOLO]
    UI -->|Qt signals and slots| Worker
    Worker --> Camera
    Worker --> Detection
    Detection --> Model
    Worker -->|frames, detections, metrics, errors| UI
```

## Threading

One `DetectionWorker` object is moved to one `QThread`. The worker creates a zero-interval `QTimer` after its queued `start()` slot runs. Each timer callback performs exactly this sequence:

1. Read one frame.
2. Run inference on that frame.
3. Emit the frame, detections and metrics.
4. Return to the worker event loop before reading the next frame.

The timer does not enqueue frames. Qt delivers the next timeout only after the current callback returns, so a slow inference cannot create an unbounded queue or increasing latency. Camera and inference calls never run in the UI thread.

The host connects `thread.started` to `worker.start`, `worker.finished` to `thread.quit` and `thread.finished` to `worker.deleteLater`. The host must wait for the thread to finish before destroying the `QThread` object.

## Worker lifecycle and synchronization

The worker emits `initializing`, `ready: <device>`, `running` and `stopped` status values. Initialization opens the camera and loads the model inside the worker thread. Initialization failures emit an error, release the camera and emit `finished` without starting the timer.

`stop_requested` and `confidence_requested` are Qt signals connected to worker slots. If an inference is active, the queued stop request is handled as soon as that inference returns. The worker then stops the timer, releases the camera, emits `stopped` and emits `finished`. This guarantees that resource cleanup and thread shutdown happen in order without destroying an active `QThread`.

The worker emits frames, `Detection` lists, `PerformanceMetrics`, status strings and error strings through Qt signals. No widget is accessed from the worker thread.

## Boundaries

- The UI does not access OpenCV capture objects or Ultralytics result objects.
- `CameraService` owns OpenCV camera resources.
- `DetectionService` owns model loading, device selection and result conversion.
- Domain data is represented by immutable `Detection` and `ComputeDevice` values.
- Qt signals carry results and errors across the worker boundary.

## Implemented core services

`CameraService` accepts an injectable capture factory. The production factory creates one OpenCV DirectShow capture, while tests use a fake capture to exercise open, read and release failures without a webcam.

`DetectionService` accepts an injectable model factory and compute runtime. Its production model factory creates `ultralytics.YOLO`; tests provide a fake model, so no weights are downloaded during automated tests. The model is loaded lazily and cached for the lifetime of the service.

CUDA is selected only after three checks: Torch reports CUDA availability, a device name can be read and a tensor allocation followed by synchronization succeeds. If any check fails, the service selects CPU and exposes an explicit warning through `ComputeDevice.warning`.

The implemented UI consumes these worker signals without accessing service internals. `MainWindow` owns one worker session at a time and schedules the finished `QThread` for deletion after its event loop stops.