# Detection Pipeline

The implemented service pipeline is:

1. Open the default webcam.
2. Read a frame through `CameraService`.
3. Run the loaded Ultralytics model through `DetectionService`.
4. Convert model results into domain `Detection` values.
5. Emit the frame, detections and `PerformanceMetrics` through `DetectionWorker` signals.

The worker performs those operations sequentially in a `QThread`-owned event loop. A zero-interval timer schedules the next cycle only after the current cycle has completed, so there is no frame queue. A stop request received during inference is handled immediately after that inference returns.

The lifecycle is `initializing -> ready -> running -> stopped`. Initialization errors and processing errors are emitted as error signals, followed by camera release and `finished`.

The model is loaded lazily once per `DetectionService` instance. Each subsequent frame reuses the same model object.

The service validates that input frames are non-empty BGR images and that confidence thresholds are in the range `0..1`. Ultralytics coordinates are clipped to the frame and converted to integer `x`, `y`, `width` and `height` values.

Tests inject both a fake model and a fake compute runtime. They therefore cover model loading, result conversion, inference errors and CUDA fallback without downloading weights or requiring a GPU.

Worker integration tests inject fake camera and detection services. They verify frame and detection signals, metric emission, confidence updates, initialization and inference errors, normal and in-flight stops, camera release and continued UI-thread timer activity while inference is blocked.