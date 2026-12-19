# User Guide

## Interface

The main window is divided into a live video area and a right-hand control panel. The video keeps its original proportions when the window is resized. Detection boxes and labels are drawn over the latest frame when overlays are enabled.

The control panel contains:

- **Camera**: current camera state, `Start` and `Stop` buttons.
- **Detection**: confidence threshold and the bounding-box visibility switch.
- **Performance**: capture FPS, inference FPS and average inference time.
- **Detections**: the class, confidence and pixel bounding box for every detection in the current frame.

The bottom status bar reports model state, compute device, camera state and the latest error message.

## Start and stop

1. Start the application with `python -m yolo_live.main`.
2. Click `Start`. The status changes to `Initializing` while the camera and model are prepared, then to `Running` when frames are being processed.
3. Adjust `Confidence` between `0.00` and `1.00`. The new value applies to subsequent frames.
4. Clear `Show bounding boxes` to hide overlays without stopping detection or the detection table.
5. Click `Stop` before changing camera sessions or closing the application.

The initial screen contains no fabricated FPS or inference values. Metrics appear after the first completed inference. The application can be started again after a clean stop.

## Metrics

- **Capture FPS**: frames read from the webcam per second.
- **Inference FPS**: completed model inferences per second.
- **Inference**: average duration of completed inferences in milliseconds.

These values are emitted by the worker and updated from the UI thread. They describe the current worker session.

## Common errors

- **Unable to open a webcam**: the application tries indices `0`, `1`, `2` and `3`. For each index it tries DirectShow and then Media Foundation when available. Check the reported indices, that the camera is connected, Windows camera privacy permissions are enabled and no other application is using the device.
- **Unable to load YOLO model**: check the network connection on first use and verify that the model file can be downloaded or accessed.
- **CUDA initialization failed; using CPU**: the application could not validate the CUDA runtime and automatically continues on CPU. This is a warning, not a detection failure.
- **Frame processing failed**: stop and restart the session. If the error persists, check the camera and model installation.

Stopping or closing the window requests an orderly worker shutdown. The camera is released before the session ends.