# Architecture

The application has four responsibilities: the PySide6 interface, webcam capture, YOLO inference and typed domain data.

The V1 uses one sequential worker in a `QThread`. The worker reads a frame, performs inference, emits the result and continues with the next frame. The UI never directly calls OpenCV or Ultralytics.

`MainWindow` owns the presentation widgets and one worker session. `VideoWidget` paints the latest frame and optional overlays, `ControlPanel` emits user intents, and `DetectionPanel` renders the latest detection table. Start creates a fresh worker and thread; Stop and window close request an orderly shutdown. The next Start creates a new session after `thread.finished`, which keeps camera ownership and model work outside the UI thread.

See [the architecture document](../ARCHITECTURE.md) for the component diagram and detailed boundaries.