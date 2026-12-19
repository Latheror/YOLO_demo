"""OpenCV webcam access isolated from the rest of the application."""

from collections.abc import Callable
from contextlib import suppress
from typing import Protocol

import cv2
import numpy as np


class CameraCapture(Protocol):
    """Minimal OpenCV capture interface required by :class:`CameraService`."""

    def isOpened(self) -> bool:
        """Return whether the capture device is open."""

    def read(self) -> tuple[bool, np.ndarray | None]:
        """Read the next frame from the device."""

    def release(self) -> None:
        """Release the device resources."""

    def set(self, property_id: int, value: float) -> bool:
        """Request a capture property value."""


CameraFactory = Callable[[int], CameraCapture]


class CameraServiceError(RuntimeError):
    """Base error for webcam lifecycle and frame acquisition failures."""


class CameraOpenError(CameraServiceError):
    """Raised when the requested webcam cannot be opened."""


class CameraNotOpenError(CameraServiceError):
    """Raised when a frame is requested before opening the webcam."""


class CameraReadError(CameraServiceError):
    """Raised when OpenCV cannot return a valid frame."""


class CameraReleaseError(CameraServiceError):
    """Raised when the webcam cannot be released cleanly."""


def _create_default_capture(camera_index: int) -> CameraCapture:
    return cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)


class CameraService:
    """Manage one OpenCV webcam and return validated frames."""

    def __init__(
        self,
        camera_index: int = 0,
        frame_width: int = 1280,
        frame_height: int = 720,
        capture_factory: CameraFactory | None = None,
    ) -> None:
        if camera_index < 0:
            raise ValueError("The camera index cannot be negative.")
        if frame_width <= 0 or frame_height <= 0:
            raise ValueError("The requested frame dimensions must be positive.")
        self._camera_index = camera_index
        self._frame_width = frame_width
        self._frame_height = frame_height
        self._capture_factory = capture_factory or _create_default_capture
        self._capture: CameraCapture | None = None

    @property
    def is_open(self) -> bool:
        """Return whether the webcam is currently open."""
        return self._capture is not None and self._capture.isOpened()

    def open(self) -> None:
        """Open the configured webcam and request the target frame size."""
        if self.is_open:
            return
        try:
            self._discard_capture()
        except CameraReleaseError as error:
            raise CameraOpenError(f"Unable to release the previous webcam: {error}") from error
        capture: CameraCapture | None = None
        try:
            capture = self._capture_factory(self._camera_index)
            if not capture.isOpened():
                self._release_capture(capture)
                raise CameraOpenError(f"Unable to open webcam at index {self._camera_index}.")
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, self._frame_width)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self._frame_height)
        except CameraOpenError:
            raise
        except Exception as error:
            if capture is not None:
                with suppress(CameraReleaseError):
                    self._release_capture(capture)
            raise CameraOpenError(
                f"Unable to initialize webcam at index {self._camera_index}: {error}"
            ) from error
        self._capture = capture

    def read(self) -> np.ndarray:
        """Read and validate one non-empty BGR frame."""
        if not self.is_open or self._capture is None:
            raise CameraNotOpenError("The webcam is not open.")
        try:
            success, frame = self._capture.read()
        except Exception as error:
            raise CameraReadError(f"Webcam frame acquisition failed: {error}") from error
        if not success or frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            raise CameraReadError("Webcam returned no valid frame.")
        return frame

    def close(self) -> None:
        """Release the webcam; calling this method repeatedly is safe."""
        capture = self._capture
        if capture is None:
            return
        try:
            self._release_capture(capture)
        except CameraReleaseError:
            self._capture = capture
            raise
        self._capture = None

    def _discard_capture(self) -> None:
        capture = self._capture
        if capture is None:
            return
        self._release_capture(capture)
        self._capture = None

    @staticmethod
    def _release_capture(capture: CameraCapture) -> None:
        try:
            capture.release()
        except Exception as error:
            raise CameraReleaseError(f"Unable to release webcam: {error}") from error

    def __enter__(self) -> "CameraService":
        self.open()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
