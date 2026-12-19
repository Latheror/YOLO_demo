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


def _available_windows_backends() -> tuple[tuple[int, str], ...]:
    candidates = (
        (cv2.CAP_DSHOW, "DirectShow"),
        (cv2.CAP_MSMF, "Media Foundation"),
    )
    registry = getattr(cv2, "videoio_registry", None)
    if registry is None:
        return candidates
    available = set(registry.getBackends())
    return tuple(candidate for candidate in candidates if candidate[0] in available)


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
    attempts: list[str] = []
    backends = _available_windows_backends()
    for backend, backend_name in backends:
        capture: CameraCapture | None = None
        try:
            capture = cv2.VideoCapture(camera_index, backend)
            if capture.isOpened():
                return capture
            attempts.append(backend_name)
        except Exception as error:
            attempts.append(f"{backend_name}: {error}")
        finally:
            if capture is not None:
                with suppress(Exception):
                    capture.release()
    backend_text = ", ".join(attempts) if attempts else "no supported Windows backend"
    raise CameraOpenError(f"Unable to open webcam at index {camera_index}; tried {backend_text}.")


class CameraService:
    """Manage one OpenCV webcam and return validated frames."""

    def __init__(
        self,
        camera_index: int = 0,
        camera_indices: tuple[int, ...] | None = None,
        frame_width: int = 1280,
        frame_height: int = 720,
        capture_factory: CameraFactory | None = None,
    ) -> None:
        indices = camera_indices if camera_indices is not None else (camera_index,)
        if not indices or any(index < 0 for index in indices):
            raise ValueError("Camera indices must contain at least one non-negative index.")
        if frame_width <= 0 or frame_height <= 0:
            raise ValueError("The requested frame dimensions must be positive.")
        self._camera_indices = tuple(indices)
        self._frame_width = frame_width
        self._frame_height = frame_height
        self._capture_factory = capture_factory or _create_default_capture
        self._capture: CameraCapture | None = None
        self._active_camera_index: int | None = None

    @property
    def camera_index(self) -> int | None:
        """Return the index of the active webcam, if one is open."""
        return self._active_camera_index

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
        failures: list[str] = []
        for camera_index in self._camera_indices:
            capture: CameraCapture | None = None
            try:
                capture = self._capture_factory(camera_index)
                if not capture.isOpened():
                    self._release_capture(capture)
                    failures.append(f"index {camera_index}: device did not open")
                    continue
                capture.set(cv2.CAP_PROP_FRAME_WIDTH, self._frame_width)
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self._frame_height)
            except CameraOpenError as error:
                failures.append(f"index {camera_index}: {error}")
                continue
            except Exception as error:
                if capture is not None:
                    with suppress(CameraReleaseError):
                        self._release_capture(capture)
                failures.append(f"index {camera_index}: {error}")
                continue
            self._capture = capture
            self._active_camera_index = camera_index
            return
        details = "; ".join(failures) if failures else "no camera index was attempted"
        indices = ", ".join(str(index) for index in self._camera_indices)
        raise CameraOpenError(
            f"Unable to open a webcam. Tried indices {indices}. {details} "
            "Check that the camera is connected, available in Windows privacy settings "
            "and not in use by another application."
        )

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
        self._active_camera_index = None

    def _discard_capture(self) -> None:
        capture = self._capture
        if capture is None:
            return
        self._release_capture(capture)
        self._capture = None
        self._active_camera_index = None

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
