"""Ultralytics YOLO inference isolated from the user interface."""

from collections.abc import Callable, Iterable, Mapping, Sequence
from math import ceil, floor, isfinite
from typing import Any, Protocol

import numpy as np
import torch
from ultralytics import YOLO

from yolo_live.config import DEFAULT_CONFIDENCE_THRESHOLD, DEFAULT_MODEL_NAME
from yolo_live.domain.detection import ComputeDevice, Detection, DevicePreference


class DetectionModel(Protocol):
    """Minimal model interface used by the service and its tests."""

    def predict(
        self,
        source: np.ndarray,
        conf: float,
        device: str,
        verbose: bool,
    ) -> Iterable[Any]:
        """Run inference for one frame."""


ModelFactory = Callable[[str], DetectionModel]


class ComputeRuntime(Protocol):
    """Operations required to probe the real Torch CUDA runtime."""

    def cuda_available(self) -> bool:
        """Return whether Torch reports a CUDA runtime."""

    def cuda_device_name(self) -> str:
        """Return the name of the first CUDA device."""

    def validate_cuda(self, torch_device: str) -> None:
        """Perform a real allocation and synchronization on the CUDA device."""


class TorchRuntime:
    """Use PyTorch to detect and exercise the configured CUDA runtime."""

    def cuda_available(self) -> bool:
        return bool(torch.cuda.is_available())

    def cuda_device_name(self) -> str:
        return str(torch.cuda.get_device_name(0))

    def validate_cuda(self, torch_device: str) -> None:
        tensor = torch.zeros(1, device=torch_device)
        tensor.item()
        torch.cuda.synchronize()


class DetectionServiceError(RuntimeError):
    """Base error for model loading and inference failures."""


class ModelLoadError(DetectionServiceError):
    """Raised when the YOLO model cannot be loaded."""


class InferenceError(DetectionServiceError):
    """Raised when a frame cannot be processed or converted."""


class DeviceInitializationError(DetectionServiceError):
    """Raised when explicitly requested CUDA cannot be initialized."""


def _create_yolo_model(model_name: str) -> DetectionModel:
    return _UltralyticsModelAdapter(YOLO(model_name))


class _UltralyticsModelAdapter:
    """Adapt Ultralytics' broad predict signature to the service protocol."""

    def __init__(self, model: YOLO) -> None:
        self._model = model

    def predict(
        self,
        source: np.ndarray,
        conf: float,
        device: str,
        verbose: bool,
    ) -> Iterable[Any]:
        return self._model.predict(
            source=source,
            conf=conf,
            device=device,
            verbose=verbose,
        )


class DetectionService:
    """Load one YOLO model and convert its results into domain detections."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        model_factory: ModelFactory | None = None,
        runtime: ComputeRuntime | None = None,
        device_preference: DevicePreference = "auto",
    ) -> None:
        if not model_name.strip():
            raise ValueError("The YOLO model name cannot be empty.")
        if device_preference not in ("auto", "cpu", "cuda"):
            raise ValueError("The device preference must be 'auto', 'cpu' or 'cuda'.")
        self._model_name = model_name
        self._model_factory = model_factory or _create_yolo_model
        self._runtime = runtime or TorchRuntime()
        self._device_preference = device_preference
        self._model: DetectionModel | None = None
        self._device = self._select_device()

    @property
    def device(self) -> ComputeDevice:
        """Return the selected compute device and any fallback warning."""
        return self._device

    @property
    def model_loaded(self) -> bool:
        """Return whether the model has been loaded into memory."""
        return self._model is not None

    def load(self) -> None:
        """Load the YOLO model once; later calls reuse the same instance."""
        if self._model is not None:
            return
        try:
            model = self._model_factory(self._model_name)
        except Exception as error:
            raise ModelLoadError(
                f"Unable to load YOLO model '{self._model_name}': {error}"
            ) from error
        self._model = model

    def detect(
        self,
        frame: np.ndarray,
        confidence: float = DEFAULT_CONFIDENCE_THRESHOLD,
    ) -> list[Detection]:
        """Run inference on one BGR frame and return validated detections."""
        self._validate_input(frame, confidence)
        self.load()
        if self._model is None:
            raise InferenceError("The YOLO model is not available after loading.")
        try:
            results = self._model.predict(
                source=frame,
                conf=confidence,
                device=self._device.torch_device,
                verbose=False,
            )
            return self._convert_results(results, frame.shape[1], frame.shape[0])
        except DetectionServiceError:
            raise
        except Exception as error:
            raise InferenceError(f"YOLO inference failed: {error}") from error

    def _select_device(self) -> ComputeDevice:
        if self._device_preference == "cpu":
            return ComputeDevice("cpu", "cpu", "CPU")
        try:
            if not self._runtime.cuda_available():
                if self._device_preference == "cuda":
                    raise DeviceInitializationError(
                        "CUDA was explicitly requested, but PyTorch reports it unavailable."
                    )
                return ComputeDevice(
                    "cpu",
                    "cpu",
                    "CPU (CUDA unavailable)",
                    "CUDA unavailable; using CPU.",
                )
            torch_device = "cuda:0"
            device_name = self._runtime.cuda_device_name().strip()
            if not device_name:
                raise RuntimeError("CUDA returned an empty device name")
            self._runtime.validate_cuda(torch_device)
            return ComputeDevice("cuda", torch_device, f"CUDA: {device_name}")
        except DeviceInitializationError:
            raise
        except Exception as error:
            if self._device_preference == "cuda":
                raise DeviceInitializationError(f"CUDA initialization failed: {error}") from error
            warning = f"CUDA initialization failed; using CPU: {error}"
            return ComputeDevice("cpu", "cpu", "CPU (CUDA unavailable)", warning)

    @staticmethod
    def _validate_input(frame: np.ndarray, confidence: float) -> None:
        if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("Detection input must be a non-empty BGR image.")
        if frame.shape[0] == 0 or frame.shape[1] == 0 or frame.size == 0:
            raise ValueError("Detection input must be a non-empty BGR image.")
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            raise TypeError("Detection confidence must be a real number.")
        if not isfinite(float(confidence)) or not 0.0 <= float(confidence) <= 1.0:
            raise ValueError("Detection confidence must be between 0 and 1.")

    def _convert_results(
        self,
        results: Iterable[Any],
        frame_width: int,
        frame_height: int,
    ) -> list[Detection]:
        detections: list[Detection] = []
        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            coordinates = self._as_rows(getattr(boxes, "xyxy", None))
            confidences = self._as_values(getattr(boxes, "conf", None))
            class_indexes = self._as_values(getattr(boxes, "cls", None))
            if not len(coordinates) == len(confidences) == len(class_indexes):
                raise InferenceError("YOLO returned inconsistent box data.")
            names = getattr(result, "names", None) or getattr(self._model, "names", None)
            for coordinate, confidence, class_index in zip(
                coordinates, confidences, class_indexes, strict=True
            ):
                detections.append(
                    self._build_detection(
                        coordinate,
                        confidence,
                        class_index,
                        names,
                        frame_width,
                        frame_height,
                    )
                )
        return detections

    @staticmethod
    def _as_rows(value: Any) -> list[list[Any]]:
        values = value.tolist() if hasattr(value, "tolist") else value
        if values is None:
            return []
        return [list(row) for row in values]

    @staticmethod
    def _as_values(value: Any) -> list[Any]:
        values = value.tolist() if hasattr(value, "tolist") else value
        if values is None:
            return []
        return list(values)

    @classmethod
    def _build_detection(
        cls,
        coordinate: Sequence[Any],
        confidence: Any,
        class_index: Any,
        names: Any,
        frame_width: int,
        frame_height: int,
    ) -> Detection:
        if len(coordinate) != 4:
            raise InferenceError("YOLO returned an invalid bounding box.")
        try:
            left, top, right, bottom = (float(value) for value in coordinate)
            score = float(confidence)
            category = int(class_index)
        except (TypeError, ValueError, OverflowError) as error:
            raise InferenceError("YOLO returned non-numeric detection data.") from error
        if not all(isfinite(value) for value in (left, top, right, bottom, score)):
            raise InferenceError("YOLO returned non-finite detection data.")
        if right <= left or bottom <= top:
            raise InferenceError("YOLO returned a zero-area bounding box.")
        x = max(0, min(frame_width - 1, floor(left)))
        y = max(0, min(frame_height - 1, floor(top)))
        right_edge = max(x + 1, min(frame_width, ceil(right)))
        bottom_edge = max(y + 1, min(frame_height, ceil(bottom)))
        return Detection(
            class_name=cls._resolve_class_name(names, category),
            confidence=score,
            x=x,
            y=y,
            width=right_edge - x,
            height=bottom_edge - y,
        )

    @staticmethod
    def _resolve_class_name(names: Any, class_index: int) -> str:
        name: Any = None
        if isinstance(names, Mapping):
            name = names.get(class_index)
        elif (
            isinstance(names, Sequence)
            and not isinstance(names, (str, bytes))
            and 0 <= class_index < len(names)
        ):
            name = names[class_index]
        return str(name) if name is not None else str(class_index)
