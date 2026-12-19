"""Typed values shared by the application services."""

from dataclasses import dataclass
from math import isfinite
from numbers import Real
from typing import Literal

DeviceKind = Literal["cpu", "cuda"]
DevicePreference = Literal["auto", "cpu", "cuda"]


@dataclass(frozen=True, slots=True)
class ComputeDevice:
    """Describe the compute device selected for inference."""

    kind: DeviceKind
    torch_device: str
    display_name: str
    warning: str | None = None

    def __post_init__(self) -> None:
        if self.kind == "cpu" and self.torch_device != "cpu":
            raise ValueError("A CPU device must use the 'cpu' torch device.")
        if self.kind == "cuda" and not self.torch_device.startswith("cuda"):
            raise ValueError("A CUDA device must use a CUDA torch device.")
        if not self.display_name.strip():
            raise ValueError("The device display name cannot be empty.")


@dataclass(frozen=True, slots=True)
class Detection:
    """An object detection and its bounding box in pixel coordinates."""

    class_name: str
    confidence: float
    x: int
    y: int
    width: int
    height: int

    def __post_init__(self) -> None:
        if not self.class_name.strip():
            raise ValueError("The detection class name cannot be empty.")
        if isinstance(self.confidence, bool) or not isinstance(self.confidence, Real):
            raise TypeError("Detection confidence must be a real number.")
        confidence = float(self.confidence)
        if not isfinite(confidence) or not 0.0 <= confidence <= 1.0:
            raise ValueError("Detection confidence must be between 0 and 1.")
        object.__setattr__(self, "confidence", confidence)
        for name in ("x", "y", "width", "height"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"Detection {name} must be an integer.")
            if value < 0:
                raise ValueError(f"Detection {name} cannot be negative.")
        if self.width == 0 or self.height == 0:
            raise ValueError("Detection width and height must be greater than zero.")


@dataclass(frozen=True, slots=True)
class PerformanceMetrics:
    """Rolling performance values emitted by the processing worker."""

    capture_fps: float
    inference_fps: float
    average_inference_ms: float

    def __post_init__(self) -> None:
        for name in ("capture_fps", "inference_fps", "average_inference_ms"):
            value = getattr(self, name)
            if not isinstance(value, Real) or not isfinite(float(value)) or value < 0:
                raise ValueError(f"Performance metric {name} must be finite and non-negative.")
            object.__setattr__(self, name, float(value))
