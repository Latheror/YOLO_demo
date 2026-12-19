"""Unit tests for the YOLO service without model downloads or CUDA."""

from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pytest

from yolo_live.domain.detection import ComputeDevice
from yolo_live.services.detection_service import (
    DetectionService,
    DeviceInitializationError,
    InferenceError,
    ModelLoadError,
)


class FakeRuntime:
    def __init__(self, available: bool = False, validation_error: Exception | None = None) -> None:
        self.available = available
        self.validation_error = validation_error
        self.validated_devices: list[str] = []

    def cuda_available(self) -> bool:
        return self.available

    def cuda_device_name(self) -> str:
        return "Test GPU"

    def validate_cuda(self, torch_device: str) -> None:
        self.validated_devices.append(torch_device)
        if self.validation_error is not None:
            raise self.validation_error


class FakeModel:
    names: ClassVar[dict[int, str]] = {0: "person", 1: "bottle"}

    def __init__(self, results: list[object] | None = None, error: Exception | None = None) -> None:
        self.results = results or []
        self.error = error
        self.calls = 0
        self.last_kwargs: dict[str, object] = {}

    def predict(
        self,
        source: np.ndarray,
        conf: float,
        device: str,
        verbose: bool,
    ) -> list[object]:
        self.calls += 1
        self.last_kwargs = {"conf": conf, "device": device, "verbose": verbose}
        if self.error is not None:
            raise self.error
        return self.results


def _result() -> SimpleNamespace:
    boxes = SimpleNamespace(
        xyxy=np.array([[1.2, 2.4, 10.1, 20.9]]),
        conf=np.array([0.875]),
        cls=np.array([0]),
    )
    return SimpleNamespace(boxes=boxes, names={0: "person"})


def test_detection_service_loads_model_once_and_converts_results() -> None:
    model = FakeModel([_result()])
    factory_calls: list[str] = []

    def model_factory(name: str) -> FakeModel:
        factory_calls.append(name)
        return model

    service = DetectionService(
        model_name="test.pt",
        model_factory=model_factory,
        runtime=FakeRuntime(),
    )
    frame = np.zeros((30, 40, 3), dtype=np.uint8)

    first = service.detect(frame, confidence=0.6)
    second = service.detect(frame, confidence=0.6)

    assert factory_calls == ["test.pt"]
    assert model.calls == 2
    assert first == second
    assert first[0].class_name == "person"
    assert first[0].width == 10
    assert model.last_kwargs == {"conf": 0.6, "device": "cpu", "verbose": False}


def test_detection_service_selects_verified_cuda() -> None:
    runtime = FakeRuntime(available=True)
    service = DetectionService(model_factory=lambda _name: FakeModel(), runtime=runtime)

    assert service.device == ComputeDevice("cuda", "cuda:0", "CUDA: Test GPU")
    assert runtime.validated_devices == ["cuda:0"]


def test_detection_service_warns_when_cuda_is_unavailable() -> None:
    service = DetectionService(model_factory=lambda _name: FakeModel(), runtime=FakeRuntime())

    assert service.device == ComputeDevice(
        "cpu",
        "cpu",
        "CPU (CUDA unavailable)",
        "CUDA unavailable; using CPU.",
    )


def test_detection_service_rejects_explicit_cuda_when_unavailable() -> None:
    with pytest.raises(DeviceInitializationError, match="explicitly requested"):
        DetectionService(
            model_factory=lambda _name: FakeModel(),
            runtime=FakeRuntime(),
            device_preference="cuda",
        )


def test_detection_service_rejects_explicit_cuda_when_validation_fails() -> None:
    with pytest.raises(DeviceInitializationError, match="driver error"):
        DetectionService(
            model_factory=lambda _name: FakeModel(),
            runtime=FakeRuntime(available=True, validation_error=RuntimeError("driver error")),
            device_preference="cuda",
        )


def test_detection_service_falls_back_with_warning_when_cuda_validation_fails() -> None:
    runtime = FakeRuntime(available=True, validation_error=RuntimeError("driver error"))
    service = DetectionService(model_factory=lambda _name: FakeModel(), runtime=runtime)

    assert service.device.kind == "cpu"
    assert service.device.warning is not None
    assert "driver error" in service.device.warning


def test_detection_service_reports_model_load_error() -> None:
    service = DetectionService(
        model_factory=lambda _name: (_ for _ in ()).throw(RuntimeError("missing weights")),
        runtime=FakeRuntime(),
    )

    with pytest.raises(ModelLoadError, match="missing weights"):
        service.load()


def test_detection_service_reports_inference_error() -> None:
    model = FakeModel(error=RuntimeError("model failure"))
    service = DetectionService(model_factory=lambda _name: model, runtime=FakeRuntime())

    with pytest.raises(InferenceError, match="model failure"):
        service.detect(np.zeros((4, 4, 3), dtype=np.uint8))


@pytest.mark.parametrize(
    "frame, confidence",
    [
        (np.zeros((4, 4), dtype=np.uint8), 0.5),
        (np.zeros((4, 4, 4), dtype=np.uint8), 0.5),
        (np.zeros((0, 4, 3), dtype=np.uint8), 0.5),
        (np.zeros((4, 4, 3), dtype=np.uint8), 1.1),
    ],
)
def test_detection_service_rejects_invalid_input(frame: np.ndarray, confidence: float) -> None:
    service = DetectionService(model_factory=lambda _name: FakeModel(), runtime=FakeRuntime())

    with pytest.raises((TypeError, ValueError)):
        service.detect(frame, confidence)
