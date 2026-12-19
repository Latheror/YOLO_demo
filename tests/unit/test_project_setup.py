"""Smoke tests for the project package layout."""

import importlib


def test_package_is_importable() -> None:
    package = importlib.import_module("yolo_live")

    assert package.__version__ == "0.1.0"
