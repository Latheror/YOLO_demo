# Troubleshooting

## Installation fails

Confirm that the active interpreter is Python 3.11 64-bit and that the virtual environment is active. Run `python -m pip check` after installation.

## CUDA is not usable

`nvidia-smi` only confirms that the driver can see the GPU. Confirm that the installed PyTorch wheel matches the intended CUDA index and run the verification command in [the installation guide](../INSTALLATION.md).

The service performs an additional allocation and synchronization check. If that check fails, the selected device is CPU and the reason is available in the device warning. A CPU wheel normally reports `torch.version.cuda` as `None`; this is expected and does not indicate an OpenCV problem.

PyTorch 2.16.0 is an official stable PyPI release and is within this project's `2.14 <= torch < 2.17` constraint. The installed wheel provenance can be checked with `python -m pip show torch` and `python -c "import torch; print(torch.__version__, torch.__file__)"`.

## The webcam is unavailable

`CameraService` reports whether the camera is missing, already in use or denied by Windows privacy settings. It uses the Windows DirectShow backend and releases the capture on every failed open attempt.