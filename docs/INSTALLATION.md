# Installation

## Requirements

- Windows 10 or Windows 11.
- Python 3.11, 64-bit.
- PowerShell.
- Internet access for the first installation and the first YOLO model download.

The project currently targets Python 3.11 only. This is the version available and verified in the development environment.

## Create the virtual environment

From the project root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade "pip<27"
```

If PowerShell blocks activation, run the following once in a PowerShell session with appropriate permissions:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

## CPU installation

Run these commands in the fresh `.venv` created above. Install the CPU PyTorch wheel first, then install the project and development tools:

```powershell
python -m pip install "torch>=2.14,<2.17" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"
```

The project constrains the main dependencies to these stable release lines:

| Package | Constraint | Observed stable version |
| --- | --- | --- |
| Python | `>=3.11,<3.12` | 3.11.4 |
| PySide6 | `>=6.12,<6.13` | 6.12.1 |
| Ultralytics | `>=8.4.249,<8.5` | 8.4.249 |
| OpenCV | `>=5.1,<5.2` | 5.1.0.95 |
| NumPy | `>=2.4,<2.5` | 2.4.6 |
| PyTorch | `>=2.14,<2.17` | 2.16.0 CPU wheel |

## NVIDIA CUDA installation

The development machine exposes an NVIDIA GeForce RTX 5080 with driver 621.47. The available PyTorch CUDA index currently provides a `2.14.1+cu130` wheel for this environment.

Create a separate environment so the verified CPU environment remains unchanged:

```powershell
py -3.11 -m venv .venv-cuda
.\.venv-cuda\Scripts\Activate.ps1
python -m pip install --upgrade "pip<27"
python -m pip install "torch==2.14.1+cu130" "torchvision==0.29.1+cu130" --index-url https://download.pytorch.org/whl/cu130
python -m pip install -e ".[dev]"
```

The application does not use audio, so `torchaudio` is intentionally not installed. Do not install the CUDA wheels into `.venv`.

CUDA support requires a compatible NVIDIA driver, a compatible PyTorch wheel and a supported GPU. At startup, the application verifies CUDA by querying the device properties and running a small tensor operation; `torch.cuda.is_available()` alone is not treated as proof that inference is usable.

The `run-cuda` task sets `YOLO_LIVE_DEVICE=cuda`, which makes initialization failures explicit. Without that variable, the application uses automatic selection and displays a warning when it falls back to CPU.

When the PyTorch/CUDA matrix changes, use the official selector at <https://pytorch.org/get-started/locally/> and keep the selected PyTorch version within the project constraint. Do not install a CUDA wheel with a different index without checking the resulting versions.

## Verify the environment

```powershell
python -c "import torch; print(torch.__version__); print('CUDA runtime:', torch.version.cuda); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
python -m pip check
```

For CUDA verification, activate `.venv-cuda` and require a real synchronized operation:

```powershell
.\.venv-cuda\Scripts\Activate.ps1
python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0)); probe=torch.tensor([2.0, 3.0], device='cuda:0'); print('CUDA tensor:', (probe * 4).sum().item()); torch.cuda.synchronize()"
python -m pip check
```

## Start the application

```powershell
python -m yolo_live.main
```

The first start may download the configured YOLO model. See the [user guide](USER_GUIDE.md) for the interface workflow and common errors.