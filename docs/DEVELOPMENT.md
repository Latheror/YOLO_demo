# Development

## Repository layout

The project uses a `src` layout. Runtime code belongs under `src/yolo_live`; tests belong under `tests` and are split into unit and integration tests.

## Virtual environments

CPU development and automated tests use `.venv`:

```powershell
.\.venv\Scripts\Activate.ps1
```

GPU validation and the CUDA application use the separate `.venv-cuda` environment:

```powershell
.\.venv-cuda\Scripts\Activate.ps1
```

The CUDA environment is pinned to the official `torch==2.14.1+cu130` and `torchvision==0.29.1+cu130` wheels. Never replace the CPU wheel in `.venv` when working on CUDA support. The VS Code tasks use relative paths to each environment and PowerShell, so they do not depend on a machine-specific absolute path.

Use `install-cuda` to prepare the GPU environment, `verify-cuda` for the synchronized tensor check, and `run-cuda` to launch with CUDA explicitly required.

## Quality commands

```powershell
python -m pytest
ruff check .
ruff format .
python -m mypy
```

The application entry points are `yolo-live` and `python -m yolo_live.main`.

## Implementation stages

The initial implementation stages are complete. Changes should preserve the layered service boundaries, the single sequential Qt worker and the UI test seams. Use the final validation commands above before proposing a release.