# Development

## Repository layout

The project uses a `src` layout. Runtime code belongs under `src/yolo_live`; tests belong under `tests` and are split into unit and integration tests.

## Virtual environment

All commands should run through `.venv`:

```powershell
.\.venv\Scripts\Activate.ps1
```

The VS Code tasks use relative paths to `.venv` and PowerShell, so they do not depend on a machine-specific absolute path.

## Quality commands

```powershell
python -m pytest
ruff check .
ruff format .
python -m mypy
```

The application entry point will be exposed as `yolo-live` and `python -m yolo_live.main` once the UI implementation is added.

## Implementation stages

1. Initialize packaging and development tools.
2. Implement domain models and services.
3. Implement the single sequential Qt worker.
4. Implement the desktop interface.
5. Complete documentation and validate CPU/GPU execution.