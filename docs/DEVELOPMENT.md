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

The application entry points are `yolo-live` and `python -m yolo_live.main`.

## Implementation stages

The initial implementation stages are complete. Changes should preserve the layered service boundaries, the single sequential Qt worker and the UI test seams. Use the final validation commands above before proposing a release.