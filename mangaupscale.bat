@echo off
if exist "%~dp0.venv\Scripts\python.exe" (
    "%~dp0.venv\Scripts\python.exe" "%~dp0mangaupscale.py" %*
) else (
    uv run "%~dp0mangaupscale.py" %*
)
