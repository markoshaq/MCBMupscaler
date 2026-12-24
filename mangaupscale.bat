@echo off
if exist "%~dp0.venv\Scripts\python.exe" goto venv
where uv >nul 2>nul
if %errorlevel% == 0 goto uv
echo mangaupscale: no .venv and no uv found; run: python install.py 1>&2
exit /b 1

:venv
"%~dp0.venv\Scripts\python.exe" "%~dp0mangaupscale.py" %*
exit /b %errorlevel%

:uv
uv run "%~dp0mangaupscale.py" %*
exit /b %errorlevel%
