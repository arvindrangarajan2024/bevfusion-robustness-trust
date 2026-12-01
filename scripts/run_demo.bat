@echo off
rem One-command live demo: webcam + one USB camera, records demo_out.mp4.
rem The venv lives outside OneDrive (%LOCALAPPDATA%) so its files are not synced. Override with DEMO_VENV.
setlocal
cd /d "%~dp0.."
if "%DEMO_VENV%"=="" set "DEMO_VENV=%LOCALAPPDATA%\bevfusion-demo-venv"
set "VPY=%DEMO_VENV%\Scripts\python.exe"
if not exist "%VPY%" (
  echo [demo] creating virtual environment in %DEMO_VENV%
  python -m venv "%DEMO_VENV%" || py -3 -m venv "%DEMO_VENV%"
)
"%VPY%" -c "import cv2, numpy, yaml" 2>nul || (
  echo [demo] installing requirements.txt
  "%VPY%" -m pip install -r requirements.txt
)
"%VPY%" tools\live_demo.py --cams 0 1 --record demo_out.mp4 %*
exit /b %errorlevel%
