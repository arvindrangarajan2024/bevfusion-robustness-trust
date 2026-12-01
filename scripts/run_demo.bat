@echo off
rem One-command live demo: laptop webcam + EMEET, records demo_out.mp4.
rem Cameras are identified automatically (by capability, so a swapped USB index is fine) and use
rem configs\demo_cameras.local.json when it exists. To force plain indices instead: set DEMO_CAMS=0 1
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
if defined DEMO_CAMS (
  "%VPY%" tools\live_demo.py --cams %DEMO_CAMS% --record demo_out.mp4 %*
) else (
  "%VPY%" tools\live_demo.py --auto-cams --record demo_out.mp4 %*
)
exit /b %errorlevel%
