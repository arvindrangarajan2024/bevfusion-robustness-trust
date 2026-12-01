# One-command live demo: laptop webcam + EMEET, records demo_out.mp4.
# Cameras are identified automatically (by capability, so a swapped USB index is fine) and use
# configs\demo_cameras.local.json when it exists. To force plain indices instead: $env:DEMO_CAMS = "0 1"
# Run:  powershell -ExecutionPolicy Bypass -File scripts\run_demo.ps1 [extra live_demo.py args]
# The venv lives outside OneDrive ($env:LOCALAPPDATA) so its files are not synced. Override with $env:DEMO_VENV.
# The venv's python is called directly (no Activate.ps1), so the execution policy cannot block it.
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
$venv = if ($env:DEMO_VENV) { $env:DEMO_VENV } else { Join-Path $env:LOCALAPPDATA "bevfusion-demo-venv" }
$py = Join-Path $venv "Scripts\python.exe"
if (-not (Test-Path $py)) {
    Write-Host "[demo] creating virtual environment in $venv"
    python -m venv $venv
    if ($LASTEXITCODE -ne 0) { py -3 -m venv $venv }
}
# Python and pip write to stderr (a failed import traceback, pip notices). Windows PowerShell 5.1 turns that into a
# terminating error under "Stop", so relax it for these native commands only.
$ErrorActionPreference = "Continue"
& $py -c "import cv2, numpy, yaml" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "[demo] installing requirements.txt"
    & $py -m pip install -r requirements.txt
    if ($LASTEXITCODE -ne 0) { Write-Host "pip install failed"; exit 1 }
}
$ErrorActionPreference = "Stop"
if ($env:DEMO_CAMS) {
    & $py tools\live_demo.py --cams @($env:DEMO_CAMS -split "\s+" | Where-Object { $_ }) --record demo_out.mp4 @args
} else {
    & $py tools\live_demo.py --auto-cams --record demo_out.mp4 @args
}
exit $LASTEXITCODE
