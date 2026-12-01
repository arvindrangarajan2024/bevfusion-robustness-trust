# One-command live demo: webcam + one USB camera, records demo_out.mp4.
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
& $py -c "import cv2, numpy, yaml" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "[demo] installing requirements.txt"
    & $py -m pip install -r requirements.txt
    if ($LASTEXITCODE -ne 0) { Write-Error "pip install failed"; exit 1 }
}
& $py tools\live_demo.py --cams 0 1 --record demo_out.mp4 @args
exit $LASTEXITCODE
