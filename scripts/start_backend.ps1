# Ethical Eye Backend Startup Script
$ErrorActionPreference = "Stop"

$pythonPath = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $pythonPath)) {
    $pythonPath = "python"
}

Write-Host "==========================================" -ForegroundColor Cyan
Write-Host "    Starting Ethical Eye Local Backend    " -ForegroundColor Cyan
Write-Host "==========================================" -ForegroundColor Cyan
Write-Host "Binding to 127.0.0.1:8000 (Local privacy-first inference)" -ForegroundColor Green

& $pythonPath -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
