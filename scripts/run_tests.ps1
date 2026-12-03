# Ethical Eye Automated Test Suite Runner
$ErrorActionPreference = "Stop"

$pythonPath = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $pythonPath)) {
    $pythonPath = "python"
}

Write-Host "Running Ethical Eye test suite via pytest..." -ForegroundColor Cyan
& $pythonPath -m pytest -v tests/
