# Ethical Eye Dataset Discovery and Download Script
$ErrorActionPreference = "Stop"

$pythonPath = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $pythonPath)) {
    $pythonPath = "python"
}

Write-Host "Executing dataset discovery and preparation..." -ForegroundColor Cyan
& $pythonPath ml/download_datasets.py
& $pythonPath ml/prepare_datasets.py
& $pythonPath ml/build_splits.py

Write-Host "Datasets discovered, processed, and split successfully!" -ForegroundColor Green
