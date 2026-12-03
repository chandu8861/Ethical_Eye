# Ethical Eye Model Training Script
$ErrorActionPreference = "Stop"

$pythonPath = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $pythonPath)) {
    $pythonPath = "python"
}

Write-Host "==========================================" -ForegroundColor Cyan
Write-Host "     Training Ethical Eye Models          " -ForegroundColor Cyan
Write-Host "==========================================" -ForegroundColor Cyan

Write-Host "1. Training Classical Text Baseline (TF-IDF + LogisticRegression / SVM)..." -ForegroundColor Yellow
& $pythonPath ml/train_text_baseline.py

Write-Host "2. Training UI-Element Classifier (DOM + Geometry + Styling)..." -ForegroundColor Yellow
& $pythonPath ml/train_ui_model.py

Write-Host "3. Generating Evaluation Metrics & Benchmarks..." -ForegroundColor Yellow
& $pythonPath ml/evaluate_models.py

Write-Host ""
Write-Host "All models trained, evaluated, and saved to models/!" -ForegroundColor Green
