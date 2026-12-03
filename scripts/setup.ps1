# Ethical Eye Setup Script (Windows PowerShell)
$ErrorActionPreference = "Stop"

Write-Host "==========================================" -ForegroundColor Cyan
Write-Host "   Setting up Ethical Eye Environment     " -ForegroundColor Cyan
Write-Host "==========================================" -ForegroundColor Cyan

# Check Python installation
$pythonCmd = "python"
if (-not (Get-Command $pythonCmd -ErrorAction SilentlyContinue)) {
    Write-Error "Python not found in PATH. Please install Python 3.10+."
    exit 1
}

# Create virtual environment if not present
if (-not (Test-Path ".venv")) {
    Write-Host "Creating Python virtual environment (.venv)..." -ForegroundColor Yellow
    python -m venv .venv
}

# Activate virtual environment
$pythonPath = ".\.venv\Scripts\python.exe"
$pipPath = ".\.venv\Scripts\pip.exe"

Write-Host "Verifying Python environment..." -ForegroundColor Yellow
& $pythonPath --version

Write-Host "Upgrading pip..." -ForegroundColor Yellow
& $pipPath install --upgrade pip

Write-Host "Installing base dependencies..." -ForegroundColor Yellow
& $pipPath install -r requirements.txt

Write-Host ""
Write-Host "Do you want to install optional deep learning packages (PyTorch, Transformers)? (Y/N)" -ForegroundColor Cyan
$installML = Read-Host
if ($installML -eq "Y" -or $installML -eq "y") {
    Write-Host "Installing ML packages from requirements-ml.txt..." -ForegroundColor Yellow
    & $pipPath install -r requirements-ml.txt
}

Write-Host ""
Write-Host "Setup completed successfully!" -ForegroundColor Green
Write-Host "To start backend: .\scripts\start_backend.ps1" -ForegroundColor Cyan
