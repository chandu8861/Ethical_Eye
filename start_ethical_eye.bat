@echo off
TITLE Ethical Eye - Dark Pattern Detection Service
echo ========================================================
echo               ETHICAL EYE LOCAL BACKEND                 
echo ========================================================
echo Starting FastAPI service on http://127.0.0.1:8000 ...

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
) else (
    python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
)

pause
