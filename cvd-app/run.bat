@echo off
cd /d "%~dp0"
python -m pip install -r backend\requirements.txt
echo.
echo Starting... the browser will open in about 15 seconds
start "" cmd /c "timeout /t 15 >nul & start http://127.0.0.1:8000"
python -m uvicorn app:app --app-dir backend
pause
