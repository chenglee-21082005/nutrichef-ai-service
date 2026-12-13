@echo off
setlocal
cd /d "%~dp0\.."

set "PY_CMD=python"
if exist ".venv\Scripts\python.exe" (
  set "PY_CMD=.venv\Scripts\python.exe"
)

echo ========================================================
echo Khoi dong Module Nhan dien Nguyen lieu - Nhap mon Xu ly anh
echo ========================================================
echo Python: %PY_CMD%
echo.
echo [1/2] Bat Python AI Service (cong 5001, hoac set PORT=5000 de thay ai-service cu)...
start "Python AI - Nhap mon XLA" cmd /k ""%PY_CMD%" python-ai\app.py"

echo [2/2] Bat Node.js Express API (cong 4000)...
start "Express API - Nhap mon XLA" cmd /k "cd backend-express && node server.js"

echo.
echo API san sang nhan anh upload tu app qua:
echo   POST http://localhost:4000/api/ai/detect-ingredients?type=image
echo   POST http://localhost:4000/api/ingredients/detect
endlocal
