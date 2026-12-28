@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ============================================
echo   Install dependencies
echo ============================================
echo.
echo [1/2] Installing PyTorch (CUDA 12.8)...
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
echo.
echo [2/2] Installing other dependencies...
python -m pip install -r requirements.txt flask
echo.
echo Done.
pause
