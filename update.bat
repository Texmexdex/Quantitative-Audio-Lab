@echo off
echo ========================================
echo AI Audio Analyzer - Quick Update
echo ========================================
echo.

if not exist Backend\venv (
    echo ERROR: Virtual environment not found!
    echo Please run setup.bat first
    pause
    exit /b 1
)

echo Activating virtual environment...
call Backend\venv\Scripts\activate.bat

echo Installing TensorFlow for CREPE pitch analysis...
pip install tensorflow

echo.
echo ========================================
echo Update Complete!
echo ========================================
echo.
pause
