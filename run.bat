@echo off

if not exist Backend\venv (
    echo ERROR: Virtual environment not found!
    echo Please run setup.bat first
    pause
    exit /b 1
)

echo ========================================
echo TeXmExDeX's Quantitative Audio Lab
echo ========================================
echo.

call Backend\venv\Scripts\activate.bat

cd Backend
python gui.py

pause
