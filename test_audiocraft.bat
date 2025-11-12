@echo off
echo ========================================
echo Testing AudioCraft Installation
echo ========================================
echo.

call Backend\venv\Scripts\activate.bat

echo Testing AudioCraft import...
python -c "from audiocraft.models import MusicGen; print('✓ AudioCraft is installed and working!')"

if errorlevel 1 (
    echo.
    echo ✗ AudioCraft is NOT installed or not working
    echo.
    echo Please run one of these:
    echo   1. install_audiocraft_fix.bat
    echo   2. install_audiocraft_alternative.bat
    echo.
) else (
    echo.
    echo Testing model loading...
    python -c "from audiocraft.models import MusicGen; model = MusicGen.get_pretrained('facebook/musicgen-small'); print('✓ Model loading works!')"
    echo.
    echo ========================================
    echo AudioCraft is ready to use!
    echo ========================================
)

pause
