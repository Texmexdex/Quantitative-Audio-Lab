@echo off
echo ========================================
echo AI Audio Analyzer - Setup
echo ========================================
echo.

echo [1/7] Creating virtual environment...
python -m venv Backend\venv
if errorlevel 1 (
    echo ERROR: Failed to create virtual environment
    echo Please ensure Python 3.8+ is installed
    pause
    exit /b 1
)

echo [2/7] Activating virtual environment...
call Backend\venv\Scripts\activate.bat

echo [3/7] Upgrading pip...
python -m pip install --upgrade pip

echo [4/7] Installing PyTorch with CUDA 12.1 support...
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
if errorlevel 1 (
    echo WARNING: CUDA installation failed, installing CPU version...
    pip install torch torchaudio
)

echo [5/7] Installing numpy and scipy first (required for other packages)...
pip install numpy scipy

echo [6/7] Installing TensorFlow for pitch analysis...
pip install tensorflow

echo [7/7] Installing remaining dependencies (Demucs, librosa, etc.)...
pip install -r Backend\requirements.txt

echo.
echo ========================================
echo Setup Complete!
echo ========================================
echo.
echo You can now run the analyzer with run.bat
echo.
pause
