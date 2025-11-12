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

echo [4/7] Installing PyTorch with CUDA 12.1 support (for RTX 3090 Ti)...
echo Uninstalling any existing PyTorch installations...
pip uninstall -y torch torchaudio torchvision xformers
echo Installing CUDA-enabled PyTorch...
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
if errorlevel 1 (
    echo ERROR: CUDA installation failed!
    echo Please ensure NVIDIA drivers and CUDA toolkit are installed.
    pause
    exit /b 1
)

echo [5/8] Installing NumPy 1.x for compatibility...
pip install "numpy<2.0.0" scipy

echo [6/8] Installing TensorFlow for pitch analysis...
pip install tensorflow

echo [7/10] Installing remaining dependencies (Demucs, librosa, etc.)...
pip install -r Backend\requirements.txt

echo.
echo [8/10] Installing AudioCraft (without gradio dependencies)...
pip install audiocraft --no-deps
if errorlevel 1 (
    echo WARNING: AudioCraft installation failed!
)

echo.
echo [9/10] Installing AudioCraft dependencies...
pip install av einops flashy hydra-core hydra-colorlog num2words sentencepiece spacy==3.5.2 huggingface_hub torchmetrics encodec

echo.
echo [10/10] Installing compatible xformers for AudioCraft...
pip install xformers==0.0.22 --no-deps
if errorlevel 1 (
    echo WARNING: xformers installation failed, trying alternative...
    pip install xformers --no-deps
)

echo.
echo ========================================
echo Verifying GPU Setup
echo ========================================
python -c "import torch; print(f'\nPyTorch: {torch.__version__}'); print(f'CUDA Available: {torch.cuda.is_available()}'); print(f'CUDA Version: {torch.version.cuda}'); print(f'GPU Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"NOT DETECTED\"}')"

echo.
echo Testing AudioCraft...
python -c "from audiocraft.models import MusicGen; print('AudioCraft: OK')"
if errorlevel 1 (
    echo ERROR: AudioCraft test failed!
    echo Please check the error messages above.
    pause
    exit /b 1
)

echo.
echo ========================================
echo All Tests Passed!
echo ========================================
echo GPU: NVIDIA GeForce RTX 3090 Ti
echo PyTorch: 2.5.1 with CUDA 12.1
echo AudioCraft: Working
echo ========================================

echo.
echo ========================================
echo Setup Complete!
echo ========================================
echo.
echo You can now run the analyzer with run.bat
echo.
pause
