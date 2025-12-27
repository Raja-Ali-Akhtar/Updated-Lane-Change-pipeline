@echo off
echo ========================================
echo Combined DMS + ADAS System Installation
echo ========================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    echo Please install Python 3.9 or higher from https://www.python.org/
    pause
    exit /b 1
)

REM Display Python version
echo Found Python version:
python --version
echo.

REM Check Python version (must be 3.9+)
python -c "import sys; exit(0 if sys.version_info >= (3, 9) else 1)" 2>nul
if errorlevel 1 (
    echo ERROR: Python 3.9 or higher is required
    echo Please upgrade your Python installation
    pause
    exit /b 1
)

echo Step 1: Creating virtual environment...
if exist .venv (
    echo Virtual environment already exists. Removing old one...
    rmdir /s /q .venv
)
python -m venv .venv
if errorlevel 1 (
    echo ERROR: Failed to create virtual environment
    pause
    exit /b 1
)
echo Virtual environment created successfully!
echo.

echo Step 2: Activating virtual environment...
call .venv\Scripts\activate.bat
if errorlevel 1 (
    echo ERROR: Failed to activate virtual environment
    pause
    exit /b 1
)
echo Virtual environment activated!
echo.

echo Step 3: Upgrading pip, setuptools, and wheel...
python -m pip install --upgrade pip setuptools wheel
if errorlevel 1 (
    echo WARNING: Failed to upgrade pip/setuptools/wheel
)
echo.

echo Step 4: Installing build dependencies (Cython, numpy)...
pip install Cython numpy
if errorlevel 1 (
    echo ERROR: Failed to install build dependencies
    pause
    exit /b 1
)
echo Build dependencies installed successfully!
echo.

echo Step 5: Installing PyTorch with CUDA 12.1 support...
echo This may take several minutes...
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
if errorlevel 1 (
    echo.
    echo WARNING: Failed to install PyTorch with CUDA.
    echo Installing CPU-only version instead...
    pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1
    if errorlevel 1 (
        echo ERROR: Failed to install PyTorch
        pause
        exit /b 1
    )
)
echo PyTorch installed successfully!
echo.

echo Step 6: Verifying CUDA availability...
python -c "import torch; print('CUDA Available:', torch.cuda.is_available()); print('CUDA Version:', torch.version.cuda if torch.cuda.is_available() else 'N/A')"
echo.

echo Step 7: Installing MMCV from local package...
if not exist "mmcv_share\mmcv-0.5.6.tar.gz" (
    echo ERROR: MMCV package not found at mmcv_share\mmcv-0.5.6.tar.gz
    echo Please ensure the mmcv_share folder contains the required package
    pause
    exit /b 1
)
pip install --no-build-isolation ./mmcv_share/mmcv-0.5.6.tar.gz
if errorlevel 1 (
    echo ERROR: Failed to install MMCV
    pause
    exit /b 1
)
echo MMCV installed successfully!
echo.

echo Step 8: Installing remaining dependencies from requirements.txt...
if not exist "requirements.txt" (
    echo ERROR: requirements.txt not found
    pause
    exit /b 1
)
pip install -r requirements.txt
if errorlevel 1 (
    echo ERROR: Failed to install requirements
    pause
    exit /b 1
)
echo All dependencies installed successfully!
echo.

echo Step 9: Verifying installation...
python -c "import torch; import cv2; import mediapipe; import ultralytics; import mmcv; print('All core packages imported successfully!')"
if errorlevel 1 (
    echo WARNING: Some packages may not be properly installed
    echo Please check the error messages above
)
echo.

echo ========================================
echo Installation completed successfully!
echo ========================================
echo.
echo IMPORTANT: Next steps to run the system:
echo.
echo 1. Download required model files:
echo    - Face detection model: models/face_landmarker.task
echo    - YOLO model: models/yolo11n.pt
echo    - Lane detection model: Ultra-Fast-Lane-Detection-v2/weights/culane_res34.pth
echo    See models/README.md for download instructions
echo.
echo 2. Activate the virtual environment:
echo    .venv\Scripts\activate
echo.
echo 3. Run the system:
echo    python combined_system_final.py --driver_video path\to\driver.mp4 --road_video path\to\road.mp4
echo.
echo For more information, see README.md
echo.
pause
