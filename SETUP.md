# Setup Guide - DMS + ADAS System

This guide provides detailed instructions for installing and setting up the Combined DMS + ADAS System on Windows, Linux, or macOS.

## Table of Contents
- [System Requirements](#system-requirements)
- [Quick Installation](#quick-installation)
- [Manual Installation](#manual-installation)
- [Model Download](#model-download)
- [Verification](#verification)
- [Troubleshooting](#troubleshooting)

## System Requirements

### Minimum Requirements
- **Operating System**: Windows 10/11, Linux (Ubuntu 18.04+), or macOS
- **Python**: 3.9 or higher
- **RAM**: 8 GB (16 GB recommended)
- **Storage**: 10 GB free space

### Recommended Requirements
- **GPU**: NVIDIA GPU with CUDA support (for optimal lane detection performance)
  - CUDA 11.8 or 12.1
  - 4 GB VRAM minimum (6+ GB recommended)
- **CPU**: Multi-core processor (for parallel video processing)
- **RAM**: 16 GB or more

### Supported Platforms
- ✅ Windows 10/11 with NVIDIA GPU (CUDA)
- ✅ Windows 10/11 CPU-only
- ✅ Linux (Ubuntu, Debian, etc.) with NVIDIA GPU
- ✅ Linux CPU-only
- ✅ macOS Intel (CPU-only)
- ✅ macOS Apple Silicon (M1/M2/M3)
- ✅ Raspberry Pi 4/5 (ARM64, CPU-only)

## Quick Installation

### Step 1: Clone the Repository

```bash
git clone <your-repository-url>
cd dashcam-ai-updated
```

### Step 2: Run Installation Script

**Windows:**
```bash
install.bat
```

**Linux/macOS:**
```bash
chmod +x install.sh
./install.sh
```

The automated script will:
1. ✅ Verify Python 3.9+ is installed
2. ✅ Create a virtual environment
3. ✅ Install PyTorch with CUDA support (or CPU version if CUDA unavailable)
4. ✅ Install MMCV from the included package
5. ✅ Install all dependencies from requirements.txt
6. ✅ Verify the installation

**Installation typically takes 10-20 minutes** depending on your internet connection.

### Step 3: Download Model Files

See [Model Download](#model-download) section below.

## Manual Installation

If you prefer to install manually or the automated script fails, follow these steps:

### 1. Verify Python Installation

```bash
python --version  # Windows
python3 --version # Linux/macOS
```

Ensure you have Python 3.9 or higher. If not, download from [python.org](https://www.python.org/downloads/).

### 2. Create Virtual Environment

**Windows:**
```bash
python -m venv .venv
.venv\Scripts\activate
```

**Linux/macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Upgrade pip and Install Build Tools

```bash
python -m pip install --upgrade pip setuptools wheel
pip install Cython numpy
```

### 4. Install PyTorch

**Option A: CUDA 12.1 (Windows/Linux with NVIDIA GPU)**
```bash
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
```

**Option B: CPU-only (All platforms)**
```bash
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1
```

**Option C: macOS Apple Silicon (M1/M2/M3)**
```bash
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1
```

### 5. Install MMCV

```bash
pip install --no-build-isolation ./mmcv_share/mmcv-0.5.6.tar.gz
```

**Note:** MMCV is included in the `mmcv_share/` directory. If the file is missing, contact the repository maintainer.

### 6. Install Remaining Dependencies

```bash
pip install -r requirements.txt
```

### 7. Verify Installation

```bash
python -c "import torch; print('PyTorch:', torch.__version__)"
python -c "import torch; print('CUDA Available:', torch.cuda.is_available())"
python -c "import cv2; print('OpenCV:', cv2.__version__)"
python -c "import mediapipe; print('MediaPipe:', mediapipe.__version__)"
python -c "import ultralytics; print('Ultralytics:', ultralytics.__version__)"
python -c "import mmcv; print('MMCV:', mmcv.__version__)"
```

All imports should succeed without errors.

## Model Download

After installation, you need to download the required model files.

**📥 [Download All Models from Google Drive](https://drive.google.com/drive/folders/1QmRYn1u6nXqLwCk50jG_CE-DtXvVHaWe)**

### Required Models

1. **Face Detection Model** (MediaPipe Face Landmarker)
   - File: `face_landmarker.task`
   - Location: `models/face_landmarker.task`
   - Size: ~3.6 MB
   - Purpose: Face landmark detection for drowsiness and head pose analysis

2. **Object Detection Model** (YOLO11n)
   - File: `yolo11n.pt`
   - Location: `models/yolo11n.pt`
   - Size: ~5.4 MB
   - Purpose: Vehicle, traffic sign, and object detection

3. **Lane Detection Model** (UFLDv2 - CULane ResNet34)
   - File: `culane_res34.pth`
   - Location: `models/culane_res34.pth`
   - Size: ~826 MB
   - Purpose: Lane line detection for lane change detection

### Download Instructions

**Option 1: Google Drive (Recommended)**

1. Visit the [Google Drive folder](https://drive.google.com/drive/folders/1QmRYn1u6nXqLwCk50jG_CE-DtXvVHaWe)
2. Download all three model files:
   - `face_landmarker.task`
   - `yolo11n.pt`
   - `culane_res34.pth`
3. Place all files in the `models/` directory of your project
4. Verify the files are present (see [Verify Model Files](#verify-model-files) below)

**Option 2: Individual Downloads**

If you prefer to download models individually:

**Face Landmarker (MediaPipe):**
```bash
# Using wget (Linux/macOS)
wget -P models/ https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task

# Using PowerShell (Windows)
Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task" -OutFile "models\face_landmarker.task"
```

**YOLO11n:**
The YOLO11n model will be automatically downloaded on first run, or download from the Google Drive link above.

**Lane Detection Model:**
Download `culane_res34.pth` from the Google Drive link above.

### Verify Model Files

After downloading, verify the files exist:

**Windows:**
```bash
dir models
dir Ultra-Fast-Lane-Detection-v2\weights
```

**Linux/macOS:**
```bash
ls -lh models/
ls -lh Ultra-Fast-Lane-Detection-v2/weights/
```

You should see:
- `models/face_landmarker.task` (~7 MB)
- `models/yolo11n.pt` (~6 MB)
- `Ultra-Fast-Lane-Detection-v2/weights/culane_res34.pth` (~90 MB)

## Verification

### Test Installation

Run this verification script:

```bash
python -c "
import torch
import cv2
import mediapipe
import ultralytics
import mmcv
import numpy as np

print('✅ All packages imported successfully!')
print(f'PyTorch: {torch.__version__}')
print(f'CUDA Available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'CUDA Version: {torch.version.cuda}')
    print(f'GPU: {torch.cuda.get_device_name(0)}')
print(f'OpenCV: {cv2.__version__}')
print(f'NumPy: {np.__version__}')
print(f'MediaPipe: {mediapipe.__version__}')
print(f'MMCV: {mmcv.__version__}')
"
```

### Test Model Loading

```bash
python -c "
import torch
from pathlib import Path

# Check face landmarker
face_model = Path('models/face_landmarker.task')
print(f'Face model exists: {face_model.exists()}')

# Check YOLO model
yolo_model = Path('models/yolo11n.pt')
print(f'YOLO model exists: {yolo_model.exists()}')

# Check lane detection model
lane_model = Path('Ultra-Fast-Lane-Detection-v2/weights/culane_res34.pth')
print(f'Lane model exists: {lane_model.exists()}')
"
```

### Run Test Video

If you have test videos, try running the system:

```bash
python combined_system_final.py --driver_video test_data/driver.mp4 --road_video test_data/road.mp4
```

## Troubleshooting

### Common Issues

#### 1. Python Version Error

**Error:** `Python 3.9 or higher is required`

**Solution:**
- Install Python 3.9+ from [python.org](https://www.python.org/downloads/)
- Ensure Python is in your PATH

#### 2. CUDA Not Available

**Error:** `CUDA Available: False`

**Solution:**
- Install NVIDIA GPU drivers: [NVIDIA Driver Download](https://www.nvidia.com/download/index.aspx)
- Install CUDA Toolkit 11.8 or 12.1: [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads)
- Reinstall PyTorch with CUDA support:
  ```bash
  pip uninstall torch torchvision torchaudio
  pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
  ```

**Note:** The system works on CPU, but lane detection will be slower.

#### 3. MMCV Installation Failure

**Error:** `Failed to install MMCV`

**Solution:**
- Ensure Cython and numpy are installed first:
  ```bash
  pip install Cython numpy
  ```
- Install with no build isolation:
  ```bash
  pip install --no-build-isolation ./mmcv_share/mmcv-0.5.6.tar.gz
  ```
- On Linux, install build essentials:
  ```bash
  sudo apt-get install build-essential python3-dev
  ```

#### 4. Model File Not Found

**Error:** `FileNotFoundError: model file not found`

**Solution:**
- Download the required models (see [Model Download](#model-download))
- Verify file paths in `config.py` match your model locations

#### 5. Out of Memory (OOM) Error

**Error:** `CUDA out of memory` or system freezes

**Solution:**
- Reduce frame resolution in `config.py`:
  ```python
  FRAME_WIDTH = 640  # Instead of 1280
  FRAME_HEIGHT = 360  # Instead of 720
  ```
- Use CPU mode:
  ```python
  UFLD_DEVICE = 'cpu'
  ```
- Close other GPU-intensive applications

#### 6. Virtual Environment Issues

**Error:** Cannot activate virtual environment

**Solution (Windows):**
```bash
# Enable script execution
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser

# Or use alternative activation
.venv\Scripts\activate.bat
```

**Solution (Linux/macOS):**
```bash
# Make sure to use 'source'
source .venv/bin/activate

# If bash doesn't work, try
bash .venv/bin/activate
```

#### 7. Import Errors

**Error:** `ModuleNotFoundError: No module named 'xxx'`

**Solution:**
- Ensure virtual environment is activated
- Reinstall requirements:
  ```bash
  pip install -r requirements.txt --force-reinstall
  ```

### Platform-Specific Issues

#### Windows

- **Microsoft Visual C++ 14.0 required**: Install [Visual C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/)
- **Long path issues**: Enable long paths in Windows 10/11

#### Linux

- **Missing libraries**: Install system dependencies
  ```bash
  sudo apt-get update
  sudo apt-get install python3-dev build-essential libgl1-mesa-glx libglib2.0-0
  ```

#### macOS

- **SSL Certificate Error**: Update certificates
  ```bash
  /Applications/Python\ 3.X/Install\ Certificates.command
  ```

### Getting Help

If you encounter issues not covered here:

1. Check existing [GitHub Issues](your-repo-url/issues)
2. Create a new issue with:
   - Your OS and Python version
   - Full error message
   - Steps to reproduce
   - Output of `pip list`

## Next Steps

Once installation is complete:

1. ✅ Verify all models are downloaded
2. ✅ Configure settings in `config.py`
3. ✅ Read the [README.md](README.md) for usage instructions
4. ✅ Run the system with your test videos

**You're ready to go!** 🚀
