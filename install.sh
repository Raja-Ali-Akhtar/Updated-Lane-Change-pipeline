#!/bin/bash

echo "========================================"
echo "Combined DMS + ADAS System Installation"
echo "========================================"
echo ""

# Color codes for better output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Check if Python 3 is installed
if ! command -v python3 &> /dev/null; then
    echo -e "${RED}ERROR: Python 3 is not installed${NC}"
    echo "Please install Python 3.9 or higher"
    exit 1
fi

# Display Python version
echo "Found Python version:"
python3 --version
echo ""

# Check Python version (must be 3.9+)
python3 -c "import sys; exit(0 if sys.version_info >= (3, 9) else 1)" 2>/dev/null
if [ $? -ne 0 ]; then
    echo -e "${RED}ERROR: Python 3.9 or higher is required${NC}"
    echo "Please upgrade your Python installation"
    exit 1
fi

echo -e "${GREEN}Step 1: Creating virtual environment...${NC}"
if [ -d ".venv" ]; then
    echo "Virtual environment already exists. Removing old one..."
    rm -rf .venv
fi
python3 -m venv .venv
if [ $? -ne 0 ]; then
    echo -e "${RED}ERROR: Failed to create virtual environment${NC}"
    exit 1
fi
echo -e "${GREEN}Virtual environment created successfully!${NC}"
echo ""

echo -e "${GREEN}Step 2: Activating virtual environment...${NC}"
source .venv/bin/activate
if [ $? -ne 0 ]; then
    echo -e "${RED}ERROR: Failed to activate virtual environment${NC}"
    exit 1
fi
echo -e "${GREEN}Virtual environment activated!${NC}"
echo ""

echo -e "${GREEN}Step 3: Upgrading pip, setuptools, and wheel...${NC}"
python -m pip install --upgrade pip setuptools wheel
if [ $? -ne 0 ]; then
    echo -e "${YELLOW}WARNING: Failed to upgrade pip/setuptools/wheel${NC}"
fi
echo ""

echo -e "${GREEN}Step 4: Installing build dependencies (Cython, numpy)...${NC}"
pip install Cython numpy
if [ $? -ne 0 ]; then
    echo -e "${RED}ERROR: Failed to install build dependencies${NC}"
    exit 1
fi
echo -e "${GREEN}Build dependencies installed successfully!${NC}"
echo ""

# Detect platform
PLATFORM=$(uname -m)
if [[ "$PLATFORM" == "arm"* ]] || [[ "$PLATFORM" == "aarch64"* ]]; then
    echo -e "${YELLOW}ARM architecture detected (e.g., Raspberry Pi, Mac M1/M2)${NC}"
    echo -e "${GREEN}Step 5: Installing PyTorch for ARM/CPU...${NC}"
    echo "This may take several minutes..."
    pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1
    if [ $? -ne 0 ]; then
        echo -e "${RED}ERROR: Failed to install PyTorch${NC}"
        exit 1
    fi
else
    echo -e "${GREEN}Step 5: Installing PyTorch with CUDA 12.1 support...${NC}"
    echo "This may take several minutes..."
    pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
    if [ $? -ne 0 ]; then
        echo ""
        echo -e "${YELLOW}WARNING: Failed to install PyTorch with CUDA.${NC}"
        echo "Installing CPU-only version instead..."
        pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1
        if [ $? -ne 0 ]; then
            echo -e "${RED}ERROR: Failed to install PyTorch${NC}"
            exit 1
        fi
    fi
fi
echo -e "${GREEN}PyTorch installed successfully!${NC}"
echo ""

echo -e "${GREEN}Step 6: Verifying CUDA availability...${NC}"
python -c "import torch; print('CUDA Available:', torch.cuda.is_available()); print('CUDA Version:', torch.version.cuda if torch.cuda.is_available() else 'N/A')"
echo ""

echo -e "${GREEN}Step 7: Installing MMCV from local package...${NC}"
if [ ! -f "mmcv_share/mmcv-0.5.6.tar.gz" ]; then
    echo -e "${RED}ERROR: MMCV package not found at mmcv_share/mmcv-0.5.6.tar.gz${NC}"
    echo "Please ensure the mmcv_share folder contains the required package"
    exit 1
fi
pip install --no-build-isolation ./mmcv_share/mmcv-0.5.6.tar.gz
if [ $? -ne 0 ]; then
    echo -e "${RED}ERROR: Failed to install MMCV${NC}"
    exit 1
fi
echo -e "${GREEN}MMCV installed successfully!${NC}"
echo ""

echo -e "${GREEN}Step 8: Installing remaining dependencies from requirements.txt...${NC}"
if [ ! -f "requirements.txt" ]; then
    echo -e "${RED}ERROR: requirements.txt not found${NC}"
    exit 1
fi
pip install -r requirements.txt
if [ $? -ne 0 ]; then
    echo -e "${RED}ERROR: Failed to install requirements${NC}"
    exit 1
fi
echo -e "${GREEN}All dependencies installed successfully!${NC}"
echo ""

echo -e "${GREEN}Step 9: Verifying installation...${NC}"
python -c "import torch; import cv2; import mediapipe; import ultralytics; import mmcv; print('All core packages imported successfully!')"
if [ $? -ne 0 ]; then
    echo -e "${YELLOW}WARNING: Some packages may not be properly installed${NC}"
    echo "Please check the error messages above"
fi
echo ""

echo "========================================"
echo -e "${GREEN}Installation completed successfully!${NC}"
echo "========================================"
echo ""
echo "IMPORTANT: Next steps to run the system:"
echo ""
echo "1. Download required model files:"
echo "   - Face detection model: models/face_landmarker.task"
echo "   - YOLO model: models/yolo11n.pt"
echo "   - Lane detection model: Ultra-Fast-Lane-Detection-v2/weights/culane_res34.pth"
echo "   See models/README.md for download instructions"
echo ""
echo "2. Activate the virtual environment:"
echo "   source .venv/bin/activate"
echo ""
echo "3. Run the system:"
echo "   python combined_system_final.py --driver_video path/to/driver.mp4 --road_video path/to/road.mp4"
echo ""
echo "For more information, see README.md"
echo ""
