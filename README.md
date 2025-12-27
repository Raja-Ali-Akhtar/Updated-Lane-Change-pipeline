# Combined DMS + ADAS System v3

A multiprocessing-based system that processes driver-facing and road-facing videos simultaneously to detect various driver behavior and road safety incidents.

## Features

### Driver Monitoring System (DMS)
- Face detection and drowsiness detection
- Phone usage detection
- Driver behavior analysis

### Advanced Driver Assistance System (ADAS)
- Traffic signal violation detection (red light, stop sign)
- Forward collision warning (FCW)
- Traffic congestion detection
- **Lane change detection using Ultra-Fast-Lane-Detection-v2 (UFLDv2)**

## System Requirements

- Python 3.9+
- CUDA-capable GPU (recommended for lane detection)
- Windows/Linux

## Installation

### Step 1: Clone the Repository

```bash
git clone <your-repository-url>
cd dashcam-ai-updated
```

### Step 2: Download Model Files

**📥 [Download All Models from Google Drive](https://drive.google.com/drive/folders/1QmRYn1u6nXqLwCk50jG_CE-DtXvVHaWe)**

Download the following files and place them in the `models/` directory:
- `face_landmarker.task` (~3.6 MB) - Face detection model
- `yolo11n.pt` (~5.4 MB) - Object detection model
- `culane_res34.pth` (~826 MB) - Lane detection model

See [models/README.md](models/README.md) for detailed download instructions.

### Step 3: Run Installation Script

Use the automated installation script:

**Windows:**
```bash
install.bat
```

**Linux/Mac:**
```bash
chmod +x install.sh
./install.sh
```

The script will:
1. ✅ Verify Python 3.9+ is installed
2. ✅ Create a virtual environment
3. ✅ Install PyTorch with CUDA support (or CPU version if CUDA unavailable)
4. ✅ Install MMCV from the included `mmcv_share` folder
5. ✅ Install all dependencies from requirements.txt
6. ✅ Verify the installation

**Installation takes 10-20 minutes** depending on your internet connection

### Step 4: Run the System

After installation completes:

1. **Activate the virtual environment:**
   ```bash
   # Windows:
   .venv\Scripts\activate

   # Linux/Mac:
   source .venv/bin/activate
   ```

2. **Run the system:**
   ```bash
   python combined_system_final.py --driver_video path/to/driver.mp4 --road_video path/to/road.mp4
   ```

### Manual Installation

For detailed installation instructions, troubleshooting, and platform-specific notes, see [SETUP.md](SETUP.md).

### Important Notes

- **Python Version**: Python 3.9+ is required
- **GPU Recommended**: NVIDIA GPU with CUDA for optimal lane detection performance
- **Platform Support**: Windows, Linux, macOS (Intel & Apple Silicon), Raspberry Pi
- **Models**: Model files must be downloaded separately from [Google Drive](https://drive.google.com/drive/folders/1QmRYn1u6nXqLwCk50jG_CE-DtXvVHaWe)
- **MMCV**: The specific version (0.5.6) is included in `mmcv_share/` and will be installed automatically

## Project Structure

```
combined_system_v3_updated/
├── combined_system_final.py      # Main entry point
├── config.py                     # Configuration settings
├── incident_logger.py            # Event logging and CSV generation
├── DetectionProcesses/           # Detection process modules
│   ├── FaceDetectionProcess.py
│   ├── PhoneDetectionProcess.py
│   ├── TrafficSignalDetectionProcess.py
│   ├── TrafficCongestionDetectionProcess.py
│   ├── LaneChangeDetectionProcess.py
│   └── RoadObjectDetectionProcess.py
├── lane_requirements/            # CondLaneNet dependencies
│   └── mmdet/                    # MMDetection framework
├── mmcv_share/                   # MMCV installation files
├── models/                       # Model checkpoints
│   ├── yolo11n.pt
│   ├── face_landmarker.task
│   └── curvelanes_medium.pth
├── output/                       # Output directory
│   ├── logs/                     # CSV incident logs
│   └── processed_videos/         # Processed video clips
└── requirements.txt              # Python dependencies
```

## Usage

### Basic Usage

Run the combined system with driver-facing and road-facing videos:

```bash
python combined_system_final.py --driver_video path/to/driver_video.mp4 --road_video path/to/road_video.mp4
```

### Configuration

Edit `config.py` to adjust:
- Detection thresholds
- Frame dimensions
- Performance settings
- Model paths

Key configuration parameters:
- `FRAME_WIDTH` and `FRAME_HEIGHT`: Set to match your video resolution
- `VIDEO_FPS`: Set to your video's frame rate (default: 30.0)
- Detection thresholds for various incidents
- Temporal smoothing parameters

## Output

The system generates:
- **CSV Logs**: Incident records in `output/logs/`
  - `dms_incidents.csv`: Driver monitoring incidents
  - `adas_incidents.csv`: Road safety incidents
- **Processed Videos**: Clipped incident videos in `output/processed_videos/`

## Detection Capabilities

### DMS Detections
- Drowsiness (eye aspect ratio, blink detection)
- Phone usage
- Head pose analysis

### ADAS Detections
- Red light violations
- Stop sign violations
- Forward collision warnings (FCW)
- Tailgating detection
- Traffic congestion levels
- Lane change events

## Lane Detection Module (UFLDv2)

This system uses **Ultra-Fast-Lane-Detection-v2** for efficient and accurate lane detection.

### Features
- ✨ **3-Step Smoothing Pipeline:**
  1. Polynomial fitting for spatial smoothness
  2. Savitzky-Golay filter for noise reduction
  3. Temporal smoothing for frame-to-frame stability
- ⚡ **Fast Inference:** 50-100 FPS on GPU (10-20 FPS on CPU)
- 🎯 **Balanced Responsiveness:** Smooth lanes with quick response to actual changes
- 🔧 **Highly Configurable:** Tune smoothing parameters in `config.py`

### Configuration

Key parameters in `config.py`:

```python
# Device selection
UFLD_DEVICE: str = 'cuda:0'  # or 'cpu'

# Lane smoothing (visual quality vs responsiveness)
LANE_HISTORY_WINDOW: int = 10   # History buffer (5-15 frames)
LANE_SMOOTH_ALPHA: float = 0.4  # Smoothing factor
    # 0.2 = Very smooth but slow to respond
    # 0.4 = Balanced (default)
    # 0.6 = More responsive, less smooth
```

### Documentation
- **Quick Start:** See [QUICK_START.md](QUICK_START.md)
- **Upgrade Details:** See [UPGRADE_NOTES.md](UPGRADE_NOTES.md)
- **Model Weights:** See [Ultra-Fast-Lane-Detection-v2/weights/README.md](Ultra-Fast-Lane-Detection-v2/weights/README.md)

## Notes

- The system uses multiprocessing for parallel detection processing
- Lane detection requires CUDA for optimal performance (CPU fallback available)
- Make sure to set `FRAME_WIDTH` and `FRAME_HEIGHT` in `config.py` to match your video resolution
- Adjust detection thresholds in `config.py` based on your specific use case

## Troubleshooting

### Lane Detection Not Working
- Verify model weights are downloaded: `Ultra-Fast-Lane-Detection-v2/weights/culane_res34.pth`
- Check CUDA availability: `torch.cuda.is_available()`
- Try CPU mode: Set `UFLD_DEVICE = 'cpu'` in config.py

### Lane Lines Too Slow to Respond
- Increase `LANE_SMOOTH_ALPHA` to 0.5-0.6 in config.py
- Reduce `LANE_HISTORY_WINDOW` to 5-7 frames

### Lane Lines Flickering/Jittery
- Decrease `LANE_SMOOTH_ALPHA` to 0.2-0.3 in config.py
- Increase `LANE_HISTORY_WINDOW` to 12-15 frames

