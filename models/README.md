# Model Files

This directory contains the required model files for the DMS + ADAS System.

## Required Models

The following model files are required for the system to function:

### 1. Face Detection Model
- **File:** `face_landmarker.task`
- **Size:** ~3.6 MB
- **Purpose:** Face landmark detection for drowsiness and head pose analysis
- **Framework:** MediaPipe

### 2. Object Detection Model
- **File:** `yolo11n.pt`
- **Size:** ~5.4 MB
- **Purpose:** Vehicle, traffic sign, and object detection for ADAS features
- **Framework:** Ultralytics YOLO11

### 3. Lane Detection Model
- **File:** `culane_res34.pth`
- **Size:** ~826 MB
- **Purpose:** Lane line detection for lane change detection
- **Framework:** Ultra-Fast-Lane-Detection-v2 (UFLDv2)

## Download Models

### Option 1: Download from Google Drive (Recommended)

All model files are available in a single Google Drive folder:

**📥 [Download All Models from Google Drive](https://drive.google.com/drive/folders/1QmRYn1u6nXqLwCk50jG_CE-DtXvVHaWe)**

**Steps:**
1. Click the link above
2. Download all three model files
3. Place them in this `models/` directory
4. Verify the files are named correctly:
   - `face_landmarker.task`
   - `yolo11n.pt`
   - `culane_res34.pth`

### Option 2: Download Individually

#### Face Landmarker Model
```bash
# Direct download link (MediaPipe)
wget -O face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task
```

Or visit: https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task

#### YOLO11n Model
The YOLO11n model will be automatically downloaded by Ultralytics on first run. Alternatively, you can download it manually:

```bash
# Using Ultralytics CLI
yolo download model=yolo11n.pt
```

#### Lane Detection Model (CULane ResNet34)
Download from Google Drive link above, or see the Ultra-Fast-Lane-Detection-v2 repository for alternative sources.

## Verify Models

After downloading, verify all files are present:

**Windows:**
```bash
dir
```

**Linux/Mac:**
```bash
ls -lh
```

You should see:
```
culane_res34.pth         (~826 MB)
face_landmarker.task     (~3.6 MB)
yolo11n.pt               (~5.4 MB)
```

## Model Locations in Code

The models are referenced in `config.py`:

```python
# Face detection model
FACE_LANDMARKER_MODEL = "models/face_landmarker.task"

# YOLO model for object detection
YOLO_MODEL = "models/yolo11n.pt"

# Lane detection model
LANE_MODEL = "Ultra-Fast-Lane-Detection-v2/weights/culane_res34.pth"
```

**Note:** The lane detection model may also be located in `Ultra-Fast-Lane-Detection-v2/weights/` depending on your configuration.

## Troubleshooting

### Model Not Found Error

If you get an error like:
```
FileNotFoundError: [Errno 2] No such file or directory: 'models/face_landmarker.task'
```

**Solution:**
1. Verify the model files are in the correct directory (`models/`)
2. Check file names match exactly (case-sensitive on Linux/Mac)
3. Re-download from Google Drive if files are corrupted

### Model Loading Error

If models fail to load:

**Solution:**
1. Ensure files are not corrupted (check file sizes)
2. Re-download the model
3. Check you have enough disk space
4. Verify you have the correct PyTorch/CUDA version installed

### Permission Denied

**Linux/Mac:**
```bash
chmod 644 models/*.task models/*.pt models/*.pth
```

## Alternative Model Locations

If you need to use models from a different location, update the paths in `config.py`:

```python
FACE_LANDMARKER_MODEL = "/path/to/your/models/face_landmarker.task"
YOLO_MODEL = "/path/to/your/models/yolo11n.pt"
```

## Model Licenses

- **MediaPipe Face Landmarker**: Apache 2.0 License
- **YOLO11**: AGPL-3.0 License (see Ultralytics documentation)
- **UFLDv2 Lane Detection**: MIT License

Please review the respective licenses before using these models in production.

## Support

For issues with model downloads or loading:
1. Check the [SETUP.md](../SETUP.md) troubleshooting section
2. Create an issue on GitHub
3. Verify your installation is complete (see [README.md](../README.md))
