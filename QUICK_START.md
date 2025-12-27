# Quick Start Guide - Updated Pipeline with UFLDv2

## What Changed?

The lane detection module has been upgraded from CondLaneNet to **Ultra-Fast-Lane-Detection-v2 (UFLDv2)** for better performance and simpler deployment.

## Getting Started

### 1. Navigate to the New Directory

```bash
cd dashcam-ai-updated
```

### 2. Install Dependencies

Make sure you have the required dependencies:

```bash
pip install torch torchvision opencv-python numpy scipy addict
```

Or install from the UFLDv2 requirements:

```bash
pip install -r Ultra-Fast-Lane-Detection-v2/requirements.txt
```

### 3. Verify Model Weights

Check that the CULane weights are present:

```bash
ls Ultra-Fast-Lane-Detection-v2/weights/culane_res34.pth
```

You should see the file. If it's missing, you'll need to download it.

### 4. Run the Pipeline

Run the combined ADAS+DMS system exactly as before:

```bash
python combined_system_final.py <driver_video> <road_video>
```

Example:
```bash
python combined_system_final.py Drowsiness.mp4 ssr.mp4
```

## Configuration

### GPU vs CPU

Edit `config.py` to select your device:

```python
# For GPU (CUDA)
UFLD_DEVICE: str = 'cuda:0'

# For CPU (no GPU available)
UFLD_DEVICE: str = 'cpu'
```

### Adjusting Lane Detection Sensitivity

In `config.py`, you can adjust these parameters:

```python
# Detection box size (larger = more sensitive to lane changes)
LANE_BOX_WIDTH_RATIO: float = 0.15  # 15% of frame width
LANE_BOX_HEIGHT_RATIO: float = 0.15  # 15% of frame height

# Lane change detection
LANE_SMOOTHING_WINDOW: int = 5  # frames for change detection
LANE_CHANGE_THRESHOLD: int = 2  # consecutive frames needed

# Lane line smoothing (visual quality vs responsiveness)
LANE_HISTORY_WINDOW: int = 10   # History buffer (5-15 frames)
LANE_SMOOTH_ALPHA: float = 0.4  # Smoothing factor
    # 0.2 = Very smooth but slow to respond
    # 0.4 = Balanced (default)
    # 0.6 = More responsive, less smooth
```

**Tuning Tips:**
- If lanes look jittery/flickering: **Decrease** `LANE_SMOOTH_ALPHA` (0.3-0.2)
- If lanes are slow to follow actual road: **Increase** `LANE_SMOOTH_ALPHA` (0.5-0.6)
- For fast-moving video: Use alpha=0.5-0.6, smaller history (5-7 frames)
- For smooth dashcam footage: Use alpha=0.3-0.4, larger history (10-12 frames)

## Testing the Lane Module Standalone

Want to test just the lane detection without the full pipeline?

```bash
cd Ultra-Fast-Lane-Detection-v2

# Basic usage
python video_inference.py --config configs/culane_res34.py \
    --model weights/culane_res34.pth \
    --video ../ssr.mp4 \
    --output lane_test.mp4

# With real-time display
python video_inference.py --config configs/culane_res34.py \
    --model weights/culane_res34.pth \
    --video ../ssr.mp4 \
    --output lane_test.mp4 \
    --show

# CPU only (if no GPU)
python video_inference.py --config configs/culane_res34.py \
    --model weights/culane_res34.pth \
    --video ../ssr.mp4 \
    --output lane_test.mp4 \
    --device cpu
```

## What to Expect

### Lane Detection Output

The UFLDv2 module will detect up to 4 lane lines in the frame:
- 2 row-based lanes (typically the main driving lanes)
- 2 column-based lanes (typically the outer boundaries)

### Lane Change Detection

The system uses a detection box at the bottom-center of the frame:
- **SAME_LANE:** No lane lines crossing the detection box
- **LANE_CHANGE:** One or more lane lines crossing the box (sustained for `LANE_CHANGE_THRESHOLD` frames)

Currently, all lane changes are marked as **ILLEGAL** (NO_INDICATOR) since indicator data is not yet integrated.

## Troubleshooting

### "CUDA out of memory" Error

Switch to CPU mode in config.py:
```python
UFLD_DEVICE: str = 'cpu'
```

### "Model file not found" Error

Make sure you're running from the `dashcam-ai-updated` directory:
```bash
pwd  # Should show: .../updated pipeline/dashcam-ai-updated
```

### "Import error: utils.config"

Make sure you're in the correct directory and the Ultra-Fast-Lane-Detection-v2 folder is present:
```bash
ls Ultra-Fast-Lane-Detection-v2/utils/config.py
```

### Slow Performance

1. **Use GPU if available** (much faster than CPU)
2. **Increase skip frames** in config.py:
   ```python
   LANE_CHANGE_SKIP_FRAMES: int = 1  # Process every other frame
   ```
3. **Reduce video resolution** before processing

## Performance Expectations

### With GPU (NVIDIA GTX 1060 or better):
- Lane detection: ~50-100 FPS
- Full pipeline: ~15-25 FPS

### With CPU (modern i7/i9):
- Lane detection: ~10-20 FPS
- Full pipeline: ~3-7 FPS

## Next Steps

1. ✅ Test the standalone lane detection module
2. ✅ Run the full ADAS+DMS pipeline
3. 📝 Review detection results in `output/logs/`
4. 🎥 Check processed video in `output/processed_videos/`
5. 🔧 Tune parameters if needed

## Need Help?

- See [UPGRADE_NOTES.md](UPGRADE_NOTES.md) for detailed technical information
- See [README.md](README.md) for the full pipeline documentation
- Check `Ultra-Fast-Lane-Detection-v2/README.md` for UFLDv2 specific details

## Rollback to Old System

If you encounter issues and want to go back to the original system:

```bash
cd ..
cd dashcam-ai  # Original directory is still intact
python combined_system_final.py <driver_video> <road_video>
```

---

**Last Updated:** December 27, 2025
**Status:** ✅ Ready to Use
