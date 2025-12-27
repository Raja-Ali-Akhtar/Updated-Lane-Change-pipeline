# Ultra-Fast-Lane-Detection-v2 - CULane Inference Only

This repository has been streamlined to contain only the essential files needed for video inference with CULane model.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

Run video inference using the `video_inference.py` script:

```bash
python video_inference.py --config configs/culane_res34.py --model weights/culane_res34.pth --video input.mp4 --output output.mp4
```

### Arguments

- `--config`: Path to config file (default: configs/curvelanes_res34.py)
- `--model`: Path to model weights (default: weights/curvelanes_res34.pth)
- `--video`: Path to input video (required)
- `--output`: Path to output video (default: output_video.mp4)
- `--device`: Device to use - auto/cpu/gpu/cuda (default: auto)
- `--show`: Show real-time detection window (press Q to quit)
- `--no-smooth`: Disable temporal smoothing
- `--smooth-window`: Temporal smoothing window size (default: 10 frames)

### Example

**Basic usage:**
```bash
python video_inference.py --config configs/culane_res34.py --model weights/culane_res34.pth --video video.mp4 --output result.mp4
```

**With real-time display:**
```bash
python video_inference.py --config configs/culane_res34.py --model weights/culane_res34.pth --video video.mp4 --output result.mp4 --show
```

**CPU only:**
```bash
python video_inference.py --config configs/culane_res34.py --model weights/culane_res34.pth --video video.mp4 --output result.mp4 --device cpu
```

## File Structure

```
.
├── configs/
│   └── culane_res34.py       # CULane configuration
├── model/
│   ├── backbone.py           # ResNet backbone
│   ├── layer.py              # Model layers
│   └── model_culane.py       # CULane model architecture
├── utils/
│   ├── common.py             # Utility functions
│   └── config.py             # Config parser
├── weights/
│   └── culane_res34.pth      # Model weights
├── video_inference.py        # Main inference script
└── requirements.txt          # Python dependencies
```

## Notes

- This version only supports CULane dataset model
- Make sure your video input is compatible with the model's expected resolution
- The script applies both spatial (polynomial fitting, Savitzky-Golay filter) and temporal smoothing for stable lane detection
