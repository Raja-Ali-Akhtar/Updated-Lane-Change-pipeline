# UFLDv2 Model Weights

This directory contains the pre-trained weights for Ultra-Fast-Lane-Detection-v2 (CULane dataset).

## Required Model

**File:** `culane_res34.pth`
**Size:** ~90 MB
**Dataset:** CULane
**Backbone:** ResNet-34

## Download Instructions

The model weights are not included in the repository due to file size limitations. Download them using one of these methods:

### Option 1: Google Drive
Download from the official UFLDv2 repository:
- [CULane ResNet34 Weights](https://drive.google.com/drive/folders/1TbQ0c2Sj2Nf4aHTaZjykfXXmqTZ5Cj7r)

### Option 2: Direct Download
```bash
# From the Ultra-Fast-Lane-Detection-v2/weights/ directory
wget https://github.com/cfzd/Ultra-Fast-Lane-Detection-v2/releases/download/v1.0/culane_res34.pth
```

### Option 3: Clone Original Repository
```bash
git clone https://github.com/cfzd/Ultra-Fast-Lane-Detection-v2.git
# Copy the weights from their repo
```

## After Downloading

Place the `culane_res34.pth` file in this directory:
```
Ultra-Fast-Lane-Detection-v2/
└── weights/
    └── culane_res34.pth  <-- Place here
```

## Verification

After downloading, verify the file exists:
```bash
ls Ultra-Fast-Lane-Detection-v2/weights/culane_res34.pth
```

The file size should be approximately **90 MB**.

## Model Details

- **Input Size:** 1600x320 (resized from original)
- **Architecture:** ResNet-34 backbone with UFLDv2 head
- **Trained on:** CULane dataset (highway/road lanes)
- **Output:** Up to 4 lane lines per frame

## Alternative Models

If you want to use different datasets:
- **Tusimple:** Better for simpler road conditions
- **CurveLanes:** Better for curved/complex lanes

You'll need to update the config path in `config.py` accordingly.

## License

The model weights follow the license of the original [Ultra-Fast-Lane-Detection-v2](https://github.com/cfzd/Ultra-Fast-Lane-Detection-v2) repository.
