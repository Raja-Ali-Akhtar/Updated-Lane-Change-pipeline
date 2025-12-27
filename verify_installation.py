#!/usr/bin/env python
"""
Installation Verification Script
Verifies that all dependencies and model files are correctly installed.
"""

import sys
from pathlib import Path


def print_header(text):
    """Print a formatted header."""
    print("\n" + "=" * 60)
    print(f"  {text}")
    print("=" * 60)


def print_success(text):
    """Print success message."""
    print(f"✅ {text}")


def print_error(text):
    """Print error message."""
    print(f"❌ {text}")


def print_warning(text):
    """Print warning message."""
    print(f"⚠️  {text}")


def check_python_version():
    """Check Python version."""
    print_header("Checking Python Version")
    version = sys.version_info
    print(f"Python version: {version.major}.{version.minor}.{version.micro}")

    if version.major == 3 and version.minor >= 9:
        print_success("Python version is 3.9 or higher")
        return True
    else:
        print_error("Python 3.9 or higher is required")
        return False


def check_packages():
    """Check if all required packages are installed."""
    print_header("Checking Required Packages")

    packages = {
        'torch': 'PyTorch',
        'torchvision': 'TorchVision',
        'cv2': 'OpenCV',
        'mediapipe': 'MediaPipe',
        'ultralytics': 'Ultralytics YOLO',
        'mmcv': 'MMCV',
        'numpy': 'NumPy',
        'scipy': 'SciPy',
        'polars': 'Polars',
        'matplotlib': 'Matplotlib',
    }

    all_installed = True

    for module, name in packages.items():
        try:
            pkg = __import__(module)
            version = getattr(pkg, '__version__', 'unknown')
            print_success(f"{name}: {version}")
        except ImportError:
            print_error(f"{name} is not installed")
            all_installed = False

    return all_installed


def check_cuda():
    """Check CUDA availability."""
    print_header("Checking CUDA Support")

    try:
        import torch

        cuda_available = torch.cuda.is_available()

        if cuda_available:
            print_success(f"CUDA is available")
            print(f"   CUDA Version: {torch.version.cuda}")
            print(f"   GPU Count: {torch.cuda.device_count()}")

            for i in range(torch.cuda.device_count()):
                gpu_name = torch.cuda.get_device_name(i)
                print(f"   GPU {i}: {gpu_name}")

            return True
        else:
            print_warning("CUDA is not available (CPU-only mode)")
            print("   Lane detection will be slower on CPU")
            print("   For GPU support, install CUDA and reinstall PyTorch with CUDA")
            return False
    except Exception as e:
        print_error(f"Error checking CUDA: {e}")
        return False


def check_model_files():
    """Check if required model files exist."""
    print_header("Checking Model Files")

    models = [
        ("models/face_landmarker.task", "Face Detection Model", 3.6),
        ("models/yolo11n.pt", "YOLO11n Object Detection Model", 5.4),
        ("models/culane_res34.pth", "Lane Detection Model", 826.0),
    ]

    all_present = True

    for model_path, name, expected_size_mb in models:
        path = Path(model_path)

        if path.exists():
            size_mb = path.stat().st_size / (1024 * 1024)
            print_success(f"{name}: {size_mb:.1f} MB")

            # Warn if size is significantly different
            if abs(size_mb - expected_size_mb) > expected_size_mb * 0.1:
                print_warning(f"   Expected size: ~{expected_size_mb:.1f} MB, got {size_mb:.1f} MB")
                print_warning(f"   File may be corrupted, consider re-downloading")
        else:
            print_error(f"{name} not found at {model_path}")
            all_present = False

    if not all_present:
        print("\n📥 Download models from:")
        print("   https://drive.google.com/drive/folders/1QmRYn1u6nXqLwCk50jG_CE-DtXvVHaWe")

    return all_present


def check_directories():
    """Check if required directories exist."""
    print_header("Checking Directory Structure")

    directories = [
        "models",
        "output",
        "output/logs",
        "output/processed_videos",
        "DetectionProcesses",
        "Ultra-Fast-Lane-Detection-v2",
    ]

    all_exist = True

    for directory in directories:
        path = Path(directory)
        if path.exists() and path.is_dir():
            print_success(f"Directory exists: {directory}/")
        else:
            print_warning(f"Directory missing: {directory}/")
            all_exist = False

    return all_exist


def main():
    """Run all verification checks."""
    print("\n" + "🔍 " * 20)
    print("INSTALLATION VERIFICATION SCRIPT")
    print("🔍 " * 20)

    results = {
        "Python Version": check_python_version(),
        "Required Packages": check_packages(),
        "CUDA Support": check_cuda(),  # Warning only, not required
        "Model Files": check_model_files(),
        "Directory Structure": check_directories(),
    }

    # Summary
    print_header("VERIFICATION SUMMARY")

    critical_checks = ["Python Version", "Required Packages", "Model Files"]
    optional_checks = ["CUDA Support", "Directory Structure"]

    critical_passed = all(results[check] for check in critical_checks)

    for check, passed in results.items():
        status = "✅ PASS" if passed else ("⚠️  WARN" if check in optional_checks else "❌ FAIL")
        print(f"{status}: {check}")

    print("\n" + "=" * 60)

    if critical_passed:
        print("✅ Installation verification PASSED!")
        print("\nYou can now run the system with:")
        print("   python combined_system_final.py --driver_video <path> --road_video <path>")
        return 0
    else:
        print("❌ Installation verification FAILED!")
        print("\nPlease fix the issues above before running the system.")
        print("See SETUP.md for detailed installation instructions.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
