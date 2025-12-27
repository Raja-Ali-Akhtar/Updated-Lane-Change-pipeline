"""
Run both validation scripts sequentially on road.mp4
"""
import os
import sys
import subprocess

# Get the directory paths
validation_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(validation_dir)
video_path = os.path.join(parent_dir, "test_video2", "ready video", "road.mp4")

# Check if video exists
if not os.path.exists(video_path):
    print(f"Error: Video not found at {video_path}")
    sys.exit(1)

print("=" * 60)
print("Running Validation Scripts Sequentially")
print("=" * 60)
print(f"Video: {video_path}\n")

# Run traffic signal validation
print("-" * 60)
print("STEP 1: Running Traffic Signal Detection Validation")
print("-" * 60)
traffic_signal_script = os.path.join(validation_dir, "validate_traffic_signal.py")
traffic_output = os.path.join(validation_dir, "traffic_signal_road_validation.mp4")

print(f"Script: {traffic_signal_script}")
print(f"Output: {traffic_output}\n")

result1 = subprocess.run([
    sys.executable, traffic_signal_script, video_path, traffic_output
], cwd=validation_dir)

if result1.returncode != 0:
    print(f"\nError: Traffic signal validation failed with code {result1.returncode}")
    sys.exit(1)

print("\n" + "=" * 60)
print("Traffic Signal Validation Completed")
print("=" * 60)

# Wait a bit between runs
import time
print("\nWaiting 2 seconds before next validation...\n")
time.sleep(2)

# Run road object validation
print("-" * 60)
print("STEP 2: Running Road Object Detection Validation")
print("-" * 60)
road_object_script = os.path.join(validation_dir, "validate_road_object.py")
road_output = os.path.join(validation_dir, "road_object_road_validation.mp4")

print(f"Script: {road_object_script}")
print(f"Output: {road_output}\n")

result2 = subprocess.run([
    sys.executable, road_object_script, video_path, road_output
], cwd=validation_dir)

if result2.returncode != 0:
    print(f"\nError: Road object validation failed with code {result2.returncode}")
    sys.exit(1)

print("\n" + "=" * 60)
print("Road Object Validation Completed")
print("=" * 60)

print("\n" + "=" * 60)
print("All Validations Completed Successfully!")
print("=" * 60)
print(f"\nOutput files:")
print(f"  1. {traffic_output}")
print(f"  2. {road_output}")

