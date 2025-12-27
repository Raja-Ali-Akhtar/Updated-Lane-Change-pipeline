"""
Validation script for Traffic Signal Detection
Runs traffic signal detection on video with bbox visualization
"""
import cv2
import numpy as np
import os
import sys

# Add parent directory to path to import config and detection process
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

from ultralytics import YOLO
from config import config
from DetectionProcesses.TrafficSignalDetectionProcess import TrafficSignalDetectionProcess


def detect_traffic_light_color(region, frame_idx=None, track_id=None):
    """Detect traffic light color in the given region"""
    if region.size == 0 or region.shape[0] < 5 or region.shape[1] < 5:
        return "Unknown"
    
    # Convert to HSV
    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
    
    # Create mask to exclude black/dark pixels
    black_mask = cv2.inRange(hsv, np.array([0, 0, 0]), 
                            np.array([180, 255, max(30, config.model.BLACK_PIXEL_THRESHOLD - 20)]))
    non_black_mask = cv2.bitwise_not(black_mask)
    
    # Define color ranges
    red_lower1 = np.array([0, 50, 50])
    red_upper1 = np.array([15, 255, 255])
    red_lower2 = np.array([165, 50, 50])
    red_upper2 = np.array([180, 255, 255])
    
    yellow_lower = np.array([15, 50, 50])
    yellow_upper = np.array([35, 255, 255])
    
    green_lower = np.array([35, 50, 50])
    green_upper = np.array([85, 255, 255])
    
    # Create masks and count pixels
    red_mask1 = cv2.inRange(hsv, red_lower1, red_upper1)
    red_mask2 = cv2.inRange(hsv, red_lower2, red_upper2)
    red_mask = (red_mask1 | red_mask2) & non_black_mask
    
    yellow_mask = cv2.inRange(hsv, yellow_lower, yellow_upper) & non_black_mask
    green_mask = cv2.inRange(hsv, green_lower, green_upper) & non_black_mask
    
    red_count = cv2.countNonZero(red_mask)
    yellow_count = cv2.countNonZero(yellow_mask)
    green_count = cv2.countNonZero(green_mask)
    
    # Count total non-black pixels
    total_non_black_pixels = cv2.countNonZero(non_black_mask)
    
    if total_non_black_pixels < 5:
        return "Unknown"
    
    # Calculate percentages
    red_pct = (red_count / total_non_black_pixels) * 100 if total_non_black_pixels > 0 else 0
    yellow_pct = (yellow_count / total_non_black_pixels) * 100 if total_non_black_pixels > 0 else 0
    green_pct = (green_count / total_non_black_pixels) * 100 if total_non_black_pixels > 0 else 0
    
    # Find dominant color
    max_pct = max(red_pct, yellow_pct, green_pct)
    
    # Lower threshold for smaller frames
    color_threshold = max(1.0, config.model.COLOR_DETECTION_THRESHOLD * 0.5)
    
    if max_pct < color_threshold:
        return "Unknown"
    
    if red_pct == max_pct:
        return "Red"
    elif yellow_pct == max_pct:
        return "Yellow"
    elif green_pct == max_pct:
        return "Green"
    
    return "Unknown"


def process_video(video_path, output_path=None):
    """Process video and visualize traffic signal detections"""
    
    # Load video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Video: {video_path}")
    print(f"Resolution: {width}x{height}, FPS: {fps}, Frames: {total_frames}")
    
    # Initialize YOLO model
    yolo_model_path = config.model.YOLO_MODEL_PATH
    if not os.path.isabs(yolo_model_path):
        yolo_model_path = os.path.join(parent_dir, yolo_model_path)
    
    print(f"Loading model: {yolo_model_path}")
    model = YOLO(yolo_model_path)
    print("Model loaded successfully")
    
    # Setup output video writer
    writer = None
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        print(f"Output video: {output_path}")
    
    frame_idx = 0
    
    print("\nProcessing video...")
    print("Press 'q' to quit, 'p' to pause\n")
    
    paused = False
    
    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                break
        
        frame_display = frame.copy()
        
        # Resize frame if needed (matching system resolution)
        frame_processed = cv2.resize(frame, (480, 270))
        h_orig, w_orig = frame.shape[:2]
        h_proc, w_proc = frame_processed.shape[:2]
        scale_x = w_orig / w_proc
        scale_y = h_orig / h_proc
        
        # Run YOLO tracking for traffic lights (class 9)
        traffic_results = model.track(
            frame_processed,
            persist=True,
            classes=[9],  # Traffic light class
            conf=config.model.TRAFFIC_LIGHT_CONF,
            verbose=False
        )
        
        # Draw traffic lights
        if traffic_results[0].boxes.data is not None and len(traffic_results[0].boxes) > 0:
            boxes = traffic_results[0].boxes.xyxy.cpu().numpy()
            confidences = traffic_results[0].boxes.conf.cpu().numpy()
            
            # Get track IDs if available
            if traffic_results[0].boxes.id is not None:
                track_ids = traffic_results[0].boxes.id.int().cpu().tolist()
            else:
                track_ids = list(range(len(boxes)))
            
            for i, (box, conf, track_id) in enumerate(zip(boxes, confidences, track_ids)):
                x1, y1, x2, y2 = map(int, box)
                
                # Scale coordinates back to original frame size
                x1 = int(x1 * scale_x)
                y1 = int(y1 * scale_y)
                x2 = int(x2 * scale_x)
                y2 = int(y2 * scale_y)
                
                # Extract traffic light region from original frame
                x1_clipped = max(0, min(x1, w_orig - 1))
                y1_clipped = max(0, min(y1, h_orig - 1))
                x2_clipped = max(0, min(x2, w_orig - 1))
                y2_clipped = max(0, min(y2, h_orig - 1))
                
                traffic_region = frame[y1_clipped:y2_clipped, x1_clipped:x2_clipped]
                
                # Detect color
                color = detect_traffic_light_color(traffic_region, frame_idx, track_id)
                
                # Choose box color based on detected color
                if color == "Red":
                    box_color = (0, 0, 255)  # Red
                elif color == "Yellow":
                    box_color = (0, 255, 255)  # Yellow
                elif color == "Green":
                    box_color = (0, 255, 0)  # Green
                else:
                    box_color = (255, 255, 255)  # White for unknown
                
                # Draw bounding box
                cv2.rectangle(frame_display, (x1, y1), (x2, y2), box_color, 2)
                
                # Draw label
                label = f"{color} ID:{track_id} {conf:.2f}"
                label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                
                # Draw label background
                cv2.rectangle(frame_display, 
                            (x1, y1 - label_size[1] - 10),
                            (x1 + label_size[0], y1),
                            box_color, -1)
                
                # Draw label text
                cv2.putText(frame_display, label,
                          (x1, y1 - 5),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
                
                # Print detection info
                if frame_idx % 30 == 0:
                    print(f"Frame {frame_idx}: Traffic Light ID:{track_id}, Color:{color}, Conf:{conf:.2f}")
        
        # Run YOLO tracking for stop signs (class 11)
        stop_results = model.track(
            frame_processed,
            persist=True,
            classes=[11],  # Stop sign class
            conf=0.7,
            verbose=False
        )
        
        # Draw stop signs
        if stop_results[0].boxes.data is not None and len(stop_results[0].boxes) > 0:
            boxes = stop_results[0].boxes.xyxy.cpu().numpy()
            confidences = stop_results[0].boxes.conf.cpu().numpy()
            
            # Get track IDs if available
            if stop_results[0].boxes.id is not None:
                track_ids = stop_results[0].boxes.id.int().cpu().tolist()
            else:
                track_ids = list(range(len(boxes)))
            
            for box, conf, track_id in zip(boxes, confidences, track_ids):
                x1, y1, x2, y2 = map(int, box)
                
                # Scale coordinates back to original frame size
                x1 = int(x1 * scale_x)
                y1 = int(y1 * scale_y)
                x2 = int(x2 * scale_x)
                y2 = int(y2 * scale_y)
                
                # Draw bounding box (red for stop signs)
                cv2.rectangle(frame_display, (x1, y1), (x2, y2), (0, 0, 255), 2)
                
                # Draw label
                label = f"STOP ID:{track_id} {conf:.2f}"
                label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                
                # Draw label background
                cv2.rectangle(frame_display,
                            (x1, y1 - label_size[1] - 10),
                            (x1 + label_size[0], y1),
                            (0, 0, 255), -1)
                
                # Draw label text
                cv2.putText(frame_display, label,
                          (x1, y1 - 5),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                # Print detection info
                if frame_idx % 30 == 0:
                    print(f"Frame {frame_idx}: Stop Sign ID:{track_id}, Conf:{conf:.2f}")
        
        # Draw frame info
        info_text = f"Frame: {frame_idx}/{total_frames}"
        cv2.putText(frame_display, info_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Display frame
        cv2.imshow("Traffic Signal Detection Validation", frame_display)
        
        # Write to output video
        if writer:
            writer.write(frame_display)
        
        # Handle keys
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("\nStopped by user")
            break
        elif key == ord('p'):
            paused = not paused
            print("Paused" if paused else "Resumed")
        
        frame_idx += 1
    
    # Cleanup
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    
    print(f"\nProcessed {frame_idx} frames")
    if output_path:
        print(f"Output saved to: {output_path}")


def main():
    if len(sys.argv) < 2:
        # Default video path
        video_path = os.path.join(parent_dir, "test_video2", "ready video", "road.mp4")
        if not os.path.exists(video_path):
            print(f"Usage: python validate_traffic_signal.py <video_path> [output_path]")
            sys.exit(1)
    else:
        video_path = sys.argv[1]
    
    output_path = None
    if len(sys.argv) >= 3:
        output_path = sys.argv[2]
    else:
        # Default output path
        output_dir = os.path.dirname(os.path.abspath(__file__))
        video_name = os.path.splitext(os.path.basename(video_path))[0]
        output_path = os.path.join(output_dir, f"traffic_signal_{video_name}_validation.mp4")
    
    process_video(video_path, output_path)


if __name__ == "__main__":
    main()

