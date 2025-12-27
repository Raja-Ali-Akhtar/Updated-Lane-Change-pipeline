"""
Validation script for Road Object Detection
Runs road object detection on video with bbox visualization
"""
import cv2
import numpy as np
import os
import sys

# Add parent directory to path to import config
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

from ultralytics import YOLO
from config import config


def process_video(video_path, output_path=None):
    """Process video and visualize road object detections"""
    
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
    
    # Track warning states for each vehicle ID (similar to RoadObjectDetectionProcess)
    warning_states = {}
    bbox_history = {}  # track_id -> {'centers': [], 'sizes': []}
    SMOOTH_FRAMES = 7
    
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
        
        # Run YOLO tracking for vehicles
        results = model.track(frame_processed, persist=True, conf=config.model.VEHICLE_CONF)
        
        vehicles = []
        
        if results[0].boxes.data is not None:
            boxes = results[0].boxes.xyxy.cpu()
            track_ids = results[0].boxes.id.int().cpu().tolist() if results[0].boxes.id is not None else []
            class_indices = results[0].boxes.cls.int().cpu().tolist()
            confidences = results[0].boxes.conf.cpu()
            
            # Update warning states - remove warnings for vehicles that are far away
            current_track_ids = set(track_ids)
            for track_id in list(warning_states.keys()):
                if track_id not in current_track_ids:
                    if 'frames_missing' not in warning_states[track_id]:
                        warning_states[track_id]['frames_missing'] = 0
                    warning_states[track_id]['frames_missing'] += 1
                    
                    # Reset tracker if vehicle missing for too long (3 seconds)
                    if warning_states[track_id]['frames_missing'] > 90:  # 3 seconds at 30fps
                        del warning_states[track_id]
                else:
                    if 'frames_missing' in warning_states[track_id]:
                        del warning_states[track_id]['frames_missing']
            
            for box, track_id, class_index, confidence in zip(boxes, track_ids, class_indices, confidences):
                if confidence > config.model.VEHICLE_CONF and class_index in config.model.VEHICLE_CLASSES:
                    x1, y1, x2, y2 = box.tolist()
                    class_name = model.names[class_index]
                    confidence = confidence.item()
                    
                    # Scale coordinates back to original frame size
                    x1_orig = int(x1 * scale_x)
                    y1_orig = int(y1 * scale_y)
                    x2_orig = int(x2 * scale_x)
                    y2_orig = int(y2 * scale_y)
                    
                    # Calculate the center of the box and size (on processed frame)
                    current_center_x = (x1 + x2) / 2
                    current_center_y = (y1 + y2) / 2
                    current_size = (x2 - x1) * (y2 - y1)
                    
                    # Store in history
                    if track_id not in bbox_history:
                        bbox_history[track_id] = {'centers': [], 'sizes': []}
                    bbox_history[track_id]['centers'].append((current_center_x, current_center_y))
                    bbox_history[track_id]['sizes'].append(current_size)
                    
                    # Keep only recent history
                    if len(bbox_history[track_id]['centers']) > SMOOTH_FRAMES:
                        bbox_history[track_id]['centers'].pop(0)
                        bbox_history[track_id]['sizes'].pop(0)
                    
                    # Get history data
                    centers = bbox_history[track_id]['centers']
                    sizes = bbox_history[track_id]['sizes']
                    
                    # Analyze movement if we have enough history
                    size_change_ratio = 1.0
                    if len(centers) >= SMOOTH_FRAMES:
                        # Split history into old and new halves
                        split_point = len(centers) // 2
                        
                        # Calculate average size for old vs new frames
                        old_sizes = sizes[:split_point]
                        new_sizes = sizes[split_point:]
                        
                        old_avg_size = sum(old_sizes) / len(old_sizes)
                        new_avg_size = sum(new_sizes) / len(new_sizes)
                        
                        # Calculate size change ratio
                        size_change_ratio = new_avg_size / old_avg_size if old_avg_size > 0 else 1.0
                    
                    # Calculate bbox percentage
                    frame_area = frame_processed.shape[0] * frame_processed.shape[1]
                    bbox_area_percentage = (current_size / frame_area) * 100
                    
                    # Determine box color based on detection status
                    box_color = (0, 255, 0)  # Default: Green for normal
                    warning_text = None
                    
                    # Check for collision warning conditions (simplified for visualization)
                    if bbox_area_percentage >= 10.0:
                        box_color = (0, 0, 255)  # Red for collision
                        warning_text = "COLLISION"
                    elif bbox_area_percentage >= 5.0 and size_change_ratio > 1.05:
                        box_color = (0, 165, 255)  # Orange for near collision
                        warning_text = "NEAR COLLISION"
                    elif bbox_area_percentage >= 3.0:
                        box_color = (0, 100, 255)  # Light orange for FCW
                        warning_text = "FCW"
                    
                    # Draw bounding box
                    cv2.rectangle(frame_display, (x1_orig, y1_orig), (x2_orig, y2_orig), box_color, 2)
                    
                    # Draw label
                    label = f"{class_name} ID:{track_id} {confidence:.2f}"
                    if warning_text:
                        label += f" [{warning_text}]"
                    
                    label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                    
                    # Draw label background
                    cv2.rectangle(frame_display,
                                (x1_orig, y1_orig - label_size[1] - 5),
                                (x1_orig + label_size[0], y1_orig),
                                box_color, -1)
                    
                    # Draw label text
                    cv2.putText(frame_display, label,
                              (x1_orig, y1_orig - 5),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    
                    # Print detection info
                    if frame_idx % 30 == 0:
                        print(f"Frame {frame_idx}: {class_name} ID:{track_id}, "
                              f"Conf:{confidence:.2f}, Bbox%:{bbox_area_percentage:.2f}, "
                              f"SizeRatio:{size_change_ratio:.2f}")
        
        # Draw frame info
        info_text = f"Frame: {frame_idx}/{total_frames}"
        cv2.putText(frame_display, info_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Display frame
        cv2.imshow("Road Object Detection Validation", frame_display)
        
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
            print(f"Usage: python validate_road_object.py <video_path> [output_path]")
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
        output_path = os.path.join(output_dir, f"road_object_{video_name}_validation.mp4")
    
    process_video(video_path, output_path)


if __name__ == "__main__":
    main()

