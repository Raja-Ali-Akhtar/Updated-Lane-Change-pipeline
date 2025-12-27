"""
Process for mobile phone detection using YOLOv11 with tracking
More robust than MediaPipe - uses built-in YOLO tracking
"""
import multiprocessing
import cv2
import os
import sys
import queue

# Try to import YOLO
try:
    from ultralytics import YOLO
    HAS_YOLO = True
except ImportError:
    HAS_YOLO = False
    print("[PhoneProcess] WARNING: ultralytics not installed. Phone detection disabled.")

# Ensure we can import config
if __name__ != "__main__":
    # Add parent directory to path for imports in subprocess
    parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)


class PhoneDetectionProcess(multiprocessing.Process):
    """Process for mobile phone detection using YOLOv11"""
    
    def __init__(self, input_queue, results_container, stop_event, config, skip_frames=2, init_flag=None):
        super().__init__(daemon=True, name="PhoneDetectionProcess")
        self.input_queue = input_queue
        self.results = results_container
        self.stop_event = stop_event
        self.config = config
        self.skip_frames = skip_frames
        self.frame_counter = 0
        self.model = None
        self.last_result = None
        self.init_flag = init_flag  # Shared flag to signal initialization complete
    
    def initialize(self):
        """Initialize YOLOv11 phone detector with tracking"""
        if not HAS_YOLO:
            print("[PhoneProcess] ✗ ultralytics not available")
            return
        
        # Try to use custom phone model first, fallback to YOLO11
        phone_model_path = getattr(self.config.model, 'PHONE_YOLOV8_PATH', None)
        
        # Convert to absolute path if relative
        if phone_model_path and not os.path.isabs(phone_model_path):
            script_dir = os.path.dirname(os.path.abspath(__file__))
            combined_system_dir = os.path.dirname(script_dir)
            phone_model_path = os.path.join(combined_system_dir, phone_model_path)
        
        # Check if custom model exists
        if phone_model_path and os.path.exists(phone_model_path):
            try:
                self.model = YOLO(phone_model_path)
                print(f"[PhoneProcess] ✓ Loaded custom phone model: {phone_model_path}")
            except Exception as e:
                print(f"[PhoneProcess] ⚠ Custom model failed: {e}")
                self.model = None
        
        # Fallback to YOLOv11n pretrained (COCO dataset - has 'cell phone' class)
        if self.model is None:
            try:
                self.model = YOLO('yolo11n.pt')  # Small, fast model
                print("[PhoneProcess] ✓ Loaded YOLOv11n (COCO pretrained)")
            except Exception as e:
                print(f"[PhoneProcess] ✗ Failed to load YOLO11: {e}")
                # Try YOLOv8 as fallback
                try:
                    self.model = YOLO('yolov8n.pt')
                    print("[PhoneProcess] ✓ Loaded YOLOv8n (fallback)")
                except Exception as e2:
                    print(f"[PhoneProcess] ✗ All YOLO models failed: {e2}")
        
        if self.model:
            # Set confidence threshold
            conf_threshold = getattr(self.config.model, 'PHONE_YOLOV8_CONF', 0.3)
            print(f"[PhoneProcess] Confidence threshold: {conf_threshold}")
            print(f"[PhoneProcess] Using model: {phone_model_path if phone_model_path else 'yolo11n.pt'}")

            # Signal initialization complete
            if self.init_flag is not None:
                self.init_flag.value = 1
                print("[PhoneProcess] Initialization complete - flag set")
        else:
            # Model failed to load
            if self.init_flag is not None:
                self.init_flag.value = -1
    
    def run(self):
        """Main detection loop"""
        try:
            self.initialize()
            
            while not self.stop_event.is_set():
                try:
                    item = self.input_queue.get(timeout=0.1)
                    if item is None:
                        break
                    
                    frame, frame_idx, timestamp_ms = item
                    
                    # Frame skipping logic
                    if self.skip_frames > 0 and self.frame_counter % (self.skip_frames + 1) != 0:
                        # Skip this frame, reuse last result
                        if self.last_result is not None:
                            self.results.update_phone(self.last_result, frame_idx)
                        self.frame_counter += 1
                        continue
                    
                    result = self.process_frame(frame, frame_idx)
                    self.last_result = result
                    self.results.update_phone(result, frame_idx)
                    self.frame_counter += 1
                    
                except queue.Empty:
                    continue
                except Exception as e:
                    print(f"[PhoneProcess] Error: {e}")
        except Exception as e:
            print(f"[PhoneProcess] Fatal error: {e}")
    
    def process_frame(self, frame, frame_idx):
        """Process phone detection with YOLOv11 tracking"""
        if not self.model:
            return {'mobile': False, 'bbox': None, 'confidence': 0.0, 'track_id': None}
        
        result_data = {
            'mobile': False,
            'bbox': None,
            'confidence': 0.0,
            'track_id': None
        }
        
        try:
            # Get confidence threshold from config
            conf_threshold = getattr(self.config.model, 'PHONE_YOLOV8_CONF', 0.3)
            
            # Debug: Print every 30 frames
            if frame_idx % 30 == 0:
                print(f"[PhoneProcess] Frame {frame_idx}: Processing with conf={conf_threshold}")

            # Run YOLOv11 tracking
            # classes=[67] = 'cell phone' in COCO dataset
            # persist=True enables tracking across frames
            results = self.model.track(
                frame,
                persist=True,
                classes=[67],  # Cell phone class in COCO
                conf=conf_threshold,
                verbose=False  # Suppress output
            )

            # Check if any phones detected
            if results and len(results) > 0:
                boxes = results[0].boxes

                # Debug: Print detection info every 30 frames
                if frame_idx % 30 == 0:
                    num_detections = len(boxes) if boxes is not None else 0
                    print(f"[PhoneProcess] Frame {frame_idx}: Found {num_detections} phone detections")

                    # If no detections, try running without class filter to see what IS being detected
                    if num_detections == 0:
                        test_results = self.model(frame, conf=0.15, verbose=False)
                        if test_results and len(test_results) > 0 and test_results[0].boxes is not None:
                            test_boxes = test_results[0].boxes
                            if len(test_boxes) > 0:
                                detected_classes = []
                                for box in test_boxes[:5]:  # Show first 5 detections
                                    cls_id = int(box.cls[0].cpu().numpy())
                                    conf = float(box.conf[0].cpu().numpy())
                                    cls_name = self.model.names.get(cls_id, f"class_{cls_id}")
                                    detected_classes.append(f"{cls_name}({conf:.2f})")
                                print(f"[PhoneProcess] Frame {frame_idx}: Other detections found: {', '.join(detected_classes)}")
                            else:
                                print(f"[PhoneProcess] Frame {frame_idx}: No objects detected at all")
                        else:
                            print(f"[PhoneProcess] Frame {frame_idx}: No objects detected at all")
                
                if boxes is not None and len(boxes) > 0:
                    # Get the first (most confident) detection
                    box = boxes[0]
                    
                    # Get bounding box coordinates
                    xyxy = box.xyxy[0].cpu().numpy()
                    x1, y1, x2, y2 = map(int, xyxy)
                    
                    # Get confidence
                    confidence = float(box.conf[0].cpu().numpy())
                    
                    # Get track ID if available
                    track_id = None
                    if box.id is not None:
                        track_id = int(box.id[0].cpu().numpy())
                    
                    # Debug: Print phone detection
                    print(f"[PhoneProcess] ✓ PHONE DETECTED! Frame {frame_idx}: conf={confidence:.3f}, bbox=({x1},{y1},{x2},{y2})")
                    
                    # Update result
                    result_data['mobile'] = True
                    result_data['bbox'] = (x1, y1, x2, y2)
                    result_data['confidence'] = confidence
                    result_data['track_id'] = track_id
        
        except Exception as e:
            print(f"[PhoneProcess] Processing error: {e}")
        
        return result_data

