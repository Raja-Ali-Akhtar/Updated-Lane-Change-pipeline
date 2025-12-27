"""
Combined DMS + ADAS System (Multiprocessing Version)
Processes driver-facing and road-facing videos simultaneously
Full incident tracking with CSV logging and processed video storage
"""
import cv2
import sys
import multiprocessing
import time
import os
import numpy as np
import random
from datetime import datetime

# Fix for Windows multiprocessing - set start method before creating any processes
try:
    multiprocessing.set_start_method('spawn', force=True)
except RuntimeError:
    pass  # Already set

sys.path.insert(0, 'DetectionProcesses')
from FaceDetectionProcess import FaceDetectionProcess
from PhoneDetectionProcess import PhoneDetectionProcess
from TrafficSignalDetectionProcess import TrafficSignalDetectionProcess
from TrafficCongestionDetectionProcess import TrafficCongestionDetectionProcess
from LaneChangeDetectionProcess import LaneChangeDetectionProcess
from DetectionResults import DetectionResults
from config import config
from incident_logger import EventLogger, IncidentRecord, SeverityCalculator


class IncidentTracker:
    """Tracks individual incident - exact same logic as production systems"""

    def __init__(self, name, min_duration, alert_threshold):
        self.name = name
        self.min_duration = min_duration
        self.alert_threshold = alert_threshold
        self.reset()

    def reset(self):
        self.active = False
        self.recording = False
        self.alert_triggered = False
        self.incident_id = None
        self.detection_start_time = None
        self.recording_start_time = None
        self.frame_start = 0

    def generate_id(self):
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        return f"{self.name}_{timestamp}"

    def get_duration(self):
        if self.detection_start_time:
            return (datetime.now() - self.detection_start_time).total_seconds()
        return 0.0


class CombinedSystem:
    """Process driver-facing and road-facing videos simultaneously"""

    def __init__(self, driver_video, road_video):
        self.driver_video = driver_video
        self.road_video = road_video

        # Video captures
        self.driver_cap = None
        self.road_cap = None
        self.fps = 30

        # Multiprocessing setup
        self.manager = multiprocessing.Manager()
        self.stop_event = multiprocessing.Event()
        # Increase queue size to handle processing delays
        self.face_queue = multiprocessing.Queue(maxsize=30)
        self.phone_queue = multiprocessing.Queue(maxsize=30)
        self.traffic_queue = multiprocessing.Queue(maxsize=30)
        self.traffic_congestion_queue = multiprocessing.Queue(maxsize=30)
        self.lane_change_queue = multiprocessing.Queue(maxsize=30)
        self.results = DetectionResults(self.manager)

        # Initialization flags for each process (0=not started, 1=initialized, -1=failed)
        self.face_init_flag = multiprocessing.Value('i', 0)
        self.phone_init_flag = multiprocessing.Value('i', 0)
        self.traffic_init_flag = multiprocessing.Value('i', 0)
        self.traffic_congestion_init_flag = multiprocessing.Value('i', 0)
        self.lane_change_init_flag = multiprocessing.Value('i', 0)

        self.face_process = FaceDetectionProcess(
            self.face_queue, self.results, self.stop_event,
            config, config.performance.FACE_SKIP_FRAMES, self.face_init_flag
        )
        self.phone_process = PhoneDetectionProcess(
            self.phone_queue, self.results, self.stop_event,
            config, config.performance.PHONE_SKIP_FRAMES, self.phone_init_flag
        )
        self.traffic_process = TrafficSignalDetectionProcess(
            self.traffic_queue, self.results, self.stop_event,
            config, config.performance.TRAFFIC_SIGNAL_SKIP_FRAMES, self.traffic_init_flag
        )
        self.traffic_congestion_process = TrafficCongestionDetectionProcess(
            self.traffic_congestion_queue, self.results, self.stop_event,
            config, config.performance.TRAFFIC_CONGESTION_SKIP_FRAMES, self.traffic_congestion_init_flag
        )
        self.lane_change_process = LaneChangeDetectionProcess(
            self.lane_change_queue, self.results, self.stop_event,
            config, config.performance.LANE_CHANGE_SKIP_FRAMES, self.lane_change_init_flag
        )

        # Loggers and severity calculator (separate CSVs for DMS and ADAS)
        self.dms_logger = EventLogger('output/logs/dms_incidents.csv')
        self.adas_logger = EventLogger('output/logs/adas_incidents.csv')
        self.severity_calc = SeverityCalculator()

        # Incident trackers (min_duration, alert_threshold)
        self.trackers = {
            # DMS (Driver Monitoring System) trackers
            'drowsy': IncidentTracker('Drowsy', min_duration=2.0, alert_threshold=5.0),
            'yawning': IncidentTracker('Yawning', min_duration=2.0, alert_threshold=5.0),
            'inattentive': IncidentTracker('Inattentive', min_duration=2.0, alert_threshold=5.0),
            'mobile': IncidentTracker('Mobile_Phone', min_duration=0.5, alert_threshold=2.0),

            # Traffic Signal trackers
            'traffic_violation': IncidentTracker('Traffic_Violation', min_duration=1.0, alert_threshold=3.0),
            'red_light': IncidentTracker('Red_Light_Violation', min_duration=0.5, alert_threshold=2.0),
            'stop_sign_rollover': IncidentTracker('Stop_Sign_Rollover', min_duration=0.5, alert_threshold=2.0),

            # Traffic Congestion trackers (NEW - replacing collision trackers)
            'light_traffic': IncidentTracker('Light_Traffic', min_duration=15.0, alert_threshold=30.0),
            'moderate_congestion': IncidentTracker('Moderate_Congestion', min_duration=15.0, alert_threshold=30.0),
            'heavy_congestion': IncidentTracker('Heavy_Congestion', min_duration=15.0, alert_threshold=30.0),

            # Lane Change trackers (NEW)
            'illegal_lane_change': IncidentTracker('Illegal_Lane_Change', min_duration=0.5, alert_threshold=2.0),

            # FCW (Forward Collision Warning) tracker (NEW)
            'fcw': IncidentTracker('FCW', min_duration=0.2, alert_threshold=2.0)
        }

        # Post-buffer incidents waiting for finalization
        self.post_buffer_incidents = {}

        # State
        self.frame_idx = 0
        self.start_time = None

        # Detection wait parameters (matching adas_production)
        self.detection_wait_frames = 15  # Wait 15 frames for models to warm up
        self.detection_wait_time = 0.05   # Wait 50ms between detection checks

        # FCW speed tracking (for smoothing)
        self.speed_history = []  # Store recent speed values for smoothing
        self.vehicle_distance_history = {}  # Track distance history per vehicle ID

        # Statistics
        self.stats = {
            'total_incidents': 0,
            'alerts': 0,
            'driver_incidents': 0,
            'road_incidents': 0
        }

        # Processed video writer
        self.output_writer = None
        self.output_path = None

    def initialize(self):
        """Initialize videos and processes"""
        self.driver_cap = cv2.VideoCapture(self.driver_video)
        self.road_cap = cv2.VideoCapture(self.road_video)

        if not self.driver_cap.isOpened() or not self.road_cap.isOpened():
            print("Error: Could not open videos")
            return False

        # Get FPS from driver video
        self.fps = int(self.driver_cap.get(cv2.CAP_PROP_FPS)) or 30

        print(f"Driver video: {self.driver_video}")
        print(f"Road video: {self.road_video}")
        print(f"FPS: {self.fps}")
        print("\nStarting detection processes...")

        # Start processes
        try:
            self.face_process.start()
            print("[System] Face process started")
        except Exception as e:
            print(f"[System] ERROR starting face process: {e}")
            import traceback
            traceback.print_exc()
        
        try:
            self.phone_process.start()
            print("[System] Phone process started")
        except Exception as e:
            print(f"[System] ERROR starting phone process: {e}")
            import traceback
            traceback.print_exc()
        
        try:
            self.traffic_process.start()
            print("[System] Traffic process started")
        except Exception as e:
            print(f"[System] ERROR starting traffic process: {e}")
            import traceback
            traceback.print_exc()
        
        try:
            self.traffic_congestion_process.start()
            print("[System] Traffic congestion process started")
        except Exception as e:
            print(f"[System] ERROR starting traffic congestion process: {e}")
            import traceback
            traceback.print_exc()

        try:
            self.lane_change_process.start()
            print("[System] Lane change process started")
        except Exception as e:
            print(f"[System] ERROR starting lane change process: {e}")
            import traceback
            traceback.print_exc()

        # Wait for model initialization with timeout
        print("[System] Waiting for models to initialize...")
        max_wait_time = 30  # Maximum 30 seconds to wait for all models
        start_wait = time.time()

        init_flags = {
            'Face': self.face_init_flag,
            'Phone': self.phone_init_flag,
            'Traffic': self.traffic_init_flag,
            'Congestion': self.traffic_congestion_init_flag,
            'LaneChange': self.lane_change_init_flag
        }

        # Wait for all models to initialize
        all_initialized = False
        while not all_initialized and (time.time() - start_wait) < max_wait_time:
            all_initialized = True
            status_msg = []

            for name, flag in init_flags.items():
                if flag.value == 0:
                    all_initialized = False
                    status_msg.append(f"{name}:waiting")
                elif flag.value == 1:
                    status_msg.append(f"{name}:✓")
                else:  # -1
                    status_msg.append(f"{name}:✗")

            if not all_initialized:
                print(f"[System] Initialization status: {', '.join(status_msg)}")
                time.sleep(0.5)

        # Check final status
        print("\n[System] Final initialization status:")
        failed_models = []
        for name, flag in init_flags.items():
            if flag.value == 1:
                print(f"  ✓ {name} process initialized successfully")
            elif flag.value == -1:
                print(f"  ✗ {name} process failed to initialize")
                failed_models.append(name)
            else:
                print(f"  ⏱ {name} process initialization timeout")
                failed_models.append(name)

        # Verify processes are alive
        if not self.face_process.is_alive():
            print("[System] ERROR: Face process died during initialization")
        if not self.phone_process.is_alive():
            print("[System] ERROR: Phone process died during initialization")
        if not self.traffic_process.is_alive():
            print("[System] ERROR: Traffic process died during initialization")
        if not self.traffic_congestion_process.is_alive():
            print("[System] ERROR: Traffic congestion process died during initialization")
        if not self.lane_change_process.is_alive():
            print("[System] ERROR: Lane change process died during initialization")

        if failed_models:
            print(f"\n[System] ⚠ Warning: {len(failed_models)} model(s) failed to initialize: {', '.join(failed_models)}")
            print("[System] System will continue with available models")
        else:
            print("\n[System] ✓ All components initialized successfully")

        # Wait for all processes to produce their first output before starting frame processing
        print("[System] Waiting for processes to produce first output...")
        self._wait_for_first_outputs(max_wait_time=10)
        
        print("[System] Starting frame processing...\n")

        # Setup processed video writer
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        os.makedirs('output/processed_videos', exist_ok=True)
        self.output_path = f"output/processed_videos/combined_processed_{timestamp}.mp4"

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        # Combined frame size (side by side): 480x270 + 480x270 = 960x270
        self.output_writer = cv2.VideoWriter(
            self.output_path, fourcc, self.fps, (960, 270)
        )

        if self.output_writer.isOpened():
            print(f"Processed video: {self.output_path}")

        print("Press 'q' to quit\n")
        return True

    def _wait_for_first_outputs(self, max_wait_time=10):
        """Wait for all detection processes to produce their first output"""
        start_wait = time.time()
        required_outputs = {
            'Face': (self.results.face_frame_idx, 'face'),
            'Phone': (self.results.phone_frame_idx, 'phone'),
            'Traffic': (self.results.traffic_signal_frame_idx, 'traffic_signal'),
            'Congestion': (self.results.traffic_congestion_frame_idx, 'traffic_congestion'),
            'LaneChange': (self.results.lane_change_frame_idx, 'lane_change')
        }
        
        # Send a test frame to each process to trigger first output
        test_driver_frame = cv2.imread('test_frame.jpg') if os.path.exists('test_frame.jpg') else None
        test_road_frame = cv2.imread('test_frame.jpg') if os.path.exists('test_frame.jpg') else None
        
        # If no test image, create a dummy frame
        if test_driver_frame is None:
            test_driver_frame = np.zeros((270, 480, 3), dtype=np.uint8)
        if test_road_frame is None:
            test_road_frame = np.zeros((270, 480, 3), dtype=np.uint8)
        
        test_timestamp = int(time.time() * 1000)
        
        # Send test frames to all processes
        try:
            self.face_queue.put_nowait((test_driver_frame.copy(), -1, test_timestamp))
            self.phone_queue.put_nowait((test_driver_frame.copy(), -1, test_timestamp))
            self.traffic_queue.put_nowait((test_road_frame.copy(), -1, test_timestamp))
            self.traffic_congestion_queue.put_nowait((test_road_frame.copy(), -1, test_timestamp))
            self.lane_change_queue.put_nowait((test_road_frame.copy(), -1, test_timestamp))
        except:
            pass  # Queues might be full, that's okay
        
        # Wait for all processes to produce output
        all_ready = False
        while not all_ready and (time.time() - start_wait) < max_wait_time:
            all_ready = True
            status_msg = []
            
            with self.results.lock:
                for name, (frame_idx_value, result_key) in required_outputs.items():
                    if frame_idx_value.value >= 0:
                        status_msg.append(f"{name}:✓")
                    else:
                        all_ready = False
                        status_msg.append(f"{name}:waiting")
            
            if not all_ready:
                print(f"[System] Waiting for first outputs: {', '.join(status_msg)}")
                time.sleep(0.2)
        
        # Check final status
        print("\n[System] First output status:")
        with self.results.lock:
            for name, (frame_idx_value, result_key) in required_outputs.items():
                if frame_idx_value.value >= 0:
                    print(f"  ✓ {name} process produced output (frame {frame_idx_value.value})")
                else:
                    print(f"  ⏱ {name} process did not produce output within timeout")
        
        if all_ready:
            print("[System] ✓ All processes ready to process frames")
        else:
            print("[System] ⚠ Some processes may not be ready, continuing anyway...")

    def process_frames(self, driver_frame, road_frame):
        """Send frames to detection processes"""
        timestamp_ms = int(time.time() * 1000)

        # Check if processes are alive
        if not self.face_process.is_alive():
            print(f"[Main] WARNING: Face process is not alive at frame {self.frame_idx}")
        if not self.phone_process.is_alive():
            print(f"[Main] WARNING: Phone process is not alive at frame {self.frame_idx}")
        if not self.traffic_process.is_alive():
            print(f"[Main] WARNING: Traffic process is not alive at frame {self.frame_idx}")
        if not self.traffic_congestion_process.is_alive():
            print(f"[Main] WARNING: Traffic congestion process is not alive at frame {self.frame_idx}")
        if not self.lane_change_process.is_alive():
            print(f"[Main] WARNING: Lane change process is not alive at frame {self.frame_idx}")

        # Send to face detection (driver) - wait if queue is full
        max_retries = 3
        for retry in range(max_retries):
            try:
                self.face_queue.put_nowait((driver_frame.copy(), self.frame_idx, timestamp_ms))
                break
            except:
                if retry < max_retries - 1:
                    time.sleep(0.01)  # Wait 10ms and retry
                elif self.frame_idx % 60 == 0:
                    print(f"[Main] Face queue full after {max_retries} retries, skipping frame {self.frame_idx}")

        # Send to phone detection (driver) - wait if queue is full
        for retry in range(max_retries):
            try:
                self.phone_queue.put_nowait((driver_frame.copy(), self.frame_idx, timestamp_ms))
                break
            except:
                if retry < max_retries - 1:
                    time.sleep(0.01)  # Wait 10ms and retry
                elif self.frame_idx % 60 == 0:
                    print(f"[Main] Phone queue full after {max_retries} retries, skipping frame {self.frame_idx}")

        # Send to traffic detection (road) - wait if queue is full
        for retry in range(max_retries):
            try:
                self.traffic_queue.put_nowait((road_frame.copy(), self.frame_idx, timestamp_ms))
                break
            except:
                if retry < max_retries - 1:
                    time.sleep(0.01)  # Wait 10ms and retry
                elif self.frame_idx % 60 == 0:
                    print(f"[Main] Traffic queue full after {max_retries} retries, skipping frame {self.frame_idx}")

        # Send to traffic congestion detection (road) - wait if queue is full
        for retry in range(max_retries):
            try:
                self.traffic_congestion_queue.put_nowait((road_frame.copy(), self.frame_idx, timestamp_ms))
                break
            except:
                if retry < max_retries - 1:
                    time.sleep(0.01)  # Wait 10ms and retry
                elif self.frame_idx % 60 == 0:
                    print(f"[Main] Traffic congestion queue full after {max_retries} retries, skipping frame {self.frame_idx}")

        # Send to lane change detection (road) - wait if queue is full
        for retry in range(max_retries):
            try:
                self.lane_change_queue.put_nowait((road_frame.copy(), self.frame_idx, timestamp_ms))
                break
            except:
                if retry < max_retries - 1:
                    time.sleep(0.01)  # Wait 10ms and retry
                elif self.frame_idx % 60 == 0:
                    print(f"[Main] Lane change queue full after {max_retries} retries, skipping frame {self.frame_idx}")

    def _get_car_speed(self, frame_idx=None):
        """
        Dummy function to return car speed.
        In production, this would interface with vehicle CAN bus or GPS/IMU sensors.

        Args:
            frame_idx: Current frame index (for potential frame-based variation)

        Returns:
            float: Current vehicle speed in km/h
        """
        # Dummy implementation: Return a simulated speed
        # In production, replace with actual speed sensor reading
        # For now, simulate varying speeds between 20-80 km/h
        base_speed = 45.0  # Base speed in km/h
        variation = random.uniform(-15.0, 15.0)  # ±15 km/h variation
        speed = max(20.0, min(80.0, base_speed + variation))

        # Store in history for smoothing
        self.speed_history.append(speed)
        if len(self.speed_history) > config.model.FCW_DISTANCE_SMOOTHING_FRAMES:
            self.speed_history.pop(0)

        return speed

    def _get_smoothed_speed(self):
        """
        Get smoothed speed from history to reduce noise.

        Returns:
            float: Smoothed speed in km/h
        """
        if not self.speed_history:
            return self._get_car_speed()
        return np.mean(self.speed_history)

    def _check_bbox_proximity(self, vehicle_bbox, detection_box, proximity_threshold_ratio=0.15):
        """
        Check if vehicle bbox is close to detection_box (for high-speed FCW).
        Proximity means the vehicle is approaching but hasn't fully overlapped yet.

        Args:
            vehicle_bbox: (x1, y1, x2, y2) - vehicle bounding box
            detection_box: (x1, y1, x2, y2) - lane change detection box
            proximity_threshold_ratio: Ratio of detection box size to use as proximity threshold

        Returns:
            tuple: (is_close, distance_ratio) - True if close, and distance ratio
        """
        if not vehicle_bbox or not detection_box:
            return False, 1.0

        vx1, vy1, vx2, vy2 = vehicle_bbox
        dx1, dy1, dx2, dy2 = detection_box

        # Calculate detection box dimensions
        box_width = dx2 - dx1
        box_height = dy2 - dy1
        box_center_x = (dx1 + dx2) / 2.0
        box_center_y = (dy1 + dy2) / 2.0

        # Calculate vehicle center
        vehicle_center_x = (vx1 + vx2) / 2.0
        vehicle_center_y = (vy1 + vy2) / 2.0

        # Calculate distance from vehicle center to detection box center
        distance_x = abs(vehicle_center_x - box_center_x)
        distance_y = abs(vehicle_center_y - box_center_y)

        # Normalize by detection box size
        normalized_distance_x = distance_x / box_width if box_width > 0 else 1.0
        normalized_distance_y = distance_y / box_height if box_height > 0 else 1.0

        # Use max distance (worst case)
        max_normalized_distance = max(normalized_distance_x, normalized_distance_y)

        # Check if vehicle is approaching (below threshold) and in front of detection box
        # For high speed, we want to detect when vehicle is approaching but not yet overlapping
        is_approaching = (vehicle_center_y < dy2)  # Vehicle is above (in front of) detection box
        is_close = max_normalized_distance <= proximity_threshold_ratio and is_approaching

        return is_close, max_normalized_distance

    def _check_bbox_complete_overlap(self, vehicle_bbox, detection_box):
        """
        Check if vehicle bbox completely overlaps detection_box.
        Complete overlap means the vehicle bbox fully covers the detection_box
        (all corners of detection_box are inside vehicle bbox).

        Args:
            vehicle_bbox: (x1, y1, x2, y2) - vehicle bounding box
            detection_box: (x1, y1, x2, y2) - lane change detection box

        Returns:
            bool: True if vehicle bbox completely overlaps (covers) detection_box
        """
        if not vehicle_bbox or not detection_box:
            return False

        vx1, vy1, vx2, vy2 = vehicle_bbox
        dx1, dy1, dx2, dy2 = detection_box

        # Complete overlap: vehicle bbox must contain all corners of detection_box
        # This means: vehicle left <= detection left, vehicle right >= detection right,
        #            vehicle top <= detection top, vehicle bottom >= detection bottom
        vehicle_contains_box = (
            vx1 <= dx1 and  # Vehicle left edge is left of or at detection left
            vx2 >= dx2 and  # Vehicle right edge is right of or at detection right
            vy1 <= dy1 and  # Vehicle top edge is above or at detection top
            vy2 >= dy2      # Vehicle bottom edge is below or at detection bottom
        )

        return vehicle_contains_box

    def _extract_detection_states(self):
        """Extract detection states from results - exact same as production systems"""

        # Wait for models to warm up (first few frames)
        if self.frame_idx < self.detection_wait_frames:
            time.sleep(self.detection_wait_time)

        # Wait for detection results with optimized retry logic (matching adas_production)
        results = None
        detection_start_time = time.time()
        max_wait_time = 0.08  # Maximum 80ms wait for all models to complete
        
        for attempt in range(8):  # 8 attempts x 10ms = 80ms max wait
            results = self.results.get_results(self.frame_idx)
            if results:
                detection_time = time.time() - detection_start_time
                if self.frame_idx % 30 == 0:  # Debug every 30 frames
                    print(f"[Detection] Frame {self.frame_idx}: All models completed in {detection_time*1000:.1f}ms")
                break
            
            # Debug: Show model status during wait (reduced frequency)
            if self.frame_idx % 60 == 0 and attempt % 2 == 0:  # Every 2nd attempt, every 60 frames
                print(f"[Detection] Frame {self.frame_idx}: Waiting for models... (attempt {attempt+1}/8)")
            
            time.sleep(0.06)  # Wait 60ms between attempts for more stable processing
        
        # If no results after max wait, log warning and continue
        if not results:
            detection_time = time.time() - detection_start_time
            if self.frame_idx % 30 == 0:  # Debug every 30 frames
                print(f"[Detection] WARNING: Frame {self.frame_idx}: Models not ready after {detection_time*1000:.1f}ms")
            
            # If detection is consistently slow, log warning
            if detection_time > 0.2:  # 200ms threshold
                print(f"[Detection] CRITICAL: Frame {self.frame_idx} took {detection_time:.1f}s - system may be overloaded")
            
            # Continue with None results - models will catch up
        
        # EXTENSIVE DEBUG: Print what results we're getting
        if self.frame_idx % 30 == 0 or (results and results.get('traffic_signal') is not None):
            result_keys = list(results.keys()) if results else []
            traffic_signal_val = results.get('traffic_signal') if results else None
            road_object_val = results.get('road_object') if results else None
            has_traffic = traffic_signal_val is not None
            has_road = road_object_val is not None
            print(f"[Main DEBUG Results] Frame {self.frame_idx}: result_keys={result_keys}, "
                  f"traffic_signal={type(traffic_signal_val).__name__ if traffic_signal_val else 'None'}, "
                  f"road_object={type(road_object_val).__name__ if road_object_val else 'None'}")
            if has_traffic and isinstance(traffic_signal_val, dict):
                print(f"[Main DEBUG Results] Frame {self.frame_idx}: traffic_data keys={list(traffic_signal_val.keys())}, "
                      f"violation={traffic_signal_val.get('violation_status', 'N/A')}, "
                      f"red_light={traffic_signal_val.get('red_light_detected', False)}, "
                      f"lights_count={len(traffic_signal_val.get('traffic_lights', []))}")

        states = {
            # DMS states
            'drowsy': False,
            'yawning': False,
            'inattentive': False,
            'mobile': False,

            # Traffic signal states
            'traffic_violation': False,
            'red_light': False,
            'stop_sign_rollover': False,

            # Traffic congestion states (NEW - replacing collision states)
            'light_traffic': False,
            'moderate_congestion': False,
            'heavy_congestion': False,

            # Lane change states (NEW)
            'illegal_lane_change': False,

            # FCW (Forward Collision Warning) state (NEW)
            'fcw': False
        }

        if not results:
            return states

        # Face detection states (DMS)
        if results.get('face'):
            face_data = results['face']
            states['drowsy'] = face_data.get('drowsy', False)
            states['yawning'] = face_data.get('yawning', False)
            states['inattentive'] = face_data.get('inattentive', False)

            # Debug logging
            if states['drowsy']:
                print(f"[Main] ✓ DROWSY DETECTED: Frame {self.frame_idx}")
            if states['yawning']:
                print(f"[Main] ✓ YAWNING DETECTED: Frame {self.frame_idx}")
            if states['inattentive']:
                print(f"[Main] ✓ INATTENTIVE DETECTED: Frame {self.frame_idx}")

        # Phone detection states (DMS) - EXTENSIVE DEBUG
        if results.get('phone'):
            phone_data = results['phone']
            mobile_detected = phone_data.get('mobile', False)
            confidence = phone_data.get('confidence', 0.0)
            bbox = phone_data.get('bbox')
            
            # EXTENSIVE DEBUG: Print phone detection data
            if mobile_detected:
                print(f"[Main DEBUG Phone] Frame {self.frame_idx}: "
                      f"mobile={mobile_detected}, conf={confidence:.3f}, bbox={bbox}")
                states['mobile'] = True
                print(f"[Main] ✓✓✓ MOBILE PHONE DETECTED: Frame {self.frame_idx}, conf={confidence:.3f}")
            elif self.frame_idx % 60 == 0:
                print(f"[Main DEBUG Phone] Frame {self.frame_idx}: mobile=False, conf={confidence:.3f}")

        # Traffic signal states (ADAS) - EXTENSIVE DEBUG
        if results.get('traffic_signal'):
            traffic_data = results['traffic_signal']
            violation = traffic_data.get('violation_status', 'SAFE')
            red_light_detected = traffic_data.get('red_light_detected', False)
            stop_sign_rollover = traffic_data.get('stop_sign_rollover', False)
            closest_distance = traffic_data.get('closest_distance', 'FAR')
            traffic_lights = traffic_data.get('traffic_lights', [])
            
            # EXTENSIVE DEBUG: Print all traffic signal data when detected
            if traffic_lights or red_light_detected or violation != 'SAFE':
                closest_tl = traffic_lights[0] if traffic_lights else None
                tl_color = closest_tl.get('color', 'None') if closest_tl else 'None'
                tl_conf = closest_tl.get('confidence', 0.0) if closest_tl else 0.0
                print(f"[Main DEBUG Traffic] Frame {self.frame_idx}: "
                      f"violation_status={violation}, red_light_detected={red_light_detected}, "
                      f"distance={closest_distance}, lights_count={len(traffic_lights)}, "
                      f"color={tl_color}, conf={tl_conf:.2f}")
            
            # Debug: Print traffic signal detection results periodically even when SAFE
            if self.frame_idx % 60 == 0 and violation == 'SAFE' and not red_light_detected:
                print(f"[Main DEBUG Traffic] Frame {self.frame_idx}: status=SAFE, red_light=False, lights={len(traffic_lights)}")

            # Check for red light violation - use both violation_status and red_light_detected flag
            if violation == 'RED_LIGHT_DETECTED' or red_light_detected:
                states['red_light'] = True
                print(f"[Main] ✓✓✓ RED LIGHT DETECTED: Frame {self.frame_idx}, status={violation}, red_light_detected={red_light_detected}, distance={closest_distance}")
            elif violation in ['APPROACHING', 'VERY_CLOSE']:
                # Also check if red_light_detected is True even if status is APPROACHING
                if red_light_detected:
                    states['red_light'] = True
                    print(f"[Main] ✓✓✓ RED LIGHT DETECTED (APPROACHING): Frame {self.frame_idx}, status={violation}, distance={closest_distance}")
                else:
                    states['traffic_violation'] = True
                    print(f"[Main] ✓ TRAFFIC VIOLATION: Frame {self.frame_idx}, status={violation}")

            # Check for stop sign rollover
            if stop_sign_rollover:
                states['stop_sign_rollover'] = True
                print(f"[Main] 🛑 STOP SIGN ROLLOVER DETECTED: Frame {self.frame_idx}")

        # Traffic congestion states (NEW - replacing collision detection)
        if results.get('traffic_congestion'):
            congestion_data = results['traffic_congestion']
            current_state = congestion_data.get('confirmed_state', 'FREE_FLOW')
            state_changed = congestion_data.get('state_changed', False)
            metrics = congestion_data.get('metrics', {})

            # Map state to detection flags
            states['light_traffic'] = (current_state == 'LIGHT_TRAFFIC')
            states['moderate_congestion'] = (current_state == 'MODERATE_CONGESTION')
            states['heavy_congestion'] = (current_state == 'HEAVY_CONGESTION')

            # Debug logging - state changes are most important
            if state_changed:
                event = congestion_data.get('event', {})
                print(f"[Main] 🚦 TRAFFIC STATE CHANGED: {event.get('old_state', '?')} → {event.get('new_state', '?')} "
                      f"at Frame {self.frame_idx} (confidence: {congestion_data.get('confidence', 0.0):.2f})")

            # Periodic status logging
            if self.frame_idx % 60 == 0:  # Every 2 seconds at 30fps
                num_vehicles = metrics.get('num_vehicles', 0)
                density = metrics.get('density', 0.0)
                avg_residence = metrics.get('avg_residence', 0.0)
                print(f"[Main DEBUG Congestion] Frame {self.frame_idx}: state={current_state}, "
                      f"vehicles={num_vehicles}, density={density:.1f}, avg_residence={avg_residence:.1f}s")

            # Individual state detection logging
            if states['light_traffic']:
                print(f"[Main] ✓ LIGHT TRAFFIC: Frame {self.frame_idx}")
            if states['moderate_congestion']:
                print(f"[Main] ✓✓ MODERATE CONGESTION: Frame {self.frame_idx}")
            if states['heavy_congestion']:
                print(f"[Main] ✓✓✓ HEAVY CONGESTION: Frame {self.frame_idx}")

        # Lane change states (NEW)
        if results.get('lane_change'):
            lane_data = results['lane_change']
            state = lane_data.get('state', 'SAME_LANE')
            lane_change_detected = lane_data.get('lane_change', False)
            is_safe = lane_data.get('is_safe', True)

            # Check for illegal lane change
            if lane_change_detected and not is_safe:
                states['illegal_lane_change'] = True
                violation_type = lane_data.get('violation_type', 'UNKNOWN')
                print(f"[Main] 🚨 ILLEGAL LANE CHANGE DETECTED: Frame {self.frame_idx}, "
                      f"state={state}, violation={violation_type}")

            # Periodic status logging
            if self.frame_idx % 60 == 0:
                print(f"[Main DEBUG LaneChange] Frame {self.frame_idx}: state={state}, "
                      f"lane_change={lane_change_detected}, is_safe={is_safe}")

        # FCW (Forward Collision Warning) detection (NEW)
        # Speed-based detection: High speed = proximity check, Low speed = complete overlap check
        if results.get('lane_change') and results.get('traffic_congestion'):
            lane_data = results['lane_change']
            congestion_data = results['traffic_congestion']

            detection_box = lane_data.get('detection_box')
            vehicles = congestion_data.get('vehicles', [])

            if detection_box and vehicles:
                # Get current vehicle speed (dummy function - replace with real sensor in production)
                current_speed = self._get_smoothed_speed()
                is_high_speed = current_speed >= config.model.FCW_HIGH_SPEED_THRESHOLD
                is_low_speed = current_speed <= config.model.FCW_LOW_SPEED_THRESHOLD

                # Check each vehicle for FCW condition based on speed
                fcw_detected = False
                fcw_vehicle = None
                fcw_reason = None

                for vehicle in vehicles:
                    vehicle_bbox = vehicle.get('bbox')
                    vehicle_confidence = vehicle.get('confidence', 0.0)
                    vehicle_id = vehicle.get('id', 'Unknown')

                    # Skip low confidence detections
                    if not vehicle_bbox or vehicle_confidence < config.model.FCW_MIN_CONFIDENCE:
                        continue

                    # Speed-based FCW detection logic
                    if is_high_speed:
                        # HIGH SPEED: Check if vehicle is approaching (close to) detection box
                        is_close, distance_ratio = self._check_bbox_proximity(
                            vehicle_bbox,
                            detection_box,
                            config.model.FCW_HIGH_SPEED_PROXIMITY_THRESHOLD
                        )

                        if is_close:
                            fcw_detected = True
                            fcw_vehicle = vehicle
                            fcw_reason = f"High speed proximity (speed={current_speed:.1f}km/h, distance_ratio={distance_ratio:.3f})"
                            break

                    elif is_low_speed:
                        # LOW SPEED: Check if vehicle bbox completely overlaps detection box
                        if self._check_bbox_complete_overlap(vehicle_bbox, detection_box):
                            fcw_detected = True
                            fcw_vehicle = vehicle
                            fcw_reason = f"Low speed complete overlap (speed={current_speed:.1f}km/h)"
                            break

                    else:
                        # MEDIUM SPEED: Use both conditions with preference for complete overlap
                        # First check complete overlap (more strict)
                        if self._check_bbox_complete_overlap(vehicle_bbox, detection_box):
                            fcw_detected = True
                            fcw_vehicle = vehicle
                            fcw_reason = f"Medium speed complete overlap (speed={current_speed:.1f}km/h)"
                            break
                        # Fallback to proximity check
                        is_close, distance_ratio = self._check_bbox_proximity(
                            vehicle_bbox,
                            detection_box,
                            config.model.FCW_HIGH_SPEED_PROXIMITY_THRESHOLD * 1.5  # Slightly more lenient for medium speed
                        )
                        if is_close:
                            fcw_detected = True
                            fcw_vehicle = vehicle
                            fcw_reason = f"Medium speed proximity (speed={current_speed:.1f}km/h, distance_ratio={distance_ratio:.3f})"
                            break

                if fcw_detected:
                    states['fcw'] = True
                    vehicle_id = fcw_vehicle.get('id', 'Unknown')
                    vehicle_class = fcw_vehicle.get('class_name', 'vehicle')
                    confidence = fcw_vehicle.get('confidence', 0.0)
                    print(f"[Main] ⚠ FCW DETECTED: Frame {self.frame_idx}, "
                          f"Vehicle: {vehicle_class} #{vehicle_id}, conf={confidence:.2f}, "
                          f"Speed: {current_speed:.1f}km/h, Reason: {fcw_reason}")

                # Periodic status logging (production-friendly: reduced frequency)
                if self.frame_idx % 90 == 0:  # Every 3 seconds at 30fps
                    print(f"[Main DEBUG FCW] Frame {self.frame_idx}: speed={current_speed:.1f}km/h, "
                          f"fcw_detected={fcw_detected}, detection_box={detection_box}, "
                          f"vehicles_count={len(vehicles)}, high_speed={is_high_speed}, low_speed={is_low_speed}")
                    if vehicles and not fcw_detected:
                        # Log sample vehicle info for debugging
                        sample_vehicles = vehicles[:2]
                        for v in sample_vehicles:
                            v_bbox = v.get('bbox')
                            if v_bbox:
                                is_close, dist_ratio = self._check_bbox_proximity(v_bbox, detection_box)
                                has_overlap = self._check_bbox_complete_overlap(v_bbox, detection_box)
                                print(f"[Main DEBUG FCW]   Vehicle #{v.get('id')}: bbox={v_bbox}, "
                                      f"close={is_close}, overlap={has_overlap}, conf={v.get('confidence', 0):.2f}")
            elif self.frame_idx % 90 == 0:
                # Log why FCW check is skipped (reduced frequency)
                missing = []
                if not results.get('lane_change'):
                    missing.append('lane_change')
                if not results.get('traffic_congestion'):
                    missing.append('traffic_congestion')
                if not detection_box:
                    missing.append('detection_box')
                if not vehicles:
                    missing.append('vehicles')
                print(f"[Main DEBUG FCW] Frame {self.frame_idx}: FCW check skipped - missing: {missing}")

        return states

    def _update_incidents(self, detection_states):
        """Update incident tracking - exact same logic as production systems"""

        # Debug: Print active states periodically
        if self.frame_idx % 60 == 0:  # Every 2 seconds
            active_states = [k for k, v in detection_states.items() if v]
            if active_states:
                print(f"[IncidentTracker] Frame {self.frame_idx}: Active states: {active_states}")

        # Update each tracker
        for key, tracker in self.trackers.items():
            is_active = detection_states.get(key, False)

            if is_active:
                if not tracker.active:
                    # First detection
                    tracker.active = True
                    tracker.detection_start_time = datetime.now()
                    tracker.incident_id = tracker.generate_id()
                    tracker.frame_start = self.frame_idx
                    print(f"[{tracker.name}] Detection started")

                elif tracker.active and not tracker.recording:
                    # Check if min duration exceeded
                    duration = tracker.get_duration()

                    if duration >= tracker.min_duration:
                        # Start recording
                        tracker.recording = True
                        tracker.recording_start_time = tracker.detection_start_time
                        print(f"[{tracker.name}] 🎥 Recording started ({duration:.1f}s)")

                elif tracker.recording:
                    # Check for alert
                    duration = tracker.get_duration()

                    if duration >= tracker.alert_threshold and not tracker.alert_triggered:
                        tracker.alert_triggered = True
                        severity = self.severity_calc.calculate_severity(duration)
                        self.stats['alerts'] += 1
                        print(f"[{tracker.name}] 🚨 ALERT at {duration:.1f}s - {severity}")

            else:  # Not active
                if tracker.active and not tracker.recording:
                    # Too short, discard
                    print(f"[{tracker.name}] Incident too short, discarding")
                    tracker.reset()

                elif tracker.recording:
                    # Incident ended
                    end_time = datetime.now()
                    duration = (end_time - tracker.recording_start_time).total_seconds()

                    # Store for finalization
                    self.post_buffer_incidents[tracker.incident_id] = {
                        'tracker_name': tracker.name,
                        'start_time': tracker.recording_start_time,
                        'end_time': end_time,
                        'duration': duration,
                        'was_alerted': tracker.alert_triggered,
                        'frame_start': tracker.frame_start,
                        'frame_end': self.frame_idx
                    }

                    print(f"[{tracker.name}] Incident ended ({duration:.1f}s), will finalize")

                    # Log immediately (no video clipper, so log directly)
                    self._finalize_incident(tracker.incident_id)

                    # Reset tracker
                    tracker.reset()

    def _finalize_incident(self, incident_id):
        """Finalize incident and log to appropriate CSV"""
        if incident_id not in self.post_buffer_incidents:
            return

        incident_data = self.post_buffer_incidents[incident_id]

        # Calculate severity
        severity = self.severity_calc.calculate_severity(incident_data['duration'])

        # Determine stream and logger
        dms_incidents = ['Drowsy', 'Yawning', 'Inattentive', 'Mobile_Phone']
        traffic_signal_incidents = ['Traffic_Violation', 'Red_Light_Violation', 'Stop_Sign_Rollover']
        congestion_incidents = ['Light_Traffic', 'Moderate_Congestion', 'Heavy_Congestion']

        is_dms = incident_data['tracker_name'] in dms_incidents
        is_traffic_signal = incident_data['tracker_name'] in traffic_signal_incidents
        is_congestion = incident_data['tracker_name'] in congestion_incidents
        
        # Stop sign rollover is a road incident (ADAS)
        stream = 'Driver' if is_dms else 'Road'
        logger = self.dms_logger if is_dms else self.adas_logger

        # Log to appropriate CSV
        record = IncidentRecord(
            timestamp=datetime.now(),
            from_time=incident_data['start_time'],
            to_time=incident_data['end_time'],
            duration=incident_data['duration'],
            incident_type=incident_data['tracker_name'],
            severity=severity,
            stream=stream,
            frame_start=incident_data['frame_start'],
            frame_end=incident_data['frame_end']
        )

        logger.log_incident(record)

        # Update statistics
        self.stats['total_incidents'] += 1
        if is_dms:
            self.stats['driver_incidents'] += 1
        else:
            self.stats['road_incidents'] += 1

        print(f"[IncidentManager] ✓ Finalized: {incident_data['tracker_name']} "
              f"({incident_data['duration']:.1f}s) - {severity}")

        # Remove from tracking
        del self.post_buffer_incidents[incident_id]

    def _draw_ui_overlay(self, driver_frame, road_frame, results):
        """Draw UI overlays on both frames"""
        if not config.ui.SHOW_STATUS_OVERLAY:
            return driver_frame, road_frame

        # Draw on driver frame
        h, w = driver_frame.shape[:2]
        overlay = driver_frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 100), (50, 50, 50), -1)
        cv2.addWeighted(overlay, 0.4, driver_frame, 0.6, 0, driver_frame)

        y = 25
        cv2.putText(driver_frame, f"Frame: {self.frame_idx}",
                   (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        y += 25
        cv2.putText(driver_frame, f"Driver Events: {self.stats['driver_incidents']}",
                   (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        y += 25
        active_driver = sum(1 for k, t in self.trackers.items()
                           if t.recording and k in ['drowsy', 'yawning', 'inattentive', 'mobile'])
        color = (0, 255, 0) if active_driver > 0 else (200, 200, 200)
        cv2.putText(driver_frame, f"Recording: {active_driver}",
                   (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # Draw on road frame
        h, w = road_frame.shape[:2]
        overlay = road_frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 100), (50, 50, 50), -1)
        cv2.addWeighted(overlay, 0.4, road_frame, 0.6, 0, road_frame)

        y = 25
        cv2.putText(road_frame, f"FPS: {self.frame_idx / (time.time() - self.start_time):.1f}" if self.start_time else "FPS: 0.0",
                   (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        y += 25
        cv2.putText(road_frame, f"Road Events: {self.stats['road_incidents']}",
                   (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        y += 25
        active_road = sum(1 for k, t in self.trackers.items()
                         if t.recording and k in ['traffic_violation', 'red_light'])
        color = (0, 0, 255) if active_road > 0 else (200, 200, 200)
        cv2.putText(road_frame, f"Recording: {active_road}",
                   (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # Draw detection boxes if enabled
        if config.ui.SHOW_DETECTION_BOXES and results:
            self._draw_face_landmarks(driver_frame, results)
            self._draw_phone_detection(driver_frame, results)
            self._draw_detection_boxes(road_frame, results)

        return driver_frame, road_frame

    def _draw_face_landmarks(self, frame, results):
        """Draw face landmarks on driver frame"""
        # Debug: Check what we're getting
        if self.frame_idx % 60 == 0:
            has_results = results is not None
            has_face_key = results.get('face') is not None if results else False
            face_data_type = type(results.get('face')).__name__ if (results and results.get('face')) else 'None'
            print(f"[VISUAL Face] Frame {self.frame_idx}: results={has_results}, face_key={has_face_key}, face_type={face_data_type}")
            if results and results.get('face'):
                face_data = results['face']
                print(f"[VISUAL Face] Frame {self.frame_idx}: face_data keys={list(face_data.keys()) if isinstance(face_data, dict) else 'not_dict'}")
        
        if not results or not results.get('face'):
            # Draw "No Face Detected" message if face data is not available
            h, w = frame.shape[:2]
            cv2.putText(frame, "Face: Not Detected", (10, h - 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (128, 128, 128), 1)
            cv2.putText(frame, "Status: Waiting...", (10, h - 35),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (128, 128, 128), 1)
            cv2.putText(frame, "Head: Waiting...", (10, h - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (128, 128, 128), 1)
            return

        face_data = results['face']
        landmarks = face_data.get('landmarks')

        # Draw landmarks if available
        if landmarks:
            # Draw eye landmarks
            if landmarks.get('left_eye'):
                for point in landmarks['left_eye']:
                    cv2.circle(frame, point, 1, (0, 255, 0), -1)

            if landmarks.get('right_eye'):
                for point in landmarks['right_eye']:
                    cv2.circle(frame, point, 1, (0, 255, 0), -1)

            # Draw mouth landmarks
            if landmarks.get('mouth'):
                for point in landmarks['mouth']:
                    cv2.circle(frame, point, 2, (0, 255, 255), -1)

            # Draw nose
            if landmarks.get('nose'):
                cv2.circle(frame, landmarks['nose'], 3, (255, 0, 0), -1)

            # Draw eye centers
            if landmarks.get('left_eye_center'):
                cv2.circle(frame, landmarks['left_eye_center'], 2, (255, 255, 0), -1)
            if landmarks.get('right_eye_center'):
                cv2.circle(frame, landmarks['right_eye_center'], 2, (255, 255, 0), -1)

        # Draw status text (always draw, even if landmarks are not available)
        status = face_data.get('status', 'Unknown')
        yawn_status = face_data.get('yawn_status', 'Unknown')
        head_status = face_data.get('head_status', 'Unknown')

        # Choose color based on status
        if face_data.get('drowsy'):
            status_color = (0, 0, 255)  # Red for drowsy
        elif face_data.get('yawning'):
            status_color = (0, 165, 255)  # Orange for yawning
        elif face_data.get('inattentive'):
            status_color = (0, 255, 255)  # Yellow for inattentive
        else:
            status_color = (0, 255, 0)  # Green for normal

        # Draw status at bottom of frame
        h, w = frame.shape[:2]
        cv2.putText(frame, f"Eyes: {status}", (10, h - 50),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, status_color, 1)
        cv2.putText(frame, f"Mouth: {yawn_status}", (10, h - 35),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, status_color, 1)
        cv2.putText(frame, f"Head: {head_status}", (10, h - 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, status_color, 1)

    def _draw_phone_detection(self, frame, results):
        """Draw phone detection boxes on driver frame"""
        if not results.get('phone'):
            return
        
        phone_data = results['phone']
        if not phone_data.get('mobile', False):
            return
        
        bbox = phone_data.get('bbox')
        confidence = phone_data.get('confidence', 0.0)
        track_id = phone_data.get('track_id')
        
        if not bbox:
            return
        
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        
        # Ensure coordinates are within frame bounds
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        x1 = max(0, min(x1, w - 1))
        y1 = max(0, min(y1, h - 1))
        x2 = max(0, min(x2, w - 1))
        y2 = max(0, min(y2, h - 1))
        
        # Draw bounding box (green for phone)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        # Draw label
        label = f"Phone: {confidence:.2f}"
        if track_id is not None:
            label += f" ID:{track_id}"
        
        # Get text size for background
        (text_width, text_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
        )
        
        # Draw background rectangle for text
        cv2.rectangle(
            frame,
            (x1, y1 - text_height - baseline - 5),
            (x1 + text_width, y1),
            (0, 255, 0),
            -1
        )
        
        # Draw text
        cv2.putText(
            frame,
            label,
            (x1, y1 - baseline - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            1
        )

    def _draw_detection_boxes(self, frame, results):
        """Draw detection boxes on road frame"""
        # Get frame dimensions for coordinate validation
        h, w = frame.shape[:2]
        
        # Debug: Check what we have
        if not results:
            return
        
        # Draw traffic lights and stop signs
        if results.get('traffic_signal'):
            traffic_data = results['traffic_signal']

            # Draw traffic lights
            for tl in traffic_data.get('traffic_lights', []):
                x1, y1, x2, y2 = tl['bbox']
                
                # Ensure coordinates are integers and within frame bounds
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                x1 = max(0, min(x1, w - 1))
                y1 = max(0, min(y1, h - 1))
                x2 = max(0, min(x2, w - 1))
                y2 = max(0, min(y2, h - 1))
                
                color_name = tl['color']
                conf = tl['confidence']

                # Choose box color
                if color_name == "Red":
                    box_color = (0, 0, 255)
                elif color_name == "Yellow":
                    box_color = (0, 255, 255)
                elif color_name == "Green":
                    box_color = (0, 255, 0)
                else:
                    box_color = (255, 255, 255)

                cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
                label = f"{color_name} {conf:.2f}"
                cv2.putText(frame, label, (x1, y1 - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, box_color, 1)

            # Draw stop signs
            for stop in traffic_data.get('stop_signs', []):
                x1, y1, x2, y2 = stop['bbox']
                
                # Ensure coordinates are integers and within frame bounds
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                x1 = max(0, min(x1, w - 1))
                y1 = max(0, min(y1, h - 1))
                x2 = max(0, min(x2, w - 1))
                y2 = max(0, min(y2, h - 1))
                
                conf = stop['confidence']

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                label = f"STOP {conf:.2f}"
                cv2.putText(frame, label, (x1, y1 - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)

        # Draw traffic congestion visualization (NEW - replacing road object collision detection)
        congestion_data = results.get('traffic_congestion')
        if congestion_data:
            h, w = frame.shape[:2]

            # Draw ROI rectangle
            roi_bounds = congestion_data.get('roi_bounds')
            if roi_bounds:
                rx1, ry1, rx2, ry2 = roi_bounds
                cv2.rectangle(frame, (int(rx1), int(ry1)), (int(rx2), int(ry2)), (255, 255, 0), 2)
                cv2.putText(frame, "ROI", (int(rx1) + 5, int(ry1) + 15),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)

            # Get traffic state
            current_state = congestion_data.get('confirmed_state', 'FREE_FLOW')
            metrics = congestion_data.get('metrics', {})
            num_vehicles = metrics.get('num_vehicles', 0)
            density = metrics.get('density', 0.0)
            avg_residence = metrics.get('avg_residence', 0.0)

            # Determine status color and text based on state
            if current_state == 'HEAVY_CONGESTION':
                status_color = (0, 0, 255)  # Red
                status_text = "HEAVY CONGESTION"
            elif current_state == 'MODERATE_CONGESTION':
                status_color = (0, 165, 255)  # Orange
                status_text = "MODERATE CONGESTION"
            elif current_state == 'LIGHT_TRAFFIC':
                status_color = (0, 255, 255)  # Yellow
                status_text = "LIGHT TRAFFIC"
            else:  # FREE_FLOW
                status_color = (0, 255, 0)  # Green
                status_text = "FREE FLOW"

            # Draw vehicles from congestion detection
            vehicles = congestion_data.get('vehicles', [])
            for vehicle in vehicles:
                x1, y1, x2, y2 = vehicle['bbox']

                # Ensure coordinates are integers and within frame bounds
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                x1 = max(0, min(x1, w - 1))
                y1 = max(0, min(y1, h - 1))
                x2 = max(0, min(x2, w - 1))
                y2 = max(0, min(y2, h - 1))

                class_name = vehicle.get('class_name', 'vehicle')
                conf = vehicle.get('confidence', 0.0)
                track_id = vehicle.get('id', 0)

                # Draw bounding box with state color
                cv2.rectangle(frame, (x1, y1), (x2, y2), status_color, 2)

                # Draw label
                label = f"{class_name} #{track_id} {conf:.2f}"
                cv2.putText(frame, label, (x1, y1 - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, status_color, 1)

            # Draw traffic state status at bottom-left
            cv2.putText(frame, status_text, (10, h - 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)

            # Draw metrics
            metrics_text = f"Vehicles: {num_vehicles} | Density: {density:.1f} | Avg Res: {avg_residence:.1f}s"
            cv2.putText(frame, metrics_text, (10, h - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        # Draw lane change visualization (NEW)
        lane_change_data = results.get('lane_change')
        if lane_change_data:
            h, w = frame.shape[:2]

            # Get lane change status
            state = lane_change_data.get('state', 'SAME_LANE')
            lane_change = lane_change_data.get('lane_change', False)
            is_safe = lane_change_data.get('is_safe', True)
            violation_type = lane_change_data.get('violation_type', 'NONE')

            # Determine status color and text based on state
            if lane_change and not is_safe:
                status_color = (0, 0, 255)  # Red for illegal
                status_text = f"ILLEGAL LANE CHANGE: {violation_type}"
            elif lane_change and is_safe:
                status_color = (0, 255, 0)  # Green for legal
                status_text = "LEGAL LANE CHANGE"
            else:
                status_color = (255, 255, 255)  # White for same lane
                status_text = "SAME LANE"

            # Draw lane change status at top-right
            text_size = cv2.getTextSize(status_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
            text_x = w - text_size[0] - 10
            cv2.putText(frame, status_text, (text_x, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, status_color, 2)

            # Draw detected lane lines if available
            lanes = lane_change_data.get('lanes', [])
            if lanes:
                for lane in lanes:
                    if 'points' in lane and len(lane['points']) > 0:
                        points = lane['points']
                        # Draw lane line
                        lane_color = (255, 0, 255)  # Magenta for lane lines
                        for j in range(len(points) - 1):
                            pt1 = (int(points[j][0]), int(points[j][1]))
                            pt2 = (int(points[j+1][0]), int(points[j+1][1]))
                            cv2.line(frame, pt1, pt2, lane_color, 2)

            # Draw detection box if available
            detection_box = lane_change_data.get('detection_box')
            if detection_box:
                x1, y1, x2, y2 = detection_box
                box_color = (0, 0, 255) if (lane_change and not is_safe) else (0, 255, 0)
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), box_color, 2)
                cv2.putText(frame, "Lane Detection", (int(x1) + 5, int(y1) + 15),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, box_color, 1)

        # Draw FCW (Forward Collision Warning) visualization (NEW)
        # Check if FCW is currently active from detection states
        if self.trackers['fcw'].active:
            h, w = frame.shape[:2]

            # Draw large warning banner at top center
            warning_text = "⚠ FORWARD COLLISION WARNING ⚠"
            text_size = cv2.getTextSize(warning_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 3)[0]
            text_x = (w - text_size[0]) // 2

            # Draw semi-transparent red background for warning
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, 60), (0, 0, 200), -1)
            cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

            # Draw warning text
            cv2.putText(frame, warning_text, (text_x, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 3)

            # Draw speed indicator if available
            if hasattr(self, 'speed_history') and self.speed_history:
                current_speed = self.speed_history[-1]
                speed_text = f"Speed: {current_speed:.0f} km/h"
                cv2.putText(frame, speed_text, (10, h - 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    def run(self):
        """Main processing loop"""
        print("Processing...")
        self.start_time = time.time()

        while True:
            frame_start_time = time.time()  # Track frame processing time
            
            ret1, driver_frame = self.driver_cap.read()
            ret2, road_frame = self.road_cap.read()

            if not ret1 or not ret2:
                print("\nEnd of video(s)")
                break

            # Resize to match adas_production frame size for better detection
            # Using 480x270 (same as adas_production) instead of 360x180
            driver_frame = cv2.resize(driver_frame, (480, 270))
            road_frame = cv2.resize(road_frame, (480, 270))

            # Process frames
            self.process_frames(driver_frame, road_frame)

            # Extract detection states and update incidents
            detection_states = self._extract_detection_states()
            self._update_incidents(detection_states)

            # Get latest results for visualization - use get_latest_results() for real-time display
            # This gets the absolute latest available results without frame_idx check
            results = self.results.get_latest_results()
            
            # Check how far behind the results are and log if significant
            if self.frame_idx % 60 == 0:
                with self.results.lock:
                    face_frame_idx = self.results.face_frame_idx.value
                    congestion_frame_idx = self.results.traffic_congestion_frame_idx.value
                    traffic_frame_idx = self.results.traffic_signal_frame_idx.value
                    face_delay = self.frame_idx - face_frame_idx if face_frame_idx >= 0 else 999
                    congestion_delay = self.frame_idx - congestion_frame_idx if congestion_frame_idx >= 0 else 999
                    traffic_delay = self.frame_idx - traffic_frame_idx if traffic_frame_idx >= 0 else 999

                    if face_delay > 5 or congestion_delay > 5 or traffic_delay > 5:
                        print(f"[VISUAL] Frame {self.frame_idx}: Results delay - face:{face_delay}f, congestion:{congestion_delay}f, traffic:{traffic_delay}f")

                    # Debug: Print results status periodically
                    if results:
                        has_face = results.get('face') is not None
                        has_congestion = results.get('traffic_congestion') is not None
                        has_traffic = results.get('traffic_signal') is not None
                        if has_face:
                            face_status = results['face'].get('status', 'N/A')
                            drowsy = results['face'].get('drowsy', False)
                            print(f"[DEBUG Frame {self.frame_idx}] face: status={face_status}, drowsy={drowsy}, delay={face_delay}f")
                        if has_congestion:
                            current_state = results['traffic_congestion'].get('confirmed_state', 'N/A')
                            num_vehicles = results['traffic_congestion'].get('metrics', {}).get('num_vehicles', 0)
                            print(f"[DEBUG Frame {self.frame_idx}] traffic_congestion: state={current_state}, vehicles={num_vehicles}, "
                                  f"traffic_signal: {has_traffic}, delay: congestion={congestion_delay}f, traffic={traffic_delay}f")

            # Draw UI overlays if enabled - use latest results for real-time display
            if config.ui.ENABLE_VISUALIZATION:
                driver_frame, road_frame = self._draw_ui_overlay(driver_frame, road_frame, results)

            # Create combined frame (side by side)
            combined_frame = cv2.hconcat([driver_frame, road_frame])

            # Write to processed video
            if self.output_writer:
                self.output_writer.write(combined_frame)

            # Display if visualization enabled
            if config.ui.ENABLE_VISUALIZATION:
                cv2.imshow("Combined DMS+ADAS", combined_frame)

            if self.frame_idx % 100 == 0:
                elapsed = time.time() - self.start_time
                fps = self.frame_idx / elapsed if elapsed > 0 else 0
                print(f"Frame {self.frame_idx} | FPS: {fps:.1f}")

            self.frame_idx += 1

            # Ensure minimum wait time for all models to complete processing (matching adas_production)
            frame_processing_time = time.time() - frame_start_time
            min_wait_time = 0.033  # 33ms minimum wait (30fps target) - reduced to allow faster processing
            
            if frame_processing_time < min_wait_time:
                remaining_wait = min_wait_time - frame_processing_time
                time.sleep(remaining_wait)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("\nStopped by user")
                break

        elapsed = time.time() - self.start_time
        avg_fps = self.frame_idx / elapsed if elapsed > 0 else 0
        print(f"\nTotal frames: {self.frame_idx} | Avg FPS: {avg_fps:.2f}")

    def cleanup(self):
        """Release resources"""
        print("\nShutting down...")

        # Finalize any ongoing incidents
        for tracker in self.trackers.values():
            if tracker.recording:
                print(f"[System] Finalizing ongoing: {tracker.name}")

                end_time = datetime.now()
                duration = (end_time - tracker.recording_start_time).total_seconds()

                self.post_buffer_incidents[tracker.incident_id] = {
                    'tracker_name': tracker.name,
                    'start_time': tracker.recording_start_time,
                    'end_time': end_time,
                    'duration': duration,
                    'was_alerted': tracker.alert_triggered,
                    'frame_start': tracker.frame_start,
                    'frame_end': self.frame_idx
                }

                self._finalize_incident(tracker.incident_id)

        self.stop_event.set()

        try:
            self.face_queue.put(None, timeout=0.1)
            self.phone_queue.put(None, timeout=0.1)
            self.traffic_queue.put(None, timeout=0.1)
            self.traffic_congestion_queue.put(None, timeout=0.1)
            self.lane_change_queue.put(None, timeout=0.1)
        except:
            pass

        self.face_process.join(timeout=2)
        self.phone_process.join(timeout=2)
        self.traffic_process.join(timeout=2)
        self.traffic_congestion_process.join(timeout=2)
        self.lane_change_process.join(timeout=2)

        if self.driver_cap:
            self.driver_cap.release()
        if self.road_cap:
            self.road_cap.release()
        if self.output_writer:
            self.output_writer.release()

        cv2.destroyAllWindows()

        print(f"DMS CSV Log: output/logs/dms_incidents.csv")
        print(f"ADAS CSV Log: output/logs/adas_incidents.csv")
        print(f"Processed Video: {self.output_path}")
        print("Done")


def main():
    if len(sys.argv) < 3:
        print("Usage: python combined_system_final.py <driver_video> <road_video>")
        sys.exit(1)

    system = CombinedSystem(sys.argv[1], sys.argv[2])

    if system.initialize():
        system.run()
        system.cleanup()


if __name__ == "__main__":
    main()

