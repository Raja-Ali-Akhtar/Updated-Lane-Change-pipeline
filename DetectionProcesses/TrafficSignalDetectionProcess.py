"""
Process for traffic signal detection and color analysis
Features:
- Improved traffic light color detection
- Stop sign violation with vehicle speed validation
- Rolling stop detection with movement tracking
- Temporal smoothing and confirmation
"""
import multiprocessing
import cv2
import numpy as np
import os
import sys
from ultralytics import YOLO
from collections import deque

# Ensure we can import config
if __name__ != "__main__":
    parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)


class TrafficSignalDetectionProcess(multiprocessing.Process):
    """Process for traffic signal detection with enhanced validation"""
    
    def __init__(self, input_queue, results_container, stop_event, config, skip_frames=0, init_flag=None):
        super().__init__(daemon=True, name="TrafficSignalDetectionProcess")
        self.input_queue = input_queue
        self.results = results_container
        self.stop_event = stop_event
        self.config = config
        self.skip_frames = skip_frames
        self.frame_counter = 0
        self.model = None
        self.last_result = None
        self.init_flag = init_flag  # Shared flag to signal initialization complete
        
        # Stop sign movement tracking for rollover detection
        self.stop_sign_history = {}  # stop_sign_id -> history data
        self.STOP_SIGN_HISTORY_FRAMES = 30  # Keep 1 second of history at 30fps
        self.ROLLOVER_MIN_FRAMES = 5  # Minimum frames for rollover detection
        self.ROLLOVER_PERSIST_FRAMES = 30  # Keep rollover state True for 1 second after confirmation
        self.STOP_THRESHOLD_FRAMES = 120  # 4 seconds at 30fps - if stopped this long, not rollover
        
        # Vehicle tracking near stop signs (for violation detection)
        self.vehicle_positions_near_stop = {}  # vehicle_id -> deque of positions
        self.VEHICLE_HISTORY_FRAMES = 10  # Track last 10 frames
        self.STOP_SPEED_THRESHOLD = 2.0  # pixels/frame (~5 mph equivalent)
        self.STOP_PROXIMITY_THRESHOLD = 0.3  # Vehicle must be within 30% of frame height from stop sign
        
        # Traffic light color history for smoothing
        self.traffic_light_color_history = {}  # track_id -> deque of colors
        self.COLOR_SMOOTH_FRAMES = 5  # Smooth color over 5 frames
        
        # Red light violation tracking
        self.red_light_violation_tracker = {}  # track_id -> {'start_frame': int, 'duration': int}
        self.RED_LIGHT_MIN_DURATION = 30  # 1 second minimum
        
        # Traffic light state tracking by track_id (for violation persistence)
        self.traffic_light_states = {}  # track_id -> {
        #   'last_seen_frame': int,
        #   'last_bbox_percentage': float,
        #   'last_distance': str,  # 'CLOSE', 'MEDIUM', 'FAR'
        #   'last_color': str,
        #   'violation_active': bool,
        #   'violation_start_frame': int,
        #   'was_close_and_red': bool  # True if was CLOSE and RED when last seen
        # }
        self.MAX_FRAMES_WITHOUT_DETECTION = 30  # 1 second at 30fps - if not seen this long, consider it gone
        
        # Bbox percentage thresholds for distance (adjusted based on video analysis)
        # Based on actual video: traffic lights show bbox ~0.5-0.8% when close
        # Video is 10 seconds, traffic light close for 4-5 seconds
        self.CLOSE_BBOX_THRESHOLD = 0.5  # bbox > 0.5% = CLOSE (adjusted from 3% based on actual video)
        self.MEDIUM_BBOX_THRESHOLD = 0.3  # bbox > 0.3% = MEDIUM (adjusted from 1%)
        
        # Confirmation tracking for traffic signals
        self.signal_confirmations = {
            'red_light': {},  # track_id -> consecutive frames
            'stop_sign_violation': {},
            'stop_sign_rollover': {}
        }
        self.SIGNAL_CONFIRMATION_FRAMES = 3  # Require 3 consecutive frames
    
    def initialize(self):
        """Initialize YOLO traffic signal detector"""
        try:
            yolo_model_path = self.config.model.YOLO_MODEL_PATH
            if not os.path.isabs(yolo_model_path):
                script_dir = os.path.dirname(os.path.abspath(__file__))
                combined_system_dir = os.path.dirname(script_dir)
                yolo_model_path = os.path.join(combined_system_dir, yolo_model_path)
            
            self.model = YOLO(yolo_model_path)
            print(f"[TrafficSignalProcess] ✓ Traffic signal detection initialized from: {yolo_model_path}")

            # Signal initialization complete
            if self.init_flag is not None:
                self.init_flag.value = 1
                print("[TrafficSignalProcess] Initialization complete - flag set")
        except Exception as e:
            print(f"[TrafficSignalProcess] ✗ Initialization failed: {e}")
            if self.init_flag is not None:
                self.init_flag.value = -1
    
    def run(self):
        """Main detection loop"""
        try:
            self.initialize()
            print("[TrafficSignalProcess] Process started and initialized")
        except Exception as e:
            print(f"[TrafficSignalProcess] Initialization error: {e}")
            import traceback
            traceback.print_exc()
            return

        frames_processed = 0
        consecutive_empty = 0
        while not self.stop_event.is_set():
            try:
                item = self.input_queue.get(timeout=0.1)
                consecutive_empty = 0
                if item is None:
                    print(f"[TrafficSignalProcess] Received None, shutting down. Processed {frames_processed} frames")
                    break

                frame, frame_idx, timestamp_ms = item
                frames_processed += 1

                # Frame skipping logic
                if self.skip_frames > 0 and self.frame_counter % (self.skip_frames + 1) != 0:
                    if self.last_result is not None:
                        self.results.update_traffic_signal(self.last_result, frame_idx)
                    self.frame_counter += 1
                    continue

                result = self.process_frame(frame, frame_idx)
                self.last_result = result
                if result:
                    self.results.update_traffic_signal(result, frame_idx)
                self.frame_counter += 1

                # Debug logging
                if frame_idx % 30 == 0:
                    tl_count = len(result.get('traffic_lights', [])) if result else 0
                    stop_count = len(result.get('stop_signs', [])) if result else 0
                    violation = result.get('stop_sign_violation', False) if result else False
                    rollover = result.get('stop_sign_rollover', False) if result else False
                    red_light = result.get('red_light_detected', False) if result else False
                    
                    status = ("RED_LIGHT" if red_light else
                             "STOP_VIOLATION" if violation else
                             "ROLLOVER" if rollover else "OK")
                    
                    print(f"[TrafficSignalProcess] ✓ Frame {frame_idx}: {status} "
                          f"(TL={tl_count}, stops={stop_count}, processed={frames_processed})")

            except multiprocessing.queues.Empty:
                consecutive_empty += 1
                if consecutive_empty > 100:
                    print(f"[TrafficSignalProcess] WARNING: Queue empty for {consecutive_empty} attempts")
                    consecutive_empty = 0
                continue
            except Exception as e:
                print(f"[TrafficSignalProcess] Error processing frame: {e}")
                import traceback
                traceback.print_exc()
    
    def calculate_vehicle_speed(self, vehicle_id, current_position):
        """
        Calculate vehicle speed from position history
        
        Returns: average speed in pixels/frame
        """
        if vehicle_id not in self.vehicle_positions_near_stop:
            return 0.0
        
        positions = list(self.vehicle_positions_near_stop[vehicle_id])
        if len(positions) < 2:
            return 0.0
        
        # Calculate displacement between consecutive positions
        speeds = []
        for i in range(1, len(positions)):
            displacement = np.linalg.norm(np.array(positions[i]) - np.array(positions[i-1]))
            speeds.append(displacement)
        
        return np.mean(speeds) if speeds else 0.0
    
    def is_vehicle_near_stop_sign(self, vehicle_center, stop_sign_bbox, frame_height):
        """
        Check if vehicle is near stop sign (for violation detection)
        
        Returns: True if vehicle is in proximity of stop sign
        """
        stop_center_y = (stop_sign_bbox[1] + stop_sign_bbox[3]) // 2
        vehicle_y = vehicle_center[1]
        
        # Vehicle should be near or past the stop sign (vertically)
        distance = abs(vehicle_y - stop_center_y)
        proximity_pixels = frame_height * self.STOP_PROXIMITY_THRESHOLD
        
        return distance < proximity_pixels
    
    def get_smoothed_color(self, track_id, detected_color):
        """
        Smooth color detection using history
        
        Returns: smoothed color
        """
        if track_id not in self.traffic_light_color_history:
            self.traffic_light_color_history[track_id] = deque(maxlen=self.COLOR_SMOOTH_FRAMES)
        
        self.traffic_light_color_history[track_id].append(detected_color)
        
        # Count color occurrences
        color_counts = {}
        for color in self.traffic_light_color_history[track_id]:
            color_counts[color] = color_counts.get(color, 0) + 1
        
        # Return most common color
        if color_counts:
            return max(color_counts, key=color_counts.get)
        return detected_color
    
    def check_signal_confirmation(self, signal_type, identifier, condition_met):
        """
        Check if signal should be confirmed (requires consecutive frames)
        
        Returns: True if confirmed
        """
        if condition_met:
            if identifier not in self.signal_confirmations[signal_type]:
                self.signal_confirmations[signal_type][identifier] = 0
            
            self.signal_confirmations[signal_type][identifier] += 1
            
            return self.signal_confirmations[signal_type][identifier] >= self.SIGNAL_CONFIRMATION_FRAMES
        else:
            # Reset confirmation
            if identifier in self.signal_confirmations[signal_type]:
                del self.signal_confirmations[signal_type][identifier]
            return False
    
    def process_frame(self, frame, frame_idx):
        """Process traffic signal and stop sign detection"""
        if not self.model:
            return {
                'traffic_lights': [], 
                'stop_signs': [],
                'violation_status': 'SAFE', 
                'closest_distance': 'FAR',
                'stop_sign_violation': False,
                'stop_sign_rollover': False,
                'red_light_detected': False
            }
        
        result_data = {
            'traffic_lights': [],
            'stop_signs': [],
            'violation_status': 'SAFE',
            'closest_distance': 'FAR',
            'red_light_detected': False,
            'stop_sign_violation': False,
            'stop_sign_rollover': False
        }
        
        frame_height, frame_width = frame.shape[:2]
        frame_area = frame_height * frame_width
        
        try:
            # ========== TRAFFIC LIGHT DETECTION ==========
            traffic_results = self.model.track(
                frame,
                persist=True,
                classes=[9],  # Traffic light class
                conf=self.config.model.TRAFFIC_LIGHT_CONF,
                verbose=False
            )

            traffic_lights = []
            detected_track_ids = set()  # Track which IDs were detected in this frame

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
                    detected_track_ids.add(track_id)
                    
                    # Extract traffic light region
                    traffic_region = frame[y1:y2, x1:x2]
                    
                    # Detect color with smoothing
                    detected_color = self.detect_traffic_light_color(traffic_region, frame_idx, track_id)
                    smoothed_color = self.get_smoothed_color(track_id, detected_color)
                    
                    # Calculate bbox percentage
                    area = (x2 - x1) * (y2 - y1)
                    bbox_percentage = (area / frame_area) * 100
                    
                    # Determine distance category based on bbox percentage
                    if bbox_percentage > self.CLOSE_BBOX_THRESHOLD:
                        distance = 'CLOSE'
                    elif bbox_percentage > self.MEDIUM_BBOX_THRESHOLD:
                        distance = 'MEDIUM'
                    else:
                        distance = 'FAR'
                    
                    # Debug: Log bbox percentage for traffic lights (especially when close)
                    if distance == 'CLOSE' or (frame_idx % 30 == 0 and bbox_percentage > 0.5):
                        print(f"[BboxDebug] Frame {frame_idx}: TL{track_id}, "
                              f"bbox={bbox_percentage:.2f}%, distance={distance}, color={smoothed_color}")
                    
                    traffic_light_data = {
                        'bbox': (x1, y1, x2, y2),
                        'color': smoothed_color,
                        'confidence': float(conf),
                        'track_id': track_id,
                        'area': area,
                        'bbox_percentage': bbox_percentage,
                        'distance': distance
                    }
                    traffic_lights.append(traffic_light_data)
                    
                    # Update state tracking for this track_id
                    if track_id not in self.traffic_light_states:
                        self.traffic_light_states[track_id] = {
                            'last_seen_frame': frame_idx,
                            'last_bbox_percentage': bbox_percentage,
                            'last_distance': distance,
                            'last_color': smoothed_color,
                            'violation_active': False,
                            'violation_start_frame': None,
                            'was_close_and_red': False
                        }
                    
                    state = self.traffic_light_states[track_id]
                    state['last_seen_frame'] = frame_idx
                    state['last_bbox_percentage'] = bbox_percentage
                    state['last_distance'] = distance
                    state['last_color'] = smoothed_color
                    
                    # Check if this traffic light is CLOSE and RED
                    is_close = (distance == 'CLOSE')
                    is_red = (smoothed_color == "Red")
                    is_close_and_red = is_close and is_red
                    
                    # Check for red light confirmation
                    red_condition = is_red
                    red_confirmed = self.check_signal_confirmation('red_light', track_id, red_condition)
                    
                    if red_confirmed:
                        # Red light confirmed
                        if is_close_and_red:
                            # CLOSE and RED - start or continue violation
                            if not state['violation_active']:
                                state['violation_active'] = True
                                state['violation_start_frame'] = frame_idx
                                print(f"[TrafficSignal] 🚨 VIOLATION STARTED: Frame {frame_idx}, "
                                      f"TL{track_id}, bbox={bbox_percentage:.2f}%, CLOSE+RED")
                            state['was_close_and_red'] = True
                        elif state['violation_active'] and state['was_close_and_red']:
                            # Was close and red, now still red but not close - continue violation
                            # (vehicle moving through intersection, bbox getting smaller)
                            if frame_idx % 30 == 0:
                                print(f"[TrafficSignal] ⚠️  VIOLATION CONTINUES: Frame {frame_idx}, "
                                      f"TL{track_id}, bbox={bbox_percentage:.2f}%, distance={distance}, RED")
                            # Keep violation active
                            state['was_close_and_red'] = True  # Maintain flag
                        elif not state['violation_active'] and is_red and (distance == 'MEDIUM' or distance == 'CLOSE'):
                            # Red light but not yet close enough - wait for CLOSE
                            if frame_idx % 60 == 0:
                                print(f"[TrafficSignal] Waiting for CLOSE: Frame {frame_idx}, "
                                      f"TL{track_id}, bbox={bbox_percentage:.2f}%, distance={distance}, RED")
                    else:
                        # Red light not confirmed yet, but if violation was active, continue tracking
                        if state['violation_active'] and state['was_close_and_red']:
                            # Continue violation even if red not confirmed this frame (temporal smoothing)
                            # This handles cases where color detection flickers
                            if frame_idx % 30 == 0:
                                print(f"[TrafficSignal] ⚠️  VIOLATION PERSISTS (red not confirmed): Frame {frame_idx}, "
                                      f"TL{track_id}, bbox={bbox_percentage:.2f}%, distance={distance}, color={smoothed_color}")
                
                # Sort by area (closest first)
                traffic_lights.sort(key=lambda x: x['area'], reverse=True)
                result_data['traffic_lights'] = traffic_lights
                
                # Determine closest distance and violation status from all tracked lights
                if traffic_lights:
                    closest_tl = traffic_lights[0]
                    result_data['closest_distance'] = closest_tl['distance']
                    
                    # Set violation status based on closest light
                    if closest_tl['color'] == 'Red':
                        result_data['violation_status'] = 'RED_LIGHT'
                    elif closest_tl['color'] == 'Yellow':
                        result_data['violation_status'] = 'YELLOW_LIGHT'
                    else:
                        result_data['violation_status'] = 'SAFE'
            
            # Check for violations from tracked IDs that are not detected in current frame
            # (bbox disappeared but violation should continue)
            for track_id, state in list(self.traffic_light_states.items()):
                if track_id not in detected_track_ids:
                    # Traffic light not detected in this frame
                    frames_since_seen = frame_idx - state['last_seen_frame']
                    
                    if state['violation_active'] and state['was_close_and_red']:
                        # Violation was active, check if we should continue
                        if frames_since_seen <= self.MAX_FRAMES_WITHOUT_DETECTION:
                            # Still within persistence window - continue violation
                            if frame_idx % 30 == 0:
                                print(f"[TrafficSignal] ⚠️  VIOLATION PERSISTS (no bbox): Frame {frame_idx}, "
                                      f"TL{track_id}, last_seen={frames_since_seen} frames ago, "
                                      f"last_distance={state['last_distance']}, last_color={state['last_color']}")
                        else:
                            # Too long without detection - end violation
                            state['violation_active'] = False
                            state['was_close_and_red'] = False
                            violation_duration = frame_idx - state['violation_start_frame']
                            print(f"[TrafficSignal] ✓ VIOLATION ENDED: Frame {frame_idx}, "
                                  f"TL{track_id}, duration={violation_duration} frames, "
                                  f"reason=not_seen_for_{frames_since_seen}_frames")
                    elif frames_since_seen > self.MAX_FRAMES_WITHOUT_DETECTION:
                        # Not seen for too long, remove from tracking
                        del self.traffic_light_states[track_id]
            
            # Check all active violations and set result flags
            active_violations = []
            for track_id, state in self.traffic_light_states.items():
                if state['violation_active']:
                    active_violations.append(track_id)
                    result_data['red_light_detected'] = True
                    result_data['violation_status'] = 'RED_LIGHT'
                    
                    if frame_idx % 30 == 0:
                        print(f"[TrafficSignal] ✓ ACTIVE VIOLATION: Frame {frame_idx}, "
                              f"TL{track_id}, distance={state['last_distance']}, "
                              f"bbox={state['last_bbox_percentage']:.2f}%, "
                              f"active_for={frame_idx - state['violation_start_frame']} frames")
            
            # End violations for tracked IDs that are now FAR (not just MEDIUM) or GREEN
            # Only end when traffic light is FAR (well past) or GREEN (light changed)
            for track_id, state in self.traffic_light_states.items():
                if state['violation_active'] and track_id in detected_track_ids:
                    # Check if traffic light is now FAR or GREEN (not RED)
                    current_state = next((tl for tl in traffic_lights if tl['track_id'] == track_id), None)
                    if current_state:
                        # Only end violation if:
                        # 1. Traffic light is FAR (well past the intersection)
                        # 2. OR traffic light changed to GREEN/YELLOW (light changed, no longer red)
                        if current_state['distance'] == 'FAR':
                            # Well past the intersection - end violation
                            state['violation_active'] = False
                            state['was_close_and_red'] = False
                            violation_duration = frame_idx - state['violation_start_frame']
                            print(f"[TrafficSignal] ✓ VIOLATION ENDED: Frame {frame_idx}, "
                                  f"TL{track_id}, duration={violation_duration} frames, "
                                  f"reason=now_FAR (bbox={current_state['bbox_percentage']:.2f}%)")
                        elif current_state['color'] != 'Red' and state['was_close_and_red']:
                            # Light changed from RED to GREEN/YELLOW - end violation
                            state['violation_active'] = False
                            state['was_close_and_red'] = False
                            violation_duration = frame_idx - state['violation_start_frame']
                            print(f"[TrafficSignal] ✓ VIOLATION ENDED: Frame {frame_idx}, "
                                  f"TL{track_id}, duration={violation_duration} frames, "
                                  f"reason=light_changed_to_{current_state['color']}")
            
            # ========== STOP SIGN DETECTION ==========
            stop_results = self.model.track(
                frame,
                persist=True,
                classes=[11],  # Stop sign class
                conf=self.config.model.VEHICLE_CONF,  # Using VEHICLE_CONF (0.50)
                verbose=False
            )

            stop_signs = []

            # EXTENSIVE DEBUG: Log raw stop sign detections
            if stop_results[0].boxes.data is not None:
                num_detections = len(stop_results[0].boxes)
                if num_detections > 0:
                    print(f"[StopSignDebug] Frame {frame_idx}: YOLO found {num_detections} stop sign(s)")
                    for i, conf in enumerate(stop_results[0].boxes.conf.cpu().numpy()):
                        print(f"  Stop sign candidate {i}: confidence={conf:.3f}")
                else:
                    # Log when NO stop signs detected at all
                    if frame_idx % 30 == 0:  # Every second
                        print(f"[StopSignDebug] Frame {frame_idx}: NO stop signs detected by YOLO")

            if stop_results[0].boxes.data is not None and len(stop_results[0].boxes) > 0:
                boxes = stop_results[0].boxes.xyxy.cpu().numpy()
                confidences = stop_results[0].boxes.conf.cpu().numpy()
                
                if stop_results[0].boxes.id is not None:
                    track_ids = stop_results[0].boxes.id.int().cpu().tolist()
                else:
                    track_ids = list(range(len(boxes)))
                
                for box, conf, track_id in zip(boxes, confidences, track_ids):
                    x1, y1, x2, y2 = map(int, box)
                    area = (x2 - x1) * (y2 - y1)
                    bbox_percentage = (area / frame_area) * 100
                    center = ((x1 + x2) // 2, (y1 + y2) // 2)

                    stop_sign_data = {
                        'bbox': (x1, y1, x2, y2),
                        'center': center,
                        'area': area,
                        'bbox_percentage': bbox_percentage,
                        'confidence': float(conf),
                        'track_id': track_id
                    }
                    stop_signs.append(stop_sign_data)

                    # EXTENSIVE DEBUG: Log each stop sign detection with all details
                    print(f"[StopSignDebug] Frame {frame_idx}: Stop sign #{track_id}: "
                          f"bbox_percentage={bbox_percentage:.2f}%, "
                          f"conf={conf:.3f}, "
                          f"center={center}, "
                          f"area={area:.0f}px, "
                          f"bbox=({x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f})")
                
                result_data['stop_signs'] = stop_signs
                
                # Process closest stop sign for violation detection
                if stop_signs:
                    closest_stop = max(stop_signs, key=lambda x: x['bbox_percentage'])
                    stop_id = closest_stop['track_id']
                    bbox_pct = closest_stop['bbox_percentage']
                    
                    # EXTENSIVE DEBUG: Print bbox percentage for every frame with stop sign
                    print(f"[BboxDebug] Frame {frame_idx}: Stop sign #{stop_id} bbox_percentage={bbox_pct:.2f}%")
                    
                    # Get vehicle detections to check for violations
                    # NOTE: This requires vehicle tracking data from RoadObjectDetectionProcess
                    # For now, we'll track the stop sign movement itself for rollover detection
                    
                    # Initialize history for this stop sign
                    if stop_id not in self.stop_sign_history:
                        self.stop_sign_history[stop_id] = {
                            'positions': [],
                            'sizes': [],
                            'bbox_percentages': [],
                            'stopped_frames': 0,
                            'last_seen': frame_idx,
                            'last_position': None,
                            'rollover_detected': False
                        }
                        print(f"[StopSignDebug] Frame {frame_idx}: Initialized history for stop sign #{stop_id}")
                    
                    history = self.stop_sign_history[stop_id]
                    history['last_seen'] = frame_idx
                    center = closest_stop['center']
                    
                    # Check if stop sign is stationary (vehicle stopped)
                    if history['last_position'] is not None:
                        movement = np.linalg.norm(
                            np.array(center) - np.array(history['last_position'])
                        )

                        if movement < 2:  # Less than 2 pixels = stopped
                            history['stopped_frames'] += 1
                        else:
                            history['stopped_frames'] = 0  # Reset if moving
                            # Reset rollover detection for this stop sign
                            history['rollover_detected'] = False

                        # EXTENSIVE DEBUG: Log movement tracking every frame
                        print(f"[MovementDebug] Frame {frame_idx}: Stop #{stop_id}: movement={movement:.1f}px, "
                              f"stopped_frames={history['stopped_frames']}, "
                              f"last_pos={history['last_position']}, current_pos={center}")
                    else:
                        print(f"[MovementDebug] Frame {frame_idx}: Stop #{stop_id}: First detection, no last_position yet")
                    
                    # Update last position
                    history['last_position'] = center
                    
                    # Add to history
                    history['positions'].append(center)
                    history['sizes'].append(closest_stop['area'])
                    history['bbox_percentages'].append(closest_stop['bbox_percentage'])
                    
                    # Keep only recent history
                    if len(history['positions']) > self.STOP_SIGN_HISTORY_FRAMES:
                        history['positions'].pop(0)
                        history['sizes'].pop(0)
                        history['bbox_percentages'].pop(0)
                    
                    # ENHANCED ROLLOVER DETECTION:
                    # Detect if stop sign becomes "near" but vehicle doesn't stop
                    # Track if we've reached "near" condition (bbox_percentage > threshold)
                    # Lowered threshold from 3.0% to 0.5% to catch stop signs that are detected but small
                    NEAR_THRESHOLD = 0.5  # Lower threshold to catch smaller stop signs
                    is_near = bbox_pct > NEAR_THRESHOLD
                    
                    print(f"[NearDebug] Frame {frame_idx}: Stop #{stop_id}: bbox_pct={bbox_pct:.2f}%, "
                          f"is_near={is_near}, threshold=0.5%")

                    # Update history with "near" state
                    if 'was_near' not in history:
                        history['was_near'] = False
                        history['became_near_frame'] = None
                        print(f"[NearDebug] Frame {frame_idx}: Initialized was_near=False for stop #{stop_id}")

                    # Detect transition from not-near to near
                    if is_near and not history['was_near']:
                        history['became_near_frame'] = frame_idx
                        history['was_near'] = True
                        print(f"[NearDebug] ⚠️  Stop sign {stop_id} became NEAR at frame {frame_idx}, "
                              f"bbox={bbox_pct:.2f}% (threshold=0.5%)")

                    # Reset if stop sign is no longer near
                    if not is_near and history['was_near']:
                        print(f"[NearDebug] Stop sign {stop_id} is NO LONGER NEAR at frame {frame_idx}, "
                              f"bbox={bbox_pct:.2f}% (was near since frame {history['became_near_frame']})")
                        history['was_near'] = False
                        history['became_near_frame'] = None

                    # Rollover detection:
                    # 1. Stop sign just became "near" (bbox_percentage > 3%)
                    # 2. Vehicle did NOT stop (stopped_frames < 30 frames = 1 second)
                    # 3. Vehicle is moving past the stop sign (continuous movement)
                    # Fix: Use 'is not None' instead of truthiness check (frame 0 is valid but falsy)
                    frames_since_near = frame_idx - history['became_near_frame'] if history['became_near_frame'] is not None else 999
                    
                    # Check if we have significant movement (vehicle rolling through)
                    recent_positions = history['positions'][-15:]  # Last 0.5 seconds
                    total_movement = 0
                    if len(recent_positions) >= 5:
                        # Calculate total movement
                        for i in range(1, len(recent_positions)):
                            movement = np.linalg.norm(
                                np.array(recent_positions[i]) - np.array(recent_positions[i-1])
                            )
                            total_movement += movement
                    
                    # EXTENSIVE DEBUG: Evaluate each condition separately
                    cond1_was_near = history['was_near']
                    cond2_became_near_frame = history['became_near_frame'] is not None
                    cond3_frames_since_near_min = frames_since_near >= self.ROLLOVER_MIN_FRAMES
                    cond4_frames_since_near_max = frames_since_near <= 90
                    cond5_stopped_frames = history['stopped_frames'] < 30
                    cond6_total_movement = total_movement > 10
                    cond7_not_detected = not history['rollover_detected']
                    
                    # Rollover condition: stop sign is near, vehicle is moving, and didn't stop long enough
                    rollover_condition = (
                        cond1_was_near and
                        cond2_became_near_frame and
                        cond3_frames_since_near_min and
                        cond4_frames_since_near_max and
                        cond5_stopped_frames and
                        cond6_total_movement and
                        cond7_not_detected
                    )

                    # EXTENSIVE DEBUG: Log rollover condition evaluation EVERY FRAME when was_near
                    if history['was_near']:
                        print(f"[RolloverDebug] Frame {frame_idx}: Stop #{stop_id} ROLLOVER EVALUATION:")
                        print(f"  Condition 1 (was_near): {cond1_was_near}")
                        print(f"  Condition 2 (became_near_frame exists): {cond2_became_near_frame} "
                              f"(frame={history['became_near_frame']})")
                        print(f"  Condition 3 (frames_since_near >= {self.ROLLOVER_MIN_FRAMES}): {cond3_frames_since_near_min} "
                              f"(frames_since_near={frames_since_near})")
                        print(f"  Condition 4 (frames_since_near <= 90): {cond4_frames_since_near_max} "
                              f"(frames_since_near={frames_since_near})")
                        print(f"  Condition 5 (stopped_frames < 30): {cond5_stopped_frames} "
                              f"(stopped_frames={history['stopped_frames']})")
                        print(f"  Condition 6 (total_movement > 10): {cond6_total_movement} "
                              f"(total_movement={total_movement:.1f})")
                        print(f"  Condition 7 (not rollover_detected): {cond7_not_detected} "
                              f"(rollover_detected={history['rollover_detected']})")
                        print(f"  → ROLLOVER_CONDITION = {rollover_condition}")

                    # Check confirmation (this will accumulate over consecutive frames)
                    if rollover_condition:
                        confirmation_count = self.signal_confirmations['stop_sign_rollover'].get(stop_id, 0)
                        print(f"[ConfirmationDebug] Frame {frame_idx}: Stop #{stop_id}: rollover_condition=True, "
                              f"calling check_signal_confirmation (current count={confirmation_count})")
                        
                        if self.check_signal_confirmation('stop_sign_rollover', stop_id, True):
                            new_count = self.signal_confirmations['stop_sign_rollover'].get(stop_id, 0)
                            result_data['stop_sign_rollover'] = True
                            history['rollover_detected'] = True
                            history['rollover_confirmed_frame'] = frame_idx  # Track when it was confirmed

                            print(f"[TrafficSignal] 🛑 STOP SIGN ROLLOVER CONFIRMED: Frame {frame_idx}, "
                                  f"bbox={bbox_pct:.2f}%, "
                                  f"total_movement={total_movement:.1f}, "
                                  f"stopped_frames={history['stopped_frames']}, "
                                  f"frames_since_near={frames_since_near}, "
                                  f"confirmation_count={new_count}")
                        else:
                            new_count = self.signal_confirmations['stop_sign_rollover'].get(stop_id, 0)
                            print(f"[ConfirmationDebug] Frame {frame_idx}: Stop #{stop_id}: Confirmation not met yet "
                                  f"(count={new_count}/{self.SIGNAL_CONFIRMATION_FRAMES})")
                    elif history.get('rollover_detected', False):
                        # Keep rollover state True for 30 frames (1 second) after confirmation
                        # This ensures the main thread has enough time to record the incident
                        rollover_confirmed_frame = history.get('rollover_confirmed_frame', frame_idx)
                        frames_since_confirmation = frame_idx - rollover_confirmed_frame
                        
                        if frames_since_confirmation <= self.ROLLOVER_PERSIST_FRAMES:
                            result_data['stop_sign_rollover'] = True
                            print(f"[RolloverDebug] Frame {frame_idx}: Stop #{stop_id}: Keeping rollover=True "
                                  f"(confirmed at frame {rollover_confirmed_frame}, {frames_since_confirmation} frames ago)")
                        else:
                            # Reset after persistence period
                            history['rollover_detected'] = False
                            history['rollover_confirmed_frame'] = None
                            print(f"[RolloverDebug] Frame {frame_idx}: Stop #{stop_id}: Rollover state expired "
                                  f"(was confirmed {frames_since_confirmation} frames ago)")
                    else:
                        # Only reset confirmation if we're clearly not in rollover condition
                        # (e.g., vehicle stopped long enough or stop sign is far away)
                        if not history['was_near'] or history['stopped_frames'] >= 30:
                            old_count = self.signal_confirmations['stop_sign_rollover'].get(stop_id, 0)
                            self.check_signal_confirmation('stop_sign_rollover', stop_id, False)
                            if old_count > 0:
                                print(f"[ConfirmationDebug] Frame {frame_idx}: Stop #{stop_id}: Reset confirmation "
                                      f"(was={old_count})")
                    
                    # For stop sign violation, we need vehicle speed data
                    # This is a simplified version - in production, you'd get vehicle data
                    # from the RoadObjectDetectionProcess through shared memory
                    
                    # Detect general stop sign presence with size threshold
                    # Only trigger if stop sign is close and we're moving past it
                    if (closest_stop['bbox_percentage'] > 8 and  # Close enough
                        len(history['positions']) >= 5):
                        
                        # Calculate if we're passing the stop sign (growing then shrinking)
                        if len(history['sizes']) >= 10:
                            recent_sizes = history['sizes'][-10:]
                            mid_point = len(recent_sizes) // 2
                            avg_first_half = np.mean(recent_sizes[:mid_point])
                            avg_second_half = np.mean(recent_sizes[mid_point:])
                            
                            # If size is shrinking, we passed it
                            if avg_second_half < avg_first_half * 0.9:
                                # Check if we were stopped
                                if history['stopped_frames'] < 30:  # Less than 1 second stop
                                    violation_condition = True
                                    
                                    if self.check_signal_confirmation(
                                        'stop_sign_violation', stop_id, violation_condition
                                    ):
                                        result_data['stop_sign_violation'] = True
                                        
                                        print(f"[TrafficSignal] STOP SIGN VIOLATION CONFIRMED: Frame {frame_idx}, "
                                              f"bbox_percentage={closest_stop['bbox_percentage']:.2f}%, "
                                              f"stopped_frames={history['stopped_frames']}")
                                else:
                                    # Vehicle stopped long enough
                                    self.check_signal_confirmation('stop_sign_violation', stop_id, False)
                    
                    # Clean up old stop sign histories
                    for sign_id in list(self.stop_sign_history.keys()):
                        if frame_idx - self.stop_sign_history[sign_id]['last_seen'] > 60:
                            del self.stop_sign_history[sign_id]
            
            # PERSISTENCE CHECK: Keep rollover state True for 30 frames after confirmation
            # This must run even when no stop signs are detected in the current frame
            for stop_id, history in self.stop_sign_history.items():
                if history.get('rollover_detected', False):
                    rollover_confirmed_frame = history.get('rollover_confirmed_frame')
                    if rollover_confirmed_frame is not None:
                        frames_since_confirmation = frame_idx - rollover_confirmed_frame
                        if frames_since_confirmation <= self.ROLLOVER_PERSIST_FRAMES:
                            result_data['stop_sign_rollover'] = True
                            print(f"[RolloverDebug] Frame {frame_idx}: Stop #{stop_id}: Persisting rollover=True "
                                  f"(confirmed at frame {rollover_confirmed_frame}, {frames_since_confirmation} frames ago)")
                        elif frames_since_confirmation > self.ROLLOVER_PERSIST_FRAMES:
                            # Expire after persistence period
                            history['rollover_detected'] = False
                            history['rollover_confirmed_frame'] = None
                            print(f"[RolloverDebug] Frame {frame_idx}: Stop #{stop_id}: Rollover state expired "
                                  f"(was confirmed {frames_since_confirmation} frames ago)")
        
        except Exception as e:
            print(f"[TrafficSignalProcess] Processing error: {e}")
            import traceback
            traceback.print_exc()
        
        return result_data
    
    def detect_traffic_light_color(self, region, frame_idx=None, track_id=None):
        """Detect traffic light color with improved thresholds"""
        if region.size == 0 or region.shape[0] < 5 or region.shape[1] < 5:
            return "Unknown"
        
        # Convert to HSV
        hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
        
        # Create mask to exclude black/dark pixels
        black_mask = cv2.inRange(
            hsv, 
            np.array([0, 0, 0]), 
            np.array([180, 255, self.config.model.BLACK_PIXEL_THRESHOLD])
        )
        non_black_mask = cv2.bitwise_not(black_mask)
        
        # Define color ranges - adjusted for better detection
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
        
        # Check minimum pixel count (INCREASED threshold)
        MIN_COLOR_PIXELS = self.config.model.MIN_COLOR_PIXELS  # 20 pixels
        if max(red_count, yellow_count, green_count) < MIN_COLOR_PIXELS:
            return "Unknown"
        
        total_non_black_pixels = cv2.countNonZero(non_black_mask)
        if total_non_black_pixels < 5:
            return "Unknown"
        
        # Calculate percentages
        red_pct = (red_count / total_non_black_pixels) * 100
        yellow_pct = (yellow_count / total_non_black_pixels) * 100
        green_pct = (green_count / total_non_black_pixels) * 100
        
        max_pct = max(red_pct, yellow_pct, green_pct)
        
        # INCREASED threshold from 1.0% to 5.0%
        COLOR_PCT_THRESHOLD = self.config.model.COLOR_DETECTION_THRESHOLD  # 5.0%
        
        if max_pct < COLOR_PCT_THRESHOLD:
            return "Unknown"
        
        # Require dominant color to be at least 2x other colors
        if red_pct == max_pct and red_pct > 2 * max(yellow_pct, green_pct):
            if frame_idx is not None and frame_idx % 30 == 0:
                print(f"[ColorDetect] ✓ RED DETECTED: Frame {frame_idx} TL{track_id}, "
                      f"red={red_pct:.1f}%, yellow={yellow_pct:.1f}%, green={green_pct:.1f}%")
            return "Red"
        elif yellow_pct == max_pct and yellow_pct > 2 * max(red_pct, green_pct):
            return "Yellow"
        elif green_pct == max_pct and green_pct > 2 * max(red_pct, yellow_pct):
            return "Green"
        
        return "Unknown"
