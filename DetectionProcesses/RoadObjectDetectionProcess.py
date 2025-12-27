"""
Process for road object detection with advanced collision warning
Features:
- TTC (Time To Collision) calculation
- Vector-based relative speed estimation
- Intelligent FCW (only for centered, approaching vehicles)
- Temporal smoothing and confirmation
- Grace periods and hysteresis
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


class RoadObjectDetectionProcess(multiprocessing.Process):
    """Process for road object detection with advanced collision metrics"""
    
    def __init__(self, input_queue, results_container, stop_event, config, skip_frames=0):
        super().__init__(daemon=True, name="RoadObjectDetectionProcess")
        self.input_queue = input_queue
        self.results = results_container
        self.stop_event = stop_event
        self.config = config
        self.skip_frames = skip_frames
        self.frame_counter = 0
        self.model = None
        self.last_result = None
        
        # Enhanced tracking with more history for TTC and speed calculation
        self.bbox_history = {}  # track_id -> deque of (frame_idx, bbox_area, center, timestamp)
        self.SMOOTH_FRAMES = config.model.SMOOTH_FRAMES  # 15 frames
        self.TTC_HISTORY_FRAMES = 30  # 1 second for TTC calculation
        
        # Track warning states
        self.warning_states = {}
        
        # Duration tracking
        self.collision_duration_tracker = {}
        self.fcw_duration_tracker = {}
        self.tailgating_duration_tracker = {}
        self.near_collision_duration_tracker = {}
        
        # Grace period tracking
        self.tracker_grace_periods = {
            'collision': {},
            'fcw': {},
            'tailgating': {},
            'near_collision': {}
        }
        self.GRACE_PERIOD_FRAMES = config.model.GRACE_PERIOD_FRAMES  # 10 frames
        
        # Confirmation tracking
        self.flag_confirmations = {
            'collision': {},
            'fcw': {},
            'tailgating': {},
            'near_collision': {}
        }
        self.CONFIRMATION_FRAMES = config.model.CONFIRMATION_FRAMES  # 5 frames
        
        # Hysteresis tracking
        self.flag_cooldowns = {
            'collision': {},
            'fcw': {},
            'tailgating': {},
            'near_collision': {}
        }
        self.HYSTERESIS_FRAMES = config.model.HYSTERESIS_FRAMES  # 30 frames
        
        # Duration thresholds (INCREASED to reduce false positives)
        self.COLLISION_MIN_DURATION_FRAMES = 90  # 3 seconds (increased from 60)
        self.COLLISION_RAPID_THRESHOLD_FRAMES = 45  # 1.5 seconds (increased from 30)
        self.FCW_MIN_DURATION_FRAMES = 120  # 4 seconds (increased from 90)
        self.TAILGATING_MIN_DURATION_FRAMES = 180  # 6 seconds (increased from 150)
        self.NEAR_COLLISION_MIN_DURATION_FRAMES = 120  # 4 seconds (increased from 90)
        
        # TTC thresholds (ADJUSTED to reduce false positives - use config values)
        self.TTC_CRITICAL = config.model.TTC_CRITICAL  # collision imminent
        self.TTC_WARNING = config.model.TTC_WARNING  # FCW threshold
        self.TTC_TAILGATING = config.model.TTC_TAILGATING  # tailgating threshold
        
        # FCW specific: Center frame detection
        self.FCW_CENTER_THRESHOLD = 0.35  # Vehicle must be in center 70% (35% from each edge)
        self.FCW_MIN_APPROACH_SPEED = 3.0  # pixels/frame minimum approach speed
        
        # Frame rate for TTC calculation (should match actual video FPS)
        self.FPS = 30.0
    
    def initialize(self):
        """Initialize YOLO road object detector"""
        try:
            yolo_model_path = self.config.model.YOLO_MODEL_PATH
            if not os.path.isabs(yolo_model_path):
                script_dir = os.path.dirname(os.path.abspath(__file__))
                combined_system_dir = os.path.dirname(script_dir)
                yolo_model_path = os.path.join(combined_system_dir, yolo_model_path)
            
            self.model = YOLO(yolo_model_path)
            print(f"[RoadObjectProcess] ✓ Road object detection initialized from: {yolo_model_path}")
        except Exception as e:
            print(f"[RoadObjectProcess] ✗ Initialization failed: {e}")
    
    def run(self):
        """Main detection loop"""
        try:
            self.initialize()
            print("[RoadObjectProcess] Process started and initialized")
        except Exception as e:
            print(f"[RoadObjectProcess] Initialization error: {e}")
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
                    print(f"[RoadObjectProcess] Received None, shutting down. Processed {frames_processed} frames")
                    break
                
                frame, frame_idx, timestamp_ms = item
                frames_processed += 1
                
                # Frame skipping logic
                if self.skip_frames > 0 and self.frame_counter % (self.skip_frames + 1) != 0:
                    if self.last_result is not None:
                        self.results.update_road_object(self.last_result, frame_idx)
                    self.frame_counter += 1
                    continue
                
                result = self.process_frame(frame, frame_idx, timestamp_ms)
                self.last_result = result
                if result:
                    self.results.update_road_object(result, frame_idx)
                self.frame_counter += 1
                
                # Debug logging
                if frame_idx % 30 == 0:
                    collision_detected = result.get('collision', False) if result else False
                    near_collision_detected = result.get('near_collision', False) if result else False
                    fcw_detected = result.get('fcw', False) if result else False
                    tailgating_detected = result.get('tailgating', False) if result else False
                    vehicles_count = len(result.get('vehicles', [])) if result else 0
                    
                    status = ("COLLISION" if collision_detected else 
                             "NEAR_COLLISION" if near_collision_detected else
                             "FCW" if fcw_detected else
                             "TAILGATING" if tailgating_detected else "OK")
                    
                    print(f"[RoadObjectProcess] ✓ Frame {frame_idx}: {status} "
                          f"(vehicles={vehicles_count}, processed={frames_processed})")
                
            except multiprocessing.queues.Empty:
                consecutive_empty += 1
                if consecutive_empty > 100:
                    print(f"[RoadObjectProcess] WARNING: Queue empty for {consecutive_empty} attempts")
                    consecutive_empty = 0
                continue
            except Exception as e:
                print(f"[RoadObjectProcess] Error processing frame: {e}")
                import traceback
                traceback.print_exc()
    
    def calculate_ttc(self, track_id, current_bbox_area, frame_idx):
        """
        Calculate Time To Collision (TTC) based on bbox growth rate
        
        Returns: TTC in seconds, or None if cannot calculate
        """
        if track_id not in self.bbox_history:
            return None
        
        history = self.bbox_history[track_id]
        if len(history) < 5:  # Need at least 5 frames
            return None
        
        # Get recent history (last 1 second)
        recent_history = [h for h in history if frame_idx - h[0] <= 30]
        if len(recent_history) < 5:
            return None
        
        # Calculate size growth rate using linear regression
        frames = np.array([h[0] for h in recent_history])
        sizes = np.array([h[1] for h in recent_history])
        
        # Normalize frames to start at 0
        frames_norm = frames - frames[0]
        
        # Calculate derivative (size change per frame)
        if len(frames_norm) > 1:
            # Use polyfit for more stable derivative
            coeffs = np.polyfit(frames_norm, sizes, 1)
            size_change_per_frame = coeffs[0]
            
            # TTC = current_size / size_change_rate (in frames)
            # Convert to seconds
            if size_change_per_frame > 0.1:  # Growing
                ttc_frames = current_bbox_area / size_change_per_frame
                ttc_seconds = ttc_frames / self.FPS
                
                # Clamp to reasonable values
                if 0 < ttc_seconds < 30:  # Between 0 and 30 seconds
                    return ttc_seconds
        
        return None
    
    def calculate_relative_speed(self, track_id, current_center, frame_idx):
        """
        Calculate relative speed using vector displacement
        
        Returns: (speed_magnitude, direction_vector, is_approaching)
        """
        if track_id not in self.bbox_history:
            return None, None, False
        
        history = self.bbox_history[track_id]
        if len(history) < 3:
            return None, None, False
        
        # Get positions over last 10 frames
        recent_positions = [(h[0], h[2]) for h in history if frame_idx - h[0] <= 10]
        if len(recent_positions) < 3:
            return None, None, False
        
        # Calculate displacement vectors
        displacements = []
        for i in range(1, len(recent_positions)):
            frame_diff = recent_positions[i][0] - recent_positions[i-1][0]
            if frame_diff == 0:
                continue
            
            pos_curr = np.array(recent_positions[i][1])
            pos_prev = np.array(recent_positions[i-1][1])
            displacement = pos_curr - pos_prev
            
            # Speed in pixels per frame
            speed = np.linalg.norm(displacement) / frame_diff
            displacements.append((speed, displacement))
        
        if not displacements:
            return None, None, False
        
        # Average speed and direction
        avg_speed = np.mean([d[0] for d in displacements])
        avg_direction = np.mean([d[1] for d in displacements], axis=0)
        
        # Check if approaching (moving toward bottom-center of frame)
        # Positive y direction = approaching (moving down in frame)
        is_approaching = avg_direction[1] > 0  # Moving down = approaching
        
        return avg_speed, avg_direction, is_approaching
    
    def is_vehicle_centered(self, center_x, frame_width):
        """
        Check if vehicle is in the center portion of the frame
        (not on the edges/sides)
        
        Returns: True if vehicle is centered
        """
        # Calculate normalized position (0.0 = left edge, 1.0 = right edge)
        norm_x = center_x / frame_width
        
        # Check if in center portion (e.g., between 0.35 and 0.65)
        return self.FCW_CENTER_THRESHOLD < norm_x < (1.0 - self.FCW_CENTER_THRESHOLD)
    
    def check_and_update_tracker(self, tracker_dict, grace_dict, track_id, 
                                 condition_met, frame_idx, tracker_name):
        """
        Unified tracker management with grace period
        
        Returns: (is_tracked, duration_frames)
        """
        if condition_met:
            # Condition met - update tracker
            if track_id not in tracker_dict:
                tracker_dict[track_id] = {
                    'start_frame': frame_idx,
                    'duration_frames': 0
                }
            
            duration = frame_idx - tracker_dict[track_id]['start_frame']
            tracker_dict[track_id]['duration_frames'] = duration
            
            # Reset grace period
            if track_id in grace_dict:
                del grace_dict[track_id]
            
            return True, duration
        
        else:
            # Condition not met - start grace period
            if track_id in tracker_dict:
                if track_id not in grace_dict:
                    grace_dict[track_id] = 0
                
                grace_dict[track_id] += 1
                
                # Keep tracker during grace period
                if grace_dict[track_id] <= self.GRACE_PERIOD_FRAMES:
                    duration = frame_idx - tracker_dict[track_id]['start_frame']
                    return True, duration
                
                # Grace period expired - delete tracker
                del tracker_dict[track_id]
                del grace_dict[track_id]
            
            return False, 0
    
    def check_flag_with_confirmation(self, flag_type, track_id, condition_met, 
                                    min_duration_frames, current_duration):
        """
        Check if flag should be set with confirmation and hysteresis
        
        Returns: bool - whether flag should be active
        """
        # Check if in cooldown
        if track_id in self.flag_cooldowns[flag_type]:
            cooldown_frames = self.flag_cooldowns[flag_type][track_id]
            if cooldown_frames < self.HYSTERESIS_FRAMES:
                # Still in cooldown, update counter
                self.flag_cooldowns[flag_type][track_id] += 1
                return False
            else:
                # Cooldown complete
                del self.flag_cooldowns[flag_type][track_id]
        
        # Check condition
        if condition_met and current_duration >= min_duration_frames:
            # Increment confirmation counter
            if track_id not in self.flag_confirmations[flag_type]:
                self.flag_confirmations[flag_type][track_id] = 0
            
            self.flag_confirmations[flag_type][track_id] += 1
            
            # Check if confirmed
            if self.flag_confirmations[flag_type][track_id] >= self.CONFIRMATION_FRAMES:
                return True
        
        else:
            # Condition not met or duration too short
            if track_id in self.flag_confirmations[flag_type]:
                # Was being tracked, now start cooldown
                if self.flag_confirmations[flag_type][track_id] >= self.CONFIRMATION_FRAMES:
                    # Was confirmed, now entering cooldown
                    self.flag_cooldowns[flag_type][track_id] = 0
                
                # Reset confirmation
                del self.flag_confirmations[flag_type][track_id]
        
        return False
    
    def process_frame(self, frame, frame_idx, timestamp_ms):
        """Process with TTC, relative speed, and intelligent FCW"""
        if not self.model:
            return {
                'vehicles': [], 'warnings': [], 
                'collision_warning': False, 'near_collision': False,
                'tailgating': False, 'collision': False, 'fcw': False
            }
        
        result_data = {
            'vehicles': [], 'warnings': [],
            'collision_warning': False, 'near_collision': False,
            'tailgating': False, 'collision': False, 'fcw': False
        }
        
        try:
            # Get thresholds from config
            TAILGATING_THRESHOLD = self.config.model.TAILGATING_BBOX_THRESHOLD  # 20%
            NEAR_COLLISION_THRESHOLD = self.config.model.NEAR_COLLISION_BBOX_THRESHOLD  # 40%
            COLLISION_THRESHOLD = self.config.model.COLLISION_BBOX_THRESHOLD  # 55%
            
            TAILGATING_SIZE_RATIO = self.config.model.TAILGATING_SIZE_RATIO  # 1.30
            NEAR_COLLISION_SIZE_RATIO = self.config.model.NEAR_COLLISION_SIZE_RATIO  # 1.40
            COLLISION_SIZE_RATIO = self.config.model.COLLISION_SIZE_RATIO  # 1.55
            
            # Run YOLO tracking
            results = self.model.track(
                frame,
                persist=True,
                classes=self.config.model.VEHICLE_CLASSES,
                conf=self.config.model.VEHICLE_CONF,
                verbose=False
            )
            
            vehicles = []
            warnings = []
            frame_area = frame.shape[0] * frame.shape[1]
            frame_height, frame_width = frame.shape[:2]
            
            if results[0].boxes.data is not None and len(results[0].boxes) > 0:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                confidences = results[0].boxes.conf.cpu().numpy()
                class_ids = results[0].boxes.cls.int().cpu().tolist()
                
                if results[0].boxes.id is not None:
                    track_ids = results[0].boxes.id.int().cpu().tolist()
                else:
                    track_ids = list(range(len(boxes)))
                
                # EXTENSIVE DEBUG: Log all detected vehicles at frame start
                total_vehicles = len(boxes)
                if frame_idx % 10 == 0 or total_vehicles > 3:  # Debug every 10 frames or if many vehicles
                    print(f"\n[RoadObject DEBUG] Frame {frame_idx}: {total_vehicles} vehicles detected")
                    print(f"  Frame size: {frame_width}x{frame_height} (area: {frame_area} pixels)")
                    print(f"  Thresholds: COLLISION>={COLLISION_THRESHOLD}%, NEAR>={NEAR_COLLISION_THRESHOLD}%, TAIL>={TAILGATING_THRESHOLD}%")
                
                # Find the closest vehicle (largest bbox) - only check warnings for closest vehicle when many are present
                closest_vehicle_id = None
                closest_vehicle_bbox_percentage = 0
                vehicle_bbox_map = {}  # track_id -> bbox_percentage
                
                for box, conf, cls_id, track_id in zip(boxes, confidences, class_ids, track_ids):
                    x1, y1, x2, y2 = map(int, box)
                    bbox_area = (x2 - x1) * (y2 - y1)
                    bbox_area_percentage = (bbox_area / frame_area) * 100
                    vehicle_bbox_map[track_id] = bbox_area_percentage
                    
                    if bbox_area_percentage > closest_vehicle_bbox_percentage:
                        closest_vehicle_bbox_percentage = bbox_area_percentage
                        closest_vehicle_id = track_id
                
                if total_vehicles > 3 and closest_vehicle_id:
                    print(f"  [MANY VEHICLES] Closest vehicle: ID {closest_vehicle_id} ({closest_vehicle_bbox_percentage:.2f}%)")
                
                for box, conf, cls_id, track_id in zip(boxes, confidences, class_ids, track_ids):
                    x1, y1, x2, y2 = map(int, box)
                    center_x = (x1 + x2) // 2
                    center_y = (y1 + y2) // 2
                    bbox_area = (x2 - x1) * (y2 - y1)
                    bbox_area_percentage = (bbox_area / frame_area) * 100
                    
                    class_name = results[0].names[cls_id]
                    
                    # Initialize or update history
                    if track_id not in self.bbox_history:
                        self.bbox_history[track_id] = deque(maxlen=self.TTC_HISTORY_FRAMES)
                    
                    self.bbox_history[track_id].append((frame_idx, bbox_area, (center_x, center_y), timestamp_ms))
                    
                    # Calculate smoothed size ratio
                    size_change_ratio = 1.0
                    if len(self.bbox_history[track_id]) > 1:
                        past_sizes = [h[1] for h in list(self.bbox_history[track_id])[:-1]]
                        if len(past_sizes) >= self.SMOOTH_FRAMES // 2:
                            avg_past_size = np.mean(past_sizes[-self.SMOOTH_FRAMES:])
                            if avg_past_size > 0:
                                size_change_ratio = bbox_area / avg_past_size
                    
                    # Calculate TTC
                    ttc = self.calculate_ttc(track_id, bbox_area, frame_idx)
                    
                    # Calculate relative speed
                    rel_speed, direction, is_approaching = self.calculate_relative_speed(
                        track_id, (center_x, center_y), frame_idx
                    )
                    
                    # Check if vehicle is centered
                    is_centered = self.is_vehicle_centered(center_x, frame_width)
                    
                    vehicle_data = {
                        'id': track_id,
                        'class_name': class_name,
                        'bbox': (x1, y1, x2, y2),
                        'center': (center_x, center_y),
                        'area': bbox_area,
                        'bbox_percentage': bbox_area_percentage,
                        'size_change_ratio': size_change_ratio,
                        'confidence': float(conf),
                        'ttc': ttc,
                        'relative_speed': rel_speed,
                        'is_approaching': is_approaching,
                        'is_centered': is_centered
                    }
                    
                    # ========== DETECTION LOGIC WITH TTC AND SPEED ==========
                    # IMPORTANT: When many vehicles are present, only check warnings for closest vehicle
                    # This prevents false positives from multiple distant vehicles
                    is_closest_vehicle = (closest_vehicle_id == track_id)
                    skip_warnings = (total_vehicles > 3 and not is_closest_vehicle)
                    
                    # EXTENSIVE DEBUG: Log all vehicle detections
                    debug_info = []
                    debug_info.append(f"Frame {frame_idx} Vehicle {track_id} ({class_name}):")
                    debug_info.append(f"  bbox={bbox_area_percentage:.2f}% (threshold: coll={COLLISION_THRESHOLD}%, near={NEAR_COLLISION_THRESHOLD}%, tail={TAILGATING_THRESHOLD}%)")
                    debug_info.append(f"  size_ratio={size_change_ratio:.2f} (need: coll={self.config.model.COLLISION_SIZE_RATIO:.2f}, near={NEAR_COLLISION_SIZE_RATIO:.2f}, tail={TAILGATING_SIZE_RATIO:.2f})")
                    debug_info.append(f"  TTC={ttc:.2f}s" if ttc else "  TTC=None")
                    debug_info.append(f"  rel_speed={rel_speed:.2f}px/f" if rel_speed else "  rel_speed=None")
                    debug_info.append(f"  centered={is_centered}, approaching={is_approaching}")
                    debug_info.append(f"  center=({center_x:.0f},{center_y:.0f}), bbox=({x1},{y1},{x2},{y2})")
                    debug_info.append(f"  is_closest={is_closest_vehicle}, total_vehicles={total_vehicles}, skip_warnings={skip_warnings}")
                    
                    # 1. COLLISION: Imminent impact (TTC < 1.5s OR bbox > 55%)
                    # Skip warning checks if many vehicles and this is not the closest one
                    ttc_collision = (ttc is not None and ttc < self.TTC_CRITICAL)
                    bbox_collision = (bbox_area_percentage >= COLLISION_THRESHOLD)
                    collision_condition = ttc_collision or bbox_collision
                    
                    debug_info.append(f"  COLLISION CHECK:")
                    debug_info.append(f"    TTC<{self.TTC_CRITICAL}s: {ttc_collision} (TTC={ttc:.2f}s)" if ttc else f"    TTC<{self.TTC_CRITICAL}s: False (TTC=None)")
                    debug_info.append(f"    bbox>={COLLISION_THRESHOLD}%: {bbox_collision} (bbox={bbox_area_percentage:.2f}%)")
                    debug_info.append(f"    COLLISION CONDITION: {collision_condition}")
                    if skip_warnings:
                        debug_info.append(f"    ⚠️ SKIPPING: Not closest vehicle (many vehicles detected)")
                        collision_condition = False  # Skip collision check for non-closest vehicles when many are present
                    
                    is_collision, collision_duration = self.check_and_update_tracker(
                        self.collision_duration_tracker,
                        self.tracker_grace_periods['collision'],
                        track_id,
                        collision_condition,
                        frame_idx,
                        'collision'
                    )
                    
                    debug_info.append(f"    tracker_active: {is_collision}, duration: {collision_duration}f (need {self.COLLISION_MIN_DURATION_FRAMES}f)")
                    
                    if self.check_flag_with_confirmation(
                        'collision', track_id, is_collision,
                        self.COLLISION_MIN_DURATION_FRAMES, collision_duration
                    ):
                        result_data['collision'] = True
                        ttc_str = f"{ttc:.1f}s" if ttc else "N/A"
                        print(f"[RoadObject] ⚠️ COLLISION TRIGGERED: ID:{track_id}, duration={collision_duration}f, "
                              f"bbox={bbox_area_percentage:.1f}%, TTC={ttc_str}")
                    
                    if collision_condition or is_collision or bbox_area_percentage > 30:
                        print("\n".join(debug_info))
                    
                    # 2. NEAR COLLISION: Close approach (TTC 1.5-3.5s OR bbox 40-55%)
                    # STRICTER: Must meet ALL conditions to reduce false positives with many vehicles
                    ttc_near = (ttc is not None and self.TTC_CRITICAL <= ttc < self.TTC_WARNING)
                    bbox_in_range = (NEAR_COLLISION_THRESHOLD <= bbox_area_percentage < COLLISION_THRESHOLD)
                    size_growing = (size_change_ratio >= NEAR_COLLISION_SIZE_RATIO)
                    # Require BOTH bbox in range AND size growing (not just one)
                    near_collision_condition = ttc_near or (bbox_in_range and size_growing)
                    
                    debug_info.append(f"  NEAR COLLISION CHECK:")
                    debug_info.append(f"    TTC {self.TTC_CRITICAL}-{self.TTC_WARNING}s: {ttc_near} (TTC={ttc:.2f}s)" if ttc else f"    TTC {self.TTC_CRITICAL}-{self.TTC_WARNING}s: False (TTC=None)")
                    debug_info.append(f"    bbox {NEAR_COLLISION_THRESHOLD}-{COLLISION_THRESHOLD}%: {bbox_in_range} (bbox={bbox_area_percentage:.2f}%)")
                    debug_info.append(f"    size_ratio>={NEAR_COLLISION_SIZE_RATIO}: {size_growing} (ratio={size_change_ratio:.2f})")
                    debug_info.append(f"    NEAR COLLISION CONDITION: {near_collision_condition} (need: TTC OR (bbox AND size))")
                    if skip_warnings:
                        debug_info.append(f"    ⚠️ SKIPPING: Not closest vehicle (many vehicles detected)")
                        near_collision_condition = False  # Skip near collision check for non-closest vehicles
                    
                    is_near_collision, near_collision_duration = self.check_and_update_tracker(
                        self.near_collision_duration_tracker,
                        self.tracker_grace_periods['near_collision'],
                        track_id,
                        near_collision_condition,
                        frame_idx,
                        'near_collision'
                    )
                    
                    debug_info.append(f"    tracker_active: {is_near_collision}, duration: {near_collision_duration}f (need {self.NEAR_COLLISION_MIN_DURATION_FRAMES}f)")
                    
                    if self.check_flag_with_confirmation(
                        'near_collision', track_id, is_near_collision,
                        self.NEAR_COLLISION_MIN_DURATION_FRAMES, near_collision_duration
                    ):
                        result_data['near_collision'] = True
                        ttc_str = f"{ttc:.1f}s" if ttc else "N/A"
                        print(f"[RoadObject] ⚠️ NEAR COLLISION TRIGGERED: ID:{track_id}, duration={near_collision_duration}f, "
                              f"bbox={bbox_area_percentage:.1f}%, TTC={ttc_str}, size_ratio={size_change_ratio:.2f}")
                    
                    # Print debug info if near collision condition is true or vehicle is large
                    if near_collision_condition or is_near_collision or bbox_area_percentage > 25:
                        if not collision_condition:  # Don't print twice if already printed above
                            print("\n".join(debug_info))
                    
                    # 3. TAILGATING: Following too close (TTC 4-6s, bbox 15-30%, sustained)
                    tailgating_condition = (
                        (ttc is not None and self.TTC_WARNING <= ttc < self.TTC_TAILGATING) or
                        (TAILGATING_THRESHOLD <= bbox_area_percentage < NEAR_COLLISION_THRESHOLD and
                         size_change_ratio >= TAILGATING_SIZE_RATIO)
                    )
                    
                    is_tailgating, tailgating_duration = self.check_and_update_tracker(
                        self.tailgating_duration_tracker,
                        self.tracker_grace_periods['tailgating'],
                        track_id,
                        tailgating_condition,
                        frame_idx,
                        'tailgating'
                    )
                    
                    if self.check_flag_with_confirmation(
                        'tailgating', track_id, is_tailgating,
                        self.TAILGATING_MIN_DURATION_FRAMES, tailgating_duration
                    ):
                        result_data['tailgating'] = True
                        ttc_str = f"{ttc:.1f}s" if ttc else "N/A"
                        print(f"[RoadObject] TAILGATING: ID:{track_id}, duration={tailgating_duration}f, "
                              f"bbox={bbox_area_percentage:.1f}%, TTC={ttc_str}")
                    
                    # 4. FCW: Forward Collision Warning
                    # ENHANCED: Only for centered, approaching vehicles with low TTC
                    fcw_condition = (
                        is_centered and  # Vehicle must be in center of frame
                        is_approaching and  # Vehicle must be approaching
                        (rel_speed is not None and rel_speed >= self.FCW_MIN_APPROACH_SPEED) and  # Sufficient approach speed
                        (
                            (ttc is not None and ttc < self.TTC_WARNING) or  # Low TTC
                            (bbox_area_percentage >= NEAR_COLLISION_THRESHOLD)  # Or large bbox
                        )
                    )
                    
                    is_fcw, fcw_duration = self.check_and_update_tracker(
                        self.fcw_duration_tracker,
                        self.tracker_grace_periods['fcw'],
                        track_id,
                        fcw_condition,
                        frame_idx,
                        'fcw'
                    )
                    
                    if self.check_flag_with_confirmation(
                        'fcw', track_id, is_fcw,
                        self.FCW_MIN_DURATION_FRAMES, fcw_duration
                    ):
                        result_data['fcw'] = True
                        ttc_str = f"{ttc:.1f}s" if ttc else "N/A"
                        speed_str = f"{rel_speed:.1f}px/f" if rel_speed else "N/A"
                        print(f"[RoadObject] FCW: ID:{track_id}, duration={fcw_duration}f, "
                              f"bbox={bbox_area_percentage:.1f}%, TTC={ttc_str}, speed={speed_str}, "
                              f"centered={is_centered}, approaching={is_approaching}")
                    
                    vehicles.append(vehicle_data)
                
                # EXTENSIVE DEBUG: Summary at end of frame
                if frame_idx % 30 == 0 or len(vehicles) > 3:
                    active_warnings = []
                    if result_data['collision']:
                        active_warnings.append("COLLISION")
                    if result_data['near_collision']:
                        active_warnings.append("NEAR_COLLISION")
                    if result_data['tailgating']:
                        active_warnings.append("TAILGATING")
                    if result_data['fcw']:
                        active_warnings.append("FCW")
                    
                    warning_str = ", ".join(active_warnings) if active_warnings else "NONE"
                    print(f"[RoadObject SUMMARY] Frame {frame_idx}: {len(vehicles)} vehicles, warnings: {warning_str}")
                
                # Set collision warning flag if any warning is active
                if (result_data['collision'] or result_data['near_collision'] or 
                    result_data['tailgating'] or result_data['fcw']):
                    result_data['collision_warning'] = True
            
            result_data['vehicles'] = vehicles
            result_data['warnings'] = warnings
        
        except Exception as e:
            print(f"[RoadObjectProcess] Processing error: {e}")
            import traceback
            traceback.print_exc()
        
        return result_data
