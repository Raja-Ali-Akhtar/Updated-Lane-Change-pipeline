"""
Traffic Congestion Detection Process
Detects and classifies traffic conditions from roadside dashcam footage using vehicle tracking.

Features:
- ROI filtering (focuses on active road area)
- Track residence time analysis
- Traffic state classification (FREE_FLOW, LIGHT_TRAFFIC, MODERATE_CONGESTION, HEAVY_CONGESTION)
- State machine with temporal filtering (prevents flickering)
- Event triggering on state changes
"""
import multiprocessing
import cv2
import numpy as np
import time
import os
import sys
from ultralytics import YOLO
from collections import deque, defaultdict
from enum import Enum
from datetime import datetime

# Ensure we can import config
if __name__ != "__main__":
    parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)


class TrafficState(Enum):
    """Traffic state classifications"""
    FREE_FLOW = "FREE_FLOW"
    LIGHT_TRAFFIC = "LIGHT_TRAFFIC"
    MODERATE_CONGESTION = "MODERATE_CONGESTION"
    HEAVY_CONGESTION = "HEAVY_CONGESTION"


class ROIManager:
    """
    Defines and manages the Region of Interest for traffic analysis
    """
    def __init__(self, frame_width, frame_height, config):
        """
        Args:
            frame_width: Video frame width in pixels
            frame_height: Video frame height in pixels
            config: Configuration object
        """
        self.frame_width = frame_width
        self.frame_height = frame_height

        # ROI boundaries (configurable)
        self.horizontal_margin = config.model.ROI_HORIZONTAL_MARGIN
        self.top_margin = config.model.ROI_TOP_MARGIN

        self.x1 = int(frame_width * self.horizontal_margin)
        self.x2 = int(frame_width * (1 - self.horizontal_margin))
        self.y1 = int(frame_height * self.top_margin)
        self.y2 = frame_height

        self.roi_area = (self.x2 - self.x1) * (self.y2 - self.y1)

    def is_in_roi(self, bbox):
        """
        Check if bounding box center is within ROI

        Args:
            bbox: (x1, y1, x2, y2) bounding box coordinates

        Returns:
            bool: True if center is in ROI
        """
        cx = (bbox[0] + bbox[2]) / 2
        cy = (bbox[1] + bbox[3]) / 2

        return (self.x1 <= cx <= self.x2 and
                self.y1 <= cy <= self.y2)

    def get_roi_bounds(self):
        """Returns ROI boundaries for visualization"""
        return (self.x1, self.y1, self.x2, self.y2)


class TrackResidenceAnalyzer:
    """
    Tracks vehicle residence time in ROI for congestion analysis
    """
    def __init__(self, grace_period=5.0):
        """
        Args:
            grace_period: Seconds to keep track data after vehicle leaves ROI
        """
        self.track_entry_times = {}  # {track_id: entry_timestamp}
        self.track_last_seen = {}    # {track_id: last_seen_timestamp}
        self.grace_period = grace_period

    def update(self, tracks_in_roi, current_timestamp):
        """
        Update tracking data with current frame information

        Args:
            tracks_in_roi: List of track IDs currently in ROI
            current_timestamp: Current frame timestamp (seconds)

        Returns:
            dict: {
                'residence_times': list of residence durations (seconds),
                'num_vehicles': count of active vehicles,
                'avg_residence': average residence time,
                'max_residence': maximum residence time
            }
        """
        current_track_ids = set(tracks_in_roi)

        # Register new tracks entering ROI
        for track_id in current_track_ids:
            if track_id not in self.track_entry_times:
                self.track_entry_times[track_id] = current_timestamp
            self.track_last_seen[track_id] = current_timestamp

        # Calculate residence times for active tracks
        residence_times = []
        for track_id in current_track_ids:
            if track_id in self.track_entry_times:
                duration = current_timestamp - self.track_entry_times[track_id]
                residence_times.append(duration)

        # Cleanup departed tracks after grace period
        departed_tracks = []
        for track_id in list(self.track_entry_times.keys()):
            if track_id not in current_track_ids:
                time_since_last_seen = current_timestamp - self.track_last_seen.get(track_id, current_timestamp)
                if time_since_last_seen > self.grace_period:
                    departed_tracks.append(track_id)

        for track_id in departed_tracks:
            del self.track_entry_times[track_id]
            del self.track_last_seen[track_id]

        # Calculate metrics
        num_vehicles = len(current_track_ids)
        avg_residence = sum(residence_times) / len(residence_times) if residence_times else 0.0
        max_residence = max(residence_times) if residence_times else 0.0

        return {
            'residence_times': residence_times,
            'num_vehicles': num_vehicles,
            'avg_residence': avg_residence,
            'max_residence': max_residence
        }

    def reset(self):
        """Clear all tracking data"""
        self.track_entry_times.clear()
        self.track_last_seen.clear()


class TrafficStateClassifier:
    """
    Classifies traffic state based on density and residence time
    """
    def __init__(self, roi_area, config):
        """
        Args:
            roi_area: Area of ROI in square pixels
            config: Configuration object
        """
        self.roi_area = roi_area
        self.config = config

        # Normalization area for density calculation
        self.normalization_area = 10000

    def filter_tracks(self, tracks):
        """
        Filter tracks based on quality criteria

        Args:
            tracks: List of track dicts with keys: id, bbox, confidence, bbox_area

        Returns:
            list: Filtered valid tracks
        """
        valid_tracks = []
        for track in tracks:
            # Filter by bounding box area (remove noise/far objects)
            if track.get('bbox_area', 0) < self.config.model.MIN_BBOX_AREA:
                continue

            # Filter by confidence score
            if track.get('confidence', 0) < self.config.model.MIN_CONFIDENCE:
                continue

            valid_tracks.append(track)

        return valid_tracks

    def calculate_density(self, num_vehicles):
        """
        Calculate normalized vehicle density

        Args:
            num_vehicles: Number of vehicles in ROI

        Returns:
            float: Normalized density (vehicles per normalization_area)
        """
        return (num_vehicles / self.roi_area) * self.normalization_area

    def classify(self, num_vehicles, avg_residence, max_residence):
        """
        Classify traffic state based on metrics

        Args:
            num_vehicles: Number of vehicles in ROI
            avg_residence: Average residence time (seconds)
            max_residence: Maximum residence time (seconds)

        Returns:
            tuple: (TrafficState, confidence_score, metrics_dict)
        """
        density = self.calculate_density(num_vehicles)

        # Edge case: Empty road
        if num_vehicles == 0:
            return TrafficState.FREE_FLOW, 1.0, {
                'density': 0.0,
                'avg_residence': 0.0,
                'reason': 'no_vehicles'
            }

        # Edge case: Single large vehicle (bus/truck stopped)
        # This prevents false congestion detection
        if num_vehicles == 1 and avg_residence > self.config.model.RESIDENCE_MODERATE:
            return TrafficState.LIGHT_TRAFFIC, 0.7, {
                'density': density,
                'avg_residence': avg_residence,
                'reason': 'single_stopped_vehicle'
            }

        # Classification logic
        metrics = {
            'density': density,
            'avg_residence': avg_residence,
            'max_residence': max_residence
        }

        # HEAVY_CONGESTION: Very long residence time
        if avg_residence >= self.config.model.RESIDENCE_HEAVY:
            confidence = min(avg_residence / 60.0, 1.0)  # Scale up to 60s
            metrics['reason'] = 'long_residence'
            return TrafficState.HEAVY_CONGESTION, confidence, metrics

        # MODERATE_CONGESTION: High density OR moderate residence
        if (density >= self.config.model.DENSITY_MODERATE or
            avg_residence >= self.config.model.RESIDENCE_MODERATE):
            confidence = 0.8
            if density >= self.config.model.DENSITY_MODERATE:
                metrics['reason'] = 'high_density'
            else:
                metrics['reason'] = 'moderate_residence'
            return TrafficState.MODERATE_CONGESTION, confidence, metrics

        # LIGHT_TRAFFIC: Medium density and medium residence
        if (density >= self.config.model.DENSITY_LIGHT or
            avg_residence >= self.config.model.RESIDENCE_LIGHT):
            confidence = 0.85
            metrics['reason'] = 'moderate_density_or_residence'
            return TrafficState.LIGHT_TRAFFIC, confidence, metrics

        # FREE_FLOW: Low density and short residence
        confidence = 0.9
        metrics['reason'] = 'low_density_and_residence'
        return TrafficState.FREE_FLOW, confidence, metrics


class CongestionStateMachine:
    """
    State machine with temporal filtering for robust state detection
    """
    def __init__(self, min_duration_frames, fps):
        """
        Args:
            min_duration_frames: Minimum frames to confirm state change
            fps: Video frame rate for time calculations
        """
        self.current_state = TrafficState.FREE_FLOW
        self.candidate_state = None
        self.candidate_duration = 0
        self.min_duration_frames = min_duration_frames
        self.fps = fps

        # History for analytics
        self.state_history = deque(maxlen=1800)  # 5 minutes at 6fps (adjust for 30fps: 9000)
        self.state_change_events = []

        # Timing
        self.current_state_start_time = time.time()
        self.frame_count = 0

    def update(self, detected_state, confidence, timestamp=None):
        """
        Update state machine with new detection

        Args:
            detected_state: TrafficState enum value
            confidence: Classification confidence (0-1)
            timestamp: Optional timestamp (uses current time if None)

        Returns:
            dict: {
                'current_state': current confirmed state,
                'state_changed': bool indicating if state just changed,
                'event': event dict if state changed, None otherwise
            }
        """
        if timestamp is None:
            timestamp = time.time()

        self.frame_count += 1
        self.state_history.append({
            'frame': self.frame_count,
            'detected_state': detected_state,
            'confirmed_state': self.current_state,
            'confidence': confidence,
            'timestamp': timestamp
        })

        state_changed = False
        event = None

        # If detected state matches current state, reset candidate
        if detected_state == self.current_state:
            self.candidate_state = None
            self.candidate_duration = 0
        else:
            # New candidate state detected
            if self.candidate_state != detected_state:
                # Different candidate, reset counter
                self.candidate_state = detected_state
                self.candidate_duration = 1
            else:
                # Same candidate, increment counter
                self.candidate_duration += 1

            # Check if candidate has been sustained long enough
            if self.candidate_duration >= self.min_duration_frames:
                # Confirm state change
                old_state = self.current_state
                self.current_state = self.candidate_state
                state_changed = True

                # Create event
                event = self._create_event(
                    old_state=old_state,
                    new_state=self.current_state,
                    timestamp=timestamp,
                    confidence=confidence
                )

                self.state_change_events.append(event)
                self.current_state_start_time = timestamp

                # Reset candidate tracking
                self.candidate_state = None
                self.candidate_duration = 0

        return {
            'current_state': self.current_state,
            'state_changed': state_changed,
            'event': event,
            'candidate_state': self.candidate_state,
            'candidate_progress': self.candidate_duration / self.min_duration_frames if self.min_duration_frames > 0 else 0
        }

    def _create_event(self, old_state, new_state, timestamp, confidence):
        """Create state change event dictionary"""
        duration_in_prev_state = timestamp - self.current_state_start_time

        return {
            'timestamp': timestamp,
            'datetime': datetime.fromtimestamp(timestamp).isoformat(),
            'old_state': old_state.value,
            'new_state': new_state.value,
            'confidence': confidence,
            'duration_in_previous_state': duration_in_prev_state,
            'frame_number': self.frame_count
        }

    def get_state_statistics(self):
        """
        Get statistical summary of state history

        Returns:
            dict: Statistics about state distribution
        """
        if not self.state_history:
            return {}

        state_counts = defaultdict(int)
        for entry in self.state_history:
            state_counts[entry['confirmed_state'].value] += 1

        total = len(self.state_history)

        return {
            'total_frames_analyzed': total,
            'state_distribution': {
                state: count / total for state, count in state_counts.items()
            },
            'total_state_changes': len(self.state_change_events),
            'current_state_duration': time.time() - self.current_state_start_time
        }


class TrafficCongestionDetectionProcess(multiprocessing.Process):
    """
    Main process integrating all components for traffic congestion detection
    """

    def __init__(self, input_queue, results_container, stop_event, config, skip_frames=0, init_flag=None):
        super().__init__(daemon=True, name="TrafficCongestionDetectionProcess")
        self.input_queue = input_queue
        self.results = results_container
        self.stop_event = stop_event
        self.config = config
        self.skip_frames = skip_frames
        self.frame_counter = 0
        self.model = None
        self.last_result = None
        self.init_flag = init_flag  # Shared flag to signal initialization complete

        # Frame dimensions (will be set from first frame)
        self.frame_width = config.model.FRAME_WIDTH
        self.frame_height = config.model.FRAME_HEIGHT

        # FPS (for state machine timing)
        self.fps = config.performance.VIDEO_FPS

        # Initialize components (will be done after getting first frame)
        self.roi_manager = None
        self.residence_analyzer = None
        self.classifier = None
        self.state_machine = None

        # Timing
        self.start_time = time.time()

    def initialize(self):
        """Initialize YOLO vehicle tracker and congestion detection components"""
        try:
            # Initialize YOLO model
            yolo_model_path = self.config.model.YOLO_MODEL_PATH
            if not os.path.isabs(yolo_model_path):
                script_dir = os.path.dirname(os.path.abspath(__file__))
                combined_system_dir = os.path.dirname(script_dir)
                yolo_model_path = os.path.join(combined_system_dir, yolo_model_path)

            self.model = YOLO(yolo_model_path)
            print(f"[TrafficCongestionProcess] ✓ YOLO vehicle tracker initialized from: {yolo_model_path}")

            # Signal initialization complete
            if self.init_flag is not None:
                self.init_flag.value = 1
                print("[TrafficCongestionProcess] Initialization complete - flag set")

        except Exception as e:
            print(f"[TrafficCongestionProcess] ✗ Initialization failed: {e}")
            if self.init_flag is not None:
                self.init_flag.value = -1

    def initialize_components(self, frame_width, frame_height):
        """Initialize congestion detection components with frame dimensions"""
        self.frame_width = frame_width
        self.frame_height = frame_height

        # Initialize ROI manager
        self.roi_manager = ROIManager(frame_width, frame_height, self.config)

        # Initialize residence analyzer
        self.residence_analyzer = TrackResidenceAnalyzer(
            grace_period=self.config.model.GRACE_PERIOD_SECONDS
        )

        # Initialize traffic state classifier
        self.classifier = TrafficStateClassifier(
            roi_area=self.roi_manager.roi_area,
            config=self.config
        )

        # Initialize state machine
        # Calculate min_duration_frames based on FPS
        min_duration_seconds = 15.0  # 15 seconds to confirm state change
        min_duration_frames = int(min_duration_seconds * self.fps)

        self.state_machine = CongestionStateMachine(
            min_duration_frames=min_duration_frames,
            fps=self.fps
        )

        print(f"[TrafficCongestionProcess] ✓ Congestion detection components initialized")
        print(f"  Frame size: {frame_width}x{frame_height}")
        print(f"  ROI: ({self.roi_manager.x1}, {self.roi_manager.y1}) to ({self.roi_manager.x2}, {self.roi_manager.y2})")
        print(f"  ROI area: {self.roi_manager.roi_area} px²")
        print(f"  State change requires: {min_duration_frames} frames ({min_duration_seconds}s at {self.fps}fps)")

    def run(self):
        """Main detection loop"""
        try:
            self.initialize()
            print("[TrafficCongestionProcess] Process started and initialized")
        except Exception as e:
            print(f"[TrafficCongestionProcess] Initialization error: {e}")
            import traceback
            traceback.print_exc()
            return

        frames_processed = 0
        consecutive_empty = 0
        components_initialized = False

        while not self.stop_event.is_set():
            try:
                item = self.input_queue.get(timeout=0.1)
                consecutive_empty = 0
                if item is None:
                    print(f"[TrafficCongestionProcess] Received None, shutting down. Processed {frames_processed} frames")
                    break

                frame, frame_idx, timestamp_ms = item
                frames_processed += 1

                # Initialize components on first frame
                if not components_initialized:
                    h, w = frame.shape[:2]
                    self.initialize_components(w, h)
                    components_initialized = True

                # Frame skipping logic
                if self.skip_frames > 0 and self.frame_counter % (self.skip_frames + 1) != 0:
                    if self.last_result is not None:
                        self.results.update_traffic_congestion(self.last_result, frame_idx)
                    self.frame_counter += 1
                    continue

                result = self.process_frame(frame, frame_idx, timestamp_ms)
                self.last_result = result
                if result:
                    self.results.update_traffic_congestion(result, frame_idx)
                self.frame_counter += 1

                # Debug logging
                if frame_idx % 30 == 0:
                    current_state = result.get('confirmed_state', 'N/A') if result else 'N/A'
                    num_vehicles = result.get('metrics', {}).get('num_vehicles', 0) if result else 0
                    avg_residence = result.get('metrics', {}).get('avg_residence', 0.0) if result else 0.0
                    density = result.get('metrics', {}).get('density', 0.0) if result else 0.0

                    print(f"[TrafficCongestionProcess] ✓ Frame {frame_idx}: State={current_state}, "
                          f"vehicles={num_vehicles}, density={density:.1f}, avg_residence={avg_residence:.1f}s")

            except multiprocessing.queues.Empty:
                consecutive_empty += 1
                if consecutive_empty > 100:
                    print(f"[TrafficCongestionProcess] WARNING: Queue empty for {consecutive_empty} attempts")
                    consecutive_empty = 0
                continue
            except Exception as e:
                print(f"[TrafficCongestionProcess] Error processing frame: {e}")
                import traceback
                traceback.print_exc()

    def process_frame(self, frame, frame_idx, timestamp_ms):
        """
        Process single frame with tracked vehicles

        Returns:
            dict: Analysis results including state, metrics, and events
        """
        if not self.model or not self.roi_manager:
            return None

        # Convert timestamp from milliseconds to seconds
        timestamp = timestamp_ms / 1000.0

        try:
            # Run YOLO tracking
            results = self.model.track(
                frame,
                persist=True,
                classes=self.config.model.VEHICLE_CLASSES,
                conf=self.config.model.VEHICLE_CONF,
                verbose=False
            )

            tracks = []
            tracks_in_roi = []
            track_ids_in_roi = []

            if results[0].boxes.data is not None and len(results[0].boxes) > 0:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                confidences = results[0].boxes.conf.cpu().numpy()
                class_ids = results[0].boxes.cls.int().cpu().tolist()

                if results[0].boxes.id is not None:
                    track_ids = results[0].boxes.id.int().cpu().tolist()
                else:
                    track_ids = list(range(len(boxes)))

                for box, conf, cls_id, track_id in zip(boxes, confidences, class_ids, track_ids):
                    x1, y1, x2, y2 = map(int, box)
                    bbox_area = (x2 - x1) * (y2 - y1)
                    class_name = results[0].names[cls_id]

                    track = {
                        'id': track_id,
                        'bbox': (x1, y1, x2, y2),
                        'confidence': float(conf),
                        'class_name': class_name,
                        'bbox_area': bbox_area
                    }

                    tracks.append(track)

                    # Check if in ROI
                    if self.roi_manager.is_in_roi((x1, y1, x2, y2)):
                        tracks_in_roi.append(track)
                        track_ids_in_roi.append(track_id)

            # Filter by quality (confidence, size)
            valid_tracks = self.classifier.filter_tracks(tracks_in_roi)
            valid_track_ids = [t['id'] for t in valid_tracks]

            # Update residence time analysis
            residence_data = self.residence_analyzer.update(
                tracks_in_roi=valid_track_ids,
                current_timestamp=timestamp
            )

            # Classify traffic state
            state, confidence, metrics = self.classifier.classify(
                num_vehicles=residence_data['num_vehicles'],
                avg_residence=residence_data['avg_residence'],
                max_residence=residence_data['max_residence']
            )

            # Update state machine
            state_result = self.state_machine.update(
                detected_state=state,
                confidence=confidence,
                timestamp=timestamp
            )

            # Compile results
            result = {
                'frame_number': frame_idx,
                'timestamp': timestamp,
                'detected_state': state.value,
                'confirmed_state': state_result['current_state'].value,
                'state_changed': state_result['state_changed'],
                'event': state_result['event'],
                'confidence': confidence,
                'metrics': {
                    **residence_data,
                    **metrics,
                    'tracks_detected': len(tracks),
                    'tracks_in_roi': len(tracks_in_roi),
                    'tracks_valid': len(valid_tracks)
                },
                'candidate_info': {
                    'candidate_state': state_result['candidate_state'].value if state_result['candidate_state'] else None,
                    'progress': state_result['candidate_progress']
                },
                'vehicles': valid_tracks,
                'roi_bounds': self.roi_manager.get_roi_bounds()
            }

            # Log state changes
            if state_result['state_changed']:
                event = state_result['event']
                print(f"[TrafficCongestionProcess] 🚦 STATE CHANGED: {event['old_state']} → {event['new_state']} "
                      f"at frame {frame_idx} (confidence: {confidence:.2f})")

            return result

        except Exception as e:
            print(f"[TrafficCongestionProcess] Processing error: {e}")
            import traceback
            traceback.print_exc()
            return None
