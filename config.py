"""Enhanced Configuration with TTC, Speed, and Refinement Parameters"""
from dataclasses import dataclass
from typing import List

@dataclass
class ModelConfig:
    FACE_MODEL_PATH: str = "models/face_landmarker.task"
    YOLO_MODEL_PATH: str = "models/yolo11n.pt"
    PHONE_YOLOV8_PATH: str = "models/yolo11n.pt"
    PHONE_YOLOV8_CONF: float = 0.15  # Reduced from 0.3 to detect phones more easily
    
    # Frame dimensions (IMPORTANT: Set these to match your actual video resolution)
    FRAME_WIDTH: int = 640
    FRAME_HEIGHT: int = 480
    
    # Detection confidence thresholds
    TRAFFIC_LIGHT_CONF: float = 0.50
    VEHICLE_CONF: float = 0.25  # Reduced from 0.50 to detect more vehicles
    MIN_CONFIDENCE: float = 0.25  # Reduced from 0.5 - minimum confidence for congestion tracking
    VEHICLE_CLASSES: List[int] = None  # [2, 3, 5, 7] = car, motorcycle, bus, truck
    
    # ENHANCED: Bbox thresholds (ADJUSTED for 480x270 frame size - stricter to reduce false positives)
    # For 480x270: frame area = 129,600 pixels
    # These thresholds are more conservative to prevent false positives with many vehicles
    TAILGATING_BBOX_THRESHOLD: float = 20.0  # 18% → 20% - vehicle must be larger to trigger
    NEAR_COLLISION_BBOX_THRESHOLD: float = 40.0  # 35% → 40% - much larger threshold for near collision
    COLLISION_BBOX_THRESHOLD: float = 55.0  # 50% → 55% - vehicle must fill more than half frame
    
    # ENHANCED: Size change thresholds (INCREASED for stability - higher to reduce false positives)
    TAILGATING_SIZE_RATIO: float = 1.30  # was 1.25, now 1.30 to require more growth
    NEAR_COLLISION_SIZE_RATIO: float = 1.40  # was 1.35, now 1.40 to require more growth
    COLLISION_SIZE_RATIO: float = 1.55  # was 1.5, now 1.55 to require more growth
    
    # NEW: TTC (Time To Collision) thresholds in seconds (ADJUSTED to reduce false positives)
    TTC_CRITICAL: float = 1.5  # Collision imminent (lowered from 2.0 to be more strict)
    TTC_WARNING: float = 3.5  # FCW threshold (lowered from 4.0)
    TTC_TAILGATING: float = 5.5  # Tailgating threshold (lowered from 6.0)
    
    # NEW: FCW (Forward Collision Warning) parameters
    FCW_CENTER_THRESHOLD: float = 0.35  # Vehicle must be in center 70% of frame (0.35 from each edge)
    FCW_MIN_APPROACH_SPEED: float = 3.0  # Minimum approach speed in pixels/frame

    # FCW Speed-based detection parameters
    FCW_HIGH_SPEED_THRESHOLD: float = 50.0  # km/h - above this is considered high speed
    FCW_LOW_SPEED_THRESHOLD: float = 30.0  # km/h - below this is considered low speed
    FCW_HIGH_SPEED_PROXIMITY_THRESHOLD: float = 0.15  # 15% of detection box size - proximity for high speed
    FCW_DISTANCE_SMOOTHING_FRAMES: int = 10  # Smooth distance measurements over 10 frames
    FCW_MIN_CONFIDENCE: float = 0.25  # Reduced from 0.5 - minimum vehicle detection confidence for FCW

    # Traffic light - ENHANCED thresholds (INCREASED significantly to reduce false positives)
    COLOR_DETECTION_THRESHOLD: float = 8.0  # INCREASED from 5.0% to 8.0% - stricter red light detection
    MIN_COLOR_PIXELS: int = 30  # INCREASED from 20 to 30 - require more red pixels
    BLACK_PIXEL_THRESHOLD: int = 50  # HSV value threshold for black pixels
    
    # NEW: Temporal smoothing parameters (INCREASED to reduce false positives)
    SMOOTH_FRAMES: int = 20  # INCREASED from 15 to 20 (0.67 seconds at 30fps)
    CONFIRMATION_FRAMES: int = 8  # INCREASED from 5 to 8 - more frames needed before triggering
    GRACE_PERIOD_FRAMES: int = 15  # INCREASED from 10 to 15 - longer grace period
    HYSTERESIS_FRAMES: int = 45  # INCREASED from 30 to 45 - longer cooldown (1.5 seconds)
    
    # NEW: TTC calculation parameters
    TTC_HISTORY_FRAMES: int = 30  # History length for TTC calculation (1 second)
    
    # NEW: Speed calculation parameters
    SPEED_HISTORY_FRAMES: int = 10  # History length for speed calculation
    
    # NEW: Color smoothing
    COLOR_SMOOTH_FRAMES: int = 5  # Smooth color detection over 5 frames
    
    # NEW: Stop sign detection parameters
    STOP_SPEED_THRESHOLD: float = 2.0  # pixels/frame (~5 mph equivalent)
    STOP_PROXIMITY_THRESHOLD: float = 0.3  # Vehicle within 30% of frame height
    STOP_SIGN_MIN_BBOX: float = 3.0  # Minimum bbox percentage for stop sign

    # NEW: Traffic Congestion Detection Parameters
    # ROI (Region of Interest) configuration
    ROI_HORIZONTAL_MARGIN: float = 0.05  # 5% from each side
    ROI_TOP_MARGIN: float = 0.30  # 30% from top (ignore sky/far area)

    # Density thresholds (vehicles per 10000 px²)
    DENSITY_LIGHT: int = 15  # Light traffic threshold
    DENSITY_MODERATE: int = 30  # Moderate congestion threshold

    # Residence time thresholds (seconds)
    RESIDENCE_LIGHT: float = 10.0  # Light traffic residence time
    RESIDENCE_MODERATE: float = 20.0  # Moderate congestion residence time
    RESIDENCE_HEAVY: float = 30.0  # Heavy congestion residence time

    # Quality filters for congestion detection
    MIN_BBOX_AREA: int = 400  # Minimum valid detection area (pixels)
    GRACE_PERIOD_SECONDS: float = 5.0  # Grace period for track retention

    # State machine temporal filtering
    CONGESTION_STATE_MIN_DURATION_SECONDS: float = 15.0  # Minimum duration to confirm state change

    # NEW: Lane Change Detection Parameters (Ultra-Fast-Lane-Detection-v2)
    # Device for lane detection model
    UFLD_DEVICE: str = 'cuda:0'  # or 'cpu'

    # Model paths (UFLDv2 CULane)
    UFLD_CONFIG_PATH: str = 'Ultra-Fast-Lane-Detection-v2/configs/culane_res34.py'
    UFLD_CHECKPOINT_PATH: str = 'Ultra-Fast-Lane-Detection-v2/weights/culane_res34.pth'

    # Detection box parameters (for lane change detection)
    LANE_BOX_WIDTH_RATIO: float = 0.15  # Detection box width as ratio of frame width
    LANE_BOX_HEIGHT_RATIO: float = 0.15  # Detection box height as ratio of frame height
    LANE_BOTTOM_MARGIN_PX: int = 30  # Pixels from bottom of frame to place detection box

    # Temporal smoothing parameters
    LANE_SMOOTHING_WINDOW: int = 5  # Number of frames for temporal smoothing (lane change detection)
    LANE_CHANGE_THRESHOLD: int = 2  # Minimum consecutive frames to confirm lane change

    # Lane line smoothing parameters (for visual quality)
    LANE_HISTORY_WINDOW: int = 10  # Temporal smoothing history buffer size (reduced from 15 for faster response)
    LANE_SMOOTH_ALPHA: float = 0.4  # Smoothing factor (0.2=very smooth but slow, 0.4=balanced, 0.6=responsive)
    
    # Face detection thresholds
    EYE_AR_THRESH: float = 0.20  # Lowered from 0.25 to reduce false positives (lower = less sensitive)
    EYE_AR_CONSEC_FRAMES: int = 30  # Increased to 30 frames (~1.0 second at 30fps) - require sustained drowsiness
    BLINK_FRAMES: int = 3  # Frames for blink detection (3-29 frames = blinking, ≥30 = drowsy)
    YAWN_THRESH: float = 0.6
    YAWN_FRAMES: int = 2
    ROLL_THRESH_RIGHT: float = 18.0
    ROLL_THRESH_LEFT: float = 25.0
    PITCH_UP_THRESH: float = -0.01
    PITCH_DOWN_THRESH: float = 0.50

    # Facial landmark indices
    MOUTH_IDX: List[int] = None
    LEFT_EYE_IDX: List[int] = None
    RIGHT_EYE_IDX: List[int] = None
    NOSE_IDX: int = 1
    LEFT_EYE_CENTER_IDX: int = 33
    RIGHT_EYE_CENTER_IDX: int = 263

    def __post_init__(self):
        if self.MOUTH_IDX is None:
            self.MOUTH_IDX = [13, 14, 78, 308]
        if self.LEFT_EYE_IDX is None:
            self.LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]
        if self.RIGHT_EYE_IDX is None:
            self.RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]
        if self.VEHICLE_CLASSES is None:
            self.VEHICLE_CLASSES = [2, 3, 5, 7]  # car, motorcycle, bus, truck

@dataclass
class PerformanceConfig:
    QUEUE_SIZE: int = 5
    FACE_SKIP_FRAMES: int = 2
    PHONE_SKIP_FRAMES: int = 3
    TRAFFIC_SIGNAL_SKIP_FRAMES: int = 0
    TRAFFIC_CONGESTION_SKIP_FRAMES: int = 0  # NEW: Skip frames for traffic congestion detection
    LANE_CHANGE_SKIP_FRAMES: int = 0  # NEW: Skip frames for lane change detection

    # NEW: FPS for TTC calculation (should match your video FPS)
    VIDEO_FPS: float = 30.0

@dataclass
class UIConfig:
    ENABLE_VISUALIZATION: bool = True
    SHOW_DETECTION_BOXES: bool = True
    SHOW_STATUS_OVERLAY: bool = True
    
    # NEW: Display options for enhanced metrics
    SHOW_TTC: bool = True  # Display Time To Collision
    SHOW_SPEED: bool = True  # Display relative speed
    SHOW_CENTER_LINE: bool = True  # Show center zone for FCW

@dataclass
class Config:
    model: ModelConfig = None
    performance: PerformanceConfig = None
    ui: UIConfig = None

    def __post_init__(self):
        self.model = ModelConfig()
        self.performance = PerformanceConfig()
        self.ui = UIConfig()

config = Config()


# ============================================================================
# CONFIGURATION NOTES
# ============================================================================
"""
CRITICAL SETTINGS TO ADJUST:

1. FRAME_WIDTH and FRAME_HEIGHT:
   Set these to match your actual video resolution!
   Example: 640x480, 1280x720, 1920x1080, etc.

2. VIDEO_FPS:
   Set to your video's actual frame rate (usually 30)
   This is critical for accurate TTC calculation

3. Threshold Tuning:
   Start with these conservative values and tune based on your specific use case:
   
   - Too many false positives? INCREASE these:
     * TAILGATING_BBOX_THRESHOLD (15% → 18%)
     * NEAR_COLLISION_BBOX_THRESHOLD (30% → 35%)
     * COLLISION_BBOX_THRESHOLD (45% → 50%)
     * COLOR_DETECTION_THRESHOLD (5.0% → 7.0%)
   
   - Missing real events? DECREASE these slightly:
     * TAILGATING_BBOX_THRESHOLD (15% → 12%)
     * NEAR_COLLISION_BBOX_THRESHOLD (30% → 25%)
     * But keep above original values (10%, 20%)

4. FCW Center Detection:
   - FCW_CENTER_THRESHOLD = 0.35 means center 70% of frame
   - Increase to 0.40 for narrower center (60%)
   - Decrease to 0.30 for wider center (80%)

5. Temporal Smoothing:
   - CONFIRMATION_FRAMES = 5 means 0.17 seconds delay at 30fps
   - Increase for more stability (less flickering)
   - Decrease for faster response (more flickering)

6. Grace Period:
   - GRACE_PERIOD_FRAMES = 10 means 0.33 seconds grace
   - Increase if trackers are deleted too quickly
   - Decrease if you want faster reset

7. Hysteresis:
   - HYSTERESIS_FRAMES = 30 means 1 second cooldown
   - Increase to reduce warning frequency
   - Decrease for more responsive warnings

TESTING WORKFLOW:
1. Start with default values (current settings)
2. Run on recorded video (not live)
3. Log all detections to file
4. Analyze false positive rate
5. Tune ONE threshold at a time
6. Re-test after each change
7. Document what works for your setup

PERFORMANCE TIPS:
- If CPU usage is too high:
  * Increase ROAD_OBJECT_SKIP_FRAMES to 1 or 2
  * Reduce FRAME_WIDTH/FRAME_HEIGHT (but detection quality will decrease)
  * Reduce TTC_HISTORY_FRAMES to 20
  * Reduce SMOOTH_FRAMES to 10

- If detection is too slow:
  * Decrease CONFIRMATION_FRAMES to 3
  * Decrease GRACE_PERIOD_FRAMES to 5
  * But this may increase flickering

IMPORTANT NOTES:
- TTC calculation requires stable tracking (keep SMOOTH_FRAMES >= 10)
- FCW center detection requires accurate FRAME_WIDTH setting
- Color detection requires good lighting (may need camera tuning)
- Stop sign violation works best with clear stop sign visibility
"""
