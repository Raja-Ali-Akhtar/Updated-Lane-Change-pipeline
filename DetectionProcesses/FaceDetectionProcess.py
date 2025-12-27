"""
Process for face landmark detection
Detects drowsiness, yawning, and head pose (inattentiveness)
"""
import multiprocessing
import cv2
import mediapipe as mp
import numpy as np
import os
import sys
from collections import deque
from scipy.spatial import distance as dist

# Ensure we can import config
if __name__ != "__main__":
    # Add parent directory to path for imports in subprocess
    parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)


class FaceDetectionProcess(multiprocessing.Process):
    """Process for face landmark detection"""
    
    def __init__(self, input_queue, results_container, stop_event, config, skip_frames=0, init_flag=None):
        super().__init__(daemon=True, name="FaceDetectionProcess")
        self.input_queue = input_queue
        self.results = results_container
        self.stop_event = stop_event
        self.config = config
        self.skip_frames = skip_frames
        self.frame_counter = 0
        self.detector = None
        self.last_result = None
        self.init_flag = init_flag  # Shared flag to signal initialization complete
        self.state = {
            'counter': 0,
            'yawn_counter': 0,
            'blink_counter': 0,
            'ear_history': deque(maxlen=5)  # Increased from 3 to 5 for better smoothing
        }
    
    def initialize(self):
        """Initialize face detector"""
        face_model_path = self.config.model.FACE_MODEL_PATH
        
        # Convert to absolute path if relative
        if not os.path.isabs(face_model_path):
            # Get the directory where this script is located (combined_system_v3/DetectionProcesses)
            script_dir = os.path.dirname(os.path.abspath(__file__))
            # Go up one level to combined_system_v3 directory
            combined_system_dir = os.path.dirname(script_dir)
            face_model_path = os.path.join(combined_system_dir, face_model_path)

        print(f"[FaceProcess] Loading model from: {face_model_path}")

        if os.path.exists(face_model_path):
            try:
                # Re-import mediapipe in subprocess to ensure clean state
                import mediapipe as mp
                BaseOptions = mp.tasks.BaseOptions
                FaceLandmarker = mp.tasks.vision.FaceLandmarker
                FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
                VisionRunningMode = mp.tasks.vision.RunningMode

                print(f"[FaceProcess] Creating FaceLandmarkerOptions...")
                base_opts = BaseOptions(model_asset_path=face_model_path)
                print(f"[FaceProcess] BaseOptions created: {type(base_opts)}")
                
                options = FaceLandmarkerOptions(
                    base_options=base_opts,
                    running_mode=VisionRunningMode.VIDEO,
                    num_faces=1
                )
                print(f"[FaceProcess] FaceLandmarkerOptions created: {type(options)}")
                print(f"[FaceProcess] Creating FaceLandmarker from options...")
                
                self.detector = FaceLandmarker.create_from_options(options)
                print("[FaceProcess] ✓ Face detection initialized")
                print(f"[FaceProcess] EYE_AR_THRESH: {self.config.model.EYE_AR_THRESH}")
                print(f"[FaceProcess] YAWN_THRESH: {self.config.model.YAWN_THRESH}")
                print(f"[FaceProcess] Skip frames: {self.skip_frames}")

                # Signal initialization complete
                if self.init_flag is not None:
                    self.init_flag.value = 1
                    print("[FaceProcess] Initialization complete - flag set")
            except Exception as e:
                print(f"[FaceProcess] ✗ Initialization failed: {e}")
                print(f"[FaceProcess] Error type: {type(e).__name__}")
                import traceback
                traceback.print_exc()
                if self.init_flag is not None:
                    self.init_flag.value = -1
        else:
            print(f"[FaceProcess] ✗ Model not found: {face_model_path}")
            if self.init_flag is not None:
                self.init_flag.value = -1
    
    def run(self):
        """Main detection loop"""
        try:
            self.initialize()
            print("[FaceProcess] Process started and initialized")
        except Exception as e:
            print(f"[FaceProcess] Initialization error: {e}")
            import traceback
            traceback.print_exc()
            return
        
        frames_processed = 0
        consecutive_empty = 0
        while not self.stop_event.is_set():
            try:
                item = self.input_queue.get(timeout=0.1)
                consecutive_empty = 0  # Reset counter when we get an item
                if item is None:
                    print(f"[FaceProcess] Received None, shutting down. Processed {frames_processed} frames")
                    break
                
                frame, frame_idx, timestamp_ms = item
                frames_processed += 1
                
                # Frame skipping logic
                if self.skip_frames > 0 and self.frame_counter % (self.skip_frames + 1) != 0:
                    # Skip this frame, reuse last result
                    if self.last_result is not None:
                        self.results.update_face(self.last_result, frame_idx)
                    self.frame_counter += 1
                    continue
                
                result = self.process_frame(frame, timestamp_ms)
                self.last_result = result
                if result:
                    self.results.update_face(result, frame_idx)
                self.frame_counter += 1
                
                # Debug: Log completion every 30 frames
                if frame_idx % 30 == 0:
                    print(f"[FaceProcess] ✓ Frame {frame_idx}: Processing completed (total processed: {frames_processed})")
                
            except multiprocessing.queues.Empty:
                consecutive_empty += 1
                if consecutive_empty > 100:  # Warn if queue is empty for too long
                    print(f"[FaceProcess] WARNING: Queue empty for {consecutive_empty} attempts")
                    consecutive_empty = 0
                continue
            except Exception as e:
                print(f"[FaceProcess] Error processing frame: {e}")
                import traceback
                traceback.print_exc()
    
    def process_frame(self, frame, timestamp_ms):
        """Process face detection"""
        if not self.detector:
            return None
        
        h, w, _ = frame.shape
        result_data = {
            'drowsy': False,
            'yawning': False,
            'inattentive': False,
            'status': 'Awake',
            'yawn_status': 'Not Yawning',
            'head_status': 'Attentive',
            'landmarks': None
        }
        
        try:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            face_result = self.detector.detect_for_video(mp_image, timestamp_ms)
            
            if face_result and face_result.face_landmarks:
                landmarks = face_result.face_landmarks[0]
                print(f"[FaceProcess DEBUG] Face detected, processing landmarks...")

                # Extract facial points
                left_eye = [(int(landmarks[i].x * w), int(landmarks[i].y * h))
                           for i in self.config.model.LEFT_EYE_IDX]
                right_eye = [(int(landmarks[i].x * w), int(landmarks[i].y * h))
                            for i in self.config.model.RIGHT_EYE_IDX]
                mouth = [(int(landmarks[i].x * w), int(landmarks[i].y * h))
                        for i in self.config.model.MOUTH_IDX]
                nose = (int(landmarks[self.config.model.NOSE_IDX].x * w),
                       int(landmarks[self.config.model.NOSE_IDX].y * h))
                left_eye_center = (int(landmarks[self.config.model.LEFT_EYE_CENTER_IDX].x * w),
                                  int(landmarks[self.config.model.LEFT_EYE_CENTER_IDX].y * h))
                right_eye_center = (int(landmarks[self.config.model.RIGHT_EYE_CENTER_IDX].x * w),
                                   int(landmarks[self.config.model.RIGHT_EYE_CENTER_IDX].y * h))
                
                # Calculate metrics
                left_ear = self._eye_aspect_ratio(left_eye)
                right_ear = self._eye_aspect_ratio(right_eye)
                ear = (left_ear + right_ear) / 2.0
                
                mar = self._mouth_aspect_ratio(mouth)
                roll, pitch = self._head_pose_angles(nose, left_eye_center, right_eye_center)
                
                # Smooth EAR
                self.state['ear_history'].append(ear)
                smoothed_ear = np.mean(self.state['ear_history'])

                # Debug: Log EAR values - always print to see what's happening
                print(f"[FaceProcess DEBUG] EAR={smoothed_ear:.3f}, thresh={self.config.model.EYE_AR_THRESH}, below_thresh={smoothed_ear < self.config.model.EYE_AR_THRESH}")

                # Eye state (Drowsiness)
                if smoothed_ear < self.config.model.EYE_AR_THRESH:
                    self.state['counter'] += 1
                    # Debug logging every 10 frames when eyes are closed
                    if self.frame_counter % 10 == 0:
                        print(f"[FaceProcess] Eyes closed: EAR={smoothed_ear:.3f}, counter={self.state['counter']}, thresh={self.config.model.EYE_AR_THRESH}")

                    if self.config.model.BLINK_FRAMES < self.state['counter'] < self.config.model.EYE_AR_CONSEC_FRAMES:
                        result_data['status'] = 'Blinking'
                        self.state['blink_counter'] += 1
                    elif self.state['counter'] >= self.config.model.EYE_AR_CONSEC_FRAMES:
                        result_data['status'] = 'Drowsy'
                        result_data['drowsy'] = True
                        print(f"[FaceProcess] ⚠️ DROWSY DETECTED! counter={self.state['counter']}, EAR={smoothed_ear:.3f}")
                else:
                    if self.state['counter'] > 0:
                        # Debug when counter resets
                        if self.state['counter'] > 5:
                            print(f"[FaceProcess] Eyes opened, resetting counter from {self.state['counter']} (EAR={smoothed_ear:.3f})")
                        self.state['counter'] -= 1
                    if self.state['counter'] < self.config.model.BLINK_FRAMES:
                        result_data['status'] = 'Awake'
                        if self.state['blink_counter'] > 0:
                            self.state['blink_counter'] -= 1
                
                # Yawn detection
                if mar > self.config.model.YAWN_THRESH:
                    self.state['yawn_counter'] += 1
                    if self.state['yawn_counter'] >= self.config.model.YAWN_FRAMES:
                        result_data['yawn_status'] = 'Yawning'
                        result_data['yawning'] = True
                else:
                    self.state['yawn_counter'] = 0
                    result_data['yawn_status'] = 'Not Yawning'
                
                # Head pose (Inattentiveness)
                is_inattentive = False
                
                if roll > self.config.model.ROLL_THRESH_RIGHT:  # Right turn
                    is_inattentive = True
                elif roll < -self.config.model.ROLL_THRESH_LEFT:  # Left turn
                    is_inattentive = True
                elif pitch < self.config.model.PITCH_UP_THRESH:  # Looking up
                    is_inattentive = True
                elif pitch > self.config.model.PITCH_DOWN_THRESH:  # Looking down
                    is_inattentive = True
                
                if is_inattentive:
                    result_data['head_status'] = 'Inattentive'
                    result_data['inattentive'] = True
                else:
                    result_data['head_status'] = 'Attentive'
                
                result_data['landmarks'] = {
                    'left_eye': left_eye,
                    'right_eye': right_eye,
                    'mouth': mouth,
                    'nose': nose,
                    'left_eye_center': left_eye_center,
                    'right_eye_center': right_eye_center,
                    'ear': smoothed_ear,
                    'mar': mar,
                    'roll': roll,
                    'pitch': pitch
                }
            else:
                # No face detected - mark as inattentive
                result_data['head_status'] = 'Inattentive'
                result_data['inattentive'] = True
        
        except Exception as e:
            print(f"[FaceProcess] Processing error: {e}")
            import traceback
            traceback.print_exc()
            # On error, mark as inattentive
            result_data['head_status'] = 'Inattentive'
            result_data['inattentive'] = True
        
        return result_data
    
    def _eye_aspect_ratio(self, eye_points):
        """Calculate Eye Aspect Ratio (EAR)"""
        A = dist.euclidean(eye_points[1], eye_points[5])
        B = dist.euclidean(eye_points[2], eye_points[4])
        C = dist.euclidean(eye_points[0], eye_points[3])
        return (A + B) / (2.0 * C) if C != 0 else 0
    
    def _mouth_aspect_ratio(self, mouth_points):
        """Calculate Mouth Aspect Ratio (MAR)"""
        A = dist.euclidean(mouth_points[0], mouth_points[1])
        C = dist.euclidean(mouth_points[2], mouth_points[3])
        return A / C if C != 0 else 0
    
    def _head_pose_angles(self, nose, left_eye_center, right_eye_center):
        """Calculate head pose angles (roll and pitch)"""
        roll_angle = np.degrees(np.arctan2(
            right_eye_center[1] - left_eye_center[1],
            right_eye_center[0] - left_eye_center[0]
        ))
        
        eye_center = (
            (left_eye_center[0] + right_eye_center[0]) // 2,
            (left_eye_center[1] + right_eye_center[1]) // 2
        )
        vertical_distance = nose[1] - eye_center[1]
        eye_distance = np.linalg.norm(
            np.array(left_eye_center) - np.array(right_eye_center)
        )
        pitch_metric = vertical_distance / eye_distance if eye_distance > 0 else 0
        
        return roll_angle, pitch_metric
