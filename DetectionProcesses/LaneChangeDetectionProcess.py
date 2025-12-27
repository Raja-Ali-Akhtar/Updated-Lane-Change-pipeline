"""
Lane change detection using Ultra-Fast-Lane-Detection-v2 (UFLDv2)
"""
import multiprocessing
import cv2
import torch
import numpy as np
import os
import sys
import torchvision.transforms as transforms
from collections import deque
from scipy.signal import savgol_filter

# Add paths
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

ufld_dir = os.path.join(parent_dir, 'Ultra-Fast-Lane-Detection-v2')
if ufld_dir not in sys.path:
    sys.path.insert(0, ufld_dir)


def fit_polynomial_lane(lane_points, degree=2):
    """Fit polynomial curve to lane points"""
    if len(lane_points) < degree + 1:
        return lane_points
    try:
        x_coords = np.array([p[0] for p in lane_points])
        y_coords = np.array([p[1] for p in lane_points])
        sorted_indices = np.argsort(y_coords)
        x_sorted, y_sorted = x_coords[sorted_indices], y_coords[sorted_indices]

        if len(np.unique(y_sorted)) < degree + 1:
            return lane_points

        coeffs = np.polyfit(y_sorted, x_sorted, degree)
        y_new = np.linspace(y_sorted.min(), y_sorted.max(), len(lane_points))
        x_new = np.clip(np.poly1d(coeffs)(y_new), 0, 1600)

        return [(int(x), int(y)) for x, y in zip(x_new, y_new)]
    except:
        return lane_points


def apply_savgol_filter(lane_points, window_length=5, polyorder=2):
    """Apply Savitzky-Golay filter"""
    if len(lane_points) < window_length:
        return lane_points
    try:
        x_coords = np.array([p[0] for p in lane_points])
        y_coords = np.array([p[1] for p in lane_points])
        if window_length % 2 == 0:
            window_length += 1
        if len(x_coords) >= window_length:
            x_smooth = savgol_filter(x_coords, window_length, polyorder)
            y_smooth = savgol_filter(y_coords, window_length, polyorder)
            return [(int(x), int(y)) for x, y in zip(x_smooth, y_smooth)]
        return lane_points
    except:
        return lane_points


def smooth_lanes(current_lanes, history_buffer, alpha=0.4):
    """Temporal smoothing with lane matching"""
    if not history_buffer:
        return current_lanes

    smoothed_lanes = []
    for lane_idx, current_lane in enumerate(current_lanes):
        if not current_lane:
            continue

        # Find matching lanes in history
        matching_lanes = []
        for hist_frame in history_buffer:
            if lane_idx < len(hist_frame) and hist_frame[lane_idx]:
                hist_lane = hist_frame[lane_idx]
                min_len = min(len(current_lane), len(hist_lane))
                if min_len > 0:
                    distances = [np.sqrt((c[0]-h[0])**2 + (c[1]-h[1])**2)
                               for c, h in zip(current_lane[:min_len], hist_lane[:min_len])]
                    if np.mean(distances) < 150:
                        matching_lanes.append(hist_lane)

        # Apply weighted averaging
        if matching_lanes:
            smoothed_lane = []
            for i, (cx, cy) in enumerate(current_lane):
                hist_x = [hl[i][0] for hl in matching_lanes if i < len(hl)]
                hist_y = [hl[i][1] for hl in matching_lanes if i < len(hl)]
                if hist_x:
                    sx = int(alpha * cx + (1 - alpha) * np.mean(hist_x))
                    sy = int(alpha * cy + (1 - alpha) * np.mean(hist_y))
                    smoothed_lane.append((sx, sy))
                else:
                    smoothed_lane.append((cx, cy))
            smoothed_lanes.append(smoothed_lane)
        else:
            smoothed_lanes.append(current_lane)

    return smoothed_lanes


def pred2coords(pred, row_anchor, col_anchor, original_image_width, original_image_height, num_lanes=4):
    """Convert model predictions to lane coordinates"""
    max_indices_row = pred['loc_row'].argmax(1).cpu()
    valid_row = pred['exist_row'].argmax(1).cpu()
    max_indices_col = pred['loc_col'].argmax(1).cpu()
    valid_col = pred['exist_col'].argmax(1).cpu()

    pred['loc_row'] = pred['loc_row'].cpu()
    pred['loc_col'] = pred['loc_col'].cpu()

    num_grid_row = pred['loc_row'].shape[1]
    num_cls_row = pred['loc_row'].shape[2]
    num_grid_col = pred['loc_col'].shape[1]
    num_cls_col = pred['loc_col'].shape[2]

    coords = []
    row_lane_idx = [1, 2] if num_lanes == 4 else list(range(1, 9))
    col_lane_idx = [0, 3] if num_lanes == 4 else [0, 9]

    # Process row lanes
    for i in row_lane_idx:
        tmp = []
        if valid_row[0, :, i].sum() > num_cls_row / 4:
            for k in range(valid_row.shape[1]):
                if valid_row[0, k, i]:
                    all_ind = torch.tensor(range(max(0, max_indices_row[0, k, i] - 1),
                                                min(num_grid_row, max_indices_row[0, k, i] + 2)))
                    out_tmp = (pred['loc_row'][0, all_ind, k, i].softmax(0) * all_ind.float()).sum() + 0.5
                    out_tmp = out_tmp / (num_grid_row - 1) * original_image_width
                    tmp.append((int(out_tmp), int(row_anchor[k] * original_image_height)))
            if tmp:
                coords.append(tmp)

    # Process column lanes
    for i in col_lane_idx:
        tmp = []
        if valid_col[0, :, i].sum() > num_cls_col / 4:
            for k in range(valid_col.shape[1]):
                if valid_col[0, k, i]:
                    all_ind = torch.tensor(range(max(0, max_indices_col[0, k, i] - 1),
                                                min(num_grid_col, max_indices_col[0, k, i] + 2)))
                    out_tmp = (pred['loc_col'][0, all_ind, k, i].softmax(0) * all_ind.float()).sum() + 0.5
                    out_tmp = out_tmp / (num_grid_col - 1) * original_image_height
                    tmp.append((int(col_anchor[k] * original_image_width), int(out_tmp)))
            if tmp:
                coords.append(tmp)

    return coords


class LaneChangeDetector:
    """Detects lane changes using overlap of rectangle box to lane lines"""

    def __init__(self, box_width_ratio=0.15, box_height_ratio=0.15,
                 bottom_margin_px=30, smoothing_window=5, change_threshold=2):
        self.box_width_ratio = box_width_ratio
        self.box_height_ratio = box_height_ratio
        self.bottom_margin_px = bottom_margin_px
        self.smoothing_window = smoothing_window
        self.change_threshold = change_threshold
        self.history = []
        self.current_state = "SAME_LANE"
        self.change_counter = 0

    def get_detection_box(self, width, height):
        """Calculate detection box at bottom center of frame"""
        box_w = int(width * self.box_width_ratio)
        box_h = int(height * self.box_height_ratio)
        x1 = (width - box_w) // 2
        y2 = height - self.bottom_margin_px
        y1 = y2 - box_h
        x2 = x1 + box_w
        return (x1, y1, x2, y2)

    def line_intersects_box(self, points, box):
        """Check if lane line intersects detection box"""
        x1, y1, x2, y2 = box
        for i in range(len(points) - 1):
            p1, p2 = points[i], points[i + 1]
            if (x1 <= p1[0] <= x2 and y1 <= p1[1] <= y2) or \
               (x1 <= p2[0] <= x2 and y1 <= p2[1] <= y2):
                return True
        return False

    def update(self, lanes, box):
        """Update state based on lane detections"""
        crossing_count = sum(1 for lane in lanes if len(lane) > 1 and self.line_intersects_box(lane, box))

        self.history.append(crossing_count)
        if len(self.history) > self.smoothing_window:
            self.history.pop(0)

        avg_crossing = np.mean(self.history) if self.history else 0

        if crossing_count > 0 or avg_crossing >= 0.5:
            self.change_counter += 1
        else:
            self.change_counter = max(0, self.change_counter - 1)

        if self.change_counter >= self.change_threshold:
            self.current_state = "LANE_CHANGE"
        elif self.change_counter == 0:
            self.current_state = "SAME_LANE"

        return self.current_state


class LaneChangeDetectionProcess(multiprocessing.Process):
    """Process for lane change detection using UFLDv2"""

    def __init__(self, input_queue, results_container, stop_event, config, skip_frames=0, init_flag=None):
        super().__init__(daemon=True, name="LaneChangeDetectionProcess")
        self.input_queue = input_queue
        self.results = results_container
        self.stop_event = stop_event
        self.config = config
        self.skip_frames = skip_frames
        self.frame_counter = 0
        self.model = None
        self.lane_detector = None
        self.last_result = None
        self.detection_box = None
        self.init_flag = init_flag

        # Config parameters
        self.device_str = config.model.UFLD_DEVICE
        self.config_path = config.model.UFLD_CONFIG_PATH
        self.checkpoint_path = config.model.UFLD_CHECKPOINT_PATH
        self.box_width_ratio = config.model.LANE_BOX_WIDTH_RATIO
        self.box_height_ratio = config.model.LANE_BOX_HEIGHT_RATIO
        self.bottom_margin_px = config.model.LANE_BOTTOM_MARGIN_PX
        self.smoothing_window = config.model.LANE_SMOOTHING_WINDOW
        self.change_threshold = config.model.LANE_CHANGE_THRESHOLD
        self.lane_history_window = config.model.LANE_HISTORY_WINDOW
        self.lane_smooth_alpha = config.model.LANE_SMOOTH_ALPHA

        self.device = None
        self.cfg = None
        self.img_transforms = None
        self.lane_history = deque(maxlen=self.lane_history_window)

    def initialize(self):
        """Initialize UFLDv2 model"""
        try:
            from utils.config import Config
            from model.model_culane import parsingNet

            # Load config
            self.cfg = Config.fromfile(self.config_path)

            # Add row and col anchors
            if self.cfg.dataset == 'CULane':
                self.cfg.row_anchor = np.linspace(0.42, 1, self.cfg.num_row)
                self.cfg.col_anchor = np.linspace(0, 1, self.cfg.num_col)

            # Device selection
            self.device = torch.device(self.device_str if torch.cuda.is_available() and 'cuda' in self.device_str else 'cpu')

            # Load model
            self.model = parsingNet(
                pretrained=True,
                backbone=self.cfg.backbone,
                num_grid_row=self.cfg.num_cell_row,
                num_cls_row=self.cfg.num_row,
                num_grid_col=self.cfg.num_cell_col,
                num_cls_col=self.cfg.num_col,
                num_lane_on_row=self.cfg.num_lanes,
                num_lane_on_col=self.cfg.num_lanes,
                use_aux=self.cfg.use_aux,
                input_height=self.cfg.train_height,
                input_width=self.cfg.train_width,
                fc_norm=self.cfg.fc_norm
            )

            # Load checkpoint
            checkpoint = torch.load(self.checkpoint_path, map_location='cpu')
            state_dict = checkpoint.get('model', checkpoint.get('state_dict', checkpoint))

            # Remove 'module.' prefix if present
            state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}

            self.model.load_state_dict(state_dict, strict=False)
            self.model = self.model.to(self.device)
            self.model.eval()

            # Image transforms
            input_height = int(self.cfg.train_height / self.cfg.crop_ratio)
            self.img_transforms = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((input_height, self.cfg.train_width)),
                transforms.ToTensor(),
                transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
            ])

            # Initialize lane change detector
            self.lane_detector = LaneChangeDetector(
                box_width_ratio=self.box_width_ratio,
                box_height_ratio=self.box_height_ratio,
                bottom_margin_px=self.bottom_margin_px,
                smoothing_window=self.smoothing_window,
                change_threshold=self.change_threshold
            )

            if self.init_flag:
                self.init_flag.value = 1

        except Exception as e:
            print(f"[LaneChangeProcess] Init failed: {e}")
            if self.init_flag:
                self.init_flag.value = -1

    def run(self):
        """Main detection loop"""
        try:
            self.initialize()
        except Exception as e:
            print(f"[LaneChangeProcess] Init error: {e}")
            return

        frames_processed = 0
        while not self.stop_event.is_set():
            try:
                item = self.input_queue.get(timeout=0.1)
                if item is None:
                    break

                frame, frame_idx, timestamp_ms = item
                frames_processed += 1

                # Frame skipping
                if self.skip_frames > 0 and self.frame_counter % (self.skip_frames + 1) != 0:
                    if self.last_result:
                        self.results.update_lane_change(self.last_result, frame_idx)
                    self.frame_counter += 1
                    continue

                result = self.process_frame(frame, frame_idx, timestamp_ms)
                self.last_result = result
                if result:
                    self.results.update_lane_change(result, frame_idx)
                self.frame_counter += 1

            except multiprocessing.queues.Empty:
                continue
            except Exception as e:
                print(f"[LaneChangeProcess] Error: {e}")

    def process_frame(self, frame, frame_idx, timestamp_ms):
        """Process frame for lane change detection"""
        result_data = {
            'lanes': [],
            'state': 'SAME_LANE',
            'lane_change': False,
            'detection_box': None,
            'is_safe': True,
            'violation_type': 'NONE',
            'indicator_on': False,
            'indicator_duration': 0.0
        }

        if not self.model or not self.lane_detector or not self.img_transforms:
            return result_data

        try:
            frame_height, frame_width = frame.shape[:2]

            # Get detection box
            if not self.detection_box:
                self.detection_box = self.lane_detector.get_detection_box(frame_width, frame_height)

            # Preprocessing
            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img_tensor = self.img_transforms(img)
            img_tensor = img_tensor[:, -self.cfg.train_height:, :]
            img_tensor = img_tensor.unsqueeze(0).to(self.device)

            # Inference
            with torch.no_grad():
                pred = self.model(img_tensor)

            # Post-processing
            coords = pred2coords(pred, self.cfg.row_anchor, self.cfg.col_anchor,
                               frame_width, frame_height, self.cfg.num_lanes)

            # Apply smoothing optimizations
            fitted_coords = []
            for lane in coords:
                if len(lane) > 5:
                    fitted_lane = fit_polynomial_lane(lane, degree=2)
                    smooth_lane = apply_savgol_filter(fitted_lane, window_length=5, polyorder=2)
                    fitted_coords.append(smooth_lane)
                else:
                    fitted_coords.append(lane)

            # Temporal smoothing
            if fitted_coords:
                fitted_coords = smooth_lanes(fitted_coords, self.lane_history, alpha=self.lane_smooth_alpha)

            self.lane_history.append(fitted_coords)
            coords = fitted_coords

            # Lane change detection
            state = self.lane_detector.update(coords, self.detection_box)

            # Prepare result
            result_data['lanes'] = [{'points': lane} for lane in coords]
            result_data['state'] = state
            result_data['lane_change'] = (state == "LANE_CHANGE")
            result_data['detection_box'] = self.detection_box

            if state == "LANE_CHANGE":
                result_data['is_safe'] = False
                result_data['violation_type'] = 'NO_INDICATOR'

        except Exception as e:
            print(f"[LaneChangeProcess] Frame {frame_idx} error: {e}")

        return result_data
