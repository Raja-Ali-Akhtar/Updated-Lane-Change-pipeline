import torch
import cv2
import numpy as np
import torchvision.transforms as transforms
from utils.config import Config
import argparse
import os
import time
from collections import deque
from scipy.interpolate import UnivariateSpline
from scipy.signal import savgol_filter


def pred2coords(pred, row_anchor, col_anchor, original_image_width, original_image_height, num_lanes=4):
    batch_size, num_grid_row, num_cls_row, num_lane_row = pred['loc_row'].shape
    batch_size, num_grid_col, num_cls_col, num_lane_col = pred['loc_col'].shape

    max_indices_row = pred['loc_row'].argmax(1).cpu()
    valid_row = pred['exist_row'].argmax(1).cpu()

    max_indices_col = pred['loc_col'].argmax(1).cpu()
    valid_col = pred['exist_col'].argmax(1).cpu()

    pred['loc_row'] = pred['loc_row'].cpu()
    pred['loc_col'] = pred['loc_col'].cpu()

    coords = []

    # Dynamically determine lane indices based on number of lanes
    if num_lanes == 4:  # CULane/Tusimple
        row_lane_idx = [1, 2]
        col_lane_idx = [0, 3]
    else:  # CurveLanes (10 lanes)
        row_lane_idx = [1, 2, 3, 4, 5, 6, 7, 8]
        col_lane_idx = [0, 9]

    local_width = 1

    for i in row_lane_idx:
        tmp = []
        if valid_row[0, :, i].sum() > num_cls_row / 4:
            for k in range(valid_row.shape[1]):
                if valid_row[0, k, i]:
                    all_ind = torch.tensor(list(range(max(0, max_indices_row[0, k, i] - local_width),
                                                      min(num_grid_row - 1, max_indices_row[0, k, i] + local_width) + 1)))

                    out_tmp = (pred['loc_row'][0, all_ind, k, i].softmax(0) * all_ind.float()).sum() + 0.5
                    out_tmp = out_tmp / (num_grid_row - 1) * original_image_width
                    tmp.append((int(out_tmp), int(row_anchor[k] * original_image_height)))
            if len(tmp) > 0:
                coords.append(tmp)

    for i in col_lane_idx:
        tmp = []
        if valid_col[0, :, i].sum() > num_cls_col / 4:
            for k in range(valid_col.shape[1]):
                if valid_col[0, k, i]:
                    all_ind = torch.tensor(list(range(max(0, max_indices_col[0, k, i] - local_width),
                                                      min(num_grid_col - 1, max_indices_col[0, k, i] + local_width) + 1)))

                    out_tmp = (pred['loc_col'][0, all_ind, k, i].softmax(0) * all_ind.float()).sum() + 0.5
                    out_tmp = out_tmp / (num_grid_col - 1) * original_image_height
                    tmp.append((int(col_anchor[k] * original_image_width), int(out_tmp)))
            if len(tmp) > 0:
                coords.append(tmp)

    return coords


def fit_polynomial_lane(lane_points, degree=2):
    """
    Fit a polynomial curve to lane points for smoothness

    Args:
        lane_points: List of (x, y) coordinates
        degree: Polynomial degree (2 for quadratic, 3 for cubic)

    Returns:
        Fitted lane points
    """
    if len(lane_points) < degree + 1:
        return lane_points

    try:
        # Extract x and y coordinates
        x_coords = np.array([p[0] for p in lane_points])
        y_coords = np.array([p[1] for p in lane_points])

        # Sort by y coordinate (vertical direction)
        sorted_indices = np.argsort(y_coords)
        x_sorted = x_coords[sorted_indices]
        y_sorted = y_coords[sorted_indices]

        # Fit polynomial: x = f(y) since lanes are mostly vertical
        if len(np.unique(y_sorted)) < degree + 1:
            return lane_points

        # Use polynomial fitting
        coeffs = np.polyfit(y_sorted, x_sorted, degree)
        poly_func = np.poly1d(coeffs)

        # Generate smooth curve
        y_new = np.linspace(y_sorted.min(), y_sorted.max(), len(lane_points))
        x_new = poly_func(y_new)

        # Clip to valid range
        x_new = np.clip(x_new, 0, 1600)

        fitted_lane = [(int(x), int(y)) for x, y in zip(x_new, y_new)]
        return fitted_lane

    except Exception as e:
        # If fitting fails, return original
        return lane_points


def apply_savgol_filter(lane_points, window_length=5, polyorder=2):
    """
    Apply Savitzky-Golay filter for smooth lane curves

    Args:
        lane_points: List of (x, y) coordinates
        window_length: Window size (must be odd)
        polyorder: Polynomial order

    Returns:
        Filtered lane points
    """
    if len(lane_points) < window_length:
        return lane_points

    try:
        x_coords = np.array([p[0] for p in lane_points])
        y_coords = np.array([p[1] for p in lane_points])

        # Apply Savitzky-Golay filter
        if window_length % 2 == 0:
            window_length += 1

        if len(x_coords) >= window_length:
            x_smooth = savgol_filter(x_coords, window_length, polyorder)
            y_smooth = savgol_filter(y_coords, window_length, polyorder)

            return [(int(x), int(y)) for x, y in zip(x_smooth, y_smooth)]
        else:
            return lane_points

    except Exception as e:
        return lane_points


def smooth_lanes(current_lanes, history_buffer, alpha=0.3):
    """
    Smooth lane detections using temporal averaging with better lane matching

    Args:
        current_lanes: Current frame's lane coordinates
        history_buffer: Deque containing recent lane detections
        alpha: Smoothing factor (0-1), higher = more weight on current frame
               Lower values = smoother (0.2-0.4 recommended)

    Returns:
        Smoothed lane coordinates
    """
    if len(history_buffer) == 0:
        return current_lanes

    smoothed_lanes = []

    # Average all history frames for each lane
    for lane_idx, current_lane in enumerate(current_lanes):
        if len(current_lane) == 0:
            continue

        # Collect all matching lanes from history
        matching_lanes = []

        for hist_frame in history_buffer:
            if lane_idx < len(hist_frame):
                hist_lane = hist_frame[lane_idx]
                if len(hist_lane) > 0 and len(current_lane) > 0:
                    # Calculate average distance between lane points
                    min_len = min(len(current_lane), len(hist_lane))
                    if min_len > 0:
                        distances = [np.sqrt((c[0]-h[0])**2 + (c[1]-h[1])**2)
                                   for c, h in zip(current_lane[:min_len], hist_lane[:min_len])]
                        avg_dist = np.mean(distances)

                        # Only use lanes that are reasonably close
                        if avg_dist < 150:
                            matching_lanes.append(hist_lane)

        # Apply averaging with all matching history
        if len(matching_lanes) > 0:
            smoothed_lane = []

            for i, (cx, cy) in enumerate(current_lane):
                # Collect all history points at this position
                hist_x_vals = []
                hist_y_vals = []

                for hist_lane in matching_lanes:
                    if i < len(hist_lane):
                        hist_x_vals.append(hist_lane[i][0])
                        hist_y_vals.append(hist_lane[i][1])

                if len(hist_x_vals) > 0:
                    # Average of all history
                    avg_hx = np.mean(hist_x_vals)
                    avg_hy = np.mean(hist_y_vals)

                    # Weighted average with current
                    sx = int(alpha * cx + (1 - alpha) * avg_hx)
                    sy = int(alpha * cy + (1 - alpha) * avg_hy)
                    smoothed_lane.append((sx, sy))
                else:
                    smoothed_lane.append((cx, cy))

            smoothed_lanes.append(smoothed_lane)
        else:
            # No matching history, use current
            smoothed_lanes.append(current_lane)

    return smoothed_lanes


def process_video(config_path, model_path, video_path, output_path, device='auto', show_realtime=False, smooth=True, smooth_window=5):
    # Load config
    cfg = Config.fromfile(config_path)

    # Add row and col anchors (same as in utils/common.py merge_config)
    if cfg.dataset == 'CULane':
        cfg.row_anchor = np.linspace(0.42, 1, cfg.num_row)
        cfg.col_anchor = np.linspace(0, 1, cfg.num_col)
    elif cfg.dataset == 'Tusimple':
        cfg.row_anchor = np.linspace(160, 710, cfg.num_row) / 720
        cfg.col_anchor = np.linspace(0, 1, cfg.num_col)
    elif cfg.dataset == 'CurveLanes':
        cfg.row_anchor = np.linspace(0.4, 1, cfg.num_row)
        cfg.col_anchor = np.linspace(0, 1, cfg.num_col)

    # Device selection
    if device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    elif device == 'gpu' or device == 'cuda':
        if not torch.cuda.is_available():
            print("WARNING: CUDA not available, falling back to CPU")
            device = torch.device('cpu')
        else:
            device = torch.device('cuda')
    elif device == 'cpu':
        device = torch.device('cpu')
    else:
        device = torch.device(device)  # Allow custom device strings

    print(f"Using device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"CUDA Version: {torch.version.cuda}")

    # Load model - we need to create it manually to avoid .cuda() call
    print(f"Loading model from {model_path}")
    import importlib
    model_module = importlib.import_module('model.model_' + cfg.dataset.lower())

    # Create model without calling get_model which hardcodes .cuda()
    # Dynamically import the correct model based on dataset
    if cfg.dataset == 'CurveLanes':
        from model.model_curvelanes import parsingNet
        net = parsingNet(
            pretrained=True,
            backbone=cfg.backbone,
            num_grid_row=cfg.num_cell_row,
            num_cls_row=cfg.num_row,
            num_grid_col=cfg.num_cell_col,
            num_cls_col=cfg.num_col,
            num_lane_on_row=cfg.num_lanes,
            num_lane_on_col=cfg.num_lanes,
            use_aux=cfg.use_aux,
            input_height=cfg.train_height,
            input_width=cfg.train_width
        )
    elif cfg.dataset == 'CULane':
        from model.model_culane import parsingNet
        net = parsingNet(
            pretrained=True,
            backbone=cfg.backbone,
            num_grid_row=cfg.num_cell_row,
            num_cls_row=cfg.num_row,
            num_grid_col=cfg.num_cell_col,
            num_cls_col=cfg.num_col,
            num_lane_on_row=cfg.num_lanes,
            num_lane_on_col=cfg.num_lanes,
            use_aux=cfg.use_aux,
            input_height=cfg.train_height,
            input_width=cfg.train_width,
            fc_norm=cfg.fc_norm
        )
    elif cfg.dataset == 'Tusimple':
        from model.model_tusimple import parsingNet
        net = parsingNet(
            pretrained=True,
            backbone=cfg.backbone,
            num_grid_row=cfg.num_cell_row,
            num_cls_row=cfg.num_row,
            num_grid_col=cfg.num_cell_col,
            num_cls_col=cfg.num_col,
            num_lane_on_row=cfg.num_lanes,
            num_lane_on_col=cfg.num_lanes,
            use_aux=cfg.use_aux,
            input_height=cfg.train_height,
            input_width=cfg.train_width,
            fc_norm=getattr(cfg, 'fc_norm', False)
        )

    # Load state dict - handle different formats
    checkpoint = torch.load(model_path, map_location='cpu')

    # Try different keys: 'model', 'state_dict', or direct dict
    if 'model' in checkpoint:
        state_dict = checkpoint['model']
    elif 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint

    # Remove 'module.' prefix if present
    compatible_state_dict = {}
    for k, v in state_dict.items():
        if 'module.' in k:
            compatible_state_dict[k[7:]] = v
        else:
            compatible_state_dict[k] = v

    net.load_state_dict(compatible_state_dict, strict=False)
    net = net.to(device)
    net.eval()

    # Image transforms - height will be cropped later, so we need to account for crop_ratio
    # train_height = 800, crop_ratio = 0.8, so input should be 800/0.8 = 1000
    input_height = int(cfg.train_height / cfg.crop_ratio)
    input_width = cfg.train_width

    print(f"Model expects input: {input_width}x{input_height}")

    img_transforms = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((input_height, input_width)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])

    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Cannot open video {video_path}")
        return

    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    orig_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"Video: {orig_width}x{orig_height}, {fps} FPS, {total_frames} frames")

    # For visualization, we'll use the model's expected aspect ratio
    if cfg.dataset == 'CULane':
        vis_width = 1640
        vis_height = 590
    elif cfg.dataset == 'Tusimple':
        vis_width = 1280
        vis_height = 720
    else:  # CurveLanes
        vis_width = 1600
        vis_height = 800

    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (vis_width, vis_height))

    frame_count = 0
    start_time = time.time()
    fps_time = time.time()

    # Lane smoothing buffer
    lane_history = deque(maxlen=smooth_window)

    print("Processing video...")
    print(f"Temporal smoothing: {'enabled' if smooth else 'disabled'} (window={smooth_window} frames)")
    print("Press 'q' to quit real-time display" if show_realtime else "")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        # Resize frame to match model's expected input
        frame_resized = cv2.resize(frame, (vis_width, vis_height))

        # Preprocess frame
        img = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
        img_tensor = img_transforms(img)

        # Crop the bottom part (same as dataset does)
        img_tensor = img_tensor[:, -cfg.train_height:, :]

        # Add batch dimension and move to device
        img_tensor = img_tensor.unsqueeze(0).to(device)

        # Inference
        inference_start = time.time()
        with torch.no_grad():
            pred = net(img_tensor)
        inference_time = time.time() - inference_start

        # Get lane coordinates
        coords = pred2coords(pred, cfg.row_anchor, cfg.col_anchor,
                            original_image_width=vis_width,
                            original_image_height=vis_height,
                            num_lanes=cfg.num_lanes)

        # Step 1: Apply polynomial fitting to each lane for spatial smoothness
        fitted_coords = []
        for lane in coords:
            if len(lane) > 5:
                # Apply polynomial fitting
                fitted_lane = fit_polynomial_lane(lane, degree=2)
                # Then apply Savitzky-Golay filter for additional smoothing
                smooth_lane = apply_savgol_filter(fitted_lane, window_length=5, polyorder=2)
                fitted_coords.append(smooth_lane)
            else:
                fitted_coords.append(lane)

        # Step 2: Apply temporal smoothing across frames
        if smooth and len(fitted_coords) > 0:
            fitted_coords = smooth_lanes(fitted_coords, lane_history, alpha=0.2)

        # Update history buffer with fitted coordinates
        lane_history.append(fitted_coords)

        # Use fitted coordinates for visualization
        coords = fitted_coords

        # Draw lanes on frame
        vis_frame = frame_resized.copy()
        colors = [(0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0),
                  (255, 0, 255), (0, 255, 255), (128, 255, 0), (255, 128, 0)]

        for idx, lane in enumerate(coords):
            color = colors[idx % len(colors)]
            for i in range(len(lane) - 1):
                cv2.line(vis_frame, lane[i], lane[i+1], color, 3)
            for coord in lane:
                cv2.circle(vis_frame, coord, 3, color, -1)

        # Calculate and display FPS
        current_fps = 1.0 / (time.time() - fps_time)
        fps_time = time.time()
        elapsed = time.time() - start_time
        avg_fps = frame_count / elapsed if elapsed > 0 else 0

        # Add info overlay
        info_text = [
            f"Frame: {frame_count}/{total_frames}",
            f"FPS: {current_fps:.1f}",
            f"Avg FPS: {avg_fps:.1f}",
            f"Inference: {inference_time*1000:.1f}ms",
            f"Lanes: {len(coords)}"
        ]

        y_offset = 30
        for i, text in enumerate(info_text):
            cv2.putText(vis_frame, text, (10, y_offset + i*30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Write frame
        out.write(vis_frame)

        # Show real-time display
        if show_realtime:
            # Resize for display if too large
            display_frame = vis_frame
            max_display_width = 1280
            if vis_width > max_display_width:
                scale = max_display_width / vis_width
                display_width = int(vis_width * scale)
                display_height = int(vis_height * scale)
                display_frame = cv2.resize(vis_frame, (display_width, display_height))

            cv2.imshow('Lane Detection - Press Q to quit', display_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("User interrupted - stopping...")
                break
        else:
            # Print progress every 30 frames
            if frame_count % 30 == 0:
                print(f"Frame {frame_count}/{total_frames} | FPS: {current_fps:.1f} | Avg: {avg_fps:.1f} | Lanes: {len(coords)}")

    cap.release()
    out.release()
    if show_realtime:
        cv2.destroyAllWindows()

    total_time = time.time() - start_time
    print(f"\nDone! Output saved to {output_path}")
    print(f"Processed {frame_count} frames in {total_time:.1f}s (avg {frame_count/total_time:.1f} FPS)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Video inference for UFLDv2')
    parser.add_argument('--config', type=str, default='configs/curvelanes_res34.py',
                        help='Path to config file')
    parser.add_argument('--model', type=str, default='weights/curvelanes_res34.pth',
                        help='Path to model weights')
    parser.add_argument('--video', type=str, default='example.mp4',
                        help='Path to input video')
    parser.add_argument('--output', type=str, default='output_video.mp4',
                        help='Path to output video')
    parser.add_argument('--device', type=str, default='auto',
                        choices=['auto', 'cpu', 'gpu', 'cuda'],
                        help='Device to use: auto (default - use GPU if available), cpu, gpu/cuda')
    parser.add_argument('--show', action='store_true',
                        help='Show real-time detection window (press Q to quit)')
    parser.add_argument('--no-smooth', dest='smooth', action='store_false',
                        help='Disable temporal smoothing (may cause flickering)')
    parser.add_argument('--smooth-window', type=int, default=10,
                        help='Temporal smoothing window size (default: 10 frames)')
    parser.set_defaults(smooth=True)

    args = parser.parse_args()

    process_video(args.config, args.model, args.video, args.output, args.device, args.show, args.smooth, args.smooth_window)
