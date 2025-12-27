"""Unified detection results for DMS + ADAS using multiprocessing"""
from multiprocessing import Manager

class DetectionResults:
    def __init__(self, manager=None):
        if manager is None:
            manager = Manager()
        self.lock = manager.Lock()
        self.face_data = manager.dict()
        self.phone_data = manager.dict()
        self.traffic_signal_data = manager.dict()
        self.traffic_congestion_data = manager.dict()  # NEW: Traffic congestion detection
        self.lane_change_data = manager.dict()  # NEW: Lane change detection
        self.face_frame_idx = manager.Value('i', -1)
        self.phone_frame_idx = manager.Value('i', -1)
        self.traffic_signal_frame_idx = manager.Value('i', -1)
        self.traffic_congestion_frame_idx = manager.Value('i', -1)  # NEW
        self.lane_change_frame_idx = manager.Value('i', -1)  # NEW
        self.frame_idx = manager.Value('i', -1)  # Overall latest frame

    def update_face(self, data, frame_idx):
        with self.lock:
            # Always update if this is newer data for face detection
            if self.face_frame_idx.value <= frame_idx:
                if self.face_frame_idx.value < frame_idx:
                    self.face_frame_idx.value = frame_idx
                # Convert dict to regular dict for manager.dict compatibility
                if data:
                    self.face_data.clear()
                    self.face_data.update(data)
                    if frame_idx % 60 == 0:  # Debug every 2 seconds
                        print(f"[DetectionResults] Updated face at frame {frame_idx}: drowsy={data.get('drowsy', False)}")
                else:
                    self.face_data.clear()
                # Update overall frame_idx
                if frame_idx > self.frame_idx.value:
                    self.frame_idx.value = frame_idx

    def update_phone(self, data, frame_idx):
        with self.lock:
            # Always update if this is newer data for phone detection
            if self.phone_frame_idx.value <= frame_idx:
                if self.phone_frame_idx.value < frame_idx:
                    self.phone_frame_idx.value = frame_idx
                # Convert dict to regular dict for manager.dict compatibility
                if data:
                    self.phone_data.clear()
                    self.phone_data.update(data)
                    # DEBUG: Print when phone is detected
                    if data.get('mobile', False):
                        print(f"[DetectionResults] Updated phone at frame {frame_idx}: "
                              f"mobile={data.get('mobile')}, conf={data.get('confidence', 0.0):.3f}")
                else:
                    self.phone_data.clear()
                # Update overall frame_idx
                if frame_idx > self.frame_idx.value:
                    self.frame_idx.value = frame_idx

    def update_traffic_signal(self, data, frame_idx):
        with self.lock:
            # Always update if this is newer data for traffic signal detection
            if self.traffic_signal_frame_idx.value <= frame_idx:
                if self.traffic_signal_frame_idx.value < frame_idx:
                    self.traffic_signal_frame_idx.value = frame_idx
                # Convert dict to regular dict for manager.dict compatibility
                if data:
                    self.traffic_signal_data.clear()
                    self.traffic_signal_data.update(data)
                    if frame_idx % 60 == 0:  # Debug every 2 seconds
                        print(f"[DetectionResults] Updated traffic_signal at frame {frame_idx}: "
                              f"violation={data.get('violation_status', 'N/A')}, "
                              f"red_light={data.get('red_light_detected', False)}")
                else:
                    self.traffic_signal_data.clear()
                # Update overall frame_idx
                if frame_idx > self.frame_idx.value:
                    self.frame_idx.value = frame_idx
                # DEBUG: Print when traffic signal data is updated with red light
                if data and isinstance(data, dict) and data.get('red_light_detected', False):
                    print(f"[DetectionResults] RED LIGHT Updated at frame {frame_idx}: "
                          f"red_light={data.get('red_light_detected')}, violation={data.get('violation_status', 'N/A')}")

    def update_traffic_congestion(self, data, frame_idx):
        """NEW: Update traffic congestion detection results"""
        with self.lock:
            # Always update if this is newer data for traffic congestion detection
            if self.traffic_congestion_frame_idx.value <= frame_idx:
                if self.traffic_congestion_frame_idx.value < frame_idx:
                    self.traffic_congestion_frame_idx.value = frame_idx
                # Convert dict to regular dict for manager.dict compatibility
                if data:
                    self.traffic_congestion_data.clear()
                    self.traffic_congestion_data.update(data)
                    if frame_idx % 60 == 0:  # Debug every 2 seconds
                        current_state = data.get('confirmed_state', 'N/A')
                        num_vehicles = data.get('metrics', {}).get('num_vehicles', 0)
                        print(f"[DetectionResults] Updated traffic_congestion at frame {frame_idx}: "
                              f"state={current_state}, vehicles={num_vehicles}")
                else:
                    self.traffic_congestion_data.clear()
                # Update overall frame_idx
                if frame_idx > self.frame_idx.value:
                    self.frame_idx.value = frame_idx

    def update_lane_change(self, data, frame_idx):
        """NEW: Update lane change detection results"""
        with self.lock:
            # Always update if this is newer data for lane change detection
            if self.lane_change_frame_idx.value <= frame_idx:
                if self.lane_change_frame_idx.value < frame_idx:
                    self.lane_change_frame_idx.value = frame_idx
                # Convert dict to regular dict for manager.dict compatibility
                if data:
                    self.lane_change_data.clear()
                    self.lane_change_data.update(data)
                    if frame_idx % 60 == 0:  # Debug every 2 seconds
                        state = data.get('state', 'N/A')
                        lane_change = data.get('lane_change', False)
                        print(f"[DetectionResults] Updated lane_change at frame {frame_idx}: "
                              f"state={state}, lane_change={lane_change}")
                else:
                    self.lane_change_data.clear()
                # Update overall frame_idx
                if frame_idx > self.frame_idx.value:
                    self.frame_idx.value = frame_idx

    def get_results(self, frame_idx):
        with self.lock:
            # Return latest available results (even if frame_idx doesn't match exactly)
            # This handles asynchronous detection processes
            face_data = dict(self.face_data) if self.face_data else None
            traffic_signal_data = dict(self.traffic_signal_data) if self.traffic_signal_data else None
            traffic_congestion_data = dict(self.traffic_congestion_data) if self.traffic_congestion_data else None
            lane_change_data = dict(self.lane_change_data) if self.lane_change_data else None

            # Debug: Print what we're getting
            if frame_idx % 60 == 0:
                print(f"[DetectionResults] Frame {frame_idx}: face_data={bool(face_data)}, "
                      f"traffic_data={bool(traffic_signal_data)}, congestion_data={bool(traffic_congestion_data)}, "
                      f"lane_change_data={bool(lane_change_data)}, "
                      f"face_frame_idx={self.face_frame_idx.value}, "
                      f"traffic_frame_idx={self.traffic_signal_frame_idx.value}, "
                      f"congestion_frame_idx={self.traffic_congestion_frame_idx.value}, "
                      f"lane_change_frame_idx={self.lane_change_frame_idx.value}")

            phone_data = dict(self.phone_data) if self.phone_data else None

            return {
                'face': face_data,
                'phone': phone_data,
                'traffic_signal': traffic_signal_data,
                'traffic_congestion': traffic_congestion_data,
                'lane_change': lane_change_data
            }
    
    def get_latest_results(self):
        """Get the absolute latest available results without frame_idx check - for real-time display"""
        with self.lock:
            # Convert manager.dict to regular dict - check if dict has content
            face_data = dict(self.face_data) if len(self.face_data) > 0 else None
            traffic_signal_data = dict(self.traffic_signal_data) if len(self.traffic_signal_data) > 0 else None
            traffic_congestion_data = dict(self.traffic_congestion_data) if len(self.traffic_congestion_data) > 0 else None
            lane_change_data = dict(self.lane_change_data) if len(self.lane_change_data) > 0 else None
            phone_data = dict(self.phone_data) if len(self.phone_data) > 0 else None

            return {
                'face': face_data,
                'phone': phone_data,
                'traffic_signal': traffic_signal_data,
                'traffic_congestion': traffic_congestion_data,
                'lane_change': lane_change_data
            }
    
    def get_results_exact(self, frame_idx):
        """Get results only if frame_idx matches exactly"""
        with self.lock:
            if self.frame_idx.value == frame_idx:
                face_data = dict(self.face_data) if len(self.face_data) > 0 else None
                phone_data = dict(self.phone_data) if len(self.phone_data) > 0 else None
                traffic_signal_data = dict(self.traffic_signal_data) if len(self.traffic_signal_data) > 0 else None
                traffic_congestion_data = dict(self.traffic_congestion_data) if len(self.traffic_congestion_data) > 0 else None
                lane_change_data = dict(self.lane_change_data) if len(self.lane_change_data) > 0 else None

                return {
                    'face': face_data,
                    'phone': phone_data,
                    'traffic_signal': traffic_signal_data,
                    'traffic_congestion': traffic_congestion_data,
                    'lane_change': lane_change_data
                }
            return None

