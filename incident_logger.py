"""Event Logger with full incident tracking"""
import csv
import os
from datetime import datetime

class IncidentRecord:
    def __init__(self, timestamp, from_time, to_time, duration, incident_type, severity, stream, frame_start, frame_end):
        self.timestamp = timestamp
        self.from_time = from_time
        self.to_time = to_time
        self.duration = duration
        self.incident_type = incident_type
        self.severity = severity
        self.stream = stream
        self.frame_start = frame_start
        self.frame_end = frame_end

class SeverityCalculator:
    def calculate_severity(self, duration):
        if duration < 3.0:
            return "LOW"
        elif duration < 5.0:
            return "MEDIUM"
        elif duration < 10.0:
            return "HIGH"
        else:
            return "CRITICAL"

class EventLogger:
    def __init__(self, log_file):
        self.log_file = log_file
        os.makedirs(os.path.dirname(log_file), exist_ok=True)

        if not os.path.exists(log_file):
            with open(log_file, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    'Timestamp', 'From Time', 'To Time', 'Duration (s)',
                    'Event Type', 'Severity', 'Stream', 'Frame Start', 'Frame End'
                ])

    def log_incident(self, record):
        with open(self.log_file, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                record.timestamp.strftime('%Y-%m-%d %H:%M:%S'),
                record.from_time.strftime('%Y-%m-%d %H:%M:%S'),
                record.to_time.strftime('%Y-%m-%d %H:%M:%S'),
                f"{record.duration:.2f}",
                record.incident_type,
                record.severity,
                record.stream,
                record.frame_start,
                record.frame_end
            ])
        print(f"[CSV] Logged: {record.incident_type} ({record.duration:.1f}s) - {record.severity} | {record.stream}")

