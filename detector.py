import threading
import time
from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np

# Six points per eye: corners and opposing upper/lower lid points.
LEFT_EYE = (33, 160, 158, 133, 153, 144)
RIGHT_EYE = (362, 385, 387, 263, 373, 380)
# Mouth corners, upper/lower lip pairs (inner lip landmarks).
MOUTH = (78, 81, 13, 308, 14, 178)


def aspect_ratio(points):
    width = np.linalg.norm(points[0] - points[3])
    if width == 0:
        return 0.0
    return float((np.linalg.norm(points[1] - points[5]) + np.linalg.norm(points[2] - points[4])) / (2 * width))


@dataclass(frozen=True)
class Snapshot:
    ear: float | None = None
    mar: float | None = None
    blinks: int = 0
    yawns: int = 0
    alerts: int = 0
    status: str = "Waiting for webcam"
    drowsy: bool = False


class Detector:
    def __init__(self):
        self.mesh = mp.solutions.face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True)
        self.lock = threading.Lock()
        self.snapshot = Snapshot()
        self.settings = (0.22, 2.0, 0.5, True)
        self.closed_since = None
        self.yawning = False
        self.drowsy = False
        self.blinks = self.yawns = self.alerts = 0

    def close(self):
        self.mesh.close()

    def get_snapshot(self):
        with self.lock:
            return self.snapshot

    def set_settings(self, settings):
        with self.lock:
            self.settings = settings

    def get_settings(self):
        with self.lock:
            return self.settings

    def process(self, frame, ear_threshold, closure_seconds, mar_threshold, show_landmarks):
        now = time.monotonic()
        height, width = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self.mesh.process(rgb)
        ear = mar = None
        status = "No face detected"
        if result.multi_face_landmarks:
            face = result.multi_face_landmarks[0]
            coords = np.array([(p.x * width, p.y * height) for p in face.landmark], dtype=np.float32)
            ear = (aspect_ratio(coords[list(LEFT_EYE)]) + aspect_ratio(coords[list(RIGHT_EYE)])) / 2
            mar = aspect_ratio(coords[list(MOUTH)])
            closed = ear < ear_threshold
            yawning = mar > mar_threshold

            if closed:
                if self.closed_since is None:
                    self.closed_since = now
                if now - self.closed_since >= closure_seconds and not self.drowsy:
                    self.drowsy = True
                    self.alerts += 1
            else:
                if self.closed_since is not None and not self.drowsy:
                    self.blinks += 1
                self.closed_since = None
                self.drowsy = False
            if yawning and not self.yawning:
                self.yawns += 1
            self.yawning = yawning
            status = ("Drowsiness Detected" if self.drowsy else
                      "Warning — Eyes Closing or Yawning" if closed or yawning else
                      "Alert — Eyes Open")

            if show_landmarks:
                for index in set(LEFT_EYE + RIGHT_EYE + MOUTH):
                    x, y = coords[index].astype(int)
                    cv2.circle(frame, (x, y), 2, (0, 255, 255), -1)
        else:
            # A missing face breaks continuous closure; never keep an alarm active.
            self.closed_since = None
            self.yawning = self.drowsy = False

        color = ((0, 0, 255) if self.drowsy else (0, 200, 255) if status.startswith("Warning")
                 else (0, 190, 0) if ear is not None else (0, 165, 255))
        cv2.rectangle(frame, (0, 0), (width, 78), (25, 29, 36), -1)
        label = "Warning - Eyes Closing or Yawning" if status.startswith("Warning") else status
        cv2.putText(frame, label, (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
        cv2.putText(frame, f"EAR: {ear:.3f}  MAR: {mar:.3f}" if ear is not None else "Face not visible",
                    (12, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        with self.lock:
            self.snapshot = Snapshot(ear, mar, self.blinks, self.yawns, self.alerts, status, self.drowsy)
        return frame
