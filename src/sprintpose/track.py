"""Find the athlete in each frame and extract pose, in full-frame pixels.

The crop follows the athlete, so positions measured inside it barely change.
Everything returned here is mapped back to the original frame, which is also
the frame the calibration is measured in.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class Track:
    """Full-frame pixel positions. Missing detections are NaN."""

    fps: float
    boxes: np.ndarray      # (frames, 4): x1, y1, x2, y2
    landmarks: np.ndarray  # (frames, 33, 2): MediaPipe Pose order
    frame_size: tuple      # (width, height)

    @property
    def box_center_x(self):
        return (self.boxes[:, 0] + self.boxes[:, 2]) / 2

    @property
    def detection_rate(self):
        return float(np.isfinite(self.boxes[:, 0]).mean())

    @property
    def pose_rate(self):
        return float(np.isfinite(self.landmarks[:, 0, 0]).mean())


def crop_region(box, frame_size, expand=1.3, min_aspect=0.5):
    """Expanded crop (x1, y1, x2, y2), clipped to the frame."""
    x1, y1, x2, y2 = box
    height = (y2 - y1) * expand
    width = max((x2 - x1) * expand, height * min_aspect)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    w, h = frame_size
    return (int(max(0, cx - width / 2)), int(max(0, cy - height / 2)),
            int(min(w, cx + width / 2)), int(min(h, cy + height / 2)))


def to_full_frame(normalized, region):
    """Map 0-1 crop coordinates to full-frame pixels."""
    x1, y1, x2, y2 = region
    return np.asarray(normalized) * [x2 - x1, y2 - y1] + [x1, y1]


def track_video(video_path, model="yolov8s.pt", crop_height=1280, progress=None,
                fps=None):
    """Run YOLO person detection and MediaPipe Pose on every frame.

    The largest person in view is taken to be the athlete. Pass fps to override
    the file's frame rate, which is wrong for most slow-motion clips.
    """
    import cv2
    import mediapipe as mp
    from ultralytics import YOLO

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open {video_path}")
    if fps is None:
        fps = cap.get(cv2.CAP_PROP_FPS)
    if not (np.isfinite(fps) and fps > 0):
        raise ValueError(f"No usable frame rate for {video_path}. Set it with --fps.")
    detector = YOLO(model)
    boxes, landmarks, size = [], [], None

    with mp.solutions.pose.Pose(min_detection_confidence=0.5,
                                min_tracking_confidence=0.5) as pose:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            size = (frame.shape[1], frame.shape[0])
            box = np.full(4, np.nan)
            points = np.full((33, 2), np.nan)
            found = detector(frame, classes=[0], verbose=False)[0].boxes.xyxy
            if len(found):
                found = found.cpu().numpy()
                area = (found[:, 2] - found[:, 0]) * (found[:, 3] - found[:, 1])
                box = found[int(area.argmax())].astype(float)
                region = crop_region(box, size)
                crop = frame[region[1]:region[3], region[0]:region[2]]
                # Same scale on both axes, so joint angles are not distorted.
                scale = crop_height / crop.shape[0]
                crop = cv2.resize(crop, None, fx=scale, fy=scale,
                                  interpolation=cv2.INTER_CUBIC)
                result = pose.process(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                if result.pose_landmarks:
                    points = to_full_frame(
                        [(p.x, p.y) for p in result.pose_landmarks.landmark], region)
            boxes.append(box)
            landmarks.append(points)
            if progress:
                progress(len(boxes))
    cap.release()
    if not boxes:
        raise ValueError(f"No frames in {video_path}")
    return Track(fps, np.array(boxes), np.array(landmarks), size)
