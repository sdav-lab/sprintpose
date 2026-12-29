"""Skeleton drawings. No video pixels are used unless you ask for them."""

import numpy as np

BONES = [(11, 12), (11, 23), (12, 24), (23, 24),
         (11, 13), (13, 15), (12, 14), (14, 16),
         (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),
         (24, 26), (26, 28), (28, 30), (30, 32), (28, 32)]
LEFT, RIGHT, MIDDLE = (200, 110, 30), (40, 90, 220), (90, 90, 90)  # BGR


def draw_skeleton(image, points, thickness=3):
    """Draw body landmarks on a BGR image. Face landmarks are never drawn."""
    import cv2

    for a, b in BONES:
        if np.isfinite(points[[a, b]]).all():
            color = MIDDLE if a % 2 != b % 2 else LEFT if a % 2 else RIGHT
            cv2.line(image, tuple(int(v) for v in points[a]),
                     tuple(int(v) for v in points[b]), color, thickness, cv2.LINE_AA)
    return image


def skeleton_strip(track, frames, panel=(300, 420)):
    """Skeletons at several frames, side by side on a plain background."""
    w, h = panel
    strip = np.full((h, w * len(frames), 3), 255, np.uint8)
    for i, frame in enumerate(frames):
        points = track.landmarks[frame]
        body = points[11:]
        if not np.isfinite(body).all():
            continue
        low, high = body.min(0), body.max(0)
        scale = min((w - 50) / (high[0] - low[0]), (h - 50) / (high[1] - low[1]))
        moved = (points - (low + high) / 2) * scale + [w * i + w / 2, h / 2]
        draw_skeleton(strip, moved)
    return strip


def write_overlay_video(track, out_path, video_path=None):
    """Write a skeleton video on a plain background.

    Passing video_path draws over the original footage instead, with the
    tracked athlete's head covered. That does NOT make the footage anonymous:
    other people are not covered, and clothing, build and location can still
    identify someone. Get consent before sharing it.
    """
    import cv2

    w, h = track.frame_size
    out = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"),
                          track.fps, (w, h))
    if not out.isOpened():
        raise ValueError(f"Could not write {out_path}")
    cap = cv2.VideoCapture(str(video_path)) if video_path else None
    for points, box in zip(track.landmarks, track.boxes):
        image = np.full((h, w, 3), 255, np.uint8)
        if cap is not None:
            ok, frame = cap.read()
            # Without a detection the head cannot be located, so the frame
            # stays blank.
            if ok and np.isfinite(box).all():
                image = frame
                x1, y1, x2, y2 = box
                top = int(max(0, y1 - 0.05 * (y2 - y1)))
                bottom = y1 + 0.25 * (y2 - y1)
                if np.isfinite(points[:13]).all():
                    bottom = max(bottom, points[:11, 1].max() + 0.03 * (y2 - y1))
                pad = 0.1 * (x2 - x1)
                cv2.rectangle(image, (int(x1 - pad), top), (int(x2 + pad), int(bottom)),
                              (128, 128, 128), -1)
        out.write(draw_skeleton(image, points))
    if cap is not None:
        cap.release()
    out.release()
