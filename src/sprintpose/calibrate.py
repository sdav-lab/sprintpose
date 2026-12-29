"""Pixels-per-meter calibration from two points a known distance apart."""

import math


def pixels_per_meter(point_a, point_b, distance_m):
    """Scale from two full-frame pixel positions and their real distance."""
    if distance_m <= 0:
        raise ValueError("distance_m must be positive.")
    pixels = math.dist(point_a, point_b)
    if pixels == 0:
        raise ValueError("The two points are the same.")
    return pixels / distance_m


def calibrate_interactive(video_path, distance_m, frame_number=0):
    """Click two reference points on a video frame and return the scale.

    Keys: r resets, q or closing the window cancels, Enter accepts.
    """
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise ValueError(f"Could not read frame {frame_number} of {video_path}")

    points, window = [], "Click two points, then press Enter"

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 2:
            points.append((x, y))

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window, on_mouse)
    try:
        while True:
            view = frame.copy()
            for p in points:
                cv2.circle(view, p, 6, (0, 255, 0), -1)
            if len(points) == 2:
                cv2.line(view, points[0], points[1], (0, 255, 0), 2)
            cv2.imshow(window, view)
            key = cv2.waitKey(20) & 0xFF
            if key == ord("r"):
                points.clear()
            elif key == ord("q") or cv2.getWindowProperty(
                    window, cv2.WND_PROP_VISIBLE) < 1:
                return None
            elif key in (10, 13) and len(points) == 2:
                return pixels_per_meter(points[0], points[1], distance_m)
    finally:
        cv2.destroyAllWindows()
