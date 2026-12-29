"""Joint angles, speed and step metrics from a Track."""

from dataclasses import replace

import numpy as np

from .signal import derivative, fill_gaps, lowpass

# MediaPipe Pose landmark indices
SHOULDER = {"left": 11, "right": 12}
HIP = {"left": 23, "right": 24}
KNEE = {"left": 25, "right": 26}
ANKLE = {"left": 27, "right": 28}
HEEL = {"left": 29, "right": 30}
TOE = {"left": 31, "right": 32}


def angle_at(a, b, c):
    """Angle in degrees at b, for arrays of 2D points."""
    u, v = a - b, c - b
    cos = (u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1))
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def joint_angles(track, cutoff_hz=6.0):
    """Knee (hip-knee-ankle) and hip (shoulder-hip-knee) angles.

    Returns {name: {"angle", "velocity", "acceleration"}} in degrees and
    seconds. The angle is filtered before it is differentiated.
    """
    p, out = track.landmarks, {}
    for side in ("left", "right"):
        raw = {
            f"{side}_knee": angle_at(p[:, HIP[side]], p[:, KNEE[side]], p[:, ANKLE[side]]),
            f"{side}_hip": angle_at(p[:, SHOULDER[side]], p[:, HIP[side]], p[:, KNEE[side]]),
        }
        for name, values in raw.items():
            angle = lowpass(values, track.fps, cutoff_hz)
            velocity = derivative(angle, track.fps)
            out[name] = {"angle": angle, "velocity": velocity,
                         "acceleration": derivative(velocity, track.fps)}
    return out


def speed(position_px, fps, pixels_per_meter, cutoff_hz=4.0, window_s=1.0):
    """Horizontal speed from full-frame positions.

    max_speed is the largest net displacement over window_s, divided by
    window_s. It is lower than the instantaneous peak, and it depends on
    window_s and cutoff_hz, so report both with any result.
    """
    if pixels_per_meter <= 0:
        raise ValueError("pixels_per_meter must be positive.")
    if window_s <= 0:
        raise ValueError("The speed window must be positive.")
    x = lowpass(position_px, fps, cutoff_hz) / pixels_per_meter
    window = max(1, int(round(window_s * fps)))
    if len(x) <= window:
        raise ValueError(
            "The athlete is in view for less time than the speed window.")
    velocity = derivative(x, fps)
    return {
        "position_m": x,
        "velocity": velocity,
        "max_speed": float(np.abs(x[window:] - x[:-window]).max() * fps / window),
        "peak_instant_speed": float(np.abs(velocity).max()),
        "mean_speed": float(np.abs(velocity).mean()),
        "path_length_m": float(np.abs(np.diff(x)).sum()),
        "net_displacement_m": float(abs(x[-1] - x[0])),
        "window_s": window_s,
        "cutoff_hz": cutoff_hz,
    }


def _runs(mask, max_gap=0):
    """(first, last) of each True run, joining runs split by short gaps."""
    edges = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    runs = []
    for start, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1):
        if runs and start - runs[-1][1] - 1 <= max_gap:
            runs[-1] = (runs[-1][0], end)
        else:
            runs.append((start, end))
    return runs


def foot_contacts(track, body_velocity, pixels_per_meter, cutoff_hz=10.0,
                  ratio=0.5, min_body_speed=1.5, min_contact_s=0.05):
    """EXPERIMENTAL. Find ground contacts from foot speed.

    With a fixed camera, a planted foot is almost still while the body moves
    past it. A contact is a run of frames where the lower foot moves slower
    than ratio times the body. Returns dicts in time order.
    """
    p, fps = track.landmarks, track.fps
    body = np.abs(body_velocity)
    foot_x, foot_y = {}, {}
    for side in ("left", "right"):
        foot = p[:, [ANKLE[side], HEEL[side], TOE[side]]].mean(axis=1)
        foot_x[side] = lowpass(foot[:, 0], fps, cutoff_hz) / pixels_per_meter
        foot_y[side] = lowpass(foot[:, 1], fps, cutoff_hz)

    contacts = []
    for side, other in (("left", "right"), ("right", "left")):
        slow = np.abs(derivative(foot_x[side], fps)) / np.maximum(body, 1e-6)
        planted = (slow < ratio) & (foot_y[side] >= foot_y[other]) & (body > min_body_speed)
        for start, end in _runs(planted, int(0.05 * fps)):
            if (end - start + 1) / fps < min_contact_s:
                continue
            middle = start + int(slow[start:end + 1].argmin())
            contacts.append({"side": side, "start": int(start), "end": int(end),
                             "frame": middle, "x_m": float(foot_x[side][middle]),
                             "contact_time_s": float((end - start + 1) / fps),
                             "slowness": float(slow[middle])})
    contacts.sort(key=lambda c: c["frame"])

    # Pose models can swap left and right. If two contacts overlap, keep the
    # one with the stiller foot.
    kept = []
    for c in contacts:
        if kept and c["start"] <= kept[-1]["end"]:
            if c["slowness"] < kept[-1]["slowness"]:
                kept[-1] = c
        else:
            kept.append(c)
    return kept


def steps(contacts, fps, max_step_s=0.6):
    """EXPERIMENTAL. Length and frequency between consecutive contacts.

    Pairs on the same side, or more than max_step_s apart, are skipped: a
    contact was missed there, or the athlete was turning.
    """
    out = []
    for a, b in zip(contacts, contacts[1:]):
        seconds = (b["frame"] - a["frame"]) / fps
        if a["side"] == b["side"] or not 0 < seconds <= max_step_s:
            continue
        out.append({"from_side": a["side"], "to_side": b["side"],
                    "length_m": abs(b["x_m"] - a["x_m"]),
                    "time_s": seconds, "frequency_hz": 1 / seconds})
    return out


def trim_to_athlete(track):
    """Drop frames before the first and after the last detection.

    Returns (track, first_frame). Kept, those frames would count as standing
    still and lower the speeds.
    """
    seen = np.flatnonzero(np.isfinite(track.boxes[:, 0]))
    if not len(seen):
        return track, 0
    part = slice(seen[0], seen[-1] + 1)
    return replace(track, boxes=track.boxes[part],
                   landmarks=track.landmarks[part]), int(seen[0])


def drop_jumps(track, pixels_per_meter, max_jump_m=1.5, half_window_s=0.25):
    """Blank frames where the detection briefly jumps to someone else.

    A frame is dropped if it is more than max_jump_m from the median position
    around it. Returns (track, dropped_frames). A switch that lasts longer than
    half_window_s, or happens at the ends of the run, is not caught.
    """
    x = fill_gaps(track.box_center_x) / pixels_per_meter
    half = max(1, int(round(half_window_s * track.fps)))
    # The window shrinks near the ends so that it stays centered.
    reach = [min(half, i, len(x) - 1 - i) for i in range(len(x))]
    middle = np.array([np.median(x[i - n:i + n + 1]) for i, n in enumerate(reach)])
    bad = (np.abs(x - middle) > max_jump_m) & np.isfinite(track.box_center_x)
    boxes, landmarks = track.boxes.copy(), track.landmarks.copy()
    boxes[bad] = np.nan
    landmarks[bad] = np.nan
    return replace(track, boxes=boxes, landmarks=landmarks), int(bad.sum())


def analyze(track, pixels_per_meter, window_s=1.0, cutoff_hz=4.0):
    """All metrics for one Track.

    Frame numbers in the result count from first_frame.
    """
    if pixels_per_meter <= 0:
        raise ValueError("pixels_per_meter must be positive.")
    track, first_frame = trim_to_athlete(track)
    track, dropped = drop_jumps(track, pixels_per_meter)
    if track.detection_rate < 0.5 or track.pose_rate < 0.5:
        raise ValueError(
            f"Too few detections (athlete {track.detection_rate:.0%}, "
            f"pose {track.pose_rate:.0%} of frames).")
    spd = speed(track.box_center_x, track.fps, pixels_per_meter, cutoff_hz, window_s)
    contacts = foot_contacts(track, spd["velocity"], pixels_per_meter)
    warnings = []
    if dropped:
        warnings.append(f"{dropped} frames ignored because the detection jumped, "
                        "probably to another person.")
    if spd["peak_instant_speed"] > 13:
        warnings.append("Peak speed is faster than any human sprint. Check the "
                        "scale, the frame rate and who was tracked.")
    return {
        "warnings": warnings,
        "first_frame": first_frame,
        "fps": track.fps,
        "frames": len(track.boxes),
        "pixels_per_meter": pixels_per_meter,
        "detection_rate": track.detection_rate,
        "pose_rate": track.pose_rate,
        "speed": spd,
        "angles": joint_angles(track),
        "contacts": contacts,
        "steps": steps(contacts, track.fps),
    }
