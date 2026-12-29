"""A synthetic runner with known speed, step length and contact time.

Used by the demo and the tests, so neither needs footage of a real person.
"""

import numpy as np

from .track import Track

THIGH = SHANK = 0.45
HIP_HEIGHT = 0.80


def synthetic_runner(speed=6.0, step_hz=4.0, contact_s=0.13, seconds=3.0, fps=60.0,
                     pixels_per_meter=80.0, direction=1, noise_px=0.0, seed=0):
    """Return a Track of a stick figure running at constant speed."""
    t = np.arange(int(seconds * fps)) / fps
    step_s = 1 / step_hz
    body = speed * t
    pts = np.zeros((len(t), 33, 2))  # meters, y up
    hip = np.stack([body, np.full_like(t, HIP_HEIGHT)], 1)
    shoulder = hip + [0.10, 0.50]
    pts[:, :11] = (shoulder + [0.06, 0.25])[:, None]
    pts[:, [11, 12]] = shoulder[:, None]
    pts[:, [23, 24]] = hip[:, None]

    for offset, (sh, el, wr, hi, kn, an, he, to) in enumerate(
            [(11, 13, 15, 23, 25, 27, 29, 31), (12, 14, 16, 24, 26, 28, 30, 32)]):
        # This foot is planted, centered under the hip, every second step.
        phase = t / step_s - offset
        k = np.floor((phase * step_s + contact_s / 2) / (2 * step_s))
        since = phase * step_s + contact_s / 2 - k * 2 * step_s
        plant = speed * (2 * k + offset) * step_s
        swing = np.clip((since - contact_s) / (2 * step_s - contact_s), 0, 1)
        ankle = np.stack([plant + 2 * speed * step_s * swing * swing * (3 - 2 * swing),
                          0.06 + 0.35 * np.sin(np.pi * swing) ** 2], 1)
        # Two-link inverse kinematics, knee pointing forward.
        leg = ankle - hip
        reach = np.linalg.norm(leg, axis=1)
        limit = np.minimum(reach, 0.999 * (THIGH + SHANK))
        ankle = hip + leg * (limit / reach)[:, None]
        unit = (ankle - hip) / limit[:, None]
        bend = np.sqrt(np.maximum(THIGH ** 2 - (limit / 2) ** 2, 0))
        pts[:, kn] = hip + unit * (limit / 2)[:, None] + \
            np.stack([-unit[:, 1], unit[:, 0]], 1) * bend[:, None]
        pts[:, an] = ankle
        pts[:, he] = ankle + [-0.05, -0.04]
        pts[:, to] = ankle + [0.15, -0.05]
        arm = 0.6 * np.sin(np.pi * (t / step_s - offset))
        pts[:, el] = pts[:, sh] + 0.28 * np.stack([np.sin(arm), -np.cos(arm)], 1)
        pts[:, wr] = pts[:, el] + 0.25 * np.stack([np.cos(arm), np.sin(arm)], 1)
        for hand in (wr + 2, wr + 4, wr + 6):
            pts[:, hand] = pts[:, wr]

    width = int((speed * seconds + 3) * pixels_per_meter)
    height = int(3 * pixels_per_meter)
    pixels = np.empty_like(pts)
    x = (pts[..., 0] + 1.5) * pixels_per_meter
    pixels[..., 0] = x if direction > 0 else width - x
    pixels[..., 1] = height - (pts[..., 1] + 0.4) * pixels_per_meter
    center = pixels[:, 23]
    half = np.array([0.45, 0.95]) * pixels_per_meter
    boxes = np.concatenate([center - half, center + half], 1)
    if noise_px:
        rng = np.random.default_rng(seed)
        pixels += rng.normal(0, noise_px, pixels.shape)
        boxes += rng.normal(0, noise_px, boxes.shape)
    return Track(fps, boxes, pixels, (width, height))
