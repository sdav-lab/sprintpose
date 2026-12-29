"""Checks against motion with known answers. No video or model is needed."""

import json

import numpy as np
import pytest

from sprintpose import metrics, overlay
from sprintpose.calibrate import pixels_per_meter
from sprintpose.cli import main
from sprintpose.signal import fill_gaps
from sprintpose.synthetic import synthetic_runner
from sprintpose.track import crop_region, to_full_frame


def test_calibration():
    assert pixels_per_meter((100, 50), (900, 50), 10) == 80
    with pytest.raises(ValueError):
        pixels_per_meter((1, 1), (1, 1), 10)


def test_fill_gaps():
    assert fill_gaps([0, np.nan, 2]).tolist() == [0, 1, 2]


def test_crop_mapping_round_trip():
    region = crop_region((500, 300, 600, 550), (1920, 1080))
    point = np.array([540.0, 410.0])
    normalized = (point - region[:2]) / [region[2] - region[0], region[3] - region[1]]
    assert np.allclose(to_full_frame(normalized, region), point)


def test_angle_is_measured_in_pixels():
    a, b, c = np.array([[0.0, 100.0]]), np.array([[0.0, 0.0]]), np.array([[100.0, 0.0]])
    assert metrics.angle_at(a, b, c)[0] == pytest.approx(90)
    assert metrics.angle_at(a, b, -a)[0] == pytest.approx(180)


@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize("fps", [30.0, 60.0])
def test_constant_speed(direction, fps):
    track = synthetic_runner(speed=6, fps=fps, direction=direction, noise_px=1)
    result = metrics.speed(track.box_center_x, fps, 80)
    assert result["max_speed"] == pytest.approx(6, rel=0.02)


def test_wrong_distance_scales_speed():
    """Entering 20 m for a 10 m course doubles every speed."""
    x = synthetic_runner(speed=6).box_center_x
    right = metrics.speed(x, 60, pixels_per_meter((0, 0), (800, 0), 10))["max_speed"]
    wrong = metrics.speed(x, 60, pixels_per_meter((0, 0), (800, 0), 20))["max_speed"]
    assert wrong == pytest.approx(2 * right)


def test_out_and_back():
    t = np.arange(0, 4, 1 / 60)
    x = 80 * 5 * np.where(t < 2, t, 4 - t)
    result = metrics.speed(x, 60, 80)
    assert result["max_speed"] == pytest.approx(5, rel=0.02)
    assert result["path_length_m"] == pytest.approx(20, rel=0.05)
    assert result["net_displacement_m"] < 0.3


@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize("speed,step_hz", [(4, 3.2), (6, 4.0), (8, 4.5)])
def test_steps(direction, speed, step_hz):
    track = synthetic_runner(speed=speed, step_hz=step_hz, contact_s=0.12,
                             direction=direction, noise_px=1)
    result = metrics.analyze(track, 80)
    assert abs(len(result["contacts"]) - 3 * step_hz) <= 2
    sides = [c["side"] for c in result["contacts"]]
    assert all(a != b for a, b in zip(sides, sides[1:]))
    lengths = [s["length_m"] for s in result["steps"]]
    rates = [s["frequency_hz"] for s in result["steps"]]
    assert np.median(lengths) == pytest.approx(speed / step_hz, rel=0.05)
    assert np.median(rates) == pytest.approx(step_hz, rel=0.08)


def test_knee_angle_matches_geometry():
    track = synthetic_runner()
    p = track.landmarks
    reach = np.linalg.norm(p[:, 23] - p[:, 27], axis=1) / 80
    expected = np.degrees(2 * np.arcsin(np.clip(reach / 0.9, 0, 1)))
    measured = metrics.angle_at(p[:, 23], p[:, 25], p[:, 27])
    assert np.allclose(measured, expected, atol=0.5)


def test_missing_frames_are_bridged():
    track = synthetic_runner(speed=6)
    track.boxes[60:66] = np.nan
    track.landmarks[60:66] = np.nan
    assert metrics.analyze(track, 80)["speed"]["max_speed"] == pytest.approx(6, rel=0.02)


def test_too_few_detections_is_an_error():
    track = synthetic_runner()
    track.landmarks[20:] = np.nan
    with pytest.raises(ValueError):
        metrics.analyze(track, 80)


def test_brief_switch_to_another_person_is_dropped():
    track = synthetic_runner(speed=6)
    track.boxes[90:96, [0, 2]] += 7.5 * 80
    result = metrics.analyze(track, 80)
    assert result["speed"]["max_speed"] == pytest.approx(6, rel=0.02)
    assert "6 frames" in result["warnings"][0]


def test_long_switch_to_another_person_warns():
    track = synthetic_runner(speed=6)
    track.boxes[90:130, [0, 2]] += 7.5 * 80
    assert any("faster than any human" in w for w in metrics.analyze(track, 80)["warnings"])


def test_fast_turn_is_not_dropped():
    track = synthetic_runner(speed=9, seconds=4)
    half = len(track.boxes) // 2
    track.boxes[half:] = track.boxes[:half][::-1]
    assert metrics.analyze(track, 80)["warnings"] == []


def test_frames_without_the_athlete_do_not_lower_speed():
    track = synthetic_runner(speed=6)
    for empty in (slice(0, 50), slice(150, None)):
        track.boxes[empty] = np.nan
        track.landmarks[empty] = np.nan
    result = metrics.analyze(track, 80)
    assert result["first_frame"] == 50
    assert result["speed"]["max_speed"] == pytest.approx(6, rel=0.02)
    assert result["speed"]["mean_speed"] == pytest.approx(6, rel=0.05)


@pytest.mark.parametrize("settings", [{"window_s": -1}, {"cutoff_hz": 0}, {"cutoff_hz": 40}])
def test_bad_settings_are_errors(settings):
    with pytest.raises(ValueError):
        metrics.analyze(synthetic_runner(), 80, **settings)


def test_strip_has_no_face_or_background():
    strip = overlay.skeleton_strip(synthetic_runner(), [30, 40])
    assert strip.shape == (420, 600, 3)
    assert (strip == 255).all(axis=2).mean() > 0.8


def test_demo(tmp_path):
    assert main(["demo", "--out", str(tmp_path)]) == 0
    info = json.loads((tmp_path / "summary.json").read_text())
    assert info["speed"]["max_speed"] == pytest.approx(6, rel=0.03)
    for name in ("frames.csv", "steps.csv", "report.pdf", "skeleton.mp4"):
        assert (tmp_path / name).stat().st_size > 0
