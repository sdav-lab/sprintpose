"""Gap filling, low-pass filtering and differentiation."""

import numpy as np
from scipy.signal import butter, filtfilt


def fill_gaps(values):
    """Linearly interpolate NaNs. An all-NaN input is returned unchanged."""
    x = np.asarray(values, dtype=float).copy()
    ok = np.isfinite(x)
    if ok.any() and not ok.all():
        x[~ok] = np.interp(np.flatnonzero(~ok), np.flatnonzero(ok), x[ok])
    return x


def lowpass(values, fps, cutoff_hz, order=4):
    """Zero-phase Butterworth low-pass filter, applied after gap filling."""
    x = fill_gaps(values)
    if not np.isfinite(x).all():
        return x
    if not 0 < cutoff_hz < fps / 2:
        raise ValueError(
            f"A {cutoff_hz:g} Hz filter needs a cutoff above 0 and below half "
            f"the frame rate ({fps:g} fps).")
    b, a = butter(order, cutoff_hz / (fps / 2.0))
    if len(x) <= 3 * max(len(a), len(b)):
        raise ValueError(f"Signal too short to filter ({len(x)} frames).")
    return filtfilt(b, a, x)


def derivative(values, fps):
    """First derivative per second. Filter first: this amplifies noise."""
    return np.gradient(np.asarray(values, dtype=float)) * fps
