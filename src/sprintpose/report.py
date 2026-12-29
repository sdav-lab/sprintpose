"""Write results as JSON, CSV and a short PDF. No names are recorded."""

import csv
import json
from pathlib import Path

import numpy as np


def summary(results):
    """Scalar results, ready for JSON."""
    s = results["speed"]
    out = {k: results[k] for k in ("warnings", "fps", "first_frame", "frames",
                                   "pixels_per_meter", "detection_rate", "pose_rate")}
    out["speed"] = {k: v for k, v in s.items() if np.isscalar(v)}
    out["knee_hip_range_deg"] = {
        name: [float(a["angle"].min()), float(a["angle"].max())]
        for name, a in results["angles"].items()}
    st = results["steps"]
    out["experimental"] = {
        "contacts": len(results["contacts"]),
        "median_step_length_m": float(np.median([x["length_m"] for x in st])) if st else None,
        "median_step_frequency_hz": float(np.median([x["frequency_hz"] for x in st])) if st else None,
    }
    return out


def write_report(results, out_dir):
    """Write summary.json, frames.csv, steps.csv and report.pdf."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    info = summary(results)
    (out_dir / "summary.json").write_text(json.dumps(info, indent=2) + "\n")

    s, angles = results["speed"], results["angles"]
    time = (results["first_frame"] + np.arange(results["frames"])) / results["fps"]
    columns = {"time_s": time, "position_m": s["position_m"], "velocity_m_s": s["velocity"]}
    for name, a in angles.items():
        columns[f"{name}_deg"] = a["angle"]
        columns[f"{name}_deg_s"] = a["velocity"]
    with open(out_dir / "frames.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows([f"{v:.4f}" for v in row] for row in zip(*columns.values()))
    with open(out_dir / "steps.csv", "w", newline="") as f:
        writer = csv.DictWriter(
            f, ["from_side", "to_side", "length_m", "time_s", "frequency_hz"])
        writer.writeheader()
        writer.writerows(results["steps"])

    fig, axes = plt.subplots(3, 1, figsize=(8.5, 11), sharex=True)
    axes[0].plot(time, np.abs(s["velocity"]), color="#1f5f99")
    axes[0].set_ylabel("Speed (m/s)")
    axes[0].set_title(
        f"Max speed {s['max_speed']:.2f} m/s over {s['window_s']:g} s "
        f"({s['cutoff_hz']:g} Hz filter), path {s['path_length_m']:.1f} m")
    for ax, joint in ((axes[1], "knee"), (axes[2], "hip")):
        for side, color in (("left", "#1e6ec8"), ("right", "#dc5a28")):
            ax.plot(time, angles[f"{side}_{joint}"]["angle"], color=color, label=side)
        ax.set_ylabel(f"{joint.capitalize()} angle (deg)")
        ax.legend(loc="lower right")
    axes[2].set_xlabel("Time (s)")
    fig.text(0.1, 0.03, "2D estimates from one camera. Not a medical or diagnostic tool.",
             fontsize=8)
    fig.savefig(out_dir / "report.pdf")
    plt.close(fig)
    return info
