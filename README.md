# SprintPose

Running kinematics from one side-on video: joint angles, speed and a skeleton
overlay, using YOLO to find the athlete and MediaPipe Pose for landmarks.

![Skeletons from an acceleration run](docs/images/acceleration.png)
![Skeletons from a change of direction](docs/images/change_of_direction.png)

*Output on real runs, drawn on a plain background. No athlete footage or data
is included in this repository.*

This code grew out of a pilot study comparing open-source and proprietary
tracking systems in collegiate athletics (see [Citation](#citation)).

## Install

Python 3.9 to 3.12.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install .
```

## Try it without a video

```bash
sprintpose demo
```

This analyzes a synthetic runner moving at 6 m/s and writes to `results/`.

## Analyze your own video

**1. Film it.** Keep the camera still, level and side-on, with the whole run in
view. Place two markers a measured distance apart along the running line.
60 frames per second or more is best. The athlete should be the only person in
view, or clearly the largest.

Slow-motion clips often play back at 30 frames per second, which makes every
speed read too low. Give the true recording rate in step 3, for example
`--fps 240`.

**2. Calibrate.** Click the two markers, then press Enter.

```bash
sprintpose calibrate run.mp4 --distance 10
```

Enter the real distance between the two points you click. If you enter 20 for
markers that are 10 m apart, every speed will be doubled.

**3. Analyze**, using the scale from step 2.

```bash
sprintpose analyze run.mp4 --ppm 142.8
```

YOLO weights download on first use.

| Output | Contents |
| --- | --- |
| `summary.json` | Speeds, distances, detection rates, joint ranges, settings |
| `frames.csv` | Position, velocity, joint angles and angular velocity per frame |
| `steps.csv` | Length, time and frequency of each step (experimental) |
| `report.pdf` | Speed and joint angle plots |
| `skeleton.mp4` | Skeleton on a plain background |

`--footage` draws over the original video with the tracked athlete's head
covered. That does not make it anonymous. Other people in view are not covered,
and clothing, build and location can still identify someone.

## How it works

1. YOLO finds the largest person in each frame.
2. MediaPipe Pose runs on a crop around them.
3. Landmarks are mapped back to the full frame. The crop follows the athlete,
   so distances measured inside it would be wrong.
4. Signals are low-pass filtered, then differentiated.

More detail is in [docs/method.md](docs/method.md).

## Limitations

- **Not a validated instrument.** The study behind it was a single-athlete
  pilot. Check it against your own reference before relying on it.
- **2D only.** Movement toward or away from the camera is not measured, and one
  scale is used for the whole frame.
- **Maximum speed depends on settings.** It is an average over a window, 1 s by
  default. Report the window and filter with any result.
- **One athlete at a time.** The largest person in each frame is tracked. Brief
  jumps to someone else are dropped with a warning, but longer ones are not.
- **Hidden limbs are estimates.** MediaPipe guesses landmarks it cannot see, and
  they are not marked in the output.
- **Steps are experimental.** Contacts are inferred from foot speed, are only as
  fine as the frame rate, and are unreliable during turns.
- **No forces.** It does not estimate ground reaction force, joint load or leg
  stiffness.
- Not for medical or injury-risk decisions.

## Differences from the paper

This is a cleaned and corrected version, not the exact code used for the paper.
It fixes the speed calculation, joint angle scaling and step detection, so its
numbers will differ from the published ones. It also leaves out the impact and
leg stiffness estimates, which need force data.

The step lengths in the paper, and its comparison of speed and step results,
came from the earlier code. Do not treat them as expected output from this
version.

## Privacy

Video of a person, and measurements taken from it, are personal data. Get
consent before filming or sharing. `.gitignore` blocks common video,
image and result files, but check what you are committing.

## Tests

```bash
pip install ".[test]"
pytest
```

The tests use synthetic motion with known answers, so no video is needed.

## Citation

Davis, S., Kahn, J., & Sweeney, K. (2026). A Pilot Comparison of Open-Source and
Proprietary Player Tracking Systems for Collegiate Athletics. *Proceedings of
the 59th Hawaii International Conference on System Sciences*.
https://doi.org/10.24251/HICSS.2026.180

## License

Copyright (C) 2026 Sean Davis. Released under [AGPL-3.0](LICENSE). The YOLO code and models from Ultralytics are also
AGPL-3.0.
