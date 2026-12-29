# Method

## Coordinates

All positions are in full-frame pixels, the same frame the calibration is
measured in. The crop passed to MediaPipe is scaled equally on both axes, and
landmarks are converted back to full-frame pixels before any calculation. This
matters twice:

- The crop moves with the athlete, so displacement inside it is close to zero.
- Angles computed from normalized 0-1 coordinates are distorted unless the crop
  is square.

## Speed

The horizontal center of the detection box is gap-filled, filtered with a
fourth-order Butterworth filter (4 Hz), applied forward and backward so it adds
no delay, and divided by pixels per meter. Frames before the first and after the
last detection are left out. A frame more than 1.5 m from the median position
around it is treated as a missed detection.

| Value | Definition |
| --- | --- |
| `max_speed` | Largest net displacement over a window (1 s), divided by the window |
| `peak_instant_speed` | Largest absolute value of the derivative |
| `path_length_m` | Total distance, counting both directions |
| `net_displacement_m` | Distance from first to last position |

A shorter window or a higher cutoff gives a higher maximum. Choose them before
comparing with a reference system, not to match it.

## Joint angles

Knee is hip-knee-ankle and hip is shoulder-hip-knee, with 180 degrees being
straight. Angles are filtered at 6 Hz, then differentiated. Pose models can
confuse the left and right legs when they cross, which appears as a jump.

## Steps (experimental)

With a fixed camera, a planted foot is nearly still while the body passes over
it. A contact is a run of at least 0.05 s in which:

- the foot moves at less than half the body's speed,
- it is the lower of the two feet, and
- the body is moving faster than 1.5 m/s.

If a left and a right contact overlap, the stiller foot is kept. Step length is
the distance between consecutive contacts on opposite feet. Contact time
reads long, because the foot is already slow just before and after it is
planted. On synthetic runs with true contacts of 0.08 to 0.20 s, it came out
0.02 to 0.07 s too long. Do not compare it with force plate values.

## Left out on purpose

Leg stiffness, impact and braking measures need force data that video does not
provide.
