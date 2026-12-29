"""Command line: sprintpose calibrate | analyze | demo"""

import argparse
import json
import sys
from pathlib import Path


def _save(track, scale, out_dir, args, video=None):
    from .metrics import analyze
    from .overlay import write_overlay_video
    from .report import write_report

    info = write_report(analyze(track, scale, args.window, args.cutoff), out_dir)
    write_overlay_video(track, Path(out_dir) / "skeleton.mp4", video)
    print(json.dumps(info, indent=2))
    for warning in info["warnings"]:
        print(f"Warning: {warning}", file=sys.stderr)
    print(f"Saved to {out_dir}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="sprintpose", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    c = sub.add_parser("calibrate", help="click two points a known distance apart")
    c.add_argument("video")
    c.add_argument("--distance", type=float, required=True,
                   help="real distance between the two points, in meters")
    c.add_argument("--frame", type=int, default=0)

    a = sub.add_parser("analyze", help="analyze a side-on running video")
    a.add_argument("video")
    a.add_argument("--ppm", type=float, required=True,
                   help="pixels per meter, from 'sprintpose calibrate'")
    a.add_argument("--model", default="yolov8s.pt", help="YOLO weights")
    a.add_argument("--fps", type=float,
                   help="true recording frame rate, for slow-motion video")
    a.add_argument("--footage", action="store_true",
                   help="draw over the footage with the athlete's head covered "
                        "(not anonymous, other people are not covered)")

    d = sub.add_parser("demo", help="run on a synthetic runner, no video needed")
    for p in (a, d):
        p.add_argument("--out", default="results")
        p.add_argument("--window", type=float, default=1.0,
                       help="max speed window, seconds")
        p.add_argument("--cutoff", type=float, default=4.0,
                       help="position filter cutoff, Hz")
    args = parser.parse_args(argv)

    try:
        if args.command == "calibrate":
            from .calibrate import calibrate_interactive
            scale = calibrate_interactive(args.video, args.distance, args.frame)
            if scale is None:
                print("Cancelled")
                return 1
            print(f"--ppm {scale:.2f}")
        elif args.command == "analyze":
            from .track import track_video
            track = track_video(
                args.video, args.model, fps=args.fps,
                progress=lambda n: n % 50 == 0 and print(f"{n} frames", file=sys.stderr))
            _save(track, args.ppm, args.out, args, args.video if args.footage else None)
        else:
            from .synthetic import synthetic_runner
            _save(synthetic_runner(noise_px=1.0), 80.0, args.out, args)
    except ValueError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
