"""Inspect a URDF without importing a simulator."""

import argparse
import json
from pathlib import Path

from .model import RobotModel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("urdf", type=Path)
    parser.add_argument("--tool-frame", required=True)
    parser.add_argument(
        "--initial-joints",
        type=Path,
        help="JSON mapping of joint names to SI positions",
    )
    parser.add_argument("--package-dir", action="append", default=[], type=Path)
    args = parser.parse_args()
    initial = (
        json.loads(args.initial_joints.read_text()) if args.initial_joints else None
    )
    robot = RobotModel(
        args.urdf, args.tool_frame, initial, package_dirs=args.package_dir
    )
    print(json.dumps(robot.inventory(), indent=2))


if __name__ == "__main__":
    main()
