"""Replay measured G2 states through Mission's numerical boundary (no simulator).

Requires Mission, G2 assets and an existing geometry-handoff trace. Measures the
entire numerical step, including CPU/GPU transfer. Does not measure capture,
control submission, tracking, or physical opening success.
"""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import coal
import numpy as np
import pinocchio as pin

from fastsim_wholebody_qp import Obstacle, PointTarget
from fastsim_wholebody_qp.examples.g2_door.framed_scene import FramedDoor
from fastsim_wholebody_qp.examples.g2_door.preset import G2DoorQP, create_robot


def main():
    from fastsim_plugin_mission.task.unisolver.backends.wholebody_qp.backend import (
        WholeBodyQPBackend,
    )
    from fastsim_plugin_mission.task.unisolver.backends.wholebody_qp.config import (
        WholeBodyQPConfig,
    )
    from fastsim_plugin_mission.task.unisolver.wholebody import WholeBodyProblem

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--device",
        help="Visible CUDA selector, e.g. cuda:1; default: current CUDA device",
    )
    args = parser.parse_args()
    trace = [json.loads(line) for line in args.trace.read_text().splitlines()]
    indices = list(range(1000, 1030)) + list(range(3000, 3030))
    robot = create_robot(args.assets)
    preset = G2DoorQP(robot, 8, dt=1 / 120)
    config = WholeBodyQPConfig(
        str(robot.urdf),
        robot.tool_frame,
        robot.model.frames[1].name,
        dt=preset.dt,
        safe_distance=preset.safe_distance,
        activation_distance=preset.config.activation_distance,
        joint_motion={k: asdict(v) for k, v in preset.config.joint_motion.items()},
        excluded_frame_pairs=preset.config.collision_policy.excluded_frame_pairs,
        obstacle_capacity=256,
    )
    scene, problems = FramedDoor(), []
    for i in indices:
        r = trace[i]
        q = robot.configuration(r["joints"])
        robot.update(q)
        pose = r["door_pose"]
        door = pin.SE3(pin.Quaternion(pose[6], *pose[3:6]).matrix(), np.array(pose[:3]))
        velocity = np.array(r["door_velocity"])
        obstacles = scene.obstacles(door, velocity[:3], velocity[3:])
        if r["phase"] == "push":
            for obstacle in obstacles:
                if obstacle.name == "door_panel":
                    obstacle.allowed_frames |= scene.push_frames
        target = (
            scene.axial_target(r["angle"] + 0.005)
            if r["phase"] == "pull"
            else robot.pose(robot.tool_frame)
        )
        tasks = (
            ()
            if r["assist_target"] is None
            else (PointTarget(r["assist_frame"], np.array(r["assist_target"])),)
        )
        problems.append(
            WholeBodyProblem(
                q,
                target,
                tuple(obstacles),
                tasks,
                {
                    "idx71_gripper_r_inner_joint1": r["joints"][
                        "idx71_gripper_r_inner_joint1"
                    ],
                    "idx31_gripper_l_inner_joint1": 0.0,
                },
            )
        )
    preset.close()
    report = {"source_indices": indices, "scope": __doc__, "runs": []}
    for extra_count in (0, 248):
        shape = coal.Box(0.1, 0.1, 0.1)
        extra = tuple(
            Obstacle(
                f"far_{i}", shape, pin.SE3(np.eye(3), np.array([5 + i * 0.2, 2, 1]))
            )
            for i in range(extra_count)
        )
        workload = [replace(p, obstacles=p.obstacles + extra) for p in problems]
        solutions = {}
        for mode in ("cpu", "cuda"):
            backend = WholeBodyQPBackend(
                replace(
                    config,
                    geometry_backend=mode,
                    geometry_device=args.device if mode == "cuda" else None,
                )
            )
            session = backend.start()
            samples, xs = [], []
            try:
                for _ in range(5):
                    session.step(workload[0])
                for _ in range(3):
                    session.reset(posture=robot.q0)
                    for problem in workload:
                        start = perf_counter()
                        result = session.step(problem)
                        samples.append((perf_counter() - start) * 1000)
                        if result.velocity is None:
                            raise RuntimeError(result.status)
                        xs.append(result.velocity)
                solutions[mode] = np.array(xs)
                entry = {
                    "backend": mode,
                    "obstacles": len(workload[0].obstacles),
                    "steps": len(samples),
                    "p50_ms": float(np.median(samples)),
                    "p95_ms": float(np.quantile(samples, 0.95)),
                }
                report["runs"].append(entry)
                print(json.dumps(entry), flush=True)
            finally:
                backend.close()
        error = float(np.max(np.abs(solutions["cpu"] - solutions["cuda"])))
        assert error <= 1e-4, error
        report["runs"][-1]["max_velocity_error_vs_cpu"] = error
    args.output.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
