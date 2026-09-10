"""G2 asset layout, initial posture and audited example-specific policies."""

import json
from importlib.resources import files
from pathlib import Path

import numpy as np

from fastsim_wholebody_qp import (
    CollisionPolicy,
    JointMotion,
    RobotModel,
    SolverConfig,
    WholeBodyQP,
)

URDF_RELATIVE = Path("assets/g2_crsb_swiftpicker/urdf/g2_crsB_swiftpicker_curobo.urdf")
USD_RELATIVE = Path("assets/g2_crsb_swiftpicker/usd/g2_crsB_swiftpicker.usda")
RIGHT_GRIPPER = "idx71_gripper_r_inner_joint1"
LEFT_GRIPPER = "idx31_gripper_l_inner_joint1"
BASE_JOINTS = ("joint_mobile_forward", "joint_mobile_side", "joint_mobile_yaw")


def create_robot(asset_root: Path, *, tool_frame="right_gripper_center") -> RobotModel:
    initial = json.loads(files(__package__).joinpath("initial_joints.json").read_text())
    return RobotModel(Path(asset_root) / URDF_RELATIVE, tool_frame, initial)


def collision_policy(robot: RobotModel) -> CollisionPolicy:
    """Reproduce the validated G2 mechanism exclusions, and enumerate them.

    The two-ancestor heuristic is specific to this preset. It is not a default
    policy for a new robot. Same-gripper internal linkage pairs are excluded.
    """
    parents = list(robot.model.parents)

    def adjacent(a, b):
        for _ in range(3):
            if a == b:
                return True
            a = parents[a]
        return False

    pairs = set()
    objects = robot.geometry.geometryObjects
    for i, a in enumerate(objects):
        af = robot.model.frames[a.parentFrame].name
        for b in list(objects)[:i]:
            bf = robot.model.frames[b.parentFrame].name
            same_gripper = any(
                af.startswith(f"gripper_{s}_") and bf.startswith(f"gripper_{s}_")
                for s in ("l", "r")
            )
            if (
                same_gripper
                or adjacent(a.parentJoint, b.parentJoint)
                or adjacent(b.parentJoint, a.parentJoint)
            ):
                pairs.add(tuple(sorted((af, bf))))
    return CollisionPolicy(tuple(sorted(pairs)))


class G2DoorQP(WholeBodyQP):
    """G2 door-task adapter: enabled weighted base and physical gripper stages."""

    def __init__(
        self,
        robot,
        obstacle_count,
        dt=0.01,
        base_weight=30.0,
        safe_distance=0.015,
        max_iterations=1500,
    ):
        if not np.isfinite(base_weight) or base_weight <= 0:
            raise ValueError("base_weight must be positive and finite")
        motion = {}
        for name in robot.independent:
            if name in BASE_JOINTS:
                motion[name] = JointMotion(
                    0.25 if "yaw" in name else 0.12, 0.02 * base_weight, 0.4
                )
            elif "body_joint" in name:
                motion[name] = JointMotion(0.35, 0.08)
            elif "head_joint" in name or "chassis" in name:
                motion[name] = JointMotion(weight=0.20)
            elif "gripper" in name:
                motion[name] = JointMotion(weight=0.05)
        super().__init__(
            robot,
            obstacle_count,
            config=SolverConfig(
                dt=dt,
                safe_distance=safe_distance,
                max_iterations=max_iterations,
                joint_motion=motion,
                collision_policy=collision_policy(robot),
            ),
        )

    def step(
        self, q, target, obstacles, gripper_target=0.0, avoid=True, *, point_tasks=()
    ):
        return super().step(
            q,
            target,
            obstacles,
            point_tasks=point_tasks,
            joint_targets={
                RIGHT_GRIPPER: gripper_target
                if self.robot.tool_frame == "right_gripper_center"
                else 0.0,
                LEFT_GRIPPER: gripper_target
                if self.robot.tool_frame == "left_gripper_center"
                else 0.0,
            },
            avoid=avoid,
        )
