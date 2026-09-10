"""Frame geometry remains fixed and protected throughout the right/left handoff."""

import os
from pathlib import Path

import coal
import numpy as np
import pinocchio as pin
import pytest

from fastsim_wholebody_qp.examples.g2_door.framed_scene import FramedDoor
from fastsim_wholebody_qp.examples.g2_door.handoff import DoorHandoff
from fastsim_wholebody_qp.examples.g2_door.preset import G2DoorQP, create_robot
from fastsim_wholebody_qp.model import distance


def test_moving_leaf_does_not_move_or_exempt_frame():
    scene = FramedDoor()
    fixed = scene.frame_obstacles()
    task = DoorHandoff(0.9)
    for phase in ("pull", "contact", "release", "push"):
        task.phase = phase
        obstacles = scene.obstacles(
            scene.pose(0.5), np.array([0.1, 0.2, 0.3]), np.array([0.0, 0.0, 0.2])
        )
        task.configure_contacts(obstacles)
        assert len(obstacles) == 8
        for actual, expected in zip(obstacles[4:], fixed, strict=True):
            assert actual.name == expected.name
            np.testing.assert_array_equal(
                actual.pose.homogeneous, expected.pose.homogeneous
            )
            np.testing.assert_array_equal(actual.linear_velocity, 0)
            np.testing.assert_array_equal(actual.angular_velocity, 0)
            assert not actual.allowed_frames


def test_leaf_can_swing_inside_the_frame_without_interpenetration():
    scene = FramedDoor()
    for angle in np.linspace(0.0, np.pi / 2, 31):
        obstacles = scene.obstacles(scene.pose(angle), np.zeros(3), np.zeros(3))
        for moving in obstacles[:4]:
            for fixed in obstacles[4:]:
                gap, _, _ = distance(moving.shape, moving.pose, fixed.shape, fixed.pose)
                assert gap > 0, (angle, moving.name, fixed.name, gap)


def test_right_pulls_left_pushes_on_positive_opening_arc():
    scene = FramedDoor()
    assert scene.pull_tool == "right_gripper_center"
    assert scene.push_tool == "left_gripper_center"
    assert all(name.startswith("gripper_r_") for name in scene.pull_frames)
    assert all(name.startswith("gripper_l_") for name in scene.push_frames)
    assert "gripper_l_camera_link" not in scene.push_frames
    start, opened = scene.grasp_pose(0), scene.grasp_pose(0.4)
    assert opened.translation[0] < start.translation[0]
    assert opened.translation[1] < start.translation[1]  # Swing toward robot right.
    assert np.linalg.det(opened.rotation) == pytest.approx(1)


def test_strike_jamb_blocks_early_edge_insertion_until_door_opens():
    scene = FramedDoor()
    jamb = next(o for o in scene.frame_obstacles() if o.name == "frame_strike_jamb")
    gaps = []
    for angle in (0.0, np.deg2rad(25)):
        point = scene.pose(angle).act(np.array([0.0675, 0.77, 1.4]))
        gaps.append(
            distance(
                coal.Sphere(0.005), pin.SE3(np.eye(3), point), jamb.shape, jamb.pose
            )[0]
        )
    assert gaps[0] < 0.0
    assert gaps[1] > 0.020


def test_right_gripper_command_is_not_sent_to_left_gripper():
    root = os.environ.get("G2_ASSET_ROOT")
    if root is None:
        pytest.skip("Set G2_ASSET_ROOT to the existing SVN G2 directory")
    scene = FramedDoor()
    robot = create_robot(Path(root), tool_frame=scene.pull_tool)
    solver = G2DoorQP(robot, 0)
    result = solver.step(robot.q0, robot.pose(scene.pull_tool), [], -0.3)
    assert result.velocity is not None
    right = robot.model.joints[robot.model.getJointId(scene.pull_joint)].idx_v
    left = robot.model.joints[robot.model.getJointId(scene.push_joint)].idx_v
    assert result.velocity[right] < -0.1
    assert abs(result.velocity[left]) < 1e-4
