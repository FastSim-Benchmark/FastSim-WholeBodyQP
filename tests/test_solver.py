"""Geometry, derivative and rejection tests for the independent solver."""

import os
from pathlib import Path

import coal
import numpy as np
import pinocchio as pin
import pytest

from fastsim_wholebody_qp import AxialGraspTarget, Obstacle
from fastsim_wholebody_qp.examples.g2_door.preset import G2DoorQP as WholeBodyQP
from fastsim_wholebody_qp.examples.g2_door.preset import create_robot
from fastsim_wholebody_qp.examples.g2_door.scene import (
    HANDLE_LOCAL,
    HINGE,
    TOOL_LOCAL,
    axial_grasp_target,
    door_obstacles,
    door_pose,
    grasp_pose,
)
from fastsim_wholebody_qp.model import distance


@pytest.fixture(scope="module")
def robot():
    root = os.environ.get("G2_ASSET_ROOT")
    if root is None:
        pytest.skip("Set G2_ASSET_ROOT to the existing SVN G2 directory")
    return create_robot(Path(root))


def test_revolute_pose_preserves_radius_and_rotates_attitude():
    initial = grasp_pose(0.0)
    moved = grasp_pose(-0.8)
    rotation = pin.exp3(np.array([0.0, 0.0, -0.8]))
    np.testing.assert_allclose(
        moved.translation - HINGE, rotation @ (initial.translation - HINGE)
    )
    np.testing.assert_allclose(moved.rotation, rotation @ initial.rotation)
    np.testing.assert_allclose(
        (door_pose(-0.8).inverse() * moved).translation, TOOL_LOCAL
    )


def test_signed_distance_and_moving_point_velocity():
    sphere, box = coal.Sphere(0.05), coal.Box(0.1, 0.2, 0.2)
    sphere_pose = pin.SE3(np.eye(3), np.array([0.15, 0.0, 0.0]))
    box_pose = pin.SE3.Identity()
    d, p1, p2 = distance(sphere, sphere_pose, box, box_pose)
    assert d == pytest.approx(0.05, abs=1e-8)
    obstacle = Obstacle(
        "box", box, box_pose, np.array([0.1, 0.0, 0.0]), np.array([0.0, 0.0, 0.2])
    )
    velocity = obstacle.velocity_at(p2)
    eps = 1e-6
    shifted = pin.SE3(
        pin.exp3(obstacle.angular_velocity * eps), obstacle.linear_velocity * eps
    )
    new_d, _, _ = distance(sphere, sphere_pose, box, shifted)
    assert (new_d - d) / eps == pytest.approx(-((p1 - p2) / d) @ velocity, abs=1e-5)


def test_tool_and_mimic_finger_jacobians(robot):
    q = robot.q0.copy()
    joint = robot.model.joints[robot.model.getJointId("idx71_gripper_r_inner_joint1")]
    q[joint.idx_q] = -0.3
    direction = np.zeros(robot.model.nv)
    direction[joint.idx_v] = 0.4
    direction[:3] = [0.1, -0.1, 0.2]
    for name in ("right_gripper_center", "gripper_r_right_support_link"):
        robot.update(q)
        frame = robot.model.getFrameId(name)
        point = robot.pose(name).act(np.array([0.01, 0.02, 0.03]))
        derivative = robot.point_jacobian(frame, point) @ direction
        robot.update(pin.integrate(robot.model, q, direction * 1e-6))
        displaced = robot.pose(name).act(np.array([0.01, 0.02, 0.03]))
        np.testing.assert_allclose((displaced - point) / 1e-6, derivative, atol=2e-6)


def test_door_twist_is_shifted_once_from_hinge_to_witness():
    pose = door_pose(-0.5)
    omega = np.array([0.0, 0.0, -0.2])
    obstacle = door_obstacles(pose, np.zeros(3), omega)[1]
    witness = obstacle.pose.act(np.array([0.01, 0.01, 0.04]))
    expected = np.cross(omega, witness - HINGE)
    np.testing.assert_allclose(obstacle.velocity_at(witness), expected, atol=1e-12)
    eps = 1e-6
    moved = door_pose(-0.5 - 0.2 * eps).act(pose.actInv(witness))
    np.testing.assert_allclose((moved - witness) / eps, expected, atol=1e-7)


def test_physical_joint_stop_takes_priority_over_smoothness(robot):
    robot.update(robot.q0)
    solver = WholeBodyQP(robot, 0)
    joint = robot.model.joints[robot.model.getJointId("idx62_arm_r_joint2")]
    q = robot.q0.copy()
    q[joint.idx_q] = robot.model.lowerPositionLimit[joint.idx_q]
    solver.previous[joint.idx_v] = -0.3
    result = solver.step(q, robot.pose("right_gripper_center"), [])
    assert result.velocity is not None
    assert result.velocity[joint.idx_v] >= -1e-4
    assert result.max_violation < 1e-4


def test_qp_success_and_hard_bounds(robot):
    robot.update(robot.q0)
    solver = WholeBodyQP(robot, 0)
    result = solver.step(robot.q0, robot.pose("right_gripper_center"), [])
    assert result.status == "solved"
    assert result.velocity.shape == (35,)
    assert result.max_violation < 1e-4
    assert np.all(np.abs(result.velocity) <= solver.vmax + 1e-4)
    assert len(solver.self_pairs) > 500


def test_closed_pad_grasp_clears_inner_link(robot):
    q = robot.q0.copy()
    joint = robot.model.joints[robot.model.getJointId("idx71_gripper_r_inner_joint1")]
    q[joint.idx_q] = -0.78
    robot.update(q)
    tool = robot.pose("right_gripper_center")
    handle = (
        tool
        * grasp_pose(0.0).inverse()
        * door_pose(0.0)
        * pin.SE3(np.eye(3), HANDLE_LOCAL)
    )
    gaps = {}
    for i, obj in enumerate(robot.geometry.geometryObjects):
        if obj.name.startswith("gripper_r_"):
            gaps[obj.name] = distance(
                obj.geometry, robot.geom_data.oMg[i], coal.Cylinder(0.012, 0.18), handle
            )[0]
    for side in ("left", "right"):
        # Penetration at the unloaded closing target produces physical preload;
        # actual pads stop against the handle in the physics simulation.
        assert gaps[f"gripper_r_{side}_support_link_0"] < -0.002
        assert gaps[f"gripper_r_{side}_inner_link_0"] > 0.015


def test_base_weight_changes_whole_body_allocation(robot):
    displacements = []
    for weight in (1.0, 80.0):
        robot.update(robot.q0)
        target = robot.pose("right_gripper_center")
        target.translation += np.array([0.1, 0.1, 0.0])
        solver = WholeBodyQP(robot, 0, base_weight=weight)
        q = robot.q0.copy()
        for _ in range(200):
            result = solver.step(q, target, [])
            assert result.velocity is not None
            q = pin.integrate(robot.model, q, result.velocity * solver.dt)
        robot.update(q)
        assert (
            np.linalg.norm(
                robot.pose("right_gripper_center").translation - target.translation
            )
            < 0.003
        )
        displacements.append(float(np.linalg.norm(q[:2] - robot.q0[:2])))
    assert displacements[1] < 0.5 * displacements[0]


def test_unavoidable_collision_rejects_command(robot):
    robot.update(robot.q0)
    obstacle = Obstacle("enclosing_box", coal.Box(4.0, 4.0, 4.0), pin.SE3.Identity())
    solver = WholeBodyQP(robot, 1)
    result = solver.step(robot.q0, robot.pose("right_gripper_center"), [obstacle])
    assert result.velocity is None
    assert result.minimum_distance < 0


def test_invalid_inputs_rejected(robot):
    with pytest.raises(ValueError, match="base_weight"):
        WholeBodyQP(robot, 0, base_weight=0.0)
    solver = WholeBodyQP(robot, 0)
    q = robot.q0.copy()
    q[0] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        solver.step(q, pin.SE3.Identity(), [])
    with pytest.raises(ValueError, match="layout"):
        solver.step(robot.q0, pin.SE3.Identity(), [None])


def test_axial_grasp_frees_spin_about_contact_point():
    target = axial_grasp_target(0.0)
    rotation = pin.exp3(target.axis * 0.7) @ grasp_pose(0.0).rotation
    pose = pin.SE3(rotation, target.point - rotation @ target.tool_point)
    error, jac = target.linearize(pose, np.eye(6))
    np.testing.assert_allclose(error, 0.0, atol=1e-12)
    spin = np.r_[-np.cross(target.axis, rotation @ target.tool_point), target.axis]
    np.testing.assert_allclose(jac @ spin, 0.0, atol=1e-12)
    assert np.linalg.matrix_rank(jac) == 5


def test_axial_grasp_jacobian_and_cone(robot):
    robot.update(robot.q0)
    pose = robot.pose("right_gripper_center")
    target = axial_grasp_target(-0.3)
    jac = pin.getFrameJacobian(
        robot.model, robot.data, robot.tool, pin.LOCAL_WORLD_ALIGNED
    )
    error, derivative = target.linearize(pose, jac)
    direction = np.linspace(-0.2, 0.2, robot.model.nv)
    robot.update(pin.integrate(robot.model, robot.q0, direction * 1e-6))
    new_error, _ = target.linearize(robot.pose("right_gripper_center"), jac)
    np.testing.assert_allclose(
        (new_error - error) / 1e-6, derivative @ direction, atol=2e-6
    )
    rotation = (
        pin.exp3(np.array([target.max_tilt, 0.0, 0.0])) @ grasp_pose(0.0).rotation
    )
    tilted = pin.SE3(rotation, target.point - rotation @ target.tool_point)
    row, lower = target.cone_constraint(tilted, np.eye(6))
    assert abs(lower) < 1e-10
    assert row @ np.array([0.0, 0.0, 0.0, 0.1, 0.0, 0.0]) < lower - 0.001


def test_axial_target_and_base_coordinates_remain_active(robot):
    robot.update(robot.q0)
    pose = robot.pose("right_gripper_center")
    target = AxialGraspTarget(
        pose.translation + np.array([0.1, 0.1, 0.0]),
        pose.rotation[:, 1],
        np.zeros(3),
        np.array([0.0, 1.0, 0.0]),
    )
    solver = WholeBodyQP(robot, 0, base_weight=30.0)
    q = robot.q0.copy()
    for _ in range(250):
        result = solver.step(q, target, [])
        assert result.velocity is not None
        q = pin.integrate(robot.model, q, result.velocity * solver.dt)
    robot.update(q)
    assert (
        np.linalg.norm(robot.pose("right_gripper_center").translation - target.point)
        < 0.003
    )
    assert np.linalg.norm(q[:2] - robot.q0[:2]) > 1e-4
    for name in ("joint_mobile_forward", "joint_mobile_side", "joint_mobile_yaw"):
        idx = robot.model.joints[robot.model.getJointId(name)].idx_v
        assert solver.vmax[idx] > 0.0


def test_invalid_grasp_axes_and_tilt_rejected():
    with pytest.raises(ValueError, match="unit length"):
        AxialGraspTarget(
            np.zeros(3), np.zeros(3), np.zeros(3), np.array([0.0, 0.0, 1.0])
        )
    with pytest.raises(ValueError, match="max_tilt"):
        axial_grasp_target(0.0, max_tilt=np.pi)
