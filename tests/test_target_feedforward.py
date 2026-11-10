"""Moving targets use the derivative of their existing numerical residuals."""

import coal
import numpy as np
import pinocchio as pin
import pytest

from fastsim_wholebody_qp import (
    AxialGraspTarget,
    Obstacle,
    PointTarget,
    PoseTarget,
    RevolutePath,
    RobotModel,
    WholeBodyQP,
)


def moving_pose(pose, twist, time):
    """Independent target-origin derivative in the common fixed model frame."""
    return pin.SE3(
        pin.exp3(twist[3:] * time) @ pose.rotation,
        pose.translation + twist[:3] * time,
    )


def pose_error(current, target):
    return pin.log6(current.actInv(target)).vector


def error_target_derivative(current, target, twist, eps=1e-7):
    return (
        pose_error(current, moving_pose(target, twist, eps))
        - pose_error(current, moving_pose(target, twist, -eps))
    ) / (2 * eps)


@pytest.fixture
def spatial_robot(tmp_path):
    path = tmp_path / "spatial.urdf"
    parts = ['<robot name="spatial"><link name="world"/>']
    parent = "world"
    for name, kind, axis in (
        ("x", "prismatic", "1 0 0"),
        ("y", "prismatic", "0 1 0"),
        ("z", "prismatic", "0 0 1"),
        ("roll", "revolute", "1 0 0"),
        ("pitch", "revolute", "0 1 0"),
        ("yaw", "revolute", "0 0 1"),
    ):
        parts.append(
            f'<link name="{name}_link"/><joint name="{name}" type="{kind}">'
            f'<parent link="{parent}"/><child link="{name}_link"/>'
            f'<axis xyz="{axis}"/><limit lower="-2" upper="2" '
            'effort="10" velocity="1"/></joint>'
        )
        parent = name + "_link"
    parts.append(
        '<link name="tool"><collision><geometry><sphere radius="0.02"/>'
        '</geometry></collision></link><joint name="tcp" type="fixed">'
        '<parent link="yaw_link"/><child link="tool"/>'
        '<origin xyz="0.12 -0.04 0.08"/></joint></robot>'
    )
    path.write_text("".join(parts))
    return RobotModel(path, "tool")


@pytest.mark.parametrize("angle", [0.0, 0.7, 2.2])
def test_pose_reference_error_derivative_with_nonzero_pose_error(angle):
    current = pin.SE3(pin.exp3(np.array([0.3, -0.4, 0.1])), np.array([0.4, -0.3, 0.8]))
    target = pin.SE3(pin.exp3(np.array([0.0, angle, 0.2])), np.array([-0.2, 0.6, 0.5]))
    twist = np.array([0.12, -0.08, 0.03, -0.2, 0.07, 0.15])
    np.testing.assert_allclose(
        PoseTarget(target, twist)._error_rate(current),
        error_target_derivative(current, target, twist),
        atol=1e-8,
        rtol=1e-7,
    )


def test_target_origin_velocity_is_not_shifted_to_the_model_origin():
    pose = pin.SE3(pin.exp3(np.array([0.2, -0.3, 0.5])), np.array([3.0, -2.0, 1.0]))
    twist = np.array([0.1, 0.2, -0.1, 0.3, -0.2, 0.4])
    target = PoseTarget(pose, twist)
    expected = np.r_[pose.rotation.T @ twist[:3], pose.rotation.T @ twist[3:]]
    np.testing.assert_allclose(target._error_rate(pose), expected, atol=1e-12)
    np.testing.assert_allclose(
        target._error_rate(pose), error_target_derivative(pose, pose, twist), atol=1e-8
    )


def test_pose_derivative_is_invariant_to_common_fixed_frame_rotation_and_translation():
    current = pin.SE3(pin.exp3(np.array([-0.3, 0.2, 0.4])), np.array([0.1, -0.5, 0.7]))
    target = pin.SE3(pin.exp3(np.array([0.5, -0.4, 0.1])), np.array([-0.4, 0.3, 1.2]))
    change = pin.SE3(pin.exp3(np.array([0.6, 0.3, -0.4])), np.array([4.0, -3.0, 2.0]))
    twist = np.array([0.1, -0.2, 0.3, -0.1, 0.2, 0.15])
    transformed_twist = np.r_[change.rotation @ twist[:3], change.rotation @ twist[3:]]
    first = PoseTarget(target, twist)._error_rate(current)
    second = PoseTarget(change * target, transformed_twist)._error_rate(
        change * current
    )
    np.testing.assert_allclose(first, second, atol=1e-12)
    np.testing.assert_allclose(
        second,
        error_target_derivative(change * current, change * target, transformed_twist),
        atol=1e-8,
    )


@pytest.mark.parametrize("rate", [-0.2, 0.0, 0.2])
def test_hinge_pose_and_twist_give_the_same_error_derivative(rate):
    axis = np.array([1.0, 2.0, -1.0])
    axis /= np.linalg.norm(axis)
    path = RevolutePath(
        np.array([0.2, -0.3, 0.1]),
        axis,
        pin.SE3(pin.exp3(np.array([0.1, 0.3, -0.2])), np.array([0.8, 0.2, 1.0])),
    )
    angle, eps = 0.6, 1e-7
    current = path.pose(0.1)
    derivative = (
        pose_error(current, path.pose(angle + rate * eps))
        - pose_error(current, path.pose(angle - rate * eps))
    ) / (2 * eps)
    np.testing.assert_allclose(
        PoseTarget(path.pose(angle), path.twist(angle, rate))._error_rate(current),
        derivative,
        atol=1e-8,
    )


def test_qp_pose_feedforward_linear_term_matches_two_independent_derivatives(
    spatial_robot,
):
    robot = spatial_robot
    q = robot.configuration(dict(x=0.1, y=-0.15, z=0.05, roll=0.4, pitch=-0.5, yaw=0.3))
    target = pin.SE3(pin.exp3(np.array([-0.3, 0.2, 0.5])), np.array([0.4, -0.2, 0.3]))
    twist = np.array([0.1, -0.15, 0.06, -0.2, 0.1, 0.12])
    legacy, moving = WholeBodyQP(robot, 0), WholeBodyQP(robot, 0)
    try:
        legacy.step(q, target)
        moving.step(q, PoseTarget(target, twist))
        robot.update(q)
        current = robot.pose("tool").copy()
        reference_rate = error_target_derivative(current, target, twist)
        eps = 1e-7
        columns = []
        for index in range(robot.model.nv):
            delta = np.zeros(robot.model.nv)
            delta[index] = eps
            robot.update(pin.integrate(robot.model, q, delta))
            plus = pose_error(robot.pose("tool"), target)
            robot.update(pin.integrate(robot.model, q, -delta))
            minus = pose_error(robot.pose("tool"), target)
            columns.append((plus - minus) / (2 * eps))
        derivative = np.column_stack(columns)
        cost = np.array([8.0, 8.0, 8.0, 4.0, 4.0, 4.0])
        expected = derivative.T @ (cost**2 * reference_rate)
        np.testing.assert_array_equal(
            moving.last_problem["P"], legacy.last_problem["P"]
        )
        np.testing.assert_allclose(
            moving.last_problem["c"] - legacy.last_problem["c"], expected, atol=3e-7
        )
    finally:
        robot.update(q)
        legacy.close()
        moving.close()


@pytest.mark.parametrize("speed", [-0.05, 0.05])
def test_moving_prismatic_reference_tracks_without_feedback_lag(tiny_robot, speed):
    robot = tiny_robot
    initial = robot.pose("tool").copy()
    errors = []
    for feedforward in (False, True):
        solver = WholeBodyQP(robot, 0)
        q = robot.q0.copy()
        try:
            for step in range(200):
                target = initial.copy()
                target.translation[0] += speed * step * solver.dt
                reference = (
                    PoseTarget(target, np.array([speed, 0.0, 0.0, 0.0, 0.0, 0.0]))
                    if feedforward
                    else target
                )
                result = solver.step(q, reference)
                assert result.velocity is not None
                assert result.max_violation <= 1e-4
                if step == 0:
                    if feedforward:
                        assert sum(result.velocity) / speed > 0.9
                    else:
                        np.testing.assert_allclose(result.velocity, 0.0, atol=1e-12)
                q = pin.integrate(robot.model, q, result.velocity * solver.dt)
            robot.update(q)
            expected = initial.translation[0] + speed * 200 * solver.dt
            errors.append(abs(robot.pose("tool").translation[0] - expected))
        finally:
            solver.close()
    assert errors[1] < 0.1 * errors[0]
    assert errors[1] < 2e-4


@pytest.mark.parametrize("rate", [-0.15, 0.15])
def test_moving_hinge_reference_tracks_pose_after_actual_integration(
    spatial_robot, rate
):
    robot = spatial_robot
    path = RevolutePath(np.zeros(3), np.array([0.0, 0.0, 1.0]), robot.pose("tool"))
    errors = []
    for feedforward in (False, True):
        solver = WholeBodyQP(robot, 0)
        q = robot.q0.copy()
        try:
            for step in range(200):
                angle = rate * step * solver.dt
                reference = (
                    PoseTarget(path.pose(angle), path.twist(angle, rate))
                    if feedforward
                    else path.pose(angle)
                )
                result = solver.step(q, reference)
                assert result.velocity is not None
                assert result.max_violation <= 1e-4
                if step == 0:
                    yaw = robot.model.joints[robot.model.getJointId("yaw")].idx_v
                    if feedforward:
                        assert result.velocity[yaw] / rate > 0.9
                    else:
                        np.testing.assert_allclose(result.velocity, 0.0, atol=1e-12)
                q = pin.integrate(robot.model, q, result.velocity * solver.dt)
            robot.update(q)
            errors.append(
                np.linalg.norm(
                    pose_error(robot.pose("tool"), path.pose(rate * 200 * solver.dt))
                )
            )
        finally:
            solver.close()
    assert errors[1] < 0.1 * errors[0]
    assert errors[1] < 5e-4


@pytest.mark.parametrize("mapping", [False, True])
def test_zero_pose_feedforward_preserves_legacy_qp_and_point_velocity(
    tiny_robot, mapping
):
    robot = tiny_robot
    target = robot.pose("tool").copy()
    target.translation[0] += 0.05
    # A distinct existing point task still uses its original velocity field.
    secondary = PointTarget(
        "carriage", np.array([0.01, 0.0, 0.0]), velocity=np.array([0.02, 0.0, 0.0])
    )
    first, second = WholeBodyQP(robot, 0), WholeBodyQP(robot, 0)
    try:
        kwargs = {"point_tasks": (secondary,)}
        if mapping:
            a = first.step(robot.q0, frame_targets={"tool": target}, **kwargs)
            b = second.step(
                robot.q0, frame_targets={"tool": PoseTarget(target)}, **kwargs
            )
        else:
            a = first.step(robot.q0, target, **kwargs)
            b = second.step(robot.q0, PoseTarget(target), **kwargs)
        for name in ("P", "c", "A", "lower", "upper", "previous"):
            np.testing.assert_array_equal(
                first.last_problem[name], second.last_problem[name]
            )
        np.testing.assert_array_equal(a.velocity, b.velocity)
    finally:
        first.close()
        second.close()


def axial(robot, *, point_velocity=None):
    pose = robot.pose("tool")
    values = {} if point_velocity is None else {"point_velocity": point_velocity}
    return AxialGraspTarget(
        pose.translation.copy(),
        np.array([0.0, 0.0, 1.0]),
        np.zeros(3),
        np.array([0.0, 0.0, 1.0]),
        0.2,
        np.zeros(3),
        **values,
    )


def test_zero_axial_point_velocity_keeps_old_positional_arguments_and_matrices(
    tiny_robot,
):
    first, second = WholeBodyQP(tiny_robot, 0), WholeBodyQP(tiny_robot, 0)
    try:
        a = first.step(tiny_robot.q0, axial(tiny_robot))
        b = second.step(tiny_robot.q0, axial(tiny_robot, point_velocity=np.zeros(3)))
        for name in ("P", "c", "A", "lower", "upper", "previous"):
            np.testing.assert_array_equal(
                first.last_problem[name], second.last_problem[name]
            )
        np.testing.assert_array_equal(a.velocity, b.velocity)
    finally:
        first.close()
        second.close()


def test_axial_point_velocity_is_the_contact_point_residual_derivative(spatial_robot):
    robot = spatial_robot
    pose = robot.pose("tool").copy()
    local = np.array([0.03, -0.02, 0.04])
    point, velocity = pose.act(local), np.array([0.07, -0.04, 0.09])
    base = AxialGraspTarget(
        point, np.array([0.0, 0.0, 1.0]), local, np.array([0.0, 0.0, 1.0])
    )
    moving = AxialGraspTarget(
        point, base.axis, local, base.tool_axis, point_velocity=velocity
    )
    first, second = WholeBodyQP(robot, 0), WholeBodyQP(robot, 0)
    try:
        first.step(robot.q0, base)
        second.step(robot.q0, moving)
        robot.update(robot.q0)
        frame = robot.model.getFrameId("tool")
        jacobian = pin.getFrameJacobian(
            robot.model, robot.data, frame, pin.LOCAL_WORLD_ALIGNED
        )
        _, residual_jacobian = base.linearize(pose, jacobian)
        eps = 1e-7
        before = AxialGraspTarget(
            point - velocity * eps, base.axis, local, base.tool_axis
        )
        after = AxialGraspTarget(
            point + velocity * eps, base.axis, local, base.tool_axis
        )
        derivative = (
            after.linearize(pose, jacobian)[0] - before.linearize(pose, jacobian)[0]
        ) / (2 * eps)
        np.testing.assert_allclose(derivative, np.r_[-velocity, np.zeros(3)], atol=1e-9)
        costs = np.array([8.0, 8.0, 8.0, 1.0, 1.0, 1.0])
        np.testing.assert_array_equal(first.last_problem["P"], second.last_problem["P"])
        np.testing.assert_allclose(
            second.last_problem["c"] - first.last_problem["c"],
            residual_jacobian.T @ (costs**2 * derivative),
            atol=1e-8,
        )
    finally:
        first.close()
        second.close()


@pytest.mark.parametrize("kind", ["pose", "axial"])
def test_feedforward_cannot_override_held_coordinates_or_finite_ninety_percent_bounds(
    tiny_robot, kind
):
    robot = tiny_robot
    robot.model.lowerPositionLimit *= 0.9
    robot.model.upperPositionLimit *= 0.9
    q = robot.configuration({"base_x": 0.9, "arm_x": 0.72})
    robot.update(q)
    solver = WholeBodyQP(robot, 0)
    try:
        solver.set_held_positions({"base_x": 0.9})
        target = (
            PoseTarget(robot.pose("tool"), np.array([10.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
            if kind == "pose"
            else axial(robot, point_velocity=np.array([10.0, 0.0, 0.0]))
        )
        result = solver.step(q, target)
        assert result.velocity is not None
        assert abs(result.velocity[0]) <= 1e-4
        assert result.velocity[1] <= 1e-4
        assert np.all(np.abs(result.velocity) <= solver.vmax + 1e-4)
        assert result.max_violation <= 1e-4
    finally:
        solver.close()


@pytest.mark.parametrize("kind", ["pose", "axial"])
def test_moving_collision_constraint_still_overrides_opposing_feedforward(
    tiny_robot, kind
):
    robot = tiny_robot
    obstacle = Obstacle(
        "panel",
        coal.Box(0.1, 0.1, 0.1),
        pin.SE3(np.eye(3), np.array([0.11, 0.0, 0.0])),
        linear_velocity=np.array([-0.1, 0.0, 0.0]),
    )
    solver = WholeBodyQP(robot, 1)
    try:
        target = (
            PoseTarget(robot.pose("tool"), np.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.0]))
            if kind == "pose"
            else axial(robot, point_velocity=np.array([0.2, 0.0, 0.0]))
        )
        result = solver.step(robot.q0, target, (obstacle,))
        assert result.velocity is not None
        assert sum(result.velocity) <= -0.08 + 1e-4
        assert result.max_violation <= 1e-4
    finally:
        solver.close()


@pytest.mark.parametrize(
    "twist", [np.zeros(3), np.zeros(7), [np.nan] * 6, [np.inf] * 6]
)
def test_pose_target_rejects_invalid_twist(twist):
    with pytest.raises(ValueError, match="finite 6-vector"):
        PoseTarget(pin.SE3.Identity(), twist)


@pytest.mark.parametrize(
    "velocity", [np.zeros(2), np.zeros(4), [np.nan] * 3, [np.inf] * 3]
)
def test_axial_target_rejects_invalid_point_velocity(tiny_robot, velocity):
    with pytest.raises(ValueError, match="point_velocity"):
        axial(tiny_robot, point_velocity=velocity)


def test_pose_target_copies_inputs_and_refuses_an_invalid_rigid_pose():
    pose, twist = pin.SE3.Identity(), np.arange(6, dtype=float)
    target = PoseTarget(pose, twist)
    pose.translation[0] = 3.0
    twist[:] = 0.0
    np.testing.assert_array_equal(target.pose.translation, np.zeros(3))
    np.testing.assert_array_equal(target.twist, np.arange(6))
    with pytest.raises(ValueError, match="finite rigid transform"):
        PoseTarget(np.eye(4))
    bad = pin.SE3.Identity()
    bad.rotation = np.eye(3) * 2.0
    with pytest.raises(ValueError, match="finite rigid transform"):
        PoseTarget(bad)


@pytest.mark.parametrize("kind", ["pose", "axial"])
def test_in_place_nonfinite_feedforward_is_rejected_before_mutating_fk(
    tiny_robot, monkeypatch, kind
):
    solver = WholeBodyQP(tiny_robot, 0)
    try:
        target = (
            PoseTarget(tiny_robot.pose("tool")) if kind == "pose" else axial(tiny_robot)
        )
        (target.twist if kind == "pose" else target.point_velocity)[0] = np.nan
        monkeypatch.setattr(
            tiny_robot,
            "update",
            lambda *_: pytest.fail("invalid target cannot update FK"),
        )
        with pytest.raises(ValueError, match="finite"):
            solver.step(tiny_robot.q0, target)
    finally:
        solver.close()


@pytest.mark.parametrize("kind", ["pose", "axial"])
def test_feedforward_unknown_frame_is_rejected_before_mutating_fk(
    tiny_robot, monkeypatch, kind
):
    solver = WholeBodyQP(tiny_robot, 0)
    try:
        target = (
            PoseTarget(tiny_robot.pose("tool")) if kind == "pose" else axial(tiny_robot)
        )
        monkeypatch.setattr(
            tiny_robot,
            "update",
            lambda *_: pytest.fail("unknown frame cannot update FK"),
        )
        with pytest.raises(ValueError, match="unregistered tool frame"):
            solver.step(tiny_robot.q0, frame_targets={"unknown": target})
    finally:
        solver.close()
