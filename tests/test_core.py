"""Asset-free public API, configuration, solver and safety-boundary regressions."""

import importlib
import json
import sys

import coal
import numpy as np
import pinocchio as pin
import pytest

from fastsim_wholebody_qp import (
    CollisionPolicy,
    JointMotion,
    Obstacle,
    RevolutePath,
    RobotModel,
    SolverConfig,
    WholeBodyQP,
)


def test_core_import_and_example_import_do_not_load_simulator():
    for module in ("run_isaac", "audit_clearance", "verify_run"):
        importlib.import_module("fastsim_wholebody_qp.examples.g2_door." + module)
    assert "isaaclab" not in sys.modules
    assert "omni" not in sys.modules


def test_generic_robot_allocation_and_urdf_velocity_caps(tiny_robot):
    robot = tiny_robot
    speeds = []
    target = pin.SE3(np.eye(3), np.array([0.1, 0, 0]))
    for weight in (0.01, 500.0):
        solver = WholeBodyQP(
            robot,
            0,
            config=SolverConfig(joint_motion={"base_x": JointMotion(weight=weight)}),
        )
        result = solver.step(robot.q0, target, [])
        assert result.velocity is not None
        assert result.max_violation <= 1e-4
        np.testing.assert_allclose(solver.vmax, [0.5, 0.3])
        assert np.all(np.abs(result.velocity) <= solver.vmax + 1e-4)
        speeds.append(result.velocity[0])
    assert 0 < speeds[1] < speeds[0] / 10


def test_motion_modes_preserve_native_workspace_and_weight_metric(tiny_robot):
    solver = WholeBodyQP(tiny_robot, 0, obstacle_capacity=1, fixed_workspace=True)
    workspace = solver.solver
    motion = {"base_x": JointMotion(speed_limit=0.1, weight=5.0)}
    solver.configure_motion(joint_motion=motion)
    metric = solver.regularizer.copy()
    for speed in (0.2, 0.05, 0.1):
        solver.configure_motion(
            joint_motion={"base_x": JointMotion(speed_limit=speed, weight=5.0)}
        )
        np.testing.assert_array_equal(solver.regularizer, metric)
        result = solver.step(
            tiny_robot.q0, pin.SE3(np.eye(3), np.array([0.1, 0, 0])), []
        )
        assert result.velocity is not None
        assert abs(result.velocity[0]) <= speed + 1e-4
        assert solver.solver is workspace
    previous = solver.vmax.copy()
    with pytest.raises(ValueError, match="Unknown tool frame"):
        solver.configure_motion(joint_motion={}, tool_frame="missing")
    np.testing.assert_array_equal(solver.vmax, previous)
    solver.close()


def test_moving_obstacle_requires_retreat_and_excludes_only_allowed_pair(tiny_robot):
    obstacle = Obstacle(
        "panel",
        coal.Box(0.1, 0.1, 0.1),
        pin.SE3(np.eye(3), np.array([0.11, 0, 0])),
        np.array([-0.1, 0, 0]),
    )
    solver = WholeBodyQP(tiny_robot, 1)
    result = solver.step(tiny_robot.q0, pin.SE3.Identity(), [obstacle])
    assert result.minimum_distance == pytest.approx(0.02)
    assert result.velocity is not None
    assert sum(result.velocity) <= -0.08 + 1e-4
    obstacle.allowed_frames = frozenset({"tool"})
    result = solver.step(tiny_robot.q0, pin.SE3.Identity(), [obstacle])
    assert result.active_constraints == 0
    assert np.isinf(result.minimum_distance)
    panel = Obstacle(
        "second_panel", coal.Box(0.1, 0.1, 0.1), obstacle.pose, obstacle.linear_velocity
    )
    result = WholeBodyQP(tiny_robot, 2).step(
        tiny_robot.q0, pin.SE3.Identity(), [obstacle, panel]
    )
    assert result.active_constraints == 1
    assert sum(result.velocity) <= -0.08 + 1e-4


def test_unavoidable_moving_obstacle_is_rejected(tiny_robot, caplog):
    obstacle = Obstacle(
        "fast_panel",
        coal.Box(0.1, 0.1, 0.1),
        pin.SE3(np.eye(3), np.array([0.11, 0, 0])),
        np.array([-10.0, 0, 0]),
    )
    result = WholeBodyQP(tiny_robot, 1).step(
        tiny_robot.q0, pin.SE3.Identity(), [obstacle]
    )
    assert result.velocity is None
    assert "infeasible" in result.status
    (record,) = [
        r for r in caplog.records if r.getMessage().startswith("QP_REJECTION ")
    ]
    diagnostic = json.loads(record.getMessage().removeprefix("QP_REJECTION "))
    assert diagnostic["individual_conflict_count"] == 1
    (conflict,) = diagnostic["largest_conflicts"]
    assert conflict["constraint"][0] == "world"
    assert conflict["constraint"][2] == "fast_panel"
    assert conflict["deficit"] > 9
    assert conflict["obstacle_normal_velocity_m_s"] == pytest.approx(10.0)
    assert conflict["distance_m"] == pytest.approx(0.02)
    assert conflict["safe_distance_m"] == pytest.approx(0.015)
    assert conflict["clearance_correction_m_s"] == pytest.approx(-0.02)
    assert conflict["required_lower"] == pytest.approx(
        conflict["obstacle_normal_velocity_m_s"] + conflict["clearance_correction_m_s"]
    )


@pytest.mark.parametrize("position", [2.0, 1.01])
def test_joint_target_cannot_mask_out_of_bounds_state(tiny_robot, position):
    q = tiny_robot.q0.copy()
    q[0] = position
    result = WholeBodyQP(tiny_robot, 0).step(
        q, pin.SE3.Identity(), [], joint_targets={"base_x": None}
    )
    assert result.velocity is None
    assert result.status == "infeasible_joint_bounds"


def test_reset_clears_smoothing_and_warm_start(tiny_robot):
    solver = WholeBodyQP(tiny_robot, 0)
    target = pin.SE3(np.eye(3), np.array([0.1, 0, 0]))
    first = solver.step(tiny_robot.q0, target, [])
    solver.reset()
    np.testing.assert_array_equal(solver.previous, 0.0)
    again = solver.step(tiny_robot.q0, target, [])
    np.testing.assert_allclose(first.velocity, again.velocity, atol=1e-6)


@pytest.mark.parametrize(
    "kwargs",
    [{"dt": 0}, {"distance_gain": np.nan}, {"safe_distance": 0.1}, {"dt": 1.0}],
)
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        SolverConfig(**kwargs)


def test_unknown_configuration_and_invalid_input(tiny_robot):
    with pytest.raises(ValueError, match="joint preferences"):
        WholeBodyQP(
            tiny_robot, 0, config=SolverConfig(joint_motion={"missing": JointMotion()})
        )
    with pytest.raises(ValueError, match="frame pair"):
        WholeBodyQP(
            tiny_robot,
            0,
            config=SolverConfig(
                collision_policy=CollisionPolicy((("tool", "missing"),))
            ),
        )
    with pytest.raises(ValueError, match="tool frame"):
        RobotModel(tiny_robot.urdf, "missing")
    solver = WholeBodyQP(tiny_robot, 0)
    with pytest.raises(ValueError, match="shape"):
        solver.step(np.zeros(3), pin.SE3.Identity(), [])
    with pytest.raises(ValueError, match="joint target"):
        solver.step(
            tiny_robot.q0, pin.SE3.Identity(), [], joint_targets={"missing": 0.0}
        )
    with pytest.raises(ValueError, match="rigid transform"):
        solver.step(tiny_robot.q0, np.eye(4), [])


def test_arbitrary_axis_arc_and_twist_finite_difference():
    axis = np.array([1.0, 2.0, 3.0])
    axis /= np.linalg.norm(axis)
    path = RevolutePath(
        np.array([0.2, -0.1, 0.7]), axis, pin.SE3(np.eye(3), np.array([0.8, 0.1, 1.0]))
    )
    pose = path.pose(0.7)
    moved = path.pose(0.7 + 0.2e-6)
    twist = path.twist(0.7, 0.2)
    np.testing.assert_allclose(
        (moved.translation - pose.translation) / 1e-6, twist[:3], atol=1e-7
    )
    np.testing.assert_allclose(
        pin.log3(moved.rotation @ pose.rotation.T) / 1e-6, twist[3:], atol=1e-7
    )
    assert np.linalg.norm(pose.translation - path.origin) == pytest.approx(
        np.linalg.norm(path.reference_pose.translation - path.origin)
    )


def test_bad_axis_and_obstacle_rejected():
    with pytest.raises(ValueError, match="unit length"):
        RevolutePath(np.zeros(3), np.zeros(3), pin.SE3.Identity())
    with pytest.raises(ValueError, match="velocities"):
        Obstacle(
            "panel", coal.Sphere(0.1), pin.SE3.Identity(), np.array([np.nan, 0, 0])
        )


def test_measured_float32_quaternion_normalization_and_rejection():
    from fastsim_wholebody_qp.examples.g2_door.state import pose_from_xyzw
    from fastsim_wholebody_qp.model import valid_pose

    values = np.array([0, 0, 0, 0, 0, np.sin(0.4), np.cos(0.4)], dtype=np.float32)
    pose = pose_from_xyzw(values)
    assert valid_pose(pose)
    np.testing.assert_allclose(
        pose.rotation, pin.exp3(np.array([0, 0, 0.8])), atol=1e-7
    )
    for bad in (np.zeros(7), np.full(7, np.nan), np.zeros(6)):
        with pytest.raises(ValueError, match="Measured"):
            pose_from_xyzw(bad)


def test_self_collision_uses_relative_jacobian_and_explicit_exclusion(tiny_robot):
    urdf = tiny_robot.urdf
    urdf.write_text(
        urdf.read_text().replace(
            '<link name="carriage"/>',
            '<link name="carriage"><collision><origin xyz="-0.11 0 0"/>'
            '<geometry><sphere radius="0.04"/></geometry></collision></link>',
        )
    )
    robot = RobotModel(urdf, "tool")
    target = pin.SE3(np.eye(3), np.array([-0.2, 0, 0]))
    solver = WholeBodyQP(robot, 0)
    result = solver.step(robot.q0, target, [])
    assert len(solver.self_pairs) == 1
    assert result.active_constraints == 1
    assert result.minimum_distance == pytest.approx(0.03)
    assert result.velocity is not None
    # Base translation moves both witnesses equally; only arm_x changes separation.
    assert result.velocity[1] >= -0.06 - 1e-4
    excluded = WholeBodyQP(
        robot,
        0,
        config=SolverConfig(
            collision_policy=CollisionPolicy((("carriage", "tool"),)),
        ),
    )
    assert not excluded.self_pairs
    assert len(excluded.excluded_pairs) == 1


def test_continuous_and_mimic_coordinates_and_derivative(tmp_path):
    urdf = tmp_path / "mimic.urdf"
    urdf.write_text("""<robot name="synthetic_mimic">
      <link name="root"/><link name="leader_link"/><link name="follower_link"/>
      <joint name="leader" type="continuous"><parent link="root"/><child link="leader_link"/>
        <axis xyz="0 0 1"/><limit effort="10" velocity="1"/></joint>
      <joint name="follower" type="continuous"><parent link="leader_link"/><child link="follower_link"/>
        <axis xyz="0 0 1"/><limit effort="10" velocity="2"/>
        <mimic joint="leader" multiplier="-2" offset="0.1"/></joint>
    </robot>""")
    robot = RobotModel(urdf, "follower_link", {"leader": 0.2})
    assert robot.model.nq == 2 and robot.model.nv == 1
    assert robot.positions(robot.q0)["follower"] == pytest.approx(-0.3)
    point = robot.pose("follower_link").act(np.array([0.3, 0.1, 0]))
    derivative = robot.point_jacobian(robot.tool, point) @ np.array([0.4])
    robot.update(pin.integrate(robot.model, robot.q0, np.array([0.4e-6])))
    moved = robot.pose("follower_link").act(np.array([0.3, 0.1, 0]))
    np.testing.assert_allclose((moved - point) / 1e-6, derivative, atol=2e-7)
    with pytest.raises(ValueError, match="normalized"):
        robot.update(np.zeros(2))


def test_prepared_obstacle_capacity_reuses_qp_with_changing_layout(tiny_robot):
    solver = WholeBodyQP(tiny_robot, 0, obstacle_capacity=2)
    native = solver.solver
    target = tiny_robot.pose("tool")
    obstacle = Obstacle(
        "far", coal.Sphere(0.02), pin.SE3(np.eye(3), np.array([10.0, 0, 0]))
    )
    for obstacles in ([], [obstacle], []):
        solver.reset(posture=tiny_robot.q0)
        assert solver.step(tiny_robot.q0, target, obstacles).velocity is not None
        assert solver.solver is native
    with pytest.raises(ValueError, match="capacity"):
        solver.step(tiny_robot.q0, target, [obstacle] * 3)
    for invalid in (-1, True, 1.5):
        with pytest.raises(ValueError, match="capacity"):
            WholeBodyQP(tiny_robot, 0, obstacle_capacity=invalid)
