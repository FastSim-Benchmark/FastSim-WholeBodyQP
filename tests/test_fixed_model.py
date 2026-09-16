"""One branched model and workspace across EE selection and captured holds."""

import coal
import numpy as np
import pinocchio as pin
import pytest

from fastsim_wholebody_qp import (
    AxialGraspTarget,
    JointMotion,
    Obstacle,
    PointTarget,
    RobotModel,
    WholeBodyQP,
)


@pytest.fixture
def dual(tmp_path):
    path = tmp_path / "dual.urdf"
    path.write_text("""<robot name="dual"><link name="world"/><link name="base_link"/>
      <link name="left_ee"><collision><geometry><sphere radius="0.04"/></geometry></collision></link>
      <link name="right_ee"><collision><geometry><sphere radius="0.04"/></geometry></collision></link>
      <joint name="base" type="prismatic"><parent link="world"/><child link="base_link"/>
        <axis xyz="1 0 0"/><limit lower="-1" upper="1" velocity="0.5" effort="10"/></joint>
      <joint name="left" type="prismatic"><parent link="base_link"/><child link="left_ee"/>
        <origin xyz="0 1 0"/><axis xyz="1 0 0"/><limit lower="-1" upper="1" velocity="0.5" effort="10"/></joint>
      <joint name="right" type="prismatic"><parent link="base_link"/><child link="right_ee"/>
        <origin xyz="0 -1 0"/><axis xyz="1 0 0"/><limit lower="-1" upper="1" velocity="0.5" effort="10"/></joint>
      </robot>""")
    robot = RobotModel(path, tool_frames=("left_ee", "right_ee"))
    solver = WholeBodyQP(robot, 0, obstacle_capacity=1, fixed_workspace=True)
    yield solver
    solver.close()


def goal(x, y):
    return pin.SE3(np.eye(3), np.array([x, y, 0.0]))


def test_switch_frames_holds_and_speed_without_reallocating(dual):
    robot = dual.robot
    identities = (robot.model, dual.solver, *dual.frame_tasks.values())
    for frame, y, held in (
        ("right", -1, "left"),
        ("left", 1, "right"),
        ("right", -1, "left"),
    ):
        dual.configure_motion(
            joint_motion={
                name: JointMotion(speed_limit=0.05) for name in robot.independent
            }
        )
        dual.set_held_positions({"base": 0.0, held: 0.0})
        result = dual.step(robot.q0, frame_targets={frame + "_ee": goal(0.2, y)})
        assert result.velocity is not None
        for name in ("base", held):
            index = robot.model.joints[robot.model.getJointId(name)].idx_v
            assert abs(result.velocity[index]) < 1e-5
        moving = robot.model.joints[robot.model.getJointId(frame)].idx_v
        assert 0 < result.velocity[moving] <= 0.0501
        assert all(
            a is b
            for a, b in zip(
                identities,
                (robot.model, dual.solver, *dual.frame_tasks.values()),
                strict=True,
            )
        )
        assert robot.tool_frame is None


def test_both_ee_targets_solve_together_and_untargeted_arm_still_collides(dual):
    dual.set_held_positions({"base": 0.0})
    result = dual.step(
        dual.robot.q0,
        frame_targets={"left_ee": goal(-0.2, 1), "right_ee": goal(0.2, -1)},
    )
    assert result.velocity is not None
    model = dual.robot.model
    assert result.velocity[model.joints[model.getJointId("left")].idx_v] < 0
    assert result.velocity[model.joints[model.getJointId("right")].idx_v] > 0
    obstacle = Obstacle(
        "panel", coal.Box(0.1, 0.1, 0.1), goal(0.11, 1), np.array([-0.1, 0, 0])
    )
    result = dual.step(
        dual.robot.q0, obstacles=[obstacle], frame_targets={"right_ee": goal(0.2, -1)}
    )
    assert result.minimum_distance == pytest.approx(0.02)
    assert result.velocity is not None
    assert result.velocity[model.joints[model.getJointId("left")].idx_v] < -0.07


def test_multiple_axial_constraints_and_point_only_task(dual):
    targets = {
        frame + "_ee": AxialGraspTarget(
            np.array([0.1, y, 0]), np.array([0, 0, 1]), np.zeros(3), np.array([0, 0, 1])
        )
        for frame, y in (("left", 1), ("right", -1))
    }
    result = dual.step(dual.robot.q0, frame_targets=targets)
    assert result.velocity is not None and result.active_constraints == 2
    result = dual.step(
        dual.robot.q0, point_tasks=(PointTarget("left_ee", np.array([0.1, 1, 0])),)
    )
    assert result.velocity is not None


def test_holds_are_latched_and_incompatible_targets_rejected(dual):
    dual.set_held_positions({"base": 0.0})
    positions = dict(dual.robot.initial, base=0.001)
    q = dual.robot.configuration(positions)
    result = dual.step(q, frame_targets={"right_ee": goal(0.2, -1)})
    assert result.velocity is not None
    index = dual.robot.model.joints[dual.robot.model.getJointId("base")].idx_v
    assert result.velocity[index] == pytest.approx(-0.001 / dual.dt, abs=1e-5)
    assert dual.held_positions == {"base": 0.0}
    with pytest.raises(ValueError, match="override"):
        dual.step(q, joint_targets={"base": 0.1})
    for holds in ({"missing": 0}, {"base": 2}, {"base": float("nan")}):
        with pytest.raises(ValueError):
            dual.set_held_positions(holds)
        assert dual.held_positions == {"base": 0.0}
    with pytest.raises(ValueError, match="unregistered"):
        dual.step(q, frame_targets={"base": goal(0, 0)})
    with pytest.raises(ValueError, match="distinct"):
        dual.step(
            q,
            frame_targets={"left_ee": goal(0, 1)},
            point_tasks=(PointTarget("left_ee", np.array([0, 1, 0])),),
        )
    # A hold too far from measured state cannot silently exceed the speed limit.
    q = dual.robot.configuration(dict(positions, base=0.2))
    assert dual.step(q).status == "infeasible_joint_bounds"
    dual.set_held_positions({})
    assert dual.step(q).velocity is not None


def test_continuous_hold_uses_shortest_angle_and_survives_reset(tmp_path):
    urdf = tmp_path / "continuous.urdf"
    urdf.write_text("""<robot name="continuous"><link name="root"/><link name="tool"/>
      <joint name="turn" type="continuous"><parent link="root"/><child link="tool"/>
        <axis xyz="0 0 1"/><limit effort="10" velocity="1"/></joint></robot>""")
    robot = RobotModel(urdf, tool_frames=("tool",))
    solver = WholeBodyQP(robot, 0, obstacle_capacity=0, fixed_workspace=True)
    try:
        solver.set_held_positions({"turn": np.pi - 0.002})
        solver.reset()
        q = robot.configuration({"turn": -np.pi + 0.002})
        result = solver.step(q)
        assert result.velocity is not None
        assert result.velocity[0] == pytest.approx(-0.004 / solver.dt, abs=1e-5)
        assert solver.held_positions == {"turn": np.pi - 0.002}
    finally:
        solver.close()
