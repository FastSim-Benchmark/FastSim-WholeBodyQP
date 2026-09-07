"""A second EE slows against the current door and moves when it clears."""

import coal
import numpy as np
import pinocchio as pin
import pytest

from fastsim_wholebody_qp import (
    Obstacle,
    PointTarget,
    RevolutePath,
    RobotModel,
    WholeBodyQP,
)


@pytest.fixture
def dual_robot(tmp_path):
    path = tmp_path / "dual.urdf"
    path.write_text("""<robot name="dual_mobile">
      <link name="world"/><link name="base"/>
      <link name="right"><collision><geometry><sphere radius="0.04"/></geometry></collision></link>
      <link name="left"><collision><geometry><sphere radius="0.04"/></geometry></collision></link>
      <joint name="base_x" type="prismatic"><parent link="world"/><child link="base"/>
        <axis xyz="1 0 0"/><limit lower="-1" upper="1" velocity="0.3" effort="10"/></joint>
      <joint name="right_x" type="prismatic"><parent link="base"/><child link="right"/>
        <origin xyz="0 -0.3 0"/><axis xyz="1 0 0"/>
        <limit lower="-0.5" upper="0.5" velocity="0.5" effort="10"/></joint>
      <joint name="left_x" type="prismatic"><parent link="base"/><child link="left"/>
        <origin xyz="0 0.3 0"/><axis xyz="1 0 0"/>
        <limit lower="-0.5" upper="0.5" velocity="0.5" effort="10"/></joint>
    </robot>""")
    return RobotModel(path, "right")


def test_secondary_waits_from_distance_constraints_then_advances(dual_robot):
    robot = dual_robot
    solver = WholeBodyQP(robot, 1)
    main = robot.pose("right")
    secondary = PointTarget("left", np.array([0.3, 0.3, 0]), weight=4)
    panel = Obstacle(
        "door", coal.Box(0.02, 0.2, 0.2), pin.SE3(np.eye(3), np.array([0.08, 0.3, 0]))
    )
    q = robot.q0.copy()
    # The controller sees the same secondary goal at every step. There are no
    # angle gates or waypoints: only the observed collider placement changes.
    for _ in range(200):
        result = solver.step(q, main, [panel], point_tasks=(secondary,))
        assert result.velocity is not None
        assert result.minimum_distance >= 0.015 - 1e-4
        q = pin.integrate(robot.model, q, result.velocity * solver.dt)
    robot.update(q)
    before = robot.pose("left").translation.copy()
    assert before[0] < 0.016
    assert (
        np.linalg.norm(
            robot.point_jacobian(robot.model.getFrameId("left"), before)
            @ result.velocity
        )
        < 1e-3
    )
    panel.pose = RevolutePath(
        np.array([0.08, 0.4, 0]), np.array([0.0, 0, 1.0]), panel.pose
    ).pose(np.pi / 2)
    for _ in range(350):
        result = solver.step(q, main, [panel], point_tasks=(secondary,))
        assert result.velocity is not None
        assert result.minimum_distance >= 0.015 - 1e-4
        q = pin.integrate(robot.model, q, result.velocity * solver.dt)
    robot.update(q)
    assert robot.pose("left").translation[0] > 0.285
    assert np.linalg.norm(robot.pose("right").translation - main.translation) < 0.002


def test_omitting_secondary_preserves_single_hand_solution(dual_robot):
    robot = dual_robot
    goal = robot.pose("right")
    goal.translation[0] += 0.05
    a = WholeBodyQP(robot, 0).step(robot.q0, goal, [])
    b = WholeBodyQP(robot, 0).step(robot.q0, goal, [], point_tasks=())
    np.testing.assert_allclose(a.velocity, b.velocity, atol=1e-10)
