import coal
import numpy as np
import pinocchio as pin
import pytest

from fastsim_wholebody_qp import (
    Obstacle,
    PointTarget,
    RevoluteMotion,
    WholeBodyQP,
)


@pytest.mark.parametrize("sign", [-1, 1])
def test_only_fresh_measured_angle_completes(sign):
    motion = RevoluteMotion(0.0, sign * 0.8)
    for i in range(30):
        target = motion.update(0.0, i * 0.01)
        assert target == pytest.approx(sign * 0.015)
        assert not motion.done
    with pytest.raises(ValueError, match="fresh"):
        motion.update(sign * 0.8, 0.0)
    assert not motion.done
    assert motion.update(sign * 0.797, 1.0) == pytest.approx(sign * 0.8)
    assert motion.done


def test_angle_goal_already_reached_and_nonfinite_rejected():
    motion = RevoluteMotion(0.8, 0.8)
    assert not motion.done
    with pytest.raises(ValueError, match="finite"):
        motion.update(np.nan, 0.0)
    motion.update(0.8, 0.0)
    assert motion.done


def test_secondary_task_shares_primary_joints_and_collision_bounds(tiny_robot):
    # One prismatic carriage supports the primary arm. The secondary task
    # advances the carriage while the primary task counter-moves the arm.
    robot = tiny_robot
    task = PointTarget("carriage", np.array([0.1, 0, 0]), weight=4)
    solver = WholeBodyQP(robot, 0)
    result = solver.step(robot.q0, pin.SE3.Identity(), [], point_tasks=(task,))
    assert result.velocity is not None
    assert result.velocity[0] > 0.01
    assert result.velocity[1] < -0.01
    assert abs(sum(result.velocity)) < abs(result.velocity[0]) / 5
    obstacle = Obstacle(
        "panel",
        coal.Box(0.1, 0.1, 0.1),
        pin.SE3(np.eye(3), np.array([0.11, 0, 0])),
        linear_velocity=np.array([-0.1, 0, 0]),
    )
    result = WholeBodyQP(robot, 1).step(
        robot.q0, pin.SE3.Identity(), [obstacle], point_tasks=(task,)
    )
    assert result.velocity is not None
    assert sum(result.velocity) <= -0.08 + 1e-4


def test_secondary_point_jacobian_matches_finite_difference(tiny_robot):
    robot = tiny_robot
    task = PointTarget("carriage", np.array([0.1, 0, 0]))
    point = robot.pose(task.frame).act(task.local_point)
    jac = robot.point_jacobian(robot.model.getFrameId(task.frame), point)
    for i in range(robot.model.nv):
        velocity = np.eye(robot.model.nv)[i]
        robot.update(pin.integrate(robot.model, robot.q0, velocity * 1e-6))
        numeric = (robot.pose(task.frame).act(task.local_point) - point) / 1e-6
        np.testing.assert_allclose(jac[:, i], numeric, atol=1e-8)


def test_invalid_secondary_frames_are_rejected(tiny_robot):
    solver = WholeBodyQP(tiny_robot, 0)
    for frame in ("tool", "absent"):
        with pytest.raises(ValueError, match="frame"):
            solver.step(
                tiny_robot.q0,
                pin.SE3.Identity(),
                [],
                point_tasks=(PointTarget(frame, np.zeros(3)),),
            )
