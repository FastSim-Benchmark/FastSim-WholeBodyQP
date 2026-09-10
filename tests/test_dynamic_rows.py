"""Dynamic storage must preserve the complete admitted QP."""

import coal
import numpy as np
import osqp
import pinocchio as pin
from scipy import sparse

from fastsim_wholebody_qp import Obstacle, RobotModel, WholeBodyQP


def panel(index, speed=-0.1):
    return Obstacle(
        str(index),
        coal.Box(0.1, 0.1, 0.1),
        pin.SE3(np.eye(3), np.array([0.11, 0, 0])),
        np.array([speed, 0, 0]),
    )


def test_growth_retains_every_row_and_matches_padded_problem(tiny_robot):
    solver = WholeBodyQP(tiny_robot, 0, obstacle_capacity=200)
    initial = solver.solver
    obstacles = [panel(i) for i in range(100)]
    result = solver.step(tiny_robot.q0, pin.SE3.Identity(), obstacles)
    assert result.velocity is not None
    assert result.active_constraints == 100
    assert solver.row_capacity >= 102 > 63
    assert solver.solver is not initial
    problem = solver.last_problem
    finite = np.isfinite(problem["lower"]) | np.isfinite(problem["upper"])
    assert finite.sum() == 102
    # Independently solve the identical QP padded to the old theoretical bound.
    padding = solver.max_rows - len(finite)
    reference = osqp.OSQP()
    reference.setup(
        P=sparse.csc_matrix(problem["P"]),
        q=problem["c"],
        A=sparse.csc_matrix(np.pad(problem["A"], ((0, padding), (0, 0)))),
        l=np.r_[problem["lower"], np.full(padding, -np.inf)],
        u=np.r_[problem["upper"], np.full(padding, np.inf)],
        eps_abs=1e-8,
        eps_rel=1e-8,
        verbose=False,
    )
    expected = reference.solve(raise_error=False)
    assert expected.info.status_val == 1
    np.testing.assert_allclose(result.velocity, expected.x, atol=1e-4)
    # A constraint at the end of the large set must still cause rejection.
    obstacles[-1] = panel(99, speed=-10)
    failed = solver.step(tiny_robot.q0, pin.SE3.Identity(), obstacles)
    assert failed.velocity is None
    assert "infeasible" in failed.status


def test_shrink_hysteresis_clears_stale_rows_and_reset(tiny_robot):
    solver = WholeBodyQP(tiny_robot, 0, obstacle_capacity=200)
    solver.step(tiny_robot.q0, pin.SE3.Identity(), [panel(i) for i in range(100)])
    large = solver.solver
    for _ in range(63):
        result = solver.step(tiny_robot.q0, pin.SE3.Identity(), [])
        assert result.velocity is not None
        assert result.active_constraints == 0
        assert solver.solver is large
        assert np.isfinite(solver.last_problem["lower"]).sum() == solver.n
    solver.step(tiny_robot.q0, pin.SE3.Identity(), [])
    assert solver.solver is not large
    assert solver.row_capacity == solver.n + 16
    solver.reset()
    np.testing.assert_array_equal(solver.previous, 0)
    result = solver.step(tiny_robot.q0, pin.SE3.Identity(), [panel(0)])
    assert result.velocity is not None
    assert sum(result.velocity) <= -0.08 + 1e-4


def test_self_collision_survives_environment_growth_and_removal(tiny_robot):
    urdf = tiny_robot.urdf
    urdf.write_text(
        urdf.read_text().replace(
            '<link name="carriage"/>',
            '<link name="carriage"><collision><origin xyz="-0.11 0 0"/>'
            '<geometry><sphere radius="0.04"/></geometry></collision></link>',
        )
    )
    robot = RobotModel(urdf, "tool")
    solver = WholeBodyQP(robot, 0, obstacle_capacity=100)
    target = pin.SE3(np.eye(3), np.array([-0.2, 0, 0]))
    for obstacles in ([panel(i) for i in range(100)], [], [panel(0)]):
        result = solver.step(robot.q0, target, obstacles)
        assert result.velocity is not None
        assert result.active_constraints == len(obstacles) + 1
        assert result.velocity[1] >= -0.06 - 1e-4
        np.testing.assert_allclose(solver.last_problem["A"][0], [0, 1])
