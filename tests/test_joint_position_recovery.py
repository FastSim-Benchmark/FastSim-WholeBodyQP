"""Scalar Euler position bounds remain hard outside the model interval."""

import numpy as np
import pinocchio as pin
import pytest

from fastsim_wholebody_qp import SolverConfig, WholeBodyQP


def _step_at(robot, position, dt, **kwargs):
    q = robot.q0.copy()
    q[0] = position
    robot.update(q)
    # Holding the current tool pose must not keep an illegal joint coordinate.
    target = robot.pose("tool").copy()
    solver = WholeBodyQP(robot, 0, config=SolverConfig(dt=dt))
    result = solver.step(q, target, [], **kwargs)
    return solver, q, result


@pytest.mark.parametrize("dt", [0.01, 0.05, 0.1])
@pytest.mark.parametrize("direction", [-1.0, 1.0], ids=["lower", "upper"])
def test_outside_scalar_state_requires_a_legal_next_euler_endpoint(
    tiny_robot, dt, direction
):
    solver, q, result = _step_at(tiny_robot, direction * 1.002, dt)
    assert result.velocity is not None
    # Inspect the actual assembled bound as well as the solved result: a QP
    # residual must not hide an incorrectly permissive position inequality.
    velocity_edge = solver.last_problem["lower" if direction < 0 else "upper"][
        -solver.n
    ]
    bound_endpoint = q[0] + dt * velocity_edge
    assert direction * bound_endpoint <= 1.0 + 1e-12
    next_q = pin.integrate(tiny_robot.model, q, result.velocity * dt)
    assert direction * next_q[0] <= 1.0 + dt * 1e-4 + 1e-12
    assert np.all(np.abs(result.velocity) <= solver.vmax + 1e-4)
    assert result.max_violation <= 1e-4


@pytest.mark.parametrize("dt", [0.01, 0.1])
@pytest.mark.parametrize(
    "position,lower,upper",
    [
        (-1.0, 0.0, 0.5),
        (-0.99, -0.040000000000000036, 0.5),
        (0.99, -0.5, 0.040000000000000036),
        (1.0, -0.5, 0.0),
    ],
)
def test_inside_and_boundary_states_keep_the_original_gradual_approach(
    tiny_robot, dt, position, lower, upper
):
    solver, _, result = _step_at(tiny_robot, position, dt)
    assert result.velocity is not None
    np.testing.assert_array_equal(
        solver.last_problem["lower"][-solver.n :], [lower, -0.3]
    )
    np.testing.assert_array_equal(
        solver.last_problem["upper"][-solver.n :], [upper, 0.3]
    )


@pytest.mark.parametrize("direction", [-1.0, 1.0], ids=["lower", "upper"])
def test_one_step_recovery_that_exceeds_speed_is_infeasible(tiny_robot, direction):
    solver, _, result = _step_at(tiny_robot, direction * 1.06, 0.1)
    assert result.velocity is None and result.status == "infeasible_joint_bounds"
    assert (
        solver.last_problem["lower"][-solver.n]
        > solver.last_problem["upper"][-solver.n]
    )
    np.testing.assert_array_equal(solver.previous, 0.0)


@pytest.mark.parametrize("direction", [-1.0, 1.0], ids=["lower", "upper"])
def test_a_captured_legal_hold_can_recover_in_one_step(tiny_robot, direction):
    q = tiny_robot.q0.copy()
    q[0] = direction * 1.002
    tiny_robot.update(q)
    target = tiny_robot.pose("tool").copy()
    solver = WholeBodyQP(tiny_robot, 0, config=SolverConfig(dt=0.1))
    solver.set_held_positions({"base_x": direction})
    result = solver.step(q, target, [])
    assert result.velocity is not None
    assert solver.held_positions == {"base_x": direction}
    next_q = pin.integrate(tiny_robot.model, q, result.velocity * 0.1)
    assert next_q[0] == pytest.approx(direction, abs=0.1 * 1e-4)


@pytest.mark.parametrize("direction", [-1.0, 1.0], ids=["lower", "upper"])
def test_zero_joint_target_cannot_override_required_recovery(tiny_robot, direction):
    solver, _, result = _step_at(
        tiny_robot, direction * 1.002, 0.1, joint_targets={"base_x": None}
    )
    assert result.velocity is None and result.status == "infeasible_joint_bounds"
    np.testing.assert_array_equal(solver.previous, 0.0)
