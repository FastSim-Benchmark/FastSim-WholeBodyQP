"""Reject controller completion when the physical evidence contradicts it."""

from copy import deepcopy

import pytest

from fastsim_wholebody_qp.examples.g2_door.verify_run import PADS, evaluate


def completed_run():
    report = {
        "failure": None,
        "settings": {"angle_deg": 50.0, "obstacle": False, "avoidance": True},
    }
    template = {
        "time": 0.0,
        "phase": "grasp",
        "angle": -0.8726646259971648,
        "min_distance": 0.015,
        "obstacle_contact_force": 0.0,
        "door_contact_forces": {PADS[0]: 10.0, PADS[1]: 10.0, "arm_r_link7": 0.0},
        "model_alignment_m": {"arm_r_link7": 1e-6},
        "tool_error": [0.0] * 6,
        "grasp_drift": [0.0] * 6,
        "joints": {"idx23_arm_l_joint3": 0.0, "joint_mobile_forward": 0.0},
        "velocity": [0.0] * 35,
        "residual": 1e-7,
        "controller_ms": 8.0,
        "timings_ms": {"total": 6.0},
    }
    trace = []
    for time, phase in ((0.0, "grasp"), (1.0, "open"), (2.0, "hold"), (3.0, "hold")):
        row = deepcopy(template)
        row.update(time=time, phase=phase)
        trace.append(row)
    return report, trace


def test_physical_evidence_accepts_completed_run():
    report, trace = completed_run()
    assert evaluate(report, trace)["passed"]


def test_measured_angle_ends_without_dwell_or_secondary_goal_gate():
    report, trace = completed_run()
    trace.pop()  # Only one terminal sample, no one-second dwell.
    report["settings"].update(
        completion="measured_door_angle",
        angle_tolerance_rad=0.005,
        secondary_ee=[1.0, 0.0, 1.0],
    )
    trace[-1].update(door_goal_reached=True, assist_position=[0.5, 0.0, 1.0])
    result = evaluate(report, trace)
    assert result["passed"]
    assert result["metrics"]["secondary_ee_error_m"] == 0.5
    assert not result["metrics"]["secondary_ee_reached_3cm"]
    trace[-1]["angle"] = -0.7
    assert not evaluate(report, trace)["passed"]


def test_measured_goal_flag_is_required_for_new_completion_mode():
    report, trace = completed_run()
    report["settings"].update(
        completion="measured_door_angle", angle_tolerance_rad=0.005
    )
    assert not evaluate(report, trace)["passed"]


@pytest.mark.parametrize(
    "fault", ["wrong_angle", "slipped_grasp", "arm_hit_door", "timeout", "missing_dofs"]
)
def test_completed_phase_does_not_hide_physical_failure(fault):
    report, trace = completed_run()
    if fault == "wrong_angle":
        trace[-1]["angle"] = -0.2
    elif fault == "slipped_grasp":
        trace[-1]["grasp_drift"][0] = 0.05
    elif fault == "arm_hit_door":
        trace[-1]["door_contact_forces"]["arm_r_link7"] = 5.0
    elif fault == "timeout":
        report["failure"] = {"status": "step_budget_exhausted"}
    else:
        trace[-1]["velocity"] = [0.0] * 7
    assert not evaluate(report, trace)["passed"]


def test_failed_qp_is_not_collision_evidence():
    report, trace = completed_run()
    report["settings"].update(obstacle=True, avoidance=False)
    report["failure"] = {"status": "primal infeasible"}
    for row in trace:
        row["distances"] = {"intruder": 0.015}
    assert not evaluate(report, trace, expect_collision=True)["passed"]


def axial_run():
    report, trace = completed_run()
    report["settings"].update(grasp_mode="axial", grasp_tilt_deg=15.0)
    for row in trace:
        row.update(
            grasp_center_error=[0.002, 0.0, 0.0], grasp_axis_tilt=0.01, grasp_twist=1.2
        )
        row["grasp_drift"][5] = 1.2
    return report, trace


def test_allowed_handle_spin_is_not_mistaken_for_grasp_slip():
    report, trace = axial_run()
    assert evaluate(report, trace)["passed"]
    report["settings"]["grasp_mode"] = "fixed"
    assert not evaluate(report, trace)["passed"]


@pytest.mark.parametrize("fault", ["contact_lost", "excessive_tilt", "base_locked"])
def test_axial_grasp_still_requires_valid_contact_and_enabled_base(fault):
    report, trace = axial_run()
    if fault == "contact_lost":
        trace[-1]["grasp_center_error"][0] = 0.04
    elif fault == "excessive_tilt":
        trace[-1]["grasp_axis_tilt"] = 0.5
    else:
        report["base_coordinates"] = [{"speed_limit": 0.0, "motion_weight": 1.0}] * 3
    assert not evaluate(report, trace)["passed"]
