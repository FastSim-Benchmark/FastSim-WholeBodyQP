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


def handoff_run():
    import numpy as np

    from fastsim_wholebody_qp.examples.g2_door.framed_scene import FramedDoor
    from fastsim_wholebody_qp.examples.g2_door.handoff import PULL_JOINT, PUSH_FRAME

    scene = FramedDoor()
    door_pose = scene.pose

    report, original = completed_run()
    report["settings"].update(
        handoff="sync",
        handoff_policy="geometry_contact_v2",
        pull_hand="right",
        push_hand="left",
        door_frame=True,
        insert_depth_m=0.05,
        completion="measured_door_angle",
        angle_tolerance_rad=0.005,
    )
    report["frame_geometry"] = [
        {
            "name": p.name,
            "size": list(p.dimensions),
            "position": (scene.hinge + p.position).tolist(),
        }
        for p in scene.frame_parts
    ]
    for row in original:
        row["door_contact_forces"] = dict.fromkeys(scene.pull_frames, 10.0) | {
            "arm_r_link7": 0.0
        }
        row["frame_contact_forces"] = dict.fromkeys(
            (p.name for p in scene.frame_parts), 0.0
        )
        row["distances"] = dict.fromkeys((p.name for p in scene.frame_parts), 0.02)
    trace = [original[0]]
    for phase in ("pull", "contact", "release", "push", "push"):
        row = deepcopy(original[1])
        row.update(phase=phase, time=float(len(trace)), angle=0.44)
        row["handoff_push_position"] = (
            door_pose(0.44).act(np.array([0.0675, 0.65, 1.1])).tolist()
        )
        row["joints"][PULL_JOINT] = 0.0
        if phase in ("release", "push"):
            row["door_contact_forces"].update(dict.fromkeys(scene.pull_frames, 0.0))
            row["door_contact_forces"][PUSH_FRAME] = 2.0
        trace.append(row)
    trace[-1].update(angle=np.deg2rad(50), door_goal_reached=True)
    trace[-1]["handoff_push_position"] = (
        door_pose(trace[-1]["angle"]).act(np.array([0.03, 0.65, 1.1])).tolist()
    )
    return report, trace


def test_handoff_physical_evidence():
    report, trace = handoff_run()
    assert evaluate(report, trace)["passed"]


@pytest.mark.parametrize("force,accepted", [(0.0, False), (0.1, False), (0.49, True)])
def test_handoff_verifier_requires_measured_gentle_push(force, accepted):
    from fastsim_wholebody_qp.examples.g2_door.handoff import PUSH_FRAME

    report, trace = handoff_run()
    for row in trace:
        row["door_contact_forces"][PUSH_FRAME] = force
    assert evaluate(report, trace)["checks"]["inner_push_contact"] == accepted


@pytest.mark.parametrize(
    "fault", ["not_inserted", "still_grasping", "no_push_contact", "missing_release"]
)
def test_handoff_rejects_incomplete_transfer(fault):
    from fastsim_wholebody_qp.examples.g2_door.handoff import PULL_JOINT, PUSH_FRAME

    report, trace = handoff_run()
    if fault == "not_inserted":
        trace[2]["handoff_push_position"] = [0, 0, 0]
    elif fault == "still_grasping":
        trace[-1]["joints"][PULL_JOINT] = -0.78
    elif fault == "no_push_contact":
        for row in trace:
            row["door_contact_forces"][PUSH_FRAME] = 0.0
    else:
        trace.pop(3)
    assert not evaluate(report, trace)["passed"]


@pytest.mark.parametrize("frame", ["gripper_l_camera_link", "arm_l_link7"])
def test_push_permission_does_not_allow_camera_or_arm_contact(frame):
    report, trace = handoff_run()
    trace[-1]["door_contact_forces"][frame] = 3.0
    assert not evaluate(report, trace)["checks"]["no_unintended_contact"]


@pytest.mark.parametrize(
    "fault",
    [
        "wrong_hand",
        "missing_frame",
        "missing_sensor",
        "frame_contact",
        "frame_clearance",
    ],
)
def test_framed_handoff_requires_roles_geometry_and_measured_avoidance(fault):
    report, trace = handoff_run()
    if fault == "wrong_hand":
        report["settings"]["pull_hand"] = "left"
    elif fault == "missing_frame":
        report["frame_geometry"].pop()
    elif fault == "missing_sensor":
        trace[-1]["frame_contact_forces"].pop("frame_strike_jamb")
    elif fault == "frame_contact":
        trace[-1]["frame_contact_forces"]["frame_strike_jamb"] = 3.0
    else:
        trace[-1]["distances"]["frame_strike_jamb"] = -0.01
    assert not evaluate(report, trace)["passed"]
