"""Evaluate recorded physical execution; return a nonzero exit code on failure."""

import argparse
import json
from itertools import groupby
from pathlib import Path

import numpy as np

from .framed_scene import FramedDoor
from .handoff import POLICY, PULL_JOINT, PUSH_CONTACT_THRESHOLD_N, PUSH_FRAMES

PADS = ("gripper_r_left_support_link", "gripper_r_right_support_link")


def evaluate(report, trace, expect_collision=False):
    if not trace:
        return {"passed": False, "checks": {"recorded_control_samples": False}}
    handoff = report["settings"].get("handoff") is not None
    pads = FramedDoor.pull_frames if handoff else PADS
    opening = [
        row
        for row in trace
        if row["phase"] in (("pull", "contact") if handoff else ("open", "hold"))
    ]
    hold = [row for row in trace if row["phase"] == "hold"]
    grasp = [row for row in trace if row["phase"] == "grasp"]
    minimum = min(row["min_distance"] for row in trace)
    obstacle_force = max(row["obstacle_contact_force"] for row in trace)
    unexpected_door_force = max(
        force
        for row in trace
        for name, force in row["door_contact_forces"].items()
        if name
        not in (
            (
                (PUSH_FRAMES | set(pads))
                if row["phase"] in ("contact", "release")
                else PUSH_FRAMES
                if row["phase"] == "push"
                else set(pads)
            )
            if handoff
            else set(pads)
        )
    )
    both_contact = [
        all(row["door_contact_forces"][pad] > 1.0 for pad in pads) for row in opening
    ]
    translation_drift = [np.linalg.norm(row["grasp_drift"][:3]) for row in opening]
    rotation_drift = [np.linalg.norm(row["grasp_drift"][3:]) for row in opening]
    axial = report["settings"].get("grasp_mode", "fixed") == "axial"
    center_errors = (
        [np.linalg.norm(row["grasp_center_error"]) for row in opening] if axial else []
    )
    tilts = [row["grasp_axis_tilt"] for row in opening] if axial else []
    twists = [row["grasp_twist"] for row in opening] if axial else []
    alignment = max(
        (error for row in trace for error in row["model_alignment_m"].values()),
        default=np.inf,
    )
    angle = (1 if handoff else -1) * np.rad2deg(trace[-1]["angle"])
    target = report["settings"]["angle_deg"]
    left_joints = [name for name in trace[0]["joints"] if "arm_l_joint" in name]
    left_excursion = max(
        abs(row["joints"][name] - trace[0]["joints"][name])
        for row in trace
        for name in left_joints
    )
    metrics = {
        "samples": len(trace),
        "duration_sim_s": trace[-1]["time"],
        "opening_deg": float(angle),
        "minimum_model_clearance_m": minimum,
        "unexpected_door_contact_max_N": unexpected_door_force,
        "obstacle_contact_max_N": obstacle_force,
        "grasp_translation_drift_max_m": max(translation_drift, default=None),
        "grasp_rotation_drift_max_rad": max(rotation_drift, default=None),
        "bilateral_contact_fraction_opening": float(np.mean(both_contact))
        if both_contact
        else 0.0,
        "model_alignment_max_m": alignment,
        "left_arm_joint_excursion_max_rad": left_excursion,
        "base_delta": {
            name: trace[-1]["joints"][name] - trace[0]["joints"][name]
            for name in trace[0]["joints"]
            if name.startswith("joint_mobile")
        },
        "solver_ms_p50_p95_p99": np.percentile(
            [row["timings_ms"]["total"] for row in trace], [50, 95, 99]
        ).tolist(),
        "controller_ms_p50_p95_p99": np.percentile(
            [row["controller_ms"] for row in trace], [50, 95, 99]
        ).tolist(),
    }
    secondary_target = report["settings"].get("secondary_ee")
    if secondary_target is not None:
        secondary_position = trace[-1].get("assist_position")
        if secondary_position is None:
            return {"passed": False, "checks": {"secondary_ee_observed": False}}
        metrics["secondary_ee_final_position_m"] = secondary_position
        metrics["secondary_ee_target_m"] = secondary_target
        metrics["secondary_ee_error_m"] = float(
            np.linalg.norm(np.asarray(secondary_position) - secondary_target)
        )
        # This is diagnostic; the Motion's only goal is the measured door angle.
        metrics["secondary_ee_reached_3cm"] = metrics["secondary_ee_error_m"] <= 0.03
    if axial:
        metrics.update(
            grasp_center_error_max_m=max(center_errors, default=None),
            grasp_axis_tilt_max_deg=float(np.rad2deg(max(tilts))) if tilts else None,
            grasp_free_twist_range_deg=np.rad2deg([min(twists), max(twists)]).tolist()
            if twists
            else None,
        )
    base_names = ("joint_mobile_forward", "joint_mobile_side")
    if all(name in trace[0]["joints"] for name in base_names):
        xy = np.array([[row["joints"][name] for name in base_names] for row in trace])
        metrics["base_max_translation_m"] = float(
            np.linalg.norm(xy - xy[0], axis=1).max()
        )
        metrics["base_path_length_m"] = float(
            np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()
        )
    if report["settings"]["obstacle"]:
        metrics["obstacle_clearance_min_m"] = min(
            row["distances"]["intruder"] for row in trace
        )
    if expect_collision:
        checks = {
            "explicit_ablation": not report["settings"]["avoidance"]
            and report["settings"]["obstacle"],
            "collision_stop": bool(report["failure"])
            and report["failure"]["status"] == "ablation_collision",
            "physical_obstacle_contact": obstacle_force > 2.0,
        }
    else:
        checks = {
            "no_runner_failure": report["failure"] is None,
            "finished_hold": bool(hold) and hold[-1]["time"] - hold[0]["time"] >= 0.99,
            "opening_reached": abs(angle - target) <= 1.0,
            "grasp_aligned_before_closing": bool(grasp)
            and np.linalg.norm(grasp[0]["tool_error"][:3]) < 0.003
            and np.linalg.norm(grasp[0]["tool_error"][3:]) < 0.025,
            "both_pads_acquired_contact": any(
                all(row["door_contact_forces"][pad] > 1.0 for pad in pads)
                for row in grasp
            ),
            "stable_grasp": bool(opening)
            and max(translation_drift) < 0.010
            and max(rotation_drift) < 0.10,
            "bilateral_contact_most_of_opening": bool(opening)
            and np.mean(both_contact) >= 0.8,
            "collision_clearance": minimum >= 0.010,
            "no_unintended_contact": unexpected_door_force <= 1.0
            and obstacle_force <= 1.0,
            "model_frames_match_physics": alignment <= 0.002,
            "all_effective_dofs": all(len(row["velocity"]) == 35 for row in trace),
            "qp_hard_constraints": max(row["residual"] for row in trace) <= 1e-4,
        }
        if report["settings"].get("completion") == "measured_door_angle":
            del checks["finished_hold"]
            checks["measured_angle_completion"] = (
                trace[-1].get("door_goal_reached") is True
                and np.deg2rad(target - angle)
                <= report["settings"]["angle_tolerance_rad"]
            )
        if report["settings"]["obstacle"]:
            checks["obstacle_enters_avoidance_zone"] = (
                metrics["obstacle_clearance_min_m"] < 0.06
            )
            checks["idle_arm_responds"] = left_excursion > 0.05
        if axial:
            # Rotation about a round handle is intentional, not grasp slip.
            checks["stable_grasp"] = bool(opening) and max(center_errors) < 0.010
            checks["grasp_tilt_within_cone"] = (
                bool(opening)
                and max(tilts)
                <= np.deg2rad(report["settings"]["grasp_tilt_deg"]) + 0.01
            )
        if handoff:
            scene = FramedDoor()
            checks["handoff_roles"] = (
                report["settings"].get("pull_hand") == "right"
                and report["settings"].get("push_hand") == "left"
            )
            expected_geometry = [
                {
                    "name": p.name,
                    "size": list(p.dimensions),
                    "position": (scene.hinge + p.position).tolist(),
                }
                for p in scene.frame_parts
            ]
            checks["frame_geometry"] = (
                report.get("frame_geometry") == expected_geometry
                and report["settings"].get("door_frame") is True
            )
            frame_names = {p.name for p in scene.frame_parts}
            frame_observed = all(
                frame_names <= row.get("frame_contact_forces", {}).keys()
                and frame_names <= row.get("distances", {}).keys()
                for row in trace
            )
            checks["frame_observed"] = frame_observed
            checks["no_frame_contact"] = frame_observed and all(
                row["frame_contact_forces"][name] <= 1.0
                for row in trace
                for name in frame_names
            )
            checks["frame_clearance"] = frame_observed and all(
                row["distances"][name] >= 0.010 for row in trace for name in frame_names
            )
            if frame_observed:
                metrics["frame_clearance_min_m"] = min(
                    row["distances"][name] for row in trace for name in frame_names
                )
                metrics["frame_contact_max_N"] = max(
                    row["frame_contact_forces"][name]
                    for row in trace
                    for name in frame_names
                )
            phases = [row["phase"] for row in trace]
            ordered = [phase for phase, _ in groupby(phases)]
            checks["handoff_policy"] = (
                report["settings"].get("handoff_policy") == POLICY
            )
            expected = ["pull", "contact", "release", "push"]
            checks["handoff_stage_order"] = [
                p for p in ordered if p in expected
            ] == expected
            release = [row for row in trace if row["phase"] == "release"]
            push = [row for row in trace if row["phase"] == "push"]
            contact = [row for row in trace if row["phase"] == "contact"]
            position = contact[0].get("handoff_push_position") if contact else None
            checks["shallow_insertion_before_contact"] = (
                position is not None
                and scene.inner_region(
                    scene.pose(contact[0]["angle"]).actInv(np.asarray(position)),
                    shallow=True,
                )
            )
            checks["push_contact_before_release"] = bool(release) and any(
                release[0]["door_contact_forces"].get(frame, 0.0)
                > PUSH_CONTACT_THRESHOLD_N
                for frame in PUSH_FRAMES
            )
            checks["right_released_before_push"] = bool(push) and all(
                row["joints"].get(PULL_JOINT, -1.0) > -0.05
                and all(row["door_contact_forces"].get(pad, 0.0) <= 1.0 for pad in pads)
                for row in push
            )
            checks["inner_push_contact"] = bool(push) and any(
                [
                    any(
                        row["door_contact_forces"].get(frame, 0.0)
                        > PUSH_CONTACT_THRESHOLD_N
                        for frame in PUSH_FRAMES
                    )
                    for row in release + push
                ]
            )
            checks["push_on_inner_face"] = bool(push) and all(
                row.get("handoff_push_position") is not None
                and 0
                < FramedDoor()
                .pose(row["angle"])
                .actInv(np.asarray(row["handoff_push_position"]))[0]
                < 0.08
                for row in push
            )
            checks["push_opens_door"] = (
                bool(push) and push[-1]["angle"] - push[0]["angle"] > 0.05
            )
        if "base_coordinates" in report:
            checks["base_coordinates_enabled"] = len(
                report["base_coordinates"]
            ) == 3 and all(
                item["speed_limit"] > 0.0 and item["motion_weight"] > 0.0
                for item in report["base_coordinates"]
            )
    checks = {name: bool(value) for name, value in checks.items()}
    return {"passed": all(checks.values()), "checks": checks, "metrics": metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--expect-collision", action="store_true")
    args = parser.parse_args()
    report = json.loads((args.run / "report.json").read_text())
    trace = json.loads((args.run / "trace.json").read_text())
    result = evaluate(report, trace, args.expect_collision)
    if (args.run / "exception.txt").exists():
        result["passed"] = False
        result["checks"]["no_exception"] = False
    (args.run / "verification.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
