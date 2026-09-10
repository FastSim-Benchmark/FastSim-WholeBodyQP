"""Contact-driven transfer and bounded, orientation-free target velocities."""

import numpy as np
import pytest

from fastsim_wholebody_qp.examples.g2_door.framed_scene import FramedDoor
from fastsim_wholebody_qp.examples.g2_door.handoff import (
    PUSH_FRAME,
    PUSH_FRAMES,
    DoorHandoff,
    ease,
)

SCENE = FramedDoor()


def observe(
    task,
    time,
    *,
    angle=0.20,
    local=(0.0675, 0.62, 1.1),
    joint=-0.78,
    contact=True,
    force=0.0,
    pull=None,
):
    forces = dict.fromkeys(SCENE.pull_frames, 2.0 if contact else 0.0)
    forces[PUSH_FRAME] = force
    return task.update(
        time,
        angle,
        SCENE.grasp_pose(angle) if pull is None else pull,
        SCENE.pose(angle).act(np.array(local)),
        joint,
        forces,
    )


@pytest.mark.parametrize("mode", ["sync", "sequential"])
def test_complete_measured_handoff(mode):
    task = DoorHandoff(np.deg2rad(50), mode=mode)
    _, assist = observe(task, 0, angle=0.1, local=(-0.2, 0.8, 1.1))
    assert (assist is not None) == (mode == "sync")
    observe(task, 0.1, angle=0.1)
    assert task.phase == "contact"  # No fixed 25-degree milestone.
    observe(task, 0.2, local=(0.03, 0.62, 1.1), force=0.49)
    assert task.phase == "release"
    observe(task, 0.3, joint=0, contact=True)
    assert task.phase == "release"
    start = task.retreat.copy()
    observe(task, 0.4, joint=0, contact=False, pull=start)
    assert task.phase == "push" and not task.done
    np.testing.assert_allclose(task.retreat.translation, start.translation)
    observe(task, 2.4, joint=0, contact=False)
    np.testing.assert_allclose(
        task.retreat.translation, start.translation + task.retreat_delta / 2
    )
    observe(task, 4.4, joint=0, contact=False)
    np.testing.assert_allclose(
        task.retreat.translation, start.translation + task.retreat_delta
    )
    observe(task, 5, angle=np.deg2rad(50), joint=0, contact=False)
    assert task.done


@pytest.mark.parametrize("angle", [0.07, 0.3, 0.6])
def test_transfer_readiness_uses_region_not_angle_or_exact_point(angle):
    task = DoorHandoff(0.9)
    observe(task, 0, angle=angle, local=(0.06, 0.55, 1.03))
    assert task.phase == "contact" and not task.released


@pytest.mark.parametrize(
    "local", [(0.02, 0.62, 1.1), (0.2, 0.62, 1.1), (0.06, 0.8, 1.1), (0.06, 0.62, 1.5)]
)
def test_outside_or_deep_hand_never_acquires_contact_permission(local):
    task = DoorHandoff(0.9)
    observe(task, 0, local=local)
    assert task.phase == "pull" and not task.released
    obstacles = SCENE.obstacles(SCENE.pose(0.2), np.zeros(3), np.zeros(3))
    task.configure_contacts(obstacles)
    assert not obstacles[0].allowed_frames


@pytest.mark.parametrize(
    "force,phase", [(0.0, "contact"), (0.1, "contact"), (0.49, "release")]
)
def test_gentle_push_evidence_precedes_release(force, phase):
    task = DoorHandoff(0.9)
    observe(task, 0)
    observe(task, 0.1, local=(0.03, 0.62, 1.1), force=force)
    assert task.phase == phase and not task.done


def test_missing_insertion_times_out_without_releasing():
    task = DoorHandoff(0.9)
    observe(task, 0, local=(-0.2, 0.8, 1.1))
    observe(task, 41, local=(-0.2, 0.8, 1.1))
    assert task.failure == "handoff_pull_timeout" and not task.released


def test_goal_angle_without_access_is_not_success():
    task = DoorHandoff(0.9)
    observe(task, 0, angle=0.9, local=(-0.2, 0.8, 1.1))
    assert task.failure == "handoff_no_inner_access" and not task.done


def test_request_velocity_slews_through_waypoint_and_contact_changes():
    task = DoorHandoff(0.9)
    previous = np.zeros(3)
    for step in range(200):
        # Deliberate goal changes cannot produce a task velocity discontinuity.
        local = (-0.2, 0.8, 1.1) if step < 100 else (0.0675, 0.62, 1.1)
        _, assist = observe(task, step / 120, local=local)
        assert np.linalg.norm(assist.velocity - previous) <= 0.08 / 120 + 1e-12
        assert np.linalg.norm(assist.velocity) <= 0.06 + 1e-12
        np.testing.assert_allclose(assist.point, SCENE.pose(0.2).act(np.array(local)))
        previous = assist.velocity.copy()


@pytest.mark.parametrize("depth", [0.025, 0.05, 0.08])
def test_route_uses_leaf_edge_and_initial_hand_height(depth):
    route = SCENE.insertion_route(depth, np.array([0, 0, 1.03]))
    assert len(route) == 3
    assert all(p[2] == 1.03 for p in route)
    assert route[0][1] > SCENE.parts[0].dimensions[1]
    assert SCENE.inner_region(route[-1], shallow=True)


@pytest.mark.parametrize("phase", ["pull", "contact", "release", "push"])
def test_contact_permissions_never_include_frame_camera_or_arm(phase):
    task = DoorHandoff(0.9)
    task.phase = phase
    obstacles = SCENE.obstacles(SCENE.pose(0.2), np.zeros(3), np.zeros(3))
    task.configure_contacts(obstacles)
    assert obstacles[0].allowed_frames == (
        PUSH_FRAMES if phase != "pull" else frozenset()
    )
    assert "gripper_l_camera_link" not in PUSH_FRAMES
    assert "arm_l_link7" not in PUSH_FRAMES
    assert all(not o.allowed_frames for o in obstacles[2:])
    assert obstacles[1].allowed_frames == (
        frozenset() if phase == "push" else SCENE.pull_frames
    )


@pytest.mark.parametrize(
    "kwargs", [dict(depth=0.2), dict(depth=float("nan")), dict(mode="auto")]
)
def test_invalid_handoff_rejected(kwargs):
    with pytest.raises(ValueError):
        DoorHandoff(0.9, **kwargs)


def test_stale_state_rejected():
    task = DoorHandoff(0.9)
    observe(task, 0)
    with pytest.raises(ValueError, match="timestamps"):
        observe(task, 0)


def test_quintic_ramp_starts_and_ends_at_rest():
    assert ease(-1) == 0 and ease(2) == 1 and ease(0.5) == 0.5
    eps = 1e-5
    assert ease(eps) / eps < 1e-7
    assert (1 - ease(1 - eps)) / eps < 1e-7
