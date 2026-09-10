"""Geometry/contact-driven handoff using existing orientation-free QP tasks."""

import numpy as np

from fastsim_wholebody_qp import PointTarget, RevoluteMotion

from .framed_scene import FramedDoor

PUSH_FRAME = FramedDoor.push_frame
PUSH_FRAMES = FramedDoor.push_frames
PULL_JOINT = FramedDoor.pull_joint
CONTACT_FRAMES = FramedDoor.pull_frames
PUSH_CONTACT_THRESHOLD_N = 0.1
POLICY = "geometry_contact_v2"


def ease(value):
    """Quintic blend with zero first and second derivatives at both ends."""
    u = np.clip(value, 0.0, 1.0)
    return u**3 * (10.0 + u * (-15.0 + 6.0 * u))


class DoorHandoff:
    def __init__(self, goal, *, mode="sync", depth=0.05):
        if mode not in ("sync", "sequential"):
            raise ValueError("handoff mode must be sync or sequential")
        if not np.all(np.isfinite([goal, depth])):
            raise ValueError("handoff parameters must be finite")
        if not 0 < goal <= np.pi / 2 or not 0.025 <= depth <= 0.08:
            raise ValueError("require 0 < goal <= 90deg and 2.5–8cm depth")
        self.scene = FramedDoor()
        self.goal, self.depth, self.mode = goal, depth, mode
        self.phase = "pull"
        self.started = self.phase_start = self.last_time = None
        self.motion = self.retreat = self.retreat_origin = None
        self.done = False
        self.failure = None
        self.waypoint = 0
        self.route = None
        self.contact_local = None
        self.push_start_angle = None
        self.last_push_contact = None
        self.assist_velocity = np.zeros(3)
        self.desired_point = None
        self.assist_acceleration = 0.08
        self.hold_angle = None

    def update(self, time, angle, pull_pose, push_position, pull_joint, forces):
        position = np.asarray(push_position, dtype=float)
        if position.shape != (3,) or not np.all(
            np.isfinite([time, angle, pull_joint, *position, *forces.values()])
        ):
            raise ValueError("handoff observations must be finite")
        if self.last_time is not None and time <= self.last_time:
            raise ValueError("handoff requires increasing observation timestamps")
        dt = 0.0 if self.last_time is None else time - self.last_time
        self.last_time = time
        pose = self.scene.pose(angle)
        local = pose.actInv(position)
        if self.started is None:
            self.started = self.phase_start = time
            self.motion = RevoluteMotion(angle, self.goal)
            self.route = self.scene.insertion_route(self.depth, local)
        if time - self.phase_start > (40.0 if self.phase in ("pull", "push") else 20.0):
            self.failure = f"handoff_{self.phase}_timeout"
        previous = self.phase
        if self.waypoint < len(self.route) - 1:
            if np.linalg.norm(local - self.route[self.waypoint]) < 0.015:
                self.waypoint += 1
        if self.phase == "pull":
            self.motion.lookahead = max(1e-6, 0.015 * ease((time - self.started) / 2.0))
            reference = self.motion.update(angle, time)
            # The point must actually be inside the usable panel region. The
            # same-step QP still protects the entire robot and fixed door frame.
            if self.scene.inner_region(local, shallow=True):
                self.phase = "contact"
                self.retreat = pull_pose.copy()
                self.hold_angle = angle
                self.contact_local = local.copy()
                self.contact_local[0] = self.scene.panel_half_thickness
            elif self.motion.done:
                self.failure = "handoff_no_inner_access"
        else:
            reference = self.hold_angle
        pushing_contact = any(
            forces.get(frame, 0.0) > PUSH_CONTACT_THRESHOLD_N for frame in PUSH_FRAMES
        )
        if previous == "contact" and pushing_contact and self.scene.inner_region(local):
            self.phase = "release"
            self.push_start_angle = angle
            self.last_push_contact = time
            self.motion = RevoluteMotion(angle, self.goal, lookahead=0.01)
        if (
            previous == "release"
            and pull_joint > -0.05
            and all(forces.get(frame, 0.0) <= 1.0 for frame in CONTACT_FRAMES)
        ):
            self.phase = "push"
            self.retreat_origin = pull_pose.copy()
            self.retreat_delta = -pose.rotation[:, 0] * 0.20 + np.array(
                [0, -0.15, -0.20]
            )
        if self.phase != previous:
            self.phase_start = time
        if self.phase == "push":
            if pushing_contact:
                self.last_push_contact = time
            reference = self.motion.update(angle, time)
            # Retreat and push overlap; never wait for a scripted retreat endpoint.
            self.retreat = self.retreat_origin.copy()
            self.retreat.translation += self.retreat_delta * ease(
                (time - self.phase_start) / 4.0
            )
            self.done = (
                self.motion.done
                and angle - self.push_start_angle > 0.05
                and self.last_push_contact is not None
            )
        assist = None
        active = (
            self.mode == "sync" or self.scene.gap_ready(angle) or self.phase != "pull"
        )
        if active:
            point = (
                self.route[self.waypoint]
                if self.phase == "pull"
                else self.contact_local
            )
            target_pose = self.scene.pose(reference) if self.phase == "push" else pose
            self.desired_point = target_pose.act(point)
            desired = 2.0 * (self.desired_point - position)
            speed = 0.06 if self.phase == "pull" else 0.02
            norm = np.linalg.norm(desired)
            if norm > speed:
                desired *= speed / norm
            delta = desired - self.assist_velocity
            norm = np.linalg.norm(delta)
            if norm > self.assist_acceleration * dt:
                delta *= self.assist_acceleration * dt / norm
            self.assist_velocity += delta
            # Smooth the requested task velocity, never post-filter a collision-
            # constrained QP solution. Orientation remains completely free.
            assist = PointTarget(
                PUSH_FRAME, position, velocity=self.assist_velocity, weight=2.0
            )
        return reference, assist

    def pull_target(self, reference, grasp_mode, tilt):
        if self.phase != "pull":
            return self.retreat
        return (
            self.scene.axial_target(reference, tilt)
            if grasp_mode == "axial"
            else self.scene.grasp_pose(reference)
        )

    @property
    def released(self):
        return self.phase in ("release", "push")

    def configure_contacts(self, obstacles):
        for obstacle in obstacles:
            if obstacle.name == "door_panel":
                obstacle.allowed_frames = (
                    PUSH_FRAMES if self.phase != "pull" else frozenset()
                )
            if obstacle.name == "door_handle" and self.phase == "push":
                obstacle.allowed_frames = frozenset()
