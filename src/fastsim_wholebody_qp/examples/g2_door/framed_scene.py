"""Right-pull door and fixed frame, shared by physics, control and verification."""

import numpy as np
import pinocchio as pin

from fastsim_wholebody_qp import AxialGraspTarget, Obstacle

from .scene import (
    DOOR_PARTS,
    GRASP_ROTATION,
    TOOL_CONTACT_POINT,
    TOOL_HANDLE_AXIS,
    DoorPart,
)


class FramedDoor:
    pull_tool = "right_gripper_center"
    push_tool = "left_gripper_center"
    pull_joint = "idx71_gripper_r_inner_joint1"
    push_joint = "idx31_gripper_l_inner_joint1"
    pull_frames = frozenset(
        {"gripper_r_left_support_link", "gripper_r_right_support_link"}
    )
    push_frame = "gripper_l_left_support_link"
    push_frames = frozenset(
        {"gripper_l_base_link"}
        | {
            f"gripper_l_{side}_{part}_link"
            for side in ("left", "right")
            for part in ("support", "inner", "outer")
        }
    )
    # Keep the existing positive-angle leaf swing; choose the pulling hand
    # to follow it toward the robot's right, rather than mirroring the scene.
    hinge = np.array([0.83, -0.35, 0.0])
    handle_local = np.array([-0.14, 0.60, 1.10])
    tool_local = handle_local - np.array([0.005, 0.0, 0.0])
    # Reflect the world Y coordinate and the tool closing axis together, so
    # the grasp remains a proper rotation and its +Z axis faces the panel.
    grasp_rotation = (
        np.diag([1.0, -1.0, 1.0]) @ GRASP_ROTATION @ np.diag([-1.0, 1.0, 1.0])
    )
    parts = tuple(
        DoorPart(
            p.name,
            p.kind,
            p.dimensions,
            (p.position[0], -p.position[1], p.position[2]),
            p.color,
        )
        for p in DOOR_PARTS
    )
    # Coordinates are local to the CLOSED hinge, never to the moving door.
    frame_parts = (
        DoorPart(
            "frame_hinge_jamb",
            "box",
            (0.16, 0.08, 1.40),
            (0.0, -0.06, 0.95),
            (0.32, 0.28, 0.23),
        ),
        DoorPart(
            "frame_strike_jamb",
            "box",
            (0.16, 0.08, 1.40),
            (0.0, 0.75, 0.95),
            (0.32, 0.28, 0.23),
        ),
        DoorPart(
            "frame_header",
            "box",
            (0.16, 0.88, 0.08),
            (0.0, 0.35, 1.69),
            (0.32, 0.28, 0.23),
        ),
        DoorPart(
            "frame_sill",
            "box",
            (0.16, 0.88, 0.06),
            (0.0, 0.35, 0.26),
            (0.32, 0.28, 0.23),
        ),
    )

    def pose(self, angle):
        return pin.SE3(pin.exp3(np.array([0.0, 0.0, angle])), self.hinge)

    @property
    def panel_half_thickness(self):
        return self.parts[0].dimensions[0] / 2

    def insertion_route(self, depth, initial_local):
        """Generate free-edge access from leaf geometry, at the hand's height."""
        panel = self.parts[0]
        edge = panel.position[1] + panel.dimensions[1] / 2
        height = np.clip(
            initial_local[2], self.handle_local[2] - 0.10, self.handle_local[2] + 0.10
        )
        inner = self.panel_half_thickness + depth
        return (
            np.array([-0.20, edge + 0.10, height]),
            np.array([inner, edge + 0.07, height]),
            np.array([inner, edge - 0.05, height]),
        )

    def inner_region(self, local, *, shallow=False):
        """Usable inside region, independent of a marked contact point/angle."""
        panel = self.parts[0]
        edge = panel.position[1] + panel.dimensions[1] / 2
        low = self.panel_half_thickness + 0.020 if shallow else 0.0
        return bool(
            low < local[0] < self.panel_half_thickness + 0.085
            and edge - 0.20 < local[1] < edge - 0.015
            and self.handle_local[2] - 0.15 < local[2] < self.handle_local[2] + 0.15
        )

    def gap_ready(self, angle):
        panel = self.parts[0]
        width = panel.dimensions[1]
        frame_depth = self.frame_parts[0].dimensions[0]
        return width * np.sin(angle) > frame_depth + 0.08

    def grasp_pose(self, angle):
        return self.pose(angle) * pin.SE3(self.grasp_rotation, self.tool_local)

    def axial_target(self, angle, max_tilt=np.pi / 12):
        pose = self.pose(angle)
        return AxialGraspTarget(
            pose.act(self.handle_local),
            pose.rotation[:, 2],
            TOOL_CONTACT_POINT,
            TOOL_HANDLE_AXIS,
            max_tilt=max_tilt,
        )

    def frame_obstacles(self):
        return [
            Obstacle(
                p.name, p.collision_shape(), pin.SE3(np.eye(3), self.hinge + p.position)
            )
            for p in self.frame_parts
        ]

    def obstacles(self, pose, linear_velocity, angular_velocity):
        return [
            Obstacle(
                p.name,
                p.collision_shape(),
                pose * pin.SE3(np.eye(3), np.array(p.position)),
                linear_velocity
                + np.cross(angular_velocity, pose.rotation @ p.position),
                angular_velocity,
                self.pull_frames if p.name == "door_handle" else frozenset(),
            )
            for p in self.parts
        ] + self.frame_obstacles()
