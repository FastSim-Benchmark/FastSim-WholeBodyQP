"""Shared procedural door geometry for physics and the numerical controller."""

from dataclasses import dataclass

import coal
import numpy as np
import pinocchio as pin

from fastsim_wholebody_qp import AxialGraspTarget, Obstacle, RevolutePath

HINGE = np.array([0.83, 0.35, 0.0])
GRASP_ROTATION = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
HANDLE_LOCAL = np.array([-0.14, -0.60, 1.10])
# Closing this parallel linkage advances the pads. At the closed configuration
# the handle axis is 5 mm ahead of the fixed tool origin, clear of inner links.
TOOL_LOCAL = HANDLE_LOCAL - np.array([0.005, 0.0, 0.0])
TOOL_CONTACT_POINT = np.array([0.0, 0.0, 0.005])
TOOL_HANDLE_AXIS = np.array([0.0, -1.0, 0.0])
CONTACT_FRAMES = frozenset(
    {"gripper_r_left_support_link", "gripper_r_right_support_link"}
)


@dataclass(frozen=True)
class DoorPart:
    name: str
    kind: str
    dimensions: tuple[float, ...]
    position: tuple[float, float, float]
    color: tuple[float, float, float]

    def collision_shape(self):
        return (
            coal.Box(*self.dimensions)
            if self.kind == "box"
            else coal.Cylinder(*self.dimensions)
        )


DOOR_PARTS = (
    DoorPart(
        "door_panel", "box", (0.035, 0.70, 1.30), (0.0, -0.35, 0.95), (0.23, 0.48, 0.66)
    ),
    DoorPart(
        "door_handle", "cylinder", (0.012, 0.18), tuple(HANDLE_LOCAL), (0.9, 0.65, 0.12)
    ),
    DoorPart(
        "door_bracket_lower",
        "box",
        (0.14, 0.02, 0.02),
        (-0.07, -0.6, 0.99),
        (0.8, 0.6, 0.12),
    ),
    DoorPart(
        "door_bracket_upper",
        "box",
        (0.14, 0.02, 0.02),
        (-0.07, -0.6, 1.21),
        (0.8, 0.6, 0.12),
    ),
)


def door_pose(angle):
    return pin.SE3(pin.exp3(np.array([0.0, 0.0, angle])), HINGE)


GRASP_PATH = RevolutePath(
    HINGE, np.array([0.0, 0.0, 1.0]), pin.SE3(GRASP_ROTATION, HINGE + TOOL_LOCAL)
)


def grasp_pose(angle):
    return GRASP_PATH.pose(angle)


def axial_grasp_target(angle, max_tilt=np.pi / 12):
    pose = door_pose(angle)
    return AxialGraspTarget(
        pose.act(HANDLE_LOCAL),
        pose.rotation[:, 2],
        TOOL_CONTACT_POINT,
        TOOL_HANDLE_AXIS,
        max_tilt=max_tilt,
    )


def door_obstacles(pose, linear_velocity=None, angular_velocity=None):
    linear_velocity = np.zeros(3) if linear_velocity is None else linear_velocity
    angular_velocity = np.zeros(3) if angular_velocity is None else angular_velocity
    return [
        Obstacle(
            part.name,
            part.collision_shape(),
            pose * pin.SE3(np.eye(3), np.array(part.position)),
            linear_velocity
            + np.cross(angular_velocity, pose.rotation @ np.array(part.position)),
            angular_velocity,
            CONTACT_FRAMES if part.name == "door_handle" else frozenset(),
        )
        for part in DOOR_PARTS
    ]
