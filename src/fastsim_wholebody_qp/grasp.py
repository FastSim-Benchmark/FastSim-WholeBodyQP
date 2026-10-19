"""A grasp-point task with free rotation around a cylindrical handle axis."""

from dataclasses import dataclass, field

import numpy as np
import pinocchio as pin


@dataclass
class AxialGraspTarget:
    """Point/axis reference in the solver's common model frame.

    ``point_velocity`` differentiates ``point``; ``axis_rate`` differentiates
    the unit ``axis`` and is not an angular velocity. Both default to zero.
    """

    point: np.ndarray
    axis: np.ndarray
    tool_point: np.ndarray
    tool_axis: np.ndarray
    max_tilt: float = np.deg2rad(15.0)
    axis_rate: np.ndarray = field(default_factory=lambda: np.zeros(3))
    point_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def __post_init__(self):
        for name in (
            "point",
            "axis",
            "tool_point",
            "tool_axis",
            "axis_rate",
            "point_velocity",
        ):
            value = np.asarray(getattr(self, name), dtype=float)
            if value.shape != (3,) or not np.all(np.isfinite(value)):
                raise ValueError(f"{name} must be a finite 3-vector")
            setattr(self, name, value.copy())
        for name in ("axis", "tool_axis"):
            if not np.isclose(np.linalg.norm(getattr(self, name)), 1.0):
                raise ValueError(f"{name} must have unit length")
        if not 0.0 < self.max_tilt < np.pi / 2:
            raise ValueError("max_tilt must be between zero and pi/2")

    def linearize(self, pose, frame_jacobian):
        offset = pose.rotation @ self.tool_point
        direction = pose.rotation @ self.tool_axis
        point_jac = frame_jacobian[:3] - pin.skew(offset) @ frame_jacobian[3:]
        axis_jac = -pin.skew(direction) @ frame_jacobian[3:]
        error = np.r_[pose.translation + offset - self.point, direction - self.axis]
        return error, np.vstack((point_jac, axis_jac))

    def cone_constraint(self, pose, frame_jacobian, gain=4.0):
        direction = pose.rotation @ self.tool_axis
        derivative = self.axis @ (-pin.skew(direction) @ frame_jacobian[3:])
        margin = self.axis @ direction - np.cos(self.max_tilt)
        return derivative, -gain * margin - direction @ self.axis_rate
