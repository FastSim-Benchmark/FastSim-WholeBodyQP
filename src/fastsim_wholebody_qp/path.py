"""Analytic rotation about an arbitrary world-space hinge; no IK sampling."""

from dataclasses import dataclass

import numpy as np
import pinocchio as pin

from .model import valid_pose


@dataclass
class RevolutePath:
    origin: np.ndarray
    axis: np.ndarray
    reference_pose: pin.SE3

    def __post_init__(self):
        self.origin = np.asarray(self.origin, dtype=float).copy()
        self.axis = np.asarray(self.axis, dtype=float).copy()
        if any(
            v.shape != (3,) or not np.all(np.isfinite(v))
            for v in (self.origin, self.axis)
        ):
            raise ValueError("origin and axis must be finite 3-vectors")
        if not np.isclose(np.linalg.norm(self.axis), 1.0):
            raise ValueError("axis must have unit length")
        if not valid_pose(self.reference_pose):
            raise ValueError("reference_pose must be a finite rigid transform")
        self.reference_pose = self.reference_pose.copy()

    def pose(self, angle: float) -> pin.SE3:
        if not np.isfinite(angle):
            raise ValueError("angle must be finite")
        rotation = pin.exp3(self.axis * angle)
        return pin.SE3(
            rotation @ self.reference_pose.rotation,
            self.origin + rotation @ (self.reference_pose.translation - self.origin),
        )

    def twist(self, angle: float, angular_rate: float) -> np.ndarray:
        """World linear/angular velocity at the returned pose's origin."""
        if not np.isfinite(angular_rate):
            raise ValueError("angular_rate must be finite")
        omega = self.axis * angular_rate
        return np.r_[np.cross(omega, self.pose(angle).translation - self.origin), omega]
