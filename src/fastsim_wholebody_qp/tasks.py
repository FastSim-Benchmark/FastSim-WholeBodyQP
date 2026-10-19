"""Additional whole-body tasks; every task uses the same velocity variables."""

from dataclasses import dataclass, field

import numpy as np
import pinocchio as pin

from .model import valid_pose


@dataclass
class PoseTarget:
    """Track a pose and its velocity in the solver's common model frame.

    ``twist`` orders linear then angular coordinates. Its linear part is the
    velocity of the target pose's origin, rather than the model-frame origin.
    It is a reference derivative, not a hard constraint or a task priority.
    """

    pose: pin.SE3
    twist: np.ndarray = field(default_factory=lambda: np.zeros(6))

    def __post_init__(self):
        if not valid_pose(self.pose):
            raise ValueError("PoseTarget pose must be a finite rigid transform")
        twist = np.asarray(self.twist, dtype=float)
        if twist.shape != (6,) or not np.all(np.isfinite(twist)):
            raise ValueError("PoseTarget twist must be a finite 6-vector")
        self.pose = self.pose.copy()
        self.twist = twist.copy()

    def _error_rate(self, current_pose):
        """Target contribution to d log(current.inverse() * target) / dt."""
        target_body_twist = np.r_[
            self.pose.rotation.T @ self.twist[:3],
            self.pose.rotation.T @ self.twist[3:],
        ]
        # The supplied linear velocity is already at the target origin. A
        # full inverse SE3 adjoint here would shift that origin a second time.
        return pin.Jlog6(current_pose.actInv(self.pose)) @ target_body_twist


@dataclass
class PointTarget:
    """Track a point on another tool without constraining its orientation.

    ``weight`` is a least-squares residual weight, not a strict priority.
    Collision and joint inequalities still apply to every body in the model.
    """

    frame: str
    point: np.ndarray
    local_point: np.ndarray = field(default_factory=lambda: np.zeros(3))
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    weight: float = 2.0
    gain: float = 4.0

    def __post_init__(self):
        if not isinstance(self.frame, str) or not self.frame:
            raise ValueError("PointTarget frame must be nonempty")
        for name in ("point", "local_point", "velocity"):
            value = np.asarray(getattr(self, name), dtype=float)
            if value.shape != (3,) or not np.all(np.isfinite(value)):
                raise ValueError(f"{name} must be a finite 3-vector")
            setattr(self, name, value.copy())
        for name in ("weight", "gain"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")

    def objective(self, robot):
        if not robot.model.existFrame(self.frame):
            raise ValueError(f"Unknown point task frame: {self.frame}")
        frame_id = robot.model.getFrameId(self.frame)
        point = robot.pose(self.frame).act(self.local_point)
        jacobian = robot.point_jacobian(frame_id, point)
        desired = self.velocity + self.gain * (self.point - point)
        weighted = self.weight * jacobian
        return weighted.T @ weighted, -weighted.T @ (self.weight * desired)
