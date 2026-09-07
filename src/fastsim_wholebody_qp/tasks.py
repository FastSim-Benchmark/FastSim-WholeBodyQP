"""Additional whole-body tasks; every task uses the same velocity variables."""

from dataclasses import dataclass, field

import numpy as np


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
