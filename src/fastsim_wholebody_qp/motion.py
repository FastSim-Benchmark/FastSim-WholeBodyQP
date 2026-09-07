"""Measured-angle execution independent of optional secondary EE tasks.

The caller supplies fresh measured joint angles, applies commands, and owns
timeouts, cancellation and contact acquisition. No simulator is imported here.
"""

import numpy as np


class RevoluteMotion:
    """Progress a known revolute joint towards an absolute, unwrapped angle.

    Only a measured joint angle can satisfy the goal. End-effector error,
    solver success, command count and the lookahead angle cannot complete it.
    Repeated/backwards timestamps are rejected without advancing state.
    """

    def __init__(self, start_angle, target_angle, *, tolerance=0.005, lookahead=0.015):
        if not np.all(np.isfinite([start_angle, target_angle, tolerance, lookahead])):
            raise ValueError("RevoluteMotion parameters must be finite")
        if tolerance <= 0 or lookahead <= 0:
            raise ValueError("tolerance and lookahead must be positive")
        self.start_angle = float(start_angle)
        self.target_angle = float(target_angle)
        self.tolerance = float(tolerance)
        self.lookahead = float(lookahead)
        self.direction = 1.0 if target_angle >= start_angle else -1.0
        self.last_timestamp = None
        self.measured_angle = None
        self.done = False

    def update(self, measured_angle, timestamp):
        if not np.all(np.isfinite([measured_angle, timestamp])):
            raise ValueError("Measured angle and timestamp must be finite")
        if self.last_timestamp is not None and timestamp <= self.last_timestamp:
            raise ValueError("RevoluteMotion requires a fresh, increasing timestamp")
        self.last_timestamp = float(timestamp)
        self.measured_angle = float(measured_angle)
        remaining = self.direction * (self.target_angle - measured_angle)
        # Completion is latched; subsequent fresh samples cannot restart a motion.
        self.done = self.done or remaining <= self.tolerance
        if self.done:
            return self.target_angle
        return measured_angle + self.direction * min(self.lookahead, remaining)
