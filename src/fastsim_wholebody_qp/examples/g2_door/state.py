"""Normalize finite float32 simulator quaternions at the measurement boundary."""

import numpy as np
import pinocchio as pin


def pose_from_xyzw(values):
    values = np.asarray(values, dtype=float)
    if values.shape != (7,) or not np.all(np.isfinite(values)):
        raise ValueError("Measured pose must be a finite xyz + xyzw vector")
    norm = np.linalg.norm(values[3:])
    if not np.isclose(norm, 1.0, atol=1e-5, rtol=0):
        raise ValueError("Measured quaternion must be near unit length")
    quaternion = pin.Quaternion(values[3:] / norm)
    return pin.SE3(quaternion.matrix(), values[:3])
