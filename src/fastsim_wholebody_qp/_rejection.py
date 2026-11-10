"""Bounded rejection diagnostics; these never change the optimization problem."""

import numpy as np


def box_conflicts(rows, lower, lo, hi, labels):
    """Find individual lower-bound rows impossible within the joint velocity box.

    An empty result does not prove feasibility: multiple rows can conflict.
    """
    attainable = np.sum(rows * np.where(rows >= 0, hi, lo), axis=1)
    deficits = lower - attainable
    indices = np.flatnonzero(deficits > 1e-8)
    ordered = sorted(indices, key=lambda i: float(deficits[i]), reverse=True)
    return {
        "individual_conflict_count": len(ordered),
        "largest_conflicts": [
            {
                "row": int(i),
                "constraint": labels[i],
                "required_lower": float(lower[i]),
                "maximum_within_joint_bounds": float(attainable[i]),
                "deficit": float(deficits[i]),
            }
            for i in ordered[:8]
        ],
    }
