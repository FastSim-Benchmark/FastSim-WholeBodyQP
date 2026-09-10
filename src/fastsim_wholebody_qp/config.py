"""Explicit joint preferences and collision-pair policies."""

import re
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class JointMotion:
    """Velocity cap, motion cost and acceleration *smoothing* scale in SI units."""

    speed_limit: float = 0.7
    weight: float = 0.02
    acceleration_scale: float = 2.0

    def __post_init__(self):
        for name in ("speed_limit", "weight", "acceleration_scale"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")


@dataclass(frozen=True)
class CollisionPolicy:
    """Explicit frame-pair exclusions; unspecified pairs are always considered.

    Include a same-frame pair to exclude two geometries attached to that frame.
    Exclusions must be justified by robot geometry, not by the current distance.
    """

    excluded_frame_pairs: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class SolverConfig:
    dt: float = 0.01
    safe_distance: float = 0.015
    activation_distance: float = 0.10
    distance_gain: float = 4.0
    max_iterations: int = 1500
    default_motion: JointMotion = field(default_factory=JointMotion)
    joint_motion: dict[str, JointMotion] = field(default_factory=dict)
    collision_policy: CollisionPolicy = field(default_factory=CollisionPolicy)
    geometry_backend: str = "cpu"
    geometry_device: str | None = None

    def __post_init__(self):
        if self.geometry_backend not in ("cpu", "cuda"):
            raise ValueError("geometry_backend must be cpu or cuda")
        if self.geometry_device is not None and (
            self.geometry_backend != "cuda"
            or not isinstance(self.geometry_device, str)
            or re.fullmatch(r"cuda(?::[0-9]+)?", self.geometry_device) is None
        ):
            raise ValueError("geometry_device requires backend=cuda and cuda or cuda:N")
        if (
            type(self.max_iterations) is not int
            or not 1 <= self.max_iterations <= 100000
        ):
            raise ValueError("max_iterations must be an integer in [1, 100000]")
        for name in ("dt", "safe_distance", "activation_distance", "distance_gain"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if self.activation_distance <= self.safe_distance:
            raise ValueError("activation_distance must exceed safe_distance")
        if self.dt * self.distance_gain > 1.0:
            raise ValueError("dt * distance_gain must not exceed one")
