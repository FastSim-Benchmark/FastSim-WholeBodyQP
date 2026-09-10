"""Batched numerical collision operations, without scene or simulator access."""

import numpy as np


class CollisionMath:
    """CPU reference for conservative bounds and relative point Jacobians."""

    def lower_bounds(self, spheres, pairs):
        first, second = spheres[pairs[:, 0]], spheres[pairs[:, 1]]
        return (
            np.linalg.norm(first[:, :3] - second[:, :3], axis=1)
            - first[:, 3]
            - second[:, 3]
        )

    def rows(self, jacobians, frame_pairs, offsets, normals):
        first, second = frame_pairs.T
        angular1 = np.cross(offsets[:, :3], normals)
        angular2 = np.cross(offsets[:, 3:], normals)
        return (
            np.einsum(
                "ij,ijk->ik", normals, jacobians[first, :3] - jacobians[second, :3]
            )
            + np.einsum("ij,ijk->ik", angular1, jacobians[first, 3:])
            - np.einsum("ij,ijk->ik", angular2, jacobians[second, 3:])
        )

    def close(self):
        pass


def collision_math(backend, device=None):
    if backend == "cpu":
        return CollisionMath()
    if backend == "cuda":
        # Keep Warp, its JIT and CUDA initialization out of CPU-only use.
        try:
            from ._collision_cuda import CudaCollisionMath
        except ModuleNotFoundError as error:
            if error.name != "warp":
                raise
            raise RuntimeError(
                "CUDA collision math requires the wholebody-qp gpu extra (warp-lang)"
            ) from error

        return CudaCollisionMath(device)
    raise ValueError("geometry_backend must be cpu or cuda")
