"""CPU/CUDA collision math parity and solver constraint preservation."""

import os
from dataclasses import replace

import coal
import numpy as np
import pinocchio as pin
import pytest

from fastsim_wholebody_qp import Obstacle, SolverConfig, WholeBodyQP
from fastsim_wholebody_qp.collision_math import CollisionMath


def test_batched_rows_include_both_moving_endpoints():
    rng = np.random.default_rng(71)
    jac = rng.normal(size=(4, 6, 5))
    pairs = np.array([[0, 1], [2, 3], [1, 1]], dtype=np.int32)
    offsets, normals = rng.normal(size=(3, 6)), rng.normal(size=(3, 3))
    rows = CollisionMath().rows(jac, pairs, offsets, normals)
    expected = []
    for (a, b), r, n in zip(pairs, offsets, normals, strict=True):
        expected.append(
            n
            @ (
                jac[a, :3]
                - pin.skew(r[:3]) @ jac[a, 3:]
                - jac[b, :3]
                + pin.skew(r[3:]) @ jac[b, 3:]
            )
        )
    np.testing.assert_allclose(rows, expected, atol=1e-12)


def test_broadphase_preserves_all_active_pairs_and_exact_nearest(tiny_robot):
    solver = WholeBodyQP(tiny_robot, 3)
    obstacles = [
        Obstacle(str(i), coal.Sphere(0.04), pin.SE3(np.eye(3), np.array([x, 0, 0])))
        for i, x in enumerate((0.1, 10.0, 0.12))
    ]
    result = solver.step(tiny_robot.q0, pin.SE3.Identity(), obstacles)
    assert result.velocity is not None
    assert result.active_constraints == 2
    assert result.distances["1"] == pytest.approx(9.92)
    assert result.minimum_distance == pytest.approx(0.02)
    assert result.distances["2"] == pytest.approx(0.04)


cuda = pytest.mark.skipif(
    os.environ.get("WHOLEBODY_QP_TEST_CUDA") != "1",
    reason="Set WHOLEBODY_QP_TEST_CUDA=1",
)


@cuda
def test_cuda_math_reuses_buffers_and_matches_cpu():
    from fastsim_wholebody_qp._collision_cuda import CudaCollisionMath

    gpu, cpu = CudaCollisionMath(), CollisionMath()
    rng = np.random.default_rng(11)
    try:
        for count in (1, 64, 17, 512):
            spheres = rng.normal(size=(20, 4))
            spheres[:, 3] = np.abs(spheres[:, 3])
            spheres[0, 3] = np.inf  # Unbounded halfspace must never be culled.
            pairs = rng.integers(0, 20, size=(count, 2), dtype=np.int32)
            np.testing.assert_allclose(
                gpu.lower_bounds(spheres, pairs),
                cpu.lower_bounds(spheres, pairs),
                atol=1e-12,
            )
            jac = rng.normal(size=(20, 6, 35))
            offsets, normals = rng.normal(size=(count, 6)), rng.normal(size=(count, 3))
            np.testing.assert_allclose(
                gpu.rows(jac, pairs, offsets, normals),
                cpu.rows(jac, pairs, offsets, normals),
                atol=1e-12,
            )
            buffer = gpu.buffers["rows"][1]
            gpu.rows(jac, pairs, offsets, normals)
            assert gpu.buffers["rows"][1] is buffer
    finally:
        gpu.close()
    assert not gpu.buffers
    with pytest.raises(RuntimeError, match="closed"):
        gpu.rows(jac, pairs, offsets, normals)


@cuda
def test_cuda_qp_matches_cpu_through_contact_and_layout_changes(tiny_robot):
    config = SolverConfig()
    cpu = WholeBodyQP(tiny_robot, 0, config=config, obstacle_capacity=200)
    gpu = WholeBodyQP(
        tiny_robot,
        0,
        config=replace(config, geometry_backend="cuda"),
        obstacle_capacity=200,
    )
    try:
        for count, allowed, speed in (
            (1, (), -0.1),
            (100, (), -0.1),
            (100, ("tool",), -0.1),
            (1, (), -10.0),
            (0, (), 0.0),
        ):
            obstacles = [
                Obstacle(
                    str(i),
                    coal.Box(0.1, 0.1, 0.1),
                    pin.SE3(np.eye(3), np.array([0.11, 0, 0])),
                    np.array([speed, 0, 0]),
                    allowed_frames=frozenset(allowed),
                )
                for i in range(count)
            ]
            a, b = [
                s.step(tiny_robot.q0, pin.SE3.Identity(), obstacles) for s in (cpu, gpu)
            ]
            assert a.status == b.status
            assert a.active_constraints == b.active_constraints
            np.testing.assert_allclose(
                cpu.last_problem["A"], gpu.last_problem["A"], atol=1e-12
            )
            np.testing.assert_allclose(
                cpu.last_problem["lower"], gpu.last_problem["lower"], atol=1e-12
            )
            if a.velocity is not None:
                np.testing.assert_allclose(a.velocity, b.velocity, atol=1e-6)
            else:
                assert b.velocity is None
    finally:
        cpu.close()
        gpu.close()


@pytest.mark.parametrize("mode", ["cpu", pytest.param("cuda", marks=cuda)])
def test_broadphase_matches_exhaustive_coal_for_rotated_shapes(tiny_robot, mode):
    from fastsim_wholebody_qp.model import distance

    rng = np.random.default_rng(17)
    solver = WholeBodyQP(tiny_robot, 81, config=SolverConfig(geometry_backend=mode))
    shapes = [coal.Box(0.1, 0.2, 0.1), coal.Sphere(0.05), coal.Capsule(0.03, 0.12)]
    obstacles = [
        Obstacle(
            str(i),
            shapes[i % 3],
            pin.SE3(pin.exp3(rng.normal(size=3)), rng.uniform(-0.3, 0.3, 3)),
        )
        for i in range(80)
    ]
    obstacles.append(
        Obstacle(
            "floor",
            coal.Halfspace(np.array([0.0, 0.0, 1.0]), 0.0),
            pin.SE3(np.eye(3), np.array([0.0, 0.0, -0.1])),
        )
    )
    try:
        exact = [
            distance(
                tiny_robot.geometry.geometryObjects[0].geometry,
                tiny_robot.geom_data.oMg[0],
                o.shape,
                o.pose,
            )[0]
            for o in obstacles
        ]
        result = solver.step(tiny_robot.q0, pin.SE3.Identity(), obstacles)
        assert result.active_constraints == sum(
            d < solver.config.activation_distance for d in exact
        )
        for obstacle, d in zip(obstacles, exact, strict=True):
            assert result.distances[obstacle.name] == pytest.approx(d, abs=1e-10)
    finally:
        solver.close()
    with pytest.raises(RuntimeError, match="closed"):
        solver.step(tiny_robot.q0, pin.SE3.Identity(), obstacles)


@cuda
def test_cuda_unavailable_fails_without_cpu_substitution(monkeypatch):
    from fastsim_wholebody_qp import _collision_cuda

    monkeypatch.setattr(_collision_cuda.wp, "is_cuda_available", lambda: False)
    with pytest.raises(RuntimeError, match="requires a CUDA device"):
        _collision_cuda.CudaCollisionMath()


@pytest.mark.parametrize(
    "backend,device",
    [
        ("cpu", "cuda:0"),
        ("cuda", "cpu"),
        ("cuda", "cuda:-1"),
        ("cuda", True),
        ("cuda", "cuda:1.5"),
    ],
)
def test_geometry_device_validation(backend, device):
    with pytest.raises(ValueError, match="geometry_device"):
        SolverConfig(geometry_backend=backend, geometry_device=device)


@cuda
def test_cuda_device_selection_is_explicit_and_independent_of_default_device():
    import warp as wp

    from fastsim_wholebody_qp._collision_cuda import CudaCollisionMath

    spheres = np.array([[0.0, 0.0, 0.0, 0.1], [1.0, 0.0, 0.0, 0.2]])
    pairs = np.array([[0, 1]], dtype=np.int32)
    # Test every GPU actually exposed by this environment; no claim about others.
    for device in wp.get_cuda_devices():
        with wp.ScopedDevice("cpu"):
            math = CudaCollisionMath(str(device))
            try:
                assert math.device == device
                np.testing.assert_allclose(math.lower_bounds(spheres, pairs), [0.7])
            finally:
                math.close()
    with pytest.raises(RuntimeError, match="unavailable"):
        CudaCollisionMath("cuda:999999")


@cuda
def test_default_cuda_selector_uses_current_cuda_device():
    import warp as wp

    from fastsim_wholebody_qp._collision_cuda import CudaCollisionMath

    with wp.ScopedDevice(wp.get_cuda_devices()[-1]):
        math = CudaCollisionMath()
        try:
            assert math.device == wp.get_device("cuda")
        finally:
            math.close()


def triangle_wall():
    mesh = coal.BVHModelOBBRSS()
    vertices, faces = coal.StdVec_Vec3s(), coal.StdVec_Triangle()
    vertices.extend(
        np.array(
            [[0.0, -1.0, -1.0], [0.0, 1.0, -1.0], [0.0, 1.0, 1.0], [0.0, -1.0, 1.0]]
        )
    )
    faces.extend([coal.Triangle(0, 1, 2), coal.Triangle(0, 2, 3)])
    mesh.beginModel(2, 4)
    mesh.addSubModel(vertices, faces)
    mesh.endModel()
    return mesh


@pytest.mark.parametrize("mode", ["cpu", pytest.param("cuda", marks=cuda)])
def test_triangle_surface_qp_retreat_and_ambiguous_normal_rejection(tiny_robot, mode):
    solver = WholeBodyQP(tiny_robot, 1, config=SolverConfig(geometry_backend=mode))
    wall = Obstacle(
        "mesh_wall",
        triangle_wall(),
        pin.SE3(np.eye(3), np.array([0.05, 0.0, 0.0])),
        np.array([-0.1, 0.0, 0.0]),
    )
    try:
        result = solver.step(tiny_robot.q0, pin.SE3.Identity(), [wall])
        assert result.velocity is not None
        assert result.minimum_distance == pytest.approx(0.01)
        assert sum(result.velocity) <= -0.12 + 1e-4
        wall.pose = pin.SE3.Identity()
        with pytest.raises(ValueError, match="Undefined collision normal"):
            solver.step(tiny_robot.q0, pin.SE3.Identity(), [wall])
    finally:
        solver.close()
