"""URDF kinematics and per-link convex collision geometry on the CPU."""

import xml.etree.ElementTree as ET
from pathlib import Path

import coal
import numpy as np
import pinocchio as pin


class RobotModel:
    def __init__(
        self,
        urdf: Path,
        tool_frame: str | None = None,
        initial_positions=None,
        *,
        package_dirs=(),
        tool_frames=(),
    ):
        """Load a fixed-root URDF of scalar and continuous joints, including mimics.

        A mobile base must be represented by explicit scalar URDF joints. Floating
        and planar joint parameterizations are rejected rather than silently locked.
        The caller owns measured state, obstacle state and command integration.
        """
        self.urdf = Path(urdf)
        if not self.urdf.is_file():
            raise FileNotFoundError(self.urdf)
        self.model = pin.buildModelFromUrdf(str(self.urdf), mimic=True)
        if tool_frame is not None and not self.model.existFrame(tool_frame):
            raise ValueError(f"Unknown tool frame: {tool_frame}")
        declared = tuple(tool_frames)
        if len(set(declared)) != len(declared) or any(
            not isinstance(frame, str) or not self.model.existFrame(frame)
            for frame in declared
        ):
            raise ValueError("tool_frames must name unique URDF frames")
        if declared and tool_frame is not None and tool_frame not in declared:
            raise ValueError("default tool_frame must belong to tool_frames")
        self.tool_frames = declared or tuple(
            dict.fromkeys(frame.name for frame in self.model.frames)
        )
        self.tool_frame = tool_frame
        self.data = self.model.createData()
        self.geometry = pin.buildGeomFromUrdf(
            self.model,
            str(self.urdf),
            pin.GeometryType.COLLISION,
            package_dirs=[str(p) for p in package_dirs] + [str(self.urdf.parent)],
        )
        # Use each gripper link's convex envelope, not the whole gripper envelope:
        # the open space between fingers must remain available to the handle.
        for obj in self.geometry.geometryObjects:
            if hasattr(obj.geometry, "buildConvexHull"):
                obj.geometry.buildConvexHull(True, "Qt")
                obj.geometry = obj.geometry.convex
        self.geom_data = self.geometry.createData()
        self.tool = None if tool_frame is None else self.model.getFrameId(tool_frame)
        root = ET.parse(self.urdf).getroot()
        self.independent = [
            j.get("name")
            for j in root.findall("joint")
            if j.get("type") != "fixed" and j.find("mimic") is None
        ]
        self.mimic = {
            j.get("name"): (
                j.find("mimic").get("joint"),
                float(j.find("mimic").get("multiplier", "1")),
                float(j.find("mimic").get("offset", "0")),
            )
            for j in root.findall("joint")
            if j.find("mimic") is not None
        }
        for name in self.independent:
            joint = self.model.joints[self.model.getJointId(name)]
            if joint.nv != 1 or joint.nq not in (1, 2):
                raise ValueError(f"Unsupported joint parameterization: {name}")
        supplied = dict(initial_positions or {})
        unknown = set(supplied) - set(self.independent) - set(self.mimic)
        if unknown:
            raise ValueError(f"Unknown initial joints: {sorted(unknown)}")
        self.initial = {
            name: float(supplied.get(name, 0.0)) for name in self.independent
        }
        self.q0 = self.configuration(self.initial)
        self.initial = self.positions(self.q0)
        self.update(self.q0)

    def configuration(self, values):
        q = pin.neutral(self.model)
        for name in self.independent:
            joint = self.model.joints[self.model.getJointId(name)]
            value = float(values[name])
            if not np.isfinite(value):
                raise ValueError(f"Non-finite position: {name}")
            if joint.nq == 1:
                q[joint.idx_q] = value
            elif joint.nq == 2 and joint.nv == 1:
                q[joint.idx_q : joint.idx_q + 2] = [np.cos(value), np.sin(value)]
            else:
                raise ValueError(f"Unsupported joint parameterization: {name}")
        return q

    def positions(self, q):
        q = self.validate_configuration(q)
        values = {}
        for name in self.independent:
            joint = self.model.joints[self.model.getJointId(name)]
            values[name] = (
                float(q[joint.idx_q])
                if joint.nq == 1
                else float(np.arctan2(q[joint.idx_q + 1], q[joint.idx_q]))
            )
        pending = dict(self.mimic)
        while pending:
            ready = [
                name for name, (leader, _, _) in pending.items() if leader in values
            ]
            if not ready:
                raise ValueError("Mimic joints contain a cycle or an unknown leader")
            for name in ready:
                leader, multiplier, offset = pending.pop(name)
                values[name] = values[leader] * multiplier + offset
        return values

    def validate_configuration(self, q):
        q = np.asarray(q, dtype=float)
        if q.shape != (self.model.nq,) or not np.all(np.isfinite(q)):
            raise ValueError(
                f"Non-finite robot state or wrong shape; expected ({self.model.nq},)"
            )
        if not pin.isNormalized(self.model, q, 1e-6):
            raise ValueError("Robot configuration is not normalized")
        return q

    def update(self, q):
        q = self.validate_configuration(q)
        pin.computeJointJacobians(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        pin.updateGeometryPlacements(
            self.model, self.data, self.geometry, self.geom_data
        )

    def pose(self, name):
        if not self.model.existFrame(name):
            raise ValueError(f"Unknown frame: {name}")
        return self.data.oMf[self.model.getFrameId(name)].copy()

    def point_jacobian(self, frame, point):
        jac = pin.getFrameJacobian(
            self.model, self.data, frame, pin.LOCAL_WORLD_ALIGNED
        ).reshape(6, self.model.nv)
        return jac[:3] - pin.skew(point - self.data.oMf[frame].translation) @ jac[3:]

    def inventory(self):
        return {
            "nq": self.model.nq,
            "nv": self.model.nv,
            "independent_joints": self.independent,
            "geometry": [
                {
                    "name": o.name,
                    "type": type(o.geometry).__name__,
                    "frame": self.model.frames[o.parentFrame].name,
                }
                for o in self.geometry.geometryObjects
            ],
        }


def transform(pose):
    return coal.Transform3s(pose.rotation, pose.translation)


def valid_pose(pose):
    """Check a proper finite rigid transform without silently normalizing it."""
    return (
        isinstance(pose, pin.SE3)
        and np.all(np.isfinite(pose.homogeneous))
        and np.allclose(pose.rotation.T @ pose.rotation, np.eye(3), atol=1e-7, rtol=0)
        and np.isclose(np.linalg.det(pose.rotation), 1.0, atol=1e-7, rtol=0)
    )


def distance(shape1, pose1, shape2, pose2):
    request = coal.DistanceRequest()
    request.enable_signed_distance = True
    result = coal.DistanceResult()
    value = coal.distance(
        shape1, transform(pose1), shape2, transform(pose2), request, result
    )
    return (
        float(value),
        result.getNearestPoint1().copy(),
        result.getNearestPoint2().copy(),
    )
