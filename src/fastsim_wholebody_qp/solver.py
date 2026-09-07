"""Whole-body velocity QP with moving-obstacle distance constraints.

Pinocchio/Pink build task derivatives, Coal provides convex distance witnesses,
and a persistent OSQP workspace solves one step. There is no simulator access.
"""

from dataclasses import dataclass, field
from time import perf_counter

import numpy as np
import osqp
import pink
import pinocchio as pin
from scipy import sparse

from .config import SolverConfig
from .grasp import AxialGraspTarget
from .model import RobotModel, distance, valid_pose
from .tasks import PointTarget


@dataclass
class Obstacle:
    name: str
    shape: object
    pose: pin.SE3
    linear_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    angular_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    allowed_frames: frozenset[str] = frozenset()

    def __post_init__(self):
        self.linear_velocity = np.asarray(self.linear_velocity, dtype=float).copy()
        self.angular_velocity = np.asarray(self.angular_velocity, dtype=float).copy()
        self.allowed_frames = frozenset(self.allowed_frames)
        self.validate()

    def validate(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("Obstacle name must be nonempty")
        if not valid_pose(self.pose):
            raise ValueError("Obstacle pose must be a finite rigid transform")
        for value in (self.linear_velocity, self.angular_velocity):
            if np.shape(value) != (3,) or not np.all(np.isfinite(value)):
                raise ValueError("Obstacle velocities must be finite 3-vectors")

    def velocity_at(self, point):
        return self.linear_velocity + np.cross(
            self.angular_velocity, point - self.pose.translation
        )


@dataclass
class StepResult:
    velocity: np.ndarray | None
    status: str
    minimum_distance: float
    closest_pair: tuple[str, str] | None
    active_constraints: int
    max_violation: float
    timings_ms: dict[str, float]
    iterations: int
    distances: dict[str, float] = field(default_factory=dict)


class WholeBodyQP:
    def __init__(
        self,
        robot: RobotModel,
        obstacle_count: int,
        *,
        config: SolverConfig | None = None,
    ):
        config = config or SolverConfig()
        if (
            not isinstance(obstacle_count, int)
            or isinstance(obstacle_count, bool)
            or obstacle_count < 0
        ):
            raise ValueError("obstacle_count must be a nonnegative integer")
        unknown = set(config.joint_motion) - set(robot.independent)
        if unknown:
            raise ValueError(f"Unknown joint preferences: {sorted(unknown)}")
        self.robot, self.config = robot, config
        self.dt, self.safe_distance = config.dt, config.safe_distance
        dt = self.dt
        self.obstacle_count = obstacle_count
        self.n = robot.model.nv
        self.task = pink.FrameTask(
            robot.tool_frame,
            position_cost=8.0,
            orientation_cost=2.0,
            gain=4.0 * dt,
            lm_damping=1e-4,
        )
        self.posture = pink.PostureTask(cost=0.04, gain=dt)
        self.posture.set_target(robot.q0)
        self.previous = np.zeros(self.n)
        self.vmax = np.empty(self.n)
        self.amax = np.empty(self.n)
        self.weights = np.empty(self.n)
        for name in robot.independent:
            joint = robot.model.joints[robot.model.getJointId(name)]
            motion = config.joint_motion.get(name, config.default_motion)
            self.vmax[joint.idx_v] = min(
                motion.speed_limit, robot.model.velocityLimit[joint.idx_v]
            )
            self.amax[joint.idx_v] = motion.acceleration_scale
            self.weights[joint.idx_v] = motion.weight
        if np.any(self.vmax <= 0) or not np.all(np.isfinite(self.vmax)):
            raise ValueError(
                "Every independent joint must have a positive finite velocity limit"
            )
        # Normalize motion penalties across metres and radians.
        self.regularizer = np.diag(self.weights / self.vmax**2)
        self.self_pairs, self.excluded_pairs = self._self_pairs()
        self.geometry_bounds = []
        for obj in robot.geometry.geometryObjects:
            obj.geometry.computeLocalAABB()
            box = obj.geometry.aabb_local
            center = (box.min_ + box.max_) * 0.5
            radius = np.linalg.norm(box.max_ - box.min_) * 0.5
            self.geometry_bounds.append((center, radius))
        self.max_rows = (
            len(self.self_pairs)
            + len(robot.geometry.geometryObjects) * obstacle_count
            + self.n
            + 1
        )
        self.solver = osqp.OSQP()
        p = sparse.triu(sparse.csc_matrix(np.ones((self.n, self.n))), format="csc")
        self.p_rows = p.indices.copy()
        self.p_cols = np.repeat(np.arange(self.n), np.diff(p.indptr))
        p.data[:] = np.eye(self.n)[self.p_rows, self.p_cols]
        a = sparse.csc_matrix(np.ones((self.max_rows, self.n)))
        self.solver.setup(
            P=p,
            q=np.zeros(self.n),
            A=a,
            l=np.full(self.max_rows, -np.inf),
            u=np.full(self.max_rows, np.inf),
            verbose=False,
            eps_abs=1e-5,
            eps_rel=1e-5,
            max_iter=config.max_iterations,
            warm_starting=True,
            polishing=False,
        )

    def _self_pairs(self):
        model = self.robot.model
        objects = self.robot.geometry.geometryObjects
        exclusions = {
            frozenset(pair)
            for pair in self.config.collision_policy.excluded_frame_pairs
        }
        for pair in exclusions:
            if not 1 <= len(pair) <= 2 or any(
                not model.existFrame(name) for name in pair
            ):
                raise ValueError(
                    f"Unknown or invalid excluded frame pair: {sorted(pair)}"
                )

        pairs, excluded = [], []
        for i, a in enumerate(objects):
            af = model.frames[a.parentFrame].name
            for j in range(i):
                b = objects[j]
                bf = model.frames[b.parentFrame].name
                if frozenset((af, bf)) in exclusions:
                    excluded.append(
                        (
                            a.name,
                            b.name,
                            "explicit frame-pair exclusion",
                        )
                    )
                else:
                    pairs.append((i, j))
        return pairs, excluded

    def reset(self, *, posture=None):
        """Reset warm start and smoothing history between separate executions."""
        q = (
            self.robot.q0
            if posture is None
            else self.robot.validate_configuration(posture)
        )
        self.posture.set_target(q)
        self.previous[:] = 0.0
        self.solver.warm_start(x=np.zeros(self.n), y=np.zeros(self.max_rows))

    def step(
        self, q, target, obstacles, *, point_tasks=(), joint_targets=None, avoid=True
    ):
        """Return velocity or an explicit rejection; never applies a command.

        joint_targets maps scalar independent joints to position targets. None
        requests zero velocity for a contact-held joint. It does not apply force.
        point_tasks adds simultaneous orientation-free tasks on other frames.
        Avoidance can be disabled explicitly for simulation negative controls.
        """
        if len(obstacles) != self.obstacle_count:
            raise ValueError(
                "Obstacle layout changed; construct a new solver explicitly"
            )
        q = self.robot.validate_configuration(q)
        point_tasks = tuple(point_tasks)
        frames = [task.frame for task in point_tasks if isinstance(task, PointTarget)]
        if len(frames) != len(point_tasks):
            raise TypeError("point_tasks must contain PointTarget values")
        if len(frames) != len(set(frames)) or self.robot.tool_frame in frames:
            raise ValueError("Point tasks must use distinct secondary frames")
        if not isinstance(target, AxialGraspTarget):
            if not valid_pose(target):
                raise ValueError(
                    "target must be a finite rigid transform or AxialGraspTarget"
                )
        joint_targets = dict(joint_targets or {})
        for name, value in joint_targets.items():
            if name not in self.robot.independent:
                raise ValueError(f"Unknown independent joint target: {name}")
            joint = self.robot.model.joints[self.robot.model.getJointId(name)]
            if joint.nq != 1:
                raise ValueError(
                    f"Position targets require a scalar position joint: {name}"
                )
            if value is not None and not np.isfinite(value):
                raise ValueError(f"Non-finite joint target: {name}")
        names = [o.name for o in obstacles]
        if len(names) != len(set(names)) or "self" in names:
            raise ValueError("Obstacle names must be unique and must not be 'self'")
        for obstacle in obstacles:
            obstacle.validate()
            if any(
                not self.robot.model.existFrame(name)
                for name in obstacle.allowed_frames
            ):
                raise ValueError(f"Unknown allowed contact frame on {obstacle.name}")
        start = perf_counter()
        robot = self.robot
        robot.update(q)
        config = pink.Configuration(
            robot.model, robot.data, q, copy_data=False, forward_kinematics=False
        )
        axial_grasp = isinstance(target, AxialGraspTarget)
        if not axial_grasp:
            self.task.set_target(target)
        # Pink's QP variable is displacement. Divide its linear term by dt
        # to express the same objective in velocity, dropping the common dt^2.
        tasks = [self.posture] if axial_grasp else [self.task, self.posture]
        problem = pink.build_ik(config, tasks, self.dt, limits=[])
        p = np.asarray(problem.P) + self.regularizer
        c = np.asarray(problem.q) / self.dt
        for task in point_tasks:
            task_p, task_c = task.objective(robot)
            p += task_p
            c += task_c
        if axial_grasp:
            tool_pose = robot.pose(robot.tool_frame)
            tool_jacobian = pin.getFrameJacobian(
                robot.model, robot.data, robot.tool, pin.LOCAL_WORLD_ALIGNED
            ).reshape(6, self.n)
            grasp_error, grasp_jacobian = target.linearize(tool_pose, tool_jacobian)
            # Three grasp-point coordinates and two effective axis directions.
            # Spin about the handle has zero task cost; no orientation is sampled.
            cost = np.array([8.0, 8.0, 8.0, 1.0, 1.0, 1.0])
            weighted_jacobian = cost[:, None] * grasp_jacobian
            desired_error_rate = (
                4.0 * grasp_error - np.r_[np.zeros(3), target.axis_rate]
            )
            p += weighted_jacobian.T @ weighted_jacobian
            c += weighted_jacobian.T @ (cost * desired_error_rate)
        # Acceleration is a preference in a velocity controller. Making it a
        # hard bound can conflict with a moving-obstacle constraint when the
        # physical joint reaches a stop or contact changes its measured speed.
        # Collision clearance, velocity and position limits remain hard.
        smooth = 0.01 / (self.amax**2 * self.dt)
        p += np.diag(smooth)
        c -= smooth * self.previous
        a = np.zeros((self.max_rows, self.n))
        lower = np.full(self.max_rows, -np.inf)
        upper = np.full(self.max_rows, np.inf)
        row = 0
        minimum = np.inf
        closest = None
        distances = {"self": np.inf}
        jacobians = {}

        def point_jac(frame, point):
            if frame not in jacobians:
                jacobians[frame] = pin.getFrameJacobian(
                    robot.model, robot.data, frame, pin.LOCAL_WORLD_ALIGNED
                ).reshape(6, self.n)
            jac = jacobians[frame]
            return (
                jac[:3] - pin.skew(point - robot.data.oMf[frame].translation) @ jac[3:]
            )

        def add_pair(i, shape, pose, name, other_i=None, obstacle=None):
            nonlocal row, minimum, closest
            obj = robot.geometry.geometryObjects[i]
            first_pose = robot.geom_data.oMg[i]
            d, p1, p2 = distance(obj.geometry, first_pose, shape, pose)
            group = "self" if other_i is not None else name
            distances[group] = min(distances.get(group, np.inf), d)
            if d < minimum:
                minimum, closest = d, (obj.name, name)
            if avoid and d < self.config.activation_distance:
                if abs(d) < 1e-9:
                    raise ValueError(
                        f"Undefined collision normal for {obj.name}/{name}"
                    )
                normal = (p1 - p2) / d
                normal /= np.linalg.norm(normal)
                derivative = normal @ point_jac(obj.parentFrame, p1)
                motion = 0.0
                if other_i is not None:
                    other = robot.geometry.geometryObjects[other_i]
                    derivative -= normal @ point_jac(other.parentFrame, p2)
                if obstacle is not None:
                    motion = normal @ obstacle.velocity_at(p2)
                a[row] = derivative
                lower[row] = motion - self.config.distance_gain * (
                    d - self.safe_distance
                )
                row += 1

        kine_done = perf_counter()
        centers = [
            pose.act(center)
            for pose, (center, _) in zip(
                robot.geom_data.oMg, self.geometry_bounds, strict=True
            )
        ]
        for i, j in self.self_pairs:
            # A bounding-sphere rejection is conservative for the convex hull.
            if (
                np.linalg.norm(centers[i] - centers[j])
                - self.geometry_bounds[i][1]
                - self.geometry_bounds[j][1]
                > self.config.activation_distance + 0.02
            ):
                continue
            other = robot.geometry.geometryObjects[j]
            add_pair(i, other.geometry, robot.geom_data.oMg[j], other.name, other_i=j)
        for obstacle in obstacles:
            for i, obj in enumerate(robot.geometry.geometryObjects):
                if robot.model.frames[obj.parentFrame].name in obstacle.allowed_frames:
                    continue
                add_pair(
                    i, obstacle.shape, obstacle.pose, obstacle.name, obstacle=obstacle
                )
        collisions_done = perf_counter()
        if axial_grasp:
            a[row], lower[row] = target.cone_constraint(tool_pose, tool_jacobian)
            row += 1
        active_rows = row
        lo = -self.vmax.copy()
        hi = self.vmax.copy()
        for name in robot.independent:
            joint = robot.model.joints[robot.model.getJointId(name)]
            v = joint.idx_v
            if joint.nq == 1:
                # One-step bounds plus a gradual approach to the joint limit.
                qi = joint.idx_q
                limit_gain = min(4.0, 1.0 / self.dt)
                lo[v] = max(
                    lo[v], limit_gain * (robot.model.lowerPositionLimit[qi] - q[qi])
                )
                hi[v] = min(
                    hi[v], limit_gain * (robot.model.upperPositionLimit[qi] - q[qi])
                )
            if name in joint_targets and lo[v] <= hi[v]:
                requested = joint_targets[name]
                # A grasped finger is held by contact, not a free closing axis.
                desired = (
                    0.0
                    if requested is None
                    else np.clip(4.0 * (requested - q[joint.idx_q]), lo[v], hi[v])
                )
                lo[v], hi[v] = max(lo[v], desired), min(hi[v], desired)
        a[-self.n :] = np.eye(self.n)
        lower[-self.n :], upper[-self.n :] = lo, hi
        assembled = perf_counter()
        self.last_problem = {
            "P": p,
            "c": c,
            "A": a,
            "lower": lower,
            "upper": upper,
            "previous": self.previous.copy(),
        }
        if np.any(lo > hi):
            return StepResult(
                None,
                "infeasible_joint_bounds",
                minimum,
                closest,
                active_rows,
                float(np.max(lo - hi)),
                {},
                0,
                distances,
            )
        self.solver.update(
            Px=p[self.p_rows, self.p_cols], q=c, Ax=a.ravel(order="F"), l=lower, u=upper
        )
        result = self.solver.solve(raise_error=False)
        ended = perf_counter()
        timing = {
            "kinematics_task": (kine_done - start) * 1000,
            "collision": (collisions_done - kine_done) * 1000,
            "assembly": (assembled - collisions_done) * 1000,
            "qp": (ended - assembled) * 1000,
            "total": (ended - start) * 1000,
        }
        if (
            result.info.status_val != 1
            or result.x is None
            or not np.all(np.isfinite(result.x))
        ):
            return StepResult(
                None,
                result.info.status,
                minimum,
                closest,
                active_rows,
                np.inf,
                timing,
                result.info.iter,
                distances,
            )
        ax = a @ result.x
        violation = max(0.0, float(np.max(lower - ax)), float(np.max(ax - upper)))
        if violation > 1e-4:
            return StepResult(
                None,
                "constraint_residual",
                minimum,
                closest,
                active_rows,
                violation,
                timing,
                result.info.iter,
                distances,
            )
        self.previous = result.x.copy()
        return StepResult(
            result.x.copy(),
            result.info.status,
            minimum,
            closest,
            active_rows,
            violation,
            timing,
            result.info.iter,
            distances,
        )
