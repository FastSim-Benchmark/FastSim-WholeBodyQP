"""Whole-body velocity QP with moving-obstacle distance constraints.

Pinocchio/Pink build task derivatives, Coal provides convex distance witnesses,
and a persistent OSQP workspace solves one step. There is no simulator access.
"""

import json
import logging
from dataclasses import dataclass, field
from time import perf_counter

import numpy as np
import osqp
import pink
import pinocchio as pin
from scipy import sparse

from ._rejection import box_conflicts
from .collision_math import collision_math
from .config import SolverConfig
from .grasp import AxialGraspTarget
from .model import RobotModel, distance, valid_pose
from .tasks import PointTarget, PoseTarget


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
        obstacle_capacity: int | None = None,
        fixed_workspace: bool = False,
    ):
        config = config or SolverConfig()
        if type(fixed_workspace) is not bool:
            raise TypeError("fixed_workspace must be a bool")
        if (
            not isinstance(obstacle_count, int)
            or isinstance(obstacle_count, bool)
            or obstacle_count < 0
        ):
            raise ValueError("obstacle_count must be a nonnegative integer")
        if obstacle_capacity is not None and (
            type(obstacle_capacity) is not int or obstacle_capacity < obstacle_count
        ):
            raise ValueError(
                "obstacle_capacity must be an integer at least obstacle_count"
            )
        self.obstacle_capacity = obstacle_capacity
        self.fixed_workspace = fixed_workspace
        unknown = set(config.joint_motion) - set(robot.independent)
        if unknown:
            raise ValueError(f"Unknown joint preferences: {sorted(unknown)}")
        self.robot, self.config = robot, config
        self.dt, self.safe_distance = config.dt, config.safe_distance
        dt = self.dt
        self.obstacle_count = obstacle_count
        self.n = robot.model.nv
        self.frame_tasks = {
            frame: pink.FrameTask(
                frame,
                position_cost=8.0,
                orientation_cost=4.0,
                gain=4.0 * dt,
                lm_damping=1e-4,
            )
            for frame in robot.tool_frames
        }
        self.task = self.frame_tasks.get(robot.tool_frame)
        self.held_positions = {}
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
        # Preferences penalize SI joint motion independently of speed modes.
        self.regularizer = np.diag(self.weights)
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
            + len(robot.geometry.geometryObjects)
            * (obstacle_count if obstacle_capacity is None else obstacle_capacity)
            + self.n
            + len(robot.tool_frames)
        )
        self.row_capacity = (
            self.max_rows if fixed_workspace else min(self.max_rows, self.n + 16)
        )
        self._low_usage_steps = 0
        self._row_keys = ()
        self._create_workspace(self.row_capacity)
        self._closed = False
        self.geometry_math = collision_math(
            config.geometry_backend, config.geometry_device
        )
        self._obstacle_bounds = {}

    def _create_workspace(self, capacity):
        """Rebuild a capacity bucket, retaining accepted primal history."""
        solver = osqp.OSQP()
        p = sparse.triu(sparse.csc_matrix(np.ones((self.n, self.n))), format="csc")
        self.p_rows = p.indices.copy()
        self.p_cols = np.repeat(np.arange(self.n), np.diff(p.indptr))
        p.data[:] = np.eye(self.n)[self.p_rows, self.p_cols]
        a = sparse.csc_matrix(np.ones((capacity, self.n)))
        solver.setup(
            P=p,
            q=np.zeros(self.n),
            A=a,
            l=np.full(capacity, -np.inf),
            u=np.full(capacity, np.inf),
            verbose=False,
            eps_abs=1e-5,
            eps_rel=1e-5,
            max_iter=self.config.max_iterations,
            warm_starting=True,
            polishing=False,
        )
        solver.warm_start(x=self.previous, y=np.zeros(capacity))
        self.solver = solver
        self.row_capacity = capacity
        self._row_keys = ()

    def _ensure_row_capacity(self, required):
        if required > self.max_rows:
            raise RuntimeError("Active constraints exceed the admitted geometry layout")
        if self.fixed_workspace:
            return
        capacity = self.row_capacity
        if required > capacity:
            capacity = min(self.max_rows, max(required, 2 * capacity))
            self._low_usage_steps = 0
        elif required <= capacity // 4 and capacity > self.n + 16:
            self._low_usage_steps += 1
            if self._low_usage_steps >= 64:
                capacity = max(self.n + 16, 2 * required)
                self._low_usage_steps = 0
        else:
            self._low_usage_steps = 0
        if capacity != self.row_capacity:
            self._create_workspace(capacity)

    def configure_motion(self, *, joint_motion, tool_frame=None):
        """Apply preferences and speed bounds between executions without rebuilding OSQP.

        Unspecified coordinates use the constructor's default motion settings.
        Preferences penalize squared SI joint velocities and are independent of
        the speed bounds. The robot topology and collision capacity stay fixed.
        """
        if self._closed:
            raise RuntimeError("wholebody solver is closed")
        unknown = set(joint_motion) - set(self.robot.independent)
        if unknown:
            raise ValueError(f"Unknown joint preferences: {sorted(unknown)}")
        frame = self.robot.tool_frame if tool_frame is None else tool_frame
        if frame is not None and frame not in self.frame_tasks:
            raise ValueError(f"Unknown tool frame: {frame}")
        velocity, acceleration, weights = (np.empty(self.n) for _ in range(3))
        from .config import JointMotion

        for name in self.robot.independent:
            motion = joint_motion.get(name, self.config.default_motion)
            if not isinstance(motion, JointMotion):
                raise TypeError("joint_motion values must be JointMotion")
            joint = self.robot.model.joints[self.robot.model.getJointId(name)]
            velocity[joint.idx_v] = min(
                motion.speed_limit, self.robot.model.velocityLimit[joint.idx_v]
            )
            acceleration[joint.idx_v] = motion.acceleration_scale
            weights[joint.idx_v] = motion.weight
        if not np.all(np.isfinite(velocity)) or np.any(velocity <= 0):
            raise ValueError("motion speed limits must be finite and positive")
        self.vmax[:], self.amax[:], self.weights[:] = velocity, acceleration, weights
        self.regularizer[:] = np.diag(weights)
        self.robot.tool_frame = frame
        self.robot.tool = None if frame is None else self.robot.model.getFrameId(frame)
        self.task = self.frame_tasks.get(frame)
        self.previous[:] = 0
        self.solver.warm_start(x=np.zeros(self.n), y=np.zeros(self.row_capacity))

    def set_held_positions(self, positions):
        """Replace captured position holds without changing the model or OSQP.

        The caller captures positions once per motion. Empty input releases all
        holds. Unlike joint_targets, these are exact next-step position bounds.
        """
        if self._closed:
            raise RuntimeError("wholebody solver is closed")
        positions = dict(positions)
        for name, value in positions.items():
            if name not in self.robot.independent:
                raise ValueError(f"Unknown held joint: {name}")
            joint = self.robot.model.joints[self.robot.model.getJointId(name)]
            if (
                isinstance(value, bool)
                or not np.isfinite(value)
                or (
                    joint.nq == 1
                    and not self.robot.model.lowerPositionLimit[joint.idx_q]
                    <= value
                    <= self.robot.model.upperPositionLimit[joint.idx_q]
                )
            ):
                raise ValueError(f"Invalid held position: {name}")
        self.held_positions = positions
        self.previous[:] = 0
        self.solver.warm_start(x=np.zeros(self.n), y=np.zeros(self.row_capacity))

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

    def close(self):
        """Release optional GPU resources when the owning backend closes."""
        self.geometry_math.close()
        self._obstacle_bounds.clear()
        self._closed = True

    def reset(self, *, posture=None):
        """Reset warm start and smoothing history between separate executions."""
        if self._closed:
            raise RuntimeError("wholebody solver is closed")
        q = (
            self.robot.q0
            if posture is None
            else self.robot.validate_configuration(posture)
        )
        self.posture.set_target(q)
        self.previous[:] = 0.0
        self._low_usage_steps = 0
        self.solver.warm_start(x=np.zeros(self.n), y=np.zeros(self.row_capacity))

    def step(
        self,
        q,
        target=None,
        obstacles=(),
        *,
        point_tasks=(),
        joint_targets=None,
        frame_targets=None,
        avoid=True,
    ):
        """Return velocity or an explicit rejection; never applies a command.

        joint_targets maps scalar independent joints to position targets. None
        requests zero velocity for a contact-held joint. It does not apply force.
        point_tasks adds simultaneous orientation-free tasks on other frames.
        frame_targets maps admitted frames to simultaneous SE3, PoseTarget or
        AxialGraspTarget goals. Omitted frames are free; no default tool is
        needed for this form. Feedforward remains a soft tracking objective.
        Avoidance can be disabled explicitly for simulation negative controls.
        """
        if self._closed:
            raise RuntimeError("wholebody solver is closed")
        if self.obstacle_capacity is not None:
            if len(obstacles) > self.obstacle_capacity:
                raise ValueError("Obstacle count exceeds the prepared capacity")
        elif len(obstacles) != self.obstacle_count:
            raise ValueError(
                "Obstacle layout changed; construct a new solver explicitly"
            )
        q = self.robot.validate_configuration(q)
        targets = dict(frame_targets or {})
        if target is not None:
            if self.robot.tool_frame is None:
                raise ValueError("a positional target requires a default tool_frame")
            if self.robot.tool_frame in targets:
                raise ValueError("duplicate default frame target")
            targets[self.robot.tool_frame] = target
        if set(targets) - set(self.frame_tasks):
            raise ValueError("frame_targets contains an unregistered tool frame")
        for value in targets.values():
            if isinstance(value, PoseTarget):
                if (
                    not valid_pose(value.pose)
                    or np.shape(value.twist) != (6,)
                    or not np.all(np.isfinite(value.twist))
                ):
                    raise ValueError(
                        "PoseTarget requires a finite rigid transform and 6-vector twist"
                    )
            elif isinstance(value, AxialGraspTarget):
                if np.shape(value.point_velocity) != (3,) or not np.all(
                    np.isfinite(value.point_velocity)
                ):
                    raise ValueError(
                        "AxialGraspTarget point_velocity must be a finite 3-vector"
                    )
            elif not valid_pose(value):
                raise ValueError(
                    "target must be a finite rigid transform, PoseTarget or AxialGraspTarget"
                )
        point_tasks = tuple(point_tasks)
        frames = [task.frame for task in point_tasks if isinstance(task, PointTarget)]
        if len(frames) != len(point_tasks):
            raise TypeError("point_tasks must contain PointTarget values")
        if len(frames) != len(set(frames)) or set(frames) & set(targets):
            raise ValueError("Point tasks must use distinct secondary frames")
        if set(frames) - set(self.frame_tasks):
            raise ValueError("point_tasks contains an unregistered tool frame")
        joint_targets = dict(joint_targets or {})
        if set(joint_targets) & set(self.held_positions):
            raise ValueError("joint_targets cannot override captured position holds")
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
        axial_targets = {
            frame: value
            for frame, value in targets.items()
            if isinstance(value, AxialGraspTarget)
        }
        tasks = [self.posture]
        for frame, value in targets.items():
            if frame not in axial_targets:
                task = self.frame_tasks[frame]
                task.set_target(value.pose if isinstance(value, PoseTarget) else value)
                tasks.append(task)
        # Pink's QP variable is displacement. Divide its linear term by dt
        # to express the same objective in velocity, dropping the common dt^2.
        problem = pink.build_ik(config, tasks, self.dt, limits=[])
        p = np.asarray(problem.P) + self.regularizer
        c = np.asarray(problem.q) / self.dt
        for frame, value in targets.items():
            if isinstance(value, PoseTarget) and np.any(value.twist):
                task = self.frame_tasks[frame]
                # Pink's Jacobian differentiates local log(current^-1*target).
                # Keep its original feedback, Hessian and LM damping, adding
                # only the moving target's contribution to that error rate.
                jacobian = task.compute_jacobian(config)
                error_rate = value._error_rate(robot.pose(frame))
                c += jacobian.T @ (np.asarray(task.cost) ** 2 * error_rate)
        for task in point_tasks:
            task_p, task_c = task.objective(robot)
            p += task_p
            c += task_c
        axial_rows = []
        for frame, axial_target in axial_targets.items():
            tool_pose = robot.pose(frame)
            tool_jacobian = pin.getFrameJacobian(
                robot.model,
                robot.data,
                robot.model.getFrameId(frame),
                pin.LOCAL_WORLD_ALIGNED,
            ).reshape(6, self.n)
            grasp_error, grasp_jacobian = axial_target.linearize(
                tool_pose, tool_jacobian
            )
            # Three grasp-point coordinates and two effective axis directions.
            # Spin about the handle has zero task cost; no orientation is sampled.
            cost = np.array([8.0, 8.0, 8.0, 1.0, 1.0, 1.0])
            weighted_jacobian = cost[:, None] * grasp_jacobian
            desired_error_rate = (
                4.0 * grasp_error - np.r_[np.zeros(3), axial_target.axis_rate]
            )
            if np.any(axial_target.point_velocity):
                desired_error_rate[:3] -= axial_target.point_velocity
            p += weighted_jacobian.T @ weighted_jacobian
            c += weighted_jacobian.T @ (cost * desired_error_rate)
            axial_rows.append(
                (frame, *axial_target.cone_constraint(tool_pose, tool_jacobian))
            )
        # Acceleration is a preference in a velocity controller. Making it a
        # hard bound can conflict with a moving-obstacle constraint when the
        # physical joint reaches a stop or contact changes its measured speed.
        # Collision clearance, velocity and position limits remain hard.
        smooth = 0.01 / (self.amax**2 * self.dt)
        p += np.diag(smooth)
        c -= smooth * self.previous
        rows, bounds, row_keys = [], [], []
        collision_details = {}
        minimum = np.inf
        closest = None
        distances = {"self": np.inf}
        frame_pairs, offsets, normals = [], [], []
        objects = robot.geometry.geometryObjects
        frames = sorted({obj.parentFrame for obj in objects})
        frame_indices = {frame: i for i, frame in enumerate(frames)}
        # The final zero Jacobian is the external obstacle endpoint.
        jacobians = np.zeros((len(frames) + 1, 6, self.n))
        for frame, i in frame_indices.items():
            jacobians[i] = pin.getFrameJacobian(
                robot.model, robot.data, frame, pin.LOCAL_WORLD_ALIGNED
            ).reshape(6, self.n)

        def add_pair(i, shape, pose, name, other_i=None, obstacle=None):
            nonlocal minimum, closest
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
                normal_length = np.linalg.norm(normal)
                if not np.isfinite(normal_length) or normal_length < 1e-12:
                    raise ValueError(
                        f"Undefined collision normal for {obj.name}/{name}"
                    )
                normal /= normal_length
                first = frame_indices[obj.parentFrame]
                second = len(frames)
                offset1 = p1 - robot.data.oMf[obj.parentFrame].translation
                offset2 = np.zeros(3)
                motion = 0.0
                if other_i is not None:
                    other = robot.geometry.geometryObjects[other_i]
                    second = frame_indices[other.parentFrame]
                    offset2 = p2 - robot.data.oMf[other.parentFrame].translation
                if obstacle is not None:
                    motion = normal @ obstacle.velocity_at(p2)
                frame_pairs.append((first, second))
                offsets.append(np.r_[offset1, offset2])
                normals.append(normal)
                bounds.append(
                    motion - self.config.distance_gain * (d - self.safe_distance)
                )
                collision_details[len(row_keys)] = {
                    "distance_m": float(d),
                    "safe_distance_m": float(self.safe_distance),
                    "obstacle_normal_velocity_m_s": float(motion),
                    "clearance_correction_m_s": float(
                        -self.config.distance_gain * (d - self.safe_distance)
                    ),
                }
                row_keys.append(
                    ("self", i, other_i) if other_i is not None else ("world", i, name)
                )

        kine_done = perf_counter()
        spheres = [
            np.r_[pose.act(center), radius]
            for pose, (center, radius) in zip(
                robot.geom_data.oMg, self.geometry_bounds, strict=True
            )
        ]
        # Shape objects are immutable over their admitted lifetime. Keep only
        # the current layout so replacement captures cannot leak cached bounds.
        live_bounds = {}
        for obstacle in obstacles:
            key = id(obstacle.shape)
            cached = live_bounds.get(key, self._obstacle_bounds.get(key))
            if cached is None:
                obstacle.shape.computeLocalAABB()
                box = obstacle.shape.aabb_local
                low, high = np.asarray(box.min_), np.asarray(box.max_)
                if (
                    np.all(np.isfinite(low))
                    and np.all(np.isfinite(high))
                    and np.max(np.abs(np.r_[low, high])) < 1e100
                ):
                    center = (low + high) * 0.5
                    radius = np.linalg.norm(high - low) * 0.5
                else:
                    center, radius = np.zeros(3), np.inf
                cached = (obstacle.shape, center, radius)
            live_bounds[key] = cached
            spheres.append(np.r_[obstacle.pose.act(cached[1]), cached[2]])
        self._obstacle_bounds = live_bounds
        pairs = list(self.self_pairs)
        environment = []
        for oi, obstacle in enumerate(obstacles):
            group = []
            for i, obj in enumerate(objects):
                if (
                    robot.model.frames[obj.parentFrame].name
                    not in obstacle.allowed_frames
                ):
                    group.append((len(pairs), i))
                    pairs.append((i, len(objects) + oi))
            environment.append(group)
        lower_bounds = self.geometry_math.lower_bounds(
            np.asarray(spheres, dtype=float).reshape(-1, 4),
            np.asarray(pairs, dtype=np.int32).reshape(-1, 2),
        )
        # Roundoff padding can only admit extra pairs, never discard a near pair.
        cutoff = self.config.activation_distance + 0.02
        for k, (i, j) in enumerate(self.self_pairs):
            if lower_bounds[k] > cutoff + 1e-9:
                continue
            other = objects[j]
            add_pair(i, other.geometry, robot.geom_data.oMg[j], other.name, other_i=j)
        for obstacle, group in zip(obstacles, environment, strict=True):
            # Branch-and-bound retains the exact nearest distance per obstacle,
            # as well as EVERY potentially active pair, not only the nearest.
            best = np.inf
            for k, i in sorted(group, key=lambda item: lower_bounds[item[0]]):
                if lower_bounds[k] > max(cutoff, best) + 1e-9:
                    continue
                add_pair(
                    i, obstacle.shape, obstacle.pose, obstacle.name, obstacle=obstacle
                )
                best = distances[obstacle.name]
        if frame_pairs:
            assembled_rows = self.geometry_math.rows(
                jacobians,
                np.asarray(frame_pairs, dtype=np.int32),
                np.asarray(offsets),
                np.asarray(normals),
            )
            if not np.all(np.isfinite(assembled_rows)):
                raise ValueError("Non-finite collision Jacobian rows")
            rows.extend(assembled_rows)
        collisions_done = perf_counter()
        for frame, derivative, bound in axial_rows:
            rows.append(derivative)
            bounds.append(bound)
            row_keys.append(("cone", frame))
        active_rows = len(rows)
        self._ensure_row_capacity(active_rows + self.n)
        a = np.zeros((self.row_capacity, self.n))
        lower = np.full(self.row_capacity, -np.inf)
        upper = np.full(self.row_capacity, np.inf)
        if active_rows:
            a[:active_rows] = rows
            lower[:active_rows] = bounds
        lo = -self.vmax.copy()
        hi = self.vmax.copy()
        for name in robot.independent:
            joint = robot.model.joints[robot.model.getJointId(name)]
            v = joint.idx_v
            if joint.nq == 1:
                # Keep the gradual approach inside the interval, but require
                # an outside capture to return within the next Euler step.
                qi = joint.idx_q
                limit_gain = min(4.0, 1.0 / self.dt)
                lower_delta = robot.model.lowerPositionLimit[qi] - q[qi]
                upper_delta = robot.model.upperPositionLimit[qi] - q[qi]
                lo[v] = max(lo[v], limit_gain * lower_delta, lower_delta / self.dt)
                hi[v] = min(hi[v], limit_gain * upper_delta, upper_delta / self.dt)
            if name in joint_targets and lo[v] <= hi[v]:
                requested = joint_targets[name]
                # A grasped finger is held by contact, not a free closing axis.
                desired = (
                    0.0
                    if requested is None
                    else np.clip(4.0 * (requested - q[joint.idx_q]), lo[v], hi[v])
                )
                lo[v], hi[v] = max(lo[v], desired), min(hi[v], desired)
            if name in self.held_positions:
                if joint.nq == 1:
                    error = self.held_positions[name] - q[joint.idx_q]
                else:
                    measured = np.arctan2(q[joint.idx_q + 1], q[joint.idx_q])
                    delta = self.held_positions[name] - measured
                    error = np.arctan2(np.sin(delta), np.cos(delta))
                desired = error / self.dt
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
        # A packed row may now refer to a different collision pair.
        keys = tuple(row_keys)
        if keys != self._row_keys:
            self.solver.warm_start(x=self.previous, y=np.zeros(self.row_capacity))
            self._row_keys = keys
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
            labels = []
            for key in row_keys:
                if key[0] == "world":
                    labels.append(
                        (key[0], robot.geometry.geometryObjects[key[1]].name, key[2])
                    )
                elif key[0] == "self":
                    labels.append(
                        (
                            key[0],
                            robot.geometry.geometryObjects[key[1]].name,
                            robot.geometry.geometryObjects[key[2]].name,
                        )
                    )
                else:
                    labels.append(key)
            diagnostics = box_conflicts(
                a[:active_rows], lower[:active_rows], lo, hi, labels
            )
            for conflict in diagnostics["largest_conflicts"]:
                conflict.update(collision_details.get(conflict["row"], {}))
            logging.getLogger(__name__).warning(
                "QP_REJECTION %s",
                json.dumps(
                    {
                        "status": result.info.status,
                        "iterations": result.info.iter,
                        **diagnostics,
                    }
                ),
            )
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
