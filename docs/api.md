# API and integration

## Fixed multi-EE model

`RobotModel(urdf, tool_frames=(...))` registers all end-effectors without selecting
a primary hand. An optional `tool_frame` supplies the default for existing
positional target calls. The full URDF coordinate space and collision geometry
remain loaded. Use `WholeBodyQP(..., fixed_workspace=True, obstacle_capacity=N)`
to retain the same native OSQP workspace across target and constraint changes.

`step(q, obstacles=..., frame_targets={frame: SE3_or_AxialGraspTarget})` supplies
simultaneous targets. The mapping can select one or several admitted frames.
`point_tasks` can target other admitted frames with free orientation. Repeated
targets for the same frame are rejected; an omitted EE has no Cartesian target.

`set_held_positions({joint: position})` replaces captured motion holds. Values are
validated before mutation and remain latched across steps and resets; `{}`
releases them. The constraint uses `(held - measured) / dt`, with shortest-angle
differences for continuous joints. An incompatible velocity/position or collision
constraint returns failure rather than relaxing the hold. `joint_targets` cannot
override a hold. These updates and `configure_motion` must be serialized with
`step`. Velocity is hard bounded; acceleration smoothing remains a preference.

[中文](api.zh-CN.md)

## Responsibilities and lifecycle

`RobotModel` owns a Pinocchio model/data pair, scalar joint name mapping, mimic
relations and Coal collision geometry. Supply a URDF, tool frame, optional initial
joint-position mapping and mesh package directories. Unspecified initial joints
start at zero. `configuration(measured_positions)` requires every independent
joint and constructs Pinocchio's `nq` representation; `positions(q)` also resolves
mimic followers. Distances use metres, joint angles radians, rates per second.
All poses and obstacle twists are in one common world frame. Only fixed-root
URDFs with independent scalar or continuous joints are supported. An explicit
URDF chain of x/y/yaw joints can represent a mobile base; a free-flyer or URDF
planar joint is rejected.

Mimic followers contribute to poses and Jacobians. QP position/velocity bounds
operate on independent reduced coordinates; follower limit inequalities are not
added separately. The URDF's leader ranges must therefore encode the allowable
coupled mechanism range. Continuous-joint `positions(q)` returns wrapped angles.

`WholeBodyQP(robot, obstacle_count, config=SolverConfig(...))` creates persistent
OSQP sparsity and warm-start state. Reuse it through one execution. Each `step`
uses the latest measured `q`, current target and current obstacles. Obstacles
may move or change geometry, but their count must remain fixed; changing count
requires a new solver. Call `reset(posture=...)` to start a distinct execution.
Each robot/solver instance owns mutable data and must not be called concurrently.

On success `StepResult.velocity` has length `model.nv`. Status must be solved,
values finite and the largest violation of assembled inequalities <= 1e-4.
Failure returns `velocity=None`; invalid configuration/input raises an error.
`last_problem` exposes the most recently assembled matrices for diagnostics.
The result includes timings, closest pair, active inequality count, per-obstacle
minimums and a self-collision minimum. Far self pairs are conservatively culled;
therefore reported self distances are minimums of queried pairs, not necessarily
the global minimum when all pairs are outside the activation zone. Empty or
fully exempt groups may have infinite clearance.

The caller owns state timestamps, contact acquisition, obstacle tracking,
position-command integration, servo tracking and response to a rejected QP.
Do not apply an old velocity after rejection. A zero robot velocity does not
guarantee safety against a moving door. The G2 runner demonstrates persistent
command integration under gravity; using `measured_q + qdot*dt` as an uncorrected
position target can stall under load. No control command is applied by the core.

## Configuration

`SolverConfig`: `dt=0.01`, `safe_distance=0.015`,
`activation_distance=0.10`, `distance_gain=4.0`, a default `JointMotion`, named
joint overrides and a `CollisionPolicy`. Positive finite values are required;
activation exceeds clearance, and `dt * distance_gain <= 1`. These checks do
not establish physical continuous-time safety.

`JointMotion(speed_limit=0.7, weight=0.02, acceleration_scale=2.0)` sets a velocity
cap, SI movement cost and acceleration-smoothing scale. The effective
velocity cap is the minimum of this value and the URDF limit. Higher base weights
discourage base motion without removing coordinates. Acceleration smoothing is
a cost, not a hard bound. Joint-limit approach uses `min(4, 1/dt)` as its gain.

Movement preferences use `diag(weight)` in the QP regularizer and do not change
when speed limits change. This replaces the earlier `weight / speed_limit**2`
normalization; previously tuned numerical weights require revalidation.
`configure_motion(joint_motion=..., tool_frame=...)` updates these settings on
the same solver between executions and resets velocity/warm-start history.
Unspecified joints use `SolverConfig.default_motion`. Invalid arguments leave
the previous configuration intact.

Construct with `fixed_workspace=True` and an explicit `obstacle_capacity` to
allocate the maximum admitted constraint rows once. Updates within that capacity
reuse the OSQP instance, including changes in active collision rows. Exceeding
capacity is rejected. The default retains the existing compact capacity buckets.

`CollisionPolicy(excluded_frame_pairs=(("frame_a", "frame_b"), ...))` explicitly
excludes robot geometry pairs. The core starts with **no exclusions**. Same-frame
pairs may be excluded explicitly. The G2 preset implements and reports its
specific adjacent-joint/internal-gripper exclusions; do not reuse that heuristic
unreviewed on a different robot. Changing policy requires constructing a new
solver. Geometry topology and robot model must also remain fixed.

`Obstacle(name, shape, pose, linear_velocity, angular_velocity, allowed_frames)`
uses a Coal shape and a Pinocchio SE3. Velocities are expressed in world axes at
**that shape pose's origin**, not the object's COM unless they coincide:
`velocity_at(p) = linear_velocity + angular_velocity × (p - pose.translation)`.
Names must be unique and cannot be `self`. The allowed-frame set exempts those
robot links from **that obstacle alone**; allowing pads against the handle does
not exempt them against the panel or brackets. Unknown frame names are rejected.
Each convex hull encloses one robot link; the gripper is not one closed hull.

## Analytic hinge target and free axial grasp

```python
from fastsim_wholebody_qp import RevolutePath, AxialGraspTarget

path = RevolutePath(hinge_origin, unit_hinge_axis, initial_tool_pose)
target_pose = path.pose(angle)
world_twist_at_tool_origin = path.twist(angle, angular_rate)

# point and axis are world values; tool_point and tool_axis are tool-local.
grasp = AxialGraspTarget(
    point=handle_center,
    axis=unit_handle_axis,
    tool_point=local_grasp_point,
    tool_axis=local_unit_handle_axis,
    max_tilt=0.2617993878,
)
result = solver.step(q, grasp, obstacles)
```

For a full SE3 target, Pink assembles pose and posture costs. The axial target
uses a three-coordinate contact-point objective, two effective axis-alignment
directions and a hard tilt-cone inequality. Spin about the handle is task-free,
but posture, motion and collision terms still affect its allocation. The axis
is directed, so a reversed axis is not an equivalent target. `axis_rate` is the
world time derivative of the unit handle axis; its default is zero. The optional
field does not supply a moving contact-point feedforward. The G2 scene uses a
small angular lookahead from measured door angle to drive opening.

`joint_targets={"finger_leader": position_or_None}` adds a joint velocity equality
to close toward a position or hold zero velocity after physical contact. It
supports scalar position joints only; it is not a contact-force model. The G2
adapter holds the other gripper and manages the right gripper's stages.

## Adapters and extensions

An external Lula/cuRobo/FastSim-style adapter should map authoritative measured
state into this API and retain execution ownership. No private simulator or
framework implementation is imported. The G2 example lives under
`fastsim_wholebody_qp.examples.g2_door`, imports Isaac only when explicitly run,
and uses its own packaged posture. Supporting another robot requires a reviewed
URDF, tool/contact frames, motion preferences and collision policy, followed by
model/physics alignment checks and scene tests.

For the G2-specific frame and gripper-bound inventory, run:

```bash
conda run -n isaac6 python -m fastsim_wholebody_qp.examples.g2_door.inspect_model \
  --asset-root "$G2_ASSET_ROOT"
```

## Secondary EE and measured-angle execution

`step(..., point_tasks=(PointTarget(frame, point, weight=2.0), ...))` adds
orientation-free tool-point objectives to the original single-hand QP. `point`
and optional `velocity` are world values; `local_point` is tool-local (default
zero). `gain` defaults to 4. Tasks must use distinct secondary frames. Motion,
posture and primary/secondary tasks are weighted costs, while collision and
joint inequalities cover every modeled body. No task-specific collision
exclusion or gate is added. Omitted/empty `point_tasks` reproduces single-hand
behavior. `max_iterations` configures a positive bounded OSQP iteration budget;
raising it does not relax acceptance residuals or accept inaccurate solutions.

`RevoluteMotion(start_angle, target_angle, tolerance=0.005, lookahead=0.015)`
requires unwrapped physical joint angles. `update(measured_angle, timestamp)`
rejects non-finite/repeated/backwards observations and returns an angular
lookahead target. `done` is latched from measured angle reaching/crossing the
goal in the requested direction. It is independent of optional secondary tasks.
The caller retains timeout, command execution, cancellation and physical contact
ownership. G2 logging reports secondary EE error separately from door completion.
