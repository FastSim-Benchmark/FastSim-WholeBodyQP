# Collision constraints and their limits

[中文](safety.zh-CN.md)

For signed separation `d`, a witness normal `n` pointing from the obstacle to
the robot, robot point Jacobian `J` and obstacle witness velocity `v_o`, an
active pair adds `nᵀ J qdot >= nᵀ v_o - gain * (d - safe_distance)`.
Self-collision pairs use the difference of both point Jacobians. The solver
rejects undefined contact normals, infeasibility, unsuccessful OSQP status,
nonfinite solutions and excessive assembled-constraint residuals. A contact
permission applies only to the named robot link and obstacle instance.

For a scalar joint with model interval `[lower, upper]`, the velocity bounds
intersect the speed limit, the existing gradual limit approach with gain
`min(4, 1/dt)`, and the one-step Euler interval
`(lower - q)/dt <= qdot <= (upper - q)/dt`. Inside the model interval this
preserves the existing gradual approach exactly. An observation already outside
requires recovery into the interval in that modeled step, rather than only an
asymptotic approach. If speed, held-position or collision constraints prevent
that recovery, the solver returns failure; it does not clip the measurement or
the solved velocity. Continuous joints keep their existing semantics. The
unchanged assembled-constraint residual tolerance still applies. These modeled
endpoint inequalities do not guarantee physical tracking, intersample bounds,
or that an outside physical observation is safe to execute from; the caller
retains admission and execution responsibility.

In an ideal continuous system, if `h=d-safe_distance` is differentiable, starts
nonnegative, and `h_dot >= -gain*h` remains feasible and exactly enforced for all
time, then `h(t) >= exp(-gain*t)*h(0)`. This conditional invariance argument does
not automatically apply to a sampled QP and a position-controlled physical robot.

The implementation has no formal bound on intersample movement, state latency,
geometry error, servo error, obstacle acceleration or stopping distance. Nearest
features can switch and distance may not be differentiable. Mesh convexification
and explicitly excluded self pairs limit the modeled geometry. Positive margins,
small update intervals and rejected infeasible steps help the tested execution,
but do not remove these assumptions. Initial separation below the configured
margin is a recovery request, not an initially invariant safe set.

The G2 door/contact sensors measure the complete door body against each robot
link; permitted pad forces are therefore not independently attributed to the
handle versus panel by those sensors. The controller keeps panel/bracket pairs
active, and the offline audit checks every separate part against arm and gripper
visual meshes at recorded states. That audit reports triangle surface
intersections and distances, not a proof about all swept volumes or all solid
containment cases. Physics force samples are also finite and have a threshold.

A stronger execution guarantee requires conservative geometry/error bounds,
sampled-data robust constraints and an achievable safe stopping policy, including
the moving door and actuator dynamics. Those capabilities are not implemented
in version 0.1.0. Neither the QP nor the mesh audit certifies hardware safety.
