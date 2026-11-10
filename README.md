# FastSim WholeBodyQP

The current local pose-tracking experiment raises the frame orientation cost
from 2 to 4, retaining position cost 8 and all hard constraints. This changes
the translation/rotation tradeoff for every frame pose target, including moving
pose targets; it does not affect axial-grasp or point-only objectives. It needs
new physical qualification and does not inherit prior door success rates.

Rejected OSQP steps emit a `QP_REJECTION` warning with iteration count and up to
eight individual constraints whose required lower bound exceeds the maximum
attainable within the current joint velocity bounds. Collision rows identify
their geometry pair, measured distance, safe distance, and the obstacle normal
velocity and clearance-correction contributions to the lower bound.
No individual conflicts does not prove feasibility: rows
can conflict jointly. These diagnostics do not relax bounds or accept rejected
solutions; the closest geometry pair alone does not identify the cause.

[中文](README.zh-CN.md) · [API and integration](docs/api.md) · [Safety limits](docs/safety.md) · [G2 validation](docs/validation.md)

A standalone CPU whole-body velocity QP built with Pinocchio, Coal, Pink and
OSQP. It tracks a tool pose or a grasp point with free rotation around a handle,
while constraining modeled self collision, moving obstacles, joint positions
and joint velocities. `RevolutePath` generates an analytic arc around any known
hinge axis. One QP is solved per state update; there is no MPC horizon.

The repository owns the solver and a complete G2 physical door example. The
library has no FastSim, UniRoboSim, Isaac, cuRobo or Lula runtime dependency.
Mission's optional `wholebody_qp` adapter lives in FastSim-Plugins. It registers
beside cuRobo and Lula without adding a framework dependency to this library.

## Install and test

The validated target is Linux x86-64, Python 3.12 in Conda `isaac6`. CPU wheels
provide Pinocchio/Coal and their native dependencies. Other Python/platform
combinations have not been validated. Use an existing `isaac6` environment:

```bash
conda run -n isaac6 python -m pip install --no-build-isolation -c constraints-tested.txt -e '.[dev,recording]'
conda run -n isaac6 python -m pytest -q
conda run -n isaac6 python -m ruff check .
conda run -n isaac6 python -m ruff format --check .
conda run -n isaac6 python -m build --no-isolation
```

Default tests use original synthetic URDFs and need neither a GPU nor private
assets. G2 model tests are explicitly skipped unless `G2_ASSET_ROOT` is set.
Isaac Lab / Isaac Sim are installed separately; the core installation does not
download a simulator. See [environment and evidence](docs/validation.md).


### Optional CUDA geometry math

Install the `gpu` extra (Warp 1.13) and set
`SolverConfig(geometry_backend="cuda")`. CPU remains the default. CUDA performs
batched conservative bounding-sphere distance bounds and relative collision
Jacobian assembly in float64. Coal computes witnesses against supplied convex or triangle geometry on CPU;
Pinocchio/Pink and the dynamically compacted OSQP remain on CPU. The numerical backend preserves the supplied geometry representation. Missing CUDA/Warp fails explicitly.
No simulator handle or scene query is used by the numerical backend.

Mission selects `config.geometry_backend: cuda` in its `wholebody_qp` profile and
supplies measured state, geometry, transforms, twists and contact permissions
through the existing `WholeBodyProblem` boundary. GPU streams and reusable
buffers belong to that backend, survive Motion restarts, and are released by
`WholeBodyQP.close()` / Mission backend shutdown. Each operation synchronizes its
own stream before CPU consumption. Capacity grows with admitted workloads; the
buffers retain their peak capacity until close.

Broadphase retains every potentially active pair and the exact nearest distance
per obstacle (self-distance keeps its existing activation-neighborhood scope).
It only skips pairs whose conservative lower bound cannot affect either result.
Run opt-in CUDA tests with `WHOLEBODY_QP_TEST_CUDA=1`. GPU transfer/launch overhead
can outweigh arithmetic savings on small scenes; benchmark the actual profile.
`benchmarks/mission_geometry.py --assets G2_DIR --trace TRACE --output REPORT`
replays recorded G2 states through Mission's numerical boundary; it is not a live
capture or physical opening test.

## Minimal API

```python
from pathlib import Path
import numpy as np
import pinocchio as pin
from fastsim_wholebody_qp import (
    JointMotion,
    RobotModel,
    SolverConfig,
    WholeBodyQP,
)

robot = RobotModel(Path("robot.urdf"), tool_frame="tool")
solver = WholeBodyQP(
    robot,
    obstacle_count=0,
    config=SolverConfig(
        dt=0.01,
        joint_motion={"base_x": JointMotion(speed_limit=0.12, weight=0.6)},
    ),
)
q = robot.q0.copy()  # Replace with current measured state on every real cycle.
target = robot.pose("tool")
target.translation += np.array([0.05, 0.0, 0.0])
result = solver.step(q, target, obstacles=[])
if result.velocity is None:
    raise RuntimeError(result.status)  # Caller handles rejection; never reuse it.
q_next = pin.integrate(robot.model, q, result.velocity * solver.dt)
```

Names in this example must match the supplied URDF. Mobile coordinates remain
optimization variables: higher positive weights discourage their use, without
setting their speeds to zero. See [API](docs/api.md) for contact permissions,
arc targets, axial freedom, collision exclusions and execution ownership.

For one native instance across motion modes, set `fixed_workspace=True` with an
`obstacle_capacity`, then call `configure_motion(joint_motion=..., tool_frame=...)`
between executions. Joint weights now express SI motion cost independently of
speed limits; earlier weights normalized by speed need revalidation.

For a fixed multi-EE model, construct `RobotModel(urdf, tool_frames=("left_ee",
"right_ee"))`; a default `tool_frame` is optional. Pass simultaneous objectives
with `solver.step(q, obstacles=obstacles, frame_targets={frame: target})`.
Each target is an `SE3`, `PoseTarget` or `AxialGraspTarget`; all enter one QP. Named frames and
Pink tasks are registered once. Omitting an EE removes only its goal, not its
collision geometry. Point-only requests are also supported through `point_tasks`.

Version 0.2.2 adds optional velocity feedforward: `PoseTarget(pose, twist)` uses
linear/angular velocity at the target pose origin in the same model frame as
the pose; `AxialGraspTarget.point_velocity` is the target contact-point velocity.
Both default to zero. Bare `SE3`, existing axial calls and `PointTarget.velocity`
keep their previous numerical behavior. These remain weighted tracking tasks;
collision, captured holds and joint bounds keep their original priority. See
[target derivatives](docs/api.md#moving-pose-and-contact-point-references) for
coordinate conversion and the distinction from strict task hierarchy.

`set_held_positions({joint: captured_position})` latches position holds until
replaced or cleared with `{}`. The velocity constraints preserve that position
at the next integration step, including shortest-angle correction for continuous
joints. Holds incompatible with speed or collision bounds are rejected. They
cannot be overridden by `joint_targets`. With `fixed_workspace=True`, switching
EE targets, holds and speed settings retains the same OSQP instance and joint
dimensions. Configure only between executions; the caller owns serialization.

## Optional second EE target

The single-hand API is unchanged. Add a `PointTarget` to the same QP when another
hand should reach a position. Both hands and the base retain collision constraints:

```python
from fastsim_wholebody_qp import PointTarget

secondary = PointTarget("left_gripper_center", np.array([0.95, 0.1, 1.2]), weight=2.0)
result = solver.step(q, grasp_target, obstacles, point_tasks=(secondary,))
# Omit point_tasks for the original simple single-hand version.
```

The second tool's orientation is free. Current collision distances and relative
obstacle velocities limit its approach speed; no door-angle gates, wait timers or
staging waypoints are encoded. This is a local controller and can stop at local
minima. A target behind a door is not necessarily reachable by the time it opens.
`RevoluteMotion` separately completes from the measured door joint angle, never
from an EE target or a predicted state.

## Physical G2 door opening

The composite mode uses **the right hand to pull and the left hand to insert
and push**. Add `--handoff sync` to approach the gap while pulling, or
`--handoff sequential` to pull first. The existing hinge, handle and positive-angle
opening direction stay fixed; the right hand follows the leaf toward the robot's
right. Every composite run includes two fixed jambs, a header
and a sill. Physics colliders and QP obstacles use the same `FramedDoor` geometry;
the frame stays fixed when the leaf rotates and never receives contact exemptions.
Each frame member has a robot-contact sensor, and measured frame contact above
1 N stops the run. The verifier requires the authored frame geometry, observations
for all four members, at least 10 mm modeled frame clearance and no frame contact.

Append `--handoff sync --grasp-mode fixed --insert-depth 0.05 --steps 19200`
to the command below. The handoff uses the measured inside region and contact,
with no annotated pull-to-push angle. The left hand approaches the free edge at
its initial height, clipped to a usable band near the handle. A short access
route is generated from the panel dimensions. Once the tracked pad is shallowly
inside the usable panel region, the right hand holds its measured pose and the
left hand acquires gentle contact. Contact above 0.1 N immediately opens the
right gripper. Measured release starts pushing and a simultaneous four-second
quintic right-hand retreat; there is no wait for the retreat endpoint.

The left hand remains an orientation-free point task. Its requested velocity
slews at at most 0.08 m/s², toward a 0.06 m/s access limit and 0.02 m/s contact/push
limit. These are smooth task requests, not hard bounds on physical hand motion;
the same QP still protects the complete hands, arms and fixed frame. Pulling
ramps up over two seconds. The final opening tolerance remains 0.005 rad.
A measured push followed by at least 0.05 rad of additional opening and the goal
angle is required; the passive hinge may coast after unilateral contact.

`--handoff sequential` delays the left-hand approach until the measured free-edge
opening exceeds the frame depth plus the hand margin. It uses the same contact-
driven transfer. No `--handoff-angle` argument is needed. The panel, hinge, frame,
handle and robot geometry must still be known; this example generates an access
route and selects a contact location, rather than perceiving an unknown door or
solving a global motion plan. If access is not achieved by the goal angle or the
bounded stage timeout, the run fails explicitly. Pull/push stages have 40 seconds
and contact/release stages 20 seconds of simulated time.

Physics runs at 240 Hz, QP control at 120 Hz, and video at 30 fps. Increasing the
step budget increases allowed simulated duration, not the controller frequency.
The velocity smoothing is applied before solving, never as a post-filter that
could invalidate collision constraints. Actual wall-clock controller latency
is recorded separately and does not establish real-time 120 Hz performance.

This mode cannot combine with `--secondary-ee` or the collision ablation. Omit
`--handoff` for the original right-hand single-tool experiment. Historical
`handoff-sync-*`, `left-pull-framed-*` and `right-pull-same-swing-*` recordings
use earlier geometry or task policies; use their recorded source revision for
auditing. The current report records `handoff_policy=geometry_contact_v2`.

Earlier fixed-angle experiments exposed three distinct limits: gripper/model
alignment error (7.09 mm versus a 2 mm criterion), intermittent bilateral grasp
contact (64.4% of pulling samples), and stage gates that stalled despite usable
access/contact. These development trials do not estimate a statistical failure
rate. The geometric handoff addresses stage timing and target discontinuities;
it does not repair the physical gripper model or certify grasp robustness.

Run `geometry-handoff-20260909-01` reached 49.73 degrees in 39.35 simulated seconds,
with 20.1 mm minimum modeled frame clearance and zero measured frame/unintended
door contact. Inside access was acquired at 17.94 degrees, contact caused release
at 17.98 degrees, and measured gripper release allowed simultaneous push/retreat
at 19.27 degrees. During pulling, peak left-pad speed reconstructed from measured
joints fell from 1.463 to 0.058 m/s relative to `right-pull-same-swing-20260909-04`.
The new video is 30 fps; `speed-comparison.png` and `smoothing-comparison.json`
contain the speed evidence. The final minimum-depth boundary fix was replayed
against all recorded policy observations with identical phases/task velocities.
All 100 tests, Ruff checks and the build passed. Physical verification still
fails the bilateral preload fraction (62.7% above 1 N on both pads) and model/
physics alignment (4.84 mm versus 2 mm), while transfer and clearance checks pass.

Provide an existing asset directory containing
`assets/g2_crsb_swiftpicker/{urdf,usd,...}`. Robot meshes and USDs are external;
only the example posture and procedural door are bundled.

```bash
export G2_ASSET_ROOT=/path/to/trunk/data/robots/G2
conda run -n isaac6 python -m pytest -q
conda run -n isaac6 --no-capture-output g2-door-qp \
  --asset-root "$G2_ASSET_ROOT" --output outputs/axial-obstacle \
  --obstacle --base-weight 30 --grasp-mode axial --camera-view right \
  --headless --enable_cameras
conda run -n isaac6 g2-door-qp-verify outputs/axial-obstacle
conda run -n isaac6 --no-capture-output g2-door-qp-audit \
  --asset-root "$G2_ASSET_ROOT" --run outputs/axial-obstacle
```

The G2 example keeps all 35 effective velocity coordinates (45 movable joints,
10 mimic followers; `nq=39`), including both arms, torso, head, gripper leaders,
virtual chassis x/y/yaw and wheels. The base remains enabled at every weight.
The 4 kg door has a passive hinge. Two finger pads acquire frictional contact;
there is no hand-door weld or opening motor. After grasp acquisition, the
default axial mode follows the handle center and limits axis tilt to 15 degrees,
while permitting wrist spin around the cylindrical handle. It does not permit
arbitrary SO(3) motion or guarantee no physical slip.

Options: omit `--obstacle` for door only; `--grasp-mode fixed` tracks full
door-relative orientation; `--base-weight 1` makes base movement cheaper;
`--angle 50` sets the goal; `--steps 7200` sets a 30-second simulated budget.
`--secondary-ee X Y Z` adds a world-space left-tool position objective and
`--secondary-weight 2` sets its weight; omit them for the original single-hand
mode. `--opening-lookahead-rad 0.015` adjusts the opening reference advance.
Both modes finish on the measured door angle; the second EE error is diagnostic.
Use a fresh output directory. `--probe --steps 240` checks initialization only.
The explicit `--obstacle --ablation-no-avoidance` negative control disables
avoidance, stops on contact/penetration and should return nonzero; verify it
with `g2-door-qp-verify RUN --expect-collision`.

Outputs: video, phase/final images, measured state and timing traces, source and
asset-file hashes, report, independent verification, and optional mesh audit.
QP rejection saves the actual problem matrices. Exceptions and budget exhaustion
are failures. See [validation](docs/validation.md) for acceptance criteria and
the difference between a simulated control cadence and wall-clock performance.

## Scope

For changing obstacle sets, construct `WholeBodyQP` with `obstacle_capacity=N`.
The solver accepts zero through `N` obstacles; exceeding this admitted obstacle
capacity is rejected. Matrix storage follows the current active constraints,
including self-collision, environment collision, the grasp cone and joint limits.
All active rows are retained: there is no fixed 63-row limit. OSQP is reused within
a capacity bucket, grows when needed, and shrinks after 64 consecutive steps at
no more than one-quarter utilization (minimum storage: joint count plus 16 rows,
capped by the theoretical maximum). Resizing preserves accepted velocity history;
changed row identities reset dual warm starts. This changes storage, not the
objective or safety bounds. Rebuilding incurs occasional allocation latency.
Omitting this argument preserves the fixed initial obstacle-count contract.
The caller supplies current obstacle poses and velocities on each step.

This is a local kinematic controller. Its hard inequalities apply to the current
linearized QP, within numerical tolerances. They are **not a mathematical proof
that the physical gripper can never hit the door panel**. Geometry approximation,
discrete updates, tracking error and contact dynamics remain outside such a proof.
The core does not provide global planning, torque/force control, perception,
latch turning, wheel-ground allocation or a certified emergency stop.

MIT-licensed project code; see [third-party and asset terms](THIRD_PARTY_NOTICES.md).

### GPU portability and geometry fidelity

`SolverConfig(geometry_backend="cuda", geometry_device="cuda:1")` selects an
explicit visible CUDA device. Omit `geometry_device` to use Warp's current CUDA
device (`cuda`); the implementation no longer forces device zero. Device ordinals
are process-local, including CUDA visibility/container restrictions. Selection
is frozen when the backend is prepared; all buffers, streams and launches use
that device. Unsupported or unavailable selections fail without substitution.

CUDA kernels are JIT compiled for the selected device, with no RTX 5090 or fixed
SM target. GPU support is NVIDIA CUDA, not AMD/ROCm or Apple/Metal. Choose `cpu`
without a device selector on machines without supported CUDA; this path does not
import Warp. Only Linux x86-64 / Python 3.12 / RTX 5090 was tested here; portability
is not a claim of validation on every OS, GPU or driver. For the supported Warp
1.13 line, see [its compatibility matrix](https://nvidia.github.io/warp/v1.13/user_guide/compatibility.html).
Keep the installed Warp wheel, driver and compute capability compatible; a local
CUDA toolkit version alone does not determine compatibility.

Mission now preserves captured `TRIANGLE_MESH` as a triangle BVH; only declared
`CONVEX_MESH` resources are convexified. BVH bounding volumes are used to skip
queries, not as solid obstacles. Robot URDF collision meshes still use their
existing per-link convex model. A captured convex hull or box cannot recover a
cavity discarded upstream. Triangle queries model surfaces and local overlap,
not a global inside/outside certificate for arbitrary non-watertight assets;
ambiguous collision normals reject the QP. Physical closed-loop safety and
performance must be revalidated for the actual mesh representation.
