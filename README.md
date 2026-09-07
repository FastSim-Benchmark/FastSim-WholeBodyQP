# FastSim WholeBodyQP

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

This is a local kinematic controller. Its hard inequalities apply to the current
linearized QP, within numerical tolerances. They are **not a mathematical proof
that the physical gripper can never hit the door panel**. Geometry approximation,
discrete updates, tracking error and contact dynamics remain outside such a proof.
The core does not provide global planning, torque/force control, perception,
latch turning, wheel-ground allocation or a certified emergency stop.

MIT-licensed project code; see [third-party and asset terms](THIRD_PARTY_NOTICES.md).
