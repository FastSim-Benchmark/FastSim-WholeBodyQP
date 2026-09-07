# G2 validation and reproduction

[中文](validation.zh-CN.md)

## Environment

Validated locally on Linux x86-64 with a Core Ultra 9 285K and RTX 5090. Python
3.12, pin 4.1.0, Coal 3.0.3, pin-pink 3.3.0, OSQP 1.0.5, NumPy 2.3.1 and SciPy
1.17.0 perform numerical control on the CPU. The optional physical example used
Isaac Lab 6.1.17, Isaac Sim 6.0.1.0, PyTorch 2.11.0+cu128, ImageIO 2.37.2 and
ffmpeg. The runner targets this Isaac API (`*_index` commands, `.torch` views,
XYZW quaternions); older Isaac APIs are not automatically adapted.

`constraints-tested.txt` records direct numerical/build versions. It is not a
full transitive lock or an installer for NVIDIA software. G2 assets remain
external and read-only. `provenance.json` records Python source/preset hashes,
loaded library versions and the top-level URDF/USD hashes; external references
and meshes are not recursively content-hashed.

## Acceptance criteria

The physics step is 1/240 s; the controller runs every second physics step.
Camera recording is 15 fps. Version 0.2 finishes when the measured angle enters
the configured 0.005 rad goal tolerance; it requires no additional hold or
secondary-EE completion. Historical 0.1 reports retain their original 1-degree
and 0.99-second hold checks. Other requirements include pre-grasp error below
3 mm / 0.025 rad, acquired
bilateral pad contact and bilateral contact for at least 80% of opening samples.
Fixed mode permits at most 10 mm / 0.10 rad of grasp drift. Axial mode checks
actual contact-center error below 10 mm and tilt within the configured cone
plus 0.01 rad measurement tolerance; intentional axial spin is reported separately.

Other checks: sampled modeled clearance at least 10 mm, unintended measured
door/intruder contact at most 1 N, link-position model/physics error at most 2 mm,
all 35 effective velocity coordinates, positive base speed limits and weights,
QP inequality residual at most 1e-4. Moving-obstacle runs also require clearance
below 60 mm and an idle-arm joint excursion above 0.05 rad. The default 15 mm
QP margin exceeds the 10 mm acceptance threshold; the initial head/body gap is
about 14.64 mm. See [safety limits](safety.md) before interpreting these thresholds.

The negative control must explicitly disable avoidance, stop for collision and
measure obstacle force above 2 N. A failed QP alone is not collision evidence.
`--probe` is not accepted as a successful opening run.

## Packaged solver verification, 2026-09-07

Version 0.1.0 was installed in `isaac6`; all 42 numerical/API/verifier tests passed.
Without G2 assets, 33 tests passed and nine G2 tests were explicitly skipped.
Ruff lint/format checks, wheel and source-distribution builds, direct built-wheel
import with the packaged G2 posture, CLI smoke checks and `pip check` passed.

The final packaged axial/weight-30/moving-obstacle run completed and passed all
16 independent physical checks. All 18 runtime source/preset hashes recorded at
startup matched the repository source used for delivery. Results:

| Measurement | Packaged solver |
| --- | ---: |
| Recorded samples / simulated duration | 2337 / 19.467 s |
| Final opening | 50.0095 deg |
| Maximum actual grasp-center error | 2.625 mm |
| Maximum relative wrist spin | 95.242 deg |
| Minimum moving-obstacle clearance | 14.980 mm |
| Maximum unintended door / intruder contact | 0.0 / 0.0 N |
| Base peak translation / traveled distance | 11.026 / 11.950 cm |
| Solver time median / P95 | 7.15 / 10.79 ms |
| Controller preparation median / P95 | 11.01 / 15.44 ms |

This is the `final-axial` local validation run. Timings are from a development
workstation, not an isolated real-time benchmark. Generate your own full
provenance and raw recordings using the README commands.

The final run's 2,337 states also passed the offline mesh audit against 30
arm/gripper visual meshes (263,843 triangles), with zero detected surface
intersections against the separate door parts. This remains sampled evidence.

## Optional secondary EE, version 0.2

All 52 numerical/API/verifier tests passed with G2 assets. The synthetic two-arm
regression holds the same secondary goal throughout: the hand slows below
1 mm/s near a stationary panel's safety boundary, then resumes when only the
measured obstacle geometry rotates away. There is no angle gate or release flag.
Omitting point tasks produces the same result as an explicitly empty task list.

A fresh single-hand run (`single-ee-v02`) with the moving obstacle and base
weight 30 passed all 16 physical checks: 49.7167 degrees for a 50-degree target,
14.969 mm minimum intruder clearance, 2.580 mm maximum grasp-center error and
zero measured unintended door/intruder contact. Its solver median/P95 was
6.651/9.976 ms. This separately checks the retained simple mode.

The physical `secondary-ee-03` run used one constant world target `[0.88, 0.18,
1.4]`, secondary weight 6, base weight 3, opening lookahead 0.008 rad and a
70-degree door target. It passed all 14 door-motion checks:

| Measurement | Optional secondary EE |
| --- | ---: |
| Measured opening / target | 69.7246 / 70 deg |
| Minimum sampled modeled clearance | 10.861 mm |
| Maximum measured unintended door contact | 0 N |
| Maximum actual grasp-center error | 4.410 mm |
| Base peak translation / traveled distance | 48.06 / 70.62 cm |
| Solver time median / P95 | 8.489 / 13.049 ms |
| Controller preparation median / P95 | 12.868 / 18.416 ms |
| Final secondary position error | **163.36 mm — target not reached** |

The final secondary tool was `[0.823828, 0.333398, 1.399986]` m, still 6.17 mm
outside the example's interior half-space. This demonstrates door completion
with a simultaneous constrained secondary objective, **not successful reaching
inside**. The example has a panel and handle assembly but no door jamb; this is
not an arbitrary doorway acceptance test. A local weighted QP can stall, and
door-angle completion can occur before the secondary target is reached.
Clearance/contact statistics are sampled evidence, not a continuous certificate.

Reproduce with the README command, omitting `--obstacle` and adding:

```text
--secondary-ee 0.88 0.18 1.4 --secondary-weight 6 --base-weight 3
--opening-lookahead-rad 0.008 --angle 70 --steps 14400
```

## Prototype evidence, 2026-09-07

The following results precede extraction into this package. They establish the
implemented behavior in the configured scene; they are not new-package test
results or a benchmark against cuRobo. Raw logs, robot assets and videos are
not committed to the source repository.

| Measurement | Fixed, weight 30 | Axial, weight 30 | Axial, weight 1 |
| --- | ---: | ---: | ---: |
| Final opening | 49.72 deg | 50.01 deg | 50.00 deg |
| Maximum actual grasp-center error | Different fixed-drift metric | 2.54 mm | 2.68 mm |
| Relative wrist spin | Full orientation tracked | 95.23 deg | 93.21 deg |
| Minimum intruder clearance | 15.27 mm | 14.93 mm | 14.91 mm |
| Base peak translation | About 17.7 cm | 11.03 cm | 12.22 cm |
| Base traveled distance | Not compared | 11.96 cm | 16.58 cm |
| Maximum unintended contact force | 0 N | 0 N | 0 N |

The no-avoidance prototype stopped at 17.33 degrees with 53.24 N measured obstacle
contact and -0.45 mm modeled clearance. In the axial/weight-30 run, the CPU solver
median/P95 was 7.50/11.20 ms; control preparation including transfers was
10.40/14.54 ms. These exclude physics, rendering, video encoding and serialization.
Thus a **120 Hz simulated invocation cadence is not a sustained 120 Hz wall-clock
or hard-real-time guarantee**. Pair count, geometry complexity and hardware matter
as much as the number of joints. No maximum supported DOF count is certified.

The same axial run's 2,332 measured states were replayed against 30 original USD
arm/gripper visual meshes (263,843 triangles). No surface intersections were found.
Minimum visual distances to the panel were right arm 132.34 mm, left arm 249.86 mm,
right gripper 75.81 mm and left gripper 52.31 mm. This is sampled offline evidence,
not a continuous-motion certificate. `g2-door-qp-audit` reproduces that audit for
new runs and returns nonzero when it finds intersections.

## Reproduction variants

Use the README run command with a fresh output directory for each variant:
door-only, fixed + obstacle, axial + obstacle at base weights 30 and 1, and the
explicit no-avoidance negative control. Independently run `g2-door-qp-verify` for
each result and inspect `verification.json`; process exit alone is insufficient.

The comparison utility plots measured angle, intruder clearance and idle-arm
response from door-only, avoidance and negative-control runs:

```bash
conda run -n isaac6 python -m fastsim_wholebody_qp.examples.g2_door.plot_results \
  --baseline outputs/baseline --avoidance outputs/avoidance \
  --ablation outputs/ablation --output outputs/comparison.png
```

The base uses the asset's virtual planar coordinates. Wheel rolling/steering,
ground traction, latch operation, perception, real-world friction variability,
force control and arbitrary door/obstacle layouts are outside this validation.
