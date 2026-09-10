"""Run the optional physical G2 door example in a configured Isaac Lab environment."""


def main():
    import argparse
    from pathlib import Path

    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    # The launcher probes arguments internally; add required task arguments later.
    AppLauncher.add_app_launcher_args(parser)
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=7200)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--base-weight", type=float, default=30.0)
    parser.add_argument("--grasp-mode", choices=("axial", "fixed"), default="axial")
    parser.add_argument("--grasp-tilt-deg", type=float, default=15.0)
    parser.add_argument("--angle", type=float, default=50.0)
    parser.add_argument("--opening-lookahead-rad", type=float, default=0.015)
    parser.add_argument("--obstacle", action="store_true")
    parser.add_argument("--secondary-ee", type=float, nargs=3, metavar=("X", "Y", "Z"))
    parser.add_argument("--secondary-weight", type=float, default=2.0)
    parser.add_argument("--handoff", choices=("sync", "sequential"))
    parser.add_argument("--insert-depth", type=float, default=0.05)
    parser.add_argument("--ablation-no-avoidance", action="store_true")
    parser.add_argument(
        "--camera-view", choices=("front", "handle", "right"), default="handle"
    )
    args = parser.parse_args()
    if args.steps <= 0 or not 1.0 <= args.angle <= 90.0:
        parser.error("steps must be positive and angle must be in [1, 90] degrees")
    if not 0.0 < args.grasp_tilt_deg < 90.0:
        parser.error("grasp-tilt-deg must be between zero and 90 degrees")
    if not 0.0 < args.opening_lookahead_rad <= 0.05:
        parser.error("opening-lookahead-rad must be in (0, 0.05]")
    if args.secondary_ee is not None and not (
        all(abs(value) < float("inf") for value in args.secondary_ee)
        and 0 < args.secondary_weight < float("inf")
    ):
        parser.error("secondary-ee must be finite and secondary-weight positive")
    if args.handoff is not None:
        if args.secondary_ee is not None or args.ablation_no_avoidance:
            parser.error("handoff cannot combine with secondary-ee or no-avoidance")
        if not 0.025 <= args.insert_depth <= 0.08:
            parser.error("insert-depth must be 0.025–0.08m")
    if args.ablation_no_avoidance and not args.obstacle:
        parser.error("the no-avoidance ablation requires --obstacle")
    if not args.asset_root.is_dir():
        parser.error("asset-root must be an existing G2 directory")
    if not 0 < args.base_weight < float("inf"):
        parser.error("base-weight must be positive and finite")
    if not args.enable_cameras:
        parser.error("this recorded example requires --enable_cameras")
    if args.output.exists():
        parser.error("output directory already exists; use a fresh directory")
    app = AppLauncher(args).app

    import hashlib
    import json
    import subprocess
    from importlib.metadata import version
    from time import perf_counter

    import coal
    import imageio.v3 as iio
    import isaaclab.sim as sim_utils
    import numpy as np
    import pinocchio as pin
    import torch
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import (
        Articulation,
        ArticulationCfg,
        RigidObject,
        RigidObjectCfg,
    )
    from isaaclab.sensors import Camera, CameraCfg, ContactSensor, ContactSensorCfg
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics

    from fastsim_wholebody_qp import Obstacle, PointTarget, RevoluteMotion

    from .framed_scene import FramedDoor
    from .handoff import POLICY, PUSH_FRAME, DoorHandoff
    from .preset import URDF_RELATIVE, USD_RELATIVE, G2DoorQP, create_robot
    from .scene import (
        DOOR_PARTS,
        GRASP_ROTATION,
        HANDLE_LOCAL,
        HINGE,
        TOOL_CONTACT_POINT,
        TOOL_HANDLE_AXIS,
        TOOL_LOCAL,
        axial_grasp_target,
        door_obstacles,
        grasp_pose,
    )
    from .state import pose_from_xyzw

    framed = FramedDoor() if args.handoff is not None else None
    pull_tool = framed.pull_tool if framed else "right_gripper_center"
    push_tool = framed.push_tool if framed else "left_gripper_center"
    pull_joint = framed.pull_joint if framed else "idx71_gripper_r_inner_joint1"
    pull_pads = (
        framed.pull_frames
        if framed
        else frozenset({"gripper_r_left_support_link", "gripper_r_right_support_link"})
    )
    hinge_position = framed.hinge if framed else HINGE
    parts = framed.parts if framed else DOOR_PARTS
    grasp_rotation = framed.grasp_rotation if framed else GRASP_ROTATION
    tool_local = framed.tool_local if framed else TOOL_LOCAL
    handle_local = framed.handle_local if framed else HANDLE_LOCAL

    def cube(stage, path, size, offset, color):
        item = UsdGeom.Cube.Define(stage, path)
        item.CreateSizeAttr(1.0)
        item.AddTranslateOp().Set(Gf.Vec3d(*offset))
        item.AddScaleOp().Set(Gf.Vec3f(*size))
        item.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        UsdPhysics.CollisionAPI.Apply(item.GetPrim())
        return item

    def make_door(stage):
        root = UsdGeom.Xform.Define(stage, "/World/Door")
        root.AddTranslateOp().Set(Gf.Vec3d(*hinge_position))
        UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
        PhysxSchema.PhysxContactReportAPI.Apply(root.GetPrim()).CreateThresholdAttr(0.0)
        UsdPhysics.MassAPI.Apply(root.GetPrim()).CreateMassAttr(4.0)
        for part in parts:
            path = f"/World/Door/{part.name}"
            if part.kind == "box":
                cube(stage, path, part.dimensions, part.position, part.color)
            else:
                handle = UsdGeom.Cylinder.Define(stage, path)
                handle.CreateAxisAttr("Z")
                handle.CreateRadiusAttr(part.dimensions[0])
                handle.CreateHeightAttr(part.dimensions[1])
                handle.AddTranslateOp().Set(Gf.Vec3d(*part.position))
                handle.CreateDisplayColorAttr([Gf.Vec3f(*part.color)])
                UsdPhysics.CollisionAPI.Apply(handle.GetPrim())
        hinge = UsdPhysics.RevoluteJoint.Define(stage, "/World/DoorHinge")
        hinge.CreateBody1Rel().SetTargets([root.GetPath()])
        hinge.CreateAxisAttr("Z")
        hinge.CreateLocalPos0Attr(Gf.Vec3f(*hinge_position))
        hinge.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
        hinge.CreateLowerLimitAttr(-5.0 if framed else -100.0)
        hinge.CreateUpperLimitAttr(100.0 if framed else 5.0)
        drive = UsdPhysics.DriveAPI.Apply(hinge.GetPrim(), "angular")
        drive.CreateStiffnessAttr(0.0)
        drive.CreateDampingAttr(0.03)
        drive.CreateTargetVelocityAttr(0.0)
        return RigidObject(
            RigidObjectCfg(
                prim_path="/World/Door",
                spawn=None,
                init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(hinge_position)),
            )
        )

    def main():
        args.output.mkdir(parents=True, exist_ok=False)
        provenance = {
            "versions": {
                name: version(name)
                for name in (
                    "pin",
                    "coal",
                    "pin-pink",
                    "osqp",
                    "numpy",
                    "scipy",
                    "torch",
                    "isaaclab",
                    "isaacsim",
                )
            },
            "package": "fastsim-wholebody-qp",
            "package_version": version("fastsim-wholebody-qp"),
            "source_sha256": {
                str(
                    path.relative_to(Path(__file__).resolve().parents[2])
                ): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in sorted(Path(__file__).resolve().parents[2].rglob("*"))
                if path.suffix in (".py", ".json")
            },
            "asset_sha256": {
                str(relative): hashlib.sha256(
                    (args.asset_root / relative).read_bytes()
                ).hexdigest()
                for relative in (USD_RELATIVE, URDF_RELATIVE)
            },
        }
        (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2))
        model = create_robot(args.asset_root, tool_frame=pull_tool)
        sim = sim_utils.SimulationContext(
            sim_utils.SimulationCfg(dt=1 / 240, device=args.device)
        )
        ground = sim_utils.GroundPlaneCfg()
        ground.func("/World/Ground", ground)
        light = sim_utils.DomeLightCfg(intensity=2500.0)
        light.func("/World/Light", light)
        usd = args.asset_root / USD_RELATIVE
        robot = Articulation(
            ArticulationCfg(
                prim_path="/World/G2",
                spawn=sim_utils.UsdFileCfg(
                    usd_path=str(usd),
                    articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                        enabled_self_collisions=True,
                        solver_position_iteration_count=32,
                        solver_velocity_iteration_count=4,
                    ),
                ),
                init_state=ArticulationCfg.InitialStateCfg(joint_pos=model.initial),
                actuators={
                    "all": ImplicitActuatorCfg(
                        joint_names_expr=["(?!idx31_gripper|idx71_gripper).*"],
                        stiffness=None,
                        damping=None,
                    ),
                    "grippers": ImplicitActuatorCfg(
                        joint_names_expr=[
                            "idx31_gripper_l_inner_joint1",
                            "idx71_gripper_r_inner_joint1",
                        ],
                        stiffness=200.0,
                        damping=10.0,
                        effort_limit_sim=2.0,
                    ),
                },
            )
        )
        door = make_door(sim.stage)
        contact_frames = sorted(
            {
                model.model.frames[o.parentFrame].name
                for o in model.geometry.geometryObjects
            }
        )
        contact_sensor = ContactSensor(
            ContactSensorCfg(
                prim_path="/World/Door",
                filter_prim_paths_expr=[f"/World/G2/{name}" for name in contact_frames],
            )
        )
        frame_objects, frame_sensors = [], {}
        if framed:
            for part in framed.frame_parts:
                path = f"/World/DoorFrame/{part.name}"
                item = RigidObject(
                    RigidObjectCfg(
                        prim_path=path,
                        spawn=sim_utils.CuboidCfg(
                            size=part.dimensions,
                            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                                kinematic_enabled=True
                            ),
                            collision_props=sim_utils.CollisionPropertiesCfg(),
                            activate_contact_sensors=True,
                            visual_material=sim_utils.PreviewSurfaceCfg(
                                diffuse_color=part.color
                            ),
                        ),
                        init_state=RigidObjectCfg.InitialStateCfg(
                            pos=tuple(framed.hinge + part.position)
                        ),
                    )
                )
                frame_objects.append(item)
                frame_sensors[part.name] = ContactSensor(
                    ContactSensorCfg(
                        prim_path=path,
                        filter_prim_paths_expr=[
                            f"/World/G2/{name}" for name in contact_frames
                        ],
                    )
                )
        intruder = intruder_contacts = None
        if args.obstacle:
            intruder = RigidObject(
                RigidObjectCfg(
                    prim_path="/World/Obstacle",
                    spawn=sim_utils.CuboidCfg(
                        size=(0.14, 0.14, 0.30),
                        rigid_props=sim_utils.RigidBodyPropertiesCfg(
                            kinematic_enabled=True
                        ),
                        collision_props=sim_utils.CollisionPropertiesCfg(),
                        activate_contact_sensors=True,
                        visual_material=sim_utils.PreviewSurfaceCfg(
                            diffuse_color=(0.8, 0.12, 0.08)
                        ),
                    ),
                    init_state=RigidObjectCfg.InitialStateCfg(pos=(0.55, 0.9, 1.10)),
                )
            )
            intruder_contacts = ContactSensor(
                ContactSensorCfg(
                    prim_path="/World/Obstacle",
                    filter_prim_paths_expr=[
                        f"/World/G2/{name}" for name in contact_frames
                    ],
                )
            )
        camera = Camera(
            CameraCfg(
                prim_path="/World/Camera",
                height=720,
                width=960,
                data_types=["rgb"],
                spawn=sim_utils.PinholeCameraCfg(
                    focal_length=24.0,
                    horizontal_aperture=24.0,
                    clipping_range=(0.05, 20.0),
                ),
            )
        )
        sim.reset()
        positions = robot.data.default_joint_pos.torch.clone()
        robot.write_joint_position_to_sim_index(position=positions)
        robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(positions))
        robot.set_joint_position_target_index(target=positions)
        robot.reset()
        camera_eyes = {
            "front": [2.6, -2.5, 2.1],
            "handle": [-1.6, 2.2, 2.0],
            "right": [-2.2, -1.2, 1.9],
        }
        if framed:
            camera_eyes["handle"][1] *= -1
        camera.set_world_poses_from_view(
            eyes=torch.tensor(
                [camera_eyes[args.camera_view]],
                device=sim.device,
            ),
            targets=torch.tensor([[0.3, 0.0, 0.95]], device=sim.device),
        )
        print("ROBOT_JOINTS", robot.joint_names, flush=True)
        print("ROBOT_BODIES", robot.body_names, flush=True)
        dt = sim.get_physics_dt()
        solver = G2DoorQP(
            model,
            4 + int(args.obstacle) + (len(framed.frame_parts) if framed else 0),
            dt=2 * dt,
            base_weight=args.base_weight,
            safe_distance=0.020 if framed else 0.015,
            max_iterations=10000
            if args.secondary_ee is not None or args.handoff
            else 1500,
        )
        phase = "settle"
        phase_start = 0.0
        trace = []
        trace_stream = (args.output / "trace.jsonl").open("w", buffering=1)
        fail = None
        writer = subprocess.Popen(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pixel_format",
                "rgb24",
                "-video_size",
                "960x720",
                "-framerate",
                "30",
                "-i",
                "pipe:0",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "22",
                "-pix_fmt",
                "yuv420p",
                str(args.output / "run.mp4"),
            ],
            stdin=subprocess.PIPE,
        )
        grasp_reference = None
        command_q = model.q0.copy()
        rendered_phase = None
        grasp_acquired = False
        door_motion = None
        handoff = (
            None
            if args.handoff is None
            else DoorHandoff(
                np.deg2rad(args.angle),
                mode=args.handoff,
                depth=args.insert_depth,
            )
        )
        secondary = None
        open_time = None
        alignment = {}
        for step in range(args.steps):
            if not app.is_running():
                fail = {"step": step, "status": "interrupted"}
                break
            time = step * dt
            obstacle_velocity = np.zeros(3)
            obstacle_position = np.array([0.55, 0.9, 1.10])
            if intruder is not None:
                progress = (
                    np.clip((time - open_time - 1.0) / 8.0, 0.0, 1.0)
                    if open_time is not None
                    else 0.0
                )
                obstacle_position[1] -= 0.58 * (1.0 - np.cos(np.pi * progress)) * 0.5
                if 0.0 < progress < 1.0:
                    obstacle_velocity[1] = (
                        -0.58 * np.pi / 16.0 * np.sin(np.pi * progress)
                    )
                intruder.write_root_pose_to_sim_index(
                    root_pose=torch.tensor(
                        [[*obstacle_position, 0.0, 0.0, 0.0, 1.0]],
                        device=sim.device,
                        dtype=torch.float32,
                    )
                )
            if not args.probe and step % 2 == 0:
                control_start = perf_counter()
                observed = dict(
                    zip(
                        robot.joint_names,
                        robot.data.joint_pos.torch[0].cpu().tolist(),
                        strict=True,
                    )
                )
                q = model.configuration(observed)
                model.update(q)
                raw_pose = door.data.root_link_pose_w.torch[0].cpu().numpy()
                dpose = pose_from_xyzw(raw_pose)
                angle = float(np.arctan2(dpose.rotation[1, 0], dpose.rotation[0, 0]))
                # Distances are expressed from the link origin at the hinge.
                # root_vel_w aliases COM velocity and would count rotational motion twice.
                spatial_velocity = door.data.root_link_vel_w.torch[0].cpu().numpy()
                current = model.pose(pull_tool)
                forces = contact_sensor.data.force_matrix_w.torch[0, 0].cpu().numpy()
                contact_forces = dict(
                    zip(
                        contact_frames,
                        np.linalg.norm(forces, axis=-1).tolist(),
                        strict=True,
                    )
                )
                if phase == "grasp" and all(
                    contact_forces[pad] > 1.0 for pad in pull_pads
                ):
                    grasp_acquired = True
                if phase == "settle" and time >= 0.5:
                    phase, phase_start = "approach", time
                    print("PHASE", phase, flush=True)
                nominal = dpose * pin.SE3(grasp_rotation, tool_local)
                error = pin.log6(current.inverse() * nominal).vector
                if (
                    phase == "approach"
                    and np.linalg.norm(error[:3]) < 0.003
                    and np.linalg.norm(error[3:]) < 0.025
                ):
                    phase, phase_start = "grasp", time
                    print("PHASE", phase, "alignment", error.tolist(), flush=True)
                if phase == "grasp" and time - phase_start > 2.0 and grasp_acquired:
                    phase, phase_start = "open", time
                    open_time = time
                    door_motion = RevoluteMotion(
                        angle,
                        -np.deg2rad(args.angle),
                        lookahead=args.opening_lookahead_rad,
                    )
                    if args.secondary_ee is not None:
                        secondary = PointTarget(
                            "left_gripper_center",
                            np.asarray(args.secondary_ee),
                            weight=args.secondary_weight,
                        )
                    grasp_reference = dpose.inverse() * current
                    print(
                        "PHASE",
                        phase,
                        "grip_q",
                        observed[pull_joint],
                        flush=True,
                    )
                target = nominal
                if phase == "settle":
                    target = current
                elif phase == "open" and handoff is None:
                    door_motion.lookahead = max(
                        1e-6,
                        args.opening_lookahead_rad
                        * min(1.0, (time - phase_start) / 0.8),
                    )
                    desired_angle = door_motion.update(angle, time)
                    target = grasp_pose(desired_angle)
                    if door_motion.done:
                        phase, phase_start = "hold", time
                        print(
                            "PHASE",
                            phase,
                            "angle",
                            float(np.rad2deg(angle)),
                            flush=True,
                        )
                elif phase == "hold":
                    target = grasp_pose(-np.deg2rad(args.angle))
                if (
                    handoff is None
                    and phase in ("open", "hold")
                    and args.grasp_mode == "axial"
                ):
                    grasp_angle = (
                        desired_angle if phase == "open" else -np.deg2rad(args.angle)
                    )
                    target = axial_grasp_target(
                        grasp_angle, np.deg2rad(args.grasp_tilt_deg)
                    )
                grip = (
                    (None if grasp_acquired else -0.78)
                    if phase in ("grasp", "open", "hold")
                    else 0.0
                )
                obstacles = (framed.obstacles if framed else door_obstacles)(
                    dpose, spatial_velocity[:3], spatial_velocity[3:]
                )
                if handoff is not None and open_time is not None:
                    reference, secondary = handoff.update(
                        time,
                        angle,
                        current,
                        model.pose(PUSH_FRAME).translation,
                        observed[pull_joint],
                        contact_forces,
                    )
                    phase = handoff.phase
                    target = handoff.pull_target(
                        reference, args.grasp_mode, np.deg2rad(args.grasp_tilt_deg)
                    )
                    grip = 0.0 if handoff.released else None
                    handoff.configure_contacts(obstacles)
                    if handoff.failure is not None:
                        fail = {"step": step, "phase": phase, "status": handoff.failure}
                        break
                if intruder is not None:
                    obstacles.append(
                        Obstacle(
                            "intruder",
                            coal.Box(0.14, 0.14, 0.30),
                            pin.SE3(np.eye(3), obstacle_position),
                            obstacle_velocity,
                        )
                    )
                result = solver.step(
                    q,
                    target,
                    obstacles,
                    grip,
                    avoid=not args.ablation_no_avoidance,
                    point_tasks=() if secondary is None else (secondary,),
                )
                if result.velocity is None:
                    fail = {
                        "step": step,
                        "phase": phase,
                        "status": result.status,
                        "distance": result.minimum_distance,
                        "pair": result.closest_pair,
                    }
                    print("FAIL", fail, flush=True)
                    np.savez(
                        args.output / "failed_qp.npz",
                        **solver.last_problem,
                        measured_q=q,
                        obstacle_velocity=spatial_velocity,
                    )
                    break
                command_q = pin.integrate(
                    model.model, command_q, result.velocity * 2 * dt
                )
                for name in model.independent:
                    joint = model.model.joints[model.model.getJointId(name)]
                    if joint.nq == 1:
                        qi = joint.idx_q
                        command_q[qi] = np.clip(
                            command_q[qi],
                            model.model.lowerPositionLimit[qi],
                            model.model.upperPositionLimit[qi],
                        )
                command = model.positions(command_q)
                if grasp_acquired and not (handoff is not None and handoff.released):
                    command[pull_joint] = -0.78
                positions = torch.tensor(
                    [[command[name] for name in robot.joint_names]], device=sim.device
                )
                robot.set_joint_position_target_index(target=positions)
                relative_error = (
                    None
                    if grasp_reference is None
                    else pin.log6(
                        grasp_reference.inverse() * dpose.inverse() * current
                    ).vector.tolist()
                )
                unexpected_force = (
                    0.0
                    if intruder_contacts is None
                    else float(
                        torch.linalg.vector_norm(
                            intruder_contacts.data.force_matrix_w.torch, dim=-1
                        ).max()
                    )
                )
                if step % 24 == 0:
                    body_positions = robot.data.body_link_pos_w.torch[0].cpu().numpy()
                    alignment = {
                        name: float(
                            np.linalg.norm(
                                body_positions[robot.body_names.index(name)]
                                - model.pose(name).translation
                            )
                        )
                        for name in contact_frames
                        if name in robot.body_names
                    }
                frame_forces = {
                    name: float(
                        torch.linalg.vector_norm(
                            sensor.data.force_matrix_w.torch, dim=-1
                        ).max()
                    )
                    for name, sensor in frame_sensors.items()
                }
                trace.append(
                    {
                        "time": time,
                        "phase": phase,
                        "angle": angle,
                        "door_goal_reached": handoff.done
                        if handoff is not None
                        else door_motion is not None and door_motion.done,
                        "handoff_push_position": model.pose(
                            PUSH_FRAME
                        ).translation.tolist()
                        if handoff is not None
                        else None,
                        "assist_goal": handoff.desired_point.tolist()
                        if handoff is not None and handoff.desired_point is not None
                        else None,
                        "assist_velocity": secondary.velocity.tolist()
                        if secondary is not None
                        else None,
                        "handoff_waypoint": handoff.waypoint
                        if handoff is not None
                        else None,
                        "assist_frame": push_tool
                        if secondary is None
                        else secondary.frame,
                        "assist_position": model.pose(
                            push_tool if secondary is None else secondary.frame
                        ).translation.tolist(),
                        "assist_target": None
                        if secondary is None
                        else secondary.point.tolist(),
                        "assist_depth": None
                        if secondary is None
                        else float(
                            model.pose(push_tool).translation[0] - hinge_position[0]
                        ),
                        "door_pose": raw_pose.tolist(),
                        "tool_error": error.tolist(),
                        "grasp_drift": relative_error,
                        "grasp_center_error": (
                            current.act(TOOL_CONTACT_POINT) - dpose.act(handle_local)
                        ).tolist(),
                        "grasp_axis_tilt": float(
                            np.arccos(
                                np.clip(
                                    (current.rotation @ TOOL_HANDLE_AXIS)
                                    @ dpose.rotation[:, 2],
                                    -1.0,
                                    1.0,
                                )
                            )
                        ),
                        "grasp_twist": float(
                            np.arctan2(
                                (dpose.rotation.T @ current.rotation)[1, 2],
                                (dpose.rotation.T @ current.rotation)[0, 2],
                            )
                        ),
                        "min_distance": result.minimum_distance,
                        "closest_pair": result.closest_pair,
                        "distances": result.distances,
                        "active_rows": result.active_constraints,
                        "residual": result.max_violation,
                        "timings_ms": result.timings_ms,
                        "joints": observed,
                        "velocity": result.velocity.tolist(),
                        "door_velocity": spatial_velocity.tolist(),
                        "model_alignment_m": alignment,
                        "controller_ms": (perf_counter() - control_start) * 1000.0,
                        "obstacle_contact_force": unexpected_force,
                        "obstacle_position": obstacle_position.tolist()
                        if intruder is not None
                        else None,
                        "door_contact_forces": contact_forces,
                        "frame_contact_forces": frame_forces,
                    }
                )
                trace_stream.write(json.dumps(trace[-1]) + "\n")
                if step % 240 == 0:
                    print(
                        "STEP",
                        step,
                        phase,
                        "door",
                        np.rad2deg(angle),
                        "error",
                        np.linalg.norm(error[:3]),
                        "distance",
                        result.minimum_distance,
                        result.closest_pair,
                        flush=True,
                    )
                if frame_forces and max(frame_forces.values()) > 1.0:
                    fail = {
                        "step": step,
                        "phase": phase,
                        "status": "frame_contact",
                        "forces": frame_forces,
                    }
                    break
                if args.ablation_no_avoidance and (
                    unexpected_force > 2.0 or result.minimum_distance < -0.003
                ):
                    fail = {
                        "step": step,
                        "status": "ablation_collision",
                        "distance": result.minimum_distance,
                        "obstacle_force": unexpected_force,
                    }
                    break
            robot.write_data_to_sim()
            sim.step(render=step % 8 == 0)
            robot.update(dt)
            door.update(dt)
            contact_sensor.update(dt)
            for item in frame_objects:
                item.update(dt)
            for sensor in frame_sensors.values():
                sensor.update(dt)
            if intruder is not None:
                intruder.update(dt)
                intruder_contacts.update(dt)
            camera.update(dt)
            if step % 8 == 0:
                rgb = camera.data.output["rgb"]
                if hasattr(rgb, "torch"):
                    rgb = rgb.torch
                writer.stdin.write(rgb[0].cpu().numpy()[..., :3].tobytes())
                if phase != rendered_phase:
                    iio.imwrite(
                        args.output / f"{phase}.png", rgb[0].cpu().numpy()[..., :3]
                    )
                    rendered_phase = phase
            if (
                handoff.done
                if handoff is not None
                else door_motion is not None and door_motion.done
            ):
                break
        if (
            not args.probe
            and fail is None
            and (
                not handoff.done
                if handoff is not None
                else door_motion is None or not door_motion.done
            )
        ):
            fail = {"step": step, "phase": phase, "status": "step_budget_exhausted"}
        writer.stdin.close()
        if writer.wait(timeout=30) != 0:
            raise RuntimeError("Video encoder failed")
        trace_stream.close()
        (args.output / "trace.json").write_text(json.dumps(trace))
        observed = dict(
            zip(
                robot.joint_names,
                robot.data.joint_pos.torch[0].cpu().tolist(),
                strict=True,
            )
        )
        model.update(model.configuration(observed))
        errors = {}
        body_positions = robot.data.body_link_pos_w.torch[0].cpu().numpy()
        for name in (
            "mobile_base_link",
            "body_link5",
            "arm_r_link7",
            "right_gripper_center",
        ):
            if name in robot.body_names:
                pos = body_positions[robot.body_names.index(name)]
                errors[name] = {
                    "sim": pos.tolist(),
                    "pin": model.pose(name).translation.tolist(),
                    "error_m": float(
                        np.linalg.norm(pos - model.pose(name).translation)
                    ),
                }
        for _ in range(4):
            sim.render()
            camera.update(dt, force_recompute=True)
        rgb = camera.data.output["rgb"]
        if hasattr(rgb, "torch"):
            rgb = rgb.torch
        iio.imwrite(args.output / "final.png", rgb[0].cpu().numpy()[..., :3])
        report = {
            "schema_version": 1,
            "alignment": errors,
            "joints": observed,
            "failure": fail,
            "phase": phase,
            "settings": {
                "base_weight": args.base_weight,
                "grasp_mode": args.grasp_mode,
                "grasp_tilt_deg": args.grasp_tilt_deg,
                "obstacle": args.obstacle,
                "avoidance": not args.ablation_no_avoidance,
                "angle_deg": args.angle,
                "opening_lookahead_rad": args.opening_lookahead_rad,
                "camera_view": args.camera_view,
                "secondary_ee": args.secondary_ee,
                "secondary_weight": args.secondary_weight,
                "handoff": args.handoff,
                "pull_hand": "right",
                "push_hand": "left" if framed else None,
                "door_frame": bool(framed),
                "handoff_policy": POLICY if handoff else None,
                "control_hz": 120,
                "physics_hz": 240,
                "video_fps": 30,
                "insert_depth_m": args.insert_depth,
                "completion": "measured_door_angle",
                "angle_tolerance_rad": 0.005,
            },
            "frame_geometry": [
                {
                    "name": part.name,
                    "size": part.dimensions,
                    "position": (framed.hinge + part.position).tolist(),
                }
                for part in framed.frame_parts
            ]
            if framed
            else [],
            "self_pairs": len(solver.self_pairs),
            "base_coordinates": [
                {
                    "name": name,
                    "speed_limit": float(
                        solver.vmax[
                            model.model.joints[model.model.getJointId(name)].idx_v
                        ]
                    ),
                    "motion_weight": float(
                        solver.weights[
                            model.model.joints[model.model.getJointId(name)].idx_v
                        ]
                    ),
                }
                for name in (
                    "joint_mobile_forward",
                    "joint_mobile_side",
                    "joint_mobile_yaw",
                )
            ],
            "excluded_pairs": solver.excluded_pairs,
            "door_pose": door.data.root_link_pose_w.torch[0].cpu().tolist(),
        }
        (args.output / "report.json").write_text(json.dumps(report, indent=2))
        print(
            "RESULT",
            json.dumps(
                {
                    "phase": phase,
                    "failure": fail,
                    "door_pose": report["door_pose"],
                    "alignment": errors,
                }
            ),
            flush=True,
        )
        return 0 if fail is None else 1

    exit_status = 1
    try:
        exit_status = main()
    except Exception:
        import traceback

        traceback.print_exc()
        if args.output.is_dir():
            (args.output / "exception.txt").write_text(traceback.format_exc())
        raise
    finally:
        app.close(exit_code=exit_status)
    raise SystemExit(exit_status)


if __name__ == "__main__":
    main()
