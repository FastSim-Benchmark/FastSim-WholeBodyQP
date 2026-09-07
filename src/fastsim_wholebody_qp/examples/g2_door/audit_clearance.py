"""Offline audit of both arms and grippers against actual USD visual meshes."""


def main():
    import argparse
    import json
    from pathlib import Path

    import coal
    import numpy as np
    import pinocchio as pin
    from pxr import Usd, UsdGeom

    parser = argparse.ArgumentParser()
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    from fastsim_wholebody_qp.model import distance, transform

    from .preset import create_robot
    from .scene import GRASP_ROTATION, TOOL_LOCAL, door_obstacles
    from .state import pose_from_xyzw

    robot = create_robot(args.asset_root)
    stage = Usd.Stage.Open(
        str(args.asset_root / "assets/g2_crsb_swiftpicker/usd/g2_crsB_swiftpicker.usda")
    )
    cache = UsdGeom.XformCache()
    meshes = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        path = str(prim.GetPath())
        fields = path.strip("/").split("/")
        if len(fields) < 3 or not fields[1].startswith(
            ("arm_r_link", "arm_l_link", "gripper_r_", "gripper_l_")
        ):
            continue
        if fields[2] != "visuals":
            continue
        body = stage.GetPrimAtPath("/" + "/".join(fields[:2]))
        matrix = np.array(cache.ComputeRelativeTransform(prim, body)[0])
        mesh = UsdGeom.Mesh(prim)
        vertices = np.array(mesh.GetPointsAttr().Get(), dtype=float)
        vertices = np.c_[vertices, np.ones(len(vertices))] @ matrix
        faces = np.array(mesh.GetFaceVertexIndicesAttr().Get(), dtype=int)
        counts = np.array(mesh.GetFaceVertexCountsAttr().Get(), dtype=int)
        if not np.all(counts == 3):
            raise RuntimeError(f"Non-triangulated visual mesh: {path}")
        points = coal.StdVec_Vec3s()
        triangles = coal.StdVec_Triangle()
        points.extend([p[:3] for p in vertices])
        triangles.extend([coal.Triangle(*map(int, t)) for t in faces.reshape(-1, 3)])
        geometry = coal.BVHModelOBBRSS()
        geometry.beginModel(len(triangles), len(points))
        geometry.addSubModel(points, triangles)
        geometry.endModel()
        meshes.append((fields[1], geometry, path, len(triangles)))
    print(
        "USD visual meshes",
        len(meshes),
        "triangles",
        sum(x[3] for x in meshes),
        flush=True,
    )

    if not meshes:
        raise ValueError("No arm/gripper visual meshes found in the G2 USD")
    trace = json.loads((args.run / "trace.json").read_text())
    if not trace:
        raise ValueError("Trace must contain measured states")
    minimums = {}
    collisions = []
    sample_minimums = []
    for index, row in enumerate(trace):
        q = robot.configuration(row["joints"])
        robot.update(q)
        # The logged error is log(current_tool^-1 * door_pose * grasp_frame).
        # Invert that relationship to recover the actual measured door pose.
        if "door_pose" in row:
            dpose = pose_from_xyzw(row["door_pose"])
        else:
            dpose = (
                robot.pose("right_gripper_center")
                * pin.exp6(np.array(row["tool_error"]))
                * pin.SE3(GRASP_ROTATION, TOOL_LOCAL).inverse()
            )
        obstacles = door_obstacles(dpose)
        current_min = {"planning": np.inf, "visual": np.inf}
        for kind, items in (
            (
                "visual",
                [
                    (name, shape, robot.pose(name), path)
                    for name, shape, path, _ in meshes
                ],
            ),
            (
                "planning",
                [
                    (
                        robot.model.frames[obj.parentFrame].name,
                        obj.geometry,
                        robot.geom_data.oMg[i],
                        obj.name,
                    )
                    for i, obj in enumerate(robot.geometry.geometryObjects)
                    if robot.model.frames[obj.parentFrame].name.startswith(
                        ("arm_r_link", "arm_l_link", "gripper_r_", "gripper_l_")
                    )
                ],
            ),
        ):
            for name, shape, pose, source in items:
                for obstacle in obstacles:
                    if name in obstacle.allowed_frames:
                        continue
                    d, p1, p2 = distance(shape, pose, obstacle.shape, obstacle.pose)
                    key = f"{kind}:{name}:{obstacle.name}"
                    current_min[kind] = min(current_min[kind], d)
                    if key not in minimums or d < minimums[key]["distance_m"]:
                        minimums[key] = {
                            "distance_m": d,
                            "time_s": row["time"],
                            "robot_point": p1.tolist(),
                            "door_point": p2.tolist(),
                            "source": source,
                        }
                    if d <= 1e-7:
                        result = coal.CollisionResult()
                        hit = coal.collide(
                            shape,
                            transform(pose),
                            obstacle.shape,
                            transform(obstacle.pose),
                            coal.CollisionRequest(),
                            result,
                        )
                        if hit:
                            collisions.append(
                                {"key": key, "time_s": row["time"], "distance_m": d}
                            )
        sample_minimums.append({"time_s": row["time"], **current_min})
        if index % 400 == 0:
            print(
                "SAMPLE",
                index,
                "of",
                len(trace),
                "gaps",
                current_min,
                "hits",
                len(collisions),
                flush=True,
            )

    report = {
        "samples": len(trace),
        "sample_interval_s": 1 / 120,
        "scope": "Both arms and grippers versus every door part; only two right pads versus handle excluded",
        "usd_visual_meshes": len(meshes),
        "usd_visual_triangles": sum(x[3] for x in meshes),
        "minimums": minimums,
        "surface_intersections": collisions,
        "contact_max_N": {
            name: max(row["door_contact_forces"][name] for row in trace)
            for name in trace[0]["door_contact_forces"]
        },
    }
    (args.run / "door_clearance_audit.json").write_text(json.dumps(report, indent=2))
    (args.run / "door_clearance_samples.json").write_text(json.dumps(sample_minimums))
    for kind in ("planning", "visual"):
        entries = sorted(
            (
                (value["distance_m"], key, value["time_s"])
                for key, value in minimums.items()
                if key.startswith(kind)
            )
        )
        print(kind, "closest", entries[:8], flush=True)
    print("INTERSECTIONS", len(collisions), flush=True)

    raise SystemExit(1 if collisions else 0)


if __name__ == "__main__":
    main()
