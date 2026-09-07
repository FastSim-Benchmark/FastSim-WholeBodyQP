"""Inspect G2 frames and gripper collision bounds without starting Isaac."""


def main():
    import argparse
    import json
    from pathlib import Path

    import numpy as np

    from .preset import create_robot

    parser = argparse.ArgumentParser()
    parser.add_argument("--asset-root", type=Path, required=True)
    args = parser.parse_args()
    robot = create_robot(args.asset_root)
    print(json.dumps(robot.inventory(), indent=2))
    for name in [
        "mobile_base_link",
        "body_link5",
        "right_gripper_center",
        "left_gripper_center",
        "gripper_r_left_support_link",
        "gripper_r_right_support_link",
    ]:
        pose = robot.pose(name)
        print(name, "position", pose.translation, "rotation", pose.rotation.tolist())
    ee_inv = robot.pose("right_gripper_center").inverse()
    for i, obj in enumerate(robot.geometry.geometryObjects):
        if "gripper_r" in obj.name:
            local = ee_inv * robot.geom_data.oMg[i]
            obj.geometry.computeLocalAABB()
            aabb = obj.geometry.aabb_local
            corners = np.array(
                [
                    [x, y, z]
                    for x in (aabb.min_[0], aabb.max_[0])
                    for y in (aabb.min_[1], aabb.max_[1])
                    for z in (aabb.min_[2], aabb.max_[2])
                ]
            )
            corners = corners @ local.rotation.T + local.translation
            print(obj.name, "tool_bounds", corners.min(0), corners.max(0))


if __name__ == "__main__":
    main()
