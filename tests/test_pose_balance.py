"""A coupled wrist must balance position progress with retained attitude."""

import numpy as np
import pinocchio as pin

from fastsim_wholebody_qp import RobotModel, WholeBodyQP


def test_coupled_pose_limits_tilt_while_making_translation_progress(tmp_path):
    path = tmp_path / "coupled.urdf"
    path.write_text("""<robot name="coupled">
      <link name="world"/><link name="arm"/>
      <link name="tool"><collision><geometry><sphere radius="0.02"/></geometry></collision></link>
      <joint name="wrist" type="revolute"><parent link="world"/><child link="arm"/>
        <axis xyz="0 0 1"/><limit lower="-1" upper="1" effort="10" velocity="1"/></joint>
      <joint name="tcp" type="fixed"><parent link="arm"/><child link="tool"/>
        <origin xyz="1 0 0"/></joint></robot>""")
    robot = RobotModel(path, "tool")
    solver = WholeBodyQP(robot, 0)
    q = robot.q0.copy()
    # One rotation cannot exactly translate the tool while keeping its attitude.
    target = pin.SE3(np.eye(3), np.array([np.cos(0.1), np.sin(0.1), 0.0]))
    for _ in range(100):
        result = solver.step(q, target, [])
        assert result.velocity is not None
        assert np.max(np.abs(result.velocity)) <= 1.0
        q = pin.integrate(robot.model, q, result.velocity * solver.dt)
    robot.update(q)
    actual = robot.pose("tool")
    assert np.linalg.norm(pin.log3(actual.rotation)) < 0.085
    assert np.linalg.norm(actual.translation - target.translation) < 0.03
