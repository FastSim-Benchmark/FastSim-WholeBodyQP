"""Small original robot fixtures: the default suite needs no G2 assets."""

import pytest

from fastsim_wholebody_qp import RobotModel


@pytest.fixture
def tiny_robot(tmp_path):
    urdf = tmp_path / "robot.urdf"
    urdf.write_text("""<robot name="synthetic_mobile_tool">
      <link name="world"/><link name="carriage"/>
      <link name="tool"><collision><geometry><sphere radius="0.04"/></geometry></collision></link>
      <joint name="base_x" type="prismatic"><parent link="world"/><child link="carriage"/>
        <axis xyz="1 0 0"/><limit lower="-1" upper="1" effort="10" velocity="0.5"/></joint>
      <joint name="arm_x" type="prismatic"><parent link="carriage"/><child link="tool"/>
        <axis xyz="1 0 0"/><limit lower="-0.8" upper="0.8" effort="10" velocity="0.3"/></joint>
    </robot>""")
    return RobotModel(urdf, "tool")
