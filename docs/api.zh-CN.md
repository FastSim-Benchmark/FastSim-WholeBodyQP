# API 与集成

## 固定多 EE 模型

`RobotModel(urdf, tool_frames=(...))` 注册全部末端，不要求选择主手。可选 `tool_frame`
为现有位置参数调用指定默认工具。完整 URDF 关节空间和碰撞几何持续保留。
使用 `WholeBodyQP(..., fixed_workspace=True, obstacle_capacity=N)`，可在目标与约束
切换期间保持同一原生 OSQP 工作区。

`step(q, obstacles=..., frame_targets={frame: SE3_or_PoseTarget_or_AxialGraspTarget})` 同时指定一个
或多个已注册末端的目标。`point_tasks` 可对其他已注册末端添加方向自由的位置目标。
同一末端的重复目标会被拒绝，省略的末端没有笛卡尔目标约束。

`set_held_positions({joint: position})` 替换捕获的运动锁定，先验证再修改。锁定跨
控制步和 `reset` 保持，`{}` 释放锁定。约束使用 `(held - measured) / dt`，连续关节
使用最短角差。速度/位置边界或碰撞约束与锁定冲突时返回失败，不放松锁定。
`joint_targets` 不能覆盖锁定。调用方必须将这些修改及 `configure_motion` 与 `step`
串行化。速度为硬限制，加速度平滑仍是偏好。

[English](api.md)

## 职责与生命周期

`RobotModel` 持有 Pinocchio 模型和数据、关节名映射、mimic 关系及 Coal 碰撞几何。
输入 URDF、工具帧、可选初始关节位置和网格包目录；未指定的初始关节从零开始。
`configuration(measured_positions)` 要求全部独立关节状态，并构造 Pinocchio 的
`nq` 表示；`positions(q)` 同时解出 mimic 从动关节。距离单位为米，角度为弧度，
速度以秒为时间单位，位姿与障碍物速度必须位于同一世界坐标系。
支持固定根节点、独立关节为标量或连续关节的 URDF。底盘可由显式 x/y/yaw 关节链
表示；free-flyer 或 URDF planar 关节会被拒绝。

mimic 从动关节参与位姿与雅可比计算。QP 的位置/速度边界作用于降维后的独立坐标，
不会单独增加从动关节限位不等式，因此 URDF 主关节范围需要已经编码机构允许的耦合
运动范围。连续关节的 `positions(q)` 返回折回周期内的角度。

`WholeBodyQP(robot, obstacle_count, config=SolverConfig(...))` 创建持久 OSQP
稀疏结构和热启动状态，在一次执行中复用。每次 `step` 输入最新实测 `q`、目标和
障碍物。障碍位姿、速度与形状可以更新，数量必须固定；改变数量需重建求解器。
新一轮执行调用 `reset(posture=...)`。模型和求解器持有可变数据，同一实例不能并发调用。

成功时 `StepResult.velocity` 长度为 `model.nv`；求解状态必须为 solved、数值有限，
且组装后的不等式最大残差不超过 1e-4。失败返回 `velocity=None`，错误配置或输入
抛异常。`last_problem` 保存最近一次组装矩阵，用于诊断。结果包含各部分耗时、
最近几何对、激活约束数量、各障碍最小距离和自碰撞距离。远处自碰撞对会保守裁剪，
因此报告的是已查询对的最小距离；全部远离激活区时，不一定是全局最小值。
空集合或全部被豁免的集合可能报告无限距离。

调用方负责状态时间戳、接触建立、障碍跟踪、位置命令积分、伺服跟踪和 QP 拒绝后的
处置。拒绝后不能继续使用旧速度；机器人速度为零也不保证运动中的门不会撞上来。
G2 示例展示了重力环境下持续积分命令的方法，直接把 `measured_q + qdot*dt` 作为
无补偿位置目标可能导致负载下无法前进。核心不会下发机器人控制命令。

## 配置

`SolverConfig` 默认 `dt=0.01`、`safe_distance=0.015`、
`activation_distance=0.10`、`distance_gain=4.0`，另有默认 `JointMotion`、
按关节名覆盖的运动偏好和 `CollisionPolicy`。数值要求有限且为正，激活距离大于
安全间距，`dt * distance_gain <= 1`。这些检查不构成真实连续时间安全证明。

`JointMotion(speed_limit=0.7, weight=0.02, acceleration_scale=2.0)` 指定速度
上限、SI 运动代价和加速度平滑尺度。实际速度上限取该值与 URDF 限制的较小者。
增大底盘权重降低运动偏好，不删除自由度。加速度平滑是代价，不是硬约束；关节限位
接近增益为 `min(4, 1/dt)`。

运动偏好在 QP 正则项中使用 `diag(weight)`，不随速度限制变化。这替代了旧的
`weight / speed_limit**2` 归一化方式；此前调好的数值权重需要重新验证。
`configure_motion(joint_motion=..., tool_frame=...)` 在两次执行之间原位更新参数，
并重置速度历史和热启动状态。未指定的关节使用 `SolverConfig.default_motion`；
非法参数保留先前配置。

构造时传入 `fixed_workspace=True` 和明确的 `obstacle_capacity`，一次性分配允许的
最大约束行数。容量内的更新复用同一个 OSQP 实例，包括活动碰撞行数变化；超容量
明确拒绝。默认仍使用既有的紧凑容量分桶。

`CollisionPolicy(excluded_frame_pairs=(("frame_a", "frame_b"), ...))` 显式
排除机器人几何对。核心默认**不排除任何对**；同一帧的多个几何也可明确排除。
G2 预设单独定义并报告其相邻关节、夹爪内部机构排除规则，不应直接套到其他机器人。
修改策略需重建求解器，机器人模型及几何拓扑在实例生命周期内也应固定。

`Obstacle(name, shape, pose, linear_velocity, angular_velocity, allowed_frames)`
接收 Coal 形状和 Pinocchio SE3。速度用世界坐标轴表达，并对应**形状位姿原点**，
不能在原点不重合时直接使用物体质心速度：
`velocity_at(p) = linear_velocity + angular_velocity × (p - pose.translation)`。
名称必须唯一且不能为 `self`。接触白名单只豁免指定连杆与**该障碍物**；接触垫允许
碰把手，并不会豁免它与门板、支架的碰撞。未知帧名会被拒绝。每个机器人连杆单独
取凸包，不把整个夹爪封成一个凸包。

## 解析铰轴目标与自由绕轴抓握

```python
from fastsim_wholebody_qp import RevolutePath, AxialGraspTarget

path = RevolutePath(hinge_origin, unit_hinge_axis, initial_tool_pose)
target_pose = path.pose(angle)
world_twist_at_tool_origin = path.twist(angle, angular_rate)

# point、axis 为世界坐标；tool_point、tool_axis 为工具局部坐标。
grasp = AxialGraspTarget(
    point=handle_center,
    axis=unit_handle_axis,
    tool_point=local_grasp_point,
    tool_axis=local_unit_handle_axis,
    max_tilt=0.2617993878,
)
result = solver.step(q, grasp, obstacles)
```

完整 SE3 目标由 Pink 组装末端位姿及关节姿态代价。axial 目标使用三维抓握点、两个
有效轴对齐方向及硬倾斜锥约束。绕把手轴的转动不受抓握任务直接约束，但仍受姿态、
运动偏好和碰撞影响。轴具有方向，反向轴不被视为等价目标。`axis_rate` 表示单位
把手轴在世界坐标中的时间导数，默认为零；可选的 `point_velocity` 单独提供目标接触点速度前馈。
G2 示例通过略超前于实测门角度的目标推动开门。

## 移动位姿与接触点参考

0.2.2 版本在 `step` 原本接受裸 `SE3` 的位置接受
`PoseTarget(pose, twist=np.zeros(6))`，也包括 `frame_targets`。输入会复制并要求有限，
位姿须为合法刚体变换。速度顺序为 `[线速度x, 线速度y, 线速度z, 角速度x, 角速度y, 角速度z]`，
单位分别为米／秒与弧度／秒，在与位姿相同的共同模型坐标中表达。线速度对应
**目标位姿原点**，不是模型原点。例如：

```python
from fastsim_wholebody_qp import PoseTarget

target = PoseTarget(path.pose(angle), path.twist(angle, angular_rate))
result = solver.step(q, target, obstacles)
```

位姿与速度必须描述同一个参考。它们是软最小二乘请求，不是末端硬速度、严格／零空间
任务优先级、执行器命令或未来实测状态。原位置、速度、碰撞、捕获锁定及轴向锥形约束
的硬界保持不变；没有新增积分、调度、接触或进展语义。

现有 Pink 误差为 `e = log(C.inverse() * D)`，`C` 为当前位姿，`D` 为目标位姿；
对机器人的雅可比为 `J = -Jlog6(D.inverse() * C) * J_body`。目标原点速度只经
`diag(R_D.T, R_D.T)` 旋转为目标局部坐标，再得到目标对误差导数的贡献
`b = Jlog6(C.inverse() * D) * twist_body`。速度 QP 的线性项增加 `J.T * W**2 * b`，
反馈、Hessian 与原依赖误差的 LM 阻尼均保持不变。完整逆 SE3 adjoint 会再次偏移
已经由输入线速度明确指定的原点。裸 `SE3` 与零 twist 的 `PoseTarget` 走原数值路径。

`AxialGraspTarget` 在 `axis_rate` 后追加 `point_velocity=np.zeros(3)`，原位置参数仍然
有效。它是与 `point` 相同模型坐标中的目标点导数；`axis_rate` 仍是单位目标轴的导数，
不是角速度。原残差率使用 `4*error - concatenate(point_velocity, axis_rate)`。
对于偏离位姿原点的接触点，输入 `v_point = v_origin + omega × (R * local_point)`。
原零点速度前馈与 `PointTarget.velocity` 保持各自数值路径。

共同模型坐标转换由调用方负责。固定坐标变换仅旋转两部分速度，不把坐标平移叠加到
目标原点速度；移动模型坐标还需要相对基准速度项，仅有其位姿不能确定该导数。
不能推测缺失速度，也不能将已有位姿超前量产生的速度再叠加一次。

`joint_targets={"finger_leader": position_or_None}` 加入关节速度等式：向指定
位置闭合，或在物理接触后保持零速度。仅支持标量位置关节，不代表接触力模型。
G2 适配层保持另一只夹爪，并管理右夹爪各阶段。

## 适配与扩展

后续 Lula/cuRobo/FastSim 风格的适配器应将权威实测状态映射到本 API，并继续负责
执行。核心不导入仿真器或框架私有实现。G2 示例位于
`fastsim_wholebody_qp.examples.g2_door`，仅在显式运行时导入 Isaac，初始姿态由
本包提供。支持新机器人需要审查 URDF、工具及接触帧、权重和碰撞策略，随后进行
模型与物理对齐检查及场景验证。

G2 专用工具帧和夹爪几何边界清单可这样查看：

```bash
conda run -n isaac6 python -m fastsim_wholebody_qp.examples.g2_door.inspect_model \
  --asset-root "$G2_ASSET_ROOT"
```

## 第二 EE 与实测角度执行

`step(..., point_tasks=(PointTarget(frame, point, weight=2.0), ...))` 向原单手 QP
增加朝向自由的工具点目标。`point` 和可选 `velocity` 使用世界坐标，`local_point`
使用工具局部坐标，默认零；`gain` 默认 4。各目标必须使用不同的第二工具帧。
运动、姿态、主副任务均为加权代价，碰撞和关节不等式覆盖完整模型，不为副任务新增
碰撞豁免或门角度开关。省略或传空 `point_tasks` 保持单手行为。
`max_iterations` 设置有界正整数 OSQP 迭代预算，增加预算不会放宽残差或接受不精确解。

`RevoluteMotion(start_angle, target_angle, tolerance=0.005, lookahead=0.015)`
使用未折返的物理关节角度。`update(measured_angle, timestamp)` 拒绝非有限值、重复
或回退的时间戳，返回角度超前目标；`done` 只在实测角度沿目标方向达到或越过目标时
置为真，与可选第二任务无关。调用方仍负责超时、实际指令、取消和物理接触。G2 日志
将第二 EE 误差与门完成条件分别报告。
