# FastSim WholeBodyQP

[English](README.md) · [API 与集成](docs/api.zh-CN.md) · [安全边界](docs/safety.zh-CN.md) · [G2 验证](docs/validation.zh-CN.md)

基于 Pinocchio、Coal、Pink、OSQP 的独立 CPU 全身速度级 QP。支持末端位姿跟踪，
以及允许绕把手轴自由转动的抓握点任务，同时约束模型自碰撞、运动障碍物、关节
位置与速度。`RevolutePath` 可绕任意已知铰轴解析生成圆弧目标，每次状态更新求一个
速度 QP，没有 MPC 预测时域。

本仓库负责求解器及完整的 G2 实体开门示例。核心不依赖 FastSim、UniRoboSim、
Isaac、cuRobo 或 Lula。Mission 的可选 `wholebody_qp` 适配器位于 FastSim-Plugins，
与 cuRobo、Lula 并列，不让本库反向依赖这些框架。

## 安装与测试

已验证 Linux x86-64、Conda `isaac6` 中的 Python 3.12。Pinocchio、Coal 及其原生
依赖使用 CPU wheel；其他 Python 版本与平台尚未验证。在已有 `isaac6` 中执行：

```bash
conda run -n isaac6 python -m pip install --no-build-isolation -c constraints-tested.txt -e '.[dev,recording]'
conda run -n isaac6 python -m pytest -q
conda run -n isaac6 python -m ruff check .
conda run -n isaac6 python -m ruff format --check .
conda run -n isaac6 python -m build --no-isolation
```

默认测试使用本项目创建的合成 URDF，不需要 GPU 或私有资产。未设置
`G2_ASSET_ROOT` 时会明确跳过 G2 模型测试。Isaac Lab / Isaac Sim 需另行安装，
核心安装不会下载仿真器。完整版本见[环境与验证](docs/validation.zh-CN.md)。

## 最小 API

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
q = robot.q0.copy()  # 实际控制时，每周期使用新的实测状态。
target = robot.pose("tool")
target.translation += np.array([0.05, 0.0, 0.0])
result = solver.step(q, target, obstacles=[])
if result.velocity is None:
    raise RuntimeError(result.status)  # 上层处理拒绝，不能继续执行该结果。
q_next = pin.integrate(robot.model, q, result.velocity * solver.dt)
```

示例关节名和工具帧必须与输入 URDF 一致。底盘坐标始终参与优化；增大正权重会降低
使用偏好，不会把速度限制设为零。[API 文档](docs/api.zh-CN.md)说明接触白名单、
圆弧、绕轴自由度、自碰撞排除和执行职责。

## 可选的第二 EE 目标

单手接口保持不变，需要另一只手追踪位置时，向同一个 QP 添加 `PointTarget`。
双手与底盘仍受全部碰撞约束：

```python
from fastsim_wholebody_qp import PointTarget

secondary = PointTarget("left_gripper_center", np.array([0.95, 0.1, 1.2]), weight=2.0)
result = solver.step(q, grasp_target, obstacles, point_tasks=(secondary,))
# 省略 point_tasks，即原来的简单单手版。
```

第二工具的朝向自由。实测碰撞距离和障碍物相对速度限制靠近速度，不编写门角度阈值、
等待计时器或绕行中间点。这是局部控制器，可能停在局部极小值；门后目标不保证在门
打开时已经可达。`RevoluteMotion` 只根据实测门关节角度判断完成，不根据 EE 或预测状态。

G2 CLI 的 `--secondary-ee X Y Z` 添加世界坐标下的左工具位置目标，
`--secondary-weight 2` 设置权重；省略即单手版。`--opening-lookahead-rad 0.015`
控制开门目标超前量。两种模式都在实测门角度达标时结束，第二 EE 误差仅作为诊断输出。

## G2 实体开门

资产目录需已有 `assets/g2_crsb_swiftpicker/{urdf,usd,...}`。机器人网格与 USD
由外部提供，仓库只包含示例初始关节姿态及程序化门配置。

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

G2 保留全部 35 个有效速度坐标：45 个活动关节中有 10 个 mimic 从动关节，
`nq=39`。双臂、躯干、头部、夹爪主关节、虚拟底盘 x/y/yaw 和轮关节全部保留，
改变底盘权重不会关闭底盘。4 kg 门使用被动铰轴，两块接触垫通过摩擦抓住把手，
没有手门焊接或开门电机。默认 axial 模式在建立接触后跟踪把手中心，将轴倾斜
限制在 15° 内，同时允许手腕绕圆柱把手转动；它不允许任意 SO(3) 转动，也不保证
物理接触绝不滑动。

省略 `--obstacle` 为无额外障碍场景；`--grasp-mode fixed` 跟踪相对门的完整朝向；
`--base-weight 1` 降低底盘运动代价；`--angle 50` 设置目标开度；`--steps 7200`
为 30 秒仿真预算。输出目录必须是新目录。`--probe --steps 240` 只检查初始化。
`--obstacle --ablation-no-avoidance` 显式关闭避障进行反例实验，接触或穿透后停止，
预期返回非零退出码；用 `g2-door-qp-verify RUN --expect-collision` 验收反例。

输出包含视频、阶段及最终图片、实测状态与耗时记录、源码和资产文件摘要、运行报告、
独立验收及可选网格审计。QP 拒绝时保存问题矩阵，异常和步数耗尽均视为失败。
验收标准及仿真控制频率与真实耗时的区别见[验证文档](docs/validation.zh-CN.md)。

## 能力边界

这是局部运动学控制器，硬约束作用于当前线性化 QP，并受数值容差影响。
**目前不能在数学上保证真实夹爪永远不会碰到门板。** 几何近似、离散控制、跟踪误差
和接触动力学尚未纳入这样的证明。核心不提供全局规划、力矩/力控制、视觉估计、
转动门锁、轮地运动分配或经过认证的紧急停止。

项目代码使用 MIT 许可证，第三方依赖和资产适用[各自条款](THIRD_PARTY_NOTICES.md)。
