# FastSim WholeBodyQP

当前本地姿态跟踪试验将框架旋转代价从 2 提高到 4，位置代价仍为 8，所有硬约束不变。
这会改变全部框架位姿目标（含移动位姿目标）的平移/旋转折中，不影响轴向抓握或纯点目标。
本次试验需要重新进行物理验证，不能沿用之前的开门成功率。

OSQP 步骤被拒绝时会输出 `QP_REJECTION` 警告，包含迭代次数和至多八条单独无法
满足的约束：其所需下界超过当前关节速度界内能达到的最大值。碰撞约束会标明几何对、
实测距离、安全距离，以及下界中的障碍物法向速度项和间距修正项。
没有单条冲突不代表整体可行，多条约束仍可能相互冲突。诊断不会放宽边界或接受被拒绝的
解；最近的几何对本身也不能证明失败原因。

固定多末端模型可使用 `RobotModel(urdf, tool_frames=("left_ee", "right_ee"))` 构造，
不必指定默认 `tool_frame`。通过
`solver.step(q, obstacles=obstacles, frame_targets={frame: target})` 同时约束一个或
多个末端；目标为 `SE3`、`PoseTarget` 或 `AxialGraspTarget`，也可只使用 `point_tasks` 位置目标。
末端及 Pink 目标对象只注册一次。未指定目标的手臂仍保留碰撞几何。

0.2.2 版本新增可选速度前馈：`PoseTarget(pose, twist)` 的线／角速度在与位姿相同的
模型坐标中表达，线速度对应目标位姿原点；`AxialGraspTarget.point_velocity` 对应目标
接触点速度。两者默认均为零；裸 `SE3`、原轴向目标调用与 `PointTarget.velocity`
保持原数值行为。它们仍是加权跟踪任务，碰撞、捕获锁定与关节硬界保留原优先级。
[目标导数](docs/api.zh-CN.md#移动位姿与接触点参考)说明坐标转换及其与严格任务层级的区别。

`set_held_positions({joint: captured_position})` 保持捕获位置，直到显式替换或用 `{}`
释放。速度约束使下一积分步保持该位置，连续关节使用最短角差修正。锁定与速度或
碰撞约束冲突时返回失败，`joint_targets` 不能覆盖锁定。使用 `fixed_workspace=True`
时，切换末端目标、锁定和限速保持同一 OSQP 实例和关节维度。配置只在执行之间修改，
由调用方串行化访问。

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

要在不同运动模式中复用同一个原生实例，构造时设置 `fixed_workspace=True` 和
`obstacle_capacity`，随后在两次执行之间调用
`configure_motion(joint_motion=..., tool_frame=...)`。关节权重现在表达独立于速度
限制的 SI 运动代价；旧的按速度归一化权重需要重新验证。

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

复合开门使用**右手拉门，左手浅探并从内侧推门**。
`--handoff sync` 在拉门时同步靠近门缝，`--handoff sequential` 先拉门再探手。
保持现有门轴、把手和正角度开门方向，右手顺着门板向机器人右侧运动。
每次复合运行均带固定的两侧立柱、上横梁及下槛；
物理碰撞体与 QP 障碍共用 `FramedDoor` 几何。门框不随门板转动，任何阶段都不允许接触。
四个门框部件各自记录机器人接触力，超过 1 N 立即终止运行。
独立验收要求门框几何正确、四个部件观测齐全、模型净空至少 10 mm，且没有门框接触。

在下方命令中加入
`--handoff sync --grasp-mode fixed --insert-depth 0.05 --steps 19200`。
交接由实测内侧区域与接触驱动，不标注拉转推的临界角度。左手保持接近初始手高
（限制在把手附近的可用高度带），沿门板尺寸生成的短路径靠近自由边。指垫浅探进入
可用内侧区域后，右手保持实测姿态，左手轻触门板。接触力超过 0.1 N 即张开右夹爪；
确认右手释放后，左手推门与右手四秒五次平滑曲线退让同时进行，不再等退让到终点。

左手仍为不约束朝向的单点任务。期望速度以最多 0.08 m/s² 渐变，接近阶段目标限速
0.06 m/s，接触及推门阶段目标限速 0.02 m/s。这些是平滑任务请求，不是物理手速的
硬边界；完整手部、手臂及门框仍由同一个 QP 避碰。拉门在两秒内渐进启动，最终开度
容差仍为 0.005 rad。完成必须有实测推力、其后至少 0.05 rad 的新增开度并达到目标；
单侧接触后允许被动铰链依靠惯性继续运动。

`--handoff sequential` 在实测自由边开口超过门框厚度加手部余量后才开始探手，
仍以接触决定交接。无需 `--handoff-angle` 参数。门板、门轴、门框、把手和机器人
几何仍必须已知；此示例由几何生成进入路径并选取接触位置，不包含未知门感知或全局
运动规划。达到目标角度仍未进入内侧，或阶段超时，都会明确失败。拉门及推门各有
40 秒仿真时间，接触及释放阶段各有 20 秒。

物理频率为 240 Hz，QP 控制为 120 Hz，录像为 30 fps。增加步数预算只增加允许的
仿真时长，不会提高控制频率。平滑作用于求解前的任务请求，不在求解后修改已满足
碰撞约束的速度。实际墙钟控制耗时另外记录，不代表已经具备实时 120 Hz 性能。

不能与 `--secondary-ee` 或禁用避碰实验组合。不传 `--handoff` 时仍运行原单手右臂实验。
历史 `handoff-sync-*`、`left-pull-framed-*` 和 `right-pull-same-swing-*` 录制使用
旧几何或旧任务策略，应使用其记录的代码版本审计。当前报告记录
`handoff_policy=geometry_contact_v2`。

之前的固定角度实验暴露了三类不同问题：夹爪模型与物理位置偏差（7.09 mm，超过
2 mm 标准）、双指垫接触不连续（拉门采样中同时受力占 64.4%），以及已有可用门缝
或接触却被阶段门限卡住。这些开发试跑不能估计统计失败率。本次几何交接处理阶段
时机和目标突变，未修复物理夹爪模型，也不代表抓取鲁棒性已通过验收。

运行 `geometry-handoff-20260909-01` 在 39.35 秒仿真时间达到 49.73°，模型最小
门框净空为 20.1 mm，实测门框及非预期门板接触为零。17.94° 时已进入内侧区域，
17.98° 时实测接触触发释放，19.27° 时确认夹爪释放并同时推门和退让。拉门期间，
按实测关节重建的左指垫速度峰值相对 `right-pull-same-swing-20260909-04` 从
1.463 降至 0.058 m/s。新录像为 30 fps，速度证据见输出目录中的
`speed-comparison.png` 和 `smoothing-comparison.json`。最终的最小探入深度边界
修正已用全部策略观测重放，阶段及任务速度完全一致。100 项测试、Ruff 检查及构建
通过。物理验收仍未通过双指垫预紧力比例（两侧同时超过 1 N 占 62.7%）及模型位置
对齐（4.84 mm，门限 2 mm），交接和净空检查通过。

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

障碍集合需要变化时，可在构造 `WholeBodyQP` 时指定 `obstacle_capacity=N`。
求解器每步接受 0 到 `N` 个障碍，超过声明的障碍容量会明确拒绝。
矩阵按当前有效约束动态分配，保留全部自碰撞、环境碰撞、抓握锥和关节限制，
不存在固定的 63 行上限。同一容量内复用 OSQP，不足时扩容；连续 64 步使用率
不超过四分之一时缩容，最小容量为关节数加 16 行（不超过理论最大行数）。
扩缩容保留已接受的速度历史，约束行身份变化时清空对偶热启动。
此优化只改变存储，不改变目标函数和安全边界；重建时会有偶发的分配耗时。省略此参数时，保留初始障碍数量必须固定的原有约定。
调用方仍须在每步提供当前障碍的位姿与速度。

这是局部运动学控制器，硬约束作用于当前线性化 QP，并受数值容差影响。
**目前不能在数学上保证真实夹爪永远不会碰到门板。** 几何近似、离散控制、跟踪误差
和接触动力学尚未纳入这样的证明。核心不提供全局规划、力矩/力控制、视觉估计、
转动门锁、轮地运动分配或经过认证的紧急停止。

项目代码使用 MIT 许可证，第三方依赖和资产适用[各自条款](THIRD_PARTY_NOTICES.md)。

### 可选 CUDA 几何计算

安装 `gpu` extra（Warp 1.13），设置 `SolverConfig(geometry_backend="cuda")`。
默认仍为 CPU。CUDA 以 float64 批量计算保守包围球距离下界和碰撞相对雅可比矩阵；
输入凸体或三角网格的最近点仍由 CPU Coal 计算，Pinocchio/Pink 和动态精简 OSQP 仍在 CPU。
数值后端保持输入几何表示。缺少 CUDA/Warp 时明确失败。
数值后端不持有仿真器句柄，也不自行查询场景。

Mission 在 `wholebody_qp` profile 中指定 `config.geometry_backend: cuda`，
通过现有 `WholeBodyProblem` 传递实测状态、几何、变换、速度和接触豁免。
GPU 流和复用缓冲区归该后端所有，跨 Motion 重用，调用 `WholeBodyQP.close()`
或关闭 Mission 后端时释放。CPU 使用结果前同步该私有流。
缓冲区随工作量扩容，在关闭前保留峰值容量。

粗筛保留全部可能生效的碰撞对及每个障碍的精确最近距离（自碰撞距离维持原有的
激活邻域范围），只有保守下界确定无法影响二者时才跳过。
使用 `WHOLEBODY_QP_TEST_CUDA=1` 启用 CUDA 测试。小场景的传输和启动成本可能超过
计算收益，应按实际 profile 测量。`benchmarks/mission_geometry.py --assets G2_DIR
--trace TRACE --output REPORT` 通过 Mission 数值边界重放 G2 记录状态，
不等于实测 capture 或物理开门测试。

### GPU 可移植性与几何保真

`SolverConfig(geometry_backend="cuda", geometry_device="cuda:1")` 可指定可见设备。
省略 `geometry_device` 时使用 Warp 当前 CUDA 设备（`cuda`），不再固定设备 0。
编号属于当前进程，受 CUDA 可见性和容器限制影响。后端准备时固定所选设备，
所有缓冲区、流和内核启动均使用该设备；不可用或不支持时明确拒绝，不替换设备。

内核针对所选设备即时编译，没有 RTX 5090 或固定 SM 架构要求。
GPU 路径支持 NVIDIA CUDA，不支持 AMD/ROCm、Apple/Metal；无受支持 CUDA 的机器
可选 `cpu` 并省略设备字段，此路径不加载 Warp。当前实测仅覆盖 Linux x86-64、
Python 3.12、RTX 5090，不能据此宣称所有系统、显卡和驱动均通过验证。
Warp 1.13 的兼容范围见[官方矩阵](https://nvidia.github.io/warp/v1.13/user_guide/compatibility.html)。
应匹配 Warp wheel、驱动和显卡计算能力，不能仅按本机 CUDA toolkit 版本判断。

Mission 对捕获的 `TRIANGLE_MESH` 保留三角 BVH，只对声明为 `CONVEX_MESH` 的资源
构造凸体。BVH 包围体仅用于筛选查询，不作为实心障碍。机器人 URDF 的碰撞 mesh
仍使用既有的逐 link 凸体模型。如果上游已经只提供凸包或盒子，不能恢复丢失的空腔。
三角查询表达表面与局部相交，不是任意非封闭资产的全局内外判定；碰撞法向不明确时
拒绝求解。实际 mesh 表示的物理闭环安全与性能仍需重新验证。
