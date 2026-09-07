# Dependencies and assets

The implementation calls the public Python APIs of Pinocchio (`pin`), Coal,
Pink (`pin-pink`), OSQP, NumPy and SciPy. These are separately installed packages;
their source is not vendored here and their own licenses apply. See each installed
distribution's license metadata for the applicable version.

The optional G2 example uses separately installed Isaac Lab / Isaac Sim, PyTorch,
OpenUSD, ImageIO, Matplotlib and ffmpeg. NVIDIA software and G2 URDF/USD/mesh assets
are not included or relicensed by this repository. Users must obtain the external
assets and simulator under their respective terms. The bundled joint-position
preset and procedural door are task configuration, not robot mesh assets.

This project packages the G2 whole-body door QP prototype developed in
FastSim-Demo as an independent library. It does not copy implementation code
from Pinocchio, Coal, Pink, OSQP, Lula, cuRobo, mc_rtc or protected simulator layers.

中文：本库通过公开 API 使用上述依赖，不内置其实现源码；依赖适用各自许可证。
Isaac Lab / Isaac Sim 与 G2 的 URDF、USD 和网格资产由使用者另行取得，本库不包含、
不重新授权这些资产。内置数据仅为任务关节姿态和程序化门配置。此项目将
FastSim-Demo 中开发的 G2 开门 QP 原型整理为独立库，不复制第三方求解器或受保护
仿真底层的实现。
