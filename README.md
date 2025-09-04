# Experiment 930: QGPO + Diffusion Policy 集成 Timeloop（Eyeriss 起步）

本项目目标：使用QGPO算法的扩散策略模型（Diffusion Policy），将Soter中Eyeriss架构的策略I/O与Timeloop交互流程对齐，形成“配置→映射→Timeloop评估→奖励→QGPO训练”的闭环。先以Eyeriss的 in_config 与 `TensorComputations` 负载跑通，再扩展到其他架构。

## 环境与要求
- 必须在 Conda 环境 `rtl_pilot` 中运行。
- GPU 统一使用 `cuda:4`。
- Timeloop 版本以 `/root/Soter_v4/Soter_v4/timeloop-v2.0` 为准；本项目在调用 Timeloop 子进程时，会“每次调用”显式注入：
  - `PATH=/root/Soter_v4/Soter_v4/timeloop-v2.0/bin:$PATH`
  - `LD_LIBRARY_PATH=/root/Soter_v4/Soter_v4/timeloop-v2.0/lib:$LD_LIBRARY_PATH`

无需全局修改环境变量，也无需手动导出。若不在 `rtl_pilot` 环境下运行将报错提示。

## 目录结构
```
experiment930/
  adapters/
    soter_eyeriss_input.py      # 将 Eyeriss + TensorComputations 输入对齐为策略输入
    soter_eyeriss_output.py     # 将 Diffusion Policy 动作转为 mapping.yaml（Timeloop可消费）
  runner/
    timeloop_runner.py          # Timeloop 调用封装（含 rtl_pilot 环境注入、非零指标保障）
  reward/
    reward_fn.py                # 指标→标量奖励（默认使用 EDP, 支持加权项）
  data/
    pretrain_builder.py         # 枚举 arch×problem 生成行为策略监督数据
  config/
    eyeriss_dp_config.py        # 统一配置（device、超时、重试、权重等）
  train/
    train_eyeriss_dp.py         # 端到端训练（预训练→能量引导→评估）
  scripts/
    run_train.sh                # 便捷运行脚本（激活环境→运行训练）
  README.md
```

## 运行前置
- 确认以下路径存在：
  - `/root/Soter_v4/Soter_v4/Soter/SpatialAccelerators/Eyeriss`
  - `/root/Soter_v4/Soter_v4/Soter/TensorComputations`
  - `GenerativeRL` 库（含 `grl/algorithms/qgpo.py`）

## 最小验证（建议）
1. 在 `rtl_pilot` 环境中：
   ```bash
   conda activate rtl_pilot
   cd /root/GRL-tensortuing/experiment930
   bash scripts/run_train.sh
   ```
2. 观察日志应包含：
   - 设备 `cuda:4`
   - Timeloop 可执行路径校验通过
   - 每次调用 Timeloop 的 `latency/energy/area/edp` 非零有效值

## 奖励函数
- 默认使用 EDP 最小化：`reward = - normalize(energy * latency)`。
- 支持 `alpha*latency + beta*energy + gamma*area` 的加权形式（在 `config/eyeriss_dp_config.py` 配置）。

## 说明
- 行为策略预训练样本规模 = `Eyeriss arch 数 × TensorComputations problem 数`。根据数据规模动态设置扩散模型宽度/深度，平衡性能与稳定性。
- 本项目尽量复用已安装包，避免修改服务器环境。所有 Timeloop 环境变量均在 Python 子进程层注入，确保不同 shell/会话下结果一致。 