在 experiment829 下按你的原则把 Timeloop 与 QGPO 强化学习算法打通，并从 Soter 项目获取数据集与处理方法。手册以“模块划分 + 数据/调用链路 + 接口约定 + 关键注意事项”的方式组织，确保后续代码实现时能直接按图施工。

一. 总体原则与目标

原则
仅在已有代码基础上进行合理修改与组合：
扩散模型架构与扩散过程实现、policy model 训练：来自 GenerativeRL 项目，不重写扩散与 QGPO 的基础架构，仅在训练环中改造奖励来源和采样接口。
数据集来源与处理流程：来自 Soter 项目，借鉴其 SpatialAccelerators、TensorComputations 的维度约定及数据预处理，不重造轮子。
奖励函数基于 Timeloop 真正的硬件性能指标：借鉴 Soter 与 Timeloop 的交互方式，统一 EDP、Cycles、Energy 等指标，形成适配 QGPO 的奖励。
落地目标
将 QGPO 的环境奖励来源从“伪/合成”切换为“Timeloop 仿真返回的真实性能指标”，以满足“基于真实硬件指标进行训练”的需求。
数据集从 Soter Benchmarks 中读取层参数，构成状态/条件输入；扩散模型输出映射动作（mapping program）的参数，交给 Timeloop。
新方案以独立文件夹形式放置在 experiment829 下，与原项目隔离且命名清晰。
二. 目录与模块划分 建议新建独立方案目录：

方案目录
timeloop_qgpo_integration
config/ 配置模块
config.yaml
统一管理数据集路径、使用的 Soter Accelerator 类型、Timeloop 目标（edp/latency/energy）、并行与超时、训练超参、奖励各权重。
data/ 数据处理模块
dataset_processor.py
复用/借鉴 Soter Benchmarks 层参数的结构，按 Soter 的问题维度约定（C,K,N,P,Q,R,S 等）预处理、归一化与反归一化。
reward/ 奖励模块
奖励计算器（Timeloop 奖励桥接器）
功能：把“扩散模型/策略输出的 mapping 动作 + 层维度”转换为 Timeloop 可执行的 program，调用 Timeloop 仿真，解析性能指标，映射为奖励值。
包含：单样本评估 + 批量并行评估、异常与超时兜底、指标统计与可视化接口。
README 与运行脚本
README.md
简单运行脚本（可选）用于直接调用训练或调试评估。
三. 复用的上游代码与接口定位

GenerativeRL（扩散模型与 QGPO）
能量条件扩散模型与能量引导逻辑：
energy_conditional_diffusion_model.py
复用 EnergyGuidance（能量引导）与 EnergyConditionalDiffusionModel（支持 score/data/velocity/noise 等多种预测头）机制，保留扩散过程与能量引导的接口能力。我们不更改其扩散内核，只把“能量函数/引导项”接入到真实奖励或 Q 值相关的估计。
QGPO 算法训练循环（位于 qgpo.py，对 Q 网络、能量引导损失、训练循环、评估与 checkpoint 的逻辑进行适配）
保留 Q 值训练过程（Q 损失、target 更新等），只把奖励端改成 Timeloop 指标驱动。
Soter（数据集与 Timeloop 交互）
主入口与工作负载/层加载方法：
main.py
程序调优器（ProgramTransformer + Tuner）：映射空间、掩码、缓冲区约束的参考实现
program_tuner.py
Timeloop 交互与执行
cost_model.py
Timeloop 类：加载 arch/problem/mapspace/sparse，运行仿真，解析 Cycles/Energy，计算适应度 judge。
SpatialAccelerators、Benchmarks
SpatialAccelerators
Benchmarks
四. 数据流与调用链路（从状态到奖励）

- Step 1: 加载数据集层定义（状态）
从 Soter Benchmarks 读取具体 workload 的 layers.yaml 和对应的单层 yaml（cnn-layer 类型），构造每个样本的层维度向量 state。例如 [C, K, N, P, Q, R, S, H/W/stride/dilation 等]，按 Soter 的 dim2note 顺序对齐。
- Step 2: 条件扩散模型输入
QGPO 的策略/扩散模型以层维度作为条件输入（conditioning）。保持 GenerativeRL 的条件接口不变，仅替换数据来源为 Soter 处理过的张量。
- Step 3: 扩散采样输出动作（mapping program 参数）
策略模型输出一个动作向量，代表映射程序的“循环顺序 + 时间/空间瓦片尺寸”等参数。动作需映射为 Soter Timeloop 可接受的 program 矩阵（详见第五节“动作编码与 program 构造”）。
- Step 4: Timeloop 仿真（性能指标）
  - 使用 Soter 的 Timeloop 包装类，给定 arch.yaml / mapspace.yaml / sparse.yaml 与 problem 维度，调用仿真；解析返回 Cycles、Energy 等。
- Step 5: 奖励映射
  - 根据配置选择优化目标（EDP/Latency/Energy），将 Timeloop 指标转换为奖励，建议负对数缩放与归一化、无效或超时映射为强罚值。返回给 QGPO 算法作为即时回报。
- Step 6: QGPO 更新
  - Q 网络按原有训练循环计算损失与目标网络更新；扩散模型的能量引导可选绑定到 Q 值或奖励势函数，细节见第七节。
五. 动作编码与 program 构造（与 Soter 对齐）

- 参考对象
  - Soter 的映射空间与约束主要在 `program_tuner.py` 的 Tuner.exploration/analysis 中体现；Timeloop 的维度与层次缓冲在 `cost_model.py` 内部读取 arch/mapspace/sparse/problem 得出。
- 目标
  - 将策略输出的一维动作向量还原为 Timeloop 可消费的 program（二维矩阵）。每一行对应特定 buffer level + step（循环维度展开步骤），列包含：
    - 维度顺序（order）
    - 时间瓦片 prime 分解向量
    - 空间瓦片 prime 分解向量
- 关键约束
  - 维度顺序必须是合法置换/索引（建议用取模到可用维度集合）。
  - 瓦片尺寸应受剩余 buffer 容量的限制，需在构造 program 前通过 Soter 的分析函数（或 Timeloop dim 与 buffer info）得到每层级可行最大瓦片；超出时裁剪。
  - 空间瓦片通常小于时间瓦片，且空间并行度要与 PE array 尺寸兼容。
- 实施策略
  - 获取以下信息用于约束：
    - dim2note（Timeloop 维度顺序符号表）
    - num_buffer_levels（缓冲层数）
    - num_primes（Soter 中对循环分解常用的素数个数）
    - 每层级 step 数（等于参与映射的循环维度个数）
  - 动作向量布局建议：
    - 对每个 level × step：
      - 1 个整数：order 索引（mod 步数）
      - num_primes 个整数：temporal tiles（裁剪到 [0, max_tile[level, step]]）
      - num_primes 个整数：spatial tiles（裁剪到 [0, max_spatial[level, step]]）
  - 程序矩阵 program 形状：
    - 行数 = num_buffer_levels × steps_per_level
    - 列数 = 1 + num_primes + num_primes
  - 转换后调用 Soter Timeloop 包装执行。
六. Timeloop 奖励函数设计

- 性能指标来源
  - 使用 `cost_model.py` 中的 Timeloop 类，沿用其 arch/problem/map/sparse 的组织方法、并发执行与结果解析。
  - 优先使用 Soter 已有的结果解析逻辑（run_config / judge）来得到 Cycles、Energy 与 EDP 的一致性定义。
- 奖励标量化建议
  - 主目标：primary_objective ∈ {edp, latency, energy}
  - 标准化/缩放：对正值指标采用 -log10 以压缩量级，使训练梯度更稳定。
  - 总奖励：R = w_perf * r_perf + w_valid * r_valid + w_div * r_div
    - r_perf：按 primary_objective 从 {edp, cycles, energy} 选取并取 -log10
    - r_valid：合法映射给正奖励（如 +1），非法或超时按配置给予强惩罚（如 -10/-20）
    - r_div（可选）：滚动窗口内对 EDP 的相对标准差（std/mean），鼓励多样性探索，范围裁剪到 [0,1]
- 并行与鲁棒性
  - 并行评估：批次内用进程池并发调用 Timeloop；对每个样本设置 timeout，超时即刻返回“超时惩罚”，避免训练阻塞。
  - 异常处理：Timeloop 失败、无结果、非数值、资源溢出等，统一映射为 invalid/overflow/timeout 三类错误，对应不同惩罚强度，便于问题定位。
- 性能缓存（可选）
  - 映射到完全相同的 program 时可以命中缓存，减少重复仿真开销。键可为（layer_dims hash, program hash, accelerator）。
七. QGPO 训练循环的改造要点

- 接口改动点（不改动核心算法形态）
  - 在 qgpo.py 的训练过程中，产生候选动作后，不再用合成奖励，而是调用奖励模块：
    - 输入：batch 的 layer_dims 与 actions
    - 调用：批量评估 -> 返回奖励张量与性能指标 list
    - 用返回的奖励参与 Q 损失的计算（如 TD 目标、优势估计等，保留现有 QGPO 实现）
- 与能量引导扩散的衔接
  - `energy_conditional_diffusion_model.py` 中的 EnergyGuidance 可作为“势能”来引导采样：
    - 方案 A：把 -reward 或 -Q(s,a) 作为能量项 E(a|s)，从而在扩散采样时偏好更好的动作。
    - 方案 B：保留能量引导固定为 Q 学习的 target/critic 网络的能量估计，奖励只作用在 Q 损失，不直接参与扩散能量。
  - 折中建议：先用方案 B，确保训练稳定，再尝试 A 提升探索质量。
  - 调用频次控制
  - Timeloop 仿真昂贵，建议：
    - 每个训练 step 只对采样动作做一次仿真，不对回放中重复样本反复仿真。
    - 引入“延迟目标更新/多步更新”，提高每次仿真带来的训练收益。
八. 数据集处理与维度对齐

- 来源与读取
  - Soter Benchmarks 的 layers.yaml 遍历层名，再读取每个层的 yaml（cnn-layer），抽取 C, K, N, P, Q, R, S, stride, dilation 等。
  - 层维度顺序必须与 Timeloop 的 dim2note 对齐（从 Timeloop 实例中取 dim2note 顺序，重排向量）。
- 归一化
  - 对常用维度用 log/标准化，避免大尺度梯度不稳定；保存 mean/std 以便反归一化和报告。
- 小样本泛化与分布覆盖
  - Workload 选择时建议覆盖不同网络（ResNet、MobileNet、BERT 的 CNN 子层等）以提高泛化。按层级随机抽样构建训练/验证拆分。
九. 配置与运行时参数

- config/config.yaml 关键项
  - 数据集：Soter 路径、workload 名、层选择策略（all/子集）
  - Timeloop：accelerator 类型（Eyeriss/Simba 等）、优化目标、并行度、超时、输出目录
  - QGPO：扩散模型类型、Q 网络超参、训练轮次/批大小/学习率、目标网络更新频率
  - 奖励：权重（performance/validity/diversity）、invalid/timeout/overflow 的惩罚值
- 多目标支持
  - 通过 weights 对 EDP/Latency/Energy 进行可切换或线性加权；默认 primary_objective 单目标，便于调试。
十. 训练与评估产物

- 训练日志
  - 每 step 记录 mean/std 奖励、有效率、Timeloop 指标统计（cycles/energy/edp 的均值/最优值）
- 检查点
  - 保存 Q 网络与扩散模型权重、最优 program 与其 Timeloop 报告摘要，便于复现实验。
- 报告
  - 生成 CSV 与 txt 概览（与 Soter 的 Ti- - meloop.txt/Timeloop.csv 风格兼容），便于对比不同设置下的收益。
十一. 关键注意事项与踩坑清单

- Timeloop 运行成本
  - 严控并行度与超时，优先小批量；逐步扩大训练规模。必要时引入缓存与离线评估。
- 维度顺序与单位一致性
  - 严格用 Timeloop 的 dim2note 顺序组织 problem 维度；stride/dilation 等单位与 Soter 保持一致，避免报错或无效映射。
- 资源约束与掩码
  - 瓦片大小必须受限于 buffer 容量与 PE 阵列规模；建议参考 `program_tuner.py` 中的 analysis/mask 逻辑，至少实现“裁剪 + 无效惩罚”双保险。
- 结果解析一致性
  - 优先重用 `cost_model.py` 中的解析与 judge 定义，避免自己重写导致口径不一致。
- 训练稳定性
  - 负对数缩放与归一化不可或缺；初期可降低多样性奖励权重，先稳住 Q 学习。
- 清理临时文件
  - Timeloop 会生成大量中间文件，训练过程中需定期清理临时目录，避免磁盘占满。
- 随机性与可复现
  - 固定随机种子、记录软件版本与配置；Timeloop 外部工具变更可能引入偏差。
十二. 实施顺序建议（落地路线图）

- 第 1 步：数据侧打通
  - 在 timeloop_qgpo_integration/data/ 下完成 Soter Benchmarks 读取与维度对齐，输出可供策略条件输入的张量。
- 第 2 步：Timeloop 奖励桥接器
  - 在 timeloop_qgpo_integration/reward/ 下实现奖励模块：动作→program 构造、仿真调用、结果解析、奖励映射、批量并行与超时处理。
- 第 3 步：QGPO 接口改造
  - 在 qgpo.py 中替换奖励来源为新奖励模块；保留 Q 损失与目标网络更新逻辑，确保训练可跑通小规模数据。
- 第 4 步：能量引导联动（可选增强）
  - 将 Q 值/奖励作为能量项引导扩散采样（先 B 后 A 的策略）。
- 第 5 步：评估与加速
  - 增加缓存、调并行度/超时，加入分布式或多机 Timeloop 调用（若资源允许）。
十三. 交付物与边界

- 交付物
  - 新方案目录结构、可运行的配置与数据加载、Timeloop 接口与奖励函数模块、QGPO 训练循环改造、日志与报告输出。
- 边界
  - 不修改 Timeloop 本体、不大改 Soter 的成本模型与映射空间定义；仅做适配与调用。
  - 不重写扩散内核与 QGPO 核心算法，仅在接口层对接奖励。