指导如何使用 /root/Soter_v4/Soter_v4/Soter/SpatialAccelerators 与 /root/Soter_v4/Soter_v4/Soter/TensorComputations 的数据完成Timeloop-QGPO训练，并确保训练好的扩散策略模型（policy）在输入给定配置后，能够输出首先“合法”的硬件映射，其次“优秀”的硬件映射。

一、总体目标与系统结构

- 训练目标
  1. 训练一个扩散策略模型（policy，扩散模型）和一个价值评估模型（critic，Q网络）。
  2. 输入一组配置（空间加速器配置 + workload配置），policy输出一个硬件映射（mapping）。
  3. 将该映射交由Timeloop进行评估，返回性能指标（如latency、energy、area等），并转化为奖励，用于指导QGPO训练。
  4. 模型先学会输出“合法”映射，再逐步提升为“优秀”映射（高性能、低能耗等）。
- 代码结构建议（对现有工程的集成点）
  - 数据侧：实现一个数据处理器，解析 Soter_v4 的两个目录，产出“架构+算子”的样本对，并可生成Timeloop所需的输入。
  - 环境与奖励：在现有环境与奖励模块基础上，增强Timeloop输入构造与合法性检查、奖励整形。
  - 模型侧：沿用现有DiffusionPolicy与QGPOCritic，明确输入张量格式与归一化方案。
  - 训练侧：在训练脚本中接入新数据集与Timeloop评估结果，记录训练过程，保存检查点，完成评估。
二、数据集接入规范

- 数据来源路径
  - 加速器配置目录：/root/Soter_v4/Soter_v4/Soter/SpatialAccelerators
  - Workload配置目录：/root/Soter_v4/Soter_v4/Soter/TensorComputations
- 文件格式与解析
  - 预期为YAML或JSON（实际以目录内文件为准）。需要实现通用解析器：
    - parse_spatial_accelerator(file) -> arch_dict
      - 解析PE阵列规模、memory hierarchy（SRAM层次、容量、带宽、端口）、NoC/总线、compute array维度等结构参数。
      - 额外记录timeloop architecture所需字段映射（units、dataflows、constraints等）。
    - parse_tensor_computation(file) -> workload_dict
      - 解析算子类型（Conv/GEMM/Depthwise等）、张量维度（C, H, W, K, R, S, strides, padding等）、数据复用特征、循环嵌套结构。
      - 额外记录timeloop problem所需字段（instance、shape）。
- 样本构造
  - 将 arch_dict 与 workload_dict 组合为一个任务样本：sample = {arch, workload}
  - 训练/验证划分：以workload为主划分（防止泄漏），保持不同架构上有充分覆盖。
  - 批处理：batch内可以包含多对（arch, workload）。为Timeloop评估效率考虑，可采用小批次或分批评估。
- 数据缓存与一致性
  - 对大型目录进行索引缓存（如将文件路径与解析结果进行缓存），避免每次训练重复解析。
  - 对Timeloop运行结果做可选缓存（key为arch+workload+mapping摘要），加快训练时的评估速度。

三、状态空间与动作空间设计（输入输出格式定义）
- 状态向量 state
  - 架构特征向量 arch_feat：
    - PE阵列维度（如X, Y），NoC带宽/拓扑编码，SRAM层容量/带宽/读写端口数/能耗估计，DRAM带宽。
    - 将这些结构化字段flatten为定长向量，采用归一化（如min-max/对数缩放）。
  - Workload特征向量 workload_feat：
    - 算子类型one-hot，张量维度（N, C, H, W, K, R, S, stride, padding等），数据访问/复用潜力指标（可从形状推导）。
    - 同样进行归一化与定长化处理。
  - 历史与上下文 context（可选）：
    - 上一轮action摘要与Timeloop反馈（如上个mapping的性能、是否合法）。
    - 用于稳定训练与引导有效探索。
  - 最终 state_dim = dim(arch_feat) + dim(workload_feat) + dim(context)
  - 与现有环境/模型对齐：确保 state 的tensor维度与 `qgpo_timeloop.py` 初始化模型时的 state_dim 一致；若需要，扩展 `qgpo_env.py` 的 StateEncoder 以支持新特征。
- 动作向量 action（policy输出）
  - 映射构造要素：
    - 循环重排（order）：循环维度的排列顺序（固定维度集合的排列，需向量化表示）。
    - 时域tile（tile_size）：各循环维度的tile因子（正整数，受张量维度与资源约束限制）。
    - 并行度（parallel）：在各维度上的并行开关/强度（映射到PE阵列维度）。
    - 空域tile（spatial_tile）：为PE阵列维度的分配策略（将某些循环维度映射到PE维度）。
  - 向量化方案：
    - 采用固定维度顺序的One-hot/置换参数化（例如对每个loop维度输出一个ranking/logit，再通过排序或Gumbel-Softmax近似得到顺序）。
    - tile_size与parallel、spatial_tile为定长向量（每个循环维度对应一个槽位），数值型输出需归一化到(0,1)后再反归一化为整数/离散集合。
  - 合法性约束与修复（重要）：
    - 约束示例：tile_size必须整除或不超过该维度大小；并行度与PE阵列资源匹配；bandwidth/容量不超限。
    - 动作后处理（repair）：对不合法分量进行裁剪、投影或最近合法值修正，保证输出映射在Timeloop层面至少是“合法或可验证”的。
  - 与现有实现的衔接：
    - 之前已修正 encode_sequence 中list->float的问题；在新动作空间中，保持定长、数值型，避免传list且不做平均。必要时引入显式展开展平。

四、Timeloop集成与输入格式
- Timeloop输入的组成
  - Architecture：来自 arch_dict，转为timeloop的architecture.yaml结构。
  - Problem：来自 workload_dict，转为timeloop的problem.yaml（instance+shape）。
  - Mapping：由 action 生成的mapping.yaml，包括：
    - temporal mapping（loop nest + tile factors）
    - spatial mapping（which loop mapped to which PE dimension）
    - constraints（容量、带宽、buffering策略等）
- 映射生成器
  - 提供一个函数 generate_mapping_yaml(arch_dict, workload_dict, action) -> mapping_yaml_dict
  - 内部进行合法性检查：若发现非法（例如tile超维度、超过SRAM容量等），进行修复或回退到最近合法配置；无法修复则返回invalid标志。
- Timeloop执行与结果解析
  - run_timeloop(arch_yaml, problem_yaml, mapping_yaml) -> metrics
  - metrics提取：latency、energy、area、utilization、edp等；解析失败或非法直接返回标志/默认惩罚。
- 性能缓存（可选）
  - 使用(arch_hash, workload_hash, mapping_hash)作为key缓存结果，降低训练时反复评估成本。

五、奖励设计与转化（QGPO的关键）
- 奖励结构
  - 合法性优先：若映射非法或Timeloop失败，给予强负奖励 invalid_penalty（建议-1000~-10000，结合你现有默认-1000.0）。
  - 性能目标：组合多目标，如
    - r_perf = -alpha latency_norm - beta energy_norm - gamma*area_norm
    - 可选：使用EDP或性能+能耗的Pareto加权
  - 正则与稳定项：鼓励合理tile/并行分配避免极端值；惩罚资源超配临界。
- 归一化与尺度
  - 对Timeloop返回的原始指标做归一化（按批内、或按数据集统计范围/对数缩放），确保奖励幅值稳定。
  - 建议：对latency、energy做log/标准化，设置合理的alpha、beta。
- 训练早期的阶段策略
  - 先高比例提升“合法率”（较强invalid penalty + 映射修复），保证学会有效映射生成。
  - 再逐步加强性能奖励权重，提高“优秀度”。

六、模型与超参数建议
- Diffusion Policy（policy）
  - state_dim：由数据处理器与StateEncoder产出，必须在初始化一致。
  - action_dim：等于你定义的动作向量长度（置换参数化时按logit长度计算）。
  - 建议配置：
    - hidden_dim: 256~512
    - num_layers: 6~12
    - num_heads: 4~8（若Transformer式）
    - dropout: 0.0~0.1
    - num_timesteps: 1000（训练扩散步数）
    - num_sample_steps: 20~50（生成时步数）
    - guidance_scale: 1.0~3.0（可用critic/Q值引导采样）
    - temperature: 0.7~1.0
- Critic（Q网络）
  - 输入：state与action的拼接（或双塔后融合）
  - 建议配置：
    - hidden_dim: 256~512
    - num_layers: 4~8
    - architecture: MLP/Transformer-MLP混合
    - use_target_network: True, target_update_tau: 0.005~0.01
    - learning_rate: 1e-4~3e-4
- 训练超参数
  - 批大小：16~64（受Timeloop评估速度限制）
  - 学习率：policy 1e-4，critic 1e-4~3e-4
  - 训练轮数：50~200（根据算力）
  - 在线缓冲区：1000~5000条trajectory（已在当前工程中提供TrajectoryBuffer）
  - 探索：扩散模型自带多样性，可结合温度与指导尺度调节
  - 奖励权重：alpha、beta、gamma从小到大网格搜索或手动调优
- 采样与引导
  - 生成时采用classifier-free guidance或Q-guidance（critic作为引导），平衡探索与收敛速度。
  - 对置换类变量可使用Gumbel-Softmax近似训练，生成时取argmax/排序。

七、训练流程（端到端）
- 数据准备
  1. 构建 SoterV4DatasetProcessor：扫描上述两个目录，解析文件，产出（arch, workload）对。
  2. 构建 TimeloopQGPODataset：为每个样本提供state（通过特征工程）和初始参考mapping（可空）。
  3. DataLoader：按batch提供样本。
- 单步训练（伪代码）
  1. 从DataLoader取state_batch（包含arch_feat+workload_feat）
  2. policy生成 action_batch
  3. 对action_batch执行repair/canonicalize，得到mapping_batch
  4. 调用Timeloop批量评估（或循环调用），得到metrics_batch
  5. 将metrics转为reward_batch（考虑invalid_penalty等）
  6. 使用QGPO算法更新：critic最小化TD误差/回归Q值；policy最大化Q（或最小化负Q与扩散损失结合）
  7. 记录日志、保存检查点
- 在线数据与回放
  - 收集(state, action, reward, next_state, done)到TrajectoryBuffer，周期性采样更新critic，提升稳定性。
- 训练监控
  - 记录：policy_loss、critic_loss、avg_return、合法率、Timeloop reward（分项：lat/energy）、无效率。
  - 绘图/日志：集成W&B或本地matplotlib曲线，保存到实验目录。

八、Timeloop反馈到有效梯度的传导
- 基础：Timeloop是黑盒评估，只能提供标量奖励，无法反传梯度。
- 方案：
  - 使用critic近似Q(s,a)，policy通过最大化Q来更新（policy gradient via Q）。
  - 扩散损失与Q-guidance结合：在采样时根据Q对sample进行加权或筛选（如best-of-N），在训练时将高Q样本权重更高。
  - 奖励归一化与动量平滑，降低噪声。

九、可视化与日志记录
- 建议指标
  - 训练过程：policy_loss、critic_loss、avg_reward、invalid_ratio、best/avg latency、energy（归一化后）
  - 结构信息：action分量分布（tile、parallel、spatial）、合法修复次数
  - 检查点：保存每N个epoch及最佳模型（以验证集reward为准）
- 实现要点
  - 当前工程已有Logger/MetricsTracker与W&B调用，延用并增加新指标字段
  - 绘图：每个epoch保存曲线图到实验目录
  - 样例导出：每N个epoch导出若干最佳mapping与Timeloop评估详情，便于诊断
  
十、模型评估流程（离线评测）
- 目标：验证“合法率”与“优秀度”
- 步骤
  1. 读取测试集（arch, workload）
  2. 对每个样本，policy进行N次采样，生成N个mapping，全部经Timeloop评估
  3. 记录：
     - 合法率 = 有效mapping数 / N
     - 最佳指标（min latency / min energy / min EDP）
     - 平均指标与方差
  4. 汇总统计全测试集指标，并与基线方法比较（如简单启发式或均匀tile）

十一、与现有工程的对接点与改造建议
- 数据侧
  - 在 timeloop_qgpo_integration/data 目录下新增 SoterV4DatasetProcessor（命名与 `qgpo_timeloop.py` 中现有的 SoterDatasetProcessor 对齐，但实现改为Soter_v4路径解析）
  - 在 `dataset_manager.py` 之外新增数据集类 TimeloopQGPODataset_v4（或直接复用现有TimeloopQGPODataset并适配新processor输出）
- 环境与奖励
  - 在 `qgpo_env.py` 中：
    - 扩展StateEncoder以支持arch_feat与workload_feat的拼接与规范化
    - 保持reward_config为字典型访问与默认值设置（已修复）
  - 在 timeloop_qgpo_integration/reward 中：
    - 实现 TimeloopRewardCalculator.from_v4(arch, workload, action) -> reward, info
    - 支持invalid_penalty、权重alpha/beta/gamma、指标归一化
- 模型与训练
  - 在 `qgpo_timeloop.py` ：
    - 确保 _init_dataset() 与新processor对接；train/val划分合理
    - _collect_online_data() 中，保证CPU+detach后转numpy（已修复），并使用 TrajectoryBuffer.push（已修复）
    - _save_checkpoint() 使用简化保存逻辑（已实现），并清理旧检查点
    - 训练日志中新增合法率、invalid次数、分项指标
- - -
  - 训练入口 `train_timeloop_qgpo.py` ：
    - 增加对 /root/Soter_v4/... 数据源的配置
    - 设置合理的默认超参数（可通过命令行或配置文件传入）
- Timeloop执行
  - 提供一个Timeloop Runner（可在 timeloop_qgpo_integration/utils 或 reward 模块内）
    - 支持输入yaml字典或临时文件
    - 捕获异常，返回invalid状态
    - 可选并行（multiprocessing）以提升评估吞吐

十二、参数与默认配置建议
- 数据与训练
  - dataset.path_arch = /root/Soter_v4/Soter_v4/Soter/SpatialAccelerators
  - dataset.path_workload = /root/Soter_v4/Soter_v4/Soter/TensorComputations
  - train.batch_size = 16
  - train.max_epochs = 100
  - train.online_buffer_size = 2000
  - train.log_interval = 每epoch
  - train.eval_interval = 每5 epoch
- 模型
  - diffusion.hidden_dim = 384
  - diffusion.num_layers = 8
  - diffusion.num_heads = 6
  - diffusion.num_timesteps = 1000
  - diffusion.num_sample_steps = 30
  - diffusion.guidance_scale = 2.0
  - diffusion.temperature = 0.9
  - critic.hidden_dim = 384
  - critic.num_layers = 6
  - critic.use_target_network = True
  - training.policy_lr = 1e-4
  - training.critic_lr = 2e-4
  - training.target_update_tau = 0.005
- 奖励
  - reward.invalid_penalty = -3000.0
  - reward.alpha_latency = 1.0
  - reward.beta_energy = 0.3
  - reward.gamma_area = 0.1
  - 指标对数归一化 + 运行中动态标准化

十三、质量与稳健性保障
- 合法性优先：动作修复器与Timeloop前置校验，极大减少invalid调用。
- 设备一致性：所有张量在输出为numpy前detach().cpu()，避免CUDA/grad问题（已在工程修复）。
- 错误处理：Timeloop异常统一捕获，计数并记录样本上下文，避免训练中断。
- 可重现性：固定随机种子，保存配置与检查点，日志中记录Git快照或代码版本号（可选）。

十四、评估与产出
- 评估脚本：对测试集每个样本采样N次（如N=20），记录合法率与最佳性能，汇总统计。
- 产出物：
  - 最佳policy与critic检查点
  - 训练曲线图（loss、reward、合法率等）
  - 代表性样本的最佳mapping与Timeloop详细评估结果
  - 实验配置文件（便于复现实验）
- -
以上文档可直接指导代码生成与集成。若你希望，我可以基于本说明文档为以下模块分别补全代码骨架并实现关键函数：
- SoterV4DatasetProcessor（解析Soter_v4目录）
- Timeloop mapping生成与合法性修复器
- Timeloop Runner（执行与解析）
- 奖励计算器增强（多目标权重与归一化）
- 训练脚本的配置与日志完善
你可以告诉我优先实现哪些部分，我会按本规范落地到对应文件与函数中，并确保与当前工程保持风格一致。