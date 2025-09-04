一、项目目标与整体闭环

- 项目目标：用 QGPO 的扩散策略（Diffusion Policy）生成 Eyeriss 的映射（final_trg_seq），写入 Timeloop 的 arch/problem/map 配置，运行 timeloop-model 得到 latency/energy/area/edp，计算奖励并用于训练/评估。
- 总入口与说明： `README.md` 。明确了 Conda 环境 rtl_pilot、cuda:4、Timeloop 环境注入策略、目录结构与建议的 smoke 测试。
二、数据流与模块分工

- 输入适配（构造策略观测 obs）
  - `soter_eyeriss_input.py`
  - 通过 TimeloopEnv 获取 Eyeriss 维度、素数分解与缓冲层信息，生成与 Soter Transformer 策略一致的初始状态字段：trg_seq、trg_mask、order_mask、tile_remain_budgets、tile_masks、parallel_mask、mode、cur_buffer_level、trg_seq_disorder，以及一个可行的占位 sol。
  - 核心形状约定：
    - steps_per_level = 7，total_steps = num_buf_levels * 7
    - length = num_primes * 2 + 2
    - trg_seq_disorder 形状 [1, steps, length]，供策略读取/扁平化。
- 输出适配（把策略动作转为 Timeloop 配置）
  - `soter_eyeriss_output.py`
  - 接收 final_trg_seq（[steps,length] 或 [1,steps,length]），调用 TimeloopEnv.get_configs(dimension, sol) 生成 arch/problem/map 字典，必要时用 problem_override 覆盖 problem.yaml 的 N/K/C/P/Q/R/S/stride 等字段，最后落盘到工作目录。
  - 注意：覆盖 problem 的逻辑兼容两类 schema（in_config 风格与 TensorComputations layer 风格）；稀疏默认关闭。
- Timeloop 运行与指标解析
  - `timeloop_runner.py`
  - 每次运行注入 PATH/LD_LIBRARY_PATH 指向 timeloop-v2.0，确保 rtl_pilot 环境，超时/重试，解析 timeloop-model.stats.txt，返回 latency/energy/area/edp 且强制非零校验。
- 策略桥与评估闭环
  - `policy_bridge.py` ：定义 Soter 风格策略接口；BaselinePolicy 直接返回初始的 trg_seq_disorder 作为 final_trg_seq（保证合法映射，用于打通闭环）。
  - `qgpo_policy_bridge.py` ：从 GenerativeRL 加载 QGPO 策略（需要环境变量 EX930_QGPO_CONFIG 指向配置模块），把 obs['trg_seq_disorder'] 扁平化后走扩散采样或样本生成，期望输出 42×8=336 维，再 reshape 成 [steps,length]。内部支持多种 fallback（direct diffusion.sample、model.sample、Euler 近似），通过 last_sampling_ok 标记合法性。
  - `timeloop_simulator.py` ：负责对接策略 evaluate(policy, num_episodes)。若 action 非法，使用自适应非法惩罚（config.illegal_penalty），合法则写配置→调用 timeloop-model→算奖励（edp 或加权和）。
- 配置与入口
  - `eyeriss_dp_config.py` ：设备 cuda:4，timeloop root 路径，奖励模式，非法惩罚（支持常量/自适应），Soter 源路径。
  - `train_eyeriss_dp.py` ：统一入口。通过环境变量选择模式：
    - EX930_SMOKE=1：直接用官方成功 map.yaml 做冒烟
    - EX930_SIM=1：用 TimeloopSimulator + dummy 策略
    - EX930_BASELINE=1：BaselinePolicy 评估
    - EX930_EVAL_DNN=1：按 layers.yaml 批量评估（写 CSV）
    - EX930_BASELINE_TRAIN=1：最小“训练驱动层”循环（基线策略）
    - EX930_QGPO_SAMPLE=1：尝试 QGPO 采样，失败则回退 Baseline
- - -
- 预训练与离线数据
  - `offline_builder.py` ：直接复用 Soter 的 Environment + Actor 采样，保存离线数据 npz（states/actions/names）。其中 flat_state = trg_seq_disorder.flatten()，按 QGPOBridge 的约定，这里应是 336 维。
  - `pretrain_builder.py` ：枚举 arch×problem 生成“行为策略监督”数据的迭代器（target.final_trg_seq 暂为 None，占位，后接行为策略/Teacher）。
  - `pretrain_diffusion.py` ：尝试用 GenerativeRL 的 DiffusionModel 做有条件预训练（condition=state，x=action）。目前配置写死 x_size=336、t_encoder/backbone 等。
三、关键约定与维度说明

- QGPO 推理侧硬编码 steps=6×7=42、length=8，总动作维度 336（qgpo_policy_bridge 内部检查 numel 是否为 336）。
- 输入观测 state 一般取 obs['trg_seq_disorder']，flatten 后常见也是 336（42×8），与动作维相同。这与 `offline_builder.py` 的构造一致。
- 评估与奖励：默认 edp 最小化；支持加权和（alpha latency+beta energy+gamma*area）。
四、我发现的矛盾与潜在风险（需要尽快统一）

- 预训练脚本与数据形状不一致：
  - 在 `pretrain_diffusion.py` 中，注释/实现存在不一致之处：
    - 写到 “state 维度 252 / action [N,42,6]→扁平 252”，但 DiffusionModel 配置 x_size=336，且后续 QGPO 推理期望动作维是 336。
    - 若你用 `offline_builder.py` 生成的离线数据：state=trg_seq_disorder.flatten() 实际是 336，而 action=final_trg_seq 是 [42,8] → flatten 也是 336。两者与 QGPO 推理一致。因此：预训练脚本当前注释/处理与真实数据存在 252/336 的冲突，需统一到 336/336。
- qgpo_policy_bridge 使用 model.diffusion_model.sample(t_span, x_0=state) 进行“无条件”采样，或调用 model.sample(state=state, ...) 以“有条件”方式；两条路径需保证数据维度对齐、并且 DiffusionModel 的 condition 接口与你实际使用的 GenerativeRL 版本一致，否则可能在采样阶段报错或输出维度不符。
- EyerissOutputAdapter 覆盖 problem.yaml 的映射时，局部变量 note 未使用，不影响功能但属于小瑕疵；另外 get_timeloop_notation(k) 的 k 传参需确保与 TimeloopEnv 的接口一致（当前逻辑看起来没问题）。
五、如何快速运行与验证

- 环境准备：必须在 rtl_pilot 环境运行（TimeloopRunner 会强校验）
- 冒烟测试（不走策略，直接用已知 map.yaml）：
  - 在 experiment930 目录运行：EX930_SMOKE=1 python -m experiment930.train.train_eyeriss_dp
- 基线闭环（用 BaselinePolicy 返回初始序列，保证合法映射）：
  - EX930_BASELINE=1 python -m experiment930.train.train_eyeriss_dp
- 按网络层批量评估（输出 CSV）：
  - EX930_EVAL_DNN=1 EX930_DNN=resnet50 EX930_MAX_LAYERS=2 python -m experiment930.train.train_eyeriss_dp
- 尝试 QGPO 推理：
  - 需要设置 EX930_QGPO_CONFIG=experiment930.config.qgpo_eyeriss_config（或你的自定义配置模块），可选 EX930_QGPO_CHECKPOINT 指定权重
  - EX930_QGPO_SAMPLE=1 python -m experiment930.train.train_eyeriss_dp
- 相关文件参考：
  - `train_eyeriss_dp.py`
  - `eyeriss_dp_config.py`
  - `qgpo_policy_bridge.py`
六、我建议的统一与改造（不改代码，先达成共识）

- 维度标准化（强烈建议立刻统一）
  - 观测 state：使用 trg_seq_disorder.flatten()，维度 336
  - 动作 action：使用 final_trg_seq.flatten()，维度 336（或保留 [42,8] 的二维形式，在模型 I/O 处统一 reshape）
  - 预训练脚本 `pretrain_diffusion.py` ：
    - 数据加载与 DiffusionModel 配置统一到 336/336（去掉 252 的旧设定），以兼容 `offline_builder.py` 产出的数据与 QGPO 推理。
- 条件编码与采样路径统一
  - 若使用条件扩散（推荐）：采样时调用 model.sample(state=state, ...) 并确保 state 作为 condition 输入，而不是把 state 作为 x_0。需要确认你在 GenerativeRL 的 DiffusionModel 实现中 condition 的传递方式，并在预训练/采样保持一致。
  - 若短期内用无条件（权宜之计）：确保训练和采样路径都“无条件”，并明确 state 的用途（例如仅参与评估或作为对照），避免“训练用 condition、推理无 condition”的偏差。