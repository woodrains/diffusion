from easydict import EasyDict

config = EasyDict()

# 设备配置：强制使用 cuda:4
config.device = "cuda:4"

# Timeloop 运行配置
config.timeloop = EasyDict()
config.timeloop.timeout_seconds = 120
config.timeloop.max_retries = 1
config.timeloop.root = "/root/Soter_v4/Soter_v4/timeloop-v2.0"

# 奖励设计（默认 EDP 最小化）
config.reward = EasyDict()
config.reward.type = "edp"  # ["edp", "weighted_sum"]
config.reward.alpha = 1.0    # latency 权重（当 type == weighted_sum）
config.reward.beta = 1.0     # energy 权重（当 type == weighted_sum）
config.reward.gamma = 0.0    # area   权重（当 type == weighted_sum）

# 非法动作惩罚策略（避免直接 -Inf 导致不稳定）
config.illegal_penalty = EasyDict()
config.illegal_penalty.mode = "adaptive"  # ["constant", "adaptive"]
config.illegal_penalty.base = -1.0         # 基础惩罚
config.illegal_penalty.min = -5.0          # 最小（最严）惩罚下限
config.illegal_penalty.max = -0.1          # 最大（最松）惩罚上限
config.illegal_penalty.ratio_high = 0.5    # 非法占比高阈值（>则减小惩罚幅度）
config.illegal_penalty.ratio_low = 0.1     # 非法占比低阈值（<则加大惩罚幅度）
config.illegal_penalty.ema = 0.9           # 非法占比EMA平滑系数

# 数据与路径（Soter 源）
config.paths = EasyDict()
config.paths.eyeriss_root = "/root/Soter_v4/Soter_v4/Soter/SpatialAccelerators/Eyeriss"
config.paths.tensor_computations_root = "/root/Soter_v4/Soter_v4/Soter/TensorComputations"

# 训练相关（留空，后续在入口脚本中合并 GenerativeRL 的QGPO配置）
config.training = EasyDict()
config.training.seed = 42 