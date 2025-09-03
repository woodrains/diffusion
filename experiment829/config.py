# -*- coding: utf-8 -*-
"""
配置文件 - 基于QGPO的Soter改进方案
Configuration file for QGPO-based Soter improvement
"""

import torch
from easydict import EasyDict

# 基础配置
BASE_CONFIG = EasyDict({
    # 设备配置
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "seed": 42,
    
    # 项目路径配置
    "project_root": "/root/GRL-tensortuing/experiment829",
    "timeloop_path": "/root/Soter_v4/Soter_v4/timeloop-v2.0",
    "soter_path": "/root/Soter_v4/Soter_v4/Soter",
    
    # 日志和检查点配置
    "save_dir": "/root/GRL-tensortuing/experiment829",
    "log_dir": "/root/GRL-tensortuing/experiment829/logs",
    "checkpoint_dir": "/root/GRL-tensortuing/experiment829/checkpoints",
    "result_dir": "/root/GRL-tensortuing/experiment829/results",
    "max_checkpoints": 5,
    
    # 实验配置
    "use_wandb": False,
    "project_name": "qgpo-soter",
    "experiment_name": "qgpo_experiment",
})

# 环境配置
ENV_CONFIG = EasyDict({
    # Timeloop环境配置
    "timeloop": {
        "binary_path": "/root/Soter_v4/Soter_v4/timeloop-v2.0/bin/timeloop-mapper",
        "config_path": "/root/Soter_v4/Soter_v4/Soter/SpatialAccelerators",
        "problem_path": "/root/Soter_v4/Soter_v4/Soter/TensorComputations",
        "timeout": 300,  # 仿真超时时间(秒)
    },
    
    # 状态空间配置
    "state_space": {
        "num_buffer_levels": 3,  # 缓冲区层级数量
        "steps_per_level": 7,   # 每层级的步骤数
        "dimension_size": 7,    # 维度数量 (N,K,C,P,Q,R,S)
        "max_prime_factors": 20, # 最大质因数数量
        "state_dim": 64,        # 状态编码维度 (匹配数据集)
    },
    
    # 动作空间配置
    "action_space": {
        "action_dim": 8,        # 动作维度 (匹配数据集)
        "max_tile_size": 64,    # 最大瓦片大小
        "normalize_actions": True,  # 是否标准化动作
    },
    
    # 奖励配置
    "reward": {
        "energy_weight": 1.0,   # 能耗权重
        "latency_weight": 1.0,  # 延迟权重
        "area_weight": 0.5,     # 面积权重
        "invalid_penalty": -10.0, # 无效映射惩罚
        "normalize_reward": True,  # 是否标准化奖励
    }
})

# QGPO模型配置
QGPO_CONFIG = EasyDict({
    # 扩散策略网络配置
    "diffusion_policy": {
        "backbone": "unet",     # 骨干网络类型: "unet" 或 "transformer"
        "hidden_dim": 128,      # 隐藏层维度 (减少到128以加快训练)
        "num_layers": 4,        # 网络层数 (减少到4层以加快训练)
        "num_heads": 4,         # Transformer头数 (减少到4)
        "dropout": 0.1,         # Dropout率
        "activation": "relu",   # 激活函数
        
        # 扩散过程配置
        "num_timesteps": 100,   # 扩散时间步数 (减少到100以加快训练)
        "beta_schedule": "linear", # 噪声调度: "linear", "cosine"
        "beta_start": 1e-4,     # 起始噪声水平
        "beta_end": 2e-2,       # 结束噪声水平
        
        # 采样配置
        "solver": "euler",      # ODE求解器: "euler", "rk4", "dopri5"
        "num_sample_steps": 10,  # 采样步数 (减少到10以加快训练)
        "guidance_scale": 1.0,  # 引导强度
        "temperature": 1.0,     # 采样温度
    },
    
    # Q网络配置
    "q_network": {
        "hidden_dim": 128,      # 隐藏层维度 (减少到128以加快训练)
        "num_layers": 3,        # 网络层数 (减少到3层以加快训练)
        "architecture": "mlp",  # 网络架构类型
        "activation": "relu",   # 激活函数
        "dropout": 0.1,         # Dropout率
        "layer_norm": False,    # 是否使用层归一化
        "residual": False,      # 是否使用残差连接
        "use_dueling": False,   # 是否使用Dueling架构
        "q_network_type": "single", # Q网络类型
        "use_target_network": True, # 是否使用目标网络
        "double_q": False,      # 禁用双Q网络以加快训练
        "q_alpha": 10.0,        # Q值软最大化参数
    },
    
    # 训练配置
    "training": {
        "batch_size": 64,       # 批大小 (减少到64以加快训练)
        "learning_rate": 1e-3,  # 学习率 (提高以加快收敛)
        "policy_lr": 5e-4,      # 策略网络学习率 (提高以加快收敛)
        "critic_lr": 1e-3,      # 评价网络学习率 (提高以加快收敛)
        "q_lr": 1e-3,           # Q网络学习率 (提高以加快收敛)
        "weight_decay": 1e-5,   # 权重衰减
        "gamma": 0.99,          # 折扣因子
        "tau": 0.01,           # 软更新参数 (增加以加快更新)
        "use_lr_scheduler": True, # 是否使用学习率调度器
        "min_lr": 1e-6,         # 最小学习率
        
        # 训练轮次配置
        "max_epochs": 10,       # 最大训练轮次（快速测试用）
        "behaviour_policy_epochs": 20,   # 行为策略预训练轮次 (减少以加快训练)
        "energy_guidance_epochs": 30,    # 能量引导训练轮次 (减少以加快训练)
        "critic_epochs": 50,             # 评价网络训练轮次 (减少以加快训练)
        
        # 更新频率
        "target_update_freq": 10,        # 目标网络更新频率 (减少以加快更新)
        "eval_freq": 10,                 # 评估频率 (减少以加快评估)
        "save_freq": 20,                 # 保存频率 (减少以加快保存)
        
        # 数据增强
        "num_action_samples": 8,         # 动作采样数量 (减少以加快训练)
        "fake_data_t_span": 20,          # 虚假数据时间跨度 (减少以加快训练)
        
        # 梯度裁剪
        "grad_clip": 1.0,               # 梯度裁剪阈值
        
        # 目标网络更新
        "target_update_tau": 0.005,     # 目标网络软更新参数
        
        # 行为克隆损失
        "use_bc_loss": True,            # 是否使用行为克隆损失
        "bc_weight": 0.1,               # 行为克隆损失权重
        
        # 分布式训练配置
        "distributed": True,            # 是否启用分布式训练
        "world_size": 8,                # 总GPU数量
        "backend": "nccl",              # 分布式后端
        "find_unused_parameters": True, # DDP查找未使用参数
        
        # 数据加载配置
        "num_workers": 4,               # 数据加载器工作进程数 (减少以节省资源)
        "pin_memory": True,             # 是否将数据固定到内存
        "drop_last": True,              # 是否丢弃最后一个不完整的batch
        
        # 验证和保存间隔
        "val_interval": 5,              # 验证间隔 (减少以加快验证)
        "save_interval": 10,            # 保存间隔 (减少以加快保存)
        "online_data_interval": 20,     # 在线数据收集间隔 (减少以加快收集)
    }
})

# 数据集配置
DATASET_CONFIG = EasyDict({
    # 离线数据集配置
    "offline_dataset": {
        "data_path": "/root/GRL-tensortuing/experiment829/data",
        "buffer_size": 10000,   # 经验回放缓冲区大小 (减少以节省内存)
        "min_buffer_size": 100,  # 最小缓冲区大小 (减少以加快启动)
        "prioritized_replay": False, # 禁用优先级回放以加快训练
        "alpha": 0.6,           # 优先级参数
        "beta": 0.4,            # 重要性采样参数
    },
    
    # 在线数据收集配置
    "online_collection": {
        "num_episodes": 10,     # 收集轮次数 (减少以加快训练)
        "max_steps_per_episode": 10,  # 每轮次最大步数 (减少以加快训练)
        "exploration_noise": 0.1,     # 探索噪声
        "collect_freq": 5,            # 收集频率 (减少以加快收集)
    },
    
    # 在线缓冲区配置
    "online_buffer_size": 5000,   # 在线数据缓冲区大小 (减少以节省内存)
    "batch_size": 64,             # 批大小 (减少以加快训练)
    "num_workers": 4,             # 数据加载器工作进程数 (减少以节省资源)
    "path": "/root/Soter"          # 数据路径
})

# 评估配置
EVAL_CONFIG = EasyDict({
    "num_eval_episodes": 3,     # 评估轮次数 (减少以加快评估)
    "guidance_scales": [0.0, 1.0],  # 不同引导强度 (减少以加快评估)
    "eval_problems": [          # 评估问题列表 (减少以加快评估)
        "resnet50_problems"
    ],
    "eval_architectures": [     # 评估架构列表 (减少以加快评估)
        "Eyeriss"
    ],
    "metrics": [               # 评估指标
        "energy",
        "latency", 
        "area",
        "throughput"
    ]
})

# Wandb配置
WANDB_CONFIG = EasyDict({
    "project": "soter-qgpo",
    "entity": "your-wandb-entity",
    "name": "qgpo-soter-experiment",
    "tags": ["qgpo", "soter", "hardware-design"],
    "notes": "QGPO-based hardware accelerator design space exploration",
    "mode": "online",  # "online", "offline", "disabled"
})

# 完整配置
CONFIG = EasyDict({
    "base": BASE_CONFIG,
    "env": ENV_CONFIG,
    "qgpo": QGPO_CONFIG,
    "dataset": DATASET_CONFIG,
    "eval": EVAL_CONFIG,
    "wandb": WANDB_CONFIG,
})

# 获取基础配置的便捷函数
def get_base_config():
    """
    获取基础配置
    
    Returns:
        EasyDict: 基础配置字典
    """
    return BASE_CONFIG

def get_environment_config():
    """
    获取环境配置
    
    Returns:
        EasyDict: 环境配置字典
    """
    return ENV_CONFIG

def get_qgpo_config():
    """
    获取QGPO配置
    
    Returns:
        EasyDict: QGPO配置字典
    """
    return QGPO_CONFIG

def get_dataset_config():
    """
    获取数据集配置
    
    Returns:
        EasyDict: 数据集配置字典
    """
    return DATASET_CONFIG

def get_evaluation_config():
    """
    获取评估配置
    
    Returns:
        EasyDict: 评估配置字典
    """
    return EVAL_CONFIG

# 获取特定配置的便捷函数
def get_base_config():
    """
    获取基础配置
    
    Returns:
        EasyDict: 基础配置字典
    """
    return BASE_CONFIG

def get_environment_config():
    """
    获取环境配置
    
    Returns:
        EasyDict: 环境配置字典
    """
    return ENV_CONFIG

def get_qgpo_config():
    """
    获取QGPO算法配置
    
    Returns:
        EasyDict: QGPO配置字典
    """
    return QGPO_CONFIG

def get_dataset_config():
    """
    获取数据集配置
    
    Returns:
        EasyDict: 数据集配置字典
    """
    return DATASET_CONFIG

def get_evaluation_config():
    """
    获取评估配置
    
    Returns:
        EasyDict: 评估配置字典
    """
    return EVAL_CONFIG

def get_config(config_type="default"):
    """
    获取指定类型的配置
    
    Args:
        config_type (str): 配置类型，可选值:
            - "default": 默认完整配置
            - "train": 训练配置
            - "eval": 评估配置
            - "debug": 调试配置
    
    Returns:
        EasyDict: 配置字典
    """
    if config_type == "default":
        return CONFIG
    elif config_type == "train":
        # 训练专用配置
        train_config = CONFIG.copy()
        train_config.qgpo.training.batch_size = 32
        train_config.wandb.mode = "online"
        return train_config
    elif config_type == "eval":
        # 评估专用配置
        eval_config = CONFIG.copy()
        eval_config.qgpo.training.batch_size = 1
        eval_config.wandb.mode = "disabled"
        return eval_config
    elif config_type == "debug":
        # 调试专用配置
        debug_config = CONFIG.copy()
        debug_config.qgpo.training.max_epochs = 10
        debug_config.qgpo.training.batch_size = 8
        debug_config.dataset.offline_dataset.buffer_size = 1000
        debug_config.wandb.mode = "disabled"
        return debug_config
    else:
        raise ValueError(f"Unknown config type: {config_type}")

if __name__ == "__main__":
    # 测试配置
    config = get_config("default")
    print("Configuration loaded successfully!")
    print(f"Device: {config.base.device}")
    print(f"State dimension: {config.env.state_space.state_dim}")
    print(f"Action dimension: {config.env.action_space.action_dim}")