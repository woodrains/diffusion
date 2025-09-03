#!/usr/bin/env python3

from easydict import EasyDict
from ding.config import compile_config
from ding.envs import create_env_manager
from ding.policy import create_policy

# 基础配置
nstep = 8
collector_env_num = 4
evaluator_env_num = 3

# 根据内存使用GPU4
device = "cuda:4"

# PPO配置
quadratic_ppo_config = dict(
    env=dict(
        # 环境配置
        manager=dict(
            episode_num=float("inf"),
            max_retry=1,
            retry_type='reset',
            auto_reset=True,
            step_timeout=None,
            reset_timeout=None,
            retry_waiting_time=0.1,
        ),
        # 停止条件
        stop_value=-0.1,  # 当奖励达到-0.1时停止（即找到最优解）
        collector=dict(collect_print_freq=100),
        evaluator=dict(eval_freq=500),
        # 环境参数
        dim=2,
        target=[1.0, -0.5],
        max_steps=50,
        action_bounds=[-2.0, 2.0],
        state_bounds=[-5.0, 5.0],
        learning_rate=0.1,
    ),
    
    policy=dict(
        # PPO核心配置
        cuda=True if device.startswith('cuda') else False,
        device=device,
        action_space='continuous',
        model=dict(
            obs_shape=2,  # 观测维度
            action_shape=2,  # 动作维度
            action_space='continuous',
            encoder_hidden_size_list=[64, 64],  # 编码器隐藏层
            critic_head_hidden_size=64,  # 价值网络
            actor_head_hidden_size=64,   # 策略网络
        ),
        
        learn=dict(
            epoch_per_collect=10,  # 每次收集后训练轮数
            batch_size=64,        # 批大小
            learning_rate=3e-4,   # 学习率
            value_weight=0.5,     # 价值损失权重
            entropy_weight=0.01,  # 熵正则化权重
            clip_ratio=0.2,       # PPO裁剪参数
            adv_norm=True,        # 优势标准化
            value_norm=True,      # 价值标准化
            ppo_param_init=True,  # PPO参数初始化
            grad_clip_type='clip_norm',
            grad_clip_value=0.5,
            ignore_done=False,
        ),
        
        collect=dict(
            collector_env_num=collector_env_num,
            n_sample=nstep * collector_env_num,  # 每次收集样本数
            unroll_len=nstep,     # 时序差分步长
            discount_factor=0.99, # 折扣因子
        ),
        
        eval=dict(
            evaluator_env_num=evaluator_env_num,
            n_evaluator_episode=evaluator_env_num,
            stop_value=-0.1,      # 评估停止值
        ),
    ),
    
    exp_name='quadratic_ppo_traditional',
    seed=42,
)

# 编译配置
quadratic_ppo_config = EasyDict(quadratic_ppo_config)
main_config = quadratic_ppo_config

# 创建配置
quadratic_ppo_create_config = dict(
    env=dict(
        type='quadratic_opt',  # 注册的环境名 
        import_names=['traditional_rl_env'],  # 导入环境模块
    ),
    env_manager=dict(type='subprocess'),
    policy=dict(type='ppo'),
)
quadratic_ppo_create_config = EasyDict(quadratic_ppo_create_config)
create_config = quadratic_ppo_create_config

# 系统配置  
quadratic_ppo_system_config = dict(
    path_helper=dict(
        logging_path='./log/quadratic_ppo_traditional',
        checkpoint_path='./ckpt/quadratic_ppo_traditional', 
        figure_path='./figs/quadratic_ppo_traditional',
    ),
)
quadratic_ppo_system_config = EasyDict(quadratic_ppo_system_config)
system_config = quadratic_ppo_system_config 