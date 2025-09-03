#!/usr/bin/env python3

from easydict import EasyDict
from ding.config import compile_config
from ding.envs import create_env_manager
from ding.policy import create_policy

# 基础配置
nstep = 10
collector_env_num = 8
evaluator_env_num = 5

# 根据内存使用GPU4
device = "cuda:4"

# 复杂优化PPO配置
complex_ppo_config = dict(
    env=dict(
        # 环境配置
        manager=dict(
            episode_num=float("inf"),
            max_retry=2,
            retry_type='reset',
            auto_reset=True,
            step_timeout=None,
            reset_timeout=None,
            retry_waiting_time=0.1,
        ),
        # 停止条件 - Rastrigin函数的全局最优值接近0
        stop_value=-0.5,  # 当奖励达到-0.5时停止（很接近全局最优）
        collector=dict(collect_print_freq=50),
        evaluator=dict(eval_freq=200),
        # 环境参数 - Rastrigin函数
        dim=2,
        A=10.0,  # Rastrigin函数参数
        max_steps=100,
        action_bounds=[-1.0, 1.0],   # 较小的动作范围
        state_bounds=[-5.12, 5.12],  # Rastrigin函数标准范围
        learning_rate=0.05,          # 较小的学习率
        noise_scale=0.1,             # 探索噪声
    ),
    
    policy=dict(
        # PPO核心配置 - 针对复杂优化问题调整
        cuda=True if device.startswith('cuda') else False,
        device=device,
        action_space='continuous',
        model=dict(
            obs_shape=2,  # 观测维度
            action_shape=2,  # 动作维度
            action_space='continuous',
            encoder_hidden_size_list=[128, 128, 64],  # 更深的网络
            critic_head_hidden_size=128,  # 更大的价值网络
            actor_head_hidden_size=128,   # 更大的策略网络
            activation='tanh',            # 使用tanh激活
        ),
        
        learn=dict(
            epoch_per_collect=15,  # 更多的训练轮数
            batch_size=128,       # 更大的批大小
            learning_rate=1e-4,   # 较小的学习率
            value_weight=0.5,     # 价值损失权重
            entropy_weight=0.02,  # 更高的熵正则化权重，鼓励探索
            clip_ratio=0.2,       # PPO裁剪参数
            adv_norm=True,        # 优势标准化
            value_norm=True,      # 价值标准化
            ppo_param_init=True,  # PPO参数初始化
            grad_clip_type='clip_norm',
            grad_clip_value=0.5,
            ignore_done=False,
            # 针对复杂优化的额外配置
            max_grad_norm=0.5,
            use_gae=True,
            gae_lambda=0.95,
        ),
        
        collect=dict(
            collector_env_num=collector_env_num,
            n_sample=nstep * collector_env_num,  # 每次收集样本数
            unroll_len=nstep,     # 时序差分步长
            discount_factor=0.99, # 折扣因子
            gae_lambda=0.95,      # GAE参数
        ),
        
        eval=dict(
            evaluator_env_num=evaluator_env_num,
            n_evaluator_episode=evaluator_env_num,
            stop_value=-0.5,      # 评估停止值
        ),
    ),
    
    exp_name='complex_rastrigin_ppo',
    seed=42,
)

# 编译配置
complex_ppo_config = EasyDict(complex_ppo_config)
main_config = complex_ppo_config

# 创建配置
complex_ppo_create_config = dict(
    env=dict(
        type='complex_opt',  # 注册的环境名 
        import_names=['complex_optimization_env'],  # 导入环境模块
    ),
    env_manager=dict(type='subprocess'),
    policy=dict(type='ppo'),
)
complex_ppo_create_config = EasyDict(complex_ppo_create_config)
create_config = complex_ppo_create_config

# 系统配置  
complex_ppo_system_config = dict(
    path_helper=dict(
        logging_path='./log/complex_rastrigin_ppo',
        checkpoint_path='./ckpt/complex_rastrigin_ppo', 
        figure_path='./figs/complex_rastrigin_ppo',
    ),
)
complex_ppo_system_config = EasyDict(complex_ppo_system_config)
system_config = complex_ppo_system_config 