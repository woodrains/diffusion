#!/usr/bin/env python3

import torch
import numpy as np
from easydict import EasyDict

# 根据内存使用GPU4设备
device = "cuda:4"

config = EasyDict(
    train=dict(
        project="Rastrigin-QGPO",
        device=device,
        wandb=dict(project="grl"),
        
        # 数据集配置
        dataset=dict(
            type="RastriginDataset",
            args=dict(
                env=dict(
                    dim=2,
                    A=10.0,
                    max_steps=100,
                ),
                num_episodes=1000,  # 增加数据集大小
                episode_length=100,
            ),
        ),
        
        # 模拟器配置
        simulator=dict(
            type="RastriginOptimizationEnv",
            args=dict(
                dim=2,
                A=10.0,
                max_steps=100,
            ),
        ),
        
        # 策略模型配置
        model=dict(
            QGPOPolicy=dict(
                device=device,
                
                # 策略网络配置
                policy=dict(
                    type="DiffusionPolicy",
                    args=dict(
                        # 基础配置
                        state_dim=2,
                        action_dim=2,
                        device=device,
                        
                        # 扩散模型配置
                        diffusion_model=dict(
                            device=device,
                            x_size=2,  # 动作维度
                            alpha=1.0,
                            solver=dict(
                                type="DPMSolver",
                                args=dict(
                                    order=2,
                                    device=device,
                                    steps=17,
                                ),
                            ),
                            path=dict(
                                type="gvp",  # 引导变分策略
                                beta_0=0.1,
                                beta_1=20.0,
                            ),
                            reverse_denoising=dict(
                                type="score_matching",
                                args=dict(
                                    train_method="score_matching_noise_prediction",
                                ),
                            ),
                            model=dict(
                                type="noise_function",
                                args=dict(
                                    t_encoder=dict(
                                        type="GaussianFourierProjectionTimeEncoder",
                                        args=dict(
                                            embed_dim=128,
                                            scale=30.0,
                                        ),
                                    ),
                                    backbone=dict(
                                        type="TemporalSpatialResidualNet",
                                        args=dict(
                                            hidden_sizes=[512, 256, 128],
                                            output_dim=2,
                                            t_dim=128,
                                            condition_dim=2,  # 状态维度
                                            condition_hidden_dim=32,
                                            t_condition_hidden_dim=128,
                                        ),
                                    ),
                                ),
                            ),
                        ),
                        
                        # 引导策略配置
                        guided_policy=dict(
                            type="MultiLayerPerceptron",
                            args=dict(
                                hidden_sizes=[256, 256],
                                output_dim=2,
                                activation="mish",
                            ),
                        ),
                    ),
                ),
                
                # 价值网络配置
                critic=dict(
                    device=device,
                    q_alpha=1.0,
                    DoubleQNetwork=dict(
                        backbone=dict(
                            type="ConcatenateMLP",
                            args=dict(
                                hidden_sizes=[256, 256],
                                output_dim=1,
                                activation="relu",
                            ),
                        ),
                    ),
                ),
                
                # 训练参数
                parameter=dict(
                    behaviour_policy=dict(
                        batch_size=256,
                        learning_rate=1e-4,
                        iterations=2000,  # 增加训练轮数
                    ),
                    action_augment_num=16,  # 动作增强数量
                    fake_data_t_span=None,
                    grad_norm_clip=1.0,
                    
                    # 引导策略训练
                    guided_policy=dict(
                        batch_size=256,
                        learning_rate=1e-4,
                        weight_clamp=100.0,
                        iterations=2000,
                    ),
                    
                    # 评论家网络训练
                    critic=dict(
                        batch_size=256,
                        learning_rate=1e-4,
                        weight_clamp=100.0,
                        iterations=2000,
                        target_update_freq=100,
                        tau=0.005,
                    ),
                ),
            )
        ),
    ),
    
    # 部署配置
    deploy=dict(
        device=device,
        env=dict(
            dim=2,
            A=10.0,
            max_steps=100,
        ),
        t_span=32,  # 推理时间步
        num_deploy_steps=100,
    ),
)

# 日志配置
config.train.project = "Rastrigin-QGPO"
config.train.device = device

# 检查点配置
config.train.checkpoint_path = "./checkpoint"
config.train.log_path = "./log"

# 验证配置
print(f"使用设备: {device}")
print(f"项目名称: {config.train.project}")
print(f"状态维度: {config.train.dataset.args.env.dim}")
print(f"Rastrigin函数参数A: {config.train.dataset.args.env.A}") 