# -*- coding: utf-8 -*-
"""
QGPO算法 - 基于扩散模型的Q引导策略优化算法实现
QGPO Algorithm - Q-Guided Policy Optimization with Diffusion Models
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import time
import logging
from typing import Dict, List, Tuple, Optional, Union, Any
from easydict import EasyDict
from collections import defaultdict
import wandb
from tqdm import tqdm

# 导入自定义模块
import sys
sys.path.append('/root/GRL-tensortuing/experiment829')

from models import DiffusionPolicy, QGPOCritic
from data.dataset_manager import DatasetManager, TrajectoryBuffer
from environment import QGPOEnvironment
from utils import Logger, MetricsTracker, CheckpointManager

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class QGPOAlgorithm:
    """
    QGPO算法主类 - 实现完整的QGPO训练和推理流程
    QGPO Algorithm Main Class - Implement complete QGPO training and inference pipeline
    """
    
    def __init__(self, config: EasyDict):
        self.config = config
        
        # 安全地获取device配置
        if hasattr(config, 'base') and hasattr(config.base, 'device'):
            self.device = config.base.device
        elif hasattr(config, 'device'):
            self.device = config.device
        else:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
            logger.warning(f"Device not found in config, using default: {self.device}")
        
        # 安全地获取save_dir配置
        if hasattr(config, 'base') and hasattr(config.base, 'save_dir'):
            self.save_dir = config.base.save_dir
        else:
            self.save_dir = './experiments'
            logger.warning(f"Save directory not found in config, using default: {self.save_dir}")
        
        # 创建保存目录
        os.makedirs(self.save_dir, exist_ok=True)
        
        # 初始化组件
        self._init_environment()
        self._init_models()
        self._init_dataset()
        self._init_optimizers()
        self._init_utils()
        
        # 训练状态
        self.current_epoch = 0
        self.global_step = 0
        self.best_performance = float('-inf')
        
        logger.info("QGPO Algorithm initialized successfully")
        
    def _init_environment(self):
        """
        初始化环境
        """
        self.env = QGPOEnvironment(self.config.env)
        logger.info(f"Environment initialized: {self.env.__class__.__name__}")
        
    def _init_models(self):
        """
        初始化模型
        """
        # 扩散策略网络配置
        policy_config = EasyDict({
            'device': self.device,
            'state_dim': self.config.env.state_space.state_dim,
            'action_dim': self.config.env.action_space.action_dim,
            'hidden_dim': self.config.qgpo.diffusion_policy.hidden_dim,
            'backbone': self.config.qgpo.diffusion_policy.backbone,
            'num_layers': self.config.qgpo.diffusion_policy.num_layers,
            'num_heads': self.config.qgpo.diffusion_policy.num_heads,
            'dropout': self.config.qgpo.diffusion_policy.dropout,
            'activation': self.config.qgpo.diffusion_policy.activation,
            'num_timesteps': self.config.qgpo.diffusion_policy.num_timesteps,
            'beta_schedule': self.config.qgpo.diffusion_policy.beta_schedule,
            'beta_start': self.config.qgpo.diffusion_policy.beta_start,
            'beta_end': self.config.qgpo.diffusion_policy.beta_end,
            'num_sample_steps': self.config.qgpo.diffusion_policy.num_sample_steps,
            'guidance_scale': self.config.qgpo.diffusion_policy.guidance_scale,
            'temperature': self.config.qgpo.diffusion_policy.temperature,
        })
        
        # Q网络配置
        critic_config = EasyDict({
            'device': self.device,
            'state_dim': self.config.env.state_space.state_dim,
            'action_dim': self.config.env.action_space.action_dim,
            'hidden_dim': self.config.qgpo.q_network.hidden_dim,
            'num_layers': self.config.qgpo.q_network.num_layers,
            'architecture': self.config.qgpo.q_network.architecture,
            'activation': self.config.qgpo.q_network.activation,
            'dropout': self.config.qgpo.q_network.dropout,
            'layer_norm': self.config.qgpo.q_network.layer_norm,
            'residual': self.config.qgpo.q_network.residual,
            'use_dueling': self.config.qgpo.q_network.use_dueling,
            'q_network_type': self.config.qgpo.q_network.q_network_type,
            'use_target_network': self.config.qgpo.q_network.use_target_network,
            'learning_rate': self.config.qgpo.training.critic_lr,
            'weight_decay': self.config.qgpo.training.weight_decay,
            'use_lr_scheduler': self.config.qgpo.training.use_lr_scheduler,
            'max_epochs': self.config.qgpo.training.max_epochs,
            'min_lr': self.config.qgpo.training.min_lr,
            'num_ensemble': self.config.qgpo.q_network.get('num_ensemble', 5)
        })
        
        # 创建模型
        self.policy = DiffusionPolicy(policy_config).to(self.device)
        self.diffusion_policy = self.policy  # 为了兼容测试
        self.critic = QGPOCritic(critic_config).to(self.device)
        self.q_network = self.critic  # 为了兼容测试
        
        # 模型参数统计
        policy_params = sum(p.numel() for p in self.policy.parameters())
        critic_params = sum(p.numel() for p in self.critic.parameters())
        
        logger.info(f"Policy network parameters: {policy_params:,}")
        logger.info(f"Critic network parameters: {critic_params:,}")
        
    def _init_dataset(self):
        """
        初始化数据集
        """
        self.dataset_manager = DatasetManager(self.config)
        
        # 获取数据加载器
        self.train_loader = self.dataset_manager.get_dataloader('train')
        self.val_loader = self.dataset_manager.get_dataloader('val')
        self.test_loader = self.dataset_manager.get_dataloader('test')
        
        # 在线数据缓冲区
        self.online_buffer = TrajectoryBuffer(
            capacity=self.config.dataset.online_buffer_size
        )
        
        logger.info("Dataset and buffers initialized")
        
    def _init_optimizers(self):
        """
        初始化优化器
        """
        # 策略网络优化器
        self.policy_optimizer = torch.optim.Adam(
            self.policy.parameters(),
            lr=self.config.qgpo.training.policy_lr,
            weight_decay=self.config.qgpo.training.weight_decay
        )
        
        # 学习率调度器
        if self.config.qgpo.training.use_lr_scheduler:
            self.policy_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.policy_optimizer,
                T_max=self.config.qgpo.training.max_epochs,
                eta_min=self.config.qgpo.training.min_lr
            )
        else:
            self.policy_scheduler = None
            
        logger.info("Optimizers initialized")
        
    def _init_utils(self):
        """
        初始化工具类
        """
        # 日志记录器
        self.logger = Logger(self.config.base.log_dir)
        
        # 指标追踪器
        self.metrics_tracker = MetricsTracker()
        
        # 检查点管理器
        self.checkpoint_manager = CheckpointManager(
            checkpoint_dir=self.save_dir,
            max_checkpoints=self.config.base.max_checkpoints
        )
        
        # Wandb初始化
        use_wandb = False
        if hasattr(self.config, 'base') and hasattr(self.config.base, 'use_wandb'):
            use_wandb = self.config.base.use_wandb
        
        if use_wandb:
            project_name = getattr(self.config.base, 'project_name', 'qgpo-soter')
            experiment_name = getattr(self.config.base, 'experiment_name', 'qgpo_experiment')
            wandb.init(
                project=project_name,
                name=experiment_name,
                config=self.config
            )
            
        logger.info("Utility components initialized")
        
    def train(self, num_epochs: Optional[int] = None, start_epoch: int = 0):
        """
        主训练循环
        
        Args:
            num_epochs: 训练轮数，如果为None则使用配置中的值
            start_epoch: 开始轮数
        """
        logger.info("Starting QGPO training...")
        
        if num_epochs is None:
            num_epochs = self.config.qgpo.training.max_epochs
        
        self.current_epoch = start_epoch
        
        for epoch in range(start_epoch, num_epochs):
            self.current_epoch = epoch
            
            # 训练一个epoch
            train_metrics = self._train_epoch()
            
            # 验证
            if epoch % self.config.qgpo.training.val_interval == 0:
                val_metrics = self._validate()
                
                # 记录指标
                self._log_metrics(epoch, train_metrics, val_metrics)
                
                # 保存检查点
                if val_metrics['performance'] > self.best_performance:
                    self.best_performance = val_metrics['performance']
                    self._save_checkpoint(epoch, is_best=True)
                    
            # 定期保存
            if epoch % self.config.qgpo.training.save_interval == 0:
                self._save_checkpoint(epoch, is_best=False)
                
            # 在线数据收集
            if epoch % self.config.qgpo.training.online_data_interval == 0:
                self._collect_online_data()
                
            # 更新学习率
            if self.policy_scheduler is not None:
                self.policy_scheduler.step()
            if self.critic.lr_scheduler is not None:
                self.critic.lr_scheduler.step()
                
        logger.info("Training completed!")
        
    def select_action(self, state, deterministic=False):
        """
        选择动作
        
        Args:
            state: 环境状态
            deterministic: 是否使用确定性策略
            
        Returns:
            action: 选择的动作
        """
        self.policy.eval()
        with torch.no_grad():
            if isinstance(state, np.ndarray):
                state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            elif isinstance(state, torch.Tensor):
                if state.dim() == 1:
                    state = state.unsqueeze(0)
                state = state.to(self.device)
                
            # 使用扩散策略生成动作
            action = self.policy.sample(state, deterministic=deterministic)
            
            if action.dim() > 1:
                action = action.squeeze(0)
                
            return action.cpu().numpy()
        
    def _train_epoch(self) -> Dict[str, float]:
        """
        训练一个epoch
        
        Returns:
            Dict: 训练指标
        """
        self.policy.train()
        self.critic.q_network.train()
        
        epoch_metrics = defaultdict(list)
        
        # 使用tqdm显示进度
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch}")
        
        for batch_idx, batch in enumerate(pbar):
            # 移动数据到设备
            batch = {k: v.to(self.device) for k, v in batch.items()}
            
            # 训练步骤
            metrics = self._train_step(batch)
            
            # 记录指标
            for key, value in metrics.items():
                epoch_metrics[key].append(value)
                
            # 更新进度条
            pbar.set_postfix({
                'policy_loss': f"{metrics['policy_loss']:.4f}",
                'critic_loss': f"{metrics['critic_loss']:.4f}"
            })
            
            self.global_step += 1
            
        # 计算平均指标
        avg_metrics = {key: np.mean(values) for key, values in epoch_metrics.items()}
        
        return avg_metrics
        
    def _train_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """
        单个训练步骤
        
        Args:
            batch: 批次数据
            
        Returns:
            Dict: 训练指标
        """
        state = batch['state']
        action = batch['action']
        reward = batch['reward']
        next_state = batch['next_state']
        done = batch['done']
        
        batch_size = state.shape[0]
        
        # ==================== 训练Critic ====================
        
        # 生成下一状态的动作
        with torch.no_grad():
            # 在分布式训练中，需要使用.module来访问实际的模型
            policy_model = self.policy.module if hasattr(self.policy, 'module') else self.policy
            next_action = policy_model.sample(next_state)
            
        # 计算Q损失
        critic_loss = self.critic.compute_q_loss(
            state, action, reward, next_state, next_action, done,
            gamma=self.config.qgpo.training.gamma
        )
        
        # 更新Critic
        self.critic.optimizer.zero_grad()
        critic_loss.backward()
        
        # 梯度裁剪
        if self.config.qgpo.training.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(
                self.critic.q_network.parameters(),
                self.config.qgpo.training.grad_clip
            )
            
        self.critic.optimizer.step()
        
        # 更新目标网络
        if self.config.qgpo.q_network.use_target_network:
            self.critic.update_target_network(self.config.qgpo.training.target_update_tau)
            
        # ==================== 训练Policy ====================
        
        # 计算Q值用于引导
        with torch.no_grad():
            q_values = self.critic(state, action).squeeze(-1)
            
        # 计算策略损失
        # 在分布式训练中，需要使用.module来访问实际的模型
        policy_model = self.policy.module if hasattr(self.policy, 'module') else self.policy
        policy_loss = policy_model.compute_loss(
            action, state, q_values
        )
        
        # 添加行为克隆损失（可选）
        if self.config.qgpo.training.use_bc_loss:
            bc_weight = self.config.qgpo.training.bc_weight
            
            # 采样动作
            # 在分布式训练中，需要使用.module来访问实际的模型
            policy_model = self.policy.module if hasattr(self.policy, 'module') else self.policy
            sampled_actions = policy_model.sample(state)
            
            # 行为克隆损失
            bc_loss = F.mse_loss(sampled_actions, action)
            
            policy_loss = policy_loss + bc_weight * bc_loss
        else:
            bc_loss = torch.tensor(0.0)
            
        # 更新Policy
        self.policy_optimizer.zero_grad()
        policy_loss.backward()
        
        # 梯度裁剪
        if self.config.qgpo.training.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(
                self.policy.parameters(),
                self.config.qgpo.training.grad_clip
            )
            
        self.policy_optimizer.step()
        
        # ==================== 计算额外指标 ====================
        
        with torch.no_grad():
            # Q值统计
            q_mean = q_values.mean().item()
            q_std = q_values.std().item()
            
            # 动作统计
            action_norm = torch.norm(action, dim=-1).mean().item()
            sampled_action_norm = torch.norm(sampled_actions, dim=-1).mean().item()
            
            # 奖励统计
            reward_mean = reward.mean().item()
            
        metrics = {
            'policy_loss': policy_loss.item(),
            'critic_loss': critic_loss.item(),
            'bc_loss': bc_loss.item(),
            'q_mean': q_mean,
            'q_std': q_std,
            'action_norm': action_norm,
            'sampled_action_norm': sampled_action_norm,
            'reward_mean': reward_mean
        }
        
        return metrics
        
    def _validate(self) -> Dict[str, float]:
        """
        验证模型性能
        
        Returns:
            Dict: 验证指标
        """
        self.policy.eval()
        self.critic.q_network.eval()
        
        val_metrics = defaultdict(list)
        
        with torch.no_grad():
            for batch in self.val_loader:
                batch = {k: v.to(self.device) for k, v in batch.items()}
                
                state = batch['state']
                action = batch['action']
                
                # 策略采样
                sampled_actions = self.policy.sample(state)
                
                # Q值评估
                q_values = self.critic(state, action)
                sampled_q_values = self.critic(state, sampled_actions)
                
                # 计算指标
                action_mse = F.mse_loss(sampled_actions, action)
                q_improvement = (sampled_q_values - q_values).mean()
                
                val_metrics['action_mse'].append(action_mse.item())
                val_metrics['q_improvement'].append(q_improvement.item())
                val_metrics['q_mean'].append(q_values.mean().item())
                val_metrics['sampled_q_mean'].append(sampled_q_values.mean().item())
                
        # 环境评估
        env_metrics = self._evaluate_in_environment()
        val_metrics.update(env_metrics)
        
        # 计算平均指标
        avg_metrics = {key: np.mean(values) for key, values in val_metrics.items()}
        
        # 计算综合性能指标
        avg_metrics['performance'] = avg_metrics.get('avg_return', 0.0) + avg_metrics.get('q_improvement', 0.0)
        
        return avg_metrics
        
    def _evaluate_in_environment(self, num_episodes: int = 5) -> Dict[str, float]:
        """
        在环境中评估策略
        
        Args:
            num_episodes: 评估回合数
            
        Returns:
            Dict: 环境评估指标
        """
        self.policy.eval()
        
        episode_returns = []
        episode_lengths = []
        
        for episode in range(num_episodes):
            state = self.env.reset()
            episode_return = 0.0
            episode_length = 0
            done = False
            
            while not done and episode_length < self.config.env.max_episode_length:
                # 转换状态格式
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
                
                # 策略采样
                with torch.no_grad():
                    action_tensor = self.policy.sample(state_tensor)
                    action = action_tensor.squeeze(0).cpu().numpy()
                    
                # 环境步进
                next_state, reward, done, info = self.env.step(action)
                
                episode_return += reward
                episode_length += 1
                state = next_state
                
            episode_returns.append(episode_return)
            episode_lengths.append(episode_length)
            
        env_metrics = {
            'avg_return': np.mean(episode_returns),
            'std_return': np.std(episode_returns),
            'avg_length': np.mean(episode_lengths),
            'std_length': np.std(episode_lengths)
        }
        
        return env_metrics
        
    def _collect_online_data(self, num_episodes: int = 10):
        """
        收集在线数据
        
        Args:
            num_episodes: 收集回合数
        """
        logger.info(f"Collecting {num_episodes} episodes of online data...")
        
        self.policy.eval()
        
        for episode in range(num_episodes):
            trajectory = {
                'states': [],
                'actions': [],
                'rewards': [],
                'next_states': [],
                'dones': []
            }
            
            state = self.env.reset()
            done = False
            episode_length = 0
            
            while not done and episode_length < self.config.env.max_episode_length:
                # 策略采样
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
                
                with torch.no_grad():
                    action_tensor = self.policy.sample(state_tensor)
                    action = action_tensor.squeeze(0).cpu().numpy()
                    
                # 环境步进
                next_state, reward, done, info = self.env.step(action)
                
                # 存储转移
                trajectory['states'].append(state)
                trajectory['actions'].append(action)
                trajectory['rewards'].append(reward)
                trajectory['next_states'].append(next_state)
                trajectory['dones'].append(done)
                
                state = next_state
                episode_length += 1
                
            # 转换为numpy数组
            for key in trajectory:
                trajectory[key] = np.array(trajectory[key])
                
            # 添加到缓冲区
            self.online_buffer.add_trajectory(trajectory)
            
        logger.info(f"Online data collection completed. Buffer size: {self.online_buffer.size}")
        
    def _log_metrics(self, epoch: int, train_metrics: Dict[str, float], 
                    val_metrics: Dict[str, float]):
        """
        记录训练指标
        
        Args:
            epoch: 当前epoch
            train_metrics: 训练指标
            val_metrics: 验证指标
        """
        # 控制台输出
        logger.info(f"Epoch {epoch}:")
        logger.info(f"  Train - Policy Loss: {train_metrics['policy_loss']:.4f}, "
                   f"Critic Loss: {train_metrics['critic_loss']:.4f}")
        logger.info(f"  Val - Performance: {val_metrics['performance']:.4f}, "
                   f"Avg Return: {val_metrics.get('avg_return', 0.0):.4f}")
        
        # Wandb记录
        if self.config.base.use_wandb:
            log_dict = {}
            
            # 训练指标
            for key, value in train_metrics.items():
                log_dict[f'train/{key}'] = value
                
            # 验证指标
            for key, value in val_metrics.items():
                log_dict[f'val/{key}'] = value
                
            # 学习率
            log_dict['lr/policy'] = self.policy_optimizer.param_groups[0]['lr']
            log_dict['lr/critic'] = self.critic.optimizer.param_groups[0]['lr']
            
            wandb.log(log_dict, step=epoch)
            
        # 本地日志
        self.logger.log_metrics(epoch, train_metrics, val_metrics)
        
    def _save_checkpoint(self, epoch: int, is_best: bool = False):
        """
        保存检查点
        
        Args:
            epoch: 当前epoch
            is_best: 是否为最佳模型
        """
        checkpoint = {
            'epoch': epoch,
            'global_step': self.global_step,
            'best_performance': self.best_performance,
            'policy_state_dict': self.policy.state_dict(),
            'critic_state_dict': self.critic.q_network.state_dict(),
            'policy_optimizer_state_dict': self.policy_optimizer.state_dict(),
            'critic_optimizer_state_dict': self.critic.optimizer.state_dict(),
            'config': self.config
        }
        
        # 添加学习率调度器状态
        if self.policy_scheduler is not None:
            checkpoint['policy_scheduler_state_dict'] = self.policy_scheduler.state_dict()
        if self.critic.lr_scheduler is not None:
            checkpoint['critic_scheduler_state_dict'] = self.critic.lr_scheduler.state_dict()
            
        # 添加目标网络状态
        if self.config.qgpo.q_network.use_target_network:
            checkpoint['target_critic_state_dict'] = self.critic.target_q_network.state_dict()
            
        self.checkpoint_manager.save_checkpoint(checkpoint, epoch, is_best)
        
    def load_checkpoint(self, checkpoint_path: str):
        """
        加载检查点
        
        Args:
            checkpoint_path: 检查点路径
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        # 加载模型状态
        self.policy.load_state_dict(checkpoint['policy_state_dict'])
        self.critic.q_network.load_state_dict(checkpoint['critic_state_dict'])
        
        # 加载优化器状态
        self.policy_optimizer.load_state_dict(checkpoint['policy_optimizer_state_dict'])
        self.critic.optimizer.load_state_dict(checkpoint['critic_optimizer_state_dict'])
        
        # 加载训练状态
        self.current_epoch = checkpoint['epoch']
        self.global_step = checkpoint['global_step']
        self.best_performance = checkpoint['best_performance']
        
        # 加载学习率调度器状态
        if self.policy_scheduler is not None and 'policy_scheduler_state_dict' in checkpoint:
            self.policy_scheduler.load_state_dict(checkpoint['policy_scheduler_state_dict'])
        if self.critic.lr_scheduler is not None and 'critic_scheduler_state_dict' in checkpoint:
            self.critic.lr_scheduler.load_state_dict(checkpoint['critic_scheduler_state_dict'])
            
        # 加载目标网络状态
        if self.config.qgpo.q_network.use_target_network and 'target_critic_state_dict' in checkpoint:
            self.critic.target_q_network.load_state_dict(checkpoint['target_critic_state_dict'])
            
        logger.info(f"Checkpoint loaded from {checkpoint_path}")
        
    def test(self, num_episodes: int = 100) -> Dict[str, float]:
        """
        测试模型性能
        
        Args:
            num_episodes: 测试回合数
            
        Returns:
            Dict: 测试结果
        """
        logger.info(f"Testing model for {num_episodes} episodes...")
        
        test_metrics = self._evaluate_in_environment(num_episodes)
        
        logger.info("Test Results:")
        for key, value in test_metrics.items():
            logger.info(f"  {key}: {value:.4f}")
            
        return test_metrics
        
    def save_model(self, save_path: str):
        """
        保存训练好的模型
        
        Args:
            save_path: 保存路径
        """
        model_dict = {
            'policy_state_dict': self.policy.state_dict(),
            'critic_state_dict': self.critic.q_network.state_dict(),
            'config': self.config
        }
        
        torch.save(model_dict, save_path)
        logger.info(f"Model saved to {save_path}")
        
    def load_model(self, model_path: str):
        """
        加载训练好的模型
        
        Args:
            model_path: 模型路径
        """
        model_dict = torch.load(model_path, map_location=self.device)
        
        self.policy.load_state_dict(model_dict['policy_state_dict'])
        self.critic.q_network.load_state_dict(model_dict['critic_state_dict'])
        
        logger.info(f"Model loaded from {model_path}")
        
    def get_model_info(self):
        """
        获取模型信息
        
        Returns:
            Dict: 模型信息字典
        """
        total_params = sum(p.numel() for p in self.policy.parameters())
        trainable_params = sum(p.numel() for p in self.policy.parameters() if p.requires_grad)
        
        critic_params = sum(p.numel() for p in self.critic.q_network.parameters())
        critic_trainable_params = sum(p.numel() for p in self.critic.q_network.parameters() if p.requires_grad)
        
        model_info = {
            'policy_total_params': total_params,
            'policy_trainable_params': trainable_params,
            'critic_total_params': critic_params,
            'critic_trainable_params': critic_trainable_params,
            'total_model_params': total_params + critic_params,
            'device': str(self.device),
            'policy_type': type(self.policy).__name__,
            'critic_type': type(self.critic).__name__
        }
        
        return model_info


if __name__ == "__main__":
    # 测试QGPO算法
    from config import get_config
    
    config = get_config("debug")
    
    # 创建QGPO算法实例
    qgpo = QGPOAlgorithm(config)
    
    print("QGPO Algorithm created successfully!")
    print(f"Device: {qgpo.device}")
    print(f"Save directory: {qgpo.save_dir}")
    
    # 测试训练一步
    if qgpo.train_loader:
        for batch in qgpo.train_loader:
            batch = {k: v.to(qgpo.device) for k, v in batch.items()}
            metrics = qgpo._train_step(batch)
            print(f"Training step metrics: {metrics}")
            break
    
    print("QGPO Algorithm test completed!")