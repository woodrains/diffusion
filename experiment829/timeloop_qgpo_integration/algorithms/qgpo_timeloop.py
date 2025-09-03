# -*- coding: utf-8 -*-
"""
Timeloop-QGPO集成算法 - 基于Timeloop性能仿真的QGPO算法
Timeloop-QGPO Integration Algorithm - QGPO with Timeloop Performance Simulation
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

# 导入基础QGPO模块
import sys
sys.path.append('/root/GRL-tensortuing/experiment829')

# 从实际的QGPO项目中导入模块
sys.path.insert(0, '/root/GRL-tensortuing/experiment829')
from models import DiffusionPolicy, QGPOCritic
from environment import QGPOEnvironment
from utils import Logger, MetricsTracker
from data.dataset_manager import DatasetManager, TrajectoryBuffer
sys.path.pop(0)

# 导入Timeloop集成模块
from ..reward import TimeloopRewardCalculator
from ..data import SoterDatasetProcessor, TimeloopQGPODataset, create_dataloader

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TimeloopQGPOAlgorithm:
    """
    Timeloop-QGPO集成算法主类
    
    该类继承并扩展了原始QGPO算法，集成了Timeloop性能仿真作为奖励函数。
    主要特性：
    1. 使用Timeloop进行真实硬件性能评估
    2. 支持Soter数据集的CNN层配置
    3. 多目标优化（性能、能耗、面积等）
    4. 缓存和并行优化
    """
    
    def __init__(self, config: EasyDict):
        self.config = config
        
        # 设备配置
        self.device = self._get_device()
        
        # 保存目录
        self.save_dir = self._get_save_dir()
        os.makedirs(self.save_dir, exist_ok=True)
        
        # 初始化Timeloop奖励计算器
        self._init_timeloop_reward()
        
        # 初始化数据处理器
        self._init_data_processor()
        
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
        
        logger.info("Timeloop-QGPO Algorithm initialized successfully")
        
    def _get_device(self) -> str:
        """获取设备配置"""
        if hasattr(self.config, 'base') and hasattr(self.config.base, 'device'):
            return self.config.base.device
        elif hasattr(self.config, 'device'):
            return self.config.device
        else:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            logger.warning(f"Device not found in config, using default: {device}")
            return device
    
    def _get_save_dir(self) -> str:
        """获取保存目录"""
        if hasattr(self.config, 'base') and hasattr(self.config.base, 'save_dir'):
            return self.config.base.save_dir
        else:
            save_dir = './experiments/timeloop_qgpo'
            logger.warning(f"Save directory not found in config, using default: {save_dir}")
            return save_dir
    
    def _init_timeloop_reward(self):
        """初始化Timeloop奖励计算器，采用Soter的方式"""
        logger.info("Initializing Timeloop reward calculator...")
        
        # 基于Soter的TimeloopEnv初始化方式
        self.timeloop_reward = TimeloopRewardCalculator(
            config=self.config
        )
        
        # 采用Soter的维度和质因数分解方式
        self.dim_note = ['N', 'K', 'C', 'P', 'Q', 'R', 'S']
        self.len_dimension = len(self.dim_note)
        
        # 奖励混合权重
        self.timeloop_reward_weight = self.config.get('timeloop_reward_weight', 0.5)
        self.original_reward_weight = 1.0 - self.timeloop_reward_weight
        
        # 性能监控
        self.timeloop_call_count = 0
        self.timeloop_total_time = 0.0
        
        logger.info("Timeloop reward calculator initialized")
    
    def _init_data_processor(self):
        """初始化数据处理器，采用Soter的数据处理方式"""
        logger.info("Initializing Soter dataset processor...")
        
        self.data_processor = SoterDatasetProcessor(
            config=self.config
        )
        
        # 加载和预处理数据
        workload_name = self.config.dataset.get('workload_name', 'deepbench_workload')
        max_layers = self.config.dataset.get('max_layers', None)
        
        dimensions, configs, names = self.data_processor.process_workload(workload_name, max_layers)
        self.layer_dimensions = dimensions
        self.layer_configs = configs
        self.layer_names = names
        
        # 采用Soter的维度质因数分解方式
        self._init_dimension_primes()
        
        logger.info(f"Loaded {len(dimensions)} CNN layers from Soter dataset")
    
    def _init_environment(self):
        """初始化环境，采用Soter的环境管理方式"""
        # 使用Timeloop奖励函数创建环境
        from easydict import EasyDict
        env_config = EasyDict(self.config.env.copy())
        env_config['reward_function'] = self._timeloop_reward_function
        
        # 采用Soter的Environment类的初始化方式
        self.env = QGPOEnvironment(env_config)
        
        # 采用Soter的状态表示方式
        self._init_soter_state_representation()
        
        # 调试：检查环境state_encoder的设备
        if hasattr(self.env, 'state_encoder'):
            print(f"Debug env init: state_encoder device = {next(self.env.state_encoder.parameters()).device}")
        logger.info(f"Environment initialized with Timeloop reward function")
    
    def _init_models(self):
        """初始化模型"""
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
            'temperature': self.config.qgpo.diffusion_policy.temperature
        })
        
        # 初始化扩散策略
        self.policy = DiffusionPolicy(policy_config).to(self.device)
        print(f"Debug init: policy device after .to() = {next(self.policy.parameters()).device}")
        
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
            'use_target_network': self.config.qgpo.q_network.use_target_network,
            'q_network_type': self.config.qgpo.q_network.q_network_type,
            'target_update_tau': self.config.qgpo.training.target_update_tau,
            'learning_rate': self.config.qgpo.training.critic_lr,
            'weight_decay': self.config.qgpo.training.weight_decay,
            'use_lr_scheduler': self.config.qgpo.training.use_lr_scheduler,
            'max_epochs': self.config.qgpo.training.max_epochs,
            'min_lr': self.config.qgpo.training.get('min_lr', 1e-6)
        })
        
        # 初始化Critic
        self.critic = QGPOCritic(critic_config).to(self.device)
        
        logger.info("Models initialized")
    
    def _init_dataset(self):
        """初始化数据集"""
        from ..data.dataset_processor import TimeloopQGPODataset, create_dataloader
        
        # 处理工作负载数据
        dimensions, configs, names = self.data_processor.process_workload(
            workload_name=self.config.dataset.workload_name,
            max_layers=self.config.dataset.get('max_layers', None)
        )
        
        # 创建完整数据集
        full_dataset = TimeloopQGPODataset(dimensions, configs, names)
        
        # 分割训练和验证集
        train_ratio = self.config.dataset.train_ratio
        train_size = int(len(full_dataset) * train_ratio)
        val_size = len(full_dataset) - train_size
        
        train_dataset, val_dataset = torch.utils.data.random_split(
            full_dataset, [train_size, val_size]
        )
        
        # 创建数据加载器
        from torch.utils.data import DataLoader
        
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.qgpo.training.batch_size,
            shuffle=True,
            num_workers=2,
            pin_memory=True
        )
        
        self.val_loader = DataLoader(
            val_dataset,
            batch_size=self.config.qgpo.training.batch_size,
            shuffle=False,
            num_workers=2,
            pin_memory=True
        )
        
        # 在线数据缓冲区
        self.online_buffer = TrajectoryBuffer(
            capacity=self.config.qgpo.training.online_buffer_size
        )
        
        logger.info(f"Dataset initialized: {len(train_dataset)} train, {len(val_dataset)} val")
    
    def _init_optimizers(self):
        """初始化优化器"""
        # 策略优化器
        self.policy_optimizer = torch.optim.Adam(
            self.policy.parameters(),
            lr=self.config.qgpo.training.policy_lr,
            weight_decay=self.config.qgpo.training.weight_decay
        )
        
        # 策略学习率调度器
        if self.config.qgpo.training.use_lr_scheduler:
            self.policy_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.policy_optimizer,
                T_max=self.config.qgpo.training.max_epochs
            )
        else:
            self.policy_scheduler = None
        
        # Critic优化器在QGPOCritic内部初始化
        
        logger.info("Optimizers initialized")
    
    def _init_utils(self):
        """初始化工具组件"""
        # 日志记录器
        self.logger = Logger(self.save_dir)
        
        # 指标跟踪器
        self.metrics_tracker = MetricsTracker()
        
        # 检查点管理器 (简化版本)
        self.checkpoint_dir = os.path.join(self.save_dir, 'checkpoints')
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        self.max_checkpoints = getattr(self.config.qgpo.training, 'max_checkpoints', 5)
        
        # Wandb初始化
        use_wandb = getattr(self.config.base, 'use_wandb', False)
        if use_wandb:
            project_name = getattr(self.config.base, 'project_name', 'timeloop-qgpo')
            experiment_name = getattr(self.config.base, 'experiment_name', 'timeloop_qgpo_experiment')
            wandb.init(
                project=project_name,
                name=experiment_name,
                config=self.config
            )
        
        logger.info("Utility components initialized")
    
    def _timeloop_reward_function(self, state: np.ndarray, action: np.ndarray) -> float:
        """
        Timeloop奖励函数，采用Soter的方式
        
        Args:
            state: 环境状态（CNN层配置）
            action: 动作（映射策略）
            
        Returns:
            float: 奖励值
        """
        import time
        start_time = time.time()
        
        try:
            # 采用Soter的动作到Timeloop配置转换方式
            timeloop_config = self._action_to_timeloop_config_soter_style(action, state)
            
            # 使用Soter风格的性能评估方式
            # 将状态转换为问题维度格式
            problem_dimensions = self._state_to_problem_dimensions(state)
            
            # 使用Soter风格的编码和评估
            program = self.timeloop_reward.encode_action_to_program_soter_style(action, problem_dimensions)
            layer_dims = self.timeloop_reward._problem_dimensions_to_layer_dims(problem_dimensions)
            
            # 运行Timeloop模拟
            performance_metrics = self.timeloop_reward.run_timeloop_simulation(program, layer_dims, 0)
            
            # 采用Soter的奖励计算方式
            reward = self.timeloop_reward.calculate_reward_soter_style(performance_metrics)
            
            # 更新性能统计
            self.timeloop_call_count += 1
            self.timeloop_total_time += time.time() - start_time
            
            return reward
            
        except Exception as e:
            logger.warning(f"Timeloop reward calculation failed: {e}")
            # 返回默认惩罚值
            return -1.0
    
    def _timeloop_reward_function_batch(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """
        批量Timeloop奖励函数
        
        Args:
            states: 状态张量 [batch_size, state_dim]
            actions: 动作张量 [batch_size, action_dim]
            
        Returns:
            rewards: Timeloop计算的奖励 [batch_size]
        """
        import time
        start_time = time.time()
        
        batch_size = states.shape[0]
        
        # 转换为numpy
        states_np = states.detach().cpu().numpy()
        actions_np = actions.detach().cpu().numpy()
        
        try:
            # 使用批量评估方法
            rewards_np, metrics_list = self.timeloop_reward.evaluate_batch(actions_np, states_np)
            
            # 保存最新的Timeloop性能指标供日志使用
            self._latest_timeloop_metrics = metrics_list
            
            # 输出第一个样本的Timeloop具体数值用于调试
            if len(metrics_list) > 0:
                metrics = metrics_list[0]
                reward = rewards_np[0]
                logger.info(f"Timeloop Output - Cycles: {metrics.cycles:.2f}, Energy: {metrics.energy:.4f}, EDP: {metrics.edp:.4f}, Valid: {metrics.valid}, Reward: {reward:.4f}")
            
            rewards = rewards_np.tolist()
            
            # 更新性能统计
            self.timeloop_call_count += batch_size
            self.timeloop_total_time += time.time() - start_time
            
            # 转换回张量
            return torch.tensor(rewards, dtype=torch.float32, device=self.device)
            
        except Exception as e:
            logger.warning(f"Timeloop batch reward calculation failed: {e}")
            # 返回零奖励作为fallback
            return torch.zeros(batch_size, dtype=torch.float32, device=self.device)
    
    def _state_to_layer_config(self, state: np.ndarray) -> Dict[str, int]:
        """
        将状态向量转换为CNN层配置
        
        Args:
            state: 状态向量
            
        Returns:
            Dict: CNN层配置
        """
        # 根据状态空间定义解析状态，处理不同长度的状态向量
        layer_config = {
            'N': int(state[0]) if len(state) > 0 else 1,  # Batch size
            'C': int(state[1]) if len(state) > 1 else 3,  # Input channels
            'H': int(state[2]) if len(state) > 2 else 32,  # Input height
            'W': int(state[3]) if len(state) > 3 else 32,  # Input width
            'K': int(state[4]) if len(state) > 4 else 64,  # Output channels
            'R': int(state[5]) if len(state) > 5 else 3,  # Filter height
            'S': int(state[6]) if len(state) > 6 else 3,  # Filter width
            'P': int(state[7]) if len(state) > 7 else 30,  # Output height
            'Q': int(state[8]) if len(state) > 8 else 30   # Output width
        }
        
        return layer_config
    
    def _action_to_mapping(self, action: np.ndarray) -> Dict[str, Any]:
        """
        将动作向量转换为映射策略
        
        Args:
            action: 动作向量
            
        Returns:
            Dict: 映射策略配置
        """
        # 根据动作空间定义解析动作
        mapping_action = {
            'spatial_mapping': {
                'X': int(action[0]),
                'Y': int(action[1])
            },
            'temporal_mapping': {
                'factors': action[2:].tolist()
            }
        }
        
        return mapping_action
    
    def _state_to_problem_dimensions(self, state):
        """将QGPO状态转换为Soter风格的问题维度格式"""
        if isinstance(state, torch.Tensor):
            state_np = state.detach().cpu().numpy()
        else:
            state_np = np.array(state)
            
        # 假设state包含CNN层的维度信息
        if len(state_np.shape) > 0 and state_np.shape[0] >= 7:
            return {
                'N': int(state_np[0]),  # 批次大小
                'K': int(state_np[1]),  # 输出通道数
                'C': int(state_np[2]),  # 输入通道数
                'P': int(state_np[3]),  # 输出高度
                'Q': int(state_np[4]),  # 输出宽度
                'R': int(state_np[5]),  # 滤波器高度
                'S': int(state_np[6])   # 滤波器宽度
            }
        else:
            # 默认问题维度
            return {
                'N': 1, 'K': 64, 'C': 3, 'P': 32, 'Q': 32, 'R': 3, 'S': 3
            }
    
    def _action_to_timeloop_config_soter_style(self, action, state):
        """采用Soter的方式将动作转换为Timeloop配置"""
        # 采用Soter的解决方案编码方式
        # action应该是类似Soter中final_trg_seq的格式
        
        # 解析状态中的问题维度
        dimension = self._extract_dimension_from_state(state)
        
        # 采用Soter的映射配置生成方式
        config = {
            'dimension': dimension,
            'solution': self._decode_action_soter_style(action),
            'arch_config': self._get_arch_config_soter_style(),
            'problem_config': self._get_problem_config_soter_style(dimension),
            'mapping_config': self._get_mapping_config_soter_style(action)
        }
        
        return config
    
    def _decode_action_soter_style(self, action):
        """采用Soter的方式解码动作"""
        # 将QGPO的动作转换为Soter的解决方案格式
        # action应该包含每个缓冲区级别的tile大小、并行性等信息
        
        # 转换为Soter的sol格式 [level*steps_per_level, num_primes+3]
        steps_per_level = 7
        num_buffer_levels = getattr(self.timeloop_reward, 'num_buffer_levels', 3)
        
        solution = np.zeros((num_buffer_levels * steps_per_level, len(self.prime_list) + 3))
        
        # 填充解决方案矩阵
        for level in range(num_buffer_levels):
            for step in range(steps_per_level):
                idx = level * steps_per_level + step
                # 维度顺序 (order_action)
                solution[idx, 0] = step  # 维度索引
                # tile大小的质因数分解
                # 并行性标志
                # 空间tile大小
        
        return solution
    
    def _extract_dimension_from_state(self, state):
        """从状态中提取维度信息"""
        if isinstance(state, np.ndarray) and len(state) >= 7:
            return {
                'N': int(state[0]),
                'K': int(state[1]), 
                'C': int(state[2]),
                'P': int(state[3]),
                'Q': int(state[4]),
                'R': int(state[5]),
                'S': int(state[6])
            }
        else:
            # 默认维度
            return {'N': 1, 'K': 64, 'C': 3, 'P': 32, 'Q': 32, 'R': 3, 'S': 3}
    
    def _get_arch_config_soter_style(self):
        """获取Soter风格的架构配置"""
        # 返回架构配置，类似Soter的arch.yaml
        return getattr(self.timeloop_reward, 'arch_config', {})
    
    def _get_problem_config_soter_style(self, dimension):
        """获取Soter风格的问题配置"""
        # 返回问题配置，类似Soter的problem.yaml
        return {
            'problem': {
                'shape': {
                    'name': 'CNN-Layer',
                    'dimensions': dimension
                }
            }
        }
    
    def _get_mapping_config_soter_style(self, action):
        """获取Soter风格的映射配置"""
        # 返回映射配置，类似Soter的map.yaml
        return {
            'mapping': {
                'solution': self._decode_action_soter_style(action)
            }
        }
    
    def _calculate_soter_style_reward(self, performance_metrics):
        """采用Soter的奖励计算方式"""
        if isinstance(performance_metrics, dict):
            # 提取关键性能指标
            cycles = performance_metrics.get('cycles', float('inf'))
            energy = performance_metrics.get('energy', float('inf'))
            valid = performance_metrics.get('valid', False)
            
            if not valid or cycles == float('inf') or energy == float('inf'):
                return -1000.0
            
            # 计算EDP (Energy-Delay Product)
            edp = cycles * energy
            
            # 归一化奖励 (越小越好，所以取负数)
            reward = -np.log(edp + 1e-10)
            
            return reward
        else:
            return performance_metrics if isinstance(performance_metrics, (int, float)) else -1000.0
    
    def train(self, num_epochs: Optional[int] = None, start_epoch: int = 0):
        """
        主训练循环
        
        Args:
            num_epochs: 训练轮数
            start_epoch: 开始轮数
        """
        logger.info("Starting Timeloop-QGPO training...")
        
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
            
            # 在线数据收集（使用Timeloop奖励）
            if epoch % self.config.qgpo.training.online_data_interval == 0:
                self._collect_online_data()
            
            # 更新学习率
            if self.policy_scheduler is not None:
                self.policy_scheduler.step()
            if hasattr(self.critic, 'lr_scheduler') and self.critic.lr_scheduler is not None:
                self.critic.lr_scheduler.step()
        
        logger.info("Timeloop-QGPO training completed!")
    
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
            batch = {k: v.to(self.device) if hasattr(v, 'to') else v for k, v in batch.items()}
            
            # 训练步骤（包含Timeloop奖励计算）
            metrics = self._train_step_with_timeloop(batch)
            
            # 记录指标
            for key, value in metrics.items():
                epoch_metrics[key].append(value)
            
            # 更新进度条
            pbar.set_postfix({
                'policy_loss': f"{metrics['policy_loss']:.4f}",
                'critic_loss': f"{metrics['critic_loss']:.4f}",
                'timeloop_reward': f"{metrics.get('timeloop_reward', 0.0):.4f}"
            })
            
            self.global_step += 1
        
        # 计算平均指标
        avg_metrics = {key: np.mean(values) for key, values in epoch_metrics.items()}
        
        return avg_metrics
    
    def _train_step_with_timeloop(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """
        包含Timeloop奖励计算的训练步骤
        
        Args:
            batch: 批次数据
            
        Returns:
            Dict: 训练指标
        """
        # 从数据集获取维度信息作为状态
        state = batch['dimensions']  # 使用层维度作为状态
        config = batch['config']  # 层配置信息
        name = batch['name']  # 层名称
        
        print(f"Debug train: state device = {state.device}, self.device = {self.device}")
        print(f"Debug train: policy device = {next(self.policy.parameters()).device}")
        
        # 为QGPO训练生成模拟的动作、下一状态、奖励和完成标志
        batch_size = state.shape[0]
        action_dim = self.config.qgpo.policy.action_dim
        
        # 生成随机动作（在实际应用中，这应该来自策略网络）
        action = torch.randn(batch_size, action_dim, device=self.device)
        
        # 下一状态可以是当前状态的轻微变化或相同
        next_state = state + torch.randn_like(state) * 0.01
        
        # 使用Timeloop计算奖励
        reward = self._compute_timeloop_reward(state, action, config)
        
        # 设置完成标志（对于层级优化，通常不会提前结束）
        done = torch.zeros(batch_size, dtype=torch.bool, device=self.device)
        
        # ==================== 使用Timeloop重新计算奖励 ====================
        
        # 批量计算Timeloop奖励
        timeloop_rewards = self._timeloop_reward_function_batch(state, action)
        
        # 混合原始奖励和Timeloop奖励
        print(f"Debug: config.reward keys: {list(self.config.reward.keys()) if hasattr(self.config, 'reward') else 'No reward config'}")
        alpha = getattr(self.config.reward, 'timeloop_weight', 0.5)  # 默认值0.5
        combined_reward = alpha * timeloop_rewards + (1 - alpha) * reward
        
        # ==================== 训练Critic ====================
        
        # 生成下一状态的动作
        with torch.no_grad():
            policy_model = self.policy.module if hasattr(self.policy, 'module') else self.policy
            next_action = policy_model.sample(next_state)
            
            # 计算目标Q值
            if self.config.qgpo.q_network.use_target_network:
                target_q = self.critic.target_q_network(next_state, next_action).squeeze(-1)
            else:
                target_q = self.critic.q_network(next_state, next_action).squeeze(-1)
            
            # 计算TD目标
            gamma = self.config.qgpo.training.discount_factor
            td_target = combined_reward + gamma * target_q * (~done).float()
        
        # 计算当前Q值
        current_q = self.critic.q_network(state, action).squeeze(-1)
        
        # 计算Critic损失
        critic_loss = F.mse_loss(current_q, td_target)
        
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
        policy_model = self.policy.module if hasattr(self.policy, 'module') else self.policy
        policy_loss = policy_model.compute_loss(action, state, q_values)
        
        # 添加行为克隆损失（可选）
        if self.config.qgpo.training.use_bc_loss:
            bc_weight = self.config.qgpo.training.bc_weight
            sampled_actions = policy_model.sample(state)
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
        
        # ==================== 计算指标 ====================
        
        with torch.no_grad():
            # Q值统计
            q_mean = q_values.mean().item()
            q_std = q_values.std().item()
            
            # 动作统计
            action_norm = torch.norm(action, dim=-1).mean().item()
            
            # 奖励统计
            original_reward_mean = reward.mean().item()
            timeloop_reward_mean = timeloop_rewards.mean().item()
            combined_reward_mean = combined_reward.mean().item()
        
        # 获取最新的Timeloop性能指标
        latest_metrics = getattr(self, '_latest_timeloop_metrics', None)
        timeloop_cycles = 0.0
        timeloop_energy = 0.0
        timeloop_edp = 0.0
        timeloop_valid_count = 0
        
        if latest_metrics and len(latest_metrics) > 0:
            # 计算批次中的平均性能指标
            valid_metrics = [m for m in latest_metrics if m.valid]
            if valid_metrics:
                timeloop_cycles = np.mean([m.cycles for m in valid_metrics])
                timeloop_energy = np.mean([m.energy for m in valid_metrics])
                timeloop_edp = np.mean([m.edp for m in valid_metrics])
                timeloop_valid_count = len(valid_metrics)
        
        metrics = {
            'policy_loss': policy_loss.item(),
            'critic_loss': critic_loss.item(),
            'bc_loss': bc_loss.item(),
            'q_mean': q_mean,
            'q_std': q_std,
            'action_norm': action_norm,
            'original_reward': original_reward_mean,
            'timeloop_reward': timeloop_reward_mean,
            'combined_reward': combined_reward_mean,
            'timeloop_call_count': self.timeloop_call_count,
            'timeloop_avg_time': self.timeloop_total_time / max(self.timeloop_call_count, 1),
            'timeloop_cycles': timeloop_cycles,
            'timeloop_energy': timeloop_energy,
            'timeloop_edp': timeloop_edp,
            'timeloop_valid_count': timeloop_valid_count
        }
            
        return metrics
        
    def _compute_timeloop_reward(self, state, action, config):
        """计算Timeloop奖励
        
        Args:
            state: 状态张量
            action: 动作张量
            config: 配置信息
            
        Returns:
            torch.Tensor: 奖励张量
        """
        batch_size = state.shape[0]
        rewards = []
        
        for i in range(batch_size):
            try:
                # 使用Timeloop奖励函数计算单个样本的奖励
                # 首先编码动作为程序矩阵
                program = self.timeloop_reward.encode_action_to_program(
                    action[i].cpu().numpy(),
                    state[i].cpu().numpy()
                )
                # 运行Timeloop仿真获取性能指标
                metrics = self.timeloop_reward.run_timeloop_simulation(
                    program, state[i].cpu().numpy()
                )
                # 计算奖励
                single_reward = self.timeloop_reward.calculate_reward(metrics)
                rewards.append(single_reward)
            except Exception as e:
                # 如果计算失败，使用默认奖励
                self.logger.warning(f"Timeloop reward computation failed: {e}")
                rewards.append(-1.0)
        
        return torch.tensor(rewards, dtype=torch.float32, device=self.device)
    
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
                # 只对tensor类型的值调用.to()方法
                batch = {k: v.to(self.device) if hasattr(v, 'to') else v for k, v in batch.items()}
                
                state = batch['dimensions']  # 修正键名
                print(f"Debug: state device = {state.device}, self.device = {self.device}")
                print(f"Debug: policy device = {next(self.policy.parameters()).device}")
                
                # 生成随机动作用于验证
                action = torch.randn(state.shape[0], self.config.env.action_space.action_dim, device=self.device)
                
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
        
        # 环境评估（使用Timeloop奖励）
        env_metrics = self._evaluate_in_environment()
        val_metrics.update(env_metrics)
        
        # 计算平均指标
        avg_metrics = {key: np.mean(values) for key, values in val_metrics.items()}
        
        # 计算综合性能指标
        avg_metrics['performance'] = (
            avg_metrics.get('avg_return', 0.0) + 
            avg_metrics.get('q_improvement', 0.0)
        )
        
        return avg_metrics
    
    def _evaluate_in_environment(self, num_episodes: int = 5) -> Dict[str, float]:
        """
        在环境中评估策略（使用Timeloop奖励）
        
        Args:
            num_episodes: 评估回合数
            
        Returns:
            Dict: 环境评估指标
        """
        self.policy.eval()
        
        episode_returns = []
        episode_lengths = []
        timeloop_rewards = []
        
        for episode in range(num_episodes):
            state = self.env.reset()
            episode_return = 0.0
            episode_length = 0
            episode_timeloop_reward = 0.0
            done = False
            
            while not done and episode_length < self.config.env.max_episode_length:
                # 转换状态格式
                if isinstance(state, torch.Tensor):
                    state_tensor = state.unsqueeze(0).to(self.device)
                else:
                    state_tensor = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
                print(f"Debug env eval: state_tensor device = {state_tensor.device}")
                print(f"Debug env eval: policy device = {next(self.policy.parameters()).device}")
                
                # 策略采样
                with torch.no_grad():
                    action_tensor = self.policy.sample(state_tensor)
                    print(f"Debug env eval: action_tensor device = {action_tensor.device}")
                    action = action_tensor.squeeze(0).cpu().numpy()
                
                # 计算Timeloop奖励
                timeloop_reward = self._timeloop_reward_function(state, action)
                episode_timeloop_reward += timeloop_reward
                
                # 环境步进
                next_state, reward, done, info = self.env.step(action)
                
                episode_return += reward
                episode_length += 1
                state = next_state
            
            episode_returns.append(episode_return)
            episode_lengths.append(episode_length)
            timeloop_rewards.append(episode_timeloop_reward)
        
        env_metrics = {
            'avg_return': np.mean(episode_returns),
            'std_return': np.std(episode_returns),
            'avg_length': np.mean(episode_lengths),
            'std_length': np.std(episode_lengths),
            'avg_timeloop_reward': np.mean(timeloop_rewards),
            'std_timeloop_reward': np.std(timeloop_rewards)
        }
        
        return env_metrics
    
    def _collect_online_data(self, num_episodes: int = 10):
        """
        收集在线数据（使用Timeloop奖励）
        
        Args:
            num_episodes: 收集回合数
        """
        logger.info(f"Collecting {num_episodes} episodes of online data with Timeloop rewards...")
        
        self.policy.eval()
        
        for episode in range(num_episodes):
            trajectory = {
                'states': [],
                'actions': [],
                'rewards': [],
                'timeloop_rewards': [],
                'next_states': [],
                'dones': []
            }
            
            state = self.env.reset()
            done = False
            episode_length = 0
            
            while not done and episode_length < self.config.env.max_episode_length:
                # 策略采样
                if isinstance(state, torch.Tensor):
                    state_tensor = state.unsqueeze(0).to(self.device)
                else:
                    state_tensor = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
                
                with torch.no_grad():
                    action_tensor = self.policy.sample(state_tensor)
                    action = action_tensor.squeeze(0).cpu().numpy()
                
                # 计算Timeloop奖励
                timeloop_reward = self._timeloop_reward_function(state, action)
                
                # 环境步进
                next_state, reward, done, info = self.env.step(action)
                
                # 存储转移
                trajectory['states'].append(state)
                trajectory['actions'].append(action)
                trajectory['rewards'].append(reward)
                trajectory['timeloop_rewards'].append(timeloop_reward)
                trajectory['next_states'].append(next_state)
                trajectory['dones'].append(done)
                
                state = next_state
                episode_length += 1
            
            # 转换为numpy数组
            for key in trajectory:
                if len(trajectory[key]) > 0:
                    # 检查是否为torch张量，如果是则先分离梯度并转移到CPU
                    if isinstance(trajectory[key][0], torch.Tensor):
                        trajectory[key] = [t.detach().cpu() if t.is_cuda else t.detach() for t in trajectory[key]]
                trajectory[key] = np.array(trajectory[key])
            
            # 添加到缓冲区
            self.online_buffer.push(trajectory)
        
        logger.info(f"Online data collection completed. Buffer size: {len(self.online_buffer)}")
    
    def _log_metrics(self, epoch: int, train_metrics: Dict[str, float], 
                     val_metrics: Dict[str, float]):
        """
        记录训练指标
        
        Args:
            epoch: 当前轮数
            train_metrics: 训练指标
            val_metrics: 验证指标
        """
        # 控制台输出
        logger.info(f"Epoch {epoch}:")
        logger.info(f"  Train - Policy Loss: {train_metrics['policy_loss']:.4f}, "
                   f"Critic Loss: {train_metrics['critic_loss']:.4f}, "
                   f"Timeloop Reward: {train_metrics.get('timeloop_reward', 0.0):.4f}")
        
        # 显示详细的Timeloop性能指标
        timeloop_cycles = train_metrics.get('timeloop_cycles', 0.0)
        timeloop_energy = train_metrics.get('timeloop_energy', 0.0)
        timeloop_edp = train_metrics.get('timeloop_edp', 0.0)
        timeloop_valid_count = train_metrics.get('timeloop_valid_count', 0)
        
        logger.info(f"  Timeloop Metrics - Cycles: {timeloop_cycles:.2f}, "
                   f"Energy: {timeloop_energy:.4f}, EDP: {timeloop_edp:.4f}, "
                   f"Valid Simulations: {timeloop_valid_count}")
        
        logger.info(f"  Val - Performance: {val_metrics['performance']:.4f}, "
                   f"Avg Return: {val_metrics.get('avg_return', 0.0):.4f}, "
                   f"Avg Timeloop Reward: {val_metrics.get('avg_timeloop_reward', 0.0):.4f}")
        
        # Wandb记录
        if wandb.run is not None:
            wandb_metrics = {
                'epoch': epoch,
                'train/policy_loss': train_metrics['policy_loss'],
                'train/critic_loss': train_metrics['critic_loss'],
                'train/timeloop_reward': train_metrics.get('timeloop_reward', 0.0),
                'train/combined_reward': train_metrics.get('combined_reward', 0.0),
                'train/timeloop_cycles': train_metrics.get('timeloop_cycles', 0.0),
                'train/timeloop_energy': train_metrics.get('timeloop_energy', 0.0),
                'train/timeloop_edp': train_metrics.get('timeloop_edp', 0.0),
                'train/timeloop_valid_count': train_metrics.get('timeloop_valid_count', 0),
                'val/performance': val_metrics['performance'],
                'val/avg_return': val_metrics.get('avg_return', 0.0),
                'val/avg_timeloop_reward': val_metrics.get('avg_timeloop_reward', 0.0)
            }
            wandb.log(wandb_metrics)
        
        # 本地日志文件
        self.logger.log_metrics(epoch, train_metrics, val_metrics)
    
    def _save_checkpoint(self, epoch: int, is_best: bool = False):
        """
        保存检查点
        
        Args:
            epoch: 当前轮数
            is_best: 是否为最佳模型
        """
        checkpoint = {
            'epoch': epoch,
            'global_step': self.global_step,
            'policy_state_dict': self.policy.state_dict(),
            'critic_state_dict': self.critic.state_dict(),
            'policy_optimizer_state_dict': self.policy_optimizer.state_dict(),
            'critic_optimizer_state_dict': self.critic.optimizer.state_dict(),
            'best_performance': self.best_performance,
            'config': self.config
        }
        
        if self.policy_scheduler is not None:
            checkpoint['policy_scheduler_state_dict'] = self.policy_scheduler.state_dict()
        
        # 简化的检查点保存逻辑
        checkpoint_path = os.path.join(self.checkpoint_dir, f'checkpoint_epoch_{epoch}.pth')
        torch.save(checkpoint, checkpoint_path)
        
        if is_best:
            best_path = os.path.join(self.checkpoint_dir, 'best_model.pth')
            torch.save(checkpoint, best_path)
            logger.info(f"Best model saved at epoch {epoch}")
        
        # 清理旧的检查点
        self._cleanup_old_checkpoints()
        
        logger.info(f"Checkpoint saved: {checkpoint_path}")
    
    def _cleanup_old_checkpoints(self):
        """清理旧的检查点文件"""
        import glob
        checkpoint_files = glob.glob(os.path.join(self.checkpoint_dir, 'checkpoint_epoch_*.pth'))
        if len(checkpoint_files) > self.max_checkpoints:
            # 按修改时间排序，删除最旧的文件
            checkpoint_files.sort(key=os.path.getmtime)
            for old_file in checkpoint_files[:-self.max_checkpoints]:
                try:
                    os.remove(old_file)
                    logger.info(f"Removed old checkpoint: {old_file}")
                except Exception as e:
                    logger.warning(f"Failed to remove old checkpoint {old_file}: {e}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """
        加载检查点
        
        Args:
            checkpoint_path: 检查点路径
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.policy.load_state_dict(checkpoint['policy_state_dict'])
        self.critic.load_state_dict(checkpoint['critic_state_dict'])
        self.policy_optimizer.load_state_dict(checkpoint['policy_optimizer_state_dict'])
        self.critic.optimizer.load_state_dict(checkpoint['critic_optimizer_state_dict'])
        
        if self.policy_scheduler is not None and 'policy_scheduler_state_dict' in checkpoint:
            self.policy_scheduler.load_state_dict(checkpoint['policy_scheduler_state_dict'])
        
        self.current_epoch = checkpoint['epoch']
        self.global_step = checkpoint['global_step']
        self.best_performance = checkpoint['best_performance']
        
        logger.info(f"Checkpoint loaded from {checkpoint_path}")
    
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
    
    def _init_dimension_primes(self):
        """初始化维度质因数分解，采用Soter的方式"""
        # 采用Soter的质因数分解方式
        self.prime_list = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47]
        self.max_prime_factor = 5  # 最大质因数个数
        
    def _init_soter_state_representation(self):
        """初始化Soter的状态表示方式"""
        # 采用Soter的状态编码方式
        self.state_encoding_dim = self.len_dimension * self.max_prime_factor
        
    def _encode_dimension_soter_style(self, dimension_dict):
        """采用Soter的维度编码方式"""
        encoded_state = []
        for dim_name in self.dim_note:
            dim_value = dimension_dict.get(dim_name, 1)
            # 质因数分解
            prime_factors = self._factorize_dimension(dim_value)
            encoded_state.extend(prime_factors)
        return encoded_state
    
    def _factorize_dimension(self, value):
        """维度质因数分解，采用Soter的方式"""
        factors = [0] * self.max_prime_factor
        for i, prime in enumerate(self.prime_list[:self.max_prime_factor]):
            while value % prime == 0 and i < self.max_prime_factor:
                factors[i] += 1
                value //= prime
        return factors
    
    def _state_to_problem_dimensions(self, state):
        """将QGPO状态转换为Soter风格的问题维度格式"""
        if isinstance(state, torch.Tensor):
            state_np = state.detach().cpu().numpy()
        else:
            state_np = np.array(state)
            
        # 假设state包含CNN层的维度信息
        if len(state_np.shape) > 0 and state_np.shape[0] >= 7:
            return {
                'N': int(state_np[0]),  # 批次大小
                'K': int(state_np[1]),  # 输出通道数
                'C': int(state_np[2]),  # 输入通道数
                'P': int(state_np[3]),  # 输出高度
                'Q': int(state_np[4]),  # 输出宽度
                'R': int(state_np[5]),  # 滤波器高度
                'S': int(state_np[6])   # 滤波器宽度
            }
        else:
            # 默认问题维度
            return {
                'N': 1, 'K': 64, 'C': 3, 'P': 32, 'Q': 32, 'R': 3, 'S': 3
            }