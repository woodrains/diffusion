# -*- coding: utf-8 -*-
"""
QGPO环境适配层 - 将Soter环境适配为QGPO可用的强化学习环境
QGPO Environment Adapter - Adapts Soter environment for QGPO algorithm
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Union, Optional
from easydict import EasyDict
from tensordict import TensorDict

# 添加Soter路径到系统路径
sys.path.append('/root/Soter_v4/Soter_v4/Soter')

class StateEncoder(nn.Module):
    """
    状态编码器 - 将原始Soter状态编码为扩散模型可处理的向量
    State Encoder - Encodes raw Soter states into vectors for diffusion model
    """
    
    def __init__(self, config: EasyDict):
        super().__init__()
        self.config = config
        
        # 获取状态空间配置
        state_config = getattr(config, 'state_space', config)
        
        # 序列编码器 - 编码当前映射序列
        self.sequence_encoder = nn.Sequential(
            nn.Linear(state_config.steps_per_level * state_config.num_buffer_levels * 4, 128),
            nn.ReLU(),
            nn.Linear(128, 64)
        )
        
        # 约束编码器 - 编码硬件约束信息
        self.constraint_encoder = nn.Sequential(
            nn.Linear(state_config.dimension_size + state_config.max_prime_factors * 2, 128),
            nn.ReLU(), 
            nn.Linear(128, 64)
        )
        
        # 架构编码器 - 编码硬件架构信息
        self.arch_encoder = nn.Sequential(
            nn.Linear(state_config.num_buffer_levels * 2, 64),
            nn.ReLU(),
            nn.Linear(64, 32)
        )
        
        # 问题编码器 - 编码张量计算问题
        self.problem_encoder = nn.Sequential(
            nn.Linear(state_config.dimension_size + state_config.max_prime_factors, 64),
            nn.ReLU(),
            nn.Linear(64, 32)
        )
        
        # 最终投影层
        self.final_projection = nn.Linear(64 + 64 + 32 + 32, state_config.state_dim)
        
    def encode_sequence(self, trg_seq: List) -> torch.Tensor:
        """
        编码当前映射序列
        
        Args:
            trg_seq: 目标序列，包含已执行的映射动作
            
        Returns:
            torch.Tensor: 编码后的序列特征
        """
        # 将序列转换为固定长度的向量
        seq_features = []
        state_config = getattr(self.config, 'state_space', self.config)
        max_len = state_config.steps_per_level * state_config.num_buffer_levels
        
        for i in range(max_len):
            if i < len(trg_seq):
                # 提取动作特征: [order, tile_size, parallel, spatial_tile]
                action = trg_seq[i]
                tile_size = action.get('tile_size', [1])
                spatial_tile = action.get('spatial_tile', [1])
                
                # 确保tile_size和spatial_tile是列表，并取平均值或第一个值
                if isinstance(tile_size, list):
                    tile_size_val = sum(tile_size) / len(tile_size) if tile_size else 1
                else:
                    tile_size_val = tile_size
                    
                if isinstance(spatial_tile, list):
                    spatial_tile_val = sum(spatial_tile) / len(spatial_tile) if spatial_tile else 1
                else:
                    spatial_tile_val = spatial_tile
                
                features = [
                    action.get('order', 0),
                    tile_size_val, 
                    action.get('parallel', 0),
                    spatial_tile_val
                ]
            else:
                # 填充零向量
                features = [0, 0, 0, 0]
            seq_features.extend(features)
            
        seq_tensor = torch.FloatTensor(seq_features).unsqueeze(0).to(next(self.sequence_encoder.parameters()).device)
        return self.sequence_encoder(seq_tensor)
    
    def encode_constraints(self, order_mask: np.ndarray, 
                         tile_masks: List[np.ndarray],
                         tile_budgets: List[int]) -> torch.Tensor:
        """
        编码约束信息
        
        Args:
            order_mask: 维度选择掩码
            tile_masks: 瓦片大小掩码列表
            tile_budgets: 瓦片预算列表
            
        Returns:
            torch.Tensor: 编码后的约束特征
        """
        # 处理维度掩码
        order_features = order_mask.flatten()[:self.config.dimension_size]
        
        # 处理瓦片掩码和预算
        tile_features = []
        for i in range(self.config.max_prime_factors):
            if i < len(tile_budgets):
                tile_features.append(tile_budgets[i])
            else:
                tile_features.append(0)
                
        # 处理瓦片掩码
        mask_features = []
        for i in range(self.config.max_prime_factors):
            if i < len(tile_masks) and len(tile_masks[i]) > 0:
                mask_features.append(tile_masks[i][0])  # 取第一个掩码值
            else:
                mask_features.append(0)
        
        # 组合所有约束特征
        constraint_features = np.concatenate([
            order_features,
            np.array(tile_features),
            np.array(mask_features)
        ])
        
        # 确保特征长度正确
        expected_len = self.config.dimension_size + self.config.max_prime_factors * 2
        if len(constraint_features) > expected_len:
            constraint_features = constraint_features[:expected_len]
        elif len(constraint_features) < expected_len:
            padding = np.zeros(expected_len - len(constraint_features))
            constraint_features = np.concatenate([constraint_features, padding])
            
        constraint_tensor = torch.FloatTensor(constraint_features).unsqueeze(0).to(next(self.constraint_encoder.parameters()).device)
        return self.constraint_encoder(constraint_tensor)
    
    def encode_architecture(self, buffer_sizes: List[int],
                          spatial_constraints: List[bool]) -> torch.Tensor:
        """
        编码硬件架构信息
        
        Args:
            buffer_sizes: 缓冲区大小列表
            spatial_constraints: 空间映射约束列表
            
        Returns:
            torch.Tensor: 编码后的架构特征
        """
        arch_features = []
        
        # 编码缓冲区大小
        for i in range(self.config.num_buffer_levels):
            if i < len(buffer_sizes):
                arch_features.append(np.log10(max(buffer_sizes[i], 1)))  # 对数缩放
            else:
                arch_features.append(0)
                
        # 编码空间约束
        for i in range(self.config.num_buffer_levels):
            if i < len(spatial_constraints):
                arch_features.append(float(spatial_constraints[i]))
            else:
                arch_features.append(0)
                
        arch_tensor = torch.FloatTensor(arch_features).unsqueeze(0).to(next(self.arch_encoder.parameters()).device)
        return self.arch_encoder(arch_tensor)
    
    def encode_problem(self, dimensions: Dict[str, int],
                      prime_factors: Dict[str, List[int]]) -> torch.Tensor:
        """
        编码张量计算问题
        
        Args:
            dimensions: 问题维度字典 {N, K, C, P, Q, R, S}
            prime_factors: 维度质因数分解
            
        Returns:
            torch.Tensor: 编码后的问题特征
        """
        # 编码问题维度
        dim_names = ['N', 'K', 'C', 'P', 'Q', 'R', 'S']
        dim_features = []
        for name in dim_names:
            if name in dimensions:
                dim_features.append(np.log10(max(dimensions[name], 1)))
            else:
                dim_features.append(0)
                
        # 编码质因数信息
        state_config = getattr(self.config, 'state_space', self.config)
        prime_features = []
        for i in range(state_config.max_prime_factors):
            # 统计所有维度的质因数
            total_primes = []
            for dim_name in dim_names:
                if dim_name in prime_factors:
                    total_primes.extend(prime_factors[dim_name])
            
            if i < len(total_primes):
                prime_features.append(total_primes[i])
            else:
                prime_features.append(0)
                
        problem_features = dim_features + prime_features
        problem_tensor = torch.FloatTensor(problem_features).unsqueeze(0).to(next(self.problem_encoder.parameters()).device)
        return self.problem_encoder(problem_tensor)
    
    def forward(self, raw_state: Dict) -> torch.Tensor:
        """
        前向传播 - 编码完整状态
        
        Args:
            raw_state: 原始状态字典
            
        Returns:
            torch.Tensor: 编码后的状态向量
        """
        # 编码各个组件
        seq_emb = self.encode_sequence(raw_state.get('trg_seq', []))
        constraint_emb = self.encode_constraints(
            raw_state.get('order_mask', np.zeros(7)),
            raw_state.get('tile_masks', []),
            raw_state.get('tile_remain_budgets', [])
        )
        arch_emb = self.encode_architecture(
            raw_state.get('buffer_sizes', []),
            raw_state.get('spatial_constraints', [])
        )
        problem_emb = self.encode_problem(
            raw_state.get('dimensions', {}),
            raw_state.get('prime_factors', {})
        )
        
        # 拼接所有嵌入
        combined_emb = torch.cat([seq_emb, constraint_emb, arch_emb, problem_emb], dim=-1)
        
        # 最终投影
        state_encoding = self.final_projection(combined_emb)
        
        return state_encoding.squeeze(0)  # 移除批次维度


class ActionProcessor:
    """
    动作处理器 - 处理扩散模型输出的连续动作，转换为Soter可执行的离散动作
    Action Processor - Processes continuous actions from diffusion model to discrete Soter actions
    """
    
    def __init__(self, config: EasyDict):
        self.config = config
        # 安全地获取配置属性
        action_config = getattr(config, 'action_space', config)
        state_config = getattr(config, 'state_space', config)
        
        self.num_primes = getattr(state_config, 'max_prime_factors', getattr(action_config, 'num_primes', getattr(action_config, 'max_prime_factors', 4)))
        self.steps_per_level = getattr(state_config, 'steps_per_level', getattr(action_config, 'steps_per_level', 7))
        self.num_buffer_levels = getattr(state_config, 'num_buffer_levels', getattr(action_config, 'num_buffer_levels', 3))
        self.max_tile_size = getattr(action_config, 'max_tile_size', 64)
        
        # 每步动作的维度分解
        # [order(7) + tile_size(num_primes) + parallel(1) + spatial_tile(num_primes)]
        self.action_per_step = 7 + self.num_primes + 1 + self.num_primes
        
        # 计算总动作维度
        total_steps = self.num_buffer_levels * self.steps_per_level
        self.total_action_dim = total_steps * self.action_per_step
        
        print(f"Debug ActionProcessor: num_primes={self.num_primes}, steps_per_level={self.steps_per_level}")
        print(f"Debug ActionProcessor: num_buffer_levels={self.num_buffer_levels}, action_per_step={self.action_per_step}")
        print(f"Debug ActionProcessor: total_steps={total_steps}, total_action_dim={self.total_action_dim}")
        
    def normalize_action(self, raw_action: torch.Tensor) -> List[Dict]:
        """
        将扩散模型输出的连续动作转换为离散动作
        
        Args:
            raw_action: 扩散模型输出的原始动作张量
            
        Returns:
            List[Dict]: 标准化后的动作序列
        """
        # 确保输入是torch.Tensor类型
        if not isinstance(raw_action, torch.Tensor):
            raw_action = torch.tensor(raw_action, dtype=torch.float32)
        
        print(f"Debug normalize_action: raw_action.shape={raw_action.shape}, expected_dim={self.total_action_dim}")
        print(f"Debug normalize_action: action_per_step={self.action_per_step}, total_steps={self.num_buffer_levels * self.steps_per_level}")
        
        normalized_actions = []
        total_steps = self.num_buffer_levels * self.steps_per_level
        
        for step in range(total_steps):
            step_start = step * self.action_per_step
            
            # 维度选择 (softmax + argmax)
            order_end = step_start + 7
            order_logits = raw_action[step_start:order_end]
            order_action = torch.argmax(torch.softmax(order_logits, dim=-1))
            
            # 瓦片大小选择 (sigmoid + 量化)
            tile_start = order_end
            tile_end = tile_start + self.num_primes
            tile_probs = torch.sigmoid(raw_action[tile_start:tile_end])
            tile_actions = (tile_probs * self.max_tile_size).long()
            
            # 并行标志 (sigmoid + 阈值)
            parallel_idx = tile_end
            parallel_prob = torch.sigmoid(raw_action[parallel_idx])
            parallel_action = (parallel_prob > 0.5).long()
            
            # 空间瓦片大小
            sp_tile_start = parallel_idx + 1
            sp_tile_end = sp_tile_start + self.num_primes
            sp_tile_probs = torch.sigmoid(raw_action[sp_tile_start:sp_tile_end])
            sp_tile_actions = (sp_tile_probs * self.max_tile_size).long()
            
            normalized_actions.append({
                'order': order_action.item(),
                'tile_size': tile_actions.tolist(),
                'parallel': parallel_action.item(),
                'spatial_tile': sp_tile_actions.tolist()
            })
            
        return normalized_actions
    
    def apply_constraints(self, actions: List[Dict], constraints: Dict) -> List[Dict]:
        """
        应用硬件约束到生成的动作
        
        Args:
            actions: 原始动作序列
            constraints: 约束字典
            
        Returns:
            List[Dict]: 应用约束后的动作序列
        """
        constrained_actions = []
        
        for step, action in enumerate(actions):
            constrained_action = action.copy()
            
            # 应用维度选择约束
            order_mask = constraints.get('order_mask', np.zeros(7))
            if order_mask[action['order']] == float('inf'):
                # 选择可用的维度
                available_dims = np.where(order_mask != float('inf'))[0]
                if len(available_dims) > 0:
                    constrained_action['order'] = available_dims[0]
                else:
                    constrained_action['order'] = 0
                    
            # 应用瓦片大小约束
            tile_budgets = constraints.get('tile_budgets', [])
            if len(tile_budgets) > action['order']:
                max_tile = tile_budgets[action['order']]
                constrained_action['tile_size'] = [
                    min(t, max_tile) for t in action['tile_size']
                ]
                
            # 应用空间映射约束
            buffer_level = step // self.steps_per_level
            spatial_support = constraints.get('spatial_support', [])
            if (len(spatial_support) > buffer_level and 
                not spatial_support[buffer_level]):
                constrained_action['parallel'] = 0
                constrained_action['spatial_tile'] = [0] * len(action['spatial_tile'])
                
            constrained_actions.append(constrained_action)
            
        return constrained_actions


class QGPOEnvironment:
    """
    QGPO环境 - 将Soter环境包装为QGPO算法可用的强化学习环境
    QGPO Environment - Wraps Soter environment for QGPO algorithm
    """
    
    def __init__(self, config: EasyDict):
        self.config = config
        
        # 安全地获取device配置
        if hasattr(config, 'device'):
            self.device = config.device
        elif hasattr(config, 'base') and hasattr(config.base, 'device'):
            self.device = config.base.device
        else:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # 添加state_space和action_space属性以满足测试要求
        self.state_space = config.state_space if hasattr(config, 'state_space') else config
        self.action_space = config.action_space if hasattr(config, 'action_space') else config
        
        # 初始化状态编码器
        state_config = getattr(config, 'state_space', getattr(config, 'env', {}).get('state_space', config))
        self.state_encoder = StateEncoder(state_config).to(self.device)
        
        # 初始化动作处理器
        action_config = getattr(config, 'action_space', getattr(config, 'env', {}).get('action_space', config))
        self.action_processor = ActionProcessor(action_config)
        
        # 环境状态
        self.current_state = None
        self.episode_step = 0
        self.max_episode_steps = state_config.steps_per_level * state_config.num_buffer_levels
        
        # Timeloop仿真器配置
        self.timeloop_config = getattr(config, 'timeloop', getattr(config, 'env', {}).get('timeloop', {}))
        
        # 奖励计算配置
        self.reward_config = getattr(config, 'reward', getattr(config, 'env', {}).get('reward', {}))
        
    def reset(self, problem_config: Optional[Dict] = None) -> torch.Tensor:
        """
        重置环境到初始状态
        
        Args:
            problem_config: 问题配置字典
            
        Returns:
            torch.Tensor: 初始状态编码
        """
        # 重置环境状态
        self.episode_step = 0
        
        # 构造初始状态
        self.current_state = {
            'trg_seq': [],  # 空的映射序列
            'order_mask': np.zeros(7),  # 维度掩码
            'tile_masks': [],  # 瓦片掩码
            'tile_remain_budgets': [],  # 剩余瓦片预算
            'buffer_sizes': problem_config.get('buffer_sizes', [1024, 512, 256]) if problem_config else [1024, 512, 256],
            'spatial_constraints': problem_config.get('spatial_constraints', [True, True, False]) if problem_config else [True, True, False],
            'dimensions': problem_config.get('dimensions', {'N': 1, 'K': 64, 'C': 64, 'P': 56, 'Q': 56, 'R': 3, 'S': 3}) if problem_config else {'N': 1, 'K': 64, 'C': 64, 'P': 56, 'Q': 56, 'R': 3, 'S': 3},
            'prime_factors': problem_config.get('prime_factors', {}) if problem_config else {}
        }
        
        # 编码初始状态
        state_encoding = self.state_encoder(self.current_state)
        
        return state_encoding
    
    def step(self, action: torch.Tensor) -> Tuple[torch.Tensor, float, bool, Dict]:
        """
        执行一步动作
        
        Args:
            action: 动作张量
            
        Returns:
            Tuple: (下一状态, 奖励, 是否结束, 信息字典)
        """
        # 处理动作
        discrete_actions = self.action_processor.normalize_action(action)
        
        # 应用约束
        constraints = {
            'order_mask': self.current_state['order_mask'],
            'tile_budgets': self.current_state['tile_remain_budgets'],
            'spatial_support': self.current_state['spatial_constraints']
        }
        constrained_actions = self.action_processor.apply_constraints(discrete_actions, constraints)
        
        # 更新状态
        self.current_state['trg_seq'].extend(constrained_actions)
        self.episode_step += len(constrained_actions)
        
        # 计算奖励
        reward = self._calculate_reward(constrained_actions)
        
        # 检查是否结束
        done = self.episode_step >= self.max_episode_steps
        
        # 编码下一状态
        next_state_encoding = self.state_encoder(self.current_state)
        
        # 构造信息字典
        info = {
            'episode_step': self.episode_step,
            'actions_taken': len(constrained_actions),
            'valid_mapping': reward > self.reward_config.get('invalid_penalty', -1000.0)
        }
        
        return next_state_encoding, reward, done, info
    
    def _calculate_reward(self, actions: List[Dict]) -> float:
        """
        计算奖励值
        
        Args:
            actions: 执行的动作序列
            
        Returns:
            float: 奖励值
        """
        try:
            # 这里应该调用Timeloop进行仿真
            # 为了简化，我们使用模拟的奖励计算
            
            # 检查映射有效性
            if not self._is_valid_mapping(actions):
                return self.reward_config.invalid_penalty
            
            # 模拟性能指标 (实际应该从Timeloop获取)
            energy = self._simulate_energy(actions)
            latency = self._simulate_latency(actions)
            area = self._simulate_area(actions)
            
            # 计算综合奖励
            reward = (
                -self.reward_config.get('energy_weight', 1.0) * energy +
                -self.reward_config.get('latency_weight', 1.0) * latency +
                -self.reward_config.get('area_weight', 1.0) * area
            )
            
            # 标准化奖励
            if self.reward_config.get('normalize_reward', False):
                reward = reward / 1000.0  # 简单的标准化
                
            return reward
            
        except Exception as e:
            print(f"Error calculating reward: {e}")
            return self.reward_config.get('invalid_penalty', -1000.0)
    
    def _is_valid_mapping(self, actions: List[Dict]) -> bool:
        """
        检查映射是否有效
        
        Args:
            actions: 动作序列
            
        Returns:
            bool: 映射是否有效
        """
        # 简单的有效性检查
        for action in actions:
            if action['order'] < 0 or action['order'] >= 7:
                return False
            if any(t <= 0 for t in action['tile_size']):
                return False
        return True
    
    def _simulate_energy(self, actions: List[Dict]) -> float:
        """
        模拟能耗计算
        
        Args:
            actions: 动作序列
            
        Returns:
            float: 模拟的能耗值
        """
        # 简单的能耗模拟
        base_energy = 100.0
        for action in actions:
            # 瓦片大小越大，能耗越高
            tile_penalty = sum(action['tile_size']) * 0.1
            # 并行度影响能耗
            parallel_penalty = action['parallel'] * 10.0
            base_energy += tile_penalty + parallel_penalty
        return base_energy
    
    def _simulate_latency(self, actions: List[Dict]) -> float:
        """
        模拟延迟计算
        
        Args:
            actions: 动作序列
            
        Returns:
            float: 模拟的延迟值
        """
        # 简单的延迟模拟
        base_latency = 50.0
        for action in actions:
            # 瓦片大小影响延迟
            tile_factor = max(action['tile_size']) * 0.05
            # 并行度可以减少延迟
            parallel_factor = -action['parallel'] * 5.0
            base_latency += tile_factor + parallel_factor
        return max(base_latency, 1.0)  # 确保延迟为正
    
    def _simulate_area(self, actions: List[Dict]) -> float:
        """
        模拟面积计算
        
        Args:
            actions: 动作序列
            
        Returns:
            float: 模拟的面积值
        """
        # 简单的面积模拟
        base_area = 25.0
        for action in actions:
            # 并行度增加面积
            parallel_area = action['parallel'] * 15.0
            # 空间瓦片影响面积
            spatial_area = sum(action['spatial_tile']) * 0.2
            base_area += parallel_area + spatial_area
        return base_area
    
    def get_state_dim(self) -> int:
        """
        获取状态维度
        
        Returns:
            int: 状态维度
        """
        return self.config.state_space.state_dim
    
    def get_action_dim(self) -> int:
        """
        获取动作维度
        
        Returns:
            int: 动作维度
        """
        return self.config.action_space.action_dim


if __name__ == "__main__":
    # 测试环境
    from config import get_config
    
    config = get_config("debug")
    env = QGPOEnvironment(config.env)
    
    print("Environment created successfully!")
    print(f"State dimension: {env.get_state_dim()}")
    print(f"Action dimension: {env.get_action_dim()}")
    
    # 测试重置和步进
    state = env.reset()
    print(f"Initial state shape: {state.shape}")
    
    # 随机动作测试
    random_action = torch.randn(env.get_action_dim())
    next_state, reward, done, info = env.step(random_action)
    print(f"Step result - Reward: {reward:.4f}, Done: {done}, Info: {info}")