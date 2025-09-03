# -*- coding: utf-8 -*-
"""
Q网络 - 基于QGPO的Q值函数网络实现
Q Network - Q-value function network implementation for QGPO
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple, Union, List
from easydict import EasyDict


class MLPBlock(nn.Module):
    """
    MLP块 - 多层感知机基础块
    MLP Block - Multi-layer perceptron basic block
    """
    
    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int,
                 num_layers: int, activation: str = "relu", dropout: float = 0.0,
                 layer_norm: bool = False, residual: bool = False):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.residual = residual and (input_dim == output_dim)
        
        # 构建层列表
        layers = []
        
        # 输入层
        layers.append(nn.Linear(input_dim, hidden_dim))
        if layer_norm:
            layers.append(nn.LayerNorm(hidden_dim))
        layers.append(self._get_activation(activation))
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
            
        # 隐藏层
        for _ in range(num_layers - 2):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            if layer_norm:
                layers.append(nn.LayerNorm(hidden_dim))
            layers.append(self._get_activation(activation))
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
                
        # 输出层
        layers.append(nn.Linear(hidden_dim, output_dim))
        
        self.network = nn.Sequential(*layers)
        
        # 残差连接投影
        if self.residual and input_dim != output_dim:
            self.residual_proj = nn.Linear(input_dim, output_dim)
        else:
            self.residual_proj = None
            
    def _get_activation(self, activation: str) -> nn.Module:
        """获取激活函数"""
        if activation == "relu":
            return nn.ReLU()
        elif activation == "gelu":
            return nn.GELU()
        elif activation == "silu" or activation == "swish":
            return nn.SiLU()
        elif activation == "tanh":
            return nn.Tanh()
        elif activation == "leaky_relu":
            return nn.LeakyReLU(0.2)
        else:
            return nn.ReLU()
            
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量 [batch_size, input_dim]
            
        Returns:
            torch.Tensor: 输出张量 [batch_size, output_dim]
        """
        output = self.network(x)
        
        # 残差连接
        if self.residual:
            if self.residual_proj is not None:
                x = self.residual_proj(x)
            output = output + x
            
        return output


class AttentionBlock(nn.Module):
    """
    注意力块 - 用于处理状态-动作交互
    Attention Block - For handling state-action interactions
    """
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int,
                 num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        
        # 状态和动作投影
        self.state_proj = nn.Linear(state_dim, hidden_dim)
        self.action_proj = nn.Linear(action_dim, hidden_dim)
        
        # 多头注意力
        self.multihead_attn = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True
        )
        
        # 层归一化
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        
        # 前馈网络
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.Dropout(dropout)
        )
        
    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            state: 状态张量 [batch_size, state_dim]
            action: 动作张量 [batch_size, action_dim]
            
        Returns:
            torch.Tensor: 融合特征 [batch_size, hidden_dim]
        """
        # 投影到隐藏维度
        state_h = self.state_proj(state)  # [batch_size, hidden_dim]
        action_h = self.action_proj(action)  # [batch_size, hidden_dim]
        
        # 组合为序列: [state, action]
        seq = torch.stack([state_h, action_h], dim=1)  # [batch_size, 2, hidden_dim]
        
        # 自注意力
        attn_out, _ = self.multihead_attn(seq, seq, seq)
        seq = self.norm1(seq + attn_out)
        
        # 前馈网络
        ffn_out = self.ffn(seq)
        seq = self.norm2(seq + ffn_out)
        
        # 取状态对应的输出
        output = seq[:, 0, :]  # [batch_size, hidden_dim]
        
        return output


class DuelingHead(nn.Module):
    """
    Dueling网络头 - 分离状态价值和动作优势
    Dueling Network Head - Separate state value and action advantage
    """
    
    def __init__(self, input_dim: int, hidden_dim: int, activation: str = "relu"):
        super().__init__()
        
        # 状态价值流
        self.value_stream = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            self._get_activation(activation),
            nn.Linear(hidden_dim, 1)
        )
        
        # 动作优势流
        self.advantage_stream = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            self._get_activation(activation),
            nn.Linear(hidden_dim, 1)
        )
        
    def _get_activation(self, activation: str) -> nn.Module:
        """获取激活函数"""
        if activation == "relu":
            return nn.ReLU()
        elif activation == "gelu":
            return nn.GELU()
        elif activation == "silu":
            return nn.SiLU()
        else:
            return nn.ReLU()
            
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入特征 [batch_size, input_dim]
            
        Returns:
            torch.Tensor: Q值 [batch_size, 1]
        """
        value = self.value_stream(x)  # [batch_size, 1]
        advantage = self.advantage_stream(x)  # [batch_size, 1]
        
        # Dueling架构: Q = V + (A - mean(A))
        q_value = value + advantage - advantage.mean(dim=-1, keepdim=True)
        
        return q_value


class QNetwork(nn.Module):
    """
    Q网络 - 估计状态-动作对的Q值
    Q Network - Estimate Q-values for state-action pairs
    """
    
    def __init__(self, config: EasyDict):
        super().__init__()
        self.config = config
        self.state_dim = config.state_dim
        self.action_dim = config.action_dim
        self.hidden_dim = config.hidden_dim
        self.architecture = config.architecture
        
        if self.architecture == "mlp":
            # 简单MLP架构
            input_dim = self.state_dim + self.action_dim
            self.encoder = MLPBlock(
                input_dim=input_dim,
                output_dim=config.hidden_dim,
                hidden_dim=config.hidden_dim,
                num_layers=config.num_layers,
                activation=config.activation,
                dropout=config.dropout,
                layer_norm=config.layer_norm,
                residual=config.residual
            )
            
        elif self.architecture == "separate":
            # 分离编码架构
            self.state_encoder = MLPBlock(
                input_dim=self.state_dim,
                output_dim=config.hidden_dim // 2,
                hidden_dim=config.hidden_dim,
                num_layers=config.num_layers // 2,
                activation=config.activation,
                dropout=config.dropout,
                layer_norm=config.layer_norm
            )
            
            self.action_encoder = MLPBlock(
                input_dim=self.action_dim,
                output_dim=config.hidden_dim // 2,
                hidden_dim=config.hidden_dim,
                num_layers=config.num_layers // 2,
                activation=config.activation,
                dropout=config.dropout,
                layer_norm=config.layer_norm
            )
            
            self.fusion = MLPBlock(
                input_dim=config.hidden_dim,
                output_dim=config.hidden_dim,
                hidden_dim=config.hidden_dim,
                num_layers=2,
                activation=config.activation,
                dropout=config.dropout,
                layer_norm=config.layer_norm
            )
            
        elif self.architecture == "attention":
            # 注意力架构
            self.attention_block = AttentionBlock(
                state_dim=self.state_dim,
                action_dim=self.action_dim,
                hidden_dim=config.hidden_dim,
                num_heads=config.num_heads,
                dropout=config.dropout
            )
            
        else:
            raise ValueError(f"Unknown architecture: {self.architecture}")
            
        # 输出头
        if config.use_dueling:
            self.output_head = DuelingHead(
                input_dim=config.hidden_dim,
                hidden_dim=config.hidden_dim // 2,
                activation=config.activation
            )
        else:
            self.output_head = nn.Linear(config.hidden_dim, 1)
            
        # 初始化权重
        self.apply(self._init_weights)
        
    def _init_weights(self, module):
        """初始化网络权重"""
        if isinstance(module, nn.Linear):
            torch.nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.ones_(module.weight)
            torch.nn.init.zeros_(module.bias)
            
    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            state: 状态张量 [batch_size, state_dim]
            action: 动作张量 [batch_size, action_dim]
            
        Returns:
            torch.Tensor: Q值 [batch_size, 1]
        """
        if self.architecture == "mlp":
            # 简单拼接
            x = torch.cat([state, action], dim=-1)
            features = self.encoder(x)
            
        elif self.architecture == "separate":
            # 分离编码后融合
            state_features = self.state_encoder(state)
            action_features = self.action_encoder(action)
            combined_features = torch.cat([state_features, action_features], dim=-1)
            features = self.fusion(combined_features)
            
        elif self.architecture == "attention":
            # 注意力机制
            features = self.attention_block(state, action)
            
        # 输出Q值
        q_value = self.output_head(features)
        
        return q_value


class DoubleQNetwork(nn.Module):
    """
    双Q网络 - 减少Q值过估计
    Double Q Network - Reduce Q-value overestimation
    """
    
    def __init__(self, config: EasyDict):
        super().__init__()
        self.config = config
        
        # 创建两个Q网络
        self.q1 = QNetwork(config)
        self.q2 = QNetwork(config)
        
    def forward(self, state: torch.Tensor, action: torch.Tensor,
                return_both: bool = False) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        前向传播
        
        Args:
            state: 状态张量 [batch_size, state_dim]
            action: 动作张量 [batch_size, action_dim]
            return_both: 是否返回两个Q值
            
        Returns:
            torch.Tensor or Tuple: Q值或两个Q值的元组
        """
        q1_value = self.q1(state, action)
        q2_value = self.q2(state, action)
        
        if return_both:
            return q1_value, q2_value
        else:
            # 返回较小的Q值 (保守估计)
            return torch.min(q1_value, q2_value)
            
    def q1_forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Q1网络前向传播"""
        return self.q1(state, action)
        
    def q2_forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Q2网络前向传播"""
        return self.q2(state, action)


class EnsembleQNetwork(nn.Module):
    """
    集成Q网络 - 使用多个Q网络的集成
    Ensemble Q Network - Ensemble of multiple Q networks
    """
    
    def __init__(self, config: EasyDict, num_networks: int = 5):
        super().__init__()
        self.config = config
        self.num_networks = num_networks
        
        # 创建多个Q网络
        self.q_networks = nn.ModuleList([
            QNetwork(config) for _ in range(num_networks)
        ])
        
    def forward(self, state: torch.Tensor, action: torch.Tensor,
                return_all: bool = False, return_std: bool = False) -> Union[torch.Tensor, Tuple]:
        """
        前向传播
        
        Args:
            state: 状态张量 [batch_size, state_dim]
            action: 动作张量 [batch_size, action_dim]
            return_all: 是否返回所有Q值
            return_std: 是否返回标准差
            
        Returns:
            torch.Tensor or Tuple: Q值、所有Q值或包含标准差的元组
        """
        q_values = []
        for q_net in self.q_networks:
            q_val = q_net(state, action)
            q_values.append(q_val)
            
        q_values = torch.stack(q_values, dim=0)  # [num_networks, batch_size, 1]
        
        # 计算统计量
        mean_q = q_values.mean(dim=0)  # [batch_size, 1]
        std_q = q_values.std(dim=0)    # [batch_size, 1]
        
        if return_all:
            return q_values
        elif return_std:
            return mean_q, std_q
        else:
            return mean_q
            
    def get_uncertainty(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """获取不确定性估计"""
        _, std_q = self.forward(state, action, return_std=True)
        return std_q


class QGPOCritic(nn.Module):
    """
    QGPO评论家网络 - 整合Q网络和价值函数
    QGPO Critic Network - Integrate Q network and value function
    """
    
    def __init__(self, config: EasyDict):
        super().__init__()
        self.config = config
        self.device = config.device
        
        # Q网络配置
        q_config = EasyDict({
            'state_dim': config.state_dim,
            'action_dim': config.action_dim,
            'hidden_dim': config.hidden_dim,
            'num_layers': config.num_layers,
            'architecture': config.architecture,
            'activation': config.activation,
            'dropout': config.dropout,
            'layer_norm': config.layer_norm,
            'residual': config.residual,
            'use_dueling': config.use_dueling,
            'num_heads': config.get('num_heads', 8)
        })
        
        # 选择Q网络类型
        if config.q_network_type == "single":
            self.q_network = QNetwork(q_config)
        elif config.q_network_type == "double":
            self.q_network = DoubleQNetwork(q_config)
        elif config.q_network_type == "ensemble":
            self.q_network = EnsembleQNetwork(q_config, config.num_ensemble)
        else:
            raise ValueError(f"Unknown Q network type: {config.q_network_type}")
            
        # 目标网络 (用于稳定训练)
        if config.use_target_network:
            if config.q_network_type == "single":
                self.target_q_network = QNetwork(q_config)
            elif config.q_network_type == "double":
                self.target_q_network = DoubleQNetwork(q_config)
            elif config.q_network_type == "ensemble":
                self.target_q_network = EnsembleQNetwork(q_config, config.num_ensemble)
                
            # 初始化目标网络
            self.update_target_network(tau=1.0)
            
        # 优化器
        self.optimizer = torch.optim.Adam(
            self.q_network.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )
        
        # 学习率调度器
        if config.use_lr_scheduler:
            self.lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=config.max_epochs, eta_min=config.min_lr
            )
        else:
            self.lr_scheduler = None
            
    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            state: 状态张量
            action: 动作张量
            
        Returns:
            torch.Tensor: Q值
        """
        return self.q_network(state, action)
        
    def compute_q_loss(self, state: torch.Tensor, action: torch.Tensor,
                      reward: torch.Tensor, next_state: torch.Tensor,
                      next_action: torch.Tensor, done: torch.Tensor,
                      gamma: float = 0.99) -> torch.Tensor:
        """
        计算Q损失
        
        Args:
            state: 当前状态
            action: 当前动作
            reward: 奖励
            next_state: 下一状态
            next_action: 下一动作
            done: 终止标志
            gamma: 折扣因子
            
        Returns:
            torch.Tensor: Q损失
        """
        # 当前Q值
        if self.config.q_network_type == "double":
            current_q1, current_q2 = self.q_network(state, action, return_both=True)
        else:
            current_q = self.q_network(state, action)
            
        # 目标Q值
        with torch.no_grad():
            if self.config.use_target_network:
                target_q = self.target_q_network(next_state, next_action)
            else:
                target_q = self.q_network(next_state, next_action)
                
            target_q = reward + gamma * (1 - done.float()) * target_q
            
        # 计算损失
        if self.config.q_network_type == "double":
            q1_loss = F.mse_loss(current_q1, target_q)
            q2_loss = F.mse_loss(current_q2, target_q)
            loss = q1_loss + q2_loss
        else:
            loss = F.mse_loss(current_q, target_q)
            
        return loss
        
    def update_target_network(self, tau: float = 0.005):
        """
        更新目标网络
        
        Args:
            tau: 软更新参数
        """
        if not self.config.use_target_network:
            return
            
        for target_param, param in zip(self.target_q_network.parameters(), 
                                     self.q_network.parameters()):
            target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)
            
    def save_checkpoint(self, filepath: str):
        """
        保存检查点
        
        Args:
            filepath: 文件路径
        """
        checkpoint = {
            'q_network_state_dict': self.q_network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': self.config
        }
        
        if self.config.use_target_network:
            checkpoint['target_q_network_state_dict'] = self.target_q_network.state_dict()
            
        if self.lr_scheduler is not None:
            checkpoint['lr_scheduler_state_dict'] = self.lr_scheduler.state_dict()
            
        torch.save(checkpoint, filepath)
        
    def load_checkpoint(self, filepath: str):
        """
        加载检查点
        
        Args:
            filepath: 文件路径
        """
        checkpoint = torch.load(filepath, map_location=self.device)
        
        self.q_network.load_state_dict(checkpoint['q_network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if self.config.use_target_network and 'target_q_network_state_dict' in checkpoint:
            self.target_q_network.load_state_dict(checkpoint['target_q_network_state_dict'])
            
        if self.lr_scheduler is not None and 'lr_scheduler_state_dict' in checkpoint:
            self.lr_scheduler.load_state_dict(checkpoint['lr_scheduler_state_dict'])


if __name__ == "__main__":
    # 测试Q网络
    from config import get_config
    
    config = get_config("debug")
    
    # 创建Q网络配置
    q_config = EasyDict({
        'device': config.base.device,
        'state_dim': config.env.state_space.state_dim,
        'action_dim': config.env.action_space.action_dim,
        'hidden_dim': config.qgpo.q_network.hidden_dim,
        'num_layers': config.qgpo.q_network.num_layers,
        'architecture': config.qgpo.q_network.architecture,
        'activation': config.qgpo.q_network.activation,
        'dropout': config.qgpo.q_network.dropout,
        'layer_norm': config.qgpo.q_network.layer_norm,
        'residual': config.qgpo.q_network.residual,
        'use_dueling': config.qgpo.q_network.use_dueling,
        'q_network_type': config.qgpo.q_network.q_network_type,
        'use_target_network': config.qgpo.q_network.use_target_network,
        'learning_rate': config.qgpo.training.learning_rate,
        'weight_decay': config.qgpo.training.weight_decay,
        'use_lr_scheduler': config.qgpo.training.use_lr_scheduler,
        'max_epochs': config.qgpo.training.max_epochs,
        'min_lr': config.qgpo.training.min_lr,
        'num_ensemble': config.qgpo.q_network.get('num_ensemble', 5)
    })
    
    # 创建Q网络
    critic = QGPOCritic(q_config)
    
    print("Q Network created successfully!")
    print(f"Architecture: {q_config.architecture}")
    print(f"Q Network Type: {q_config.q_network_type}")
    print(f"Parameters: {sum(p.numel() for p in critic.parameters()):,}")
    
    # 测试前向传播
    batch_size = 4
    state = torch.randn(batch_size, q_config.state_dim)
    action = torch.randn(batch_size, q_config.action_dim)
    
    with torch.no_grad():
        q_values = critic(state, action)
        print(f"Q values shape: {q_values.shape}")
        print(f"Q values: {q_values.squeeze()}")