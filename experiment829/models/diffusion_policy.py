# -*- coding: utf-8 -*-
"""
扩散策略网络 - 基于扩散模型的策略网络实现
Diffusion Policy Network - Diffusion model-based policy network implementation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple, Union
from easydict import EasyDict

# 导入GenerativeRL的扩散模型组件
import sys
sys.path.append('/root/GRL-tensortuing/GenerativeRL')

from grl.generative_models.diffusion_model import DiffusionModel
from grl.neural_network.encoders import SinusoidalPosEmb
from grl.generative_models.model_functions.score_function import ScoreFunction


class SinusoidalPositionEmbedding(nn.Module):
    """
    正弦位置编码 - 用于时间步编码
    Sinusoidal Position Embedding - For timestep encoding
    """
    
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        
    def forward(self, time: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            time: 时间步张量 [batch_size]
            
        Returns:
            torch.Tensor: 位置编码 [batch_size, dim]
        """
        device = time.device
        half_dim = self.dim // 2
        embeddings = np.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


class ResidualBlock(nn.Module):
    """
    残差块 - U-Net的基本构建块
    Residual Block - Basic building block for U-Net
    """
    
    def __init__(self, in_dim: int, out_dim: int, cond_dim: int, 
                 dropout: float = 0.1, activation: str = "relu"):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        
        # 第一层归一化和卷积
        self.norm1 = nn.LayerNorm(in_dim)
        self.conv1 = nn.Linear(in_dim, out_dim)
        
        # 第二层归一化和卷积
        self.norm2 = nn.LayerNorm(out_dim)
        self.conv2 = nn.Linear(out_dim, out_dim)
        
        # 时间嵌入投影
        self.time_mlp = nn.Sequential(
            nn.Linear(cond_dim, out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim)
        )
        
        # 条件嵌入投影
        self.cond_mlp = nn.Sequential(
            nn.Linear(cond_dim, out_dim),
            nn.SiLU(), 
            nn.Linear(out_dim, out_dim)
        )
        
        # Dropout层
        self.dropout = nn.Dropout(dropout)
        
        # 激活函数
        if activation == "relu":
            self.activation = nn.ReLU()
        elif activation == "gelu":
            self.activation = nn.GELU()
        elif activation == "silu":
            self.activation = nn.SiLU()
        else:
            self.activation = nn.ReLU()
            
        # 残差连接投影
        if in_dim != out_dim:
            self.residual_proj = nn.Linear(in_dim, out_dim)
        else:
            self.residual_proj = nn.Identity()
            
    def forward(self, x: torch.Tensor, t_emb: torch.Tensor, 
                cond_emb: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量 [batch_size, in_dim]
            t_emb: 时间嵌入 [batch_size, cond_dim]
            cond_emb: 条件嵌入 [batch_size, cond_dim]
            
        Returns:
            torch.Tensor: 输出张量 [batch_size, out_dim]
        """
        # 保存残差连接
        residual = self.residual_proj(x)
        
        # 第一层处理
        h = self.norm1(x)
        h = self.conv1(h)
        
        # 添加时间和条件信息
        h = h + self.time_mlp(t_emb) + self.cond_mlp(cond_emb)
        
        # 激活和dropout
        h = self.activation(h)
        h = self.dropout(h)
        
        # 第二层处理
        h = self.norm2(h)
        h = self.conv2(h)
        
        # 残差连接
        return h + residual


class UNet1D(nn.Module):
    """
    一维U-Net网络 - 扩散模型的骨干网络
    1D U-Net Network - Backbone network for diffusion model
    """
    
    def __init__(self, input_dim: int, cond_dim: int, hidden_dim: int, 
                 num_layers: int, dropout: float = 0.1, activation: str = "relu"):
        super().__init__()
        self.input_dim = input_dim
        self.cond_dim = cond_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # 输入投影
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        
        # 下采样路径
        self.down_blocks = nn.ModuleList()
        for i in range(num_layers):
            self.down_blocks.append(
                ResidualBlock(hidden_dim, hidden_dim, cond_dim, dropout, activation)
            )
            
        # 中间块
        self.mid_block = ResidualBlock(hidden_dim, hidden_dim, cond_dim, dropout, activation)
        
        # 上采样路径
        self.up_blocks = nn.ModuleList()
        for i in range(num_layers):
            # 上采样块的输入维度是hidden_dim * 2 (跳跃连接)
            self.up_blocks.append(
                ResidualBlock(hidden_dim * 2, hidden_dim, cond_dim, dropout, activation)
            )
            
        # 输出投影
        self.output_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, input_dim)
        )
        
    def forward(self, x: torch.Tensor, t_emb: torch.Tensor, 
                cond_emb: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量 [batch_size, input_dim]
            t_emb: 时间嵌入 [batch_size, cond_dim]
            cond_emb: 条件嵌入 [batch_size, cond_dim]
            
        Returns:
            torch.Tensor: 输出张量 [batch_size, input_dim]
        """
        # 输入投影
        h = self.input_proj(x)
        
        # 下采样路径 - 保存跳跃连接
        skip_connections = []
        for block in self.down_blocks:
            h = block(h, t_emb, cond_emb)
            skip_connections.append(h)
            
        # 中间处理
        h = self.mid_block(h, t_emb, cond_emb)
        
        # 上采样路径 - 使用跳跃连接
        for block, skip in zip(self.up_blocks, reversed(skip_connections)):
            h = torch.cat([h, skip], dim=-1)  # 跳跃连接
            h = block(h, t_emb, cond_emb)
            
        # 输出投影
        output = self.output_proj(h)
        
        return output


class TransformerBlock(nn.Module):
    """
    Transformer块 - 可选的骨干网络
    Transformer Block - Alternative backbone network
    """
    
    def __init__(self, hidden_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        
        # 多头自注意力
        self.self_attn = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True
        )
        
        # 前馈网络
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.Dropout(dropout)
        )
        
        # 层归一化
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量 [batch_size, seq_len, hidden_dim]
            
        Returns:
            torch.Tensor: 输出张量 [batch_size, seq_len, hidden_dim]
        """
        # 自注意力 + 残差连接
        attn_out, _ = self.self_attn(x, x, x)
        x = self.norm1(x + attn_out)
        
        # 前馈网络 + 残差连接
        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)
        
        return x


class TransformerBackbone(nn.Module):
    """
    Transformer骨干网络 - 基于Transformer的扩散模型骨干
    Transformer Backbone - Transformer-based diffusion model backbone
    """
    
    def __init__(self, input_dim: int, cond_dim: int, hidden_dim: int,
                 num_layers: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        # 输入投影
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        
        # 条件投影
        self.cond_proj = nn.Linear(cond_dim, hidden_dim)
        
        # 时间投影
        self.time_proj = nn.Linear(cond_dim, hidden_dim)
        
        # Transformer层
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(hidden_dim, num_heads, dropout)
            for _ in range(num_layers)
        ])
        
        # 输出投影
        self.output_proj = nn.Linear(hidden_dim, input_dim)
        
    def forward(self, x: torch.Tensor, t_emb: torch.Tensor,
                cond_emb: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量 [batch_size, input_dim]
            t_emb: 时间嵌入 [batch_size, cond_dim]
            cond_emb: 条件嵌入 [batch_size, cond_dim]
            
        Returns:
            torch.Tensor: 输出张量 [batch_size, input_dim]
        """
        batch_size = x.shape[0]
        
        # 投影到隐藏维度
        h = self.input_proj(x)  # [batch_size, hidden_dim]
        cond_h = self.cond_proj(cond_emb)  # [batch_size, hidden_dim]
        time_h = self.time_proj(t_emb)  # [batch_size, hidden_dim]
        
        # 组合输入、条件和时间信息
        # 将它们作为序列处理: [input, condition, time]
        seq = torch.stack([h, cond_h, time_h], dim=1)  # [batch_size, 3, hidden_dim]
        
        # 通过Transformer层
        for block in self.transformer_blocks:
            seq = block(seq)
            
        # 只取输入对应的输出
        output_h = seq[:, 0, :]  # [batch_size, hidden_dim]
        
        # 输出投影
        output = self.output_proj(output_h)
        
        return output


class DiffusionPolicy(nn.Module):
    """
    扩散策略网络 - 主要的策略网络类
    Diffusion Policy Network - Main policy network class
    """
    
    def __init__(self, config: EasyDict):
        super().__init__()
        self.config = config
        self.device = config.device
        
        # 状态编码器
        self.state_encoder = nn.Sequential(
            nn.Linear(config.state_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.ReLU()
        )
        
        # 时间编码器
        self.time_encoder = SinusoidalPositionEmbedding(config.hidden_dim)
        
        # 选择骨干网络
        if config.backbone == "unet":
            self.backbone = UNet1D(
                input_dim=config.action_dim,
                cond_dim=config.hidden_dim,
                hidden_dim=config.hidden_dim,
                num_layers=config.num_layers,
                dropout=config.dropout,
                activation=config.activation
            )
        elif config.backbone == "transformer":
            self.backbone = TransformerBackbone(
                input_dim=config.action_dim,
                cond_dim=config.hidden_dim,
                hidden_dim=config.hidden_dim,
                num_layers=config.num_layers,
                num_heads=config.num_heads,
                dropout=config.dropout
            )
        else:
            raise ValueError(f"Unknown backbone: {config.backbone}")
            
        # 扩散过程参数
        self.num_timesteps = config.num_timesteps
        self.beta_start = config.beta_start
        self.beta_end = config.beta_end
        
        # 创建噪声调度
        self._create_noise_schedule(config.beta_schedule)
        
        # 采样配置
        self.num_sample_steps = config.num_sample_steps
        self.guidance_scale = config.guidance_scale
        
    def _create_noise_schedule(self, schedule_type: str):
        """
        创建噪声调度
        
        Args:
            schedule_type: 调度类型 ("linear" 或 "cosine")
        """
        if schedule_type == "linear":
            betas = torch.linspace(self.beta_start, self.beta_end, self.num_timesteps)
        elif schedule_type == "cosine":
            # 余弦调度
            s = 0.008
            steps = self.num_timesteps + 1
            x = torch.linspace(0, self.num_timesteps, steps)
            alphas_cumprod = torch.cos(((x / self.num_timesteps) + s) / (1 + s) * torch.pi * 0.5) ** 2
            alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
            betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
            betas = torch.clamp(betas, 0.0001, 0.9999)
        else:
            raise ValueError(f"Unknown schedule type: {schedule_type}")
            
        # 计算扩散过程参数
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
        
        # 注册为缓冲区 (不参与梯度计算)
        self.register_buffer('betas', betas)
        self.register_buffer('alphas', alphas)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('alphas_cumprod_prev', alphas_cumprod_prev)
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1.0 - alphas_cumprod))
        
    def q_sample(self, x_start: torch.Tensor, t: torch.Tensor, 
                 noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        前向扩散过程 - 给干净数据添加噪声
        
        Args:
            x_start: 干净数据 [batch_size, action_dim]
            t: 时间步 [batch_size]
            noise: 噪声 [batch_size, action_dim]
            
        Returns:
            torch.Tensor: 加噪后的数据
        """
        if noise is None:
            noise = torch.randn_like(x_start)
            
        sqrt_alphas_cumprod_t = self.sqrt_alphas_cumprod[t].reshape(-1, 1)
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t].reshape(-1, 1)
        
        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise
    
    def predict_noise(self, x_t: torch.Tensor, t: torch.Tensor, 
                     condition: torch.Tensor) -> torch.Tensor:
        """
        预测噪声
        
        Args:
            x_t: 加噪数据 [batch_size, action_dim]
            t: 时间步 [batch_size]
            condition: 条件 [batch_size, state_dim]
            
        Returns:
            torch.Tensor: 预测的噪声
        """
        # 编码条件和时间
        cond_emb = self.state_encoder(condition)
        time_emb = self.time_encoder(t.float())
        
        # 预测噪声
        predicted_noise = self.backbone(x_t, time_emb, cond_emb)
        
        return predicted_noise
    
    def p_sample_step(self, x_t: torch.Tensor, t: torch.Tensor,
                     condition: torch.Tensor) -> torch.Tensor:
        """
        反向扩散一步
        
        Args:
            x_t: 当前状态 [batch_size, action_dim]
            t: 时间步 [batch_size]
            condition: 条件 [batch_size, state_dim]
            
        Returns:
            torch.Tensor: 去噪后的状态
        """
        # 预测噪声
        predicted_noise = self.predict_noise(x_t, t, condition)
        
        # 计算去噪参数
        alpha_t = self.alphas[t].reshape(-1, 1)
        alpha_cumprod_t = self.alphas_cumprod[t].reshape(-1, 1)
        beta_t = self.betas[t].reshape(-1, 1)
        sqrt_one_minus_alpha_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t].reshape(-1, 1)
        
        # 计算均值
        pred_x_start = (x_t - sqrt_one_minus_alpha_cumprod_t * predicted_noise) / torch.sqrt(alpha_cumprod_t)
        pred_x_start = torch.clamp(pred_x_start, -1.0, 1.0)  # 限制范围
        
        # 计算前一步的均值
        alpha_cumprod_prev_t = self.alphas_cumprod_prev[t].reshape(-1, 1)
        pred_mean = (beta_t * torch.sqrt(alpha_cumprod_prev_t) / (1.0 - alpha_cumprod_t)) * pred_x_start + \
                   ((1.0 - alpha_cumprod_prev_t) * torch.sqrt(alpha_t) / (1.0 - alpha_cumprod_t)) * x_t
        
        if t[0] > 0:
            # 添加噪声 (除了最后一步)
            noise = torch.randn_like(x_t)
            variance = beta_t * (1.0 - alpha_cumprod_prev_t) / (1.0 - alpha_cumprod_t)
            pred_x_prev = pred_mean + torch.sqrt(variance) * noise
        else:
            pred_x_prev = pred_mean
            
        return pred_x_prev
    
    def sample(self, condition: torch.Tensor, 
               batch_size: Optional[int] = None,
               guidance_scale: float = 1.0) -> torch.Tensor:
        """
        采样动作
        
        Args:
            condition: 条件状态 [batch_size, state_dim]
            batch_size: 批大小
            guidance_scale: 引导强度
            
        Returns:
            torch.Tensor: 采样的动作 [batch_size, action_dim]
        """
        if batch_size is None:
            batch_size = condition.shape[0]
            
        # 使用condition的设备，确保设备一致性
        device = condition.device
        
        # 从纯噪声开始
        x = torch.randn(batch_size, self.config.action_dim, device=device)
        
        # 反向扩散过程
        timesteps = torch.linspace(self.num_timesteps - 1, 0, self.num_sample_steps, dtype=torch.long, device=device)
        
        for i, t in enumerate(timesteps):
            t_batch = t.repeat(batch_size)
            x = self.p_sample_step(x, t_batch, condition)
            
        return x
    
    def compute_loss(self, x_start: torch.Tensor, condition: torch.Tensor,
                    q_values: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        计算扩散损失
        
        Args:
            x_start: 真实动作 [batch_size, action_dim]
            condition: 条件状态 [batch_size, state_dim]
            q_values: Q值 (可选，用于引导) [batch_size]
            
        Returns:
            torch.Tensor: 损失值
        """
        batch_size = x_start.shape[0]
        
        # 随机采样时间步
        t = torch.randint(0, self.num_timesteps, (batch_size,), device=self.device)
        
        # 添加噪声
        noise = torch.randn_like(x_start)
        x_t = self.q_sample(x_start, t, noise)
        
        # 预测噪声
        predicted_noise = self.predict_noise(x_t, t, condition)
        
        # 计算基础损失
        loss = F.mse_loss(predicted_noise, noise, reduction='none').mean(dim=-1)
        
        # Q值引导 (可选)
        if q_values is not None:
            # 使用Q值作为权重
            weights = F.softmax(q_values / self.config.temperature, dim=0)
            loss = (weights * loss).sum()
        else:
            loss = loss.mean()
            
        return loss
    
    def forward(self, condition: torch.Tensor, 
                batch_size: Optional[int] = None) -> torch.Tensor:
        """
        前向传播 - 采样动作
        
        Args:
            condition: 条件状态
            batch_size: 批大小
            
        Returns:
            torch.Tensor: 采样的动作
        """
        return self.sample(condition, batch_size, self.guidance_scale)


if __name__ == "__main__":
    # 测试扩散策略网络
    from config import get_config
    
    config = get_config("debug")
    
    # 创建策略网络配置
    policy_config = EasyDict({
        'device': config.base.device,
        'state_dim': config.env.state_space.state_dim,
        'action_dim': config.env.action_space.action_dim,
        'hidden_dim': config.qgpo.diffusion_policy.hidden_dim,
        'backbone': config.qgpo.diffusion_policy.backbone,
        'num_layers': config.qgpo.diffusion_policy.num_layers,
        'num_heads': config.qgpo.diffusion_policy.num_heads,
        'dropout': config.qgpo.diffusion_policy.dropout,
        'activation': config.qgpo.diffusion_policy.activation,
        'num_timesteps': config.qgpo.diffusion_policy.num_timesteps,
        'beta_schedule': config.qgpo.diffusion_policy.beta_schedule,
        'beta_start': config.qgpo.diffusion_policy.beta_start,
        'beta_end': config.qgpo.diffusion_policy.beta_end,
        'num_sample_steps': config.qgpo.diffusion_policy.num_sample_steps,
        'guidance_scale': config.qgpo.diffusion_policy.guidance_scale,
        'temperature': config.qgpo.diffusion_policy.temperature,
    })
    
    # 创建策略网络
    policy = DiffusionPolicy(policy_config)
    
    print("Diffusion Policy created successfully!")
    print(f"Backbone: {policy_config.backbone}")
    print(f"Parameters: {sum(p.numel() for p in policy.parameters()):,}")
    
    # 测试前向传播
    batch_size = 4
    condition = torch.randn(batch_size, policy_config.state_dim)
    
    # 测试采样
    with torch.no_grad():
        actions = policy.sample(condition)
        print(f"Sampled actions shape: {actions.shape}")
        
    # 测试损失计算
    true_actions = torch.randn(batch_size, policy_config.action_dim)
    loss = policy.compute_loss(true_actions, condition)
    print(f"Loss: {loss.item():.4f}")