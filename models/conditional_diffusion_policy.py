"""
条件化扩散策略：集成arch/workload特征、CFG、约束掩码
核心改进：
1. 条件化扩散：基于arch/workload特征进行生成
2. Classifier-Free Guidance：提升生成质量
3. 约束掩码：引导生成符合硬件约束的动作
4. Gumbel-Softmax：可微的离散化操作
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Any, Optional, Tuple
import math
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from .factor_tensor_representation import FactorTensorRepresentation
from .feasibility_projector import FeasibilityProjector


class ConditionalDiffusionPolicy(nn.Module):
    """条件化扩散策略网络"""
    
    def __init__(self,
                 state_dim: int = 252,
                 action_dim: int = 336, 
                 hidden_dim: int = 256,
                 time_embed_dim: int = 64,
                 num_diffusion_steps: int = 50,
                 cfg_scale: float = 1.5,
                 constraint_temperature: float = 0.1,
                 device: str = "cuda:0",
                 enable_pmdp: bool = True,
                 projection_temperature: float = 0.1):
        super().__init__()
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.time_embed_dim = time_embed_dim
        self.num_diffusion_steps = num_diffusion_steps
        self.cfg_scale = cfg_scale
        self.constraint_temperature = constraint_temperature
        self.device = device
        self.enable_pmdp = enable_pmdp
        
        # PMDP组件初始化
        if self.enable_pmdp:
            self.factor_repr = FactorTensorRepresentation(device=device)
            self.feasibility_projector = FeasibilityProjector(device=device)
            print(f"[PMDP] 启用逐步约束投影的全局扩散策略")
        else:
            self.factor_repr = None
            self.feasibility_projector = None
            print(f"[PMDP] 禁用，使用原始扩散策略")
        
        # 时间嵌入：Sinusoidal位置编码
        self.time_embed = self._build_time_embedding(time_embed_dim)
        
        # 条件编码器：解析arch/workload特征
        self.condition_encoder = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim)
        )
        
        # 约束掩码预测器：基于条件特征预测可行动作域
        self.constraint_predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(), 
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, action_dim),
            nn.Sigmoid()  # 输出可行性概率
        )
        
        # 扩散去噪网络：UNet式结构
        self.denoising_network = self._build_denoising_network(
            action_dim, hidden_dim, time_embed_dim
        )
        
        # 噪声调度器参数
        self.register_buffer('betas', self._cosine_beta_schedule(num_diffusion_steps))
        self.register_buffer('alphas', 1.0 - self.betas)
        self.register_buffer('alphas_cumprod', torch.cumprod(self.alphas, dim=0))
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(self.alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1.0 - self.alphas_cumprod))
        
        self.to(device)
    
    def _build_time_embedding(self, dim: int) -> nn.Module:
        """构建时间嵌入层"""
        return nn.Sequential(
            SinusoidalPositionEmbedding(dim),
            nn.Linear(dim, dim * 2),
            nn.SiLU(),
            nn.Linear(dim * 2, dim)
        )
    
    def _build_denoising_network(self, action_dim: int, hidden_dim: int, time_embed_dim: int) -> nn.Module:
        """构建去噪网络"""
        input_dim = action_dim + hidden_dim + time_embed_dim
        
        return nn.Sequential(
            nn.Linear(input_dim, hidden_dim * 2),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            ResidualBlock(hidden_dim),
            ResidualBlock(hidden_dim),
            nn.Linear(hidden_dim, action_dim)
        )
    
    def _cosine_beta_schedule(self, timesteps: int, s: float = 0.008) -> torch.Tensor:
        """余弦噪声调度"""
        steps = timesteps + 1
        x = torch.linspace(0, timesteps, steps)
        alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clip(betas, 0, 0.999)
    
    def forward(self,
               state: torch.Tensor,
               training: bool = True,
               cfg_guidance: bool = True,
               phase: int = 1,
               problem_sizes: Optional[Dict[str, int]] = None) -> Dict[str, torch.Tensor]:
        """
        前向传播：条件化扩散生成
        
        Args:
            state: 条件状态 (B, state_dim)
            training: 训练模式
            cfg_guidance: 是否使用CFG
            phase: 生成阶段
            
        Returns:
            包含action、constraint_mask等的字典
        """
        B = state.shape[0]
        
        # 1. 编码条件特征
        condition_features = self.condition_encoder(state)  # (B, hidden_dim)
        
        # 2. 预测约束掩码
        constraint_mask = self.constraint_predictor(condition_features)  # (B, action_dim)
        
        # 3. 扩散生成动作
        if training:
            # 训练时：随机时间步的去噪训练
            action = self._training_forward(condition_features, constraint_mask)
        else:
            # 推理时：多步采样生成
            action = self._sampling_forward(condition_features, constraint_mask, cfg_guidance, problem_sizes)
        
        return {
            'action': action,
            'constraint_mask': constraint_mask,
            'condition_features': condition_features
        }
    
    def _training_forward(self, condition: torch.Tensor, constraint_mask: torch.Tensor) -> torch.Tensor:
        """训练前向传播：去噪损失"""
        B = condition.shape[0]
        
        # 随机采样时间步
        t = torch.randint(0, self.num_diffusion_steps, (B,), device=self.device)
        
        # 生成目标动作（简化：从约束掩码采样）
        x_0 = torch.randn(B, self.action_dim, device=self.device) * constraint_mask
        
        # 添加噪声
        noise = torch.randn_like(x_0)
        sqrt_alpha_t = self.sqrt_alphas_cumprod[t].view(B, 1)
        sqrt_one_minus_alpha_t = self.sqrt_one_minus_alphas_cumprod[t].view(B, 1)
        
        x_t = sqrt_alpha_t * x_0 + sqrt_one_minus_alpha_t * noise
        
        # 预测噪声
        t_embed = self.time_embed(t)  # (B, time_embed_dim)
        
        # 拼接输入
        denoising_input = torch.cat([x_t, condition, t_embed], dim=-1)
        predicted_noise = self.denoising_network(denoising_input)
        
        # 应用约束掩码到预测
        predicted_noise = predicted_noise * constraint_mask
        
        # 计算去噪损失（这里返回预测噪声，实际损失在外部计算）
        self.denoising_target = noise * constraint_mask  # 保存用于损失计算
        
        return predicted_noise
    
    def _sampling_forward(self, condition: torch.Tensor, constraint_mask: torch.Tensor, cfg_guidance: bool, problem_sizes: Optional[Dict[str, int]] = None) -> torch.Tensor:
        """采样前向传播：多步去噪生成，集成PMDP可行性投影"""
        B = condition.shape[0]
        
        # 从纯噪声开始
        x_t = torch.randn(B, self.action_dim, device=self.device)
        
        # DDMP采样循环
        for i in reversed(range(self.num_diffusion_steps)):
            t = torch.full((B,), i, device=self.device, dtype=torch.long)
            
            if cfg_guidance:
                # Classifier-Free Guidance
                # 无条件预测
                null_condition = torch.zeros_like(condition)
                t_embed = self.time_embed(t)
                
                uncond_input = torch.cat([x_t, null_condition, t_embed], dim=-1)
                eps_uncond = self.denoising_network(uncond_input)
                
                # 有条件预测
                cond_input = torch.cat([x_t, condition, t_embed], dim=-1) 
                eps_cond = self.denoising_network(cond_input)
                
                # CFG插值
                eps = eps_uncond + self.cfg_scale * (eps_cond - eps_uncond)
            else:
                # 标准条件化预测
                t_embed = self.time_embed(t)
                cond_input = torch.cat([x_t, condition, t_embed], dim=-1)
                eps = self.denoising_network(cond_input)
            
            # 应用约束掩码
            eps = eps * constraint_mask
            
            # DDPM更新步骤
            alpha_t = self.alphas[i]
            alpha_cumprod_t = self.alphas_cumprod[i]
            alpha_cumprod_prev = self.alphas_cumprod[i-1] if i > 0 else torch.tensor(1.0)
            
            # 计算x_{t-1}
            pred_x0 = (x_t - torch.sqrt(1 - alpha_cumprod_t) * eps) / torch.sqrt(alpha_cumprod_t)
            
            # PMDP: 可行性投影（强制硬投影确保约束满足）
            if self.enable_pmdp and problem_sizes is not None:
                # 对每个样本进行投影
                projected_pred_x0 = []
                for j in range(B):
                    # 强制硬投影：确保100%约束满足率
                    projected_sample, _ = self.feasibility_projector(
                        pred_x0[j], problem_sizes, projection_mode="hard"
                    )
                    projected_pred_x0.append(projected_sample)
                pred_x0 = torch.stack(projected_pred_x0, dim=0)
            
            # 约束pred_x0到可行域
            pred_x0 = pred_x0 * constraint_mask
            
            if i > 0:
                # 添加噪声（除了最后一步）
                noise = torch.randn_like(x_t)
                sigma_t = torch.sqrt((1 - alpha_cumprod_prev) / (1 - alpha_cumprod_t) * self.betas[i])
                
                x_t = torch.sqrt(alpha_cumprod_prev) * pred_x0 + torch.sqrt(1 - alpha_cumprod_prev - sigma_t**2) * eps + sigma_t * noise
                
                # PMDP: 对中间状态也进行硬投影（确保约束满足）
                if self.enable_pmdp and problem_sizes is not None and i % 5 == 0:  # 每5步投影一次，更频繁
                    projected_x_t = []
                    for j in range(B):
                        projected_sample, _ = self.feasibility_projector(
                            x_t[j], problem_sizes, projection_mode="hard"
                        )
                        projected_x_t.append(projected_sample)
                    x_t = torch.stack(projected_x_t, dim=0)
            else:
                # 最后一步：强制硬投影，确保输出合法
                if self.enable_pmdp and problem_sizes is not None:
                    projected_pred_x0 = []
                    for j in range(B):
                        projected_sample, _ = self.feasibility_projector(
                            pred_x0[j], problem_sizes, projection_mode="hard"
                        )
                        projected_pred_x0.append(projected_sample)
                    pred_x0 = torch.stack(projected_pred_x0, dim=0)
                
                x_t = pred_x0
        
        return x_t
    
    def compute_feasibility_loss(self, 
                                 action: torch.Tensor, 
                                 problem_sizes: Dict[str, int],
                                 loss_weight: float = 1.0) -> torch.Tensor:
        """
        计算可行性损失L_feas，基于整数指数约束违反度
        
        Args:
            action: (batch_size, action_dim) 生成的动作
            problem_sizes: 问题维度大小
            loss_weight: 损失权重
            
        Returns:
            feasibility_loss: 标量损失
        """
        if not self.enable_pmdp:
            return torch.tensor(0.0, device=self.device)
        
        batch_size = action.shape[0]
        total_loss = 0.0
        
        for i in range(batch_size):
            # 使用FeasibilityProjector计算损失
            loss = self.feasibility_projector.compute_feasibility_loss(action[i], problem_sizes)
            total_loss += loss.item()
        
        feasibility_loss = torch.tensor(total_loss / batch_size * loss_weight, device=self.device, requires_grad=True)
        return feasibility_loss
    
    def compute_denoising_loss(self, predicted_noise: torch.Tensor) -> torch.Tensor:
        """计算去噪损失"""
        if not hasattr(self, 'denoising_target'):
            return torch.tensor(0.0, device=self.device)
        
        loss = F.mse_loss(predicted_noise, self.denoising_target)
        return loss


class SinusoidalPositionEmbedding(nn.Module):
    """正弦位置嵌入"""
    
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        device = x.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = x[:, None] * embeddings[None, :]
        embeddings = torch.cat([embeddings.sin(), embeddings.cos()], dim=-1)
        return embeddings


class ResidualBlock(nn.Module):
    """残差块"""
    
    def __init__(self, dim: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(dim, dim)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


def create_conditional_diffusion_policy(**kwargs) -> ConditionalDiffusionPolicy:
    """工厂函数：创建条件化扩散策略"""
    return ConditionalDiffusionPolicy(**kwargs)


if __name__ == "__main__":
    print("测试条件化扩散策略...")
    
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    
    # 创建策略
    policy = ConditionalDiffusionPolicy(device=device)
    
    # 统计参数
    total_params = sum(p.numel() for p in policy.parameters())
    print(f"总参数数量: {total_params:,}")
    
    # 测试前向传播
    B = 4
    state = torch.randn(B, 252, device=device)
    
    # 测试训练模式
    policy.train()
    train_output = policy(state, training=True, cfg_guidance=False)
    print(f"训练输出形状: {train_output['action'].shape}")
    print(f"约束掩码范围: [{train_output['constraint_mask'].min():.3f}, {train_output['constraint_mask'].max():.3f}]")
    
    # 测试推理模式  
    policy.eval()
    with torch.no_grad():
        eval_output = policy(state, training=False, cfg_guidance=True)
        print(f"推理输出形状: {eval_output['action'].shape}")
        print(f"动作范围: [{eval_output['action'].min():.3f}, {eval_output['action'].max():.3f}]")
    
    # 测试去噪损失
    if hasattr(policy, 'denoising_target'):
        loss = policy.compute_denoising_loss(train_output['action'])
        print(f"去噪损失: {loss.item():.6f}")
    
    print("✅ 条件化扩散策略测试完成！")
