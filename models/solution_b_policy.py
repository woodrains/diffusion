"""
方案B实现：共享backbone + 可扩展输出头
核心特性：
1. 动态k采样：训练时随机选择k∈{1,2,...,336}个维度
2. 掩码训练：只在选中的维度上计算损失
3. 阶段切换：推理时按阶段切换mask
   - 阶段1：全维度 (k=336)
   - 阶段2：低维度 (k=1，输出index+Δ)
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Any, Optional, Tuple
import random


class SolutionBPolicy(nn.Module):
    """
    方案B：共享backbone + 可扩展输出头的动态维度策略
    """
    
    def __init__(
        self,
        state_dim: int = 252,
        action_dim: int = 336,
        hidden_dim: int = 256,
        device: str = "cuda:4",
        use_diffusion: bool = True,
        cfg_scale: float = 1.0,
        constraint_temperature: float = 0.1
    ):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.device = device
        self.use_diffusion = use_diffusion
        self.cfg_scale = cfg_scale
        self.constraint_temperature = constraint_temperature
        
        # 条件化特征提取器：解析arch/workload特征
        self.condition_encoder = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim)
        )
        
        if use_diffusion:
            # 扩散策略：条件化扩散模型
            from .compact_diffusion import CompactDiffusionPolicy
            self.diffusion_policy = CompactDiffusionPolicy(
                action_dim=action_dim,
                condition_dim=hidden_dim,
                hidden_dim=hidden_dim,
                n_layers=4,
                device=device
            )
        else:
            # 传统策略：直接输出
            self.action_head = nn.Linear(hidden_dim, action_dim)
        
        # 约束掩码生成器：基于arch/workload生成可行域掩码
        self.constraint_mask_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, action_dim),
            nn.Sigmoid()  # 输出[0,1]的可行性分数
        )
        
        # 阶段2的索引头：预测应该修改哪个维度
        self.index_head = nn.Linear(hidden_dim, action_dim)  # 输出每个维度的选择概率
        
        # 阶段2的值头：预测修改的增量值
        self.delta_head = nn.Linear(hidden_dim, 1)  # 输出单个增量值
        
        self.to(device)
    
    def forward(
        self, 
        state: torch.Tensor, 
        phase: int = 1, 
        k: Optional[int] = None,
        training: bool = True,
        cfg_guidance: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        条件化前向传播，支持CFG和约束掩码
        
        Args:
            state: 状态输入 (B, state_dim)
            phase: 阶段 (1=高维, 2=低维)
            k: 激活的维度数量（训练时随机采样，推理时根据phase确定）
            training: 是否在训练模式
            cfg_guidance: 是否使用classifier-free guidance
            
        Returns:
            Dict包含:
            - action: 动作输出 (B, action_dim)
            - constraint_mask: 约束掩码 (B, action_dim)
            - sampling_mask: 采样掩码 (B, action_dim)
            - index_logits: 索引选择概率 (B, action_dim) [仅phase=2]
            - delta: 增量值 (B, 1) [仅phase=2]
        """
        B = state.shape[0]
        
        # 条件化特征编码
        condition_features = self.condition_encoder(state)  # (B, hidden_dim)
        
        # 生成约束掩码：基于arch/workload特征预测可行域
        constraint_logits = self.constraint_mask_head(condition_features)  # (B, action_dim)
        constraint_mask = self._apply_constraint_temperature(constraint_logits)  # (B, action_dim)
        
        # 确定激活的维度数量k
        if training:
            if k is None:
                k = self._sample_k_curriculum(phase)
        else:
            if phase == 1:
                k = self.action_dim  # 阶段1：全维度
            else:
                k = 1  # 阶段2：单维度
        
        # 创建采样掩码
        sampling_mask = self._create_adaptive_mask(B, k, phase, constraint_mask)  # (B, action_dim)
        
        result = {
            'constraint_mask': constraint_mask,
            'sampling_mask': sampling_mask,
            'k': k,
            'phase': phase
        }
        
        if phase == 1:
            # 阶段1：条件化扩散或直接输出
            if self.use_diffusion:
                # 扩散策略：多步去噪生成
                action_raw = self._diffusion_forward(condition_features, training, cfg_guidance)
            else:
                # 传统策略：直接输出
                action_raw = self.action_head(condition_features)  # (B, action_dim)
            
            # 应用约束掩码和采样掩码
            action = action_raw * constraint_mask * sampling_mask
            
            # Gumbel-Softmax 离散化（针对整数动作）
            if training:
                action = self._gumbel_softmax_discretize(action, temperature=self.constraint_temperature)
            
            result['action'] = action
            
        else:
            # 阶段2：稀疏索引+增量修改
            index_logits = self.index_head(condition_features)  # (B, action_dim)
            delta = self.delta_head(condition_features)  # (B, 1)
            
            # 应用约束掩码到index选择
            masked_index_logits = index_logits + (constraint_mask - 1) * 1e9  # 掩码无效维度
            
            # 构造稀疏动作
            action = torch.zeros(B, self.action_dim, device=self.device)
            if not training:
                # 推理时：选择约束内概率最高的维度
                selected_indices = torch.argmax(masked_index_logits, dim=-1)  # (B,)
                action[torch.arange(B), selected_indices] = delta.squeeze(-1)
            else:
                # 训练时：使用Gumbel-Softmax软选择
                soft_selection = torch.nn.functional.gumbel_softmax(
                    masked_index_logits, tau=self.constraint_temperature, hard=False
                )  # (B, action_dim)
                action = (delta * soft_selection.sum(dim=-1, keepdim=True)) * soft_selection
            
            result.update({
                'action': action,
                'index_logits': masked_index_logits,
                'delta': delta
            })
        
        return result
    
    def _sample_k_curriculum(self, phase: int) -> int:
        """
        课程学习：动态采样k值
        """
        if phase == 1:
            # 阶段1：从高k开始，逐渐降低
            k_candidates = [336, 168, 84, 42, 21, 10, 5, 1]
            weights = [0.4, 0.2, 0.15, 0.1, 0.08, 0.04, 0.02, 0.01]
            k = np.random.choice(k_candidates, p=weights)
        else:
            # 阶段2：主要是低k
            k_candidates = [1, 2, 3, 5, 10]
            weights = [0.6, 0.2, 0.1, 0.07, 0.03]
            k = np.random.choice(k_candidates, p=weights)
        
        return k
    
    def _create_phase_mask(self, batch_size: int, k: int, phase: int) -> torch.Tensor:
        """
        根据阶段和k值创建掩码
        """
        mask = torch.zeros(batch_size, self.action_dim, device=self.device)
        
        for b in range(batch_size):
            if phase == 1:
                # 阶段1：随机选择k个维度
                indices = torch.randperm(self.action_dim)[:k]
                mask[b, indices] = 1.0
            else:
                # 阶段2：只选择1个维度（在训练时随机，推理时通过index_head选择）
                if k == 1:
                    idx = random.randint(0, self.action_dim - 1)
                    mask[b, idx] = 1.0
                else:
                    # 多维度情况
                    indices = torch.randperm(self.action_dim)[:k]
                    mask[b, indices] = 1.0
        
        return mask


class SolutionBTrainer:
    """
    方案B的训练器：实现动态k采样和阶段切换训练
    """
    
    def __init__(
        self,
        policy: SolutionBPolicy,
        lr: float = 1e-4,
        device: str = "cuda:4"
    ):
        self.policy = policy
        self.device = device
        self.optimizer = torch.optim.Adam(policy.parameters(), lr=lr)
        
        # 阶段1和阶段2的损失权重
        self.phase1_weight = 1.0
        self.phase2_weight = 1.0
        
    def train_step(
        self,
        states: torch.Tensor,
        target_actions: torch.Tensor,
        phase: int = 1
    ) -> Dict[str, float]:
        """
        单步训练
        
        Args:
            states: 状态 (B, state_dim)
            target_actions: 目标动作 (B, action_dim)
            phase: 训练阶段
            
        Returns:
            损失字典
        """
        self.optimizer.zero_grad()
        
        # 前向传播
        output = self.policy(states, phase=phase, training=True)
        
        action_pred = output['action']
        mask = output['mask']
        
        total_loss = 0.0
        losses = {}
        
        if phase == 1:
            # 阶段1：掩码MSE损失
            mse_loss = nn.MSELoss(reduction='none')
            element_loss = mse_loss(action_pred, target_actions)  # (B, action_dim)
            masked_loss = element_loss * mask  # 只在掩码区域计算损失
            loss = masked_loss.sum() / mask.sum()  # 归一化
            
            losses['phase1_action_loss'] = loss.item()
            total_loss = self.phase1_weight * loss
            
        else:
            # 阶段2：索引分类 + 增量回归
            index_logits = output['index_logits']
            delta_pred = output['delta']
            
            # 从target_actions中提取真实的index和delta
            target_index, target_delta = self._extract_index_delta_from_action(
                target_actions, mask
            )
            
            # 索引分类损失
            index_loss = nn.CrossEntropyLoss()(index_logits, target_index)
            
            # 增量回归损失
            delta_loss = nn.MSELoss()(delta_pred.squeeze(-1), target_delta)
            
            losses['phase2_index_loss'] = index_loss.item()
            losses['phase2_delta_loss'] = delta_loss.item()
            
            total_loss = self.phase2_weight * (index_loss + delta_loss)
        
        # 反向传播
        total_loss.backward()
        self.optimizer.step()
        
        losses['total_loss'] = total_loss.item()
        losses['k'] = output['k']
        
        return losses
    
    def _extract_index_delta_from_action(
        self, 
        target_actions: torch.Tensor, 
        mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        从目标动作中提取索引和增量值
        """
        B = target_actions.shape[0]
        target_index = torch.zeros(B, dtype=torch.long, device=self.device)
        target_delta = torch.zeros(B, device=self.device)
        
        for b in range(B):
            # 找到掩码中的有效维度
            valid_indices = torch.nonzero(mask[b]).squeeze(-1)
            if len(valid_indices) > 0:
                # 选择第一个有效维度作为目标索引
                idx = valid_indices[0].item()
                target_index[b] = idx
                target_delta[b] = target_actions[b, idx]
        
        return target_index, target_delta


def create_solution_b_policy(
    state_dim: int = 252,
    action_dim: int = 336,
    hidden_dim: int = 256,
    device: str = "cuda:4"
) -> SolutionBPolicy:
    """
    创建方案B策略模型
    """
    return SolutionBPolicy(
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_dim=hidden_dim,
        device=device
    )


if __name__ == "__main__":
    print("测试方案B策略...")
    
    # 创建测试数据
    device = "cuda:4" if torch.cuda.is_available() else "cpu"
    B, state_dim, action_dim = 4, 252, 336
    
    states = torch.randn(B, state_dim, device=device)
    target_actions = torch.randn(B, action_dim, device=device)
    
    # 创建策略和训练器
    policy = create_solution_b_policy(device=device)
    trainer = SolutionBTrainer(policy, device=device)
    
    print("测试阶段1（高维）...")
    losses1 = trainer.train_step(states, target_actions, phase=1)
    print(f"阶段1损失: {losses1}")
    
    print("测试阶段2（低维）...")
    losses2 = trainer.train_step(states, target_actions, phase=2)
    print(f"阶段2损失: {losses2}")
    
    print("测试推理...")
    with torch.no_grad():
        # 阶段1推理
        output1 = policy(states, phase=1, training=False)
        print(f"阶段1输出形状: {output1['action'].shape}, k={output1['k']}")
        
        # 阶段2推理
        output2 = policy(states, phase=2, training=False)
        print(f"阶段2输出形状: {output2['action'].shape}, k={output2['k']}")
        print(f"阶段2索引形状: {output2['index_logits'].shape}")
        print(f"阶段2增量形状: {output2['delta'].shape}")
    
    print("✅ 方案B策略测试完成！")
