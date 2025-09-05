"""
增强版 QGPO 训练器：集成条件化扩散策略
核心改进：
1. 条件化训练：基于真实arch/workload特征
2. 约束感知：利用constraint mask引导学习
3. CFG训练：交替进行有条件/无条件训练
4. 多阶段学习：Phase1全维度 + Phase2稀疏修改
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from collections import deque
import random
from typing import Dict, Any, List, Tuple, Optional
import tempfile
import os

import sys
sys.path.append('/root/GRL-tensortuing/experiment930')

from models.conditional_diffusion_policy import ConditionalDiffusionPolicy
from adapters.solution_b_timeloop_adapter import SolutionBTimeloopAdapter, SolutionBEnvironment
from reward.reward_fn import get_reward_function
from runner.timeloop_runner import batch_run_timeloop


class EnhancedQGPOTrainer:
    """增强版QGPO训练器，集成条件化扩散策略"""
    
    def __init__(self,
                 device: str = "cuda:0",
                 lr_policy: float = 1e-4,
                 lr_q: float = 1e-3,
                 lr_constraint: float = 5e-4,
                 gamma: float = 0.95,
                 tau: float = 0.005,
                 buffer_size: int = 10000,
                 batch_size: int = 32,
                 cfg_prob: float = 0.3,  # CFG训练概率
                 constraint_loss_weight: float = 0.1,
                 cql_weight: float = 0.1,  # CQL正则权重
                 bc_schedule: str = "linear"):  # BC权重调度策略
        
        self.device = device
        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size
        self.cfg_prob = cfg_prob
        self.constraint_loss_weight = constraint_loss_weight
        self.cql_weight = cql_weight
        self.bc_schedule = bc_schedule
        self.training_step = 0
        self.feasibility_loss_weight = 2.0  # PMDP可行性损失权重
        
        # 网络组件（启用PMDP）
        self.policy = ConditionalDiffusionPolicy(
            device=device,
            enable_pmdp=True,  # 启用PMDP
            projection_temperature=0.1
        )
        
        # Q网络：评估状态-动作对
        self.q_network = self._build_q_network()
        self.target_q_network = self._build_q_network()
        self._hard_update_target_network()
        
        # 约束预测器（辅助监督）
        self.constraint_loss_fn = nn.BCELoss()
        
        # 优化器
        self.policy_optimizer = optim.Adam(self.policy.parameters(), lr=lr_policy)
        self.q_optimizer = optim.Adam(self.q_network.parameters(), lr=lr_q)
        
        # 经验回放
        self.replay_buffer = deque(maxlen=buffer_size)
        
        # 环境
        adapter = SolutionBTimeloopAdapter(device=device)
        self.env = SolutionBEnvironment(self.policy, adapter)
        self.reward_function = get_reward_function(mode="multi_objective", normalization="log_scale")
        
        # 统计信息
        self.training_stats = {
            'policy_loss': [],
            'q_loss': [], 
            'constraint_loss': [],
            'reward': [],
            'constraint_accuracy': []
        }
    
    def _build_q_network(self) -> nn.Module:
        """构建Q网络"""
        return nn.Sequential(
            nn.Linear(252 + 336, 512),  # state + action
            nn.SiLU(),
            nn.LayerNorm(512),
            nn.Linear(512, 256),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 1)
        ).to(self.device)
    
    def _hard_update_target_network(self):
        """硬更新目标网络"""
        self.target_q_network.load_state_dict(self.q_network.state_dict())
    
    def _soft_update_target_network(self):
        """软更新目标网络"""
        for target_param, param in zip(self.target_q_network.parameters(), self.q_network.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
    
    def collect_experience(self, 
                          arch_path: str, 
                          problem_path: str,
                          num_episodes: int = 10,
                          problem_sizes: Optional[Dict[str, int]] = None) -> Dict[str, float]:
        """收集经验数据"""
        episode_rewards = []
        constraint_accuracies = []
        
        for episode in range(num_episodes):
            # 重置环境
            state = self.env.reset(arch_path, problem_path)
            
            # 策略输出（传入问题大小用于PMDP投影）
            self.policy.eval()
            with torch.no_grad():
                policy_output = self.policy(
                    state.unsqueeze(0), 
                    training=False,
                    cfg_guidance=random.random() < 0.5,  # 随机使用CFG
                    problem_sizes=problem_sizes  # PMDP投影需要
                )
                action = policy_output['action'].squeeze(0)
                constraint_mask = policy_output['constraint_mask'].squeeze(0)
            
            # 🔥 关键修复：将已采样的动作传入环境，避免数据通路脱钩
            next_state, reward, done, info = self.env.step(state, external_output=policy_output)
            
            # 计算约束准确性（valid mapping的比例）
            constraint_acc = 1.0 if info.get('is_valid', False) else 0.0
            
            # 存储经验
            experience = {
                'state': state.cpu(),
                'action': action.cpu(), 
                'reward': reward,
                'next_state': next_state.cpu(),
                'done': done,
                'constraint_mask': constraint_mask.cpu(),
                'is_valid': info.get('is_valid', False),
                'problem_sizes': problem_sizes  # 存储问题大小用于训练
            }
            self.replay_buffer.append(experience)
            
            episode_rewards.append(reward)
            constraint_accuracies.append(constraint_acc)
        
        return {
            'avg_reward': np.mean(episode_rewards),
            'constraint_accuracy': np.mean(constraint_accuracies),
            'buffer_size': len(self.replay_buffer)
        }
    
    def train_step(self) -> Dict[str, float]:
        """执行一次训练步骤"""
        if len(self.replay_buffer) < self.batch_size:
            return {'skipped': True}
        
        # 采样batch
        batch = self._sample_batch()
        
        # 更新Q网络
        q_loss = self._update_q_network(batch)
        
        # 更新策略网络（包含扩散损失和约束损失）
        policy_losses = self._update_policy_network(batch)
        
        # 软更新目标网络
        self._soft_update_target_network()
        
        # 记录统计
        stats = {
            'q_loss': q_loss.item(),
            'policy_loss': policy_losses['total'].item(),
            'denoising_loss': policy_losses['denoising'].item(),
            'constraint_loss': policy_losses['constraint'].item(),
        }
        
        for key, value in stats.items():
            if key in self.training_stats:
                self.training_stats[key].append(value)
        
        return stats
    
    def _sample_batch(self) -> Dict[str, torch.Tensor]:
        """优先级经验回放：基于valid/utilization/energy/novelty采样"""
        experiences = list(self.replay_buffer)
        
        # 计算采样优先级
        priorities = []
        for exp in experiences:
            # 基础优先级：valid mapping权重更高
            priority = 2.0 if exp['is_valid'] else 0.5
            
            # 奖励导向：高utilization/低energy的经验优先级更高
            reward = exp['reward']
            if reward > -100:  # 排除严重惩罚的样本
                priority += max(0, reward / 100.0)  # 奖励归一化加权
            
            # 新颖度：最近的经验优先级略高
            priority += 0.1
            
            priorities.append(max(priority, 0.01))  # 避免零概率
        
        # 转换为采样概率
        priorities = np.array(priorities)
        probs = priorities / priorities.sum()
        
        # 按概率采样
        indices = np.random.choice(len(experiences), size=self.batch_size, replace=True, p=probs)
        batch_experiences = [experiences[i] for i in indices]
        
        # 转换为张量
        batch = {}
        for key in ['state', 'action', 'next_state', 'constraint_mask']:
            batch[key] = torch.stack([exp[key] for exp in batch_experiences]).to(self.device)
        
        batch['reward'] = torch.tensor([exp['reward'] for exp in batch_experiences], device=self.device)
        batch['done'] = torch.tensor([exp['done'] for exp in batch_experiences], device=self.device)
        batch['is_valid'] = torch.tensor([exp['is_valid'] for exp in batch_experiences], device=self.device)
        
        return batch
    
    def _update_q_network(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """更新Q网络（加入CQL正则）"""
        state = batch['state']
        action = batch['action'] 
        reward = batch['reward']
        next_state = batch['next_state']
        done = batch['done']
        is_valid = batch['is_valid']
        
        # 当前Q值
        q_input = torch.cat([state, action], dim=-1)
        current_q = self.q_network(q_input).squeeze(-1)
        
        # 计算目标Q值
        with torch.no_grad():
            # 使用策略生成下一个动作
            next_policy_output = self.policy(next_state, training=False, cfg_guidance=False)
            next_action = next_policy_output['action']
            
            # 目标Q网络评估
            next_q_input = torch.cat([next_state, next_action], dim=-1)
            next_q = self.target_q_network(next_q_input).squeeze(-1)
            
            # 对invalid mapping应用额外惩罚
            reward_adjusted = reward - (1 - is_valid.float()) * 500.0
            
            target_q = reward_adjusted + self.gamma * (1 - done.float()) * next_q
        
        # 标准Q损失
        q_loss = F.mse_loss(current_q, target_q)
        
        # CQL正则：抑制OOD Q值高估
        cql_loss = self._compute_cql_loss(state, action, current_q)
        
        # 总Q损失
        total_q_loss = q_loss + self.cql_weight * cql_loss
        
        # 更新
        self.q_optimizer.zero_grad()
        total_q_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), 1.0)
        self.q_optimizer.step()
        
        return total_q_loss
    
    def _compute_cql_loss(self, state: torch.Tensor, action: torch.Tensor, current_q: torch.Tensor) -> torch.Tensor:
        """计算CQL正则损失：抑制OOD Q值高估"""
        batch_size = state.shape[0]
        
        # 生成随机动作作为负样本
        random_actions = torch.randn_like(action)
        
        # 计算随机动作的Q值
        random_q_input = torch.cat([state, random_actions], dim=-1)
        random_q = self.q_network(random_q_input).squeeze(-1)
        
        # CQL损失：max(0, random_q - data_q)的期望
        cql_loss = torch.logsumexp(random_q, dim=0) - current_q.mean()
        
        return torch.clamp(cql_loss, min=0.0)
    
    def _get_bc_weight(self) -> float:
        """获取当前的BC权重（随训练步数衰减）"""
        if self.bc_schedule == "linear":
            # 线性衰减：从1.0衰减到0.1
            max_steps = 1000
            progress = min(self.training_step / max_steps, 1.0)
            return 1.0 - 0.9 * progress
        elif self.bc_schedule == "cosine":
            # 余弦衰减
            max_steps = 1000
            progress = min(self.training_step / max_steps, 1.0)
            return 0.1 + 0.9 * (1 + np.cos(np.pi * progress)) / 2
        else:
            return 0.5  # 固定权重
    
    def _update_policy_network(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """更新策略网络（扩散+约束+PMDP可行性损失）"""
        state = batch['state']
        constraint_mask = batch['constraint_mask']
        is_valid = batch['is_valid']
        
        # 获取问题大小（从batch中的第一个样本）
        problem_sizes = None
        if hasattr(self, 'current_problem_sizes'):
            problem_sizes = self.current_problem_sizes
        
        # CFG训练：随机选择是否使用条件
        use_cfg = random.random() < self.cfg_prob
        
        # 策略前向传播（传入问题大小用于PMDP）
        policy_output = self.policy(
            state, 
            training=True, 
            cfg_guidance=use_cfg,
            problem_sizes=problem_sizes
        )
        predicted_noise = policy_output['action']
        predicted_constraint_mask = policy_output['constraint_mask']
        
        # 1. 扩散去噪损失
        denoising_loss = self.policy.compute_denoising_loss(predicted_noise)
        
        # 2. 约束监督损失：学习预测valid mapping
        constraint_target = is_valid.float().unsqueeze(-1).expand(-1, self.policy.action_dim)
        constraint_loss = self.constraint_loss_fn(predicted_constraint_mask, constraint_target)
        
        # 3. PMDP可行性损失：鼓励网络内化硬件约束
        feasibility_loss = torch.tensor(0.0, device=self.device)
        if problem_sizes is not None and self.policy.enable_pmdp:
            feasibility_loss = self.policy.compute_feasibility_loss(
                predicted_noise, problem_sizes, self.feasibility_loss_weight
            )
        
        # 4. Q值引导损失（QGPO核心）
        with torch.no_grad():
            q_input = torch.cat([state, predicted_noise], dim=-1)
            q_values = self.q_network(q_input).squeeze(-1)
        
        # 策略梯度：最大化Q值（对valid mapping）
        policy_loss = -(q_values * is_valid.float()).mean()
        
        # BC权重调度：前期偏向模仿学习，后期增强Q引导
        bc_weight = self._get_bc_weight()
        q_weight = 1.0 - bc_weight
        
        # 总损失（集成PMDP可行性损失）
        total_loss = (
            q_weight * policy_loss + 
            bc_weight * denoising_loss + 
            self.constraint_loss_weight * constraint_loss +
            feasibility_loss  # PMDP可行性损失
        )
        
        # 更新
        self.policy_optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
        self.policy_optimizer.step()
        
        return {
            'total': total_loss,
            'policy': policy_loss,
            'denoising': denoising_loss,
            'constraint': constraint_loss,
            'feasibility': feasibility_loss  # 新增可行性损失记录
        }
    
    def train(self, 
             arch_path: str,
             problem_path: str, 
             num_iterations: int = 1000,
             collect_freq: int = 10,
             log_freq: int = 50,
             problem_sizes: Optional[Dict[str, int]] = None):
        """执行训练循环"""
        
        print(f"开始增强QGPO训练 - 设备: {self.device}")
        print(f"arch: {arch_path}")
        print(f"problem: {problem_path}")
        
        # 存储问题大小用于训练
        if problem_sizes is not None:
            self.current_problem_sizes = problem_sizes
            print(f"PMDP问题大小: {problem_sizes}")
        else:
            # 默认问题大小（可根据实际情况调整）
            self.current_problem_sizes = {'N': 1, 'K': 64, 'C': 32, 'P': 56, 'Q': 56, 'R': 3, 'S': 3}
            print(f"使用默认PMDP问题大小: {self.current_problem_sizes}")
        
        for iteration in range(num_iterations):
            
            # 定期收集新经验
            if iteration % collect_freq == 0:
                collect_stats = self.collect_experience(
                    arch_path, problem_path, num_episodes=5, 
                    problem_sizes=self.current_problem_sizes
                )
                print(f"[迭代 {iteration}] 收集经验: "
                      f"平均奖励={collect_stats['avg_reward']:.2f}, "
                      f"约束准确性={collect_stats['constraint_accuracy']:.3f}")
            
            # 训练步骤
            train_stats = self.train_step()
            self.training_step += 1
            
            if 'skipped' not in train_stats and iteration % log_freq == 0:
                feasibility_info = f", 可行性损失={train_stats.get('feasibility_loss', 0.0):.4f}" if 'feasibility_loss' in train_stats else ""
                print(f"[迭代 {iteration}] 训练统计: "
                      f"Q损失={train_stats['q_loss']:.4f}, "
                      f"策略损失={train_stats['policy_loss']:.4f}, "
                      f"去噪损失={train_stats['denoising_loss']:.4f}, "
                      f"约束损失={train_stats['constraint_loss']:.4f}"
                      f"{feasibility_info}")
        
        print("✅ 增强QGPO训练完成")
        
        return self.training_stats
    
    def evaluate(self, arch_path: str, problem_path: str, num_eval_episodes: int = 20, problem_sizes: Optional[Dict[str, int]] = None) -> Dict[str, float]:
        """评估策略性能"""
        self.policy.eval()
        
        rewards = []
        constraint_accuracies = []
        
        for episode in range(num_eval_episodes):
            state = self.env.reset(arch_path, problem_path)
            
            with torch.no_grad():
                # 使用CFG进行高质量生成（传入问题大小用于PMDP投影）
                eval_problem_sizes = problem_sizes or getattr(self, 'current_problem_sizes', None)
                policy_output = self.policy(
                    state.unsqueeze(0),
                    training=False, 
                    cfg_guidance=True,
                    problem_sizes=eval_problem_sizes
                )
                action = policy_output['action'].squeeze(0)
            
            # 🔥 关键修复：评估使用外部动作，与训练保持一致
            next_state, reward, done, info = self.env.step(state, external_output=policy_output)
            
            rewards.append(reward)
            constraint_accuracies.append(1.0 if info.get('is_valid', False) else 0.0)
        
        return {
            'avg_reward': np.mean(rewards),
            'std_reward': np.std(rewards),
            'constraint_accuracy': np.mean(constraint_accuracies),
            'success_rate': np.mean(constraint_accuracies)
        }


if __name__ == "__main__":
    print("测试增强版QGPO训练器...")
    
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    
    # 创建训练器
    trainer = EnhancedQGPOTrainer(device=device)
    
    print(f"策略网络参数: {sum(p.numel() for p in trainer.policy.parameters()):,}")
    print(f"Q网络参数: {sum(p.numel() for p in trainer.q_network.parameters()):,}")
    
    # 测试前向传播
    dummy_state = torch.randn(4, 252, device=device)
    
    # 测试策略
    policy_output = trainer.policy(dummy_state, training=True)
    print(f"策略输出: action={policy_output['action'].shape}, constraint_mask={policy_output['constraint_mask'].shape}")
    
    # 测试Q网络
    q_input = torch.cat([dummy_state, policy_output['action']], dim=-1)
    q_values = trainer.q_network(q_input)
    print(f"Q值: {q_values.shape}, 范围=[{q_values.min():.3f}, {q_values.max():.3f}]")
    
    print("✅ 增强版QGPO训练器测试完成")
