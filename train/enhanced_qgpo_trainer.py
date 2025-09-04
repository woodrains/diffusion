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
                 device: str = "cuda:4",
                 lr_policy: float = 1e-4,
                 lr_q: float = 1e-3,
                 lr_constraint: float = 5e-4,
                 gamma: float = 0.95,
                 tau: float = 0.005,
                 buffer_size: int = 10000,
                 batch_size: int = 32,
                 cfg_prob: float = 0.3,  # CFG训练概率
                 constraint_loss_weight: float = 0.1):
        
        self.device = device
        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size
        self.cfg_prob = cfg_prob
        self.constraint_loss_weight = constraint_loss_weight
        
        # 网络组件
        self.policy = ConditionalDiffusionPolicy(device=device)
        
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
        self.reward_function = get_reward_function()
        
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
                          num_episodes: int = 10) -> Dict[str, float]:
        """收集经验数据"""
        episode_rewards = []
        constraint_accuracies = []
        
        for episode in range(num_episodes):
            # 重置环境
            state = self.env.reset(arch_path, problem_path)
            
            # 策略输出
            self.policy.eval()
            with torch.no_grad():
                policy_output = self.policy(
                    state.unsqueeze(0), 
                    training=False,
                    cfg_guidance=random.random() < 0.5  # 随机使用CFG
                )
                action = policy_output['action'].squeeze(0)
                constraint_mask = policy_output['constraint_mask'].squeeze(0)
            
            # 环境步进
            next_state, reward, done, info = self.env.step(state)
            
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
                'is_valid': info.get('is_valid', False)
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
        """从经验回放中采样batch"""
        # 优先采样：偏向valid经验
        experiences = list(self.replay_buffer)
        valid_experiences = [exp for exp in experiences if exp['is_valid']]
        invalid_experiences = [exp for exp in experiences if not exp['is_valid']]
        
        # 平衡采样：70% valid + 30% invalid
        valid_count = min(int(self.batch_size * 0.7), len(valid_experiences))
        invalid_count = self.batch_size - valid_count
        
        batch_experiences = []
        if valid_count > 0:
            batch_experiences.extend(random.sample(valid_experiences, valid_count))
        if invalid_count > 0 and invalid_experiences:
            batch_experiences.extend(random.sample(invalid_experiences, min(invalid_count, len(invalid_experiences))))
        
        # 如果不够，从所有经验中随机采样补充
        while len(batch_experiences) < self.batch_size:
            batch_experiences.append(random.choice(experiences))
        
        # 转换为张量
        batch = {}
        for key in ['state', 'action', 'next_state', 'constraint_mask']:
            batch[key] = torch.stack([exp[key] for exp in batch_experiences]).to(self.device)
        
        batch['reward'] = torch.tensor([exp['reward'] for exp in batch_experiences], device=self.device)
        batch['done'] = torch.tensor([exp['done'] for exp in batch_experiences], device=self.device)
        batch['is_valid'] = torch.tensor([exp['is_valid'] for exp in batch_experiences], device=self.device)
        
        return batch
    
    def _update_q_network(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """更新Q网络"""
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
        
        # Q损失
        q_loss = F.mse_loss(current_q, target_q)
        
        # 更新
        self.q_optimizer.zero_grad()
        q_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), 1.0)
        self.q_optimizer.step()
        
        return q_loss
    
    def _update_policy_network(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """更新策略网络（扩散+约束损失）"""
        state = batch['state']
        constraint_mask = batch['constraint_mask']
        is_valid = batch['is_valid']
        
        # CFG训练：随机选择是否使用条件
        use_cfg = random.random() < self.cfg_prob
        
        # 策略前向传播
        policy_output = self.policy(state, training=True, cfg_guidance=use_cfg)
        predicted_noise = policy_output['action']
        predicted_constraint_mask = policy_output['constraint_mask']
        
        # 1. 扩散去噪损失
        denoising_loss = self.policy.compute_denoising_loss(predicted_noise)
        
        # 2. 约束监督损失：学习预测valid mapping
        constraint_target = is_valid.float().unsqueeze(-1).expand(-1, self.policy.action_dim)
        constraint_loss = self.constraint_loss_fn(predicted_constraint_mask, constraint_target)
        
        # 3. Q值引导损失（QGPO核心）
        with torch.no_grad():
            q_input = torch.cat([state, predicted_noise], dim=-1)
            q_values = self.q_network(q_input).squeeze(-1)
        
        # 策略梯度：最大化Q值（对valid mapping）
        policy_loss = -(q_values * is_valid.float()).mean()
        
        # 总损失
        total_loss = policy_loss + denoising_loss + self.constraint_loss_weight * constraint_loss
        
        # 更新
        self.policy_optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
        self.policy_optimizer.step()
        
        return {
            'total': total_loss,
            'policy': policy_loss,
            'denoising': denoising_loss,
            'constraint': constraint_loss
        }
    
    def train(self, 
             arch_path: str,
             problem_path: str, 
             num_iterations: int = 1000,
             collect_freq: int = 10,
             log_freq: int = 50):
        """执行训练循环"""
        
        print(f"开始增强QGPO训练 - 设备: {self.device}")
        print(f"arch: {arch_path}")
        print(f"problem: {problem_path}")
        
        for iteration in range(num_iterations):
            
            # 定期收集新经验
            if iteration % collect_freq == 0:
                collect_stats = self.collect_experience(arch_path, problem_path, num_episodes=5)
                print(f"[迭代 {iteration}] 收集经验: "
                      f"平均奖励={collect_stats['avg_reward']:.2f}, "
                      f"约束准确性={collect_stats['constraint_accuracy']:.3f}")
            
            # 训练步骤
            train_stats = self.train_step()
            
            if 'skipped' not in train_stats and iteration % log_freq == 0:
                print(f"[迭代 {iteration}] 训练统计: "
                      f"Q损失={train_stats['q_loss']:.4f}, "
                      f"策略损失={train_stats['policy_loss']:.4f}, "
                      f"去噪损失={train_stats['denoising_loss']:.4f}, "
                      f"约束损失={train_stats['constraint_loss']:.4f}")
        
        print("✅ 增强QGPO训练完成")
        
        return self.training_stats
    
    def evaluate(self, arch_path: str, problem_path: str, num_eval_episodes: int = 20) -> Dict[str, float]:
        """评估策略性能"""
        self.policy.eval()
        
        rewards = []
        constraint_accuracies = []
        
        for episode in range(num_eval_episodes):
            state = self.env.reset(arch_path, problem_path)
            
            with torch.no_grad():
                # 使用CFG进行高质量生成
                policy_output = self.policy(
                    state.unsqueeze(0),
                    training=False, 
                    cfg_guidance=True
                )
                action = policy_output['action'].squeeze(0)
            
            next_state, reward, done, info = self.env.step(state)
            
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
    
    device = "cuda:4" if torch.cuda.is_available() else "cpu"
    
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
