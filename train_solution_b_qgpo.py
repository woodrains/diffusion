"""
方案B + QGPO完整训练流程
端到端的训练：预训练→强化学习→性能优化
"""

import os
import torch
import numpy as np
from tqdm import tqdm
import sys
sys.path.append('/root/GRL-tensortuing/experiment930')

from models.solution_b_policy import create_solution_b_policy, SolutionBTrainer
from adapters.solution_b_timeloop_adapter import SolutionBTimeloopAdapter, SolutionBEnvironment
from data.eyeriss_dataloader import create_eyeriss_dataloader


class SolutionBQGPOTrainer:
    """
    方案B + QGPO训练器
    """
    
    def __init__(
        self,
        device: str = "cuda:4",
        lr_policy: float = 1e-4,
        lr_q: float = 1e-3,
        save_dir: str = "/root/GRL-tensortuing/experiment930/checkpoints/solution_b_qgpo"
    ):
        self.device = device
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        
        # 创建方案B策略
        self.policy = create_solution_b_policy(device=device)
        self.policy_trainer = SolutionBTrainer(self.policy, lr=lr_policy, device=device)
        
        # 创建Q网络（简化版本）
        self.q_network = torch.nn.Sequential(
            torch.nn.Linear(252 + 336, 512),  # state + action
            torch.nn.SiLU(),
            torch.nn.Linear(512, 256),
            torch.nn.SiLU(),
            torch.nn.Linear(256, 1)  # Q值
        ).to(device)
        
        self.q_optimizer = torch.optim.Adam(self.q_network.parameters(), lr=lr_q)
        
        # 创建环境
        adapter = SolutionBTimeloopAdapter(device=device)
        self.env = SolutionBEnvironment(self.policy, adapter)
        
        # 经验回放
        self.replay_buffer = []
        self.max_buffer_size = 1000
        
        print(f"✅ 方案B + QGPO训练器初始化完成")
        print(f"   策略参数: {sum(p.numel() for p in self.policy.parameters()):,}")
        print(f"   Q网络参数: {sum(p.numel() for p in self.q_network.parameters()):,}")
    
    def pretrain_phase(
        self,
        num_epochs: int = 3,
        batch_size: int = 8
    ):
        """
        预训练阶段：使用离线数据训练方案B策略
        """
        print("\n🔥 开始预训练阶段...")
        
        # 加载离线数据
        try:
            dataloader = create_eyeriss_dataloader(
                npz_path="/root/GRL-tensortuing/experiment930/offline_data/soter_extracted_data.npz",
                batch_size=batch_size
            )
            print(f"   加载 {len(dataloader)} 个batch的离线数据")
        except Exception as e:
            print(f"❌ 数据加载失败: {e}")
            return
        
        best_loss = float('inf')
        
        for epoch in range(num_epochs):
            print(f"\n预训练 Epoch {epoch + 1}/{num_epochs}")
            
            epoch_losses = []
            
            # 交替训练两个阶段
            for batch_idx, batch in enumerate(tqdm(dataloader, desc="Pretrain")):
                try:
                    # 检查batch结构
                    if isinstance(batch, dict):
                        states = batch['states'].to(self.device)
                        actions = batch['actions'].to(self.device)
                    else:
                        states, actions = batch
                        states = states.to(self.device)
                        actions = actions.to(self.device)
                    
                    # 随机选择训练阶段
                    phase = 1 if np.random.random() < 0.7 else 2  # 70%阶段1，30%阶段2
                    
                    losses = self.policy_trainer.train_step(states, actions, phase=phase)
                    epoch_losses.append(losses['total_loss'])
                    
                    if batch_idx >= 50:  # 限制每epoch的batch数量
                        break
                        
                except Exception as e:
                    if batch_idx < 5:  # 只打印前几个错误
                        print(f"[警告] Pretrain Batch {batch_idx} 失败: {e}")
                    continue
            
            if epoch_losses:
                avg_loss = np.mean(epoch_losses)
                print(f"   平均损失: {avg_loss:.6f}")
                
                if avg_loss < best_loss:
                    best_loss = avg_loss
                    self._save_checkpoint(epoch, "pretrain", best_loss)
        
        print(f"✅ 预训练完成，最佳损失: {best_loss:.6f}")
    
    def qgpo_phase(
        self,
        num_episodes: int = 50,
        steps_per_episode: int = 2
    ):
        """
        QGPO强化学习阶段
        """
        print("\n🚀 开始QGPO强化学习阶段...")
        
        # 测试配置文件
        arch_path = "/root/Soter_v4/Soter_v4/Soter/SpatialAccelerators/Eyeriss/in_config/eyeriss_4x.yaml"
        problem_path = "/root/Soter_v4/Soter_v4/Soter/SpatialAccelerators/Eyeriss/report/eyeriss_4x/sampled_episodes_32/deepbench_input1/layer-1/problem.yaml"
        
        episode_rewards = []
        
        for episode in range(num_episodes):
            print(f"\nQGPO Episode {episode + 1}/{num_episodes}")
            
            try:
                # 重置环境
                state = self.env.reset(arch_path, problem_path)
                episode_reward = 0
                episode_experiences = []
                
                for step in range(steps_per_episode):
                    # 执行动作并收集经验
                    next_state, reward, done, info = self.env.step(state)
                    
                    # 获取当前动作（用于Q网络训练）
                    with torch.no_grad():
                        phase = info.get('phase', 1)
                        output = self.policy(state.unsqueeze(0), phase=phase, training=False)
                        action = output['action'].squeeze(0)
                    
                    # 存储经验
                    experience = {
                        'state': state.cpu(),
                        'action': action.cpu(),
                        'reward': reward,
                        'next_state': next_state.cpu(),
                        'done': done,
                        'phase': phase
                    }
                    episode_experiences.append(experience)
                    
                    episode_reward += reward
                    state = next_state
                    
                    if done:
                        break
                
                # 添加到回放缓冲区
                self.replay_buffer.extend(episode_experiences)
                if len(self.replay_buffer) > self.max_buffer_size:
                    self.replay_buffer = self.replay_buffer[-self.max_buffer_size:]
                
                episode_rewards.append(episode_reward)
                
                print(f"   Episode奖励: {episode_reward:.3f}, 步数: {len(episode_experiences)}")
                
                # 每5个episode进行一次策略和Q网络更新
                if (episode + 1) % 5 == 0 and len(self.replay_buffer) >= 20:
                    self._update_networks()
                
            except Exception as e:
                print(f"[警告] Episode {episode} 失败: {e}")
                continue
        
        avg_reward = np.mean(episode_rewards) if episode_rewards else -1000
        print(f"✅ QGPO训练完成，平均奖励: {avg_reward:.3f}")
        
        # 保存最终模型
        self._save_checkpoint(num_episodes, "qgpo_final", avg_reward)
        
        return avg_reward
    
    def _update_networks(self):
        """
        更新策略和Q网络 - QGPO核心算法
        """
        if len(self.replay_buffer) < 10:
            return
        
        # 采样经验
        batch_size = min(16, len(self.replay_buffer))
        experiences = np.random.choice(self.replay_buffer, batch_size, replace=False)
        
        states = torch.stack([exp['state'] for exp in experiences]).to(self.device)
        actions = torch.stack([exp['action'] for exp in experiences]).to(self.device)
        rewards = torch.tensor([exp['reward'] for exp in experiences], dtype=torch.float32).to(self.device)
        next_states = torch.stack([exp['next_state'] for exp in experiences]).to(self.device)
        dones = torch.tensor([exp['done'] for exp in experiences], dtype=torch.float32).to(self.device)
        phases = [exp['phase'] for exp in experiences]
        
        # 1. 更新Q网络
        state_action = torch.cat([states, actions], dim=-1)
        q_values = self.q_network(state_action).squeeze(-1)
        
        with torch.no_grad():
            # 简化的目标Q值计算
            target_q = rewards + 0.99 * (1 - dones) * rewards
        
        q_loss = torch.nn.MSELoss()(q_values, target_q)
        
        self.q_optimizer.zero_grad()
        q_loss.backward()
        self.q_optimizer.step()
        
        # 2. 🔥 关键修复：更新策略网络（QGPO的核心）
        policy_loss = 0.0
        
        for i, (state, action, phase) in enumerate(zip(states, actions, phases)):
            # 策略前向传播
            output = self.policy(state.unsqueeze(0), phase=phase, training=True)
            policy_action = output['action'].squeeze(0)
            
            # 计算Q值作为策略梯度的权重
            with torch.no_grad():
                state_action_input = torch.cat([state, policy_action], dim=-1).unsqueeze(0)
                q_value = self.q_network(state_action_input).squeeze()
            
            # 策略损失：最大化Q值（QGPO的核心思想）
            if phase == 1:
                # 阶段1：基于Q值的策略梯度
                mask = output['mask'].squeeze(0)
                action_loss = -q_value * torch.sum(policy_action * mask)  # 最大化Q值
                policy_loss = policy_loss + action_loss  # 确保标量加法
                
            else:
                # 阶段2：索引选择 + 增量优化
                index_logits = output['index_logits'].squeeze(0)
                delta = output['delta'].squeeze()  # 移除所有单维度
                
                # 基于Q值指导索引选择
                index_loss = -q_value * torch.sum(index_logits)  # 最大化Q值
                delta_loss = -q_value * delta.abs()  # 鼓励有意义的增量
                
                policy_loss = policy_loss + index_loss + delta_loss  # 确保标量加法
        
        # 平均化策略损失
        policy_loss = policy_loss / len(states)
        
        # 更新策略网络
        self.policy_trainer.optimizer.zero_grad()
        policy_loss.backward()
        self.policy_trainer.optimizer.step()
        
        print(f"   Q网络损失: {q_loss.item():.6f}")
        print(f"   策略损失: {policy_loss.item():.6f} (QGPO策略更新)")
        print(f"   平均Q值: {q_values.mean().item():.3f}")
    
    def _save_checkpoint(self, epoch: int, phase: str, metric: float):
        """
        保存检查点
        """
        checkpoint = {
            'policy_state_dict': self.policy.state_dict(),
            'q_network_state_dict': self.q_network.state_dict(),
            'policy_optimizer_state_dict': self.policy_trainer.optimizer.state_dict(),
            'q_optimizer_state_dict': self.q_optimizer.state_dict(),
            'epoch': epoch,
            'phase': phase,
            'metric': metric,
            'config': {
                'state_dim': self.policy.state_dim,
                'action_dim': self.policy.action_dim,
                'hidden_dim': self.policy.hidden_dim
            }
        }
        
        save_path = os.path.join(self.save_dir, f"{phase}_epoch_{epoch}.pth")
        torch.save(checkpoint, save_path)
        print(f"   保存检查点: {save_path}")


def run_complete_training():
    """
    运行完整的方案B + QGPO训练流程
    """
    print("=" * 80)
    print("🎯 方案B + QGPO完整训练流程")
    print("=" * 80)
    
    # 创建训练器
    trainer = SolutionBQGPOTrainer()
    
    # 第一阶段：预训练
    trainer.pretrain_phase(num_epochs=2, batch_size=8)
    
    # 第二阶段：QGPO强化学习
    avg_reward = trainer.qgpo_phase(num_episodes=20, steps_per_episode=2)
    
    print("\n" + "=" * 80)
    print("🏆 完整训练流程结束！")
    print(f"   最终平均奖励: {avg_reward:.3f}")
    print(f"   模型保存位置: {trainer.save_dir}")
    print("=" * 80)
    
    return trainer


if __name__ == "__main__":
    print("开始方案B + QGPO完整训练...")
    
    try:
        trainer = run_complete_training()
        print("✅ 训练成功完成！")
        
    except Exception as e:
        print(f"❌ 训练失败: {e}")
        import traceback
        traceback.print_exc()
