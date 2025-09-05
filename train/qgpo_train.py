#!/usr/bin/env python3
"""
QGPO强化学习训练脚本
使用预训练的扩散模型作为冷启动，通过与Timeloop环境交互进行强化学习
"""
import os
import sys
import torch
import numpy as np
from typing import Dict, List

# 添加路径
sys.path.append('/root/GRL-tensortuing/GenerativeRL')
sys.path.append('/root/GRL-tensortuing')
sys.path.append('/root/GRL-tensortuing/experiment930')

from policy.diffusion_policy import DiffusionColdStartPolicy
from runner.timeloop_simulator import TimeloopSimulator
from config.eyeriss_dp_config import config as base_cfg
from utils.factor_tensor_representation import FactorTensorRepresentation, FeasibilityProjector


class QGPOTrainer:
    """QGPO训练器"""
    
    def __init__(self, device: str = "cuda:4"):
        self.device = device
        
        # 训练参数
        self.lr_policy = float(os.getenv('QGPO_LR_POLICY', '1e-4'))
        self.lr_critic = float(os.getenv('QGPO_LR_CRITIC', '1e-3'))
        self.gamma = float(os.getenv('QGPO_GAMMA', '0.99'))
        self.tau = float(os.getenv('QGPO_TAU', '0.005'))
        self.alpha = float(os.getenv('QGPO_ALPHA', '0.1'))  # KL正则化系数
        
        # 环境和策略
        self.simulator = TimeloopSimulator(
            in_config_dir=os.path.join(base_cfg.paths.eyeriss_root, 'in_config'),
            arch_file='eyeriss'
        )
        
        # 加载预训练策略
        pretrain_ckpt = os.getenv('PRETRAIN_CKPT', 
                                 '/root/GRL-tensortuing/experiment930/checkpoints/best_diffusion_model.pth')
        self.policy = DiffusionColdStartPolicy(device=device, checkpoint=pretrain_ckpt)
        
        # 硬投影组件
        self.factor_repr = FactorTensorRepresentation(device=device)
        self.feasibility_projector = FeasibilityProjector(
            factor_repr=self.factor_repr,
            device=device
        )
        
        # 启用PMDP硬投影模式
        self.enable_pmdp = bool(os.getenv('ENABLE_PMDP', '1'))
        print(f"PMDP硬投影模式: {'启用' if self.enable_pmdp else '禁用'}")
        
        # 简化的Q网络（用于QGPO的Q-guided采样）
        self.q_network = self._create_q_network()
        self.target_q_network = self._create_q_network()
        self._hard_update(self.target_q_network, self.q_network)
        
        # 优化器
        self.policy_optimizer = torch.optim.AdamW(
            list(self.policy.model.parameters()) + list(self.policy.index_head.parameters()),
            lr=self.lr_policy
        )
        self.q_optimizer = torch.optim.AdamW(self.q_network.parameters(), lr=self.lr_critic)
        
        # 经验回放
        self.replay_buffer = []
        self.max_buffer_size = int(os.getenv('QGPO_BUFFER_SIZE', '1000'))
        
    def _create_q_network(self):
        """创建简化的Q网络"""
        from torch import nn
        return nn.Sequential(
            nn.Linear(252 + 336, 512),  # state + action
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 1)  # Q值
        ).to(self.device)
    
    def _hard_update(self, target, source):
        """硬更新目标网络"""
        for target_param, param in zip(target.parameters(), source.parameters()):
            target_param.data.copy_(param.data)
    
    def _soft_update(self, target, source, tau):
        """软更新目标网络"""
        for target_param, param in zip(target.parameters(), source.parameters()):
            target_param.data.copy_(target_param.data * (1.0 - tau) + param.data * tau)
    
    def collect_experience(self, dnn: str = 'resnet50', max_layers: int = 3, 
                          samples_per_layer: int = 5) -> List[Dict]:
        """收集经验数据"""
        import yaml
        
        experiences = []
        tc_root = base_cfg.paths.tensor_computations_root
        layers_yaml = os.path.join(tc_root, f"{dnn}_problems/layers.yaml")
        
        with open(layers_yaml, 'r') as f:
            layers = yaml.load(f, Loader=yaml.SafeLoader)
        
        for layer in layers[:max_layers]:
            problem_path = os.path.join(tc_root, f"{dnn}_problems/{layer}.yaml")
            
            for _ in range(samples_per_layer):
                # 策略采样
                obs = {}  # 简化观测
                
                if self.enable_pmdp:
                    # PMDP模式：采样连续动作用于硬投影
                    action_continuous = self.policy.sample_continuous(obs)  # (336,)
                    if action_continuous is None:
                        continue
                    action_flat = action_continuous  # 连续动作
                else:
                    # 传统模式：采样离散动作
                    action_2d = self.policy.act(obs)  # (21, 16)
                    if action_2d is None:
                        continue
                    action_flat = action_2d.reshape(-1)  # (336,)
                
                # PMDP硬投影验证
                if self.enable_pmdp:
                    # 读取问题维度
                    import yaml
                    with open(problem_path, 'r') as f:
                        problem_data = yaml.load(f, Loader=yaml.SafeLoader)
                    
                    problem_sizes = {}
                    for dim_name, dim_data in problem_data['problem']['shape']['dimensions'].items():
                        problem_sizes[dim_name] = dim_data
                    
                    # 硬投影验证
                    action_tensor = torch.tensor(action_flat, dtype=torch.float32, device=self.device).unsqueeze(0)
                    
                    try:
                        # 执行硬投影
                        projected_action, is_feasible = self.feasibility_projector(
                            action_tensor, 
                            problem_sizes=problem_sizes,
                            projection_mode="hard"
                        )
                        
                        if not is_feasible:
                            # 投影失败，给予负奖励，跳过Timeloop调用
                            experience = {
                                'state': np.zeros(252),
                                'action': action_flat,
                                'reward': -5.0,  # 硬约束违反惩罚
                                'next_state': np.zeros(252),
                                'done': True,
                                'layer': layer,
                                'feasible': False
                            }
                            experiences.append(experience)
                            print(f"[收集经验] {layer}: 硬投影失败, reward=-5.0")
                            continue
                        
                        # 使用投影后的动作
                        projected_action_2d = projected_action.squeeze(0).reshape(21, 16).cpu().numpy()
                        
                    except Exception as e:
                        print(f"[硬投影错误] {layer}: {e}")
                        # 投影出错，给予负奖励
                        experience = {
                            'state': np.zeros(252),
                            'action': action_flat,
                            'reward': -5.0,
                            'next_state': np.zeros(252),
                            'done': True,
                            'layer': layer,
                            'feasible': False
                        }
                        experiences.append(experience)
                        continue
                else:
                     # 传统模式：直接使用原始动作
                     if self.enable_pmdp:
                         # 这种情况不应该发生，但为了安全起见
                         projected_action_2d = action_flat.reshape(21, 16)
                     else:
                         projected_action_2d = action_2d
                
                # 环境交互（只对通过硬投影的动作调用Timeloop）
                results = self.simulator.evaluate(
                    lambda _obs: projected_action_2d, 
                    num_episodes=1, 
                    problem_path=problem_path
                )
                
                if results:
                    result = results[0]
                    reward = result['total_return']
                    
                    # 构建经验 - 使用投影后的动作进行价值学习
                    if self.enable_pmdp:
                        # PMDP模式下，使用投影后的动作进行价值学习
                        projected_action_flat = projected_action_2d.reshape(-1)
                    else:
                        # 传统模式，使用原始动作
                        projected_action_flat = action_flat
                        
                    experience = {
                        'state': np.zeros(252),  # 简化状态
                        'action': projected_action_flat,   # 使用投影后的动作
                        'reward': reward,
                        'next_state': np.zeros(252),  # 简化
                        'done': True,
                        'layer': layer,
                        'feasible': True  # 通过硬投影的都是可行的
                    }
                    experiences.append(experience)
                    
                    feasible_status = "(硬投影通过)" if self.enable_pmdp else ""
                    print(f"[收集经验] {layer}: reward={reward:.3f} {feasible_status}")
                else:
                    # Timeloop执行失败，给予负奖励
                    if self.enable_pmdp:
                        action_for_failed = projected_action_2d.reshape(-1)
                    else:
                        action_for_failed = action_flat
                        
                    experience = {
                        'state': np.zeros(252),
                        'action': action_for_failed,
                        'reward': -3.0,  # Timeloop失败惩罚
                        'next_state': np.zeros(252),
                        'done': True,
                        'layer': layer,
                        'feasible': False
                    }
                    experiences.append(experience)
                    print(f"[收集经验] {layer}: Timeloop失败, reward=-3.0")
        
        return experiences
    
    def update_q_network(self, batch: List[Dict]):
        """更新Q网络"""
        if len(batch) < 2:
            return 0.0
            
        # 准备批次数据
        states = torch.tensor([exp['state'] for exp in batch], dtype=torch.float32, device=self.device)
        actions = torch.tensor([exp['action'] for exp in batch], dtype=torch.float32, device=self.device)
        rewards = torch.tensor([exp['reward'] for exp in batch], dtype=torch.float32, device=self.device)
        next_states = torch.tensor([exp['next_state'] for exp in batch], dtype=torch.float32, device=self.device)
        dones = torch.tensor([exp['done'] for exp in batch], dtype=torch.float32, device=self.device)
        
        # Q学习更新
        current_q = self.q_network(torch.cat([states, actions], dim=1)).squeeze()
        
        with torch.no_grad():
            # 简化：使用当前策略采样next_actions
            next_actions = []
            for i in range(len(next_states)):
                next_action_2d = self.policy.act({})
                if next_action_2d is not None:
                    next_action_flat = next_action_2d.reshape(-1)
                    next_actions.append(next_action_flat)
                else:
                    next_actions.append(np.zeros(336))
            next_actions = torch.tensor(next_actions, dtype=torch.float32, device=self.device)
            
            next_q = self.target_q_network(torch.cat([next_states, next_actions], dim=1)).squeeze()
            target_q = rewards + self.gamma * next_q * (1 - dones)
        
        q_loss = torch.nn.functional.mse_loss(current_q, target_q)
        
        # 更新Q网络
        self.q_optimizer.zero_grad()
        q_loss.backward()
        self.q_optimizer.step()
        
        # 软更新目标网络
        self._soft_update(self.target_q_network, self.q_network, self.tau)
        
        return q_loss.item()
    
    def update_policy(self, batch: List[Dict]):
        """更新策略网络（简化版QGPO）"""
        if len(batch) < 2:
            return 0.0, 0.0
            
        # 准备数据
        states = torch.tensor([exp['state'] for exp in batch], dtype=torch.float32, device=self.device)
        
        # 优先选择可行且高奖励的动作
        if self.enable_pmdp:
            # PMDP模式：优先学习可行的动作
            feasible_good_actions = [exp['action'] for exp in batch 
                                   if exp.get('feasible', True) and exp['reward'] > -3.0]
            if len(feasible_good_actions) == 0:
                # 如果没有可行的好动作，降低标准
                feasible_good_actions = [exp['action'] for exp in batch 
                                       if exp.get('feasible', True)]
            good_actions = torch.tensor(feasible_good_actions, dtype=torch.float32, device=self.device)
        else:
            # 传统模式：选择高奖励动作
            good_actions = torch.tensor([exp['action'] for exp in batch if exp['reward'] > -3.0], 
                                       dtype=torch.float32, device=self.device)
        
        if len(good_actions) == 0:
            return 0.0, 0.0
        
        # 策略损失：模仿好的动作（简化的BC损失）
        policy_actions = []
        for i in range(len(good_actions)):
            sampled_action_2d = self.policy.act({})
            if sampled_action_2d is not None:
                sampled_action_flat = sampled_action_2d.reshape(-1)
                policy_actions.append(sampled_action_flat)
        
        if len(policy_actions) == 0:
            return 0.0, 0.0
            
        policy_actions = torch.tensor(policy_actions, dtype=torch.float32, device=self.device)
        
        # BC损失（模仿好的动作）
        if len(good_actions) == len(policy_actions):
            bc_loss = torch.nn.functional.mse_loss(policy_actions, good_actions)
        else:
            bc_loss = torch.tensor(0.0, device=self.device)
        
        # Q-guided损失（鼓励高Q值动作）
        q_values = self.q_network(torch.cat([
            states[:len(policy_actions)], policy_actions
        ], dim=1)).squeeze()
        q_loss = -q_values.mean()  # 最大化Q值
        
        # 总损失
        total_loss = bc_loss + self.alpha * q_loss
        
        # 更新策略
        self.policy_optimizer.zero_grad()
        total_loss.backward()
        self.policy_optimizer.step()
        
        return bc_loss.item(), q_loss.item()
    
    def train(self, num_iterations: int = 50, dnn: str = 'resnet50', max_layers: int = 3):
        """QGPO训练主循环"""
        print(f"开始QGPO训练: {num_iterations}轮, {dnn}, {max_layers}层")
        
        for iteration in range(num_iterations):
            print(f"\n=== QGPO Iteration {iteration + 1}/{num_iterations} ===")
            
            # 1. 收集经验
            experiences = self.collect_experience(dnn, max_layers, samples_per_layer=3)
            
            # 2. 添加到回放缓冲区
            self.replay_buffer.extend(experiences)
            if len(self.replay_buffer) > self.max_buffer_size:
                self.replay_buffer = self.replay_buffer[-self.max_buffer_size:]
            
            # 3. 更新网络（如果有足够数据）
            if len(self.replay_buffer) >= 16:
                # 随机采样batch
                batch_size = min(16, len(self.replay_buffer))
                batch_indices = np.random.choice(len(self.replay_buffer), batch_size, replace=False)
                batch = [self.replay_buffer[i] for i in batch_indices]
                
                # 更新Q网络
                q_loss = self.update_q_network(batch)
                
                # 更新策略
                bc_loss, q_policy_loss = self.update_policy(batch)
                
                print(f"Q损失: {q_loss:.4f}, BC损失: {bc_loss:.4f}, Q策略损失: {q_policy_loss:.4f}")
            
            # 4. 评估当前策略
            if iteration % 5 == 0:
                avg_reward = np.mean([exp['reward'] for exp in experiences[-max_layers:]])
                
                # 可行性统计
                if self.enable_pmdp:
                    feasible_count = sum(1 for exp in experiences if exp.get('feasible', True))
                    feasible_ratio = feasible_count / len(experiences) if experiences else 0.0
                    feasible_avg_reward = np.mean([exp['reward'] for exp in experiences 
                                                 if exp.get('feasible', True)]) if feasible_count > 0 else 0.0
                    print(f"平均奖励: {avg_reward:.3f}, 可行率: {feasible_ratio:.3f}, 可行动作平均奖励: {feasible_avg_reward:.3f}")
                else:
                    print(f"平均奖励: {avg_reward:.3f}")
                
                # 保存检查点
                ckpt_path = f"/root/GRL-tensortuing/experiment930/checkpoints/qgpo_iter_{iteration}.pth"
                self.save_checkpoint(ckpt_path)
        
        print("\nQGPO训练完成!")
    
    def save_checkpoint(self, path: str):
        """保存检查点"""
        torch.save({
            'policy_model': self.policy.model.state_dict(),
            'index_head': self.policy.index_head.state_dict(),
            'q_network': self.q_network.state_dict(),
            'target_q_network': self.target_q_network.state_dict(),
            'policy_optimizer': self.policy_optimizer.state_dict(),
            'q_optimizer': self.q_optimizer.state_dict(),
        }, path)
        print(f"保存检查点: {path}")


def main():
    print("=" * 60)
    print("QGPO强化学习训练")
    print("=" * 60)
    
    # 训练参数
    num_iterations = int(os.getenv('QGPO_ITERATIONS', '20'))
    dnn = os.getenv('QGPO_DNN', 'resnet50')
    max_layers = int(os.getenv('QGPO_MAX_LAYERS', '3'))
    
    print(f"训练轮数: {num_iterations}")
    print(f"网络: {dnn}")
    print(f"最大层数: {max_layers}")
    
    # 创建训练器
    trainer = QGPOTrainer(device="cuda:4")
    
    # 开始训练
    trainer.train(num_iterations, dnn, max_layers)


if __name__ == "__main__":
    main()
