#!/usr/bin/env python3

import numpy as np
import torch
from typing import Dict, List, Tuple
from rastrigin_env import create_rastrigin_env


class RastriginDataset:
    """
    Overview:
        Rastrigin函数优化的数据集，生成随机轨迹用于离线强化学习训练
    """
    
    def __init__(self, config):
        """
        Arguments:
            config: 数据集配置
        """
        self.config = config
        self.env_config = config.args.env
        self.num_episodes = config.args.num_episodes
        self.episode_length = config.args.episode_length
        
        # 创建环境
        self.env = create_rastrigin_env(self.env_config)
        
        # 生成数据集
        print(f"开始生成Rastrigin优化数据集...")
        print(f"环境配置: 维度={self.env_config['dim']}, A={self.env_config['A']}")
        print(f"数据集规模: {self.num_episodes}个回合, 每回合最多{self.episode_length}步")
        
        self.states, self.actions, self.rewards, self.next_states, self.dones = self._generate_dataset()
        print(f"✅ 数据集生成完成! 总样本数: {len(self.states)}")
    
    def _generate_dataset(self) -> Tuple[List, List, List, List, List]:
        """
        生成随机轨迹数据集
        
        使用多种策略生成数据：
        1. 随机策略
        2. 朝向原点的策略
        3. 梯度下降策略
        4. 混合策略
        """
        all_states = []
        all_actions = []
        all_rewards = []
        all_next_states = []
        all_dones = []
        
        for episode in range(self.num_episodes):
            if episode % 100 == 0:
                print(f"生成进度: {episode}/{self.num_episodes} ({episode/self.num_episodes*100:.1f}%)")
            
            # 选择策略类型
            policy_type = episode % 4
            
            states, actions, rewards, next_states, dones = self._generate_episode(policy_type)
            
            all_states.extend(states)
            all_actions.extend(actions)
            all_rewards.extend(rewards)
            all_next_states.extend(next_states)
            all_dones.extend(dones)
        
        return all_states, all_actions, all_rewards, all_next_states, all_dones
    
    def _generate_episode(self, policy_type: int) -> Tuple[List, List, List, List, List]:
        """
        生成单个回合的数据
        
        Arguments:
            policy_type: 策略类型 (0: 随机, 1: 朝向原点, 2: 梯度下降, 3: 混合)
        """
        states = []
        actions = []
        rewards = []
        next_states = []
        dones = []
        
        state = self.env.reset()
        
        for step in range(self.episode_length):
            # 根据策略类型生成动作
            if policy_type == 0:  # 随机策略
                action = self._random_policy(state)
            elif policy_type == 1:  # 朝向原点策略
                action = self._toward_origin_policy(state)
            elif policy_type == 2:  # 梯度下降策略
                action = self._gradient_descent_policy(state)
            else:  # 混合策略
                action = self._mixed_policy(state, step)
            
            # 执行动作
            next_state, reward, done, info = self.env.step(action)
            
            # 记录数据
            states.append(state.copy())
            actions.append(action.copy())
            rewards.append(reward)
            next_states.append(next_state.copy())
            dones.append(done)
            
            state = next_state
            
            if done:
                break
        
        return states, actions, rewards, next_states, dones
    
    def _random_policy(self, state: np.ndarray) -> np.ndarray:
        """随机策略"""
        return np.random.uniform(
            self.env.action_bounds[0], 
            self.env.action_bounds[1], 
            size=self.env.dim
        )
    
    def _toward_origin_policy(self, state: np.ndarray) -> np.ndarray:
        """朝向原点的策略"""
        direction = -state / (np.linalg.norm(state) + 1e-8)
        magnitude = np.random.uniform(0.3, 1.0)
        action = direction * magnitude
        return np.clip(action, self.env.action_bounds[0], self.env.action_bounds[1])
    
    def _gradient_descent_policy(self, state: np.ndarray) -> np.ndarray:
        """梯度下降策略"""
        # 计算Rastrigin函数的梯度
        gradient = 2 * state - 20 * np.pi * np.sin(2 * np.pi * state)
        direction = -gradient / (np.linalg.norm(gradient) + 1e-8)
        magnitude = np.random.uniform(0.5, 1.0)
        action = direction * magnitude
        return np.clip(action, self.env.action_bounds[0], self.env.action_bounds[1])
    
    def _mixed_policy(self, state: np.ndarray, step: int) -> np.ndarray:
        """混合策略：结合多种策略"""
        # 早期更多探索，后期更多利用
        explore_ratio = max(0.1, 1.0 - step / self.episode_length)
        
        if np.random.random() < explore_ratio:
            # 探索：随机策略
            return self._random_policy(state)
        else:
            # 利用：梯度下降 + 朝向原点
            gradient_action = self._gradient_descent_policy(state)
            origin_action = self._toward_origin_policy(state)
            
            # 加权组合
            weight = np.random.uniform(0.3, 0.7)
            action = weight * gradient_action + (1 - weight) * origin_action
            return np.clip(action, self.env.action_bounds[0], self.env.action_bounds[1])
    
    def __len__(self) -> int:
        """返回数据集大小"""
        return len(self.states)
    
    def __getitem__(self, idx: int) -> Dict:
        """获取单个样本"""
        return {
            'state': torch.FloatTensor(self.states[idx]),
            'action': torch.FloatTensor(self.actions[idx]),
            'reward': torch.FloatTensor([self.rewards[idx]]),
            'next_state': torch.FloatTensor(self.next_states[idx]),
            'done': torch.BoolTensor([self.dones[idx]])
        }
    
    def get_batch(self, batch_size: int) -> Dict:
        """获取批量数据"""
        indices = np.random.choice(len(self), batch_size, replace=True)
        
        batch = {
            'state': torch.stack([torch.FloatTensor(self.states[i]) for i in indices]),
            'action': torch.stack([torch.FloatTensor(self.actions[i]) for i in indices]),
            'reward': torch.stack([torch.FloatTensor([self.rewards[i]]) for i in indices]),
            'next_state': torch.stack([torch.FloatTensor(self.next_states[i]) for i in indices]),
            'done': torch.stack([torch.BoolTensor([self.dones[i]]) for i in indices])
        }
        
        return batch
    
    def get_statistics(self) -> Dict:
        """获取数据集统计信息"""
        states_array = np.array(self.states)
        actions_array = np.array(self.actions)
        rewards_array = np.array(self.rewards)
        
        return {
            'num_samples': len(self.states),
            'state_mean': np.mean(states_array, axis=0),
            'state_std': np.std(states_array, axis=0),
            'action_mean': np.mean(actions_array, axis=0),
            'action_std': np.std(actions_array, axis=0),
            'reward_mean': np.mean(rewards_array),
            'reward_std': np.std(rewards_array),
            'reward_min': np.min(rewards_array),
            'reward_max': np.max(rewards_array),
        }


def create_rastrigin_dataset(config):
    """
    创建Rastrigin数据集的工厂函数
    
    Arguments:
        config: 数据集配置
        
    Returns:
        RastriginDataset实例
    """
    return RastriginDataset(config)


if __name__ == "__main__":
    # 测试数据集
    from easydict import EasyDict
    
    config = EasyDict(
        args=dict(
            env=dict(
                dim=2,
                A=10.0,
                max_steps=50,
            ),
            num_episodes=100,
            episode_length=50,
        )
    )
    
    print("🧪 测试Rastrigin数据集生成...")
    dataset = create_rastrigin_dataset(config)
    
    # 打印统计信息
    stats = dataset.get_statistics()
    print("\n📊 数据集统计信息:")
    for key, value in stats.items():
        print(f"  {key}: {value}")
    
    # 测试批量获取
    batch = dataset.get_batch(32)
    print(f"\n✅ 批量数据测试成功，batch大小: {batch['state'].shape}")
    
    print("🎉 数据集测试完成！") 