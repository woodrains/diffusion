import numpy as np
import torch
from tensordict import TensorDict
from torchrl.data import LazyTensorStorage, TensorDictReplayBuffer
from quadratic_env import QuadraticOptimizationEnv


class QuadraticOptimizationDataset:
    """
    Overview:
        二次函数优化问题的数据集，生成用于离线强化学习的经验数据
    """
    
    def __init__(self, config):
        """
        Arguments:
            config: 包含数据集配置的字典
        """
        self.config = config
        self.device = config.get('device', 'cpu')
        self.num_trajectories = config.get('num_trajectories', 1000)
        self.max_steps_per_trajectory = config.get('max_steps_per_trajectory', 50)
        self.action_noise = config.get('action_noise', 0.1)
        
        # 创建环境
        self.env = QuadraticOptimizationEnv(
            dim=config.get('dim', 2),
            target=np.array(config.get('target', [1.0, -0.5])),
            max_steps=self.max_steps_per_trajectory
        )
        
        self.data = None
        self.storage = None
        self._generate_data()
    
    def _generate_data(self):
        """生成训练数据"""
        print("正在生成二次函数优化数据集...")
        
        all_states = []
        all_actions = []
        all_rewards = []
        all_next_states = []
        all_dones = []
        
        for traj_idx in range(self.num_trajectories):
            state = self.env.reset()
            
            for step in range(self.max_steps_per_trajectory):
                # 生成随机动作（带噪声的梯度下降方向）
                # 计算朝向目标的方向
                gradient_direction = (self.env.target - state) * 2.0  # 梯度方向
                
                # 添加噪声使数据更加多样化
                noise = np.random.normal(0, self.action_noise, size=gradient_direction.shape)
                action = gradient_direction + noise
                
                # 限制动作范围
                action = np.clip(action, self.env.action_bounds[0], self.env.action_bounds[1])
                
                # 执行动作
                next_state, reward, done, info = self.env.step(action)
                
                # 存储经验
                all_states.append(state.copy())
                all_actions.append(action.copy())
                all_rewards.append(reward)
                all_next_states.append(next_state.copy())
                all_dones.append(done)
                
                state = next_state
                
                if done:
                    break
        
        # 转换为numpy数组
        states = np.array(all_states, dtype=np.float32)
        actions = np.array(all_actions, dtype=np.float32)
        rewards = np.array(all_rewards, dtype=np.float32).reshape(-1, 1)
        next_states = np.array(all_next_states, dtype=np.float32)
        dones = np.array(all_dones, dtype=np.bool_).reshape(-1, 1)
        
        print(f"生成了 {len(states)} 个经验样本")
        print(f"状态范围: [{states.min():.3f}, {states.max():.3f}]")
        print(f"动作范围: [{actions.min():.3f}, {actions.max():.3f}]")
        print(f"奖励范围: [{rewards.min():.3f}, {rewards.max():.3f}]")
        
        # 创建TensorDict存储
        data_dict = TensorDict({
            "s": torch.tensor(states).to(self.device),
            "a": torch.tensor(actions).to(self.device),
            "r": torch.tensor(rewards).to(self.device),
            "s_": torch.tensor(next_states).to(self.device),
            "d": torch.tensor(dones).to(self.device),
        }, batch_size=[len(states)])
        
        # 创建存储
        self.storage = LazyTensorStorage(max_size=len(states))
        self.storage.set(range(len(states)), data_dict)
        
        print("数据集创建完成！")
    
    def load_fake_actions(self, fake_actions, fake_next_actions):
        """
        加载生成的假动作数据（用于QGPO算法）
        Arguments:
            fake_actions: 生成的当前状态假动作
            fake_next_actions: 生成的下一状态假动作
        """
        print("正在加载生成的假动作数据...")
        
        # 获取原始数据
        original_data = self.storage[:]
        
        # 添加假动作数据
        enhanced_data = TensorDict({
            "s": original_data["s"],
            "a": original_data["a"],
            "r": original_data["r"],
            "s_": original_data["s_"],
            "d": original_data["d"],
            "fake_a": fake_actions.to(self.device),
            "fake_a_": fake_next_actions.to(self.device),
        }, batch_size=original_data.batch_size)
        
        # 重新创建存储
        self.storage = LazyTensorStorage(max_size=len(enhanced_data))
        self.storage.set(range(len(enhanced_data)), enhanced_data)
        
        print("假动作数据加载完成！")
    
    @property
    def states(self):
        """获取所有状态"""
        return self.storage[:]["s"]
    
    @property
    def next_states(self):
        """获取所有下一状态"""
        return self.storage[:]["s_"]
    
    def __len__(self):
        """数据集大小"""
        return len(self.storage)


def create_quadratic_dataset(config):
    """创建二次函数优化数据集的工厂函数"""
    dataset_config = {
        'device': config.train.device,
        'dim': 2,
        'target': [1.0, -0.5],
        'num_trajectories': 500,  # 减少轨迹数量
        'max_steps_per_trajectory': 50,
        'action_noise': 0.2
    }
    return QuadraticOptimizationDataset(dataset_config) 